import functools
import logging
import threading
from collections import namedtuple
from csv import writer
from datetime import UTC, timedelta
from io import StringIO
from pathlib import Path

import assist
import erfa
import numpy as np

try:
    from numpy import atan2 as atan2
except ImportError:
    # numpy<2.0, needed by astroplan 0.10 needed for Python 3.9 doesn't define the above alias
    from numpy import arctan2 as atan2
import pandas as pd
import pooch
import rebound
import spiceypy as spice
from astropy import units as u
from astropy.constants import GM_sun, c
from astropy.coordinates import AltAz, EarthLocation, get_sun
from astropy.coordinates.builtin_frames.utils import get_jd12, get_polar_motion
from astropy.time import Time

# from sbpy.photometry import HG
from sorcha.ephemeris.orbit_conversion_utilities import universal_cartesian
from sorcha.ephemeris.simulation_driver import EphemerisGeometryParameters, get_residual_vectors, get_vec
from sorcha.ephemeris.simulation_geometry import (
    barycentricObservatoryRates,
    ecliptic_to_equatorial,
    integrate_light_time,
    vec2ra_dec,
)
from sorcha.ephemeris.simulation_parsing import Observatory as SorchaObservatory
from sorcha.ephemeris.simulation_setup import create_assist_ephemeris, furnish_spiceypy
from sorcha.utilities.sorchaConfigs import auxiliaryConfigs

from solsys_code.visibility import airmass_samples, observability_margins

# Value of au in meters (fixed by IAU 2012 resolution)
AU_M = 149597870700
AU_KM = AU_M / 1000.0
SEC_PER_DAY = 24 * 60 * 60
SPEED_OF_LIGHT = c.to(u.km / u.s).value * SEC_PER_DAY / AU_KM
PI_OVER_2 = np.pi / 2.0  # aka 90 degrees

cache_dir = Path(pooch.os_cache('sorcha'))


# "Furnish" (load) SPICE kernels
# This will download 1.6 GB of SPICE kernels to the `cache_dir` defined
# above (~/.cache/sorcha/) if they don't already exist...
class FakeSorchaArgs:
    """Simple wrapper class to mimic the arguments expected by Sorcha methods."""

    def __init__(self, cache_dir=None):
        # Sorcha allows this argument to be None, so simply use that here
        self.ar_data_file_path = cache_dir


def fomo_furnish_spiceypy(cache_dir):
    """A simple wrapper to furnish spiceypy kernels, adapted from the layup version."""
    # A simple class to mimic the arguments processed by Sorcha's observatory class
    auxconfig = auxiliaryConfigs()
    furnish_spiceypy(FakeSorchaArgs(cache_dir), auxconfig)


fomo_furnish_spiceypy(cache_dir)
args = FakeSorchaArgs(cache_dir)
# Create ASSIST ephemeris
# (but first tell Sorcha to wheesht abot the GM values...)
sorcha_logger = logging.getLogger('sorcha.ephemeris.simulation_setup')
sorcha_logger.setLevel(logging.WARNING)
ephem, gm_sun, gm_total = create_assist_ephemeris(args, auxiliaryConfigs())
observatories = SorchaObservatory(args, auxiliaryConfigs())

# CSPICE keeps its state in process-wide globals and the ASSIST ephemeris above is a single shared object, so
# neither may be used from two threads at once: overlapping calculations gave spurious SPICE errors and aborted
# the process. Servers that run requests in threads (gunicorn's gthread workers, runserver) rely on this lock.
# It is per process, which is all that is needed: each worker process has its own SPICE state.
_EPHEMERIS_LOCK = threading.Lock()


def _one_at_a_time(func):
    """Makes ``func`` hold ``_EPHEMERIS_LOCK`` while it runs; calls from other threads wait their turn."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with _EPHEMERIS_LOCK:
            return func(*args, **kwargs)

    return wrapper


def convert_target_to_layup(target, sun_dict=None):
    """Converts a `Target` to a numpy array in format needed for 'layup'

    Args:
        target (tom_targets.model.Target): Target
        sun_dict (dict): [Optional] A dict with a key of a JD_TDB pointing
            at a dict of {x,y,z,vx,vy,vz} for position and velocity of the
            Sun to override the internal rebound determination

    Returns:
        output (numpy structured array): Data converted to layup input format
    """

    # Numerical constants needed
    # Solar Gravitional constant (converted to au/days)
    mu_sun = GM_sun.to(u.au**3 / u.day**2).value
    # mu_sun = 2.9591220828559115e-04 # value from tests
    # mu_total = 0.00029630927487993194
    mu = mu_sun

    if sun_dict is None:
        sun_dict = {}
    # Transform Target orbital elements to cartesian state vector
    time_peri_tdb = Time(target.epoch_of_perihelion, format='mjd', scale='tdb')
    epoch_tdb = Time(target.epoch_of_elements, format='mjd', scale='tdb')
    x, y, z, vx, vy, vz = universal_cartesian(
        mu,
        target.perihdist,
        target.eccentricity,
        np.radians(target.inclination),
        np.radians(target.lng_asc_node),
        np.radians(target.arg_of_perihelion),
        time_peri_tdb.jd,
        epoch_tdb.jd,
    )
    # Get required columns and dtypes
    # Columns which may be added to the output data by the orbit fitting process
    ORBIT_FIT_COLS = [
        ('csq', 'f8'),  # Chi-square value
        ('ndof', 'i4'),  # Number of degrees of freedom
        ('niter', 'i4'),  # Number of iterations
        ('method', 'O'),  # Method used for orbit fitting
        ('flag', 'i4'),  # Single-character flag indicating success of the fit
    ]
    cols_to_keep = ORBIT_FIT_COLS
    primary_id_column_name = 'provID'
    has_covariance = False
    # Generate columns and dtypes explicitly here for BCART_EQ only since we don't
    # need anything else and it removes dependency on ``layup``
    # Will need modifying if we do anything with covariance
    required_column_names = [primary_id_column_name, 'FORMAT', 'x', 'y', 'z', 'xdot', 'ydot', 'zdot', 'epochMJD_TDB']
    default_column_dtypes = ['O', '<U8', '<f8', '<f8', '<f8', '<f8', '<f8', '<f8', '<f8']
    for col_name, dtype in cols_to_keep:
        # Add the column name and dtype to the default column dtypes
        required_column_names.append(col_name)
        default_column_dtypes.append(dtype)

    # Construct the output dtype for the converted data
    output_dtype = [(col, dtype) for col, dtype in zip(required_column_names, default_column_dtypes, strict=False)]
    row = (np.nan,) * 6
    cov = np.full((6, 6), np.nan)
    # First we convert our data into equatorial barycentric cartesian coordinates,
    # regardless of the input format. That allows us to simplify the conversion
    # process below by only having the logic to convert from BCART_EQ to the other formats.

    # Convert to Heliocentric Cartesian (equatorial) by converting from ecliptic coordinates
    ecliptic_coords = np.array((x, y, z))
    ecliptic_velocities = np.array((vx, vy, vz))

    equatorial_coords = np.array(ecliptic_to_equatorial(ecliptic_coords))
    equatorial_velocities = np.array(ecliptic_to_equatorial(ecliptic_velocities))
    # Convert from heliocentric->barycentric using the Sun's position and velocity
    # This can either be passed in as [sun_dict] (e.g. for testing) or we can
    # determine it ourselves using plain SPICE calls
    if epoch_tdb.jd not in sun_dict:
        et_sun = spice.str2et(f'jd {epoch_tdb.jd} tdb')
        sun_posvel, sun_ltt = spice.spkezr('SUN', et_sun, 'J2000', 'NONE', 'SSB')
        # Convert from km and km/s to AU and AU/day
        sun_posvel /= AU_KM
        sun_posvel[3:6] *= SEC_PER_DAY
        Sun = namedtuple('Sun', 'x y z vx vy vz')
        sun_dict[epoch_tdb.jd] = Sun(
            x=sun_posvel[0],
            y=sun_posvel[1],
            z=sun_posvel[2],
            vx=sun_posvel[3],
            vy=sun_posvel[4],
            vz=sun_posvel[5],
        )

    sun = sun_dict[epoch_tdb.jd]
    equatorial_coords += np.array((sun.x, sun.y, sun.z))
    equatorial_velocities += np.array((sun.vx, sun.vy, sun.vz))
    row = tuple(np.concatenate([equatorial_coords, equatorial_velocities]))
    row += (epoch_tdb.mjd,)
    row += tuple(0 for col, _ in cols_to_keep)

    results = []
    # Turn our converted row into a structured array
    output_format = 'BCART_EQ'
    cov_res = tuple(val for val in cov.flatten()) if has_covariance else tuple()

    result_struct_array = np.array(
        [(target.name, output_format) + row + cov_res],
        dtype=output_dtype,
    )
    results.append(result_struct_array)

    # Convert the list of results to a numpy structured array
    output = np.squeeze(np.array(results)) if len(results) > 1 else results[0]

    return output


def generate_assist_simulations(ephem, orbit_data):
    """Creates the ASSIST+Rebound simulations for ephemeris generation.
    This is different from the original in
    `sorcha.ephemeris.simulation_setup.generate_simulations()`:
    * Since we are only concerned with a single object, there is no need to
      create a dictionary keyed on the object id.
    * Similarly there is no need to iterate over rows of orbital parameters
      and perform conversion since the `Target`->state vector has already
      been done in `convert_target_to_layup`. This means that there is no need
      for `gm_sun`, `gm_total` to be passed in.
    * The adaptive timestamp criterion (new default) is used and not turned
      off as in sorcha to better resolve close passes.
    * The full EIH GR model is used since we are less concerned for speed (TBD).

    Parameters
    ----------
    ephem : Ephem
        The ASSIST ephemeris object
    orbit_data : numpy structured array
        Converted orbit data

    Returns
    -------
    sim: Simulation
        The REBOUND Simulation object
    ex: Extras
        The ASSIST Extras object for the forces
    """

    epoch = orbit_data['epochMJD_TDB'][0]
    # convert from MJD to JD, if not done already.
    # XXX This is done repeatedly in both directions... this must lose speed and precision Shirley...
    if epoch < 2400000.5:
        epoch += 2400000.5

    # Instantiate a rebound particle
    x, y, z, vx, vy, vz = (orbit_data[col][0] for col in ['x', 'y', 'z', 'xdot', 'ydot', 'zdot'])
    ic = rebound.Particle(x=x, y=y, z=z, vx=vx, vy=vy, vz=vz)
    sim = rebound.Simulation()
    sim.t = epoch - ephem.jd_ref
    sim.dt = 0.003  # Approx 5 minutes if the units are days (unclear)
    # This turns on the iterative timestep introduced in arXiv:2401.02849 and default since rebound 4.0.3
    sim.ri_ias15.adaptive_mode = 2
    # Add the particle to the simulation
    sim.add(ic)

    # Attach assist extras to the simulation
    ex = assist.Extras(sim, ephem)

    # (Don't) Change the GR model for speed
    forces = ex.forces
    # forces.remove("GR_EIH")
    # forces.append("GR_SIMPLE")
    ex.forces = forces

    return sim, ex


def calculate_rates_and_geometry(pointing: pd.DataFrame, ephem_geom_params: EphemerisGeometryParameters):
    """Calculate rates and geometry for objects within the field of view

    Parameters
    ----------
    pointing : pandas dataframe
        The dataframe containing the pointing database.
    ephem_geom_params : EphemerisGeometryParameters
        Various parameters necessary to calculate the ephemeris

    Returns
    -------
    : tuple
        Tuple containing the ephemeris parameters needed for Sorcha post processing.
    """

    r_sun = get_vec(pointing, 'r_sun')
    r_obs = get_vec(pointing, 'r_obs')
    v_sun = get_vec(pointing, 'v_sun')
    v_obs = get_vec(pointing, 'v_obs')

    ra0, dec0 = vec2ra_dec(ephem_geom_params.rho_hat)
    drhodt = ephem_geom_params.v_ast - v_obs
    drho_magdt = (1 / ephem_geom_params.rho_mag) * np.dot(ephem_geom_params.rho, drhodt)
    ddeltatdt = drho_magdt / SPEED_OF_LIGHT
    drhodt = ephem_geom_params.v_ast * (1 - ddeltatdt) - v_obs
    A, D = get_residual_vectors(ephem_geom_params.rho_hat)
    drho_hatdt = drhodt / ephem_geom_params.rho_mag - drho_magdt * ephem_geom_params.rho_hat / ephem_geom_params.rho_mag
    dradt = np.dot(A, drho_hatdt)
    ddecdt = np.dot(D, drho_hatdt)
    r_ast_sun = ephem_geom_params.r_ast - r_sun
    v_ast_sun = ephem_geom_params.v_ast - v_sun
    r_ast_obs = ephem_geom_params.r_ast - r_obs
    helio_r = np.linalg.norm(r_ast_sun)
    helio_v = np.linalg.norm(v_ast_sun)
    phase_angle = np.arccos(np.dot(r_ast_sun, r_ast_obs) / (helio_r * np.linalg.norm(r_ast_obs)))
    obs_sun = r_obs - r_sun
    dobs_sundt = v_obs - v_sun

    rad2deg = 180 / np.pi

    return (
        ephem_geom_params.obj_id,
        pointing['epoch_UTC'],  # replaces FieldID
        ephem_geom_params.mjd_tai,
        pointing['fieldJD_TDB'],
        ephem_geom_params.rho_mag,  # Range_LTC_{km,au}
        drho_magdt,  # RangeRate_LTC_{km_s,au}
        helio_r,  # Helio_LTC_au
        helio_v,  # HelioRate_LTC_au
        ra0,
        dradt * rad2deg,
        dec0,
        ddecdt * rad2deg,
        r_ast_sun[0],
        r_ast_sun[1],
        r_ast_sun[2],
        v_ast_sun[0],
        v_ast_sun[1],
        v_ast_sun[2],
        obs_sun[0],
        obs_sun[1],
        obs_sun[2],
        dobs_sundt[0],
        dobs_sundt[1],
        dobs_sundt[2],
        phase_angle * rad2deg,
    )


def add_magnitude(pandain, H, G=0.15, comet=False):
    """The apparent magnitude is calculated for the given H, G parameters using
    the classic HG phase function (the HG12 phase function (Penttilä et al. 2016,
      PSS 123 117) may be added later). If [comet]=True, the H and G are
    interpreted as the M1, k1 values for the comet magnitude formula.

    Parameters
    ----------
    pandain : Pandas dataframe
        Dataframe of observations.

    H : float
        absolute magnitude (H) in the H, G model or M1 (nuclear absolute magnitude)
    G : float, optional
        slope parameter (G; default 0.15) or k1
    comet : bool, default False
        Whether this is a comet or not (determines which magnitude formula is used)

    Returns
    -------
    pandain : Pandas dataframe
        Dataframe of observations modified with calculated source apparent
        magnitude column ("APmag")
    """

    # first, get rho, delta and alpha as ndarrays
    # delta, rho (r) are already in au and don't need converting from kilometres
    #  unlike original Sorcha. alpha is in degrees
    delta = pandain['Range_LTC_au'].values

    rho = pandain['Helio_LTC_au'].values

    alpha = pandain['phase_deg'].values
    H = np.full(alpha.shape, H)
    G = np.full(alpha.shape, G)

    # This code (from sorcha) doesn't give values that match (~0.05) those
    # from Horizons, our primary source of truth.
    # calculate reduced magnitude and contribution from phase function
    # reduced magnitude = H + 2.5log10(f(phi))

    # HGm = HG(H=H * u.mag, G=G)
    # reduced_mag = HGm(alpha * u.deg).value

    # # apparent magnitude equation: see equation 1 in Schwamb et al. 2023
    # pandain['APmag'] = 5.0 * np.log10(delta) + 5.0 * np.log10(rho) + reduced_mag

    if comet is True:
        pandain['APmag'] = H + 5.0 * np.log10(delta) + G * np.log10(rho)
    else:
        # Calculate phase functions. Likely need an alpha>~120 wackiness check somewhere
        phi1 = np.exp(-3.33 * (np.tan(np.radians(alpha) / 2.0)) ** 0.63)
        phi2 = np.exp(-1.87 * (np.tan(np.radians(alpha) / 2.0)) ** 1.22)

        pandain['APmag'] = H + 5.0 * np.log10(delta * rho) - 2.5 * np.log10((1.0 - G) * phi1 + G * phi2)

    return pandain


def add_sky_motion(pandain, motion_units=u.arcsec / u.minute):
    """Adds the combined sky motion and position angle columns to the passed
    pandas DataFrame `pandain`

    Parameters
    ----------
    pandain : Pandas dataframe
        Dataframe of observations.
    motion_units : astropy.units.CompositeUnit, optional
        Units for output rate of motion, by default u.arcsec/u.minute

    Returns
    -------
    pandain : Pandas dataframe
        Dataframe of observations modified with calculated apparent
        rate of motion ("sky_motion", plain floats in `motion_units`) and
        position angle ("sky_motion_PA_deg") columns added.
    """

    sky_motion = np.sqrt(pandain['RARateCosDec_deg_day'].values ** 2 + pandain['DecRate_deg_day'].values ** 2)
    sky_motion *= u.deg / u.day
    # Plain floats: a Quantity stored in the column breaks to_csv(), copy().iterrows() and tolist()
    pandain['sky_motion'] = sky_motion.to_value(motion_units)
    # I doubt this is all that's needed to get the right angle in all cases but we'll see...
    sky_PA = atan2(pandain['RARateCosDec_deg_day'], pandain['DecRate_deg_day'])
    pandain['sky_motion_PA_deg'] = np.degrees(sky_PA)

    return pandain


def build_apco_context(pointing, observatory):
    """
    Wrapper for ``erfa.apco``, used in conversions ICRS <-> AltAz/HADec and ICRS <-> CIRS.

    Parameters
    ----------
    pointing : ``pd.Series`` or ``pd.DataFrame``
        A single row (``pd.Series``) pulled from the pointings_df instance, or the whole
        pointings_df, for which to calculate the astrom values. Pass the whole frame where
        possible: the time scale conversions and IERS lookups cost about 3 ms per call however
        many times they cover, so building one context per row dominates the ephemeris runtime.
    observatory : ``Observatory``
        An observatory

    Returns
    -------
    The ``erfa.apco`` astrom structure: a scalar for a single row, otherwise an array with one
    element per row of ``pointing``.
    """
    lon, lat, height = observatory.to_geodetic()
    obstime = Time(np.asarray(pointing['observationMidpointMJD_TAI'], dtype=float), format='mjd', scale='tai')

    jd1_tt, jd2_tt = get_jd12(obstime, 'tt')
    # Polar motion values (interpolated from IERS data) and TIO locator, s' (`sp`)
    xp, yp = get_polar_motion(obstime)
    sp = erfa.sp00(jd1_tt, jd2_tt)
    # Find the X, Y coordinates of the CIP and the CIO locator, s.
    # x, y, s = get_cip(jd1_tt, jd2_tt)
    # xys00a and xys00b provide the equivalent of get_cip() above namely:
    # - pnm06a or pnm06b: provides the BPN matrix from either IAU 2006/2000A or 2000B
    # - bpn2xy: convert BPN matrix to CIP X,Y coordinates
    # - s06 or s00: CIO locator, s
    # Not sure why astropy rolled its own, maybe it was only added to SOFA/erfa later?
    # We're using the 77 term 2000B nutation over the 1361 term 2000A for speed
    x, y, s = erfa.xys00b(jd1_tt, jd2_tt)
    # Earth rotation angle (modern CIO-based equivalent of GST)
    era = erfa.era00(*get_jd12(obstime, 'ut1'))

    # Earth barycentric position and velocity and heliocentric position
    # XXX TODO can almost certainly get this back out of `pointing` - technically yes
    # but it requires including most of `apco` and `apcs`, minus the part that does the
    # geocenter->observer corrections, in here.
    jd1_tdb, jd2_tdb = get_jd12(obstime, 'tdb')
    earth_pv_heliocentric, earth_pv = erfa.epv00(jd1_tdb, jd2_tdb)
    earth_heliocentric = earth_pv_heliocentric['p']
    # refraction constants
    refa, refb = 0.0, 0.0  # airless apparent (for now) #_refco(frame_or_coord)

    return erfa.apco(
        jd1_tdb,
        jd2_tdb,
        earth_pv,
        earth_heliocentric,
        x,
        y,
        s,
        era,
        lon,
        lat,
        height,
        xp,
        yp,
        sp,
        refa,
        refb,
    )


@_one_at_a_time
def compute_ephemeris(target, observatory, times):
    """
    Compute a topocentric ephemeris for a non-sidereal Target as seen from an Observatory.

    The Target's orbital elements are converted to a barycentric state vector, integrated with
    REBOUND+ASSIST, light-time corrected (sorcha), and transformed to observed Alt/Az/HA with erfa.
    Apparent magnitude and sky motion columns are appended.

    Safe to call from several threads: SPICE and ASSIST are not thread-safe, so only one call runs at a time
    in a process and the others wait (see ``_EPHEMERIS_LOCK``).

    :param target: Target with orbital elements
    :type target: tom_targets.models.Target
    :param observatory: Observatory to compute the ephemeris for
    :type observatory: solsys_code.solsys_code_observatory.models.Observatory
    :param times: Times at which to evaluate the ephemeris; a scalar ``Time`` gives a single row
    :type times: astropy.time.Time
    :return: One row per time. Columns include ``epoch_UTC``, ``RA_deg``, ``Dec_deg``, ``Obs_Az_deg``,
        ``Obs_Alt_deg``, ``Obs_HA_deg``, ``APmag``, ``sky_motion``, ``sky_motion_PA_deg``, ``Helio_LTC_au``,
        ``Range_LTC_au`` and ``phase_deg``. For the geocentre (MPC code 500) ``Obs_Az_deg``, ``Obs_Alt_deg`` and
        ``Obs_HA_deg`` are NaN.

        ``RA_deg``/``Dec_deg`` are astrometric ICRF positions and ``RARateCosDec_deg_day``/``DecRate_deg_day``
        (hence ``sky_motion`` and ``sky_motion_PA_deg``) are rates along the ICRF axes. JPL Horizons instead
        quotes rates along the true equator and equinox of date, whose north is rotated from ICRF north by
        up to about ``20 arcsec * (years since 2000) * sin(RA) / cos(Dec)`` (11.7 arcmin for an object at
        RA 274, Dec -43 in 2026). The total rate is unaffected; its split between RA and Dec, and the
        position angle, change by that angle (0.3% of the motion in that example). Rotate the rates before
        comparing with Horizons or passing them to a telescope that expects of-date tracking rates; see
        ``TestDistantObject2026ED138`` in ``tests/test_ephem_utils.py`` for the rotation.
    :rtype: pandas.DataFrame
    """
    obscode = observatory.obscode
    geocentric = obscode == '500'
    times = times.utc
    if times.isscalar:
        # A scalar assigned to a column of the empty pointings frame below would give no rows at all
        times = times.reshape(1)

    data = convert_target_to_layup(target)

    # Assemble stuff needed for sorcha's version of `integrate_light_time`
    sim, ex = generate_assist_simulations(ephem, data)

    output = StringIO()
    in_memory_csv = writer(output)

    column_names = (
        'ObjID',
        'epoch_UTC',
        'fieldMJD_TAI',
        'fieldJD_TDB',
        'Range_LTC_au',
        'RangeRate_LTC_au_s',
        'Helio_LTC_au',
        'HelioRate_LTC_au',
        'RA_deg',
        'RARateCosDec_deg_day',
        'Dec_deg',
        'DecRate_deg_day',
        'Obj_Sun_x_LTC_au',
        'Obj_Sun_y_LTC_au',
        'Obj_Sun_z_LTC_au',
        'Obj_Sun_vx_LTC_au_s',
        'Obj_Sun_vy_LTC_au_s',
        'Obj_Sun_vz_LTC_au_s',
        'Obs_Sun_x_au',
        'Obs_Sun_y_au',
        'Obs_Sun_z_au',
        'Obs_Sun_vx_au_s',
        'Obs_Sun_vy_au_s',
        'Obs_Sun_vz_au_s',
        'phase_deg',
        'Obs_Az_deg',
        'Obs_Alt_deg',
        'Obs_HA_deg',
    )
    # Every column is a float except the two text ones. Left to infer the types, pandas reads a name such as
    # "00001" (a packed MPC designation) back as the integer 1, and gives an empty table untyped columns.
    # Each column is listed because pandas does not apply a defaultdict's default to an empty table.
    column_types = dict.fromkeys(column_names, float) | {'ObjID': str, 'epoch_UTC': str}
    in_memory_csv.writerow(column_names)

    # Make equivalent `pointings_df`
    pointings_df = pd.DataFrame()
    pointings_df['epoch_UTC'] = times
    pointings_df['fieldJD_TDB'] = times.tdb.jd
    pointings_df['observationMidpointMJD_TAI'] = times.tai.mjd

    # Create ET for SPICE
    et = (pointings_df['fieldJD_TDB'] - spice.j2000()) * SEC_PER_DAY

    # create empty arrays for observatory position and velocity to be filled in
    r_obs = np.empty((len(pointings_df), 3))
    v_obs = np.empty((len(pointings_df), 3))

    # SSB->observatory position and velocity vectors
    for idx, et_i in enumerate(et):
        r_obs[idx], v_obs[idx] = barycentricObservatoryRates(et_i, obscode, observatories=observatories)

    r_obs /= AU_KM  # convert to au
    v_obs *= SEC_PER_DAY / AU_KM  # convert to au/day

    pointings_df['r_obs_x'] = r_obs[:, 0]
    pointings_df['r_obs_y'] = r_obs[:, 1]
    pointings_df['r_obs_z'] = r_obs[:, 2]
    pointings_df['v_obs_x'] = v_obs[:, 0]
    pointings_df['v_obs_y'] = v_obs[:, 1]
    pointings_df['v_obs_z'] = v_obs[:, 2]

    # create empty arrays for sun position and velocity to be filled in
    r_sun = np.empty((len(pointings_df), 3))
    v_sun = np.empty((len(pointings_df), 3))
    time_offsets = pointings_df['fieldJD_TDB'] - ephem.jd_ref
    for idx, time_offset_i in enumerate(time_offsets):
        sun = ephem.get_particle('Sun', time_offset_i)
        r_sun[idx] = np.array((sun.x, sun.y, sun.z))
        v_sun[idx] = np.array((sun.vx, sun.vy, sun.vz))

    pointings_df['r_sun_x'] = r_sun[:, 0]
    pointings_df['r_sun_y'] = r_sun[:, 1]
    pointings_df['r_sun_z'] = r_sun[:, 2]
    pointings_df['v_sun_x'] = v_sun[:, 0]
    pointings_df['v_sun_y'] = v_sun[:, 1]
    pointings_df['v_sun_z'] = v_sun[:, 2]

    # Astrometric contexts for the ICRS -> observed transform (undefined for the geocentre)
    astroms = None if geocentric else build_apco_context(pointings_df, observatory)

    # Generate ephemeris
    for row, (_, pointing) in enumerate(pointings_df.iterrows()):
        mjd_tai = float(pointing['observationMidpointMJD_TAI'])
        r_obs = get_vec(pointing, 'r_obs')
        ephem_geom_params = EphemerisGeometryParameters()
        ephem_geom_params.obj_id = target.name
        ephem_geom_params.mjd_tai = mjd_tai
        (
            ephem_geom_params.rho,
            ephem_geom_params.rho_mag,
            ltt,
            ephem_geom_params.r_ast,
            ephem_geom_params.v_ast,
        ) = integrate_light_time(sim, ex, pointing['fieldJD_TDB'] - ephem.jd_ref, r_obs, lt0=0.01)
        ephem_geom_params.rho_hat = ephem_geom_params.rho / ephem_geom_params.rho_mag

        out_tuple = calculate_rates_and_geometry(pointing, ephem_geom_params)
        if geocentric:
            # Az, Alt and HA are undefined for the geocentre
            out_tuple = out_tuple + (np.nan, np.nan, np.nan)
        else:
            # Transform from ICRS RA, Dec -> observed Alt, Az, HA
            astrom = astroms[row]
            # Transform to CIRS (can easily transform further to apparent RA, Dec if needed)
            cirs_ra, cirs_dec = erfa.atciqz(np.radians(out_tuple[8]), np.radians(out_tuple[10]), astrom)
            # Transform from CIRS->observed
            obs_az, obs_zd, obs_ha, obs_dec, obs_ra = erfa.atioq(cirs_ra, cirs_dec, astrom)
            # Convert zenith distance to altitude (in degrees)
            obs_alt = np.degrees(PI_OVER_2 - obs_zd)
            out_tuple = out_tuple + (np.degrees(obs_az), obs_alt, np.degrees(obs_ha))

        in_memory_csv.writerow(out_tuple)
    output.seek(0)
    predictions = pd.read_csv(output, dtype=column_types)
    # Add magnitude column
    # Zero is a real value for both (G = 0.0 for (1580) Betulia), so only a missing one gets the default
    H = target.abs_mag if target.abs_mag is not None else 22.0
    G = target.slope if target.slope is not None else 0.15
    comet = target.scheme == 'MPC_COMET'
    predictions = add_magnitude(predictions, H, G, comet)
    # Add sky motion rate column
    predictions = add_sky_motion(predictions)
    return predictions


def get_nonsidereal_visibility(target, sites, start_time, end_time, interval, airmass_limit=None):
    """
    Sample the airmass of a non-sidereal Target from each site between ``start_time`` and ``end_time``.

    Non-sidereal counterpart of ``tom_observations.utils.get_sidereal_visibility``. Each site's entry starts
    with the same ``(datetimes, airmasses)`` pair and adds the per-sample margins that let
    ``solsys_code.visibility.visibility_windows`` interpolate the window edges.
    A sample is ``None`` when the target is below the horizon, at or above ``airmass_limit`` or the Sun is
    above -18 degrees (see ``solsys_code.visibility.airmass_samples``).

    :param target: Target with orbital elements
    :type target: tom_targets.models.Target
    :param sites: Observatories to sample from, keyed by the site name to report
    :type sites: dict[str, solsys_code.solsys_code_observatory.models.Observatory]
    :param start_time: Start of the window (UTC)
    :type start_time: datetime
    :param end_time: End of the window (UTC)
    :type end_time: datetime
    :param interval: Sampling interval in minutes
    :type interval: int
    :param airmass_limit: Maximum acceptable airmass, at least 1; ``None`` means 10 and 99 or more means no
        limit, i.e. anything above the horizon
    :type airmass_limit: float
    :return: ``{site: (datetimes, airmasses, margins)}`` with one entry per site and one sample per time;
        ``margins`` holds a ``(target clearance, Sun clearance)`` pair in degrees per sample (see
        ``solsys_code.visibility.observability_margins``)
    :rtype: dict
    """
    if end_time < start_time:
        raise ValueError('Start must be before end')

    # The grid is built from datetimes: stepping a Time in SI seconds lands inside any leap second in the
    # range, which datetime cannot represent, and its float arithmetic can lose the last sample
    start, end = (time.astimezone(UTC).replace(tzinfo=None) if time.tzinfo else time for time in (start_time, end_time))
    step = timedelta(minutes=interval)
    datetimes = [start + i * step for i in range((end - start) // step + 1)]
    times = Time(datetimes)
    sun = get_sun(times)

    visibility = {}
    for site, observatory in sites.items():
        location = EarthLocation.from_geodetic(
            lon=observatory.lon * u.deg, lat=observatory.lat * u.deg, height=observatory.altitude * u.m
        )
        sun_alt = sun.transform_to(AltAz(obstime=times, location=location)).alt.deg
        predictions = compute_ephemeris(target, observatory, times)
        target_alt = predictions['Obs_Alt_deg']
        visibility[site] = (
            np.array(datetimes),
            airmass_samples(target_alt, sun_alt, airmass_limit),
            observability_margins(target_alt, sun_alt, airmass_limit),
        )
    return visibility
