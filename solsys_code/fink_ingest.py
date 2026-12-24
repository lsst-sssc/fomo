"""Store what a Rubin solar system alert from Fink says about an object that an alert filter has matched.

For a matching alert the object becomes a target if FOMO does not hold it already, and gains a record of having
come through Fink, membership of each matching filter's target list, its Earth MOID and the detection as a
photometry point. A target FOMO already held keeps its orbit: the alert carries the MPC's, and FOMO prefers the
fit it already has.

Nothing is stored for an object merely because FOMO holds it. It has to match a filter, which for a target of
no other distinction means being in a list that a filter watches.
"""

import datetime
import logging
import math
from typing import NamedTuple

from astropy.time import Time
from django.db import transaction
from django.db.models import Q
from tom_dataproducts.models import PhotometryReducedDatum
from tom_targets.models import Target, TargetExtra, TargetName

from solsys_code.fink_sso_filters import (
    alert_designations,
    earth_moid,
    filter_matches,
    is_comet,
    lookup_earth_moid,
    primary_designation,
)
from solsys_code.models import AlertFilter, TargetIngestion

logger = logging.getLogger(__name__)

# Not 'Fink': TOM's "Check for new data" sends a target to the data service named after its photometry's source,
# and tom_fink's ZTF data service is named 'Fink'
SOURCE_NAME = 'Fink/LSST'
TELESCOPE = 'Rubin'
INSTRUMENT = 'LSSTCam'
MOID_EXTRA = 'earth_moid'
AB_MAG_OF_1_NJY = 31.4


class Ingested(NamedTuple):
    """What `ingest_alert` did with a matching alert: its target, whether it made it, and the filters matched."""

    target: Target
    created: bool
    filter_names: tuple


def load_filters():
    """Return the enabled alert filters, leaving out and reporting any that cannot be used.

    The admin refuses a filter whose constraints cannot be read or that sets no condition. One written some other
    way is left out here, because the first would fail on every alert and the second would match every alert.
    """
    usable = []
    for alert_filter in AlertFilter.objects.filter(enabled=True):
        try:
            has_condition = alert_filter.has_condition()
        except ValueError as e:
            logger.error('Leaving out alert filter "%s": %s', alert_filter.name, e)
            continue
        if not has_condition:
            logger.error('Leaving out alert filter "%s": it sets no condition', alert_filter.name)
            continue
        usable.append(alert_filter)
    return usable


def find_target(alert):
    """Return the target FOMO holds under any of the alert's names for its object, or None."""
    names = alert_designations(alert)
    return Target.objects.filter(Q(name__in=names) | Q(aliases__name__in=names)).order_by('pk').first()


def create_target(alert):
    """Create a non-sidereal target from the MPC orbit in the alert, with the object's other names as aliases."""
    orbit = alert['mpc_orbits']
    name = primary_designation(alert)
    target = Target.objects.create(
        name=name,
        type=Target.NON_SIDEREAL,
        scheme='MPC_COMET' if is_comet(alert) else 'MPC_MINOR_PLANET',
        epoch_of_elements=orbit.get('epoch_mjd'),
        semimajor_axis=orbit.get('a'),
        perihdist=orbit.get('q'),
        eccentricity=orbit.get('e'),
        inclination=orbit.get('i'),
        lng_asc_node=orbit.get('node'),
        arg_of_perihelion=orbit.get('argperi'),
        mean_anomaly=orbit.get('mean_anomaly'),
        mean_daily_motion=orbit.get('mean_motion'),
        epoch_of_perihelion=orbit.get('peri_time'),
        abs_mag=orbit.get('h'),
        slope=orbit.get('g'),
    )
    for alias in sorted(alert_designations(alert) - {name}):
        TargetName.objects.create(target=target, name=alias)
    return target


def store_moid(target, moid):
    """Record the object's Earth MOID in au on the target, if it has one."""
    if moid is None:
        return
    extra, created = TargetExtra.objects.get_or_create(target=target, key=MOID_EXTRA, defaults={'value': moid})
    if not created and extra.float_value != moid:
        extra.value = moid
        extra.save()


def _finite(values):
    """Leave out what a JSON field cannot hold: missing values, NaN and infinities."""
    return {key: value for key, value in values.items() if isinstance(value, int | float) and math.isfinite(value)}


def store_photometry(target, alert):
    """Store the alert's detection as a photometry point, once.

    Nothing is stored for a detection with no positive flux, which has no magnitude.
    """
    source = alert.get('diaSource') or {}
    flux, flux_err, mjd_tai = source.get('psfFlux'), source.get('psfFluxErr'), source.get('midpointMjdTai')
    if flux is None or mjd_tai is None or not math.isfinite(flux) or flux <= 0:
        return
    solar_system = alert.get('ssSource') or {}
    error = 2.5 / math.log(10) * flux_err / flux if flux_err is not None and math.isfinite(flux_err) else None
    phot_datum, created = PhotometryReducedDatum.objects.get_or_create(
        target=target,
        source_name=SOURCE_NAME,
        source_location=str(alert['diaSourceId']),
        defaults={
            'timestamp': Time(mjd_tai, format='mjd', scale='tai').utc.to_datetime(timezone=datetime.UTC),
            'brightness': AB_MAG_OF_1_NJY - 2.5 * math.log10(flux),
            'brightness_error': error,
            'unit': 'AB mag',
            'bandpass': source.get('band') or '',
            'exposure_time': source.get('exposureTime'),
            'telescope': TELESCOPE,
            'instrument': INSTRUMENT,
            'value': _finite(
                {
                    'psf_flux_njy': flux,
                    'psf_flux_err_njy': flux_err,
                    'snr': source.get('snr'),
                    'reliability': source.get('reliability'),
                    'extendedness': source.get('extendedness'),
                    'trail_length': source.get('trailLength'),
                    'phase_angle': solar_system.get('phaseAngle'),
                    'topo_range': solar_system.get('topoRange'),
                    'helio_range': solar_system.get('helioRange'),
                    'eph_offset': solar_system.get('ephOffset'),
                }
            ),
        },
    )
    return phot_datum


def ingest_alert(alert, alert_filters):
    """Store the alert against its object's target if any of ``alert_filters`` matches it.

    Parameters
    ----------
    alert : dict
        A decoded alert from Fink's ``fink_is_solar_system_lsst`` topic.
    alert_filters : list of AlertFilter
        The filters to try; see `load_filters`.

    Returns
    -------
    Ingested or None
        The target the alert was stored against, whether this call created it, and the names of the filters
        that matched; or None if the alert matched no filter or could not be stored.
    """
    matched = [f for f in alert_filters if filter_matches(f, alert, lookup_earth_moid)]
    if not matched:
        return None
    # Asked before the transaction opens: JPL can take many seconds, and the database's write lock must not be
    # held while it does. A filter that needed the MOID has already asked, so this is then answered from the cache.
    moid = earth_moid(alert, lookup_earth_moid)
    with transaction.atomic():
        target = find_target(alert)
        created = target is None
        if created:
            if not alert.get('mpc_orbits'):
                logger.warning('No orbit in the alert to make a target of %s from', primary_designation(alert))
                return None
            target = create_target(alert)
        TargetIngestion.objects.get_or_create(
            target=target,
            source=TargetIngestion.Source.FINK,
            survey=TargetIngestion.Survey.RUBIN,
            defaults={'alert_filter': matched[0], 'created_target': created},
        )
        for alert_filter in matched:
            alert_filter.get_target_list().targets.add(target)
        store_moid(target, moid)
        store_photometry(target, alert)
    return Ingested(target, created, tuple(alert_filter.name for alert_filter in matched))
