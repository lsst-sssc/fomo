import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import erfa
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import ICRS, TETE, SkyCoord
from astropy.time import Time
from django.test import SimpleTestCase, TestCase, tag
from numpy.testing import assert_almost_equal, assert_array_almost_equal, assert_array_equal
from tom_targets.models import Target

# Import module to test
from solsys_code.ephem_utils import (
    add_magnitude,
    add_sky_motion,
    build_apco_context,
    compute_ephemeris,
    convert_target_to_layup,
    get_nonsidereal_visibility,
)
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.visibility import visibility_windows

MJD_TO_JD_CONVERSION = 2400000.5
JD2000 = 2451545.0  # Reference epoch
CR = 299792.458  # speed of light in km/s


class TestConvertTargetToLayup(TestCase):
    def setUp(self) -> None:
        epochJD_TDB = 2457545.5
        target_params = {
            'name': 'Fake Rock',  # actually (3666) Holman
            'type': Target.NON_SIDEREAL,
            'scheme': 'MPC_COMET',
            'eccentricity': 0.1273098035049758,
            'perihdist': 2.719440725596252,
            'inclination': 2.363582123773087,
            'lng_asc_node': 120.3869311659506,
            'arg_of_perihelion': 55.06308037812056,
            'epoch_of_perihelion': 57934.05265870551,
            'epoch_of_elements': epochJD_TDB - MJD_TO_JD_CONVERSION,
        }
        self.target, created = Target.objects.get_or_create(**target_params)

        # barycentric cartesian (equatorial) - these are the reference values for comparison
        x_bary_eq = -7.195156074800051e-02
        y_bary_eq = 2.800941663957977e00
        z_bary_eq = 1.148299189842545e00
        vx_bary_eq = -9.914826873812788e-03
        vy_bary_eq = -1.508913222991139e-03
        vz_bary_eq = -2.356455160257992e-04
        self.bary_vec = np.array([x_bary_eq, y_bary_eq, z_bary_eq, vx_bary_eq, vy_bary_eq, vz_bary_eq])
        # Sun's position at epochJD_TDB (from Horizons Vector Table with
        # Target Body: 10 (Sun), Coord Center: @0 (SSB))
        Sun = namedtuple('Sun', 'x y z vx vy vz')
        sun_epoch = Sun(
            x=3.743893517879733e-03,
            y=2.355922092887896e-03,
            z=8.440770737482685e-04,
            vx=-7.096646739414067e-07,
            vy=6.421467712437571e-06,
            vz=2.788964122162865e-06,
        )
        self.sun_dict = {epochJD_TDB: sun_epoch}

    def test_provided_sun_dict(self):
        converted = convert_target_to_layup(self.target, self.sun_dict)
        for name, j in zip(converted.dtype.names[2:8], range(6), strict=False):
            assert_almost_equal(converted[name], self.bary_vec[j], 8)

    @tag('spiceypy')
    def test_sun_ephemeris(self):
        """test conversion with in-place Sun position determination
        This tests needs SPICE kernels available (TBD but at least:
        * naif0012.tls (leap second kernel)
        * de440s.bsp (Short version of DE440 ephemeris)
        )"""

        converted = convert_target_to_layup(self.target)
        for name, j in zip(converted.dtype.names[2:8], range(6), strict=False):
            assert_almost_equal(converted[name], self.bary_vec[j], 8)


class TestAddMagnitude(SimpleTestCase):
    def test_asteroid_no_default_G(self):
        expected_mags = [17.052, 16.838]

        # Values for (1627) Ivar from K92 calculated by JPL Horizons on 2025-08-25
        # using  soln ref.= JPL#1496
        obs_df = pd.DataFrame(
            {
                'epoch_UTC': ['2025-08-21 00:00:00', '2025-09-09 00:00:00'],
                'Range_LTC_au': np.array([2.068039560205, 1.982726563532]),
                'Helio_LTC_au': np.array([3.010816010789, 2.969972029686]),
                'phase_deg': np.array([8.4394, 4.7247]),
            }
        )

        obs_df = add_magnitude(obs_df, 12.79, 0.6)
        self.assertIn('APmag', obs_df.columns)
        assert_almost_equal(expected_mags, obs_df['APmag'], 3)

    def test_asteroid_default_G(self):
        expected_mags = [23.612, 24.047]

        # Values for 2025 ME74 from X05 calculated by JPL Horizons on 2025-08-25
        # using  soln ref.= JPL#16
        obs_df = pd.DataFrame(
            {
                'epoch_UTC': ['2025-05-01 00:00:00', '2025-05-11 00:00:00'],
                'Range_LTC_au': np.array([1.339060408365, 1.352758415830]),
                'Helio_LTC_au': np.array([0.395257884579, 0.446185902680]),
                'phase_deg': np.array([28.0414, 33.2737]),
            }
        )

        obs_df = add_magnitude(obs_df, 23.75)
        self.assertIn('APmag', obs_df.columns)
        assert_almost_equal(expected_mags, obs_df['APmag'], 3)

    def test_comet(self):
        expected_mags = [21.136, 21.089]

        # Values for C/2023 RS61 from F65 calculated by JPL Horizons on 2025-08-26
        # using  soln ref.= JPL#14
        obs_df = pd.DataFrame(
            {
                'epoch_UTC': ['2025-08-26 00:00:00', '2025-09-05 00:00:00'],
                'Helio_LTC_au': np.array([8.953438259855, 8.939216740294]),
                'Range_LTC_au': np.array([8.79141206043956, 8.62613767932531]),
                'phase_deg': np.array([6.4482, 6.2598]),
            }
        )

        obs_df = add_magnitude(obs_df, 8.8, 8.0, comet=True)
        self.assertIn('APmag', obs_df.columns)
        assert_almost_equal(expected_mags, obs_df['APmag'], 3)


class TestAddSkyMotion(SimpleTestCase):
    def setUp(self) -> None:
        # Define various rate units to simplify things
        self.jpl = u.arcsec / u.hour
        self.sorcha = u.deg / u.day
        self.fomo = u.arcsec / u.min

        return super().setUp()

    def test_default_units(self):
        expected_rate = [1.2440149, 1.3341748]
        expected_pa = [110.94500, 111.53031]

        obs_df = pd.DataFrame(
            {
                'RARateCosDec_deg_day': (([69.70892, 74.46485] * self.jpl).to(self.sorcha)),
                'DecRate_deg_day': (([-26.6820, -29.3780] * self.jpl).to(self.sorcha)),
            }
        )

        obs_df = add_sky_motion(obs_df)

        self.assertIn('sky_motion', obs_df.columns)
        self.assertIn('sky_motion_PA_deg', obs_df.columns)
        assert_almost_equal(expected_rate, obs_df['sky_motion'], 6)
        assert_almost_equal(expected_pa, obs_df['sky_motion_PA_deg'], 6)

    def test_jpl_units(self):
        expected_rate = [1.2440149 * 60, 1.3341748 * 60]
        expected_pa = [110.94500, 111.53031]

        obs_df = pd.DataFrame(
            {
                'RARateCosDec_deg_day': (([69.70892, 74.46485] * self.jpl).to(self.sorcha)),
                'DecRate_deg_day': (([-26.6820, -29.3780] * self.jpl).to(self.sorcha)),
            }
        )

        obs_df = add_sky_motion(obs_df, self.jpl)

        self.assertIn('sky_motion', obs_df.columns)
        self.assertIn('sky_motion_PA_deg', obs_df.columns)
        assert_almost_equal(expected_rate, obs_df['sky_motion'], 5)
        assert_almost_equal(expected_pa, obs_df['sky_motion_PA_deg'], 6)

    def test_sky_motion_is_a_column_of_plain_floats(self):
        # An astropy Quantity stored in the column breaks ordinary DataFrame operations
        obs_df = pd.DataFrame(
            {
                'RARateCosDec_deg_day': (([69.70892, 74.46485] * self.jpl).to(self.sorcha)).value,
                'DecRate_deg_day': (([-26.6820, -29.3780] * self.jpl).to(self.sorcha)).value,
            }
        )

        obs_df = add_sky_motion(obs_df)

        self.assertNotIsInstance(obs_df['sky_motion'].values, u.Quantity)
        assert_almost_equal(obs_df['sky_motion'].tolist(), [1.2440149, 1.3341748], 6)
        rows = [row for _, row in obs_df.copy().iterrows()]
        self.assertAlmostEqual(rows[1]['sky_motion'], 1.3341748, places=6)
        round_trip = pd.read_csv(StringIO(obs_df.to_csv(index=False)))
        assert_almost_equal(round_trip['sky_motion'], [1.2440149, 1.3341748], 6)


class TestBuildAPCOContext(TestCase):
    def setUp(self):
        self.test_observatory, created = Observatory.objects.get_or_create(
            obscode='K93',
            name='Sutherland-LCO Dome C',
            lat=-32.380667412,
            lon=+20.81011,
            altitude=1808.33,
        )
        # East +ve longitude and latitude (radians)
        self.elong = np.radians(self.test_observatory.lon)
        self.phi = np.radians(self.test_observatory.lat)
        self.t = Time(2460806.5, format='jd', scale='tdb')
        pointing_df = pd.DataFrame(
            {
                'FieldID': [848],
                'observationMidpointMJD_TAI': self.t.tai.mjd,
            }
        )
        self.test_pointing = pointing_df.iloc[0]
        # Values from JPL Horizons (Observer barycentric position (AU) & velocity (km/s), heliocentric position)
        self.jplh_opb = np.array([-0.6510291307158590, -0.7169649592007841, -0.3106161232372137])
        self.jplh_ovb = np.array([2.278186862894084e01, -1.772608691513609e01, -7.623840806832071e00])
        self.jplh_eph = np.array([-0.6462284900804688, -0.7120159592468899, -0.3086406400831245])
        # Values from erfa.epv00
        self.erfa_epb = np.array([-0.6510155687487159, -0.7169309490408324, -0.3105933888770286])
        # Difference is ~100km or  0.0000006684587122 au) mostly in X

        # Values from test_observatory above, passed through erfa.pvtob, rotated by BPN matrix from
        # erfa.c2ixys/erfa.xys00b
        self.obs_pos = np.array([-1.2840145962839264e-05, -3.3708560834745510e-05, -2.2675569329249562e-05])

        # Observer position barycentric and heliocentric from erfa.apco13
        self.erfa_opb = np.array([-0.6510284090924512, -0.7169646574464681, -0.3106160643791047])
        self.erfa_oph = np.array([-0.6399007072710181, -0.7050634136553813, -0.3056348598551406])

        # Polar motion values "rotated to local meridian" (not sure how this is derived)
        # values from IERS-B columns of https://datacenter.iers.org/data/latestVersion/finals.all.iau2000.txt
        self.xpl = -2.9954710682224965e-07  # originally np.radians(0.095486/3600.0)
        self.ypl = np.radians(0.425156 / 3600.0)
        # Form bpn (Bias-Precession-Nutation matrix) from CIP (X, Y) and CIO locator
        # This is CIO-based so the terms in bpn[0][1] and bpn[1][0] are several orders of magnitude bigger
        # than those in classical equinox-based BPN matrix. So can't just call erfa.pnm00b.
        X, Y, s = erfa.xys06a(self.t.tt.jd1, self.t.tt.jd2)
        self.bpn = erfa.c2ixys(X, Y, s)
        self.field_names = (
            'pmt',
            'eb',
            'eh',
            'em',
            'v',
            'bm1',
            'bpn',
            'along',
            'phi',  # not initialized/used in apco
            'xpl',
            'ypl',
            'sphi',
            'cphi',
            'diurab',
            'eral',
            'refa',
            'refb',
        )

        return super().setUp()

    def test1(self):
        obs_sun_dist, obs_sun_vec = erfa.pn(self.jplh_eph + self.obs_pos)
        v_vec = self.jplh_ovb / CR
        v = np.linalg.norm(v_vec)
        expected_context = np.array(
            (
                (self.t.tdb.jd - JD2000) / 365.25,  # pmt (for proper motions)
                self.jplh_opb,  # eb, Observer-SSB position vector
                obs_sun_vec,  # eh, Observer-Sun position vector
                obs_sun_dist,  # em, Observer-Sun distance
                v_vec,  # v(elocity)
                1 - (v**2),  # bm1, Lorentz factor
                self.bpn,  # bpn (Bias-Precession-Nutation matrix)
                self.elong,
                0.0,
                self.xpl,  # xpl, ypl, polar motion
                self.ypl,
                np.sin(self.phi),  # sphi, cphi (sin/cos(phi))
                np.cos(self.phi),
                0.0,
                erfa.era00(self.t.ut1.jd1, self.t.ut1.jd2) + self.elong - 2 * np.pi,
                0.0,  # refa, refb, refraction constants
                -0.0,
            ),
            dtype=[
                ('pmt', '<f8'),
                ('eb', '<f8', (3,)),
                ('eh', '<f8', (3,)),
                ('em', '<f8'),
                ('v', '<f8', (3,)),
                ('bm1', '<f8'),
                ('bpn', '<f8', (3, 3)),
                ('along', '<f8'),
                ('phi', '<f8'),
                ('xpl', '<f8'),
                ('ypl', '<f8'),
                ('sphi', '<f8'),
                ('cphi', '<f8'),
                ('diurab', '<f8'),
                ('eral', '<f8'),
                ('refa', '<f8'),
                ('refb', '<f8'),
            ],
        )

        context = build_apco_context(self.test_pointing, self.test_observatory)
        np.set_printoptions(precision=16, floatmode='fixed')
        for field in self.field_names:
            precision = 7
            if field in ['eb', 'eh']:
                # Lower precision of Earth's barycentric and heliocentric position since the JPL Horizons-derived
                # values don't match the erfa/VSOP2000 derived ones. This got worse with DE440/441 in 2021 which
                # includes KBOs, which weren't in previous DE's, which shifts the Sol. Sys. barycenter by ~100km
                # (which is ~0.67e-6 or 0.0000006684587122 au)
                precision = 6
            assert_array_almost_equal(
                expected_context[field], context[field], decimal=precision, err_msg=f'Failure on field {field}'
            )


class TestGetNonsiderealVisibility(TestCase):
    def setUp(self):
        self.cpt, created = Observatory.objects.get_or_create(
            obscode='K93',
            name='Sutherland-LCO Dome C',
            lat=-32.380667412,
            lon=+20.81011,
            altitude=1808.33,
        )
        self.target, created = Target.objects.get_or_create(
            name='33933',
            type='NON_SIDEREAL',
            permissions='PUBLIC',
            scheme='MPC_MINOR_PLANET',
            epoch_of_elements=61000.0,
            mean_anomaly=342.8987983972185,
            arg_of_perihelion=197.2440098291647,
            eccentricity=0.21317079351206,
            lng_asc_node=55.4085914553028,
            inclination=1.0791909799414,
            semimajor_axis=2.186745866749343,
            epoch_of_perihelion=59874.98228566302,
            perihdist=1.72059551512517,
            abs_mag=14.89,
            slope=0.15,
        )
        self.start = datetime(2025, 5, 10)
        self.end = datetime(2025, 5, 11)

    def test_output_shape_matches_sidereal_visibility(self):
        visibility = get_nonsidereal_visibility(self.target, {'CPT': self.cpt}, self.start, self.end, 60)

        self.assertEqual(list(visibility.keys()), ['CPT'])
        times, airmasses, margins = visibility['CPT']
        self.assertEqual(len(times), 25)
        self.assertEqual(len(airmasses), 25)
        self.assertEqual(len(margins), 25)
        # A sample is observable exactly where its clearances from both limits are positive
        self.assertEqual([airmass is not None for airmass in airmasses], [min(margin) > 0 for margin in margins])
        self.assertEqual(times[0], self.start)
        self.assertEqual(times[-1], self.end)

    def test_target_only_visible_in_evening_from_cpt(self):
        # (33933) sets a few hours after the Sun in May 2025; from K93 it is only above the horizon
        # after astronomical twilight between 18:00 and 20:00 UTC on 2025-05-10.
        times, airmasses, _ = get_nonsidereal_visibility(self.target, {'CPT': self.cpt}, self.start, self.end, 60)[
            'CPT'
        ]

        valid = {time.hour: airmass for time, airmass in zip(times, airmasses, strict=True) if airmass is not None}
        self.assertEqual(sorted(valid), [18, 19, 20])
        self.assertAlmostEqual(valid[18], 2.02, places=2)
        self.assertAlmostEqual(valid[19], 2.75, places=2)
        self.assertAlmostEqual(valid[20], 5.11, places=2)

    def test_airmass_limit(self):
        times, airmasses, _ = get_nonsidereal_visibility(
            self.target, {'CPT': self.cpt}, self.start, self.end, 60, airmass_limit=3.0
        )['CPT']

        valid_hours = [time.hour for time, airmass in zip(times, airmasses, strict=True) if airmass is not None]
        self.assertEqual(valid_hours, [18, 19])

    def test_end_before_start_raises(self):
        with self.assertRaises(ValueError):
            get_nonsidereal_visibility(self.target, {'CPT': self.cpt}, self.end, self.start, 60)

    def test_part_day_range_includes_the_end_sample(self):
        for start, end, n_samples in [
            (datetime(2025, 5, 10, 12), datetime(2025, 5, 11, 2), 57),
            (datetime(2025, 5, 10, 18), datetime(2025, 5, 10, 19), 5),
        ]:
            with self.subTest(start=start, end=end):
                times, airmasses, margins = get_nonsidereal_visibility(self.target, {'CPT': self.cpt}, start, end, 15)[
                    'CPT'
                ]
                self.assertEqual(len(times), n_samples)
                self.assertEqual(len(airmasses), n_samples)
                self.assertEqual(len(margins), n_samples)
                self.assertEqual(times[-1], end)

    def test_end_not_on_the_sample_grid(self):
        times, _, _ = get_nonsidereal_visibility(
            self.target, {'CPT': self.cpt}, datetime(2025, 5, 10, 18), datetime(2025, 5, 10, 18, 50), 15
        )['CPT']

        self.assertEqual(len(times), 4)
        self.assertEqual(times[-1], datetime(2025, 5, 10, 18, 45))

    def test_range_across_a_leap_second(self):
        # A leap second was inserted at the end of 2016-12-31
        times, airmasses, _ = get_nonsidereal_visibility(
            self.target, {'CPT': self.cpt}, datetime(2016, 12, 31), datetime(2017, 1, 1), 60
        )['CPT']

        self.assertEqual(len(times), 25)
        self.assertEqual(len(airmasses), 25)
        self.assertEqual(times[-2], datetime(2016, 12, 31, 23))
        self.assertEqual(times[-1], datetime(2017, 1, 1))

    def test_aware_datetimes_give_naive_utc_times(self):
        two_hours_east = timezone(timedelta(hours=2))
        times, _, _ = get_nonsidereal_visibility(
            self.target,
            {'CPT': self.cpt},
            datetime(2025, 5, 10, 2, tzinfo=two_hours_east),
            datetime(2025, 5, 11, 2, tzinfo=two_hours_east),
            60,
        )['CPT']

        self.assertEqual(len(times), 25)
        self.assertEqual(times[0], self.start)
        self.assertEqual(times[-1], self.end)


class TestComputeEphemerisFromThreads(SimpleTestCase):
    """
    CSPICE and the shared ASSIST ephemeris are not thread-safe: overlapping calculations gave spurious SPICE
    errors and aborted the process, so ``compute_ephemeris`` must run one at a time within a process.
    """

    def setUp(self):
        # Unsaved instances: the calculation does not touch the database, which worker threads could not share
        self.cpt = Observatory(
            obscode='K93', name='Sutherland-LCO Dome C', lat=-32.380667412, lon=20.81011, altitude=1808.33
        )
        self.target = Target(
            name='33933',
            type='NON_SIDEREAL',
            scheme='MPC_MINOR_PLANET',
            epoch_of_elements=61000.0,
            mean_anomaly=342.8987983972185,
            arg_of_perihelion=197.2440098291647,
            eccentricity=0.21317079351206,
            lng_asc_node=55.4085914553028,
            inclination=1.0791909799414,
            semimajor_axis=2.186745866749343,
            epoch_of_perihelion=59874.98228566302,
            perihdist=1.72059551512517,
            abs_mag=14.89,
            slope=0.15,
        )
        self.times = Time(datetime(2025, 5, 10)) + np.arange(96) * 15 * u.min

    def test_calls_from_several_threads_do_not_overlap(self):
        # The probe stands in for the first SPICE-using step and stops the calculation there, so that this
        # test fails cleanly, without touching SPICE from two threads, if the calls are ever let through together
        class ProbedError(Exception):
            pass

        counter = threading.Lock()
        running = most_at_once = 0

        def probe(target):
            nonlocal running, most_at_once
            with counter:
                running += 1
                most_at_once = max(most_at_once, running)
            time.sleep(0.1)
            with counter:
                running -= 1
            raise ProbedError

        with patch('solsys_code.ephem_utils.convert_target_to_layup', side_effect=probe):
            with ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(compute_ephemeris, self.target, self.cpt, self.times) for _ in range(4)]

        for future in futures:
            self.assertIsInstance(future.exception(), ProbedError)
        self.assertEqual(most_at_once, 1)

    def test_results_from_several_threads_match_a_serial_run(self):
        expected = compute_ephemeris(self.target, self.cpt, self.times)

        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(compute_ephemeris, self.target, self.cpt, self.times) for _ in range(8)]

        for future in futures:
            predictions = future.result()
            for column in ('RA_deg', 'Dec_deg', 'Obs_Alt_deg', 'Obs_Az_deg', 'APmag'):
                assert_array_equal(predictions[column], expected[column])


class TestComputeEphemerisMagnitude(SimpleTestCase):
    def setUp(self):
        self.cpt = Observatory(
            obscode='K93', name='Sutherland-LCO Dome C', lat=-32.380667412, lon=20.81011, altitude=1808.33
        )
        self.times = Time(datetime(2025, 5, 10)) + np.arange(2) * 12 * u.h

    def ephemeris(self, abs_mag, slope):
        target = Target(
            name='33933',
            type='NON_SIDEREAL',
            scheme='MPC_MINOR_PLANET',
            epoch_of_elements=61000.0,
            mean_anomaly=342.8987983972185,
            arg_of_perihelion=197.2440098291647,
            eccentricity=0.21317079351206,
            lng_asc_node=55.4085914553028,
            inclination=1.0791909799414,
            semimajor_axis=2.186745866749343,
            epoch_of_perihelion=59874.98228566302,
            perihdist=1.72059551512517,
            abs_mag=abs_mag,
            slope=slope,
        )
        return compute_ephemeris(target, self.cpt, self.times)

    def test_zero_slope_is_used(self):
        # G = 0.0 is a real value, e.g. for (1580) Betulia, and must not be replaced by the default of 0.15
        predictions = self.ephemeris(14.89, 0.0)
        geometry = pd.DataFrame(
            {column: predictions[column].to_numpy() for column in ('Range_LTC_au', 'Helio_LTC_au', 'phase_deg')}
        )

        assert_almost_equal(predictions['APmag'].to_numpy(), add_magnitude(geometry, 14.89, 0.0)['APmag'].to_numpy(), 6)
        default_slope = self.ephemeris(14.89, 0.15)['APmag'].to_numpy()
        self.assertTrue(np.all(predictions['APmag'].to_numpy() - default_slope > 0.01))

    def test_zero_abs_mag_is_used(self):
        zero = self.ephemeris(0.0, 0.15)['APmag'].to_numpy()
        reference = self.ephemeris(14.89, 0.15)['APmag'].to_numpy()

        assert_almost_equal(zero, reference - 14.89, 6)

    def test_missing_abs_mag_and_slope_use_the_defaults(self):
        missing = self.ephemeris(None, None)['APmag'].to_numpy()
        defaults = self.ephemeris(22.0, 0.15)['APmag'].to_numpy()

        assert_almost_equal(missing, defaults, 6)


class TestCloseApproach2025FA22(TestCase):
    """
    2025 FA22 passed 0.0056 au from the Earth on 2025-09-18 07:43 TDB, arriving from the daytime sky
    (31 deg from the Sun two days before) and moving at up to 2.6 arcsec/s at closest approach. The
    reference is a JPL Horizons geocentric ephemeris (``data/2025FA22_horizons_geocentric.csv``) from the
    same orbit solution as the elements below.
    """

    def setUp(self):
        # Horizons osculating heliocentric ecliptic elements at 2025-09-01 00:00 TDB (solution of 2026-05-08)
        self.target, created = Target.objects.get_or_create(
            name='2025 FA22',
            type='NON_SIDEREAL',
            permissions='PUBLIC',
            scheme='MPC_MINOR_PLANET',
            epoch_of_elements=60919.0,
            perihdist=0.8818643632074030,
            eccentricity=0.4150181985939446,
            inclination=7.547632751977779,
            lng_asc_node=356.5000374812164,
            arg_of_perihelion=304.9125910339715,
            epoch_of_perihelion=60894.453130597249,
            semimajor_axis=1.507507346532430,
            mean_anomaly=13.07106667639207,
            abs_mag=21.59,
            slope=0.15,
        )
        self.geocentre, created = Observatory.objects.get_or_create(
            obscode='500', name='Geocentric', lat=0.0, lon=0.0, altitude=0.0
        )
        self.horizons = pd.read_csv(Path(__file__).parent / 'data' / '2025FA22_horizons_geocentric.csv', comment='#')

    def test_geocentric_ephemeris_matches_horizons_through_close_approach(self):
        times = Time([datetime.strptime(date, '%Y-%b-%d %H:%M:%S.%f') for date in self.horizons['date_tt']], scale='tt')

        predictions = compute_ephemeris(self.target, self.geocentre, times)

        predicted = SkyCoord(predictions['RA_deg'], predictions['Dec_deg'], unit='deg')
        expected = SkyCoord(self.horizons['ra_deg'], self.horizons['dec_deg'], unit='deg')
        self.assertLess(predicted.separation(expected).arcsec.max(), 0.05)
        assert_array_almost_equal(predictions['Range_LTC_au'], self.horizons['delta_au'], decimal=8)
        assert_array_almost_equal(predictions['phase_deg'], self.horizons['phase_deg'], decimal=1)
        # Closest approach is the 2025-09-18 07:42:59 row
        self.assertEqual(predictions['Range_LTC_au'].idxmin(), 9)
        # Az/Alt/HA are undefined for the geocentre
        for column in ('Obs_Az_deg', 'Obs_Alt_deg', 'Obs_HA_deg'):
            self.assertTrue(predictions[column].isna().all(), column)

    def test_visibility_switches_on_after_close_approach(self):
        lsc, created = Observatory.objects.get_or_create(
            obscode='W85', name='Cerro Tololo-LCO', lat=-30.167, lon=-70.805, altitude=2198.0
        )
        ogg, created = Observatory.objects.get_or_create(
            obscode='T04', name='Haleakala-LCO', lat=20.707, lon=-156.258, altitude=3055.0
        )

        visibility = get_nonsidereal_visibility(
            self.target, {'LSC': lsc, 'OGG': ogg}, datetime(2025, 9, 16), datetime(2025, 9, 20), 15, airmass_limit=2.5
        )

        # Two days before closest approach the target is 31 deg from the Sun: nothing from either hemisphere
        for site, (times, airmasses, _margins) in visibility.items():
            self.assertTrue(
                all(airmass is None for time, airmass in zip(times, airmasses, strict=True) if time.day == 16), site
            )
        # The night after closest approach it is well placed from both hemispheres
        windows = visibility_windows(visibility)
        # Edges are interpolated between samples; the expected values come from sampling every minute
        expected = {
            'LSC': (datetime(2025, 9, 19, 5, 22, 39), datetime(2025, 9, 19, 9, 16, 26)),
            'OGG': (datetime(2025, 9, 19, 8, 55, 41), datetime(2025, 9, 19, 14, 59, 33)),
        }
        for site, edges in expected.items():
            for edge, expected_edge in zip(windows[site][-1], edges, strict=True):
                self.assertAlmostEqual(edge, expected_edge, delta=timedelta(seconds=10), msg=site)


class TestDistantObject2026ED138(TestCase):
    """
    2026 ED138 is a trans-Neptunian object 46 au from the Earth, moving at under 3 arcsec/hour: the
    opposite regime to 2025 FA22. At declination -43 deg it passes 13 deg from the zenith at SOAR, and
    around its June 2026 opposition it is up for the whole (winter) night. The reference is a JPL
    Horizons topocentric ephemeris from SOAR (``data/2026ED138_horizons_I33.csv``) from the same orbit
    solution as the elements below.
    """

    def setUp(self):
        # Horizons osculating heliocentric ecliptic elements at 2026-06-09 00:00 TDB (solution of 2026-10-29)
        self.target = Target.objects.create(
            name='2026 ED138',
            type='NON_SIDEREAL',
            permissions='PUBLIC',
            scheme='MPC_MINOR_PLANET',
            epoch_of_elements=61200.0,
            perihdist=36.86093963238855,
            eccentricity=0.1417448328724423,
            inclination=24.47104038636354,
            lng_asc_node=322.5008984917491,
            arg_of_perihelion=167.9532328258089,
            epoch_of_perihelion=24550.90080999816,
            semimajor_axis=42.94869526478494,
            mean_anomaly=128.3342024267172,
            abs_mag=2.8533,
            slope=0.15,
        )
        # Geodetic position from the MPC parallax constants for I33 (289.26631, 0.865052, -0.500865)
        self.soar = Observatory.objects.create(
            obscode='I33', name='SOAR, Cerro Pachon', lat=-30.2379234, lon=-70.73369, altitude=2776.05
        )
        self.horizons = pd.read_csv(Path(__file__).parent / 'data' / '2026ED138_horizons_I33.csv', comment='#')
        self.times = Time(
            [datetime.strptime(date, '%Y-%b-%d %H:%M:%S') for date in self.horizons['date_utc']], scale='utc'
        )

    def assertAnglesWithin(self, actual_deg, expected_deg, tolerance_arcsec, scale=1.0):
        """Asserts that angles agree to ``tolerance_arcsec`` after wrapping the difference into +/-180 deg."""
        difference = (np.asarray(actual_deg) - np.asarray(expected_deg) + 180.0) % 360.0 - 180.0
        self.assertLess(np.abs(difference * scale).max() * 3600.0, tolerance_arcsec)

    def test_topocentric_ephemeris_matches_horizons(self):
        predictions = compute_ephemeris(self.target, self.soar, self.times)

        predicted = SkyCoord(predictions['RA_deg'], predictions['Dec_deg'], unit='deg')
        expected = SkyCoord(self.horizons['ra_deg'], self.horizons['dec_deg'], unit='deg')
        self.assertLess(predicted.separation(expected).arcsec.max(), 0.01)
        assert_array_almost_equal(predictions['Range_LTC_au'], self.horizons['delta_au'], decimal=8)
        assert_array_almost_equal(predictions['Helio_LTC_au'], self.horizons['r_au'], decimal=5)
        assert_array_almost_equal(predictions['phase_deg'], self.horizons['phase_deg'], decimal=3)
        assert_array_almost_equal(predictions['APmag'], self.horizons['v_mag'], decimal=2)

    def test_observed_altaz_matches_horizons(self):
        # The 7 h step samples every hour angle, with the target below the horizon in about a third of the rows
        self.assertLess(self.horizons['alt_deg'].min(), 0.0)
        self.assertGreater(self.horizons['alt_deg'].max(), 75.0)

        predictions = compute_ephemeris(self.target, self.soar, self.times)

        self.assertAnglesWithin(predictions['Obs_Alt_deg'], self.horizons['alt_deg'], 1.0)
        cos_alt = np.cos(np.radians(self.horizons['alt_deg']))
        self.assertAnglesWithin(predictions['Obs_Az_deg'], self.horizons['az_deg'], 1.0, scale=cos_alt)
        self.assertAnglesWithin(predictions['Obs_HA_deg'], self.horizons['ha_hours'] * 15.0, 1.0)

    def test_sky_motion_is_slow_and_matches_horizons(self):
        predictions = compute_ephemeris(self.target, self.soar, self.times)

        deg_day_to_arcsec_hr = 3600.0 / 24.0
        ra_rate = predictions['RARateCosDec_deg_day'] * deg_day_to_arcsec_hr
        dec_rate = predictions['DecRate_deg_day'] * deg_day_to_arcsec_hr
        self.assertLess(np.hypot(ra_rate, dec_rate).max(), 3.0)

        # Horizons gives rates along the true equator and equinox of date; ours are along the ICRF axes.
        # North of date is rotated from ICRF north by 11.7 arcmin at this position in 2026, which moves
        # 0.009 arcsec/hour of the RA motion into Dec, so resolve our rates along the of-date axes first.
        position = SkyCoord(self.horizons['ra_deg'], self.horizons['dec_deg'], unit='deg')
        pole_of_date = SkyCoord(0 * u.deg, 90 * u.deg, frame=TETE(obstime=self.times)).transform_to(ICRS())
        rotation = position.position_angle(pole_of_date).rad
        ra_rate_of_date = ra_rate * np.cos(rotation) - dec_rate * np.sin(rotation)
        dec_rate_of_date = ra_rate * np.sin(rotation) + dec_rate * np.cos(rotation)
        self.assertLess(np.abs(ra_rate_of_date - self.horizons['ra_rate_arcsec_hr']).max(), 0.002)
        self.assertLess(np.abs(dec_rate_of_date - self.horizons['dec_rate_arcsec_hr']).max(), 0.002)

    def test_ephemeris_can_be_copied_and_written_to_csv(self):
        predictions = compute_ephemeris(self.target, self.soar, self.times)

        round_trip = pd.read_csv(StringIO(predictions.to_csv(index=False)))
        rows = [row for _, row in predictions.copy().iterrows()]

        self.assertEqual(len(rows), len(self.times))
        assert_almost_equal(round_trip['sky_motion'], predictions['sky_motion'].tolist(), 9)
        # arcsec/min, from the rates in deg/day
        expected = np.hypot(predictions['RARateCosDec_deg_day'], predictions['DecRate_deg_day']) * 3600.0 / 1440.0
        assert_almost_equal(predictions['sky_motion'].tolist(), expected, 9)

    def test_scalar_time_gives_one_row(self):
        scalar = compute_ephemeris(self.target, self.soar, self.times[0])
        one_element = compute_ephemeris(self.target, self.soar, self.times[:1])

        self.assertTrue(self.times[0].isscalar)
        self.assertEqual(len(scalar), 1)
        pd.testing.assert_frame_equal(scalar, one_element)

    def test_object_name_is_kept_as_text(self):
        # Packed MPC designations of numbered objects are zero-padded, e.g. 00001 for (1) Ceres in MPCORB.dat
        for name in ('00001', '33933', '2026 ED138'):
            with self.subTest(name=name):
                self.target.name = name

                predictions = compute_ephemeris(self.target, self.soar, self.times[:2])

                self.assertEqual(predictions['ObjID'].tolist(), [name, name])

    def test_columns_other_than_the_name_and_epoch_are_floats(self):
        predictions = compute_ephemeris(self.target, self.soar, self.times[:2])

        others = predictions.drop(columns=['ObjID', 'epoch_UTC'])
        self.assertEqual({str(dtype) for dtype in others.dtypes}, {'float64'})
        self.assertIsInstance(predictions['epoch_UTC'].iloc[0], str)

    def test_no_times_gives_no_rows(self):
        predictions = compute_ephemeris(self.target, self.soar, self.times[:0])

        self.assertEqual(len(predictions), 0)
        self.assertIn('sky_motion', predictions.columns)
        self.assertIn('APmag', predictions.columns)

    def test_visibility_windows_from_soar(self):
        # Expected edges are interpolated from Horizons 1-minute airless elevations of the target and the
        # Sun from I33 on the night of 2026-06-20: where the target crosses 30 deg (airmass 2), and where
        # the Sun crosses -18 deg.
        start, end = datetime(2026, 6, 20, 18), datetime(2026, 6, 21, 14)
        cases = {
            # Limited by the target rising and setting through airmass 2
            2.0: (datetime(2026, 6, 21, 0, 0, 41), datetime(2026, 6, 21, 10, 4, 2)),
            # At the default airmass limit of 10 the target is up all night: limited by twilight
            None: (datetime(2026, 6, 20, 23, 16, 9), datetime(2026, 6, 21, 10, 13, 13)),
        }
        for airmass_limit, expected in cases.items():
            with self.subTest(airmass_limit=airmass_limit):
                visibility = get_nonsidereal_visibility(
                    self.target, {'SOAR': self.soar}, start, end, 15, airmass_limit=airmass_limit
                )
                windows = visibility_windows(visibility)['SOAR']

                self.assertEqual(len(windows), 1)
                for edge, expected_edge in zip(windows[0], expected, strict=True):
                    self.assertAlmostEqual(edge, expected_edge, delta=timedelta(seconds=5))
