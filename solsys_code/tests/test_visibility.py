import math
from datetime import UTC, datetime, timedelta
from math import nan

import numpy as np
from astropy import units as u
from django.test import SimpleTestCase

from solsys_code.visibility import (
    NO_AIRMASS_LIMIT,
    CadenceWindow,
    airmass_curve,
    airmass_samples,
    cadence_window,
    observability_margins,
    repeat_cadence_window,
    visibility_windows,
)

DAY = timedelta(days=1)


def t(day, hhmm):
    """2026-09-<day> at HH:MM UTC."""
    hour, minute = divmod(hhmm, 100)
    return datetime(2026, 9, day, hour, minute)


# Worked example from docs/plans/visibility_windows.md, night of 2026-09-16 (UTC):
# COJ 09:00->17:15, CPT 17:30->02:00(+1), LSC 23:45->08:00(+1)
COJ = (t(16, 900), t(16, 1715))
CPT = (t(16, 1730), t(17, 200))
LSC = (t(16, 2345), t(17, 800))


class TestAirmassSamples(SimpleTestCase):
    def assertAirmasses(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for got, want in zip(actual, expected, strict=True):
            if want is None:
                self.assertIsNone(got)
            else:
                self.assertIsInstance(got, float)
                self.assertAlmostEqual(got, want, places=3)

    def test_airmass_is_secant_of_zenith_distance(self):
        self.assertAirmasses(airmass_samples([90.0, 30.0], [-30.0, -30.0]), [1.0, 2.0])

    def test_below_horizon_is_none(self):
        self.assertAirmasses(airmass_samples([0.0, -5.0], [-30.0, -30.0]), [None, None])

    def test_undefined_altitude_is_none(self):
        self.assertAirmasses(airmass_samples([nan, 30.0], [-30.0, -30.0]), [None, 2.0])

    def test_sun_up_is_none(self):
        # Sun exactly at the limit is still night; anything above it is rejected
        self.assertAirmasses(airmass_samples([30.0, 30.0, 30.0], [-18.0, -17.9, 10.0]), [2.0, None, None])

    def test_custom_sun_altitude_limit(self):
        self.assertAirmasses(airmass_samples([30.0, 30.0], [-15.0, -10.0], sun_alt_limit_deg=-12.0), [2.0, None])

    def test_default_airmass_limit_is_10(self):
        # airmass 10 corresponds to an altitude of ~5.74 deg
        self.assertAirmasses(airmass_samples([5.7, 5.8], [-30.0, -30.0]), [None, 9.895])

    def test_airmass_limit(self):
        self.assertAirmasses(airmass_samples([30.0, 31.0], [-30.0, -30.0], airmass_limit=2.0), [None, 1.942])

    def test_no_airmass_limit_reaches_the_horizon(self):
        # 99 or more means no limit, however large sec z gets (114.6 at 0.5 deg); below the horizon is still rejected
        for airmass_limit in (NO_AIRMASS_LIMIT, 150):
            with self.subTest(airmass_limit=airmass_limit):
                airmasses = airmass_samples([0.5, 0.0], [-30.0, -30.0], airmass_limit=airmass_limit)
                self.assertAirmasses(airmasses, [114.593, None])

    def test_airmass_limit_just_under_no_limit_still_applies(self):
        self.assertAirmasses(airmass_samples([0.5, 1.0], [-30.0, -30.0], airmass_limit=98.9), [None, 57.299])

    def test_airmass_limit_below_1_raises(self):
        for airmass_limit in (0, -0.5, -2, 0.5):
            with self.subTest(airmass_limit=airmass_limit), self.assertRaises(ValueError):
                airmass_samples([30.0], [-30.0], airmass_limit=airmass_limit)

    def test_numpy_inputs(self):
        self.assertAirmasses(airmass_samples(np.array([90.0, -1.0]), np.array([-30.0, -30.0])), [1.0, None])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            airmass_samples([30.0], [-30.0, -30.0])


class TestVisibilityWindows(SimpleTestCase):
    def setUp(self):
        self.times = [t(16, 0) + i * timedelta(hours=1) for i in range(6)]

    def test_empty_samples_gives_no_windows(self):
        self.assertEqual(visibility_windows({}), {})

    def test_runs_of_valid_samples(self):
        samples = {'LSC': (self.times, [None, 1.5, 1.2, None, 2.0, 1.9])}
        self.assertEqual(
            visibility_windows(samples),
            {'LSC': [(t(16, 30), t(16, 230)), (t(16, 330), t(16, 500))]},
        )

    def test_nan_is_invalid(self):
        samples = {'CPT': (self.times, [1.1, nan, 1.3, 1.4, nan, nan])}
        self.assertEqual(
            visibility_windows(samples),
            {'CPT': [(t(16, 0), t(16, 30)), (t(16, 130), t(16, 330))]},
        )

    def test_all_invalid_gives_no_windows(self):
        self.assertEqual(visibility_windows({'COJ': (self.times, [None] * 6)}), {'COJ': []})

    def test_multiple_sites_keep_order(self):
        samples = {
            'LSC': (self.times, [1.0] * 6),
            'COJ': (self.times, [None, None, 1.0, 1.0, None, None]),
        }
        self.assertEqual(list(visibility_windows(samples)), ['LSC', 'COJ'])
        self.assertEqual(visibility_windows(samples)['COJ'], [(t(16, 130), t(16, 330))])
        self.assertEqual(visibility_windows(samples)['LSC'], [(t(16, 0), t(16, 500))])

    def test_single_valid_sample_spans_its_neighbours(self):
        # Without extension this run would be zero-width and cadence_window would discard it
        samples = {'LSC': (self.times, [None, 1.5, None, None, None, None])}
        windows = visibility_windows(samples)
        self.assertEqual(windows, {'LSC': [(t(16, 30), t(16, 130))]})
        self.assertEqual(cadence_window(windows['LSC']).duration, timedelta(hours=1))

    def test_runs_reaching_the_range_edges_are_not_extended(self):
        # Nothing is known before the first or after the last sample, so do not invent coverage
        samples = {'LSC': (self.times, [1.0, 1.0, None, None, 1.0, 1.0])}
        self.assertEqual(
            visibility_windows(samples),
            {'LSC': [(t(16, 0), t(16, 130)), (t(16, 330), t(16, 500))]},
        )

    def test_uneven_sampling_uses_the_neighbouring_sample_times(self):
        times = [t(16, 0), t(16, 100), t(16, 500), t(16, 600)]
        self.assertEqual(
            visibility_windows({'CPT': (times, [None, 1.0, None, None])}),
            {'CPT': [(t(16, 30), t(16, 300))]},
        )

    def test_numpy_inputs(self):
        # Shape of tom_observations.utils.get_sidereal_visibility: object array of datetimes, float array
        times = np.array(self.times, dtype=object)
        airmasses = np.array([np.nan, 1.5, np.float64(1.2), np.nan, 2.0, 1.9])

        self.assertEqual(
            visibility_windows({'LSC': (times, airmasses)}),
            {'LSC': [(t(16, 30), t(16, 230)), (t(16, 330), t(16, 500))]},
        )

    def test_margins_place_the_edges_at_the_interpolated_crossing(self):
        # Margin rises 2 deg/h through zero a quarter of the way from 01:00 to 02:00 and falls 4 deg/h
        # through zero three quarters of the way from 03:00 to 04:00
        airmasses = [None, None, 1.5, 1.2, None, None]
        margins = [(margin,) for margin in (-2.5, -0.5, 1.5, 3.0, -1.0, -5.0)]
        self.assertEqual(
            visibility_windows({'LSC': (self.times, airmasses, margins)}),
            {'LSC': [(t(16, 115), t(16, 345))]},
        )

    def test_margins_do_not_extend_runs_at_the_range_edges(self):
        margins = [(margin,) for margin in (3.0, 1.0, -1.0, -3.0, 1.0, 2.0)]
        samples = {'LSC': (self.times, [1.0, 1.0, None, None, 1.0, 1.0], margins)}
        self.assertEqual(
            visibility_windows(samples),
            {'LSC': [(t(16, 0), t(16, 130)), (t(16, 345), t(16, 500))]},
        )

    def test_unusable_margins_fall_back_to_the_midpoint(self):
        # NaN (no altitude), and margins that do not bracket zero, cannot locate the crossing
        airmasses = [None, 1.5, None, None, 1.2, None]
        margins = [(margin,) for margin in (nan, 1.0, nan, 2.0, 1.0, 0.5)]
        self.assertEqual(
            visibility_windows({'LSC': (self.times, airmasses, margins)}),
            {'LSC': [(t(16, 30), t(16, 130)), (t(16, 330), t(16, 430))]},
        )

    def test_sites_with_and_without_margins(self):
        margins = [(margin,) for margin in (-3.0, 1.0, 2.0, -2.0, -4.0, -6.0)]
        samples = {
            'LSC': (self.times, [None, 1.0, 1.0, None, None, None], margins),
            'COJ': (self.times, [None, 1.0, 1.0, None, None, None]),
        }
        self.assertEqual(
            visibility_windows(samples),
            {'LSC': [(t(16, 45), t(16, 230))], 'COJ': [(t(16, 30), t(16, 230))]},
        )

    def test_edges_where_the_tighter_limit_changes_between_samples(self):
        # 35-minute samples with exactly linear altitudes. The Sun sets through -18 deg 2.5 min after the
        # first sample and the target falls through 30 deg (airmass 2) 3.9 min after the second, so the Sun
        # is the tighter limit at the first sample and the target at the second.
        times = [t(16, 0) + i * timedelta(minutes=35) for i in range(3)]
        altitudes = [31.0, 30.1, 29.2]
        sun_altitudes = [-17.5, -24.5, -31.5]
        samples = {
            'LSC': (
                times,
                airmass_samples(altitudes, sun_altitudes, airmass_limit=2.0),
                observability_margins(altitudes, sun_altitudes, airmass_limit=2.0),
            )
        }
        ((start, end),) = visibility_windows(samples)['LSC']
        self.assertAlmostEqual((start - times[0]).total_seconds(), 150.0, delta=0.5)
        self.assertAlmostEqual((end - times[1]).total_seconds(), 35 * 60 / 9, delta=0.5)


class TestObservabilityMargins(SimpleTestCase):
    def assertMargins(self, margins, expected):
        self.assertEqual(len(margins), len(expected))
        for margin, expected_margin in zip(margins, expected, strict=True):
            self.assertEqual(len(margin), 2)
            for clearance, expected_clearance in zip(margin, expected_margin, strict=True):
                self.assertAlmostEqual(clearance, expected_clearance, places=3)

    def test_target_clearance_is_measured_from_the_airmass_limit(self):
        # Airmass 2 is reached at 30 deg altitude
        margins = observability_margins([40.0, 30.0, 25.0], [-60.0, -60.0, -60.0], airmass_limit=2.0)
        self.assertMargins(margins, [(10.0, 42.0), (0.0, 42.0), (-5.0, 42.0)])

    def test_sun_clearance_is_measured_from_twilight(self):
        margins = observability_margins([80.0, 80.0, 80.0], [-20.0, -18.0, -10.0], airmass_limit=2.0)
        self.assertMargins(margins, [(50.0, 2.0), (50.0, 0.0), (50.0, -8.0)])

    def test_default_airmass_limit_is_10(self):
        self.assertMargins(observability_margins([10.0], [-60.0]), [(10.0 - 5.739, 42.0)])

    def test_no_airmass_limit_measures_from_the_horizon(self):
        margins = observability_margins([0.5, -1.0], [-60.0, -60.0], airmass_limit=NO_AIRMASS_LIMIT)
        self.assertMargins(margins, [(0.5, 42.0), (-1.0, 42.0)])

    def test_airmass_limit_of_1_is_the_zenith(self):
        self.assertMargins(observability_margins([80.0], [-60.0], airmass_limit=1), [(-10.0, 42.0)])

    def test_airmass_limit_below_1_raises(self):
        for airmass_limit in (0, -0.5, -2, 0.5):
            with self.subTest(airmass_limit=airmass_limit), self.assertRaises(ValueError):
                observability_margins([30.0], [-30.0], airmass_limit=airmass_limit)

    def test_sun_alt_limit(self):
        self.assertMargins(observability_margins([80.0], [-15.0], sun_alt_limit_deg=-12.0), [(80.0 - 5.739, 3.0)])

    def test_nan_altitude_gives_nan_target_clearance(self):
        (target_clearance, sun_clearance), (other_target_clearance, _) = observability_margins(
            [nan, 80.0], [-30.0, -30.0]
        )
        self.assertTrue(math.isnan(target_clearance))
        self.assertAlmostEqual(sun_clearance, 12.0)
        self.assertFalse(math.isnan(other_target_clearance))

    def test_sign_agrees_with_airmass_samples(self):
        altitudes = [-10.0, 3.0, 20.0, 23.6, 40.0, 40.0, nan]
        sun_altitudes = [-40.0, -40.0, -40.0, -40.0, -17.0, -19.0, -40.0]
        airmasses = airmass_samples(altitudes, sun_altitudes, airmass_limit=2.5)
        margins = observability_margins(altitudes, sun_altitudes, airmass_limit=2.5)
        self.assertEqual([airmass is not None for airmass in airmasses], [min(margin) > 0 for margin in margins])


class TestAirmassCurve(SimpleTestCase):
    def setUp(self):
        self.times = [t(16, 0) + i * timedelta(hours=1) for i in range(6)]
        self.dark = [-60.0] * 6

    def curve(self, altitudes, sun_altitudes, airmass_limit):
        airmasses = airmass_samples(altitudes, sun_altitudes, airmass_limit)
        margins = observability_margins(altitudes, sun_altitudes, airmass_limit)
        windows = visibility_windows({'LSC': (self.times, airmasses, margins)})['LSC']
        return airmass_curve(self.times, airmasses, margins, airmass_limit), windows

    def test_run_ends_on_the_airmass_limit_at_the_window_edges(self):
        # Airmass 2 is 30 deg altitude: the target rises through it a quarter of the way from 01:00 to 02:00
        # and sets through it three quarters of the way from 03:00 to 04:00
        (times, airmasses, on_sample), windows = self.curve([20.0, 28.0, 36.0, 36.0, 28.0, 20.0], self.dark, 2.0)

        self.assertEqual(
            times, [t(16, 0), t(16, 100), t(16, 115), t(16, 200), t(16, 300), t(16, 345), t(16, 400), t(16, 500)]
        )
        self.assertEqual(on_sample, [True, True, False, True, True, False, True, True])
        self.assertEqual([airmasses[i] for i in (0, 1, 6, 7)], [None] * 4)
        for index in (2, 5):
            self.assertAlmostEqual(airmasses[index], 2.0, places=9)
        for index in (3, 4):
            self.assertAlmostEqual(airmasses[index], 1.0 / math.sin(math.radians(36.0)), places=9)
        # The line ends where the window does
        self.assertEqual(windows, [(times[2], times[5])])

    def test_twilight_edge_has_the_airmass_of_the_target_there(self):
        # The Sun sets through -18 deg half way from 01:00 to 02:00, when the rising target is at 46 deg
        altitudes = [40.0, 44.0, 48.0, 52.0, 56.0, 60.0]
        sun_altitudes = [-10.0, -14.0, -22.0, -30.0, -38.0, -46.0]

        (times, airmasses, on_sample), windows = self.curve(altitudes, sun_altitudes, 2.5)

        self.assertEqual(times[:4], [t(16, 0), t(16, 100), t(16, 130), t(16, 200)])
        self.assertEqual(on_sample[:4], [True, True, False, True])
        self.assertAlmostEqual(airmasses[2], 1.0 / math.sin(math.radians(46.0)), places=9)
        self.assertEqual(windows[0][0], times[2])

    def test_runs_reaching_the_ends_of_the_range_get_no_extra_point(self):
        altitudes = [40.0, 36.0, 28.0, 28.0, 36.0, 40.0]

        (times, airmasses, on_sample), windows = self.curve(altitudes, self.dark, 2.0)

        self.assertEqual(times[0], self.times[0])
        self.assertEqual(times[-1], self.times[-1])
        self.assertEqual(on_sample, [True, True, False, True, True, False, True, True])
        self.assertEqual(windows, [(times[0], times[2]), (times[5], times[7])])

    def test_single_sample_run_becomes_a_line_between_its_edges(self):
        (times, airmasses, on_sample), windows = self.curve([10.0, 10.0, 26.0, 34.0, 26.0, 10.0], self.dark, 2.0)

        self.assertEqual(on_sample, [True, True, True, False, True, False, True, True])
        self.assertEqual(times[3:6], [t(16, 230), t(16, 300), t(16, 330)])
        self.assertAlmostEqual(airmasses[3], 2.0, places=9)
        self.assertAlmostEqual(airmasses[5], 2.0, places=9)
        self.assertEqual(windows, [(times[3], times[5])])

    def test_horizon_edge_without_an_airmass_limit_is_left_out(self):
        # sec z has no finite value at the horizon, so there is nothing to plot at that edge
        altitudes = [-5.0, 5.0, 15.0, 15.0, 5.0, -5.0]

        (times, airmasses, on_sample), _ = self.curve(altitudes, self.dark, NO_AIRMASS_LIMIT)

        self.assertEqual(times, self.times)
        self.assertEqual(on_sample, [True] * 6)

    def test_default_airmass_limit_is_10(self):
        (times, airmasses, on_sample), _ = self.curve([0.0, 4.0, 8.0, 12.0, 16.0, 20.0], self.dark, None)

        self.assertEqual(on_sample, [True, True, False, True, True, True, True])
        self.assertAlmostEqual(airmasses[2], 10.0, places=9)

    def test_unusable_margins_add_no_point(self):
        airmasses = [None, 1.5, 1.2, None, None, None]
        margins = [(nan, 30.0), (10.0, 30.0), (20.0, 30.0), (nan, 30.0), (nan, 30.0), (nan, 30.0)]

        times, curve_airmasses, on_sample = airmass_curve(self.times, airmasses, margins, 2.0)

        self.assertEqual(times, self.times)
        self.assertEqual(curve_airmasses, airmasses)
        self.assertEqual(on_sample, [True] * 6)

    def test_numpy_times(self):
        altitudes = [20.0, 28.0, 36.0, 36.0, 28.0, 20.0]
        airmasses = airmass_samples(altitudes, self.dark, 2.0)
        margins = observability_margins(altitudes, self.dark, 2.0)

        times, _, on_sample = airmass_curve(np.array(self.times), airmasses, margins, 2.0)

        self.assertEqual(times[2], t(16, 115))
        self.assertEqual(on_sample.count(False), 2)

    def test_no_samples(self):
        self.assertEqual(airmass_curve([], [], [], 2.0), ([], [], []))


class TestCadenceWindow(SimpleTestCase):
    def assertWindow(self, window, start, end, midpoint, duration, coverage=None, gaps=None):
        self.assertIsInstance(window, CadenceWindow)
        self.assertEqual(window.start, start)
        self.assertEqual(window.end, end)
        self.assertEqual(window.midpoint, midpoint)
        self.assertEqual(window.duration, duration)
        if coverage is not None:
            self.assertEqual(window.coverage, coverage)
        if gaps is not None:
            self.assertEqual(window.gaps, gaps)

    def test_worked_example(self):
        window = cadence_window([COJ, CPT, LSC])

        self.assertWindow(window, t(16, 900), t(17, 800), t(16, 2030), timedelta(hours=23))
        self.assertEqual(window.coverage, [(t(16, 900), t(16, 1715)), (t(16, 1730), t(17, 800))])
        self.assertEqual(window.gaps, [(t(16, 1715), t(16, 1730))])

    def test_order_independent(self):
        self.assertEqual(cadence_window([LSC, COJ, CPT]), cadence_window([COJ, CPT, LSC]))

    def test_two_day_horizon_folds_to_same_window(self):
        two_nights = [COJ, CPT, LSC] + [(s + DAY, e + DAY) for s, e in [COJ, CPT, LSC]]

        self.assertEqual(cadence_window(two_nights), cadence_window([COJ, CPT, LSC]))

    def test_window_across_midnight_from_later_anchor(self):
        # Same nightly pattern but the first interval we know about is CPT's, so t0 = 17:30
        window = cadence_window([CPT, LSC, (COJ[0] + DAY, COJ[1] + DAY)])

        self.assertWindow(
            window,
            t(17, 900),
            t(18, 800),
            t(17, 2030),
            timedelta(hours=23),
            coverage=[(t(17, 900), t(17, 1715)), (t(17, 1730), t(18, 800))],
            gaps=[(t(17, 1715), t(17, 1730))],
        )

    def test_single_site(self):
        window = cadence_window([LSC])

        midpoint = datetime(2026, 9, 17, 3, 52, 30)
        self.assertWindow(window, t(16, 2345), t(17, 800), midpoint, timedelta(hours=8, minutes=15))
        self.assertEqual(window.coverage, [LSC])
        self.assertEqual(window.gaps, [])

    def test_largest_gap_not_at_wrap(self):
        # 00:00-02:00 and 10:00-20:00: gaps are 8 h (02-10) and 4 h (20-24); window is 10:00->02:00
        window = cadence_window([(t(16, 0), t(16, 200)), (t(16, 1000), t(16, 2000))])

        self.assertWindow(window, t(16, 1000), t(17, 200), t(16, 1800), timedelta(hours=16))
        self.assertEqual(window.coverage, [(t(16, 1000), t(16, 2000)), (t(17, 0), t(17, 200))])
        self.assertEqual(window.gaps, [(t(16, 2000), t(17, 0))])

    def test_full_coverage(self):
        window = cadence_window([(t(16, 0), t(16, 1300)), (t(16, 1200), t(17, 100))])

        self.assertWindow(window, t(16, 0), t(17, 0), t(16, 1200), DAY)
        self.assertEqual(window.coverage, [(t(16, 0), t(17, 0))])
        self.assertEqual(window.gaps, [])

    def test_interval_longer_than_period_is_full_coverage(self):
        window = cadence_window([(t(16, 300), t(17, 400))])

        self.assertWindow(
            window, t(16, 300), t(17, 300), t(16, 1500), DAY, coverage=[(t(16, 300), t(17, 300))], gaps=[]
        )

    def test_touching_and_contained_intervals_merge(self):
        # 10-12 touches 12-14; 13-13:30 sits inside; one 4 h block, no zero-width gaps
        window = cadence_window([(t(16, 1000), t(16, 1200)), (t(16, 1200), t(16, 1400)), (t(16, 1300), t(16, 1330))])

        self.assertWindow(
            window,
            t(16, 1000),
            t(16, 1400),
            t(16, 1200),
            timedelta(hours=4),
            coverage=[(t(16, 1000), t(16, 1400))],
            gaps=[],
        )

    def test_equal_gaps_break_at_first_after_anchor(self):
        # 00-06 and 12-18 leave two 6 h gaps; the break is the earliest one after t0 (06-12), so the
        # window is 12:00 -> 06:00(+1) with the other gap (18-00) reported as a sub-gap
        window = cadence_window([(t(16, 0), t(16, 600)), (t(16, 1200), t(16, 1800))])

        self.assertWindow(
            window,
            t(16, 1200),
            t(17, 600),
            t(16, 2100),
            timedelta(hours=18),
            coverage=[(t(16, 1200), t(16, 1800)), (t(17, 0), t(17, 600))],
            gaps=[(t(16, 1800), t(17, 0))],
        )

    def test_timezone_aware_datetimes(self):
        aware = [(s.replace(tzinfo=UTC), e.replace(tzinfo=UTC)) for s, e in [COJ, CPT, LSC]]

        window = cadence_window(aware)

        self.assertEqual(window.midpoint, t(16, 2030).replace(tzinfo=UTC))
        self.assertEqual(window.duration, timedelta(hours=23))
        self.assertIsNotNone(window.start.tzinfo)

    def test_non_daily_period(self):
        # Every 12 h: 01:00-04:00 and 13:00-16:00 fold to the same 3 h; window 01:00->04:00, midpoint 02:30
        window = cadence_window([(t(16, 100), t(16, 400)), (t(16, 1300), t(16, 1600))], period=12 * u.h)

        self.assertWindow(
            window, t(16, 100), t(16, 400), t(16, 230), timedelta(hours=3), coverage=[(t(16, 100), t(16, 400))], gaps=[]
        )

    def test_period_as_timedelta(self):
        self.assertEqual(cadence_window([COJ, CPT, LSC], period=DAY), cadence_window([COJ, CPT, LSC]))

    def test_empty_and_reversed_intervals_ignored(self):
        window = cadence_window([COJ, CPT, LSC, (t(16, 500), t(16, 500)), (t(16, 600), t(16, 500))])

        self.assertEqual(window, cadence_window([COJ, CPT, LSC]))

    def test_no_intervals_raises(self):
        with self.assertRaises(ValueError):
            cadence_window([])
        with self.assertRaises(ValueError):
            cadence_window([(t(16, 600), t(16, 500))])
        with self.assertRaises(ValueError):
            cadence_window([(t(16, 500), t(16, 500))])


class TestRepeatCadenceWindow(SimpleTestCase):
    def test_one_day_range_with_a_night_across_midnight(self):
        # A site whose night straddles 00:00 UTC has two part-nights in a one-day range, and the window built
        # from them runs from the evening into the day after the range
        morning, evening = (t(16, 0), t(16, 636)), (t(16, 2126), t(17, 0))
        window = cadence_window([morning, evening])
        self.assertEqual((window.start, window.end, window.midpoint), (t(16, 2126), t(17, 636), t(17, 201)))

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(17, 0))

        self.assertEqual(coverage, [morning, evening])
        self.assertEqual(midpoints, [t(16, 201)])

    def test_every_night_of_a_longer_range(self):
        nights = [(t(16, 0), t(16, 600)), (t(16, 2100), t(17, 600)), (t(17, 2100), t(18, 0))]
        window = cadence_window(nights)

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(18, 0))

        self.assertEqual(coverage, nights)
        self.assertEqual(midpoints, [t(16, 130), t(17, 130)])

    def test_window_inside_the_range_is_unchanged(self):
        window = cadence_window([(t(16, 1200), t(16, 1700))])

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(17, 0))

        self.assertEqual(coverage, [(t(16, 1200), t(16, 1700))])
        self.assertEqual(midpoints, [t(16, 1430)])

    def test_gaps_within_the_window_are_kept(self):
        window = cadence_window([COJ, CPT, LSC])

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(17, 0))

        self.assertEqual(coverage, [(t(16, 0), t(16, 800)), (t(16, 900), t(16, 1715)), (t(16, 1730), t(17, 0))])
        self.assertEqual(midpoints, [t(16, 2030)])

    def test_full_coverage_is_one_interval(self):
        window = cadence_window([(t(16, 300), t(17, 400))])

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(17, 1200))

        self.assertEqual(coverage, [(t(16, 0), t(17, 1200))])
        self.assertEqual(midpoints, [t(16, 1500)])

    def test_non_daily_period(self):
        window = cadence_window([(t(16, 100), t(16, 400)), (t(16, 1300), t(16, 1600))], period=12 * u.h)

        coverage, midpoints = repeat_cadence_window(window, t(16, 0), t(17, 0), period=12 * u.h)

        self.assertEqual(coverage, [(t(16, 100), t(16, 400)), (t(16, 1300), t(16, 1600))])
        self.assertEqual(midpoints, [t(16, 230), t(16, 1430)])
