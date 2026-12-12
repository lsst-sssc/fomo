import json
import logging
from datetime import datetime, timedelta
from importlib.resources import files
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, unquote, urlparse

from astropy.table import QTable
from django.contrib.auth.models import User
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse
from plotly.offline import get_plotlyjs
from tom_targets.models import Target

from solsys_code.forms import MAX_PLAN_RANGE, EphemerisForm
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.templatetags.visibility_extras import (
    MAX_PLOTTED_AIRMASS,
    MAX_SAMPLES_PER_SITE,
    airmass_figure,
    cadence_figure,
    sampling_interval,
    window_summary,
)
from solsys_code.tests.lco_observatories import create_lco_observatories
from solsys_code.views import JPLSBDBQuery, split_number_unit_regex
from solsys_code.visibility import (
    CadenceWindow,
    airmass_samples,
    cadence_window,
    observability_margins,
    visibility_windows,
)

## Silence logging during tests
logging.disable(logging.CRITICAL)

MJD_TO_JD_CONVERSION = 2400000.5
JD2000 = 2451545.0  # Reference epoch
CR = 299792.458  # speed of light in km/s


class TestSplitNumberUnitRegex(SimpleTestCase):
    def test_int1(self):
        expected_value = 10
        expected_units = 'd'

        value, unit = split_number_unit_regex('10d')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)

    def test_int2(self):
        expected_value = 10
        expected_units = 'days'

        value, unit = split_number_unit_regex('10days')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)

    def test_float1(self):
        expected_value = 10.0
        expected_units = 'd'

        value, unit = split_number_unit_regex('10.0d')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)

    def test_float2(self):
        expected_value = 1.5
        expected_units = 'days'

        value, unit = split_number_unit_regex('1.5days')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)

    def test_float_nounit(self):
        expected_value = 1.5
        expected_units = ''

        value, unit = split_number_unit_regex('1.5')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)

    def test_bad(self):
        expected_value = expected_units = None

        value, unit = split_number_unit_regex('wibble')
        self.assertEqual(expected_value, value)
        self.assertEqual(expected_units, unit)


class TestEphemeris(TestCase):
    def setUp(self):
        self.test_observatory, created = Observatory.objects.get_or_create(
            obscode='K93',
            name='Sutherland-LCO Dome C',
            lat=-32.380667412,
            lon=+20.81011,
            altitude=1808.33,
        )
        self.test_rubin_obs, created = Observatory.objects.get_or_create(
            obscode='X05',
            name='Simonyi Survey Telescope, Rubin Observatory',
            lat=-30.244600454210392,
            lon=-70.74942,
            altitude=2683.576,
        )
        self.test_target, created = Target.objects.get_or_create(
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
        self.client = Client()
        return super().setUp()

    def test_K93(self):
        expected_result = f'Ephemeris for {self.test_target.name} at  ({self.test_observatory.obscode})'

        response = self.client.get(
            reverse('ephem', kwargs={'pk': self.test_target.pk}) + f'?obscode={self.test_observatory.obscode}'
        )
        self.assertInHTML(expected_result, response.content.decode())

    def test_no_site_given(self):
        expected_result = f'Ephemeris for {self.test_target.name} at  ({self.test_rubin_obs.obscode})'

        response = self.client.get(reverse('ephem', kwargs={'pk': self.test_target.pk}))
        self.assertInHTML(expected_result, response.content.decode())

    def test_no_site(self):
        response = self.client.get(reverse('ephem', kwargs={'pk': self.test_target.pk}) + '?obscode=500')
        self.assertEqual(response.status_code, 404)

    def test_geocentre_shows_na_for_azimuth_and_elevation(self):
        Observatory.objects.create(obscode='500', name='Geocentric', lat=90.0, lon=0.0, altitude=-6356752.314)
        url = reverse('ephem', kwargs={'pk': self.test_target.pk}) + '?obscode=500&start=2025-05-10&stop=2025-05-12'

        for full_precision in ('false', 'true'):
            with self.subTest(full_precision=full_precision):
                content = self.client.get(url + f'&full_precision={full_precision}').content.decode()

                self.assertInHTML(f'Ephemeris for {self.test_target.name} at  (500)', content)
                self.assertEqual(content.count('<td>n.a.</td>'), 2 * 3)
                self.assertNotIn('<td>nan</td>', content)


class TestEphemerisFormSiteChoices(TestCase):
    def test_geocentre_offered_but_not_space_telescopes(self):
        # Zero MPC parallax constants convert to lat 90, altitude -6356752 m (as the MPC fetcher stores them)
        Observatory.objects.create(obscode='500', name='Geocentric', lat=90.0, lon=0.0, altitude=-6356752.314)
        Observatory.objects.create(obscode='C51', name='WISE', lat=90.0, lon=0.0, altitude=-6356752.314)
        Observatory.objects.create(obscode='289', name='Roman Space Telescope', lat=None, lon=None, altitude=None)
        Observatory.objects.create(obscode='K93', name='Sutherland-LCO Dome C', lat=-32.38, lon=20.81, altitude=1808.33)

        choices = EphemerisForm(initial={'target_id': 1}).fields['site_code'].queryset

        self.assertEqual(set(choices.values_list('obscode', flat=True)), {'500', 'K93'})


class TestNonsiderealTargetPlan(TestCase):
    def setUp(self):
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
        create_lco_observatories()
        self.url = reverse('targets:detail', kwargs={'pk': self.target.pk})
        self.client = Client()
        self.client.force_login(User.objects.create_user(username='planner', password='pw'))

    def test_form_shown_without_plot_by_default(self):
        response = self.client.get(self.url)
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('Maximum Airmass', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)
        self.assertNotIn('id="cadence-window"', content)
        self.assertNotIn('non-sidereal airmass plugin', content)

    def test_no_cds_assets_for_non_sidereal_target(self):
        # The Aladin finder chart, stylesheet and script are sidereal-only in the overridden template; a
        # stylesheet in the page head would block rendering whenever the CDS servers are slow or down
        content = self.client.get(self.url).content.decode().lower()

        self.assertNotIn('aladin', content)

    def test_plots_and_cadence_window(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3')
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('id="nonsidereal-airmass"', content)
        self.assertIn('id="cadence-window"', content)
        self.assertIn('midpoint', content)

    def test_plan_reads_the_observatories_and_writes_none(self):
        before = list(Observatory.objects.order_by('pk').values())

        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3')

        self.assertIn('id="cadence-window"', response.content.decode())
        self.assertEqual(list(Observatory.objects.order_by('pk').values()), before)

    def test_missing_observatories_show_message_and_are_not_created(self):
        Observatory.objects.all().delete()

        response = self.client.get(
            self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=lsc&sites=cpt'
        )
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('LSC (W85), CPT (K91)', content)
        self.assertIn('seed_lco_observatories', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)
        self.assertEqual(Observatory.objects.count(), 0)

    def test_only_the_selected_sites_need_an_observatory(self):
        Observatory.objects.filter(obscode='W85').delete()

        cpt = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=cpt')
        lsc = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=lsc&sites=cpt')

        self.assertIn('id="cadence-window"', cpt.content.decode())
        self.assertIn('LSC (W85)', lsc.content.decode())
        self.assertNotIn('CPT (K91)', lsc.content.decode())
        self.assertNotIn('id="nonsidereal-airmass"', lsc.content.decode())

    def test_observatory_without_a_position_counts_as_missing(self):
        Observatory.objects.filter(obscode='W85').update(lat=None)

        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=lsc')
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('LSC (W85)', content)
        self.assertIn('seed_lco_observatories', content)

    def test_plan_adds_one_copy_of_plotlyjs(self):
        # The bundle is 4.6 MB; the cadence figure uses the copy that the airmass figure above it has loaded
        bundle_start = get_plotlyjs()[:100]
        without_plan = self.client.get(self.url).content.decode()
        with_plan = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3').content.decode()

        self.assertIn('id="cadence-window"', with_plan)
        self.assertEqual(with_plan.count(bundle_start), without_plan.count(bundle_start) + 1)

    def test_site_selection(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=cpt')
        content = response.content.decode()

        self.assertIn('id="cadence-window"', content)
        # Only the selected site is plotted
        self.assertIn('"name":"CPT"', content)
        self.assertNotIn('"name":"LSC"', content)
        self.assertNotIn('"name":"COJ"', content)

    def test_unknown_site_shows_form_error(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&sites=xxx')
        content = response.content.decode()

        self.assertIn('not one of the available choices', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)

    def test_not_observable(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=1.0')
        content = response.content.decode()

        self.assertIn('not observable', content)
        self.assertIn('id="nonsidereal-airmass"', content)
        self.assertNotIn('id="cadence-window"', content)

    def test_end_before_start_shows_form_error(self):
        response = self.client.get(self.url + '?start_time=2025-05-11&end_time=2025-05-10')
        content = response.content.decode()

        self.assertIn('Start time must be before end time', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)

    def test_range_longer_than_7_days_shows_form_error(self):
        # A longer range is sampled so coarsely that samples from different nights join into false windows
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-18&airmass=3&sites=lsc')
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('cannot be longer than 7 days', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)

    def test_7_day_range_is_planned(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-17&airmass=3&sites=lsc')
        content = response.content.decode()

        self.assertNotIn('cannot be longer than', content)
        self.assertIn('id="cadence-window"', content)

    def test_same_start_and_end_date_plans_that_day(self):
        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-10&airmass=3&sites=lsc')
        one_day = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=3&sites=lsc')

        self.assertEqual(response.status_code, 200)
        self.assertIn('id="cadence-window"', response.content.decode())
        self.assertEqual(response.context['window_summary'], one_day.context['window_summary'])

    def test_range_shorter_than_the_sampling_interval(self):
        # A single sample, observable from LSC, gives a zero-width interval that no cadence window can be built from
        response = self.client.get(
            self.url + '?start_time=2025-05-10T00:00&end_time=2025-05-10T00:10&airmass=3&sites=lsc'
        )
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('not observable', content)
        self.assertNotIn('id="cadence-window"', content)

    def test_airmass_box_starts_at_2_5(self):
        response = self.client.get(self.url)

        self.assertIn('value="2.5"', response.content.decode())

    def test_blank_airmass_means_2_5(self):
        blank = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=&sites=cpt')
        explicit = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=2.5&sites=cpt')
        loose = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=10&sites=cpt')

        self.assertTrue(explicit.context['window_summary'])
        self.assertEqual(blank.context['window_summary'], explicit.context['window_summary'])
        self.assertNotEqual(blank.context['window_summary'], loose.context['window_summary'])
        self.assertIn('value="2.5"', blank.content.decode())

    def test_airmass_99_means_no_limit(self):
        # sec z passes 99 about half a degree above the horizon, so a literal limit of 99 would close the window sooner
        no_limit = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=99&sites=cpt')
        higher = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=500&sites=cpt')
        literal = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11&airmass=98&sites=cpt')

        self.assertTrue(no_limit.context['window_summary'])
        self.assertEqual(no_limit.context['window_summary'], higher.context['window_summary'])
        self.assertNotEqual(no_limit.context['window_summary'], literal.context['window_summary'])

    def test_airmass_below_1_shows_form_error(self):
        for airmass in ('0', '-0.5', '0.5'):
            with self.subTest(airmass=airmass):
                response = self.client.get(self.url + f'?start_time=2025-05-10&end_time=2025-05-11&airmass={airmass}')
                content = response.content.decode()

                self.assertEqual(response.status_code, 200)
                self.assertIn('greater than or equal to 1', content)
                self.assertNotIn('id="nonsidereal-airmass"', content)

    def test_missing_orbital_elements_shows_message(self):
        Target.objects.filter(pk=self.target.pk).update(perihdist=None, epoch_of_perihelion=None)

        response = self.client.get(self.url + '?start_time=2025-05-10&end_time=2025-05-11')
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('Epoch of Perihelion, Perihelion Distance', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)

    def test_dates_outside_the_spice_kernels_show_message(self):
        response = self.client.get(self.url + '?start_time=2205-05-10&end_time=2205-05-11&sites=lsc')
        content = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertIn('could not be computed', content)
        self.assertNotIn('id="nonsidereal-airmass"', content)


class TestVisibilityFigures(SimpleTestCase):
    def setUp(self):
        self.t0 = datetime(2026, 9, 16, 9, 0)
        self.hour = timedelta(hours=1)
        self.times = [self.t0 + i * self.hour for i in range(4)]

    def test_airmass_figure_one_trace_per_site(self):
        visibility = {'COJ': (self.times, [1.5, 1.2, None, None]), 'CPT': (self.times, [None, None, 2.0, 1.8])}

        fig = airmass_figure(visibility)

        self.assertEqual([trace.name for trace in fig.data], ['COJ', 'CPT'])
        self.assertEqual(list(fig.data[0].x), self.times)
        self.assertEqual(list(fig.data[1].y), [None, None, 2.0, 1.8])
        self.assertEqual(fig.layout.yaxis.autorange, 'reversed')

    def test_airmass_figure_cuts_the_axis_off_at_15_deg_altitude(self):
        visibility = {'COJ': (self.times, [57.3, 5.8, 1.2, None])}

        fig = airmass_figure(visibility)

        # sec z at 15 deg altitude at the bottom of the reversed axis; the samples themselves are untouched
        self.assertAlmostEqual(fig.layout.yaxis.range[0], 3.864, places=3)
        self.assertLess(fig.layout.yaxis.range[1], 1.0)
        self.assertEqual(list(fig.data[0].y), [57.3, 5.8, 1.2, None])

    def test_airmass_figure_axis_at_the_cut_off_is_left_to_autorange(self):
        visibility = {'COJ': (self.times, [MAX_PLOTTED_AIRMASS, 2.0, 1.2, None])}

        fig = airmass_figure(visibility)

        self.assertEqual(fig.layout.yaxis.autorange, 'reversed')
        self.assertIsNone(fig.layout.yaxis.range)

    def test_airmass_figure_greys_out_sites_with_no_visibility(self):
        visibility = {'COJ': (self.times, [None] * 4), 'OGG': (self.times, [None, 1.3, 1.1, None])}

        fig = airmass_figure(visibility)

        self.assertEqual([(trace.name, trace.visible) for trace in fig.data], [('COJ', 'legendonly'), ('OGG', True)])

    def test_airmass_figure_marks_each_sample(self):
        # A line alone draws nothing for a sample with None on both sides, which is every observable sample
        # once a long range has coarsened the sampling interval past the nightly window
        fig = airmass_figure({'LSC': (self.times, [None, 1.5, None, None])})

        self.assertEqual(fig.data[0].mode, 'lines+markers')

    def test_airmass_figure_runs_to_the_interpolated_window_edges(self):
        # With margins the line is carried to each window edge: here the target sets through airmass 2
        # (30 deg altitude) three quarters of the way from the second sample to the third
        altitudes = [36.0, 36.0, 28.0, 20.0]
        dark = [-60.0] * 4
        visibility = {
            'LSC': (self.times, airmass_samples(altitudes, dark, 2.0), observability_margins(altitudes, dark, 2.0))
        }

        fig = airmass_figure(visibility, airmass_limit=2.0)

        edge = self.times[1] + 0.75 * self.hour
        self.assertEqual(list(fig.data[0].x), [self.times[0], self.times[1], edge, self.times[2], self.times[3]])
        self.assertAlmostEqual(fig.data[0].y[2], 2.0, places=9)
        self.assertEqual(list(fig.data[0].y[3:]), [None, None])
        # Dots mark the samples only, not the added edge point
        self.assertEqual(list(fig.data[0].marker.size), [4, 4, 0, 4, 4])
        self.assertEqual(visibility_windows(visibility)['LSC'], [(self.times[0], edge)])

    def test_airmass_figure_cuts_the_axis_off_for_an_edge_beyond_it(self):
        # No sample is beyond the cut-off, but the line now runs on to the airmass limit of 5
        altitudes = [40.0, 30.0, 5.0, 2.0]
        dark = [-60.0] * 4
        visibility = {
            'LSC': (self.times, airmass_samples(altitudes, dark, 5.0), observability_margins(altitudes, dark, 5.0))
        }

        fig = airmass_figure(visibility, airmass_limit=5.0)

        self.assertAlmostEqual(max(y for y in fig.data[0].y if y is not None), 5.0, places=9)
        self.assertAlmostEqual(fig.layout.yaxis.range[0], 3.864, places=3)

    def test_cadence_figure_bars_and_midpoint(self):
        windows = {'COJ': [(self.t0, self.t0 + self.hour)], 'CPT': [(self.t0 + 2 * self.hour, self.t0 + 3 * self.hour)]}
        window = CadenceWindow(
            start=self.t0,
            end=self.t0 + 3 * self.hour,
            midpoint=self.t0 + 1.5 * self.hour,
            duration=3 * self.hour,
            coverage=windows['COJ'] + windows['CPT'],
            gaps=[(self.t0 + self.hour, self.t0 + 2 * self.hour)],
        )

        fig = cadence_figure(windows, window, self.t0 - self.hour, self.t0 + 4 * self.hour)

        bars = [(trace.y[0], trace.base[0], trace.x[0]) for trace in fig.data]
        self.assertEqual(
            bars,
            [
                ('COJ', self.t0, 3600000.0),
                ('CPT', self.t0 + 2 * self.hour, 3600000.0),
                ('All sites', self.t0, 3600000.0),
                ('All sites', self.t0 + 2 * self.hour, 3600000.0),
            ],
        )
        self.assertEqual([shape.x0 for shape in fig.layout.shapes], [window.midpoint])
        self.assertEqual(fig.layout.xaxis.type, 'date')

    def test_cadence_figure_repeats_the_window_across_the_sampled_range(self):
        # Two days from 00:00 UTC for a site whose night straddles 00:00 UTC: two part-nights and a whole one
        day = datetime(2026, 9, 16)
        nights = [
            (day, day + 6 * self.hour),
            (day + 21 * self.hour, day + 30 * self.hour),
            (day + 45 * self.hour, day + 48 * self.hour),
        ]
        window = cadence_window(nights)

        fig = cadence_figure({'TFN': nights}, window, day, day + 48 * self.hour)

        bars = {'TFN': [], 'All sites': []}
        for trace in fig.data:
            bars[trace.y[0]].append((trace.base[0], trace.base[0] + timedelta(milliseconds=trace.x[0])))
        # Every bar of the site has the window under it, and nothing is drawn beyond the last sample
        self.assertEqual(bars['All sites'], nights)
        self.assertEqual(bars['TFN'], nights)
        self.assertEqual([shape.x0 for shape in fig.layout.shapes], [day + 1.5 * self.hour, day + 25.5 * self.hour])
        # One label, on the first midpoint: one per line would overlap on a week-long plan
        self.assertEqual([annotation.x for annotation in fig.layout.annotations], [day + 1.5 * self.hour])
        self.assertLessEqual(fig.layout.xaxis.range[0], day)
        self.assertGreaterEqual(fig.layout.xaxis.range[1], day + 48 * self.hour)

    def test_sampling_interval(self):
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(days=1)), 15)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(days=3)), 15)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(days=7)), 30)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(days=30)), 130)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(days=1), minimum=10), 10)

    def test_sampling_interval_keeps_to_the_sample_limit(self):
        # The limit is set so that the longest range the form accepts is sampled every 30 minutes
        self.assertEqual(MAX_PLAN_RANGE / timedelta(minutes=30) + 1, MAX_SAMPLES_PER_SITE)
        for minutes in (5040, 5041, 6720, 6721, 10080):
            with self.subTest(minutes=minutes):
                interval = sampling_interval(self.t0, self.t0 + timedelta(minutes=minutes))
                self.assertLessEqual(minutes // interval + 1, MAX_SAMPLES_PER_SITE)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(minutes=5040)), 15)
        self.assertEqual(sampling_interval(self.t0, self.t0 + timedelta(minutes=5041)), 20)

    def test_window_summary(self):
        window = CadenceWindow(
            start=self.t0,
            end=self.t0 + 23 * self.hour,
            midpoint=self.t0 + 11.5 * self.hour,
            duration=23 * self.hour,
            coverage=[],
            gaps=[(datetime(2026, 9, 16, 17, 15), datetime(2026, 9, 16, 17, 30))],
        )

        self.assertEqual(
            window_summary(window),
            '09:00–08:00 UTC (23.0 h): midpoint 20:30 UTC ± 11.5 h; gaps within the window: 17:15–17:30 UTC',
        )


class TestJPLSBDBQuery(TestCase):
    def setUp(self):
        self.query = JPLSBDBQuery(orbit_class='IEO', orbital_constraints=['q<1.3', 'i<10.5'])
        self.base_url = 'https://ssd-api.jpl.nasa.gov/sbdb_query.api'
        self.fields = [
            'pdes',
            'prefix',
            'epoch_mjd',
            'e',
            'a',
            'q',
            'i',
            'om',
            'w',
            'tp',
            'H',
            'G',
            'M1',
            'K1',
            'condition_code',
            'data_arc',
            'n_obs_used',
        ]
        self.maxDiff = None

        self.existing_target, _ = Target.objects.get_or_create(
            name='99942',
            defaults=dict(
                type='NON_SIDEREAL',
                permissions='PUBLIC',
                scheme='MPC_MINOR_PLANET',
                epoch_of_elements=60000.0,
                arg_of_perihelion=1.0,
                lng_asc_node=2.0,
                inclination=3.0,
                semimajor_axis=4.0,
                eccentricity=0.1,
                perihdist=0.9,
                epoch_of_perihelion=61000.0,
                abs_mag=19.1,
                slope=0.24,
            ),
        )

        # Load sample response JSON from file
        test_json_fp = files('solsys_code.tests.data').joinpath('test_query_jplsbdb.json')
        self.test_json = json.loads(test_json_fp.read_text())

    def test_default_constraints_when_no_inputs(self):
        query = JPLSBDBQuery()
        self.assertEqual(query.orbital_constraints, ['e|GE|1.2'])

    def test_translate_constraints(self):
        raw = ['q<1.3', 'i<=10.5', '6<=H<=7', '9<a<14']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['q|LT|1.3', 'i|LE|10.5', 'H|RG|6|7', 'a|RE|9|14']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_gt_like(self):
        raw = ['q>1.3', 'i>=10.5', '6>=H>=7', '9>a>14']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['q|GT|1.3', 'i|GE|10.5', 'H|RG|7|6', 'a|RE|14|9']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_is_defined(self):
        raw = ['rot_per IS DEFINED', 'rot_per<=4.2']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['rot_per|DF', 'rot_per|LE|4.2']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_not_defined(self):
        raw = [
            'rot_per IS NOT DEFINED',
        ]
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = [
            'rot_per|ND',
        ]
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_both_defined_and_not(self):
        raw = ['rot_per IS NOT DEFINED', 'H IS DEFINED']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['rot_per|ND', 'H|DF']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_equals(self):
        raw = ['condition_code == 0', 'source == ORB']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['condition_code|EQ|0', 'source|EQ|ORB']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_not_equals(self):
        raw = ['condition_code != 9', 'source != MPC:mpo']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['condition_code|NE|9', 'source|NE|MPC:mpo']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_both_equals_and_not(self):
        raw = ['condition_code == 8', 'source != MPC:mpo']
        query = JPLSBDBQuery(orbital_constraints=raw)
        expected = ['condition_code|EQ|8', 'source|NE|MPC:mpo']
        self.assertEqual(query.orbital_constraints, expected)

    def test_translate_constraints_invalid_is_defined(self):
        # The code this is trying to test (lines 436--438) is actually unreachable...
        raw = [
            ' is defined',
        ]
        with self.assertRaises(ValueError):
            foo = JPLSBDBQuery(orbital_constraints=raw)
            self.assertEqual(foo.orbital_constraints, '42')

    def test_translate_constraints_invalid_is_not_defined(self):
        raw = [
            ' is not defined',
        ]
        with self.assertRaises(ValueError):
            foo = JPLSBDBQuery(orbital_constraints=raw)
            self.assertEqual(foo.orbital_constraints, '42')

    def test_translate_constraints_invalid(self):
        raw = [
            'foo bar biff splod',
        ]
        with self.assertRaises(ValueError):
            foo = JPLSBDBQuery(orbital_constraints=raw)
            self.assertEqual(foo.orbital_constraints, '42')

    def test_translate_constraints_comp_mismatch1(self):
        raw = [
            '6 > H < 7',
        ]
        with self.assertRaises(ValueError):
            _ = JPLSBDBQuery(orbital_constraints=raw)

    def test_translate_constraints_comp_mismatch2(self):
        raw = [
            '6 < H > 7',
        ]
        with self.assertRaises(ValueError):
            _ = JPLSBDBQuery(orbital_constraints=raw)

    def test_translate_constraints_comp_mismatch3(self):
        raw = [
            '6 >= H <= 7',
        ]
        with self.assertRaises(ValueError):
            _ = JPLSBDBQuery(orbital_constraints=raw)

    def test_translate_constraints_comp_mismatch4(self):
        raw = [
            '6 <= H >= 7',
        ]
        with self.assertRaises(ValueError):
            _ = JPLSBDBQuery(orbital_constraints=raw)

    def test_translate_constraints_comp_mismatch5(self):
        raw = [
            '6 <= H < 7',
        ]
        with self.assertRaises(ValueError):
            _ = JPLSBDBQuery(orbital_constraints=raw)

    def test_build_query_url(self):
        url = self.query.build_query_url()
        self.assertTrue(url.startswith(self.base_url))
        self.assertIn('fields=', url)
        self.assertIn('sb-class=IEO', url)
        self.assertIn('sb-cdata=', url)

        # Parse sb-cdata from URL
        parsed = urlparse(url)
        query_params = parse_qs(parsed.query)
        sb_cdata_encoded = query_params.get('sb-cdata', [None])[0]
        self.assertIsNotNone(sb_cdata_encoded, 'sb-cdata not found in URL')

        sb_cdata_json = json.loads(unquote(sb_cdata_encoded))
        self.assertIn('AND', sb_cdata_json)
        self.assertIn('q|LT|1.3', sb_cdata_json['AND'])
        self.assertIn('i|LT|10.5', sb_cdata_json['AND'])

    @patch('requests.get')
    def test_run_query_success(self, mock_get):
        mock_response = Mock()
        mock_response.ok = True
        mock_response.json.return_value = self.test_json
        mock_get.return_value = mock_response

        results = self.query.run_query()
        self.assertIsInstance(results, dict)
        self.assertIn('fields', results)
        self.assertEqual(self.fields, results['fields'])
        self.assertIn('data', results)

    @patch('requests.get')
    def test_run_query_failure(self, mock_get):
        mock_response = Mock()
        mock_response.ok = False
        mock_response.status_code = 500
        mock_get.return_value = mock_response

        results = self.query.run_query()
        self.assertIsNone(results)

    def test_parse_results_valid(self):
        table = self.query.parse_results(self.test_json)
        self.assertIsInstance(table, QTable)
        self.assertEqual(table.colnames, self.test_json['fields'])
        self.assertEqual(len(table), len(self.test_json['data']))
        self.assertEqual(table['pdes'][0], self.test_json['data'][0][0])

    def test_parse_results_empty(self):
        empty_table = self.query.parse_results({})
        self.assertIsInstance(empty_table, QTable)
        self.assertEqual(len(empty_table), 0)

        none_table = self.query.parse_results(None)
        self.assertIsInstance(none_table, QTable)
        self.assertEqual(len(none_table), 0)

    def _set_results_table(self, rows):
        self.query.results_table = QTable(rows=rows)

    def test_create_target_asteroid(self):
        asteroid_row = [
            {
                'pdes': '12345',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            }
        ]
        self._set_results_table(asteroid_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='12345')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_MINOR_PLANET')
        self.assertEqual(t.abs_mag, 14.1)
        self.assertEqual(t.slope, 0.15)
        self.assertEqual(t.semimajor_axis, 2.5)
        self.assertEqual(t.epoch_of_perihelion, 61000.0)

    def test_create_target_asteroid2(self):
        asteroid_row = [
            {
                'pdes': '2025 X5',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            }
        ]
        self._set_results_table(asteroid_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='2025 X5')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_MINOR_PLANET')
        self.assertEqual(t.abs_mag, 14.1)
        self.assertEqual(t.slope, 0.15)
        self.assertEqual(t.semimajor_axis, 2.5)
        self.assertEqual(t.epoch_of_perihelion, 61000.0)

    def test_create_target_asteroid3(self):
        # Tests if default slope (G) parameter is created if not present
        asteroid_row = [
            {
                'pdes': '2025 X5',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': '2461000.5',
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': None,
                'M1': None,
                'K1': None,
            }
        ]
        self._set_results_table(asteroid_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='2025 X5')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_MINOR_PLANET')
        self.assertEqual(t.abs_mag, 14.1)
        self.assertEqual(t.slope, 0.15)
        self.assertEqual(t.semimajor_axis, 2.5)
        self.assertEqual(t.epoch_of_perihelion, 61000.0)

    def test_create_target_asteroid4(self):
        # Tests if epoch_of_perihelion parameter is created if not present
        asteroid_row = [
            {
                'pdes': '2025 X5',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': None,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.24,
                'M1': None,
                'K1': None,
            }
        ]
        self._set_results_table(asteroid_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='2025 X5')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_MINOR_PLANET')
        self.assertEqual(t.abs_mag, 14.1)
        self.assertEqual(t.slope, 0.24)
        self.assertEqual(t.semimajor_axis, 2.5)
        self.assertEqual(t.epoch_of_perihelion, None)

    def test_create_target_periodic_comet(self):
        periodic_comet_row = [
            {
                'pdes': '40P',
                'prefix': 'P',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 4.1,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 15.0,
                'K1': 4.0,
            }
        ]
        self._set_results_table(periodic_comet_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='40P')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_COMET')
        self.assertEqual(t.abs_mag, 15.0)
        self.assertEqual(t.slope, 4.0)
        self.assertEqual(t.semimajor_axis, 4.1)
        self.assertEqual(t.epoch_of_perihelion, 61000.0)

    def test_create_target_longperiod_comet(self):
        periodic_comet_row = [
            {
                'pdes': '2021 S3',
                'prefix': 'C',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 100000.0,
                'e': 0.99,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 13.0,
                'K1': 2.0,
            }
        ]
        self._set_results_table(periodic_comet_row)

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(after, before + 1)
        self.assertEqual(len(new_targets), 1)

        t = Target.objects.get(name='C/2021 S3')
        self.assertEqual(t.type, 'NON_SIDEREAL')
        self.assertEqual(t.scheme, 'MPC_COMET')
        self.assertEqual(t.abs_mag, 13.0)
        self.assertEqual(t.slope, 2.0)
        self.assertEqual(t.semimajor_axis, 100000.0)
        self.assertEqual(t.epoch_of_perihelion, 61000.0)

    def test_does_not_duplicate_existing_target(self):
        duplicate_row = [
            {
                'pdes': '99942',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            }
        ]
        self._set_results_table(duplicate_row)
        expected_num_new_targets = 0

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), expected_num_new_targets)
        self.assertEqual(after, before)
        self.assertEqual(Target.objects.filter(name='99942').count(), 1)

    def test_multiple_rows_creates_all_unique_targets(self):
        rows = [
            {
                'pdes': '12345',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            },
            {
                'pdes': '2021 S3',
                'prefix': 'C',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 100000.0,
                'e': 0.99,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 13.0,
                'K1': 2.0,
            },
            {
                'pdes': '40P',
                'prefix': 'P',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 4.1,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 15.0,
                'K1': 4.0,
            },
            {
                'pdes': '2016 P5',
                'prefix': 'P',
                'epoch_mjd': '59604',
                'e': '.05782617848139004',
                'a': '4.704576675254504',
                'q': '4.432528984751853',
                'i': '7.03721301721883',
                'om': '185.406425937313',
                'w': '34.9768095094869',
                'tp': '2460096.977777302902',
                'H': None,
                'G': None,
                'M1': '7.7',
                'K1': '16.5',
                'condition_code': '0',
                'data_arc': '7767',
                'n_obs_used': 233,
            },
        ]
        self._set_results_table(rows)
        expected_num_new_targets = 4

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), expected_num_new_targets)
        self.assertEqual(after, before + expected_num_new_targets)

        self.assertTrue(Target.objects.filter(name='12345').exists())
        self.assertTrue(Target.objects.filter(name='C/2021 S3').exists())
        self.assertTrue(Target.objects.filter(name='40P').exists())
        self.assertTrue(Target.objects.filter(name='P/2016 P5').exists())

    def test_multiple_rows_with_duplicates_only_creates_once_per_target(self):
        rows = [
            {
                'pdes': '99942',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            },
            {
                'pdes': '12345',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            },
            {
                'pdes': '12345',
                'prefix': None,
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 2.5,
                'e': 0.2,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': 14.1,
                'G': 0.15,
                'M1': None,
                'K1': None,
            },
            {
                'pdes': '2021 S3',
                'prefix': 'C',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 100000.0,
                'e': 0.99,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 13.0,
                'K1': 2.0,
            },
            {
                'pdes': '2021 S3',
                'prefix': 'C',
                'w': 10.0,
                'om': 20.0,
                'i': 5.0,
                'a': 100000.0,
                'e': 0.99,
                'epoch_mjd': 61000.0,
                'q': 2.0,
                'tp': 2461000.5,
                'condition_code': '0',
                'data_arc': 100,
                'n_obs_used': 25,
                'H': None,
                'G': None,
                'M1': 13.0,
                'K1': 2.0,
            },
        ]
        self._set_results_table(rows)
        expected_num_new_targets = 2

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), expected_num_new_targets)
        self.assertEqual(after, before + expected_num_new_targets)

        self.assertEqual(Target.objects.filter(name='99942').count(), 1)
        self.assertEqual(Target.objects.filter(name='12345').count(), 1)
        self.assertEqual(Target.objects.filter(name='C/2021 S3').count(), 1)

    def test_empty_results_table(self):
        self._set_results_table([])

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), 0)
        self.assertEqual(after, before)

    def test_null_results_table(self):
        self.query.results_table = None

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), 0)
        self.assertEqual(after, before)

    def test_missing_results_table_attribute(self):
        if hasattr(self.query, 'results_table'):
            delattr(self.query, 'results_table')

        before = Target.objects.count()
        new_targets = self.query.create_targets()
        after = Target.objects.count()

        self.assertEqual(len(new_targets), 0)
        self.assertEqual(after, before)
