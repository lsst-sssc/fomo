"""Tests for the live "currently passing" Rubin ToO Scout view.

These are DB-backed and exercise :class:`solsys_code.scout_views.RubinTooScoutListView`
against real ``tom_jpl.models.ScoutDetail`` rows, confirming the view lists only
candidates that pass all Section 2.1 filters.

Note: requires ``tom_jpl>=0.3.0`` (vmag/rate/ra/dec/t_ephem fields and
``ScoutDetailHistory``). Run e.g.::

    python manage.py test solsys_code.tests.test_scout_views
"""

from unittest import mock

from django.contrib.auth.models import AnonymousUser
from django.test import RequestFactory, TestCase
from django.urls import reverse
from tom_jpl.jpl import ScoutDataService
from tom_jpl.models import ScoutDetail, ScoutDetailHistory
from tom_targets.models import Target

from solsys_code.rubin_too import passes_filters

# A ScoutDetail field set that passes every Section 2.1 filter (Northern, dec > 0).
PASSING_DETAIL = dict(
    neo_score=99,
    geocentric_score=1,
    impact_rating=3,
    rms=0.5,
    num_obs=6,
    arc=2.0 / 24.0,
    vmag=21.7,
    uncertainty_p1=70.0,
    rate=10.0,
    dec=10.0,
    ra=133.5,
)


class RubinTooScoutListViewTest(TestCase):
    def setUp(self):
        self.url = reverse('scout_rubin_too')

        passing_target = Target.objects.create(name='PASS1', type=Target.NON_SIDEREAL, abs_mag=25.0)
        ScoutDetail.objects.create(target=passing_target, **PASSING_DETAIL)

        # Identical except the sky-motion rate now exceeds the 25 arcsec/min cut.
        failing_target = Target.objects.create(name='FAIL1', type=Target.NON_SIDEREAL, abs_mag=25.0)
        failing_detail = dict(PASSING_DETAIL, rate=30.0)
        ScoutDetail.objects.create(target=failing_target, **failing_detail)

    def test_lists_only_passing_candidates(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'PASS1')
        self.assertNotContains(response, 'FAIL1')
        self.assertEqual(response.context['num_passing'], 1)
        self.assertEqual(response.context['num_total'], 2)

    def test_arc_displayed_in_hours(self):
        response = self.client.get(self.url)
        # arc stored as 2/24 days should be annotated as 2.0 hours for display.
        passing = response.context['scout_details']
        self.assertEqual(len(passing), 1)
        self.assertAlmostEqual(passing[0].arc_hours, 2.0)


# --- End-to-end ingest fixtures -------------------------------------------------------
# A raw Scout API object whose parsed detail satisfies the Rubin ToO Section 2.1 filters.
# Kept inline (rather than importing tom_jpl's test helpers) so this module does not pull
# in factory_boy, which need not be installed in the FOMO environment.
_SCOUT_SIGNATURE = {'source': 'NASA/JPL Scout API', 'version': '1.3'}

_PASSING_SCOUT_OBJECT = {
    'objectName': 'ZTF10BL',
    'neoScore': 100,
    'neo1kmScore': 0,
    'phaScore': 0,
    'ieoScore': 0,
    'geocentricScore': 1,
    'rating': 4,
    'unc': '1400',
    'uncP1': '1500',
    'caDist': '0.98',
    'arc': '2.0',
    'nObs': 8,
    'rmsN': '0.12',
    'Vmag': '21.9',
    'rate': '1.9',
    'ra': '08:54',
    'dec': '+28',
    'tEphem': '2026-02-11 16:30',
    'lastRun': '2026-02-11 22:45',
}

_SCOUT_ORBITS = {
    'fields': [
        'idx',
        'epoch',
        'ec',
        'qr',
        'tp',
        'om',
        'w',
        'inc',
        'H',
        'dca',
        'tca',
        'moid',
        'vinf',
        'geoEcc',
        'impFlag',
    ],
    'data': [
        [
            0,
            '2461079.712931752',
            '8.855752093403347E-01',
            '4.998861947435592E-01',
            '2461038.529885748',
            '1.3898404962804094E+02',
            '2.6665272638172337E+02',
            '1.4692644033445657E+01',
            '25.402927',
            '4.34144690247134E-03',
            '2.4610794091831E+06',
            '1.971147172E-03',
            '2.790457665E+01',
            '1.278753791E+03',
            0,
        ]
    ],
    'count': '1',
}

_PERMISSIVE_INPUT_PARAMETERS = {
    'ca_dist_min': None,
    'data_service': 'Scout',
    'geo_score_max': 5,
    'impact_rating_min': None,
    'neo_score_min': None,
    'pha_score_min': None,
    'pos_unc_max': None,
    'pos_unc_min': None,
    'query_name': '',
    'query_save': False,
    'tdes': '',
}


def _scout_api_get(summary_object, detail_object):
    """Return a ``requests.get`` replacement answering the Scout summary and per-object calls."""
    summary_payload = {'signature': _SCOUT_SIGNATURE, 'count': 1, 'data': [summary_object]}
    detail_payload = dict(detail_object, signature=_SCOUT_SIGNATURE)

    def _get(url, data=None, **kwargs):
        payload = detail_payload if (data and data.get('tdes')) else summary_payload
        response = mock.Mock()
        response.json.return_value = payload
        return response

    return _get


def _ingest_scout_object(summary_object, detail_object):
    """Run the real ``ScoutDataService`` query/parse/save chain against a mocked Scout API.

    Patches ``requests.get`` at the HTTP boundary so ``query_targets``/``to_target`` do
    their normal work, landing rows in ``ScoutDetail`` (current state) and
    ``ScoutDetailHistory`` (append-only, deduped on ``(target, last_run)``). Shared by
    the end-to-end ingest tests below so a lifecycle can be replayed across several
    distinct snapshots of the same object (each with its own ``lastRun``).
    """
    ds = ScoutDataService()
    fake_get = _scout_api_get(summary_object, detail_object)
    with mock.patch('tom_jpl.jpl.requests.get', side_effect=fake_get):
        targets_data = ds.query_targets(dict(_PERMISSIVE_INPUT_PARAMETERS))

    request = RequestFactory().get('/')
    request.user = AnonymousUser()
    with mock.patch('tom_dataservices.dataservices.messages'):
        for target_data in targets_data:
            ds.to_target(target_data, request=request)


class RubinTooScoutIngestEndToEndTest(TestCase):
    """Mocked Scout API -> real ingest -> DB -> live view.

    Drives the whole pipeline: ``requests.get`` is patched so the real
    ``ScoutDataService`` query/parse/save chain runs, then the view is requested to
    confirm the ingested candidate is listed as passing.
    """

    def test_ingested_candidate_appears_in_view(self):
        detail_object = dict(_PASSING_SCOUT_OBJECT, orbits=_SCOUT_ORBITS)
        _ingest_scout_object(_PASSING_SCOUT_OBJECT, detail_object)

        self.assertEqual(ScoutDetail.objects.count(), 1)

        response = self.client.get(reverse('scout_rubin_too'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'ZTF10BL')
        self.assertEqual(response.context['num_passing'], 1)


# --- Lifecycle fixtures ----------------------------------------------------------------
# The same candidate (ZTF10BL) at an earlier `lastRun`, failing every Section 2.1 filter --
# its first Scout listing, before enough observations have accumulated to pin down the orbit.
_ANNOUNCED_SCOUT_OBJECT = dict(
    _PASSING_SCOUT_OBJECT,
    neoScore=80,
    geocentricScore=4,
    rating=1,
    rmsN='1.4',
    nObs=3,
    arc='0.5',
    Vmag='20.2',
    uncP1='25',
    tEphem='2026-02-08 06:00',
    lastRun='2026-02-08 10:00',
)


class RubinTooScoutStatsViewTest(TestCase):
    """Per-year first-pass aggregation view."""

    def test_empty_no_history(self):
        response = self.client.get(reverse('scout_rubin_too_stats'))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['years'], [])
        self.assertEqual(response.context['combined_by_year'], [])

    def test_first_pass_counted_in_correct_year(self):
        # Ingest the same candidate twice: failing first, then passing.
        # Both snapshots are in 2026, so the first-pass event lands in 2026.
        _ingest_scout_object(_ANNOUNCED_SCOUT_OBJECT, dict(_ANNOUNCED_SCOUT_OBJECT, orbits=_SCOUT_ORBITS))
        _ingest_scout_object(_PASSING_SCOUT_OBJECT, dict(_PASSING_SCOUT_OBJECT, orbits=_SCOUT_ORBITS))

        response = self.client.get(reverse('scout_rubin_too_stats'))
        self.assertEqual(response.status_code, 200)

        years = response.context['years']
        combined = response.context['combined_by_year']
        self.assertEqual(years, [2026])
        self.assertEqual(combined, [1])

        # Every per-filter row should show exactly 1 first-pass event in 2026
        # (the announced snapshot fails every filter; the passing snapshot satisfies them all).
        for row in response.context['filter_rows']:
            self.assertEqual(row['counts'], [1], msg=f'filter {row["key"]} expected 1 first-pass event')

    def test_already_passing_at_year_start_not_recounted(self):
        # Ingest only the passing snapshot — no prior failing row.
        # The transition is (absent → passing) on the very first row: should still count once.
        _ingest_scout_object(_PASSING_SCOUT_OBJECT, dict(_PASSING_SCOUT_OBJECT, orbits=_SCOUT_ORBITS))

        response = self.client.get(reverse('scout_rubin_too_stats'))
        self.assertEqual(response.context['combined_by_year'], [1])


class RubinTooScoutLifecycleTest(TestCase):
    """Drive one candidate through announce -> first Rubin ToO pass -> retirement.

    Each stage ingests a distinct snapshot (own ``lastRun``) of the same object, so
    ``ScoutDetailHistory`` accumulates one row per stage -- the temporal trail the
    still-to-build per-year first-pass aggregation view will walk.
    """

    def _ingest(self, scout_object):
        detail_object = dict(scout_object, orbits=_SCOUT_ORBITS)
        _ingest_scout_object(scout_object, detail_object)
        return ScoutDetail.objects.get(target__name=scout_object['objectName'])

    def test_announce_pass_and_retire(self):
        # 1. Announced: listed by Scout, but fails every Section 2.1 filter.
        announced = self._ingest(_ANNOUNCED_SCOUT_OBJECT)
        self.assertFalse(passes_filters(announced))
        self.assertTrue(announced.active)

        # 2. Update: a later snapshot of the same object now passes every filter --
        # the first-pass event that should trigger a Rubin ToO.
        passing = self._ingest(_PASSING_SCOUT_OBJECT)
        self.assertEqual(passing.pk, announced.pk)  # same ScoutDetail row, updated in place
        self.assertTrue(passes_filters(passing))
        self.assertTrue(passing.active)

        target = passing.target
        history = list(ScoutDetailHistory.objects.filter(target=target).order_by('last_run'))
        self.assertEqual(len(history), 2)
        self.assertFalse(passes_filters(history[0]))
        self.assertTrue(passes_filters(history[1]))

        response = self.client.get(reverse('scout_rubin_too'))
        self.assertContains(response, 'ZTF10BL')
        self.assertEqual(response.context['num_passing'], 1)

        # 3. Retired: Scout stops listing it. This mirrors the outcome of `updatescout`'s
        # reconcile phase (`ScoutDetail.objects.filter(pk=...).update(active=False)` for
        # candidates absent from the roster) without re-running the whole management command.
        # History rows must survive the sweep untouched.
        ScoutDetail.objects.filter(pk=passing.pk).update(active=False)

        retired = ScoutDetail.objects.get(pk=passing.pk)
        self.assertFalse(retired.active)
        self.assertEqual(ScoutDetailHistory.objects.filter(target=target).count(), 2)

        response = self.client.get(reverse('scout_rubin_too'))
        self.assertNotContains(response, 'ZTF10BL')
        self.assertEqual(response.context['num_passing'], 0)
        self.assertEqual(response.context['num_total'], 0)


class ScoutTargetListFilterTest(TestCase):
    """The main target list gains a 'Scout' quick filter (``ScoutTargetFilterSet``)."""

    def setUp(self):
        self.url = '/targets/'
        active = Target.objects.create(name='ACTIVE1', type=Target.NON_SIDEREAL, abs_mag=25.0)
        ScoutDetail.objects.create(target=active, active=True, **PASSING_DETAIL)
        retired = Target.objects.create(name='RETIRED1', type=Target.NON_SIDEREAL, abs_mag=25.0)
        ScoutDetail.objects.create(target=retired, active=False, **PASSING_DETAIL)
        Target.objects.create(name='PLAIN1', type=Target.NON_SIDEREAL, abs_mag=20.0)
        Target.objects.create(name='STAR1', type=Target.SIDEREAL, ra=10.0, dec=-20.0)

    def _names(self, **params):
        response = self.client.get(self.url, params)
        self.assertEqual(response.status_code, 200)
        return {t.name for t in response.context['object_list']}

    def test_no_filter_lists_every_target_of_the_type(self):
        # The list shows one target type at a time and starts on settings.TARGET_TYPE.
        self.assertEqual(self._names(), {'ACTIVE1', 'RETIRED1', 'PLAIN1'})
        self.assertEqual(self._names(type=Target.SIDEREAL), {'STAR1'})

    def test_scout_choices(self):
        self.assertEqual(self._names(scout='active'), {'ACTIVE1'})
        self.assertEqual(self._names(scout='retired'), {'RETIRED1'})
        self.assertEqual(self._names(scout='any'), {'ACTIVE1', 'RETIRED1'})
        self.assertEqual(self._names(scout='none'), {'PLAIN1'})
        self.assertEqual(self._names(scout='none', type=Target.SIDEREAL), {'STAR1'})

    def test_combines_with_general_search(self):
        self.assertEqual(self._names(scout='any', query='RET'), {'RETIRED1'})

    def test_filter_widget_rendered_outside_advanced_section(self):
        response = self.client.get(self.url)
        content = response.content.decode()
        self.assertIn('name="scout"', content)
        self.assertIn('All targets', content)
        # The selector must sit in the always-visible row, before the collapsible block.
        self.assertLess(content.index('name="scout"'), content.index('id="advancedFilters"'))

    def test_export_honours_scout_filter(self):
        response = self.client.get('/targets/export/', {'scout': 'active'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'text/csv')
        csv = b''.join(response.streaming_content).decode()
        self.assertIn('ACTIVE1', csv)
        self.assertNotIn('RETIRED1', csv)
        self.assertNotIn('PLAIN1', csv)

    def test_origin_column(self):
        response = self.client.get(self.url)
        origins = {t.name: t.origin for t in response.context['object_list']}
        self.assertEqual(origins, {'ACTIVE1': 'Scout', 'RETIRED1': 'Scout', 'PLAIN1': 'MPC'})
        content = response.content.decode()
        # Sortable header cells carry hx-get="?sort=<column>"; column order: Name, Origin, then the Target fields.
        self.assertLess(content.index('?sort=name"'), content.index('?sort=origin"'))
        self.assertLess(content.index('?sort=origin"'), content.index('?sort=eccentricity"'))
        sidereal = self.client.get(self.url, {'type': Target.SIDEREAL})
        self.assertEqual({t.name: t.origin for t in sidereal.context['object_list']}, {'STAR1': ''})
        self.assertIn('sort=origin"', sidereal.content.decode())

    def _sorted_names(self, sort):
        table = self.client.get(self.url, {'sort': sort}).context['table']
        return [row.record.name for row in table.page.object_list]

    def test_origin_column_sortable(self):
        # 'MPC' < 'Scout'
        self.assertEqual(self._sorted_names('origin')[0], 'PLAIN1')
        self.assertEqual(self._sorted_names('-origin')[-1], 'PLAIN1')
