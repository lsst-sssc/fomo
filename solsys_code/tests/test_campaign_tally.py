"""Unit tests for the public per-run/per-campaign tally module (TALLY-01/02/03, UNUSED-01).

``campaign_tally.py`` depends on ``status_vocabulary`` (the classifier), ``telescope_runs``
(``observing_night()``), ``calendar_utils`` (``record_time_window()``), ``observation_projector``
(``facility_for()``), ``allocation_projector`` (``allocation_events()``) and
``proposal_allocation`` (``estimated_unused_nights()``) -- never ``solsys_code.views`` or
``solsys_code.ephem_utils``. It also owns the tally-only site timezone map
(``_NIGHT_SITE_TIMEZONES``, F13, quick task 261006-nga), which is pinned here to stay out of
attribution, gap analysis and proposal allocation. This module's own static import-guard test mirrors the grep this
plan's verify step also runs, so the two stay in agreement.

Always uses ``tom_targets.tests.factories.NonSiderealTargetFactory`` for any Target fixture --
never ``SiderealTargetFactory`` (CLAUDE.md: FOMO is exclusively for Solar System / non-sidereal
targets).
"""

import ast
import inspect
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from unittest import mock
from uuid import uuid4
from zoneinfo import ZoneInfo

from django.contrib.auth.models import User
from django.core.cache import cache
from django.test import TestCase, override_settings
from django.utils import timezone
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationGroup, ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import campaign_attribution, campaign_gap, campaign_tally, proposal_allocation, status_vocabulary
from solsys_code.allocation_projector import allocation_night_url
from solsys_code.calendar_utils import SITE_TELESCOPE_MAP
from solsys_code.campaign_tally import (
    TALLY_CACHE_TTL_SECONDS,
    build_rollup_cache_key,
    build_tally_cache_key,
    campaign_records_version,
    campaign_rollup,
    get_or_compute_rollup,
    get_or_compute_tally,
    is_unused_allocation_night,
    link_counts_for_runs,
    night_counts_for_run,
    tallies_for_runs,
    tally_for_run,
    tally_segments,
    unused_nights_for_run,
)
from solsys_code.models import CampaignRun, CampaignRunObservation, ProposalTimeAllocation
from solsys_code.solsys_code_observatory.models import Observatory

# 39.1 IN-04: a LOCATION of its own, so this module's locmem cache is never the same store as
# another test module's (locmem caches with the same LOCATION share one dict in a process).
TEST_CACHES = {
    'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache', 'LOCATION': 'campaign-tally-tests'}
}


class CampaignTallyTestBase(TestCase):
    """Shared fixture: one resolvable ground Observatory (Haleakala/FTN -- fixed UTC-10, no
    DST, so the 02:00-local boundary test's arithmetic is unambiguous), one campaign, a
    CampaignRun factory helper and a linked-ObservationRecord factory helper. Mirrors
    ``AllocationProjectorTestBase`` in ``test_allocation_projector.py``.
    """

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='F65',
            name='Haleakala Observatory',
            short_name='FTN',
            lat=20.7069,
            lon=-156.2570,
            altitude=3055,
            timezone='Pacific/Honolulu',
            observations_type=Observatory.OPTICAL_OBSTYPE,
        )
        cls.site_zone = ZoneInfo(cls.site.timezone)
        cls.campaign = TargetList.objects.create(name='Tally Test Campaign')

    def _make_run(self, **overrides) -> CampaignRun:
        kwargs = {
            'campaign': None,
            'source': CampaignRun.Source.CLASSICAL_FILE,
            'approval_status': CampaignRun.ApprovalStatus.APPROVED,
            'telescope_instrument': 'FTN/FLOYDS',
            'site': self.site,
            'site_raw': 'F65',
            'window_start': date(2026, 7, 9),
            'window_end': date(2026, 7, 11),
            'observation_details': 'Photometric monitoring',
        }
        kwargs.update(overrides)
        return CampaignRun.objects.create(**kwargs)

    def _link_record(self, run: CampaignRun, **overrides) -> ObservationRecord:
        target = NonSiderealTargetFactory.create()
        owner = User.objects.create(username=f'obs-owner-{uuid4().hex[:8]}')
        kwargs = {
            'target': target,
            'user': owner,
            'facility': 'LCO',
            'observation_id': f'obs-{uuid4().hex[:8]}',
            'status': 'COMPLETED',
            'scheduled_start': None,
            'scheduled_end': None,
            'parameters': {},
        }
        kwargs.update(overrides)
        record = ObservationRecord.objects.create(**kwargs)
        CampaignRunObservation.objects.create(run=run, observation_record=record)
        return record

    def _make_alloc_event(self, run: CampaignRun, night: date, *, end_time: datetime) -> CalendarEvent:
        """Create one ``ALLOC:``-namespaced CalendarEvent for ``run``/``night`` directly --
        cheaper than a full ``project_allocation()`` sweep for a unit test that only cares
        about ``unused_nights_for_run()``'s own counting rule."""
        return CalendarEvent.objects.create(
            title=f'{run.telescope_instrument} allocation',
            start_time=end_time - timedelta(hours=8),
            end_time=end_time,
            url=allocation_night_url(run, night),
        )


class TestModuleImportGuard(TestCase):
    """Mirrors campaign_gap.py's own static import-guard test (test_campaign_gap.py
    TestNoHeavyEphemerisImport) -- checks actual import STATEMENTS, not the module's prose,
    since the module's own docstring legitimately names both modules by way of explaining
    why they must never be imported."""

    def test_module_never_imports_views_or_ephem_utils(self):
        source = inspect.getsource(campaign_tally)
        for line in source.splitlines():
            stripped = line.strip()
            self.assertFalse(
                stripped.startswith(('from ', 'import ')) and 'ephem_utils' in stripped,
                f'Forbidden ephem_utils import found: {line!r}',
            )
            self.assertNotIn('from solsys_code.views import', stripped)

    def test_module_states_tally_03_invariant_in_words(self):
        doc = campaign_tally.__doc__ or ''
        self.assertIn('run_status', doc)


class TestBuildTallyCacheKey(TestCase):
    """A key that moves with the record change stamp is what makes TALLY-01's "updating as
    the projector narrows" true rather than aspirational."""

    def test_different_stamps_produce_different_keys(self):
        a = build_tally_cache_key(1, datetime(2026, 1, 1, tzinfo=dt_timezone.utc))
        b = build_tally_cache_key(1, datetime(2026, 1, 2, tzinfo=dt_timezone.utc))
        self.assertNotEqual(a, b)

    def test_same_stamp_produces_the_same_key(self):
        stamp = datetime(2026, 1, 1, tzinfo=dt_timezone.utc)
        self.assertEqual(build_tally_cache_key(1, stamp), build_tally_cache_key(1, stamp))

    def test_none_stamp_differs_from_a_real_stamp(self):
        stamp = datetime(2026, 1, 1, tzinfo=dt_timezone.utc)
        self.assertNotEqual(build_tally_cache_key(1, None), build_tally_cache_key(1, stamp))

    def test_none_stamp_is_stable_across_calls(self):
        self.assertEqual(build_tally_cache_key(1, None), build_tally_cache_key(1, None))

    def test_keys_carry_the_counting_rule_version(self):
        """F13 (quick task 261006-nga): both keys carry a counting-rule version so a zero
        tally cached under the old rule is never served after the update."""
        self.assertEqual(build_tally_cache_key(7, None), 'campaign_tally:v3:7:none:0:0')
        self.assertEqual(build_rollup_cache_key(7, None), 'campaign_rollup:v3:7:none')


class TestLinkCountsForRuns(CampaignTallyTestBase):
    def test_run_with_no_links_reports_zero_and_none_version(self):
        run = self._make_run()
        counts = link_counts_for_runs([run.pk])
        self.assertEqual(
            counts[run.pk],
            {'groups': 0, 'records': 0, 'records_version': None, 'link_version': None},
        )

    def test_records_count_and_version_come_from_one_aggregate(self):
        run = self._make_run()
        record = self._link_record(run)
        counts = link_counts_for_runs([run.pk])[run.pk]
        self.assertEqual(counts['records'], 1)
        self.assertEqual(counts['records_version'], record.modified)

    def test_link_version_is_the_newest_linked_record_id(self):
        """CR-01 (37-REVIEW.md): link_version moves on a create/delete even when the
        linked record's own `modified` stamp does not -- this is what lets
        build_tally_cache_key() see a link creation/deletion that records_version alone
        would miss, since CampaignRunObservation itself carries no timestamp."""
        run = self._make_run()
        first_record = self._link_record(run)
        first_counts = link_counts_for_runs([run.pk])[run.pk]
        self.assertEqual(first_counts['link_version'], first_record.pk)

        second_record = self._link_record(run)
        second_counts = link_counts_for_runs([run.pk])[run.pk]
        self.assertEqual(second_counts['link_version'], max(first_record.pk, second_record.pk))
        self.assertNotEqual(first_counts['link_version'], second_counts['link_version'])

    def test_groups_are_counted_distinct(self):
        run = self._make_run()
        record = self._link_record(run)
        group = ObservationGroup.objects.create(name='tally-group')
        group.observation_records.add(record)
        counts = link_counts_for_runs([run.pk])[run.pk]
        self.assertEqual(counts['groups'], 1)

    def test_whole_set_computed_in_two_queries_never_per_row(self):
        run1 = self._make_run()
        run2 = self._make_run()
        self._link_record(run1)
        self._link_record(run2)
        with self.assertNumQueries(2):
            link_counts_for_runs([run1.pk, run2.pk])


class TestNightCountsForRun(CampaignTallyTestBase):
    def test_no_linked_records_returns_all_zero(self):
        run = self._make_run()
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_site_unset_counts_the_utc_date_and_never_raises(self):
        run = self._make_run(site=None, site_raw='')
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 4, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc),
        )
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 1, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_two_observed_records_same_site_local_night_count_once(self):
        run = self._make_run()
        # Both fall on the local evening of 2026-07-09 (Honolulu is fixed UTC-10, no DST).
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 5, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 5, 30, tzinfo=dt_timezone.utc),
        )
        counts = night_counts_for_run(run)
        self.assertEqual(counts['nights_observed'], 1)

    def test_early_morning_local_start_counts_on_the_previous_date(self):
        run = self._make_run()
        # 02:00 local on 2026-07-10 (Honolulu, UTC-10) == 12:00 UTC same date -- must land
        # on the PREVIOUS date's night (2026-07-09), the noon-anchor rule
        # observing_night() already implements (never re-derived here).
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 12, 30, tzinfo=dt_timezone.utc),
        )
        # Assert directly against observing_night() itself, so this test also pins that no
        # local re-derivation of the night rule has crept into night_counts_for_run().
        from solsys_code.telescope_runs import observing_night

        expected_night = observing_night(datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc), self.site_zone)
        self.assertEqual(expected_night, date(2026, 7, 9))
        counts = night_counts_for_run(run)
        self.assertEqual(counts['nights_observed'], 1)

    def test_scheduled_record_counts_as_scheduled_not_observed(self):
        run = self._make_run()
        self._link_record(
            run,
            status='PENDING',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        counts = night_counts_for_run(run)
        self.assertEqual(counts, {'nights_observed': 0, 'nights_scheduled': 1, 'nights_failed': 0})

    def test_window_expired_cancelled_and_failed_all_count_as_failed(self):
        run = self._make_run()
        for status in ('WINDOW_EXPIRED', 'CANCELED', 'FAILURE_LIMIT_REACHED'):
            self._link_record(
                run,
                status=status,
                scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
                scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
            )
        counts = night_counts_for_run(run)
        # All three land on the same night -- de-duplicated to one failed night.
        self.assertEqual(counts, {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 1})

    def test_an_expired_record_that_took_data_counts_in_the_failed_night_set(self):
        """FIX-15 / UI-SPEC F5: a part-observed night counts in the existing expired-or-failed set."""
        run = self._make_run()
        self._link_record(
            run,
            status='WINDOW_EXPIRED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
            parameters={'took_data': True},
        )
        self.assertIn(status_vocabulary.DisplayState.PART_OBSERVED, campaign_tally._NIGHT_CLAIMING_STATES)
        counts = night_counts_for_run(run)
        self.assertEqual(counts, {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 1})

    def test_queued_record_with_no_block_contributes_to_no_night_set(self):
        run = self._make_run()
        self._link_record(run, status='PENDING', scheduled_start=None, scheduled_end=None)
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_inconsistent_record_contributes_to_no_night_set(self):
        run = self._make_run()
        self._link_record(
            run,
            status='PENDING',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=None,
        )
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_record_time_window_raising_is_skipped_never_aborts(self):
        run = self._make_run()
        # Both fields None with status COMPLETED means record_time_window() falls into the
        # parameters['start']/['end'] branch and raises KeyError -- must be skipped, not
        # raised out of night_counts_for_run().
        self._link_record(run, status='COMPLETED', scheduled_start=None, scheduled_end=None, parameters={})
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_unconfigured_facility_is_skipped_never_raises(self):
        """CR-03 (37-REVIEW.md) regression: observation_projector.facility_for() raises
        ImportError for a facility name absent from TOM_FACILITY_CLASSES -- night_counts_for_run()'s
        own docstring promises "never raises", and a bare facility_for() call would take
        the anonymous campaign run table and campaign list down for every visitor on one
        stale record."""
        run = self._make_run()
        self._link_record(
            run,
            facility='NOT_A_CONFIGURED_FACILITY',
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 0, 'nights_scheduled': 0, 'nights_failed': 0},
        )


@override_settings(CACHES=TEST_CACHES)
class TestNightCountsPerRecordSite(CampaignTallyTestBase):
    """F13 (quick task 261006-nga): each linked record's night is keyed in the timezone of
    the site it was observed at (``parameters['observed_site']`` through the tally-only
    ``_NIGHT_SITE_TIMEZONES`` map), then the run's own site, then the UTC date. In July 2026
    Sydney is UTC+10, Honolulu UTC-10, Johannesburg UTC+2, Santiago UTC-4 and the Canaries
    UTC+1; ``observing_night()`` subtracts 12 h from local time."""

    COJ_1M = {'observed_site': 'coj', 'observed_telescope': '1m0a', 'observed_enclosure': 'doma'}
    OGG_2M = {'observed_site': 'ogg', 'observed_telescope': '2m0a', 'observed_enclosure': 'clma'}
    CPT_1M = {'observed_site': 'cpt', 'observed_telescope': '1m0a', 'observed_enclosure': 'domc'}
    LSC_1M = {'observed_site': 'lsc', 'observed_telescope': '1m0a', 'observed_enclosure': 'domb'}
    TFN_1M = {'observed_site': 'tfn', 'observed_telescope': '1m0a', 'observed_enclosure': 'doma'}
    # A site code the map does not name.
    UNMAPPED = {'observed_site': 'xxx', 'observed_telescope': '1m0a', 'observed_enclosure': 'doma'}

    def setUp(self):
        cache.clear()

    def _class_wide_run(self, **overrides) -> CampaignRun:
        kwargs = {
            'site': None,
            'site_raw': '',
            'source': CampaignRun.Source.LCO_QUEUE,
            'telescope_class': CampaignRun.TelescopeClass.ONE_M0,
            'telescope_instrument': 'LCO 1m0 / Sinistro',
        }
        kwargs.update(overrides)
        return self._make_run(**kwargs)

    def _observed(self, run, start, site_parameters, minutes=30):
        return self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=start,
            scheduled_end=start + timedelta(minutes=minutes),
            parameters=dict(site_parameters),
        )

    def test_class_wide_run_counts_observed_nights_by_each_records_own_site(self):
        run = self._class_wide_run()
        # coj 07-10 10:00 UTC is 20:00 Sydney -> night 07-10; ogg 07-10 12:00 UTC is 02:00
        # Honolulu on 07-10 -> night 07-09. UTC keying would call both 07-10.
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run, datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 2, 'nights_scheduled': 0, 'nights_failed': 0},
        )

    def test_two_records_on_one_site_local_night_count_once(self):
        run = self._class_wide_run()
        # 10:00 and 16:00 UTC are 20:00 and 02:00 (next day) Sydney: both night 07-10.
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run, datetime(2026, 7, 10, 16, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 1)

    def test_one_night_date_at_two_sites_counts_once(self):
        run = self._class_wide_run()
        # coj 07-10 10:00 UTC -> night 07-10; ogg 07-11 08:00 UTC is 22:00 Honolulu on
        # 07-10 -> also night 07-10. The key is the date alone, not (site, date).
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run, datetime(2026, 7, 11, 8, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 1)

    def test_class_wide_run_counts_a_placed_block_as_scheduled_and_an_expired_request_as_failed(self):
        run = self._class_wide_run()
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._link_record(
            run,
            status='PENDING',
            scheduled_start=datetime(2026, 7, 20, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 20, 10, 30, tzinfo=dt_timezone.utc),
            parameters={},
        )
        self._link_record(
            run,
            status='WINDOW_EXPIRED',
            scheduled_start=None,
            scheduled_end=None,
            parameters={'start': '2026-07-21T00:00:00', 'end': '2026-07-23T00:00:00'},
        )
        self.assertEqual(
            night_counts_for_run(run),
            {'nights_observed': 1, 'nights_scheduled': 1, 'nights_failed': 1},
        )

    def test_record_without_observed_site_on_a_site_less_run_uses_the_utc_date(self):
        run = self._class_wide_run()
        # Two UTC calendar dates; a noon anchor would call both the same night.
        self._observed(run, datetime(2026, 7, 10, 23, 30, tzinfo=dt_timezone.utc), {})
        self._observed(run, datetime(2026, 7, 11, 0, 30, tzinfo=dt_timezone.utc), {})
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 2)

    def test_unmapped_observed_site_falls_back_to_the_runs_site(self):
        """Invariant for the promote decision: a record's mapped site comes first, the run's
        site is the first fallback."""
        run = self._class_wide_run(site=self.site, site_raw='F65')
        # coj 07-10 10:00 UTC uses its own site: Sydney night 07-10 (run-site-first would
        # make it Honolulu night 07-09).
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        # The unmapped record falls back to the run's site: 07-11 08:00 UTC is 22:00
        # Honolulu on 07-10 -> night 07-10 (a UTC fallback would make it 07-11).
        self._observed(run, datetime(2026, 7, 11, 8, 0, tzinfo=dt_timezone.utc), self.UNMAPPED)
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 1)

    def test_unusable_run_timezone_and_messy_observed_site_fall_back_to_the_utc_date(self):
        bad_site = Observatory.objects.create(
            obscode='Z99',
            name='Bad Zone Site',
            short_name='BAD',
            lat=0.0,
            lon=0.0,
            altitude=10,
            timezone='Not/A_Zone',
            observations_type=Observatory.OPTICAL_OBSTYPE,
        )
        run = self._class_wide_run(site=bad_site, site_raw='Z99')
        self._observed(run, datetime(2026, 7, 10, 23, 30, tzinfo=dt_timezone.utc), {'observed_site': None})
        self._observed(run, datetime(2026, 7, 11, 0, 30, tzinfo=dt_timezone.utc), {'observed_site': 42})
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 2)

    def test_single_site_run_result_is_unchanged_when_records_were_observed_there(self):
        run = self._make_run()
        # Honolulu nights: 07-10 12:00 UTC -> 07-09; 07-10 06:00 UTC -> 07-09; 07-11 12:00 -> 07-10.
        self._observed(run, datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self._observed(run, datetime(2026, 7, 10, 6, 0, tzinfo=dt_timezone.utc), {})
        self._observed(run, datetime(2026, 7, 11, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self.assertEqual(night_counts_for_run(run)['nights_observed'], 2)

    def test_night_counts_issue_one_query_for_the_whole_run(self):
        run = self._class_wide_run()
        self._observed(run, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run, datetime(2026, 7, 11, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run, datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self._observed(run, datetime(2026, 7, 10, 23, 30, tzinfo=dt_timezone.utc), self.LSC_1M)
        with self.assertNumQueries(1):
            night_counts_for_run(run)

    def test_records_straddling_midnight_utc_at_cpt_lsc_or_tfn_count_one_night(self):
        for site_parameters in (self.CPT_1M, self.LSC_1M, self.TFN_1M):
            with self.subTest(site=site_parameters['observed_site']):
                run = self._class_wide_run()
                self._observed(run, datetime(2026, 7, 10, 23, 30, tzinfo=dt_timezone.utc), site_parameters)
                # 30 minutes from 23:50 UTC: the exposure itself crosses 00:00 UTC.
                self._observed(run, datetime(2026, 7, 10, 23, 50, tzinfo=dt_timezone.utc), site_parameters)
                self._observed(run, datetime(2026, 7, 11, 1, 30, tzinfo=dt_timezone.utc), site_parameters)
                self.assertEqual(night_counts_for_run(run)['nights_observed'], 1)

    def test_rollup_of_class_wide_runs_is_the_sum_of_their_tallies(self):
        run_a = self._class_wide_run(campaign=self.campaign, telescope_instrument='LCO 1m0 / Sinistro A')
        run_b = self._class_wide_run(campaign=self.campaign, telescope_instrument='LCO 1m0 / Sinistro B')
        self._observed(run_a, datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc), self.COJ_1M)
        self._observed(run_b, datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)
        self._observed(run_b, datetime(2026, 7, 11, 12, 0, tzinfo=dt_timezone.utc), self.OGG_2M)

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['nights_observed'], 3)
        per_run = tallies_for_runs([run_a, run_b])
        self.assertEqual(rollup['nights_observed'], sum(t['nights_observed'] for t in per_run.values()))
        cache.clear()
        self.assertEqual(get_or_compute_rollup(self.campaign)['nights_observed'], 3)
        self.assertEqual(get_or_compute_rollup(self.campaign)['nights_observed'], 3)


class TestTallyNightSiteTimezones(TestCase):
    """The tally-only site timezone map: coverage, validity and scope (F13)."""

    def test_map_covers_every_lco_site_code_with_a_valid_zone(self):
        mapping = getattr(campaign_tally, '_NIGHT_SITE_TIMEZONES', {})
        self.assertTrue(set(mapping) >= {'coj', 'cpt', 'elp', 'lsc', 'tfn', 'ogg', 'tlv'}, sorted(mapping))
        self.assertTrue(set(mapping) >= {site for site, _ in SITE_TELESCOPE_MAP}, sorted(mapping))
        for site_code, zone_name in mapping.items():
            self.assertEqual(site_code, site_code.lower())
            ZoneInfo(zone_name)
        expected = {
            'coj': 'Australia/Sydney',
            'cpt': 'Africa/Johannesburg',
            'elp': 'America/Chicago',
            'lsc': 'America/Santiago',
            'tfn': 'Atlantic/Canary',
            'ogg': 'Pacific/Honolulu',
            'tlv': 'Asia/Jerusalem',
        }
        for site_code, zone_name in expected.items():
            self.assertEqual(mapping.get(site_code), zone_name)

    def test_map_is_used_only_by_the_tally(self):
        self.assertIn('_NIGHT_SITE_TIMEZONES', inspect.getsource(campaign_tally))
        for module in (campaign_attribution, campaign_gap, proposal_allocation):
            self.assertNotIn('_NIGHT_SITE_TIMEZONES', inspect.getsource(module), module.__name__)
        self.assertEqual(campaign_attribution.LCO_SITE_CODE_TO_OBSCODE, {'coj': 'E10'})


class TestTallyForRun(CampaignTallyTestBase):
    def test_zero_linked_records_produces_all_zero_and_unused_unknown(self):
        run = self._make_run()
        tally = tally_for_run(run)
        self.assertEqual(
            tally,
            {
                'groups': 0,
                'records': 0,
                'nights_observed': 0,
                'nights_scheduled': 0,
                'nights_failed': 0,
                'nights_unused': None,
                'unused_is_estimate': True,
                'unused_known': False,
            },
        )

    def test_carries_the_eight_required_keys(self):
        run = self._make_run()
        tally = tally_for_run(run)
        self.assertEqual(
            set(tally.keys()),
            {
                'groups',
                'records',
                'nights_observed',
                'nights_scheduled',
                'nights_failed',
                'nights_unused',
                'unused_is_estimate',
                'unused_known',
            },
        )


@override_settings(CACHES=TEST_CACHES)
class TestGetOrComputeTallyFreshness(CampaignTallyTestBase):
    """The regression guard for "updating as the projector narrows" (TALLY-01)."""

    def setUp(self):
        cache.clear()

    def test_ttl_is_one_hour(self):
        self.assertEqual(TALLY_CACHE_TTL_SECONDS, 3600)

    def test_saving_a_linked_record_is_reflected_with_no_clock_advance(self):
        run = self._make_run()
        first = get_or_compute_tally(run)
        self.assertEqual(first['records'], 0)

        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )

        second = get_or_compute_tally(run)
        self.assertEqual(second['records'], 1)
        self.assertEqual(second['nights_observed'], 1)

    def test_cache_hit_returns_the_previously_computed_dict_unchanged(self):
        run = self._make_run()
        record = self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        version = link_counts_for_runs([run.pk])[run.pk]['records_version']
        self.assertEqual(version, record.modified)
        first = get_or_compute_tally(run, records_version=version)
        second = get_or_compute_tally(run, records_version=version)
        self.assertEqual(first, second)

    def test_linking_an_older_untouched_record_is_reflected_with_no_clock_advance(self):
        """CR-01 (37-REVIEW.md) regression, exactly as reported: creating a
        CampaignRunObservation link to a pre-existing record whose own `modified` stamp is
        OLDER than the run's current linked-record max must still move the tally on the
        very next call. records_version alone (Max('observation_record__modified')) would
        leave the cache key -- and so the tally -- unchanged, because linking a record does
        not touch that record's own `modified` field and Max(modified) does not move when a
        record older than the current max is newly linked."""
        run = self._make_run()
        newer = self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        first = get_or_compute_tally(run)
        self.assertEqual(first['records'], 1)

        # A pre-existing record whose own `modified` stamp is forced older than `newer`'s --
        # linking it (below) never saves the record itself, so this stamp never moves.
        older_target = NonSiderealTargetFactory.create()
        older_owner = User.objects.create(username=f'obs-owner-older-{uuid4().hex[:8]}')
        older = ObservationRecord.objects.create(
            target=older_target,
            user=older_owner,
            facility='LCO',
            observation_id=f'obs-pre-existing-{uuid4().hex[:8]}',
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 9, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 9, 3, 30, tzinfo=dt_timezone.utc),
            parameters={},
        )
        ObservationRecord.objects.filter(pk=older.pk).update(modified=newer.modified - timedelta(days=1))
        older.refresh_from_db()
        self.assertLess(older.modified, newer.modified)

        CampaignRunObservation.objects.create(run=run, observation_record=older)

        second = get_or_compute_tally(run)
        self.assertEqual(second['records'], 2)

    def test_unused_count_is_live_even_on_a_cache_hit(self):
        """CR-02 (37-REVIEW.md): mirrors the same-named TestTalliesForRuns test for the
        calendar pop-up's own entry point -- get_or_compute_tally() must never serve the
        unused figure from the cached value."""
        run = self._make_run()
        past = timezone.now() - timedelta(hours=1)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=past)

        first = get_or_compute_tally(run)
        self.assertEqual(first['nights_unused'], 1)

        run.run_status = CampaignRun.RunStatus.CANCELLED
        run.save(update_fields=['run_status'])

        second = get_or_compute_tally(run)
        self.assertEqual(second['nights_unused'], 0)
        self.assertEqual(second['records'], first['records'])

    def test_removing_a_non_newest_link_is_reflected_with_no_clock_advance(self):
        """CR-01 (37-REVIEW.md) regression: deleting the link to a record that is NOT the
        run's newest-linked record leaves records_version (Max(modified)) unchanged --
        records_count in the cache key is what makes the removal visible on the very next
        call instead of waiting out the TTL."""
        run = self._make_run()
        older = self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        newer = self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 11, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 11, 3, 30, tzinfo=dt_timezone.utc),
        )
        ObservationRecord.objects.filter(pk=older.pk).update(modified=newer.modified - timedelta(days=1))

        first = get_or_compute_tally(run)
        self.assertEqual(first['records'], 2)

        # Remove the OLDER link -- the run's remaining (newest) linked record's `modified`
        # stamp is unchanged, so records_version alone would not move.
        CampaignRunObservation.objects.filter(run=run, observation_record=older).delete()

        second = get_or_compute_tally(run)
        self.assertEqual(second['records'], 1)


@override_settings(CACHES=TEST_CACHES)
class TestTalliesForRuns(CampaignTallyTestBase):
    def setUp(self):
        cache.clear()

    def test_returns_one_dict_per_pk(self):
        run1 = self._make_run()
        run2 = self._make_run()
        self._link_record(run1)
        result = tallies_for_runs([run1, run2])
        self.assertEqual(set(result.keys()), {run1.pk, run2.pk})
        self.assertEqual(result[run1.pk]['records'], 1)
        self.assertEqual(result[run2.pk]['records'], 0)

    def test_unused_count_is_live_even_on_a_cache_hit(self):
        """CR-02 (37-REVIEW.md): the three unused_* keys must never come from the cached
        value -- they are recomputed on every call, live, from
        is_unused_allocation_night(), so a run_status flip to CANCELLED is visible on the
        very next call with no cache invalidation and no TTL wait, exactly matching
        unused_night_decoration()'s live read for the calendar's [U] marker (D-15)."""
        run = self._make_run()
        past = timezone.now() - timedelta(hours=1)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=past)

        first = tallies_for_runs([run])[run.pk]
        self.assertEqual(first['nights_unused'], 1)

        run.run_status = CampaignRun.RunStatus.CANCELLED
        run.save(update_fields=['run_status'])

        # No linked ObservationRecord changed, so records_version/records/link_version --
        # and so the cache key -- are unchanged: this is a cache hit for the other keys.
        second = tallies_for_runs([run])[run.pk]
        self.assertEqual(second['nights_unused'], 0)
        self.assertEqual(second['records'], first['records'])

    def test_never_calls_tally_for_run_in_a_row_loop(self):
        """Source-level contract check (D-08's "never a per-row loop"): no executable line
        of tallies_for_runs() calls tally_for_run(). Checked line-by-line, skipping the
        function's own docstring, so prose mentioning tally_for_run() by name (to state the
        very rule this test pins) cannot trip the check -- mirrors 37-03-SUMMARY.md's
        documented self-correction for the identical docstring-vs-grep pitfall."""
        source = inspect.getsource(tallies_for_runs)
        func_node = ast.parse(source).body[0]
        # body[0] is the docstring Expr node when one is present -- skip straight to the
        # first REAL statement's line so the docstring's own prose (which names
        # tally_for_run() by name to state this very rule) cannot trip the check.
        first_real_stmt_lineno = func_node.body[1].lineno
        code_only = '\n'.join(source.splitlines()[first_real_stmt_lineno - 1 :])
        self.assertNotIn('tally_for_run(', code_only)


class TestIsUnusedAllocationNight(TestCase):
    """D-14: staff run status always wins; only a truly-ended, truly-empty night reads
    unused. No grace period -- `end_time < now()` in UTC, exactly."""

    def test_past_night_and_ordinary_run_status_is_unused(self):
        past = timezone.now() - timedelta(hours=1)
        self.assertTrue(is_unused_allocation_night(past, CampaignRun.RunStatus.REQUESTED))

    def test_past_night_but_cancelled_run_status_is_not_unused(self):
        past = timezone.now() - timedelta(hours=1)
        self.assertFalse(is_unused_allocation_night(past, CampaignRun.RunStatus.CANCELLED))

    def test_past_night_but_weather_tech_failure_run_status_is_not_unused(self):
        past = timezone.now() - timedelta(hours=1)
        self.assertFalse(is_unused_allocation_night(past, CampaignRun.RunStatus.WEATHER_TECH_FAILURE))

    def test_future_night_is_never_unused_regardless_of_run_status(self):
        future = timezone.now() + timedelta(hours=1)
        self.assertFalse(is_unused_allocation_night(future, CampaignRun.RunStatus.REQUESTED))


class TestUnusedNightsForRun(CampaignTallyTestBase):
    def test_no_allocation_events_returns_none(self):
        run = self._make_run()
        self.assertIsNone(unused_nights_for_run(run))

    def test_one_past_still_standing_night_counts_as_one(self):
        run = self._make_run()
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self.assertEqual(unused_nights_for_run(run), 1)

    def test_a_future_night_does_not_count_but_events_are_known(self):
        run = self._make_run()
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() + timedelta(days=1))
        self.assertEqual(unused_nights_for_run(run), 0)

    def test_cancelled_run_status_suppresses_every_past_night(self):
        run = self._make_run(run_status=CampaignRun.RunStatus.CANCELLED)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self.assertEqual(unused_nights_for_run(run), 0)

    def test_two_past_nights_count_both(self):
        run = self._make_run()
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=2))
        self._make_alloc_event(run, date(2026, 7, 10), end_time=timezone.now() - timedelta(days=1))
        self.assertEqual(unused_nights_for_run(run), 2)


@override_settings(CACHES=TEST_CACHES)
class TestTallyForRunUnusedWiring(CampaignTallyTestBase):
    """tally_for_run()'s three unused_* keys, wired to the D-06/D-11 rule."""

    def setUp(self):
        cache.clear()

    def test_run_with_allocation_events_uses_the_exact_count(self):
        run = self._make_run()
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        tally = tally_for_run(run)
        self.assertEqual(tally['nights_unused'], 1)
        self.assertFalse(tally['unused_is_estimate'])
        self.assertTrue(tally['unused_known'])

    def test_run_with_no_allocation_events_uses_the_proposal_estimate(self):
        run = self._make_run(proposal_code='UTX2026A-002')
        ProposalTimeAllocation.objects.create(
            proposal_code='UTX2026A-002',
            semester='2026B',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=40.0,
            used_hours=15.0,
            fetched_at=timezone.now(),
        )
        tally = tally_for_run(run)
        self.assertEqual(tally['nights_unused'], 3)  # floor(25/10 + 0.5) == 3
        self.assertTrue(tally['unused_is_estimate'])
        self.assertTrue(tally['unused_known'])

    def test_run_with_no_allocation_events_and_blank_proposal_code_is_unknown_not_zero(self):
        run = self._make_run(proposal_code='')
        tally = tally_for_run(run)
        self.assertIsNone(tally['nights_unused'])
        self.assertFalse(tally['unused_known'])

    def test_run_with_a_proposal_code_but_no_stored_rows_is_unknown_not_zero(self):
        run = self._make_run(proposal_code='NEVER-FETCHED-2026A-001')
        tally = tally_for_run(run)
        self.assertIsNone(tally['nights_unused'])
        self.assertFalse(tally['unused_known'])


class TestTallySegments(TestCase):
    """D-15: the table and the calendar must agree by construction -- tally_segments()
    always returns the same four segments in the same fixed order."""

    _TALLY = {
        'groups': 2,
        'records': 14,
        'nights_observed': 5,
        'nights_scheduled': 2,
        'nights_failed': 1,
        'nights_unused': 3,
        'unused_is_estimate': True,
        'unused_known': True,
    }

    def test_returns_four_segments_in_fixed_order(self):
        segments = tally_segments(self._TALLY)
        self.assertEqual([s['marker'] for s in segments], ['[O]', '[S]', '[X/F]', '[U]'])

    def test_counts_come_from_the_tally_dict(self):
        segments = tally_segments(self._TALLY)
        by_marker = {s['marker']: s for s in segments}
        self.assertEqual(by_marker['[O]']['count'], 5)
        self.assertEqual(by_marker['[S]']['count'], 2)
        self.assertEqual(by_marker['[X/F]']['count'], 1)
        self.assertEqual(by_marker['[U]']['count'], 3)

    def test_unused_segment_carries_the_estimate_and_known_flags(self):
        segments = tally_segments(self._TALLY)
        by_marker = {s['marker']: s for s in segments}
        self.assertTrue(by_marker['[U]']['is_estimate'])
        self.assertTrue(by_marker['[U]']['known'])

    def test_order_is_fixed_regardless_of_which_counts_are_zero(self):
        zero_tally = dict(self._TALLY)
        zero_tally.update(nights_observed=0, nights_scheduled=0, nights_failed=0, nights_unused=0)
        segments = tally_segments(zero_tally)
        self.assertEqual([s['marker'] for s in segments], ['[O]', '[S]', '[X/F]', '[U]'])


@override_settings(CACHES=TEST_CACHES)
class TestCampaignRollup(CampaignTallyTestBase):
    """D-10: the campaign roll-up sums only publicly visible runs, and counts each distinct
    proposal code once, not once per run."""

    def setUp(self):
        cache.clear()

    def test_empty_campaign_returns_a_well_formed_all_zero_rollup(self):
        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['runs'], 0)
        self.assertEqual(rollup['groups'], 0)
        self.assertEqual(rollup['records'], 0)
        self.assertEqual(rollup['nights_observed'], 0)
        self.assertEqual(rollup['nights_scheduled'], 0)
        self.assertEqual(rollup['nights_failed'], 0)
        self.assertIsNone(rollup['nights_unused'])
        self.assertFalse(rollup['unused_known'])

    def test_pending_review_run_contributes_nothing(self):
        run = self._make_run(campaign=self.campaign, approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['runs'], 0)
        self.assertEqual(rollup['records'], 0)

    def test_pending_review_exclusion_is_applied_at_the_queryset_level(self):
        """The exclusion must be a queryset .exclude(), never CampaignRun.is_publicly_
        visible -- a Python property cannot be used in a filter (the model's own docstring
        note). Checked at the source level, mirroring the plan's own must-have wording.

        G-37-4 (37-08-PLAN.md, Task 1): the run-fetch this guard inspects moved out of
        campaign_rollup() and into the shared _rollup_runs() helper -- the single run-fetch
        both the cache-miss and cache-hit roll-up paths now use -- so the guard follows the
        queryset into its new home rather than continuing to inspect a function that no
        longer owns it."""
        source = inspect.getsource(campaign_tally._rollup_runs)
        self.assertIn('PENDING_REVIEW', source)
        self.assertNotIn('is_publicly_visible', source)

    def test_only_does_not_trigger_deferred_field_queries(self):
        """WR-03 (37-REVIEW.md) regression: the roll-up's own .only('pk', 'proposal_code',
        'site_id') deferred `run_status` (read by _apply_unused_fields() via
        unused_nights_for_run()) and never select_related('site') at all (so
        night_counts_for_run()'s run.site.timezone read cost a second per-run query) --
        two invisible N+1s on the anonymous campaign list. With both named in .only() and
        'site' select_related, computing the roll-up for one run must issue no queries
        beyond the fixed aggregate/lookup set (never one deferred SELECT per run).

        The count moved from 5 to 6 with G-37-4's fix (37-08-PLAN.md, Task 1): the roll-up
        now runs its own live unused pass via _apply_rollup_unused_fields(), which issues one
        allocation-event lookup for this fixture's single run, on top of the one
        tallies_for_runs() already issued for the same run via _apply_unused_fields() -- the
        deliberate double lookup the cache-miss path accepts so there is exactly one route to
        the unused figure (see campaign_rollup()'s own in-code comment). The property this
        test still guards is unchanged: no per-run deferred-field SELECT for run_status or
        site__timezone, and no query that scales with the number of linked
        ObservationRecords."""
        run = self._make_run(campaign=self.campaign)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))
        cache.clear()
        with self.assertNumQueries(6):
            campaign_rollup(self.campaign)

    def test_sums_groups_records_and_nights_across_approved_public_runs(self):
        run1 = self._make_run(campaign=self.campaign, telescope_instrument='FTN/FLOYDS')
        run2 = self._make_run(campaign=self.campaign, telescope_instrument='FTN/Muscat')
        self._link_record(
            run1,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self._link_record(
            run2,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 11, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 11, 3, 30, tzinfo=dt_timezone.utc),
        )
        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['runs'], 2)
        self.assertEqual(rollup['records'], 2)
        self.assertEqual(rollup['nights_observed'], 2)

    def test_unused_estimate_is_counted_once_per_distinct_proposal_code(self):
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/FLOYDS', proposal_code='SHARED-2026A-001')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Muscat', proposal_code='SHARED-2026A-001')
        ProposalTimeAllocation.objects.create(
            proposal_code='SHARED-2026A-001',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=40.0,
            used_hours=15.0,
            fetched_at=timezone.now(),
        )
        rollup = campaign_rollup(self.campaign)
        # floor(25/10 + 0.5) == 3 -- counted ONCE for the shared code, never 3+3=6.
        self.assertEqual(rollup['nights_unused'], 3)
        self.assertTrue(rollup['unused_known'])

    def test_exact_allocation_counts_are_added_alongside_the_estimate(self):
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/FLOYDS')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Muscat', proposal_code='SOLO-2026A-002')
        ProposalTimeAllocation.objects.create(
            proposal_code='SOLO-2026A-002',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=20.0,
            used_hours=10.0,
            fetched_at=timezone.now(),
        )
        rollup = campaign_rollup(self.campaign)
        # 1 exact still-standing night + floor(10/10 + 0.5) == 1 estimated night.
        self.assertEqual(rollup['nights_unused'], 2)
        self.assertTrue(rollup['unused_known'])


@override_settings(CACHES=TEST_CACHES)
class TestGetOrComputeRollupFreshness(CampaignTallyTestBase):
    """G-37-4/D-15: the campaign-level sibling of TestGetOrComputeTallyFreshness (line 382)
    and TestTalliesForRuns.test_unused_count_is_live_even_on_a_cache_hit (line 525) -- the
    roll-up's unused figure must never be served from the cache, for either of the two
    drivers a record-keyed cache key cannot see: an elapsed clock and a staff run_status
    edit."""

    def setUp(self):
        cache.clear()

    def test_staff_status_edit_moves_the_figure_on_a_cache_hit(self):
        """Driver 1. A staff run_status edit touches no ObservationRecord, so it does not
        move campaign_records_version() -- the second call is a cache hit for the other
        keys. RED before Task 1 (37-08-PLAN.md): the second call still reported 1."""
        run = self._make_run(campaign=self.campaign)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))

        first = get_or_compute_rollup(self.campaign)
        self.assertEqual(first['nights_unused'], 1)

        run.run_status = CampaignRun.RunStatus.CANCELLED
        run.save(update_fields=['run_status'])

        second = get_or_compute_rollup(self.campaign)
        self.assertEqual(second['nights_unused'], 0)
        self.assertEqual(second['records'], first['records'])

    def test_the_clock_alone_moves_the_figure_on_a_cache_hit(self):
        """Driver 2. An awarded night elapsing past its projected sunrise is a purely
        time-driven transition -- exactly what records_version cannot see, so this is a
        cache hit for the other keys too. RED before Task 1: the second call still
        reported 0. The patch is scoped to one call, since it replaces the shared
        django.utils.timezone.now."""
        run = self._make_run(campaign=self.campaign)
        future_end = timezone.now() + timedelta(hours=1)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=future_end)

        first = get_or_compute_rollup(self.campaign)
        self.assertEqual(first['nights_unused'], 0)
        self.assertTrue(first['unused_known'])

        with mock.patch(
            'solsys_code.campaign_tally.timezone.now',
            return_value=future_end + timedelta(hours=2),
        ):
            second = get_or_compute_rollup(self.campaign)
        self.assertEqual(second['nights_unused'], 1)

    def test_cached_value_never_carries_a_computed_unused_figure(self):
        """The cache contract, checked from outside rather than by reading the call order:
        what cache.set() actually stored carries the not-yet-known defaults, never the real
        figure the caller received. G-37-6: the new unused_unknown_runs key must be reset to
        0 in the cached value too, so a partial-total signal can never be served stale."""
        run = self._make_run(campaign=self.campaign)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))

        records_version = campaign_records_version(self.campaign)
        returned = get_or_compute_rollup(self.campaign, records_version=records_version)
        self.assertEqual(returned['nights_unused'], 1)

        stored = cache.get(build_rollup_cache_key(self.campaign.pk, records_version))
        self.assertIsNotNone(stored)
        self.assertIsNone(stored['nights_unused'])
        self.assertFalse(stored['unused_known'])
        self.assertTrue(stored['unused_is_estimate'])
        self.assertEqual(stored['unused_unknown_runs'], 0)

    def test_cold_and_warm_calls_agree_key_for_key(self):
        """Cache-miss and cache-hit paths must produce identical dicts for the same campaign
        state -- no second copy of the counting rule to drift -- for a campaign mixing an
        exact-count run and an estimate-only run."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/Exact')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Estimate', proposal_code='AGREE-2026A-001')
        ProposalTimeAllocation.objects.create(
            proposal_code='AGREE-2026A-001',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=40.0,
            used_hours=15.0,
            fetched_at=timezone.now(),
        )
        cold = get_or_compute_rollup(self.campaign)
        warm = get_or_compute_rollup(self.campaign)
        self.assertEqual(cold, warm)

    def test_d10_once_per_distinct_proposal_code_survives_the_warm_path(self):
        """D-10 on the warm path: two runs sharing one proposal_code with a stored
        ProposalTimeAllocation of 40 allocated / 15 used hours both report nights_unused 3
        -- counted once for the shared code, never 3+3 -- on both the cold and the warm
        call."""
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/A', proposal_code='WARM-2026A-001')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/B', proposal_code='WARM-2026A-001')
        ProposalTimeAllocation.objects.create(
            proposal_code='WARM-2026A-001',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=40.0,
            used_hours=15.0,
            fetched_at=timezone.now(),
        )
        cold = get_or_compute_rollup(self.campaign)
        self.assertEqual(cold['nights_unused'], 3)
        self.assertTrue(cold['unused_is_estimate'])
        warm = get_or_compute_rollup(self.campaign)
        self.assertEqual(warm['nights_unused'], 3)
        self.assertTrue(warm['unused_is_estimate'])

    def test_d06_unknown_contract_survives_the_warm_path(self):
        """D-06: a run with no allocation events and a proposal_code with no stored rows
        reports nights_unused None with unused_known False on both the cold and the warm
        call -- never 0."""
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/NoAlloc')
        cold = get_or_compute_rollup(self.campaign)
        self.assertIsNone(cold['nights_unused'])
        self.assertFalse(cold['unused_known'])
        warm = get_or_compute_rollup(self.campaign)
        self.assertIsNone(warm['nights_unused'])
        self.assertFalse(warm['unused_known'])

    def test_pending_review_run_contributes_nothing_on_the_warm_path(self):
        """D-10: an approved run with one elapsed allocation night plus a pending-review run
        with its own elapsed allocation night reports nights_unused 1 and runs 1 on both the
        cold and the warm call."""
        approved = self._make_run(campaign=self.campaign, telescope_instrument='FTN/Approved')
        self._make_alloc_event(approved, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))
        pending = self._make_run(
            campaign=self.campaign,
            telescope_instrument='FTN/Pending',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )
        self._make_alloc_event(pending, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))

        cold = get_or_compute_rollup(self.campaign)
        self.assertEqual(cold['runs'], 1)
        self.assertEqual(cold['nights_unused'], 1)
        warm = get_or_compute_rollup(self.campaign)
        self.assertEqual(warm['runs'], 1)
        self.assertEqual(warm['nights_unused'], 1)

    def test_empty_campaign_returns_the_same_dict_from_both_paths(self):
        cold = get_or_compute_rollup(self.campaign)
        self.assertEqual(cold['runs'], 0)
        self.assertIsNone(cold['nights_unused'])
        self.assertFalse(cold['unused_known'])
        self.assertTrue(cold['unused_is_estimate'])
        warm = get_or_compute_rollup(self.campaign)
        self.assertEqual(warm, cold)

    def test_warm_path_query_cost_is_bounded_and_enumerated(self):
        """With the cache warm for a campaign of one run with one allocation event and no
        proposal code, get_or_compute_rollup() costs exactly three queries: the
        campaign_records_version() probe, the shared run-fetch (_rollup_runs()), and one
        allocation-event lookup for the single run."""
        run = self._make_run(campaign=self.campaign)
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(hours=1))
        get_or_compute_rollup(self.campaign)  # warm the cache

        with self.assertNumQueries(3):
            get_or_compute_rollup(self.campaign)


@override_settings(CACHES=TEST_CACHES)
class TestRollupPartiallyKnownUnusedTotal(CampaignTallyTestBase):
    """G-37-6/D-20: the contributing-vs-attempted matrix, the blank-code case, the cache
    contract and the accounting invariant for the roll-up's ``unused_unknown_runs`` count.

    Exercised through ``campaign_rollup()``, ``get_or_compute_rollup()`` and
    ``tally_segments()`` only -- never by reaching into a private module-level helper
    directly, so a test here would go red if a future change stopped routing a public path
    through the shared applier (mirrors 37-08's own discipline)."""

    def setUp(self):
        cache.clear()

    def test_exact_only_reports_no_unknown_runs_and_no_estimate(self):
        """D-20: a campaign with only an exact-count allocation run and no proposal code
        anywhere has nothing unknown and no estimate behind its figure."""
        run = self._make_run(campaign=self.campaign, telescope_instrument='FTN/ExactOnly')
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['nights_unused'], 1)
        self.assertTrue(rollup['unused_known'])
        self.assertFalse(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 0)

    def test_attempted_but_nothing_contributed_is_not_counted_as_an_estimate(self):
        """D-20: this is the case that reads `≈` today (bool(estimate_codes) was True
        merely because a code was collected). One allocation run with an exact figure plus
        one run with a non-blank code and no stored ProposalTimeAllocation: the total is the
        exact figure ALONE, unused_is_estimate is False (nothing contributed), and the
        unfetched run counts as one unknown run."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/AttemptedA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/AttemptedB', proposal_code='NEVER-37-10-A')

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['nights_unused'], 1)
        self.assertFalse(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 1)

    def test_a_contributing_estimate_is_counted_and_leaves_no_run_unknown(self):
        """D-20: restates test_exact_allocation_counts_are_added_alongside_the_estimate's
        expectations from the new key's side -- a fetched code contributes, so nothing about
        that run is unknown."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/ContribA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/ContribB', proposal_code='FETCHED-37-10-A')
        ProposalTimeAllocation.objects.create(
            proposal_code='FETCHED-37-10-A',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=20.0,
            used_hours=10.0,
            fetched_at=timezone.now(),
        )

        rollup = campaign_rollup(self.campaign)
        # 1 exact still-standing night + floor(10/10 + 0.5) == 1 estimated night.
        self.assertEqual(rollup['nights_unused'], 2)
        self.assertTrue(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 0)

    def test_mixed_contributing_and_attempted_co_occur_without_cancelling(self):
        """D-20: exact + one fetched code + one unfetched code -- the estimate qualifier and
        the unknown-run count are both true at once."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/MixedA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/MixedB', proposal_code='FETCHED-37-10-B')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/MixedC', proposal_code='NEVER-37-10-B')
        ProposalTimeAllocation.objects.create(
            proposal_code='FETCHED-37-10-B',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=20.0,
            used_hours=10.0,
            fetched_at=timezone.now(),
        )

        rollup = campaign_rollup(self.campaign)
        self.assertTrue(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 1)

    def test_two_runs_sharing_one_unfetched_code_count_as_two_unknown_runs(self):
        """D-20/D-10: the unknown count is per RUN, matching the two rows that each read
        `not yet known` -- NOT per distinct proposal code. D-10's once-per-distinct-code rule
        continues to govern only the CONTRIBUTING estimate (see the contributing counterpart
        test_d10_once_per_distinct_proposal_code_survives_the_warm_path, which must still
        report 3 for a SHARED fetched code) and is unchanged by this."""
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/SharedA', proposal_code='NEVER-37-10-SHARED')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/SharedB', proposal_code='NEVER-37-10-SHARED')

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['unused_unknown_runs'], 2)

    def test_blank_proposal_code_with_no_allocation_events_counts_as_one_unknown_run(self):
        """D-20's boundary reading: a run with a BLANK proposal_code and no allocation
        events has its own Progress cell reading `not yet known` too, so the strip must not
        absorb it as zero either -- counting only non-blank unfetched codes would leave this
        case standing."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/BlankA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/BlankB')  # proposal_code='' (default)

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['unused_unknown_runs'], 1)

    def test_nothing_known_at_all_leaves_the_strip_segment_unknown_not_partial(self):
        """D-20/D-06: a single run, blank code, no allocation events -- nights_unused stays
        None with unused_known False, and tally_segments()'s unused segment reports `known`
        False, so the template's FIRST branch (plain "not yet known") fires rather than the
        new "at least" branch."""
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/NothingKnown')

        rollup = campaign_rollup(self.campaign)
        self.assertIsNone(rollup['nights_unused'])
        self.assertFalse(rollup['unused_known'])
        # WR-03 (37-REVIEW.md): every not-yet-known roll-up must carry the SAME
        # unused_is_estimate value as every other not-yet-known writer in campaign_tally.py
        # (the empty-runs early return, campaign_rollup()'s initial dict, and
        # _without_unused_fields()'s cached reset all write True) -- this is the branch that
        # used to disagree (False) with all three of those.
        self.assertTrue(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 1)
        unused_segment = tally_segments(rollup)[-1]
        self.assertFalse(unused_segment['known'])

    def test_empty_campaign_reports_zero_unknown_runs_too(self):
        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['unused_unknown_runs'], 0)

    def test_not_yet_known_states_agree_on_every_unused_key_except_unknown_runs(self):
        """WR-03 (37-REVIEW.md): an empty campaign (unused_known False because there are no
        runs at all) and a campaign with one run that resolves nothing (unused_known False
        because nothing contributed) are the SAME logical "not yet known" state from the
        strip's point of view -- they must agree key-for-key on every ``unused_*`` field
        except ``unused_unknown_runs`` (0 vs. 1, since only the second campaign has an
        unresolved run to count)."""
        empty_rollup = campaign_rollup(self.campaign)

        other_campaign = TargetList.objects.create(name='WR-03 Nothing Known')
        self._make_run(campaign=other_campaign, telescope_instrument='FTN/WR03NothingKnown')
        nothing_known_rollup = campaign_rollup(other_campaign)

        self.assertEqual(empty_rollup['nights_unused'], nothing_known_rollup['nights_unused'])
        self.assertEqual(empty_rollup['unused_known'], nothing_known_rollup['unused_known'])
        self.assertEqual(empty_rollup['unused_is_estimate'], nothing_known_rollup['unused_is_estimate'])
        self.assertNotEqual(empty_rollup['unused_unknown_runs'], nothing_known_rollup['unused_unknown_runs'])
        self.assertEqual(empty_rollup['unused_unknown_runs'], 0)
        self.assertEqual(nothing_known_rollup['unused_unknown_runs'], 1)

    def test_cold_and_warm_calls_agree_on_a_partially_known_campaign(self):
        """The new key travels on both the cache-miss and cache-hit paths identically."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/PartialWarmA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/PartialWarmB', proposal_code='NEVER-37-10-C')

        cold = get_or_compute_rollup(self.campaign)
        warm = get_or_compute_rollup(self.campaign)
        self.assertEqual(cold, warm)
        self.assertEqual(cold['unused_unknown_runs'], 1)

    def test_pending_review_run_never_raises_the_unknown_count(self):
        """T-37-10-01: the unknown count is derived from the same already-excluded run set
        the shared applier's run-fetch uses, so it cannot become a side channel revealing a
        hidden pending-review run.
        An established count must stay unchanged when a pending-review run with its own
        unknown figure is added to the same campaign."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/PendingGuardA')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/PendingGuardB', proposal_code='NEVER-37-10-D')
        established = campaign_rollup(self.campaign)['unused_unknown_runs']
        self.assertEqual(established, 1)

        self._make_run(
            campaign=self.campaign,
            telescope_instrument='FTN/PendingGuardC',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )

        after = campaign_rollup(self.campaign)['unused_unknown_runs']
        self.assertEqual(after, established)

    def test_the_strip_total_plus_its_unknown_runs_accounts_for_every_run_in_the_rollup(self):
        """Accepted companion invariant (assumption-delta decision): for a campaign mixing
        all three kinds of run, the number of runs that contributed a known figure PLUS
        unused_unknown_runs equals rollup['runs']. Derived independently from
        tallies_for_runs() rather than from the applier, so this is a real check rather than
        a restatement -- it goes red the instant a future contributor kind is added without
        being accounted for on either side."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/InvariantExact')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        run_estimate = self._make_run(
            campaign=self.campaign, telescope_instrument='FTN/InvariantEstimate', proposal_code='FETCHED-37-10-INV'
        )
        ProposalTimeAllocation.objects.create(
            proposal_code='FETCHED-37-10-INV',
            semester='2026A',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=20.0,
            used_hours=10.0,
            fetched_at=timezone.now(),
        )
        self._make_run(
            campaign=self.campaign, telescope_instrument='FTN/InvariantUnknown', proposal_code='NEVER-37-10-INV'
        )

        rollup = campaign_rollup(self.campaign)
        per_run = tallies_for_runs([run_exact, run_estimate])
        contributor_count = sum(1 for t in per_run.values() if t['unused_known'])
        self.assertEqual(contributor_count + rollup['unused_unknown_runs'], rollup['runs'])

    def test_a_per_run_tally_never_carries_the_unknown_key_and_its_segments_report_zero(self):
        """Row-surface inertness: tally_for_run()'s dict must not carry unused_unknown_runs
        at all, and tally_segments() of a per-run tally must report unknown_runs 0 on every
        segment -- the strip-only prohibition, guarded from the row side."""
        run = self._make_run(campaign=self.campaign, telescope_instrument='FTN/RowInert')
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))

        tally = tally_for_run(run)
        self.assertNotIn('unused_unknown_runs', tally)
        for segment in tally_segments(tally):
            self.assertEqual(segment['unknown_runs'], 0)


@override_settings(CACHES=TEST_CACHES)
class TestRollupUnusedByProposal(CampaignTallyTestBase):
    """FIX-10 (D-08, UI-SPEC Surface 2): ``rollup['unused_by_proposal']`` -- one entry per
    distinct non-blank ``proposal_code`` among the roll-up's runs that have no allocation
    events of their own, sorted case-insensitively with the code as the tie-break, and
    never stored in the cache (the cached roll-up carries ``[]``)."""

    def setUp(self):
        cache.clear()

    @staticmethod
    def _allocation(code: str, unused_hours: float) -> ProposalTimeAllocation:
        return ProposalTimeAllocation.objects.create(
            proposal_code=code,
            semester='2026B',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=unused_hours,
            used_hours=0.0,
            fetched_at=timezone.now(),
        )

    def test_two_runs_sharing_a_code_give_one_entry(self):
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/KeyA', proposal_code='KEY2026B-004')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/KeyB', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['unused_by_proposal'], [{'code': 'KEY2026B-004', 'count': 14, 'known': True}])
        # D-10 unchanged: the shared code is added to the strip's total once.
        self.assertEqual(rollup['nights_unused'], 14)

    def test_an_unfetched_code_is_not_known_never_zero_and_entries_sort_case_insensitively(self):
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/One', proposal_code='b-code')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Two', proposal_code='KEY2026B-004')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Three', proposal_code='A-code')
        self._allocation('KEY2026B-004', 140.0)
        self._allocation('A-code', 10.0)

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(
            rollup['unused_by_proposal'],
            [
                {'code': 'A-code', 'count': 1, 'known': True},
                {'code': 'b-code', 'count': None, 'known': False},
                {'code': 'KEY2026B-004', 'count': 14, 'known': True},
            ],
        )

    def test_codes_equal_but_for_case_order_by_the_code_itself(self):
        """Edge FIX-10 ordering: a stable order when two codes casefold alike."""
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Lower', proposal_code='abc')
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Upper', proposal_code='ABC')

        codes = [entry['code'] for entry in campaign_rollup(self.campaign)['unused_by_proposal']]
        self.assertEqual(codes, ['ABC', 'abc'])

    def test_a_code_held_by_an_own_allocation_run_and_an_estimate_run_gives_one_entry(self):
        """Edge FIX-10 adjacency: only the run with no allocation events puts the code on a line;
        a code held only by runs with their own allocation events gets no line."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/Own', proposal_code='MIX-001')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Est', proposal_code='MIX-001')
        run_only_exact = self._make_run(
            campaign=self.campaign, telescope_instrument='FTN/OnlyOwn', proposal_code='OWN-ONLY-001'
        )
        self._make_alloc_event(run_only_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._allocation('MIX-001', 20.0)
        self._allocation('OWN-ONLY-001', 50.0)

        rollup = campaign_rollup(self.campaign)
        self.assertEqual(rollup['unused_by_proposal'], [{'code': 'MIX-001', 'count': 2, 'known': True}])

    def test_no_estimate_code_gives_an_empty_list(self):
        """Edge FIX-10 empty: blank codes and exact-only runs give no entry."""
        run_exact = self._make_run(campaign=self.campaign, telescope_instrument='FTN/Exact')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Blank', proposal_code='')

        self.assertEqual(campaign_rollup(self.campaign)['unused_by_proposal'], [])

    def test_an_empty_campaign_carries_an_empty_list(self):
        self.assertEqual(campaign_rollup(self.campaign)['unused_by_proposal'], [])
        self.assertEqual(get_or_compute_rollup(self.campaign)['unused_by_proposal'], [])

    def test_a_pending_review_run_never_puts_its_code_on_a_line(self):
        """T-41.1-34: the entries come from the roll-up's approved, publicly visible run set only."""
        self._make_run(
            campaign=self.campaign,
            telescope_instrument='FTN/Pending',
            proposal_code='PENDING-ONLY-001',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )
        self.assertEqual(campaign_rollup(self.campaign)['unused_by_proposal'], [])

    def test_the_cached_rollup_stores_an_empty_list_and_the_warm_path_recomputes_it(self):
        self._make_run(campaign=self.campaign, telescope_instrument='FTN/Cached', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)

        records_version = campaign_records_version(self.campaign)
        cold = get_or_compute_rollup(self.campaign, records_version=records_version)
        stored = cache.get(build_rollup_cache_key(self.campaign.pk, records_version))
        self.assertEqual(stored['unused_by_proposal'], [])

        warm = get_or_compute_rollup(self.campaign, records_version=records_version)
        self.assertEqual(cold, warm)
        self.assertEqual(warm['unused_by_proposal'], [{'code': 'KEY2026B-004', 'count': 14, 'known': True}])

    def test_the_per_run_tally_never_carries_the_per_proposal_key(self):
        run = self._make_run(campaign=self.campaign, telescope_instrument='FTN/PerRun', proposal_code='KEY2026B-004')
        self.assertNotIn('unused_by_proposal', tally_for_run(run))


class TestCampaignRecordsVersion(CampaignTallyTestBase):
    def test_no_runs_returns_none(self):
        self.assertIsNone(campaign_records_version(self.campaign))

    def test_returns_the_newest_stamp_across_the_campaigns_runs(self):
        run = self._make_run(campaign=self.campaign)
        record = self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self.assertEqual(campaign_records_version(self.campaign), record.modified)

    def test_pending_review_run_is_excluded(self):
        run = self._make_run(campaign=self.campaign, approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self.assertIsNone(campaign_records_version(self.campaign))


@override_settings(CACHES=TEST_CACHES)
class TestTallyNeverWritesRunStatus(CampaignTallyTestBase):
    """TALLY-03's two-part guard: a behavioural before/after snapshot across every tally
    entry point and both cache orders, plus a syntax-tree assertion that no module in the
    computation path assigns to the field."""

    def setUp(self):
        cache.clear()

    def _exercise_every_entry_point(self, run: CampaignRun) -> None:
        tally_for_run(run)
        get_or_compute_tally(run)  # cache miss
        get_or_compute_tally(run)  # cache hit
        cache.clear()
        get_or_compute_tally(run)  # miss again (hit-then-miss ordering)
        tallies_for_runs([run])
        unused_nights_for_run(run)
        campaign_rollup(self.campaign)

    def test_run_status_unchanged_for_a_fully_observed_run(self):
        run = self._make_run(campaign=self.campaign, run_status=CampaignRun.RunStatus.OBSERVED)
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        before = CampaignRun.objects.get(pk=run.pk).run_status
        self._exercise_every_entry_point(run)
        after = CampaignRun.objects.get(pk=run.pk).run_status
        self.assertEqual(before, after)

    def test_run_status_unchanged_for_a_run_with_no_linked_records(self):
        run = self._make_run(campaign=self.campaign)
        before = CampaignRun.objects.get(pk=run.pk).run_status
        self._exercise_every_entry_point(run)
        after = CampaignRun.objects.get(pk=run.pk).run_status
        self.assertEqual(before, after)

    def test_no_computation_path_module_assigns_to_run_status_attribute(self):
        """Static AST check over the four named modules -- a docstring or comment
        mentioning the field cannot make this pass or fail spuriously, since only actual
        ast.Assign/ast.Call nodes are inspected, never the source text."""
        modules = (campaign_tally, status_vocabulary, proposal_allocation, campaign_gap)
        for module in modules:
            tree = ast.parse(inspect.getsource(module))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        self.assertFalse(
                            isinstance(target, ast.Attribute) and target.attr == 'run_status',
                            f'{module.__name__} assigns to .run_status at line {node.lineno}',
                        )
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'update':
                    for keyword in node.keywords:
                        self.assertNotEqual(
                            keyword.arg,
                            'run_status',
                            f'{module.__name__} calls update(run_status=...) at line {node.lineno}',
                        )
