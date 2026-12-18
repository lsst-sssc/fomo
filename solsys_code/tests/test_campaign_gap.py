"""Unit tests for the pure-computation coverage-gap module (GAP-02/GAPB-01) + import guard
(GAP-01).

`campaign_gap.py` depends on `telescope_runs.sun_event`/`observing_night` for ephemerides and
site-local nights, and (as of GAPB-01) on `calendar_utils`, `campaign_attribution`,
`observation_projector` and `status_vocabulary` for the second, observation-event claim
source -- never the heavy SPICE-loading ephemeris/views module. This module's own static
import-guard test mirrors the grep this file's plan verification step also runs, so the two stay
in agreement.

Always uses `tom_targets.tests.factories.NonSiderealTargetFactory` for any Target fixture --
never `SiderealTargetFactory` (CLAUDE.md: FOMO is exclusively for Solar System / non-sidereal
targets).
"""

import inspect
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from types import SimpleNamespace
from unittest import mock

from django.core.cache import cache
from django.db.models.signals import post_save
from django.test import TestCase, override_settings
from django.urls import reverse
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import campaign_gap, campaign_utils
from solsys_code.calendar_utils import SITE_TELESCOPE_MAP
from solsys_code.campaign_attribution import LCO_SITE_CLASS_OBSCODES
from solsys_code.campaign_forms import CampaignGapAnalysisForm
from solsys_code.campaign_gap import (
    DEFAULT_WINDOW_DAYS,
    MAX_WINDOW_DAYS,
    build_gap_cache_key,
    claimed_dates,
    clamp_date_range,
    observable_dates,
    observation_claimed_dates,
)
from solsys_code.models import CalendarEventMeta, CampaignRun
from solsys_code.observation_projector import receiver_on_record_save
from solsys_code.solsys_code_observatory.models import Observatory

# 39.1 IN-04: a LOCATION of its own, so this module's locmem cache is never the same store as
# another test module's (locmem caches with the same LOCATION share one dict in a process).
TEST_CACHES = {
    'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache', 'LOCATION': 'campaign-gap-tests'}
}


class TestClampDateRange(TestCase):
    """D-11: 90-day default window; 180-day hard cap; a smaller request is honoured."""

    def test_default_window_is_90_days(self):
        today = date(2026, 7, 4)
        start, end = clamp_date_range(today, None)
        self.assertEqual(start, today)
        self.assertEqual(end, today + timedelta(days=DEFAULT_WINDOW_DAYS))

    def test_far_future_end_clamps_to_180_days(self):
        today = date(2026, 7, 4)
        start, end = clamp_date_range(today, today + timedelta(days=500))
        self.assertEqual(start, today)
        self.assertEqual(end, today + timedelta(days=MAX_WINDOW_DAYS))

    def test_request_inside_cap_is_honoured(self):
        today = date(2026, 7, 4)
        start, end = clamp_date_range(today, today + timedelta(days=30))
        self.assertEqual(start, today)
        self.assertEqual(end, today + timedelta(days=30))

    def test_past_start_anchors_the_default_window(self):
        """FIX-09 (D-09): the window starts at the requested start, which may be in the past."""
        self.assertEqual(clamp_date_range(date(2026, 7, 1), None), (date(2026, 7, 1), date(2026, 9, 29)))

    def test_future_start_defaults_to_90_days_after_it(self):
        """FIX-09: a future start gets the same 90-day default, counted from that start."""
        start = date(2027, 3, 1)
        self.assertEqual(clamp_date_range(start, None), (start, start + timedelta(days=DEFAULT_WINDOW_DAYS)))

    def test_any_start_caps_the_end_at_180_days_after_it(self):
        """FIX-09 / T-41.1-36: no start date widens the window beyond 180 days."""
        for start in (date(2026, 7, 1), date(2027, 3, 1), date(2020, 1, 1)):
            with self.subTest(start=start):
                self.assertEqual(
                    clamp_date_range(start, start + timedelta(days=500)),
                    (start, start + timedelta(days=MAX_WINDOW_DAYS)),
                )

    def test_end_before_start_is_floored_at_start(self):
        """FIX-09 (WR-02 kept): an end before the start is floored at the start."""
        start = date(2026, 7, 10)
        self.assertEqual(clamp_date_range(start, date(2026, 7, 1)), (start, start))

    def test_default_end_near_date_max_is_date_max_not_an_error(self):
        """GC-01 (CR-01): the clamp never raises; an end that would pass date.max is date.max."""
        self.assertEqual(clamp_date_range(date(9999, 12, 1), None), (date(9999, 12, 1), date.max))
        self.assertEqual(clamp_date_range(date.max, date.max), (date.max, date.max))
        self.assertEqual(
            clamp_date_range(date(9999, 12, 1), date(9999, 12, 30)), (date(9999, 12, 1), date(9999, 12, 30))
        )

    def test_request_inside_the_window_near_date_max_is_honoured(self):
        """GC-01: an explicit end inside the window is unchanged even when the cap would overflow."""
        self.assertEqual(
            clamp_date_range(date(9999, 8, 1), date(9999, 8, 3)),
            (date(9999, 8, 1), date(9999, 8, 3)),
        )


class TestBuildGapCacheKey(TestCase):
    """D-10: cache key includes all four dimensions; null target encoded as 'none'."""

    def test_key_contains_all_four_dimensions(self):
        d0 = date(2026, 7, 4)
        d1 = date(2026, 10, 2)
        key = build_gap_cache_key(1, None, 5, d0, d1)
        self.assertIn('1', key)
        self.assertIn('none', key)
        self.assertIn('5', key)
        self.assertIn(d0.isoformat(), key)
        self.assertIn(d1.isoformat(), key)

    def test_null_vs_real_target_do_not_collide(self):
        d0 = date(2026, 7, 4)
        d1 = date(2026, 10, 2)
        key_none = build_gap_cache_key(1, None, 5, d0, d1)
        key_real = build_gap_cache_key(1, 7, 5, d0, d1)
        self.assertNotEqual(key_none, key_real)


class TestObservableDates(TestCase):
    """D-03/D-04: non-zero dark window counts as observable; a ValueError date is skipped."""

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='268',
            name='Las Campanas (Magellan-Clay)',
            short_name='Magellan-Clay',
            lon=-70.6926,
            lat=-29.0146,
            altitude=2402.0,
            timezone='America/Santiago',
        )

    def test_returns_dates_with_nonzero_dark_window(self):
        start = date(2026, 6, 10)
        end = date(2026, 6, 12)
        result = observable_dates(self.site, start, end)
        # All 3 nights at a mid-latitude site should have a real dark window.
        self.assertEqual(result, {start, start + timedelta(days=1), end})

    def test_valueerror_date_is_skipped_loop_completes(self):
        start = date(2026, 6, 10)
        end = date(2026, 6, 12)
        middle = start + timedelta(days=1)

        real_sun_event = campaign_gap.sun_event

        def flaky_sun_event(site, d, kind):
            if d == middle:
                raise ValueError('simulated unknown date')
            return real_sun_event(site, d, kind)

        with mock.patch('solsys_code.campaign_gap.sun_event', side_effect=flaky_sun_event):
            result = observable_dates(self.site, start, end)

        self.assertNotIn(middle, result)
        self.assertIn(start, result)
        self.assertIn(end, result)


@override_settings(CACHES=TEST_CACHES)
class TestClaimedDates(TestCase):
    """D-05/D-08: window-range claiming, exclusions, and undated (TBD) flagging."""

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='269',
            name='Las Campanas (Magellan-Baade)',
            short_name='Magellan-Baade',
            lon=-70.6926,
            lat=-29.0146,
            altitude=2402.0,
            timezone='America/Santiago',
        )
        cls.other_site = Observatory.objects.create(
            obscode='809',
            name='La Silla (NTT)',
            short_name='NTT',
            lon=-70.7345,
            lat=-29.2567,
            altitude=2400.0,
            timezone='America/Santiago',
        )
        cls.campaign = TargetList.objects.create(name='3I/ATLAS')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)

    def setUp(self):
        cache.clear()

    def _make_run(self, **kwargs):
        defaults = {
            'campaign': self.campaign,
            'telescope_instrument': 'Magellan-Baade/IMACS',
            'site': self.site,
            'approval_status': CampaignRun.ApprovalStatus.APPROVED,
            'run_status': CampaignRun.RunStatus.OBSERVED,
        }
        defaults.update(kwargs)
        return CampaignRun.objects.create(**defaults)

    def test_approved_run_claims_its_single_night_window(self):
        night = date(2026, 7, 10)
        self._make_run(window_start=night, window_end=night, telescope_instrument='A')
        claimed, undated, unattributed, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.site)
        self.assertIn(night, claimed)
        self.assertEqual(len(claimed), 1)
        self.assertEqual(undated, [])
        self.assertEqual(unattributed, [])
        self.assertEqual(pending_narrowing, [])

    def test_range_run_claims_every_date_in_window(self):
        window_start = date(2026, 8, 1)
        window_end = date(2026, 8, 4)
        self._make_run(window_start=window_start, window_end=window_end, telescope_instrument='RANGE')
        claimed, undated, _, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.site)
        expected = {
            date(2026, 8, 1),
            date(2026, 8, 2),
            date(2026, 8, 3),
            date(2026, 8, 4),
        }
        self.assertEqual(claimed, expected)
        self.assertEqual(undated, [])
        # A ground run with a range never lands in pending_narrowing_runs -- that bucket
        # is space-only (ASSET-02).
        self.assertEqual(pending_narrowing, [])

    def test_cancelled_run_not_claimed(self):
        night = date(2026, 7, 11)
        self._make_run(
            window_start=night, window_end=night, telescope_instrument='B', run_status=CampaignRun.RunStatus.CANCELLED
        )
        claimed, _, _, _, _, _ = claimed_dates(self.campaign, self.target, self.site)
        self.assertNotIn(night, claimed)

    def test_pending_review_run_not_claimed(self):
        night = date(2026, 7, 12)
        self._make_run(
            window_start=night,
            window_end=night,
            telescope_instrument='C',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )
        claimed, _, _, _, _, _ = claimed_dates(self.campaign, self.target, self.site)
        self.assertNotIn(night, claimed)

    def test_undated_runs_flagged(self):
        run = self._make_run(window_start=None, window_end=None, telescope_instrument='E')
        claimed, undated, _, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.site)
        self.assertIn(run, undated)
        self.assertNotIn(None, claimed)
        # No date should have been added on behalf of this run.
        self.assertEqual(len(claimed), 0)
        # TBD runs never land in pending_narrowing_runs (D-09 explicit distinction).
        self.assertEqual(pending_narrowing, [])

    def test_different_site_not_claimed(self):
        night = date(2026, 7, 15)
        self._make_run(window_start=night, window_end=night, telescope_instrument='F', site=self.other_site)
        claimed, _, _, _, _, _ = claimed_dates(self.campaign, self.target, self.site)
        self.assertNotIn(night, claimed)


@override_settings(CACHES=TEST_CACHES)
class TestClaimedDatesSpaceMission(TestCase):
    """ASSET-01/ASSET-02/D-09: space-mission runs claim nothing until narrowed to a
    single night; an un-narrowed range lands in pending_narrowing_runs, never
    undated_runs; a TBD space-mission run lands in undated_runs, never
    pending_narrowing_runs (D-09's explicit distinction)."""

    @classmethod
    def setUpTestData(cls):
        cls.space_site = Observatory.objects.create(
            obscode='250',
            name='Test Space Telescope',
            short_name='TST',
            observations_type=Observatory.SATELLITE_OBSTYPE,
        )
        cls.campaign = TargetList.objects.create(name='Space Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)

    def setUp(self):
        cache.clear()

    def _make_run(self, **kwargs):
        defaults = {
            'campaign': self.campaign,
            'telescope_instrument': 'HST/WFC3',
            'site': self.space_site,
            'approval_status': CampaignRun.ApprovalStatus.APPROVED,
            'run_status': CampaignRun.RunStatus.OBSERVED,
        }
        defaults.update(kwargs)
        return CampaignRun.objects.create(**defaults)

    def test_narrowed_space_run_claims_its_single_night(self):
        night = date(2026, 9, 1)
        self._make_run(window_start=night, window_end=night, telescope_instrument='Narrowed')
        claimed, undated, _, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.space_site)
        self.assertEqual(claimed, {night})
        self.assertEqual(undated, [])
        self.assertEqual(pending_narrowing, [])

    def test_unnarrowed_space_run_claims_nothing_and_lands_in_pending_narrowing(self):
        window_start = date(2026, 9, 1)
        window_end = date(2026, 9, 10)
        run = self._make_run(window_start=window_start, window_end=window_end, telescope_instrument='Unnarrowed')
        claimed, undated, _, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.space_site)
        self.assertEqual(claimed, set())
        self.assertEqual(undated, [])
        self.assertIn(run, pending_narrowing)
        self.assertEqual(len(pending_narrowing), 1)

    def test_tbd_space_run_lands_in_undated_not_pending_narrowing(self):
        run = self._make_run(window_start=None, window_end=None, telescope_instrument='TBD')
        claimed, undated, _, pending_narrowing, _, _ = claimed_dates(self.campaign, self.target, self.space_site)
        self.assertEqual(claimed, set())
        self.assertIn(run, undated)
        self.assertEqual(pending_narrowing, [])


@override_settings(CACHES=TEST_CACHES)
class TestClaimedDatesMultiTarget(TestCase):
    """Pitfall 4: a multi-target campaign's target=None runs are unattributed, not counted."""

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='E10',
            name='Siding Spring (FTS)',
            short_name='FTS',
            lon=149.0708,
            lat=-31.2733,
            altitude=1165.0,
            timezone='Australia/Sydney',
        )
        cls.campaign = TargetList.objects.create(name='Multi-target Campaign')
        cls.target_a = NonSiderealTargetFactory.create()
        cls.target_b = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target_a, cls.target_b)

    def setUp(self):
        cache.clear()

    def test_target_none_run_is_unattributed_not_claimed_for_either_target(self):
        night = date(2026, 7, 20)
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTS/Sinistro',
            site=self.site,
            target=None,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        claimed_a, _, unattributed_a, _, _, _ = claimed_dates(self.campaign, self.target_a, self.site)
        claimed_b, _, unattributed_b, _, _, _ = claimed_dates(self.campaign, self.target_b, self.site)
        self.assertNotIn(night, claimed_a)
        self.assertNotIn(night, claimed_b)
        self.assertEqual(len(unattributed_a), 1)
        self.assertEqual(len(unattributed_b), 1)

    def test_target_specific_run_claimed_only_for_its_own_target(self):
        night = date(2026, 7, 21)
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTS/Sinistro-2',
            site=self.site,
            target=self.target_a,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        claimed_a, _, _, _, _, _ = claimed_dates(self.campaign, self.target_a, self.site)
        claimed_b, _, _, _, _, _ = claimed_dates(self.campaign, self.target_b, self.site)
        self.assertIn(night, claimed_a)
        self.assertNotIn(night, claimed_b)


def _create_observation_record_without_projection(**kwargs):
    """Create an ObservationRecord with the observation projector's post_save receiver
    disconnected (34-01/WR-02 precedent, `test_campaign_attribution.py`): these fixtures'
    deliberately incomplete/synthetic `parameters`/schedule fields would otherwise either
    log as 'unprojectable' or, for a would-be-complete fixture, auto-create a
    CalendarEventMeta this module's own manual attribution fixtures would then collide with
    (`CalendarEventMeta.observation_record` is a OneToOneField).
    """
    post_save.disconnect(
        receiver_on_record_save,
        sender=ObservationRecord,
        dispatch_uid='solsys_code.observation_projector.post_save',
    )
    try:
        return ObservationRecord.objects.create(**kwargs)
    finally:
        post_save.connect(
            receiver_on_record_save,
            sender=ObservationRecord,
            weak=False,
            dispatch_uid='solsys_code.observation_projector.post_save',
        )


@override_settings(CACHES=TEST_CACHES)
class TestObservationClaimedDates(TestCase):
    """GAPB-01 (D-16..D-19): observed/scheduled observation blocks claim their site-local
    night alongside approved run windows; a queued/expired/cancelled/failed/inconsistent
    record claims nothing; a record whose site cannot be resolved is counted, never
    silently dropped; the claimed set is a union regardless of which source adds a night
    first.
    """

    @classmethod
    def setUpTestData(cls):
        # Haleakala/FTN -- a real, verified rung-1 (observed_site/observed_telescope
        # parameter) resolution target: derive_telescope('ogg', '2m0a') -> 'FTN' ->
        # campaign_attribution.OBSERVED_TELESCOPE_OBSCODES['FTN'] -> 'F65'.
        cls.site = Observatory.objects.create(
            obscode='F65',
            name='Haleakala (FTN)',
            short_name='FTN',
            lon=-156.2570,
            lat=20.7075,
            altitude=3055.0,
            timezone='Pacific/Honolulu',
        )
        # Siding Spring/FTS -- a real rung-1 label resolution target: derive_telescope('coj',
        # '2m0a') -> 'FTS' -> campaign_attribution.OBSERVED_TELESCOPE_OBSCODES['FTS'] -> 'E10'.
        # Used as the "resolves to a DIFFERENT observatory" fixture below.
        cls.other_site = Observatory.objects.create(
            obscode='E10',
            name='Siding Spring (FTS)',
            short_name='FTS',
            lon=149.0708,
            lat=-31.2733,
            altitude=1165.0,
            timezone='Australia/Sydney',
        )
        cls.campaign = TargetList.objects.create(name='Observation Claims Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)

    def setUp(self):
        cache.clear()

    def _make_record(self, **kwargs):
        defaults = {
            'target': self.target,
            'facility': 'LCO',
            'status': 'COMPLETED',
            'parameters': {},
        }
        defaults.update(kwargs)
        return _create_observation_record_without_projection(**defaults)

    def test_observed_block_claims_its_site_local_night(self):
        night = date(2026, 8, 1)
        self._make_record(
            observation_id='OBSCLAIM-OBSERVED',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 1, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 2, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, {night})
        self.assertEqual(site_unknown, 0)

    def test_scheduled_block_claims_its_site_local_night(self):
        night = date(2026, 8, 3)
        self._make_record(
            observation_id='OBSCLAIM-SCHEDULED',
            status='PENDING',
            scheduled_start=datetime(2026, 8, 3, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 4, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, {night})
        self.assertEqual(site_unknown, 0)

    def test_queued_record_with_a_request_window_claims_nothing(self):
        self._make_record(
            observation_id='OBSCLAIM-QUEUED',
            status='PENDING',
            parameters={
                'observed_site': 'ogg',
                'observed_telescope': '2m0a',
                'start': '2026-08-05T22:00:00',
                'end': '2026-08-06T04:00:00',
            },
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 0)

    def test_terminal_and_inconsistent_records_claim_nothing(self):
        for i, status in enumerate(('WINDOW_EXPIRED', 'CANCELED', 'FAILURE_LIMIT_REACHED', 'NOT_ATTEMPTED')):
            self._make_record(
                observation_id=f'OBSCLAIM-TERMINAL-{i}',
                status=status,
                scheduled_start=datetime(2026, 8, 10 + i, 22, 0, tzinfo=dt_timezone.utc),
                scheduled_end=datetime(2026, 8, 11 + i, 4, 0, tzinfo=dt_timezone.utc),
                parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
            )
        # Inconsistent: only scheduled_start set.
        self._make_record(
            observation_id='OBSCLAIM-INCONSISTENT',
            status='PENDING',
            scheduled_start=datetime(2026, 8, 20, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=None,
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 0)

    def test_record_resolving_to_a_different_observatory_claims_nothing_for_this_site(self):
        self._make_record(
            observation_id='OBSCLAIM-OTHERSITE',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 15, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 16, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'coj', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 0)
        # Sanity: the SAME record (a COJ 2-metre, the FTS) does claim its night at E10, the
        # telescope it actually resolves to.
        other_claimed, _ = observation_claimed_dates(self.campaign, self.target, self.other_site)
        self.assertEqual(other_claimed, {date(2026, 8, 15)})

    def test_record_with_unresolvable_site_increments_unknown_count_not_claimed(self):
        self._make_record(
            observation_id='OBSCLAIM-UNKNOWNSITE',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 17, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 18, 4, 0, tzinfo=dt_timezone.utc),
            parameters={},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 1)

    def test_record_with_unconfigured_facility_increments_unknown_count_never_raises(self):
        """CR-03 (37-REVIEW.md) regression: observation_projector.facility_for() raises
        ImportError for a facility name absent from TOM_FACILITY_CLASSES -- this must
        degrade to the same site-unknown bucket an unresolvable site already falls into,
        never a 500 on the anonymous gap-analysis page."""
        self._make_record(
            observation_id='OBSCLAIM-BADFACILITY',
            facility='NOT_A_CONFIGURED_FACILITY',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 17, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 18, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 1)

    def test_record_time_window_raising_is_skipped_never_aborts_the_loop(self):
        # status='COMPLETED' with both schedule fields None still classifies OBSERVED
        # (status_vocabulary.classify_record()'s "completed-no-block" case) -- with no
        # parameters['start']/['end'] either, record_time_window() raises KeyError, which
        # must be skipped as unknown rather than aborting the whole computation. A second,
        # perfectly good record proves the loop really does continue past it.
        self._make_record(
            observation_id='OBSCLAIM-RAISES',
            status='COMPLETED',
            scheduled_start=None,
            scheduled_end=None,
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        good_night = date(2026, 8, 19)
        self._make_record(
            observation_id='OBSCLAIM-RAISES-SIBLING',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 19, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 20, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        observation_claimed, site_unknown = observation_claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(observation_claimed, {good_night})
        self.assertEqual(site_unknown, 0)

    def test_union_with_approved_run_window_produces_one_claimed_date(self):
        night = date(2026, 8, 1)
        self._make_record(
            observation_id='OBSCLAIM-UNION',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 1, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 8, 2, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        claimed, _, _, _, observation_claimed, site_unknown = claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(claimed, {night})
        self.assertEqual(observation_claimed, {night})
        self.assertEqual(site_unknown, 0)

    def test_result_claimed_dates_sorted_and_unique_run_window_seeded_first(self):
        night = date(2026, 9, 1)
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        self._make_record(
            observation_id='OBSCLAIM-ORDER-A',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 2, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        result = campaign_gap._compute_gap(self.campaign, self.target, self.site, night, night)
        self.assertEqual(result['claimed_dates'], [night])

    def test_result_claimed_dates_sorted_and_unique_observation_seeded_first(self):
        night = date(2026, 9, 2)
        self._make_record(
            observation_id='OBSCLAIM-ORDER-B',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 2, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 3, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        result = campaign_gap._compute_gap(self.campaign, self.target, self.site, night, night)
        self.assertEqual(result['claimed_dates'], [night])

    def test_campaign_with_no_observation_events_behaves_like_run_window_only(self):
        night = date(2026, 8, 30)
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=night,
            window_end=night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        claimed, _, _, _, observation_claimed, site_unknown = claimed_dates(self.campaign, self.target, self.site)
        self.assertEqual(claimed, {night})
        self.assertEqual(observation_claimed, set())
        self.assertEqual(site_unknown, 0)

    def test_campaign_with_observations_but_no_runs_is_well_formed(self):
        night = date(2026, 8, 31)
        self._make_record(
            observation_id='OBSCLAIM-NORUNS',
            status='COMPLETED',
            scheduled_start=datetime(2026, 8, 31, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 1, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )
        claimed, undated, unattributed, pending_narrowing, observation_claimed, site_unknown = claimed_dates(
            self.campaign, self.target, self.site
        )
        self.assertEqual(claimed, {night})
        self.assertEqual(observation_claimed, {night})
        self.assertEqual(undated, [])
        self.assertEqual(unattributed, [])
        self.assertEqual(pending_narrowing, [])
        self.assertEqual(site_unknown, 0)

    def test_compute_gap_bounds_claimed_dates_to_the_requested_range(self):
        """WR-11 (37-REVIEW.md): claimed_dates()/observation_claimed_dates() are campaign/
        site-wide, not scoped to [start, end] -- _compute_gap()'s own 'claimed_dates'/
        'observation_claimed_dates' result keys (rendered as the "Claimed nights" list)
        must be bounded to the requested range, so a user asking about the next 30 days is
        not shown claimed nights from years ago or years ahead."""
        in_range_night = date(2026, 9, 1)
        out_of_range_run_night = date(2020, 1, 1)
        out_of_range_obs_night = date(2030, 1, 1)
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=in_range_night,
            window_end=in_range_night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT4',
            site=self.site,
            window_start=out_of_range_run_night,
            window_end=out_of_range_run_night,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        self._make_record(
            observation_id='OBSCLAIM-OUT-OF-RANGE',
            status='COMPLETED',
            scheduled_start=datetime(2030, 1, 1, 22, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2030, 1, 2, 4, 0, tzinfo=dt_timezone.utc),
            parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'},
        )

        # Sanity: claimed_dates() itself is genuinely unbounded (its own documented contract).
        claimed, *_ = claimed_dates(self.campaign, self.target, self.site)
        self.assertIn(out_of_range_run_night, claimed)

        result = campaign_gap._compute_gap(self.campaign, self.target, self.site, in_range_night, in_range_night)
        self.assertEqual(result['claimed_dates'], [in_range_night])
        self.assertNotIn(out_of_range_run_night, result['claimed_dates'])
        self.assertNotIn(out_of_range_obs_night, result['observation_claimed_dates'])
        # gap_dates must still be computed from the UNBOUNDED claimed set -- the
        # out-of-range run does not resurrect the in-range night as a "gap".
        self.assertEqual(result['gap_dates'], [])


@override_settings(CACHES=TEST_CACHES)
class TestObservationSiteResolutionByTelescopeClass(TestCase):
    """42.1 FIX-18 (D-18, D-19): the gap analysis resolves an observation to the set of LCO
    telescopes of its (site, aperture class) pair -- never one obscode per site, and never the
    dome -- so a COJ 1-metre observation is counted at Q63 and Q64, never at E10 (the 2-metre).
    """

    @classmethod
    def setUpTestData(cls):
        # Every site carries a usable timezone: observation_claimed_dates() returns an empty set
        # for a site without one (research Pitfall 8), which would let a negative test pass for
        # the wrong reason.
        cls.sites = {
            obscode: Observatory.objects.create(
                obscode=obscode, name=f'Gap fixture {obscode}', short_name=obscode, timezone=zone
            )
            for obscode, zone in (
                ('E10', 'Australia/Sydney'),
                ('Q58', 'Australia/Sydney'),
                ('Q59', 'Australia/Sydney'),
                ('Q63', 'Australia/Sydney'),
                ('Q64', 'Australia/Sydney'),
                ('W85', 'America/Santiago'),
                ('W86', 'America/Santiago'),
                ('W87', 'America/Santiago'),
            )
        }
        cls.campaign = TargetList.objects.create(name='Telescope Class Resolution Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        # A class-wide run has no site (CampaignRun.telescope_class is permanent: per-site detail
        # lives on the observations, never on the run), and a site-resolved run names one telescope.
        cls.class_wide_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='LCO 1m0 network',
            site=None,
            telescope_class='1m0',
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        cls.w85_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='LSC-1m0 A',
            site=cls.sites['W85'],
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )

    def setUp(self):
        cache.clear()

    def _make_record(self, observation_id, night, parameters, hour=22):
        """A COMPLETED record with a one-hour block starting at ``hour`` UTC on ``night``."""
        start = datetime(night.year, night.month, night.day, hour, 0, tzinfo=dt_timezone.utc)
        return _create_observation_record_without_projection(
            target=self.target,
            facility='LCO',
            status='COMPLETED',
            observation_id=observation_id,
            scheduled_start=start,
            scheduled_end=start + timedelta(hours=1),
            parameters=parameters,
        )

    def _attribute(self, record, run):
        """Link ``record`` to ``run`` through a CalendarEventMeta, as the attribution queue does."""
        event = CalendarEvent.objects.create(
            title=f'Attributed {record.observation_id}',
            start_time=record.scheduled_start,
            end_time=record.scheduled_end,
        )
        return CalendarEventMeta.objects.create(event=event, run=run, observation_record=record)

    def _claimed_at(self, obscode):
        return observation_claimed_dates(self.campaign, self.target, self.sites[obscode])

    def test_the_resolution_is_a_set_of_obscodes_for_the_listed_pair(self):
        """The ladder's rung 1 and its fall-through, asserted directly on the function."""
        resolve = campaign_gap.observation_site_obscodes
        coj_1m = SimpleNamespace(parameters={'observed_site': 'coj', 'observed_telescope': '1m0a'})
        coj_2m = SimpleNamespace(parameters={'observed_site': 'coj', 'observed_telescope': '2m0a'})
        ogg_2m = SimpleNamespace(parameters={'observed_site': 'ogg', 'observed_telescope': '2m0a'})
        bare = SimpleNamespace(parameters={})
        self.assertEqual(resolve(coj_1m, None), frozenset({'Q63', 'Q64'}))
        self.assertEqual(resolve(coj_2m, None), frozenset({'E10'}))
        self.assertEqual(resolve(ogg_2m, None), frozenset({'F65'}))
        self.assertEqual(resolve(bare, 'W85'), frozenset({'W85'}))
        self.assertEqual(resolve(bare, None), frozenset())
        # The record's own observed site wins over the attributed run's site.
        self.assertEqual(resolve(coj_1m, 'W85'), frozenset({'Q63', 'Q64'}))

    def test_a_coj_one_metre_observation_claims_at_q63_and_q64_never_at_e10(self):
        night = date(2026, 8, 15)
        self._make_record('GAPCLASS-COJ-1M', night, {'observed_site': 'coj', 'observed_telescope': '1m0a'})
        for obscode in ('Q63', 'Q64'):
            with self.subTest(obscode=obscode):
                claimed, site_unknown = self._claimed_at(obscode)
                self.assertEqual(claimed, {night})
                self.assertEqual(site_unknown, 0)
        claimed_e10, site_unknown_e10 = self._claimed_at('E10')
        self.assertEqual(claimed_e10, set())
        self.assertEqual(site_unknown_e10, 0)

    def test_a_coj_point_four_metre_observation_claims_at_q58_and_q59_never_at_e10(self):
        """D-18: a 0.4-metre observation resolves through the 0m4 pairs the developer confirmed."""
        night = date(2026, 8, 16)
        self._make_record('GAPCLASS-COJ-04M', night, {'observed_site': 'coj', 'observed_telescope': '0m4a'})
        for obscode in ('Q58', 'Q59'):
            with self.subTest(obscode=obscode):
                claimed, site_unknown = self._claimed_at(obscode)
                self.assertEqual(claimed, {night})
                self.assertEqual(site_unknown, 0)
        for obscode in ('E10', 'Q63', 'Q64'):
            with self.subTest(obscode=obscode, expect='nothing'):
                claimed, site_unknown = self._claimed_at(obscode)
                self.assertEqual(claimed, set())
                self.assertEqual(site_unknown, 0)

    def test_a_coj_two_metre_observation_still_claims_at_e10_and_not_at_q63(self):
        """FIX-18 adjacency: telescopes of one site are kept apart by aperture class."""
        night = date(2026, 8, 17)
        self._make_record('GAPCLASS-COJ-2M', night, {'observed_site': 'coj', 'observed_telescope': '2m0a'})
        claimed_e10, _ = self._claimed_at('E10')
        self.assertEqual(claimed_e10, {night})
        for obscode in ('Q58', 'Q63', 'Q64'):
            with self.subTest(obscode=obscode):
                claimed, _ = self._claimed_at(obscode)
                self.assertEqual(claimed, set())

    def test_an_lsc_one_metre_observation_of_a_class_wide_run_claims_at_every_lsc_one_metre_telescope(self):
        night = date(2026, 8, 18)
        record = self._make_record('GAPCLASS-LSC-1M', night, {'observed_site': 'lsc', 'observed_telescope': '1m0a'})
        self._attribute(record, self.class_wide_run)
        for obscode in ('W85', 'W86', 'W87'):
            with self.subTest(obscode=obscode):
                claimed, site_unknown = self._claimed_at(obscode)
                self.assertEqual(claimed, {night})
                self.assertEqual(site_unknown, 0)
        claimed_q63, site_unknown_q63 = self._claimed_at('Q63')
        self.assertEqual(claimed_q63, set())
        self.assertEqual(site_unknown_q63, 0)

    def test_a_record_with_no_observed_site_falls_through_to_the_run_site_then_to_site_unknown(self):
        night = date(2026, 8, 19)
        at_run_site = self._make_record('GAPCLASS-NOSITE-RUN', night, {})
        self._attribute(at_run_site, self.w85_run)
        claimed_w85, site_unknown_w85 = self._claimed_at('W85')
        self.assertEqual(claimed_w85, {night})
        self.assertEqual(site_unknown_w85, 0)
        claimed_w86, site_unknown_w86 = self._claimed_at('W86')
        self.assertEqual(claimed_w86, set())
        self.assertEqual(site_unknown_w86, 0)
        # The same kind of record attributed to a class-wide run has no site to fall back on.
        class_wide = self._make_record('GAPCLASS-NOSITE-CLASSWIDE', date(2026, 8, 20), {})
        self._attribute(class_wide, self.class_wide_run)
        claimed_after, site_unknown_after = self._claimed_at('W86')
        self.assertEqual(claimed_after, set())
        self.assertEqual(site_unknown_after, 1)
        claimed_w85_after, site_unknown_w85_after = self._claimed_at('W85')
        self.assertEqual(claimed_w85_after, {night})
        self.assertEqual(site_unknown_w85_after, 1)

    def test_two_records_on_one_night_claim_it_once(self):
        night = date(2026, 8, 21)
        self._make_record('GAPCLASS-TWICE-A', night, {'observed_site': 'coj', 'observed_telescope': '1m0a'}, hour=12)
        self._make_record('GAPCLASS-TWICE-B', night, {'observed_site': 'coj', 'observed_telescope': '1m0b'}, hour=14)
        claimed, site_unknown = self._claimed_at('Q63')
        self.assertEqual(claimed, {night})
        self.assertEqual(len(claimed), 1)
        self.assertEqual(site_unknown, 0)

    def test_a_non_string_or_unknown_stored_site_falls_through_and_never_raises(self):
        """T-42.1-12: a bad stored value must not become a 500 on the public gap page."""
        bad_parameters = (
            {'observed_site': 5, 'observed_telescope': '1m0a'},
            {'observed_site': 'coj', 'observed_telescope': None},
            {'observed_site': ['coj'], 'observed_telescope': {'a': 1}},
            {'observed_site': 'xyz', 'observed_telescope': '1m0a'},
            {'observed_site': 'coj', 'observed_telescope': '9z9'},
            {'observed_site': '', 'observed_telescope': ''},
        )
        night = date(2026, 8, 22)
        for index, parameters in enumerate(bad_parameters):
            self._make_record(f'GAPCLASS-BAD-{index}', night, parameters)
        claimed, site_unknown = self._claimed_at('Q63')
        self.assertEqual(claimed, set())
        self.assertEqual(site_unknown, len(bad_parameters))
        # With a run site to fall back on, the same bad value resolves to that site instead.
        fallback = self._make_record('GAPCLASS-BAD-FALLBACK', date(2026, 8, 23), {'observed_site': 5})
        self._attribute(fallback, self.w85_run)
        claimed_w85, _ = self._claimed_at('W85')
        self.assertEqual(claimed_w85, {date(2026, 8, 23)})

    def test_every_listed_pair_resolves_to_its_whole_set(self):
        """Assumption-delta invariant: a later one-obscode-per-site shortcut fails here."""
        resolve = campaign_gap.observation_site_obscodes
        lco_pairs = set(SITE_TELESCOPE_MAP) - {('sor', '4m0')}
        self.assertEqual(set(LCO_SITE_CLASS_OBSCODES), lco_pairs)
        for site, aperture_class in sorted(lco_pairs):
            with self.subTest(pair=(site, aperture_class)):
                record = SimpleNamespace(parameters={'observed_site': site, 'observed_telescope': f'{aperture_class}a'})
                self.assertEqual(resolve(record, None), LCO_SITE_CLASS_OBSCODES[(site, aperture_class)])
                self.assertGreaterEqual(len(resolve(record, None)), 1)

    # WR-01 (42.1-REVIEW.md): the "claimed at another telescope" figure. The picker offers an
    # Observatory only when a run of the campaign sits at it, so here (a class-wide run and one run
    # at W85) it offers W85 alone. An observation that resolves only to telescopes the picker does
    # not offer used to vanish from every selectable page; it is now counted on its own line.

    def _elsewhere(self):
        return campaign_gap.observation_claimed_elsewhere_count(self.campaign, self.target)

    def test_the_selectable_obscodes_are_the_ones_the_gap_form_offers(self):
        """The count's idea of 'offered' must be the picker's: the form's own site queryset."""
        form = CampaignGapAnalysisForm(campaign=self.campaign)
        offered_by_form = set(form.fields['site'].queryset.values_list('obscode', flat=True))
        self.assertEqual(offered_by_form, {'W85'})
        self.assertEqual(set(campaign_gap.selectable_site_obscodes(self.campaign)), offered_by_form)
        # IN-06: they are one query, so the form's queryset holds the same rows in the same order.
        self.assertEqual(list(form.fields['site'].queryset), list(campaign_gap.selectable_sites(self.campaign)))

    def test_the_form_asks_the_shared_helper_for_its_site_queryset(self):
        """IN-06: a different answer from the helper changes the form, so the form holds no copy of the query."""
        with mock.patch('solsys_code.campaign_forms.selectable_sites', return_value=Observatory.objects.none()):
            form = CampaignGapAnalysisForm(campaign=self.campaign)
        self.assertEqual(list(form.fields['site'].queryset), [])

    def test_nothing_claimed_elsewhere_counts_zero(self):
        self.assertEqual(self._elsewhere(), 0)

    def test_an_observation_at_a_telescope_the_picker_does_not_offer_is_counted_elsewhere(self):
        record = self._make_record(
            'GAPELSE-COJ-1M', date(2026, 8, 24), {'observed_site': 'coj', 'observed_telescope': '1m0a'}
        )
        self._attribute(record, self.class_wide_run)
        self.assertEqual(self._elsewhere(), 1)
        # It is not site-unknown: its site is known, only the picker cannot show it.
        claimed, site_unknown = self._claimed_at('W85')
        self.assertEqual(claimed, set())
        self.assertEqual(site_unknown, 0)

    def test_an_observation_visible_at_an_offered_telescope_is_not_counted_elsewhere(self):
        """An LSC 1-metre record resolves to W85, W86 and W87; W85 is offered, so its page shows it."""
        night = date(2026, 8, 25)
        record = self._make_record('GAPELSE-LSC-1M', night, {'observed_site': 'lsc', 'observed_telescope': '1m0a'})
        self._attribute(record, self.class_wide_run)
        self.assertEqual(self._elsewhere(), 0)
        claimed_w85, _ = self._claimed_at('W85')
        self.assertEqual(claimed_w85, {night})

    def test_a_site_unknown_observation_stays_site_unknown_and_is_not_counted_elsewhere(self):
        record = self._make_record('GAPELSE-UNKNOWN', date(2026, 8, 26), {})
        self._attribute(record, self.class_wide_run)
        self.assertEqual(self._elsewhere(), 0)
        _claimed, site_unknown = self._claimed_at('W85')
        self.assertEqual(site_unknown, 1)

    def test_only_claiming_observations_are_counted_elsewhere(self):
        """A queued request window or a cancelled record claims no night, so it is claimed nowhere."""
        for observation_id, status in (('GAPELSE-QUEUED', 'PENDING'), ('GAPELSE-CANCELED', 'CANCELED')):
            _create_observation_record_without_projection(
                target=self.target,
                facility='LCO',
                status=status,
                observation_id=observation_id,
                parameters={
                    'observed_site': 'coj',
                    'observed_telescope': '1m0a',
                    'start': '2026-08-27T22:00:00',
                    'end': '2026-08-28T04:00:00',
                },
            )
        self.assertEqual(self._elsewhere(), 0)
        # Positive control: the same parameters on a COMPLETED record with a block are counted.
        self._make_record('GAPELSE-CONTROL', date(2026, 8, 27), {'observed_site': 'coj', 'observed_telescope': '1m0a'})
        self.assertEqual(self._elsewhere(), 1)

    def test_each_observation_is_counted_once_however_many_telescopes_it_resolves_to(self):
        for index, hour in enumerate((10, 12)):
            self._make_record(
                f'GAPELSE-TWICE-{index}',
                date(2026, 8, 28),
                {'observed_site': 'coj', 'observed_telescope': '1m0a'},
                hour=hour,
            )
        self.assertEqual(self._elsewhere(), 2)


@override_settings(CACHES=TEST_CACHES)
class TestGapAnalysisViewClassWideCampaign(TestCase):
    """WR-01 (42.1-REVIEW.md): the gap page of a campaign with a class-wide run and a sited run.

    A COMPLETED LSC 1-metre record attributed to the class-wide run resolves to W85, W86 and W87.
    The picker offers E10 only (the one place a run of the campaign sits), so the record cannot be
    seen on any selectable page. It used to be reported as site unknown; it must not vanish, and
    it must not be reported as site unknown either.
    """

    @classmethod
    def setUpTestData(cls):
        cls.e10 = Observatory.objects.create(
            obscode='E10', name='Siding Spring (FTS)', short_name='FTS', timezone='Australia/Sydney'
        )
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign = TargetList.objects.create(name='Class-wide And Sited Campaign')
        cls.campaign.targets.add(cls.target)
        cls.class_wide_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='LCO 1m0 network',
            site=None,
            telescope_class='1m0',
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS MuSCAT4',
            site=cls.e10,
            window_start=date(2026, 8, 1),
            window_end=date(2026, 8, 1),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )

    def setUp(self):
        cache.clear()

    def _record_at_lsc(self, observation_id='GAPVIEW-LSC-1M'):
        start = datetime(2026, 8, 17, 4, 0, tzinfo=dt_timezone.utc)
        record = _create_observation_record_without_projection(
            target=self.target,
            facility='LCO',
            status='COMPLETED',
            observation_id=observation_id,
            scheduled_start=start,
            scheduled_end=start + timedelta(hours=1),
            parameters={'observed_site': 'lsc', 'observed_telescope': '1m0a'},
        )
        event = CalendarEvent.objects.create(
            title=f'Attributed {observation_id}', start_time=record.scheduled_start, end_time=record.scheduled_end
        )
        CalendarEventMeta.objects.create(event=event, run=self.class_wide_run, observation_record=record)
        return record

    def _get_e10_page(self):
        url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        params = {'site': self.e10.pk, 'start_date': '2026-08-10', 'end_date': '2026-08-20'}
        with mock.patch('solsys_code.campaign_gap.sun_event', return_value=None):
            return self.client.get(url, params)

    def test_the_picker_offers_the_sited_run_telescope_only(self):
        response = self.client.get(reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(list(response.context['form'].fields['site'].queryset), [self.e10])

    def test_a_class_wide_observation_at_an_unselectable_telescope_is_claimed_elsewhere_not_site_unknown(self):
        self._record_at_lsc()
        response = self._get_e10_page()
        self.assertEqual(response.status_code, 200)
        result = response.context['result']
        self.assertEqual(result['claimed_elsewhere_count'], 1)
        self.assertEqual(result['claimed_site_unknown_count'], 0)
        self.assertContains(response, 'claimed at another telescope')
        self.assertNotContains(response, 'could not\n    be assigned to a site')

    def test_a_page_with_nothing_claimed_elsewhere_does_not_show_the_line(self):
        response = self._get_e10_page()
        self.assertEqual(response.context['result']['claimed_elsewhere_count'], 0)
        self.assertNotContains(response, 'claimed at another telescope')

    # IN-06 (42.1-REVIEW.md): the view's allowed set is the helper's set, covered from the view's side.

    def _site_status(self, site_pk):
        url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        params = {'site': site_pk, 'start_date': '2026-08-10', 'end_date': '2026-08-20'}
        with mock.patch('solsys_code.campaign_gap.sun_event', return_value=None):
            return self.client.get(url, params).status_code

    def test_the_view_accepts_every_site_the_helper_offers_and_no_other(self):
        outside = Observatory.objects.create(
            obscode='W85', name='LCO LSC 1m', short_name='LSC1', timezone='America/Santiago'
        )
        offered = campaign_gap.selectable_sites(self.campaign)
        self.assertEqual(list(offered), [self.e10])
        for site in offered:
            with self.subTest(obscode=site.obscode):
                self.assertEqual(self._site_status(site.pk), 200)
        self.assertEqual(self._site_status(outside.pk), 400)

    def test_the_view_asks_the_shared_helper_for_its_allowed_sites(self):
        """A different answer from the helper changes what the view accepts, so the view holds no copy."""
        with mock.patch('solsys_code.campaign_views.selectable_sites', return_value=Observatory.objects.none()):
            self.assertEqual(self._site_status(self.e10.pk), 400)


@override_settings(CACHES=TEST_CACHES)
class TestGapAnalysisView(TestCase):
    """Integration tests for CampaignGapAnalysisView (GAP-02): the fast table view never
    triggers computation (D-09), a cache hit skips recomputation (D-10), out-of-scope
    target/site pks are rejected server-side (T-17-01/Pitfall 3), and a single-target
    campaign auto-selects its sole target (D-12).
    """

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='097',
            name='Wise Observatory',
            short_name='Wise',
            lon=34.7631,
            lat=30.5958,
            altitude=875.0,
            timezone='Asia/Jerusalem',
        )
        cls.other_site = Observatory.objects.create(
            obscode='I33',
            name='SOAR Cerro Pachon',
            short_name='SOAR',
            lon=-70.7342,
            lat=-30.2379,
            altitude=2738.0,
            timezone='America/Santiago',
        )

        # Single-target campaign: gap_analysis_available is True (has a target + an approved
        # run with a resolved site) -- used for the cache-hit and auto-select tests.
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign = TargetList.objects.create(name='Single-target Campaign')
        cls.campaign.targets.add(cls.target)
        CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='Wise/LAST',
            site=cls.site,
            window_start=date(2026, 6, 1),
            window_end=date(2026, 6, 1),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )

        # Multi-target campaign, with its own used site -- used for the IDOR tests.
        cls.target_a = NonSiderealTargetFactory.create()
        cls.target_b = NonSiderealTargetFactory.create()
        cls.multi_campaign = TargetList.objects.create(name='Multi-target Campaign')
        cls.multi_campaign.targets.add(cls.target_a, cls.target_b)
        CampaignRun.objects.create(
            campaign=cls.multi_campaign,
            telescope_instrument='Wise/LAST-2',
            site=cls.site,
            window_start=date(2026, 6, 2),
            window_end=date(2026, 6, 2),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )

        # A wholly separate campaign -- its target and site are never used by either
        # campaign above (T-17-01/Pitfall 3 fixtures for the IDOR tests).
        cls.foreign_target = NonSiderealTargetFactory.create()
        cls.foreign_campaign = TargetList.objects.create(name='Foreign Campaign')
        cls.foreign_campaign.targets.add(cls.foreign_target)
        CampaignRun.objects.create(
            campaign=cls.foreign_campaign,
            telescope_instrument='SOAR/GHTS',
            site=cls.other_site,
            window_start=date(2026, 6, 3),
            window_end=date(2026, 6, 3),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )

    def setUp(self):
        cache.clear()

    def test_table_view_does_not_trigger_computation(self):
        table_url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        with mock.patch('solsys_code.campaign_views.get_or_compute_gap') as mocked_gap:
            response = self.client.get(table_url)
        self.assertEqual(response.status_code, 200)
        mocked_gap.assert_not_called()

    def test_cache_hit_skips_recomputation(self):
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        end_date = date.today() + timedelta(days=1)
        params = {'site': self.site.pk, 'end_date': end_date.isoformat()}

        # Mock sun_event (rather than the whole computation) so get_or_compute_gap's real
        # cache-or-compute logic is genuinely exercised -- a fixed 2-day window (today,
        # today+1) means exactly 2 sun_event calls total across both requests if (and only
        # if) the second request is served entirely from cache.
        with mock.patch('solsys_code.campaign_gap.sun_event', return_value=None) as mocked_sun_event:
            response1 = self.client.get(gap_url, params)
            response2 = self.client.get(gap_url, params)

        self.assertEqual(response1.status_code, 200)
        self.assertEqual(response2.status_code, 200)
        self.assertEqual(mocked_sun_event.call_count, 2)
        self.assertEqual(response1.context['result']['computed_at'], response2.context['result']['computed_at'])

    def test_rejects_out_of_scope_target_and_site(self):
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.multi_campaign.pk})

        with mock.patch('solsys_code.campaign_views.get_or_compute_gap') as mocked_gap:
            response_bad_target = self.client.get(gap_url, {'target': self.foreign_target.pk, 'site': self.site.pk})
            response_bad_site = self.client.get(gap_url, {'target': self.target_a.pk, 'site': self.other_site.pk})

        self.assertEqual(response_bad_target.status_code, 400)
        self.assertEqual(response_bad_site.status_code, 400)
        mocked_gap.assert_not_called()

    def test_single_target_autoselects(self):
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        fixed_result = {'gap_dates': [], 'computed_at': 'sentinel'}
        with mock.patch('solsys_code.campaign_views.get_or_compute_gap', return_value=fixed_result) as mocked_gap:
            # No target_pk submitted -- the sole campaign target must still be used (D-12).
            response = self.client.get(gap_url, {'site': self.site.pk})

        self.assertEqual(response.status_code, 200)
        mocked_gap.assert_called_once()
        called_target = mocked_gap.call_args[0][1]
        self.assertEqual(called_target, self.target)

    def test_past_window_is_analysed_and_named(self):
        """FIX-09 (D-09): a past start date anchors the window, and the page names the window analysed."""
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        fixed_result = {'gap_dates': [], 'claimed_dates': [], 'computed_at': 'sentinel'}
        params = {'site': self.site.pk, 'start_date': '2026-07-01', 'end_date': '2026-07-31'}
        with mock.patch('solsys_code.campaign_views.get_or_compute_gap', return_value=fixed_result) as mocked_gap:
            response = self.client.get(gap_url, params)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['start'], date(2026, 7, 1))
        self.assertEqual(response.context['end'], date(2026, 7, 31))
        called_args = mocked_gap.call_args[0]
        self.assertEqual((called_args[3], called_args[4]), (date(2026, 7, 1), date(2026, 7, 31)))
        self.assertContains(response, 'Window analysed: 2026-07-01 to 2026-07-31')
        self.assertContains(response, 'Last computed: sentinel UTC')

    def _get_with_fixed_result(self, params, result=None):
        """GET the single-target campaign's gap page with the computation mocked out."""
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        fixed_result = result or {'gap_dates': [], 'claimed_dates': [], 'computed_at': 'sentinel'}
        with mock.patch('solsys_code.campaign_views.get_or_compute_gap', return_value=fixed_result) as mocked_gap:
            response = self.client.get(gap_url, params)
        return response, mocked_gap

    def test_bound_get_without_start_date_starts_today(self):
        """FIX-09 (UI E3 empty, IN-01): an old bookmark with no start_date is analysed from today.

        "Today" is read through the form module's `_today` seam, so the test freezes it there and never
        compares against a second read of the real clock.
        """
        with mock.patch('solsys_code.campaign_forms._today', return_value=date(2026, 3, 1)):
            response, mocked_gap = self._get_with_fixed_result({'site': self.site.pk})

        self.assertEqual(response.status_code, 200)
        expected_end = date(2026, 3, 1) + timedelta(days=DEFAULT_WINDOW_DAYS)
        self.assertEqual(response.context['start'], date(2026, 3, 1))
        self.assertEqual(response.context['end'], expected_end)
        mocked_gap.assert_called_once()
        called_args = mocked_gap.call_args[0]
        self.assertEqual((called_args[-2], called_args[-1]), (date(2026, 3, 1), expected_end))

    def test_invalid_start_date_is_a_400_with_the_field_error_and_kept_values(self):
        """FIX-09 (UI E3 error): bad date text gives the standard field error, HTTP 400, other values kept."""
        response, mocked_gap = self._get_with_fixed_result(
            {'site': self.site.pk, 'start_date': 'not-a-date', 'end_date': '2026-07-31'}
        )

        self.assertEqual(response.status_code, 400)
        mocked_gap.assert_not_called()
        self.assertEqual(response.context['form'].errors['start_date'], ['Enter a valid date.'])
        self.assertContains(response, 'Enter a valid date.', status_code=400)
        self.assertContains(response, 'value="2026-07-31"', status_code=400)
        self.assertContains(response, 'value="not-a-date"', status_code=400)

    def test_far_future_start_is_a_400_with_the_bound_message_not_a_500(self):
        """GC-01 (CR-01, UI E3 error): a start in year 9999 is a field error, never an OverflowError."""
        response, mocked_gap = self._get_with_fixed_result({'site': self.site.pk, 'start_date': '9999-12-01'})

        self.assertEqual(response.status_code, 400)
        mocked_gap.assert_not_called()
        self.assertEqual(len(response.context['form'].errors['start_date']), 1)
        self.assertIn('(within 5 years of today).', response.context['form'].errors['start_date'][0])
        self.assertContains(response, 'Choose a start date between', status_code=400)

    def test_far_future_start_with_a_short_end_is_a_400_too(self):
        """GC-01 (CR-01): the second reproducer from the review, an explicit end near date.max."""
        response, mocked_gap = self._get_with_fixed_result(
            {'site': self.site.pk, 'start_date': '9999-08-01', 'end_date': '9999-08-03'}
        )

        self.assertEqual(response.status_code, 400)
        mocked_gap.assert_not_called()
        self.assertIn('start_date', response.context['form'].errors)

    def test_far_past_start_is_a_400(self):
        """GC-01: the bound is two-sided."""
        response, mocked_gap = self._get_with_fixed_result({'site': self.site.pk, 'start_date': '1900-01-01'})

        self.assertEqual(response.status_code, 400)
        mocked_gap.assert_not_called()

    def test_unbound_gap_page_prefills_the_start_with_today(self):
        """IN-07 (FIX-09): an unbound GET opens on today's date, read through the form's `_today` seam."""
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        with mock.patch('solsys_code.campaign_forms._today', return_value=date(2026, 10, 14)):
            response = self.client.get(gap_url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'value="2026-10-14"')

    def test_gap_view_answers_past_the_site_search_throttle_limit(self):
        """GC-01: no throttle on the public gap page (developer decision 2026-10-14), shown by requests.

        With the shared site-search limit patched to 2, three anonymous gap-page GETs all answer 200.
        The three site-search GETs are the positive control: the third is a 429, which proves the
        patched limit and the test cache are live in this test, so the gap page's three 200s mean the
        shared throttle did not fire for it, wherever a throttle might have been attached.
        """
        search_url = reverse('campaigns:site_search')
        with (
            mock.patch.object(campaign_utils, 'SITE_SEARCH_THROTTLE_LIMIT', 2),
            mock.patch('solsys_code.campaign_views.build_site_candidates', return_value={}),
        ):
            for _ in range(3):
                response, _mocked_gap = self._get_with_fixed_result({'site': self.site.pk})
                self.assertEqual(response.status_code, 200)
            statuses = [self.client.get(search_url, {'q': 'faulkes'}).status_code for _ in range(3)]
        self.assertEqual(statuses, [200, 200, 429])

    def test_end_before_start_is_floored_and_named(self):
        """FIX-09 (UI E3 error): an end before the start is floored at the start, and the page says so."""
        response, _ = self._get_with_fixed_result(
            {'site': self.site.pk, 'start_date': '2026-07-10', 'end_date': '2026-07-01'}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual((response.context['start'], response.context['end']), (date(2026, 7, 10), date(2026, 7, 10)))
        self.assertContains(response, 'Window analysed: 2026-07-10 to 2026-07-10')

    def test_end_beyond_180_days_is_capped_and_named(self):
        """FIX-09 (UI E3 partial): an end beyond start + 180 days is capped there."""
        response, _ = self._get_with_fixed_result(
            {'site': self.site.pk, 'start_date': '2026-07-01', 'end_date': '2027-07-01'}
        )

        self.assertEqual(response.context['end'], date(2026, 7, 1) + timedelta(days=MAX_WINDOW_DAYS))
        self.assertContains(response, 'Window analysed: 2026-07-01 to 2026-12-28')

    def test_omitted_end_defaults_to_90_days_after_a_past_start(self):
        """FIX-09 (UI E3 partial): an omitted end defaults to start + 90 days."""
        response, _ = self._get_with_fixed_result({'site': self.site.pk, 'start_date': '2026-07-01'})

        self.assertEqual(response.context['end'], date(2026, 9, 29))

    def test_window_with_no_gaps_keeps_the_no_gaps_panel(self):
        """FIX-09 (UI E3 zero-one-many): the existing No gaps found panel is unchanged."""
        response, _ = self._get_with_fixed_result({'site': self.site.pk, 'start_date': '2026-07-01'})

        self.assertContains(response, 'No gaps found')
        self.assertContains(response, 'Try widening the date range (up to 180 days)')

    def test_loading_footnote_is_unchanged(self):
        """FIX-09 (UI E3 loading): the existing footnote stays; no new loading indicator."""
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})
        response = self.client.get(gap_url)

        self.assertContains(response, 'Computing observable nights can take up to a minute for a full 180-day window.')

    def test_pending_narrowing_alert_shown_for_unnarrowed_space_run(self):
        """D-09: an un-narrowed space-mission run's page shows the distinct
        pending-narrowing alert with its count. The space site has no timezone set, so
        every date in the observable-dates loop raises ValueError and is skipped as
        unknown (D-03) -- that's fine, the pending_narrowing_runs alert is driven purely
        by claimed_dates() bucketing, independent of observable_dates()."""
        space_site = Observatory.objects.create(
            obscode='274',
            name='Test Space Telescope 2',
            short_name='TST2',
            observations_type=Observatory.SATELLITE_OBSTYPE,
        )
        target = NonSiderealTargetFactory.create()
        campaign = TargetList.objects.create(name='Space Pending Campaign')
        campaign.targets.add(target)
        CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='HST/WFC3',
            site=space_site,
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 10),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': campaign.pk})

        response = self.client.get(gap_url, {'site': space_site.pk})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Pending narrowing: space-mission runs')
        self.assertContains(response, '1 space-mission run(s)')
        self.assertContains(response, "haven't narrowed to a")


@override_settings(CACHES=TEST_CACHES)
class TestGapAnalysisButton(TestCase):
    """Integration tests for the 'Show Coverage Gaps' button's D-14 gating on the per-campaign
    table page (GAP-02): enabled + linked when gap_analysis_available(), disabled with the
    explanatory helper text otherwise -- proven at the rendered-template level, not just view
    context (17-03-PLAN.md Task 2).
    """

    @classmethod
    def setUpTestData(cls):
        cls.site = Observatory.objects.create(
            obscode='268',
            name='Las Campanas (Magellan-Clay)',
            short_name='Magellan-Clay',
            lon=-70.6926,
            lat=-29.0146,
            altitude=2402.0,
            timezone='America/Santiago',
        )

    def setUp(self):
        cache.clear()

    def test_button_enabled_with_target_and_resolved_site(self):
        target = NonSiderealTargetFactory.create()
        campaign = TargetList.objects.create(name='Enabled Campaign')
        campaign.targets.add(target)
        CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='Magellan-Clay/IMACS',
            site=self.site,
            window_start=date(2026, 7, 1),
            window_end=date(2026, 7, 1),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        table_url = reverse('campaigns:table', kwargs={'pk': campaign.pk})
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': campaign.pk})

        response = self.client.get(table_url)

        self.assertContains(response, 'Show Coverage Gaps')
        self.assertContains(response, f'href="{gap_url}"')
        self.assertNotContains(
            response,
            'Coverage-gap analysis needs at least one campaign target and at least one run with a resolved site.',
        )

    def test_button_disabled_with_no_targets(self):
        campaign = TargetList.objects.create(name='No-target Campaign')
        # No .targets.add() -- zero targets, even though a resolved-site run exists, proving
        # the gate is the target count, not merely "no runs at all" (D-14).
        CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='Magellan-Clay/IMACS',
            site=self.site,
            window_start=date(2026, 7, 2),
            window_end=date(2026, 7, 2),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        table_url = reverse('campaigns:table', kwargs={'pk': campaign.pk})
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': campaign.pk})

        response = self.client.get(table_url)

        self.assertContains(
            response,
            'Coverage-gap analysis needs at least one campaign target and at least one run with a resolved site.',
        )
        self.assertNotContains(response, f'href="{gap_url}"')

    def test_button_disabled_with_no_resolved_site(self):
        target = NonSiderealTargetFactory.create()
        campaign = TargetList.objects.create(name='No-site Campaign')
        campaign.targets.add(target)
        CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='Unresolved/Site',
            site=None,
            site_raw='Some Unresolved Site',
            window_start=date(2026, 7, 3),
            window_end=date(2026, 7, 3),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )
        table_url = reverse('campaigns:table', kwargs={'pk': campaign.pk})
        gap_url = reverse('campaigns:gap_analysis', kwargs={'pk': campaign.pk})

        response = self.client.get(table_url)

        self.assertContains(
            response,
            'Coverage-gap analysis needs at least one campaign target and at least one run with a resolved site.',
        )
        self.assertNotContains(response, f'href="{gap_url}"')


class TestNoHeavyEphemerisImport(TestCase):
    """GAP-01 (transitively): no phase module imports the heavy SPICE-loading ephemeris
    module or `solsys_code.views` at module scope -- mirrors the plan's own verify grep."""

    def test_campaign_gap_source_has_no_forbidden_imports(self):
        source = inspect.getsource(campaign_gap)
        for line in source.splitlines():
            stripped = line.strip()
            self.assertFalse(
                stripped.startswith(('from ', 'import ')) and 'ephem_utils' in stripped,
                f'Forbidden ephem_utils import found: {line!r}',
            )
            self.assertNotIn('from solsys_code.views import', stripped)
