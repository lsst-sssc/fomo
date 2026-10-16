"""Phase 28's staff attribution write path -- POST action, race, tampering and staff-gating
tests (28-VALIDATION.md Wave 0), plus Plan 28-04's page-rendering tests (``TestEvidenceColumns``,
``TestBandFilterAndBanner``, ``TestQueueDrainsToEmpty``), which reuse the same shared fixture and
helper conventions below.

28-03's classes predate the template (``attribution_queue.html``, added by Plan 28-04) and so
never GET-render the attribution page expecting a 200 -- see their own class docstrings for the
reasoning that shaped their assertions (un-followed POST responses, ``RequestFactory``-only GET
context assembly). Plan 28-04's classes below are written against the real template and DO
GET-render the page directly through ``self.client.get()``, now that it exists.
"""

import html.parser
import re
import urllib.parse
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from zoneinfo import ZoneInfo

from django.contrib.auth.models import User
from django.contrib.messages import get_messages
from django.db.models.signals import post_save
from django.http import QueryDict
from django.test import RequestFactory, SimpleTestCase, TestCase
from django.urls import reverse
from django.utils import timezone
from django.utils.html import escape
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import campaign_attribution
from solsys_code.allocation_projector import allocation_events
from solsys_code.campaign_attribution import (
    LCO_SITE_CLASS_OBSCODES,
    candidates_for_event,
    candidates_for_record,
    event_attribution_backlog,
)
from solsys_code.campaign_reconciler import reconcile_run
from solsys_code.campaign_tables import AttributionConfirmedTable, AttributionDismissedTable
from solsys_code.campaign_utils import unlink_event_from_run
from solsys_code.campaign_views import (
    _RETURN_STATE_PAGE_KEYS,
    _RETURN_STATE_PER_PAGE_KEYS,
    _RETURN_STATE_SORT_KEYS,
    DEFAULT_TABLE_PER_PAGE,
    MAX_TABLE_PER_PAGE,
    AttributionQueueView,
    _confirmed_attribution_rows,
    _is_sole_high_candidate,
    attribution_return_state,
    sanitised_table_query,
)
from solsys_code.models import (
    CalendarEventDismissal,
    CalendarEventMeta,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
)
from solsys_code.observation_projector import receiver_on_record_save
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.telescope_runs import observing_night


class AttributionViewTestBase(TestCase):
    """Shared fixture (both this plan's and Plan 28-04's test classes use it): a campaign
    ``TargetList``, a ``NonSiderealTargetFactory`` target, an ``Observatory`` with
    ``obscode='E10'``, one ``CampaignRun`` shaped like the real pk=1 row (criterion 5's
    reference case -- FTS/MuSCAT4, 7-21 July, Siding Spring E10), a staff user, a non-staff
    user, and a ``record_owner`` user distinct from both. ``_make_event()``/``_make_record()``
    build High-band orphans against ``cls.campaign_run`` by default, matching
    ``test_campaign_attribution.py``'s own ``TestCriterion5RealCase`` fixture shape. Named
    ``campaign_run``, never ``run`` -- 28-02-SUMMARY.md's documented pitfall: a bare ``cls.run``
    attribute overwrites ``unittest.TestCase.run()`` and crashes the test runner with no
    per-test traceback.
    """

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='Didymos 2026')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.observatory = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')

        cls.staff_user = User.objects.create_user(username='staffcoordinator', password='pw', is_staff=True)
        cls.non_staff_user = User.objects.create_user(username='regularobserver', password='pw', is_staff=False)
        cls.record_owner = User.objects.create(username='record-owner')

        cls.campaign_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=cls.observatory,
            telescope_class='',  # D-06: a site-resolved run carries no class.
        )

        # A CampaignRun in a DIFFERENT campaign -- never eligible for anything fixtured
        # against cls.campaign/cls.target. Used by TestConcurrencyAndTampering to prove a
        # tampered POST naming a cross-boundary run writes nothing.
        cls.other_campaign = TargetList.objects.create(name='3I/ATLAS (other campaign)')
        cls.other_run = CampaignRun.objects.create(
            campaign=cls.other_campaign,
            telescope_instrument='JWST',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
        )

    def _make_event(self, night_offset: int = 0, **overrides) -> CalendarEvent:
        """One orphan CalendarEvent, High-band against cls.campaign_run by default, plus its
        unowned CalendarEventMeta companion (RESEARCH.md Pitfall 2 shape: the companion row
        exists, run is unset)."""
        start = datetime(2026, 7, 7 + night_offset, 22, 0, tzinfo=dt_timezone.utc)
        end = datetime(2026, 7, 8 + night_offset, 6, 0, tzinfo=dt_timezone.utc)
        fields = {
            'title': f'[QUEUED] 2m0 2M0-SCICAM-MUSCAT (night {night_offset})',
            'start_time': start,
            'end_time': end,
            'telescope': 'COJ-2m0',
            'instrument': '2M0-SCICAM-MUSCAT',
            'target_list': self.campaign,
        }
        fields.update(overrides)
        event = CalendarEvent.objects.create(**fields)
        CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)
        return event

    def _make_record(self, night_offset: int = 0, observation_id: str | None = None, **overrides) -> ObservationRecord:
        """One orphan ObservationRecord, High-band against cls.campaign_run by default (no
        CampaignRunObservation row yet)."""
        start = datetime(2026, 7, 7 + night_offset, 22, 0)
        end = datetime(2026, 7, 8 + night_offset, 6, 0)
        fields = {
            'target': self.target,
            'user': self.record_owner,
            'facility': 'LCO',
            'observation_id': observation_id or f'ATTR-{night_offset}',
            'status': 'PENDING',
            'parameters': {
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': start.isoformat(),
                'end': end.isoformat(),
            },
        }
        fields.update(overrides)
        return ObservationRecord.objects.create(**fields)

    @staticmethod
    def _message_strings(response) -> list[str]:
        """Read django.contrib.messages off a POST response WITHOUT following its redirect --
        the redirect target (campaigns:attribution) has no template until Plan 28-04, so
        following it would raise TemplateDoesNotExist."""
        return [str(m) for m in get_messages(response.wsgi_request)]


class TestAttributionStaffGating(AttributionViewTestBase):
    """T-28-10: anonymous/non-staff access must redirect, never write, and a GET to the
    decide endpoint (POST-only) returns 405."""

    def test_anonymous_get_attribution_redirects(self):
        url = reverse('campaigns:attribution')
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)

    def test_non_staff_get_attribution_redirects(self):
        url = reverse('campaigns:attribution')
        self.client.login(username='regularobserver', password='pw')
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)

    def test_anonymous_post_decide_redirects_and_writes_nothing(self):
        event = self._make_event()
        before_meta = CalendarEventMeta.objects.filter(run__isnull=False).count()
        before_obs = CampaignRunObservation.objects.count()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(CalendarEventMeta.objects.filter(run__isnull=False).count(), before_meta)
        self.assertEqual(CampaignRunObservation.objects.count(), before_obs)

    def test_non_staff_post_decide_redirects_and_writes_nothing(self):
        event = self._make_event()
        self.client.login(username='regularobserver', password='pw')
        before_meta = CalendarEventMeta.objects.filter(run__isnull=False).count()
        before_obs = CampaignRunObservation.objects.count()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(CalendarEventMeta.objects.filter(run__isnull=False).count(), before_meta)
        self.assertEqual(CampaignRunObservation.objects.count(), before_obs)

    def test_staff_get_decide_returns_405(self):
        self.client.login(username='staffcoordinator', password='pw')
        response = self.client.get(reverse('campaigns:attribution_decide'))
        self.assertEqual(response.status_code, 405)


class TestConfirmUndo(AttributionViewTestBase):
    """ATTRIB-04: for BOTH orphan kinds, confirm stamps who/when and creates the association;
    undo_confirmation clears/deletes the link and writes a dismissal row naming the same
    user with a timestamp; the orphan returns to the backlog only once that dismissal is
    itself undone."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_confirm_event_creates_link_and_stamps_audit_fields(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.run_id, self.campaign_run.pk)
        self.assertEqual(meta.confirmed_by, self.staff_user)
        self.assertIsNotNone(meta.confirmed_at)
        self.assertIn('Attribution confirmed.', self._message_strings(response))

    def test_confirm_event_for_a_records_own_event_is_refused(self):
        """37.1 WR-05 (D-09): a record-backed event is attributed only through its record, so
        a stale page or hand-crafted POST confirming the event directly writes nothing."""
        record = self._make_record()
        meta = CalendarEventMeta.objects.get(observation_record=record)
        self.assertIsNone(meta.run_id)

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': meta.event_id, 'run_pk': self.campaign_run.pk},
        )

        self.assertEqual(response.status_code, 302)
        meta.refresh_from_db()
        self.assertIsNone(meta.run_id)
        self.assertIsNone(meta.confirmed_by)
        self.assertIn(
            'This candidate was already confirmed or dismissed by someone else.', self._message_strings(response)
        )

    def test_confirm_record_creates_link_and_stamps_audit_fields(self):
        record = self._make_record()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        link = CampaignRunObservation.objects.get(observation_record=record)
        self.assertEqual(link.run_id, self.campaign_run.pk)
        self.assertEqual(link.confirmed_by, self.staff_user)
        self.assertIsNotNone(link.confirmed_at)
        self.assertIn('Attribution confirmed.', self._message_strings(response))

    def test_undo_confirmation_event_clears_link_and_writes_dismissal(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertIsNone(meta.run_id)
        self.assertIsNone(meta.confirmed_by)
        self.assertIsNone(meta.confirmed_at)
        dismissal = CalendarEventDismissal.objects.get(event=event, run=self.campaign_run)
        self.assertEqual(dismissal.dismissed_by, self.staff_user)
        self.assertIsNotNone(dismissal.dismissed_at)
        self.assertIn('Confirmation undone — the pair is now in Dismissed.', self._message_strings(response))
        # The orphan does NOT return to the backlog while the undo's dismissal stands.
        backlog_pks = {g.orphan.pk for g in event_attribution_backlog()}
        self.assertNotIn(event.pk, backlog_pks)

    def test_undo_confirmation_record_deletes_link_and_writes_dismissal(self):
        record = self._make_record()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CampaignRunObservation.objects.filter(observation_record=record).exists())
        dismissal = ObservationRecordDismissal.objects.get(observation_record=record, run=self.campaign_run)
        self.assertEqual(dismissal.dismissed_by, self.staff_user)
        self.assertIsNotNone(dismissal.dismissed_at)
        self.assertIn('Confirmation undone — the pair is now in Dismissed.', self._message_strings(response))

    def test_orphan_returns_to_backlog_only_after_dismissal_is_itself_undone(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        backlog_pks = {g.orphan.pk for g in event_attribution_backlog()}
        self.assertNotIn(event.pk, backlog_pks)

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_dismissal', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventDismissal.objects.filter(event=event, run=self.campaign_run).exists())
        backlog_pks = {g.orphan.pk for g in event_attribution_backlog()}
        self.assertIn(event.pk, backlog_pks)
        self.assertIn('Dismissal undone — back in the queue.', self._message_strings(response))


class TestUndoConfirmationOrdering(AttributionViewTestBase):
    """28-REVIEW.md WR-01 regression: ``_undo_confirmation()`` must write its D-13 dismissal
    row only after the link-clearing write actually matched a row, never unconditionally. A
    stale resubmit after a re-point, or a tampered POST -- ``post()`` validates ``orphan_pk``/
    ``run_pk`` only as integers -- must write nothing at all when it names a pair that is not
    the orphan's currently-confirmed run, so it can never permanently remove a pair from the
    queue that was never actually associated. A genuine undo must still clear the link and
    write its dismissal in the same transaction, exactly as D-13 requires -- the ordering fix
    must not weaken the undo's attributability.

    Does not modify ``AttributionViewTestBase`` (28-06-PLAN.md's parallel-execution
    constraint with 28-05); builds its own ``stale_run`` fixture here.
    """

    @classmethod
    def setUpTestData(cls) -> None:
        super().setUpTestData()
        # A second CampaignRun in the SAME campaign as cls.campaign_run -- isolates "this is
        # not the pair's currently-confirmed run" from the cross-campaign boundary gate
        # (a different mechanism, tested in TestConcurrencyAndTampering).
        cls.stale_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS/MuSCAT4',
            # Distinct window from cls.campaign_run so the named per-campaign UniqueConstraint
            # on (campaign, telescope_instrument, window_start, window_end) isn't tripped --
            # this fixture only needs "a second real CampaignRun in the same campaign", not a
            # candidate with any particular score.
            window_start=date(2026, 8, 7),
            window_end=date(2026, 8, 21),
            site=cls.observatory,
            telescope_class='',
        )

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_undo_naming_a_run_that_never_confirmed_this_event_writes_no_dismissal(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.stale_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventDismissal.objects.filter(event=event, run=self.stale_run).exists())
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.run_id, self.campaign_run.pk)
        self.assertEqual(meta.confirmed_by, self.staff_user)
        self.assertIsNotNone(meta.confirmed_at)
        self.assertIn('This candidate no longer exists.', self._message_strings(response))

    def test_undo_naming_a_wrong_run_leaves_that_pair_still_offerable(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.stale_run.pk},
        )
        # This assertion fails on the pre-fix code: the bogus dismissal row would have
        # excluded stale_run from candidates_for_event() permanently.
        self.assertIn(self.stale_run.pk, {c.run.pk for c in candidates_for_event(event)})

    def test_undo_naming_a_run_that_never_confirmed_this_record_writes_no_dismissal(self):
        record = self._make_record()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.stale_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(
            ObservationRecordDismissal.objects.filter(observation_record=record, run=self.stale_run).exists()
        )
        self.assertTrue(
            CampaignRunObservation.objects.filter(observation_record=record, run=self.campaign_run).exists()
        )

    def test_undo_of_a_never_confirmed_pair_writes_nothing_at_all(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(CalendarEventDismissal.objects.count(), 0)
        self.assertIn('This candidate no longer exists.', self._message_strings(response))

    def test_a_genuine_undo_still_clears_the_link_and_writes_its_dismissal(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertIsNone(meta.run_id)
        self.assertIsNone(meta.confirmed_by)
        self.assertIsNone(meta.confirmed_at)
        dismissal = CalendarEventDismissal.objects.get(event=event, run=self.campaign_run)
        self.assertEqual(dismissal.dismissed_by, self.staff_user)
        self.assertIsNotNone(dismissal.dismissed_at)
        self.assertIn('Confirmation undone — the pair is now in Dismissed.', self._message_strings(response))


class TestDismissAndUndoDismissal(AttributionViewTestBase):
    """ATTRIB-03: a blank reason writes nothing (server enforces D-06, not just the browser's
    ``required`` attribute); a real reason records who/when/why; a dismissed pair disappears
    while the orphan's other candidates survive; undo_dismissal offers the pair again."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_dismiss_blank_reason_writes_nothing_and_errors(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'dismiss',
                'kind': 'event',
                'orphan_pk': event.pk,
                'run_pk': self.campaign_run.pk,
                'reason': '   ',
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventDismissal.objects.filter(event=event, run=self.campaign_run).exists())
        messages_list = self._message_strings(response)
        self.assertTrue(any('reason' in m.lower() for m in messages_list))

    def test_dismiss_with_reason_creates_row_with_who_when_reason(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'dismiss',
                'kind': 'event',
                'orphan_pk': event.pk,
                'run_pk': self.campaign_run.pk,
                'reason': 'Different campaign entirely.',
            },
        )
        self.assertEqual(response.status_code, 302)
        dismissal = CalendarEventDismissal.objects.get(event=event, run=self.campaign_run)
        self.assertEqual(dismissal.dismissed_by, self.staff_user)
        self.assertIsNotNone(dismissal.dismissed_at)
        self.assertEqual(dismissal.reason, 'Different campaign entirely.')
        self.assertIn('Candidate dismissed.', self._message_strings(response))

    def test_dismissed_pair_disappears_but_other_candidates_survive(self):
        event = self._make_event()
        other_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
        )
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'dismiss',
                'kind': 'event',
                'orphan_pk': event.pk,
                'run_pk': self.campaign_run.pk,
                'reason': 'Wrong.',
            },
        )
        run_pks = {c.run.pk for c in candidates_for_event(event)}
        self.assertNotIn(self.campaign_run.pk, run_pks)
        self.assertIn(other_run.pk, run_pks)

    def test_undo_dismissal_deletes_row_and_pair_is_offered_again(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'dismiss',
                'kind': 'event',
                'orphan_pk': event.pk,
                'run_pk': self.campaign_run.pk,
                'reason': 'Test dismiss.',
            },
        )
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_dismissal', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventDismissal.objects.filter(event=event, run=self.campaign_run).exists())
        run_pks = {c.run.pk for c in candidates_for_event(event)}
        self.assertIn(self.campaign_run.pk, run_pks)
        self.assertIn('Dismissal undone — back in the queue.', self._message_strings(response))

    def test_undo_dismissal_missing_row_errors(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_dismissal', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn('This candidate no longer exists.', self._message_strings(response))

    # FIX-01 (Phase 41.1): Dismiss makes the same server-side offer check every confirm path
    # makes, so a stale or tampered POST cannot dismiss a pair the queue never offered.
    NOT_OFFERED_WARNING = 'This candidate was already confirmed or dismissed by someone else.'

    def _post_dismiss(self, kind: str, orphan_pk: int, run_pk: int):
        return self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'dismiss', 'kind': kind, 'orphan_pk': orphan_pk, 'run_pk': run_pk, 'reason': 'Not ours.'},
        )

    def _assert_refused(self, response):
        """302 back to the attribution page with the confirm path's warning, and nothing else."""
        self.assertEqual(response.status_code, 302)
        self.assertEqual(urllib.parse.urlsplit(response['Location']).path, reverse('campaigns:attribution'))
        stored = [(m.level_tag, str(m)) for m in get_messages(response.wsgi_request)]
        self.assertEqual(stored, [('warning', self.NOT_OFFERED_WARNING)])

    def test_dismiss_of_a_run_in_another_campaign_is_refused_and_writes_nothing(self):
        event = self._make_event()
        response = self._post_dismiss('event', event.pk, self.other_run.pk)
        self._assert_refused(response)
        self.assertEqual(CalendarEventDismissal.objects.count(), 0)

    def test_dismiss_of_a_nonexistent_event_is_refused_and_writes_nothing(self):
        event = self._make_event()
        missing_pk = event.pk + 1000
        self.assertFalse(CalendarEvent.objects.filter(pk=missing_pk).exists())
        response = self._post_dismiss('event', missing_pk, self.campaign_run.pk)
        self._assert_refused(response)
        self.assertEqual(CalendarEventDismissal.objects.count(), 0)

    def test_dismiss_of_a_nonexistent_run_is_refused_and_writes_nothing(self):
        event = self._make_event()
        missing_run_pk = max(self.campaign_run.pk, self.other_run.pk) + 1000
        self.assertFalse(CampaignRun.objects.filter(pk=missing_run_pk).exists())
        response = self._post_dismiss('event', event.pk, missing_run_pk)
        self._assert_refused(response)
        self.assertEqual(CalendarEventDismissal.objects.count(), 0)

    def test_dismiss_of_a_never_offered_record_pair_is_refused_and_writes_nothing(self):
        record = self._make_record()
        response = self._post_dismiss('record', record.pk, self.other_run.pk)
        self._assert_refused(response)
        self.assertEqual(ObservationRecordDismissal.objects.count(), 0)

    def test_dismiss_of_a_nonexistent_record_is_refused_and_writes_nothing(self):
        record = self._make_record()
        missing_pk = record.pk + 1000
        self.assertFalse(ObservationRecord.objects.filter(pk=missing_pk).exists())
        response = self._post_dismiss('record', missing_pk, self.campaign_run.pk)
        self._assert_refused(response)
        self.assertEqual(ObservationRecordDismissal.objects.count(), 0)

    def test_dismiss_of_an_offered_record_pair_still_writes_one_row(self):
        record = self._make_record()
        response = self._post_dismiss('record', record.pk, self.campaign_run.pk)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            ObservationRecordDismissal.objects.filter(observation_record=record, run=self.campaign_run).count(), 1
        )
        self.assertIn('Candidate dismissed.', self._message_strings(response))

    def test_dismissing_an_already_dismissed_pair_warns_and_keeps_one_row(self):
        """The pair is no longer offered once dismissed, so a second Dismiss (a double submit or a
        stale tab) gets the warning rather than ``Candidate dismissed.``, and the first row stands."""
        event = self._make_event()
        first = self._post_dismiss('event', event.pk, self.campaign_run.pk)
        self.assertIn('Candidate dismissed.', self._message_strings(first))
        self.client.get(first['Location'])  # follow the redirect so its message is shown (consumed)
        second = self._post_dismiss('event', event.pk, self.campaign_run.pk)
        self._assert_refused(second)
        self.assertEqual(CalendarEventDismissal.objects.filter(event=event, run=self.campaign_run).count(), 1)


class TestBulkConfirmGate(AttributionViewTestBase):
    """ATTRIB-02/D-09: confirm_selected accepts only server-verified sole-High-band
    candidates, per pair, and loops rather than issuing one combined update."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_medium_band_candidate_confirms_nothing_but_single_confirm_accepts_it(self):
        # Partial date overlap (2 of 3 days) plus an unrecognised telescope alias
        # (TELESCOPE_MATCH_INDETERMINATE) keeps this pair's total score in the Medium band --
        # see test_campaign_attribution.py's own scoring tests for the same three-signal math.
        event = self._make_event(
            start_time=datetime(2026, 7, 20, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 22, 6, 0, tzinfo=dt_timezone.utc),
            telescope='Unresolved-1m0',
        )
        candidate = next(c for c in candidates_for_event(event) if c.run.pk == self.campaign_run.pk)
        self.assertEqual(candidate.band, campaign_attribution.BAND_MEDIUM)

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm_selected', 'candidate_ids': [f'event:{event.pk}:{self.campaign_run.pk}']},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())
        self.assertIn(
            'Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time.',
            self._message_strings(response),
        )

        single_response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(single_response.status_code, 302)
        self.assertTrue(CalendarEventMeta.objects.filter(event=event, run_id=self.campaign_run.pk).exists())

    def test_high_band_candidate_that_is_not_sole_high_is_refused(self):
        event = self._make_event()
        second_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
        )
        candidates_by_run = {c.run.pk: c for c in candidates_for_event(event)}
        self.assertEqual(candidates_by_run[self.campaign_run.pk].band, campaign_attribution.BAND_HIGH)
        self.assertEqual(candidates_by_run[second_run.pk].band, campaign_attribution.BAND_HIGH)

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm_selected', 'candidate_ids': [f'event:{event.pk}:{self.campaign_run.pk}']},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())
        self.assertIn(
            'Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time.',
            self._message_strings(response),
        )

    def test_several_sole_high_candidates_across_different_runs_all_confirm(self):
        """Proves the per-pair loop, not a single combined update: two orphans in two
        DIFFERENT campaigns (so their candidate pools never overlap), each with its own
        run as its sole High candidate, both confirm in one submit."""
        event = self._make_event()  # sole High candidate: self.campaign_run

        campaign_b = TargetList.objects.create(name='Second Campaign')
        target_b = NonSiderealTargetFactory.create()
        campaign_b.targets.add(target_b)
        run_b = CampaignRun.objects.create(
            campaign=campaign_b,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
            telescope_class='',
        )
        record = ObservationRecord.objects.create(
            target=target_b,
            user=self.record_owner,
            facility='LCO',
            observation_id='BULK-DIFF-RUN',
            status='PENDING',
            parameters={
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': datetime(2026, 7, 10, 22, 0).isoformat(),
                'end': datetime(2026, 7, 11, 6, 0).isoformat(),
            },
        )

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'confirm_selected',
                'candidate_ids': [f'event:{event.pk}:{self.campaign_run.pk}', f'record:{record.pk}:{run_b.pk}'],
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertTrue(CalendarEventMeta.objects.filter(event=event, run_id=self.campaign_run.pk).exists())
        self.assertTrue(CampaignRunObservation.objects.filter(observation_record=record, run_id=run_b.pk).exists())
        self.assertIn('2 candidates confirmed.', self._message_strings(response))


class TestConcurrencyAndTampering(AttributionViewTestBase):
    """Double-submit no-ops; the two-different-runs-race leaves exactly one link (Pitfall 3);
    a cross-campaign-boundary tampered POST writes nothing; malformed input returns 400."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_double_submit_confirm_is_noop_second_time(self):
        event = self._make_event()
        response1 = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response1.status_code, 302)
        response2 = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response2.status_code, 302)
        self.assertEqual(CalendarEventMeta.objects.filter(event=event, run_id=self.campaign_run.pk).count(), 1)
        self.assertIn(
            'This candidate was already confirmed or dismissed by someone else.',
            self._message_strings(response2),
        )

    def test_two_different_runs_confirmed_against_same_record_leaves_one_link(self):
        """RESEARCH.md Pitfall 3: the unique_campaign_run_observation_record constraint is on
        observation_record ALONE -- simulate two DIFFERENT runs racing for the SAME record,
        not the same pair twice."""
        record = self._make_record()
        second_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
        )
        response1 = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response1.status_code, 302)
        response2 = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': second_run.pk},
        )
        self.assertEqual(response2.status_code, 302)
        self.assertEqual(CampaignRunObservation.objects.filter(observation_record=record).count(), 1)
        self.assertEqual(CampaignRunObservation.objects.get(observation_record=record).run_id, self.campaign_run.pk)
        self.assertIn(
            'This candidate was already confirmed or dismissed by someone else.',
            self._message_strings(response2),
        )

    def test_cross_campaign_run_post_writes_nothing(self):
        """The executable form of criterion 3's absolute cross-boundary prohibition: a POST
        naming a run from a DIFFERENT campaign is never offered, so is_offered_candidate()
        rejects it regardless of what the (tampered) form claims."""
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.other_run.pk},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())
        self.assertIn(
            'This candidate was already confirmed or dismissed by someone else.', self._message_strings(response)
        )

    def test_malformed_action_returns_400_and_writes_nothing(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'bogus', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())

    def test_malformed_kind_returns_400_and_writes_nothing(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'bogus', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())

    def test_non_integer_pk_returns_400_and_writes_nothing(self):
        event = self._make_event()
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': 'abc', 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())


class TestAttributionQueueViewContext(AttributionViewTestBase):
    """AttributionQueueView's GET context assembly, exercised directly against the view
    class (never through ``self.client.get()``) since the template does not exist until
    Plan 28-04 -- ``TemplateView.get()`` would otherwise raise ``TemplateDoesNotExist``."""

    def _get_context(self, get_params: dict | None = None) -> dict:
        factory = RequestFactory()
        request = factory.get(reverse('campaigns:attribution'), get_params or {})
        request.user = self.staff_user
        view = AttributionQueueView()
        view.request = request
        view.kwargs = {}
        return view.get_context_data()

    def test_context_includes_event_and_record_orphan_groups(self):
        event = self._make_event()
        record = self._make_record()
        context = self._get_context()
        event_orphan_pks = {g.orphan.pk for g in context['event_groups']}
        record_orphan_pks = {g.orphan.pk for g in context['record_groups']}
        self.assertIn(event.pk, event_orphan_pks)
        self.assertIn(record.pk, record_orphan_pks)

    def test_unrecognised_band_falls_back_to_none(self):
        context = self._get_context({'band': 'not-a-real-band'})
        self.assertIsNone(context['band'])

    def test_is_drained_true_when_no_candidates_exist(self):
        context = self._get_context()
        self.assertTrue(context['is_drained'])
        self.assertEqual(context['attribution_count'], 0)

    def test_is_drained_false_once_a_candidate_exists(self):
        self._make_event()
        context = self._get_context()
        self.assertFalse(context['is_drained'])
        self.assertGreaterEqual(context['attribution_count'], 1)

    def test_dismissed_and_confirmed_rows_reflect_recent_actions(self):
        event = self._make_event()
        CalendarEventDismissal.objects.create(event=event, run=self.campaign_run, dismissed_by=self.staff_user)
        record = self._make_record()
        CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=record, confirmed_by=self.staff_user
        )

        context = self._get_context()

        self.assertTrue(
            any(
                isinstance(row, CalendarEventDismissal) and row.event_id == event.pk
                for row in context['dismissed_rows']
            )
        )
        self.assertTrue(
            any(
                isinstance(row, CampaignRunObservation) and row.observation_record_id == record.pk
                for row in context['confirmed_rows']
            )
        )


class TestEvidenceColumns(AttributionViewTestBase):
    """ATTRIB-01: a staff GET renders the page (200), and every candidate row shows the four
    evidence facts as DISTINCT content plus the numeric score IN ADDITION to them -- pins
    "score in addition to the evidence" rather than "score instead of it", ROADMAP criterion
    1's explicit "not a bare score". Also pins the free-text dismissal-reason stored-XSS
    control (RESEARCH.md Security Domain) -- the only community-influenced string this page
    renders."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_evidence_columns_score_and_band_badge_all_present(self):
        event = self._make_event()
        candidate = next(c for c in candidates_for_event(event) if c.run.pk == self.campaign_run.pk)
        self.assertEqual(candidate.band, campaign_attribution.BAND_HIGH)

        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()

        # The four evidence facts, each a distinct string built by the matcher (never the
        # template), so a rendering bug can never accidentally reduce a candidate to a score.
        self.assertIn(escape(candidate.telescope_evidence), content)
        self.assertIn(escape(candidate.date_evidence), content)
        self.assertIn(escape(candidate.campaign_evidence), content)
        self.assertIn(escape(candidate.instrument_evidence), content)
        # The score is ALSO present -- additional to the evidence, never a replacement.
        self.assertIn(str(candidate.score), content)
        # This candidate is the sole High-band candidate for its orphan, so per the
        # Checkbox Gate Contract (28-UI-SPEC.md) its leading cell renders a checkbox, and since
        # D-13 (a) (Phase 41.1) the High badge beside it, so the band is named in text as well as
        # by the row's left-bar marker. TestBandFilterAndBanner's
        # test_checkbox_absent_when_orphan_has_two_high_band_candidates exercises the
        # non-checkboxable High case (badge only).
        self.assertIn('class="border-0 border-start border-4 border-success"', content)
        self.assertIn('<span class="badge text-bg-success">High</span>', content)

    def test_non_staff_get_redirects(self):
        url = reverse('campaigns:attribution')
        self.client.logout()
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)

    def test_dismissal_reason_xss_payload_is_escaped(self):
        event = self._make_event()
        CalendarEventDismissal.objects.create(
            event=event,
            run=self.campaign_run,
            dismissed_by=self.staff_user,
            reason='<script>alert(1)</script>',
        )
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, '<script>alert(1)</script>')
        self.assertContains(response, '&lt;script&gt;alert(1)&lt;/script&gt;')


class TestBandFilterAndBanner(AttributionViewTestBase):
    """ATTRIB-02, D-02/D-10: ``?band=high``/``?band=medium`` narrow the rendered worklist, an
    unrecognised ``?band=`` value falls back to showing everything, the checkbox gate is
    exercised end-to-end through the rendered page (sole-High only), and the campaign-list
    banner is staff-only -- the executable form of ``campaign_list.html``'s nested-``{% if %}``
    warning."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def _medium_band_event(self):
        """A candidate that lands Medium: partial date overlap plus an unrecognised telescope
        alias (TELESCOPE_MATCH_INDETERMINATE), matching TestBulkConfirmGate's own fixture shape."""
        return self._make_event(
            start_time=datetime(2026, 7, 20, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 22, 6, 0, tzinfo=dt_timezone.utc),
            telescope='Unresolved-1m0',
        )

    def test_band_high_filter_shows_only_high_band_candidates(self):
        high_event = self._make_event()
        medium_event = self._medium_band_event()
        high_candidate = next(c for c in candidates_for_event(high_event) if c.run.pk == self.campaign_run.pk)
        medium_candidate = next(c for c in candidates_for_event(medium_event) if c.run.pk == self.campaign_run.pk)
        self.assertEqual(medium_candidate.band, campaign_attribution.BAND_MEDIUM)

        response = self.client.get(reverse('campaigns:attribution'), {'band': 'high'})
        content = response.content.decode()
        self.assertIn(escape(high_candidate.telescope_evidence), content)
        self.assertNotIn(escape(medium_candidate.date_evidence), content)

    def test_band_medium_filter_shows_only_medium_band_candidates(self):
        high_event = self._make_event()
        medium_event = self._medium_band_event()
        high_candidate = next(c for c in candidates_for_event(high_event) if c.run.pk == self.campaign_run.pk)
        medium_candidate = next(c for c in candidates_for_event(medium_event) if c.run.pk == self.campaign_run.pk)

        response = self.client.get(reverse('campaigns:attribution'), {'band': 'medium'})
        content = response.content.decode()
        self.assertIn(escape(medium_candidate.date_evidence), content)
        self.assertNotIn(escape(high_candidate.telescope_evidence), content)

    def test_unrecognised_band_falls_back_to_showing_all(self):
        event = self._make_event()
        candidate = next(c for c in candidates_for_event(event) if c.run.pk == self.campaign_run.pk)
        response = self.client.get(reverse('campaigns:attribution'), {'band': 'not-a-real-band'})
        self.assertEqual(response.status_code, 200)
        self.assertIn(escape(candidate.telescope_evidence), response.content.decode())

    def test_checkbox_renders_for_sole_high_band_candidate(self):
        event = self._make_event()
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertIn(f'value="event:{event.pk}:{self.campaign_run.pk}"', response.content.decode())

    def test_checkbox_absent_for_medium_band_candidate(self):
        event = self._medium_band_event()
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertNotIn(f'value="event:{event.pk}:{self.campaign_run.pk}"', response.content.decode())

    def test_checkbox_absent_when_orphan_has_two_high_band_candidates(self):
        event = self._make_event()
        second_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
        )
        candidates_by_run = {c.run.pk: c for c in candidates_for_event(event)}
        self.assertEqual(candidates_by_run[self.campaign_run.pk].band, campaign_attribution.BAND_HIGH)
        self.assertEqual(candidates_by_run[second_run.pk].band, campaign_attribution.BAND_HIGH)

        content = self.client.get(reverse('campaigns:attribution')).content.decode()
        self.assertNotIn(f'value="event:{event.pk}:{self.campaign_run.pk}"', content)
        self.assertNotIn(f'value="event:{event.pk}:{second_run.pk}"', content)
        # Neither candidate is checkboxable, so both render only the confidence badge in the
        # leading cell (since D-13 (a) a sole-High row shows the same badge beside its checkbox).
        self.assertEqual(content.count('<span class="badge text-bg-success">High</span>'), 2)

    def test_staff_campaign_list_banner_shows_count_and_link(self):
        self._make_event()
        response = self.client.get(reverse('campaigns:list'))
        self.assertContains(response, 'awaiting attribution')
        self.assertContains(response, reverse('campaigns:attribution'))

    def test_banner_counts_a_record_and_its_own_event_once(self):
        """37.1 D-09/D-10: one record plus the event the projector drew from it is ONE orphan."""
        record = self._make_record()
        self.assertEqual(CalendarEventMeta.objects.filter(observation_record=record).count(), 1)
        response = self.client.get(reverse('campaigns:list'))
        self.assertContains(response, '1 orphan awaiting attribution')
        self.assertNotContains(response, '2 orphans awaiting attribution')

    def test_anonymous_campaign_list_banner_shows_neither(self):
        self._make_event()
        self.client.logout()
        response = self.client.get(reverse('campaigns:list'))
        content = response.content.decode()
        self.assertNotIn('awaiting attribution', content)
        self.assertNotIn(reverse('campaigns:attribution'), content)

    def test_staff_campaign_list_links_the_attribution_page_when_nothing_awaits(self):
        """G-37.1-1-nav: since 37.1 an empty queue is the normal state, so the route in must not
        depend on the count-gated banner -- staff always get the header button."""
        response = self.client.get(reverse('campaigns:list'))
        self.assertEqual(response.context['attribution_count'], 0)
        self.assertContains(response, reverse('campaigns:attribution'))
        self.assertContains(response, 'Attribution</a>')
        self.assertNotContains(response, 'awaiting attribution')

    def test_staff_campaign_list_shows_button_and_banner_link_when_an_orphan_waits(self):
        self._make_event()
        response = self.client.get(reverse('campaigns:list'))
        self.assertContains(response, 'Attribution</a>')
        self.assertContains(response, 'Attribution queue')
        self.assertContains(response, 'awaiting attribution')

    def test_non_staff_campaign_list_has_no_attribution_link(self):
        """T-37.1-19: the header button is staff-only."""
        self.client.logout()
        self.client.login(username='regularobserver', password='pw')
        response = self.client.get(reverse('campaigns:list'))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse('campaigns:attribution'))


class TestQueueDrainsToEmpty(AttributionViewTestBase):
    """ATTRIB-06/D-15: an end-to-end pass -- confirm or dismiss every offered candidate, then
    GET the page and prove both worklists are empty, the "Attribution complete" heading is
    present, the stated remaining count matches ``unattributable_orphan_count()``, and
    ``orphans_needing_attribution_count()`` is zero -- so the campaign-list banner's
    attribution clause is gone too. This is the test that makes ATTRIB-06's "attribution can
    be completed before the first reconcile sweep" a checkable fact, which Phase 29 points at
    as its precondition."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def _make_unattributable_event(self):
        """An orphan with NO target_list at all (a conference/proposal-deadline event, D-03) --
        never offers a candidate, so it can never be confirmed or dismissed away; it stays in
        the "still have no matching run" count forever."""
        return CalendarEvent.objects.create(
            title='Conference (no campaign)',
            start_time=datetime(2026, 8, 1, 0, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 8, 2, 0, 0, tzinfo=dt_timezone.utc),
        )

    def test_confirming_and_dismissing_every_candidate_drains_the_queue(self):
        event = self._make_event()
        # 34-01: the observation projector's post_save receiver now fires for every
        # ObservationRecord save, and would auto-create its own orphan CalendarEvent for
        # this fixture record -- one this test never asked for and that
        # orphans_needing_attribution_count() would still see as unattributed after the
        # record-level confirm below. Disconnect the receiver around this one call; this
        # test predates the projector and exercises the attribution queue in isolation.
        post_save.disconnect(
            receiver_on_record_save,
            sender=ObservationRecord,
            dispatch_uid='solsys_code.observation_projector.post_save',
        )
        try:
            record = self._make_record()
        finally:
            post_save.connect(
                receiver_on_record_save,
                sender=ObservationRecord,
                weak=False,
                dispatch_uid='solsys_code.observation_projector.post_save',
            )
        self._make_unattributable_event()

        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': self.campaign_run.pk},
        )

        self.assertEqual(campaign_attribution.orphans_needing_attribution_count(), 0)
        expected_remaining = campaign_attribution.unattributable_orphan_count()
        self.assertGreaterEqual(expected_remaining, 1)

        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn('Attribution complete', content)
        self.assertIn(f'{expected_remaining} orphan', content)
        self.assertIn('No calendar events awaiting attribution', content)
        self.assertIn('No observation records awaiting attribution', content)

        list_response = self.client.get(reverse('campaigns:list'))
        self.assertNotContains(list_response, 'awaiting attribution')

    def test_dismissing_the_only_candidate_also_drains_that_orphan(self):
        """A dismissed pair leaves its orphan with zero surviving candidates (this fixture's
        only run is dismissed), which is D-03's noise filter working the same way for a
        dismissal outcome as for a never-had-a-candidate orphan -- both stop appearing in
        either worklist, and both count toward unattributable_orphan_count()."""
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'dismiss',
                'kind': 'event',
                'orphan_pk': event.pk,
                'run_pk': self.campaign_run.pk,
                'reason': 'Wrong pair.',
            },
        )
        self.assertEqual(campaign_attribution.orphans_needing_attribution_count(), 0)
        self.assertGreaterEqual(campaign_attribution.unattributable_orphan_count(), 1)

        response = self.client.get(reverse('campaigns:attribution'))
        self.assertIn('Attribution complete', response.content.decode())

    def test_zero_remaining_orphans_renders_none_not_zero_orphans(self):
        event = self._make_event()
        self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': self.campaign_run.pk},
        )
        self.assertEqual(campaign_attribution.unattributable_orphan_count(), 0)

        response = self.client.get(reverse('campaigns:attribution'))
        content = response.content.decode()
        self.assertIn('Attribution complete', content)
        self.assertIn('None still have no matching run', content)
        self.assertNotIn('0 orphan', content)


class TestUnlinkEventFromRun(AttributionViewTestBase):
    """Plan 33-04 Task 1: ``unlink_event_from_run()`` is the single writer that clears an
    event's attribution -- ``run``, ``confirmed_by`` and ``confirmed_at`` together -- and
    refuses to touch anything the caller did not explicitly name."""

    def _linked_meta(self, run=None, night_offset: int = 0):
        """One event whose companion row is linked to `run` (default self.campaign_run)
        with populated audit stamps -- the "currently attributed" starting state most of
        these tests need."""
        event = self._make_event(night_offset=night_offset)
        meta = CalendarEventMeta.objects.get(event=event)
        meta.run = run or self.campaign_run
        meta.confirmed_by = self.staff_user
        meta.confirmed_at = datetime(2026, 7, 1, 12, 0, tzinfo=dt_timezone.utc)
        meta.save()
        return event, meta

    def test_clears_the_matching_run_and_returns_one(self):
        event, meta = self._linked_meta()

        changed = unlink_event_from_run(event, self.campaign_run)

        self.assertEqual(changed, 1)
        meta.refresh_from_db()
        self.assertIsNone(meta.run_id)
        self.assertIsNone(meta.confirmed_by_id)
        self.assertIsNone(meta.confirmed_at)

    def test_wrong_run_returns_zero_and_changes_nothing(self):
        event, meta = self._linked_meta()

        changed = unlink_event_from_run(event, self.other_run)

        self.assertEqual(changed, 0)
        meta.refresh_from_db()
        self.assertEqual(meta.run_id, self.campaign_run.pk)
        self.assertEqual(meta.confirmed_by_id, self.staff_user.pk)
        self.assertIsNotNone(meta.confirmed_at)

    def test_no_companion_row_returns_zero_and_raises_nothing(self):
        event = CalendarEvent.objects.create(
            title='No companion row at all',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )

        changed = unlink_event_from_run(event, self.campaign_run)

        self.assertEqual(changed, 0)

    def test_already_unlinked_row_returns_zero_and_leaves_audit_fields(self):
        # _make_event()'s companion row starts with run=None (RESEARCH.md Pitfall 2 shape).
        event = self._make_event()

        changed = unlink_event_from_run(event, self.campaign_run)

        self.assertEqual(changed, 0)

    def test_null_run_returns_zero_and_never_touches_an_already_unlinked_rows_audit_fields(self):
        """T-33-21 / 33-REVIEWS.md Agreed Concern 2: run=None must never build a
        run_id=None filter, which would match every already-unlinked companion row and
        wipe audit stamps that belong to no attribution at all."""
        stamped_at = datetime(2026, 6, 1, 8, 0, tzinfo=dt_timezone.utc)
        event = self._make_event(night_offset=1)
        meta = CalendarEventMeta.objects.get(event=event)
        # run stays unset (the fixture's default), but the audit fields are stale-populated
        # -- exactly the second-row shape 33-REVIEWS.md's concern names.
        meta.confirmed_by = self.staff_user
        meta.confirmed_at = stamped_at
        meta.save()

        changed = unlink_event_from_run(event, None)

        self.assertEqual(changed, 0)
        meta.refresh_from_db()
        self.assertIsNone(meta.run_id)
        self.assertEqual(meta.confirmed_by_id, self.staff_user.pk)
        self.assertEqual(meta.confirmed_at, stamped_at)

    def test_bare_int_primary_key_clears_exactly_that_one_event(self):
        """33-REVIEW.md WR-04: the bare-int branch is the shape
        ``campaign_views._undo_confirmation()`` actually calls with (``orphan_pk`` from
        ``_as_pk_or_none()``). Asserted directly here rather than only inferred from the
        ``CalendarEvent``-instance branch."""
        event_a, meta_a = self._linked_meta(night_offset=10)
        event_b, meta_b = self._linked_meta(night_offset=11)

        changed = unlink_event_from_run(event_a.pk, self.campaign_run)

        self.assertEqual(changed, 1)
        meta_a.refresh_from_db()
        self.assertIsNone(meta_a.run_id)
        self.assertIsNone(meta_a.confirmed_by_id)
        self.assertIsNone(meta_a.confirmed_at)
        # The second event, attributed to the same run, is untouched.
        meta_b.refresh_from_db()
        self.assertEqual(meta_b.run_id, self.campaign_run.pk)
        self.assertEqual(meta_b.confirmed_by_id, self.staff_user.pk)
        self.assertIsNotNone(meta_b.confirmed_at)

    def test_queryset_clears_every_matching_event(self):
        """33-REVIEW.md WR-04: the queryset branch is the shape
        ``campaign_reconciler._detach_stale_family_events()`` called it with until FIX-02
        (Phase 41.1) replaced that detach with a delete."""
        event_a, meta_a = self._linked_meta(night_offset=12)
        event_b, meta_b = self._linked_meta(night_offset=13)
        queryset = CalendarEvent.objects.filter(pk__in=[event_a.pk, event_b.pk])

        changed = unlink_event_from_run(queryset, self.campaign_run)

        self.assertEqual(changed, 2)
        meta_a.refresh_from_db()
        meta_b.refresh_from_db()
        self.assertIsNone(meta_a.run_id)
        self.assertIsNone(meta_b.run_id)

    def test_string_primary_key_raises_type_error_and_changes_nothing(self):
        """33-REVIEW.md WR-04: a string is iterable, and the previous catch-all branch would
        silently expand it into a per-character ``event__in`` filter -- e.g. ``'12'`` would
        match whichever events actually hold primary keys 1 and 2, clearing the wrong
        attributions with no error raised. Builds the dangerous string from these two
        events' own primary keys, so it demonstrates the exact failure shape the type check
        prevents, then confirms neither event's attribution changed."""
        event_1, meta_1 = self._linked_meta(night_offset=14)
        event_2, meta_2 = self._linked_meta(night_offset=15)
        dangerous_string = f'{event_1.pk}{event_2.pk}'

        with self.assertRaises(TypeError):
            unlink_event_from_run(dangerous_string, self.campaign_run)

        meta_1.refresh_from_db()
        meta_2.refresh_from_db()
        self.assertEqual(meta_1.run_id, self.campaign_run.pk)
        self.assertEqual(meta_2.run_id, self.campaign_run.pk)

    def test_bytes_primary_key_raises_type_error_and_changes_nothing(self):
        """33-REVIEW.md WR-04: ``bytes`` is iterable the same way a ``str`` is (yielding
        per-byte ints on Python 3), so it must be rejected identically."""
        event_1, meta_1 = self._linked_meta(night_offset=16)
        event_2, meta_2 = self._linked_meta(night_offset=17)
        dangerous_bytes = f'{event_1.pk}{event_2.pk}'.encode()

        with self.assertRaises(TypeError):
            unlink_event_from_run(dangerous_bytes, self.campaign_run)

        meta_1.refresh_from_db()
        meta_2.refresh_from_db()
        self.assertEqual(meta_1.run_id, self.campaign_run.pk)
        self.assertEqual(meta_2.run_id, self.campaign_run.pk)

    def test_campaign_run_shaped_argument_with_no_pk_behaves_like_none(self):
        event, meta = self._linked_meta()
        unsaved_run = CampaignRun(campaign=self.campaign, telescope_instrument='FTN/MuSCAT3')
        self.assertIsNone(unsaved_run.pk)

        changed = unlink_event_from_run(event, unsaved_run)

        self.assertEqual(changed, 0)
        meta.refresh_from_db()
        self.assertEqual(meta.run_id, self.campaign_run.pk)

    def test_verification_flag_is_never_touched(self):
        event, meta = self._linked_meta()
        meta.is_verified = False
        meta.save(update_fields=['is_verified'])

        unlink_event_from_run(event, self.campaign_run)

        meta.refresh_from_db()
        self.assertFalse(meta.is_verified)

    def test_neither_event_nor_companion_row_is_deleted(self):
        event, meta = self._linked_meta()
        event_count_before = CalendarEvent.objects.count()
        meta_count_before = CalendarEventMeta.objects.count()

        unlink_event_from_run(event, self.campaign_run)

        self.assertEqual(CalendarEvent.objects.count(), event_count_before)
        self.assertEqual(CalendarEventMeta.objects.count(), meta_count_before)

    def test_clears_every_matching_row_in_a_multi_row_filter(self):
        event_a, meta_a = self._linked_meta(night_offset=0)
        event_b, meta_b = self._linked_meta(night_offset=1)

        events = CalendarEvent.objects.filter(pk__in=[event_a.pk, event_b.pk])
        changed = unlink_event_from_run(events, self.campaign_run)

        self.assertEqual(changed, 2)
        meta_a.refresh_from_db()
        meta_b.refresh_from_db()
        self.assertIsNone(meta_a.run_id)
        self.assertIsNone(meta_b.run_id)


class TestSystemLinkInConfirmedTable(AttributionViewTestBase):
    """37.1 D-05/D-06: a link whose ``confirmed_by`` is None is a system link -- the Confirmed
    table labels it, and staff undo it with the existing button, which restores the retired
    allocation night."""

    def setUp(self):
        self.client.login(username='staffcoordinator', password='pw')

    def test_system_link_row_renders_system_label(self):
        record = self._make_record()
        CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=record, confirmed_at=timezone.now()
        )
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertContains(response, 'System (exact match)')

    def test_render_confirmed_by_per_row_kind(self):
        table = AttributionConfirmedTable([], request=None)
        system_link = CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=self._make_record(), confirmed_at=timezone.now()
        )
        staff_link = CampaignRunObservation.objects.create(
            run=self.campaign_run,
            observation_record=self._make_record(night_offset=1),
            confirmed_by=self.staff_user,
            confirmed_at=timezone.now(),
        )
        event = self._make_event()
        meta = CalendarEventMeta.objects.get(event=event)
        meta.run = self.campaign_run
        meta.save()
        self.assertEqual(table.render_confirmed_by(system_link, None), 'System (exact match)')
        self.assertEqual(str(table.render_confirmed_by(staff_link, staff_link.confirmed_by)), 'staffcoordinator')
        self.assertEqual(table.render_confirmed_by(meta, None), table.default)

    def test_a_linked_record_and_its_own_event_appear_once_in_the_confirmed_rows(self):
        """WR-02: the record's own event is adopted into the run by the link, but only the
        record row is listed -- an event row's Undo would be reverted by the next reconcile."""
        record = self._make_record()
        link = CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=record, confirmed_at=timezone.now()
        )
        # The observation projector gave the record its own event; the link adopts it into the run.
        record_meta = CalendarEventMeta.objects.get(observation_record=record)
        record_meta.run = self.campaign_run
        record_meta.save()
        # A genuinely event-confirmed row for an event with no record must still be listed.
        plain_event = self._make_event(night_offset=3)
        plain_meta = CalendarEventMeta.objects.get(event=plain_event)
        plain_meta.run = self.campaign_run
        plain_meta.save()

        rows = _confirmed_attribution_rows()

        self.assertIn(link, rows)
        self.assertIn(plain_meta, rows)
        self.assertNotIn(record_meta, rows)
        self.assertEqual(sum(1 for row in rows if isinstance(row, CalendarEventMeta)), 1)
        self.assertEqual(sum(1 for row in rows if isinstance(row, CampaignRunObservation)), 1)

    def test_undo_of_a_system_link_restores_the_allocation_night(self):
        """SC4: undoing a system link deletes it, writes a dismissal naming the staff user and
        the existing post_delete receiver brings the allocation night back."""
        site = Observatory.objects.create(
            obscode='809',
            name='ESO, La Silla',
            short_name='NTT',
            lat=-29.2567,
            lon=-70.7300,
            altitude=2347,
            timezone='America/Santiago',
            observations_type=Observatory.OPTICAL_OBSTYPE,
        )
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            source=CampaignRun.Source.CLASSICAL_FILE,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            telescope_instrument='NTT/EFOSC2',
            site=site,
            site_raw='809',
            window_start=date(2026, 7, 9),
            window_end=date(2026, 7, 11),
        )
        reconcile_run(run)
        self.assertEqual(allocation_events(run).count(), 3)

        scheduled_start = datetime(2026, 7, 10, 20, 0, tzinfo=dt_timezone.utc)
        record = self._make_record(
            observation_id='SYSLINK-UNDO',
            scheduled_start=scheduled_start,
            scheduled_end=scheduled_start + timedelta(hours=1),
            status='COMPLETED',
        )
        CampaignRunObservation.objects.create(run=run, observation_record=record, confirmed_at=timezone.now())
        retired_night = observing_night(scheduled_start, ZoneInfo('America/Santiago'))
        retired_url = f'ALLOC:{run.pk}:{retired_night.isoformat()}'
        self.assertEqual(allocation_events(run).count(), 2)
        self.assertFalse(CalendarEvent.objects.filter(url=retired_url).exists())

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'undo_confirmation', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': run.pk},
        )

        self.assertEqual(response.status_code, 302)
        self.assertFalse(CampaignRunObservation.objects.filter(observation_record=record).exists())
        dismissal = ObservationRecordDismissal.objects.get(observation_record=record, run=run)
        self.assertEqual(dismissal.dismissed_by, self.staff_user)
        self.assertIn('Confirmation undone — the pair is now in Dismissed.', self._message_strings(response))
        self.assertEqual(allocation_events(run).count(), 3)
        self.assertTrue(CalendarEvent.objects.filter(url=retired_url).exists())


class TestUndoDismissalPrompt(AttributionViewTestBase):
    """37.1 D-06 addendum: the Dismissed table's Undo confirmation tells staff that an exactly
    matching record is linked automatically by the next sweep; an event's prompt is unchanged."""

    def test_record_dismissal_prompt_mentions_the_automatic_link(self):
        dismissal = ObservationRecordDismissal.objects.create(
            observation_record=self._make_record(), run=self.campaign_run, dismissed_by=self.staff_user
        )
        html = str(AttributionDismissedTable([], request=None).render_actions(dismissal))
        self.assertIn('the next discovery sweep or backfill run will link it to that run automatically', html)

    def test_event_dismissal_prompt_is_unchanged(self):
        dismissal = CalendarEventDismissal.objects.create(
            event=self._make_event(), run=self.campaign_run, dismissed_by=self.staff_user
        )
        html = str(AttributionDismissedTable([], request=None).render_actions(dismissal))
        self.assertIn('Undo this dismissal? It will return to the worklist above.', html)
        self.assertNotIn('link it to that run automatically', html)


class _SectionFormParser(html.parser.HTMLParser):
    """Collects every ``<form>`` (its ``action`` and its hidden inputs as ordered name/value pairs)
    in the fragment of rendered page it is fed. Feed it one section's HTML so a test reads the real
    rendered Undo form and posts exactly what a browser would."""

    def __init__(self):
        super().__init__()
        self.forms: list[dict] = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == 'form':
            self.forms.append({'action': attrs_dict.get('action'), 'hidden': []})
        elif tag == 'input' and attrs_dict.get('type') == 'hidden' and self.forms:
            self.forms[-1]['hidden'].append((attrs_dict['name'], attrs_dict.get('value', '')))


class _SectionTagParser(html.parser.HTMLParser):
    """Records the attributes of the two collapsible section ``div``s and their heading buttons."""

    def __init__(self):
        super().__init__()
        self.sections: dict[str, dict] = {}
        self.triggers: dict[str, dict] = {}

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if attrs_dict.get('id') in ('attribution-dismissed-section', 'attribution-confirmed-section'):
            self.sections[attrs_dict['id']] = attrs_dict
        if tag == 'button' and 'data-bs-target' in attrs_dict:
            self.triggers[attrs_dict['data-bs-target']] = attrs_dict


class TestAttributionReturnState(AttributionViewTestBase):
    """WARN-07 (40-04, D-22 to D-28): every attribution action returns the staff member to the same
    band, section, page and sort. The Undo tests read the real rendered form and post exactly its
    hidden fields, so they prove the whole chain: table form, whitelisted redirect, section state."""

    DISMISSED_ID = 'attribution-dismissed-section'
    CONFIRMED_ID = 'attribution-confirmed-section'

    def setUp(self):
        self.client.force_login(self.staff_user)

    def _section_html(self, content: str, section_id: str) -> str:
        """The page text from ``section_id``'s div to the next section's div (or the end)."""
        start = content.index(f'id="{section_id}"')
        if section_id == self.DISMISSED_ID:
            return content[start : content.index(f'id="{self.CONFIRMED_ID}"')]
        return content[start:]

    def _undo_form(self, response, section_id: str) -> dict:
        """The single Undo form inside ``section_id`` of a GET response."""
        parser = _SectionFormParser()
        parser.feed(self._section_html(response.content.decode(), section_id))
        undo_forms = [f for f in parser.forms if f['action'] == reverse('campaigns:attribution_decide')]
        self.assertEqual(len(undo_forms), 1, undo_forms)
        return undo_forms[0]

    def _sections(self, response) -> _SectionTagParser:
        parser = _SectionTagParser()
        parser.feed(response.content.decode())
        return parser

    def _dismiss_record(self, **record_kwargs) -> ObservationRecordDismissal:
        return ObservationRecordDismissal.objects.create(
            observation_record=self._make_record(**record_kwargs),
            run=self.campaign_run,
            dismissed_by=self.staff_user,
            dismissed_at=timezone.now(),
            reason='Wrong night',
        )

    def _confirm_record(self, **record_kwargs) -> CampaignRunObservation:
        return CampaignRunObservation.objects.create(
            run=self.campaign_run,
            observation_record=self._make_record(**record_kwargs),
            confirmed_by=self.staff_user,
            confirmed_at=timezone.now(),
        )

    def test_undo_on_a_dismissed_row_reopens_the_dismissed_section_on_the_same_page(self):
        """D-28: post the hidden fields of the rendered Undo form and land on the open section."""
        dismissal = self._dismiss_record()
        attribution_url = reverse('campaigns:attribution')
        page = self.client.get(attribution_url, {'dismissed-page': '1'})
        form = self._undo_form(page, self.DISMISSED_ID)

        response = self.client.post(form['action'], dict(form['hidden']), follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.redirect_chain[-1][0], f'{attribution_url}?dismissed-page=1#attribution-dismissed-section'
        )
        sections = self._sections(response)
        section = sections.sections[self.DISMISSED_ID]
        self.assertEqual(set(section['class'].split()), {'collapse', 'show'})
        trigger = sections.triggers[f'#{self.DISMISSED_ID}']
        self.assertEqual(trigger['aria-expanded'], 'true')
        self.assertNotIn('collapsed', trigger['class'].split())
        self.assertFalse(ObservationRecordDismissal.objects.filter(pk=dismissal.pk).exists())

    def test_undo_from_the_dismissed_table_always_sends_its_page_even_on_a_plain_load(self):
        """D-24: a section opened by click on a plain load still posts its page, and so does a table
        built with ``request=None`` that was never paginated."""
        dismissal = self._dismiss_record()
        page = self.client.get(reverse('campaigns:attribution'))
        form = self._undo_form(page, self.DISMISSED_ID)
        self.assertIn(('dismissed-page', '1'), form['hidden'])

        html_text = str(AttributionDismissedTable([], request=None).render_actions(dismissal))
        self.assertIn('name="dismissed-page" value="1"', html_text)

    def test_undo_on_a_confirmed_row_lands_on_the_confirmed_section_and_leaves_dismissed_as_it_was(self):
        """D-25, D-26: the Confirmed Undo lands on its own fragment; Dismissed is open afterwards
        only when its state was in the URL beforehand."""
        attribution_url = reverse('campaigns:attribution')
        for opened_dismissed in (False, True):
            with self.subTest(dismissed_was_open=opened_dismissed):
                CampaignRunObservation.objects.all().delete()
                ObservationRecordDismissal.objects.all().delete()
                self._confirm_record(observation_id=f'CONF-{opened_dismissed}')
                query = {'dismissed-page': '1'} if opened_dismissed else {}
                page = self.client.get(attribution_url, query)
                form = self._undo_form(page, self.CONFIRMED_ID)
                self.assertIn(('confirmed-page', '1'), form['hidden'])
                self.assertEqual(('dismissed-page', '1') in form['hidden'], opened_dismissed)

                response = self.client.post(form['action'], dict(form['hidden']), follow=True)

                expected_query = '?dismissed-page=1&confirmed-page=1' if opened_dismissed else '?confirmed-page=1'
                self.assertEqual(
                    response.redirect_chain[-1][0],
                    f'{attribution_url}{expected_query}#attribution-confirmed-section',
                )
                sections = self._sections(response)
                dismissed_classes = set(sections.sections[self.DISMISSED_ID]['class'].split())
                self.assertEqual('show' in dismissed_classes, opened_dismissed)
                self.assertEqual(ObservationRecordDismissal.objects.count(), 1)

    # ---- 40-04 Task 2: every action keeps the state; the clamp; tampering ----

    FULL_STATE = {
        'band': 'high',
        'dismissed-page': '1',
        'dismissed-sort': '-dismissed_at',
        'confirmed-page': '1',
        'confirmed-sort': 'confirmed_at',
    }

    def _post_decision(self, data, follow=False):
        return self.client.post(reverse('campaigns:attribution_decide'), data, follow=follow)

    def test_every_action_keeps_band_page_and_sort(self):
        """D-23: all five actions redirect with the same five validated keys; only the two Undos add a
        fragment, and it is the section they were pressed in."""
        run_pk = self.campaign_run.pk
        attribution_url = reverse('campaigns:attribution')
        confirmed_pair = self._confirm_record(observation_id='KEEP-CONFIRMED')
        dismissed_pair = self._dismiss_record(observation_id='KEEP-DISMISSED')
        cases = {
            'confirm': (
                {'action': 'confirm', 'kind': 'event', 'orphan_pk': self._make_event(night_offset=1).pk},
                '',
            ),
            'dismiss': (
                {
                    'action': 'dismiss',
                    'kind': 'event',
                    'orphan_pk': self._make_event(night_offset=2).pk,
                    'reason': 'Not this one.',
                },
                '',
            ),
            'confirm_selected': (
                {
                    'action': 'confirm_selected',
                    'candidate_ids': [f'event:{self._make_event(night_offset=3).pk}:{run_pk}'],
                },
                '',
            ),
            'undo_dismissal': (
                {'action': 'undo_dismissal', 'kind': 'record', 'orphan_pk': dismissed_pair.observation_record.pk},
                'attribution-dismissed-section',
            ),
            'undo_confirmation': (
                {'action': 'undo_confirmation', 'kind': 'record', 'orphan_pk': confirmed_pair.observation_record.pk},
                'attribution-confirmed-section',
            ),
        }
        for action, (data, expected_fragment) in cases.items():
            with self.subTest(action=action):
                data = {**data, **self.FULL_STATE}
                if action != 'confirm_selected':
                    data['run_pk'] = run_pk
                response = self._post_decision(data)
                self.assertEqual(response.status_code, 302)
                location = urllib.parse.urlsplit(response['Location'])
                self.assertEqual(location.path, attribution_url)
                self.assertEqual(urllib.parse.parse_qsl(location.query), list(self.FULL_STATE.items()))
                self.assertEqual(location.fragment, expected_fragment)

    def test_acting_on_the_only_row_of_the_last_page_lands_on_the_new_last_page(self):
        """D-27: 26 dismissals fill page 1 and put one on page 2. Undoing that one posts page 2, which
        no longer exists; the redirect keeps it and the table renders the last page that has rows."""
        base = timezone.now()
        oldest = None
        for index in range(26):
            oldest = ObservationRecordDismissal.objects.create(
                observation_record=self._make_record(observation_id=f'CLAMP-{index}'),
                run=self.campaign_run,
                dismissed_by=self.staff_user,
                dismissed_at=base - timedelta(minutes=index),
                reason=f'Clamp {index}',
            )
        attribution_url = reverse('campaigns:attribution')
        page = self.client.get(attribution_url, {'dismissed-page': '2'})
        self.assertEqual(page.context['dismissed_table'].page.number, 2)
        form = self._undo_form(page, self.DISMISSED_ID)
        self.assertIn(('orphan_pk', str(oldest.observation_record.pk)), form['hidden'])
        self.assertIn(('dismissed-page', '2'), form['hidden'])

        response = self.client.post(form['action'], dict(form['hidden']), follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.redirect_chain[-1][0], f'{attribution_url}?dismissed-page=2#attribution-dismissed-section'
        )
        self.assertEqual(response.context['dismissed_table'].page.number, 1)
        sections = self._sections(response)
        self.assertEqual(set(sections.sections[self.DISMISSED_ID]['class'].split()), {'collapse', 'show'})
        self.assertEqual(ObservationRecordDismissal.objects.count(), 25)

    def test_undoing_the_last_dismissal_shows_the_empty_section_open(self):
        """Edge: the last remaining dismissal undone leaves an open, empty Dismissed section."""
        self._dismiss_record()
        page = self.client.get(reverse('campaigns:attribution'), {'dismissed-page': '1'})
        form = self._undo_form(page, self.DISMISSED_ID)

        response = self.client.post(form['action'], dict(form['hidden']), follow=True)

        self.assertEqual(response.status_code, 200)
        sections = self._sections(response)
        self.assertEqual(set(sections.sections[self.DISMISSED_ID]['class'].split()), {'collapse', 'show'})
        self.assertIn('No dismissals recorded yet.', self._section_html(response.content.decode(), self.DISMISSED_ID))

    def test_tampered_return_state_is_dropped(self):
        """V5, T-40-11: an invalid value or an unknown key never reaches the Location; the path is the
        attribution URL and an undo_dismissal's fragment is the constant."""
        record = self._make_record(observation_id='TAMPER')
        attribution_url = reverse('campaigns:attribution')
        tampered = [
            ('band', 'evil'),
            ('band', 'HIGH'),
            ('band', 'high\r\nSet-Cookie: x=1'),
            *(('dismissed-page', value) for value in ('0', '-1', 'abc', '1e3', '9999999', '\uff11', '')),
            *(('dismissed-sort', value) for value in ('a b', 'x;y', 'dismissed_at,reason', 'Dismissed_at', '-')),
            *(('event_page', value) for value in ('0', '-1', 'abc', '1234567', '01', '')),
            *(('record_page', value) for value in ('0', '9999999', '2 ')),
            *(('dismissed-per_page', value) for value in ('0', '1000', '05', '-5', 'all', '')),
            *(('confirmed-per_page', value) for value in ('0', '1000', '05')),
            ('next', 'https://evil.example/'),
            ('fragment', 'evil'),
        ]
        for key, value in tampered:
            with self.subTest(key=key, value=value):
                response = self._post_decision(
                    {
                        'action': 'undo_dismissal',
                        'kind': 'record',
                        'orphan_pk': record.pk,
                        'run_pk': self.campaign_run.pk,
                        key: value,
                    }
                )
                self.assertEqual(response.status_code, 302)
                location = urllib.parse.urlsplit(response['Location'])
                self.assertEqual(location.path, attribution_url)
                self.assertEqual(location.netloc, '')
                self.assertEqual(location.query, '')
                self.assertEqual(location.fragment, 'attribution-dismissed-section')
                self.assertNotIn('evil', response['Location'])
                self.assertNotIn('\r', response['Location'])
                self.assertNotIn('\n', response['Location'])

    def test_the_return_state_keys_are_the_tables_own_field_names(self):
        """The whitelist's key names are the constructed tables' own prefixed field names."""
        response = self.client.get(reverse('campaigns:attribution'))
        tables_on_page = (response.context['dismissed_table'], response.context['confirmed_table'])
        self.assertEqual({t.prefixed_page_field for t in tables_on_page}, set(_RETURN_STATE_PAGE_KEYS))
        self.assertEqual({t.prefixed_per_page_field for t in tables_on_page}, set(_RETURN_STATE_PER_PAGE_KEYS))
        self.assertEqual({t.prefixed_order_by_field for t in tables_on_page}, set(_RETURN_STATE_SORT_KEYS))

    def test_attribution_return_state_keeps_only_whitelisted_valid_values(self):
        """Direct calls: only the nine valid keys survive, in the fixed order, whatever the input order
        (D-15, 40 round-1 IN-03 and IN-04)."""
        query = QueryDict(
            'confirmed-sort=confirmed_at&bogus=1&confirmed-per_page=100&record_page=4&band=low&dismissed-page=3'
            '&dismissed-sort=-a_b&event_page=2&dismissed-per_page=5&confirmed-page=0&next=http://x'
        )
        state = attribution_return_state(query)
        self.assertEqual(
            list(state.items()),
            [
                ('band', 'low'),
                ('event_page', '2'),
                ('record_page', '4'),
                ('dismissed-page', '3'),
                ('dismissed-per_page', '5'),
                ('dismissed-sort', '-a_b'),
                ('confirmed-per_page', '100'),
                ('confirmed-sort', 'confirmed_at'),
            ],
        )
        self.assertEqual(attribution_return_state(QueryDict('')), {})
        self.assertEqual(attribution_return_state(QueryDict('dismissed-page=007&band=')), {})
        self.assertEqual(attribution_return_state(dict(self.FULL_STATE)), self.FULL_STATE)

    def test_all_nine_keys_survive_in_their_fixed_order(self):
        """D-15: the nine keys, given in reverse order with junk between them, come back in the
        Surface 5 order."""
        nine = [
            ('band', 'medium'),
            ('event_page', '2'),
            ('record_page', '3'),
            ('dismissed-page', '4'),
            ('dismissed-per_page', '5'),
            ('dismissed-sort', '-dismissed_at'),
            ('confirmed-page', '6'),
            ('confirmed-per_page', '999'),
            ('confirmed-sort', 'confirmed_at'),
        ]
        shuffled = QueryDict(mutable=True)
        for key, value in reversed(nine):
            shuffled[key] = value
            shuffled[f'junk-{key}'] = value
        self.assertEqual(list(attribution_return_state(shuffled).items()), nine)

    def test_out_of_pattern_worklist_pages_and_per_page_sizes_are_dropped(self):
        """T-41.1-19: a worklist page is 1-6 digits and a table size is 1-3 digits, neither with a
        leading zero; anything else is dropped silently."""
        for key, value in (
            ('event_page', '0'),
            ('event_page', '1234567'),
            ('event_page', '02'),
            ('record_page', 'x'),
            ('dismissed-per_page', '0'),
            ('dismissed-per_page', '1000'),
            ('dismissed-per_page', '05'),
            ('confirmed-per_page', '5x'),
        ):
            with self.subTest(key=key, value=value):
                self.assertEqual(attribution_return_state({key: value}), {})
        self.assertEqual(attribution_return_state({'event_page': '123456'}), {'event_page': '123456'})
        self.assertEqual(attribution_return_state({'dismissed-per_page': '999'}), {'dismissed-per_page': '999'})

    def test_an_undo_keeps_the_table_size_it_was_posted_under(self):
        """40 round-1 IN-04: on page 2 of a Dismissed table shown five rows a page, the rendered Undo
        form posts ``dismissed-per_page=5`` with its page, and the redirect keeps both, so it lands on
        the same rows."""
        base = timezone.now()
        for index in range(7):
            ObservationRecordDismissal.objects.create(
                observation_record=self._make_record(observation_id=f'PER-PAGE-{index}'),
                run=self.campaign_run,
                dismissed_by=self.staff_user,
                dismissed_at=base - timedelta(minutes=index),
                reason=f'Per page {index}',
            )
        attribution_url = reverse('campaigns:attribution')
        page = self.client.get(attribution_url, {'dismissed-per_page': '5', 'dismissed-page': '2'})
        self.assertEqual(page.context['dismissed_table'].page.number, 2)
        parser = _SectionFormParser()
        parser.feed(self._section_html(page.content.decode(), self.DISMISSED_ID))
        undo_forms = [f for f in parser.forms if f['action'] == reverse('campaigns:attribution_decide')]
        self.assertEqual(len(undo_forms), 2, undo_forms)
        form = undo_forms[0]
        self.assertIn(('dismissed-per_page', '5'), form['hidden'])
        self.assertIn(('dismissed-page', '2'), form['hidden'])

        response = self.client.post(form['action'], dict(form['hidden']), follow=True)

        self.assertEqual(response.status_code, 200)
        location = urllib.parse.urlsplit(response.redirect_chain[-1][0])
        self.assertEqual(location.path, attribution_url)
        self.assertEqual(urllib.parse.parse_qsl(location.query), [('dismissed-page', '2'), ('dismissed-per_page', '5')])
        self.assertEqual(location.fragment, 'attribution-dismissed-section')
        self.assertEqual(response.context['dismissed_table'].page.number, 2)
        self.assertEqual(len(response.context['dismissed_table'].page.object_list), 1)

    def test_a_table_size_alone_does_not_open_the_dismissed_section(self):
        """IN-04 / UI-SPEC Surface 5: only ``dismissed-page`` or ``dismissed-sort`` opens Dismissed; a
        ``dismissed-per_page`` alone is carried but leaves the section folded."""
        self._dismiss_record()
        response = self.client.get(reverse('campaigns:attribution'), {'dismissed-per_page': '5'})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['dismissed_section_open'])
        self.assertEqual(response.context['return_state_fields'], [('dismissed-per_page', '5')])


class TestAttributionWorklistPager(AttributionViewTestBase):
    """D-15 / 40 round-1 IN-03: each worklist pages at 25 groups and a staff member stays on the
    worklist page they acted from. The pager's links are built from the validated return state, so
    they keep the other worklist's page and the tables' state and drop anything else."""

    def setUp(self):
        self.client.force_login(self.staff_user)
        self.attribution_url = reverse('campaigns:attribution')

    def _make_events(self, count: int) -> list[CalendarEvent]:
        """``count`` High-band orphan events, one group each (two weeks of nights, distinct titles)."""
        return [
            self._make_event(night_offset=index % 14, title=f'[QUEUED] pager event {index}') for index in range(count)
        ]

    def _make_records(self, count: int) -> list[ObservationRecord]:
        return [self._make_record(night_offset=index % 14, observation_id=f'PAGER-{index}') for index in range(count)]

    def _href(self, **state) -> str:
        return f'{self.attribution_url}?{urllib.parse.urlencode(state)}'

    def test_the_pager_context_is_built_from_the_validated_state(self):
        """26 event groups make two pages. Page 1 has no Previous link and a Next link that keeps
        every validated key, swaps in ``event_page=2`` and drops the junk key."""
        self._make_events(26)
        response = self.client.get(
            self.attribution_url,
            {
                'band': 'high',
                'record_page': '3',
                'dismissed-sort': '-dismissed_at',
                'confirmed-per_page': '5',
                'x': '1',
            },
        )
        self.assertEqual(response.status_code, 200)
        pager = response.context['event_pager']
        self.assertEqual((pager['number'], pager['num_pages']), (1, 2))
        self.assertIsNone(pager['prev_href'])
        expected = {
            'band': 'high',
            'event_page': '2',
            'record_page': '3',
            'dismissed-sort': '-dismissed_at',
            'confirmed-per_page': '5',
        }
        self.assertEqual(pager['next_href'], self._href(**expected))
        self.assertNotIn('#', pager['next_href'])
        self.assertIsNone(response.context['record_pager'])

    def test_page_two_links_back_to_page_one_and_has_no_next(self):
        self._make_events(26)
        response = self.client.get(self.attribution_url, {'event_page': '2'})
        pager = response.context['event_pager']
        self.assertEqual((pager['number'], pager['num_pages']), (2, 2))
        self.assertEqual(pager['prev_href'], self._href(event_page='1'))
        self.assertIsNone(pager['next_href'])
        self.assertEqual(len(response.context['event_groups'].object_list), 1)

    def test_one_page_renders_no_pager(self):
        self._make_events(1)
        self._make_records(1)
        response = self.client.get(self.attribution_url)
        self.assertIsNone(response.context['event_pager'])
        self.assertIsNone(response.context['record_pager'])
        content = response.content.decode()
        self.assertNotIn('Calendar events pages', content)
        self.assertNotIn('Observation records pages', content)

    def test_paging_one_worklist_keeps_the_other_worklists_page(self):
        """D-15: on events page 2, the records pager's Next keeps ``event_page=2``; the events pager's
        Previous keeps ``record_page``."""
        self._make_events(26)
        self._make_records(26)
        response = self.client.get(self.attribution_url, {'event_page': '2', 'record_page': '1'})
        self.assertEqual(response.context['record_pager']['next_href'], self._href(event_page='2', record_page='2'))
        self.assertEqual(response.context['event_pager']['prev_href'], self._href(event_page='1', record_page='1'))

    def test_an_out_of_range_or_tampered_worklist_page_renders_a_real_page(self):
        """UI E7 error: ``event_page=99`` renders the last page with rows; a tampered value renders page
        1 and never reaches a pager link."""
        self._make_events(26)
        response = self.client.get(self.attribution_url, {'event_page': '99'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['event_groups'].number, 2)
        self.assertEqual(len(response.context['event_groups'].object_list), 1)
        for tampered in ('abc', '0', '1234567', '<script>'):
            with self.subTest(event_page=tampered):
                response = self.client.get(self.attribution_url, {'event_page': tampered})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context['event_groups'].number, 1)
                self.assertEqual(response.context['event_pager']['next_href'], self._href(event_page='2'))
                self.assertNotIn(('event_page', tampered), response.context['return_state_fields'])

    def test_a_confirm_from_worklist_page_two_returns_to_page_two(self):
        """D-15: the per-candidate form on events page 2 posts ``event_page=2`` and the redirect keeps it."""
        events = self._make_events(27)
        page = self.client.get(self.attribution_url, {'event_page': '2'})
        self.assertIn(('event_page', '2'), page.context['return_state_fields'])
        orphan = page.context['event_groups'].object_list[0].orphan
        self.assertIn(orphan, events)

        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'confirm',
                'kind': 'event',
                'orphan_pk': orphan.pk,
                'run_pk': self.campaign_run.pk,
                'event_page': '2',
            },
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.redirect_chain[-1][0], self._href(event_page='2'))
        self.assertEqual(response.context['event_groups'].number, 2)
        self.assertEqual(CalendarEventMeta.objects.get(event=orphan).run, self.campaign_run)


class TestAttributionTableQueryValues(AttributionViewTestBase):
    """GC-03 (WR-01, 41.1-15): the Dismissed and Confirmed tables read only sanitised page, size and sort
    values, so a hand-edited or stale link renders a page instead of a server error, and each table and
    its hidden return-state fields agree on the page size."""

    def setUp(self):
        self.client.force_login(self.staff_user)
        self.attribution_url = reverse('campaigns:attribution')
        ObservationRecordDismissal.objects.create(
            observation_record=self._make_record(observation_id='GC03-DISMISSED'),
            run=self.campaign_run,
            dismissed_by=self.staff_user,
            dismissed_at=timezone.now(),
            reason='Wrong night',
        )
        CampaignRunObservation.objects.create(
            run=self.campaign_run,
            observation_record=self._make_record(night_offset=1, observation_id='GC03-CONFIRMED'),
            confirmed_by=self.staff_user,
            confirmed_at=timezone.now(),
        )

    def test_negative_dismissed_page_size_renders_the_default_page_size(self):
        response = self.client.get(self.attribution_url, {'dismissed-per_page': '-1'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['dismissed_table'].paginator.per_page, DEFAULT_TABLE_PER_PAGE)

    def test_negative_and_zero_confirmed_page_sizes_render(self):
        for value in ('-1', '0'):
            with self.subTest(value=value):
                response = self.client.get(self.attribution_url, {'confirmed-per_page': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context['confirmed_table'].paginator.per_page, DEFAULT_TABLE_PER_PAGE)

    def test_zero_dismissed_page_size_renders(self):
        response = self.client.get(self.attribution_url, {'dismissed-per_page': '0'})

        self.assertEqual(response.status_code, 200)

    def test_oversized_page_size_is_shown_as_100_in_the_table_and_the_return_state(self):
        response = self.client.get(self.attribution_url, {'dismissed-per_page': '1000'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['dismissed_table'].paginator.per_page, MAX_TABLE_PER_PAGE)
        self.assertIn(('dismissed-per_page', '100'), response.context['return_state_fields'])

    def test_a_usable_page_size_is_left_alone(self):
        response = self.client.get(self.attribution_url, {'confirmed-per_page': '50'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['confirmed_table'].paginator.per_page, 50)
        self.assertIn(('confirmed-per_page', '50'), response.context['return_state_fields'])

    def test_a_negative_page_is_ignored_and_opens_page_one(self):
        response = self.client.get(self.attribution_url, {'dismissed-page': '-3'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['dismissed_table'].page.number, 1)
        self.assertNotIn(('dismissed-page', '-3'), response.context['return_state_fields'])

    def test_an_unusable_sort_is_ignored(self):
        for table_key in ('dismissed-sort', 'confirmed-sort'):
            with self.subTest(table_key=table_key):
                response = self.client.get(self.attribution_url, {table_key: 'Bad;Sort'})
                self.assertEqual(response.status_code, 200)
                self.assertNotIn((table_key, 'Bad;Sort'), response.context['return_state_fields'])

    def test_a_non_canonical_page_size_is_read_as_its_number_by_the_table_and_the_return_state(self):
        """GC-03 / IN-08: '010', '+10', '1_0', ' 10' and full-width '１０' are all 10 on both sides."""
        for value in ('010', '+10', '1_0', ' 10', '\uff11\uff10'):
            with self.subTest(value=value):
                response = self.client.get(self.attribution_url, {'dismissed-per_page': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context['dismissed_table'].paginator.per_page, 10)
                self.assertIn(('dismissed-per_page', '10'), response.context['return_state_fields'])

    def test_a_non_canonical_confirmed_page_size_is_read_as_its_number(self):
        response = self.client.get(self.attribution_url, {'confirmed-per_page': '010'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['confirmed_table'].paginator.per_page, 10)
        self.assertIn(('confirmed-per_page', '10'), response.context['return_state_fields'])

    def test_a_repeated_page_size_uses_its_last_value_on_both_sides(self):
        response = self.client.get(self.attribution_url, {'dismissed-per_page': ['5', '010']})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['dismissed_table'].paginator.per_page, 10)
        self.assertIn(('dismissed-per_page', '10'), response.context['return_state_fields'])

    def test_a_repeated_sort_uses_its_last_value_on_both_sides(self):
        cases = (
            (['reason', '-dismissed_at'], ['-dismissed_at'], ('dismissed-sort', '-dismissed_at')),
            (['Bad;Sort', 'reason'], ['reason'], ('dismissed-sort', 'reason')),
            (['reason', 'Bad;Sort'], [], None),
        )
        for values, expected_order, expected_state in cases:
            with self.subTest(values=values):
                response = self.client.get(self.attribution_url, {'dismissed-sort': values})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([str(o) for o in response.context['dismissed_table'].order_by], expected_order)
                state = response.context['return_state_fields']
                if expected_state is None:
                    self.assertNotIn('dismissed-sort', [key for key, _value in state])
                else:
                    self.assertIn(expected_state, state)

    def test_an_empty_or_non_numeric_page_size_is_dropped_from_the_table_and_the_return_state(self):
        for value in ('', 'abc', '10.0'):
            with self.subTest(value=value):
                response = self.client.get(self.attribution_url, {'dismissed-per_page': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context['dismissed_table'].paginator.per_page, DEFAULT_TABLE_PER_PAGE)
                self.assertNotIn('dismissed-per_page', [key for key, _value in response.context['return_state_fields']])

    def test_the_page_size_bounds(self):
        for value, expected in (('1', 1), ('100', 100), ('101', 100), ('1000', 100), ('0', 25), ('-0', 25), ('-1', 25)):
            with self.subTest(value=value):
                response = self.client.get(self.attribution_url, {'dismissed-per_page': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.context['dismissed_table'].paginator.per_page, expected)
                self.assertIn(('dismissed-per_page', str(expected)), response.context['return_state_fields'])


class TestSanitisedTableQueryCanonicalValues(SimpleTestCase):
    """GC-03 / IN-08 (41.1-19): after ``sanitised_table_query()`` each table's page, size and sort key holds
    at most one value, the last, and a page size is plain ASCII digits; nothing else is touched."""

    KEYS = [('d-page', 'd-per_page', 'd-sort')]

    def _sanitise(self, query_string):
        return sanitised_table_query(QueryDict(query_string), self.KEYS)

    def test_a_leading_zero_page_size_is_written_back_as_plain_digits(self):
        self.assertEqual(self._sanitise('d-per_page=010').getlist('d-per_page'), ['10'])

    def test_a_repeated_page_keeps_its_last_value(self):
        self.assertEqual(self._sanitise('d-page=2&d-page=3').getlist('d-page'), ['3'])

    def test_a_repeated_sort_keeps_its_last_value(self):
        self.assertEqual(self._sanitise('d-sort=a&d-sort=-b').getlist('d-sort'), ['-b'])

    def test_a_repeated_sort_ending_in_an_unusable_value_is_removed(self):
        self.assertEqual(self._sanitise('d-sort=a&d-sort=Bad;Sort').getlist('d-sort'), [])

    def test_other_keys_are_left_untouched(self):
        sanitised = self._sanitise('band=high&other=x&event_page=2&record_page=3&e-per_page=010&d-per_page=7')
        self.assertEqual(sanitised.getlist('band'), ['high'])
        self.assertEqual(sanitised.getlist('other'), ['x'])
        self.assertEqual(sanitised.getlist('event_page'), ['2'])
        self.assertEqual(sanitised.getlist('record_page'), ['3'])
        self.assertEqual(sanitised.getlist('e-per_page'), ['010'])
        self.assertEqual(sanitised.getlist('d-per_page'), ['7'])

    def test_a_query_with_no_table_keys_is_returned_unchanged(self):
        query = QueryDict('band=high&other=x')
        self.assertEqual(dict(sanitised_table_query(query, self.KEYS).lists()), dict(query.lists()))

    def test_the_input_is_not_modified(self):
        query = QueryDict('d-per_page=010&d-sort=a&d-sort=-b&d-page=2&d-page=3')
        before = dict(query.lists())
        sanitised_table_query(query, self.KEYS)
        self.assertEqual(dict(query.lists()), before)

    def test_a_second_pass_changes_nothing(self):
        once = self._sanitise('d-per_page=%EF%BC%91%EF%BC%90&d-sort=a&d-sort=-b&d-page=2&d-page=3&d-per_page=1_0')
        twice = sanitised_table_query(once, self.KEYS)
        self.assertEqual(dict(twice.lists()), dict(once.lists()))
        self.assertEqual(once.getlist('d-per_page'), ['10'])


class TestRecordWorklistTelescopeToken(AttributionViewTestBase):
    """WR-06 (41.1-19; FIX-12): the staff page's record worklist scores a record with its own telescope
    token, so an ``LSC-1m0`` record shows the site-level Telescope evidence against a run at a listed LSC
    1m0 telescope and the mismatch against a run at a CPT 1m0 telescope. Obscodes come from the table."""

    def test_the_record_worklist_shows_the_site_tier_evidence_of_the_records_own_token(self):
        lsc_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])
        cpt_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('cpt', '1m0')])
        lsc_site = Observatory.objects.create(obscode=lsc_obscodes[0], name='LSC 1m first', short_name='LSC')
        cpt_site = Observatory.objects.create(obscode=cpt_obscodes[0], name='CPT 1m first', short_name='CPT')
        runs = {
            name: CampaignRun.objects.create(
                campaign=self.campaign,
                telescope_instrument=f'{name} 1m0 SINISTRO',
                telescope_class='1m0',
                window_start=date(2026, 9, 1),
                window_end=date(2026, 9, 2),
                site=site,
            )
            for name, site in (('LSC', lsc_site), ('CPT', cpt_site))
        }
        record = self._make_record(
            observation_id='WR06-PAGE',
            parameters={
                'proposal': 'TEST',
                'instrument_type': '1M0-SCICAM-SINISTRO',
                'request_site': 'lsc',
                'start': datetime(2026, 9, 1, 22, 0).isoformat(),
                'end': datetime(2026, 9, 2, 6, 0).isoformat(),
            },
        )
        self.assertEqual(CalendarEventMeta.objects.get(observation_record=record).event.telescope, 'LSC-1m0')
        listing = ', '.join(lsc_obscodes)
        site_evidence = (
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {listing}, "
            f"which include the run's site obscode {lsc_obscodes[0]}"
        )
        none_evidence = (
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {listing}, "
            f"none of which is the run's site obscode {cpt_obscodes[0]} (listed for 'cpt' 1m0)"
        )

        self.client.force_login(self.staff_user)
        response = self.client.get(reverse('campaigns:attribution'))

        self.assertEqual(response.status_code, 200)
        group = next(g for g in response.context['record_groups'] if g.orphan.pk == record.pk)
        by_run = {c.run.pk: c for c in group.candidates}
        self.assertEqual(by_run[runs['LSC'].pk].telescope_evidence, site_evidence)
        self.assertEqual(by_run[runs['CPT'].pk].telescope_evidence, none_evidence)
        self.assertContains(response, escape(site_evidence))


class TestSiteMismatchBulkConfirm(AttributionViewTestBase):
    """41.1-21 (WR-02 decision (a); FIX-12): a sole High candidate whose Telescope fact is a site mismatch is
    listed with its High badge but offered no bulk-confirm checkbox, the server refuses it in a bulk POST,
    and a single Confirm still writes the link. 41.1-25 (WR-07 option (b)): a sole High whose instrument is a
    different camera at a matching site (instrument similarity 0.50) is withheld the same way. The class has a
    campaign and target of its own, so the base E10 July run is never eligible. Obscodes come from
    ``LCO_SITE_CLASS_OBSCODES``."""

    INSTRUMENT = '1M0-SCICAM-SINISTRO'
    GATE_REFUSAL = 'Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time.'

    @classmethod
    def setUpTestData(cls) -> None:
        super().setUpTestData()
        cls.mm_campaign = TargetList.objects.create(name='WR-02 mismatch campaign')
        cls.mm_target = NonSiderealTargetFactory.create()
        cls.mm_campaign.targets.add(cls.mm_target)
        cls.lsc_site = Observatory.objects.create(
            obscode=sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])[0], name='LSC 1m first', short_name='LSC'
        )
        cls.cpt_site = Observatory.objects.create(
            obscode=sorted(LCO_SITE_CLASS_OBSCODES[('cpt', '1m0')])[0], name='CPT 1m first', short_name='CPT'
        )

    def setUp(self):
        self.client.force_login(self.staff_user)

    def _mm_run(self, site):
        """A run in this class's campaign that fully overlaps 2026-09-01..02 and matches the instrument."""
        widen = CampaignRun.objects.filter(campaign=self.mm_campaign).count()
        return CampaignRun.objects.create(
            campaign=self.mm_campaign,
            telescope_instrument=self.INSTRUMENT,
            telescope_class='1m0',
            window_start=date(2026, 9, 1) - timedelta(days=widen),
            window_end=date(2026, 9, 2) + timedelta(days=widen),
            site=site,
        )

    def _mm_record(self, observation_id='WR02-VIEW', target=None, instrument=None):
        """A queued LCO record restricted to lsc; bulk_create draws no calendar event for it."""
        record = ObservationRecord(
            target=self.mm_target if target is None else target,
            user=self.record_owner,
            facility='LCO',
            observation_id=observation_id,
            status='PENDING',
            parameters={
                'proposal': 'TEST',
                'instrument_type': instrument or self.INSTRUMENT,
                'request_site': 'lsc',
                'start': datetime(2026, 9, 1, 22, 0).isoformat(),
                'end': datetime(2026, 9, 2, 6, 0).isoformat(),
            },
        )
        ObservationRecord.objects.bulk_create([record])
        return ObservationRecord.objects.get(observation_id=observation_id)

    def _mm_event(self):
        return self._make_event(
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-1m0',
            instrument=self.INSTRUMENT,
            target_list=self.mm_campaign,
        )

    def _second_campaign_run(self, name, site):
        """A second campaign (own target and list) whose only run sits at ``site``; returns (target, run)."""
        campaign = TargetList.objects.create(name=name)
        target = NonSiderealTargetFactory.create()
        campaign.targets.add(target)
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument=self.INSTRUMENT,
            telescope_class='1m0',
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 2),
            site=site,
        )
        return target, run

    def _page(self):
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        return response

    def _row(self, response, run_pk):
        content = response.content.decode()
        match = re.search(rf'<tr class="[^"]*" data-candidate-run="{run_pk}">.*?</tr>', content, re.DOTALL)
        self.assertIsNotNone(match, f'no row for run {run_pk}')
        return match.group(0)

    def _bulk_post(self, kind, orphan_pk, run_pk):
        return self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm_selected', 'candidate_ids': [f'{kind}:{orphan_pk}:{run_pk}']},
        )

    def _linked(self, record, run):
        return CampaignRunObservation.objects.filter(observation_record=record, run=run).exists()

    def test_a_site_mismatched_sole_high_has_no_checkbox_and_a_refused_bulk_post(self):
        cpt_run = self._mm_run(self.cpt_site)
        record = self._mm_record()

        response = self._page()
        self.assertNotContains(response, f'value="record:{record.pk}:{cpt_run.pk}"')
        row = self._row(response, cpt_run.pk)
        self.assertIn('badge text-bg-success">High', row)
        self.assertNotIn('type="checkbox"', row)

        bulk = self._bulk_post('record', record.pk, cpt_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(self._linked(record, cpt_run))
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

    def test_a_site_mismatched_sole_high_is_still_confirmable_one_at_a_time(self):
        cpt_run = self._mm_run(self.cpt_site)
        record = self._mm_record()

        single = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': cpt_run.pk},
        )
        self.assertEqual(single.status_code, 302)
        self.assertTrue(self._linked(record, cpt_run))

    def test_a_sole_high_at_a_matching_site_keeps_its_checkbox_and_bulk_confirms(self):
        lsc_run = self._mm_run(self.lsc_site)
        record = self._mm_record()

        response = self._page()
        self.assertContains(response, f'value="record:{record.pk}:{lsc_run.pk}"')
        self.assertIn('class="attribution-check-target"', self._row(response, lsc_run.pk))

        bulk = self._bulk_post('record', record.pk, lsc_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertTrue(self._linked(record, lsc_run))

    def test_the_server_gate_and_the_display_gate_agree_on_every_fixture(self):
        lsc_run = self._mm_run(self.lsc_site)
        cpt_run = self._mm_run(self.cpt_site)
        record = self._mm_record()
        event_run = self._mm_run(self.observatory)  # E10, listed for ('coj', '2m0')
        event = self._mm_event()

        # IN-01: a group with exactly one matching High candidate, so a True outcome is possible.
        sole_target, sole_run = self._second_campaign_run('WR-02 sole High campaign', self.lsc_site)
        sole_record = self._mm_record('WR02-SOLE', target=sole_target)

        # WR-07: a sole High whose instrument is a different camera at a matching site, a False outcome.
        camera_target, camera_run = self._second_campaign_run('WR-07 different camera campaign', self.lsc_site)
        camera_record = self._mm_record('WR07-PARITY', target=camera_target, instrument='1M0-SCICAM-SOPHIA')

        record_group = next(g for g in campaign_attribution.record_attribution_backlog() if g.orphan.pk == record.pk)
        sole_group = next(g for g in campaign_attribution.record_attribution_backlog() if g.orphan.pk == sole_record.pk)
        camera_group = next(
            g for g in campaign_attribution.record_attribution_backlog() if g.orphan.pk == camera_record.pk
        )
        event_group = next(g for g in event_attribution_backlog() if g.orphan.pk == event.pk)
        outcomes = []
        for kind, orphan, group, runs in (
            ('record', record, record_group, (lsc_run, cpt_run, event_run)),
            ('event', event, event_group, (lsc_run, cpt_run, event_run)),
            ('record', sole_record, sole_group, (sole_run,)),
            ('record', camera_record, camera_group, (camera_run,)),
        ):
            for run in runs:
                with self.subTest(kind=kind, run=run.pk):
                    outcome = _is_sole_high_candidate(kind, orphan.pk, run.pk)
                    outcomes.append(outcome)
                    self.assertEqual(outcome, group.sole_high_candidate_pk == run.pk)
        self.assertIn(True, outcomes)

    def test_a_site_mismatched_sole_high_event_gets_no_checkbox_or_bulk_confirm(self):
        e10_run = self._mm_run(self.observatory)
        event = self._mm_event()

        candidate = candidates_for_event(event)[0]
        self.assertEqual(candidate.band, campaign_attribution.BAND_HIGH)
        self.assertTrue(candidate.site_mismatch)
        self.assertNotContains(self._page(), f'value="event:{event.pk}:{e10_run.pk}"')
        self.assertFalse(_is_sole_high_candidate('event', event.pk, e10_run.pk))

        bulk = self._bulk_post('event', event.pk, e10_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

    def test_a_different_camera_sole_high_record_has_no_checkbox_and_a_refused_bulk_post(self):
        """WR-07 option (b) (UAT G-41.1-1): SOPHIA against a SINISTRO run at the matching site is High 0.82 but
        its instrument similarity is only the family-only 0.50, so it gets no checkbox and a bulk POST is refused."""
        lsc_run = self._mm_run(self.lsc_site)
        record = self._mm_record('WR07-SOPHIA', instrument='1M0-SCICAM-SOPHIA')

        candidate = candidates_for_record(record)[0]
        self.assertEqual(candidate.band, campaign_attribution.BAND_HIGH)
        self.assertEqual(candidate.score, 0.82)
        self.assertFalse(candidate.site_mismatch)

        response = self._page()
        self.assertNotContains(response, f'value="record:{record.pk}:{lsc_run.pk}"')
        row = self._row(response, lsc_run.pk)
        self.assertIn('badge text-bg-success">High', row)
        self.assertNotIn('type="checkbox"', row)
        self.assertFalse(_is_sole_high_candidate('record', record.pk, lsc_run.pk))

        bulk = self._bulk_post('record', record.pk, lsc_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(self._linked(record, lsc_run))
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

    def test_a_different_camera_sole_high_record_is_still_confirmable_one_at_a_time(self):
        """The single Confirm checks only that the pair is offered, so it still writes the link."""
        lsc_run = self._mm_run(self.lsc_site)
        record = self._mm_record('WR07-SINGLE', instrument='1M0-SCICAM-SOPHIA')

        single = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': record.pk, 'run_pk': lsc_run.pk},
        )
        self.assertEqual(single.status_code, 302)
        self.assertTrue(self._linked(record, lsc_run))
        self.assertIn('Attribution confirmed.', self._message_strings(single))

    def test_a_different_camera_sole_high_event_gets_no_checkbox_or_bulk_confirm(self):
        lsc_run = self._mm_run(self.lsc_site)
        event = self._make_event(
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope='LSC-1m0',
            instrument='1M0-SCICAM-SOPHIA',
            target_list=self.mm_campaign,
        )

        candidate = candidates_for_event(event)[0]
        self.assertEqual(candidate.band, campaign_attribution.BAND_HIGH)
        self.assertEqual(candidate.score, 0.82)
        response = self._page()
        self.assertNotContains(response, f'value="event:{event.pk}:{lsc_run.pk}"')
        self.assertIn('badge text-bg-success">High', self._row(response, lsc_run.pk))
        self.assertFalse(_is_sole_high_candidate('event', event.pk, lsc_run.pk))

        bulk = self._bulk_post('event', event.pk, lsc_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(CalendarEventMeta.objects.filter(event=event, run__isnull=False).exists())
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

        single = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'event', 'orphan_pk': event.pk, 'run_pk': lsc_run.pk},
        )
        self.assertEqual(single.status_code, 302)
        self.assertTrue(CalendarEventMeta.objects.filter(event=event, run=lsc_run).exists())

    def test_a_run_whose_instrument_changed_after_the_render_is_refused_at_post_time(self):
        """Edge FIX-12 concurrency (WR-07): the POST re-scores from the database, nothing is cached."""
        lsc_run = self._mm_run(self.lsc_site)
        record = self._mm_record('WR07-MOVED')
        self.assertContains(self._page(), f'value="record:{record.pk}:{lsc_run.pk}"')

        CampaignRun.objects.filter(pk=lsc_run.pk).update(telescope_instrument='1M0-SCICAM-SOPHIA')

        bulk = self._bulk_post('record', record.pk, lsc_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(self._linked(record, lsc_run))
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

    def test_an_observed_telescope_mismatch_sole_high_keeps_its_checkbox_by_the_step_2_scope(self):
        """WR-02 developer decision keep-step-2 (2026-10-15, 41.1-WR02-SCOPE-DECISION.md): the checkbox gate covers
        only step 2's site mismatch (an LCO ``<SITE>-<class>`` token against a run at another listed LCO
        telescope). An ``FTN`` observation (F65) against a sole run at E10, both ``2M0-SCICAM-MUSCAT``, is a
        definite telescope mismatch of another kind: it is High at 0.75, keeps its checkbox and bulk-confirms.
        A later widening of the gate is a deliberate change that turns this test red."""
        e10_run = CampaignRun.objects.create(
            campaign=self.mm_campaign,
            telescope_instrument='2M0-SCICAM-MUSCAT',
            telescope_class='2m0',
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 2),
            site=self.observatory,
        )
        event = self._make_event(
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope='FTN',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=self.mm_campaign,
        )

        candidate = candidates_for_event(event)[0]
        self.assertEqual(candidate.run.pk, e10_run.pk)
        self.assertEqual(candidate.band, campaign_attribution.BAND_HIGH)
        self.assertEqual(candidate.score, 0.75)
        self.assertFalse(candidate.site_mismatch)

        response = self._page()
        self.assertContains(response, f'value="event:{event.pk}:{e10_run.pk}"')
        self.assertIn('class="attribution-check-target"', self._row(response, e10_run.pk))
        self.assertTrue(_is_sole_high_candidate('event', event.pk, e10_run.pk))

        bulk = self._bulk_post('event', event.pk, e10_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertTrue(CalendarEventMeta.objects.filter(event=event, run=e10_run).exists())
        self.assertIn('1 candidates confirmed.', self._message_strings(bulk))

    def test_a_run_moved_to_another_telescope_after_the_render_is_refused_at_post_time(self):
        """Edge FIX-12 concurrency (WR-02): the POST re-scores from the database, nothing is cached."""
        lsc_run = self._mm_run(self.lsc_site)
        record = self._mm_record()
        self.assertContains(self._page(), f'value="record:{record.pk}:{lsc_run.pk}"')

        CampaignRun.objects.filter(pk=lsc_run.pk).update(site=self.cpt_site)

        bulk = self._bulk_post('record', record.pk, lsc_run.pk)
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(self._linked(record, lsc_run))
        self.assertIn(self.GATE_REFUSAL, self._message_strings(bulk))

    def test_a_bulk_post_with_a_claimed_and_a_refused_pair_shows_both_messages(self):
        """IN-03: a gate refusal and a pair no longer offered are told apart in one POST."""
        refused_run = self._mm_run(self.cpt_site)  # a site-mismatched sole High: offered, refused by the gate
        refused_record = self._mm_record('WR02-REFUSED')
        claimed_target, claimed_run = self._second_campaign_run('WR-02 claimed campaign', self.lsc_site)
        claimed_record = self._mm_record('WR02-CLAIMED', target=claimed_target)

        single = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm', 'kind': 'record', 'orphan_pk': claimed_record.pk, 'run_pk': claimed_run.pk},
        )
        self.assertEqual(single.status_code, 302)
        self.assertTrue(self._linked(claimed_record, claimed_run))

        bulk = self.client.post(
            reverse('campaigns:attribution_decide'),
            {
                'action': 'confirm_selected',
                'candidate_ids': [
                    f'record:{refused_record.pk}:{refused_run.pk}',
                    f'record:{claimed_record.pk}:{claimed_run.pk}',
                ],
            },
        )
        self.assertEqual(bulk.status_code, 302)
        self.assertFalse(self._linked(refused_record, refused_run))
        self.assertEqual(CampaignRunObservation.objects.filter(observation_record=claimed_record).count(), 1)
        messages_shown = self._message_strings(bulk)
        self.assertIn(self.GATE_REFUSAL, messages_shown)
        self.assertIn('This candidate was already confirmed or dismissed by someone else.', messages_shown)
