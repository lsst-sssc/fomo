"""Every stage, every marker, no churn -- the observation projector's full behaviour
(D-01..D-13, PROJ-01/PROJ-02/PROJ-03/PROJ-05/PROJ-06). Migrates the behaviours the retired
LCO/SOAR sync command's 38-test module covered (no-churn assertions, per-facility dispatch,
failure-marker priority, successful-terminal-state-never-bannered) as projector-native tests,
not a structural copy.

Uses ``tom_targets.tests.factories.NonSiderealTargetFactory`` for every target fixture --
FOMO is exclusively a Solar System TOM, so a sidereal fixture would misrepresent what this
code handles (CLAUDE.md convention).
"""

from datetime import datetime, timedelta
from datetime import timezone as dt_timezone

from django.contrib.auth.models import User
from django.test import TestCase
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationGroup, ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import observation_projector as op
from solsys_code.calendar_utils import insert_or_create_calendar_event
from solsys_code.models import CalendarEventMeta, CampaignRun


class _ObservationProjectorTestBase(TestCase):
    """Shared fixture: one NonSiderealTargetFactory target and a record-builder helper."""

    @classmethod
    def setUpTestData(cls) -> None:
        cls.target = NonSiderealTargetFactory.create()

    def setUp(self) -> None:
        op.reset_facility_cache()

    def _make_record(
        self,
        observation_id: str,
        status: str = 'PENDING',
        scheduled_start: datetime | None = None,
        scheduled_end: datetime | None = None,
        facility: str = 'LCO',
        proposal: str = 'TESTPROP',
        start: str | None = '2026-09-01T00:00:00',
        end: str | None = '2026-09-02T00:00:00',
        instrument_type: str = '2M0-SCICAM-MUSCAT',
        extra_params: dict | None = None,
    ) -> ObservationRecord:
        """Create an ObservationRecord fixture sharing the class-level target."""
        params: dict = {'proposal': proposal, 'instrument_type': instrument_type}
        if start is not None:
            params['start'] = start
        if end is not None:
            params['end'] = end
        params.update(extra_params or {})
        return ObservationRecord.objects.create(
            target=self.target,
            facility=facility,
            observation_id=observation_id,
            status=status,
            scheduled_start=scheduled_start,
            scheduled_end=scheduled_end,
            parameters=params,
        )


class TestFacilityForOrNone(_ObservationProjectorTestBase):
    """CR-03 (37-REVIEW.md): facility_for_or_none() must never raise, even though
    facility_for() itself raises ImportError for a facility name absent from
    TOM_FACILITY_CLASSES."""

    def test_configured_facility_returns_the_same_instance_as_facility_for(self) -> None:
        record = self._make_record('facilityfor-configured', facility='LCO')
        self.assertIs(op.facility_for_or_none(record), op.facility_for(record))

    def test_unconfigured_facility_returns_none_not_raise(self) -> None:
        record = self._make_record('facilityfor-unconfigured', facility='NOT_A_CONFIGURED_FACILITY')
        self.assertIsNone(op.facility_for_or_none(record))


class TestStageFor(_ObservationProjectorTestBase):
    """stage_for() classifies a record's lifecycle stage from its own fields alone."""

    def test_queued_stage(self) -> None:
        record = self._make_record('stagefor-queued', status='PENDING')
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'queued')

    def test_placed_stage(self) -> None:
        record = self._make_record(
            'stagefor-placed',
            status='PENDING',
            scheduled_start=datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc),
        )
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'placed')

    def test_observed_stage(self) -> None:
        record = self._make_record(
            'stagefor-observed',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc),
        )
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'observed')

    def test_completed_no_block_stage(self) -> None:
        record = self._make_record('stagefor-completed-no-block', status='COMPLETED')
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'completed-no-block')

    def test_terminal_negative_stage(self) -> None:
        record = self._make_record('stagefor-terminal-negative', status='WINDOW_EXPIRED')
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'terminal-negative')

    def test_inconsistent_stage(self) -> None:
        record = self._make_record(
            'stagefor-inconsistent',
            status='PENDING',
            scheduled_start=datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
            scheduled_end=None,
        )
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'inconsistent')

    def test_cancelled_unplaced_stage(self) -> None:
        record = self._make_record('stagefor-cancelled-unplaced', status='CANCELED')
        facility = op.facility_for(record)
        self.assertEqual(op.stage_for(record, facility), 'cancelled-unplaced')

    def test_cancelled_boundary_both_times_neither_or_one(self) -> None:
        """FIX-14 boundary: CANCELED with both stored times is terminal-negative, with
        neither is cancelled-unplaced, with exactly one is inconsistent (the half-set test
        runs first)."""
        block_start = datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc)
        cases = [
            ('boundary-both', block_start, block_end, 'terminal-negative'),
            ('boundary-neither', None, None, 'cancelled-unplaced'),
            ('boundary-start-only', block_start, None, 'inconsistent'),
            ('boundary-end-only', None, block_end, 'inconsistent'),
        ]
        for observation_id, start, end, expected in cases:
            with self.subTest(observation_id=observation_id):
                record = self._make_record(observation_id, status='CANCELED', scheduled_start=start, scheduled_end=end)
                self.assertEqual(op.stage_for(record, op.facility_for(record)), expected)

    def test_other_failed_states_without_a_block_stay_terminal_negative(self) -> None:
        for status in ('WINDOW_EXPIRED', 'FAILURE_LIMIT_REACHED', 'NOT_ATTEMPTED'):
            with self.subTest(status=status):
                record = self._make_record(f'stagefor-{status.lower()}', status=status)
                self.assertEqual(op.stage_for(record, op.facility_for(record)), 'terminal-negative')


class TestTitleAndToken(_ObservationProjectorTestBase):
    """title_for()/telescope_token(): the D-01 marker+token form and PROJ-06's cell budget."""

    def test_soar_token_is_soar_regardless_of_instrument_string(self) -> None:
        """FIX-12 (A3): a SOAR record keeps the single-site label, never 'LCO-4m0'."""
        record = self._make_record('title-soar-token', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(fields['telescope'], 'SOAR')
        self.assertTrue(fields['title'].startswith('[Q] SOAR '))

    def test_telescope_field_equals_title_token_for_every_stage(self) -> None:
        cases = [
            ('token-queued', {'status': 'PENDING'}),
            (
                'token-placed',
                {
                    'status': 'PENDING',
                    'scheduled_start': datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
                    'scheduled_end': datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc),
                },
            ),
            ('token-completed-no-block', {'status': 'COMPLETED'}),
            ('token-terminal-negative', {'status': 'WINDOW_EXPIRED'}),
        ]
        for observation_id, kwargs in cases:
            with self.subTest(observation_id=observation_id):
                record = self._make_record(observation_id, **kwargs)
                facility = op.facility_for(record)
                fields, _stage = op.event_fields_for(record, facility)
                self.assertIn(fields['telescope'], fields['title'])
                self.assertEqual(fields['telescope'], 'LCO-2m0')

    def test_instrument_field_equals_extracted_instrument_not_the_aperture_label(self) -> None:
        record = self._make_record('token-instrument', instrument_type='2M0-SCICAM-MUSCAT')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(fields['instrument'], '2M0-SCICAM-MUSCAT')
        self.assertNotEqual(fields['instrument'], fields['telescope'])

    def test_marker_and_token_within_first_16_characters(self) -> None:
        cases = [
            ('cell-queued', {'status': 'PENDING'}, '[Q]', '2m0'),
            (
                'cell-placed',
                {
                    'status': 'PENDING',
                    'scheduled_start': datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
                    'scheduled_end': datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc),
                },
                '[S]',
                '2m0',
            ),
            (
                'cell-observed',
                {
                    'status': 'COMPLETED',
                    'scheduled_start': datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
                    'scheduled_end': datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc),
                },
                '[O]',
                '2m0',
            ),
            ('cell-completed-no-block', {'status': 'COMPLETED'}, '[O]', '2m0'),
            ('cell-window-expired', {'status': 'WINDOW_EXPIRED'}, '[X]', '2m0'),
            ('cell-canceled', {'status': 'CANCELED'}, '[C]', '2m0'),
            ('cell-failure-limit', {'status': 'FAILURE_LIMIT_REACHED'}, '[F]', '2m0'),
            ('cell-not-attempted', {'status': 'NOT_ATTEMPTED'}, '[F]', '2m0'),
            (
                'cell-inconsistent',
                {
                    'status': 'PENDING',
                    'scheduled_start': datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc),
                    'scheduled_end': None,
                },
                '[?]',
                '2m0',
            ),
        ]
        for observation_id, kwargs, marker, token in cases:
            with self.subTest(observation_id=observation_id):
                record = self._make_record(observation_id, **kwargs)
                facility = op.facility_for(record)
                fields, _stage = op.event_fields_for(record, facility)
                head = fields['title'][:16]
                self.assertIn(marker, head)
                self.assertIn(token, head)


class TestPartObservedTitle(_ObservationProjectorTestBase):
    """FIX-15: ``[o]`` for a window-expired record whose stored ``took_data`` is True, ``[X]`` otherwise."""

    START = datetime(2026, 9, 1, 1, 0, tzinfo=dt_timezone.utc)
    END = datetime(2026, 9, 1, 1, 19, tzinfo=dt_timezone.utc)

    def _title(self, record: ObservationRecord) -> str:
        facility = op.facility_for(record)
        stage = op.stage_for(record, facility)
        token = op.telescope_token(record, stage, 'MUSCAT')
        return op.title_for(record, stage, token, record.target.name, facility)

    def test_an_expired_record_whose_block_took_data_is_part_observed(self) -> None:
        record = self._make_record(
            'po-took-data',
            status='WINDOW_EXPIRED',
            scheduled_start=self.START,
            scheduled_end=self.END,
            extra_params={'took_data': True},
        )
        self.assertTrue(self._title(record).startswith('[o] '))
        fields, _stage = op.event_fields_for(record, op.facility_for(record))
        self.assertTrue(fields['title'].startswith('[o] '))

    def test_an_expired_record_holding_a_leftover_pending_block_keeps_x(self) -> None:
        record = self._make_record(
            'po-leftover-pending',
            status='WINDOW_EXPIRED',
            scheduled_start=self.START,
            scheduled_end=self.END,
            extra_params={'took_data': False},
        )
        self.assertTrue(self._title(record).startswith('[X] '))

    def test_an_expired_record_never_scheduled_keeps_x(self) -> None:
        record = self._make_record('po-never-scheduled', status='WINDOW_EXPIRED')
        self.assertTrue(self._title(record).startswith('[X] '))

    def test_an_expired_record_with_no_took_data_key_keeps_x(self) -> None:
        record = self._make_record(
            'po-no-key', status='WINDOW_EXPIRED', scheduled_start=self.START, scheduled_end=self.END
        )
        self.assertTrue(self._title(record).startswith('[X] '))

    def test_took_data_on_a_non_expired_record_changes_nothing(self) -> None:
        record = self._make_record('po-cancelled', status='CANCELED', extra_params={'took_data': True})
        self.assertTrue(self._title(record).startswith('[C] '))


class TestEventFieldsFor(_ObservationProjectorTestBase):
    """event_fields_for(): the D-10..D-13 span/marker rules for every stage."""

    def test_queued_spans_request_window_and_titles_q(self) -> None:
        record = self._make_record(
            'fields-queued', status='PENDING', start='2026-09-01T00:00:00', end='2026-09-02T00:00:00'
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'queued')
        self.assertEqual(fields['start_time'], datetime(2026, 9, 1, 0, 0, tzinfo=dt_timezone.utc))
        self.assertEqual(fields['end_time'], datetime(2026, 9, 2, 0, 0, tzinfo=dt_timezone.utc))
        self.assertTrue(fields['title'].startswith('[Q] '))

    def test_placed_spans_block_and_titles_s(self) -> None:
        block_start = datetime(2026, 9, 5, 10, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 5, 10, 19, tzinfo=dt_timezone.utc)
        record = self._make_record(
            'fields-placed', status='PENDING', scheduled_start=block_start, scheduled_end=block_end
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'placed')
        self.assertEqual(fields['start_time'], block_start)
        self.assertEqual(fields['end_time'], block_end)
        self.assertTrue(fields['title'].startswith('[S] '))

    def test_observed_with_block_titles_o(self) -> None:
        block_start = datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc)
        record = self._make_record(
            'fields-observed', status='COMPLETED', scheduled_start=block_start, scheduled_end=block_end
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'observed')
        self.assertEqual(fields['start_time'], block_start)
        self.assertEqual(fields['end_time'], block_end)
        self.assertTrue(fields['title'].startswith('[O] '))

    def test_completed_no_block_spans_request_window_and_titles_o_never_q(self) -> None:
        record = self._make_record(
            'fields-completed-no-block',
            status='COMPLETED',
            start='2026-09-01T00:00:00',
            end='2026-09-02T00:00:00',
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'completed-no-block')
        self.assertEqual(fields['start_time'], datetime(2026, 9, 1, 0, 0, tzinfo=dt_timezone.utc))
        self.assertEqual(fields['end_time'], datetime(2026, 9, 2, 0, 0, tzinfo=dt_timezone.utc))
        self.assertTrue(fields['title'].startswith('[O] '))
        self.assertFalse(fields['title'].startswith('[Q] '))

    def test_window_expired_keeps_full_window_and_titles_x(self) -> None:
        record = self._make_record(
            'fields-window-expired',
            status='WINDOW_EXPIRED',
            start='2026-09-01T00:00:00',
            end='2026-09-02T00:00:00',
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'terminal-negative')
        self.assertEqual(fields['start_time'], datetime(2026, 9, 1, 0, 0, tzinfo=dt_timezone.utc))
        self.assertEqual(fields['end_time'], datetime(2026, 9, 2, 0, 0, tzinfo=dt_timezone.utc))
        self.assertTrue(fields['title'].startswith('[X] '))

    def test_canceled_holding_a_block_spans_the_block_and_titles_c(self) -> None:
        """FIX-14: only a CANCELED record that never held a block loses its event; one that
        holds both stored times stays terminal-negative, with its [C] over the stored block."""
        block_start = datetime(2026, 9, 7, 10, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 7, 10, 19, tzinfo=dt_timezone.utc)
        record = self._make_record(
            'fields-canceled', status='CANCELED', scheduled_start=block_start, scheduled_end=block_end
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'terminal-negative')
        self.assertEqual(fields['start_time'], block_start)
        self.assertEqual(fields['end_time'], block_end)
        self.assertTrue(fields['title'].startswith('[C] '))

    def test_failure_limit_reached_keeps_full_window_and_titles_f(self) -> None:
        record = self._make_record('fields-failure-limit', status='FAILURE_LIMIT_REACHED')
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'terminal-negative')
        self.assertTrue(fields['title'].startswith('[F] '))

    def test_not_attempted_keeps_full_window_and_titles_f(self) -> None:
        record = self._make_record('fields-not-attempted', status='NOT_ATTEMPTED')
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'terminal-negative')
        self.assertTrue(fields['title'].startswith('[F] '))

    def test_failure_marker_wins_over_stage_marker_when_block_is_placed(self) -> None:
        block_start = datetime(2026, 9, 7, 10, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 7, 10, 19, tzinfo=dt_timezone.utc)
        record = self._make_record(
            'fields-failure-with-block',
            status='WINDOW_EXPIRED',
            scheduled_start=block_start,
            scheduled_end=block_end,
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'terminal-negative')
        self.assertEqual(fields['start_time'], block_start)
        self.assertEqual(fields['end_time'], block_end)
        self.assertTrue(fields['title'].startswith('[X] '))

    def test_half_set_schedule_projects_as_question_mark_and_does_not_raise(self) -> None:
        record = self._make_record(
            'fields-inconsistent',
            status='PENDING',
            scheduled_start=datetime(2026, 9, 8, 1, 0, tzinfo=dt_timezone.utc),
            scheduled_end=None,
            start='2026-09-08T00:00:00',
            end='2026-09-09T00:00:00',
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'inconsistent')
        self.assertEqual(fields['start_time'], datetime(2026, 9, 8, 0, 0, tzinfo=dt_timezone.utc))
        self.assertEqual(fields['end_time'], datetime(2026, 9, 9, 0, 0, tzinfo=dt_timezone.utc))
        self.assertTrue(fields['title'].startswith('[?] '))


class TestProjectRecordWrites(_ObservationProjectorTestBase):
    """project_record(): the create/update/unchanged/unprojectable write contract."""

    def test_missing_window_is_unprojectable_and_writes_no_event(self) -> None:
        record = self._make_record('writes-missing-window', status='PENDING', start=None, end=None)
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        CalendarEvent.objects.filter(url=url).delete()

        action, _reason = op.project_record(record)

        self.assertEqual(action, 'unprojectable')
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())

    def test_missing_window_leaves_a_preexisting_event_untouched(self) -> None:
        record = self._make_record('writes-missing-window-preexisting', status='PENDING', start=None, end=None)
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        stale_event = CalendarEvent.objects.create(
            url=url,
            title='pre-existing',
            description='untouched',
            start_time=datetime(2020, 1, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2020, 1, 2, tzinfo=dt_timezone.utc),
        )
        before = (stale_event.title, stale_event.description, stale_event.start_time, stale_event.end_time)

        action, _reason = op.project_record(record)

        stale_event.refresh_from_db()
        after = (stale_event.title, stale_event.description, stale_event.start_time, stale_event.end_time)
        self.assertEqual(action, 'unprojectable')
        self.assertEqual(before, after)

    def test_duplicate_url_events_report_unprojectable_instead_of_raising(self) -> None:
        """CR-02: a pre-existing duplicate-url pair (reachable through the unauthenticated
        event form) makes CalendarEvent.objects.get_or_create(url=...) raise
        MultipleObjectsReturned. project_record() must catch that -- every write it makes
        now lives inside one try -- and report 'unprojectable' rather than letting the
        docstring's "Never raises" promise go unenforced."""
        record = self._make_record('writes-duplicate-url', status='PENDING')
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        CalendarEvent.objects.filter(url=url).delete()
        for i in range(2):
            CalendarEvent.objects.create(
                url=url,
                title=f'duplicate {i}',
                start_time=datetime(2020, 1, 1, tzinfo=dt_timezone.utc),
                end_time=datetime(2020, 1, 2, tzinfo=dt_timezone.utc),
            )

        action, reason = op.project_record(record)

        self.assertEqual(action, 'unprojectable')
        self.assertEqual(reason, 'MultipleObjectsReturned')
        self.assertEqual(CalendarEvent.objects.filter(url=url).count(), 2)

    def test_unparsable_dates_is_unprojectable(self) -> None:
        record = self._make_record(
            'writes-unparsable-dates', status='PENDING', start='not-a-date', end='also-not-a-date'
        )
        action, _reason = op.project_record(record)
        self.assertEqual(action, 'unprojectable')

    def test_blank_observation_id_is_unprojectable_and_never_collides(self) -> None:
        """CR-01: a blank observation_id must never key an event -- every LCO facility maps
        '' to the same bare listing URL, so two such records would otherwise silently
        collapse onto one event and steal each other's companion link."""
        record_a = self._make_record('', status='PENDING')
        record_b = self._make_record('', status='COMPLETED')
        facility = op.facility_for(record_a)
        blank_url = op.event_url(record_a, facility)
        CalendarEvent.objects.filter(url=blank_url).delete()

        action_a, reason_a = op.project_record(record_a)
        action_b, reason_b = op.project_record(record_b)

        self.assertEqual(action_a, 'unprojectable')
        self.assertEqual(reason_a, 'ValueError')
        self.assertEqual(action_b, 'unprojectable')
        self.assertEqual(reason_b, 'ValueError')
        self.assertFalse(CalendarEvent.objects.filter(url=blank_url).exists())

    def test_whitespace_only_observation_id_is_unprojectable(self) -> None:
        record = self._make_record('   ', status='PENDING')
        action, reason = op.project_record(record)
        self.assertEqual(action, 'unprojectable')
        self.assertEqual(reason, 'ValueError')

    def test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn(self) -> None:
        record = self._make_record('writes-no-churn', status='PENDING')
        op.project_record(record)
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        event = CalendarEvent.objects.get(url=url)
        modified_before = event.modified

        action, _stage = op.project_record(record)

        event.refresh_from_db()
        self.assertEqual(action, 'unchanged')
        self.assertEqual(event.modified, modified_before)

    def test_two_records_whose_windows_exactly_abut_produce_two_separate_events(self) -> None:
        record_a = self._make_record(
            'writes-abut-a', status='PENDING', start='2026-09-10T00:00:00', end='2026-09-11T00:00:00'
        )
        record_b = self._make_record(
            'writes-abut-b', status='PENDING', start='2026-09-11T00:00:00', end='2026-09-12T00:00:00'
        )
        op.project_record(record_a)
        op.project_record(record_b)
        facility = op.facility_for(record_a)
        url_a = op.event_url(record_a, facility)
        url_b = op.event_url(record_b, facility)
        self.assertNotEqual(url_a, url_b)
        self.assertEqual(CalendarEvent.objects.filter(url__in=[url_a, url_b]).count(), 2)

    def test_lco_and_soar_records_use_distinct_facility_instances_and_urls(self) -> None:
        lco_record = self._make_record('writes-lco-vs-soar-lco', facility='LCO')
        soar_record = self._make_record('writes-lco-vs-soar-soar', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')
        op.project_record(lco_record)
        op.project_record(soar_record)

        lco_facility = op.facility_for(lco_record)
        soar_facility = op.facility_for(soar_record)
        self.assertIsNot(lco_facility, soar_facility)
        self.assertNotEqual(type(lco_facility), type(soar_facility))

        lco_url = op.event_url(lco_record, lco_facility)
        soar_url = op.event_url(soar_record, soar_facility)
        self.assertNotEqual(lco_url, soar_url)
        self.assertTrue(CalendarEvent.objects.filter(url=lco_url).exists())
        self.assertTrue(CalendarEvent.objects.filter(url=soar_url).exists())

    def test_lco_and_soar_records_sharing_an_observation_id_get_one_shared_url(self) -> None:
        """SOAR is scheduled through the same LCO Observation Portal, so one
        observation_id is one portal request and one event url is its correct single
        identity -- per-facility namespacing would wrongly split one real request into
        two calendar events."""
        shared_id = 'writes-lco-soar-shared-id'
        lco_record = self._make_record(shared_id, facility='LCO')
        soar_record = self._make_record(shared_id, facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')
        op.project_record(lco_record)
        op.project_record(soar_record)

        lco_facility = op.facility_for(lco_record)
        soar_facility = op.facility_for(soar_record)

        lco_url = op.event_url(lco_record, lco_facility)
        soar_url = op.event_url(soar_record, soar_facility)
        self.assertEqual(lco_url, soar_url)
        self.assertEqual(CalendarEvent.objects.filter(url=lco_url).count(), 1)


class TestCancelledUnplacedRemoval(_ObservationProjectorTestBase):
    """FIX-14 in project_record(): a cancelled request that never held a block has no event.

    Fixtures are created with the post_save receiver connected, so a record created
    CANCELED already went through the new rule; ``_seed_old_event()`` writes the event the
    projector drew before FIX-14 directly.
    """

    def _seed_old_event(self, record: ObservationRecord) -> CalendarEvent:
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        event, _action = insert_or_create_calendar_event({'url': op.event_url(record, facility)}, fields)
        op.write_event_meta(event, record)
        return event

    def test_creating_a_cancelled_unplaced_record_mints_no_event(self) -> None:
        record = self._make_record('cu-create', status='CANCELED')
        url = op.event_url(record, op.facility_for(record))
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())
        self.assertEqual(op.project_record(record), ('unchanged', 'cancelled-unplaced'))
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())

    def test_project_record_removes_the_old_event_and_its_companion_row(self) -> None:
        record = self._make_record('cu-remove', status='CANCELED')
        event = self._seed_old_event(record)

        self.assertEqual(op.project_record(record), ('removed', 'cancelled-unplaced'))

        self.assertFalse(CalendarEvent.objects.filter(pk=event.pk).exists())
        self.assertFalse(CalendarEventMeta.objects.filter(event_id=event.pk).exists())
        self.assertEqual(op.project_record(record), ('unchanged', 'cancelled-unplaced'))

    def _confirm(self, event: CalendarEvent, username: str) -> tuple[User, datetime]:
        """Mark the event staff-confirmed (companion row ``confirmed_by``/``confirmed_at`` set)."""
        staff = User.objects.create_user(username=username)
        confirmed_at = datetime(2026, 10, 1, 12, 0, tzinfo=dt_timezone.utc)
        CalendarEventMeta.objects.filter(event=event).update(confirmed_by=staff, confirmed_at=confirmed_at)
        return staff, confirmed_at

    def _as_queued(self, event: CalendarEvent) -> str:
        """Put the event back in its pre-cancellation ``[Q] ...`` title form; return that title."""
        title = f'[Q] {event.title.split(" ", 1)[1]}'
        CalendarEvent.objects.filter(pk=event.pk).update(title=title)
        event.refresh_from_db()
        return title

    def test_a_staff_confirmed_event_is_kept_with_its_staff_fields_and_re_marked(self) -> None:
        """GC-02 (supersedes 41.1-08's A7): kept, every staff field unchanged, title marker -> [C]."""
        record = self._make_record('cu-confirmed', status='CANCELED')
        event = self._seed_old_event(record)
        staff, confirmed_at = self._confirm(event, 'cu-confirmer')
        queued_title = self._as_queued(event)
        before = (event.start_time, event.end_time, event.description, event.telescope, event.instrument, event.url)
        run_before = CalendarEventMeta.objects.get(event=event).run_id

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        event.refresh_from_db()
        self.assertEqual(event.title, f'[C] {queued_title[4:]}')
        self.assertEqual(
            (event.start_time, event.end_time, event.description, event.telescope, event.instrument, event.url), before
        )
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.confirmed_by, staff)
        self.assertEqual(meta.confirmed_at, confirmed_at)
        self.assertEqual(meta.run_id, run_before)

    def test_a_confirmed_queued_event_reads_c_after_its_request_is_cancelled_unplaced(self) -> None:
        """GC-02 regression: a confirmed ``[Q]`` event of a request later cancelled before any block
        reads ``[C]`` on the next project_record, with the confirmation unchanged."""
        record = self._make_record('cu-queued-then-cancelled', status='PENDING')
        url = op.event_url(record, op.facility_for(record))
        event = CalendarEvent.objects.get(url=url)
        staff, confirmed_at = self._confirm(event, 'cu-queued-confirmer')
        self._as_queued(event)
        self.assertEqual(event.title[:4], '[Q] ')
        ObservationRecord.objects.filter(pk=record.pk).update(status='CANCELED')
        record.refresh_from_db()

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        event.refresh_from_db()
        self.assertEqual(event.title[:4], '[C] ')
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual((meta.confirmed_by, meta.confirmed_at), (staff, confirmed_at))

    def test_a_confirmed_event_with_no_leading_marker_keeps_its_title(self) -> None:
        """A staff rewrite (``state_for_title()`` is None) is left as it is."""
        record = self._make_record('cu-rewritten', status='CANCELED')
        event = self._seed_old_event(record)
        self._confirm(event, 'cu-rewriter')
        CalendarEvent.objects.filter(pk=event.pk).update(title='Staff wrote this title')
        event.refresh_from_db()
        before = (event.title, event.modified)

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        event.refresh_from_db()
        self.assertEqual((event.title, event.modified), before)

    def test_a_second_project_record_on_a_re_marked_event_writes_nothing(self) -> None:
        """Idempotency: the title is already ``[C] ...``, so ``modified`` does not move."""
        record = self._make_record('cu-twice', status='CANCELED')
        event = self._seed_old_event(record)
        self._confirm(event, 'cu-twice-confirmer')
        self._as_queued(event)
        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))
        event.refresh_from_db()
        after_first = (event.title, event.modified)

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        event.refresh_from_db()
        self.assertEqual((event.title, event.modified), after_first)

    def test_several_confirmed_events_at_the_records_url_are_each_re_marked(self) -> None:
        """Ordering: every confirmed event at the url is re-marked on its own."""
        record = self._make_record('cu-several', status='CANCELED')
        first = self._seed_old_event(record)
        second = CalendarEvent.objects.create(
            url=first.url,
            title='[S] second event',
            start_time=first.start_time,
            end_time=first.end_time,
        )
        CalendarEventMeta.objects.get_or_create(event=second)
        for n, event in enumerate((first, second)):
            CalendarEventMeta.objects.update_or_create(
                event=event, defaults={'confirmed_by': User.objects.create_user(username=f'cu-several-{n}')}
            )
        self._as_queued(first)

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        titles = CalendarEvent.objects.filter(url=first.url).values_list('title', flat=True)
        self.assertEqual(len(titles), 2)
        self.assertTrue(all(title.startswith('[C] ') for title in titles), list(titles))

    def test_remarked_title_swaps_only_the_leading_marker(self) -> None:
        self.assertEqual(op._remarked_title('[Q] LCO-1m0 11P', '[C]'), '[C] LCO-1m0 11P')
        self.assertEqual(op._remarked_title('[C] LCO-1m0 11P', '[C]'), '[C] LCO-1m0 11P')
        self.assertEqual(op._remarked_title('Staff wrote this', '[C]'), 'Staff wrote this')
        self.assertEqual(op._remarked_title('', '[C]'), '')

    def test_only_the_records_own_url_is_touched(self) -> None:
        """Adjacency: an ALLOC: and a RUN: event and another record's event on the same night
        survive the removal."""
        night_start = datetime(2026, 9, 1, tzinfo=dt_timezone.utc)
        night_end = datetime(2026, 9, 2, tzinfo=dt_timezone.utc)
        alloc_event = CalendarEvent.objects.create(
            url='ALLOC:1:2026-09-01', title='[A] 2m0 allocation', start_time=night_start, end_time=night_end
        )
        run_event = CalendarEvent.objects.create(
            url='RUN:1', title='classical run', start_time=night_start, end_time=night_end
        )
        neighbour = self._make_record('cu-neighbour', status='PENDING')
        neighbour_url = op.event_url(neighbour, op.facility_for(neighbour))
        neighbour_event = CalendarEvent.objects.get(url=neighbour_url)
        record = self._make_record('cu-adjacent', status='CANCELED')
        self._seed_old_event(record)

        self.assertEqual(op.project_record(record), ('removed', 'cancelled-unplaced'))

        for event in (alloc_event, run_event, neighbour_event):
            self.assertTrue(CalendarEvent.objects.filter(pk=event.pk).exists(), event.url)
        self.assertEqual(CalendarEvent.objects.count(), 3)

    def test_confirmed_events_at_other_urls_keep_their_titles(self) -> None:
        """Adjacency (GC-02): the re-mark reaches only the cancelled record's own url -- a confirmed
        ALLOC:, RUN: and another record's event keep their ``[Q]``/``[A]`` titles."""
        night_start = datetime(2026, 9, 1, tzinfo=dt_timezone.utc)
        night_end = datetime(2026, 9, 2, tzinfo=dt_timezone.utc)
        others = [
            CalendarEvent.objects.create(url=url, title=title, start_time=night_start, end_time=night_end)
            for url, title in (('ALLOC:1:2026-09-01', '[Q] allocation'), ('RUN:1', '[Q] classical run'))
        ]
        neighbour = self._make_record('cu-neighbour-confirmed', status='PENDING')
        others.append(CalendarEvent.objects.get(url=op.event_url(neighbour, op.facility_for(neighbour))))
        for n, event in enumerate(others):
            CalendarEventMeta.objects.update_or_create(
                event=event, defaults={'confirmed_by': User.objects.create_user(username=f'cu-other-{n}')}
            )
        titles = {event.pk: event.title for event in others}
        record = self._make_record('cu-adjacent-confirmed', status='CANCELED')
        mine = self._seed_old_event(record)
        self._confirm(mine, 'cu-mine')
        self._as_queued(mine)

        self.assertEqual(op.project_record(record), ('kept', 'cancelled-unplaced'))

        mine.refresh_from_db()
        self.assertEqual(mine.title[:4], '[C] ')
        for event in others:
            event.refresh_from_db()
            self.assertEqual(event.title, titles[event.pk], event.url)

    def test_other_failed_states_without_a_block_keep_their_marked_event(self) -> None:
        """The FIX-14 exception is CANCELED only: every other terminal-negative record is still
        drawn with its marker."""
        for status, marker in (
            ('WINDOW_EXPIRED', '[X] '),
            ('FAILURE_LIMIT_REACHED', '[F] '),
            ('NOT_ATTEMPTED', '[F] '),
        ):
            with self.subTest(status=status):
                record = self._make_record(f'cu-keep-{status.lower()}', status=status)
                self.assertEqual(op.project_record(record), ('unchanged', 'terminal-negative'))
                event = CalendarEvent.objects.get(url=op.event_url(record, op.facility_for(record)))
                self.assertTrue(event.title.startswith(marker))

    def test_blank_observation_id_is_unprojectable_and_deletes_nothing(self) -> None:
        """Every blank id maps to the same bare listing URL, so a cancelled-unplaced record
        with no id must never delete at that URL (the CR-01 guard)."""
        record = self._make_record('placeholder', status='CANCELED')
        bare_url = op.facility_for(record).get_observation_url('')
        other = CalendarEvent.objects.create(
            url=bare_url,
            title='another blank-id event',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
        )
        record.observation_id = ''

        self.assertEqual(op.project_record(record), ('unprojectable', 'ValueError'))
        self.assertTrue(CalendarEvent.objects.filter(pk=other.pk).exists())


class TestMetaLinks(_ObservationProjectorTestBase):
    """write_event_meta(): the observation_record/observation_group link contract."""

    def test_grouped_record_sets_observation_group_and_omits_name_from_title_and_description(self) -> None:
        group = ObservationGroup.objects.create(name='meta-links-group-name-must-not-leak')
        record = self._make_record('meta-grouped', status='PENDING')
        group.observation_records.add(record)

        op.project_record(record)

        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        event = CalendarEvent.objects.get(url=url)
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.observation_group_id, group.pk)
        self.assertNotIn(group.name, event.title)
        self.assertNotIn(group.name, event.description)

    def test_record_in_two_groups_links_the_lowest_pk_group(self) -> None:
        record = self._make_record('meta-two-groups', status='PENDING')
        first_group = ObservationGroup.objects.create(name='meta-two-groups-first')
        second_group = ObservationGroup.objects.create(name='meta-two-groups-second')
        first_group.observation_records.add(record)
        second_group.observation_records.add(record)
        self.assertLess(first_group.pk, second_group.pk)

        op.project_record(record)

        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        meta = CalendarEventMeta.objects.get(event__url=url)
        self.assertEqual(meta.observation_group_id, first_group.pk)

    def test_existing_campaign_attribution_survives_projection_and_is_verified_becomes_true(self) -> None:
        record = self._make_record('meta-attribution-survives', status='PENDING')
        op.project_record(record)
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        event = CalendarEvent.objects.get(url=url)
        run = CampaignRun.objects.create(telescope_instrument='2m0')
        meta = CalendarEventMeta.objects.get(event=event)
        stamp = datetime(2026, 1, 1, tzinfo=dt_timezone.utc)
        meta.run = run
        meta.confirmed_by = None
        meta.confirmed_at = stamp
        meta.is_verified = False
        meta.save()

        op.project_record(record)

        meta.refresh_from_db()
        self.assertEqual(meta.run_id, run.pk)
        self.assertEqual(meta.confirmed_at, stamp)
        self.assertTrue(meta.is_verified)

    def test_stale_companion_claim_on_a_different_event_is_cleared_not_integrity_error(self) -> None:
        # observation_record is a OneToOneField, so simulating "a companion row already
        # claims this record from a DIFFERENT event" (the shape the takeover sweep meets)
        # requires first releasing this record's own real claim -- the DB would otherwise
        # reject two meta rows claiming the same record at once, which is exactly the
        # constraint write_event_meta's stale-claim clear exists to satisfy safely.
        record = self._make_record('meta-stale-claim', status='PENDING')
        facility = op.facility_for(record)
        url = op.event_url(record, facility)
        real_event = CalendarEvent.objects.get(url=url)
        real_meta = CalendarEventMeta.objects.get(event=real_event)
        real_meta.observation_record = None
        real_meta.save()

        stale_event = CalendarEvent.objects.create(
            url='ALLOC:9999:2026-09-01',
            title='stale claim holder',
            description='',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=stale_event, observation_record=record)

        action, _stage = op.project_record(record)

        self.assertIn(action, ('created', 'updated', 'unchanged'))
        stale_meta = CalendarEventMeta.objects.get(event=stale_event)
        self.assertIsNone(stale_meta.observation_record_id)
        real_meta.refresh_from_db()
        self.assertEqual(real_meta.observation_record_id, record.pk)


class TestNamespaceIsolation(_ObservationProjectorTestBase):
    """The projector must never create, modify, or delete an event outside its own namespace."""

    def test_run_gem_and_blank_url_events_are_byte_identical_after_a_projection(self) -> None:
        # ALLOC: (not RUN:) is the live per-night key form after 35-01/35-02 -- this test
        # keeps guarding a key form a real writer (allocation_projector.py) produces.
        run_event = CalendarEvent.objects.create(
            url='ALLOC:1:2026-09-01',
            title='[CANCELLED] classical run',
            description='allocation-owned',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
            telescope='FTN',
            instrument='muscat',
        )
        gem_event = CalendarEvent.objects.create(
            url='GEM:gemini-obs-1',
            title='Gemini submission echo',
            description='gemini-owned',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
            telescope='GN',
            instrument='GMOS',
        )
        blank_url_event = CalendarEvent.objects.create(
            url='',
            title='classical schedule night',
            description='load_telescope_runs-owned',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
            telescope='FTS',
            instrument='',
        )
        snapshot = {}
        for event in (run_event, gem_event, blank_url_event):
            snapshot[event.pk] = (
                event.url,
                event.title,
                event.description,
                event.start_time,
                event.end_time,
                event.telescope,
                event.instrument,
            )

        record = self._make_record('namespace-isolation-record', status='PENDING')
        op.project_record(record)

        self.assertEqual(CalendarEvent.objects.count(), 4)
        for event in (run_event, gem_event, blank_url_event):
            event.refresh_from_db()
            after = (
                event.url,
                event.title,
                event.description,
                event.start_time,
                event.end_time,
                event.telescope,
                event.instrument,
            )
            self.assertEqual(snapshot[event.pk], after)


class TestFieldPopulation(_ObservationProjectorTestBase):
    """Migrated from the retired LCO/SOAR sync command's test module (34-02 Task 2):
    proposal field, description content, and target_list single/zero/multi-membership."""

    def test_proposal_field_equals_the_records_own_proposal(self) -> None:
        record = self._make_record('fields-proposal', proposal='FIELDPROP')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(fields['proposal'], 'FIELDPROP')

    def test_proposal_and_instrument_are_truncated_to_200_chars(self) -> None:
        """WR-01: proposal/instrument are externally sourced and write straight into
        CharField(max_length=200) columns -- unlike title, they were not truncated before,
        which SQLite silently accepts but PostgreSQL (CLAUDE.md's production target)
        rejects with DataError."""
        long_proposal = 'P' * 250
        long_instrument = 'I' * 250
        record = self._make_record(
            'fields-overlong',
            proposal=long_proposal,
            instrument_type=long_instrument,
        )
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(len(fields['proposal']), 200)
        self.assertEqual(fields['proposal'], long_proposal[:200])
        self.assertEqual(len(fields['instrument']), 200)
        self.assertEqual(fields['instrument'], long_instrument[:200])
        self.assertLessEqual(len(fields['telescope']), 200)

    def test_description_contains_proposal_status_and_window(self) -> None:
        record = self._make_record(
            'fields-description',
            status='PENDING',
            proposal='DESCPROP',
            start='2026-09-01T00:00:00',
            end='2026-09-02T00:00:00',
        )
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        desc = fields['description']
        self.assertIn('DESCPROP', desc)
        self.assertIn('PENDING', desc)
        self.assertIn('2026-09-01', desc)
        self.assertIn('2026-09-02', desc)

    def test_non_utc_offset_schedule_renders_utc_wall_clock_in_description(self) -> None:
        """CR-01 regression: a placed block held as a non-UTC-offset aware datetime must
        render its UTC wall-clock time under the literal 'Window (UTC):' label, not its
        local-offset fields -- otherwise the receiver (in-memory, offset-aware) and the
        sweep (DB-fetched, UTC-normalised) would write different description text for the
        same instant."""
        block_start = datetime(2026, 9, 18, 3, 14, 0, tzinfo=dt_timezone(timedelta(hours=-4)))
        block_end = datetime(2026, 9, 18, 3, 30, 50, tzinfo=dt_timezone(timedelta(hours=-4)))
        record = self._make_record(
            'fields-non-utc-offset', status='PENDING', scheduled_start=block_start, scheduled_end=block_end
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'placed')
        self.assertIn('Window (UTC): 2026-09-18T07:14:00 to 2026-09-18T07:30:50', fields['description'])

    def test_single_target_list_membership_sets_target_list(self) -> None:
        target_list = TargetList.objects.create(name='Solo Campaign')
        target_list.targets.add(self.target)
        record = self._make_record('fields-tl-single')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(fields['target_list'], target_list)

    def test_zero_target_list_membership_sets_none_no_crash(self) -> None:
        record = self._make_record('fields-tl-zero')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertIsNone(fields['target_list'])

    def test_multi_target_list_membership_picks_alphabetically_first(self) -> None:
        first_list = TargetList.objects.create(name='Alpha Campaign')
        second_list = TargetList.objects.create(name='Beta Campaign')
        first_list.targets.add(self.target)
        second_list.targets.add(self.target)
        record = self._make_record('fields-tl-multi')
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        self.assertEqual(fields['target_list'], first_list)


class TestObservedToken(_ObservationProjectorTestBase):
    """observed_token()/telescope_token(): the D-07 observed-telescope title token, read back
    from ``parameters`` -- never a live lookup (that lives in plan 34-02 Task 3's command-side
    ``resolve_observed_site()``)."""

    def test_observed_token_reads_stored_site_and_telescope(self) -> None:
        record = self._make_record('observed-token-basic', status='COMPLETED')
        record.parameters['observed_site'] = 'coj'
        record.parameters['observed_telescope'] = '2m0a'
        self.assertEqual(op.observed_token(record), 'FTS')

    def test_observed_token_is_none_when_nothing_stored(self) -> None:
        record = self._make_record('observed-token-absent', status='COMPLETED')
        self.assertIsNone(op.observed_token(record))

    def test_observed_token_is_none_for_an_unmapped_pair(self) -> None:
        record = self._make_record('observed-token-unmapped', status='COMPLETED')
        record.parameters['observed_site'] = 'zzz'
        record.parameters['observed_telescope'] = '1m0a'
        self.assertIsNone(op.observed_token(record))

    def test_observed_stage_with_stored_site_titles_the_observed_token(self) -> None:
        record = self._make_record(
            'observed-token-title',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
        )
        record.parameters['observed_site'] = 'coj'
        record.parameters['observed_telescope'] = '2m0a'
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'observed')
        self.assertEqual(fields['telescope'], 'FTS')
        self.assertTrue(fields['title'].startswith('[O] FTS '))
        self.assertIn(self.target.name, fields['title'])

    def test_completed_no_block_with_stored_site_titles_the_observed_token(self) -> None:
        record = self._make_record('observed-token-no-block', status='COMPLETED')
        record.parameters['observed_site'] = 'sor'
        record.parameters['observed_telescope'] = '4m0a'
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'completed-no-block')
        self.assertEqual(fields['telescope'], 'SOAR')
        self.assertTrue(fields['title'].startswith('[O] SOAR '))

    def test_observed_stage_with_no_stored_site_keeps_request_token(self) -> None:
        """A successful-terminal record whose lookup has not (yet) succeeded keeps its request
        token under its [O] marker (D-07, FIX-12) -- never a stage regression."""
        record = self._make_record(
            'observed-token-fallback',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'observed')
        self.assertEqual(fields['telescope'], 'LCO-2m0')
        self.assertTrue(fields['title'].startswith('[O] LCO-2m0 '))

    def test_queued_and_placed_stages_never_read_the_observed_token(self) -> None:
        """Even if 'observed_site'/'observed_telescope' were somehow present, only the
        'observed'/'completed-no-block' stages ever consult them (D-07)."""
        queued = self._make_record('observed-token-queued', status='PENDING')
        queued.parameters['observed_site'] = 'coj'
        queued.parameters['observed_telescope'] = '2m0a'
        facility = op.facility_for(queued)
        fields, stage = op.event_fields_for(queued, facility)
        self.assertEqual(stage, 'queued')
        self.assertEqual(fields['telescope'], 'LCO-2m0')

        placed = self._make_record(
            'observed-token-placed',
            status='PENDING',
            scheduled_start=datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
        )
        placed.parameters['observed_site'] = 'coj'
        placed.parameters['observed_telescope'] = '2m0a'
        facility = op.facility_for(placed)
        fields, stage = op.event_fields_for(placed, facility)
        self.assertEqual(stage, 'placed')
        self.assertEqual(fields['telescope'], 'LCO-2m0')


class TestRequestSiteToken(_ObservationProjectorTestBase):
    """FIX-12 read side (D-11): before an observed site is stored, the title token and
    ``CalendarEvent.telescope`` name the request's restricted site, or ``LCO-<class>`` when
    the request is not restricted -- never the bare aperture class."""

    def _projected_event(self, record: ObservationRecord) -> CalendarEvent:
        facility = op.facility_for(record)
        return CalendarEvent.objects.get(url=op.event_url(record, facility))

    def test_a_site_restricted_queued_request_is_titled_with_its_site(self) -> None:
        record = self._make_record(
            'request-site-lsc',
            instrument_type='1M0-SCICAM-SINISTRO',
            extra_params={'request_site': 'lsc'},
        )
        event = self._projected_event(record)
        self.assertEqual(event.title, f'[Q] LSC-1m0 {self.target.name}')
        self.assertEqual(event.telescope, 'LSC-1m0')

    def test_an_unrestricted_queued_request_is_titled_lco_and_its_class(self) -> None:
        record = self._make_record('request-site-none', instrument_type='1M0-SCICAM-SINISTRO')
        event = self._projected_event(record)
        self.assertEqual(event.title, f'[Q] LCO-1m0 {self.target.name}')
        self.assertEqual(event.telescope, 'LCO-1m0')

    def test_an_observed_record_keeps_its_observed_token_over_its_request_site(self) -> None:
        """The observed-site rule is unchanged: a stored observed site wins over request_site."""
        record = self._make_record(
            'request-site-observed-wins',
            status='COMPLETED',
            scheduled_start=datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
            extra_params={'request_site': 'lsc', 'observed_site': 'coj', 'observed_telescope': '2m0a'},
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'observed')
        self.assertEqual(fields['telescope'], 'FTS')
        self.assertTrue(fields['title'].startswith('[O] FTS '))

    def test_a_placed_restricted_request_shows_its_restricted_site(self) -> None:
        """A placed [S] record has no observed site stored, so it shows its restricted site."""
        record = self._make_record(
            'request-site-placed',
            scheduled_start=datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
            instrument_type='1M0-SCICAM-SINISTRO',
            extra_params={'request_site': 'cpt'},
        )
        facility = op.facility_for(record)
        fields, stage = op.event_fields_for(record, facility)
        self.assertEqual(stage, 'placed')
        self.assertEqual(fields['telescope'], 'CPT-1m0')
        self.assertEqual(fields['title'], f'[S] CPT-1m0 {self.target.name}')

    def test_titles_stay_marker_token_target_and_at_most_200_characters(self) -> None:
        """UI E8: every token form keeps the '{marker} {token} {target}' form within 200 characters."""
        long_name = 'T' * 190
        cases = [
            ('e8-lco', 'LCO', '1M0-SCICAM-SINISTRO', {}, 'LCO-1m0'),
            ('e8-lsc', 'LCO', '1M0-SCICAM-SINISTRO', {'request_site': 'lsc'}, 'LSC-1m0'),
            ('e8-fts', 'LCO', '2M0-SPECTRAL-AG', {'request_site': 'coj'}, 'FTS'),
            ('e8-unknown', 'LCO', '1M0-SCICAM-SINISTRO', {'request_site': 'xyz'}, 'XYZ-1m0'),
            ('e8-soar', 'SOAR', 'SOAR_GHTS_REDCAM', {}, 'SOAR'),
            ('e8-observed', 'LCO', '2M0-SCICAM-MUSCAT', {'observed_site': 'ogg', 'observed_telescope': '2m0a'}, 'FTN'),
        ]
        for observation_id, facility_name, instrument_type, extra, token in cases:
            with self.subTest(observation_id=observation_id):
                record = self._make_record(
                    observation_id,
                    status='COMPLETED' if 'observed_site' in extra else 'PENDING',
                    facility=facility_name,
                    instrument_type=instrument_type,
                    extra_params=extra,
                )
                facility = op.facility_for(record)
                stage = op.stage_for(record, facility)
                self.assertEqual(op.telescope_token(record, stage, instrument_type), token)
                title = op.title_for(record, stage, token, long_name, facility)
                marker = '[O]' if 'observed_site' in extra else '[Q]'
                self.assertLessEqual(len(title), 200)
                self.assertEqual(title, f'{marker} {token} {long_name}'[:200])
