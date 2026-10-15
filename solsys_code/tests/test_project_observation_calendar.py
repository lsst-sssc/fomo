"""project_observation_calendar: the TRIG-03 backstop sweep -- zero required arguments,
--dry-run, per-record failure isolation, and the no-churn idempotency contract (D-17).

Uses ``tom_targets.tests.factories.NonSiderealTargetFactory`` for every target fixture --
FOMO is exclusively a Solar System TOM, so a sidereal fixture would misrepresent what this
code handles (CLAUDE.md convention). No test performs a real HTTP call.
"""

import re
from datetime import datetime
from datetime import timezone as dt_timezone
from io import StringIO
from unittest.mock import MagicMock, patch

import requests
from django.contrib.auth.models import User
from django.core.management import CommandError, call_command
from django.db.models.signals import post_save
from django.test import TestCase
from tom_calendar.models import CalendarEvent
from tom_common.exceptions import ImproperCredentialsException
from tom_observations.models import ObservationRecord
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import observation_projector as op
from solsys_code.calendar_utils import insert_or_create_calendar_event, resolve_placement_block
from solsys_code.management.commands.project_observation_calendar import _parse_proposal_arg, resolve_observed_site
from solsys_code.models import CalendarEventMeta
from solsys_code.observation_blocks import FomoLCOFacility
from solsys_code.tests.helpers import observations_block_response
from solsys_code.tests.test_observation_blocks import REAL_FAILED_BLOCKS, portal_side_effect


def _parse_summary(output: str) -> dict[str, dict[str, int]]:
    """Parse the command's ``Done[...]. failed: N | LCO: key: N, ... | SOAR: key: N, ...``
    summary line into a per-facility dict of counters (the ``failed`` scalar is folded into
    every facility dict under its own 'failed' key for convenience)."""
    lines = [line for line in output.strip().splitlines() if line.startswith('Done')]
    assert lines, f'no summary line found in output: {output!r}'
    body = re.sub(r'^Done(?:\s*\(dry run\))?\.\s*', '', lines[-1])
    segments = body.split(' | ')
    failed_segment, facility_segments = segments[0], segments[1:]
    failed = int(re.search(r'failed:\s*(-?\d+)', failed_segment).group(1))

    result: dict[str, dict[str, int]] = {}
    for segment in facility_segments:
        facility, _, rest = segment.partition(': ')
        counters = {key: int(value) for key, value in re.findall(r'(\w+):\s*(-?\d+)', rest)}
        counters['failed'] = failed
        result[facility.strip()] = counters
    return result


class _ProjectObservationCalendarTestBase(TestCase):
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
    ) -> ObservationRecord:
        """Create an ObservationRecord fixture sharing the class-level target.

        This module exercises the sweep command's own effect on a queryset, so fixture
        creation must not itself pre-populate the CalendarEvent this command is meant to
        write -- the projector's post_save receiver is wired globally (34-01), so disconnect
        it around fixture creation, mirroring the retired sync command's own test module.
        """
        params: dict = {'proposal': proposal, 'instrument_type': instrument_type}
        if start is not None:
            params['start'] = start
        if end is not None:
            params['end'] = end
        post_save.disconnect(
            op.receiver_on_record_save,
            sender=ObservationRecord,
            dispatch_uid='solsys_code.observation_projector.post_save',
        )
        try:
            return ObservationRecord.objects.create(
                target=self.target,
                facility=facility,
                observation_id=observation_id,
                status=status,
                scheduled_start=scheduled_start,
                scheduled_end=scheduled_end,
                parameters=params,
            )
        finally:
            post_save.connect(
                op.receiver_on_record_save,
                sender=ObservationRecord,
                weak=False,
                dispatch_uid='solsys_code.observation_projector.post_save',
            )


class TestBareInvocationAndSummary(_ProjectObservationCalendarTestBase):
    def test_bare_invocation_projects_every_record_and_prints_full_summary(self) -> None:
        self._make_record('bare-lco', facility='LCO')
        self._make_record('bare-soar', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')

        out = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        output = out.getvalue()

        for key in op.SWEEP_COUNTER_KEYS:
            self.assertIn(f'{key}:', output)
        self.assertIn('cancelled_unplaced: 0, cancelled_unplaced_kept: 0', output)
        self.assertEqual(CalendarEvent.objects.count(), 2)

    def test_second_sweep_over_unchanged_data_reports_created_zero_updated_zero(self) -> None:
        self._make_record('nochurn-lco', facility='LCO')
        self._make_record('nochurn-soar', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')

        call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        second_out = StringIO()
        call_command('project_observation_calendar', stdout=second_out, stderr=StringIO())

        summary = _parse_summary(second_out.getvalue())
        for facility_counters in summary.values():
            self.assertEqual(facility_counters['created'], 0)
            self.assertEqual(facility_counters['updated'], 0)

    def test_empty_record_set_reports_every_counter_zero(self) -> None:
        out = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        summary = _parse_summary(out.getvalue())
        self.assertEqual(set(summary), {'LCO', 'SOAR'})
        for facility_counters in summary.values():
            for key, value in facility_counters.items():
                self.assertEqual(value, 0, f'{key} was {value}, expected 0')


class TestProposalAndFacilityFiltering(_ProjectObservationCalendarTestBase):
    def test_proposal_filter_matches_exact_code_only(self) -> None:
        self._make_record('prop-match', proposal='A')
        self._make_record('prop-decoy', proposal='AB')

        call_command('project_observation_calendar', '--proposal', 'A', stdout=StringIO(), stderr=StringIO())

        self.assertEqual(CalendarEvent.objects.count(), 1)
        facility = op.facility_for(ObservationRecord.objects.get(observation_id='prop-match'))
        matched_url = facility.get_observation_url('prop-match')
        self.assertTrue(CalendarEvent.objects.filter(url=matched_url).exists())

    def test_parse_proposal_arg_dedupes_and_drops_trailing_empty_segment(self) -> None:
        self.assertEqual(_parse_proposal_arg('A,B,A,'), ['A', 'B'])

    def test_facility_filter_projects_only_that_facility(self) -> None:
        self._make_record('facility-lco', facility='LCO')
        self._make_record('facility-soar', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')

        call_command('project_observation_calendar', '--facility', 'SOAR', stdout=StringIO(), stderr=StringIO())

        self.assertEqual(CalendarEvent.objects.count(), 1)
        soar_facility = op.facility_for(ObservationRecord.objects.get(observation_id='facility-soar'))
        self.assertTrue(CalendarEvent.objects.filter(url=soar_facility.get_observation_url('facility-soar')).exists())

    def test_facility_gem_is_rejected_by_argparse(self) -> None:
        with self.assertRaises(CommandError):
            call_command('project_observation_calendar', '--facility', 'GEM', stdout=StringIO(), stderr=StringIO())

    def test_comma_list_matches_any_no_substring_leakage(self) -> None:
        """Migrated from the retired sync command's SELECT-02 test (34-02 Task 2)."""
        self._make_record('comma-a', proposal='A')
        self._make_record('comma-b', proposal='B')
        self._make_record('comma-c', proposal='C')
        self._make_record('comma-decoy', proposal='AB')

        call_command('project_observation_calendar', '--proposal', 'A,B,C', stdout=StringIO(), stderr=StringIO())

        self.assertEqual(CalendarEvent.objects.count(), 3)
        decoy_facility = op.facility_for(ObservationRecord.objects.get(observation_id='comma-decoy'))
        self.assertFalse(CalendarEvent.objects.filter(url=decoy_facility.get_observation_url('comma-decoy')).exists())

    def test_proposal_with_only_empty_segments_raises_instead_of_sweeping_everything(self) -> None:
        """WR-04: --proposal ',,' parses to no usable code -- this must fail closed
        (CommandError) rather than silently widening to the full unfiltered corpus, which
        is the opposite of what an operator naming --proposal at all is asking for."""
        self._make_record('proposal-guard-a', proposal='A')
        self._make_record('proposal-guard-b', proposal='B')

        with self.assertRaises(CommandError):
            call_command('project_observation_calendar', '--proposal', ',,', stdout=StringIO(), stderr=StringIO())

        # Fails before writing anything -- the guard raises before the queryset is swept.
        self.assertEqual(CalendarEvent.objects.count(), 0)

    def test_zero_matching_proposal_reports_created_zero_no_error(self) -> None:
        """Migrated from the retired sync command's zero-match test (34-02 Task 2)."""
        self._make_record('zero-match', proposal='SOMEOTHERCODE')

        out = StringIO()
        call_command('project_observation_calendar', '--proposal', 'NOMATCHCODE', stdout=out, stderr=StringIO())

        self.assertEqual(CalendarEvent.objects.count(), 0)
        summary = _parse_summary(out.getvalue())
        for facility_counters in summary.values():
            self.assertEqual(facility_counters['created'], 0)


class TestDryRun(_ProjectObservationCalendarTestBase):
    def test_dry_run_writes_nothing_and_matches_the_subsequent_real_run(self) -> None:
        self._make_record('dry-a', facility='LCO')
        self._make_record('dry-b', facility='SOAR', instrument_type='SOAR_GHTS_REDCAM')
        record_count_before = ObservationRecord.objects.count()

        dry_out = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=dry_out, stderr=StringIO())
        dry_summary = _parse_summary(dry_out.getvalue())

        self.assertEqual(CalendarEvent.objects.count(), 0)
        self.assertEqual(ObservationRecord.objects.count(), record_count_before)

        real_out = StringIO()
        call_command('project_observation_calendar', stdout=real_out, stderr=StringIO())
        real_summary = _parse_summary(real_out.getvalue())

        for facility in ('LCO', 'SOAR'):
            self.assertEqual(dry_summary[facility]['created'], real_summary[facility]['created'])


class _CancelledUnplacedTestBase(_ProjectObservationCalendarTestBase):
    """Fixtures for FIX-14 (Phase 41.1): a CANCELED record and the ``[C]`` event the projector
    drew for it before FIX-14, written directly so the sweep finds it already there."""

    def _seed_old_event(self, record: ObservationRecord) -> CalendarEvent:
        """Write the event and companion row the projector made for ``record`` before FIX-14."""
        facility = op.facility_for(record)
        fields, _stage = op.event_fields_for(record, facility)
        event, _action = insert_or_create_calendar_event({'url': op.event_url(record, facility)}, fields)
        op.write_event_meta(event, record)
        return event

    def _make_cancelled_unplaced(self, observation_id: str, facility: str = 'LCO') -> CalendarEvent:
        """A CANCELED record with no stored times, plus its pre-FIX-14 ``[C]`` event."""
        instrument_type = 'SOAR_GHTS_REDCAM' if facility == 'SOAR' else '2M0-SCICAM-MUSCAT'
        record = self._make_record(
            observation_id, status='CANCELED', facility=facility, instrument_type=instrument_type
        )
        event = self._seed_old_event(record)
        self.assertTrue(event.title.startswith('[C] '))
        return event


class TestCancelledUnplaced(_CancelledUnplacedTestBase):
    """FIX-14: a cancelled request that never held a block has no calendar event."""

    def test_sweep_removes_the_event_and_its_companion_row_and_counts_it(self) -> None:
        event = self._make_cancelled_unplaced('cancelled-unplaced-1')

        out = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=StringIO())

        self.assertFalse(CalendarEvent.objects.filter(pk=event.pk).exists())
        self.assertFalse(CalendarEventMeta.objects.filter(event_id=event.pk).exists())
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['cancelled_unplaced'], 1)
        self.assertEqual(summary['LCO']['cancelled_unplaced_kept'], 0)
        self.assertEqual(summary['LCO']['created'], 0)

    def test_second_sweep_reports_cancelled_unplaced_zero_and_mints_nothing(self) -> None:
        self._make_cancelled_unplaced('cancelled-unplaced-twice')

        call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        second_out = StringIO()
        call_command('project_observation_calendar', stdout=second_out, stderr=StringIO())

        summary = _parse_summary(second_out.getvalue())
        self.assertEqual(summary['LCO']['cancelled_unplaced'], 0)
        self.assertEqual(summary['LCO']['created'], 0)
        self.assertEqual(summary['LCO']['unchanged'], 1)
        self.assertEqual(CalendarEvent.objects.count(), 0)

    def test_dry_run_counts_the_removal_keeps_the_event_and_says_site_lookups_not_attempted(self) -> None:
        event = self._make_cancelled_unplaced('cancelled-unplaced-dry')

        out = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=out, stderr=StringIO())
        output = out.getvalue()

        self.assertTrue(CalendarEvent.objects.filter(pk=event.pk).exists())
        self.assertTrue(CalendarEventMeta.objects.filter(event_id=event.pk).exists())
        self.assertEqual(_parse_summary(output)['LCO']['cancelled_unplaced'], 1)
        self.assertIn('site_lookups: not attempted (dry run)', output)

    def test_cancelled_record_holding_a_block_keeps_its_c_event_over_the_block(self) -> None:
        block_start = datetime(2026, 9, 1, 3, 0, tzinfo=dt_timezone.utc)
        block_end = datetime(2026, 9, 1, 3, 19, tzinfo=dt_timezone.utc)
        record = self._make_record(
            'cancelled-with-block', status='CANCELED', scheduled_start=block_start, scheduled_end=block_end
        )
        event = self._seed_old_event(record)

        out = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=StringIO())

        event.refresh_from_db()
        self.assertTrue(event.title.startswith('[C] '))
        self.assertEqual(event.start_time, block_start)
        self.assertEqual(event.end_time, block_end)
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['cancelled_unplaced'], 0)
        self.assertEqual(summary['LCO']['unchanged'], 1)

    def test_a_staff_confirmed_event_is_kept_counted_and_re_marked_only_by_the_real_sweep(self) -> None:
        """GC-02 (supersedes 41.1-08's A7): both modes keep and count the confirmed event; only the
        real sweep re-marks its title ``[C]``, a second real sweep writes nothing."""
        event = self._make_cancelled_unplaced('cancelled-unplaced-confirmed')
        staff = User.objects.create_user(username='sweep-confirmer')
        CalendarEventMeta.objects.filter(event=event).update(confirmed_by=staff)
        queued_title = f'[Q] {event.title.split(" ", 1)[1]}'
        CalendarEvent.objects.filter(pk=event.pk).update(title=queued_title)
        event.refresh_from_db()
        staff_fields = (event.start_time, event.end_time, event.description, event.telescope, event.instrument)

        dry_out = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=dry_out, stderr=StringIO())
        dry_summary = _parse_summary(dry_out.getvalue())
        self.assertEqual(dry_summary['LCO']['cancelled_unplaced_kept'], 1)
        self.assertEqual(dry_summary['LCO']['cancelled_unplaced'], 0)
        event.refresh_from_db()
        modified_after_dry_run = event.modified
        self.assertEqual(event.title, queued_title)

        real_out = StringIO()
        call_command('project_observation_calendar', stdout=real_out, stderr=StringIO())
        real_summary = _parse_summary(real_out.getvalue())
        self.assertEqual(real_summary['LCO']['cancelled_unplaced_kept'], 1)
        self.assertEqual(real_summary['LCO']['cancelled_unplaced'], 0)
        event.refresh_from_db()
        self.assertEqual(event.title, f'[C] {queued_title[4:]}')
        self.assertEqual(
            (event.start_time, event.end_time, event.description, event.telescope, event.instrument), staff_fields
        )
        self.assertEqual(CalendarEventMeta.objects.get(event=event).confirmed_by, staff)
        modified_after_real_sweep = event.modified
        self.assertGreater(modified_after_real_sweep, modified_after_dry_run)

        again_out = StringIO()
        call_command('project_observation_calendar', stdout=again_out, stderr=StringIO())
        self.assertEqual(_parse_summary(again_out.getvalue())['LCO']['cancelled_unplaced_kept'], 1)
        event.refresh_from_db()
        self.assertEqual((event.title, event.modified), (f'[C] {queued_title[4:]}', modified_after_real_sweep))

    def test_dry_run_and_real_counts_agree_then_a_second_sweep_reports_zero(self) -> None:
        """Precision and idempotency: the counter counts events removed (or a dry run would
        remove), so for one database state both runs report the same integer."""
        for index in range(3):
            self._make_cancelled_unplaced(f'cancelled-unplaced-precision-{index}')

        dry_out = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=dry_out, stderr=StringIO())
        self.assertEqual(CalendarEvent.objects.count(), 3)
        real_out = StringIO()
        call_command('project_observation_calendar', stdout=real_out, stderr=StringIO())
        again_out = StringIO()
        call_command('project_observation_calendar', stdout=again_out, stderr=StringIO())

        self.assertEqual(_parse_summary(dry_out.getvalue())['LCO']['cancelled_unplaced'], 3)
        self.assertEqual(_parse_summary(real_out.getvalue())['LCO']['cancelled_unplaced'], 3)
        self.assertEqual(_parse_summary(again_out.getvalue())['LCO']['cancelled_unplaced'], 0)
        self.assertEqual(CalendarEvent.objects.count(), 0)

    def test_the_sweep_touches_only_the_records_own_url(self) -> None:
        """Adjacency: an ALLOC: event and another record's event on the same night survive."""
        alloc_event = CalendarEvent.objects.create(
            url='ALLOC:1:2026-09-01',
            title='[A] 2m0 allocation',
            start_time=datetime(2026, 9, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, tzinfo=dt_timezone.utc),
        )
        self._make_record('cancelled-unplaced-neighbour', status='PENDING')
        self._make_cancelled_unplaced('cancelled-unplaced-adjacent')

        call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())

        neighbour = ObservationRecord.objects.get(observation_id='cancelled-unplaced-neighbour')
        neighbour_url = op.event_url(neighbour, op.facility_for(neighbour))
        self.assertTrue(CalendarEvent.objects.filter(pk=alloc_event.pk).exists())
        self.assertTrue(CalendarEvent.objects.filter(url=neighbour_url).exists())
        self.assertEqual(CalendarEvent.objects.count(), 2)


class TestSweepSummaryLine(_ProjectObservationCalendarTestBase):
    """The shared summary formatter: key order, and FIX-06's dry-run site-lookup wording."""

    def _segments(self, output: str) -> list[str]:
        line = next(line for line in output.splitlines() if line.startswith('Done'))
        return line.split(' | ')[1:]

    def test_every_facility_segment_lists_the_counters_in_sweep_counter_keys_order(self) -> None:
        self._make_record('order-lco', facility='LCO')
        for args in (('--dry-run',), ()):
            with self.subTest(args=args):
                out = StringIO()
                call_command('project_observation_calendar', *args, stdout=out, stderr=StringIO())
                segments = self._segments(out.getvalue())
                self.assertEqual([segment.split(': ', 1)[0] for segment in segments], ['LCO', 'SOAR'])
                for segment in segments:
                    keys = re.findall(r'(\w+): ', segment.split(': ', 1)[1] + ', ')
                    self.assertEqual(tuple(keys), op.SWEEP_COUNTER_KEYS, segment)

    def test_real_run_prints_site_lookup_numbers(self) -> None:
        self._make_record('fix06-real', facility='LCO')
        out = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        output = out.getvalue()
        self.assertNotIn('not attempted', output)
        for segment in self._segments(output):
            self.assertRegex(segment, r'site_lookups: \d+, site_lookup_failed: \d+$')

    def test_dry_run_says_both_site_lookup_counters_were_not_attempted_for_every_facility(self) -> None:
        self._make_record('fix06-dry', facility='LCO')
        out = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=out, stderr=StringIO())
        segments = self._segments(out.getvalue())
        self.assertEqual(len(segments), 2)
        for segment in segments:
            self.assertTrue(
                segment.endswith('site_lookups: not attempted (dry run), site_lookup_failed: not attempted (dry run)'),
                segment,
            )

    def test_format_sweep_counters_wording(self) -> None:
        counters = {'LCO': dict.fromkeys(op.SWEEP_COUNTER_KEYS, 0)}
        counters['LCO'].update(cancelled_unplaced=2, site_lookups=1)
        self.assertEqual(
            op.format_sweep_counters(counters, dry_run=False),
            'LCO: created: 0, updated: 0, unchanged: 0, unprojectable: 0, cancelled_unplaced: 2, '
            'cancelled_unplaced_kept: 0, site_lookups: 1, site_lookup_failed: 0',
        )
        self.assertEqual(
            op.format_sweep_counters(counters, dry_run=True),
            'LCO: created: 0, updated: 0, unchanged: 0, unprojectable: 0, cancelled_unplaced: 2, '
            'cancelled_unplaced_kept: 0, site_lookups: not attempted (dry run), '
            'site_lookup_failed: not attempted (dry run)',
        )
        self.assertEqual(op.format_sweep_counters({}, dry_run=True), '')


class TestFailureIsolation(_ProjectObservationCalendarTestBase):
    def test_one_raising_record_is_reported_and_isolated_command_exits_0(self) -> None:
        good = self._make_record('fail-good')
        bad = self._make_record('fail-bad')
        original = op.event_fields_for

        def flaky(record, facility):
            if record.observation_id == bad.observation_id:
                raise RuntimeError('unexpected failure')
            return original(record, facility)

        err = StringIO()
        with patch('solsys_code.observation_projector.event_fields_for', side_effect=flaky):
            call_command('project_observation_calendar', stdout=StringIO(), stderr=err)

        self.assertIn('fail-bad', err.getvalue())
        good_facility = op.facility_for(good)
        self.assertTrue(CalendarEvent.objects.filter(url=good_facility.get_observation_url('fail-good')).exists())

    def test_missing_window_is_unprojectable_and_leaves_preexisting_event_untouched(self) -> None:
        record = self._make_record('missing-window', start=None, end=None)
        facility = op.facility_for(record)
        url = facility.get_observation_url('missing-window')
        stale_event = CalendarEvent.objects.create(
            url=url,
            title='pre-existing',
            description='untouched',
            start_time=datetime(2020, 1, 1, tzinfo=dt_timezone.utc),
            end_time=datetime(2020, 1, 2, tzinfo=dt_timezone.utc),
        )
        before = (stale_event.title, stale_event.description, stale_event.start_time, stale_event.end_time)

        err = StringIO()
        call_command('project_observation_calendar', stdout=StringIO(), stderr=err)

        stale_event.refresh_from_db()
        after = (stale_event.title, stale_event.description, stale_event.start_time, stale_event.end_time)
        self.assertEqual(before, after)
        self.assertIn('missing-window', err.getvalue())

    def test_write_failure_is_counted_unprojectable_not_updated(self) -> None:
        """CR-01: project_queryset() must count what project_record()'s write actually did,
        not what the preview predicted. A pre-existing duplicate-url CalendarEvent pair
        makes CalendarEvent.objects.get_or_create(url=...) raise MultipleObjectsReturned
        inside project_record() -- before the fix, project_queryset() discarded that
        outcome, counted the preview's 'updated' guess, and reported unprojectable: 0,
        failed: 0 for a record whose event was never touched."""
        record = self._make_record('sweep-dup-url')
        facility = op.facility_for(record)
        url = facility.get_observation_url('sweep-dup-url')
        for i in range(2):
            CalendarEvent.objects.create(
                url=url,
                title=f'dup {i}',
                start_time=datetime(2020, 1, 1, tzinfo=dt_timezone.utc),
                end_time=datetime(2020, 1, 2, tzinfo=dt_timezone.utc),
            )

        result = op.project_queryset(ObservationRecord.objects.filter(pk=record.pk))

        self.assertEqual(result['counters']['LCO']['unprojectable'], 1)
        self.assertEqual(result['counters']['LCO']['updated'], 0)
        self.assertEqual(len(result['rows']), 1)
        self.assertEqual(result['rows'][0]['action'], 'unprojectable')
        titles = set(CalendarEvent.objects.filter(url=url).values_list('title', flat=True))
        self.assertEqual(titles, {'dup 0', 'dup 1'})  # the write never touched either row

        out = StringIO()
        err = StringIO()
        call_command('project_observation_calendar', stdout=out, stderr=err)
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['failed'], 1)
        self.assertEqual(summary['LCO']['unprojectable'], 1)
        self.assertIn('sweep-dup-url', err.getvalue())

    def test_dry_run_agrees_with_the_real_run_on_a_duplicate_url_failure(self) -> None:
        """A duplicate-url CalendarEvent pair is a write failure --dry-run CAN see without
        writing: the real run's get_or_create() is certain to raise
        MultipleObjectsReturned. A --dry-run pass over this fixture must report
        unprojectable: 1 / failed: 1, the same outcome the real run that follows it
        reports -- not the preview's 'updated' guess, which is what a dry run without this
        detection would (wrongly) predict."""
        record = self._make_record('dry-dup-url')
        facility = op.facility_for(record)
        url = facility.get_observation_url('dry-dup-url')
        for i in range(2):
            CalendarEvent.objects.create(
                url=url,
                title=f'dup {i}',
                start_time=datetime(2020, 1, 1, tzinfo=dt_timezone.utc),
                end_time=datetime(2020, 1, 2, tzinfo=dt_timezone.utc),
            )

        dry_result = op.project_queryset(ObservationRecord.objects.filter(pk=record.pk), dry_run=True)

        self.assertEqual(dry_result['counters']['LCO']['unprojectable'], 1)
        self.assertEqual(dry_result['counters']['LCO']['updated'], 0)
        self.assertEqual(len(dry_result['rows']), 1)
        self.assertEqual(dry_result['rows'][0]['action'], 'unprojectable')
        titles_after_dry_run = set(CalendarEvent.objects.filter(url=url).values_list('title', flat=True))
        self.assertEqual(titles_after_dry_run, {'dup 0', 'dup 1'})  # dry run wrote nothing

        out = StringIO()
        err = StringIO()
        call_command('project_observation_calendar', '--dry-run', stdout=out, stderr=err)
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['failed'], 1)
        self.assertEqual(summary['LCO']['unprojectable'], 1)
        self.assertIn('dry-dup-url', err.getvalue())

        # The real run over the same fixture must agree with what --dry-run just reported.
        real_result = op.project_queryset(ObservationRecord.objects.filter(pk=record.pk))
        self.assertEqual(real_result['counters']['LCO']['unprojectable'], 1)
        self.assertEqual(real_result['rows'][0]['action'], dry_result['rows'][0]['action'])


class TestNamespaceIsolation(_ProjectObservationCalendarTestBase):
    def test_run_gem_and_blank_url_events_are_untouched_by_a_sweep(self) -> None:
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
        snapshot = {
            event.pk: (
                event.url,
                event.title,
                event.description,
                event.start_time,
                event.end_time,
                event.telescope,
                event.instrument,
            )
            for event in (run_event, gem_event, blank_url_event)
        }

        self._make_record('namespace-isolation-record')
        call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())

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


class TestProjectQuerysetOrdering(_ProjectObservationCalendarTestBase):
    """project_queryset()'s own row order -- tested directly rather than through the command,
    since the command does not print a per-row line for every record."""

    def test_rows_are_returned_in_primary_key_order(self) -> None:
        third = self._make_record('order-c')
        first = self._make_record('order-a')
        second = self._make_record('order-b')
        self.assertLess(third.pk, first.pk)
        self.assertLess(first.pk, second.pk)

        records = ObservationRecord.objects.filter(pk__in=[third.pk, first.pk, second.pk])
        result = op.project_queryset(records)

        self.assertEqual(
            [row['observation_id'] for row in result['rows']],
            ['order-c', 'order-a', 'order-b'],
        )


class TestObservedSiteLookup(_ProjectObservationCalendarTestBase):
    """resolve_observed_site()/the sweep's pre_fields_hook wiring -- the D-07/D-08 one-time
    observed-site lookup. No test performs a real HTTP call."""

    def _make_observed_record(
        self,
        observation_id: str,
        facility: str = 'LCO',
        instrument_type: str = '2M0-SCICAM-MUSCAT',
        *,
        scheduled_start: datetime | None = None,
        scheduled_end: datetime | None = None,
    ) -> ObservationRecord:
        """Create a COMPLETED, with-block record via a NORMAL save (receiver connected).

        Unlike ``_make_record()``, this deliberately does NOT disconnect the post_save
        receiver: the sweep's own site-lookup tests need the base event to already exist
        (with the coarse token, from this creation save) before the sweep runs, so that the
        sweep's own action is 'updated' -- the title/telescope actually changing -- rather
        than 'created', which would be the case for a record whose FIRST-ever event write is
        the sweep itself (per D-08's "that same first sweep counts the record updated").
        """
        return ObservationRecord.objects.create(
            target=self.target,
            facility=facility,
            observation_id=observation_id,
            status='COMPLETED',
            scheduled_start=scheduled_start or datetime(2026, 9, 6, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=scheduled_end or datetime(2026, 9, 6, 10, 19, tzinfo=dt_timezone.utc),
            parameters={
                'proposal': 'TESTPROP',
                'instrument_type': instrument_type,
                'start': '2026-09-01T00:00:00',
                'end': '2026-09-02T00:00:00',
            },
        )

    def test_first_sweep_resolves_site_once_and_counts_updated_and_site_lookups(self) -> None:
        record = self._make_observed_record('site-first')

        with patch(
            'solsys_code.calendar_utils.make_request',
            return_value=observations_block_response(site='coj', telescope='2m0a', state='COMPLETED'),
        ) as mocked:
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())
            self.assertEqual(mocked.call_count, 1)

        record.refresh_from_db()
        self.assertEqual(record.parameters['observed_site'], 'coj')
        self.assertEqual(record.parameters['observed_telescope'], '2m0a')
        self.assertEqual(record.parameters['observed_enclosure'], 'doma')

        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookups'], 1)
        self.assertEqual(summary['LCO']['updated'], 1)
        self.assertEqual(summary['LCO']['created'], 0)

        facility = op.facility_for(record)
        event = CalendarEvent.objects.get(url=facility.get_observation_url('site-first'))
        self.assertEqual(event.telescope, 'FTS')
        self.assertTrue(event.title.startswith('[O] FTS '))

    def test_the_observed_site_comes_from_the_block_the_records_times_came_from(self) -> None:
        """WR-21, Pitfall 3 and review IN-33 (2): the telescope comes from the block whose start is the record's
        stored scheduled start, whichever rule stored the times. The portal lists a block that took data (coj) and a
        leftover pending block (ogg); a record stored with the pending block's times (as TOM Toolkit's rule stores
        them) names ogg, one stored with the took-data block's times names coj, and one whose times match no listed
        block gets the rule's choice for a finished request (coj)."""
        failed = self._make_observed_record(
            'site-on-failed',
            scheduled_start=datetime(2026, 7, 12, 8, 55, 50, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 12, 15, 0, 31, tzinfo=dt_timezone.utc),
        )
        pending = self._make_observed_record(
            'site-on-pending',
            scheduled_start=datetime(2026, 9, 7, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 7, 10, 19, tzinfo=dt_timezone.utc),
        )
        neither = self._make_observed_record('site-on-neither')
        response = MagicMock()
        response.json.return_value = [
            dict(REAL_FAILED_BLOCKS['4253588']),
            {
                'site': 'ogg',
                'enclosure': 'clma',
                'telescope': '2m0a',
                'state': 'PENDING',
                'start': '2026-09-07T10:00:00Z',
                'end': '2026-09-07T10:19:00Z',
            },
        ]

        with patch('solsys_code.calendar_utils.make_request', return_value=response) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
            self.assertEqual(mocked.call_count, 3)
            # For contrast: the default, the order for a request that can still run, names the pending block.
            default_block = resolve_placement_block('site-on-neither', op.facility_for(neither))

        for record, site, telescope in ((failed, 'coj', 'FTS'), (pending, 'ogg', 'FTN'), (neither, 'coj', 'FTS')):
            with self.subTest(observation_id=record.observation_id):
                record.refresh_from_db()
                self.assertEqual(record.parameters['observed_site'], site)
                self.assertEqual(record.parameters['observed_telescope'], '2m0a')
                event = CalendarEvent.objects.get(
                    url=op.facility_for(record).get_observation_url(record.observation_id)
                )
                self.assertEqual(event.telescope, telescope)
                self.assertTrue(event.title.startswith(f'[O] {telescope} '))
        event = CalendarEvent.objects.get(url=op.facility_for(pending).get_observation_url('site-on-pending'))
        self.assertEqual(event.start_time, datetime(2026, 9, 7, 10, 0, tzinfo=dt_timezone.utc))
        self.assertEqual(default_block['site'], 'ogg')

    def test_the_documented_correction_moves_a_record_to_the_rules_block_and_then_its_telescope(self) -> None:
        """WR-22 and A-45: the runbook's two-step correction of a finished record that holds a leftover pending
        block's times. Step 1, ``update_observation_status()``, stores FOMO's block in one save; the stored
        telescope stays until step 2 removes the three observed-site parameters, and then one sweep looks it up
        again from the block the new times came from."""
        pending_block = {
            'site': 'ogg',
            'enclosure': 'clma',
            'telescope': '2m0a',
            'state': 'PENDING',
            'start': '2026-09-07T10:00:00Z',
            'end': '2026-09-07T10:19:00Z',
        }
        blocks = [dict(REAL_FAILED_BLOCKS['4253588']), pending_block]
        record = self._make_observed_record(
            '4253588',
            scheduled_start=datetime(2026, 9, 7, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 9, 7, 10, 19, tzinfo=dt_timezone.utc),
        )
        record.parameters.update({'observed_site': 'ogg', 'observed_telescope': '2m0a', 'observed_enclosure': 'clma'})
        record.save(update_fields=['parameters'])
        event_url = op.facility_for(record).get_observation_url('4253588')

        # Step 1: FOMO's facility stores the block FOMO's rule chooses, with the request's state.
        with patch(
            'solsys_code.observation_blocks.make_request',
            side_effect=portal_side_effect({'4253588': 'COMPLETED'}, {'4253588': blocks}),
        ):
            FomoLCOFacility().update_observation_status('4253588')
        record.refresh_from_db()
        self.assertEqual(record.scheduled_start, datetime(2026, 7, 12, 8, 55, 50, tzinfo=dt_timezone.utc))

        # The stored telescope is not looked up again, so the sweep makes no portal call and keeps 'ogg'.
        response = MagicMock()
        response.json.return_value = blocks
        with patch('solsys_code.calendar_utils.make_request', return_value=response) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
            self.assertEqual(mocked.call_count, 0)
        record.refresh_from_db()
        self.assertEqual(record.parameters['observed_site'], 'ogg')
        self.assertEqual(CalendarEvent.objects.get(url=event_url).telescope, 'FTN')

        # Step 2: remove the three observed-site parameters; one sweep looks the telescope up again.
        for key in ('observed_site', 'observed_telescope', 'observed_enclosure'):
            record.parameters.pop(key)
        record.save(update_fields=['parameters'])
        with patch('solsys_code.calendar_utils.make_request', return_value=response) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
            self.assertEqual(mocked.call_count, 1)
        record.refresh_from_db()
        self.assertEqual(record.parameters['observed_site'], 'coj')
        event = CalendarEvent.objects.get(url=event_url)
        self.assertEqual(event.telescope, 'FTS')
        self.assertEqual(event.start_time, datetime(2026, 7, 12, 8, 55, 50, tzinfo=dt_timezone.utc))

    def test_second_sweep_issues_no_portal_call_and_reports_unchanged(self) -> None:
        self._make_observed_record('site-second')
        with patch(
            'solsys_code.calendar_utils.make_request',
            return_value=observations_block_response(site='coj', telescope='2m0a', state='COMPLETED'),
        ):
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())

        with patch('solsys_code.calendar_utils.make_request') as mocked:
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())
            mocked.assert_not_called()

        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookups'], 0)
        self.assertEqual(summary['LCO']['unchanged'], 1)
        self.assertEqual(summary['LCO']['updated'], 0)

    def test_none_block_and_unmapped_pair_both_count_site_lookup_failed_and_are_retried(self) -> None:
        none_block_record = self._make_observed_record('site-none-block')
        unmapped_record = self._make_observed_record('site-unmapped')

        with patch(
            'solsys_code.calendar_utils.make_request',
            side_effect=[
                requests.exceptions.Timeout,
                observations_block_response(site='zzz', telescope='9x9x', state='COMPLETED'),
            ],
        ):
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())

        none_block_record.refresh_from_db()
        unmapped_record.refresh_from_db()
        self.assertNotIn('observed_site', none_block_record.parameters)
        self.assertNotIn('observed_site', unmapped_record.parameters)

        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookup_failed'], 2)
        self.assertEqual(summary['LCO']['site_lookups'], 0)

        for record in (none_block_record, unmapped_record):
            facility = op.facility_for(record)
            event = CalendarEvent.objects.get(url=facility.get_observation_url(record.observation_id))
            self.assertEqual(event.telescope, 'LCO-2m0')

        # Retried on the next sweep -- both succeed this time.
        with patch(
            'solsys_code.calendar_utils.make_request',
            side_effect=[
                observations_block_response(site='coj', telescope='2m0a', state='COMPLETED'),
                observations_block_response(site='ogg', telescope='2m0a', state='COMPLETED'),
            ],
        ):
            second_out = StringIO()
            call_command('project_observation_calendar', stdout=second_out, stderr=StringIO())
        second_summary = _parse_summary(second_out.getvalue())
        self.assertEqual(second_summary['LCO']['site_lookups'], 2)
        self.assertEqual(second_summary['LCO']['site_lookup_failed'], 0)

    def test_pending_record_never_triggers_a_lookup(self) -> None:
        self._make_record('site-pending', status='PENDING')
        with patch('solsys_code.calendar_utils.make_request') as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
            mocked.assert_not_called()

    def test_dry_run_performs_no_lookup_and_writes_nothing_to_parameters(self) -> None:
        record = self._make_observed_record('site-dry-run')
        with patch('solsys_code.calendar_utils.make_request') as mocked:
            call_command('project_observation_calendar', '--dry-run', stdout=StringIO(), stderr=StringIO())
            mocked.assert_not_called()
        record.refresh_from_db()
        self.assertNotIn('observed_site', record.parameters)

    def test_failure_message_is_fixed_and_never_leaks_exception_content(self) -> None:
        self._make_observed_record('site-leak')
        leak_marker = 'LEAK_MARKER_apikey_body'
        with patch(
            'solsys_code.calendar_utils.make_request',
            side_effect=ImproperCredentialsException(f'OCS: {leak_marker}'),
        ):
            err = StringIO()
            call_command('project_observation_calendar', stdout=StringIO(), stderr=err)
        error_output = err.getvalue()
        self.assertNotIn(leak_marker, error_output)
        self.assertIn('site-leak', error_output)

    def test_resolve_observed_site_returns_none_none_for_non_terminal_stage(self) -> None:
        record = self._make_record('site-direct-queued', status='PENDING')
        facility = op.facility_for(record)
        increment, message = resolve_observed_site(record, facility)
        self.assertIsNone(increment)
        self.assertIsNone(message)

    def test_resolve_observed_site_returns_none_none_when_already_resolved(self) -> None:
        record = self._make_observed_record('site-direct-resolved')
        record.parameters['observed_site'] = 'coj'
        record.save(update_fields=['parameters'])
        facility = op.facility_for(record)
        increment, message = resolve_observed_site(record, facility)
        self.assertIsNone(increment)
        self.assertIsNone(message)


_RESOLVE_PLACEMENT_BLOCK = 'solsys_code.management.commands.project_observation_calendar.resolve_placement_block'


def _block_with_time_completed(time_completed: float, state: str = 'FAILED') -> dict:
    """One portal block whose only configuration reports ``time_completed`` seconds."""
    return {
        'site': 'coj',
        'enclosure': 'clma',
        'telescope': '2m0a',
        'state': state,
        'start': '2026-07-12T08:55:50Z',
        'end': '2026-07-12T15:00:31Z',
        'configuration_statuses': [{'state': state, 'summary': {'time_completed': time_completed}}],
    }


class TestTookDataLookup(_ProjectObservationCalendarTestBase):
    """FIX-15: the sweep's one-time took-data lookup for a WINDOW_EXPIRED record holding both stored times, and
    the ``[o]`` Part observed title it leads to. ``resolve_placement_block`` is mocked; no test makes an HTTP call."""

    STORED_START = datetime(2026, 7, 12, 8, 55, 50, tzinfo=dt_timezone.utc)
    STORED_END = datetime(2026, 7, 12, 15, 0, 31, tzinfo=dt_timezone.utc)

    def _make_expired_record(
        self, observation_id: str, *, with_times: bool = True, **extra_parameters
    ) -> ObservationRecord:
        """Create a WINDOW_EXPIRED LCO record through a normal save, so its ``[X]`` event exists before the sweep."""
        parameters = {
            'proposal': 'TESTPROP',
            'instrument_type': '2M0-SCICAM-MUSCAT',
            'start': '2026-07-11T00:00:00',
            'end': '2026-07-13T00:00:00',
        }
        parameters.update(extra_parameters)
        return ObservationRecord.objects.create(
            target=self.target,
            facility='LCO',
            observation_id=observation_id,
            status='WINDOW_EXPIRED',
            scheduled_start=self.STORED_START if with_times else None,
            scheduled_end=self.STORED_END if with_times else None,
            parameters=parameters,
        )

    def _event(self, record: ObservationRecord) -> CalendarEvent:
        return CalendarEvent.objects.get(url=op.facility_for(record).get_observation_url(record.observation_id))

    def test_an_expired_request_whose_block_took_data_reads_part_observed_after_one_sweep(self) -> None:
        record = self._make_expired_record('took-data-tracer')
        self.assertTrue(self._event(record).title.startswith('[X] '))

        with patch(_RESOLVE_PLACEMENT_BLOCK, return_value=_block_with_time_completed(120.0)) as mocked:
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        mocked.assert_called_once()
        args, kwargs = mocked.call_args
        self.assertEqual(args[0], 'took-data-tracer')
        self.assertIs(kwargs['request_finished'], True)
        self.assertEqual(kwargs['stored_start'], self.STORED_START)

        record.refresh_from_db()
        self.assertIs(record.parameters['took_data'], True)
        event = self._event(record)
        self.assertEqual(event.title, f'[o] {event.telescope} {self.target.name}')
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookups'], 1)
        self.assertEqual(summary['LCO']['site_lookup_failed'], 0)
        self.assertEqual(summary['LCO']['updated'], 1)

    def test_a_second_sweep_makes_no_lookup_and_leaves_the_record_unchanged(self) -> None:
        record = self._make_expired_record('took-data-second-sweep')
        with patch(_RESOLVE_PLACEMENT_BLOCK, return_value=_block_with_time_completed(120.0)):
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())

        with patch(_RESOLVE_PLACEMENT_BLOCK) as mocked:
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        mocked.assert_not_called()
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookups'], 0)
        self.assertEqual(summary['LCO']['unchanged'], 1)
        record.refresh_from_db()
        self.assertTrue(self._event(record).title.startswith('[o] '))

    def test_a_stored_block_that_took_no_data_stores_false_keeps_x_and_is_not_looked_up_again(self) -> None:
        """A leftover PENDING block at the stored start: ``took_data`` False is stored and is final."""
        record = self._make_expired_record('took-data-pending-leftover')
        with patch(_RESOLVE_PLACEMENT_BLOCK, return_value=_block_with_time_completed(0.0, state='PENDING')):
            out = StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=StringIO())
        self.assertEqual(_parse_summary(out.getvalue())['LCO']['site_lookups'], 1)
        record.refresh_from_db()
        self.assertIs(record.parameters['took_data'], False)
        self.assertTrue(self._event(record).title.startswith('[X] '))

        with patch(_RESOLVE_PLACEMENT_BLOCK) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        mocked.assert_not_called()

    def test_a_failed_lookup_stores_nothing_counts_a_failure_and_is_retried_next_sweep(self) -> None:
        record = self._make_expired_record('took-data-failed-lookup')
        with patch(_RESOLVE_PLACEMENT_BLOCK, return_value=None):
            out, err = StringIO(), StringIO()
            call_command('project_observation_calendar', stdout=out, stderr=err)
        summary = _parse_summary(out.getvalue())
        self.assertEqual(summary['LCO']['site_lookup_failed'], 1)
        self.assertEqual(summary['LCO']['site_lookups'], 0)
        self.assertIn("observation_id='took-data-failed-lookup'", err.getvalue())
        record.refresh_from_db()
        self.assertNotIn('took_data', record.parameters)
        self.assertTrue(self._event(record).title.startswith('[X] '))

        with patch(_RESOLVE_PLACEMENT_BLOCK, return_value=_block_with_time_completed(120.0)) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        mocked.assert_called_once()
        record.refresh_from_db()
        self.assertIs(record.parameters['took_data'], True)

    def test_a_record_already_holding_took_data_is_never_looked_up(self) -> None:
        for observation_id, took_data in (('took-data-stored-true', True), ('took-data-stored-false', False)):
            self._make_expired_record(observation_id, took_data=took_data)
        with patch(_RESOLVE_PLACEMENT_BLOCK) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        mocked.assert_not_called()

    def test_an_expired_record_without_both_stored_times_is_never_looked_up_and_keeps_x(self) -> None:
        record = self._make_expired_record('took-data-never-scheduled', with_times=False)
        with patch(_RESOLVE_PLACEMENT_BLOCK) as mocked:
            call_command('project_observation_calendar', stdout=StringIO(), stderr=StringIO())
        mocked.assert_not_called()
        record.refresh_from_db()
        self.assertNotIn('took_data', record.parameters)
        self.assertTrue(self._event(record).title.startswith('[X] '))

    def test_a_dry_run_makes_no_took_data_lookup(self) -> None:
        record = self._make_expired_record('took-data-dry-run')
        with patch(_RESOLVE_PLACEMENT_BLOCK) as mocked:
            call_command('project_observation_calendar', '--dry-run', stdout=StringIO(), stderr=StringIO())
        mocked.assert_not_called()
        record.refresh_from_db()
        self.assertNotIn('took_data', record.parameters)
