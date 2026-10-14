"""PROJ-01/PROJ-02/TRIG-01/TRIG-02: the tracer's end-to-end proof that a real
``ObservationRecord.save()`` reaches a real ``CalendarEvent``/``CalendarEventMeta`` row, and
that a second save that only sets the schedule fields narrows that same event in place --
the exact path TOM's own ``observation_change_state`` hook misses (spike 001b scenario S1),
and the real ``updatestatus`` path (spike 001b scenario S4).
"""

from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4
from zoneinfo import ZoneInfo

from django.contrib.auth.models import User
from django.db import OperationalError, transaction
from django.test import TestCase
from tom_calendar.models import CalendarEvent
from tom_observations.facilities.lco import LCOFacility
from tom_observations.models import ObservationGroup, ObservationRecord
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import observation_projector
from solsys_code.allocation_projector import allocation_events
from solsys_code.campaign_reconciler import reconcile_run
from solsys_code.models import CalendarEventMeta, CampaignRun, CampaignRunObservation
from solsys_code.observation_projector import facility_for
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.telescope_runs import observing_night


class ObservationProjectorSignalsTestCase(TestCase):
    """Shared fixture: a queued LCO ObservationRecord for the KEY2026B-004 proposal."""

    def setUp(self) -> None:
        self.target = NonSiderealTargetFactory.create()
        self.window_start = datetime(2026, 9, 15, 22, 0, tzinfo=dt_timezone.utc)
        self.window_end = datetime(2026, 9, 16, 6, 0, tzinfo=dt_timezone.utc)
        self.record = ObservationRecord.objects.create(
            target=self.target,
            facility='LCO',
            observation_id='projector-signals-001',
            status='PENDING',
            scheduled_start=None,
            scheduled_end=None,
            parameters={
                'proposal': 'KEY2026B-004',
                'start': self.window_start.isoformat(),
                'end': self.window_end.isoformat(),
                'instrument_type': '2M0-SCICAM-MUSCAT',
            },
        )


class TestPostSaveReceiver(ObservationProjectorSignalsTestCase):
    """S1 (spike 001b): a schedule-only save narrows the record's own event in place."""

    def test_create_projects_a_queued_event_over_the_request_window(self) -> None:
        url = LCOFacility().get_observation_url(self.record.observation_id)
        events = CalendarEvent.objects.filter(url=url)
        self.assertEqual(events.count(), 1)
        event = events.get()
        self.assertEqual(event.start_time, self.window_start)
        self.assertEqual(event.end_time, self.window_end)
        self.assertTrue(event.title.startswith('[Q] '))

    def test_schedule_only_save_narrows_the_same_event_row(self) -> None:
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        original_pk = event.pk

        block_start = datetime(2026, 9, 16, 1, 0, tzinfo=dt_timezone.utc)
        block_end = block_start + timedelta(minutes=19)
        self.record.scheduled_start = block_start
        self.record.scheduled_end = block_end
        self.record.save()

        event.refresh_from_db()
        self.assertEqual(event.pk, original_pk)
        self.assertEqual(CalendarEvent.objects.filter(url=url).count(), 1)
        self.assertEqual(event.start_time, block_start)
        self.assertEqual(event.end_time, block_end)
        self.assertTrue(event.title.startswith('[S] '))

    def test_companion_row_links_to_record_and_is_verified(self) -> None:
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.observation_record_id, self.record.pk)
        self.assertTrue(meta.is_verified)

    def test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event(self) -> None:
        """FIX-14 on the post_save path: a request cancelled before any block was placed loses
        its [Q] event and companion row on its own save; a second save mints nothing."""
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        real_project_record = observation_projector.project_record
        results = []

        def spy(record):
            result = real_project_record(record)
            results.append(result)
            return result

        with patch.object(observation_projector, 'project_record', side_effect=spy):
            self.record.status = 'CANCELED'
            self.record.save()
            self.record.save()

        self.assertEqual(results, [('removed', 'cancelled-unplaced'), ('unchanged', 'cancelled-unplaced')])
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())
        self.assertFalse(CalendarEventMeta.objects.filter(event_id=event.pk).exists())
        self.assertFalse(CalendarEventMeta.objects.filter(observation_record=self.record).exists())


class TestUpdateObservationStatusPath(ObservationProjectorSignalsTestCase):
    """S4 (spike 001b): the real ``updatestatus`` path -- no command run, receiver only."""

    def test_updatestatus_narrows_the_event_with_no_command_run(self) -> None:
        """G-34-2: OCSFacility.get_observation_status() returns the portal's raw ISO-8601
        strings (trailing 'Z'), not datetime objects -- this is the real contract a
        BaseObservationFacility.update_observation_status() save exercises, and the one
        the pre-G-34-2 version of this test (datetime-valued fake) never caught."""
        block_start = datetime(2026, 9, 16, 2, 0, tzinfo=dt_timezone.utc)
        block_end = block_start + timedelta(minutes=19)

        original_get_status = LCOFacility.get_observation_status

        def fake_get_observation_status(self, observation_id):
            return {
                'state': 'PENDING',
                'scheduled_start': block_start.isoformat().replace('+00:00', 'Z'),
                'scheduled_end': block_end.isoformat().replace('+00:00', 'Z'),
            }

        LCOFacility.get_observation_status = fake_get_observation_status
        try:
            with self.assertNoLogs('solsys_code.observation_projector', level='WARNING'):
                LCOFacility().update_observation_status(self.record.observation_id)
        finally:
            LCOFacility.get_observation_status = original_get_status

        url = LCOFacility().get_observation_url(self.record.observation_id)
        self.assertEqual(CalendarEvent.objects.filter(url=url).count(), 1)
        event = CalendarEvent.objects.get(url=url)
        self.assertEqual(event.start_time, block_start)
        self.assertEqual(event.end_time, block_end)
        self.assertTrue(event.title.startswith('[S] '))

    def test_updatestatus_with_datetime_valued_facility_still_narrows_the_event(self) -> None:
        """Task 1 rewrote this class's only test to feed portal ISO strings; this keeps the
        datetime-valued case covered too -- both value types a facility might present stay
        exercised."""
        block_start = datetime(2026, 9, 16, 3, 0, tzinfo=dt_timezone.utc)
        block_end = block_start + timedelta(minutes=19)

        original_get_status = LCOFacility.get_observation_status

        def fake_get_observation_status(self, observation_id):
            return {'state': 'PENDING', 'scheduled_start': block_start, 'scheduled_end': block_end}

        LCOFacility.get_observation_status = fake_get_observation_status
        try:
            with self.assertNoLogs('solsys_code.observation_projector', level='WARNING'):
                LCOFacility().update_observation_status(self.record.observation_id)
        finally:
            LCOFacility.get_observation_status = original_get_status

        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        self.assertEqual(event.start_time, block_start)
        self.assertEqual(event.end_time, block_end)
        self.assertTrue(event.title.startswith('[S] '))

    def test_updatestatus_event_span_matches_the_reloaded_record_no_churn(self) -> None:
        """The no-churn guarantee: the window the receiver wrote from the in-memory portal
        strings is the same window the sweep would later compute from the stored row, so
        the receiver and the sweep cannot fight over the same event."""
        block_start = datetime(2026, 9, 16, 4, 0, tzinfo=dt_timezone.utc)
        block_end = block_start + timedelta(minutes=19)

        original_get_status = LCOFacility.get_observation_status

        def fake_get_observation_status(self, observation_id):
            return {
                'state': 'PENDING',
                'scheduled_start': block_start.isoformat().replace('+00:00', 'Z'),
                'scheduled_end': block_end.isoformat().replace('+00:00', 'Z'),
            }

        LCOFacility.get_observation_status = fake_get_observation_status
        try:
            LCOFacility().update_observation_status(self.record.observation_id)
        finally:
            LCOFacility.get_observation_status = original_get_status

        self.record.refresh_from_db()
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        self.assertEqual(event.start_time, self.record.scheduled_start)
        self.assertEqual(event.end_time, self.record.scheduled_end)

    def test_updatestatus_with_unparseable_schedule_value_leaves_the_event_untouched(self) -> None:
        """WR-04: a schedule value the projector's own coercion rejects -- a bare ISO date
        with no time component, which Django's DateTimeField itself accepts (as midnight)
        and so reaches the post_save receiver as a genuine in-memory string -- must not
        raise out of save() and must leave the pre-existing (queued) event untouched. A
        calendar-layer projection failure must never cost the operator their record save
        (TRIG-02), and the record is logged as unprojectable rather than silently drawing
        the wrong window."""
        original_get_status = LCOFacility.get_observation_status

        def fake_get_observation_status(self, observation_id):
            return {
                'state': 'PENDING',
                'scheduled_start': '2026-09-16',
                'scheduled_end': '2026-09-16T05:19:00Z',
            }

        LCOFacility.get_observation_status = fake_get_observation_status
        try:
            with self.assertLogs('solsys_code.observation_projector', level='WARNING') as logs:
                LCOFacility().update_observation_status(self.record.observation_id)  # must not raise
        finally:
            LCOFacility.get_observation_status = original_get_status

        self.assertTrue(any('unprojectable' in message for message in logs.output))
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        self.assertEqual(event.start_time, self.window_start)
        self.assertEqual(event.end_time, self.window_end)
        self.assertTrue(event.title.startswith('[Q] '))


class TestGroupMembershipReceiver(ObservationProjectorSignalsTestCase):
    """D-15/Pattern 3: the m2m_changed receiver closes the add-after-save gap."""

    def test_group_add_after_save_sets_observation_group(self) -> None:
        group = ObservationGroup.objects.create(name='signals-group-add')
        group.observation_records.add(self.record)

        meta = CalendarEventMeta.objects.get(observation_record=self.record)
        self.assertEqual(meta.observation_group_id, group.pk)

    def test_group_remove_clears_observation_group(self) -> None:
        group = ObservationGroup.objects.create(name='signals-group-remove')
        group.observation_records.add(self.record)
        group.observation_records.remove(self.record)

        meta = CalendarEventMeta.objects.get(observation_record=self.record)
        self.assertIsNone(meta.observation_group_id)

    def test_group_clear_reprojects_every_former_member(self) -> None:
        other_record = ObservationRecord.objects.create(
            target=self.target,
            facility='LCO',
            observation_id='projector-signals-002',
            status='PENDING',
            parameters={
                'proposal': 'KEY2026B-004',
                'start': self.window_start.isoformat(),
                'end': self.window_end.isoformat(),
                'instrument_type': '2M0-SCICAM-MUSCAT',
            },
        )
        group = ObservationGroup.objects.create(name='signals-group-clear')
        group.observation_records.add(self.record, other_record)
        group.observation_records.clear()

        meta = CalendarEventMeta.objects.get(observation_record=self.record)
        other_meta = CalendarEventMeta.objects.get(observation_record=other_record)
        self.assertIsNone(meta.observation_group_id)
        self.assertIsNone(other_meta.observation_group_id)

    def test_reverse_direction_add_sets_the_link_too(self) -> None:
        group = ObservationGroup.objects.create(name='signals-group-reverse-add')
        self.record.observationgroup_set.add(group)

        meta = CalendarEventMeta.objects.get(observation_record=self.record)
        self.assertEqual(meta.observation_group_id, group.pk)

    def test_group_add_with_write_failure_logs_a_membership_specific_warning(self) -> None:
        """A record whose event write fails during a membership change (here: a
        pre-existing duplicate-url CalendarEvent making get_or_create() raise
        MultipleObjectsReturned inside project_record()) must not raise, must leave the
        membership change itself intact, and must log a warning naming the membership
        change as the trigger -- on top of project_record()'s own generic warning, not
        instead of it."""
        from solsys_code import observation_projector as op

        facility = op.facility_for(self.record)
        url = facility.get_observation_url(self.record.observation_id)
        # self.record already has its own projector-owned event (created by the fixture's
        # own ObservationRecord.objects.create() post_save call); adding a second row at
        # the same url reproduces the duplicate-url condition get_or_create() cannot
        # tolerate.
        CalendarEvent.objects.create(
            url=url,
            title='pre-existing duplicate',
            start_time=self.window_start,
            end_time=self.window_end,
        )

        group = ObservationGroup.objects.create(name='signals-group-write-failure')
        with self.assertLogs('solsys_code.observation_projector', level='WARNING') as logs:
            group.observation_records.add(self.record)  # must not raise

        self.assertIn(self.record, group.observation_records.all())
        joined = '\n'.join(logs.output)
        self.assertIn(f'unprojectable observation_id={self.record.observation_id!r}', joined)
        self.assertIn(
            f'group membership change left observation_id={self.record.observation_id!r} unprojectable', joined
        )

    def test_gemini_record_added_to_group_writes_no_calendar_event(self) -> None:
        gem_record = ObservationRecord.objects.create(
            target=self.target,
            facility='GEM',
            observation_id='signals-gemini-group-member',
            status='PENDING',
            parameters={},
        )
        group = ObservationGroup.objects.create(name='signals-group-gemini')
        group.observation_records.add(gem_record)

        self.assertFalse(CalendarEventMeta.objects.filter(observation_record=gem_record).exists())


class TestRecordDeleteReceiver(ObservationProjectorSignalsTestCase):
    """D-14/Pattern 4: pre_delete removes only the record's own projector-owned event."""

    def test_delete_deletes_owned_event_and_companion_row(self) -> None:
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event_pk = CalendarEvent.objects.get(url=url).pk

        self.record.delete()

        self.assertFalse(CalendarEvent.objects.filter(pk=event_pk).exists())
        self.assertFalse(CalendarEventMeta.objects.filter(event_id=event_pk).exists())

    def test_delete_leaves_a_run_prefixed_companion_event_alive(self) -> None:
        # ALLOC: (not RUN:) is the live per-night key form after 35-01/35-02 -- this test
        # keeps guarding a key form a real writer (allocation_projector.py) produces.
        url = LCOFacility().get_observation_url(self.record.observation_id)
        own_meta = CalendarEventMeta.objects.get(event__url=url)
        own_meta.observation_record = None
        own_meta.save()

        run_event = CalendarEvent.objects.create(
            url='ALLOC:42:2026-09-15',
            title='[CANCELLED] allocation-owned',
            description='',
            start_time=datetime(2026, 9, 15, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 16, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=run_event, observation_record=self.record)

        self.record.delete()

        self.assertTrue(CalendarEvent.objects.filter(pk=run_event.pk).exists())

    def test_delete_with_no_companion_row_raises_nothing(self) -> None:
        record = ObservationRecord.objects.create(
            target=self.target,
            facility='LCO',
            observation_id='signals-delete-no-companion',
            status='PENDING',
            parameters={'proposal': 'NOWINDOW'},  # no start/end -> unprojectable, no companion row
        )
        self.assertFalse(CalendarEventMeta.objects.filter(observation_record=record).exists())

        record.delete()  # must not raise

        self.assertFalse(ObservationRecord.objects.filter(observation_id='signals-delete-no-companion').exists())


class TestReceiverSafetyContract(ObservationProjectorSignalsTestCase):
    """TRIG-02: no receiver may ever abort the operation that triggered it."""

    def test_raising_projector_does_not_block_a_save(self) -> None:
        with patch('solsys_code.observation_projector.project_record', side_effect=RuntimeError('boom')):
            self.record.status = 'COMPLETED'
            self.record.save()  # must not raise
        self.assertEqual(ObservationRecord.objects.get(pk=self.record.pk).status, 'COMPLETED')

    def test_raising_projector_does_not_block_a_group_membership_change(self) -> None:
        group = ObservationGroup.objects.create(name='signals-safety-group')
        with patch('solsys_code.observation_projector.project_record', side_effect=RuntimeError('boom')):
            group.observation_records.add(self.record)  # must not raise
        self.assertIn(self.record, group.observation_records.all())

    def test_raising_projector_does_not_block_a_delete(self) -> None:
        with patch('solsys_code.observation_projector.facility_for', side_effect=RuntimeError('boom')):
            self.record.delete()  # must not raise
        self.assertFalse(ObservationRecord.objects.filter(pk=self.record.pk).exists())

    def test_raw_save_writes_no_calendar_event(self) -> None:
        from solsys_code.observation_projector import receiver_on_record_save

        unsaved = ObservationRecord(
            target=self.target,
            facility='LCO',
            observation_id='signals-raw-save',
            status='PENDING',
            parameters={
                'proposal': 'KEY2026B-004',
                'start': self.window_start.isoformat(),
                'end': self.window_end.isoformat(),
                'instrument_type': '2M0-SCICAM-MUSCAT',
            },
        )
        receiver_on_record_save(sender=ObservationRecord, instance=unsaved, created=True, raw=True)

        url = LCOFacility().get_observation_url('signals-raw-save')
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())

    def test_queryset_update_bypasses_the_receiver_and_writes_no_new_event(self) -> None:
        url = LCOFacility().get_observation_url(self.record.observation_id)
        event = CalendarEvent.objects.get(url=url)
        title_before = event.title

        ObservationRecord.objects.filter(pk=self.record.pk).update(status='COMPLETED')

        event.refresh_from_db()
        self.assertEqual(event.title, title_before)

    def test_record_saved_inside_a_rolled_back_transaction_leaves_no_event(self) -> None:
        url = LCOFacility().get_observation_url('signals-rollback-record')
        with transaction.atomic():
            ObservationRecord.objects.create(
                target=self.target,
                facility='LCO',
                observation_id='signals-rollback-record',
                status='PENDING',
                parameters={
                    'proposal': 'KEY2026B-004',
                    'start': self.window_start.isoformat(),
                    'end': self.window_end.isoformat(),
                    'instrument_type': '2M0-SCICAM-MUSCAT',
                },
            )
            self.assertTrue(CalendarEvent.objects.filter(url=url).exists())
            transaction.set_rollback(True)

        self.assertFalse(ObservationRecord.objects.filter(observation_id='signals-rollback-record').exists())
        self.assertFalse(CalendarEvent.objects.filter(url=url).exists())

    def test_make_request_is_never_called_during_a_record_save(self) -> None:
        with patch('solsys_code.calendar_utils.make_request') as mock_make_request:
            self.record.status = 'COMPLETED'
            self.record.save()
        mock_make_request.assert_not_called()


class TestLinkedRunReproject(TestCase):
    """35-04 Task 2, D-11's second half: the linked-run re-project step appended to
    `receiver_on_record_save()`, after the record's own event has been projected. Uses its
    own fixture (not `ObservationProjectorSignalsTestCase`) because it needs a
    `CampaignRun`/`Observatory` pair the shared fixture above doesn't carry."""

    @classmethod
    def setUpTestData(cls) -> None:
        cls.site = Observatory.objects.create(
            obscode='809',
            name='ESO, La Silla',
            short_name='NTT',
            lat=-29.2567,
            lon=-70.7300,
            altitude=2347,
            timezone='America/Santiago',
            observations_type=Observatory.OPTICAL_OBSTYPE,
        )

    def setUp(self) -> None:
        self.run = CampaignRun.objects.create(
            campaign=None,
            source=CampaignRun.Source.CLASSICAL_FILE,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            telescope_instrument='NTT/EFOSC2',
            site=self.site,
            site_raw='809',
            window_start=date(2026, 8, 1),
            window_end=date(2026, 8, 3),
            observation_details='Reproject fixture',
        )
        reconcile_run(self.run)
        self.assertEqual(allocation_events(self.run).count(), 3)
        self.site_zone = ZoneInfo(self.site.timezone)

    def _make_record(
        self,
        *,
        scheduled_start: datetime | None = None,
        scheduled_end: datetime | None = None,
        status='PENDING',
        facility: str = 'LCO',
    ) -> ObservationRecord:
        target = NonSiderealTargetFactory.create()
        owner = User.objects.create(username=f'reproject-owner-{uuid4().hex[:8]}')
        window_start = datetime(2026, 8, 1, 22, 0, tzinfo=dt_timezone.utc)
        window_end = datetime(2026, 8, 2, 6, 0, tzinfo=dt_timezone.utc)
        return ObservationRecord.objects.create(
            target=target,
            user=owner,
            facility=facility,
            observation_id=f'reproject-{uuid4().hex[:8]}',
            status=status,
            scheduled_start=scheduled_start,
            scheduled_end=scheduled_end,
            parameters={
                'proposal': 'TEST',
                'start': window_start.isoformat(),
                'end': window_end.isoformat(),
                'instrument_type': '2M0-SCICAM-MUSCAT',
            },
        )

    def _night_2_block(self) -> tuple[datetime, datetime]:
        """A placed block whose site-local observing night is 2026-08-02 (the middle of the
        fixture run's 3-night window)."""
        start = datetime(2026, 8, 2, 20, 0, tzinfo=dt_timezone.utc)
        end = start.replace(hour=21)
        self.assertEqual(observing_night(start, self.site_zone), date(2026, 8, 2))
        return start, end

    def test_request_window_only_save_leaves_every_night_in_place(self):
        record = self._make_record()
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)
        self.assertEqual(allocation_events(self.run).count(), 3)

        record.parameters = {
            'proposal': 'TEST',
            'start': '2026-08-02T00:00:00Z',
            'end': '2026-08-02T06:00:00Z',
            'instrument_type': '2M0-SCICAM-MUSCAT',
        }
        record.save()

        self.assertEqual(allocation_events(self.run).count(), 3)

    def test_placing_the_block_retires_night_2_on_the_records_own_save(self):
        record = self._make_record()
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)
        self.assertEqual(allocation_events(self.run).count(), 3)

        start, end = self._night_2_block()
        record.scheduled_start = start
        record.scheduled_end = end
        record.save()

        self.assertEqual(allocation_events(self.run).count(), 2)
        self.assertFalse(CalendarEvent.objects.filter(url=f'ALLOC:{self.run.pk}:2026-08-02').exists())

    def test_placing_the_block_attributes_the_records_own_event_on_the_creating_save(self):
        """NF-04 (35-REVIEW.md): the save that FIRST creates the record's own event must
        also attribute that event to the linked run immediately -- not on some later save.
        Reproduced by making the record unprojectable at creation (no instrument signal),
        then supplying BOTH the instrument AND the placed block (retiring night 2) in ONE
        save: that single save must create the facility-url event AND adopt it into
        ``self.run``."""
        target = NonSiderealTargetFactory.create()
        owner = User.objects.create(username=f'reproject-owner-{uuid4().hex[:8]}')
        window_start = datetime(2026, 8, 1, 22, 0, tzinfo=dt_timezone.utc)
        window_end = datetime(2026, 8, 2, 6, 0, tzinfo=dt_timezone.utc)
        record = ObservationRecord.objects.create(
            target=target,
            user=owner,
            facility='LCO',
            observation_id=f'reproject-{uuid4().hex[:8]}',
            status='PENDING',
            scheduled_start=None,
            scheduled_end=None,
            parameters={'proposal': 'TEST', 'start': window_start.isoformat(), 'end': window_end.isoformat()},
        )
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)
        facility = facility_for(record)
        own_url = facility.get_observation_url(record.observation_id)
        self.assertFalse(CalendarEvent.objects.filter(url=own_url).exists())  # unprojectable so far

        start, end = self._night_2_block()
        record.parameters = {**record.parameters, 'instrument_type': '2M0-SCICAM-MUSCAT'}
        record.scheduled_start = start
        record.scheduled_end = end
        record.save()

        event = CalendarEvent.objects.get(url=own_url)  # created on this very save
        meta = CalendarEventMeta.objects.get(event=event)
        self.assertEqual(meta.run_id, self.run.pk)  # attributed immediately, not on a later save
        self.assertEqual(allocation_events(self.run).count(), 2)  # night 2 retired on the same save

    def test_record_with_no_campaign_run_links_never_calls_project_allocation(self):
        record = self._make_record()

        with patch('solsys_code.allocation_projector.project_allocation') as mock_project:
            record.status = 'COMPLETED'
            record.save()

        mock_project.assert_not_called()

    def test_linked_run_reproject_raising_does_not_abort_the_records_own_save_or_projection(self):
        record = self._make_record()
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)

        facility = facility_for(record)
        own_url = facility.get_observation_url(record.observation_id)

        with patch('solsys_code.allocation_projector.project_allocation', side_effect=ValueError('boom')):
            record.status = 'COMPLETED'
            record.save()  # must not raise

        self.assertEqual(ObservationRecord.objects.get(pk=record.pk).status, 'COMPLETED')
        self.assertTrue(CalendarEvent.objects.filter(url=own_url).exists())

    def test_linked_run_reproject_makes_no_network_call(self):
        """The re-project step's own no-network-call guarantee. Deliberately patches
        `calendar_utils.make_request` -- the function that actually performs HTTP I/O --
        rather than `observation_projector.facility_for()`: the latter is reached
        legitimately (and harmlessly -- it only resolves/caches a facility class instance,
        no I/O) by `project_allocation()`'s own D-08 attribution bridge for any linked
        LCO/SOAR record, which this test's own linked record necessarily is (the reproject
        step only runs for LCO/SOAR records at all). Patching `facility_for` here would
        therefore always be "reached" regardless of whether any network call occurred,
        making it the wrong probe for this specific guarantee -- see the SUMMARY's
        deviations section."""
        record = self._make_record()
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)

        start, end = self._night_2_block()
        with patch('solsys_code.calendar_utils.make_request') as mock_make_request:
            record.scheduled_start = start
            record.scheduled_end = end
            record.save()  # must not raise

        mock_make_request.assert_not_called()

    def test_gemini_record_save_still_reprojects_its_linked_run(self):
        """35-REVIEW.md WR-01: the linked-run re-project step must fire for ANY facility a
        run can be linked to, not only LCO/SOAR -- `retired_nights()` applies no facility
        filter at all, so a GEM record placed into its window must retire its run's
        allocation night on its own save, exactly like an LCO/SOAR record does."""
        record = self._make_record(facility='GEM')
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)
        self.assertEqual(allocation_events(self.run).count(), 3)

        start, end = self._night_2_block()
        record.scheduled_start = start
        record.scheduled_end = end
        record.save()

        self.assertEqual(allocation_events(self.run).count(), 2)
        self.assertFalse(CalendarEvent.objects.filter(url=f'ALLOC:{self.run.pk}:2026-08-02').exists())

    def test_one_failing_linked_run_does_not_skip_a_later_one(self):
        """35-REVIEW.md WR-02: a single `try` around the whole loop let one bad run abort
        re-projection for every later one. Each link must get its own `try`/`except`, named
        by run pk in the log, so a failure on the first linked run never silently skips the
        second."""
        record = self._make_record()
        fake_link_a = SimpleNamespace(run_id=self.run.pk, run=self.run)
        other_run = CampaignRun.objects.create(
            campaign=None,
            source=CampaignRun.Source.CLASSICAL_FILE,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            telescope_instrument='NTT/EFOSC2',
            site=self.site,
            site_raw='809',
            window_start=date(2026, 8, 10),
            window_end=date(2026, 8, 10),
            observation_details='Second linked run',
        )
        fake_link_b = SimpleNamespace(run_id=other_run.pk, run=other_run)
        fake_manager = SimpleNamespace(select_related=lambda *_a, **_kw: [fake_link_a, fake_link_b])

        with (
            patch.object(type(record), 'campaign_run_links', fake_manager, create=True),
            patch(
                'solsys_code.allocation_projector.reproject_allocation_if_dispatched',
                side_effect=[RuntimeError('boom'), None],
            ) as mock_reproject,
            self.assertLogs('solsys_code.observation_projector', level='WARNING') as logs,
        ):
            record.save()

        self.assertEqual(mock_reproject.call_count, 2)
        joined = '\n'.join(logs.output)
        self.assertIn(f'run pk={self.run.pk}', joined)
        self.assertIn('RuntimeError', joined)

    def test_a_failing_linked_run_write_does_not_roll_back_the_records_own_save(self):
        """37.1 WR-09 (mirrors CR-01 for a record save): a failed ORM write inside the
        linked-run re-projection must not mark the CALLER's atomic block for rollback. Without
        the receiver's own savepoint the record's status change below vanishes when the
        enclosing block exits, although the receiver swallows the exception."""
        record = self._make_record()
        CampaignRunObservation.objects.create(run=self.run, observation_record=record)

        def failing_projection(projected_run):
            # A second row for the same record violates the unique constraint.
            CampaignRunObservation.objects.create(run=projected_run, observation_record=record)

        with (
            patch(
                'solsys_code.allocation_projector.reproject_allocation_if_dispatched', side_effect=failing_projection
            ),
            self.assertLogs('solsys_code.observation_projector', level='WARNING') as logs,
            transaction.atomic(),
        ):
            record.status = 'CANCELED'
            record.save()  # must not raise

        self.assertEqual(ObservationRecord.objects.get(pk=record.pk).status, 'CANCELED')
        self.assertIn('linked-run re-project failed', '\n'.join(logs.output))

    def test_linked_run_lookup_raising_does_not_abort_the_records_own_save_or_projection(self):
        """F-34-1 (34-VERIFICATION.md, 2026-09-15): the `campaign_run_links` lookup itself --
        evaluated as the `for` loop's own iterable, before any per-link `try` -- had no guard
        of its own. A DB error there (reproduced live: a schema mismatch from an unapplied
        migration) escaped this receiver and propagated out of the caller's `save()`, breaking
        TRIG-02's guarantee. The lookup is now resolved into a plain list inside its own `try`
        first, so a query fault logs and is treated as no linked runs for this save, without
        aborting the save or skipping the record's own base projection."""
        record = self._make_record()
        own_url = facility_for(record).get_observation_url(record.observation_id)

        def _raise_select_related(*_args, **_kwargs):
            raise OperationalError('no such column: solsys_code_campaignrun.night_start_utc')

        fake_manager = SimpleNamespace(select_related=_raise_select_related)

        with (
            patch.object(type(record), 'campaign_run_links', fake_manager, create=True),
            self.assertLogs('solsys_code.observation_projector', level='WARNING') as logs,
        ):
            record.status = 'COMPLETED'
            record.save()  # must not raise

        self.assertEqual(ObservationRecord.objects.get(pk=record.pk).status, 'COMPLETED')
        self.assertTrue(CalendarEvent.objects.filter(url=own_url).exists())
        joined = '\n'.join(logs.output)
        self.assertIn('linked-run lookup failed', joined)
        self.assertIn('OperationalError', joined)
