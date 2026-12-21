"""Tests for storing matched Rubin alerts (solsys_code.fink_ingest), the stream that reads them
(solsys_code.fink_alertstream) and the origin records they leave.

No test reaches Kafka or JPL: the Kafka consumer and the MOID lookup are replaced throughout.
"""

import datetime
import io
import json
from types import SimpleNamespace
from unittest import mock

import fastavro
from django.contrib import admin
from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.db import OperationalError, connection
from django.test import SimpleTestCase, TestCase
from django.urls import reverse
from tom_dataproducts.models import PhotometryReducedDatum
from tom_targets.models import Target, TargetExtra, TargetList, TargetName

from solsys_code import fink_alertstream
from solsys_code.fink_alertstream import FinkRubinSSOAlertStream, Tally, decode_alert
from solsys_code.fink_ingest import ingest_alert, load_filters
from solsys_code.models import AlertFilter, TargetIngestion
from solsys_code.tests.test_fink_sso_filters import BASELINE, make_alert

NEO_ORBIT = dict(q=0.9, h=22.0, earth_moid=0.003)
NEO_LIST = 'Rubin/Fink: NEOs 50-200 m with small Earth MOID'
CAMPAIGN_LIST = 'Rubin/Fink: Campaign targets'


def another_detection(alert, dia_source_id, days_later):
    """The same object seen again: a new detection id and time on a copy of ``alert``."""
    again = json.loads(json.dumps(alert))
    again['diaSourceId'] = again['diaSource']['diaSourceId'] = dia_source_id
    again['diaSource']['midpointMjdTai'] += days_later
    return again


# The baseline alert is from the COSMOS deep field, so the seeded "NEOs in deep fields" filter would match every
# near-Earth object these tests make. They are written against the other seeded filters, which do not depend on
# where Rubin was looking; test_fink_sso_filters covers that filter.
DEEP_FIELD_NEOS = 'NEOs in deep fields'


class IngestTestCase(TestCase):
    """Base for tests that ingest alerts: the seeded filters but `DEEP_FIELD_NEOS`, and no call to JPL."""

    def setUp(self):
        AlertFilter.objects.filter(name=DEEP_FIELD_NEOS).delete()
        patcher = mock.patch('solsys_code.fink_ingest.lookup_earth_moid', return_value=None)
        self.lookup = patcher.start()
        self.addCleanup(patcher.stop)

    def ingest(self, alert):
        """Ingest with the filters as they now stand, as the stream does after its next reload.

        Returns the target the alert was stored against, or None.
        """
        ingested = ingest_alert(alert, load_filters())
        return None if ingested is None else ingested.target

    def watch(self, *targets):
        """Put ``targets`` in a campaign list that a filter watches, and return the list."""
        campaign, _ = TargetList.objects.get_or_create(name='Campaign')
        AlertFilter.objects.get_or_create(name='Campaign targets', defaults={'watch_list': campaign})
        campaign.targets.add(*targets)
        return campaign


class IngestAlertTest(IngestTestCase):
    def test_unmatched_alert_stores_nothing(self):
        self.assertIsNone(self.ingest(BASELINE))
        self.assertEqual(Target.objects.count(), 0)
        self.assertEqual(PhotometryReducedDatum.objects.count(), 0)
        self.assertEqual(TargetList.objects.count(), 0)

    def test_reports_the_target_whether_it_made_it_and_the_filters_matched(self):
        AlertFilter.objects.create(name='Any NEO', constraints='q<1.3')
        alert = make_alert(**NEO_ORBIT)
        first = ingest_alert(alert, load_filters())
        self.assertEqual(first.target, Target.objects.get())
        self.assertIs(first.created, True)
        self.assertEqual(first.filter_names, ('Any NEO', 'NEOs 50-200 m with small Earth MOID'))
        again = ingest_alert(another_detection(alert, 171347953033674811, 1.0), load_filters())
        self.assertEqual(again.target, first.target)
        self.assertIs(again.created, False)

    def test_new_object_becomes_a_target(self):
        target = self.ingest(make_alert(**NEO_ORBIT))
        self.assertEqual(Target.objects.get(), target)
        self.assertEqual(target.name, '189919')
        self.assertEqual(target.type, Target.NON_SIDEREAL)
        self.assertEqual(target.scheme, 'MPC_MINOR_PLANET')
        self.assertEqual(list(target.aliases.values_list('name', flat=True)), ['2003 SY144'])
        orbit = BASELINE['mpc_orbits']
        for field, expected in [
            ('epoch_of_elements', orbit['epoch_mjd']),
            ('semimajor_axis', orbit['a']),
            ('perihdist', 0.9),
            ('eccentricity', orbit['e']),
            ('inclination', orbit['i']),
            ('lng_asc_node', orbit['node']),
            ('arg_of_perihelion', orbit['argperi']),
            ('mean_anomaly', orbit['mean_anomaly']),
            ('mean_daily_motion', orbit['mean_motion']),
            ('epoch_of_perihelion', orbit['peri_time']),
            ('abs_mag', 22.0),
            ('slope', orbit['g']),
        ]:
            with self.subTest(field=field):
                self.assertEqual(getattr(target, field), expected)

    def test_unnumbered_object_is_named_by_its_designation(self):
        target = self.ingest(make_alert(designation='2026 XA1', **NEO_ORBIT))
        self.assertEqual(target.name, '2026 XA1')
        self.assertEqual(target.aliases.count(), 0)

    def test_comet_gets_the_comet_scheme(self):
        target = self.ingest(make_alert(designation='C/2025 M2'))
        self.assertEqual(target.scheme, 'MPC_COMET')
        self.assertEqual(list(target.targetlist_set.values_list('name', flat=True)), ['Rubin/Fink: Known comets'])

    def test_origin_is_recorded(self):
        target = self.ingest(make_alert(**NEO_ORBIT))
        ingestion = target.ingestions.get()
        self.assertEqual((ingestion.source, ingestion.survey, ingestion.origin), ('Fink', 'Rubin', 'Rubin/Fink'))
        self.assertIs(ingestion.created_target, True)
        self.assertEqual(ingestion.alert_filter.name, 'NEOs 50-200 m with small Earth MOID')

    def test_target_joins_the_list_of_each_filter_it_matches(self):
        """And the origin names the first of them."""
        AlertFilter.objects.create(name='Any NEO', constraints='q<1.3')
        target = self.ingest(make_alert(**NEO_ORBIT))
        self.assertEqual(
            sorted(target.targetlist_set.values_list('name', flat=True)), ['Rubin/Fink: Any NEO', NEO_LIST]
        )
        self.assertEqual(target.ingestions.get().alert_filter.name, 'Any NEO')

    def test_detection_is_stored_as_photometry(self):
        target = self.ingest(make_alert(**NEO_ORBIT))
        datum = PhotometryReducedDatum.objects.get()
        self.assertEqual(datum.target, target)
        # 33172.1 nJy with an error of 876.5 nJy
        self.assertAlmostEqual(datum.brightness, 20.098, places=3)
        self.assertAlmostEqual(datum.brightness_error, 0.0287, places=4)
        self.assertEqual((datum.unit, datum.bandpass), ('AB mag', 'i'))
        self.assertEqual((datum.source_name, datum.telescope, datum.instrument), ('Fink/LSST', 'Rubin', 'LSSTCam'))
        self.assertEqual(datum.source_location, '171347953033674810')
        # 61390.32944500701 TAI is 37 s ahead of UTC
        self.assertEqual(
            datum.timestamp.replace(microsecond=0), datetime.datetime(2026, 12, 16, 7, 53, 47, tzinfo=datetime.UTC)
        )
        self.assertAlmostEqual(datum.value['psf_flux_njy'], 33172.1, places=1)
        self.assertAlmostEqual(datum.value['phase_angle'], 16.12, places=2)
        self.assertNotIn('eph_vmag', datum.value)

    def test_same_detection_is_stored_once(self):
        alert = make_alert(**NEO_ORBIT)
        self.ingest(alert)
        self.ingest(alert)
        self.assertEqual(PhotometryReducedDatum.objects.count(), 1)
        self.assertEqual(TargetIngestion.objects.count(), 1)
        self.ingest(another_detection(alert, 171347953033674811, 1.0))
        self.assertEqual(PhotometryReducedDatum.objects.count(), 2)
        self.assertEqual(Target.objects.count(), 1)

    def test_check_for_new_data_leaves_rubin_photometry_alone(self):
        """TOM's button sends a target to the data service named after its photometry's source.

        Under the name 'Fink' the target went to tom_fink's ZTF data service, which raised for want of a ZTF name.
        """
        target = self.ingest(make_alert(**NEO_ORBIT))
        self.assertEqual(call_command('updatereduceddata', target_id=target.pk), 'Update completed successfully')
        self.assertEqual(PhotometryReducedDatum.objects.filter(target=target).count(), 1)

    def test_detection_without_positive_flux_has_no_photometry(self):
        for flux in (-120.0, 0.0, None, float('nan')):
            with self.subTest(flux=flux):
                alert = make_alert(**NEO_ORBIT)
                alert['diaSource']['psfFlux'] = flux
                self.assertIsNotNone(self.ingest(alert))
                self.assertEqual(PhotometryReducedDatum.objects.count(), 0)

    def test_unusable_extras_are_left_out_of_the_photometry(self):
        alert = make_alert(**NEO_ORBIT)
        alert['diaSource']['extendedness'] = float('nan')
        alert['ssSource']['topoRange'] = None
        self.ingest(alert)
        value = PhotometryReducedDatum.objects.get().value
        self.assertNotIn('extendedness', value)
        self.assertNotIn('topo_range', value)
        self.assertIn('helio_range', value)


class ExistingTargetTest(IngestTestCase):
    def test_target_fomo_merely_holds_is_left_alone(self):
        """FOMO follows up objects of current interest; holding one is no reason to collect its detections."""
        Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        self.assertIsNone(self.ingest(BASELINE))
        self.assertEqual(PhotometryReducedDatum.objects.count(), 0)
        self.assertEqual(TargetIngestion.objects.count(), 0)

    def test_watched_target_gains_data(self):
        existing = Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        self.watch(existing)
        self.assertEqual(self.ingest(BASELINE), existing)
        self.assertEqual(Target.objects.count(), 1)
        self.assertEqual(PhotometryReducedDatum.objects.filter(target=existing).count(), 1)
        self.assertEqual(sorted(existing.targetlist_set.values_list('name', flat=True)), ['Campaign', CAMPAIGN_LIST])

    def test_collection_ends_when_the_target_leaves_the_watch_list(self):
        existing = Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        campaign = self.watch(existing)
        self.ingest(BASELINE)
        campaign.targets.remove(existing)
        self.assertIsNone(self.ingest(another_detection(BASELINE, 171347953033674811, 1.0)))
        self.assertEqual(PhotometryReducedDatum.objects.count(), 1)

    def test_keeps_its_orbit(self):
        """FOMO's own fit is preferred to the MPC's in the alert; the target only gains data."""
        existing = Target.objects.create(name='189919', type=Target.NON_SIDEREAL, semimajor_axis=1.0, abs_mag=10.0)
        self.watch(existing)
        self.ingest(BASELINE)
        existing.refresh_from_db()
        self.assertEqual((existing.semimajor_axis, existing.abs_mag), (1.0, 10.0))

    def test_origin_says_fink_found_it_here(self):
        existing = Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        self.watch(existing)
        ingestion = self.ingest(BASELINE).ingestions.get()
        self.assertEqual(ingestion.origin, 'Rubin/Fink')
        self.assertIs(ingestion.created_target, False)
        self.assertEqual(ingestion.alert_filter.name, 'Campaign targets')

    def test_found_by_an_alias(self):
        existing = Target.objects.create(name='Tims rock', type=Target.NON_SIDEREAL)
        TargetName.objects.create(target=existing, name='2003 SY144')
        self.watch(existing)
        self.assertEqual(self.ingest(BASELINE), existing)
        self.assertEqual(Target.objects.count(), 1)

    def test_object_another_filter_matches_is_not_made_twice(self):
        """A target FOMO holds, though unwatched, is the one used when an orbit filter matches its object."""
        existing = Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        self.assertEqual(self.ingest(make_alert(**NEO_ORBIT)), existing)
        self.assertEqual(Target.objects.count(), 1)
        self.assertIs(existing.ingestions.get().created_target, False)


class EarthMoidTest(IngestTestCase):
    def test_moid_from_the_alert_is_stored(self):
        target = self.ingest(make_alert(**NEO_ORBIT))
        extra = TargetExtra.objects.get(target=target, key='earth_moid')
        self.assertEqual(extra.float_value, 0.003)
        self.lookup.assert_not_called()

    def test_missing_moid_is_looked_up_and_stored(self):
        self.lookup.return_value = 0.004
        target = self.ingest(make_alert(**{**NEO_ORBIT, 'earth_moid': None}))
        self.assertEqual(TargetExtra.objects.get(target=target, key='earth_moid').float_value, 0.004)
        self.assertEqual(list(target.targetlist_set.values_list('name', flat=True)), [NEO_LIST])

    def test_jpl_is_asked_before_the_transaction_opens(self):
        """JPL can take many seconds to answer, which must not be spent holding the database's write lock."""
        depths = []
        self.lookup.side_effect = lambda alert: depths.append(len(connection.savepoint_ids))
        self.assertIsNotNone(self.ingest(make_alert(a=45.0, q=38.0, earth_moid=None)))
        self.assertEqual(depths, [len(connection.savepoint_ids)])

    def test_neo_with_no_moid_to_be_had_does_not_match(self):
        self.assertIsNone(self.ingest(make_alert(**{**NEO_ORBIT, 'earth_moid': None})))

    def test_changed_moid_is_updated(self):
        alert = make_alert(**NEO_ORBIT)
        target = self.ingest(alert)
        later = another_detection(alert, 171347953033674811, 1.0)
        later['mpc_orbits']['earth_moid'] = 0.0025
        self.ingest(later)
        self.assertEqual(TargetExtra.objects.get(target=target, key='earth_moid').float_value, 0.0025)

    def test_target_without_a_moid_gets_no_extra(self):
        self.watch(Target.objects.create(name='189919', type=Target.NON_SIDEREAL))
        self.assertIsNotNone(self.ingest(make_alert(earth_moid=None)))
        self.assertFalse(TargetExtra.objects.filter(key='earth_moid').exists())


class LoadFiltersTest(TestCase):
    def setUp(self):
        AlertFilter.objects.filter(name=DEEP_FIELD_NEOS).delete()

    def test_only_enabled_filters(self):
        AlertFilter.objects.filter(name='Known comets').update(enabled=False)
        self.assertEqual(
            [f.name for f in load_filters()], ['NEOs 50-200 m with small Earth MOID', 'Trans-Neptunian objects']
        )

    def test_unusable_filters_are_left_out_and_reported(self):
        """Such rows cannot come from the admin, which validates, but must not stop or flood the stream."""
        AlertFilter.objects.create(name='Unreadable', constraints='rot_per<4')
        AlertFilter.objects.create(name='Everything')
        with mock.patch('solsys_code.fink_ingest.logger') as logger:
            names = [f.name for f in load_filters()]
        self.assertEqual(names, ['Known comets', 'NEOs 50-200 m with small Earth MOID', 'Trans-Neptunian objects'])
        self.assertEqual(logger.error.call_count, 2)

    def test_filter_with_no_condition_would_have_matched_everything(self):
        """Why `load_filters` leaves such a filter out."""
        everything = AlertFilter.objects.create(name='Everything')
        self.assertIs(everything.has_condition(), False)
        self.assertIsNone(ingest_alert(BASELINE, load_filters()))
        self.assertEqual(Target.objects.count(), 0)


class AlertFilterTargetListTest(TestCase):
    def setUp(self):
        self.alert_filter = AlertFilter.objects.get(name='Trans-Neptunian objects')

    def test_list_is_made_on_first_use_and_then_reused(self):
        self.assertIsNone(self.alert_filter.target_list)
        target_list = self.alert_filter.get_target_list()
        self.assertEqual(target_list.name, 'Rubin/Fink: Trans-Neptunian objects')
        self.assertEqual(AlertFilter.objects.get(pk=self.alert_filter.pk).get_target_list(), target_list)
        self.assertEqual(TargetList.objects.count(), 1)

    def test_list_is_found_by_link_not_by_name(self):
        """TOM allows two lists of one name, so a list a user happens to give the same name is left alone."""
        other = TargetList.objects.create(name='Rubin/Fink: Trans-Neptunian objects')
        self.assertNotEqual(self.alert_filter.get_target_list(), other)

    def test_renaming_the_filter_renames_its_list(self):
        target_list = self.alert_filter.get_target_list()
        self.alert_filter.name = 'TNOs'
        self.alert_filter.save()
        target_list.refresh_from_db()
        self.assertEqual(target_list.name, 'Rubin/Fink: TNOs')

    def test_list_deleted_behind_a_filter_held_in_memory_is_made_again(self):
        """The stream holds its filters for a minute, and must not go on adding to a list deleted meanwhile."""
        deleted = self.alert_filter.get_target_list()
        TargetList.objects.filter(pk=deleted.pk).delete()
        target = Target.objects.create(name='2014 WL509', type=Target.NON_SIDEREAL)
        self.alert_filter.get_target_list().targets.add(target)
        (remade,) = TargetList.objects.all()
        self.assertNotEqual(remade.pk, deleted.pk)
        self.assertEqual(list(remade.targets.all()), [target])
        self.assertEqual(AlertFilter.objects.get(pk=self.alert_filter.pk).target_list, remade)

    def test_deleted_list_is_made_again(self):
        self.alert_filter.get_target_list().delete()
        alert_filter = AlertFilter.objects.get(pk=self.alert_filter.pk)
        self.assertIsNone(alert_filter.target_list)
        self.assertEqual(alert_filter.get_target_list().name, 'Rubin/Fink: Trans-Neptunian objects')


class TargetIngestionTest(IngestTestCase):
    def test_a_target_can_have_several_origins(self):
        target = Target.objects.create(name='189919', type=Target.NON_SIDEREAL)
        TargetIngestion.objects.create(target=target, source=TargetIngestion.Source.MPC, created_target=True)
        self.watch(target)
        self.ingest(BASELINE)
        self.assertEqual([i.origin for i in target.ingestions.all()], ['MPC', 'Rubin/Fink'])
        self.assertEqual(str(target.ingestions.first()), '189919 from MPC')

    def test_registered_in_the_admin(self):
        self.assertTrue(admin.site.is_registered(TargetIngestion))

    def test_origin_column_in_the_target_list(self):
        """The origin that created the target sorts the column; a target FOMO already held keeps its inferred one."""
        self.ingest(make_alert(designation='2026 XA1', **NEO_ORBIT))
        self.watch(Target.objects.create(name='189919', type=Target.NON_SIDEREAL))
        self.ingest(BASELINE)
        response = self.client.get(reverse('scout_target_list'))
        origins = {t.name: t.origin for t in response.context['object_list']}
        self.assertEqual(origins, {'2026 XA1': 'Rubin/Fink', '189919': 'MPC'})

    def test_origin_column_shows_every_origin_in_turn(self):
        """A target FOMO held before Rubin saw it shows both, the one that created it first."""
        self.ingest(make_alert(designation='2026 XA1', **NEO_ORBIT))
        self.watch(Target.objects.create(name='189919', type=Target.NON_SIDEREAL))
        self.ingest(BASELINE)
        response = self.client.get(reverse('scout_target_list'))
        table = response.context['table']
        shown = {row.record.name: row.get_cell('origin') for row in table.rows}
        self.assertEqual(shown, {'2026 XA1': 'Rubin/Fink', '189919': 'MPC, Rubin/Fink'})


class FakeMessage:
    def __init__(self, offset, error=None):
        self._offset, self._error = offset, error

    def key(self):
        return b'schema'

    def value(self):
        return b'alert'

    def error(self):
        return self._error

    def partition(self):
        return 0

    def offset(self):
        return self._offset


def make_stream(**options):
    """A stream with the required options filled in, any of which ``options`` can replace."""
    return FinkRubinSSOAlertStream(**{'URL': 'kafka:9092', 'GROUP_ID': 'fomo-test', 'TOPIC': 'topic', **options})


@mock.patch('solsys_code.fink_alertstream.decode_alert')
@mock.patch('solsys_code.fink_alertstream.confluent_kafka.Consumer')
class AlertStreamListenTest(IngestTestCase):
    """``listen`` against a stand-in Kafka consumer; each message decodes to the next alert given to ``decode``."""

    def test_stores_matching_alerts_and_their_offsets(self, consumer_class, decode):
        consumer = consumer_class.return_value
        messages = [FakeMessage(0), FakeMessage(1)]
        consumer.poll.side_effect = [None, *messages]
        decode.side_effect = [BASELINE, make_alert(designation='2026 XA1', **NEO_ORBIT)]
        make_stream(MAX_ALERTS='2').listen()
        consumer.subscribe.assert_called_once_with(['topic'])
        self.assertEqual(list(Target.objects.values_list('name', flat=True)), ['2026 XA1'])
        self.assertEqual([c.kwargs['message'] for c in consumer.store_offsets.call_args_list], messages)
        consumer.close.assert_called_once()

    def test_logs_what_was_read_and_stored_for_each_filter(self, consumer_class, decode):
        """Once a minute on one line, and in full when the stream stops."""
        consumer_class.return_value.poll.side_effect = [FakeMessage(0), FakeMessage(1), FakeMessage(2)]
        neo = make_alert(designation='2026 XA1', **NEO_ORBIT)
        decode.side_effect = [neo, another_detection(neo, 5, 1.0), BASELINE]
        with mock.patch.object(fink_alertstream, 'logger') as logger:
            make_stream(MAX_ALERTS=3).listen()
        logged = [call.args[0] % call.args[1:] for call in logger.info.call_args_list]
        self.assertEqual(
            logged[0],
            'topic: 0 alerts read, 0 alerts stored, 0 targets (0 new); alerts by filter: '
            'Known comets 0, NEOs 50-200 m with small Earth MOID 0, Trans-Neptunian objects 0',
        )
        self.assertEqual(
            logged[-1].splitlines(),
            [
                'topic: stopped. 3 alerts read, 2 alerts stored, 1 targets (1 new)',
                '  Known comets: 0 alerts stored, 0 targets (0 new)',
                '  NEOs 50-200 m with small Earth MOID: 2 alerts stored, 1 targets (1 new)',
                '  Trans-Neptunian objects: 0 alerts stored, 0 targets (0 new)',
            ],
        )

    def test_summary_is_logged_when_the_stream_fails(self, consumer_class, decode):
        consumer_class.return_value.poll.side_effect = [FakeMessage(0), FakeMessage(1)]
        decode.side_effect = [make_alert(**NEO_ORBIT), OperationalError('database is locked')]
        with mock.patch.object(fink_alertstream, 'logger') as logger:
            with self.assertRaises(OperationalError):
                make_stream().listen()
        last = logger.info.call_args_list[-1]
        self.assertIn('stopped. 1 alerts read, 1 alerts stored, 1 targets (1 new)', last.args[0] % last.args[1:])

    def test_bad_alert_is_skipped(self, consumer_class, decode):
        """It is reported and passed over, and the alerts after it are still handled."""
        consumer = consumer_class.return_value
        consumer.poll.side_effect = [FakeMessage(0), FakeMessage(1)]
        decode.side_effect = [ValueError('truncated'), make_alert(**NEO_ORBIT)]
        with mock.patch.object(fink_alertstream.logger, 'exception') as log_exception:
            make_stream(MAX_ALERTS=2).listen()
        log_exception.assert_called_once()
        self.assertEqual(Target.objects.count(), 1)
        self.assertEqual(consumer.store_offsets.call_count, 2)

    def test_kafka_error_is_reported_and_not_counted(self, consumer_class, decode):
        consumer = consumer_class.return_value
        consumer.poll.side_effect = [FakeMessage(0, error='broker gone'), FakeMessage(1)]
        decode.return_value = BASELINE
        with mock.patch.object(fink_alertstream.logger, 'error') as log_error:
            make_stream(MAX_ALERTS=1).listen()
        log_error.assert_called_once()
        self.assertEqual(consumer.store_offsets.call_count, 1)

    def test_upstream_check_hears_of_each_alert_and_each_empty_poll(self, consumer_class, decode):
        """It is what tells a quiet stream from one whose source has failed; see ``fink_upstream``."""
        consumer_class.return_value.poll.side_effect = [None, FakeMessage(0, error='broker gone'), FakeMessage(1)]
        decode.return_value = BASELINE
        with mock.patch.object(fink_alertstream, 'QuietStreamCheck') as check_class:
            make_stream(MAX_ALERTS=1).listen()
        check_class.assert_called_once_with('topic')
        check = check_class.return_value
        check.stream_is_idle.assert_called_once_with()
        check.alert_read.assert_called_once_with()

    @mock.patch('solsys_code.fink_alertstream.close_old_connections')
    @mock.patch('solsys_code.fink_alertstream.time.sleep')
    def test_alert_is_tried_again_when_the_database_is_locked(self, sleep, reconnect, consumer_class, decode):
        """A lock that clears costs a wait and nothing else: the alert is stored and the stream goes on."""
        consumer = consumer_class.return_value
        consumer.poll.side_effect = [FakeMessage(0)]
        decode.return_value = make_alert(**NEO_ORBIT)
        with mock.patch('solsys_code.fink_alertstream.ingest_alert', wraps=ingest_alert) as ingest:
            ingest.side_effect = [OperationalError('database is locked'), mock.DEFAULT]
            with mock.patch.object(fink_alertstream.logger, 'warning') as log_warning:
                make_stream(MAX_ALERTS=1).listen()
        self.assertEqual(Target.objects.count(), 1)
        self.assertEqual(consumer.store_offsets.call_count, 1)
        sleep.assert_called_once_with(fink_alertstream.DATABASE_RETRY_SECONDS)
        reconnect.assert_called_once()
        log_warning.assert_called_once()

    @mock.patch('solsys_code.fink_alertstream.close_old_connections')
    @mock.patch('solsys_code.fink_alertstream.time.sleep')
    def test_lasting_database_failure_stops_the_stream_without_storing_the_offset(
        self, sleep, reconnect, consumer_class, decode
    ):
        consumer = consumer_class.return_value
        consumer.poll.side_effect = [FakeMessage(0)]
        decode.return_value = make_alert(**NEO_ORBIT)
        with mock.patch(
            'solsys_code.fink_alertstream.ingest_alert', side_effect=OperationalError('database is locked')
        ) as ingest:
            with self.assertRaises(OperationalError):
                make_stream().listen()
        self.assertEqual(ingest.call_count, fink_alertstream.DATABASE_ATTEMPTS)
        self.assertEqual(sleep.call_count, fink_alertstream.DATABASE_ATTEMPTS - 1)
        consumer.store_offsets.assert_not_called()
        consumer.close.assert_called_once()

    def test_filters_are_reloaded_while_running(self, consumer_class, decode):
        """A filter switched off in the admin stops matching without a restart."""
        consumer_class.return_value.poll.side_effect = [FakeMessage(0), FakeMessage(1)]
        alert = make_alert(**NEO_ORBIT)
        decode.side_effect = [alert, another_detection(make_alert(designation='2026 XA1', **NEO_ORBIT), 5, 1.0)]

        def switch_filters_off(*args, **kwargs):
            AlertFilter.objects.update(enabled=False)
            return mock.DEFAULT

        with mock.patch.object(fink_alertstream, 'REFRESH_SECONDS', -1):
            with mock.patch('solsys_code.fink_alertstream.ingest_alert', wraps=ingest_alert) as ingest:
                ingest.side_effect = switch_filters_off
                make_stream(MAX_ALERTS=2).listen()
        self.assertEqual(list(Target.objects.values_list('name', flat=True)), ['189919'])


class TallyTest(SimpleTestCase):
    @staticmethod
    def ingested(pk, created, *filter_names):
        return SimpleNamespace(target=SimpleNamespace(pk=pk), created=created, filter_names=filter_names)

    def test_alert_matching_two_filters_counts_once_in_the_total_and_once_for_each(self):
        tally = Tally()
        tally.read = 10
        tally.add(self.ingested(1, True, 'NEOs', 'Watched'))
        tally.add(self.ingested(1, False, 'NEOs'))
        tally.add(self.ingested(2, False, 'Watched'))
        filters = [SimpleNamespace(name='Comets'), SimpleNamespace(name='NEOs'), SimpleNamespace(name='Watched')]
        self.assertEqual(
            tally.summary(filters),
            [
                '10 alerts read, 3 alerts stored, 2 targets (1 new)',
                '  Comets: 0 alerts stored, 0 targets (0 new)',
                '  NEOs: 2 alerts stored, 1 targets (1 new)',
                '  Watched: 2 alerts stored, 2 targets (1 new)',
            ],
        )
        self.assertEqual(
            tally.one_line(filters),
            '10 alerts read, 3 alerts stored, 2 targets (1 new); alerts by filter: Comets 0, NEOs 2, Watched 2',
        )

    def test_filter_no_longer_in_use_keeps_its_counts(self):
        """A filter switched off part way through a run still appears, after those in use."""
        tally = Tally()
        tally.add(self.ingested(1, True, 'Retired'))
        self.assertEqual(
            tally.summary([SimpleNamespace(name='Comets')])[1:],
            ['  Comets: 0 alerts stored, 0 targets (0 new)', '  Retired: 1 alerts stored, 1 targets (1 new)'],
        )

    def test_no_filters(self):
        self.assertEqual(
            Tally().one_line([]),
            '0 alerts read, 0 alerts stored, 0 targets (0 new); alerts by filter: no filters in use',
        )


class AlertStreamConfigTest(SimpleTestCase):
    def test_needs_a_group_of_its_own(self):
        with mock.patch('solsys_code.fink_alertstream.confluent_kafka.Consumer') as consumer_class:
            with self.assertRaisesMessage(ImproperlyConfigured, 'GROUP_ID'):
                make_stream(GROUP_ID=None).listen()
        consumer_class.assert_not_called()

    def test_missing_option_is_refused(self):
        with self.assertRaisesMessage(ImproperlyConfigured, 'TOPIC'):
            FinkRubinSSOAlertStream(URL='kafka:9092', GROUP_ID='fomo-test')

    def test_offsets_are_stored_only_after_handling(self):
        config = make_stream()._kafka_config()
        self.assertEqual(config['bootstrap.servers'], 'kafka:9092')
        self.assertEqual(config['group.id'], 'fomo-test')
        self.assertIs(config['enable.auto.offset.store'], False)
        self.assertNotIn('sasl.username', config)

    def test_authentication_needs_both_username_and_password(self):
        self.assertNotIn('sasl.username', make_stream(USERNAME='tim')._kafka_config())
        config = make_stream(USERNAME='tim', PASSWORD='secret')._kafka_config()
        self.assertEqual((config['sasl.username'], config['sasl.password']), ('tim', 'secret'))
        self.assertEqual(config['sasl.mechanism'], 'SCRAM-SHA-512')


class DecodeAlertTest(SimpleTestCase):
    def test_schema_comes_from_the_key_and_cutouts_are_dropped(self):
        schema = {
            'type': 'record',
            'name': 'alert',
            'fields': [
                {'name': 'diaSourceId', 'type': 'long'},
                {'name': 'cutoutScience', 'type': 'bytes'},
                {
                    'name': 'ssSource',
                    'type': {'type': 'record', 'name': 'ss', 'fields': [{'name': 'designation', 'type': 'string'}]},
                },
            ],
        }
        alert = {'diaSourceId': 42, 'cutoutScience': b'\x00' * 100, 'ssSource': {'designation': '2003 SY144'}}
        value = io.BytesIO()
        fastavro.schemaless_writer(value, fastavro.schema.parse_schema(schema), alert)
        decoded = decode_alert(json.dumps(schema).encode(), value.getvalue())
        self.assertEqual(decoded, {'diaSourceId': 42, 'ssSource': {'designation': '2003 SY144'}})
