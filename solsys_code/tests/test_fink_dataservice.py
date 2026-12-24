"""Tests for the Fink archive module for backfilling Rubin photometry (solsys_code.fink_dataservice).

No test reaches Fink.
"""

from unittest import mock

import requests
from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from tom_dataproducts.models import PhotometryReducedDatum
from tom_dataservices.dataservices import QueryServiceError
from tom_targets.models import Target, TargetName

from solsys_code.fink_dataservice import FinkLSSTDataService
from solsys_code.fink_ingest import SOURCE_NAME, store_photometry

# A detection of (8567) 1996 HW1 as Fink's archive returned it on 2026-12-22
ARCHIVE_ROW = {
    'r:band': 'z',
    'r:diaSourceId': 171374333777150061,
    'r:ephOffset': 0.010119442,
    'r:exposureTime': 30.001055,
    'r:extendedness': 0.0006268938,
    'r:helioRange': 2.385696,
    'r:midpointMjdTai': 61396.3031165477,
    'r:observation_reason': 'ddf_cosmos',
    'r:packed_primary_provisional_designation': 'J96H01W',
    'r:phaseAngle': 21.083511,
    'r:psfFlux': 111021.75,
    'r:psfFluxErr': 544.15674,
    'r:reliability': 1.0,
    'r:snr': 202.67624,
    'r:topoRange': 1.7451657,
    'r:trailLength': None,
    'f:sso_name': '1996 HW1',
}


class BuildQueryParametersFromTargetTest(TestCase):
    def test_numbered_target_is_queried_by_its_provisional_designation(self):
        """Fink's name resolver refuses a bare number such as 8567."""
        target = Target.objects.create(name='8567', type=Target.NON_SIDEREAL)
        TargetName.objects.create(target=target, name='1996 HW1')

        parameters = FinkLSSTDataService().build_query_parameters_from_target(target)

        self.assertEqual(parameters['n_or_d'], '1996 HW1')

    def test_target_with_only_a_number_has_nothing_to_query(self):
        target = Target.objects.create(name='8567', type=Target.NON_SIDEREAL)

        parameters = FinkLSSTDataService().build_query_parameters_from_target(target)

        self.assertEqual(parameters, {})


class QueryServiceTest(SimpleTestCase):
    def setUp(self):
        patcher = mock.patch('solsys_code.fink_dataservice.requests.post')
        self.post = patcher.start()
        self.addCleanup(patcher.stop)

    def test_is_named_after_the_source_of_rubin_photometry(self):
        """TOM's "Check for new data" finds the service by this name."""
        self.assertEqual(FinkLSSTDataService.name, SOURCE_NAME)

    def test_posts_the_name_and_returns_the_rows(self):
        rows = [{'r:diaSourceId': 1}, {'r:diaSourceId': 2}]
        self.post.return_value.json.return_value = rows

        result = FinkLSSTDataService().query_service({'n_or_d': '1996 HW1'})

        self.assertEqual(result, rows)
        self.assertEqual(self.post.call_args.args[0], 'https://api.lsst.fink-portal.org/api/v1/sso')
        payload = self.post.call_args.kwargs['json']
        self.assertEqual(payload['n_or_d'], '1996 HW1')
        self.assertEqual(payload['output-format'], 'json')
        columns = payload['columns'].split(',')
        self.assertIn('r:psfFlux', columns)
        self.assertNotIn('f:sso_name', columns)  # Fink adds this itself, and fails if it is asked for
        self.assertIn('timeout', self.post.call_args.kwargs)
        self.post.return_value.raise_for_status.assert_called_once_with()

    def test_nothing_to_query_does_not_call_fink(self):
        self.assertEqual(FinkLSSTDataService().query_service({}), [])
        self.post.assert_not_called()


class StoreArchivePhotometryTest(TestCase):
    def setUp(self):
        self.target = Target.objects.create(name='8567', type=Target.NON_SIDEREAL)
        self.service = FinkLSSTDataService()

    def test_archive_row_is_stored_as_the_stream_stored_the_same_detection(self):
        """The expected values are those the alert stream stored for this diaSourceId."""
        datums = self.service.to_reduced_datums(self.target, {'photometry': [ARCHIVE_ROW]})

        datum = PhotometryReducedDatum.objects.get()
        self.assertEqual(datums, [datum])
        self.assertEqual(datum.target, self.target)
        self.assertEqual(datum.source_name, 'Fink/LSST')
        self.assertEqual(datum.source_location, '171374333777150061')
        self.assertEqual(datum.bandpass, 'z')
        self.assertAlmostEqual(datum.brightness, 18.786480, places=5)
        self.assertAlmostEqual(datum.brightness_error, 0.005322, places=5)
        self.assertEqual(datum.timestamp.isoformat(timespec='milliseconds'), '2026-12-22T07:15:52.269+00:00')
        self.assertAlmostEqual(datum.value['phase_angle'], 21.083511, places=5)
        self.assertAlmostEqual(datum.value['helio_range'], 2.385696, places=5)
        self.assertNotIn('trail_length', datum.value)

    def test_detection_the_stream_already_stored_is_not_stored_again(self):
        source = {'psfFlux': 111021.75, 'psfFluxErr': 544.15674, 'midpointMjdTai': 61396.3031165477, 'band': 'z'}
        store_photometry(self.target, {'diaSourceId': 171374333777150061, 'diaSource': source})

        self.service.to_reduced_datums(self.target, {'photometry': [ARCHIVE_ROW]})
        self.service.to_reduced_datums(self.target, {'photometry': [ARCHIVE_ROW]})

        self.assertEqual(PhotometryReducedDatum.objects.count(), 1)

    def test_detection_without_positive_flux_is_left_out(self):
        """It has no magnitude, so store_photometry stores nothing for it."""
        row = {**ARCHIVE_ROW, 'r:diaSourceId': 171374333777150062, 'r:psfFlux': -120.0}

        datums = self.service.to_reduced_datums(self.target, {'photometry': [row, ARCHIVE_ROW]})

        self.assertEqual(datums, [PhotometryReducedDatum.objects.get()])


class CheckForNewDataTest(TestCase):
    """TOM's "Check for new data" button runs updatereduceddata for the target."""

    def setUp(self):
        self.target = Target.objects.create(name='8567', type=Target.NON_SIDEREAL)
        TargetName.objects.create(target=self.target, name='1996 HW1')
        # The button only asks a service about targets that already have photometry from it
        FinkLSSTDataService().to_reduced_datums(self.target, {'photometry': [ARCHIVE_ROW]})
        patcher = mock.patch('solsys_code.fink_dataservice.requests.post')
        self.post = patcher.start()
        self.addCleanup(patcher.stop)

    def test_earlier_detections_are_fetched_from_fink(self):
        earlier = {**ARCHIVE_ROW, 'r:diaSourceId': 171347953033674811, 'r:midpointMjdTai': 61390.25}
        self.post.return_value.json.return_value = [ARCHIVE_ROW, earlier]

        result = call_command('updatereduceddata', target_id=self.target.pk)

        self.assertEqual(result, 'Update completed successfully')
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.kwargs['json']['n_or_d'], '1996 HW1')
        stored = PhotometryReducedDatum.objects.filter(target=self.target, source_name=SOURCE_NAME)
        self.assertCountEqual(
            stored.values_list('source_location', flat=True), ['171374333777150061', '171347953033674811']
        )

    def test_error_from_fink_is_reported_and_keeps_what_is_stored(self):
        self.post.return_value.raise_for_status.side_effect = requests.HTTPError('500 Server Error')

        result = call_command('updatereduceddata', target_id=self.target.pk)

        self.assertIn('Update completed with errors', result)
        self.assertEqual(PhotometryReducedDatum.objects.count(), 1)

    def test_fink_not_answering_is_reported_like_any_other_error(self):
        self.post.side_effect = requests.Timeout('timed out')

        result = call_command('updatereduceddata', target_id=self.target.pk)

        self.assertIn('Update completed with errors', result)


def mpc_answer(name, designation, permid=None):
    """What the MPC's designation service says of one object, cut down to what is read."""
    return {
        'found': 1,
        'name': name,
        'permid': permid,
        'unpacked_primary_provisional_designation': designation,
        'disambiguation_list': None,
    }


# The results page caches what it shows, so keep it out of the cache the running site uses
@override_settings(CACHES={'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache'}})
class QueryFormTest(TestCase):
    """The Fink/LSST page in TOM's Data Services menu."""

    def setUp(self):
        self.client.force_login(User.objects.create_user('observer'))
        self.mpc = self.replace('solsys_code.fink_dataservice.requests.get')
        self.fink = self.replace('solsys_code.fink_dataservice.requests.post')

    def replace(self, path):
        patcher = mock.patch(path)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def build(self, entered, answer):
        self.mpc.return_value.json.return_value = {entered.strip(): answer}
        return FinkLSSTDataService().build_query_parameters({'objectId': entered, 'query_save': False})

    def submit(self, entered):
        return self.client.post(
            reverse('dataservices:create'), {'data_service': SOURCE_NAME, 'objectId': entered}, follow=True
        )

    def test_number_or_name_becomes_the_provisional_designation(self):
        for entered in ('3200', '(3200)', ' Phaethon '):
            with self.subTest(entered=entered):
                parameters = self.build(entered, mpc_answer('Phaethon', '1983 TB', '3200'))
                self.assertEqual(parameters, {'n_or_d': '1983 TB'})
                self.assertEqual(self.mpc.call_args.kwargs['json'], {'ids': [entered.strip()]})

    def test_object_with_an_old_style_designation_is_asked_for_by_name(self):
        """Fink refuses a designation such as A898 PA."""
        self.assertEqual(self.build('433', mpc_answer('Eros', 'A898 PA', '433')), {'n_or_d': 'Eros'})

    def test_name_of_several_objects_is_refused_with_the_choices(self):
        answer = {
            'found': 3,
            'disambiguation_list': [
                {'name': 'Halley', 'permid': '1P', 'unpacked_primary_provisional_designation': 'P/1682 Q1'},
                {'name': 'Halley', 'permid': '2688', 'unpacked_primary_provisional_designation': '1982 HG1'},
                {'name': 'Halley', 'permid': None, 'unpacked_primary_provisional_designation': 'C/2099 A1'},
            ],
        }
        with self.assertRaisesMessage(QueryServiceError, '1P (P/1682 Q1), 2688 (1982 HG1), C/2099 A1.'):
            self.build('Halley', answer)

    def test_unknown_object_is_refused(self):
        with self.assertRaisesMessage(QueryServiceError, 'nonsense1'):
            self.build('nonsense1', {'found': 0, 'disambiguation_list': None})

    def test_nothing_entered_is_refused(self):
        with self.assertRaises(QueryServiceError):
            FinkLSSTDataService().build_query_parameters({'objectId': ' '})
        self.mpc.assert_not_called()

    def test_designation_still_works_when_the_mpc_does_not_answer(self):
        self.mpc.side_effect = requests.Timeout('timed out')

        parameters = FinkLSSTDataService().build_query_parameters({'objectId': '1996 HW1'})

        self.assertEqual(parameters, {'n_or_d': '1996 HW1'})
        for number in ('8567', '(8567)'):
            with self.subTest(number=number), self.assertRaisesMessage(QueryServiceError, 'designation'):
                FinkLSSTDataService().build_query_parameters({'objectId': number})

    def test_results_page_summarises_the_detections(self):
        self.mpc.return_value.json.return_value = {'8567': mpc_answer(None, '1996 HW1', '8567')}
        earlier = {**ARCHIVE_ROW, 'r:diaSourceId': 171374333777150062, 'r:midpointMjdTai': 61390.25, 'r:band': 'g'}
        self.fink.return_value.json.return_value = [ARCHIVE_ROW, earlier]

        response = self.submit('8567')

        self.assertEqual(self.fink.call_args.kwargs['json']['n_or_d'], '1996 HW1')
        self.assertEqual(
            response.context['results'],
            [
                {
                    'id': 0,
                    'name': '1996 HW1',
                    'detections': 2,
                    'bands': 'g, z',
                    'first_detection': '2026-12-16 05:59',
                    'last_detection': '2026-12-22 07:15',
                }
            ],
        )

    def test_what_was_entered_is_escaped_in_the_error_shown(self):
        """The results page shows a QueryServiceError as HTML."""
        entered = '<script>alert(1)</script>'
        self.mpc.return_value.json.return_value = {entered: {'found': 0, 'disambiguation_list': None}}

        response = self.submit(entered)

        self.assertContains(response, '&lt;script&gt;alert(1)')
        self.assertNotContains(response, entered)

    def test_object_rubin_has_not_seen_gives_no_results(self):
        self.fink.return_value.json.return_value = []

        self.assertEqual(FinkLSSTDataService().query_targets({'n_or_d': '2010 JO69'}), [])
