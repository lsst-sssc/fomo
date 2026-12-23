"""Tests for the Fink archive module for backfilling Rubin photometry (solsys_code.fink_dataservice).

No test reaches Fink.
"""

from unittest import mock

from django.test import SimpleTestCase, TestCase
from tom_dataproducts.models import PhotometryReducedDatum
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
