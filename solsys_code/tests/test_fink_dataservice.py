"""Tests for the Fink archive module for backfilling Rubin photometry (solsys_code.fink_dataservice).

No test reaches Fink.
"""

from unittest import mock

from django.test import SimpleTestCase, TestCase
from tom_targets.models import Target, TargetName

from solsys_code.fink_dataservice import FinkLSSTDataService
from solsys_code.fink_ingest import SOURCE_NAME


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
