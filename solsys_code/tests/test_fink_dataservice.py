"""Tests for the Fink archive module for backfilling Rubin photometry (solsys_code.fink_dataservice).

No test reaches Fink.
"""

from django.test import SimpleTestCase, TestCase
from tom_targets.models import Target, TargetName

from solsys_code.fink_dataservice import FinkLSSTDataService


class TestArchivePhotometry(SimpleTestCase):
    pass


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
