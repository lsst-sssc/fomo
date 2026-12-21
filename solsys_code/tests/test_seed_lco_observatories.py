from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase

from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.solsys_code_observatory.utils import MPCObscodeFetcher
from solsys_code.tests.lco_observatories import mpc_obscodes
from solsys_code.visibility import LCO_SITES

OBSCODES = mpc_obscodes()
LCO_OBSCODES = {obscode for _, obscode in LCO_SITES.values()}


def fake_query(fetcher, obscode, dbg=False):
    """Stands in for ``MPCObscodeFetcher.query`` with an MPC API response built from the bundled codes."""
    entry = OBSCODES[obscode]
    fetcher.obs_data = {
        'obscode': obscode,
        'name_utf8': entry['Name'],
        'short_name': entry['Name'],
        'old_names': None,
        'longitude': str(entry['Longitude']),
        'rhocosphi': str(entry['cos']),
        'rhosinphi': str(entry['sin']),
        'created_at': 'Sat, 25 May 2019 00:11:26 GMT',
        'updated_at': 'Tue, 15 Apr 2025 20:52:50 GMT',
        'observations_type': 'optical',
        'uses_two_line_observations': False,
    }


def fake_query_without_k91(fetcher, obscode, dbg=False):
    """As ``fake_query``, but the MPC does not know K91."""
    if obscode == 'K91':
        fetcher.obs_data = None
        return {'error': 'input_error', 'message': "obscodes failed: No obscode 'K91'"}
    return fake_query(fetcher, obscode, dbg)


class TestSeedLCOObservatories(TestCase):
    def seed(self, query=fake_query):
        out, err = StringIO(), StringIO()
        with patch.object(MPCObscodeFetcher, 'query', autospec=True, side_effect=query):
            call_command('seed_lco_observatories', stdout=out, stderr=err)
        return out.getvalue(), err.getvalue()

    def test_creates_a_row_for_each_lco_site(self):
        out, _ = self.seed()

        self.assertEqual(set(Observatory.objects.values_list('obscode', flat=True)), LCO_OBSCODES)
        lsc = Observatory.objects.get(obscode='W85')
        self.assertEqual(lsc.name, 'Cerro Tololo-LCO A')
        self.assertEqual(lsc.short_name, 'Cerro Tololo-LCO A')
        self.assertAlmostEqual(lsc.lat, -30.167, places=2)
        self.assertAlmostEqual(lsc.lon, -70.805, places=2)
        self.assertAlmostEqual(lsc.altitude, 2200, delta=50)
        self.assertEqual(out.count('created'), 6)

    def test_running_it_again_changes_nothing(self):
        self.seed()
        before = list(Observatory.objects.order_by('obscode').values('pk', 'obscode', 'name', 'lat', 'lon', 'altitude'))

        out, _ = self.seed()

        after = list(Observatory.objects.order_by('obscode').values('pk', 'obscode', 'name', 'lat', 'lon', 'altitude'))
        self.assertEqual(after, before)
        self.assertEqual(out.count('updated'), 6)

    def test_corrects_a_row_the_plan_panel_used_to_invent(self):
        # Before the command existed the Plan panel made rows like this one on its first use
        invented = Observatory.objects.create(
            obscode='W85', name='Cerro Tololo-LCO', short_name='', lat=-30.167, lon=-70.805, altitude=2198
        )

        out, _ = self.seed()

        self.assertEqual(Observatory.objects.count(), 6)
        corrected = Observatory.objects.get(obscode='W85')
        self.assertEqual(corrected.pk, invented.pk)
        self.assertEqual(corrected.name, 'Cerro Tololo-LCO A')
        self.assertEqual(corrected.short_name, 'Cerro Tololo-LCO A')
        self.assertNotEqual(corrected.lat, -30.167)
        self.assertEqual((out.count('updated'), out.count('created')), (1, 5))

    def test_a_site_the_mpc_does_not_return_fails_the_command_after_the_others(self):
        with self.assertRaises(CommandError) as raised:
            self.seed(fake_query_without_k91)

        self.assertIn('K91', str(raised.exception))
        self.assertEqual(set(Observatory.objects.values_list('obscode', flat=True)), LCO_OBSCODES - {'K91'})

    def test_a_name_already_used_by_another_code_fails_that_site_only(self):
        Observatory.objects.create(obscode='K99', name='Sutherland-LCO A', short_name='', lat=0, lon=0, altitude=0)

        with self.assertRaises(CommandError) as raised:
            self.seed()

        self.assertIn('K91', str(raised.exception))
        self.assertEqual(set(Observatory.objects.values_list('obscode', flat=True)), (LCO_OBSCODES - {'K91'}) | {'K99'})
