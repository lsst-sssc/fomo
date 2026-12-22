"""Tests for the Fink solar system alert filters: solsys_code.fink_sso_filters and the AlertFilter model.

The baseline is a real alert read from Fink's ``fink_is_solar_system_lsst`` topic on 2026-12-16: a detection of
the main-belt asteroid (189919) 2003 SY144, with the image cutouts replaced by placeholders. Other objects are
made by editing a copy of it, so no network is needed.
"""

import copy
import json
from importlib.resources import files
from types import SimpleNamespace
from unittest import mock

import requests
from django.contrib import admin
from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from tom_targets.models import Target, TargetList, TargetName

from solsys_code import fink_sso_filters
from solsys_code.fink_sso_filters import (
    ANY_OBJECT,
    ASTEROID,
    COMET,
    alert_designations,
    filter_matches,
    is_comet,
    lookup_earth_moid,
    normalise_designation,
    parse_constraints,
)
from solsys_code.models import AlertFilter

BASELINE = json.loads(files('solsys_code.tests.data').joinpath('fink_is_solar_system_lsst_alert.json').read_text())


def make_alert(designation=None, object_type=None, **orbit):
    """A copy of the baseline alert with ``mpc_orbits`` fields overridden by keyword.

    ``designation`` replaces every name the alert carries, and ``object_type`` the object type in the MPC orbit
    record.
    """
    alert = copy.deepcopy(BASELINE)
    alert['mpc_orbits'].update(orbit)
    mpc_orb = json.loads(alert['mpc_orbits']['mpc_orb_jsonb'])
    if designation is not None:
        alert['ssSource']['designation'] = designation
        alert['mpc_orbits']['designation'] = designation
        alert['mpc_orbits']['unpacked_primary_provisional_designation'] = designation
        mpc_orb['designation_data'].update(permid=None, iau_name='', unpacked_secondary_provisional_designations=[])
    if object_type is not None:
        mpc_orb['categorization']['object_type_str'] = object_type
    alert['mpc_orbits']['mpc_orb_jsonb'] = json.dumps(mpc_orb)
    return alert


def make_filter(object_type=ANY_OBJECT, watched=None, constraints='', name='test', observation_reason=''):
    """A stand-in for an AlertFilter row, for the tests that need no database.

    ``watched`` is the set of names in the filter's watch list, or None for a filter with no watch list.
    """
    return SimpleNamespace(
        name=name,
        object_type=object_type,
        watch_list_id=None if watched is None else 1,
        watched_names=frozenset(watched or ()),
        constraints=constraints,
        observation_reason=observation_reason,
    )


class AlertDesignationsTest(SimpleTestCase):
    def test_alert_designations(self):
        """The permanent number comes from the MPC orbit record; ``ssSource`` only has the provisional one."""
        self.assertEqual(alert_designations(BASELINE), {'2003 SY144', '189919'})

    def test_alert_designations_include_name_and_secondary_designations(self):
        alert = copy.deepcopy(BASELINE)
        mpc_orb = json.loads(alert['mpc_orbits']['mpc_orb_jsonb'])
        mpc_orb['designation_data'].update(iau_name='Example', unpacked_secondary_provisional_designations=['1998 AB1'])
        alert['mpc_orbits']['mpc_orb_jsonb'] = json.dumps(mpc_orb)
        self.assertEqual(alert_designations(alert), {'2003 SY144', '189919', 'Example', '1998 AB1'})

    def test_unreadable_orbit_record_is_ignored(self):
        """A malformed MPC orbit record costs the permanent number but not the alert."""
        alert = copy.deepcopy(BASELINE)
        alert['mpc_orbits']['mpc_orb_jsonb'] = 'not json'
        self.assertEqual(alert_designations(alert), {'2003 SY144'})
        self.assertIs(is_comet(alert), False)

    def test_normalise_designation(self):
        self.assertEqual(normalise_designation('  2003   SY144 '), '2003 SY144')

    def test_is_comet_by_designation(self):
        for designation, expected in [
            ('C/2025 M2', True),
            ('P/2026 N2', True),
            ('D/1993 F2-A', True),
            ('70P', True),
            ('70P/Kojima', True),
            ('73P-B', True),
            ('3D', True),
            ('2003 SY144', False),
            ('189919', False),
            ('A/2017 U7', False),  # asteroid on a comet-like orbit
            ('Pholus', False),
        ]:
            with self.subTest(designation=designation):
                self.assertIs(is_comet(make_alert(designation=designation)), expected)

    def test_is_comet_by_object_type(self):
        """An object the MPC orbit record calls a comet is one whatever its designation looks like."""
        self.assertIs(is_comet(make_alert(object_type='Comet')), True)
        self.assertIs(is_comet(make_alert(object_type='Minor Planet')), False)


class ParseConstraintsTest(SimpleTestCase):
    def test_fields_are_mapped_to_the_alert(self):
        self.assertEqual(
            parse_constraints('q<1.3, 21.25<=H<=24.26, moid<0.005'),
            (('q', 'LT', (1.3,)), ('h', 'RG', (21.25, 24.26)), ('earth_moid', 'LT', (0.005,))),
        )

    def test_blank_gives_no_constraints(self):
        for text in ['', '   ', ' , ']:
            with self.subTest(text=text):
                self.assertEqual(parse_constraints(text), ())

    def test_is_defined(self):
        self.assertEqual(
            parse_constraints('H is defined, moid is not defined'), (('h', 'DF', ()), ('earth_moid', 'ND', ()))
        )

    def test_rejected(self):
        for text, message in [
            ('rot_per<4', 'Unknown field "rot_per"'),
            ('h<20', 'Unknown field "h"'),  # the JPL name is H
            ('q<small', 'not a number'),
            ('q<1|3', 'Wrong number of values'),
            ('30<=H<=20', 'minimum above its maximum'),
            ('1<q<=2', 'Mixed inclusive/exclusive'),
            ('q', 'Unsupported constraint format'),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesMessage(ValueError, message):
                    parse_constraints(text)


class FilterMatchesTest(SimpleTestCase):
    def test_observation_reason_is_matched_from_the_start(self):
        """The baseline alert's visit was made for ``ddf_cosmos``."""
        for reason, expected in [('ddf_', True), ('ddf_cosmos', True), ('ddf_xmm', False), ('cosmos', False)]:
            with self.subTest(reason=reason):
                self.assertIs(filter_matches(make_filter(observation_reason=reason), BASELINE), expected)

    def test_alert_without_an_observation_reason_does_not_match_one(self):
        alert = copy.deepcopy(BASELINE)
        for missing in (None, ''):
            with self.subTest(missing=missing):
                alert['observation_reason'] = missing
                self.assertIs(filter_matches(make_filter(observation_reason='ddf_'), alert), False)
                self.assertIs(filter_matches(make_filter(constraints='a<5'), alert), True)

    def test_operators(self):
        """Each operator against q = 2 au; the limits are exclusive unless written with =."""
        alert = make_alert(q=2.0)
        for constraints, expected in [
            ('q<2.5', True),
            ('q<2', False),
            ('q<=2', True),
            ('q>1.5', True),
            ('q>2', False),
            ('q>=2', True),
            ('q==2', True),
            ('q!=2', False),
            ('1.5<=q<=2', True),
            ('1.5<q<2', False),
            ('q is defined', True),
            ('q is not defined', False),
        ]:
            with self.subTest(constraints=constraints):
                self.assertIs(filter_matches(make_filter(constraints=constraints), alert), expected)

    def test_missing_value_fails_every_comparison(self):
        alert = make_alert(h=None)
        for constraints, expected in [
            ('H<30', False),
            ('H!=5', False),
            ('0<=H<=40', False),
            ('H is defined', False),
            ('H is not defined', True),
        ]:
            with self.subTest(constraints=constraints):
                self.assertIs(filter_matches(make_filter(constraints=constraints), alert), expected)

    def test_all_constraints_must_hold(self):
        alert_filter = make_filter(constraints='q<1.3, 21.25<=H<=24.26, moid<0.005')
        passing = dict(q=0.9, h=22.0, earth_moid=0.003)
        for overrides, expected in [
            ({}, True),
            ({'q': 1.3}, False),
            ({'h': 21.25}, True),  # 200 m at albedo 0.14
            ({'h': 21.24}, False),
            ({'h': 24.26}, True),  # 50 m at albedo 0.14
            ({'h': 24.27}, False),
            ({'earth_moid': 0.005}, False),
            ({'earth_moid': None}, False),
        ]:
            with self.subTest(overrides=overrides):
                self.assertIs(filter_matches(alert_filter, make_alert(**{**passing, **overrides})), expected)

    def test_missing_moid_is_looked_up_only_when_it_decides(self):
        """The lookup is made once everything else has passed, and its answer settles the match."""
        # The MOID constraint comes first, to show that the constraints after it are still checked before the lookup
        alert_filter = make_filter(constraints='moid<0.005, q<1.3, 21.25<=H<=24.26')
        no_moid = dict(q=0.9, h=22.0, earth_moid=None)
        for label, orbit, looked_up, expected_calls, expected in [
            ('small MOID from the lookup', no_moid, 0.003, 1, True),
            ('large MOID from the lookup', no_moid, 0.3, 1, False),
            ('lookup has no answer', no_moid, None, 1, False),
            ('alert has its own MOID', {**no_moid, 'earth_moid': 0.003}, 0.3, 0, True),
            ('q fails', {**no_moid, 'q': 2.0}, 0.003, 0, False),
            ('H fails', {**no_moid, 'h': 30.0}, 0.003, 0, False),
        ]:
            with self.subTest(label):
                lookup = mock.Mock(return_value=looked_up)
                alert = make_alert(**orbit)
                self.assertIs(filter_matches(alert_filter, alert, moid_lookup=lookup), expected)
                self.assertEqual(lookup.call_count, expected_calls)

    def test_missing_moid_fails_without_a_lookup(self):
        alert_filter = make_filter(constraints='q<1.3, moid<0.005')
        self.assertIs(filter_matches(alert_filter, make_alert(q=0.9, earth_moid=None)), False)

    def test_is_defined_never_triggers_the_lookup(self):
        """``moid is not defined`` asks what the alert carries, so it is answered from the alert alone."""
        lookup = mock.Mock(return_value=0.003)
        alert = make_alert(earth_moid=None)
        self.assertIs(filter_matches(make_filter(constraints='moid is not defined'), alert, moid_lookup=lookup), True)
        self.assertIs(filter_matches(make_filter(constraints='moid is defined'), alert, moid_lookup=lookup), False)
        lookup.assert_not_called()

    def test_object_type(self):
        asteroid, comet = BASELINE, make_alert(designation='C/2025 M2')
        for object_type, alert, expected in [
            (ANY_OBJECT, asteroid, True),
            (ANY_OBJECT, comet, True),
            (ASTEROID, asteroid, True),
            (ASTEROID, comet, False),
            (COMET, asteroid, False),
            (COMET, comet, True),
        ]:
            with self.subTest(object_type=object_type, comet=alert is comet):
                alert_filter = make_filter(object_type=object_type, constraints='q is defined')
                self.assertIs(filter_matches(alert_filter, alert), expected)

    def test_watch_list(self):
        """Matches on the permanent number or a provisional designation, whichever the watched target goes by."""
        for watched, expected in [
            ({'189919'}, True),
            ({'2003 SY144'}, True),
            ({'433', '2003 SY144'}, True),
            ({'433'}, False),
            ({'2003 sy144'}, False),  # case is significant
            (set(), False),  # an empty watch list matches nothing, unlike having no watch list
        ]:
            with self.subTest(watched=watched):
                self.assertIs(filter_matches(make_filter(watched=watched), BASELINE), expected)

    def test_no_watch_list_does_not_restrict(self):
        self.assertIs(filter_matches(make_filter(constraints='a<5'), BASELINE), True)

    def test_conditions_combine_with_and(self):
        watching = make_filter(object_type=ASTEROID, watched={'189919'}, constraints='a>30.1')
        self.assertIs(filter_matches(watching, make_alert(a=45.0)), True)
        self.assertIs(filter_matches(watching, make_alert(a=3.0)), False)
        not_watching = make_filter(object_type=ASTEROID, watched={'433'}, constraints='a>30.1')
        self.assertIs(filter_matches(not_watching, make_alert(a=45.0)), False)

    def test_unassociated_alert_matches_nothing(self):
        """An alert with no solar system association has null ``ssSource`` and ``mpc_orbits`` blocks."""
        alert = copy.deepcopy(BASELINE)
        alert['ssSource'] = None
        alert['mpc_orbits'] = None
        self.assertEqual(alert_designations(alert), set())
        for alert_filter in [
            make_filter(constraints='H is not defined'),
            make_filter(object_type=ASTEROID),
            make_filter(watched={'2003 SY144'}),
        ]:
            with self.subTest(alert_filter=alert_filter):
                self.assertIs(filter_matches(alert_filter, alert), False)


def jpl_response(status_code=200, moid='0.342'):
    """A stand-in for the JPL Small-Body Database's reply about one object."""
    response = mock.Mock(status_code=status_code)
    response.json.return_value = {'object': {}, 'orbit': {'moid': moid}} if status_code == 200 else {'code': '404'}
    response.raise_for_status.side_effect = None if status_code < 400 else requests.HTTPError(str(status_code))
    return response


@override_settings(CACHES={'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache'}})
@mock.patch('solsys_code.fink_sso_filters.requests.get')
class LookupEarthMoidTest(SimpleTestCase):
    """The cache is swapped for one in memory, so that clearing it between tests leaves the real one alone."""

    def setUp(self):
        cache.clear()

    def test_asks_jpl_by_permanent_number(self, get):
        get.return_value = jpl_response()
        self.assertEqual(lookup_earth_moid(BASELINE), 0.342)
        self.assertEqual(get.call_args.kwargs['params'], {'des': '189919'})

    def test_asks_by_provisional_designation_when_unnumbered(self, get):
        get.return_value = jpl_response()
        lookup_earth_moid(make_alert(designation='2017 XU55'))
        self.assertEqual(get.call_args.kwargs['params'], {'des': '2017 XU55'})

    def test_answer_is_kept_for_a_week(self, get):
        """One object raises many alerts; JPL is asked once."""
        get.return_value = jpl_response()
        alert = make_alert(designation='2017 XU55')
        with mock.patch.object(cache, 'set', wraps=cache.set) as cache_set:
            self.assertEqual(lookup_earth_moid(alert), 0.342)
            self.assertEqual(lookup_earth_moid(copy.deepcopy(alert)), 0.342)
        self.assertEqual(get.call_count, 1)
        cache_set.assert_called_once_with('jpl_earth_moid:2017_XU55', 0.342, 7 * 24 * 3600)

    def test_object_unknown_to_jpl_is_kept_too(self, get):
        for status_code in (400, 404):
            with self.subTest(status_code=status_code):
                cache.clear()
                get.reset_mock()
                get.return_value = jpl_response(status_code)
                self.assertIsNone(lookup_earth_moid(BASELINE))
                self.assertIsNone(lookup_earth_moid(BASELINE))
                self.assertEqual(get.call_count, 1)

    def test_object_with_no_moid_at_jpl(self, get):
        get.return_value = jpl_response(moid=None)
        self.assertIsNone(lookup_earth_moid(BASELINE))

    def test_failure_is_not_kept(self, get):
        """An outage gives None for that alert, and the next alert asks again."""
        for failure in (requests.ConnectionError('down'), jpl_response(503)):
            with self.subTest(failure=failure):
                cache.clear()
                get.reset_mock()
                get.side_effect = [failure, jpl_response()]
                # Not assertLogs: test_views turns logging off for the whole run when it is imported
                with mock.patch.object(fink_sso_filters.logger, 'warning') as warning:
                    self.assertIsNone(lookup_earth_moid(BASELINE))
                warning.assert_called_once()
                self.assertEqual(lookup_earth_moid(BASELINE), 0.342)
                self.assertEqual(get.call_count, 2)

    def test_alert_with_no_designation(self, get):
        alert = copy.deepcopy(BASELINE)
        alert['ssSource'] = None
        alert['mpc_orbits'] = None
        self.assertIsNone(lookup_earth_moid(alert))
        get.assert_not_called()


class AlertFilterModelTest(TestCase):
    def test_seeded_filters(self):
        """The migrations leave four starting filters, all enabled and all valid."""
        self.assertEqual(
            list(AlertFilter.objects.values_list('name', flat=True)),
            ['Known comets', 'NEOs 50-200 m with small Earth MOID', 'NEOs in deep fields', 'Trans-Neptunian objects'],
        )
        for alert_filter in AlertFilter.objects.all():
            with self.subTest(alert_filter=alert_filter):
                self.assertIs(alert_filter.enabled, True)
                self.assertIsNone(alert_filter.watch_list)
                alert_filter.full_clean()

    def test_seeded_filters_against_alerts(self):
        """Which of the starting filters each kind of object matches. The baseline alert is from COSMOS."""
        neo = make_alert(q=0.9, h=22.0, earth_moid=0.003)
        large_neo = make_alert(q=1.13, h=15.4, earth_moid=0.12)
        wide_survey_neo = make_alert(q=0.9, h=22.0, earth_moid=0.003)
        wide_survey_neo['observation_reason'] = 'pairs_gi_33.0'
        tno = make_alert(a=45.0, q=38.0)
        long_period_comet = make_alert(designation='C/2014 UN271', a=20000.0, q=10.9)
        for label, alert, expected in [
            ('main-belt asteroid', BASELINE, []),
            ('NEO', neo, ['NEOs 50-200 m with small Earth MOID', 'NEOs in deep fields']),
            ('large NEO far from Earth', large_neo, ['NEOs in deep fields']),
            ('NEO in the wide survey', wide_survey_neo, ['NEOs 50-200 m with small Earth MOID']),
            ('TNO', tno, ['Trans-Neptunian objects']),
            ('long-period comet', long_period_comet, ['Known comets']),
        ]:
            with self.subTest(label):
                matched = [f.name for f in AlertFilter.objects.filter(enabled=True) if filter_matches(f, alert)]
                self.assertEqual(matched, expected)

    def test_clean_rejects_bad_constraints(self):
        alert_filter = AlertFilter(name='bad', constraints='rot_per<4')
        with self.assertRaises(ValidationError) as caught:
            alert_filter.full_clean()
        self.assertIn('Unknown field "rot_per"', caught.exception.message_dict['constraints'][0])

    def test_clean_rejects_a_filter_with_no_condition(self):
        with self.assertRaisesMessage(ValidationError, 'Set at least one condition'):
            AlertFilter(name='everything').full_clean()

    def test_clean_accepts_each_condition_alone(self):
        for conditions in [
            {'constraints': 'a>30.1'},
            {'object_type': AlertFilter.ObjectType.COMET},
            {'watch_list': TargetList.objects.create(name='Campaign')},
            {'observation_reason': 'ddf_'},
        ]:
            with self.subTest(conditions=conditions):
                AlertFilter(name='one condition', **conditions).full_clean()

    def test_name_is_unique(self):
        with self.assertRaises(ValidationError) as caught:
            AlertFilter(name='Known comets', object_type=AlertFilter.ObjectType.COMET).full_clean()
        self.assertIn('name', caught.exception.message_dict)


class AlertFilterWatchListTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='Campaign')
        cls.gault = Target.objects.create(name='6478', type=Target.NON_SIDEREAL)
        TargetName.objects.create(target=cls.gault, name='1988 JC1')
        cls.other = Target.objects.create(name='433', type=Target.NON_SIDEREAL)
        cls.campaign.targets.add(cls.gault)

    def test_watched_names_are_the_names_and_aliases_of_the_targets_in_the_list(self):
        alert_filter = AlertFilter.objects.create(name='Campaign targets', watch_list=self.campaign)
        self.assertEqual(alert_filter.watched_names, {'6478', '1988 JC1'})

    def test_no_watch_list_watches_nothing(self):
        self.assertEqual(AlertFilter.objects.get(name='Known comets').watched_names, frozenset())

    def test_matches_a_target_only_while_it_is_in_the_list(self):
        """Taking a target out of the list ends the matching, once the filter is loaded afresh."""
        AlertFilter.objects.create(name='Campaign targets', watch_list=self.campaign)
        gault = make_alert(designation='1988 JC1')
        eros = make_alert(designation='433')

        def matches(alert):
            return filter_matches(AlertFilter.objects.get(name='Campaign targets'), alert)

        self.assertIs(matches(gault), True)
        self.assertIs(matches(eros), False)
        self.campaign.targets.remove(self.gault)
        self.assertIs(matches(gault), False)

    def test_watched_names_are_read_once_for_each_loaded_filter(self):
        """The stream evaluates a filter against every alert, so the list must not be queried each time."""
        alert_filter = AlertFilter.objects.create(name='Campaign targets', watch_list=self.campaign)
        self.assertEqual(alert_filter.watched_names, {'6478', '1988 JC1'})
        with self.assertNumQueries(0):
            for _ in range(3):
                filter_matches(alert_filter, make_alert(designation='1988 JC1'))

    def test_deleting_the_watch_list_deletes_the_filter(self):
        """Left in place without its list, the filter would widen from those targets to every object."""
        AlertFilter.objects.create(name='Campaign targets', watch_list=self.campaign, constraints='q<5')
        self.campaign.delete()
        self.assertFalse(AlertFilter.objects.filter(name='Campaign targets').exists())

    def test_filter_cannot_watch_its_own_matches(self):
        alert_filter = AlertFilter.objects.get(name='Known comets')
        alert_filter.watch_list = alert_filter.get_target_list()
        with self.assertRaises(ValidationError) as caught:
            alert_filter.full_clean()
        self.assertIn('watch_list', caught.exception.message_dict)

    def test_filter_can_watch_another_filters_matches(self):
        comets = AlertFilter.objects.get(name='Known comets').get_target_list()
        AlertFilter(name='Faint comets', watch_list=comets, constraints='H>15').full_clean()


class AlertFilterAdminTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.staff = User.objects.create_superuser('admin', password='pw')
        cls.user = User.objects.create_user('user', password='pw')

    def test_registered(self):
        self.assertTrue(admin.site.is_registered(AlertFilter))

    def test_staff_can_list_and_open_filters(self):
        self.client.force_login(self.staff)
        response = self.client.get(reverse('admin:solsys_code_alertfilter_changelist'))
        self.assertContains(response, 'Trans-Neptunian objects')
        tno = AlertFilter.objects.get(name='Trans-Neptunian objects')
        response = self.client.get(reverse('admin:solsys_code_alertfilter_change', args=[tno.pk]))
        self.assertContains(response, 'An alert matches when it meets every condition set here.')

    def test_other_users_cannot_reach_the_admin(self):
        self.client.force_login(self.user)
        response = self.client.get(reverse('admin:solsys_code_alertfilter_changelist'))
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login/', response.url)

    def test_admin_refuses_bad_constraints(self):
        """A constraint the consumer could not evaluate never reaches the database."""
        self.client.force_login(self.staff)
        response = self.client.post(
            reverse('admin:solsys_code_alertfilter_add'),
            {'name': 'bad', 'description': '', 'enabled': 'on', 'object_type': 'any', 'constraints': 'q<small'},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'not a number')
        self.assertFalse(AlertFilter.objects.filter(name='bad').exists())

    def test_admin_saves_a_valid_filter(self):
        self.client.force_login(self.staff)
        response = self.client.post(
            reverse('admin:solsys_code_alertfilter_add'),
            {
                'name': 'Centaurs',
                'description': '',
                'enabled': 'on',
                'object_type': 'asteroid',
                'constraints': '5.2<a<30.1',
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(AlertFilter.objects.get(name='Centaurs').constraints, '5.2<a<30.1')

    def test_admin_saves_a_filter_on_observation_reason(self):
        self.client.force_login(self.staff)
        response = self.client.post(
            reverse('admin:solsys_code_alertfilter_add'),
            {
                'name': 'COSMOS',
                'description': '',
                'enabled': 'on',
                'object_type': 'any',
                'observation_reason': 'ddf_cosmos',
                'constraints': '',
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(AlertFilter.objects.get(name='COSMOS').observation_reason, 'ddf_cosmos')
