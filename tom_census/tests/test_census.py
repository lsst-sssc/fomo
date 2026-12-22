from datetime import UTC, date, datetime, timedelta
from io import StringIO

from django.contrib.auth.models import User
from django.core.exceptions import ImproperlyConfigured
from django.core.management import CommandError, call_command
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from tom_census.config import check_settings, get_metrics
from tom_census.counting import backfill, take_census
from tom_census.history import OTHER_LABEL, SERIES_COLORS, get_history
from tom_census.models import CensusCount

USERS = {'model': 'auth.User', 'label': 'Users', 'date_field': 'date_joined'}
USERS_BY_NAME = {'model': 'auth.User', 'label': 'Users by name', 'group_by': 'last_name'}


def census(*metrics, **options):
    """Override TOM_CENSUS with the given metrics."""
    return override_settings(TOM_CENSUS={'METRICS': list(metrics), **options})


class TestConfig(SimpleTestCase):
    @override_settings()
    def test_default_metrics_are_valid(self):
        from django.conf import settings

        del settings.TOM_CENSUS
        self.assertIn('tom_targets.BaseTarget', [metric.name for metric in get_metrics()])

    def test_invalid_metrics_are_reported(self):
        for entry, message in [
            ({'label': 'x'}, 'needs a "model"'),
            ({'model': 'nowhere.Nothing'}, 'not installed'),
            ({'model': 'auth.User', 'groupby': 'x'}, 'unknown keys: groupby'),
            ({'model': 'auth.User', 'group_by': 'nothing'}, 'nothing'),
            ({'model': 'auth.User', 'date_field': 'nothing'}, 'nothing'),
            ({'model': 'auth.User', 'date_field': 'username'}, 'not a date field'),
            ({'model': 'auth.User', 'filter': {'is_staff': True}}, 'unique "name"'),
            ({'model': 'auth.User', 'name': 'x', 'filter': {'nothing': True}}, 'nothing'),
        ]:
            with self.subTest(entry=entry), census(entry):
                with self.assertRaisesRegex(ImproperlyConfigured, message):
                    get_metrics()
                self.assertEqual([error.id for error in check_settings(None)], ['tom_census.E001'])

    def test_duplicate_names_are_reported(self):
        with census(USERS, USERS), self.assertRaisesRegex(ImproperlyConfigured, 'more than one'):
            get_metrics()


class CensusTestCase(TestCase):
    """Starts without the anonymous user that django-guardian creates."""

    def setUp(self):
        User.objects.all().delete()

    def add_users(self, *names, joined=None):
        start = User.objects.count()
        for number, name in enumerate(names, start=start):
            User.objects.create(username=f'user{number}', last_name=name, date_joined=joined or timezone.now())

    def stored(self):
        return list(CensusCount.objects.order_by('date', 'group').values_list('date', 'group', 'count'))


class TestTakeCensus(CensusTestCase):
    @census(USERS)
    def test_second_run_on_a_day_replaces_the_first(self):
        day = date(2026, 12, 1)
        self.add_users('a')
        take_census(get_metrics(), day)
        self.add_users('b')
        self.assertEqual(take_census(get_metrics(), day), {'auth.User': 2})
        self.assertEqual(self.stored(), [(day, '', 2)])

    @census(USERS_BY_NAME)
    def test_group_that_empties_gets_one_zero(self):
        self.add_users('a', 'a', 'b', '')
        take_census(get_metrics(), date(2026, 12, 1))
        User.objects.filter(last_name='b').delete()
        take_census(get_metrics(), date(2026, 12, 2))
        take_census(get_metrics(), date(2026, 12, 3))
        b_counts = [(day.day, count) for day, group, count in self.stored() if group == 'b']
        self.assertEqual(b_counts, [(1, 1), (2, 0)])
        self.assertIn((date(2026, 12, 3), 'a', 2), self.stored())
        self.assertIn((date(2026, 12, 3), '', 1), self.stored())

    @census({'model': 'auth.User', 'name': 'staff', 'filter': {'is_staff': True}})
    def test_filter(self):
        self.add_users('a', 'b')
        User.objects.filter(last_name='a').update(is_staff=True)
        self.assertEqual(take_census(get_metrics()), {'staff': 1})


class TestBackfill(CensusTestCase):
    @census(USERS)
    def test_counts_accumulate_and_stop_at_the_first_census(self):
        self.add_users('a', 'b', joined=datetime(2026, 11, 1, 23, 59, tzinfo=UTC))
        self.add_users('c', joined=datetime(2026, 11, 5, tzinfo=UTC))
        self.add_users('d', joined=datetime(2026, 12, 1, 6, tzinfo=UTC))
        metric = get_metrics()[0]
        take_census([metric], date(2026, 12, 1))
        self.assertEqual(backfill(metric), 2)
        expected = [(date(2026, 11, 1), '', 2), (date(2026, 11, 5), '', 3), (date(2026, 12, 1), '', 4)]
        self.assertEqual(self.stored(), expected)
        self.assertEqual(backfill(metric), 0)
        self.assertEqual(CensusCount.objects.filter(backfilled=True).count(), 2)

    @census({**USERS, 'group_by': 'last_name'})
    def test_groups_accumulate_separately(self):
        self.add_users('a', 'b', joined=datetime(2026, 11, 1, tzinfo=UTC))
        self.add_users('a', joined=datetime(2026, 11, 2, tzinfo=UTC))
        backfill(get_metrics()[0])
        expected = [(date(2026, 11, 1), 'a', 1), (date(2026, 11, 1), 'b', 1), (date(2026, 11, 2), 'a', 2)]
        self.assertEqual(self.stored(), expected)


class TestCommand(CensusTestCase):
    @census(USERS, USERS_BY_NAME)
    def test_backfill_option(self):
        self.add_users('a', joined=timezone.now() - timedelta(days=5))
        out = StringIO()
        call_command('take_census', '--backfill', stdout=out)
        self.assertIn('auth.User: 1\n', out.getvalue())
        self.assertIn('auth.User: 1 earlier counts stored', out.getvalue())
        self.assertIn('auth.User:last_name: no date_field', out.getvalue())

    @census({'model': 'nowhere.Nothing'})
    def test_invalid_setting(self):
        with self.assertRaises(CommandError):
            call_command('take_census', skip_checks=True)


class TestHistory(CensusTestCase):
    def store(self, metric, day, **counts):
        for group, count in counts.items():
            CensusCount.objects.create(metric=metric.name, group=group, date=date(2026, 12, day), count=count)

    @census(USERS_BY_NAME)
    def test_changes(self):
        metric = get_metrics()[0]
        self.store(metric, 1, a=10)
        self.store(metric, 9, a=12, b=5)
        self.store(metric, 10, a=11, b=5)
        history = get_history(metric)
        self.assertEqual(history.total.counts, [10, 17, 16])
        # 1 day, 7 days (from the count on the 1st), and 30 days, which the history does not reach.
        self.assertEqual(history.total.changes, [-1, 6, None])
        self.assertEqual([(group.label, group.changes) for group in history.groups][1], ('b', [0, 5, None]))

    @census(USERS_BY_NAME)
    def test_growth_from_an_empty_table(self):
        metric = get_metrics()[0]
        take_census([metric], date(2026, 12, 1))
        self.assertEqual(get_history(metric).total.counts, [0])
        self.assertEqual(get_history(metric).groups, [])
        self.add_users('a', 'a')
        take_census([metric], date(2026, 12, 2))
        history = get_history(metric)
        self.assertEqual((history.total.counts, history.total.changes[0]), ([0, 2], 2))
        self.assertEqual([group.label for group in history.groups], ['a'])

    @census(USERS_BY_NAME)
    def test_small_groups_are_added_together(self):
        metric = get_metrics()[0]
        self.store(metric, 1, **{f'g{number}': 100 - number for number in range(10)})
        history = get_history(metric)
        self.assertEqual(len(history.groups), len(SERIES_COLORS) + 1)
        self.assertEqual((history.groups[-1].label, history.groups[-1].current), (OTHER_LABEL, 93 + 92 + 91))


class TestCensusView(TestCase):
    def setUp(self):
        self.url = reverse('tom_census:census')
        self.staff = User.objects.create_user('staff', password='x', is_staff=True)
        self.user = User.objects.create_user('user', password='x')

    @census(USERS, USERS_BY_NAME)
    def test_staff_only_by_default(self):
        link = f'href="{self.url}"'
        self.assertRedirects(
            self.client.get(self.url), f'{reverse("login")}?next={self.url}', fetch_redirect_response=False
        )
        self.assertNotContains(self.client.get(reverse('home')), link)
        self.client.force_login(self.user)
        # TOM Toolkit's Raise403Middleware turns the 403 into a redirect with this message.
        self.assertContains(self.client.get(self.url, follow=True), 'You do not have permission')
        self.assertNotContains(self.client.get(reverse('home')), link)
        self.client.force_login(self.staff)
        self.assertContains(self.client.get(self.url), 'Nothing has been counted yet')
        self.assertContains(self.client.get(reverse('home')), link)

    @census(USERS, STAFF_ONLY=False)
    def test_can_be_opened_to_everyone(self):
        self.assertEqual(self.client.get(self.url).status_code, 200)
        self.assertContains(self.client.get(reverse('home')), f'href="{self.url}"')

    @census(USERS, USERS_BY_NAME)
    def test_counts_and_graphs(self):
        User.objects.update(last_name='<script>alert(1)</script>')
        take_census(get_metrics(), timezone.localdate() - timedelta(days=3))
        self.client.force_login(self.staff)
        response = self.client.get(self.url)
        self.assertContains(response, 'The graph will appear once', count=2)
        self.assertNotContains(response, 'plotly-graph-div')
        self.assertContains(response, 'out of date')
        take_census(get_metrics())
        response = self.client.get(self.url)
        self.assertContains(response, 'plotly-graph-div', count=2)
        self.assertNotContains(response, 'out of date')
        self.assertNotContains(response, '<script>alert(1)')
