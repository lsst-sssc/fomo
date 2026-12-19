"""Tests for the check on Rubin's upstream association (solsys_code.fink_upstream).

No test reaches Fink: its statistics, and the clock, are replaced throughout.
"""

import datetime
from unittest import mock

import requests
from django.test import SimpleTestCase

from solsys_code import fink_upstream
from solsys_code.fink_upstream import QuietStreamCheck, day_obs, night_counts, nights_without_sso

TODAY = datetime.date(2026, 12, 18)
FAILED_NIGHT = ('20261217', 62321)


class DayObsTest(SimpleTestCase):
    def test_rubin_day_obs_is_the_day_before_fink_night(self):
        """The mpSky outage: Fink's night 20261217 is the night that began in Chile on 2026-12-16."""
        self.assertEqual(day_obs('20261217'), '2026-12-16')

    def test_across_the_start_of_a_month_and_a_year(self):
        self.assertEqual(day_obs('20261201'), '2026-11-30')
        self.assertEqual(day_obs('20270101'), '2026-12-31')


class NightCountsTest(SimpleTestCase):
    def rows(self, rows):
        post = mock.patch.object(fink_upstream.requests, 'post').start()
        self.addCleanup(mock.patch.stopall)
        post.return_value.json.return_value = rows
        return post

    def test_asks_for_the_month_and_gives_the_counts_as_numbers(self):
        post = self.rows(
            [
                {'f:night': '20261216', 'f:alerts': '9589', 'f:is_sso': '1916'},
                {'f:night': '20261217', 'f:alerts': '62321', 'f:is_sso': '0'},
            ]
        )
        self.assertEqual(night_counts('202612'), {'20261216': (9589, 1916), '20261217': (62321, 0)})
        self.assertEqual(post.call_args.args, (fink_upstream.STATISTICS_URL,))
        self.assertEqual(post.call_args.kwargs['json']['date'], '202612')
        post.return_value.raise_for_status.assert_called_once()

    def test_night_missing_a_count_is_left_out(self):
        """No count is not a count of none, which is what would raise the alarm."""
        self.rows([{'f:night': '20261216', 'f:alerts': '9589'}, {'f:night': '20261217', 'f:is_sso': '0'}])
        self.assertEqual(night_counts('202612'), {})


class NightsWithoutSsoTest(SimpleTestCase):
    def nights(self, counts, today=TODAY):
        with mock.patch.object(fink_upstream, 'night_counts', return_value=counts) as asked:
            found = nights_without_sso(today)
        return found, [call.args[0] for call in asked.call_args_list]

    def test_night_with_alerts_and_none_for_solar_system_objects(self):
        found, months = self.nights({'20261216': (9589, 1916), '20261217': (62321, 0)})
        self.assertEqual(found, [FAILED_NIGHT])
        self.assertEqual(months, ['202612'])

    def test_night_with_nothing_observed_is_not_a_failure(self):
        self.assertEqual(self.nights({'20261217': (0, 0)})[0], [])

    def test_small_night_can_have_none_by_chance(self):
        self.assertEqual(self.nights({'20261217': (fink_upstream.MIN_ALERTS - 1, 0)})[0], [])
        self.assertEqual(len(self.nights({'20261217': (fink_upstream.MIN_ALERTS, 0)})[0]), 1)

    def test_night_too_old_to_still_be_read_is_left_out(self):
        found, _ = self.nights({'20261214': (12456, 0), '20261215': (196522, 0)})
        self.assertEqual(found, [('20261215', 196522)])

    def test_looks_in_last_month_too_at_the_start_of_a_month(self):
        _, months = self.nights({}, today=datetime.date(2027, 1, 2))
        self.assertEqual(months, ['202612', '202701'])


class QuietStreamCheckTest(SimpleTestCase):
    def setUp(self):
        self.clock = mock.patch.object(fink_upstream, 'time').start().monotonic
        self.clock.return_value = 0
        self.nights = mock.patch.object(fink_upstream, 'nights_without_sso', return_value=[FAILED_NIGHT]).start()
        self.logger = mock.patch.object(fink_upstream, 'logger').start()
        self.addCleanup(mock.patch.stopall)
        self.check = QuietStreamCheck('topic')

    def idle_at(self, seconds):
        self.clock.return_value = seconds
        self.check.stream_is_idle()

    def warnings(self):
        return [call.args[0] % call.args[1:] for call in self.logger.warning.call_args_list]

    def test_fink_is_not_asked_during_a_short_gap(self):
        self.idle_at(fink_upstream.QUIET_SECONDS - 1)
        self.nights.assert_not_called()

    def test_failed_night_is_reported_once_the_stream_is_quiet(self):
        self.idle_at(fink_upstream.QUIET_SECONDS)
        (warning,) = self.warnings()
        self.assertIn(
            'topic: Fink received 62321 alerts on its night 20261217 (Rubin dayObs 2026-12-16) and none', warning
        )

    def test_an_alert_ends_the_quiet(self):
        self.clock.return_value = fink_upstream.QUIET_SECONDS - 1
        self.check.alert_read()
        self.idle_at(fink_upstream.QUIET_SECONDS + 1)
        self.nights.assert_not_called()

    def test_fink_is_asked_at_most_once_in_each_interval(self):
        self.idle_at(fink_upstream.QUIET_SECONDS)
        self.idle_at(fink_upstream.QUIET_SECONDS + fink_upstream.CHECK_SECONDS - 1)
        self.assertEqual(self.nights.call_count, 1)
        self.idle_at(fink_upstream.QUIET_SECONDS + fink_upstream.CHECK_SECONDS)
        self.assertEqual(self.nights.call_count, 2)

    def test_each_night_is_reported_once(self):
        self.idle_at(fink_upstream.QUIET_SECONDS)
        self.nights.return_value = [FAILED_NIGHT, ('20261218', 5000)]
        self.idle_at(fink_upstream.QUIET_SECONDS + fink_upstream.CHECK_SECONDS)
        self.assertEqual(len(self.warnings()), 2)
        self.assertIn('night 20261218 (Rubin dayObs 2026-12-17)', self.warnings()[1])

    def test_nothing_is_said_when_nothing_is_wrong(self):
        self.nights.return_value = []
        self.idle_at(fink_upstream.QUIET_SECONDS)
        self.logger.warning.assert_not_called()

    def test_failing_to_reach_fink_does_not_stop_the_stream(self):
        """It is noted, and Fink is not asked again until the next interval."""
        for error in (requests.ConnectionError('no route'), ValueError('not JSON'), KeyError('f:night')):
            with self.subTest(error=error):
                self.nights.reset_mock()
                self.nights.side_effect = error
                check = QuietStreamCheck('topic')
                self.clock.return_value += fink_upstream.QUIET_SECONDS
                check.stream_is_idle()
                check.stream_is_idle()
                self.assertEqual(self.nights.call_count, 1)
                self.logger.warning.assert_not_called()
        self.assertEqual(self.logger.info.call_count, 3)
