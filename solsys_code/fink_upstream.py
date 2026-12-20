"""Tell a night when few of Rubin's alerts were for known solar system objects from one when little was observed.

The alert stream reads only the alerts that Rubin associated with a known object. When that association fails
upstream, Rubin still issues alerts but few or none are associated, and the stream falls silent just as it does
when nothing was observed. Fink's nightly statistics tell the two apart: a night with many alerts of which only a
tiny share are for solar system objects. Poor data, such as visits through cloud, can also give such a night, so
the warning names both causes.
"""

import datetime
import logging
import time

import requests

logger = logging.getLogger(__name__)

STATISTICS_URL = 'https://api.lsst.fink-portal.org/api/v1/statistics'
TIMEOUT_SECONDS = 20
# A night with fewer alerts than this could have few for solar system objects by chance
MIN_ALERTS = 1000
# On a normal night 10 to 30 per cent of the alerts are for solar system objects (December 2026)
MIN_SSO_SHARE = 0.01
# The current Fink night and the one before: an older night is no longer news, and repeating it on every restart
# would hide a new one
LOOKBACK_DAYS = 1
# Alerts arrive continuously while Rubin observes, so a gap this long is the end of a night, cloud, or a failure
QUIET_SECONDS = 600
# Fink asks that its REST API is not abused; the statistics change at most nightly
CHECK_SECONDS = 3600


def day_obs(night):
    """Return Rubin's ``dayObs`` for a Fink night, as ``YYYY-MM-DD``, the form the Rubin scheduler reports use.

    Fink labels a night with the UTC date on which its processing run starts, at 00:01 UTC, which in Chile is the
    morning the night ends. Rubin's ``dayObs`` is the date in UTC-12, which is the evening the night starts: one
    day earlier.

    Parameters
    ----------
    night : str
        Fink's night, as ``YYYYMMDD``.
    """
    return (datetime.datetime.strptime(night, '%Y%m%d').date() - datetime.timedelta(days=1)).isoformat()


def night_counts(month):
    """Return Fink's alert counts for each night it has statistics for in a month.

    Parameters
    ----------
    month : str
        The month as ``YYYYMM``.

    Returns
    -------
    dict
        ``{night: (alerts, alerts for solar system objects)}``, with each night as ``YYYYMMDD``. A night whose
        statistics lack either count is left out.
    """
    response = requests.post(
        STATISTICS_URL,
        json={'date': month, 'columns': 'f:night,f:alerts,f:is_sso', 'output-format': 'json'},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    counts = {}
    for row in response.json():
        if row.get('f:alerts') is not None and row.get('f:is_sso') is not None:
            counts[row['f:night']] = (int(row['f:alerts']), int(row['f:is_sso']))
    return counts


def nights_short_of_sso(today=None):
    """Return the recent nights when Fink received many alerts but few for solar system objects.

    A night counts if it had at least `MIN_ALERTS` alerts and less than `MIN_SSO_SHARE` of them were for solar
    system objects.

    Parameters
    ----------
    today : datetime.date, optional
        The date to look back from; the current UTC date if not given.

    Returns
    -------
    list of tuple
        ``(night, alerts, alerts for solar system objects)`` for each such night from `LOOKBACK_DAYS` days ago to
        today, oldest first, with the night as ``YYYYMMDD``.
    """
    today = today or datetime.datetime.now(datetime.UTC).date()
    earliest = today - datetime.timedelta(days=LOOKBACK_DAYS)
    counts = {}
    for month in sorted({earliest.strftime('%Y%m'), today.strftime('%Y%m')}):
        counts.update(night_counts(month))
    return [
        (night, alerts, sso_alerts)
        for night, (alerts, sso_alerts) in sorted(counts.items())
        if night >= earliest.strftime('%Y%m%d') and alerts >= MIN_ALERTS and sso_alerts < MIN_SSO_SHARE * alerts
    ]


class QuietStreamCheck:
    """Asks Fink, while the stream is quiet, whether the quiet is an upstream failure, and warns once for each night.

    The stream calls `alert_read` for each alert and `stream_is_idle` whenever it finds nothing to read. Fink is
    asked only once nothing has been read for `QUIET_SECONDS`, and then at most every `CHECK_SECONDS`. ``topic``
    labels what is logged.
    """

    def __init__(self, topic):
        self._topic = topic
        self._last_alert = time.monotonic()
        self._last_check = None
        self._reported = set()

    def alert_read(self):
        """Note that an alert has just arrived, which ends any quiet."""
        self._last_alert = time.monotonic()

    def stream_is_idle(self):
        """Check with Fink if the stream has been quiet for long enough and it is time to."""
        now = time.monotonic()
        if now - self._last_alert < QUIET_SECONDS:
            return
        if self._last_check is not None and now - self._last_check < CHECK_SECONDS:
            return
        self._last_check = now
        try:
            nights = nights_short_of_sso()
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            # The check is a convenience, and must never be what stops the stream
            logger.info("%s: could not get Fink's nightly statistics: %s", self._topic, error)
            return
        for night, alerts, sso_alerts in nights:
            if night in self._reported:
                continue
            self._reported.add(night)
            logger.warning(
                '%s: Fink received %s alerts on its night %s (Rubin dayObs %s) and only %s (%.2f%%) were for a known '
                "solar system object, against 10 to 30%% on a normal night. Either Rubin's association with known "
                'objects failed, and its detections of them will not come through this stream, or few of the '
                "night's alerts were real detections, as through cloud.",
                self._topic,
                alerts,
                night,
                day_obs(night),
                sso_alerts,
                100 * sso_alerts / alerts,
            )
