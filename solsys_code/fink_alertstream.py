"""Read Rubin solar system alerts from the Fink broker and store those an alert filter matches.

Run by ``python manage.py readstreams`` through the ``ALERT_STREAMS`` setting. This talks to Kafka directly
instead of through ``tom_fink.alertstream.FinkAlertStream``, which is written for ZTF alerts and for a
``fink-client`` older than the one ``tom_fink`` now requires.
"""

import functools
import io
import json
import logging
import time

import confluent_kafka
import fastavro
from django.core.exceptions import ImproperlyConfigured
from django.db import InterfaceError, OperationalError, close_old_connections
from tom_alertstreams.alertstreams.alertstream import AlertStream

from solsys_code.fink_ingest import ingest_alert, load_filters
from solsys_code.fink_upstream import QuietStreamCheck

logger = logging.getLogger(__name__)

POLL_SECONDS = 10
# How often to reload the filters and their watch lists, so that a change to either takes effect without a restart
REFRESH_SECONDS = 60
# A locked SQLite database clears within seconds and a dropped connection can be reopened, so an alert the
# database refuses is tried again, this many times in all and this far apart, before the stream gives up
DATABASE_ATTEMPTS = 5
DATABASE_RETRY_SECONDS = 10


@functools.lru_cache(maxsize=8)
def _schema(key):
    return fastavro.schema.parse_schema(json.loads(key))


def decode_alert(key, value):
    """Decode one Kafka message from Fink into an alert ``dict``, without its image cutouts.

    Fink sends each alert's Avro schema as the message key. The cutouts are most of the message and nothing here
    uses them.
    """
    alert = fastavro.schemaless_reader(io.BytesIO(value), _schema(key))
    return {field: content for field, content in alert.items() if not field.startswith('cutout')}


class Tally:
    """Running counts of what the stream has read and stored since it started, in total and for each filter.

    An alert that matches two filters counts once in the total and once for each of them, and likewise its
    target, so the filters' counts can add up to more than the total.
    """

    def __init__(self):
        self.read = 0
        self.stored = 0
        self.targets = set()
        self.new_targets = set()
        self.by_filter = {}

    def add(self, ingested):
        """Count one stored alert; ``ingested`` is what `ingest_alert` returned for it."""
        self.stored += 1
        counts = [self, *(self.by_filter.setdefault(name, Tally()) for name in ingested.filter_names)]
        for count in counts[1:]:
            count.stored += 1
        for count in counts:
            count.targets.add(ingested.target.pk)
            if ingested.created:
                count.new_targets.add(ingested.target.pk)

    def _stored(self):
        return f'{self.stored} alerts stored, {len(self.targets)} targets ({len(self.new_targets)} new)'

    def _names(self, alert_filters):
        """The filters in use, then any no longer in use that matched something earlier in the run."""
        return list(dict.fromkeys([*(alert_filter.name for alert_filter in alert_filters), *self.by_filter]))

    def one_line(self, alert_filters):
        """Return the counts so far on one line, for the periodic log."""
        by_filter = ', '.join(
            f'{name} {self.by_filter[name].stored if name in self.by_filter else 0}'
            for name in self._names(alert_filters)
        )
        return f'{self.read} alerts read, {self._stored()}; alerts by filter: {by_filter or "no filters in use"}'

    def summary(self, alert_filters):
        """Return the counts as lines, the total first and then one for each filter."""
        lines = [f'{self.read} alerts read, {self._stored()}']
        for name in self._names(alert_filters):
            lines.append(f'  {name}: {self.by_filter.get(name, Tally())._stored()}')
        return lines


class FinkRubinSSOAlertStream(AlertStream):
    """The ``fink_is_solar_system_lsst`` topic: every alert Rubin associated with a known solar system object.

    ``OPTIONS`` in ``ALERT_STREAMS`` takes URL (the Kafka bootstrap server), GROUP_ID and TOPIC, and optionally
    USERNAME and PASSWORD, which turn on authentication when both are given, and MAX_ALERTS, to stop after that
    many alerts.
    """

    required_keys = ['URL', 'GROUP_ID', 'TOPIC']
    allowed_keys = ['URL', 'GROUP_ID', 'TOPIC', 'USERNAME', 'PASSWORD', 'MAX_ALERTS']
    # The base class reads TOPIC_HANDLERS from OPTIONS; this stream has the one handler, so takes none
    topic_handlers = {}
    username = None
    password = None
    max_alerts = None

    def _kafka_config(self):
        config = {
            'bootstrap.servers': self.url,
            'group.id': self.group_id,
            'auto.offset.reset': 'earliest',
            # An alert's offset is stored only once the alert has been handled, so a restart repeats the alerts
            # in hand when the stream stopped instead of losing them
            'enable.auto.offset.store': False,
        }
        if self.username and self.password:
            config.update(
                {
                    'security.protocol': 'sasl_plaintext',
                    'sasl.mechanism': 'SCRAM-SHA-512',
                    'sasl.username': self.username,
                    'sasl.password': self.password,
                }
            )
        return config

    def _ingest(self, alert, alert_filters):
        """Ingest one alert, trying again while the database is locked or its connection has dropped.

        Raises
        ------
        django.db.OperationalError or django.db.InterfaceError
            Once `DATABASE_ATTEMPTS` have failed.
        """
        for attempt in range(1, DATABASE_ATTEMPTS + 1):
            try:
                return ingest_alert(alert, alert_filters)
            except (InterfaceError, OperationalError) as error:
                if attempt == DATABASE_ATTEMPTS:
                    raise
                logger.warning(
                    '%s: the database refused an alert (%s); trying again in %s s, attempt %s of %s',
                    self.topic,
                    error,
                    DATABASE_RETRY_SECONDS,
                    attempt + 1,
                    DATABASE_ATTEMPTS,
                )
                close_old_connections()
                time.sleep(DATABASE_RETRY_SECONDS)

    def listen(self):
        """Read alerts until MAX_ALERTS have been handled, or for ever if it is not set.

        What has been read and stored, in total and for each filter, is logged every `REFRESH_SECONDS` and
        again in full when the stream stops, however it stops. An alert the database refuses is tried again
        before the stream gives up; see `_ingest`. While nothing is arriving, Fink's nightly
        statistics are checked for a night when Rubin's association with known objects failed.
        """
        if not self.group_id:
            raise ImproperlyConfigured(
                f'{self._get_stream_classname()} needs a GROUP_ID of its own; set FINK_CREDENTIAL_GROUP_ID.'
            )
        consumer = confluent_kafka.Consumer(self._kafka_config())
        consumer.subscribe([self.topic])
        limit = None if self.max_alerts is None else int(self.max_alerts)
        tally = Tally()
        alert_filters = []
        refreshed = None
        upstream = QuietStreamCheck(self.topic)
        try:
            while limit is None or tally.read < limit:
                if refreshed is None or time.monotonic() - refreshed > REFRESH_SECONDS:
                    alert_filters = load_filters()
                    refreshed = time.monotonic()
                    logger.info('%s: %s', self.topic, tally.one_line(alert_filters))
                message = consumer.poll(POLL_SECONDS)
                if message is None:
                    upstream.stream_is_idle()
                    continue
                if message.error():
                    logger.error('%s: %s', self.topic, message.error())
                    continue
                upstream.alert_read()
                try:
                    alert = decode_alert(message.key(), message.value())
                    ingested = self._ingest(alert, alert_filters)
                except (InterfaceError, OperationalError):
                    # The database has stayed unavailable through every attempt, and no later alert will fare
                    # better against it. Stop without storing the offset, so that this alert is read again on
                    # the next run.
                    raise
                except Exception:
                    # Anything else is taken to be this one alert's fault, and must not hold up the rest
                    logger.exception(
                        '%s: could not handle the alert at partition %s offset %s',
                        self.topic,
                        message.partition(),
                        message.offset(),
                    )
                else:
                    if ingested is not None:
                        tally.add(ingested)
                consumer.store_offsets(message=message)
                tally.read += 1
        finally:
            consumer.close()
            logger.info('%s: stopped. %s', self.topic, '\n'.join(tally.summary(alert_filters)))
