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
from django.db import InterfaceError, OperationalError
from tom_alertstreams.alertstreams.alertstream import AlertStream

from solsys_code.fink_ingest import ingest_alert, known_target_names, load_filters
from solsys_code.fink_sso_filters import alert_designations

logger = logging.getLogger(__name__)

POLL_SECONDS = 10
# How often to reload the filters and target names, so that a change made in the admin takes effect without a restart
REFRESH_SECONDS = 60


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

    def listen(self):
        """Read alerts until MAX_ALERTS have been handled, or for ever if it is not set."""
        if not self.group_id:
            raise ImproperlyConfigured(
                f'{self._get_stream_classname()} needs a GROUP_ID of its own; set FINK_CREDENTIAL_GROUP_ID.'
            )
        consumer = confluent_kafka.Consumer(self._kafka_config())
        consumer.subscribe([self.topic])
        limit = None if self.max_alerts is None else int(self.max_alerts)
        handled = stored = 0
        refreshed = None
        try:
            while limit is None or handled < limit:
                if refreshed is None or time.monotonic() - refreshed > REFRESH_SECONDS:
                    alert_filters, known_names = load_filters(), known_target_names()
                    refreshed = time.monotonic()
                    logger.info(
                        '%s: %d alerts read, %d stored; %d filters in use',
                        self.topic,
                        handled,
                        stored,
                        len(alert_filters),
                    )
                message = consumer.poll(POLL_SECONDS)
                if message is None:
                    continue
                if message.error():
                    logger.error('%s: %s', self.topic, message.error())
                    continue
                try:
                    alert = decode_alert(message.key(), message.value())
                    target = ingest_alert(alert, alert_filters, known_names)
                except (InterfaceError, OperationalError):
                    # The database is unavailable, which no later alert will fare better against. Stop without
                    # storing the offset, so that this alert is read again on the next run.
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
                    if target is not None:
                        stored += 1
                        known_names.update(alert_designations(alert))
                consumer.store_offsets(message=message)
                handled += 1
        finally:
            consumer.close()
        logger.info('%s: stopped after %d alerts, %d stored', self.topic, handled, stored)
