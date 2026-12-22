"""Takes the census: counts rows today, and works out earlier counts from creation dates."""

from collections import Counter
from itertools import groupby

from django.db.models import Count, DateTimeField, F
from django.db.models.functions import TruncDate
from django.utils import timezone

from tom_census.models import CensusCount

GROUP_LENGTH = CensusCount._meta.get_field('group').max_length


def _group_name(value):
    return '' if value is None else str(value)[:GROUP_LENGTH]


def _latest_counts(metric, date):
    """Return the most recent count of each group on or before a date."""
    rows = CensusCount.objects.filter(metric=metric.name, date__lte=date).order_by('date')
    return dict(rows.values_list('group', 'count'))


def count_groups(metric):
    """Return the current number of rows in each of a metric's groups."""
    if not metric.group_by:
        return Counter({'': metric.queryset().count()})
    counts = Counter()
    for value, number in metric.queryset().values_list(metric.group_by).annotate(number=Count('pk')):
        counts[_group_name(value)] += number
    return counts


def take_census(metrics, date=None):
    """Count every metric and store the results for a day, replacing any already stored for it.

    Returns the total for each metric name.
    """
    date = date or timezone.localdate()
    now = timezone.now()
    rows = []
    totals = {}
    for metric in metrics:
        counts = count_groups(metric)
        # A group whose rows have all gone needs an explicit zero, or its last count would stand forever.
        for group, previous in _latest_counts(metric, date).items():
            if previous and group not in counts:
                counts[group] = 0
        if not counts:
            counts[''] = 0  # Records that an empty table was counted, so its later growth has a start.
        totals[metric.name] = sum(counts.values())
        rows += [
            CensusCount(metric=metric.name, group=group, date=date, count=number, counted_at=now)
            for group, number in counts.items()
        ]
    # All counting is done before this, the only write: on SQLite a transaction that reads first and
    # writes later fails at once, without waiting, if another process has written in between.
    CensusCount.objects.bulk_create(
        rows,
        update_conflicts=True,
        unique_fields=['metric', 'group', 'date'],
        update_fields=['count', 'backfilled', 'counted_at'],
    )
    return totals


def backfill(metric, before=None):
    """Store a metric's earlier counts, worked out from its creation dates.

    Only days before the metric's first stored count are filled, and only those on which rows were
    created. Returns the number of counts stored.
    """
    first = CensusCount.objects.filter(metric=metric.name).order_by('date').values_list('date', flat=True).first()
    before = first or before or timezone.localdate()
    is_datetime = isinstance(metric.model._meta.get_field(metric.date_field), DateTimeField)
    day = TruncDate(metric.date_field) if is_datetime else F(metric.date_field)

    created = (
        metric.queryset()
        .filter(**{f'{metric.date_field}__isnull': False})
        .annotate(census_day=day)
        .filter(census_day__lt=before)
        .values_list('census_day', *([metric.group_by] if metric.group_by else []))
        .annotate(census_number=Count('pk'))
        .order_by('census_day')
    )
    running = Counter()
    rows = []
    for date, day_rows in groupby(created, key=lambda row: row[0]):
        changed = set()
        for row in day_rows:
            group = _group_name(row[1]) if metric.group_by else ''
            running[group] += row[-1]
            changed.add(group)
        rows += [
            CensusCount(metric=metric.name, group=group, date=date, count=running[group], backfilled=True)
            for group in sorted(changed)
        ]
    CensusCount.objects.bulk_create(rows, batch_size=500)
    return len(rows)
