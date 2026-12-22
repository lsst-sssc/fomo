from django.db import models
from django.utils import timezone

from tom_census.config import MAX_NAME_LENGTH


class CensusCount(models.Model):
    """The number of rows one metric had, for one of its groups, on one day."""

    metric = models.CharField(max_length=MAX_NAME_LENGTH)
    group = models.CharField(
        max_length=200, blank=True, default='', help_text='Empty if the metric is not grouped, or the value is blank.'
    )
    date = models.DateField()
    count = models.PositiveBigIntegerField()
    backfilled = models.BooleanField(
        default=False, help_text='Worked out later from creation dates, so rows deleted since are missing.'
    )
    counted_at = models.DateTimeField(default=timezone.now)

    class Meta:
        """One count per metric, group and day."""

        ordering = ['metric', 'date', 'group']
        constraints = [
            models.UniqueConstraint(fields=['metric', 'group', 'date'], name='unique_census_count'),
        ]

    def __str__(self):
        group = f' [{self.group}]' if self.group else ''
        return f'{self.metric}{group} on {self.date}: {self.count}'
