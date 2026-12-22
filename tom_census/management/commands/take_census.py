from django.core.exceptions import ImproperlyConfigured
from django.core.management.base import BaseCommand, CommandError

from tom_census.config import get_metrics
from tom_census.counting import backfill, take_census


class Command(BaseCommand):
    """Count the rows of the tables listed in the TOM_CENSUS setting."""

    help = (
        'Count the rows of the tables listed in the TOM_CENSUS setting and store the counts for today. '
        "Run it daily, e.g. from cron. Running it again on the same day updates that day's counts."
    )

    def add_arguments(self, parser):
        """Add the command's options."""
        parser.add_argument(
            '--backfill',
            action='store_true',
            help='Also work out counts for days before the first stored one, for metrics with a date_field. '
            'Rows that have since been deleted cannot be included.',
        )

    def handle(self, *args, **options):
        """Take the census and print each metric's total."""
        try:
            metrics = get_metrics()
        except ImproperlyConfigured as error:
            raise CommandError(str(error)) from error

        for name, total in take_census(metrics).items():
            self.stdout.write(f'{name}: {total:,}')
        if options['backfill']:
            for metric in metrics:
                if metric.date_field:
                    self.stdout.write(f'{metric.name}: {backfill(metric):,} earlier counts stored')
                else:
                    self.stdout.write(f'{metric.name}: no date_field, so no earlier counts')
