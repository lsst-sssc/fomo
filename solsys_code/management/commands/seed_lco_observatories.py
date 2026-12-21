from typing import Any

import requests
from django.core.management.base import BaseCommand, CommandError
from django.db import IntegrityError, transaction
from tom_dataservices.dataservices import MissingDataException

from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.solsys_code_observatory.utils import MPCObscodeFetcher
from solsys_code.visibility import LCO_SITES


class Command(BaseCommand):
    """
    Create or update the Observatory entries of the LCO sites from the MPC Observatory Codes API
    """

    help = (
        'Create the Observatory entries of the LCO sites that the non-sidereal Plan panel samples from, by '
        'querying the MPC Observatory Codes API. Entries that already exist are updated from the MPC, so it is '
        'safe to run again.'
    )

    def handle(self, *args: Any, **options: Any) -> str | None:
        """Make task run when doing `python manage.py seed_lco_observatories`"""
        failed = []
        for sitecode, (_, obscode) in LCO_SITES.items():
            site = f'{sitecode.upper()} ({obscode})'
            existing = Observatory.objects.filter(obscode=obscode).first()
            fetcher = MPCObscodeFetcher()
            try:
                errors = fetcher.query(obscode)
                # A failed save must not take the rows of the other sites with it
                with transaction.atomic():
                    observatory = fetcher.to_observatory(existing)
            except MissingDataException:
                failed.append(site)
                self.stderr.write(f'{site}: no data from the MPC: {(errors or {}).get("message", "unknown error")}')
            except (requests.RequestException, IntegrityError) as error:
                failed.append(site)
                self.stderr.write(f'{site}: {error}')
            else:
                self.stdout.write(f'{site}: {"updated" if existing else "created"} {observatory.name}')
        if failed:
            raise CommandError(f'No Observatory entry was made for {", ".join(failed)}')
