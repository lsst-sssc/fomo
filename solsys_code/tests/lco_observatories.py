"""Observatory rows for the LCO sites, for tests that need them without querying the MPC."""

import gzip
import json
from importlib.resources import files

from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.visibility import LCO_SITES


def mpc_obscodes():
    """The bundled copy of the MPC observatory codes: ``{obscode: {'Longitude', 'cos', 'sin', 'Name'}}``."""
    with gzip.open(files('solsys_code.tests.data').joinpath('ObsCodes.json.gz'), 'rt') as obscodes_file:
        return json.load(obscodes_file)


def create_lco_observatories():
    """Creates the rows that the ``seed_lco_observatories`` command makes, from the bundled MPC codes."""
    obscodes = mpc_obscodes()
    for _, obscode in LCO_SITES.values():
        entry = obscodes[obscode]
        observatory = Observatory(obscode=obscode, name=entry['Name'], short_name=entry['Name'])
        observatory.from_parallax_constants(entry['Longitude'], entry['cos'], entry['sin'])
        observatory.save()
