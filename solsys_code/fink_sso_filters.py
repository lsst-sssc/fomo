"""Filters over Rubin solar system alerts relayed by the Fink broker.

Fink has no user-defined filters, so the selection is made here, on alerts from its
``fink_is_solar_system_lsst`` topic (see ``docs/design/fink_sso_support.rst``). The filters themselves are
:class:`solsys_code.models.AlertFilter` rows that staff edit in the admin; this module holds what a row may say
and how it is evaluated against one decoded alert, a ``dict``. An alert can match several filters or none.

A filter has three kinds of condition, and an alert matches when it meets all of those the filter sets: the
object type, whether FOMO already holds the object as a target, and constraints on the object's orbit. Every
alert in the topic carries the MPC orbit in its ``mpc_orbits`` block, so the constraints need nothing beyond the
alert. An alert Rubin did not associate with a known object has no ``ssSource`` or ``mpc_orbits`` block and
matches no filter.

Note on comets: Rubin associates a detection with a known object only within 1 arcsec of its predicted
position, which most comet detections miss. A comet filter therefore sees few comets, by design of the upstream
association and not through any fault in the filter.
"""

import functools
import json
import logging
import operator
import re

import requests
from django.core.cache import cache

from solsys_code.constraints import translate_constraints

logger = logging.getLogger(__name__)

JPL_SBDB_URL = 'https://ssd-api.jpl.nasa.gov/sbdb.api'
# A week: long enough to spare JPL repeat questions, short enough to pick up a newly found object's MOID as its
# orbit is refined
MOID_CACHE_SECONDS = 7 * 24 * 3600
_NOT_CACHED = object()

ANY_OBJECT = 'any'
ASTEROID = 'asteroid'
COMET = 'comet'

# The fields a constraint may name, and the ``mpc_orbits`` field holding the same quantity in the same unit.
# The names are the JPL Small-Body Database's, so a constraint reads the same here as in fetch_jplsbdb_objects.
CONSTRAINT_FIELDS = {
    'a': 'a',  # au
    'q': 'q',  # au
    'e': 'e',
    'i': 'i',  # degrees
    'per': 'period',  # days
    'H': 'h',
    'moid': 'earth_moid',  # Earth MOID, au
    'data_arc': 'arc_length_total',  # days
}

_COMPARISONS = {
    'LT': operator.lt,
    'LE': operator.le,
    'GT': operator.gt,
    'GE': operator.ge,
    'EQ': operator.eq,
    'NE': operator.ne,
}
# How many values follow the operator; one for those not listed
_VALUE_COUNTS = {'DF': 0, 'ND': 0, 'RG': 2, 'RE': 2}

# Unpacked comet designations: provisional ("C/2025 M2", "P/2026 N2") and numbered periodic ("70P",
# "70P/Kojima", "73P-B"). "A/" objects are asteroids on comet-like orbits and are deliberately left out.
_COMET_DESIGNATION = re.compile(r'^(?:[CPDX]/|\d+[PD](?:-[A-Z]+)?(?:/|$))')


def normalise_designation(name):
    """Return ``name`` with outer whitespace removed and inner runs of whitespace collapsed.

    Case is kept: the designations compared here are in the MPC's own case.
    """
    return ' '.join(name.split())


def _orbit(alert):
    return alert.get('mpc_orbits') or {}


def _mpc_orb(alert):
    """The full MPC orbit record, which the alert carries as a JSON string."""
    try:
        return json.loads(_orbit(alert).get('mpc_orb_jsonb') or '{}')
    except (TypeError, ValueError):
        return {}


def alert_designations(alert):
    """Return the set of names the alert gives its object: permanent number, IAU name and provisional designations.

    A numbered object's ``ssSource.designation`` is still its provisional designation, so the permanent number
    has to come from the MPC orbit record.
    """
    designation_data = _mpc_orb(alert).get('designation_data') or {}
    names = [
        (alert.get('ssSource') or {}).get('designation'),
        _orbit(alert).get('designation'),
        _orbit(alert).get('unpacked_primary_provisional_designation'),
        designation_data.get('permid'),
        designation_data.get('iau_name'),
        *(designation_data.get('unpacked_secondary_provisional_designations') or []),
    ]
    return {normalise_designation(name) for name in names if name}


def primary_designation(alert):
    """Return the one name to know the alert's object by: its permanent number, or failing that its designation.

    This is how ``fetch_jplsbdb_objects`` names targets, so an object reaches FOMO under the same name by either
    route. None if the alert names no object.
    """
    return (
        (_mpc_orb(alert).get('designation_data') or {}).get('permid')
        or _orbit(alert).get('designation')
        or (alert.get('ssSource') or {}).get('designation')
    )


def is_comet(alert):
    """Whether the alert's object is a comet, by its designation or by the MPC orbit record's object type."""
    # No comet alert has been seen yet, so the object type string a comet carries is an assumption; the
    # designation pattern is the dependable test.
    object_type = (_mpc_orb(alert).get('categorization') or {}).get('object_type_str') or ''
    return 'comet' in object_type.lower() or any(_COMET_DESIGNATION.match(name) for name in alert_designations(alert))


def _jpl_earth_moid(designation):
    key = 'jpl_earth_moid:' + designation.replace(' ', '_')  # cache keys may not hold spaces
    moid = cache.get(key, _NOT_CACHED)
    if moid is _NOT_CACHED:
        response = requests.get(JPL_SBDB_URL, params={'des': designation}, timeout=30)
        if response.status_code in (400, 404):  # JPL does not know the designation
            moid = None
        else:
            response.raise_for_status()
            moid = (response.json().get('orbit') or {}).get('moid')
            moid = None if moid is None else float(moid)
        cache.set(key, moid, MOID_CACHE_SECONDS)
    return moid


def lookup_earth_moid(alert):
    """Return the Earth MOID in au of the alert's object from JPL's Small-Body Database, or None.

    None means JPL has no MOID for the object or could not be reached. An answer from JPL, including that it has
    none, is kept in Django's cache for `MOID_CACHE_SECONDS`: one object raises many alerts, and most of the
    objects asked about never become targets, so there is nowhere else to keep it. A failure to reach JPL is not
    kept, so the next alert tries again.
    """
    designation = primary_designation(alert)
    if not designation:
        return None
    try:
        return _jpl_earth_moid(designation)
    except (requests.RequestException, ValueError):
        logger.warning('Could not get the Earth MOID of %s from JPL', designation, exc_info=True)
        return None


@functools.cache
def parse_constraints(text):
    """Return the comma-separated constraints in ``text`` as a tuple of ``(mpc_orbits field, operator, values)``.

    The syntax is that of ``fetch_jplsbdb_objects``, e.g. ``'q<1.3, 21.25<=H<=24.26, moid<0.005'``; see
    `solsys_code.constraints.translate_constraints` for the operators. Blank text gives no constraints.

    Raises
    ------
    ValueError
        If a constraint cannot be read, names a field outside `CONSTRAINT_FIELDS`, compares against something
        that is not a number, or gives a range whose minimum is above its maximum.
    """
    parsed = []
    for constraint in translate_constraints([c for c in text.split(',') if c.strip()]):
        field, op, *values = constraint.split('|')
        if field not in CONSTRAINT_FIELDS:
            raise ValueError(f'Unknown field "{field}". The fields are: {", ".join(CONSTRAINT_FIELDS)}')
        if len(values) != _VALUE_COUNTS.get(op, 1):
            raise ValueError(f'Wrong number of values in the constraint on {field}')
        try:
            numbers = tuple(float(value) for value in values)
        except ValueError:
            raise ValueError(f'The constraint on {field} compares against something that is not a number') from None
        if len(numbers) == 2 and numbers[0] > numbers[1]:
            raise ValueError(f'The range for {field} has its minimum above its maximum')
        parsed.append((CONSTRAINT_FIELDS[field], op, numbers))
    return tuple(parsed)


def _constraint_holds(value, op, numbers):
    if op == 'DF':
        return value is not None
    if op == 'ND':
        return value is None
    if value is None:
        return False
    if op == 'RG':
        return numbers[0] <= value <= numbers[1]
    if op == 'RE':
        return numbers[0] < value < numbers[1]
    return _COMPARISONS[op](value, numbers[0])


def filter_matches(alert_filter, alert, known_names=frozenset(), moid_lookup=None):
    """Return whether ``alert`` meets every condition ``alert_filter`` sets.

    About a third of alerts carry no Earth MOID. Without ``moid_lookup`` a constraint on a missing MOID fails,
    like one on any other missing value. With it, the MOID is looked up, but only once every other condition
    has passed, so that the lookup is made for the few objects it decides and not for every alert.

    Parameters
    ----------
    alert_filter : solsys_code.models.AlertFilter
        Or any object with its ``object_type``, ``known_targets_only`` and ``constraints`` attributes.
    alert : dict
        A decoded alert from Fink's ``fink_is_solar_system_lsst`` topic.
    known_names : set of str
        Names and aliases of the targets FOMO already holds, each passed through `normalise_designation`.
    moid_lookup : callable, optional
        Takes the alert and returns the object's Earth MOID in au, or None if it cannot be had; see
        `lookup_earth_moid`.

    Raises
    ------
    ValueError
        If the filter's constraints cannot be read; see `parse_constraints`.
    """
    if not (alert.get('ssSource') or alert.get('mpc_orbits')):
        return False
    if alert_filter.known_targets_only and alert_designations(alert).isdisjoint(known_names):
        return False
    if alert_filter.object_type != ANY_OBJECT and (alert_filter.object_type == COMET) != is_comet(alert):
        return False
    orbit = _orbit(alert)
    awaiting_moid = []
    for field, op, numbers in parse_constraints(alert_filter.constraints):
        value = orbit.get(field)
        if field == 'earth_moid' and value is None and moid_lookup is not None and op not in ('DF', 'ND'):
            awaiting_moid.append((op, numbers))
        elif not _constraint_holds(value, op, numbers):
            return False
    if not awaiting_moid:
        return True
    earth_moid = moid_lookup(alert)
    return all(_constraint_holds(earth_moid, op, numbers) for op, numbers in awaiting_moid)


def evaluate_filters(alert, alert_filters, known_names=frozenset(), moid_lookup=None):
    """Return a ``dict`` of ``{filter name: bool}`` for each of ``alert_filters``; see `filter_matches`."""
    return {
        alert_filter.name: filter_matches(alert_filter, alert, known_names, moid_lookup)
        for alert_filter in alert_filters
    }
