"""Static guard: every ``make_request`` call in ``solsys_code`` passes a finite timeout (FIX-16, Phase 42.1).

Three times in live use (2026-10-10, 2026-10-16 and 2026-12-16) one stalled portal read held the unattended
runner's cron lock for days, because ``make_request`` was called with no timeout and ``requests`` then waits
forever. Each call now names a timeout constant. This module reads the source of every non-test, non-migration
``solsys_code`` file with ``ast`` and fails for any ``make_request`` call with no ``timeout`` keyword, so a future
call cannot reintroduce the stall. There is no exemption list (42.1 D-20).

``solsys_code/views.py``'s JPL Small-Body Database request is out of scope: it is a ``requests.get`` call to JPL,
not a ``make_request`` portal call, and D-20 leaves it alone.
"""

import ast
from pathlib import Path

from django.test import SimpleTestCase

from solsys_code import calendar_utils, observation_blocks, proposal_allocation
from solsys_code.management.commands import backfill_lco_observation_records, backfill_lco_observations

# The module-relative path of each file with ``make_request`` calls, the number of calls in it and the name of the
# timeout constant every one of them passes.
EXPECTED_CALLS = {
    'calendar_utils.py': (1, '_API_TIMEOUT_SECONDS'),
    'proposal_allocation.py': (1, '_API_TIMEOUT_SECONDS'),
    'observation_blocks.py': (2, '_API_TIMEOUT_SECONDS'),
    'management/commands/backfill_lco_observations.py': (1, '_LISTING_TIMEOUT_SECONDS'),
    'management/commands/backfill_lco_observation_records.py': (1, '_API_TIMEOUT_SECONDS'),
}


def _make_request_calls():
    """Return ``{relative path: [ast.Call, ...]}`` for every ``make_request`` call outside tests and migrations."""
    package_root = Path(__file__).resolve().parents[1]
    found = {}
    for path in sorted(package_root.rglob('*.py')):
        relative = path.relative_to(package_root)
        if 'tests' in relative.parts or 'migrations' in relative.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            name = function.id if isinstance(function, ast.Name) else getattr(function, 'attr', None)
            if name == 'make_request':
                found.setdefault(relative.as_posix(), []).append(node)
    return found


class PortalTimeoutGuardTest(SimpleTestCase):
    def test_every_make_request_call_in_solsys_code_passes_a_timeout(self):
        found = _make_request_calls()
        total = sum(len(calls) for calls in found.values())
        # A scan that finds nothing must fail, not pass (a moved directory would otherwise hide every call).
        self.assertGreaterEqual(total, 6, f'only {total} make_request calls found: {sorted(found)}')
        for relative, calls in found.items():
            for call in calls:
                keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                self.assertIn('timeout', keywords, f'{relative}:{call.lineno} calls make_request with no timeout')
                value = keywords['timeout']
                self.assertIsInstance(
                    value, ast.Name, f'{relative}:{call.lineno} must pass a named timeout constant, not a literal'
                )

    def test_each_call_uses_its_named_timeout_constant(self):
        found = _make_request_calls()
        self.assertEqual(sorted(found), sorted(EXPECTED_CALLS))
        for relative, (count, constant) in EXPECTED_CALLS.items():
            calls = found[relative]
            self.assertEqual(len(calls), count, f'{relative} has {len(calls)} make_request calls, expected {count}')
            for call in calls:
                keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                self.assertEqual(getattr(keywords['timeout'], 'id', None), constant, f'{relative}:{call.lineno}')

    def test_the_timeout_constants_hold_the_decided_values(self):
        self.assertEqual(observation_blocks._API_TIMEOUT_SECONDS, 10)
        self.assertEqual(backfill_lco_observations._LISTING_TIMEOUT_SECONDS, 30)
        # D-20: the manual command shares the per-request constant, it does not hold a copy.
        self.assertIs(backfill_lco_observation_records._API_TIMEOUT_SECONDS, observation_blocks._API_TIMEOUT_SECONDS)
        self.assertEqual(calendar_utils._API_TIMEOUT_SECONDS, 10)
        self.assertEqual(proposal_allocation._API_TIMEOUT_SECONDS, 10)
