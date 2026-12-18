"""Static guard: every ``make_request`` call in ``solsys_code`` passes a finite timeout (FIX-16, Phase 42.1).

Three times in live use (2026-10-10, 2026-10-16 and 2026-12-16) one stalled portal read held the unattended
runner's cron lock for days, because ``make_request`` was called with no timeout and ``requests`` then waits
forever. Each call now names a timeout constant. This module reads the source of every non-test, non-migration
``solsys_code`` file with ``ast`` and fails for any ``make_request`` call with no ``timeout`` keyword, so a future
call cannot reintroduce the stall. There is no exemption for a ``make_request`` call, and one file exemption for
``requests`` calls (42.1 D-20): ``solsys_code/views.py``, whose JPL Small-Body Database request is a ``requests.get``
call to JPL, not a ``make_request`` portal call, is left alone (``_REQUESTS_EXEMPT_FILES``). Every other file is held
to the rules below.

The scan also fails on the ways round a plain ``make_request(...)`` call (WR-04 and IN-05, 42.1-REVIEW.md): an import
alias, ``functools.partial(make_request, ...)`` or any other use of the name that is not a call,
``getattr(module, 'make_request')``, a direct ``requests`` call (``requests.get``, ``requests.api.get``, a call on a
``requests.Session`` or on a variable named ``session``) with no ``timeout`` keyword or with ``timeout=None``, which
``requests`` reads as "wait forever", and any import of a ``requests`` submodule or of a ``requests`` verb or
``Session``. One test feeds a snippet holding each form to the same function, so a change that blinds the guard fails
there.
"""

import ast
from pathlib import Path

from django.test import SimpleTestCase

from solsys_code import calendar_utils, constants, observation_blocks, proposal_allocation
from solsys_code.management.commands import backfill_lco_observation_records, backfill_lco_observations

# The module-relative path of each file with ``make_request`` calls, the number of calls in it and the name of the
# timeout constant every one of them passes.
EXPECTED_CALLS = {
    'calendar_utils.py': (1, '_API_TIMEOUT_SECONDS'),
    'proposal_allocation.py': (1, '_API_TIMEOUT_SECONDS'),
    'observation_blocks.py': (2, '_API_TIMEOUT_SECONDS'),
    'management/commands/backfill_lco_observations.py': (1, '_LISTING_TIMEOUT_SECONDS'),
    'management/commands/backfill_lco_observation_records.py': (1, 'PORTAL_REQUEST_TIMEOUT_SECONDS'),
}


# The ``requests`` module functions that send a request. One called with no ``timeout`` keyword waits forever.
_REQUESTS_VERBS = frozenset({'request', 'get', 'post', 'put', 'patch', 'delete', 'head', 'options'})
# D-20: the JPL Small-Body Database request is not a portal request and is left alone.
_REQUESTS_EXEMPT_FILES = frozenset({'views.py'})


def _source_trees():
    """Return ``{relative path: ast.Module}`` for every ``solsys_code`` file outside tests and migrations."""
    package_root = Path(__file__).resolve().parents[1]
    trees = {}
    for path in sorted(package_root.rglob('*.py')):
        relative = path.relative_to(package_root)
        if 'tests' in relative.parts or 'migrations' in relative.parts:
            continue
        trees[relative.as_posix()] = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    return trees


def _make_request_calls():
    """Return ``{relative path: [ast.Call, ...]}`` for every ``make_request`` call outside tests and migrations."""
    found = {}
    for relative, tree in _source_trees().items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            name = function.id if isinstance(function, ast.Name) else getattr(function, 'attr', None)
            if name == 'make_request':
                found.setdefault(relative, []).append(node)
    return found


def _requests_call_name(function):
    """Return ``'requests.get'``-style text if ``function`` is a ``requests`` send call, else ``None``.

    Recognised receivers: the bare name ``requests``, ``requests.api``, a call to ``requests.Session()``, and a
    variable whose name is ``session`` or ends in ``_session`` (a ``requests.Session`` held in a variable; a bare
    ``Session()`` from ``from requests import Session`` is reported by its import).
    """
    if not (isinstance(function, ast.Attribute) and function.attr in _REQUESTS_VERBS):
        return None
    receiver = function.value
    if isinstance(receiver, ast.Name) and receiver.id == 'requests':
        return f'requests.{function.attr}'
    if (
        isinstance(receiver, ast.Attribute)
        and receiver.attr == 'api'
        and isinstance(receiver.value, ast.Name)
        and receiver.value.id == 'requests'
    ):
        return f'requests.api.{function.attr}'
    if isinstance(receiver, ast.Name) and (receiver.id == 'session' or receiver.id.endswith('_session')):
        return f'{receiver.id}.{function.attr}'
    if (
        isinstance(receiver, ast.Call)
        and isinstance(receiver.func, ast.Attribute)
        and receiver.func.attr == 'Session'
        and isinstance(receiver.func.value, ast.Name)
        and receiver.func.value.id == 'requests'
    ):
        return f'requests.Session().{function.attr}'
    return None


def _ways_round_the_call_scan(tree, relative):
    """Return ``['path:line reason', ...]`` for each way ``tree`` could send a portal request unseen by the call scan.

    ``_make_request_calls()`` only sees a call whose function is literally named ``make_request``. These forms
    reach the same function, or the same network, without being one:

    * an import with an ``as`` alias (``from ... import make_request as portal_get``), or ``import requests as rq``
      or ``from requests import get``, so a later call no longer carries the name;
    * ``functools.partial(make_request, ...)``, or any other use of the name that is not the function of a call;
    * ``getattr(module, 'make_request')``, a string holding the name;
    * a ``requests.get(...)``, ``requests.api.get(...)`` or ``session.get(...)`` style call with no ``timeout``
      keyword, or with ``timeout=None`` (``requests``' own "wait forever"), except in the exempt JPL file;
    * ``requests.Session``, ``from requests import Session`` and ``import requests.api`` (any ``requests``
      submodule), which hand out a sender whose calls the checks above cannot always trace.
    """
    reasons = []
    call_functions = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        where = f'{relative}:{getattr(node, "lineno", 0)}'
        if isinstance(node, ast.alias) and node.name == 'make_request' and node.asname:
            reasons.append(f'{where} imports make_request under another name')
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'requests' and alias.asname:
                    reasons.append(f'{where} imports requests under another name')
                elif alias.name.startswith('requests.'):
                    reasons.append(f'{where} imports {alias.name}, a requests submodule')
        if isinstance(node, ast.ImportFrom) and (
            node.module == 'requests' or (node.module or '').startswith('requests.')
        ):
            reasons.extend(
                f'{where} imports {node.module}.{alias.name} directly'
                for alias in node.names
                if alias.name in _REQUESTS_VERBS or alias.name == 'Session'
            )
        if (
            isinstance(node, ast.Attribute)
            and node.attr == 'Session'
            and isinstance(node.value, ast.Name)
            and node.value.id == 'requests'
        ):
            reasons.append(f'{where} uses requests.Session')
        is_name = isinstance(node, ast.Name) and node.id == 'make_request'
        is_attribute = isinstance(node, ast.Attribute) and node.attr == 'make_request'
        if (is_name or is_attribute) and id(node) not in call_functions:
            reasons.append(f'{where} uses make_request without calling it')
        if isinstance(node, ast.Constant) and node.value == 'make_request':
            reasons.append(f'{where} names make_request in a string')
        if isinstance(node, ast.Call) and relative not in _REQUESTS_EXEMPT_FILES:
            sender = _requests_call_name(node.func)
            if sender is not None:
                timeouts = [keyword.value for keyword in node.keywords if keyword.arg == 'timeout']
                if not timeouts:
                    reasons.append(f'{where} calls {sender} with no timeout')
                elif any(isinstance(value, ast.Constant) and value.value is None for value in timeouts):
                    reasons.append(f'{where} calls {sender} with timeout=None')
    return reasons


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

    def test_nothing_gets_round_the_make_request_scan(self):
        trees = _source_trees()
        # A scan that reads no files must fail, not pass (a moved directory would otherwise hide everything).
        self.assertGreaterEqual(len(trees), 20, f'only {len(trees)} source files scanned')
        reasons = [reason for relative, tree in trees.items() for reason in _ways_round_the_call_scan(tree, relative)]
        self.assertEqual(reasons, [])

    def test_the_guard_sees_each_known_way_round_it(self):
        """WR-04 and IN-05: the same function, run over a snippet holding every form, reports each of them."""
        snippet = ast.parse(
            'import functools\n'
            'import requests\n'
            'import requests as rq\n'
            'from requests import get\n'
            'from requests import Session\n'
            'import requests.api as ra\n'
            'from tom_observations.facilities.ocs import make_request as portal_get\n'
            'functools.partial(make_request, "GET", "u")\n'
            'getattr(ocs, "make_request")("GET", "u")\n'
            'requests.get("https://example.org")\n'
            'requests.post("https://example.org", timeout=5)\n'
            'make_request("GET", "u", timeout=TIMEOUT)\n'
            'requests.get("https://example.org", timeout=None)\n'
            'requests.Session().get("https://example.org")\n'
            'session = requests.Session()\n'
            'session.get("https://example.org")\n'
            'requests.api.get("https://example.org")\n'
            'session.post("https://example.org", timeout=5)\n'
            'session.post("https://example.org", timeout=None)\n'
        )
        reasons = _ways_round_the_call_scan(snippet, 'snippet.py')
        expected = [
            'snippet.py:3 imports requests under another name',
            'snippet.py:4 imports requests.get directly',
            'snippet.py:5 imports requests.Session directly',
            'snippet.py:6 imports requests.api, a requests submodule',
            'snippet.py:7 imports make_request under another name',
            'snippet.py:8 uses make_request without calling it',
            'snippet.py:9 names make_request in a string',
            'snippet.py:10 calls requests.get with no timeout',
            'snippet.py:13 calls requests.get with timeout=None',
            'snippet.py:14 uses requests.Session',
            'snippet.py:14 calls requests.Session().get with no timeout',
            'snippet.py:15 uses requests.Session',
            'snippet.py:16 calls session.get with no timeout',
            'snippet.py:17 calls requests.api.get with no timeout',
            'snippet.py:19 calls session.post with timeout=None',
        ]
        for reason in expected:
            self.assertIn(reason, reasons)
        # Neither a call that carries a finite timeout nor the ordinary make_request call is reported.
        self.assertCountEqual(reasons, expected)

    def test_the_requests_exemption_covers_only_the_named_file(self):
        """The exempt JPL file may call ``requests`` bare; the same call anywhere else is reported."""
        snippet = ast.parse('import requests\nrequests.get("https://example.org")\n')
        self.assertEqual(_ways_round_the_call_scan(snippet, 'views.py'), [])
        self.assertEqual(
            _ways_round_the_call_scan(snippet, 'other.py'), ['other.py:2 calls requests.get with no timeout']
        )

    def test_the_timeout_constants_hold_the_decided_values(self):
        self.assertEqual(constants.PORTAL_REQUEST_TIMEOUT_SECONDS, 10)
        self.assertEqual(backfill_lco_observations._LISTING_TIMEOUT_SECONDS, 30)
        # Each module's own spelling still reads the shared value.
        for module in (calendar_utils, proposal_allocation, observation_blocks):
            with self.subTest(module=module.__name__):
                self.assertEqual(module._API_TIMEOUT_SECONDS, 10)

    def test_the_per_request_modules_take_their_value_from_the_shared_constant(self):
        """IN-04, by source: an equal ``= 10`` of their own would pass the value test above."""
        for module in (calendar_utils, proposal_allocation, observation_blocks):
            with self.subTest(module=module.__name__):
                tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
                values = [
                    node.value
                    for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(
                        isinstance(target, ast.Name) and target.id == '_API_TIMEOUT_SECONDS' for target in node.targets
                    )
                ]
                self.assertEqual(len(values), 1)
                self.assertIsInstance(values[0], ast.Name)
                self.assertEqual(values[0].id, 'PORTAL_REQUEST_TIMEOUT_SECONDS')

    def test_the_manual_command_imports_the_per_request_timeout_and_holds_no_copy(self):
        """D-20, by its source: small integers are cached, so ``assertIs`` would pass for a local ``= 10`` too."""
        tree = ast.parse(Path(backfill_lco_observation_records.__file__).read_text(encoding='utf-8'))
        assigned = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        assigned |= {
            node.target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        imports = {
            alias.name: node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for name in ('PORTAL_REQUEST_TIMEOUT_SECONDS', '_API_TIMEOUT_SECONDS'):
            self.assertNotIn(name, assigned)
        # Imported from the public constants module, not as a private name from observation_blocks.
        self.assertEqual(imports.get('PORTAL_REQUEST_TIMEOUT_SECONDS'), 'solsys_code.constants')
        self.assertNotIn('_API_TIMEOUT_SECONDS', imports)
