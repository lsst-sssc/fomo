"""Static guard: every ``make_request`` call in ``solsys_code`` passes a finite timeout (FIX-16, Phase 42.1).

Three times in live use (2026-10-10, 2026-10-16 and 2026-12-16) one stalled portal read held the unattended
runner's cron lock for days, because ``make_request`` was called with no timeout and ``requests`` then waits
forever. Each call now names a timeout constant. This module reads the source of every non-test, non-migration
``solsys_code`` file with ``ast`` and fails for any ``make_request`` call with no ``timeout`` keyword, so a future
call cannot reintroduce the stall. There is no exemption for a ``make_request`` call.

The scan also fails on the ways round a plain ``make_request(...)`` call (WR-04, IN-05 and IN-07, 42.1-REVIEW.md). It
reports:

* an import of ``make_request`` under another name, ``functools.partial(make_request, ...)`` or any other use of the
  name that is not a call, and ``getattr(module, 'make_request')`` (a string holding the name);
* a ``requests`` send call (``request``, ``get``, ``post``, ``put``, ``patch``, ``delete``, ``head``, ``options``) on
  ``requests``, on any ``requests.<name>`` chain (``requests.api.get``), on a call to ``requests.Session()``,
  ``requests.session()`` or ``requests.sessions.Session()``, or on a variable named ``session`` or ending
  ``_session``, with no ``timeout`` keyword (a call that passes ``timeout`` only through ``**kwargs`` counts as having
  none), with ``timeout=None``, or with a tuple or list timeout holding ``None`` (``timeout=(5, None)``). ``requests``
  reads each of these as "wait forever";
* any reference to ``requests.Session``, ``requests.session`` or ``requests.sessions.Session``;
* ``import requests as <name>``, ``import requests.<submodule>``, and ``from requests[.<submodule>] import <name>``
  for a send verb, ``Session``, ``session``, ``api``, ``sessions``, ``adapters`` or ``*``.

``solsys_code/views.py`` has one exemption, from the call rule only (42.1 D-20): its JPL Small-Body Database request
is a ``requests.get`` call to JPL, not a ``make_request`` portal call (``_REQUESTS_EXEMPT_FILES``). The import,
``Session`` and ``make_request`` rules apply to it as to every other file.

What a static scan cannot see, and so does not promise to catch:

* a session kept on an attribute (``self.session.get``), because ``request.session`` is Django's session store and
  matching on the attribute name would report it, and a session passed in or held under a name other than
  ``session`` or ``*_session`` (a parameter named ``session`` is reported);
* a session or sender reached by a name only known at run time: ``getattr(requests, 'get')``,
  ``importlib.import_module('requests')``, ``__import__('requests')``;
* a ``timeout`` whose value is a name, a call or any other expression that happens to be ``None`` at run time (only a
  literal ``None``, or a tuple or list literal holding one, is seen);
* ``Session.send()`` of a prepared request, and any HTTP client other than ``requests`` (``urllib``, ``http.client``).

One test feeds a snippet to the same function, so a change that blinds the guard to a reported form fails there. The
snippet holds each form listed above as reported (each of the eight verbs, a ``*_session`` variable, a variable and a
parameter named ``session``, ``**kwargs`` with no ``timeout``, each import form, ``make_request`` used as a name and as
an attribute without a call), the compliant ``timeout=(5, 10)``, the unseen ``self.session.get`` and a ``requests`` call
whose ``timeout`` is a name. No snippet holds the other unseen forms (``getattr(requests, 'get')``,
``importlib.import_module``, ``__import__``, ``Session.send()``, ``urllib`` and ``http.client``), so nothing pins that
they stay unreported.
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
# D-20: the JPL Small-Body Database request is not a portal request, so the call rule (only) skips this file.
_REQUESTS_EXEMPT_FILES = frozenset({'views.py'})
# The names whose import from ``requests`` hands out a sender or a module that holds one.
_REQUESTS_SESSION_NAMES = frozenset({'Session', 'session'})
_REQUESTS_SENDER_MODULES = frozenset({'api', 'sessions', 'adapters'})
_REQUESTS_IMPORTED_NAMES = _REQUESTS_VERBS | _REQUESTS_SESSION_NAMES | _REQUESTS_SENDER_MODULES | {'*'}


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


def _requests_attribute_path(node):
    """Return ``'requests.sessions.Session'``-style text for an attribute chain rooted at ``requests``, or ``None``."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if parts and isinstance(node, ast.Name) and node.id == 'requests':
        return '.'.join(['requests', *reversed(parts)])
    return None


def _requests_call_name(function):
    """Return ``'requests.get'``-style text if ``function`` is a ``requests`` send call, else ``None``.

    Recognised receivers: the bare name ``requests``, any ``requests.<name>`` chain (``requests.api``), a call to
    ``requests.Session()``, ``requests.session()`` or ``requests.sessions.Session()``, and a variable whose name is
    ``session`` or ends in ``_session`` (a ``requests.Session`` held in a variable; a bare ``Session()`` from
    ``from requests import Session`` is reported by its import). An attribute such as ``self.session`` is not
    matched: ``request.session`` is Django's session store.
    """
    if not (isinstance(function, ast.Attribute) and function.attr in _REQUESTS_VERBS):
        return None
    path = _requests_attribute_path(function)
    if path is not None:
        return path
    receiver = function.value
    if isinstance(receiver, ast.Name) and (receiver.id == 'session' or receiver.id.endswith('_session')):
        return f'{receiver.id}.{function.attr}'
    if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute):
        factory = _requests_attribute_path(receiver.func)
        if factory is not None and receiver.func.attr in _REQUESTS_SESSION_NAMES:
            return f'{factory}().{function.attr}'
    return None


def _timeout_problem(value):
    """Return the reason text if the ``timeout`` keyword ``value`` is a literal ``None`` or holds one, else ``None``."""
    if isinstance(value, ast.Constant) and value.value is None:
        return 'with timeout=None'
    if isinstance(value, (ast.Tuple, ast.List)) and any(
        isinstance(element, ast.Constant) and element.value is None for element in value.elts
    ):
        return 'with a None read or connect timeout'
    return None


def _ways_round_the_call_scan(tree, relative):
    """Return ``['path:line reason', ...]`` for each way ``tree`` could send a portal request unseen by the call scan.

    ``_make_request_calls()`` only sees a call whose function is literally named ``make_request``. These forms
    reach the same function, or the same network, without being one (the module docstring lists them, and what a
    static scan cannot see):

    * an import with an ``as`` alias (``from ... import make_request as portal_get``), or ``import requests as rq``,
      so a later call no longer carries the name;
    * ``functools.partial(make_request, ...)``, or any other use of the name that is not the function of a call;
    * ``getattr(module, 'make_request')``, a string holding the name;
    * a ``requests.get(...)``, ``requests.api.get(...)``, ``requests.session().get(...)`` or ``session.get(...)``
      style call with no ``timeout`` keyword, with ``timeout=None`` (``requests``' own "wait forever") or with a
      tuple or list timeout holding ``None``. The call rule skips the exempt JPL file; no other rule does;
    * ``requests.Session``, ``requests.session``, ``requests.sessions.Session``, ``import requests.<submodule>`` and
      ``from requests import <verb, Session, session, api, sessions, adapters or *>``, which hand out a sender
      whose calls the checks above cannot always trace.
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
            for alias in node.names:
                if alias.name in _REQUESTS_SENDER_MODULES and node.module == 'requests':
                    reasons.append(f'{where} imports {node.module}.{alias.name}, a requests submodule')
                elif alias.name in _REQUESTS_IMPORTED_NAMES:
                    reasons.append(f'{where} imports {node.module}.{alias.name} directly')
        if isinstance(node, ast.Attribute) and node.attr in _REQUESTS_SESSION_NAMES:
            session_path = _requests_attribute_path(node)
            if session_path is not None:
                reasons.append(f'{where} uses {session_path}')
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
                for value in timeouts:
                    problem = _timeout_problem(value)
                    if problem is not None:
                        reasons.append(f'{where} calls {sender} {problem}')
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
        """WR-04, IN-05 and IN-09: the same function, run over a snippet holding each reported form, reports each."""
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
            'from requests import api\n'
            'from requests import sessions\n'
            'from requests import session\n'
            'from requests.sessions import Session as S\n'
            'from requests import *\n'
            'requests.session().get("https://example.org")\n'
            'requests.sessions.Session().get("https://example.org")\n'
            'requests.get("https://example.org", timeout=(5, None))\n'
            'requests.get("https://example.org", timeout=[None, 5])\n'
            'requests.get("https://example.org", timeout=(5, 10))\n'
            'requests.session().get("https://example.org", timeout=(5, 10))\n'
            'self.session.get("key")\n'
            'from requests.exceptions import ReadTimeout\n'
            'api_session.get("https://example.org")\n'
            'from requests import adapters\n'
            'requests.get("https://example.org", **options)\n'
            'def fetch(session): return session.get("https://example.org")\n'
            'requests.request("GET", "https://example.org")\n'
            'requests.put("https://example.org")\n'
            'requests.patch("https://example.org")\n'
            'requests.delete("https://example.org")\n'
            'requests.head("https://example.org")\n'
            'requests.options("https://example.org")\n'
            'functools.partial(ocs.make_request, "GET", "u")\n'
            'requests.get("https://example.org", timeout=TIMEOUT)\n'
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
            # IN-07: the submodule imports, the lowercase factory, requests.sessions.Session and a None inside a
            # tuple or list timeout. The compliant timeout=(5, 10) lines (29, 30) add only the factory reference.
            'snippet.py:20 imports requests.api, a requests submodule',
            'snippet.py:21 imports requests.sessions, a requests submodule',
            'snippet.py:22 imports requests.session directly',
            'snippet.py:23 imports requests.sessions.Session directly',
            'snippet.py:24 imports requests.* directly',
            'snippet.py:25 uses requests.session',
            'snippet.py:25 calls requests.session().get with no timeout',
            'snippet.py:26 uses requests.sessions.Session',
            'snippet.py:26 calls requests.sessions.Session().get with no timeout',
            'snippet.py:27 calls requests.get with a None read or connect timeout',
            'snippet.py:28 calls requests.get with a None read or connect timeout',
            'snippet.py:30 uses requests.session',
            # IN-09: the forms the module docstring reports that no earlier line held.
            'snippet.py:33 calls api_session.get with no timeout',
            'snippet.py:34 imports requests.adapters, a requests submodule',
            'snippet.py:35 calls requests.get with no timeout',
            'snippet.py:36 calls session.get with no timeout',
            'snippet.py:37 calls requests.request with no timeout',
            'snippet.py:38 calls requests.put with no timeout',
            'snippet.py:39 calls requests.patch with no timeout',
            'snippet.py:40 calls requests.delete with no timeout',
            'snippet.py:41 calls requests.head with no timeout',
            'snippet.py:42 calls requests.options with no timeout',
            'snippet.py:43 uses make_request without calling it',
        ]
        for reason in expected:
            self.assertIn(reason, reasons)
        # Not reported: a call with a finite timeout, timeout=(5, 10) included, the ordinary make_request call,
        # ``self.session.get`` (``request.session`` is Django's session store, so an attribute is not matched), a
        # ``requests`` call whose timeout is a name (line 44) and an import of a requests name that sends nothing.
        self.assertCountEqual(reasons, expected)

    def test_the_requests_exemption_covers_only_the_named_file(self):
        """The exempt JPL file may call ``requests`` bare; the same call anywhere else is reported."""
        snippet = ast.parse('import requests\nrequests.get("https://example.org")\n')
        self.assertEqual(_ways_round_the_call_scan(snippet, 'views.py'), [])
        self.assertEqual(
            _ways_round_the_call_scan(snippet, 'other.py'), ['other.py:2 calls requests.get with no timeout']
        )

    def test_the_requests_exemption_is_for_the_call_rule_only(self):
        """IN-07: the import and ``Session`` rules still run on the exempt file, so the docstring may say so."""
        snippet = ast.parse(
            'import requests.api\n'
            'from requests import Session\n'
            'from requests import api\n'
            'requests.get("https://example.org")\n'
            'requests.session()\n'
            'make_request("GET", "u")\n'
            'functools.partial(make_request, "GET", "u")\n'
        )
        expected = [
            'views.py:1 imports requests.api, a requests submodule',
            'views.py:2 imports requests.Session directly',
            'views.py:3 imports requests.api, a requests submodule',
            'views.py:5 uses requests.session',
            'views.py:7 uses make_request without calling it',
        ]
        self.assertCountEqual(_ways_round_the_call_scan(snippet, 'views.py'), expected)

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
