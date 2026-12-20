---
phase: "38"
slug: "sync-with-main"
status: secured
# threats_open = count of OPEN threats at or above workflow.security_block_on severity (the blocking gate)
threats_open: 0
asvs_level: 1
created: "2026-10-07"
---

# Phase 38 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

Register authored at plan time (every PLAN carries a `<threat_model>` block). ASVS level 1, block threshold `high`.
Verified 2026-10-07 by the execute-phase `verify:post` hook at L1 evidence depth (the short-circuit rule applies:
`threats_open: 0`, plan-time register, ASVS 1), against the tree at HEAD, the remote branches and PR #43.
Re-checked 2026-12-20 against HEAD `a24901be` under the same rule; see "HEAD Re-check 2026-12-20" below for what
was re-run and for the three rows whose wording no longer matches the tree. No threat reopened.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| origin/main → branch | 62 main commits enter through one merge commit; nine conflicted files hand-resolved | source, config, templates |
| PyPI → dev venv / fresh venv | tomtoolkit 3.1.0, tom_jpl 0.3.0, django-allauth, coverage installed into the venv the developer's cron uses, and into a throwaway venv | third-party code |
| working tree → generated docs | `docs/conf.py` decides which modules autoapi renders, including any `local_settings.py` with credentials | credentials (if present) |
| GSD tooling → git index | an in-progress merge is exposed to any commit run while the checkpoint waits | staged tree |
| repo → GitHub Actions | workflow files decide what CI runs, with which actions and secrets | CI secrets |
| pre-commit hooks → working tree | hooks rewrite files (ruff, notebook metadata) and gate commits | source, notebooks |
| executor → developer database | `migrate` writes the database the developer's cron and dev server use | operational data |
| downloaded wheels → executor | third-party archives unpacked for comparison | third-party code |
| local repo → GitHub (public) | two branch pushes and a PR body edit publish content | source, docs |
| executor → PR state | `gh` could change draft state or merge | PR #43 |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-38-01 | Information disclosure | docs/conf.py `autoapi_ignore` | high | mitigate | `autoapi_ignore = ['*/__main__.py', '*/local_settings.py']` present (fixed-string grep: 1 match); only `*/_version.py` dropped | closed |
| T-38-02 | Elevation of privilege | src/fomo/urls.py user-delete route | medium | mitigate | `ProtectedUserDeleteView` route `name='user-delete'` present and precedes `include('tom_common.urls')`; `TestUserDeleteView` ran before the merge commit (38-01 Task 3) | closed |
| T-38-03 | Tampering | the merge commit's content | medium | mitigate | `e12158c` equals `git merge-tree` outside the nine paths (re-checked: ok); touches no `.planning/` path; developer reviewed the full staged diff at the blocking-human checkpoint (`approve`); ruff hooks skipped so no rewrite landed | closed |
| T-38-04 | Spoofing | user sign-up and login (tomtoolkit 3.1.0 allauth, `TOM_REGISTRATION_STRATEGY = 'open'`) | medium | accept | Same open sign-up policy the branch had through tom_registration, now tomtoolkit-native; flagged at the 38-01 checkpoint; no `'tom_registration'` reference remains in settings.py — see Accepted Risks Log | closed (accepted) |
| T-38-05 | Denial of service | solsys_code/admin.py Target registration | low | mitigate | exactly one `admin.site.unregister(Target)` and one `admin.site.register(Target, SolsysTargetAdmin)`; no module-level `TargetAdmin` class; test_admin/test_search ran before the commit | closed |
| T-38-06 | Tampering | PyPI packages installed in 38-01 Task 3 | medium | mitigate | blocking-human legitimacy confirmation (`approve`) before any install; only origin/main's declared floors via `.[dev]`; `pip check`: "No broken requirements found."; versions recorded in 38-01-SUMMARY.md | closed |
| T-38-07 | Denial of service | the developer's run_unattended cron during the merge window | medium | mitigate | one crontab line paused (`#PHASE38-PAUSED `) after saving the original, flock waited; restored in 38-03 after the migrate — `crontab -l` is byte-identical to `$HOME/tmp/phase38-crontab.bak`, 0 paused lines remain | closed |
| T-38-08 | Tampering | .github/workflows/*.yml | low | mitigate | `git diff --numstat origin/main -- .github/workflows` = `1 1 smoke-test.yml; 1 1 testing-and-coverage.yml` (the two exclusion tokens only); `check-github-workflows` passed | closed |
| T-38-09 | Tampering | ruff fixes applied to production modules | medium | mitigate | reformat commit `ff8dd3c` proven AST-identical per file; SIM103 rewrite present with the same truth table; `[tool.ruff.lint]` unchanged since the merge commit | closed |
| T-38-10 | Repudiation | test exclusions hiding failures from CI and the hook | medium | mitigate | `@tag('ephemeris_segfault')` on exactly one class under solsys_code/; `functional` tests still run in CI's functional-tests job (`python manage.py test --tag functional` present) | closed |
| T-38-11 | Tampering | committed output of the eight pre-executed notebooks | medium | mitigate | `exclude: ^docs/notebooks/pre_executed` kept on jupyter-nb-clear-output; metadata commit `1ac9a50` verified cell-for-cell identical; reformat kept outputs identical | closed |
| T-38-12 | Tampering | fresh-venv install from PyPI | medium | mitigate | only `.[dev]` of this tree installed; fresh venv `pip check`: "No broken requirements found."; resolved versions recorded in 38-03-SUMMARY.md | closed |
| T-38-13 | Tampering | src/fomo_db.sqlite3 migration | medium | mitigate | cron paused at the time; consistent copy via SQLite backup API `src/fomo_db_20261007_pre_phase38.sqlite3`, `PRAGMA integrity_check` ok, git-ignored; `migrate --check` clean afterwards | closed |
| T-38-14 | Repudiation | the suite's pass signal | medium | mitigate | both logs hold an exact `OK` line (2178 / 2170 tests), no `FAILED`, no `skipped=`; diff check rejects any added skip/tag except main's `@tag('functional')` | closed |
| T-38-15 | Tampering | downloaded tomtoolkit wheels | low | mitigate | wheels downloaded `--no-deps --only-binary` into new directories and unpacked with `python -I -m zipfile` from the repo root; diffed only, never imported or installed | closed |
| T-38-16 | Information disclosure | live portals and notifications | low | mitigate | no portal-calling command run against the developer database; cron restored only after both suite runs were green | closed |
| T-38-17 | Information disclosure | issue37-code-only snapshot | high | mitigate | `.planning/` removed from index and disk before the commit; leak grep over `git ls-tree -r origin/issue37-code-only` for `.planning/`, `*.sqlite3`, `local_settings.py`, `reqgroup_*.json`: 0 matches; developer saw the result at the checkpoint (`publish`) | closed |
| T-38-18 | Tampering | published branch history | high | mitigate | plain pushes only; `5a1f27e` is an ancestor of `origin/issue37-code-only` and `75ad2be` of `origin/issue37-telescope-runs-calendar` (re-checked: yes) | closed |
| T-38-19 | Elevation of privilege | PR #43 draft state | high | mitigate | only `gh pr edit 43 --body-file` was run; `gh pr view 43 --json isDraft` → true (re-checked) | closed |
| T-38-20 | Tampering | branch-implicit commands after a push | medium | mitigate | every block started with `git branch --show-current` / `git -C ../fomo_code_only branch --show-current`; primary checkout never switched (on issue37-telescope-runs-calendar now); `../fomo_code_only` removed | closed |
| T-38-21 | Information disclosure | PR body text | low | mitigate | body check rejects `/home/` paths and api_key text (live PR body: 0 / 0); developer read the full body at the checkpoint | closed |
| T-38-22 | Elevation of privilege | /alerts/ URL space served from the uninstalled tom_alerts app (38-05) | medium | mitigate | the four-line include deleted in `a4d77f2` (numstat `0 4`, matching main's ada2000); `grep tom_alerts src/fomo/urls.py` → 0; `test_urls.py` asserts Resolver404, NoReverseMatch and a logged-in 404 (RED `FAILED (failures=3)` → GREEN `Ran 4 tests OK`); tom_alerts not re-added to INSTALLED_APPS | closed |
| T-38-23 | Tampering | a later merge restoring the include unnoticed (38-05) | medium | mitigate | `solsys_code/tests/test_urls.py` carries no `@tag`/skip/expectedFailure, so it runs in the CI matrix, the django-test hook, the smoke test and every whole-suite run; the 2182-test verbosity-2 log lists all four tests; CI on `846be34` ran it on 3.10/3.11/3.12 | closed |
| T-38-24 | Denial of service | the urls.py edit removing or reordering a neighbouring route (38-05) | medium | mitigate | route-set check: exactly origin/main's routes plus `calendar/`, `campaigns/`, `users/<int:pk>/delete/`, no duplicate, all before `tom_common.urls`; fix-commit numstat `0 4`; guard test + `TestUserDeleteView` + `test_scout_views` green (19 tests) | closed |
| T-38-25 | Repudiation | planning-doc correction rewriting executed-plan history (38-05) | low | mitigate | docs commit `db3ae7c` touches exactly 38-01-PLAN.md (4/4), 38-RESEARCH.md (1/1), 38-PATTERNS.md (1/1) + the new evidence JSON, each edit marked "corrected by 38-05"; no SUMMARY, MERGE-RESOLUTION.diff, VERIFICATION, REVIEW or PR43-BODY edited | closed |
| T-38-26 | Information disclosure | issue37-code-only re-snapshot (38-06) | high | mitigate | `.planning/` removed from index and disk before the commit; leak grep over the snapshot's `ls-files` for `.planning/`, `*.sqlite3`, `local_settings.py`, `reqgroup_*.json`: 0 matches (re-checked on `origin/issue37-code-only` tree); changed paths vs the pre-push head exactly the two 38-05 files; developer saw it at the blocking-human checkpoint (`publish`) | closed |
| T-38-27 | Tampering | published branch history (38-06) | high | mitigate | plain pushes only, after `publish`; `1a68a76` is an ancestor of `origin/issue37-code-only` (`846be34`) and `62605b8` of `origin/issue37-telescope-runs-calendar` (`49be149`); `ls-remote` proved nothing moved while the checkpoint waited | closed |
| T-38-28 | Elevation of privilege | PR #43 draft state (38-06) | high | mitigate | only `gh pr view` was run (no `gh pr edit`, ready-for-review or merge); `gh pr view 43 --json isDraft` → true (re-checked), D-12 body sections intact | closed |
| T-38-29 | Tampering | branch-implicit commands across two checkouts (38-06) | medium | mitigate | every block started with `git branch --show-current` / `git -C /home/tlister/git/fomo_code_only branch --show-current`; the primary checkout never switched; `/home/tlister/git/fomo_code_only` removed (`git worktree list` shows one entry) | closed |
| T-38-30 | Tampering | snapshot drifting from the corrected branch tree (38-06) | medium | mitigate | no edit in the worktree; hooks passed with no rewrite; `git diff --quiet issue37-telescope-runs-calendar origin/issue37-code-only -- . ':(exclude).planning'` holds before and after the push | closed |
| T-38-31 | Information disclosure | a host upgraded from main whose root- or src/-level local_settings.py is silently ignored, so it runs on the committed SECRET_KEY, DEBUG=True and empty facility keys (38-07) | high | mitigate | `docs/installation.rst` `local-settings` section + warning (`5421abb`, revised `a060f9d`/`82a097c`) names `src/fomo/local_settings.py`, says a file at the repository root or in `src/` is no longer read, gives both `mv` commands and the `manage.py shell` check; FOMO_BASE_URL note and runbook fresh-host step 2 path-qualified; PR #43 live body Settings line applied on `apply` (Task 3). Code-level silent fallback kept by the developer's decision (a) at UAT Test 1 | closed |
| T-38-32 | Tampering | documentation drifting from the code — a doc naming a location settings.py does not import (38-07) | medium | mitigate | Task 1 verify asserts `from fomo.local_settings import *` in `src/fomo/settings.py` (still at line 415) and runs the documented check, which printed `.../src/fomo/local_settings.py`; `git diff a003a36 HEAD -- src/fomo/settings.py` empty | closed |
| T-38-33 | Elevation of privilege | PR #43 draft state or body changed without the developer's approval (38-07) | high | mitigate | blocking-human checkpoint (Task 2) answered `revise` then `apply` before any PR command; the only PR-changing command was `gh pr edit 43 --body-file` (no ready-for-review, merge, close, title, label or reviewer command); read-back `isDraft` true, head `issue37-code-only`, base `main` (38-07-SUMMARY.md) | closed |
| T-38-34 | Tampering | overwriting an edit someone made to the PR body on GitHub since 38-04 (38-07) | medium | mitigate | live body compared with `git show a003a36:...38-PR43-BODY.md` (CRLF→LF, ends stripped) at Task 1, at both Task 2 presentations and in Task 3's precondition — all four matched, so nothing was overwritten | closed |
| T-38-35 | Information disclosure | a local absolute path or credential leaking into committed docs or the public PR body (38-07) | medium | mitigate | Task 1 verify rejects added lines in `docs/` and 38-PR43-BODY.md containing `$HOME` or `api_key` (re-checked at audit: 0 such lines in `a003a36..82a097c`); the check command's module path stayed in `$HOME/tmp/phase38-07-check.txt`, not in any committed file | closed |
| T-38-SC | Tampering | pip/npm installs (38-05, 38-06, 38-07) | low | accept | no package installed or upgraded in any gap-closure plan; the package-legitimacy gate ran at 38-01 Task 2 — see AR-38-02 | closed (accepted) |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

| Risk ID | Threat Ref | Rationale | Accepted By | Date |
|---------|------------|-----------|-------------|------|
| AR-38-01 | T-38-04 | Open self-registration is the policy the branch already had through `tom_registration`; tomtoolkit 3.1.0 now owns it (`TOM_REGISTRATION_STRATEGY = 'open'` arrived from main by automatic merge). FOMO does not re-add `ModelBackend` or `tom_registration`. Shown to the developer at the 38-01 Task 2 checkpoint, answered `approve`. | developer (38-01 checkpoint) | 2026-10-07 |
| AR-38-02 | T-38-SC | 38-05, 38-06 and 38-07 install or upgrade no package; their supply-chain row is carried from the plans as an accepted no-op because the only install this phase made (38-01 Task 3, `.[dev]` at origin/main's floors) was legitimacy-checked at the 38-01 checkpoint and `pip check` was clean in both venvs. | execute-phase verify:post hook (gap-closure re-audit) | 2026-10-07 |

*Accepted risks do not resurface in future audit runs.*

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-10-07 | 21 | 21 | 0 | execute-phase verify:post hook (L1 evidence check, no auditor — short-circuit rule) |
| 2026-12-20 | 36 | 36 | 0 | execute-phase verify:post hook, re-run because the verification report was stale (L1 evidence re-checked at HEAD `a24901be`, no auditor — short-circuit rule) |

---

## HEAD Re-check 2026-12-20

`/gsd-execute-phase 38` re-ran the verification gates because the 2026-10-08 verification report had gone stale
(nine files it covers were changed by later v2.5 phases). The register rows above are the 2026-10-07/08 record and
are left as written. This section says what was re-checked against HEAD `a24901be` and where a row's wording no
longer matches the tree. Result: 36 threats, 36 closed (2 of them accepted), 0 open.

| Threat | Re-checked at HEAD | Result |
|--------|--------------------|--------|
| T-38-01 | `docs/conf.py:69` | `autoapi_ignore = ['*/__main__.py', '*/local_settings.py']` still present |
| T-38-02, T-38-24 | `src/fomo/urls.py:30-35` | `calendar/`, `campaigns/` and `users/<int:pk>/delete/` (`name='user-delete'`) still precede `include('tom_common.urls')`; the file is unchanged since the 2026-10-08 report |
| T-38-04 | `src/fomo/settings.py:306` | `TOM_REGISTRATION_STRATEGY = 'open'`, no `tom_registration` reference; still accepted under AR-38-01 (Phase 39 recorded the wider consequence as AR-39-01) |
| T-38-05 | `solsys_code/admin.py:644-645` | one `admin.site.unregister(Target)`, one `admin.site.register(Target, SolsysTargetAdmin)`, no `TargetAdmin` class; Phase 41.1 changed the file twice, not the registration |
| T-38-08 | `git diff --numstat a910c17 d535ef45 -- .github/workflows` | still `1 1` for `smoke-test.yml` and `1 1` for `testing-and-coverage.yml`: Phase 38's own edit was the two tokens. **Row wording out of date:** the row's command, `git diff --numstat origin/main -- .github/workflows`, now lists four files, because 39.1-02 (`57e9c34c`) added `--parallel` and combined coverage and because `origin/main` itself moved 51 commits past `a910c17` (now `e232274e`). Neither is a Phase 38 edit |
| T-38-09 | `[tool.ruff*]` sections of `pyproject.toml`, `e12158c` against HEAD | identical |
| T-38-10 | tags and test commands | `@tag('ephemeris_segfault')` still marks one class (`solsys_code/tests/test_views.py:98`); CI still runs `python manage.py test --tag functional` (`testing-and-coverage.yml:80`). Since 39.1-03 the `django-test` hook also excludes the `migration` tag; the CI unit-test matrix does not, so those tests still run in CI |
| T-38-11 | `.pre-commit-config.yaml:16-20` | `exclude: ^docs/notebooks/pre_executed` still on `jupyter-nb-clear-output` |
| T-38-17, T-38-26 | leak grep over `git ls-tree -r origin/issue37-code-only` (now `8cb2d2f1`, the 2026-10-09 snapshot) | 0 matches for `.planning/`, `*.sqlite3`, `local_settings.py`, `reqgroup_*.json`, `proposal_*.json` |
| T-38-18, T-38-27 | `git merge-base --is-ancestor`, `git ls-remote origin` | `5a1f27e`, `1a68a76` and `846be34` are ancestors of `origin/issue37-code-only`; `75ad2be`, `62605b8` and `49be149` of `origin/issue37-telescope-runs-calendar`; the remote tips equal the local remote refs |
| T-38-19, T-38-28, T-38-33 | `gh pr view 43` | `isDraft: true`, state `OPEN`, head `issue37-code-only`, base `main` |
| T-38-21 | live PR #43 body | 0 `/home/` paths, 0 `api_key` |
| T-38-22, T-38-23 | `src/fomo/urls.py`, `src/fomo/settings.py`, `solsys_code/tests/test_urls.py` | no `tom_alerts` in either file; the test module still has four tests and no tag, skip or expectedFailure, and ran in today's full suite (2678 + 40 tests, OK) |
| T-38-30 | `git diff HEAD origin/issue37-code-only -- . ':(exclude).planning'` | **Row wording out of date:** the published snapshot equalled the branch tree before and after the 38-06 push, which is what the row records. It differs today in 88 files because HEAD is 391 commits past the pushed branch (Phases 40 to 42.1 are not published). That is the "draft PR #43 is behind the branch" item in the v2.5 milestone audit, not a drifted snapshot |
| T-38-31 | `docs/installation.rst:81-112`, `docs/runbooks/telescope_runs_calendar.rst:2297-2303` | the `local-settings` section and its warning are unchanged; the runbook changed in 41 later commits (Phases 39, 40, 41.1 and 42.1) and its fresh-host step still names `src/fomo/local_settings.py` and links `local-settings` |
| T-38-32 | `src/fomo/settings.py:441,448`, `python manage.py shell -c "import fomo.local_settings as m; print(m.__file__)"` | `from fomo.local_settings import *` and the `exc.name != 'fomo.local_settings'` guard are intact, and the documented check prints `.../src/fomo/local_settings.py`. **Row wording out of date:** the import moved from line 415 to 441 because Phase 39.1 added the test-only cache and password-hasher block above it, so "`git diff a003a36 HEAD -- src/fomo/settings.py` empty" no longer holds |
| T-38-35 | `docs/**/*.rst` | no `/home/tlister` path and no literal `api_key` value |
| T-38-07, T-38-13, T-38-20, T-38-29 | `crontab -l`, the backup file, `git worktree list` | 0 `#PHASE38-PAUSED` lines; `src/fomo_db_20261007_pre_phase38.sqlite3` still present and git-ignored; one worktree |

The remaining rows (T-38-03, 06, 12, 14, 15, 16, 25, 34 and T-38-SC) describe one-time controls on commands run in
October. Their evidence is the commits and summaries the rows name, which cannot change.

Two facts from this pass are not threats but bear on the rows above:

- Pull request #58 merged on 2026-10-19, so `main` now imports `from .local_settings import *`
  (`origin/main:src/fomo/settings.py:374`). The sentence in `docs/installation.rst:111-112` that 38-REVIEW WR-01
  questioned is now true. The constraint from 38-REVIEW WR-02 stands for the next sync with `main`: keep this
  branch's absolute `from fomo.local_settings import *`, or change the guard along with the import.
- `origin/main` is 51 commits ahead of the Phase 38 sync point (`a910c17` to `e232274e`); its floors are now
  tomtoolkit 3.2.2, ruff 0.17.6 and Python 3.11. Whether that touches any of the phase's must-haves is a question
  for the verifier, not for this register.

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed

## Security Audit 2026-10-07

| Metric | Count |
|---|---|
| Threats found | 31 |
| Closed | 31 |
| Open | 0 |

## Security Audit 2026-10-08

| Metric | Count |
|---|---|
| Threats found | 36 |
| Closed | 36 |
| Open | 0 |
