---
phase: 38-sync-with-main
verified: 2026-12-20T15:52:06Z
status: human_needed
score: 71/76 must-haves verified (3 superseded)
covered_files:
  - ".copier-answers.yml"
  - ".github/pull_request_template.md"
  - ".github/workflows/pre-commit-ci.yml"
  - ".github/workflows/smoke-test.yml"
  - ".github/workflows/testing-and-coverage.yml"
  - ".gitignore"
  - ".planning/phases/38-sync-with-main/38-01-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-01-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-02-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-02-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-03-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-03-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-04-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-04-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-05-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-05-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-05-red-evidence.json"
  - ".planning/phases/38-sync-with-main/38-06-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-06-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-07-PLAN.md"
  - ".planning/phases/38-sync-with-main/38-07-SUMMARY.md"
  - ".planning/phases/38-sync-with-main/38-OVERRIDE-COMPARISON.md"
  - ".planning/phases/38-sync-with-main/38-PATTERNS.md"
  - ".planning/phases/38-sync-with-main/38-PR43-BODY.md"
  - ".planning/phases/38-sync-with-main/38-RESEARCH.md"
  - ".pre-commit-config.yaml"
  - "CLAUDE.md"
  - "docs/conf.py"
  - "docs/design/design.rst"
  - "docs/installation.rst"
  - "docs/notebooks.rst"
  - "docs/notebooks/pre_executed/backfill_lco_observations_demo.ipynb"
  - "docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb"
  - "docs/notebooks/pre_executed/import_campaign_csv_demo.ipynb"
  - "docs/notebooks/pre_executed/load_telescope_runs_demo.ipynb"
  - "docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb"
  - "docs/notebooks/pre_executed/reconcile_campaign_runs_demo.ipynb"
  - "docs/notebooks/pre_executed/sync_gemini_observation_calendar_demo.ipynb"
  - "docs/notebooks/pre_executed/telescope_runs_demo.ipynb"
  - "docs/runbooks/telescope_runs_calendar.rst"
  - "pyproject.toml"
  - "solsys_code/admin.py"
  - "solsys_code/apps.py"
  - "solsys_code/management/commands/backfill_lco_observations.py"
  - "solsys_code/tests/test_bootstrap5_rendering.py"
  - "solsys_code/tests/test_urls.py"
  - "solsys_code/tests/test_views.py"
  - "src/fomo/settings.py"
  - "src/fomo/urls.py"
covered_digest: "v4:sha256:c591aba2c004a6c92f914df5f0dbe0d2edc1fffcfca5082d30200b4f9659e914"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: passed
  previous_score: 53/53
  previous_verified: 2026-10-08T02:46:09Z
  trigger: "stale report: /gsd-execute-phase 38 resumed at the verification gates at HEAD 025b4ff7"
  gaps_closed: []
  gaps_remaining: []
  regressions: []
gaps: []
superseded:
  - truth: |-
      D-05 / SYNC-05: the CI unit-test matrix runs `coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault` then `coverage xml`; the functional-tests job still runs `python manage.py test --tag functional`; the daily smoke test runs `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault`; `git diff --numstat origin/main -- .github/workflows` shows exactly one changed line in each of smoke-test.yml and testing-and-coverage.yml and nothing else.
    source: "38-02-PLAN.md must_haves.truths[7] (D-05 / SYNC-05); superseded PART only: the unit-test step's command form and the one-line numstat of testing-and-coverage.yml"
    superseded_by: "SPEED-03 (the unit step now runs `coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel`, then `coverage combine`, then `coverage xml`; numstat against a910c17 is 2/1)"
    decided_in: ".planning/REQUIREMENTS.md SPEED-03 (Phase 39.1, plan 39.1-02, commit 57e9c34c)"
    replacement_proved_by: ".planning/phases/39.1-test-suite-speed-up/39.1-VERIFICATION.md SC4 and truth 02-5 (CI step exactly as specified), truth 02-6 (combined coverage), truth 04-3 (CI run 37941525172 on 8cb2d2f, all four jobs success); the workflow file at HEAD is identical to 8cb2d2f's"
    counted_against_score: false
  - truth: |-
      D-06 / D-07 / SYNC-06: the django-test hook entry is `bash -c "coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault && coverage html"` with a comment that names `SKIP=django-test` for work-in-progress commits; there is no pytest hook and no Sphinx build hook; the pre-executed-nb-never-execute hook's `files:` and `args:` point at `docs/notebooks/pre_executed/`; jupyter-nb-clear-output still excludes `^docs/notebooks/pre_executed`.
    source: "38-02-PLAN.md must_haves.truths[8] (D-06 / D-07 / SYNC-06); superseded PART only: the exact hook entry string (also 38-02 artifact .pre-commit-config.yaml `contains`)"
    superseded_by: "SPEED-03 (`coverage erase`, `--parallel`, `coverage combine -q`) and SPEED-04 (`--exclude-tag migration` in the hook only)"
    decided_in: ".planning/REQUIREMENTS.md SPEED-03 and SPEED-04 (Phase 39.1, commits 57e9c34c and 602e37b6)"
    replacement_proved_by: ".planning/phases/39.1-test-suite-speed-up/39.1-VERIFICATION.md SC4, truths 02-5, 02-8 (hook starts with coverage erase), 03-1 (`--tag migration` runs 18 OK), 03-2 (hook has `--exclude-tag migration`, CI does not), 03-6 (hook 78 s)"
    counted_against_score: false
  - truth: |-
      Fix, don't skip: neither run reports `skipped=`, and the diff from the pre-merge head to HEAD under solsys_code/ adds no skip decorator, skipTest call, expectedFailure marker or tag other than main's `@tag('functional')`.
    source: "38-03-PLAN.md must_haves.truths[5]; superseded PART only: 'no tag other than main's @tag(functional)' read at today's HEAD (six `@tag('migration')` class decorators added)"
    superseded_by: "SPEED-04 (the six MigrationExecutor test classes carry `@tag('migration')`, which only the django-test hook excludes; CI and the full-suite command still run them)"
    decided_in: ".planning/REQUIREMENTS.md SPEED-04 (Phase 39.1, plan 39.1-03, commit 602e37b6)"
    replacement_proved_by: ".planning/phases/39.1-test-suite-speed-up/39.1-VERIFICATION.md truths 03-1 and 03-2; today's regression gate (a24901be) ran every test module with no tag excluded: 2678 + 40 tests, OK"
    counted_against_score: false
advisory:
  - finding: "38-REVIEW WR-02, carried and re-tested: PR #58's `from .local_settings import *` is now on origin/main (merge 5d8b7f9, 2026-10-19; origin/main:src/fomo/settings.py:374), so the next sync with main will meet a settings.py conflict. Taking main's relative import while keeping this branch's guard (`if exc.name != 'fomo.local_settings': raise`, settings.py:448) makes every checkout without the file crash at settings import under manage.py; taking main's whole block (`except ImportError: pass`) silently undoes WR-32."
    category: architectural
    reason: "Not a Phase 38 gap: Phase 38 merged a910c17, which has no PR #58, and the merged tree works (today's gate green). The risk now lands at the next sync, which is no longer hypothetical. The constraint (keep the absolute `from fomo.local_settings import *` spelling) is recorded in .planning/STATE.md lines 278 and 341; carry it into whatever plan performs the next sync."
    evidence_status: "reproduced in scratch today (a toy package: src.fomo.settings -> exc.name 'src.fomo.local_settings'; fomo.settings -> 'fomo.local_settings'); not a repo test"
coincidental_reliance_items:
  - truth: "ROADMAP SC 2 / SYNC-07 / 38-01 truth 16 / 38-03 truth 3: the full suite passes on tomtoolkit 3.1.0"
    reason: undeclared-precondition
    harden: "It holds today because the dev venv (and the 38-03 fresh venv) still hold tomtoolkit 3.1.0. Nothing in the tree keeps a new install there: the floor is `tomtoolkit>=3.1.0`, and origin/main now requires `tomtoolkit>=3.2.2` with a comment that 3.2.1's migrations default existing users to SIDEREAL. A fresh `pip install -e '.[dev]'` today would resolve a 3.2.x release that no FOMO branch test run has exercised. Decide the floor (or an upper bound) at the next sync."
human_verification:
  - test: "main has moved since Phase 38's merge. Decide how the truths that compare this branch with `main` are read. origin/main was a910c178 when Phase 38 merged it (e12158c, 2026-10-07). It is now e232274e (PR #79, tomtoolkit-3.2.2, 2026-12-17; `git ls-remote` agrees), 51 commits further on. Affected: the phase goal ('carries everything `main` already has'); ROADMAP SC 1 (`git merge-base --is-ancestor origin/main HEAD`); SYNC-01 ('no `main` commit since 756680f is missing'); 38-01 truth 4 (same check); 38-03 truth 2 (`git diff origin/main -- pyproject.toml` adds only `timezonefinder>=6.0`); 38-02 truth 7 (`git diff --numstat origin/main -- .github/workflows` is one line per file); 38-04 truth 4 (origin/main is an ancestor of origin/issue37-code-only); and the 'as `main` has it' clause of SYNC-03 (`ruff>=0.16`)."
    expected: "Reading 1, main at the merge (a910c17): every one of these holds. a910c17 and fb07a66 are ancestors of HEAD; e12158c's parents are 088f73b and a910c17; `git diff a910c17 HEAD -- pyproject.toml` adds exactly one versioned line (`timezonefinder>=6.0`) and removes none; the workflow numstat against a910c17 is smoke-test 1/1 and testing-and-coverage 2/1 (the extra line is SPEED-03's `coverage combine`, recorded as superseded); a910c17 is an ancestor of origin/issue37-code-only. Reading 2, origin/main today (e232274e): `git merge-base --is-ancestor origin/main HEAD` fails and 51 main commits are missing (merge base is still a910c17). main now has `requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, a `deploy` extra with gunicorn, `ruff>=0.17.6` and ruff-pre-commit rev v0.17.6, `factory_boy >=3.3.3`, setuptools>=84.2.1, PR #58's settings.py (relative local_settings import, whitenoise), and CI changes (job timeouts, a Python 3.11/3.12/3.14 matrix, an ObsCodes seed step). On both readings, these hold: no floor in pyproject.toml is higher than main's, `.copier-answers.yml` is v2.2.0, the hook ids are the same, the PR template and `src/_static/` ignore are present, CI uses the Django runner with coverage, and the URL route strings are main's plus the branch's three. Choose one: (a) accept these truths as true at the merge (Reading 1, the evidence above). Then record main's move as the input to the next sync (a new phase or a follow-up milestone item), together with the WR-02 advisory and the tomtoolkit-floor reliance item. Or (b) treat today's distance as a gap in this milestone and plan a second sync with main before v2.5 closes."
    why_human: "Most of the wording does not say whether 'main' means main at the merge or main as it moves. SC 1 pins the merge commit's parents to 'origin/main's head at merge time' but leaves the is-ancestor check unpinned, and SYNC-01's 'no main commit ... is missing' has no date. No decision has changed these truths, so 'superseded' does not apply. Whether v2.5 owes a second sync is a release-planning call."
---

# Phase 38: Sync with main Verification Report

**Phase Goal:** The branch carries everything `main` already has — its dependency floors, ruff 0.16.9, LINCC python-project-template v2.2.0 and the Django test runner in CI — and the full suite passes on tomtoolkit 3.1.0, so every later v2.5 phase works on the merged tree.
**Verified:** 2026-12-20T15:52:06Z
**Status:** human_needed
**Re-verification:** Yes. The previous report (`passed`, 53/53, verified 2026-10-08T02:46:09Z) became stale because later v2.5 phases changed nine files it covers. This run is a full re-verification at HEAD `025b4ff7`, not a regression pass. The must-haves are all seven plans' `must_haves.truths` (71) plus the five ROADMAP success criteria, 76 in total.

## Goal Achievement

The merge that Phase 38 made still holds at HEAD:

- One two-parent merge commit `e12158c` (parents `088f73b` and `a910c17`) is on the first-parent line.
- Outside the nine hand-resolved paths, the merge equals git's own automatic merge (`git merge-tree` re-run today).
- No branch commit was rewritten.
- pyproject.toml still carries main's floors as of the merge (`tomtoolkit>=3.1.0`, `tom_jpl>=0.3.0`, `ruff>=0.16`), and the only extra versioned line is `timezonefinder>=6.0`.
- The ruff 0.16.9 hooks pass on the whole tree.
- CI runs the Django test runner with coverage and has no pytest job. The last CI run on a published snapshot (`8cb2d2f`, whose workflow file is identical to HEAD's) passed.
- LINCC v2.2.0 is in place.
- The full suite passed today on tomtoolkit 3.1.0. The run was the orchestrator's regression gate at `a24901be`, which has the same tree as HEAD outside `.planning/`: `Ran 2678 tests` OK, then `Ran 40 tests` OK. Only `TestEphemeris` was left out.
- Every later v2.5 phase (39 to 42.1) landed on this tree.

Three things changed after October, and each truth is classified against them:

1. **Phase 39.1 changed the test command on purpose.** SPEED-03 added `--parallel` and combined coverage in CI and in the hook. SPEED-04 added `--exclude-tag migration` in the hook only. Three must-haves are therefore partly superseded. Each is split: the changed part is superseded, and the rest is verified.
2. **main moved 51 commits** (to `e232274e`). Five truths compare the branch with `origin/main` without saying whether they mean main at the merge or main today. All of them hold at the merge (`a910c17`); most fail against today's main. Following the orchestrator's rule (c), they are one human item and are not counted as verified.
3. **PR #58 merged** (2026-10-19). This makes review WR-01's sentence true. It also turns WR-02's merge hazard from hypothetical into the next sync's problem (advisory).

No truth failed at HEAD without a cited decision or a human question, so there are no gaps.

### Observable Truths

Basis column: **HEAD** = re-derived at HEAD today; **Oct** = a point-in-time event carried from the October evidence (commits, logs, GitHub records), with any part still checkable re-checked today; **UAT n** = carried from 38-UAT.md test n.

| # | Truth (abridged) | Status | Basis | Evidence |
|---|---|---|---|---|
| SC1 | One merge commit with the pre-merge head and main's head at merge time as parents; `merge-base --is-ancestor origin/main HEAD`; no branch commit rewritten | ? UNCERTAIN (human item 1) | HEAD | Parents `088f73b`/`a910c17`, no `^3`; fb07a66, 088f73b and origin/issue37-telescope-runs-calendar (`7105ec3`) are ancestors of HEAD. is-ancestor: a910c17 yes, origin/main `e232274e` **no** (51 behind) |
| SC2 | Fresh install gives tomtoolkit ≥3.1.0, tom_jpl ≥0.3.0; no floor higher than main's; full suite passes, nothing newly skipped | ✓ VERIFIED (coincidental-reliance) | Oct + HEAD | `$HOME/venv/fomo_phase38_fresh`: `pip show` tomtoolkit 3.1.0, tom-jpl 0.3.0, `pip check` clean today; fresh-suite log `Ran 2178 tests` OK. No HEAD floor exceeds main's, at a910c17 or at e232274e. Today's gate is green on the dev venv's tomtoolkit 3.1.0, and the migration-tagged tests ran in it |
| SC3 | ruff 0.16.9 hooks clean; 0.2.1 gone from pin, rev and CLAUDE.md | ✓ VERIFIED | HEAD | Both hooks Passed (pre-commit's repo cache entry `ruff-pre-commit v0.16.9`); `0.2.1` absent from CLAUDE.md, pyproject.toml, .pre-commit-config.yaml; two `rev: v0.16.9` |
| SC4 | CI runs Django runner with coverage, no pytest job; pytest config and `tests/` gone; CLAUDE.md Testing describes only Django; LINCC v2.2.0 files present, no FOMO file lost | ✓ VERIFIED | HEAD | testing-and-coverage.yml step `Run Django unit tests with coverage`; `grep pytest .github` empty; run 37941525172 (8cb2d2f, same workflow file as HEAD) success, no pytest job/step. `git ls-files tests` empty; `_commit: v2.2.0`; PR template present; merge deleted only `tests/fomo/conftest.py`, `tests/fomo/test_packaging.py`. Main still uses the Django runner with coverage today, so "as main does" holds on both readings |
| SC5 | PR #43 still a draft; description covers the four pillars and links the runbook | ✓ VERIFIED | HEAD | `gh pr view 43`: OPEN, isDraft true, `issue37-code-only` → `main`; body == 38-PR43-BODY.md (normalised); four `###` pillar sections, runbook path present |
| 01-1 | Merge has exactly two parents | ✓ VERIFIED | Oct (objects) | `git rev-list --parents -n 1 e12158c` prints three hashes |
| 01-2 | HEAD^1 = pre-merge head (≥ fb07a66), HEAD^2 = origin/main fetched before merge (a910c17); first-parent keeps branch line | ✓ VERIFIED | Oct (objects) | e12158c^1 = 088f73b (fb07a66 is its ancestor), ^2 = a910c17; e12158c and 088f73b on `--first-parent HEAD` |
| 01-3 | No unmerged paths or conflict markers in the nine files | ✓ VERIFIED | Oct + HEAD | 0 marker lines in each of the nine at e12158c and at HEAD |
| 01-4 | SYNC-01: `is-ancestor origin/main HEAD` and fb07a66 both succeed | ? UNCERTAIN (human item 1) | HEAD | fb07a66 yes; a910c17 yes; origin/main today no |
| 01-5 | D-02: outside the nine paths, merge equals git's automatic merge; no `.planning/` path | ✓ VERIFIED | HEAD (re-run) | `git merge-tree --write-tree e12158c^1 e12158c^2` = 9aa9cc8; `git diff --quiet` with nine excludes: equal; 0 `.planning/` paths |
| 01-6 | One `nav_items` returning campaigns link then main's navbar_list; `ready()` unchanged | ✓ VERIFIED | HEAD | `git diff e12158c HEAD -- solsys_code/apps.py` empty; apps.py:92-103 literal list in that order |
| 01-7 | Route order (main's targets/Scout, branch calendar/campaigns/user-delete, all before tom_common; no alerts); design.rst 11 notes, all exist | ✓ VERIFIED | HEAD | urls.py:18-35; all 11 design targets exist |
| 01-8 | Merge deletes exactly the two `tests/fomo` files | ✓ VERIFIED | Oct (objects) | `git diff --diff-filter=D e12158c^1 e12158c` |
| 01-9 | At the checkpoint, no commit had landed and MERGE_HEAD existed; abort path | ✓ VERIFIED | Oct; UAT 3 | 38-01-SUMMARY (answer "approve"); 38-UAT.md test 3 reflog evidence |
| 01-10 | Target registered once with SolsysTargetAdmin (`aliases__name`); branch admins all remain | ✓ VERIFIED | HEAD | admin.py:612-645. 41.1-04/05 edited other admins only; the register lines are identical to e12158c |
| 01-11 | conf.py: `autoapi_ignore` with `*/local_settings.py`, `_skip_version_module`, `setup(app)`, `nbsphinx_allow_errors = True` | ✓ VERIFIED | HEAD | docs/conf.py:69-87 |
| 01-12 | LINCC v2.2.0 as main has it: copier `_commit`, PR template, `src/_static/` and DB-backup ignores, branch ignores kept | ✓ VERIFIED | HEAD (both readings) | .gitignore:66,170,173,174,177; main at e232274e still `_commit: v2.2.0` |
| 01-13 | pyproject floors/dev extra/no pytest-black-isort tables | ✓ VERIFIED | HEAD | pyproject.toml:18-45; since the merge only `tblib` (no specifier) and `[tool.coverage.run]` keys were added (SPEED-03) |
| 01-14 | Dev venv on tomtoolkit ≥3.1.0, tom_jpl ≥0.3.0, tom-registration absent, `pip check` clean | ✓ VERIFIED | HEAD | `pip show`: 3.1.0 / 0.3.0; "Package(s) not found: tom-registration"; "No broken requirements found." |
| 01-15 | `check` only urls.W005; no migration drift; merge-wiring tests pass | ✓ VERIFIED | HEAD | `python manage.py check`: 1 issue, urls.W005; `makemigrations --check --dry-run`: "No changes detected"; wiring tests are in today's green gate |
| 01-16 | Full suite passes on the merge commit (exact OK, no FAILED, no skipped=) | ✓ VERIFIED | Oct + HEAD | 38-01 log `Ran 2178 tests` OK; today's gate OK |
| 01-17 | Cron line paused until 38-03 restored it; backup kept; checkpoints name it | ✓ VERIFIED | Oct; UAT 3 | `$HOME/tmp/phase38-crontab.bak` present (2026-10-07 09:49); `crontab -l` has 0 `PHASE38` lines today |
| 02-1 | Hook rev v0.16.9 is the gate; both hooks pass on final tree | ✓ VERIFIED | HEAD | both Passed today |
| 02-2 | No empty commit for a no-op ruff step | ✓ VERIFIED | Oct | 38-02-SUMMARY commit list (five commits, each with content) |
| 02-3 | `style:` commit before and apart from `fix:`; AST-identical reformat | ✓ VERIFIED | Oct (objects) | ff8dd3c is an ancestor of 398fa26; 38-02-SUMMARY AST proof |
| 02-4 | Both ruff hooks idempotent | ✓ VERIFIED | HEAD | `git status --short` identical before and after both runs |
| 02-5 | No `0.2.1`; both revs v0.16.9; dev extra `ruff>=0.16` | ✓ VERIFIED | HEAD | greps above; pyproject.toml:44 |
| 02-6 | SIM103 fixed in code; `[tool.ruff.lint]` identical to merge's; backfill tests pass | ✓ VERIFIED | HEAD | backfill_lco_observations.py:197; `git diff e12158c HEAD -- pyproject.toml` touches no ruff table; `test_urls`+`test_backfill_lco_observations`: `Ran 162 tests` OK |
| 02-7 | D-05/SYNC-05 CI form; functional job; smoke test; workflow numstat vs origin/main one line each | ? UNCERTAIN (human item 1); part superseded | HEAD | Functional job `python manage.py test --tag functional` ✓; smoke `--exclude-tag functional --exclude-tag ephemeris_segfault` ✓ (1/1 vs a910c17). Unit-step form superseded by SPEED-03 (see Superseded). Numstat vs e232274e: four workflow files differ (main moved) |
| 02-8 | Hook entry; SKIP comment; no pytest or Sphinx hook; notebook hook repointed; clear-output exclusion | ✓ VERIFIED (part superseded) | HEAD | Entry string superseded (SPEED-03/04). Remainder holds: the comment names `SKIP=django-test` for a deliberately red work-in-progress commit; no pytest or Sphinx hook; `files: ^docs/notebooks/pre_executed/.*\.ipynb$`, `args: ["docs/notebooks/pre_executed/"]`; `exclude: ^docs/notebooks/pre_executed` |
| 02-9 | `@tag('ephemeris_segfault')` once (TestEphemeris) | ✓ VERIFIED | HEAD | test_views.py:98 only |
| 02-10 | All eight pre-executed notebooks `nbsphinx.execute == 'never'`; hook passes | ✓ VERIFIED | HEAD | 8 of 8 `never`; `pre-commit run pre-executed-nb-never-execute --all-files` exit 0 |
| 02-11 | No pytest/pytest-cov/pytest, black, isort tables; `git ls-files tests` empty | ✓ VERIFIED | HEAD | grep empty; 0 files |
| 02-12 | CLAUDE.md lint lines, D-07 v0.16.9, no bare ruff, segfault exclusion named, Testing Django-only, Conventions hook/SKIP, Key Dependencies | ✓ VERIFIED | HEAD | CLAUDE.md:29-41, 91-92, 114-117, 134-136, 302, 307, 312; no `ruff check`/`ruff format` line; no pytest/tom_registration dependency line |
| 02-13 | installation.rst lists `timezonefinder>=6.0`, no registration; settings.py no tom_registration entries | ✓ VERIFIED | HEAD | installation.rst:22; settings.py has only commented text mentioning "registration" (lines 300, 302), no app or middleware entry |
| 02-14 | Every check id `manage.py check` reports is named in the runbook | ✓ VERIFIED | HEAD | only urls.W005; runbook:2670 |
| 03-1 | Fresh venv install reports tomtoolkit ≥3.1.0, tom_jpl ≥0.3.0, `pip check` clean | ✓ VERIFIED | Oct + HEAD (read only) | 38-03 install log; fresh venv still reads 3.1.0 / 0.3.0, `pip check` clean today |
| 03-2 | `git diff origin/main -- pyproject.toml` adds only `timezonefinder>=6.0` with a specifier; none removed | ? UNCERTAIN (human item 1) | HEAD | vs a910c17: exactly `+ "timezonefinder>=6.0"` ✓. vs e232274e: main's higher floors appear as removed versioned lines ✗. The intent (no floor *beyond* main's) holds on both readings |
| 03-3 | SYNC-07 in the fresh venv: exact OK, no FAILED | ✓ VERIFIED (coincidental-reliance) | Oct | `$HOME/tmp/phase38-03-fresh-suite.log`: `Ran 2178 tests in 456.988s`, `OK` |
| 03-4 | Local proof of the CI form: `pre-commit run django-test --all-files` passed, exact OK | ✓ VERIFIED | Oct | `$HOME/tmp/phase38-03-hook.log`: `Ran 2170 tests` OK. The hook's form has since changed (Superseded entry 2); its new form was proved by 39.1 |
| 03-5 | Fix, don't skip: no skipped=, no added skip/expectedFailure/tag beyond `@tag('functional')` | ✓ VERIFIED (part superseded) | Oct + HEAD | At 49be149, `git diff 088f73b..` adds only `@tag('functional')`. At HEAD, six `@tag('migration')` were added (SPEED-04, superseded). No skip, skipTest or expectedFailure was added; today's gate ran the migration tests |
| 03-6 | Developer DB on 3.1.0 schema behind an integrity-checked, ignored backup | ✓ VERIFIED | Oct + snapshot | Backup `src/fomo_db_20261007_pre_phase38.sqlite3` (2026-10-07 11:10) ignored by `.gitignore:66`. Read-only snapshot (taken 2026-12-20T15:47:23Z via `snapshot_database`): tom_common 0005/0006 and tom_dataproducts 0019/0020 applied 2026-10-07 18:10 UTC; `integrity_check` ok |
| 03-7 | Crontab byte-identical to the backup again once green | ✓ VERIFIED | Oct + HEAD | 38-03-SUMMARY restored 2026-10-07T18:29:10Z. Today the `run_unattended` line is active and unchanged; the only difference from the backup is a production monthly ObsCodes refresh entry the developer appended later for another checkout |
| 03-8 | 38-OVERRIDE-COMPARISON.md covers the three tom_calendar overrides and the other overrides, with a conclusion | ✓ VERIFIED | HEAD | file unchanged since October; names all five shadowed files; Conclusion section present |
| 04-1 | SYNC-08/SC5 detail: draft, head/base, four pillars, runbook link, How to try it (migrate, load_telescope_runs and run_unattended dry runs), draft line | ✓ VERIFIED | HEAD | live body; "This PR stays a draft until v2.5's Phases 39-42 land." |
| 04-2 | D-11: merge with origin/main then a snapshot equal to the v2.5 tree minus `.planning/` | ✓ VERIFIED | Oct (objects) | 8ef5445 parents 372d02c, a910c17; `git diff --quiet 62605b8 1a68a76 -- . ':(exclude).planning'` equal |
| 04-3 | No force-push: 5a1f27e and 75ad2be are ancestors of the pushed tips | ✓ VERIFIED | HEAD | still ancestors of today's origin tips (8cb2d2f1, 7105ec3) |
| 04-4 | PR three-dot diff is branch vs current main: origin/main an ancestor of origin/issue37-code-only | ? UNCERTAIN (human item 1) | HEAD | a910c17 is an ancestor ✓; origin/main e232274e is **not** |
| 04-5 | Nothing private on the snapshot | ✓ VERIFIED | HEAD | 0 `.planning/`, `*.sqlite3`, `local_settings.py`, `reqgroup_*.json` in 1a68a76, 846be34 and today's published 8cb2d2f1 |
| 04-6 | CI on the snapshot: three workflows success; build matrix + functional; no pytest | ✓ VERIFIED | Oct (GitHub) | runs 37668777675 / 37668777601 / 37668777472 success |
| 04-7 | Primary checkout never left the branch; temp worktree removed | ✓ VERIFIED | HEAD; UAT 3 | `git worktree list`: primary only, on issue37-telescope-runs-calendar |
| 05-1 | No alerts/ route: resolve 404, reverse NoReverseMatch, logged-in GET 404 | ✓ VERIFIED | HEAD | `test_urls` -v 2: the three TestAlertsRouteRemoved tests ok; 0 `tom_alerts` in urls.py |
| 05-2 | Route strings = origin/main's + calendar/, campaigns/, users/<int:pk>/delete/, all before tom_common | ✓ VERIFIED | HEAD (both readings) | main's route list is identical at a910c17 and e232274e |
| 05-3 | Fix commit removes exactly four lines | ✓ VERIFIED | Oct (objects) | `git diff --numstat a4d77f2^ a4d77f2 -- src/fomo/urls.py` → `0 4` |
| 05-4 | Regression guard RED first, now 4 tests OK | ✓ VERIFIED | Oct + HEAD | 38-05-red-evidence.json; today `Ran 4 tests` OK |
| 05-5 | test_urls.py untagged, unskipped | ✓ VERIFIED | HEAD | no `@tag`/skip/expectedFailure in the file |
| 05-6 | SYNC-07 on the corrected tree ≥2182 tests OK, lists test_urls | ✓ VERIFIED | Oct + HEAD | `$HOME/tmp/phase38-05-suite.log` `Ran 2182 tests` OK; today's gate 2678 + 40 OK |
| 05-7 | `check` only W005; ruff hooks pass on urls.py and test_urls.py | ✓ VERIFIED | HEAD | both commands above |
| 05-8 | Planning docs corrected one for one, marked "corrected by 38-05" | ✓ VERIFIED | Oct (objects) | db3ae7c numstat 4/4, 1/1, 1/1 (+10 red-evidence); `verify.artifacts` 38-05: 6/6 |
| 05-9 | No paired notebook or runbook change due | ✓ VERIFIED | HEAD | urls.py and tests are not in CLAUDE.md's notebook map; no runbook text mentions the alerts route |
| 06-1 | Published urls.py has no tom_alerts; three-dot diff adds none; test_urls on the PR head | ✓ VERIFIED | Oct + HEAD | 846be34 and 8cb2d2f1: 0 `tom_alerts`; `test_urls.py` present in both |
| 06-2 | One snapshot commit on the recorded parent, tree = v2.5 tree minus `.planning/`; two files changed | ✓ VERIFIED | Oct (objects) | 846be34 parent 1a68a76; equal to 49be149 minus `.planning/`; files: test_urls.py, urls.py |
| 06-3 | origin/main already an ancestor via 8ef5445, so no new merge | ✓ VERIFIED | Oct | true on 2026-10-07 (a910c17 was main's tip); main's later move is in human item 1 |
| 06-4 | Nothing pushed before "publish" | ✓ VERIFIED | Oct | 38-06-SUMMARY ls-remote at 23:07Z |
| 06-5 | No force-push; tips equal local after push | ✓ VERIFIED | Oct + HEAD | 1a68a76 and 62605b8 are ancestors of today's tips |
| 06-6 | PR #43 still a draft with the D-12 body; no PR edit in 38-06 | ✓ VERIFIED | HEAD | as SC5 |
| 06-7 | CI on 846be34: three workflows success, no pytest | ✓ VERIFIED | Oct (GitHub) | runs 37700624248 / …234 / …246 success; jobs build 3.10-3.12 + functional-tests |
| 06-8 | Nothing private published | ✓ VERIFIED | HEAD | as 04-5 |
| 06-9 | Primary never left the branch; worktree removed | ✓ VERIFIED | HEAD; UAT 3 | as 04-7 |
| 07-1 | `local-settings` section before "Initializing FOMO and the database"; location, gitignored, `fomo.local_settings`; warning with move and check commands | ✓ VERIFIED | HEAD | installation.rst unchanged since 2026-10-08; label once; all required phrases present; section precedes the first `runserver` |
| 07-2 | FOMO_BASE_URL note and runbook step 2 path-qualified with `:ref:`local-settings``; 1/1 | ✓ VERIFIED | HEAD + Oct | installation.rst:150; runbook:2303 (moved by later edits, text intact); 5421abb runbook numstat `1 1` |
| 07-3 | settings.py imports `fomo.local_settings`; the module resolves to src/fomo/local_settings.py | ✓ VERIFIED | HEAD | settings.py:441; `importlib.util.find_spec('fomo.local_settings').origin` run from a scratch directory → `~/git/fomo_devel/src/fomo/local_settings.py` (the documented `manage.py shell` check is outside today's allowed commands; this resolves the same module name) |
| 07-4 | PR body file Settings line carries the move; 1/1; D-12 sections intact | ✓ VERIFIED | HEAD | file unchanged since October; `git diff --numstat a003a36 82a097c` → `1 1` |
| 07-5 | Live body replaced only after "apply"; equals file; still draft | ✓ VERIFIED | Oct + HEAD | live body == file today; draft; edit history in 38-07-SUMMARY |
| 07-6 | Both rst files parse under docutils at warning level; added lines ≤120 | ✓ VERIFIED | HEAD | plan's docutils script re-run today on both files: OK |
| 07-7 | Docs only, settings.py unchanged, nothing pushed, no re-snapshot | ✓ VERIFIED | Oct | `git diff --numstat a003a36 82a097c -- src/fomo/settings.py` empty. The later pushes (39.1-04) belong to other phases |

**Score:** 71/76 truths verified (0 present, behavior-unverified). The 5 UNCERTAIN truths are the main-comparison truths in human item 1. The three superseded entries are all partial supersessions: each truth's unchanged remainder is counted, so the denominator stays 76.

### Superseded

| # | Truth (source) | Superseded part | Superseded by | Decided in | Replacement proved by |
|---|---|---|---|---|---|
| S1 | 38-02 truth 7 (D-05 / SYNC-05) | Unit-test step command form; testing-and-coverage.yml one-line numstat | SPEED-03 (`--parallel`, `coverage combine`) | REQUIREMENTS.md SPEED-03; 39.1-02 (57e9c34c) | 39.1-VERIFICATION.md SC4, 02-5, 02-6, 04-3 (CI run 37941525172 on 8cb2d2f, workflow identical to HEAD) |
| S2 | 38-02 truth 8 (D-06/D-07/SYNC-06); 38-02 artifact `.pre-commit-config.yaml` `contains` | Exact django-test hook entry string | SPEED-03 (erase, `--parallel`, combine) and SPEED-04 (`--exclude-tag migration`) | REQUIREMENTS.md SPEED-03, SPEED-04; 57e9c34c, 602e37b6 | 39.1-VERIFICATION.md SC4, 02-5, 02-8, 03-1, 03-2, 03-6 |
| S3 | 38-03 truth 5 (fix, don't skip) | "no tag other than `@tag('functional')`" read at today's HEAD | SPEED-04 (six `@tag('migration')` decorators, hook-only exclusion) | REQUIREMENTS.md SPEED-04; 39.1-03 (602e37b6) | 39.1-VERIFICATION.md 03-1, 03-2; today's gate ran all modules untagged-out |

The 38-03 key link ("the django-test hook entry and the CI unit-test step run the same command") is changed by SPEED-04 in the same way: the hook excludes `migration` and CI does not. Its pattern, `--exclude-tag functional --exclude-tag ephemeris_segfault`, is still in both files.

### Advisory (New Scope, Unevidenced)

| # | Finding | Category | Why Advisory |
|---|---------|----------|--------------|
| 1 | 38-REVIEW WR-02, carried. PR #58's relative import is now on origin/main. At the next sync, keep `from fomo.local_settings import *`, or the `exc.name` guard crashes every checkout without the file | architectural | Reproduced in scratch today (evidenced, but not a Phase 38 gap). Phase 38 merged a910c17, which has no PR #58. The constraint is recorded in STATE.md:278 and :341 |

No new-scope blocker was raised on this pass.

### Code Review Findings (38-REVIEW.md, cf01184), classified at HEAD

| ID | Classification | Reasoning |
|----|----------------|-----------|
| WR-01 ("main makes the same change through pull request #58 … the location on every current FOMO branch", installation.rst:111-112) | **Verified: resolved in effect** (carried from 38-UAT.md test 4) | The finding's premise no longer holds. `gh pr view 58`: MERGED 2026-10-19T21:20:02Z, merge commit 5d8b7f9, which is an ancestor of origin/main. origin/main:src/fomo/settings.py:374 is `from .local_settings import *`, which reads src/fomo/local_settings.py. UAT test 4 kept the sentence as forward-looking, and it has come true. installation.rst has no commit since 2026-10-08. Residual (info): eight remote branches last updated before PR #58 (`eso-paf-example`, `experiment/alerce`, `experiment/new_look`, `feature/add_jpl_sbit`, `feature/etc`, `feature/skymap`, `issue27-geocenter-ephem`, `scout-kafka-bridge-feasibility`) still use the bare import, so "every current FOMO branch" is true only of the active ones. The `open` row in 38-REVIEW-DISPOSITION.md can be closed |
| WR-02 (relative import is "not the same change"; breaks the WR-32 guard under manage.py) | **Advisory** (above) | The docs half ("the same change") is true about the file location, which is all the warning relies on, and it falls under the same UAT test 4 decision. The merge half is now live for the next sync. Mechanism re-confirmed in scratch. Recorded in STATE.md. It is not a must-have of this phase |
| IN-01 to IN-06 | Info, unchanged | installation.rst is unchanged since review. IN-05's FOMO_STATE_DIR trap now sits in the rewritten runbook step 1 (FIX-17), lines 2296-2298, which still says "both, because FOMO_STATE_DIR defaults from FOMO_LOCK_DIR". IN-06's runbook line is now :2303 |

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| solsys_code/apps.py | one nav_items with both menus | ✓ VERIFIED | contains `partials/navbar_list.html` |
| solsys_code/admin.py | SolsysTargetAdmin the single Target admin | ✓ VERIFIED | `admin.site.register(Target, SolsysTargetAdmin)` |
| src/fomo/urls.py | routes before tom_common, no alerts | ✓ VERIFIED | `ProtectedUserDeleteView.as_view(), name='user-delete'` |
| docs/conf.py | CR-03 guard plus `_version` skip hook | ✓ VERIFIED | `'*/local_settings.py'` |
| solsys_code/tests/test_bootstrap5_rendering.py | union import so `@tag` and SimpleTestCase resolve | ✓ VERIFIED | The tool's literal pattern `from django.test import SimpleTestCase, tag` misses because 40-03 (a07545a6, WARN-04) added `override_settings` to the same import (line 33: `SimpleTestCase, override_settings, tag`). The union import still exists |
| pyproject.toml | main's floors (at merge) plus timezonefinder, graphifyy | ✓ VERIFIED | `"ruff>=0.16"` |
| .pre-commit-config.yaml | django-test hook with both exclusions; notebook hook repointed | ✓ VERIFIED (contains string superseded, S2) | both exclusions present; entry now `… --exclude-tag migration --parallel && coverage combine -q && coverage html` |
| .github/workflows/testing-and-coverage.yml | unit matrix excludes functional and ephemeris_segfault | ✓ VERIFIED | contains string matches (followed by `--parallel`) |
| .github/workflows/smoke-test.yml | smoke excludes ephemeris_segfault | ✓ VERIFIED | line 43 |
| backfill_lco_observations.py | SIM103 fix | ✓ VERIFIED | line 197 |
| CLAUDE.md | `enforces (v0.16.9)` | ✓ VERIFIED | line 38 |
| docs/installation.rst | `* timezonefinder>=6.0`; `.. _local-settings:` | ✓ VERIFIED | lines 22, 79 |
| docs/runbooks/telescope_runs_calendar.rst | step 2 path-qualified | ✓ VERIFIED | line 2303 |
| solsys_code/tests/test_urls.py | `class TestAlertsRouteRemoved(TestCase)` | ✓ VERIFIED | 4 tests OK |
| 38-MERGE-RESOLUTION.diff, 38-05-red-evidence.json, 38-OVERRIDE-COMPARISON.md, 38-PR43-BODY.md, 38-01-PLAN/RESEARCH/PATTERNS corrections | planning artifacts | ✓ VERIFIED | `verify.artifacts`: 38-03 1/1, 38-04 1/1, 38-05 6/6, 38-07 3/3; 38-06 declares none (exit 66, not applicable) |

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| src/fomo/urls.py | solsys_code/views.py, scout_views.py | user-delete and Rubin ToO routes | ✓ WIRED | tool: pattern found (38-01, 38-05) |
| solsys_code/admin.py | tom_targets TargetAdmin | subclass | ✓ WIRED | `class SolsysTargetAdmin(TargetAdmin)` |
| src/fomo/settings.py | tom_common.default_settings | `TOMTOOLKIT_AUTHENTICATION_BACKENDS` | ✓ WIRED | settings.py:129 |
| .pre-commit-config.yaml | test_views.py | `--exclude-tag ephemeris_segfault` | ✓ WIRED | |
| pre-commit-ci.yml | .pre-commit-config.yaml | notebook hook runs in CI | ✓ WIRED | |
| CLAUDE.md | .planning/codebase/STACK.md | GSD:stack block | ✓ WIRED | |
| 38-OVERRIDE-COMPARISON.md | calendar_urls.py | comparison | ✓ WIRED | |
| .pre-commit-config.yaml | testing-and-coverage.yml | same command | ✓ WIRED (pattern); "same command" superseded by SPEED-04 | see Superseded note |
| test_urls.py | urls.py | resolve/reverse/GET | ✓ WIRED | |
| testing-and-coverage.yml | test_urls.py | untagged module in the unit matrix | ✓ WIRED | |
| docs/installation.rst | settings.py | `fomo.local_settings` | ✓ WIRED | |
| runbook | installation.rst | `:ref:`local-settings`` | ✓ WIRED | label defined once |
| issue37-code-only snapshot | issue37-telescope-runs-calendar | read-tree minus `.planning/` | ✓ WIRED (manual) | tool cannot read branch endpoints; tree equality verified at 1a68a76 and 846be34 |
| PR #43 | testing-and-coverage.yml | `pull_request:` trigger | ✓ WIRED (manual) | `pull_request: branches: [ main ]`; three CI runs recorded per snapshot |
| 38-PR43-BODY.md | PR #43 live body | `gh pr edit 43 --body-file` | ✓ WIRED (manual) | live body == file today |

### Data-Flow Trace (Level 4)

Not applicable. Phase 38 is a sync/tooling phase with no dynamic-data rendering.

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| alerts route gone, shadow routes win | `python manage.py test --noinput -v 2 solsys_code.tests.test_urls` | `Ran 4 tests` / `OK`, all four listed | ✓ PASS |
| SIM103 behavior preserved | `python manage.py test --noinput solsys_code.tests.test_urls solsys_code.tests.test_backfill_lco_observations` | `Ran 162 tests in 2.669s` / `OK` | ✓ PASS |
| boots on 3.1.0 | `python manage.py check` | 1 issue: urls.W005 | ✓ PASS |
| no migration drift | `python manage.py makemigrations --check --dry-run` | `No changes detected` | ✓ PASS |
| `fomo.local_settings` location | `python -c "import importlib.util as u; print(u.find_spec('fomo.local_settings').origin)"` (from scratch dir) | `~/git/fomo_devel/src/fomo/local_settings.py` | ✓ PASS |

### Probe Execution

Step 7c: SKIPPED. No plan declares a probe, and no `scripts/*/tests/probe-*.sh` exists.

### Commands run

| Command | Result line |
|---------|-------------|
| `python manage.py check` | `System check identified 1 issue (0 silenced).` (urls.W005), exit 0 |
| `python manage.py makemigrations --check --dry-run` | `No changes detected`, exit 0 |
| `python manage.py test --noinput solsys_code.tests.test_urls solsys_code.tests.test_backfill_lco_observations` | `Ran 162 tests in 2.669s` / `OK`, exit 0 |
| `python manage.py test --noinput -v 2 solsys_code.tests.test_urls` | `Ran 4 tests in 0.026s` / `OK`, exit 0 |
| `pre-commit run ruff --all-files` | `Lint code using ruff; sort and organize imports....Passed`, exit 0 |
| `pre-commit run ruff-format --all-files` | `Format code using ruff....Passed`, exit 0 |
| `pre-commit run pre-executed-nb-never-execute --all-files` | exit 0 |
| `python -m pip show tomtoolkit tom_jpl tom-registration …` / `python -m pip check` (dev venv) | 3.1.0, 0.3.0, tom-registration not found; `No broken requirements found.` |
| `$HOME/venv/fomo_phase38_fresh/bin/python -m pip show …` / `pip check` | 3.1.0, 0.3.0; `No broken requirements found.` |
| docutils parse of installation.rst and the runbook (38-07 plan script) | `OK: docutils parses both files with no warning` |
| read-only snapshot of the developer DB (`fomo_nb_utils.snapshot_database`), 2026-12-20T15:47:23Z | four migrations applied 2026-10-07 18:10 UTC; `integrity_check` ok |
| `gsd_run query verify.artifacts` / `verify.key-links` (each plan) | see the tables above |
| `gsd_run query check.decision-coverage-verify` | 12/12 honored |
| Full suite: not re-run; cited | orchestrator's regression gate at a24901be (same tree as HEAD outside `.planning/`), 2026-12-20T14:50:47Z-14:52:52Z: `Ran 2678 tests in 115.863s` / `OK`, then `Ran 40 tests in 0.038s` / `OK`; `REG_TEST_EXIT=0` (log `/home/tlister/tmp/phase38-reverify/regression_gate_a24901be.log`) |

`git status --short` was the same before and after every command (only the five pre-existing untracked paths).

### Requirements Coverage

| Requirement | Source Plan | Status | Evidence |
|-------------|-------------|--------|----------|
| SYNC-01 | 38-01 | ✓ SATISFIED at the merge; ? today's reading in human item 1 | SC1, 01-1, 01-2, 01-4, 01-5 |
| SYNC-02 | 38-01, 38-03 | ✓ SATISFIED | 01-13, 01-14, 03-1; no floor above main's on either reading |
| SYNC-03 | 38-02 | ✓ SATISFIED (ruff 0.16.9 everywhere, hooks clean); "as `main` has it" holds at the merge, not today (human item 1) | SC3, 02-1, 02-4, 02-5, 02-12 |
| SYNC-04 | 38-01, 38-05, 38-06 | ✓ SATISFIED on both readings | 01-8, 01-12, 05-1, 05-2, 06-1 |
| SYNC-05 | 38-02, 38-03, 38-04, 38-06 | ✓ SATISFIED (form superseded in part by SPEED-03/04) | SC4, 02-7 remainder, 04-6, 06-7; run 37941525172; UAT test 2 (TestEphemeris not in CI) carried |
| SYNC-06 | 38-02 | ✓ SATISFIED | 02-8 remainder, 02-11, 02-12 |
| SYNC-07 | 38-03, 38-05 | ✓ SATISFIED | 03-3, 05-6, today's gate on tomtoolkit 3.1.0 (see the reliance note) |
| SYNC-08 | 38-04, 38-06, 38-07 | ✓ SATISFIED | SC5, 04-1, 06-6, 07-4, 07-5 |

No orphaned requirements: REQUIREMENTS.md maps exactly SYNC-01 to SYNC-08 to Phase 38, all ticked, and each is claimed by at least one plan.

### Decision Coverage

All 12 trackable CONTEXT.md decisions are honored by shipped artifacts (`check.decision-coverage-verify`: 12/12, not_honored []).

### Human evidence carried (38-UAT.md)

Each path's git log since 2026-10-08 was checked to confirm that the decision is unchanged in effect:

- **Test 1** (G-38-1, src/fomo/ is canonical): carried. installation.rst and 38-PR43-BODY.md have no commit since. The runbook step 2 text is intact at :2303.
- **Test 2** (no CI job runs TestEphemeris; accepted): carried. The workflows changed once (57e9c34c, SPEED-03). The unit step still excludes `ephemeris_segfault`, so the accepted trade-off is unchanged.
- **Test 3** (the five judgment-tier prohibitions): carried. These were point-in-time events on 2026-10-07. The on-disk evidence was re-checked: the backup is present, there are 0 PHASE38 cron lines, and the only worktree is the primary checkout.
- **Test 4** (keep the PR #58 sentence as forward-looking): carried. Its basis has changed in its favour (PR #58 merged), so no new decision is needed.

### Test Quality Audit

| Test File | Linked Req | Active | Skipped | Circular | Assertion Level | Verdict |
|-----------|-----------|--------|---------|----------|-----------------|---------|
| solsys_code/tests/test_urls.py | SYNC-04, SYNC-07 | 4 | 0 | no | Behavioral (Resolver404, NoReverseMatch, HTTP 404, resolved view classes) | ✓ |
| solsys_code/tests/test_backfill_lco_observations.py | SYNC-03 (SIM103) | 158 | 0 | no | Value | ✓ |

Disabled tests on requirements: 0. Circular patterns: 0. Insufficient assertions: 0.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| Phase 38 files at HEAD (urls.py, test_urls.py, apps.py, conf.py, workflows, hook config, pyproject, installation.rst, admin.py, backfill, settings.py, CLAUDE.md) | — | TBD/FIXME/XXX | — | none |
| docs/runbooks/telescope_runs_calendar.rst | 2028 | "``TBD window``" | ℹ️ Info | A documented run state label, not a debt marker |
| CLAUDE.md | 123 | `local_settings.py` named without a path | ℹ️ Info | Carried follow-up (STATE.md:279) |
| PR #43 head | — | Published snapshot `8cb2d2f` (through Phase 39.1) is 394 commits behind local HEAD | ℹ️ Info | SC5 holds (draft, v2.4 description). The body's "stays a draft until v2.5's Phases 39-42 land" is now due for the next snapshot refresh |

### Human Verification Required

### 1. main has moved: how should the main-comparison truths be read?

**Test:** Decide how the truths that compare the branch with `main` should be read. origin/main was a910c17 when Phase 38 merged it. It is now e232274e, 51 commits further on (PR #58, PR #79 / tomtoolkit 3.2.2). The affected truths are: the phase goal's "carries everything `main` already has"; SC 1's `merge-base --is-ancestor origin/main HEAD`; SYNC-01; 38-01 truth 4; 38-03 truth 2; 38-02 truth 7's numstat clause; 38-04 truth 4; and SYNC-03's "as `main` has it".

**Expected:** On Reading 1 (main at the merge), every one of these holds. The evidence is in the frontmatter item and the truth rows. On Reading 2 (main today), the ancestry checks fail. main now requires Python ≥3.11, `tomtoolkit>=3.2.2`, `whitenoise`, `ruff>=0.17.6` / rev v0.17.6, PR #58's settings.py and the CI timeouts / 3.14 matrix. The developer chooses one of two options:
- (a) Accept the truths as true at the merge, and record main's move (with advisory WR-02 and the tomtoolkit-floor reliance note) as the input to the next sync.
- (b) Count it as a gap in v2.5 and plan a second sync before the milestone closes.

**Why human:** The wording does not say whether "main" is pinned to the merge. No decision has changed these truths, so "superseded" does not apply. Whether v2.5 owes a second sync is a release-planning call.

### Gaps Summary

There are no gaps.

Every truth about the code is re-derived at HEAD, carried from point-in-time October evidence, or carried from a UAT decision, and every one of these holds. Three must-haves are partly superseded by Phase 39.1's SPEED-03 and SPEED-04. Each is cited by requirement id, and the replacement behaviour is proved in 39.1-VERIFICATION.md.

Status is `human_needed` for one reason: main has moved 51 commits since the merge. The five truths and the goal clause that compare the branch with an unpinned "main" hold at the merge but not against today's main, and deciding which reading the milestone owes is the developer's call.

Two notes go with that decision:
- WR-02 is now a concrete hazard for the next sync (advisory).
- "Passes on tomtoolkit 3.1.0" holds only because the dev venv was never upgraded. A fresh install would resolve a 3.2.x release that the branch has not been tested on (coincidental-reliance note).

---

_Verified: 2026-12-20T15:52:06Z_
_Verifier: Claude (gsd-verifier)_
