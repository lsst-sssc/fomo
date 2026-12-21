# Phase 43: Second sync with main - Research

**Researched:** 2026-12-20
**Domain:** merging a long-lived Django / TOM Toolkit branch with `main` a second time: `git merge` with four conflicts, dependency floors, ruff 0.17.6, tomtoolkit 3.1.0 to 3.2.2, a SQLite schema move, CI and two documentation sets
**Confidence:** HIGH. Almost every finding below was measured in a scratch trial merge (`origin/main` = `e232274e9e93f259f78622093af337ffeaca15de`), not read from memory. Tags: `[VERIFIED: ...]` names the command or file; `[INFERRED]` is reasoning from verified facts; `[ASSUMED]` needs the developer's confirmation (collected in the Assumptions Log).

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

### The merge
- **D-01:** **Phase 43 merges `main`'s head at merge time.** The merge plan's first task fetches
  `origin/main` and records its hash. If it has moved past `e232274e`, the conflict prediction
  (`git merge-tree --write-tree --name-only HEAD origin/main`) is run again and the new conflict list is
  shown at the approval checkpoint. Phase 43 does not wait for PRs #81 (Rubin alerts from Fink) or #68
  (multi-site visibility windows); if either is on `main` by then it comes in with the sync.
- **D-02:** **The executor performs the merge in a plan task, resolves the conflicts, and pauses before
  the merge commit** so the developer can inspect `git diff --cached` and `git status` and approve
  (Phase 38 D-01, carried). Worktree parallelism is off so the merge lands on the real branch. The
  checkpoint shows the resolved diff of each conflicting file, not a summary.
  — **Reversibility:** costly — once pushed (D-21), the merge commit is a published parent of every later
  commit; undoing it means `git revert -m 1` plus a re-merge.
- **D-03:** **The merge commit holds `origin/main` plus the minimum edits that resolve the conflicts,
  nothing else** (Phase 38 D-02, carried). It is committed with `SKIP=django-test,ruff,ruff-format` so no
  reformat rides in it (Phase 38 plan 38-01). Floors, the ruff rewrite, lint fixes, CI changes, CLAUDE.md
  wording, the docs reconciliation and test fixes are each their own later commit.
- **D-04:** **Conflicts keep both sides** (Phase 38 D-03, carried). For the four predicted at
  `e232274e`:
  - `pyproject.toml`: `main`'s floors and the `deploy` extra, plus the branch's `timezonefinder>=6.0`,
    `tblib`, `graphifyy`, the wider `[tool.ruff] exclude` list and the `[tool.coverage.run]`
    `concurrency` / `parallel` keys.
  - `src/fomo/settings.py`: `main`'s WhiteNoise middleware lines and `WHITENOISE_ROOT`, with the branch's
    absolute `from fomo.local_settings import *` and its `exc.name` guard kept exactly (38-REVIEW WR-02:
    `main`'s relative import would crash every checkout without the file under `manage.py`). The
    test-only cache and hasher block stays above the `local_settings` import.
  - `CLAUDE.md`: `main`'s CI-hardening sentence (timeouts, no `sudo apt-get update` outside the docs
    build, the sorcha cache and ObsCodes seed step) and the 3.11 to 3.14 wording join the branch's list of
    deliberate divergences. The `local_settings.py` line takes `main`'s path (`src/fomo/local_settings.py`)
    but says truthfully that this branch imports it as `fomo.local_settings`, not by relative import. This
    also settles the carried item "`CLAUDE.md` names `local_settings.py` without a path".
  - `solsys_code/views.py`: `main`'s `UTC` import and the branch's own changes.
- **D-05:** **Every requirement and success criterion that compares the branch with `main` names the
  merged hash**, so a later move of `main` reads as neither a gap nor an owed sync (the ambiguity of
  Phase 38 UAT test 5).

### Floors and tooling
- **D-06:** **The floors after the sync are `main`'s, plus the three branch-only packages.**
  `requires-python >=3.11`; `tomtoolkit>=3.2.2` (never 3.2.1); `whitenoise>=6.12.0`; the `deploy` extra
  with `gunicorn>=27.0.1`; `factory_boy >=3.3.3,<3.4`; `ruff>=0.17.6` with `ruff-pre-commit` rev `v0.17.6`
  on both hooks; `setuptools>=84.2.1`; `setuptools_scm>=10.3.4`; `target-version = "py311"`. The branch
  keeps `timezonefinder>=6.0`, `tblib` and `graphifyy`. No other floor is raised.
- **D-07:** **The ruff rewrite goes in tool-only commits.** A tool-only commit holds nothing but the
  output of the pinned hooks (`pre-commit run ruff --all-files` with its automatic fixes, and
  `pre-commit run ruff-format --all-files`), with no hand edit in it, and its message names the command
  that produced it. A lint fix made by hand is a separate commit. The later re-verification phase rests
  on this: a truth whose files changed only in tool-only commits is carried forward with `git diff`
  evidence instead of being re-derived.
  — **Reversibility:** costly — a hand edit mixed into a tool-only commit cannot be separated afterwards
  without rewriting history, which the branch does not do; the affected reports would then need full
  re-runs.
- **D-08:** **A ruff finding is fixed in the code, not by growing the ignore list** (Phase 38 D-09,
  carried), and lint and format run through `pre-commit run` (Phase 38 D-08). CLAUDE.md's D-07 note and
  its command comments move from v0.16.9 to v0.17.6. A lint fix that would change behaviour is put to the
  developer, never applied silently; if it changes a module in CLAUDE.md's notebook map, the paired-docs
  rule applies to that plan.
- **D-09:** **CI follows `main`'s workflows, with the branch's deliberate divergences kept**:
  `--exclude-tag ephemeris_segfault` on the test steps, `--parallel` with `coverage erase` and
  `coverage combine` on the unit-test step, and the smoke test left serial. The two workflow files are
  predicted to merge without conflict; the result is still read line by line against that list.

### tomtoolkit 3.2.2
- **D-10:** **A test broken by tomtoolkit 3.1.0 to 3.2.2, by `main`'s changes or by numpy 2.4 is fixed in
  FOMO code**, and nothing is newly skipped or tagged out. Known from `main` commit `f2acfb89`: since
  3.2.1 the target list shows one target type at a time and hides columns outside the user's column list.
- **D-11:** **The three `tom_calendar` overrides are compared against tomtoolkit 3.2.2's upstream copies**
  (`solsys_code/calendar_urls.py`, `src/templates/tom_calendar/partials/calendar.html`,
  `event_form.html`), recorded as a note in this phase directory like
  `38-OVERRIDE-COMPARISON.md`. An upstream change an override now hides is fixed in this phase.
- **D-12:** **A brand-new Python 3.11 environment proves the floors**: it installs the dev extras from
  the merged tree, `pip show` reports tomtoolkit 3.2.2 or later, whitenoise 6.12.0 or later and ruff
  0.17.6 or later, and the full suite passes there (Phase 38 plan 38-03, carried).

### Python 3.14
- **D-13:** **Python 3.14 is tried locally before anything is pushed.** A throwaway 3.14 environment (uv
  can fetch the interpreter) installs the dev extras and runs the unit suite, so the public PR is not
  pushed red.
- **D-14:** **A 3.14 failure in FOMO's own code is fixed in code. A failure inside a package only this
  branch installs** (`timezonefinder` or its dependencies `h3`, `cffi`, `flatbuffers`; `tblib`;
  `graphifyy`) **stops the executor at a checkpoint** with the failure, the package and version, and the
  choices it can see. The developer chooses; nothing is pinned or dropped without that.

### Developer database and the cron line
- **D-15:** **The migration is tried on a scratch copy first, then run on the real database.** The trial
  uses a copy of `src/fomo_db.sqlite3` (through `FOMO_DATABASE_PATH`) in a separate throwaway
  environment, while the cron line keeps ticking on the old code. Only after the trial is checked is the
  real database backed up (`sqlite3` backup call plus `PRAGMA integrity_check`, as in Phase 38) and
  migrated, with `migrate --check` afterwards.
  — **Reversibility:** costly — undoing the real migrate means restoring the backup, which loses whatever
  the unattended runner wrote after the backup was taken.
- **D-16:** **After each migrate, every existing user's stored default target type is checked against
  `settings.TARGET_TYPE` (`NON_SIDEREAL`). A row left on `SIDEREAL` is set to `NON_SIDEREAL` and the plan
  summary records which rows were changed.** The trial's result is reported either way, because it shows
  whether 3.2.2's fix for TOMToolkit/tom_base#1753 covers this database.
- **D-17:** **The `run_unattended` cron line is paused in one short window.** One task pauses the line,
  upgrades the working environment (`devel_fomo311_venv`), backs up and migrates the real database, and
  restores the crontab byte for byte from a saved copy (Phase 38's recipe), aiming to miss one or two
  ticks. The task tells the developer when the pause starts and when it ends. If research finds that the
  merged tree cannot tick on tomtoolkit 3.1.0, the planner orders the tasks so the window also covers the
  time between the merge commit and the upgrade.

### PR #43 and the pushes
- **D-18:** **Phase 43's last plan re-snapshots `issue37-code-only` once the suite is green locally**
  (after D-12 and D-13), by Phase 38's D-11 recipe: a separate worktree, `git merge origin/main` into
  `issue37-code-only`, then one snapshot commit that sets the tree to the synced branch minus
  `.planning/`, pushed with a plain push after the developer approves. No force-push. The PR's CI must
  come back green; a failure there is fixed inside Phase 43 and pushed again with approval. PR #43 stays
  a draft.
  — **Reversibility:** costly — a pushed snapshot on a public PR branch can only be undone with a further
  commit or a force-push, which is ruled out.
- **D-19:** **PR #43's description gets a short v2.5 update.** The v2.4 sections stay. One short section
  says what v2.5 changed for an evaluator (calendar write access, the faster suite, portal timeouts, the
  gap-analysis site fix, the second sync with `main` and its floors), and the sentence "This PR stays a
  draft until v2.5's Phases 39-42 land" is replaced with one that is true. The text is kept as a file in
  this phase directory and the developer approves it before the live PR is edited.
- **D-20 [informational]:** **A second snapshot is pushed at the milestone close only if non-planning
  files changed after the first one.** That push happens after the re-verification phase, not in a
  Phase 43 plan.
- **D-21:** **The working branch `issue37-telescope-runs-calendar` is pushed at the same approval
  checkpoint as the snapshot**, with a plain push, planning files included as in its earlier pushes. It
  was 398 commits ahead of its copy on origin at discuss time.

### `main`'s deployment guide and the branch's runbook
- **D-22:** **The two are reconciled, with the deployment guide owning the host and the runbook owning the
  calendar.** `docs/deploy/gunicorn_systemd.rst` stays the page for getting FOMO running on a host
  (install, `src/fomo/local_settings.py`, the service, the log directory, cron) and gains a short section
  on the unattended cron line that links to the runbook. The runbook's "Setting it up on a fresh host"
  steps keep their tested form (`solsys_code/tests/test_runbook_fresh_host.py`: the shell gates and the
  12-line cap on step 1) and link back for the web-process side. A fact both pages need is stated once
  and referenced from the other.
- **D-23:** **There is one crontab example.** `deploy/cron/fomo.crontab.example` gains `main`'s monthly
  `refresh_obscodes` line, and in the same edit its `/var/lock/fomo` wording is brought in step with
  runbook step 1, which calls that directory unsafe after a reboot (an item the v2.5 milestone audit
  recorded). Documentation only, no code.
- **D-24:** **The reconciliation commits come after the merge commit, never inside it** (D-03). They edit
  `main`'s file `docs/deploy/gunicorn_systemd.rst`, so they reach `main` only through PR #43.
- **D-25:** **The branch is run once under gunicorn by hand, for the developer to look at.** From this
  checkout, gunicorn is started with `deploy/gunicorn.conf.py` on a port other than 6729, with
  `DEBUG=False` and collected static files. The developer looks at the calendar and campaign pages, the
  target list and the new front page with their styles and scripts loading. Nothing is installed as a
  service, and the development `local_settings.py` is not left with `DEBUG = False` afterwards.
- **D-26:** **`deploy/install_service.sh` and `deploy/refresh_obscodes.sh` are never run from this
  checkout in this phase.** This machine already runs `fomo.service` (gunicorn on port 6729) from the
  other checkout, `~/git/fomo_fresh`. `install_service.sh` would rewrite that same unit file;
  `refresh_obscodes.sh` reloads that service and replaces the `~/.cache/sorcha/ObsCodes.json` both
  checkouts share.

### Process steps and multi-rule decisions
- **D-27 [informational]:** **Phase 43 is the sync only and ends with its own verification. A separate
  phase after it re-runs the stale reports.** That phase covers the v2.5 reports and the five archived
  v2.4 reports (34, 35, 36, 37, 37.1), all as delta re-runs under Phase 42.1's D-23 rule, reusing
  Phase 42's packets, verifier brief and `42-check.sh`.
- **D-28 [informational]:** **The roadmap is put right before Phase 43 is planned**: the re-verification
  phase is added with `/gsd-phase`, and the two v2.5 locked constraints that are no longer true are
  reworded ("Re-verification is the last phase" now points at the new phase; "Match `main`'s floors"
  names the floors in D-06). The orchestrator does this straight after this discussion.
- **D-29 [informational]:** **There is no fixed rule for a `main` commit that lands after Phase 43's
  merge.** One check of `origin/main` against the merged hash is made at the start of the re-verification
  phase, before its freeze. It reports what landed (commits and files) and waits for the developer's
  choice to top up or go on. After the freeze it is not asked again.
- **D-30:** **Phase 43 records which of its commits are tool-only and which hold hand edits**, in a form
  the re-verification phase can read without re-deriving it (for example a short ledger in this phase
  directory listing each commit hash, its kind and the command that produced it), together with the
  merged `main` hash.

### Claude's Discretion
- **Requirement IDs.** Phase 43's requirements are minted at planning as SYNC-09 onward, the way
  FIX-16 to FIX-19 were for Phase 42.1, and added to `.planning/REQUIREMENTS.md` with its traceability
  rows.
- **Order of the follow-up commits** after the merge (floors, environment, tool-only rewrite, hand lint
  fixes, CI and hooks, CLAUDE.md, suite fixes, docs reconciliation, PR), as long as D-03 and D-07 hold.
- **How the hand-run of gunicorn gets `DEBUG=False`**, which port it uses and which database it reads,
  as long as D-25 and D-26 hold and the developer database is not written by it.
- **How long the backup, the scratch copy and the throwaway environments are kept.** Phase 38 kept its
  fresh environment for `/gsd-verify-work`; the same is fine.
- **Codebase maps and `docs/installation.rst`** are brought in step alongside CLAUDE.md, as plan 38-02
  did. `main`'s installation page says `whitenoise>=6.6` while its `pyproject.toml` says `>=6.12.0`;
  leave `main`'s wording unless the page is being edited anyway.
- **Which CI jobs count for D-18's "green"**: all of the PR's checks (the three unit-test jobs, the
  functional tests, pre-commit and the docs build).

### Deferred Ideas (OUT OF SCOPE)
- **Re-running the stale verification reports** — the phase after this one (D-27, D-29).
- **A third sync with `main`** — no rule; the developer decides at the check in D-29.
- **Healthcheck alert email for reads that recover** — found during this discussion: 18 of 87 unattended
  ticks on 2026-12-20 exited 1 at `status_refresh`, each a slow LCO read that succeeded on re-check, since
  Phase 42.1's portal timeouts landed. Recorded as
  `.planning/todos/pending/2026-12-21-a-slow-lco-read-that-recovers-on-re-check-still-fails-the-tick.md`.
  Not part of the sync.
- **Phase 34's open human item** — on 2026-12-21 the developer watched request 4483480 (112P) go `[Q]` →
  `[S]` → `[O]` with only the runner acting, and decided it is equivalent to the record the item names
  (4463881, which was only an example). The evidence is saved in
  `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-HUMAN-ITEM-1-EVIDENCE-4483480.md`.
  The re-verification phase's re-run of the Phase 34 report records the result there and in
  `.planning/MILESTONES.md`.
- **A check of which pages the developer inspects by eye after the upgrade** — not discussed as its own
  area; folded into D-25's hand-run.
- **Other items in the v2.5 milestone audit's tech-debt list** — only the crontab-example wording (D-23)
  and the `CLAUDE.md` `local_settings.py` path (D-04) are taken here.

### Reviewed Todos (not folded)
- "Bound a whole unattended tick with a wall-clock limit" (2026-12-17) — matched only on the word
  "phase"; unattended-runner work, not the sync.
- "Match gap-analysis claims to the dome when the enclosure is stored" (2026-12-17) — matched only on the
  word "phase"; gap-analysis work, not the sync.
</user_constraints>

<phase_requirements>
## Phase Requirements

SYNC-09 to SYNC-25, written into `.planning/REQUIREMENTS.md` on 2026-12-20 from the draft in section "Proposed Requirements (SYNC-09 onward)" below. Where the two differ in wording, `REQUIREMENTS.md` governs.
</phase_requirements>

## Project Constraints (from CLAUDE.md)

Directives that bind the plans [VERIFIED: /home/tlister/git/fomo_devel/CLAUDE.md read this session]:

- `python manage.py ...` is the only entry point (never `./manage.py`); the Django test runner is the only test runner; whole-suite runs always pass `--exclude-tag ephemeris_segfault`. Do not reintroduce pytest.
- Lint and format run through `pre-commit run ruff --all-files` / `pre-commit run ruff-format --all-files` (an unpinned `ruff` on PATH can disagree with the enforced rev). Single quotes, 120 columns.
- `django-test` hook = `--exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel` under `coverage`; `@tag('migration')` on any new MigrationExecutor test.
- The repo is generated from the LINCC template; the CI and hook divergences listed in CLAUDE.md Conventions must survive (that list is exactly what D-09 reads against).
- Verify the checked-out branch (`git branch --show-current`) before any branch-implicit git command (`merge`, `reset`, `commit --amend` ...).
- Target fixtures use `NonSiderealTargetFactory`, never `SiderealTargetFactory`.
- Planning docs use plain English ("create or update", never "upsert"; "model", never "shape").
- Paired docs are part of the deliverable: a plan that changes the *behavior* of a mapped module must list the paired notebook / runbook page in `files_modified`. A pure automatic rewrite is not a behavior change (CONTEXT "Established Patterns"). Phase 43's own doc edits (D-22, D-23) are edits *of* the runbook and so are their own paired artifact.
- Before any edit, work starts through a GSD command (executor plans satisfy this).

## Summary

The merge itself is small and now fully rehearsed. `git merge-tree --write-tree --name-only HEAD origin/main` still predicts exactly four conflicts (`CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py`) and `origin/main` is still `e232274e` on GitHub. A trial merge in a scratch clone, resolved as D-04 says, gives a tree on which `check` passes, `validate-pyproject` and the workflow checker pass, and the full unit suite (2708 tests on Python 3.11 with tomtoolkit 3.2.2, and on Python 3.14) is green **after two small hand fixes**. The two failures found are the whole "suite fixes" plan: (1) `solsys_code/solsys_code_observatory/tests/test_utils.py:158-159` uses `timezone.utc` after `main` replaced the `timezone` import with `UTC` in the same file (a meaning-level merge fault no conflict marker shows; ruff reports it as F821), and (2) `EventFormHeaderMatchesUpstreamTest.test_body_diff_matches_pinned_snapshot` is pinned to tomtoolkit `3.1.0` while upstream's `event_form.html` is byte-identical in 3.2.2 (the fix is a version bump of the pin, a renamed snapshot file and a regenerated hash line, plus one hard-coded `'tomtoolkit 3.1.0'` string in a sibling test). Nothing needed `numpy 2.4`: tomtoolkit 3.2.2 requires `numpy>1.24,<2.2`, so every fresh environment resolves numpy 2.1.3 (this contradicts CONTEXT's "a fresh environment will resolve numpy 2.4 or later").

The riskiest facts for ordering are about *commits and environments*, not code. (a) Until the working environment is upgraded, the merged tree runs management commands on tomtoolkit 3.1.0 (`manage.py check`, `run_unattended --dry-run` and the real `reconcile` and `project_sweep` steps all exit 0 on a copy of the developer database) but every web path and the whole `django-test` hook crash with `ModuleNotFoundError: No module named 'whitenoise'`; the mirror gap (new environment, old database) lets ticks run but breaks every `User.save()` (`no such table: tom_common_preferences`), so login and `/targets/` fail. (b) The ruff 0.17.6 rewrite is 43 files (871 `UP017` rewrites plus tidy-up, then a 2-file format follow-on that is *not* a style change); three findings are not auto-fixable (two F821 in a test, one new SIM102 in the notebook guard test) and make the `ruff` hook exit 1 even as it rewrites, so the two hand fixes in disjoint files must be committed *before* the tool-only commits, while the pin fix (in `test_calendar_template.py`, one of the 43 rewritten files) must come *after* them. (c) The `django-test` hook cannot be green on any commit before the pin fix lands, so those commits use `SKIP=django-test` (the ledger records why).

**Primary recommendation:** Merge with the four resolutions in section 1, then commit in this order: merge (`SKIP=django-test,ruff,ruff-format`), floors/CI/hook files (clean-merge files need no edit; only CLAUDE.md and wording), upgrade the environment inside the one cron-pause window (pause, wait on the cron flock, `pip install -e '.[dev,deploy]'`, backup, `migrate`, restore the crontab), hand-fix the two unfixable findings, tool-only `pre-commit run ruff --all-files` commit, tool-only `pre-commit run ruff-format --all-files` commit, then the tomtoolkit pin fix, docs and PR work.

## Differences from CONTEXT.md / the orchestrator notes (CONTEXT wins; listed so the planner is not surprised)

| # | CONTEXT / notes say | Measured | Evidence |
|---|---|---|---|
| 1 | A fresh environment resolves numpy 2.4 or later; D-10 names "numpy 2.4" breakage | numpy 2.1.3 on 3.11, 3.12 and 3.14: tomtoolkit 3.2.2 declares `Requires-Dist: numpy (>1.24,<2.2)` | `[VERIFIED: /home/tlister/venv/fomo311_venv/lib/python3.11/site-packages/tomtoolkit-3.2.2.dist-info/METADATA:50]` quote: `Requires-Dist: numpy (>1.24,<2.2)`; `uv pip install` and `pip install --dry-run` on 3.11 and uv on 3.14 all chose 2.1.3 |
| 2 | tomtoolkit 3.2.x adds `tom_common` migrations 0007 to 0012 | 0007 to 0013, plus `tom_dataproducts` 0021 | `[VERIFIED: ls tom_common/migrations tom_dataproducts/migrations in fomo311_venv]`; `migrate --plan` below |
| 3 | `event_form.html` override is `src/templates/tom_calendar/event_form.html` (orchestrator note) | `src/templates/tom_calendar/partials/event_form.html` | `[VERIFIED: find src/templates -type f]` |
| 4 | 921 `UP017` findings in 47 Python files (13 not tests) plus 5 notebooks | 871 `UP017` in 43 Python files (10 not tests) under the pinned hook's file scope; the hook never sees notebooks | `[VERIFIED: ruff 0.17.6 --statistics over git ls-files '*.py' '*.pyi']` |
| 5 | D-09 lists `coverage erase` on the CI unit-test step | CI has `coverage combine` but no `coverage erase`; only the `django-test` hook has `coverage erase` | `[VERIFIED: merged .github/workflows/testing-and-coverage.yml lines 46-50]` |
| 6 | D-18: `git merge origin/main` into `issue37-code-only` | A real merge there conflicts in the same four files (`git merge-tree` prints them); Phase 38 used `git merge -s ours` then the snapshot commit replaces the tree | `[VERIFIED: git merge-tree --write-tree --name-only issue37-code-only origin/main]`; `[CITED: 38-04-PLAN.md assumption A3]` |
| 7 | Branch is 398 commits ahead of its origin copy | 400 ahead now | `[VERIFIED: git rev-list --left-right --count origin/issue37-telescope-runs-calendar...HEAD printed "0 400"]` |
| 8 | D-04: the `local_settings.py` line of CLAUDE.md is settled in the conflict | That line is **not** in a conflict hunk; it merges silently to `main`'s wording ("relative-imported"), which is untrue for this branch | `[VERIFIED: merged CLAUDE.md lines 123-124]`; needs a post-merge edit (Open Question 1) |

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Merge, conflict resolution, commit ledger | Repository (git history) | Planning docs (`43-COMMIT-LEDGER.md`) | The merge commit and every tool-only commit are facts in git; the ledger only indexes them |
| Dependency floors, ruff rev, `target-version` | Build config (`pyproject.toml`, `.pre-commit-config.yaml`) | CI workflows | One source per floor; CI installs from `pyproject.toml` |
| Unattended tick (`run_unattended`) | Cron process on this host (management command) | Developer database, LCO portal | Runs Django setup and the five steps in one process; never loads middleware or the URL handler |
| Web pages, static files (WhiteNoise) | Web process (gunicorn or runserver) | Collected static files (`STATIC_ROOT`) | Middleware is only imported by the request handler, so missing packages show up only here |
| Schema and per-user preference rows | Database (`src/fomo_db.sqlite3`) | tomtoolkit migrations (`tom_common` 0007 to 0013) | `Preferences.default_target_type` lives in `tom_common_preferences` |
| Lint, format, notebook guards | Pre-commit hooks (pinned envs) | CI `pre-commit-ci` job | Hook rev, not the PATH `ruff`, decides |
| Python 3.14 proof, fresh-env proof | Throwaway environments (outside the repo) | CI matrix (after the push) | Local trial before the public push (D-13) |
| Deployment procedure text | Docs (`docs/deploy/`, `docs/runbooks/`) | `deploy/cron/fomo.crontab.example` | D-22: deploy guide owns the host, runbook owns the calendar |
| PR #43 state | GitHub (head `issue37-code-only`) | Snapshot worktree | Only a push to the PR head runs CI on the branch's code |

## Standard Stack

### Core (the tree after the sync; versions measured on fresh installs today)
| Library | Version resolved | Purpose | Evidence |
|---------|------------------|---------|----------|
| Python | 3.11 floor; CI 3.11, 3.12, 3.14 | runtime | `[VERIFIED: merged pyproject.toml line 19]` quote `requires-python = ">=3.11"`; matrix `python-version: ['3.11', '3.12', '3.14']` |
| tomtoolkit | 3.2.2 | TOM framework | `[VERIFIED: uv pip show in /…/research43/envs/py311 and envs/py314; pip dry-run report]` |
| Django | 5.2.20 (fresh), 5.2.20 after in-place upgrade | web framework | same |
| numpy | 2.1.3 (capped `<2.2` by tomtoolkit) | arrays | METADATA line 50 above |
| whitenoise | 6.12.0 | static files when `DEBUG=False` | same |
| gunicorn | 27.0.1 (`deploy` extra) | WSGI server | same |
| ruff | 0.17.8 in fresh envs; the **hook** pins 0.17.6 | lint, format | `[VERIFIED: ~/.cache/pre-commit/repozv2noca6/py_env-python3.11/bin/ruff --version]` prints `ruff 0.17.6` |
| timezonefinder | 9.0.0 on 3.11, 3.12, 3.14 | branch-only (D-06) | see item 7 |
| sorcha / astropy | 1.2.1 / 7.2.4 fresh; stay 1.1.1 / 7.2.0 on an in-place upgrade | ephemeris | `[VERIFIED: install_inplace_upgrade.log delta, scratch dir]` |

### Supporting / alternatives
No new library is chosen in this phase: D-06 fixes the floors, D-08 forbids growing the ignore list, D-10 forbids skipping. "Alternatives considered": none to research (locked).

**Installation (what the plans run):**
```bash
# working environment, inside the cron-pause window (D-17); run from the real checkout
pip install -e '.[dev,deploy]'      # [VERIFIED on a scratch copy of the environment: see item 4]
# fresh-environment proof (D-12)
python3.11 -m venv /home/tlister/venv/fomo_phase43_fresh && /home/tlister/venv/fomo_phase43_fresh/bin/pip install -e '.[dev]'
# Python 3.14 trial (D-13)
uv venv --python 3.14 <dir> && uv pip install --python <dir>/bin/python -e '.[dev]'
```
**Version verification:** every version above came from an install or dry run today (2026-12-20), not from training data. Fresh-resolve differences between installers: `uv pip install`, `uv pip compile --python-version 3.12/3.14` and `pip 22.3.1 install --dry-run --report` (3.11) agree on tomtoolkit 3.2.2, numpy 2.1.3, timezonefinder 9.0.0, Django 5.2.20. One `uv pip compile --python-version 3.11` run printed `tomtoolkit==3.3.0a0` and `numpy==2.4.6` (a pre-release chosen by backtracking); no install did. See Open Question 4.

## Package Legitimacy Audit

No package is new to the project: `whitenoise` and `gunicorn` are `main`'s own floors (both already installed in `main`'s deployed environment `fomo311_venv`), and `timezonefinder`, `tblib`, `graphifyy` are already on the branch. The seam was run anyway:

| Package | Registry | Latest published | Source repo | Verdict | Disposition |
|---------|----------|------------------|-------------|---------|-------------|
| whitenoise | PyPI | 2026-02-27 | none listed | SUS (`unknown-downloads`, `no-repository`) | Approved: `main` floor (D-06); in production use |
| gunicorn | PyPI | 2026-11-12 | gunicorn.org | SUS (`unknown-downloads`) | Approved: `main` floor, `deploy` extra |
| tomtoolkit | PyPI | 2026-12-15 | none listed | SUS (`too-new`, `unknown-downloads`, `no-repository`) | Approved: locked floor 3.2.2 (D-06) |
| timezonefinder, tblib, graphifyy | PyPI | various | various | SUS (`unknown-downloads`, ...) | Approved: already on the branch |
| ruff, factory-boy | PyPI | various | listed | SUS (`unknown-downloads`) | Approved: `main` floors |

`[VERIFIED: gsd-tools query package-legitimacy check --ecosystem pypi ...]` every verdict is `SUS` only because the seam's PyPI lookup returned `weeklyDownloads: null` for all eight packages (including long-established ones) and "too-new" reflects each project's latest release date. This is a seam limitation, not a signal about the packages; none is `SLOP`. The planner needs no new `checkpoint:human-verify` beyond the developer checkpoints D-02/D-17 already require. `[INFERRED]`

## Answers to the five "Questions for the researcher" (CONTEXT.md)

### Q-A. What else tomtoolkit 3.1.0 to 3.2.2 changes that the branch touches
Method: `diff -rq` of `devel_fomo311_venv/lib/python3.11/site-packages/<pkg>` (3.1.0) against `fomo311_venv/...` (3.2.2) for every `tom_*` package, then `diff -u` on each differing file. `[VERIFIED: commands run this session; METADATA Requires-Dist diff]`

- `tom_calendar`: **only `tests.py` differs** (adds a `setUpModule` that patches `tom_calendar.views.MoonPhase.from_date`). Views, urls, forms, models, migrations and all templates are byte-identical, so the three overrides (`solsys_code/calendar_urls.py` vs `tom_calendar/urls.py`; `src/templates/tom_calendar/partials/calendar.html`; `src/templates/tom_calendar/partials/event_form.html`) hide nothing new. Also byte-identical to 3.1.0: `tom_common/templates/tom_common/index.html` and `tom_targets/templates/tom_targets/partials/module_buttons.html`, the other two shadowed templates. Details in item 3.
- `tom_targets`: new `column_utils.py`; `tables.py` (`TargetTable.__init__(visible_columns=...)`, new `observations` and `saved_data` columns, `Meta.fields` now built from `target_columns()`); `views.py` (`TargetListView.get_queryset` now ends with `qs.filter(type=self.get_active_target_type())`, `get_table` passes `visible_columns`, `post()` saves column choices, session-remembered page per type); new `TargetTabView` and URL `targets:tab`; `target_detail.html` lazy-loads each tab through htmx; `targets_extras.get_target_list_columns` removed (moved to `column_utils`). The branch imports none of the moved names `[VERIFIED: git grep over solsys_code and src for get_target_list_columns, TARGET_LIST_COLUMNS, TargetTable... shows only solsys_code/tables.py and scout_views.py/filters.py subclassing TargetTable/TargetListView/TargetFilterSet]`.
- `tom_common`: new `Preferences` model, `UserPreferencesUpdateView` at `users/profile/preferences/` (URL name `user-preferences-update`), a `post_save` signal that now also calls `Preferences.objects.get_or_create(user=instance)`, `PreferencesInline` in the admin, `base.html` loads Plotly from `https://cdn.plot.ly/plotly-<ver>.min.js` through a new `{% plotly_js_url %}` tag, and `tom_base/settings.py` replaces `TARGET_LIST_COLUMNS` by `SIDEREAL_DEFAULT_COLUMNS` / `NONSIDEREAL_DEFAULT_COLUMNS` and the test runner name (FOMO uses `tom_common.default_settings`, which is byte-identical in both versions, and sets no `TEST_RUNNER`).
- Settings, context processors, middleware, `INSTALLED_APPS`: **no new required setting.** `cmp tom_common/default_settings.py` between the two venvs printed nothing (identical). Optional new settings `SIDEREAL_DEFAULT_COLUMNS` / `NONSIDEREAL_DEFAULT_COLUMNS` have in-code defaults (`tom_targets/column_utils.py`, `NONSIDEREAL_DEFAULT_COLUMNS = [` then `"name", "observations", "saved_data", "eccentricity", "semimajor_axis", "inclination"`), so FOMO's target list now defaults to those columns instead of 3.1.0's `["name", "type", "observations", "saved_data"]`. A visible change for the D-25 hand-run, not a fault.
- App-config hooks: `tom_common.apps` adds the `preferences_data` partial to the profile page; `tom_dataservices` registers `BabamulDataService`; neither touches FOMO's `target_detail_buttons`, `nav_items` or `data_services` hooks (`solsys_code/apps.py` lines 77-110 read this session).
- New migrations: `tom_common` 0007 to 0013 and `tom_dataproducts` 0021 (item 3 lists each). No new migration in `tom_targets`, `tom_observations`, `tom_calendar`, `tom_dataservices`.
- Other: `tom_targets.merge.target_merge` is now `@transaction.atomic`; `tom_dataproducts.models` drops `ReducedDatumQuerySet`/`ReducedDatumManager`; plotly calls pass `include_plotlyjs=False`. FOMO references none of these.

### Q-B. Can the merged tree run `run_unattended` on tomtoolkit 3.1.0 before the environment is upgraded?
**Yes for the cron tick, no for anything served by a web process.** See item 4 for the commands, outputs and the mirror case.

### Q-C. Do the pinned ruff hooks rewrite `.ipynb` sources?
**No.** `.pre-commit-config.yaml` (branch, read this session): the `ruff` hook has `types_or: [ python, pyi ]` (notebooks are not in its scope) and `ruff-format` has `types_or: [ python, pyi, jupyter ]`. Running the hook's exact command `ruff format --force-exclude --check` over the 10 tracked notebooks that ruff does not exclude printed `10 files already formatted` with ruff 0.17.6, so format changes nothing in them; `docs/notebooks/ESO_How_to_download_data.ipynb` is skipped by `--force-exclude` because of the branch's `[tool.ruff] exclude`. The `jupyter-nb-clear-output` hook (`files: \.ipynb$`, `exclude: ^docs/notebooks/pre_executed`) therefore sees no notebook in a tool-only commit; the `pre-executed-nb-never-execute` hook passed unchanged. (If someone ran `ruff check` over notebooks by hand they would find 39 `UP017` plus 36 other findings in them; no hook does.) Nothing needs re-execution. Details in item 5.

### Q-D. Which `timezonefinder` release does each Python version resolve?
**9.0.0 on 3.11, 3.12 and 3.14** (with `timezonefinder-data 3.2026.4`). 9.1.0 and 9.2.0 declare `numpy>=2.2`, which tomtoolkit 3.2.2's `numpy<2.2` rules out: `uv pip compile --python-version 3.14 -v` printed `Adding transitive dependency for timezonefinder==9.2.0: numpy>=2.2`, `... 9.1.0: numpy>=2.2`, `... 9.0.0: numpy>=2`. So the 3.11 job does **not** run an older release than the 3.12 and 3.14 jobs, and the "9.1.0 needs Python 3.12" changelog line is moot while the numpy cap stands. `[VERIFIED]`

### Q-E. Do `check_unattended` or its tests compare against `deploy/cron/fomo.crontab.example`?
**Yes, two tests read it.** `solsys_code/tests/test_check_unattended.py` lines 626-640 and 685-710: `test_committed_template_lock_held_exit_is_normalized_to_zero` and `test_line_matches_the_committed_template_token_for_token` take the **first line of the template that starts with `_TEMPLATE_SCHEDULE_PREFIX`** (`'*/15'`) and run its shell tail in a real shell / compare tokens. Safe edits for D-23: comment lines, and an added `23 5 1 * * .../refresh_obscodes.sh ...` line (it starts with `23`, not `*/15`). Unsafe: moving or altering the `*/15` line's tokens `-n`, `-E 99`, `.cron.lock`, `>>`, `2>&1`, `rc=$?`, `[ $rc -eq 99 ]`, `lock held`, `rc=0`, `; }`, `exit $rc`, or adding a second line starting `*/15` above it. The path `/var/lock/fomo/` inside that line is **not** compared (only `.cron.lock`), so the wording around it can change freely. `[VERIFIED: sed -n 615,730p test_check_unattended.py; grep _TEMPLATE_SCHEDULE_PREFIX]`

## Findings for the planner (numbered as in the orchestrator's list)

All "trial" results come from a scratch clone at `/home/tlister/.claude/jobs/98661793/tmp/research43/clone` (a `git clone --no-hardlinks` of the real repo, `origin` remote removed, merge of `origin/main` done there, **a trial and not the phase's merge**). The real checkout was only read; its HEAD is still `92d53386948cb46008573bafe08d11865816a46f` on `issue37-telescope-runs-calendar`, status unchanged.

### 1. The four conflicts, hunk by hunk

Confirmed: `git merge-tree --write-tree --name-only HEAD origin/main` printed tree `8bfa836247242305bab50585e44483db35359b3e` and exactly `CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py`; the real trial `git merge --no-commit` in the scratch clone reported the same four `UU` files. Merge base `a910c178be2e6e8063f8a262b51934ca05cdbb01`. `[VERIFIED]`

**`pyproject.toml`** (three hunks; everything else, including `requires-python = ">=3.11"`, `"tomtoolkit>=3.2.2", # not 3.2.1: ...`, the `deploy` extra, `factory_boy >=3.3.3,<3.4`, `setuptools>=84.2.1`, `setuptools_scm>=10.3.4` and the branch's `tblib` line, merges cleanly):
1. Dependencies list. HEAD side `"timezonefinder>=6.0",`; main side `"whitenoise>=6.12.0", # Serves collected static files when DEBUG=False (no separate web server needed)`. **Keep both**, in that order (`sorcha`, `timezonefinder`, `whitenoise`).
2. `dev` extra. HEAD side `"ruff>=0.16", # Static linting/formatting; keep the floor in step with the ruff-pre-commit rev in .pre-commit-config.yaml` then `"graphifyy", # (not a typo) queryable knowledge graph builder for AI tools`; main side `"ruff>=0.17.6", # Static linting/formatting; keep the floor ...`. Resolved lines, in order: main's `ruff>=0.17.6` line, then the branch's `graphifyy` line (the `tblib` line above them is already common).
3. `[tool.ruff]`. HEAD side `target-version = "py310"` plus a multi-line `exclude` (`".planning"`, `".planning/**"`, `"solsys_code/**/migrations/*.py"`, `"docs/notebooks/ESO_How_to_download_data.ipynb"`); main side `target-version = "py311"` and the one-line `exclude = ["solsys_code/**/migrations/*.py", ]`. Resolved: `target-version = "py311"` followed by the HEAD side's multi-line `exclude`.
`[tool.coverage.run]` with `concurrency = ["multiprocessing", "thread"]` and `parallel = true` is outside every hunk and survives. Trial result: `validate-pyproject` hook Passed on the resolved file. `[VERIFIED: pre-commit run --all-files in the scratch clone]`

**`solsys_code/views.py`** (one hunk, lines 8-12 of the conflicted file): HEAD `from datetime import date, timedelta, timezone`; main `from datetime import UTC`. Resolved: `from datetime import UTC, date, timedelta` (isort order, constants first). `timezone` must be dropped: after the merge the only `timezone` names left in the file are `dj_timezone` and comments (grep of the merged file), so keeping it would be an F401. `date` and `timedelta` are still used (`date(year, month, 1)`, `timedelta(hours=utc_offset)`). `datetime.UTC is datetime.timezone.utc` prints `True` on 3.11, so the replacement changes no behavior. `[VERIFIED]`

**`src/fomo/settings.py`** (one hunk, conflicted-file lines 449-484): HEAD side is the whole `try: from fomo.local_settings import *  # noqa` / `except ImportError as exc:` with the `if exc.name != 'fomo.local_settings': raise` guard, the explanatory comments, and the `LCO_API_KEY` fold into `FACILITIES` (`setdefault`, `del _facility`); main side is the three lines `from .local_settings import *  # noqa` / `except ImportError:` / `pass`. Resolved: **the entire HEAD side, main's three lines dropped.** The WhiteNoise lines are *not* in a hunk and merge cleanly: `_after_security = TOMTOOLKIT_MIDDLEWARE.index('django.middleware.security.SecurityMiddleware') + 1  # noqa: F405` (merged line 55), the middleware list rebuilt around `['whitenoise.middleware.WhiteNoiseMiddleware']`, and `WHITENOISE_ROOT = os.path.join(BASE_DIR, 'root_files')` (line 165). The test-only cache and hasher block (`if len(sys.argv) > 1 and sys.argv[1] == 'test':`, line 218) is above the hunk and untouched. A second reason beyond 38-REVIEW WR-02 to keep the HEAD side: `solsys_code/tests/test_settings_api_key_fold.py` line 55 slices the file from the exact anchor `_FOLD_TAIL_ANCHOR = 'try:\n    from fomo.local_settings import *'`, so main's relative import would also fail that test. `[VERIFIED]`

**`CLAUDE.md`** (two hunks, conflicted-file lines 133-144 and 149-162):
1. "pre-commit blocks direct commits..." bullet. HEAD side is the branch's long version (clear-output exception for `docs/notebooks/pre_executed/`, never-execute check, ruff and ruff-format, the three excluded tags, parallel with combined coverage, "about 80 seconds", ends `CI (`.github/workflows/`) tests Python 3.10–3.12.`); main side is the short older sentence ending `CI (`.github/workflows/`) tests Python 3.11–3.14.` Resolved: the HEAD side with only its range changed to `3.11–3.14`.
2. The "template ... deliberate local divergences" bullet. HEAD side ends the sentence `divergences, as are the --exclude-tag ephemeris_segfault ... and the pre-executed-notebook hook path docs/notebooks/pre_executed/. Answer custom_install: custom, never retrofit (which strips the ruff config).`; main side is `divergences. So are the CI hardening changes, which must also survive a copier update: job and install-step timeout-minutes, no sudo apt-get update outside the docs build's pandoc step, and the ~/.cache/sorcha cache plus "Seed MPC observatory codes" step (from solsys_code/tests/data/ObsCodes.json.gz) in every job that imports solsys_code.ephem_utils (including build-documentation.yml, whose scout notebook imports it via fomo.urls), plus a timeout-minutes on its Build docs step. Answer custom_install: custom ...`. Resolved: the HEAD sentence up to `hook path `docs/notebooks/pre_executed/``, then `; so are the CI hardening changes, which must also survive a `copier update`:` followed by main's list, then the shared `Answer `custom_install: custom`, never `retrofit` (which strips the ruff config).` Rewrap by hand (my scratch resolution left a missing space before `Answer`).
Not a hunk but D-04 names it: the `local_settings.py` bullet (merged line 123-124) merges silently to main's text `production overrides belong in `src/fomo/local_settings.py` (gitignored; relative-imported at the end of `settings.py`, so it must sit next to it — a copy anywhere else is silently ignored)`. For this branch that is false (absolute `fomo.local_settings` import). It needs its own edit (Open Question 1).

### 2. Files that merge cleanly but still need reading
`git diff HEAD^1 HEAD` in the scratch merge (what the merge brings into the branch's tree for these files) `[VERIFIED]`:

| File | What merged | Branch divergences (CLAUDE.md list) |
|---|---|---|
| `.pre-commit-config.yaml` | only `rev: v0.16.9` to `rev: v0.17.6` on both ruff hooks | all kept: `django-test` hook with `--exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel`, `coverage erase`/`combine`, `jupyter-nb-clear-output` `exclude: ^docs/notebooks/pre_executed`, `pre-executed-nb-never-execute` |
| `testing-and-coverage.yml` | job `timeout-minutes: 30`, matrix `['3.11', '3.12', '3.14']`, "Seed MPC observatory codes" step, install-step `timeout-minutes: 10`, `sudo apt-get update` removed, functional job `timeout-minutes: 20` + seed step + playwright install timeout | **kept**: `coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` then `coverage combine` then `coverage xml`. **Not doubled, not lost.** (There never was a `coverage erase` in CI; CLAUDE.md says there is: Open Question 6) |
| `smoke-test.yml` | timeouts, matrix `3.11/3.12/3.14`, cache + seed steps, `sudo apt-get update` removed | **kept serial**: `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault` |
| `build-documentation.yml` | `timeout-minutes: 15`, SPICE cache + seed step, `sudo apt-get update` moved to the pandoc step, `Build docs` `timeout-minutes: 8` | none of the branch's divergences live here; takes main's file as is |
| `pre-commit-ci.yml` | `timeout-minutes: 15`, `sudo apt-get update` removed, `pre-commit-ci/lite-action@v1.2.0` | none; note it runs `pre-commit run --all-files` with `SKIP: "check-lincc-frameworks-template-version,no-commit-to-branch,check-added-large-files,validate-pyproject,django-test"`, so the pushed tree must be ruff-clean at 0.17.6 |
| `.gitignore` | adds `src/_static/` at line 69 | the branch already has `src/_static/` at line 177 (`git check-ignore -v src/_static/x` prints `.gitignore:177`); harmless duplicate |
| `docs/index.rst` | text "a guide to deploying a long-running instance"; toctree entry `Deployment <deploy/deploy>` between Installation and Scout | `Runbooks <runbooks/telescope_runs_calendar>` moves from line 25 to line 26, so CLAUDE.md's `docs/index.rst:24` (already stale) should read `:26` |
| `docs/installation.rst` | python 3.11, `whitenoise>=6.6`, `gunicorn>=23`, a pointer to `deploy/deploy` | still says `tomtoolkit>=3.1.0` (line 17); the branch's `local-settings` section (lines 84-117) is intact. Discretion: leave main's numbers unless the page is edited |
| `solsys_code/solsys_code_observatory/utils.py` | `timezone.utc` to `UTC` at two places | fine |
| `solsys_code/solsys_code_observatory/tests/test_utils.py` | `from datetime import UTC, datetime` replaces `datetime, timezone` | **BROKEN by the merge:** branch lines 158-159 still say `tzinfo=timezone.utc` (a test the branch added in commit `958aa8e4`), so `NameError: name 'timezone' is not defined` (failure 1 in item 8) |
| `solsys_code/forms.py`, `tables.py`, `ephem_utils.py`, `tests/test_scout_views.py` | main's `UTC`, the Origin-column `columns.show('origin')` fix, the numpy scalar fix, Scout list tests asking per type | clean; `tests/test_scout_views.py` passes in the trial |
| `README.md`, `docs/requirements.txt`, `deploy/`, `docs/deploy/`, front-page images and CSS, `solsys_code/tests/data/ObsCodes.json.gz` | added or changed by main | no conflict; `check-added-large-files` (500 kB) Passed (largest is `fomo-logo.png`, 141,941 bytes) |

A scan for other meaning-level faults of the same kind: with ruff 0.17.6 the only `F821` / `F401` after the merge are the two lines in `test_utils.py`. `[VERIFIED]`

### 3. tomtoolkit 3.1.0 to 3.2.2 from the two installed copies

Source: `/home/tlister/venv/devel_fomo311_venv/.../site-packages` (3.1.0) versus `/home/tlister/venv/fomo311_venv/.../site-packages` (3.2.2). Entry counts from `diff -rq -x __pycache__`: `tom_base` 2, `tom_calendar` 1, `tom_catalogs` 0, `tom_common` 21, `tom_dataproducts` 11, `tom_dataservices` 12, `tom_observations` 2, `tom_setup` 0, `tom_targets` 19, `tom_alerts` 0. `Requires-Dist` changes: `alerce>=2.4.0`, `django>=5.2.19`, `django-allauth[mfa]>=65.21.1` (3.11+; `>=65.19.7,<65.20` for older Pythons), `djangorestframework>=3.18.3`. `[VERIFIED]`

**`tom_calendar`:** only `tests.py` differs. Override comparison (the D-11 note, to be written as `43-OVERRIDE-COMPARISON.md`) therefore reads: all five shadowed files (`solsys_code/calendar_urls.py` vs `tom_calendar/urls.py`; `partials/calendar.html`; `partials/event_form.html`; `tom_common/index.html`; `tom_targets/partials/module_buttons.html`) are byte-identical between 3.1.0 and 3.2.2, so the Phase 38 comparison (`38-OVERRIDE-COMPARISON.md`, done against 3.0.1 and 3.1.0) carries over, with the one consequence in the next sentence. The only thing that "sees" the version is `EventFormHeaderMatchesUpstreamTest` (below). `find src/templates -type f` lists 27 files today (26 at Phase 38; the extra one is `tom_calendar/partials/campaign_chip.html`, which has no upstream counterpart). Four of them shadow an upstream path: `tom_calendar/partials/calendar.html`, `tom_calendar/partials/event_form.html`, `tom_common/index.html` and `tom_targets/partials/module_buttons.html`; the other 23 are FOMO-only. FOMO shadows no `tom_common/base.html`, `target_list.html` or target-table template, so the new tab/column machinery in `tom_targets` reaches FOMO only through `ScoutTargetTable` and `ScoutTargetListView`.

**Migrations (each read in full this session; `[VERIFIED: cat of each file]`):**
| Migration | What it does | Kind |
|---|---|---|
| `tom_common.0007_preferences` | `CreateModel Preferences` (`target_list_columns` JSONField null, `user` OneToOne) | schema |
| `0008_backfill_preferences` | `Preferences.objects.get_or_create(user_id=user.pk)` for every existing user | **data** |
| `0009_split_target_list_columns` | if a row's `target_list_columns` is a list, store `{'SIDEREAL': cols, 'NON_SIDEREAL': cols}` | **data** |
| `0010_preferences_default_target_type` | `AddField default_target_type`, `default='SIDEREAL'` (writes `SIDEREAL` into every existing row: the fault) | schema |
| `0011`, `0012_alter_preferences_default_target_type` | change the default to `'NON_SIDEREAL'`, then to the callable `tom_common.models.default_target_type` (reads `settings.TARGET_TYPE`) | schema (new rows only) |
| `0013_set_default_target_type` | for each `Preferences`: if `getattr(settings, 'TARGET_TYPE', 'SIDEREAL') != 'SIDEREAL' and preference.default_target_type == 'SIDEREAL'`, set it to `settings.TARGET_TYPE` and save | **data: this is the 3.2.2 fix for TOMToolkit/tom_base#1753** |
| `tom_dataproducts.0021_remove_spectroscopyreduceddatum_unique_spectroscopy_and_more` | drops and re-adds the `unique_spectroscopy` constraint (MD5 of cast flux) on `spectroscopyreduceddatum` | schema (SQLite table remake; FOMO stores no spectra) |

Issue #1753 (`gh issue view 1753 -R TOMToolkit/tom_base`, CLOSED 2026-12-11): "Upgrading to 3.2.1 sets existing users' default_target_type to SIDEREAL, ignoring TARGET_TYPE"; cause `0010` hard-codes `default='SIDEREAL'`, `0011`/`0012` are `AlterField`s that leave existing rows alone; 3.2.2 adds `0013`. `[VERIFIED: gh issue view]`

**What most likely breaks in the branch's own tests/templates (D-10), starting from `main` commit `f2acfb89`:** that commit changed `solsys_code/tables.py` (`ScoutTargetTable.__init__` now calls `self.columns.show('origin')` because `TargetTable.__init__` hides every column outside the user's column list) and `solsys_code/tests/test_scout_views.py` (asking per target type: `self._names(type=Target.SIDEREAL)`; list opens on `settings.TARGET_TYPE`); both merge cleanly. In the trial **no other test failed because of 3.2.2** except the event-form pin. Residual risk, `[INFERRED]` from the diffs and not exercised by the suite: any test or page that expects sidereal and non-sidereal targets in one list (none found by `git grep` for `targets:list`), pages that render `tom_common/base.html` offline (Plotly CDN), and the target-detail page, whose tabs now load by htmx (`targets:tab`); the Playwright functional tests (15) passed on 3.11 against the trial tree.

### 4. Can the merged tree tick on tomtoolkit 3.1.0? And the mirror gap

Scratch trials used `FOMO_DATABASE_PATH` pointed at `sqlite3 src/fomo_db.sqlite3 ".backup <scratch>"` copies, `PYTHONPATH=<scratch clone>/src` (see Pitfall 3 for why), the **read-only use** of `/home/tlister/venv/devel_fomo311_venv/bin/python` (3.1.0, no whitenoise), and the pure merge-commit tree. `[VERIFIED]`

| Run (merged tree, tomtoolkit 3.1.0, no whitenoise, copy of dev DB) | Result |
|---|---|
| `python manage.py check` | passes; one pre-existing warning `urls.W005 URL namespace 'calendar' isn't unique` |
| `python manage.py run_unattended --dry-run` | five `step ...: ok` lines, `exit=0` |
| `python manage.py run_unattended --step reconcile` | `step reconcile: ok | runs: 41, failed: 0`, exit 0 |
| `python manage.py run_unattended --step project_sweep` | `ok | failed: 0 | LCO: created: 0, updated: 0, unchanged: 834 ...`, exit 0 |
| Django test client `GET /` | `ModuleNotFoundError: No module named 'whitenoise'` |
| `from fomo.wsgi import application` | `ModuleNotFoundError: No module named 'whitenoise'` |
| the `django-test` hook command (`coverage run manage.py test ... --parallel`) | no test summary: `multiprocessing.pool.MaybeEncodingError: Error sending result: ... ModuleNotFoundError("No module named 'whitenoise'")`, `EXIT 1` after 18 s |

Why: `settings.py` only *names* `'whitenoise.middleware.WhiteNoiseMiddleware'` in `MIDDLEWARE`; Django imports middleware when the request handler is built (client, WSGI, runserver), never for a management command. `django.contrib.admin` system checks compare middleware names as strings. `[INFERRED from the table]` The three steps not exercised for real (`status_refresh`, `discovery`, `proposal_allocation`) call the LCO portal and need the API key; they run in the dry-run (skipped) and import the same modules; tomtoolkit's `tom_observations` package differs between versions only in a typo fix and plotly arguments, so `[INFERRED]` they behave as before.

**Plain answer for ordering:** the merge commit does **not** force a cron pause for the gap before the upgrade. What breaks in that gap is (a) the dev server on port 3200 (runserver autoreloads on the merge's file changes; the first request then 500s on the missing package; the developer restarts it after the upgrade, as CONTEXT already says), and (b) every commit's `django-test` hook, which crashes (see item 6). D-17's contingency ("if the merged tree cannot tick on 3.1.0") is **not triggered**.

**Mirror gap (new environment, old database), same copy of the dev DB with the 3.2.2 environment and the unmigrated schema:** `manage.py check`, `run_unattended --dry-run` and the two real steps all still exit 0 (the runner never saves a `User`). `GET /targets/` returns 500 and a Django test-client `force_login` raised `OperationalError: no such table: tom_common_preferences`, because tomtoolkit 3.2.2's `post_save` signal on `User` runs `Preferences.objects.get_or_create(user=instance)` (and login saves `last_login`). So between the pip upgrade and `migrate` nobody can log in and the target list is down, while ticks keep running. Both gaps are minutes long if the upgrade and the migrate are one task. `showmigrations` on the unmigrated copy listed `[ ] 0007_preferences` through `[ ] 0013_set_default_target_type` and `[ ] 0021_remove_spectroscopyreduceddatum_unique_spectroscopy_and_more`. The pause is still wanted for the **pip upgrade itself** (a tick imports packages while pip replaces them) and for the **backup and migrate** (a tick writes the database); wait for an in-flight tick with Phase 38's `flock -w` (item 10; the last real tick logged `duration=175s`).

**In-place upgrade preview** (a scratch venv rebuilt from `uv pip freeze` of `devel_fomo311_venv`, then `uv pip install -e '.[dev,deploy]'` from the trial tree): the only changes were `alerce 2.3.1 to 2.4.0`, `django 5.2.17 to 5.2.20`, `django-allauth 65.19.7 to 65.23.2`, `djangorestframework 3.18.0 to 3.18.3`, `ruff 0.16.10 to 0.17.8`, `tomtoolkit 3.1.0 to 3.2.2`, plus new `whitenoise 6.12.0` and `gunicorn 27.0.1`; `sorcha 1.1.1`, `astropy 7.2.0`, `timezonefinder 8.2.5`, `numpy 2.1.3` stay. On that upgraded scratch environment: `migrate` applied exactly the eight migrations, `migrate --check` exit 0, and the full unit suite is green (2708 tests, OK) once the two fixes of item 8 are in. So the in-place environment (not only a fresh one) is covered. `[VERIFIED]`

### 5. Ruff 0.17.6 on the merged tree (measured)

Method: the exact binary the hook uses (`~/.cache/pre-commit/repozv2noca6/py_env-python3.11/bin/ruff`, version 0.17.6; the cache already holds `v0.17.6`, so no network is needed), the exact commands `ruff check --force-exclude --fix` and `ruff format --force-exclude`, over `git ls-files '*.py' '*.pyi'` (182 files) of the resolved merge (`target-version = "py311"`, branch `exclude`). Then the same through `pre-commit run` in a scratch clone with `PRE_COMMIT_HOME` set to a scratch dir. `[VERIFIED]`

- **Lint, before fixing:** `--no-fix --statistics` printed 874 findings: 871 `UP017` (`datetime-timezone-utc`, `[*]` fixable), 2 `F821` (undefined name `timezone`), 1 `SIM102`. `--fix` on the un-hand-fixed tree printed `Found 958 errors (955 fixed, 3 remaining)` (958 counts a few intermediate findings the fixer clears, such as the now-unused `timezone` imports); **43 files rewritten (33 under `tests/`, 10 not)**, 913 insertions and 949 deletions. The 3 remaining are listed next. After the hand fixes the same command printed `Found 955 errors (955 fixed, 0 remaining)` and rewrote the same 43 files.
- Not auto-fixed (these become hand commits), full list:
  - `solsys_code/solsys_code_observatory/tests/test_utils.py:158:79: F821 Undefined name 'timezone'`
  - `solsys_code/solsys_code_observatory/tests/test_utils.py:159:81: F821 Undefined name 'timezone'`
  - `solsys_code/tests/test_pre_executed_notebooks.py:313:13: SIM102 Use a single 'if' statement instead of nested 'if' statements` (help text: "Combine `if` statements using `and`"; **new in ruff 0.17.x**: ruff 0.16.9 with the same merged config reports only the two F821 and the 871 UP017)
  The F821 fix is `timezone.utc` to `UTC` on both lines (the file already imports `UTC`); the SIM102 fix folds the inner `if any(...)` into the `elif` condition (`elif (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == 'shutil' and any(...)):` then the one `problems.append`). Both were applied in the scratch clone and the hooks passed with no rewrite. None is a behavior change; neither file is in CLAUDE.md's notebook map (`test_pre_executed_notebooks.py` is the notebook guard test, not a mapped module).
- Non-test modules the automatic rewrite touches (the 10): `solsys_code/allocation_projector.py` (12), `calendar_utils.py` (2), `campaign_reconciler.py` (2), `campaign_tally.py` (1), `campaign_utils.py` (5), `campaign_views.py` (2), `unattended.py` (6), `templatetags/calendar_display_extras.py` (1), `management/commands/backfill_lco_observations.py` (1), `management/commands/sync_gemini_observation_calendar.py` (1). Of these, CLAUDE.md's notebook map covers `allocation_projector.py`, `campaign_views.py`, `campaign_reconciler.py`, `unattended.py`, `backfill_lco_observations.py` and `sync_gemini_observation_calendar.py`. The rewrite is `datetime.UTC` for `timezone.utc`, the same object, so by the established pattern it is not a behavior change and does not trigger paired docs; no **hand** fix touches a mapped module, so D-08's "paired-docs rule applies to that plan" is not triggered by anything found. `[INFERRED]` from CONTEXT "Established Patterns"; the developer may still prefer to see it stated in the plan.
- **Format** (`ruff format --force-exclude`) after the lint fixes: 2 files reformatted (`solsys_code/tests/test_allocation_projector.py`, 48 lines changed; `solsys_code/tests/test_campaign_approval.py`, 8). They are follow-on from the fixes (a shorter `UTC` lets an argument list collapse onto one line), **not a 0.16.9-to-0.17.6 style change**: `ruff format --check` with 0.17.6 on the **un-fixed** merge tree printed `148 files already formatted`. The two files are among the 43 already rewritten by the lint commit.
- **Notebooks:** `ruff format --check` over the 10 non-excluded notebooks: `10 files already formatted`; the `ruff` hook does not read notebooks. No notebook source, output or metadata changes in tool-only commits; `jupyter-nb-clear-output` (it only matches staged `.ipynb` files outside `docs/notebooks/pre_executed`) and `pre-executed-nb-never-execute` Passed throughout, and `solsys_code/tests/test_pre_executed_notebooks.py` (the notebook guard, 38 tests per `42-BASELINE.md`) is green in the full suite. `[VERIFIED]`
- **Hook exit behavior** (matters for item 6): `pre-commit run ruff --all-files` on the merged tree printed `Failed - files were modified by this hook` with `Found 958 errors (955 fixed, 3 remaining)`; `ruff-format` printed `Failed - files were modified by this hook` / `2 files reformatted`. After the two hand fixes, `ruff` printed `Found 955 errors (955 fixed, 0 remaining)` and still **Failed** (it modified files), then **Passed** on the second run; `ruff-format` Failed once (modified) and Passed on re-run.

### 6. Commit ordering facts

Hooks, read from `.pre-commit-config.yaml` on both sides (they differ only by the two `rev:` lines, `git diff a910c178 origin/main -- .pre-commit-config.yaml`) `[VERIFIED]`:

| Hook id | Scope | `language` / other keys |
|---|---|---|
| `check-lincc-frameworks-template-version` | all files; prints "Your version (2.2.0) is older than the latest (2.3.5)" and passes | remote repo `lincc-frameworks/pre-commit-hooks` v0.2.2, needs network |
| `jupyter-nb-clear-output` | `files: \.ipynb$`, `exclude: ^docs/notebooks/pre_executed`, `stages: [pre-commit]` | `language: system`, entry `jupyter nbconvert --clear-output` |
| `no-commit-to-branch`, `check-added-large-files` (`--maxkb=500`) | all | remote `pre-commit-hooks` v4.4.0 |
| `validate-pyproject`, `check-github-workflows` | `pyproject.toml`, workflow files | remote |
| `ruff` (name "Lint code using ruff; sort and organize imports") | `types_or: [ python, pyi ]`, `args: ["--fix"]` | `rev: v0.17.6` after the merge; entry `ruff check --force-exclude` |
| `ruff-format` | `types_or: [ python, pyi, jupyter ]` | entry `ruff format --force-exclude` |
| `pre-executed-nb-never-execute` | `files: ^docs/notebooks/pre_executed/.*\.ipynb$` | remote |
| `django-test` | none (`pass_filenames: false`, `always_run: true`) | `language: system`; entry `bash -c "coverage erase && coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel && coverage combine -q && coverage html"` |

`language: system` hooks run in whatever `python`/`coverage`/`jupyter` the committing shell has on `PATH`: this session's shell has `/home/tlister/venv/devel_fomo311_venv/bin` first, i.e. the working environment. `[VERIFIED: env | grep PATH]`

What follows for ordering:

1. **The merge commit:** `SKIP=django-test,ruff,ruff-format git commit` (D-03). The other hooks run: in the scratch clone every hook except `ruff`, `ruff-format` and `django-test` Passed on the resolved tree (`Clear output...`, `Prevent main branch commits`, `Check for large files`, `Validate pyproject.toml`, `Validate GitHub Workflows`, `Check pre-executed notebooks`).
2. **`django-test` before the environment upgrade crashes on every commit** (the `MaybeEncodingError ... No module named 'whitenoise'` run in item 4, `EXIT 1`, no summary). So until `devel_fomo311_venv` has whitenoise, *every* commit, including `.planning`-only ones, needs `SKIP=django-test`.
3. **`django-test` after the upgrade** (3.2.2 + whitenoise in the working environment; measured here with the same command in a 3.11 environment on 32 cores): `Ran 2690 tests in 25.338s`, whole command 31 s (CLAUDE.md's "about 80 seconds" is the developer machine under `pre-commit`). It is red **only** because of the pin test (item 8, failure 2) until the pin fix lands.
4. **Hand fix first, then tool-only commits, then the pin fix.** The two unfixable findings sit in files that are *not* among the 43 the rewrite touches (`solsys_code_observatory/tests/test_utils.py`, `tests/test_pre_executed_notebooks.py`), so a hand commit of those two files passes `ruff` and `ruff-format` with no rewrite (verified: `pre-commit run --files <the two>` printed Passed/Passed). Committing it **before** the tool-only commits is what lets `pre-commit run ruff --all-files` end with 0 remaining; if the hand fix came after, the tool-only commit would have 3 unfixed findings and the hook exits 1 even while rewriting (item 5), and the developer would need `SKIP=ruff` on it, which is also acceptable but leaves the ledger saying "skipped the very hook the commit is named for".
   The pin fix edits `solsys_code/tests/test_calendar_template.py`, which **is** one of the 43 rewritten files (120 `UP017`). If it were committed before the tool-only commit, the `ruff` hook would rewrite the staged file during that hand commit (hook fails with "files were modified", and the re-staged commit then carries 120 tool rewrites inside a hand edit). So the pin fix must come **after** both tool-only commits.
5. **Does a tool-only commit pass the hooks?** Run `pre-commit run ruff --all-files` (exit 1 the first time: "files were modified"; 955 fixed, 0 remaining), `git add -u`, run it again (Passed), `git commit` (hooks run again on the 43 staged files: Passed). Then the same for `ruff-format` (2 files). Both commits need `SKIP=django-test` because the suite is red on the pin test at that point; the executor should run `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` by hand at each and put the result in the ledger. `[VERIFIED in scratch: the exact sequence hand fix, tool-only ruff, tool-only ruff-format, then pre-commit run --all-files: every hook Passed]`
6. **Verify a tool-only commit is pure:** `git diff --stat <parent> <commit>` must list only `.py` files (43 for the lint commit, 2 for the format commit), and re-running the commit's command on the parent's tree must give an identical tree. The cheap way to do the second check is a throwaway `git worktree add <scratch> <parent>`, run `pre-commit run ruff --all-files` there, `git add -u`, and compare `git write-tree` with `git rev-parse <commit>^{tree}`. `[INFERRED]` (the first half was measured: 43 files, 913 insertions, 949 deletions); the ledger should store the command and the file count.
7. **Hooks on later commits:** because `.pre-commit-config.yaml` carries `v0.17.6` and `py311` after the merge commit, any later hand commit that stages a Python file with an unfixed `UP017` gets rewritten by the hook. After the tool-only commits there are none left, so later hand commits are clean.

### 7. Fresh-environment and Python 3.14 pictures

| Package | 3.11 (installed with uv; `pip 22.3.1 --dry-run --report` agrees) | 3.12 (`uv pip compile --python-version 3.12` only; no 3.12 environment installed) | 3.14 (installed with uv) |
|---|---|---|---|
| tomtoolkit | 3.2.2 | 3.2.2 | 3.2.2 |
| Django | 5.2.20 | 5.2.20 | 5.2.20 |
| numpy | 2.1.3 | 2.1.3 | 2.1.3 (**built from source**; no cp314 wheel for 2.1.3) |
| timezonefinder (+ `timezonefinder-data`) | 9.0.0 (3.2026.4) | 9.0.0 | 9.0.0 (3.2026.4) |
| h3 | 4.5.1 | 4.5.1 | 4.5.1 (wheel) |
| cffi | 2.1.1 | 2.1.1 | 2.1.1 (wheel) |
| flatbuffers | 26.12.11 | 26.12.11 | 26.12.11 (pure Python wheel) |
| tblib | 3.2.2 | 3.2.2 | 3.2.2 (wheel) |
| graphifyy | 0.9.132 | 0.9.132 | 0.9.132 (wheel) |
| sorcha / assist / rebound | 1.2.1 / 1.2.3 / 4.6.0 | same | same (**assist and rebound built from source**) |
| pandas | 3.1.2 | 3.1.2 | 2.3.3 |
| ruff / whitenoise / gunicorn | 0.17.8 / 6.12.0 / 27.0.1 | same | same |

`[VERIFIED: uv pip show per environment; uv pip install --dry-run --only-binary :all: --python <3.14 env> for h3, cffi, flatbuffers, tblib, graphifyy and timezonefinder==9.0.0 each printed "Would install"; install log lines "Building/Built" list only fomo, assist, rebound, numpy on 3.14]`. So none of the four branch-only packages needs a compiler on 3.14; the source builds are `numpy 2.1.3`, `assist` and `rebound` (gcc 11.5 present; `Prepared 41 packages in 50.86s`). D-14's checkpoint is not triggered by anything found. How uv got the interpreter: `uv venv --python 3.14` downloaded `cpython-3.14.8` into `UV_PYTHON_INSTALL_DIR` (`uv python list` shows `cpython-3.14.8-linux-x86_64-gnu <download available>`). `uv 0.13.4`. One more fact: in a fresh 3.11 environment `ruff` resolves to 0.17.8, so D-12's "ruff 0.17.6 or later" is met while the hook still pins 0.17.6.

### 8. Trial run: exact failures and causes

Environments (all under the scratch directory, none touched the two named environments): `envs/py311` (fresh, uv), `envs/py314` (fresh, uv, CPython 3.14.8), `envs/inplace311` (the `devel_fomo311_venv` package set rebuilt from `uv pip freeze`, then upgraded in place). Command, as in the orchestrator's note, with `FOMO_DATABASE_PATH` on a scratch file, `HOME` a scratch directory whose `.cache/sorcha` holds symlinks to the real kernel files and **copies** of `ObsCodes.json*` (so nothing could replace the shared file; a check at the end showed the real `~/.cache/layup/ObsCodes.json` unchanged, mtime `Dec 1 05:23`), and `FOMO_LOCK_DIR`/`FOMO_STATE_DIR`/`FOMO_LOG_FILE` on scratch paths:

`python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel`

| Environment | Tree | Result |
|---|---|---|
| fresh 3.11, tomtoolkit 3.2.2 | merge + ruff rewrite | `Ran 2708 tests in 18.382s`, `FAILED (failures=1, errors=1)` |
| fresh 3.14.8 | same | `Ran 2708 tests in 104.029s`, `FAILED (failures=1, errors=1)`: **the same two, nothing 3.14-specific** |
| fresh 3.11 | pure merge + the two fixes below | `Ran 2708 tests in 18.236s`, `OK` |
| fresh 3.14.8 | pure merge + the two fixes | `Ran 2708 tests in 101.379s`, `OK` |
| in-place upgraded environment (sorcha 1.1.1, astropy 7.2.0) | pure merge + the two fixes | `Ran 2708 tests in 17.714s`, `OK` |
| fresh 3.11 | merge + two hand fixes + `ruff check --fix` + `ruff format` + pin fix (the whole planned sequence) | `Ran 2708 tests in 17.084s`, `OK` |
| fresh 3.11, `python manage.py test --tag functional` (Playwright chromium installed into a scratch `PLAYWRIGHT_BROWSERS_PATH`; the machine's cached chromium builds do not match playwright 1.66.1) | merge + ruff rewrite | `Ran 15 tests in 19.267s`, `OK` |

The `ephemeris_segfault` class was not run (CLAUDE.md). The 2708 include the `migration`-tagged tests (CI runs them; the hook excludes them: 2690).

**The two failures (both fixed in FOMO code, nothing skipped):**
1. `ERROR: test_to_satellite_observatory (solsys_code.solsys_code_observatory.tests.test_utils.TestMPCObscodeFetcher.test_to_satellite_observatory)`: `NameError: name 'timezone' is not defined` at `test_utils.py:158` (and 159). **Cause: a `main` change** (`main` replaced `from datetime import datetime, timezone` by `from datetime import UTC, datetime` in that file) meeting a test the branch added (commit `958aa8e4`) that still uses `timezone.utc`; git sees no overlap, so there is no conflict marker. Fix: replace `timezone.utc` by `UTC` on the two lines (hand commit; also what ruff F821 reports).
2. `FAIL: test_body_diff_matches_pinned_snapshot (solsys_code.tests.test_calendar_template.EventFormHeaderMatchesUpstreamTest...)`: `AssertionError: '3.2.2' != '3.1.0'`, message "tomtoolkit 3.2.2 is installed but event_form.html is pinned against 3.1.0: the installed upstream tomtoolkit changed, not FOMO's body. Re-diff the override against the new upstream partial (T-27-20), update the header, and add a snapshot named for the new version." **Cause: tomtoolkit 3.2.2**, but only its version number: upstream `event_form.html` is byte-identical to 3.1.0's. The edit set that made it green (verified in the scratch tree):
   - `solsys_code/tests/test_calendar_template.py`: `PINNED_TOMTOOLKIT = '3.2.2'`; `SNAPSHOT = ... / 'event_form_vs_tomtoolkit_3_2_2.diff'` (line 2162); and in `test_an_edited_header_no_longer_matches_the_pinned_snapshot` (line 2312) replace the hard-coded `header.replace('tomtoolkit 3.1.0', 'tomtoolkit 3.1.0 (an edited header)', 1)` with the `PINNED_TOMTOOLKIT`-based string, **otherwise that sibling test fails** once the header says 3.2.2 (the replace becomes a no-op and `assertNotEqual(edited, header)` fails). Keep the resulting line within 120 columns (a one-line version is 133 characters and trips `E501`, which is what left "1 remaining" in the combined run; wrap it, or let `ruff format` do it before the commit).
   - `src/templates/tom_calendar/partials/event_form.html`: header line 4 `tomtoolkit 3.1.0 (Phase 39, WARN-01).` and line 11 `solsys_code/tests/data/event_form_vs_tomtoolkit_3_1_0.diff` change to 3.2.2 / `..._3_2_2.diff`.
   - `git mv solsys_code/tests/data/event_form_vs_tomtoolkit_3_1_0.diff solsys_code/tests/data/event_form_vs_tomtoolkit_3_2_2.diff`, then regenerate the hash line (header text changed): `python manage.py shell -c "from solsys_code.tests.test_calendar_template import EventFormHeaderMatchesUpstreamTest as T; T.SNAPSHOT.write_text(T.current_diff())"` (the test's own message gives this command). Only line 1 changes: `# header-sha256 d2f7e91f...` to `# header-sha256 ddaf31d9...` (value depends on the exact header text; recompute, do not copy).
   - Module docstrings that say "tomtoolkit 3.1.0's" (`solsys_code/calendar_access.py:3`, `calendar_urls.py:8`, `tests/test_calendar_write_access.py:3`, `test_calendar_template.py:2043`, `:2351`, `src/templates/tom_calendar/partials/event_form.html:4`) describe 3.1.0's view behavior, which 3.2.2 shares; reword only if the plan wants to (not needed for green).
   `event_form.html` is a mapped paired-doc artifact only through the runbook's calendar section; changing its header comment is not a behavior change.

### 9. The developer database

- **Where the default target type lives (3.2.2):** model `tom_common.models.Preferences` (`default_target_type = models.CharField(max_length=20, choices=(('SIDEREAL', 'Sidereal'), ('NON_SIDEREAL', 'Nonsidereal')), default=default_target_type)`), table `tom_common_preferences`, column `default_target_type varchar(20) NOT NULL`, default: the callable `default_target_type()` which `return getattr(settings, 'TARGET_TYPE', 'SIDEREAL')`. `[VERIFIED: tom_common/models.py in fomo311_venv; sqlite ".schema tom_common_preferences" on the migrated copy]`
- **How `settings.TARGET_TYPE` is read:** by that callable (new rows), by `0013` (existing rows, via `getattr(settings, 'TARGET_TYPE', 'SIDEREAL')`), by `TargetListView.get_active_target_type()` (`?type=` wins, otherwise the user's stored preference), and by `TargetCreateView.get_default_target_type()`. FOMO sets it at `src/fomo/settings.py:223`: `TARGET_TYPE = 'NON_SIDEREAL'` (merged-file line; the real `local_settings.py` does not set it). `[VERIFIED]`
- **Which migration sets it for existing users:** `tom_common.0013_set_default_target_type` (item 3), after `0010` wrote `SIDEREAL` into every row.
- **Trial result on a copy of the real database** (`sqlite3 src/fomo_db.sqlite3 ".backup <scratch>"`, `PRAGMA integrity_check` printed `ok`; five users: `AnonymousUser`, `sssc_admin`, `talister`, `wr06tmp`, `look_admin`; `tom_common` applied through `0006_termsofserviceacceptance`): `migrate --plan` listed 8 operations; `migrate` printed `Applying tom_common.0007_preferences... OK` through `0013_set_default_target_type... OK` and `tom_dataproducts.0021_... OK` in about 2 seconds; `migrate --check` exit 0; **all five rows `NON_SIDEREAL`, none changed** (so for this database 3.2.2's fix covers it and D-16's "set a SIDEREAL row" branch is empty; state that in the summary). `target_list_columns` is NULL for every row. `makemigrations --check --dry-run` printed `No changes detected`. Repeated on the in-place-upgraded scratch environment with the same result.
- **Query that lists each user's stored value** (works before nothing, after each migrate):
  ```sql
  SELECT u.id, u.username, p.default_target_type FROM tom_common_preferences p JOIN auth_user u ON u.id = p.user_id ORDER BY u.id;
  SELECT count(*) FROM auth_user u LEFT JOIN tom_common_preferences p ON p.user_id = u.id WHERE p.id IS NULL;   -- expect 0
  ```
  with `sqlite3 -readonly`. Repair if a row says `SIDEREAL`: `python manage.py shell -c "from django.conf import settings; from tom_common.models import Preferences; print(Preferences.objects.filter(default_target_type='SIDEREAL').update(default_target_type=settings.TARGET_TYPE))"` (record which usernames first).
- **`FOMO_DATABASE_PATH`:** read once, `src/fomo/settings.py:105`: `'NAME': os.getenv('FOMO_DATABASE_PATH') or os.path.join(BASE_DIR, 'fomo_db.sqlite3'),`. It is an *environment* variable, so it is not overridable from `local_settings.py` and a `local_settings.py` value of `FOMO_LOCK_DIR` **does** win over a shell `FOMO_LOCK_DIR` (Pitfall 3).
- **Phase 38's backup recipe** (`38-03-PLAN.md` step 4, `38-03-SUMMARY.md`): with `FOMO_DATABASE_PATH` unset, copy `src/fomo_db.sqlite3` to `src/fomo_db_$(date +%Y%m%d)_pre_phase38.sqlite3` with Python's `sqlite3.Connection.backup`, run `PRAGMA integrity_check` on the copy (must return `ok`), confirm `git check-ignore -q` matches it, then `python manage.py migrate` and `python manage.py migrate --check` (exit 0) and `showmigrations` with no `[ ]` row. For Phase 43: `B=src/fomo_db_$(date +%Y%m%d)_pre_phase43.sqlite3; sqlite3 src/fomo_db.sqlite3 ".backup $B"; sqlite3 -readonly "$B" "PRAGMA integrity_check;"` (printed `ok` on the trial copy; the `sqlite3` CLI is 3.34.1) and `git check-ignore -v "$B"` prints `.gitignore:66:fomo_db_20*.sqlite3` for that name. `[VERIFIED]`

### 10. The crontab pause

`crontab -l` today (the one line that runs this checkout; the other entries run `fomo_fresh`, a Scout bridge and a sentry script and are not touched) `[VERIFIED: crontab -l]`:

```
*/15 * * * * /usr/bin/flock -n -E 99 /home/tlister/.local/state/fomo/run_unattended.cron.lock /home/tlister/venv/devel_fomo311_venv/bin/python /home/tlister/git/fomo_devel/manage.py run_unattended >> /var/log/fomo/unattended.log 2>&1; rc=$?; [ $rc -eq 99 ] && echo "$(date -Is) run_unattended skipped: lock held" >> /var/log/fomo/unattended.log; exit $rc
```
`crontab -l | grep -c fomo_devel` prints `1`. Note the installed tail is the **older** shape: it has no `{ ...; rc=0; }` grouping, unlike the committed template and `check_unattended`'s printed line (WR-16), so a lock-held skip exits 99 on this host. Phase 43 does not change the installed line (D-17: restore byte for byte); the planner may want the developer to know. `[VERIFIED]` comparison of the two lines.

Phase 38's recipe (`38-01-PLAN.md` Task 1 step 3 and `38-03-PLAN.md` Task 1 step 5 and its automated check) `[CITED: those files]`:
1. `crontab -l > "$HOME/tmp/phase38-crontab.bak"` (use `phase43-...`; `$HOME/tmp/phase38-crontab.bak`, 1,456 bytes, still exists and must not be overwritten).
2. Count active lines containing `fomo_devel/manage.py run_unattended`; if not exactly one, stop with a human checkpoint.
3. Install a crontab identical except that that one line is prefixed with `#PHASE38-PAUSED ` (here `#PHASE43-PAUSED `); change nothing else.
4. Wait for a tick already running: `flock -w 900 "$HOME/.local/state/fomo/run_unattended.cron.lock" true`; if it times out, stop with a checkpoint that says the line is paused and gives `crontab "$HOME/tmp/phase43-crontab.bak"`.
5. Do the work (pip upgrade, backup, migrate, `migrate --check`).
6. Restore with `crontab "$HOME/tmp/phase43-crontab.bak"`, then `crontab -l > "$HOME/tmp/phase43-crontab.now" && cmp -s "$HOME/tmp/phase43-crontab.now" "$HOME/tmp/phase43-crontab.bak" && ! grep -q '^#PHASE43-PAUSED ' "$HOME/tmp/phase43-crontab.now" && echo "OK: crontab restored"`.
Every checkpoint while the line is paused names the paused line and the restore command (Phase 38's rule).

**The lock and a tick in flight:** the cron line wraps the whole tick in `flock -n -E 99 <run_unattended.cron.lock>`, so the lock is held for the tick's duration (the last tick the log showed, `END ... duration=175s`; CONTEXT says 150 to 250 s). Commenting the line out only stops *future* ticks; a running tick continues to the end, which is why step 4 waits on the same lock file. A *new* tick that fires while the lock is held is skipped by `flock -n` with exit 99 (the logged `run_unattended skipped: lock held` line); inside the runner, `run_unattended.lock` and per-step locks live in `FOMO_LOCK_DIR`, which `src/fomo/local_settings.py` sets to `/home/tlister/.local/state/fomo`. `[VERIFIED: ls -la of that directory; local_settings lines read, secrets not copied]` A pause of up to about 35 minutes is invisible to the heartbeat check (runbook "The two failure signals": alert "about 35 minutes after the last" ping); a longer pause e-mails the developer. `[CITED: docs/runbooks/telescope_runs_calendar.rst lines 2776 and 3724]`

### 11. The two operations documents

**What `main`'s pages say** (read with `git show origin/main:docs/deploy/deploy.rst` and `gunicorn_systemd.rst`):
- `deploy.rst`: a three-row table (runserver / gunicorn + systemd user service / "Containerized (Docker) ... Not yet available") and a one-entry toctree `gunicorn + systemd (single host) <gunicorn_systemd>`.
- `gunicorn_systemd.rst`: files `deploy/gunicorn.conf.py` and `deploy/install_service.sh`; a diagram; Prerequisites (migrated database, SPICE kernels in `~/.cache/sorcha/`, systemd, `sudo` once for lingering); Installation steps 1 to 5 (`pip install -e '.[deploy]'`; **step 2 "Add production overrides to `src/fomo/local_settings.py`. This file is gitignored and star-imported at the end of `src/fomo/settings.py`", `DEBUG = False`, `ALLOWED_HOSTS`, replace `SECRET_KEY`**; `deploy/install_service.sh <host:port>` which writes `~/.config/systemd/user/fomo.service`; `systemctl --user start fomo`; `sudo loginctl enable-linger $USER`); day-to-day table; "Deploying a code update" (`git pull`, `pip install -e '.[deploy]'`, `python manage.py migrate`, `systemctl --user restart fomo`); "Refreshing the MPC observatory codes" with the monthly cron line `23 5 1 * * /path/to/fomo/deploy/refresh_obscodes.sh >> /var/log/fomo/refresh_obscodes.log 2>&1`; Configuration table (`FOMO_BIND` default `127.0.0.1:8000`, `FOMO_WORKERS` 3, `FOMO_THREADS` 4) and `~/.config/fomo/fomo.env` for extra service environment ("a systemd service does **not** inherit your login shell's environment"); the by-hand `FOMO_BIND=127.0.0.1:8001 gunicorn -c deploy/gunicorn.conf.py`; SECRET_KEY rotation (`rotate_encryption_key`); Design decisions; Limitations (no HTTPS, uploads not served, SQLite).
- It never mentions the unattended runner, the lock/state directory, `/var/log/fomo` for the runner, or `FOMO_BASE_URL`/`FOMO_HEARTBEAT_URL`.

**What the runbook says** (`docs/runbooks/telescope_runs_calendar.rst`, sections "How do I run everything unattended?" line 2148 and "Setting it up on a fresh host" line 2285 to the heading "Adding a proposal to watch" line 2463): nine numbered steps: 1 durable lock/state directory + `/var/log/fomo` with `sudo` and `FOMO_LOCK_DIR`/`FOMO_STATE_DIR` in `src/fomo/local_settings.py`; 2 `EMAIL_BACKEND`, `LCO_API_KEY` as a flat assignment, and `SECRET_KEY`, `DEBUG = False`, `ALLOWED_HOSTS` "together" ("`DEBUG = False` with the committed single-entry `ALLOWED_HOSTS` makes every request return 400"); 3 the healthchecks check (Period 15, Grace about 20); 4 export `FOMO_HEARTBEAT_URL` in the cron environment; 5 `FOMO_BASE_URL` in **both** the cron and the web server's (gunicorn/uWSGI) environment, or once in `local_settings.py`; 6 `python3 manage.py check_unattended` as the cron account; 7 fix what it reports; 8 install the printed cron line (the template's lock path "will **not** match a host that followed step 1 above"); 9 logrotate drop-in.

| Fact | `docs/deploy/gunicorn_systemd.rst` (main) | Runbook | Agree? |
|---|---|---|---|
| Path of host settings | `src/fomo/local_settings.py`, gitignored, "star-imported at the end" | `src/fomo/local_settings.py`, linked to `:ref:local-settings` (the `docs/installation.rst` section the branch wrote, which says it is imported as `fomo.local_settings`) | Yes (path). The deploy page's "relative import" is not stated; the installation page is the one that explains the import |
| `DEBUG`, `ALLOWED_HOSTS`, `SECRET_KEY` overrides | step 2: `DEBUG = False`, `ALLOWED_HOSTS`, "replace the `SECRET_KEY` (see secret-key-rotation)" | step 2: the same three, with the 400 warning that they must change together | Overlap. State once (deploy page owns the host); runbook step 2 keeps the sentence its tests gate (`LCO_API_KEY = '<`, `NameError`, `same LCO Observation Portal`) |
| Log directory | web logs go to the systemd journal (`journalctl --user -u fomo`); `/var/log/fomo/refresh_obscodes.log` for the obscodes cron | `/var/log/fomo` created with `sudo mkdir -p /var/log/fomo && sudo chown <cron-user> /var/log/fomo` for `unattended.log` | Complementary; both name `/var/log/fomo`; only the runbook creates it |
| Cron | one monthly line (`refresh_obscodes.sh`) | one 15-minute line (`run_unattended`) via the printed `check_unattended` line | Different lines, no shared sentence; deploy page needs the short section D-22 asks for |
| Service/web environment | `~/.config/fomo/fomo.env`; the unit does not inherit the login shell | `FOMO_BASE_URL` "in **both** the cron environment and the web server's environment" | **Gap:** the runbook does not say *where* the web side is set on a gunicorn+systemd host; the answer is `~/.config/fomo/fomo.env` (deploy page) or `local_settings.py` |
| Lock/state directory | not mentioned | step 1 (`/var/lock/fomo` is tmpfs, vanishes at reboot) | Runbook only |
| After a code update | `git pull`; `pip install -e '.[deploy]'`; `migrate`; `systemctl --user restart fomo` | n/a | A tick picks up new code on the next run with no restart; the web process needs the restart. The new deploy-page section can say so |
| Install | `pip install -e '.[deploy]'` | not covered | n/a |

**What the tests pin** (`solsys_code/tests/test_runbook_fresh_host.py`, read in full): the slice runs from the heading line equal to `Setting it up on a fresh host` to the heading line equal to `Adding a proposal to watch`; step 1 spans at most 12 lines (`assertLessEqual(len(step), 12)` after trimming trailing blanks) and contains `sudo`, `/var/log/fomo`, `FOMO_LOCK_DIR`, `FOMO_STATE_DIR`, `local_settings.py`, `/var/lock/fomo`, `reboot`, `mkdir -p`, and **no** `~/`; step 8 contains `followed step 1 above`; the slice contains `LCO_API_KEY = '<`, `NameError`, `same LCO Observation Portal`, no `FACILITIES['`, none of `LCO_API_KEY = '[^<]` on a line; the **whole page** has no UUID-like string (`[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-`); the slice contains `standard output`, `standard error`, `2>&1`, `check_unattended`, `Period`, `Grace`, `*/15 * * * *`, `hc-ping.com/<uuid>`, `healthchecks.io`, `The two failure signals`, `sudo`, and not `35 min` (which must appear elsewhere on the page); steps 1 to 9 are present in order, `Period` and `hc-ping.com/<uuid>` precede the line containing `the environment the cron daemon sees`; the page lacks `the fallback described in step 1` and `and the reasoning behind it`; step 6 contains `fallback` and `temp directory`. `solsys_code/tests/test_check_unattended.py`: see Q-E. So a cross-link added to step 2, 5 or 8 is safe if those tokens stay; the heading lines must not change.

`deploy/cron/fomo.crontab.example`: `/var/lock/fomo` appears at line 9 (comment: "confirm ... FOMO_LOCK_DIR and FOMO_LOG_FILE are still their defaults (/var/lock/fomo, /var/log/fomo/unattended.log)"), line 67 (the `*/15` schedule line, `flock ... /var/lock/fomo/run_unattended.cron.lock ...`) and line 71 (comment `#   /var/lock/fomo` under "create the two directories"). D-23 changes the wording at lines 9 and 71 (and may add a note beside line 67 that the lock path must follow step 1); the schedule line itself is read by two tests (Q-E), so change only its comment context. Add `main`'s line as a new comment-introduced line, for example `# Monthly refresh of sorcha's cached MPC observatory codes (see docs/deploy/gunicorn_systemd.rst)` then `23 5 1 * * /path/to/fomo/deploy/refresh_obscodes.sh >> /var/log/fomo/refresh_obscodes.log 2>&1` (the same text as `gunicorn_systemd.rst`).

**Sphinx toctree after the merge:** `docs/index.rst` hidden toctree, in order: `Home page <self>`, `Installation and Getting Started <installation>`, `Deployment <deploy/deploy>`, `Scout candidates and Rubin ToO filtering <scout_rubin_too>`, `Design <design/design>`, `Runbooks <runbooks/telescope_runs_calendar>` (merged line 26), `API Reference <autoapi/index>`, `Notebooks <notebooks>`; `docs/deploy/deploy.rst` carries its own toctree to `gunicorn_systemd`. Both pages are therefore already in the tree; `:doc:` links between `deploy/gunicorn_systemd` and `runbooks/telescope_runs_calendar` resolve. `docs/scout_kafka_bridge_feasibility.md` is a Markdown file not in any toctree and `conf.py` has no Markdown extension (`extensions` lists `mathjax`, `napoleon`, `viewcode`, `autoapi`, `nbsphinx`, `sphinx_copybutton`), so Sphinx ignores it. The CI docs build uses `sphinx-build -T -E -b html` (no `-W`). `[VERIFIED]`

### 12. The hand-run under gunicorn (D-25, D-26)

- **`deploy/gunicorn.conf.py` (main):** `chdir = str(Path(__file__).resolve().parent.parent)` (the repository root); `wsgi_app = 'fomo.wsgi:application'`; `bind = os.environ.get('FOMO_BIND', '127.0.0.1:8000').split(',')`; `workers = int(os.environ.get('FOMO_WORKERS', 3))`, `threads = int(os.environ.get('FOMO_THREADS', 4))`, `worker_class = 'gthread'`, `preload_app = False`, `control_socket_disable = True`, logging to stdout/stderr, and a `post_worker_init` hook that imports `settings.ROOT_URLCONF`. `src/fomo/wsgi.py` does `os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fomo.settings')`; `fomo` is importable through the editable install's `.pth` entry for `src/`.
- **`DEBUG`:** `src/fomo/settings.py:31` is the constant `DEBUG = True`; there is no environment override, and `local_settings.py` (loaded last) is the only place that changes it. To get `DEBUG=False` for one run **without editing `local_settings.py`**, give gunicorn its own settings module on `PYTHONPATH`:
  ```python
  # <scratch>/handrun_settings.py
  from fomo.settings import *  # noqa  (this pulls in src/fomo/local_settings.py as usual)
  DEBUG = False
  ```
  and start with `DJANGO_SETTINGS_MODULE=handrun_settings`. Do not set `ALLOWED_HOSTS` in it on the real checkout: the real `local_settings.py` already lists the host names.
- **`collectstatic`:** writes to `STATIC_ROOT = os.path.join(BASE_DIR, '_static')` (merged `settings.py:161`), i.e. `src/_static`, which is gitignored (`.gitignore:177`, and main's line 69). `WHITENOISE_ROOT = os.path.join(BASE_DIR, 'root_files')` (line 165) is `src/root_files/` (tracked: `apple-touch-icon.png`, `favicon.ico`), served at the site root. The running service reads `~/git/fomo_fresh/src/_static` (it exists: `account`, `admin`, `django_extensions` ...), a different directory from `/home/tlister/git/fomo_devel/src/_static`, so collecting here touches nothing the service on port 6729 reads. `[VERIFIED: ls of both; systemd unit WorkingDirectory=/home/tlister/git/fomo_fresh]` In the trial the scratch settings module overrode `STATIC_ROOT` to a scratch directory to keep the checkout clean; either is fine.
- **A copy of the database:** `FOMO_DATABASE_PATH=<copy>` (settings line 105); make it after the real migrate with `sqlite3 src/fomo_db.sqlite3 ".backup <copy>"`. gunicorn workers can write (sessions, `last_login`), so never point it at the real file.
- **Trial that worked** (scratch clone, py311 environment, gunicorn 27.0.1; **not** the real checkout):
  ```bash
  export HOME=<scratch home> FOMO_DATABASE_PATH=<migrated copy> PYTHONPATH=<scratch>/handrun:<checkout>/src DJANGO_SETTINGS_MODULE=handrun_settings
  python manage.py collectstatic --noinput        # "277 static files copied to '<STATIC_ROOT>'" plus a benign duplicate-path notice for tom_common/img/logo-color-cropped.png
  FOMO_BIND=127.0.0.1:6731 FOMO_WORKERS=1 FOMO_THREADS=2 gunicorn -c deploy/gunicorn.conf.py --pid <scratch>/gunicorn.pid
  ```
  Result, by `curl` (`status type bytes`): `/` 200 11453; `/calendar/` 200 271891; `/campaigns/` 200 8134; `/targets/` 200 45145; `/static/tom_common/css/custom.css` 200 `text/css`; `/static/fomo/img/fomo-logo.png` 200 `image/png`; `/static/tom_common/img/logo-color-cropped.png` 200; `/static/admin/css/base.css` 200; `/favicon.ico` 200 `image/x-icon`; `/apple-touch-icon.png` 200; `/nope/` 404 (the DEBUG-off error page). The front page links `/static/tom_common/css/custom.css`, `/static/fomo/img/fomo-logo.png` and `/static/tom_common/img/rubin-logo-color.png`. Stopped with `kill -TERM $(cat <scratch>/gunicorn.pid)`; port 6731 closed, while 6729 (the service) and 3200 (the dev server) were never touched. One worker imports `solsys_code.ephem_utils` (about 450 MB per worker per main's page; startup took under 25 s here).
  For the developer's own look, bind the real host name (`FOMO_BIND=<host>:<port>`, a port other than 6729 and 3200) so a browser on another machine can reach it; `ALLOWED_HOSTS` in the real `local_settings.py` already carries the host name.
- **`install_service.sh` and `refresh_obscodes.sh` (D-26):** never run. What they would do: `install_service.sh` writes `~/.config/systemd/user/fomo.service` (the file that currently holds `WorkingDirectory=/home/tlister/git/fomo_fresh`, so a run from this checkout would repoint the production unit) and runs `systemctl --user daemon-reload` / `enable`; `refresh_obscodes.sh` downloads MPC's file and, if it changed, `mv`s a new `~/.cache/sorcha/ObsCodes.json` over the shared one and reloads the service. A cheap proof for the plan: `stat -c %y ~/.config/systemd/user/fomo.service ~/.cache/layup/ObsCodes.json` before and after (today: ObsCodes.json `2026-12-01 05:23`).
- **What writes `~/.cache/sorcha/ObsCodes.json` (note: `~/.cache/sorcha` is a symlink to `~/.cache/layup`):** `[VERIFIED: git grep ObsCodes origin/main; ls -la ~/.cache]` only `deploy/refresh_obscodes.sh` replaces it (`mv "$tmp/ObsCodes.json" "$JSON"`, with `.prev` and `.gz` kept). The CI steps (`testing-and-coverage.yml` lines 34-38 and 71-74, `smoke-test.yml`, `build-documentation.yml`) run `[ -f ~/.cache/sorcha/ObsCodes.json ] || gunzip -c solsys_code/tests/data/ObsCodes.json.gz > ~/.cache/sorcha/ObsCodes.json`, i.e. they create it **only if missing**, and run on GitHub's runners, not here. `solsys_code/tests/data/ObsCodes.json.gz` (77,802 bytes) is referenced by nothing but those workflow steps and `CLAUDE.md`: no test reads or writes the path. sorcha itself downloads the file only when it is missing. In every scratch run here `HOME` was a scratch directory holding copies, so the shared file could not be touched; afterwards `cmp` showed the scratch copy identical to the original and the original's mtime unchanged (`Dec 1 05:23`). Importing `solsys_code.ephem_utils` under sorcha 1.2.1 against the existing cache wrote nothing new (the scratch `meta_kernel.txt` mtime stayed `Jul 11 2025`), so the upgrade of the working environment does not touch the cache either. `[VERIFIED]`

### 13. PR #43 and the pushes

- **Now** `[VERIFIED: gh pr view 43 --json ...; gh pr checks 43; git ls-remote origin]`: "Telescope runs calendar (issue #37)", `isDraft: true`, base `main`, head `issue37-code-only` at `8cb2d2f1aa5b7f6f7a9ca320d9c61c2cc3fed49a` (equal to the local branch of that name), `mergeStateStatus: DIRTY`, `mergeable: CONFLICTING`, last update 2026-10-09. Checks on that head: `build` (docs, 1m35s), `build (3.10)`, `build (3.11)`, `build (3.12)`, `functional-tests`, `pre-commit-ci`, all `pass`. `origin/issue37-telescope-runs-calendar` is `7105ec31c...`; the local branch is `0 behind, 400 ahead`; `origin/main` is `e232274e9e93f259f78622093af337ffeaca15de`.
- **Body today** (`gh pr view 43 --json body`): sections `## Change Description`, `## Solution Description` (Observation projector, Allocation layer, Unattended operation, Public tallies, How to try it), `## Code Quality`, `## FOMO-Specific Checklist`. Sentences that become untrue or stale: "As of v2.5 Phase 38 the branch also carries main's tooling (tomtoolkit 3.1.0, tom_jpl 0.3.0, ruff 0.16.9, the LINCC template v2.2.0 and the Django test runner with coverage in CI)"; "**This PR stays a draft until v2.5's Phases 39-42 land.**" (D-19 replaces it); checklist "My code follows the code style of this project (ruff 0.16.9 through `pre-commit run`)"; the Settings bullet "`main` gets the same location through PR #58's relative `.local_settings` import" is still true of `main`. The body text contains no secret.
- **Workflows a push to `issue37-code-only` triggers after the merge** (`on:` blocks read from the merged files): `pull_request` into `main` triggers "Unit test and code coverage" (jobs `build` with matrix `['3.11', '3.12', '3.14']`, shown as `build (3.11)`, `build (3.12)`, `build (3.14)`, and `functional-tests`), "Run pre-commit hooks" (`pre-commit-ci`) and "Build documentation" (`build`). `smoke-test.yml` has only `schedule` and `workflow_dispatch`; `publish-to-pypi.yml` only `release`. **"Green" is therefore six checks:** `build (3.11)`, `build (3.12)`, `build (3.14)`, `functional-tests`, `pre-commit-ci`, `build` (docs). `[VERIFIED: sed of the on: blocks]` GitHub does not start `pull_request` workflows while a PR has merge conflicts (the PR is `CONFLICTING` now), so the first run follows the push that removes the conflict. `[ASSUMED: GitHub behavior, not tested here]`
- **Snapshot recipe, command by command** (Phase 38 `38-04-PLAN.md` Task 1 steps 1-7 and Task 3, `38-06-SUMMARY.md`; Phase 38 used a `-s ours` merge because the snapshot commit replaces the tree anyway): (1) in the primary checkout `git branch --show-current` prints `issue37-telescope-runs-calendar` and `git status --porcelain -- . ':(exclude).planning'` is empty; `git fetch origin`; `git merge-base --is-ancestor origin/main issue37-telescope-runs-calendar` must succeed (it will after the Phase 43 merge). (2) `git worktree add ../fomo_code_only issue37-code-only`; `git -C ../fomo_code_only branch --show-current` prints `issue37-code-only`. (3) `SKIP=django-test git -C ../fomo_code_only merge -s ours --no-edit -m "Merge origin/main into issue37-code-only (tree superseded by the snapshot commit that follows)" origin/main`. A real merge there conflicts in the same four files (`git merge-tree --write-tree --name-only issue37-code-only origin/main` lists `CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py`), so D-18's "`git merge origin/main`" should be read as this form (Open Question 7). (4) `git -C ../fomo_code_only read-tree -u --reset issue37-telescope-runs-calendar`, `git -C ../fomo_code_only rm -r -q --cached .planning`, delete `../fomo_code_only/.planning`. (5) Leak check: `git -C ../fomo_code_only ls-files | grep -nE '^\.planning/|\.sqlite3$|(^|/)local_settings\.py$|(^|/)reqgroup_[^/]*\.json$'` must print nothing, and `git -C ../fomo_code_only diff --quiet issue37-telescope-runs-calendar HEAD -- . ':(exclude).planning'` must succeed after the commit. (6) `SKIP=django-test git -C ../fomo_code_only commit` (subject style "Sync code-only branch with issue37-telescope-runs-calendar through v2.5 Phase 43 (merged with main)"; if a hook rewrites a file, stop: the snapshot must equal the branch tree). (7) After the developer approves: plain `git push origin issue37-code-only` and `git push origin issue37-telescope-runs-calendar` (never forced), `gh pr view 43` (still draft), `gh pr checks 43`, `git worktree remove ../fomo_code_only`, `git worktree list` shows only the primary checkout. Never switch the primary checkout to `issue37-code-only` (it has no `.planning/`, so switching deletes the on-disk tree; Phase 38 Pitfall 7).
- **How far ahead:** 400 commits (item "Differences" row 7). Phase 38's earlier pushes were plain fast-forwards.

### 14. Wording that must change (file and line, merged tree; CLAUDE.md numbers are within about 3 lines of the final file because hunk 2 is rewrapped)

`[VERIFIED: grep -n on the resolved merge]`
- **`CLAUDE.md`:** 38 `v0.16.9` (command comment); 123-124 the `local_settings` bullet says "relative-imported" (D-04: say it is imported as `fomo.local_settings`); 171 `docs/index.rst:24` (now line 26); 282 `Python 3.10+`; 287 `Python 3.10, 3.11, 3.12 (tested across versions via GitHub Actions)`; 294 `TOM Toolkit 3.1.0+`; 306 `ruff 0.16.9 ... dev extra ruff>=0.16`; 311 `tomtoolkit>=3.1.0`; 339 `Local settings override via local_settings.py import (fallback: no error on missing)` (no path; and the "fallback" is the `exc.name` guard); 340 `Python 3.10+ required`; 341 `.readthedocs.yml ... (Python 3.10, Sphinx)` (the file itself says `python: "3.11"`, already stale); 347 `Python 3.10, 3.11, or 3.12`; 351 `Python 3.10+`; 375 `Python 3.10+` type hints; 385 `Target Python version: 3.10+`. Line 105 (`local_settings` import ... never move them into `local_settings.py`) is about the test-only block and needs no change.
- **`.planning/codebase/CONVENTIONS.md`:** 34 `ruff v0.16.9`; 36 `Target Python version: 3.10+`; 37 `Ruff version: 0.16.9`; 55 `Python 3.10+`. **`INTEGRATIONS.md`:** 226 `Tests: Pytest runs on Python 3.10, 3.11, 3.12` (also stale as to pytest); 232 `.readthedocs.yml (Python 3.10, Sphinx)`. **`STACK.md`:** 8 `Python 3.10+`; 16 `Python 3.10, 3.11, 3.12`; 75 `ruff 0.16.9 ... ruff>=0.16`; 128 `target Python 3.10+`; 130 `ruff and ruff-format v0.16.9`; 140, 147 Python 3.10 range. **`STRUCTURE.md`:** 19 `Test matrices (Python 3.10-3.12)`; 283 `Python 3.10+ style`. **`CONCERNS.md`:** 278-280 `local_settings.py` without its path. `INTEGRATIONS.md` 324 (`src/fomo/local_settings.py`, `from fomo.local_settings import *`) is already right.
- **`docs/installation.rst`:** 17 `tomtoolkit>=3.1.0`, 34 `whitenoise>=6.6`, 36 `gunicorn>=23` (main's own stale numbers; Claude's-discretion rule says leave them unless the page is edited; D-22 does not edit it). Lines 86-117 (the `local_settings` section the branch wrote) are correct.
- **Runbook:** no occurrence of ruff, 3.10 or tomtoolkit versions; every `local_settings.py` mention carries `src/fomo/` or the `local-settings` reference (grep: only lines 2297, 2303, 2307, 2358-2361, 2375 and the heading refs).
- **Other:** `.copier-answers.yml` `python_versions: - '3.10' ...` (Open Question 5); `README.md` is already `python=3.11` from the merge; the PR body (item 13).

### 15. The commit ledger (D-30) and what Phase 44 reads

How Phase 42/42.1 use `git` evidence: `42-check.sh` pins `BASE=<40-hex>` and tests `git merge-base --is-ancestor "$BASE" HEAD`; its V1 check requires the baseline file to say `base: $BASE`, a `suite_head: <40-hex>` that is an ancestor of HEAD, and `git diff --quiet "$BASE" "$sh" -- . ':(exclude).planning'` (no code change between the base and the commit the suites ran at); V6 checks "nothing changed outside .planning/". `42.1-CONTEXT.md` D-23: for the delta reports (35, 37.1) the verifier "re-reads only the truths that rest on files changed since today's report and carries the others forward with `git diff` evidence", and each report carries a fingerprint (`gsd_run query verification.fingerprint <dir> <files>`: `covered_files` plus `covered_digest`), so any file in a report's `covered_files` that a Phase 43 commit touches changes that digest. `[CITED: 42-check.sh lines 25-35, 236-262; 42-VERIFIER-BRIEF.md section 11; 42.1-CONTEXT.md line 52]`

So the ledger (`.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md`) should be machine-readable and let Phase 44 answer "was this file changed only by tool-only commits since the report's HEAD?" with one `git log`. Recommended columns, one row per Phase 43 commit that touches anything outside `.planning/`, oldest first: `seq`, `commit` (full 40-hex), `kind` (one of `merge`, `tool-only`, `hand`, `docs`, `snapshot`), `command` (exact text for a tool-only row, e.g. `pre-commit run ruff --all-files`; for the merge, `git merge origin/main` plus the four resolutions), `files` (count, from `git diff-tree --no-commit-id --name-only -r <commit> | wc -l`), `skip` (hooks skipped, e.g. `django-test` and why), `suite_after` (the `Ran N tests ... OK` line or `n/a (pin test red until commit X)`). Header lines above the table: `merged_main: <40-hex of the origin/main that was merged>`, `pre_merge_head: <40-hex>`, `merge_commit: <40-hex>`, `ledger_base: <the commit before the first Phase 43 code commit>`, and the two rules Phase 44 relies on: "a `tool-only` commit contains only files rewritten by its named command" and "no file appears in both a `tool-only` and a `hand` row, except `test_calendar_template.py`, whose hand row comes after both tool rows" (that one overlap is unavoidable, item 6). Phase 44 then computes, for a truth's `covered_files`, `git log --format=%H <report_head>..HEAD -- <files>` and checks every hash is a `tool-only` row. A one-line self-check the ledger task can run: for each `tool-only` row, `git diff --name-only <commit>^ <commit>` is a subset of the 43 (or 2) files recorded in the row's `files` list.

## Architecture Patterns

### System flow (what happens to a commit and to the developer's host)

```
origin/main (e232274e) ──fetch──> record hash ──merge-tree──> conflict list (4 files) ── checkpoint (D-02)
                                       │
branch HEAD (92d53386) ────────────────┴──> git merge (no commit) ─ resolve 4 files ─> merge commit
                                                                   SKIP=django-test,ruff,ruff-format (D-03)
                                                                              │
        cron line (devel_fomo311_venv, run_unattended every 15 min, flock)    ▼
        ┌── pause (#PHASE43-PAUSED) ── wait flock ── pip install -e '.[dev,deploy]' ── backup ── migrate ── restore ──┐
        └──────────────────────────── ticks keep working on 3.1.0 before and on 3.2.2 after; only web paths fail before ┘
                                                                              │
        hand commit (2 unfixable findings, 2 files) ─> tool-only: ruff (43 files) ─> tool-only: ruff-format (2 files)
                                                                              │
        pin fix + snapshot rename (test_calendar_template.py: after the tool commits) ─> CLAUDE.md / maps / docs / CI wording
                                                                              │
        fresh 3.11 env proof (D-12) + 3.14 trial (D-13) + gunicorn hand-run (D-25) ─> developer approval
                                                                              │
        worktree: merge -s ours + snapshot of the tree minus .planning ─> plain pushes ─> six PR checks green ─> PR body (D-19)
```

### Recommended file layout for this phase directory
```
.planning/phases/43-second-sync-with-main/
├── 43-CONTEXT.md, 43-RESEARCH.md, 43-NN-PLAN.md / -SUMMARY.md
├── 43-COMMIT-LEDGER.md        # D-30 (item 15)
├── 43-OVERRIDE-COMPARISON.md  # D-11 (form of 38-OVERRIDE-COMPARISON.md)
├── 43-PR43-BODY.md            # D-19 (the developer approves it before gh pr edit)
└── 43-MERGE-RESOLUTION.diff   # optional, as 38-MERGE-RESOLUTION.diff
```

### Pattern 1: merge with a read-only rehearsal first
`git merge-tree --write-tree --name-only HEAD origin/main` writes a tree and prints the conflict list without touching the index; `git show <tree>:<path>` prints a merged file with its markers. Use it at the D-01 first task, again if `origin/main` moved, and to show the developer the resolution at the D-02 checkpoint. Add one read-only extra for the checkpoint: after resolving, `ruff check --force-exclude --no-fix --select F $(git ls-files '*.py')` (the hook is skipped for the merge commit, but running the binary read-only is not a commit) lists the two `F821` lines of the meaning-level fault, so the developer sees it before approving. `[INFERRED]`

### Pattern 2: pin a test to the upstream version it was written against
`EventFormHeaderMatchesUpstreamTest` already fails *first* with a message that blames the upstream upgrade and not FOMO's body (39-REVIEW WR-03). Keep that design: bump `PINNED_TOMTOOLKIT`, rename the snapshot, regenerate with the test's own one-line command; do not loosen the equality check.

### Pattern 3: one cron-pause window, ordered by what a tick imports
Pause, wait on the cron lock, upgrade, migrate, restore (item 10). Anything slow (trial migrate, fresh-environment install, 3.14 install, the suite runs) happens **before** the window, against scratch copies, as D-15 already says.

### Anti-patterns to avoid
- **A hand edit inside a tool-only commit** (D-07): staging a file that still has `UP017` lets the hook rewrite it inside the hand commit. Order the hand commits as item 6 says.
- **`--no-verify` or `SKIP=ruff` on a code commit** to get past the 3 unfixable findings: fix them in a hand commit first.
- **Growing `[tool.ruff.lint] ignore`** to silence SIM102 or F821 (D-08).
- **Pinning numpy** or `timezonefinder` to "make 3.14 work": nothing needed pinning; D-14 says nothing is pinned without the developer.
- **Running a trial from the working environment against the real checkout's `local_settings.py`** (Pitfall 3).

## Don't Hand-Roll

| Problem | Don't build | Use instead | Why |
|---------|-------------|-------------|-----|
| Seeing the merged tree before merging | a throwaway script that re-implements merging | `git merge-tree --write-tree --name-only` and `git show <tree>:<path>` | exact git semantics, no working-tree change |
| The 871 `timezone.utc` rewrites | sed over the tests | the pinned hook `pre-commit run ruff --all-files` | D-07 wants hook output; sed would miss import tidy-up and differ from what CI's `pre-commit-ci` job re-runs |
| The event-form snapshot | hand-edited hash and diff | `T.SNAPSHOT.write_text(T.current_diff())` from the test's own failure message | the first line is a sha256 of the header; hand edits drift |
| Crontab pause and restore | a new script | Phase 38's `#PHASEnn-PAUSED` prefix, saved copy, `flock -w` wait and `cmp` | proven byte for byte in Phase 38 |
| Database backup | `cp` of a live SQLite file | `sqlite3 <db> ".backup <copy>"` (or `sqlite3.Connection.backup`) plus `PRAGMA integrity_check` | consistent copy while a writer may exist |
| The PR snapshot | a hand-built commit | Phase 38's worktree + `read-tree -u --reset` recipe (item 13) | keeps `.planning/` out, tree equal to the branch |
| Static files for the hand-run | an nginx or a custom server | WhiteNoise via the merged middleware | that is what `main`'s deployment uses |

**Key insight:** every step in this phase has a rehearsed, mechanical form already. The work is ordering and evidence, not invention.

## Runtime State Inventory

This is a dependency-and-schema migration (not a rename), but the question "after every file is updated, what still holds the old state?" applies.

| Category | Items found | Action required |
|----------|-------------|------------------|
| Stored data | `src/fomo_db.sqlite3` (about 2 MB; five users; `tom_common` applied through 0006; 126 non-sidereal and 20 sidereal targets per CONTEXT). New table `tom_common_preferences` (5 rows after migrate, all `NON_SIDEREAL`); constraint rebuild on `tom_dataproducts_spectroscopyreduceddatum` | **data migration** by `migrate` (0008, 0009, 0013 are RunPython); code edit none. Backup first (item 9) |
| Live service config | `fomo.service` (gunicorn, port 6729) runs from `~/git/fomo_fresh` with `fomo311_venv`; healthchecks.io check for the 15-minute heartbeat; none of it lives in this checkout | none (D-26: do not run `install_service.sh` or `refresh_obscodes.sh`); a pause longer than about 35 minutes sends an alert e-mail |
| OS-registered state | the `run_unattended` crontab line (item 10); `~/.config/systemd/user/fomo.service` (not ours); the dev server on port 3200 (needs a restart after the upgrade, the developer's) | pause and restore the one line; nothing else |
| Secrets / env vars | `src/fomo/local_settings.py` (gitignored) holds `LCO_API_KEY`, the SMTP settings, `FOMO_BASE_URL`, `FOMO_HEARTBEAT_URL`, `FOMO_LOCK_DIR`, `FOMO_STATE_DIR`; read through the branch's absolute `fomo.local_settings` import, which D-04 keeps | none; never copy these into a doc, PR body or ledger (the runbook test forbids UUID-like strings on the page) |
| Build artifacts / installed packages | `devel_fomo311_venv` has an editable install whose `.pth` points at `/home/tlister/git/fomo_devel/src`; `src/fomo/_version.py` is generated by `setuptools_scm` on `pip install -e` and gitignored; `htmlcov/` and `.coverage.*` from the hook | `pip install -e '.[dev,deploy]'` re-writes `_version.py`; nothing stale remains in the repo |

## Common Pitfalls

### Pitfall 1: a commit hook that cannot pass yet
**What goes wrong:** `django-test` crashes (no whitenoise) before the upgrade and fails on the pin test after it, so a plain `git commit` is rejected for reasons unrelated to the commit.
**How to avoid:** use `SKIP=django-test` for the commits listed in item 6 and record it in the ledger; run the suite by hand at each of them. Never use `--no-verify`.
**Warning signs:** `MaybeEncodingError`, or `AssertionError: '3.2.2' != '3.1.0'`.

### Pitfall 2: the ruff hook "fails" while succeeding
**What goes wrong:** `pre-commit run ruff --all-files` exits 1 on the run that rewrote files, and during `git commit` aborts the commit with the rewrite unstaged.
**How to avoid:** run the hook, `git add -u`, run it again (must pass), then commit with the message naming the command.

### Pitfall 3: trials that silently use the real checkout
**What goes wrong:** `devel_fomo311_venv` has `/home/tlister/git/fomo_devel/src` on `sys.path` through its `.pth`, so a scratch checkout run with that interpreter imports the **real** `fomo` package and the real `src/fomo/local_settings.py` (observed: `fomo.__file__` printed the real path). The real `local_settings.py` also sets `FOMO_LOCK_DIR`/`FOMO_STATE_DIR` to the live tick's directory, and assignments there override a shell `FOMO_LOCK_DIR`: a trial `run_unattended` printed `lock held -- skipping this tick` because the live cron tick held the real lock. (That one dry run wrote nothing and contacted nothing.)
**How to avoid:** for D-15's trial, install the throwaway environment with `-e` from the real merged checkout and use `--dry-run` only, or put the scratch tree's `src` first on `PYTHONPATH`; expect the live lock to be held for about three minutes in every quarter hour.

### Pitfall 4: `numpy` is capped by tomtoolkit
`numpy>1.24,<2.2` from tomtoolkit 3.2.2. `uv pip install --upgrade numpy` on its own would move to 2.5 and break the cap; nothing in the phase should try. The "numpy 2.4" scalar fix `main` made (`adefe275`) is harmless and unreachable here.

### Pitfall 5: the pin test has a sibling
Changing `PINNED_TOMTOOLKIT` alone leaves `test_an_edited_header_no_longer_matches_the_pinned_snapshot` hard-coded to `'tomtoolkit 3.1.0'` (item 8).

### Pitfall 6: Playwright browsers
The cached chromium builds in `~/.cache/ms-playwright` (`chromium-1234`, `chromium-1243`) do not match playwright 1.66.1 (wants headless shell build 1260). A fresh environment needs `playwright install chromium` (131.6 MiB) before `python manage.py test --tag functional`; CI does it in its own step.

### Pitfall 7: a clean merge is not a correct merge
`test_utils.py` merged without a marker and was wrong. After resolving the four files, run the suite (or at least the read-only F-rule check of Pattern 1) before the approval checkpoint.

### Pitfall 8: the dev server and the first request
`runserver` on port 3200 autoreloads when the merge rewrites files; with the old environment the first request then fails on the missing package. `[INFERRED]` Tell the developer to expect it between the merge and the upgrade.

## Code Examples

Conflict-prediction and display (verified this session):
```bash
git merge-tree --write-tree --name-only HEAD origin/main      # tree id, then the four paths
git show <tree-id>:pyproject.toml | sed -n 1,90p               # merged file with markers
```
Backup, migrate and check (verified on a scratch copy):
```bash
B=src/fomo_db_$(date +%Y%m%d)_pre_phase43.sqlite3
sqlite3 src/fomo_db.sqlite3 ".backup $B" && sqlite3 -readonly "$B" "PRAGMA integrity_check;"   # ok
python manage.py migrate --plan ; python manage.py migrate ; python manage.py migrate --check ; echo $?
sqlite3 -readonly src/fomo_db.sqlite3 "SELECT u.username, p.default_target_type FROM tom_common_preferences p JOIN auth_user u ON u.id=p.user_id ORDER BY u.id;"
```
The pin fix (verified; line numbers from the branch):
```python
PINNED_TOMTOOLKIT = '3.2.2'                                                    # was '3.1.0' (line 2160)
SNAPSHOT = Path(__file__).resolve().parent / 'data' / 'event_form_vs_tomtoolkit_3_2_2.diff'   # line 2162
edited = header.replace(
    f'tomtoolkit {self.PINNED_TOMTOOLKIT}', f'tomtoolkit {self.PINNED_TOMTOOLKIT} (an edited header)', 1
)                                                                              # line 2312
```

## State of the Art

| Old approach | Current approach | Changed | Impact here |
|--------------|------------------|---------|-------------|
| tomtoolkit 3.1.0: one target list for both types, `TARGET_LIST_COLUMNS` | 3.2.x: one type per tab, per-user `Preferences`, `SIDEREAL_DEFAULT_COLUMNS` / `NONSIDEREAL_DEFAULT_COLUMNS` | by 3.2.1 (CONTEXT D-10; issue #1753 describes 0007 to 0012 arriving with 3.2.1) | `ScoutTargetTable` needed `columns.show('origin')`; users need a `Preferences` row |
| 3.2.1 sets `SIDEREAL` for existing users (#1753) | 3.2.2 adds `0013_set_default_target_type` | 2026-12-11 closed | floor is `>=3.2.2`, never 3.2.1 |
| ruff 0.16.9 target py310 | ruff 0.17.6 target py311: `UP017` rewrites `timezone.utc` to `UTC`; `SIM102` now flags an `elif` with a nested `if` | main PR #73 / #70 | 43 files rewritten; one hand fix |
| static files by `runserver` only | WhiteNoise middleware + `collectstatic` under gunicorn | main PR #58 | web path needs the package; management commands do not |
| tomtoolkit base page without Plotly | base page loads Plotly from `cdn.plot.ly` | 3.2.x | plots need browser internet access |

**Deprecated/outdated:** `solsys_code/tests/data/event_form_vs_tomtoolkit_3_1_0.diff` (renamed); the CLAUDE.md lines in item 14.

## Assumptions Log

| # | Claim | Section | Risk if wrong |
|---|-------|---------|---------------|
| A1 | GitHub does not run `pull_request` workflows while a PR has merge conflicts, so PR #43's first CI run follows the push that removes the conflict | item 13 | If it does run, the first run may be red on the old head; low |
| A2 | `runserver` on port 3200 autoreloads on the merge's file changes and fails its next request without whitenoise | Pitfall 8 | The developer is surprised by an error page; low |
| A3 | The scratch "in-place" environment (rebuilt from `uv pip freeze`, without two VCS-installed packages `space-phunk` and `space-rocks`, and with `assist 1.1.11` built `--no-build-isolation`) behaves like the real `devel_fomo311_venv` under `pip install -e '.[dev,deploy]'` | item 4 | The real upgrade may change one more package; the suite result could differ; medium. The plan's own pre-window dry run (`pip install --dry-run -e '.[dev,deploy]'` printed in the checkpoint) covers it |
| A4 | The fresh-environment proof (D-12) can use `uv` as well as `python -m venv` + `pip`; the two resolved the same set today | Standard Stack | Phase 38 used pip; if the developer wants pip literally, results above (pip 22.3.1 dry run) agree |
| A5 | `ruff` on the developer's `PATH` is not what the hook runs; the hook's cached v0.17.6 environment exists offline | item 5 | If the cache is cleared, `pre-commit` needs network once |
| A6 | The planner's dry-run listing of the hand-run's page set (calendar, campaigns, targets, front page) is what the developer wants to see | item 12 | none beyond effort |

## Open Questions (RESOLVED)

Settled by the plan-phase orchestrator on 2026-12-20 under CONTEXT.md's locked decisions, and recorded in `43-CONTEXT.md` under "Post-research notes". Nothing here is open for the planner.

1. **The `CLAUDE.md` `local_settings.py` line is not in a conflict hunk.** It merges without conflict to `main`'s "relative-imported" text; D-04 lists it under the conflict resolutions, while D-03 says the merge commit holds only the minimum edits that resolve the conflicts and CLAUDE.md wording is its own later commit.
   - RESOLVED: the line is corrected in the later CLAUDE.md wording commit with the item 14 edits (D-03 read literally: it is not a conflict resolution). The D-02 merge checkpoint says that the line is knowingly left as `main` has it until that commit.
2. **`SKIP=django-test` on three commits.** The hand-fix commit and the `ruff` and `ruff-format` tool-only commits cannot pass `django-test` while the 3.1.0 pin test is red.
   - RESOLVED: allowed. CLAUDE.md keeps `SKIP=django-test` for a deliberately red commit. The order is hand lint fixes, tool-only `ruff`, tool-only `ruff-format`, then the pin fix (item 6); the suite is run by hand at each of the three commits and its result line goes in the D-30 ledger with the skipped hook and the reason. Putting the pin fix inside a tool-only commit is ruled out by D-07.
3. **Pre-window dry run of the environment upgrade.**
   - RESOLVED: the pause task prints `pip install --dry-run -e '.[dev,deploy]'` from the real checkout before it pauses the cron line, so a package change the rehearsal did not see (assumption A3) is visible at the checkpoint.
4. **One `uv pip compile --python-version 3.11 --extra dev` run chose `tomtoolkit==3.3.0a0` and `numpy==2.4.6`.** No install picked it (`uv pip install` and `pip --dry-run` on 3.11 chose 3.2.2; compiles for 3.12 and 3.14 chose 3.2.2).
   - RESOLVED: D-12's proof is by install, not by compile. Its `pip show` check asserts a final tomtoolkit release, 3.2.2 or later, never a pre-release (written into SYNC-16). The numpy version is recorded in the summary, not asserted, because a later final tomtoolkit may lift the cap.
5. **`.copier-answers.yml` still lists `python_versions: '3.10', '3.11', '3.12'`.**
   - RESOLVED: left as `main` has it (match `main` and nothing more, D-06). A later `copier update` regenerates it.
6. **CLAUDE.md says the CI unit-test step has `coverage erase`; it does not, and never did on this branch.** Only the `django-test` hook has it.
   - RESOLVED: "kept" in D-09 means what the branch has (`--parallel` with `coverage combine` on the CI step). CLAUDE.md's sentence is corrected in the wording commit (written into SYNC-15 and SYNC-24). No `coverage erase` is added to CI.
7. **D-18 says `git merge origin/main` into `issue37-code-only`.** A plain merge there conflicts in the same four files.
   - RESOLVED: `git merge -s ours <merged hash>` in the separate worktree, as Phase 38 did, then the one snapshot commit; the approval checkpoint says so. D-18 names Phase 38's recipe, and this is that recipe.
8. **The installed cron line lacks the WR-16 `rc=0` handling** that the committed example and `check_unattended` print.
   - RESOLVED: not a Phase 43 task. D-17 restores the crontab byte for byte, so the line is left as it is. The orchestrator reports it to the developer in the planning summary; the phase summary repeats it.
9. **If `origin/main` moves before the merge task.**
   - RESOLVED: by D-01. The merge task fetches, records the hash, runs the conflict prediction again if the hash is no longer `e232274e`, and shows the new conflict list at the approval checkpoint. The resolutions in item 1 are for `e232274e`.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python 3.11 | working env, fresh env | yes | 3.11.13 (`/usr/bin/python3.11`; the working env uses it) | none needed |
| uv | 3.14 env, resolves | yes | 0.13.4 (`uv python list` offers CPython 3.14.8, 3.12.15, 3.11.17) | `python -m venv` + pip for 3.11 |
| Python 3.14 | D-13 | via uv download (done in scratch) | 3.14.8 | none |
| C compiler | numpy 2.1.3, assist, rebound sdist builds on 3.14 | yes | gcc 11.5.0 | none (the 3.14 trial needs it) |
| network (PyPI, GitHub) | every install, `gh` | yes | n/a | none |
| gh | PR reads and edits | yes | authenticated (read worked) | none |
| sqlite3 CLI | backup, queries | yes | 3.34.1 | `python -c` with `sqlite3.Connection.backup` |
| Playwright chromium | functional tests | needs `playwright install chromium` per environment | headless shell build 1260 for playwright 1.66.1 | CI runs it |
| pre-commit hook environments | hooks | cached: ruff `v0.17.6` and `v0.16.9` under `~/.cache/pre-commit` | 0.17.6 | `pre-commit` clones from GitHub if missing |
| `flock`, `crontab` | item 10 | yes | util-linux flock, user crontab | none |
| systemd user manager, `fomo.service` | read-only only | running (port 6729) | n/a | never touch (D-26) |

**Missing dependencies with no fallback:** none.
**Missing dependencies with fallback:** Playwright browser build (install into the environment's own `PLAYWRIGHT_BROWSERS_PATH`).

## Proposed Requirements (SYNC-09 onward)

> Minted on 2026-12-20: these are now SYNC-09 to SYNC-25 in `.planning/REQUIREMENTS.md`, where `<MAIN_HASH>` is written "the merged hash" and `<PRE_MERGE_HEAD>` "the pre-merge head". `REQUIREMENTS.md` governs where the wording differs (SYNC-12, SYNC-15, SYNC-16 and SYNC-24 were tightened).

Style follows SYNC-01 to SYNC-08. Per D-05 every comparison with `main` names "`main` at the merged hash recorded in the phase's commit ledger (`e232274e` at planning time)", written `<MAIN_HASH>` below. Decision ids in brackets.

- [ ] **SYNC-09** [D-01, D-02, D-03, D-05]: `main`'s head at merge time (`<MAIN_HASH>`) is merged into `issue37-telescope-runs-calendar` with `git merge` (not rebase) as one merge commit whose parents are the branch head and `<MAIN_HASH>`; `git merge-base --is-ancestor <MAIN_HASH> HEAD` exits 0; the merge commit contains `main`'s changes plus the resolutions of the files that conflicted at that hash and nothing else (no ruff rewrite, no floors edit beyond what `main` carries); the developer approved the resolved diff before the commit.
- [ ] **SYNC-10** [D-04]: The four conflicts are resolved keeping both sides: `pyproject.toml` has every `main` floor and the `deploy` extra plus `timezonefinder>=6.0`, `tblib`, `graphifyy`, the branch's wider `[tool.ruff] exclude` and the `[tool.coverage.run]` `concurrency`/`parallel` keys; `src/fomo/settings.py` has `main`'s WhiteNoise middleware and `WHITENOISE_ROOT` and the branch's absolute `from fomo.local_settings import *` with the `exc.name` guard, the test-only block still above it; `solsys_code/views.py` imports `UTC, date, timedelta` from `datetime`; `CLAUDE.md` carries `main`'s CI-hardening sentence and the 3.11 to 3.14 wording inside the branch's divergence list. `solsys_code.tests.test_settings_api_key_fold` and `test_settings_test_overrides` pass.
- [ ] **SYNC-11** [D-06]: `pyproject.toml` differs from `main`'s at `<MAIN_HASH>` only by the branch-only additions (`timezonefinder>=6.0`, `tblib`, `graphifyy`, the wider ruff `exclude`, the coverage keys): `git diff <MAIN_HASH>:pyproject.toml HEAD:pyproject.toml` shows nothing else, so `requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, the `deploy` extra with `gunicorn>=27.0.1`, `factory_boy >=3.3.3,<3.4`, `ruff>=0.17.6`, `setuptools>=84.2.1`, `setuptools_scm>=10.3.4` and `target-version = "py311"` are all present and no other floor is raised.
- [ ] **SYNC-12** [D-06, D-08]: ruff is 0.17.6 everywhere it is referenced: both `ruff-pre-commit` hooks at `rev: v0.17.6`, the dev extra, and the lint/format commands and D-07 note in `CLAUDE.md`; `pre-commit run ruff --all-files` and `pre-commit run ruff-format --all-files` exit 0 on a second consecutive run with no file changed; `[tool.ruff.lint]` `ignore` and `per-file-ignores` are unchanged from `<MAIN_HASH>`.
- [ ] **SYNC-13** [D-07, D-30]: Each ruff rewrite is a tool-only commit that holds only the output of its named hook command: its changed files are exactly the files that command rewrote (43 for `pre-commit run ruff --all-files`, 2 for `pre-commit run ruff-format --all-files` at planning time), and re-running the command on the commit's parent gives the identical tree. No hand edit is inside either commit, and the commit message names the command.
- [ ] **SYNC-14** [D-08]: The ruff findings the hook cannot fix (the two `F821` in `solsys_code/solsys_code_observatory/tests/test_utils.py` and the `SIM102` in `solsys_code/tests/test_pre_executed_notebooks.py` at planning time) are fixed in the code in hand commits that come before the tool-only commits; none changes behavior; if any touches a module in CLAUDE.md's notebook map its paired artifact is in the same plan.
- [ ] **SYNC-15** [D-09]: CI and hooks follow `main`'s files at `<MAIN_HASH>` with the branch's divergences kept: matrix `['3.11', '3.12', '3.14']`, the job and step `timeout-minutes`, the ObsCodes seed steps, and no `sudo apt-get update` outside the docs build's pandoc step; and `--exclude-tag ephemeris_segfault` on every test step, `--parallel` with `coverage combine` on the CI unit-test step, `coverage erase`/`combine` and `--exclude-tag migration` on the `django-test` hook, the smoke test serial, and the `docs/notebooks/pre_executed/` hook path.
- [ ] **SYNC-16** [D-10, D-12]: In a brand-new Python 3.11 environment that installed the dev extras from the merged tree, `pip show` reports tomtoolkit 3.2.2 or later (a final release), whitenoise 6.12.0 or later and ruff 0.17.6 or later, and `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` and `python manage.py test --tag functional` both end `OK`; no skip decorator, `skipTest`, `expectedFailure` or new tag was added: `git diff <PRE_MERGE_HEAD> HEAD -- solsys_code` adds none other than what `main` brought.
- [ ] **SYNC-17** [D-11]: `43-OVERRIDE-COMPARISON.md` compares the three `tom_calendar` overrides (and the two other shadowed templates, `tom_common/index.html` and `tom_targets/partials/module_buttons.html`) with tomtoolkit 3.2.2's installed files and records the result; `EventFormHeaderMatchesUpstreamTest` is pinned to 3.2.2 with its snapshot renamed and regenerated and passes.
- [ ] **SYNC-18** [D-13, D-14]: The unit suite passes in a throwaway Python 3.14 environment that installed the dev extras from the merged tree, before any push; a 3.14 failure in `timezonefinder`, `h3`, `cffi`, `flatbuffers`, `tblib` or `graphifyy` was put to the developer, not pinned or dropped.
- [ ] **SYNC-19** [D-15, D-16]: The developer database is on tomtoolkit 3.2.2's schema: the migration was first run on a scratch copy and its result stated; the real database was backed up (`.backup` plus `PRAGMA integrity_check` returning `ok`, backup ignored by git) before `python manage.py migrate`; `python manage.py migrate --check` exits 0; every row of `tom_common_preferences` has `default_target_type` equal to `settings.TARGET_TYPE` (`NON_SIDEREAL`), and the rows changed (none expected) are listed in the summary.
- [ ] **SYNC-20** [D-17]: The `run_unattended` cron line was paused for one window that covered the environment upgrade, the backup and the migrate, and the crontab afterwards is byte-identical to the saved copy (`cmp` succeeds, no `#PHASE43-PAUSED` line); the summary states when the pause started and ended.
- [ ] **SYNC-21** [D-22, D-23, D-24]: `docs/deploy/gunicorn_systemd.rst` gains a short section on the unattended cron line that links to the runbook, the runbook's "Setting it up on a fresh host" links back for the web-process side, a fact both pages need is stated once, and `deploy/cron/fomo.crontab.example` has `main`'s monthly `refresh_obscodes` line and `/var/lock/fomo` wording consistent with runbook step 1; `solsys_code.tests.test_runbook_fresh_host` and `solsys_code.tests.test_check_unattended` pass and these edits are commits after the merge commit.
- [ ] **SYNC-22** [D-25, D-26]: The branch was run once under gunicorn from this checkout with `deploy/gunicorn.conf.py` on a port other than 6729, `DEBUG=False`, collected static files and a copy of the database, the developer looked at the calendar, campaign, target-list and front pages, and `src/fomo/local_settings.py` is unchanged afterwards; `deploy/install_service.sh` and `deploy/refresh_obscodes.sh` were not run (the mtimes of `~/.config/systemd/user/fomo.service` and `~/.cache/sorcha/ObsCodes.json` are the same before and after).
- [ ] **SYNC-23** [D-18, D-19, D-21]: `issue37-code-only` carries `<MAIN_HASH>` as an ancestor and one snapshot commit whose tree equals the branch's outside `.planning/` (`git diff --quiet issue37-telescope-runs-calendar origin/issue37-code-only -- . ':(exclude).planning'`), pushed with a plain push after approval; `issue37-telescope-runs-calendar` is pushed with a plain push at the same checkpoint; draft PR #43 stays a draft, its six checks (`build (3.11)`, `build (3.12)`, `build (3.14)`, `functional-tests`, `pre-commit-ci`, `build` for the docs) pass, and its body has a short v2.5 section approved by the developer from `43-PR43-BODY.md` with the "stays a draft" sentence made true.
- [ ] **SYNC-24** [D-04, D-08, Claude's Discretion]: `CLAUDE.md`, `.planning/codebase/*.md` and (only if edited anyway) `docs/installation.rst` name ruff 0.17.6, the Python 3.11 floor and the 3.11 to 3.14 CI range, and every `local_settings.py` mention carries `src/fomo/local_settings.py` and says the branch imports it as `fomo.local_settings` (the lines of item 14).
- [ ] **SYNC-25** [D-30]: `43-COMMIT-LEDGER.md` records `<MAIN_HASH>`, the pre-merge head, the merge commit, and for every later commit outside `.planning/` its hash, kind (`merge`, `tool-only`, `hand`, `docs`, `snapshot`), the command for a tool-only row, the hooks skipped and the suite line after it, so the re-verification phase can read it without re-deriving anything.

## Validation Architecture

> `workflow.nyquist_validation` was not read as `false` (the orchestrator states Nyquist validation is on for this project), so this section is included.

### Test framework
| Property | Value |
|----------|-------|
| Framework | Django's test runner (`python manage.py test`), Django 5.2, tomtoolkit 3.2.2 after the upgrade; coverage 7.18 |
| Config file | `pyproject.toml` (`[tool.coverage.run]`), `src/fomo/settings.py` (test-only block, `if len(sys.argv) > 1 and sys.argv[1] == 'test':`) |
| Quick run command | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel` (the hook's set; 2690 tests, about 25 s on 32 cores) |
| Full suite command | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` (2708 tests, about 18 s on 3.11, about 100 s on 3.14) then `python manage.py test --tag functional` (15 tests, about 19 s, needs `playwright install chromium`) |
| Targeted | `python manage.py test solsys_code.tests.test_calendar_template.EventFormHeaderMatchesUpstreamTest solsys_code.solsys_code_observatory.tests.test_utils solsys_code.tests.test_runbook_fresh_host solsys_code.tests.test_check_unattended solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_pre_executed_notebooks` |

### Phase requirements to checks
| Req | Behavior | Check type | Command or evidence | Exists? |
|-----|----------|-----------|---------------------|---------|
| SYNC-09 | one merge commit, parents, ancestor | git shell | `git cat-file -p <merge> | grep '^parent'` has two parents; `git merge-base --is-ancestor <MAIN_HASH> HEAD`; `git merge-tree --write-tree <p1> <p2>` conflict list equals the files whose content differs | new script, Wave 0 |
| SYNC-10 | four resolutions | test + grep | `python manage.py test solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_settings_test_overrides`; `grep -n 'from fomo.local_settings import' src/fomo/settings.py`; `grep -n 'from datetime import UTC, date, timedelta' solsys_code/views.py`; developer checkpoint on the diff | tests exist; greps new |
| SYNC-11 | floors | git shell | `git diff <MAIN_HASH>:pyproject.toml HEAD:pyproject.toml` (only branch-only lines) | new |
| SYNC-12 | ruff 0.17.6, clean | hook run | `grep -c 'rev: v0.17.6' .pre-commit-config.yaml` is 2; `pre-commit run ruff --all-files && pre-commit run ruff-format --all-files` exit 0 with `git diff --quiet` after; `git diff <MAIN_HASH> HEAD -- pyproject.toml` shows no `ignore` changes | commands exist |
| SYNC-13 | tool-only purity | git shell | ledger rows + `git diff --stat`, worktree re-run tree compare (item 6) | new |
| SYNC-14 | hand fixes | hook + test | `pre-commit run --files <the two files>` Passed/Passed; `python manage.py test solsys_code.solsys_code_observatory.tests.test_utils solsys_code.tests.test_pre_executed_notebooks` OK | tests exist |
| SYNC-15 | CI/hook divergences | grep | per-file greps for each divergence in the list (item 2 table); `check-github-workflows` hook | new greps |
| SYNC-16 | fresh env, suite | environment + suite | `pip show tomtoolkit whitenoise ruff` in the fresh env; both full-suite commands end `OK`; `git diff <PRE_MERGE_HEAD> HEAD -- solsys_code | grep -E '^\+.*(skip|expectedFailure|@tag)'` | commands exist |
| SYNC-17 | override note, pin | test + doc | the targeted class above; `43-OVERRIDE-COMPARISON.md` present and names all five files | test exists |
| SYNC-18 | 3.14 | environment + suite | `uv venv --python 3.14` env, full unit command `OK`; checkpoint record | commands exist |
| SYNC-19 | database | shell + developer | backup + `PRAGMA integrity_check` = `ok`; `migrate --check` exit 0; the two queries of item 9 (all `NON_SIDEREAL`, 0 users without a row) | commands exist |
| SYNC-20 | crontab | shell | `cmp -s` of saved and current `crontab -l`; no `^#PHASE43-PAUSED`; start and end times in the summary | commands exist |
| SYNC-21 | docs one procedure | tests + build + developer read | the two test modules above; `sphinx-build -T -E -b html ./docs docs/build/html` (CI does it; locally optional) | tests exist |
| SYNC-22 | hand-run | developer checkpoint + stat | `curl -s -o /dev/null -w '%{http_code}'` for `/`, `/calendar/`, `/campaigns/`, `/targets/`, a static file; `stat -c %y` of the two protected paths before and after | new |
| SYNC-23 | PR and CI | gh + git | `gh pr checks 43` six `pass`; `git diff --quiet ...`; `gh pr view 43 --json isDraft` true; body file approved | commands exist |
| SYNC-24 | wording | grep | `grep -rn -E '0\.16|3\.10|py310' CLAUDE.md .planning/codebase` reports only history lines the plan chose to keep | new |
| SYNC-25 | ledger | git shell | every hash in the ledger resolves (`git cat-file -e`), kinds match `git diff --stat` shapes | new |

### Sampling rate
- **Per task commit:** the targeted command for that task (under 30 s) plus `git status --short`.
- **Per plan wave:** the hook's quick run command (about 25 s) in the upgraded environment; `pre-commit run --all-files` with `SKIP=django-test` before it.
- **Phase gate:** full suite + functional suite green in the fresh 3.11 environment, the 3.14 unit run green, `pre-commit run --all-files` clean, `gh pr checks 43` all six green, before `/gsd-verify-work`.

### Wave 0 gaps
- [ ] `43-check.sh` (shell, `bash 43-check.sh <check>`), modelled on `42-check.sh`: git-evidence checks for SYNC-09, 11, 13, 15, 24, 25 (the pattern Phase 42 used; no Django import, no database open).
- [ ] No new Django test file is required: every behavior-level requirement is covered by an existing test class listed above (verified green in the trial after the two fixes).

## Security Domain

`security_enforcement` is not set to `false` in what the orchestrator provided; included.

### Applicable ASVS categories
| ASVS category | Applies | Standard control |
|---------------|---------|------------------|
| V2 Authentication / V3 Session | partly (login breaks if the schema lags the code: item 4) | migrate immediately after the upgrade; verify a login on the hand-run copy |
| V4 Access control | no change | unchanged (`AUTH_STRATEGY='READ_ONLY'`) |
| V5 Input validation | no new input surface | n/a |
| V6 Cryptography | no change | `SECRET_KEY` stays in `local_settings.py` (never in git) |
| V14 Configuration | yes | `DEBUG=False` for the hand-run via a scratch settings module, not by editing `local_settings.py`; no secret in committed files, PR body, ledger or notebook output |

### Known threat patterns
| Pattern | STRIDE | Standard mitigation |
|---------|--------|---------------------|
| Publishing `.planning/`, a database, `local_settings.py` or `reqgroup_*.json` on the PR branch | Information disclosure | the snapshot leak check (item 13); `git ls-files` grep before the commit |
| A secret copied into a doc or PR body (the heartbeat URL is a credential) | Information disclosure | never copy values out of `local_settings.py`; the runbook test already forbids UUID-like strings on that page |
| A force-push or history rewrite on a public PR branch | Tampering | plain pushes only (D-18, D-21) |
| A production unit file or shared cache overwritten by `install_service.sh` / `refresh_obscodes.sh` | Tampering / denial of service | D-26; before and after `stat` of the two paths |
| The developer database written by a trial or by the hand-run | Tampering | `FOMO_DATABASE_PATH` on a `.backup` copy; backup with integrity check before the real migrate |
| A tick racing the pip upgrade or the migrate | Denial of service | pause plus `flock -w` wait (item 10) |
| Third-party script (`cdn.plot.ly`) now loaded by tomtoolkit's base page | Tampering | upstream's choice; `[INFERRED]` note only, no action in this phase |

## Sources

### Primary (HIGH confidence; commands run this session)
- `git merge-tree`, `git merge` and `git diff` in the real repo (read-only) and in the scratch clone `/home/tlister/.claude/jobs/98661793/tmp/research43/clone` (trial).
- Installed packages: `/home/tlister/venv/devel_fomo311_venv` (tomtoolkit 3.1.0) and `/home/tlister/venv/fomo311_venv` (tomtoolkit 3.2.2), read with `diff`, `cat`, `grep` only.
- Scratch environments built with `uv 0.13.4`: Python 3.11.13 fresh, 3.14.8 fresh, 3.11.13 in-place; `pip 22.3.1 install --dry-run --report`; `uv pip compile --python-version 3.11/3.12/3.14`.
- `ruff 0.17.6` and `0.16.9` binaries from `~/.cache/pre-commit/repozv2noca6` and `repof44_zo6b`; `pre-commit run` in the scratch clone with `PRE_COMMIT_HOME` on scratch.
- `gh pr view 43`, `gh pr checks 43`, `gh issue view 1753 -R TOMToolkit/tom_base`; `git ls-remote origin`; `crontab -l`.
- `gsd-tools query package-legitimacy check`.
- Repo files read: `CLAUDE.md`, `.pre-commit-config.yaml`, all four workflow files, `src/fomo/settings.py`, `solsys_code/apps.py`, `solsys_code/unattended.py` (lock code), `solsys_code/tests/test_runbook_fresh_host.py`, `test_check_unattended.py`, `test_calendar_template.py`, `docs/runbooks/telescope_runs_calendar.rst`, `deploy/cron/fomo.crontab.example`, `origin/main:docs/deploy/*.rst`, `origin/main:deploy/*`, Phase 38 and Phase 42 plan, summary and check files.

### Secondary (MEDIUM)
- Phase 38 documents (`38-01-PLAN.md`, `38-03-PLAN.md`, `38-04-PLAN.md`, `38-06-SUMMARY.md`) for the recipes, trusted because they were executed.

### Tertiary (LOW / assumed)
- GitHub's behavior for conflicting PRs (A1); `runserver` autoreload behavior (A2).

## Metadata

**Confidence breakdown:**
- Merge resolution and conflicts: HIGH. Resolved, built, linted and tested in a scratch merge; the real merge may differ only if `origin/main` moves.
- tomtoolkit 3.1.0 to 3.2.2: HIGH for what changed (read from both installed trees); MEDIUM for "nothing else breaks", since only the suite and a handful of page requests were exercised.
- Ruff and commit ordering: HIGH, measured with the pinned binary and the real hooks in a scratch clone.
- Cron/database/hand-run: HIGH on scratch copies; the real run is a plan task.
- Documentation reconciliation: MEDIUM: facts are read, the wording is the planner's.

**Scratch material kept for the planner** (not in the repo): `/home/tlister/.claude/jobs/98661793/tmp/research43/` holds the scratch clone (`clone`, `clone_prefix` worktree), the environments `envs/py311`, `envs/py314`, `envs/inplace311`, logs (`suite_*.log`, `hook_*.log`, `functional_py311.log`), the database copies in `db/`, and the scripts in `scripts/` (`runenv.sh`, `run_suite.sh`, `run_hook.sh`). About 11 GB; safe to delete.

**Research date:** 2026-12-20
**Valid until:** the day `origin/main` moves past `e232274e9e93f259f78622093af337ffeaca15de` (re-run `git merge-tree` then), otherwise about 7 days (PyPI resolutions drift: ruff, Django, sorcha).






