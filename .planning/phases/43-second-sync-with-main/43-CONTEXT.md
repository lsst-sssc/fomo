# Phase 43: Second sync with main - Context

**Gathered:** 2026-12-20
**Status:** Ready for planning

<domain>
## Phase Boundary

Merge `origin/main` into `issue37-telescope-runs-calendar` a second time, with one merge commit, and
adopt exactly what `main` now requires: `requires-python >=3.11`, `tomtoolkit>=3.2.2`,
`whitenoise>=6.12.0`, the `deploy` extra (gunicorn), `factory_boy >=3.3.3`, the newer setuptools floors,
ruff 0.17.6 with `target-version = "py311"`, and `main`'s CI changes (a Python 3.11 / 3.12 / 3.14 matrix,
job and step timeouts, the ObsCodes seed step). Get the full suite green on that tree without skipping
anything, move the developer database to tomtoolkit 3.2.2's schema, reconcile `main`'s new deployment
guide with the branch's runbook, and refresh draft PR #43 so `main`'s CI runs on the branch's code.

`main` was `e232274e` at discuss time (36 files changed since the Phase 38 merge of `a910c17`; merge base
`a910c178`). Phase 43 merges whatever `main`'s head is when the merge task runs (D-01).

Locked at milestone start and still in force (ROADMAP.md "Locked constraints"): merge, never rebase;
match `main`'s floors and nothing more (Django, astropy, sorcha and the other scientific dependencies
wait for DEP-01); fix tests, never skip; PR #43 stays a draft; `git branch --show-current` before any
branch-implicit git command; paired docs are part of the deliverable.

Not in this phase: re-running the verification reports the sync makes stale (a separate phase follows,
D-27); merging PR #43; any dependency bump beyond `main`'s floors; the healthcheck alert noise recorded
as a todo on 2026-12-21; closing Phase 34's open human item in its archived report.

</domain>

<decisions>
## Implementation Decisions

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

</decisions>

<post_research>
## Post-research notes (added by /gsd-plan-phase, 2026-12-20)

`43-RESEARCH.md` rehearsed the merge in a scratch clone. Nothing here changes a decision above. It
corrects facts the decisions quote, and records how the plan-phase orchestrator settled the research's
open questions under those decisions. The developer sees each of these again at the D-02 or D-18
checkpoint, before anything is committed to the real branch or pushed.

### Facts corrected by measurement
- **numpy (D-10, "The developer machine").** tomtoolkit 3.2.2 requires `numpy>1.24,<2.2`, so a fresh
  environment resolves numpy 2.1.3 on Python 3.11, 3.12 and 3.14, not 2.4. D-10's "by numpy 2.4" case
  does not arise in this phase.
- **Migrations (D-15, D-16, "The developer machine").** tomtoolkit 3.2.2 adds `tom_common` 0007 to 0013
  (0013 is the fix for TOMToolkit/tom_base#1753) and `tom_dataproducts` 0021, not `tom_common` 0007 to
  0012.
- **Override path (D-11).** The event form override is
  `src/templates/tom_calendar/partials/event_form.html`.
- **Ruff counts ("State of the two branches").** On the merged tree the pinned hook makes 871 `UP017`
  rewrites in 43 Python files (10 of them not tests), followed by a 2-file format pass that is follow-on,
  not a style change. The hooks do not rewrite any notebook. Three findings need a hand fix.
- **CI (D-09).** The CI unit-test step has `--parallel` and `coverage combine` and has never had
  `coverage erase`; only the `django-test` hook has it. "Kept" in D-09 means what the branch has.
  CLAUDE.md's sentence that says the CI step has `coverage erase` is corrected in the wording commit.
- **Commits ahead (D-21).** 400, not 398.
- **Suite failures on the merged tree.** Two, both fixed in FOMO code (D-10): `timezone.utc` left in
  `solsys_code/solsys_code_observatory/tests/test_utils.py` after `main` dropped the import, and the
  `event_form.html` pin test still naming tomtoolkit 3.1.0.

### Open questions settled under the decisions
- **CLAUDE.md's `local_settings.py` line (D-04, D-03).** The line is not inside a conflict hunk; it
  merges without conflict to `main`'s wording. Under D-03 the merge commit holds only conflict
  resolutions, so the line is corrected in the later CLAUDE.md wording commit, and the merge checkpoint
  says so.
- **Commit order and the `django-test` hook (D-07, D-08).** The hand lint fixes (three findings in two
  files the rewrite does not touch) are committed before the tool-only commits, so the pinned hook ends
  clean. The tomtoolkit pin fix edits `test_calendar_template.py`, one of the 43 rewritten files, so it
  is committed after them. The suite has one known failing test (the 3.1.0 pin) until then, so the
  hand-fix commit and the two tool-only commits use `SKIP=django-test` (CLAUDE.md keeps that for a
  deliberately red commit); the suite is run by hand at each and its result line goes in the D-30
  ledger.
  The tool-only `ruff` commit also skips the `ruff-format` hook (found at planning, 2026-12-21): run at
  commit time it would reformat two of the staged files inside that commit, and their reformat is the
  next tool-only commit's whole content. The ledger records each skipped hook and why.
- **The pause window (D-17).** The merged tree can tick on tomtoolkit 3.1.0 with no whitenoise
  installed (only the web process fails), so the window does not have to start at the merge commit. It
  covers the environment upgrade, the backup and the migrate. The pause task prints a dry run of the
  install before it pauses.
- **Fresh-environment check (D-12).** `pip show` must report a final tomtoolkit release (3.2.2 or
  later, never a pre-release).
- **`.copier-answers.yml`.** Left as `main` has it.
- **Snapshot merge form (D-18).** `git merge -s ours` of the merged hash into `issue37-code-only`, as
  Phase 38 did, because a plain merge conflicts in the same four files; then the one snapshot commit.
- **The installed cron line** lacks the `rc=0` handling the committed example has. Not this phase's
  (D-17 restores the crontab byte for byte); reported to the developer in the planning summary.
- **Requirement ids.** SYNC-09 to SYNC-25 were written into `.planning/REQUIREMENTS.md` on 2026-12-20.

</post_research>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Milestone scope and locked constraints
- `.planning/ROADMAP.md` §"v2.5 Main Sync & Consolidation" → "Locked constraints" and §"Phase 43: Second
  sync with main" — read after the D-28 edits.
- `.planning/REQUIREMENTS.md` §"Sync with main (SYNC)" (SYNC-01..08, the wording D-05 corrects for the new
  requirements), §"v2 Requirements" (DEP-01) and §"Out of Scope".
- `.planning/STATE.md` §"Blockers/Concerns" (the PR #58 `local_settings` import item) and §"Operator Next
  Steps" (the inputs listed at the Phase 38 UAT).
- `.planning/v2.5-MILESTONE-AUDIT.md` — the stale-report finding that led to D-27, the PR #43 lag, and the
  crontab-example item D-23 takes.

### The first sync (the recipe this phase repeats)
- `.planning/phases/38-sync-with-main/38-CONTEXT.md` — D-01 to D-12, carried here as D-02 to D-04, D-08,
  D-18.
- `.planning/phases/38-sync-with-main/38-REVIEW.md` §WR-02 — why the absolute `fomo.local_settings` import
  must survive (D-04).
- `.planning/phases/38-sync-with-main/38-UAT.md` test 5 — the developer's decision to do this sync, and
  the "main at the merge" reading D-05 makes explicit.
- `.planning/phases/38-sync-with-main/38-01-SUMMARY.md` and `38-03-SUMMARY.md` — how the merge commit was
  made, the fresh-environment proof, the database backup and migrate, the crontab pause and restore.
- `.planning/phases/38-sync-with-main/38-OVERRIDE-COMPARISON.md` — the form D-11's note follows.
- `.planning/phases/38-sync-with-main/38-PR43-BODY.md` and `38-04-SUMMARY.md`, `38-06-SUMMARY.md` — the
  snapshot recipe and the body file D-18 and D-19 repeat.

### What `main` has (read from git, not from memory)
- `origin/main:pyproject.toml` — the floors in D-06.
- `origin/main:.pre-commit-config.yaml` — `ruff-pre-commit` rev `v0.17.6`.
- `origin/main:.github/workflows/testing-and-coverage.yml`, `smoke-test.yml`, `build-documentation.yml`,
  `pre-commit-ci.yml` — the matrix, timeouts and ObsCodes seed step (D-09).
- `origin/main:src/fomo/settings.py` — the WhiteNoise lines and the relative import D-04 does not take.
- `origin/main:CLAUDE.md` — the Conventions wording D-04 merges.
- `origin/main:docs/deploy/deploy.rst`, `origin/main:docs/deploy/gunicorn_systemd.rst`,
  `origin/main:deploy/gunicorn.conf.py`, `origin/main:deploy/install_service.sh`,
  `origin/main:deploy/refresh_obscodes.sh` — the deployment guide and scripts (D-22 to D-26).
- `main` commit `f2acfb89` — what tomtoolkit 3.2.2 changed for `main`'s own tests and tables (D-10).
- https://github.com/TOMToolkit/tom_base/issues/1753 — the 3.2.1 migration fault behind D-16.

### The branch's operations docs
- `docs/runbooks/telescope_runs_calendar.rst` §"How do I run everything unattended?" and §"Setting it up
  on a fresh host" — the sections D-22 edits.
- `deploy/cron/fomo.crontab.example` — the file D-23 edits.
- `solsys_code/tests/test_runbook_fresh_host.py`, `solsys_code/tests/test_check_unattended.py` — tests
  that pin the runbook section and the cron line `check_unattended` prints.
- `CLAUDE.md` (branch) §"Commands", §"Testing", §"Conventions" — the D-07 note, the divergence list, the
  branch-verification rule and the paired-docs rule.

### Re-verification (the phase that follows)
- `.planning/phases/42-re-verify-the-v2-4-phases/42-CONTEXT.md` (D-01 to D-17) and
  `.planning/phases/42.1-re-verification-fixes/42.1-CONTEXT.md` (D-23, the delta rule D-07 serves).
- `.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md`, `42-check.sh`,
  `42-REVERIFY-LEDGER.md` — the machinery D-27 reuses.

### PR #43
- GitHub PR #43 "Telescope runs calendar (issue #37)", draft, head `issue37-code-only` at `8cb2d2f1`
  (2026-10-09), base `main`. Read its current body before editing it.

</canonical_refs>

<code_context>
## Existing Code Insights

### State of the two branches (scouted 2026-12-20)
- `origin/main` is `e232274e` (PR #79, tomtoolkit 3.2.2); merge base `a910c178`; 36 files changed on
  `main` since then (+1052 / -54). `git merge-tree --write-tree --name-only HEAD origin/main` predicts
  four conflicts: `CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py`. The
  workflows, `.pre-commit-config.yaml`, `.gitignore`, `docs/index.rst`, `docs/installation.rst` and
  `solsys_code/solsys_code_observatory/utils.py` merge without conflict.
- `main` added `deploy/gunicorn.conf.py`, `deploy/install_service.sh`, `deploy/refresh_obscodes.sh`,
  `docs/deploy/`, `docs/scout_kafka_bridge_feasibility.md`, `solsys_code/tests/data/ObsCodes.json.gz`,
  front-page logos and CSS, a numpy 2.4 fix in `solsys_code/ephem_utils.py`
  (`orbit_data[col][0]`), and `timezone.utc` → `UTC` in `forms.py`, `views.py` and the observatory
  `utils.py`. The branch already has `deploy/cron/` and `deploy/logrotate/`.
- ruff 0.17.6 with `--target-version py311`, run with `uvx ruff@0.17.6 check --select UP --statistics`
  over `solsys_code`, `src` and `docs/notebooks`: 921 `UP017` findings (`timezone.utc`, fixed
  automatically), in 47 Python files of which 13 are not tests, plus five pre-executed notebooks. The 17
  `UP031` findings are all in `docs/notebooks/ESO_How_to_download_data.ipynb`, which the branch's
  `[tool.ruff] exclude` already skips. Hand-made lint fixes are expected to be few.
- Installed in the working environment: Python 3.11.13, tomtoolkit 3.1.0, ruff 0.16.10, Django 5.2.17,
  numpy 2.1.3, timezonefinder 8.2.5. A fresh environment will resolve numpy 2.4 or later.
- Every workflow triggers only on a push to `main` or a pull request into `main`; the smoke test runs on
  a schedule on `main`. PR #43 is therefore the only route by which CI runs the branch's code. Its last
  run (2026-10-09) was green on 3.10, 3.11 and 3.12.
- `main`'s own CI is green on 3.11, 3.12 and 3.14 at `e232274e`, so tomtoolkit, sorcha, ASSIST and
  REBOUND already work on 3.14. uv offers CPython 3.14.8 for download.

### The developer machine
- The developer database (`src/fomo_db.sqlite3`, about 2 MB) has five users (AnonymousUser, sssc_admin,
  talister, wr06tmp, look_admin), 126 non-sidereal and 20 sidereal targets, and `tom_common` migrations
  applied through 0006. tomtoolkit 3.2.x adds 0007 to 0012 (per-user preferences).
- The crontab runs `run_unattended` every 15 minutes from this checkout with
  `/home/tlister/venv/devel_fomo311_venv/bin/python`, under `flock`, logging to
  `/var/log/fomo/unattended.log`. A tick takes about 150 to 250 seconds.
- `fomo.service` (gunicorn on port 6729) runs from `~/git/fomo_fresh` with the `fomo311_venv`
  environment. That is `main`'s deployment and is not this phase's to touch (D-26).
- A development server from this checkout is running on port 3200; it needs a restart after the
  environment upgrade, which is the developer's to do.

### Reusable Assets
- Phase 38's plans and summaries: the merge task with its approval checkpoint, the fresh-environment
  proof, the backup-and-migrate task, the crontab pause and restore, the snapshot worktree recipe.
- `FOMO_DATABASE_PATH`: points Django at another database file, used by D-15's trial.
- `docs/notebooks/fomo_nb_utils.py` scratch-database helpers, if the hand-run in D-25 wants a copy to
  read.

### Established Patterns
- Lint and format go through `pre-commit run`, so the enforced ruff version is the one that runs
  (Phase 30 D-05 to D-07, Phase 38 D-08).
- A pure reformat or automatic rewrite is not a behaviour change and does not trigger the paired-docs
  rule (Phase 38 scope note). A notebook whose source ruff rewrites is not re-executed for that alone;
  the notebook guard test must still pass.
- `.planning`-only commits use `SKIP=django-test git commit`; code commits run the full hook (about 80
  seconds). The GSD commit helper is not used for commits that run the hook.

### Integration Points
- `pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/*.yml` — floors, ruff rev, CI.
- `src/fomo/settings.py` — WhiteNoise middleware, `WHITENOISE_ROOT`, the `local_settings` import.
- `CLAUDE.md` and `.planning/codebase/*.md` — the D-07 note, the Python range, the divergence list.
- `docs/deploy/gunicorn_systemd.rst`, `docs/runbooks/telescope_runs_calendar.rst`,
  `deploy/cron/fomo.crontab.example` — the reconciliation.
- Any branch test or table that assumes sidereal and non-sidereal targets share one target list
  (`main` had to change its Scout target-list tests for this).

### Questions for the researcher
- What else tomtoolkit 3.1.0 → 3.2.2 changes that the branch touches: `tom_calendar`, `tom_targets`
  tables and templates the branch overrides or extends, and any new required setting. A web search found
  no release notes; read the installed package and the upstream repository.
- Whether the merged tree can run `run_unattended` on tomtoolkit 3.1.0 for the short time before the
  environment is upgraded (D-17).
- Whether the pinned ruff hooks rewrite `.ipynb` sources, and how that meets the hook that clears
  notebook output outside `docs/notebooks/pre_executed/` and the notebook guard test.
- Which `timezonefinder` release each Python version resolves. Its 9.1.0 changelog says it needs
  Python 3.12 or later and ships stable-ABI wheels; this was not confirmed on PyPI. The 3.11 job may run
  an older release than the 3.12 and 3.14 jobs.
- Whether `check_unattended` or its tests compare against `deploy/cron/fomo.crontab.example`, so D-23's
  edit does not break them.

</code_context>

<specifics>
## Specific Ideas

- The merge checkpoint shows the resolved diff of each conflicting file and the recorded `main` hash.
- The pause task says in plain words when the cron line is paused and when it is restored, because each
  missed tick is a missed heartbeat ping and the developer is already getting alert email (see the todo
  under Deferred Ideas).
- The hand-run of gunicorn is for the developer's eyes: the calendar, the campaign pages, the target
  list (which now shows one target type at a time) and the front page with `main`'s new logos.
- The PR body's v2.5 section is a few lines for an evaluator, not a changelog.
- The developer filed TOMToolkit/tom_base#1753, so the trial migrate's result on the five existing users
  is worth stating plainly in the summary, whichever way it comes out.

</specifics>

<deferred>
## Deferred Ideas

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

</deferred>

---

*Phase: 43-Second sync with main*
*Context gathered: 2026-12-20*
