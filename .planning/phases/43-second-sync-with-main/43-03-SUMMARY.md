---
phase: 43-second-sync-with-main
plan: 03
subsystem: infra
tags: [tomtoolkit, migrations, sqlite, cron, pip, preferences]
status: complete

requires:
  - phase: 43-02
    provides: the merged tree (c940d2d0) whose pyproject floors need tomtoolkit 3.2.2, whitenoise and gunicorn
provides:
  - a fresh Python 3.11 environment at $HOME/venv/fomo_phase43_fresh (kept for 43-07 and /gsd-verify-work)
  - the working environment devel_fomo311_venv on tomtoolkit 3.2.2, whitenoise 6.12.0, gunicorn 27.0.1, ruff 0.17.8
  - src/fomo_db.sqlite3 migrated (tom_common 0007 to 0013, tom_dataproducts 0021) with a dated, git-ignored backup
  - a crontab byte-identical to the original after a 31-second pause window
  - the start state of 43-04 (the suite runs again, red on exactly two known faults)
affects: [43-04, 43-05, 43-07, 44]

plan_head_before: fd82f43c7085b59e7011e22dc18dc647d149edf4
plan_head_after: fd82f43c7085b59e7011e22dc18dc647d149edf4
actuals:
  tokens: 0        # no tracked file changed; the SUMMARY is the plan's only repository output
  tasks: 3
  commits: 0       # MEASURED from the plan-start HEAD above; legitimate zero (no tracked file changes by design)

tech-stack:
  added: []
  patterns:
    - "trial on a sqlite3 .backup copy with the resolved DATABASES NAME printed first, then backup and real migrate inside a cron-pause window"
    - "the pause window opens only after a second dry run equals the listing the developer approved"

key-files:
  created: []
  modified: []

key-decisions:
  - "Developer approved the window at 2026-12-21T21:24:35Z (13:24:35 PST); answer: \"Approve: run it now\" (the plan's approve option). No revision and no later time was requested."
  - "The cron line was paused at 2026-12-21T13:25:36-08:00 and restored at 2026-12-21T13:26:07-08:00 (31 seconds); 0 quarter-hour ticks missed."

requirements-completed: [SYNC-19, SYNC-20, SYNC-10]

coverage:
  - id: D1
    description: "Fresh Python 3.11 environment installs .[dev] with tomtoolkit 3.2.2, whitenoise 6.12.0, ruff 0.17.8; pip check clean"
    requirement: SYNC-19
    verification:
      - kind: other
        ref: "Task 1 automated verify, first block (OK: fresh venv has tomtoolkit ...), run in the earlier session"
        status: pass
    human_judgment: false
  - id: D2
    description: "Migration trial on a copy first, backup then real migrate; every user's default target type is NON_SIDEREAL with a Preferences row"
    requirement: SYNC-19
    verification:
      - kind: other
        ref: "Task 1 second verify block (trial) and Task 3 second verify block (real): OK: real database backed up and migrated, every user NON_SIDEREAL with a row"
        status: pass
    human_judgment: false
  - id: D3
    description: "One short cron-pause window; crontab restored byte for byte; both times and ticks missed recorded; no tick started inside the window"
    requirement: SYNC-20
    verification:
      - kind: other
        ref: "Task 3 first verify block: OK: crontab restored byte for byte, window times recorded, dry run repeated before the pause; unattended log has no START between the two times"
        status: pass
    human_judgment: false
  - id: D4
    description: "The two SYNC-10 settings test modules pass with whitenoise installed"
    requirement: SYNC-10
    verification:
      - kind: test
        ref: "python manage.py test solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_settings_test_overrides: Ran 16 tests, OK"
        status: pass
    human_judgment: false
  - id: D5
    description: "The hook's command run by hand fails on exactly the two known faults (start state for 43-04 and 43-05)"
    requirement: SYNC-10
    verification:
      - kind: test
        ref: "Task 3 fourth verify block: Ran 2690 tests, FAILED (failures=1, errors=1), the two known ids only"
        status: pass
    human_judgment: false
---

# Phase 43 Plan 03: Environment and database on tomtoolkit 3.2.2 Summary

**The developer's working environment and real database moved to tomtoolkit 3.2.2 inside a 31-second cron pause (13:25:36 to 13:26:07 PST, no tick missed), after a trial migrate on a database copy and a developer approval; every user's stored default target type is `NON_SIDEREAL` and the crontab is byte-identical to the original.**

## Developer's Task 2 answer (verbatim)

"Approve: run it now" (the plan's `approve` option), given at 2026-12-21T21:24:35Z (13:24:35 PST). No revision and no later time was requested.

## Performance

- **Continuation (Task 3, after the approval):** about 9 minutes, 2026-12-21T21:24Z to 21:33Z. Task 1 (fresh install, trial, dry run) ran in an earlier session.
- **Window (pause to restore):** 31 seconds.
- **Tasks:** 3 (Task 1 tracer, Task 2 decision checkpoint, Task 3 window). **Tracked files changed:** 0.

## Accomplishments

- Fresh Python 3.11 environment at `$HOME/venv/fomo_phase43_fresh`: tomtoolkit 3.2.2, whitenoise 6.12.0, ruff 0.17.8, Django 5.2.20, numpy 2.1.3, timezonefinder 9.0.0; `pip check` clean.
- Working environment `devel_fomo311_venv` after the upgrade: tomtoolkit 3.2.2, whitenoise 6.12.0, gunicorn 27.0.1, ruff 0.17.8, Django 5.2.20, numpy 2.1.3 (below tomtoolkit's 2.2 cap, so no numpy 2.4 case), sorcha 1.1.1, astropy 7.2.0, timezonefinder 8.2.5; `pip check` prints `No broken requirements found.`
- Real database backed up to `src/fomo_db_20261221_pre_phase43.sqlite3` (`sqlite3 .backup`; `PRAGMA integrity_check` is `ok`; matched by `.gitignore:66 fomo_db_20*.sqlite3`), then migrated.
- The first tick after the window (START 13:30:03, END 13:32:30 PST) ran on tomtoolkit 3.2.2 and the migrated database and ended `exit=0 duration=147s`.

## Trial and real migrate, side by side

| | Trial (copy `$HOME/tmp/phase43-trial/fomo_db_trial.sqlite3`) | Real (`src/fomo_db.sqlite3`) |
|---|---|---|
| Resolved database NAME checked first | yes, equal to the copy | n/a (`env -u FOMO_DATABASE_PATH`, backup taken first) |
| Migrations applied | 8, all OK | the same 8, all OK |
| `tom_common` | 0007_preferences, 0008_backfill_preferences, 0009_split_target_list_columns, 0010_preferences_default_target_type, 0011_alter_preferences_default_target_type, 0012_alter_preferences_default_target_type, 0013_set_default_target_type | the same seven |
| `tom_dataproducts` | 0021_remove_spectroscopyreduceddatum_unique_spectroscopy_and_more | the same |
| `migrate --check` | exit 0 | exit 0 |
| `showmigrations tom_common tom_dataproducts` | no `[ ]` row | no `[ ]` row |
| `makemigrations --check --dry-run` | `No changes detected` | not run (the trial answered it; the tree is unchanged) |
| Users without a Preferences row | 0 | 0 |
| Rows other than `NON_SIDEREAL` | 0 | 0 |
| System check | only the known `urls.W005` | only the known `urls.W005` |

There is no difference between the two lists.

### Per-user table after each migrate (identical on the copy and on the real database)

| id | username | default_target_type |
|----|----------|---------------------|
| 1 | AnonymousUser | NON_SIDEREAL |
| 2 | sssc_admin | NON_SIDEREAL |
| 3 | talister | NON_SIDEREAL |
| 16 | wr06tmp | NON_SIDEREAL |
| 17 | look_admin | NON_SIDEREAL |

### The TOMToolkit/tom_base#1753 statement

tomtoolkit 3.2.2's `0013_set_default_target_type` alone left every user on `NON_SIDEREAL`, on the copy and on the real database. All five users have a Preferences row; no row was changed by hand (D-16's "set a SIDEREAL row" branch was empty both times, so no username needs listing). #1753 is covered for this database.

## Pre-window dry run (T-43-SC)

- Task 1 listing (`$HOME/tmp/phase43-upgrade-dryrun.txt`), approved at Task 2: `Would install Django-5.2.20 alerce-2.4.0 django-allauth-65.23.2 djangorestframework-3.18.3 fomo-2.5.dev838+gfd82f43c7 gunicorn-27.0.1 ruff-0.17.8 tomtoolkit-3.2.2 whitenoise-6.12.0`. It was identical to research's preview apart from the `fomo-` token.
- Task 3 repeat (`$HOME/tmp/phase43-upgrade-dryrun-now.txt`, written before `paused_at`): the same package list, so nothing stopped the window. The `fomo-` token was also the same version string.
- Observation: the fresh environment resolved timezonefinder 9.0.0 while the working environment stays on 8.2.5 (the dry run does not list it, so the working environment keeps what it has). Both satisfy the floors; recorded because 43-07 runs the suite in the fresh environment.

## The window

| Item | Value |
|------|-------|
| paused_at | 2026-12-21T13:25:36-08:00 |
| restored_at | 2026-12-21T13:26:07-08:00 |
| ticks_missed | 0 (31 seconds, no quarter-hour boundary crossed) |
| Pause checks | `cmp` of the un-prefixed new crontab against the saved copy, exactly 1 prefixed line, 0 active `run_unattended` lines: all passed |
| flock on the cron lock | returned 0 at 13:25:38 (no tick in flight) |
| Restore checks | `cmp -s` against `$HOME/tmp/phase43-crontab.bak` passed, 0 lines with the pause prefix, 1 active `run_unattended` line |
| Window stops | none |

Printed lines: "cron line paused at 2026-12-21T13:25:36-08:00; restore command: crontab /home/tlister/tmp/phase43-crontab.bak" and "cron line restored at 2026-12-21T13:26:07-08:00".

Concurrency evidence (SYNC-19): the unattended log has no START line between the paused and restored times (the START before it is 13:15:03, the one after it 13:30:03), the flock returned before the upgrade, and the crontab was paused throughout.

### Research Q-B evidence

The first cron tick that started after the merge commit (made 2026-12-21T11:19:34-08:00) began 11:30:03-08:00 and ended `exit=0 duration=157s` on tomtoolkit 3.1.0, so the merged tree does tick on the old library.

## First test runs after the window

- `python manage.py check`: only `urls.W005` (the known duplicate `calendar` namespace).
- `python manage.py test solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_settings_test_overrides`: `Ran 16 tests`, `OK`.
- The hook's command by hand, `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel` (log `$HOME/tmp/phase43-03-hook-suite.log`): `Ran 2690 tests in 16.215s`, `FAILED (failures=1, errors=1)`. The two failures are exactly the known ones:
  - `ERROR: test_to_satellite_observatory (solsys_code.solsys_code_observatory.tests.test_utils.TestMPCObscodeFetcher...)`, the `NameError`, fixed by hand in 43-04.
  - `FAIL: test_body_diff_matches_pinned_snapshot (solsys_code.tests.test_calendar_template.EventFormHeaderMatchesUpstreamTest...)`, the tomtoolkit pin, fixed in 43-05.

## Deviations from Plan

None - plan executed exactly as written.

## Findings to pass on (not fixed here)

- The 13:15:03 tick, which ran before the pause on the old code and the old database, ended `exit=1 duration=161s` (END line only; no step summary was read, per T-43-10). The 11:30 tick was `exit=0` and so were the 13:00 and 13:30 ticks. A single non-zero tick on 3.1.0 before the upgrade does not look related to this plan's changes, but the developer may want to look at that tick's step summary.

## Notes for the developer

- The development server on port 3200 needs a restart now (it still has tomtoolkit 3.1.0 loaded).
- Undoing the real migrate means restoring `src/fomo_db_20261221_pre_phase43.sqlite3` over `src/fomo_db.sqlite3` and would lose what the runner wrote after 13:25 PST (the 13:30 tick, for one); it needs the developer's word. Nothing in this plan did it.
- Until `/gsd-verify-work` and plan 43-07, `$HOME/venv/fomo_phase43_fresh` and `$HOME/tmp/phase43-trial/` are kept.

## Files and artifacts

No tracked file changed. Outside the repo: `$HOME/venv/fomo_phase43_fresh`, `$HOME/tmp/phase43-trial/`, `$HOME/tmp/phase43-upgrade-dryrun.txt`, `$HOME/tmp/phase43-upgrade-dryrun-now.txt`, `$HOME/tmp/phase43-crontab.bak`, `$HOME/tmp/phase43-window.txt`, `$HOME/tmp/phase43-03-hook-suite.log`. Git-ignored: `src/fomo_db_20261221_pre_phase43.sqlite3`.

## Known Stubs

None.

## Threat Flags

None.

## Self-Check: PASSED

- Environment versions, the migrate, the backup (integrity `ok`, ignored by git), the crontab `cmp` and the window times were re-verified by the plan's four automated verify blocks after the window (all printed their OK lines).
- No tracked file was created or modified, so there are no files or commits to look up (`commits: 0`).
