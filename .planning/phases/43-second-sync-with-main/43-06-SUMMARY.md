---
phase: 43-second-sync-with-main
plan: 06
subsystem: docs
tags: [deployment-guide, runbook, crontab, claude-md, codebase-maps, commit-ledger]
status: complete

requires:
  - phase: 43-05
    provides: green django-test hook, so both docs commits go through the full hook with no SKIP
provides:
  - the deployment guide and the runbook's fresh-host section read as one procedure, each fact stated once (D-22)
  - one crontab example carrying the runner line and main's monthly refresh line (D-23)
  - CLAUDE.md and the five codebase maps naming ruff 0.17.6, Python 3.11 to 3.14, tomtoolkit 3.2.2 and the real local_settings import (D-04, D-08, D-09 wording; SYNC-24)
  - ledger rows 6 and 7 (kind docs)
affects: [43-07, 43-08, 43-09, 44]

plan_head_before: 06509db3de098e0a75869d5fd1f415a32cb9a08e
plan_head_after: 1fa8d2b7826d879414091d4f2653ccbcb14f25a3
actuals:
  tokens: 4176     # chars/4 over the realized non-.planning diff (16703 chars), same scale as the estimate
  tasks: 2
  commits: 4       # MEASURED: git rev-list --count plan_head_before..plan_head_after (2 docs commits + 2 ledger commits; this SUMMARY's commit comes after)

tech-stack:
  added: []
  patterns:
    - "a fact two docs both need is stated once in the page that owns it and the other page points at it with :doc:"

key-files:
  created: []
  modified:
    - docs/deploy/gunicorn_systemd.rst
    - docs/runbooks/telescope_runs_calendar.rst
    - deploy/cron/fomo.crontab.example
    - CLAUDE.md
    - .planning/codebase/STACK.md
    - .planning/codebase/CONVENTIONS.md
    - .planning/codebase/INTEGRATIONS.md
    - .planning/codebase/STRUCTURE.md
    - .planning/codebase/CONCERNS.md
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md

key-decisions:
  - "The guide owns the web-process settings (SECRET_KEY, DEBUG = False, ALLOWED_HOSTS and the 400 warning, in Installation step 2); the runbook owns the calendar's unattended runner. Runbook step 2 keeps its LCO key paragraph and points at the guide for the rest."
  - "The runbook's step 1 (lock-and-state directory) and every token test_runbook_fresh_host gates were left untouched; the crontab example's */15 line is byte-identical to before."
  - "CLAUDE.md writes the CI Python range as 3.11–3.14 with an en dash and, where the matrix is listed, names 3.11, 3.12 and 3.14 (the workflows skip 3.13)."

requirements-completed: [SYNC-21, SYNC-24, SYNC-12, SYNC-15]

duration: about 12 min
completed: 2026-12-21
---

# Phase 43 Plan 06: Reconcile the deployment guide, runbook and crontab example, then bring CLAUDE.md in step Summary

The deployment guide and the runbook now send the reader to each other for the part each does not own, the crontab example carries both of this host's cron lines, and CLAUDE.md and the codebase maps describe the synced tree (ruff 0.17.6, Python 3.11 to 3.14, tomtoolkit 3.2.2, the real `fomo.local_settings` import).

## Performance

- **Duration:** about 12 min
- **Tasks:** 2 of 2
- **Files modified:** 4 outside `.planning/` (the guide, the runbook, the crontab example, CLAUDE.md), plus five codebase maps and the ledger

## Accomplishments

- **What moved between the two pages (D-22).**
  - The web server's overrides in `src/fomo/local_settings.py` (`SECRET_KEY`, `DEBUG = False`, `ALLOWED_HOSTS`) are now described once, in step 2 of the guide's Installation section. That step gained the warning that `DEBUG = False` with the committed single-entry `ALLOWED_HOSTS` makes every request return 400, which used to live only in the runbook. The command that generates a fresh key was already in the guide's `secret-key-rotation` section, so step 2 points there ("which also gives the command that generates a fresh one") instead of copying it.
  - Runbook step 2 keeps its LCO key paragraph unchanged; its second paragraph (the three overrides and the 400 warning, plus the generator command) is replaced by a three-line pointer to the guide's step 2.
  - The runbook's "Setting it up on a fresh host" has a new two-line lead-in sending installation, the web service and the web server's settings to `:doc:` `/deploy/gunicorn_systemd`; step 5 now says the web server's environment on a gunicorn + systemd host is `~/.config/fomo/fomo.env` (the guide's Configuration section).
  - The guide has a new `~` subsection, "Running the calendar's unattended tasks from cron", directly after "Refreshing the MPC observatory codes": the runner runs every 15 minutes under `flock` from the cron account, separately from the web service, reading the same `src/fomo/local_settings.py`; the steps are in the runbook (`:ref:` `unattended-operation`); `check_unattended` prints the line to install; `deploy/cron/fomo.crontab.example` is the one crontab example; a tick picks up new code at its next run with no restart. One sentence after the refresh cron block names the same example file.
- **Crontab example (D-23).** New monthly line `23 5 1 * * /path/to/checkout/deploy/refresh_obscodes.sh >> /var/log/fomo/refresh_obscodes.log 2>&1`, after a comment pointing at the guide's refresh section; the header's placeholder list covers the new path. The header no longer asks the operator to keep `/var/lock/fomo` as a default: it says that path is on a tmpfs cleared at every reboot and that a host following runbook step 1 puts its durable `FOMO_LOCK_DIR` into the line (or installs the line `check_unattended` prints). The `local_settings.py` mention carries `src/fomo/`, and the trailing "create the directories" comment names `/var/log/fomo` and the durable directory of runbook step 1. The first `*/15` line was saved before editing and compared byte for byte afterwards: identical.
- **CLAUDE.md (D-04, D-08, D-09 wording).** Lint note at `v0.17.6`; the Conventions local-settings bullet says `settings.py` star-imports `src/fomo/local_settings.py` at its end as `fomo.local_settings` (an absolute import, a missing file is tolerated, an `ImportError` inside it is not swallowed), replacing the merged "relative-imported" wording that was untrue for this branch; the divergence bullet says `--parallel` with `coverage combine` is on the CI unit-test step and the hook, and only the hook also has `coverage erase`; the paired-docs rule cites `docs/index.rst:26` (the Runbooks entry); the GSD-generated stack, runtime, platform, configuration and code-style sections name Python 3.11+, 3.11–3.14 (CI runs 3.11, 3.12, 3.14), TOM Toolkit 3.2.2+ and `tomtoolkit>=3.2.2` (not 3.2.1), ruff 0.17.6 with `ruff>=0.17.6`, `whitenoise>=6.12.0`, the `deploy` extra (`gunicorn>=27.0.1`), `.readthedocs.yml` at Python 3.11, and ruff `target-version = "py311"`. The "Developer Profile" block is untouched.
- **Codebase maps.** `STACK.md` (floors, ranges, ruff, tomtoolkit, whitenoise and gunicorn lines, the `fomo.local_settings` import, pre-commit rev), `CONVENTIONS.md` (ruff version, target version, syntax floor), `INTEGRATIONS.md` (the test line now says the Django test runner under coverage on Python 3.11, 3.12 and 3.14, not pytest; `.readthedocs.yml`; the secrets-location pattern), `STRUCTURE.md` (workflow matrix comment, type-hint style), `CONCERNS.md` (the `local_settings` mentions carry `src/fomo/` and the `fomo.local_settings` import). Read side by side with CLAUDE.md they agree, so a later `generate-claude-md` keeps the new numbers (SYNC-24 adjacency, backstop; `generate-claude-md` was not run, because it rewrites CLAUDE.md).
- **Carried STATE.md item closed.** The "CLAUDE.md names local_settings.py without a path" item from Phase 38 is settled: CLAUDE.md's Conventions bullet and the maps now give `src/fomo/local_settings.py` with the true import.

## Task Commits

1. **Task 1 (tracer): the guide, the runbook and the crontab example** - `d94bebd183e54642998ade8641a63ad03e4993bf` (docs, 3 files, through the full `django-test` hook, no SKIP); ledger row `856c201fe0a4aff3e9e3ef936dedd36a76a12b53` (row 6, kind `docs`, files 3, skip `none`)
2. **Task 2: CLAUDE.md and the five maps** - `3bec91ba00954ba8eab13d2ef1748b94d105eaa4` (docs, 1 file outside `.planning/`, through the full hook, no SKIP); ledger row `1fa8d2b7826d879414091d4f2653ccbcb14f25a3` (row 7, kind `docs`, files 1, skip `none`)

Both docs commits come after the merge commit `c940d2d0` on the first-parent line, and the CLAUDE.md commit comes after the crontab/docs commit.

**Plan metadata:** recorded in the `docs(43-06): plan summary` commit that follows this file.

## Checks

- Tracer verify (Task 1): the `*/15` line equals the saved copy; the refresh line, `src/fomo/local_settings.py`, `:ref:` `unattended-operation`, `check_unattended`, `fomo.crontab.example`, `400`, `/deploy/gunicorn_systemd` and `.config/fomo/fomo.env` are all present; no UUID-like string in the three files. Docutils parse of both pages: none of the listed structural errors; the only messages are the five "Unknown interpreted text role" notices for Sphinx roles (`mod`, `doc`, `ref`), which plain docutils cannot know.
- `python manage.py test solsys_code.tests.test_runbook_fresh_host solsys_code.tests.test_check_unattended`: 55 tests, OK.
- By-hand CI form `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel`: after Task 1 `Ran 2708 tests in 19.964s` and `OK`; after Task 2 `Ran 2708 tests in 20.481s` and `OK` (logs `$HOME/tmp/phase43-06-suite1.log`, `phase43-06-suite2.log`). Both commits also passed the `django-test` hook.
- `bash .planning/phases/43-second-sync-with-main/43-check.sh S24 S15 S11 S25` prints `OK S24`, `OK S15`, `OK S11`, `OK S25` (S24 had 27 stale matches plus five wording failures before; 0 after).
- No UUID-like string in CLAUDE.md or the five maps; `docs/installation.rst` unchanged since the merge commit.

## Deviations from Plan

None - plan executed exactly as written. (Two small additions inside the plan's intent: the guide's Installation step 2 points at the existing generator command rather than copying it, because the guide already had one; `STACK.md` also gained the whitenoise and gunicorn lines so the map matches CLAUDE.md's.)

**Total deviations:** 0 auto-fixed.

## Paired docs

`docs/runbooks/telescope_runs_calendar.rst` is itself the paired document for the unattended modules; only the "Setting it up on a fresh host" section changed (the lead-in, step 2's second paragraph, step 5). No module in CLAUDE.md's notebook map changed, so no notebook was re-executed. The deployment guide gained the new cron subsection and the Installation step 2 sentence.

## Known Stubs

None.

## Threat Flags

None. The commits add placeholders only (`/path/to/checkout/`, `<cron-user>`); no key, heartbeat address or machine-specific value was copied (T-43-17, T-43-18, T-43-19 mitigated as planned).

## Next

Ready for 43-07 (the environment proofs on the finished tree).

## Self-Check: PASSED

- Files modified exist: `docs/deploy/gunicorn_systemd.rst`, `docs/runbooks/telescope_runs_calendar.rst`, `deploy/cron/fomo.crontab.example`, `CLAUDE.md`, the five maps and the ledger.
- Commits `d94bebd1`, `856c201f`, `3bec91ba` and `1fa8d2b7` are ancestors of HEAD.
- S24, S25, S15 and S11 print OK.
