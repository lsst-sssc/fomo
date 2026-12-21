---
phase: 43-second-sync-with-main
plan: 08
subsystem: deploy
tags: [gunicorn, whitenoise, hand-run, debug-false, database-copy, developer-checkpoint]
status: complete

requires:
  - phase: 43-07
    provides: the proved code head 3bec91ba (proof_head), unchanged by this plan
provides:
  - one hand-run of the synced branch under gunicorn with deploy/gunicorn.conf.py, DEBUG off, collected static files and a database copy (D-25)
  - the developer's verdict on the front page, calendar, campaign pages and target list ("Looks right")
  - before/after proof that main's deployment, the developer's settings file and the developer database were not touched (D-26)
affects: [43-09, 44]

plan_head_before: 3f5492f16d31a961ad32a4d3c40717f25bb904ab
plan_head_after: 3f5492f16d31a961ad32a4d3c40717f25bb904ab
actuals:
  tokens: 0        # the plan changes no tracked file; the only output is this SUMMARY
  tasks: 3
  commits: 0       # MEASURED: git rev-list --count plan_head_before..plan_head_after; no code or config commit exists, this SUMMARY's commit comes after

tech-stack:
  added: []
  patterns:
    - "a scratch settings module (handrun_settings.py, star-import of fomo.settings plus DEBUG = False and a scratch STATIC_ROOT) carries every override, so local_settings.py is never edited"
    - "a sqlite3 .backup copy named by FOMO_DATABASE_PATH keeps a hand-run off the real database, proved from /proc/<pid>/environ and /proc/<pid>/fd"

key-files:
  created: []
  modified: []

key-decisions:
  - "The developer's answer at the Task 2 checkpoint was 'Looks right' (the plan's approve option), given 2026-12-21T23:08:27Z (15:08:27 PST), after looking at the front page, the calendar, the campaign pages and the target list on port 6731. No problem was reported and no extension was asked for."
  - "The hand-run used port 6731 (next to, never equal to, the service's 6729 and the development server's 3200)."

requirements-completed: [SYNC-22]

duration: about 65 min elapsed (the commands took a few minutes; the rest was the developer's look)
completed: 2026-12-21
---

# Phase 43 Plan 08: Hand-run the synced branch under gunicorn Summary

**The synced branch was served once by gunicorn on port 6731 with `DEBUG = False`, WhiteNoise-served collected static files and a copy of the developer database; the developer looked and answered "Looks right"; gunicorn was stopped and the copy deleted, with nothing in main's deployment, the settings file or the real database changed.**

## Performance

- **Duration:** about 65 min elapsed (before-state taken 2026-12-21T22:05:40Z, plan finished about 23:10Z); command time a few minutes, the rest was the wait for the developer
- **Started:** 2026-12-21T22:05:40Z (the before-state)
- **Completed:** 2026-12-21T23:10Z
- **Tasks:** 3 (Task 1 tracer, Task 2 blocking-human decision, Task 3 stop and compare)
- **Files modified:** 0 tracked files; everything the run made is under `/home/tlister/tmp/phase43-handrun/`

## Accomplishments

- Task 1 (tracer): the before-state, a scratch settings module, a `.backup` copy of the migrated developer database, `collectstatic` into a scratch `STATIC_ROOT` (277 files), and gunicorn 27.0.1 with `deploy/gunicorn.conf.py` on `tlister-thinkmate.lco.gtn:6731` (1 worker, 2 threads; master pid 1833032, worker 1833037, started with `setsid nohup`). The Task 1 verify printed `OK: gunicorn serving the branch with DEBUG off on port 6731 from a database copy`.
- Task 2 (checkpoint, blocking-human): the developer looked at the running branch and answered "Looks right" (see the answer below).
- Task 3: gunicorn stopped with `kill -TERM` (master and worker gone after 2 seconds, no `kill -KILL` needed); the after-state equals the before-state and the 43-01 baseline; the database copy and the scratch static directory were deleted; the Task 3 verify printed `OK: gunicorn stopped, protected files and settings unchanged, copy removed, checkout clean`.

## The developer's answer (verbatim)

Task 2 resume signal: **"Looks right"** (option `approve`), given at 2026-12-21T23:08:27Z (15:08:27 PST), after looking at the front page, the calendar, the campaign pages and the target list on port 6731. No problem was reported and no extension was asked for. gunicorn was still running at that moment (master pid 1833032 answered `kill -0`; `/targets/` returned 200; the gunicorn log had no error or traceback line).

## The curl table (port 6731, host tlister-thinkmate.lco.gtn)

| Path | Status | Content type | Bytes |
|------|--------|--------------|-------|
| `/` | 200 | text/html | 11453 |
| `/calendar/` | 200 | text/html | 272447 |
| `/campaigns/` | 200 | text/html | 8134 |
| `/targets/` | 200 | text/html | 45147 |
| `/static/tom_common/css/custom.css` | 200 | text/css | 851 |
| `/static/fomo/img/fomo-logo.png` | 200 | image/png | 141941 |
| `/static/tom_common/img/rubin-logo-color.png` | 200 | image/png | 96423 |
| `/favicon.ico` | 200 | image/x-icon | 8406 |
| `/apple-touch-icon.png` | 200 | image/png | 46294 |
| `/nope-phase43/` | 404 | text/html | 7548 (0 matches for `Traceback` or `DEBUG = True`) |

All four pages are over 1000 bytes (no empty 200), each static file came back with its own content type through WhiteNoise, and the unknown path gave a plain 404 with no debug page. The raw table is in `/home/tlister/tmp/phase43-handrun/curl.txt`.

## Database isolation (T-43-25, edge: concurrency)

- The master (1833032) and the worker (1833037) both had `FOMO_DATABASE_PATH=/home/tlister/tmp/phase43-handrun/fomo_db_handrun.sqlite3` and `DJANGO_SETTINGS_MODULE=handrun_settings` in `/proc/<pid>/environ`.
- Neither held `/home/tlister/git/fomo_devel/src/fomo_db.sqlite3` open (`/proc/<pid>/fd`).
- The copy was made with `sqlite3 .backup` and has the same 193 migration rows as the original.
- The copy (and any `-wal`/`-shm` file) was deleted in Task 3; `/home/tlister/tmp/phase43-handrun/` now holds only `before.txt`, `after.txt`, `curl.txt`, `gunicorn.log`, `handrun_settings.py` and its `__pycache__`.

## Before / after comparison (D-26, T-43-24, T-43-26)

| Item | Before (22:05:40Z) | After (23:09:26Z) | 43-01 baseline |
|------|--------------------|-------------------|----------------|
| `~/.config/systemd/user/fomo.service` mtime | 2026-10-06 09:37:40.218336099 -0700 | same | same |
| `~/.cache/sorcha/ObsCodes.json` mtime | 2026-12-01 05:23:01.780604638 -0800 | same | same |
| `src/fomo/local_settings.py` sha256 | `62fb8360...facdae` | same | same |
| `src/fomo/local_settings.py` mtime | 2026-09-22 09:56:45.623940825 -0700 | same | (sha256 only in the baseline) |
| `systemctl --user is-active fomo` | active | active | n/a |
| port 6729 | LISTEN (the service) | LISTEN | n/a |
| port 6731 | free | closed | n/a |
| `src/_static` | absent | absent | n/a |
| `git status --porcelain` outside `.planning/` | n/a | only the two developer-owned untracked JSON files | n/a |

The deploy scripts were never run, no `systemctl --user` command other than `is-active` was used, `~/git/fomo_fresh` was not touched, and no value from `local_settings.py` was printed (sha256 and mtime only). The code head is unchanged: `git rev-parse HEAD` is still 3f5492f1... and `proof_head` 3bec91ba00954ba8eab13d2ef1748b94d105eaa4 is still the last commit that changed a file outside `.planning/` (checked with `git diff --stat 3bec91ba HEAD -- . ':(exclude).planning'`, which is empty).

## Task Commits

The plan changes no tracked file, so Tasks 1 to 3 have no commits of their own (`commits: 0` is measured and legitimate for this plan).

1. **Task 1 (tracer):** no commit (no tracked file changed)
2. **Task 2 (checkpoint:decision):** no commit
3. **Task 3:** no commit

**Plan metadata:** the SUMMARY commit, then the state/roadmap/requirements commit (both `.planning/`-only, with `SKIP=django-test`).

## Files Created/Modified

None tracked. Evidence kept under `/home/tlister/tmp/phase43-handrun/`: `before.txt`, `after.txt`, `curl.txt`, `gunicorn.log` (38 lines, 0 error or traceback lines), `handrun_settings.py`.

## Decisions Made

- Recorded the developer's "Looks right" at 2026-12-21T23:08:27Z as the SYNC-22 verdict; the PR push (43-09) is not held up.
- Port 6731 chosen (free per `ss -ltn`, never 6729 or 3200).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] The integrity check ran from Python, not the sqlite3 command-line tool**
- **Found during:** Task 1 (database copy, step 4)
- **Issue:** `PRAGMA integrity_check` in the `sqlite3` command-line tool fails with `Error: unknown function: MD5()` on the copy and on the real database alike, because an index uses Django's registered `MD5` function that the command-line tool does not have.
- **Fix:** ran the same pragma from Python with `MD5` registered; it printed `ok`. The copy has the same 193 migration rows as the original.
- **Files modified:** none
- **Verification:** `ok` on the copy; gunicorn then served every page from it.
- **Committed in:** n/a (no tracked change)

---

**Total deviations:** 1 auto-fixed (1 blocking, tooling only)
**Impact on plan:** none on the result; the isolation and integrity checks the plan asks for were all done.

## Issues Encountered

- The after-state lists port 3200 as listening, and `before.txt` recorded no listener there. The process is `python manage.py runserver tlister-thinkmate.lco.gtn:3200` (pid 1905014), started at 15:06:37 PST, during the developer's look, from the developer's own shell. It is not a process of this run; it was not signalled or touched. It does not affect any check (the plan only asks that 3200 is never chosen and never signalled).
- A3 (the other checkout's monthly ObsCodes refresh at 05:23 on the 1st) was not in play: the run ended on 2026-12-21, and the file's mtime is unchanged.

## User Setup Required

None - no external service configuration required.

## Known Stubs

None. No file was created or modified.

## Threat Flags

None. No new network endpoint, auth path or schema change was added; the hand-run was a temporary process on a spare port and is gone.

## Next Phase Readiness

- Plan 43-09 (the push and the pull request) can proceed: the developer approved the look and the code head 3bec91ba is unchanged.
- No gunicorn process of this run remains; port 6731 is closed; 6729 still listens.

## Self-Check: PASSED

- `/home/tlister/tmp/phase43-handrun/before.txt`, `after.txt`, `curl.txt`, `gunicorn.log` and `handrun_settings.py` exist; the database copy and `static/` are gone.
- No gunicorn process on port 6731 remains (`pgrep` finds none; `ss -ltn` shows 6729 and 3200 only).
- Task 1 and Task 3 verify commands both printed their `OK:` lines; the Task 2 acceptance (answer recorded verbatim, gunicorn alive at the answer) is met above.
- `git rev-list --count 3f5492f1..HEAD` was 0 before this SUMMARY was written, matching `commits: 0`.

---
*Phase: 43-second-sync-with-main*
*Completed: 2026-12-21*
