---
phase: 41-todo-triage-seed-notes
plan: 02
subsystem: planning
tags: [triage, debug-note, read-only-investigation, cancelled-cadence, part-observed-marker]

requires:
  - phase: 41-todo-triage-seed-notes
    provides: 41-check.sh (V7, V8, pinned DB_SHA256), the listing and request-group snapshot at the repository root (plan 41-01)
provides:
  - a diagnosed debug note with three developer-approved D-08 dispositions and fix sketches
  - the D-07 cancelled-cadence todo (severity minor)
  - the developer's approval (reply and time) saved under $HOME/tmp/phase41/ for 41-04
affects: [41-04, 41-05, 41.1]

actuals:
  tokens: 5750
  tasks: 3
  commits: 2

plan_head_before: 17d4903ced7dbf9942519b42cc4abd538c4c1663
plan_head_after: 4137bbc66a9bd25d0d7ad3b194ffc2d31c96ebc5

key-files:
  created:
    - .planning/debug/cancelled-cadence-and-expired-record-events.md
    - .planning/todos/pending/2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md
  modified: []

key-decisions:
  - "Cancelled cadence: fix now. A CANCELED request with no stored block leaves no calendar event (the one narrow exception to the v2.4 marked-never-dropped rule); a CANCELED request that holds a block keeps its [C]. Becomes FIX-14."
  - "Failed-or-aborted window: drop. 37.1's select_schedule_block already stores the block that took data; A-33 stays as built, the todo's two halves are not adopted."
  - "Backlog 999.1: fix now with marker [o] (D-09), needing a stored took_data key and no migration. Becomes FIX-15; the Backlog entry moves into 41.1."
  - "CANCELED gives [C], not [X]: 41-CONTEXT D-07's [X] was a slip."

patterns-established:
  - "Read-only evidence gathering: stdlib sqlite3 mode=ro plus query_only, python3 -I, bounded GET-only portal look-ups, with the token read by ast into memory only"

requirements-completed: []  # TRIAGE-01 stays open: 41-04 and 41-05 still declare it

coverage:
  - id: D1
    description: "Debug note diagnosed, three disposition keys each with a reason, fix sketches for the fix-now items, equal database hashes, 8 portal GETs on allowed records"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash 41-check.sh V8 prints OK V8; V7 prints OK V7"
        status: pass
    human_judgment: false
  - id: D2
    description: "D-07 cancelled-cadence todo logged with [C], the status_vocabulary.py and debug-note citations, Problem and Solution; pending count 17"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "gsd_run list-todos --raw prints 17"
        status: pass
    human_judgment: false
  - id: D3
    description: "The three dispositions were approved by the developer at a blocking-human checkpoint, reply and time saved verbatim"
    requirement: TRIAGE-01
    verification: []
    human_judgment: true
    rationale: "The dispositions are judgments on evidence; the approval is the developer's own reply, saved in $HOME/tmp/phase41/d08-decision.txt"

duration: 25min
completed: 2026-10-13
status: complete
---

# Phase 41 Plan 02: D-08 Investigation Summary

**Read-only investigation of the calendar's stage rules: cancelled cadences with no block should leave no event (fix now), the failed-or-aborted window todo is dropped because 37.1 already covers it, and a part-observed `[o]` marker is fix now; the developer approved all three.**

## Performance

- **Duration:** about 25 min (Tasks 1-2 about 20 min before the checkpoint; resume and wrap-up about 5 min)
- **Started:** 2026-10-13T04:12Z (first portal GET); plan start 2026-10-12 21:12 local
- **Completed:** 2026-10-13
- **Tasks:** 3 (Task 1 tracer, Task 2 full investigation, Task 3 blocking-human decision)
- **Files modified:** 2 created

## Accomplishments

- Debug note `status: diagnosed`, `files_changed: []`, with a Glossary (request state, block state, marker), Evidence naming source and date for every count, and the three disposition keys each followed by a reason.
- Proposed and approved dispositions:
  1. `disposition_cancelled_cadence`: fix now. 68 of the 75 `[C]` events come from the two live cancelled cadences (39 and 29 requests), cancelled within minutes of submission and resubmitted over the same windows; none of the 75 ever had a block; up to 11 events a day on 2026-10-08 to 10-10. Fix sketch: `stage_for()` in `solsys_code/observation_projector.py` gains a stage for a CANCELED record with no stored block, minting no event and removing any existing one, counted in a new sweep counter; no migration; paired docs are `project_observation_calendar_demo.ipynb` and the runbook's `[C]` wording.
  2. `disposition_failed_aborted_window`: drop. All four failure-state records with stored times are FAILED blocks that took data (portal 2026-10-12), and record 189 (three FAILED blocks, no data) keeps the request window by the developer's 2026-10-05 decision. A-33 stays as built; adopting the todo's second half would pull events off the real block.
  3. `disposition_backlog_999_1`: fix now. 4 of the 60 expired records took data (records 48, 51, 54, 104) yet show the same `[X]` as the 56 never scheduled. `DisplayState.PART_OBSERVED` with marker `[o]` in `solsys_code/status_vocabulary.py`, a `took_data` key written by extending `resolve_observed_site()`, and a tally cache version bump; no migration.
- D-07 todo `2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md` created (severity minor, five frontmatter keys, `[C]`, cites `status_vocabulary.py` and the debug note).
- Developer decision: **approve** (all three as proposed), approved at **2026-10-13T04:21:50Z**. Saved to `$HOME/tmp/phase41/d08-decision.txt` (`approve` then `approved_at: 2026-10-13T04:21:50Z`) and `$HOME/tmp/phase41/d08-approved-at.txt` (`2026-10-13T04:21:50Z`); neither is committed.

## Evidence trail

- `portal_gets: 8 GET (records 104, 48, 51, 54, 189)`, within the bound of 10 and the allowed records. No HTTP errors met; every record returned blocks.
- `db_sha256_before` = `db_sha256_after` = `69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3`, equal to 41-check.sh's DB_SHA256.
- Final checks on the resumed run: `OK V7`, `OK V8`, `gsd_run list-todos --raw` prints 17.

## Task Commits

1. **Task 1 (tracer): record 104 through every evidence source** - `4c76f2a` (docs)
2. **Task 2: full investigation, dispositions, D-07 todo** - `4137bbc` (docs)
3. **Task 3: developer decision** - no commit; files under `$HOME/tmp/phase41/` are never committed

**Plan metadata:** the commit of this SUMMARY with STATE.md and ROADMAP.md.

## Files Created/Modified

- `.planning/debug/cancelled-cadence-and-expired-record-events.md` - the D-08 read-only investigation (status diagnosed)
- `.planning/todos/pending/2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md` - the D-07 todo

## Decisions Made

See key-decisions above. Nothing was written to `.planning/TRIAGE-v2.5.md`, REQUIREMENTS.md, an existing todo or ROADMAP.md by this plan beyond plan-progress tracking; 41-04 records the approved values and 41-05 writes FIX-14 and FIX-15 and inserts Phase 41.1.

## Deviations from Plan

None - plan executed exactly as written. Two bookkeeping notes: the per-plan commit ledger file (`gsd-plan-head-before-41-02`) was never created by the earlier run, so `plan_head_before` is taken as the parent of the first plan commit (`17d4903`); and commits `847c43f..2d92ff3` between this plan's two halves belong to plan 41-03 (same wave) and are excluded from `commits: 2`.

## Issues Encountered

None.

## Known Stubs

None (planning files only).

## Threat Flags

None. The token was read in memory only; V7 confirms it appears in no file under `.planning/` or `$HOME/tmp/phase41/` and in no commit.

## Self-Check: PASSED

- FOUND: `.planning/debug/cancelled-cadence-and-expired-record-events.md`, the D-07 todo, `$HOME/tmp/phase41/d08-decision.txt`, `$HOME/tmp/phase41/d08-approved-at.txt`
- FOUND commits: `4c76f2a`, `4137bbc`
