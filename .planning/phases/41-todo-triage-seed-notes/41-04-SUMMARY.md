---
phase: 41-todo-triage-seed-notes
plan: 04
subsystem: planning
tags: [triage, todos, d-08, fix-now, approval]
status: complete

requires:
  - phase: 41-todo-triage-seed-notes
    provides: the approved D-08 dispositions (41-02), the Triage sections of the 13 locked fix-now and 2 parked todos (41-01, 41-03), 41-check.sh
provides:
  - the developer's approval recorded in the debug note (approval, approved_at, approved_by)
  - .planning/TRIAGE-v2.5.md, the single triage note with 22 dispositions
  - the cancelled-cadence todo carrying its Triage section (FIX-14) and the failed-or-aborted-window todo closed in completed/
affects: [41-05, 41.1]

actuals:
  tokens: 14000
  tasks: 2
  commits: 2

plan_head_before: 11cf6adce1f3ce45977e9b76424cc1c19bbfc1c8
plan_head_after: 8ac8ed73ee9d69e71f3c3eed99e4f9df797afedd

key-files:
  created:
    - .planning/TRIAGE-v2.5.md
  modified:
    - .planning/debug/cancelled-cadence-and-expired-record-events.md
    - .planning/todos/pending/2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md
  moved:
    - .planning/todos/pending/2026-10-07-a-failed-or-aborted-record-keeps-its-last-scheduled-window-i.md -> .planning/todos/completed/

key-decisions:
  - "D-08 approved as proposed (approve, 2026-10-13T04:21:50Z, Tim Lister): cancelled cadence fix now (FIX-14); failed-or-aborted window drop; backlog 999.1 fix now with the [o] marker (FIX-15)"
  - "Pending after this phase: 16 (21 todo files minus 4 closed and 1 dropped)"

requirements-completed: []

duration: 15 min
completed: 2026-10-13
---

# Phase 41 Plan 04: Triage note and the approved D-08 dispositions Summary

**One triage note decides all 22 items (4 closed, 15 fix now as FIX-01..FIX-15, 2 park, 1 drop), with the developer's D-08 approval recorded in the debug note and applied to the two D-08 todo files.**

## Decision and approval

The developer answered 41-02's checkpoint with `approve` (all three proposals as written). The debug note now carries
`approval: approve`, `approved_at: 2026-10-13T04:21:50Z` and `approved_by: Tim Lister`. No item was amended, so there are
no `proposed_disposition_*` lines.

## Final D-08 dispositions

| Item | Disposition | FIX |
|------|-------------|-----|
| cancelled-cadence todo (`2026-10-12-cancelled-cadences-...md`) | fix now | FIX-14 |
| failed-or-aborted-window todo (`2026-10-07-a-failed-or-aborted-...md`) | drop (moved to `completed/` with a `Dropped:` line) | none |
| backlog Phase 999.1 (part-observed marker `[o]`) | fix now | FIX-15 |

## Triage note

- 22 rows in the fixed section order: closed 4, fix now 15 (FIX-01..FIX-15, no gap), park 2, drop 1.
- `Pending after this phase: 16`.
- States the single-phase decision (all fix-now items in 41.1, several plans grouped by module, no 41.2) and the
  20-todo-files count plus the cancelled-cadence todo.
- "Not covered by this note" lists, by ledger and id only: Phase 39 review WR-02, WR-03, IN-01..IN-08; Phase 39.1 review
  IN-01..IN-06; STATE.md Decisions 39-05, 40-11, 40-14; 40-REVIEW-DISPOSITION.md rows IN-07 (round 1), IN-03 (round 2),
  IN-01 (round 5), IN-01 and IN-02 (round 6). They stay open in their ledgers.

## Commits

- `6fe9d2f` docs(41-04): record the D-08 approval and write the v2.5 triage note
- `8ac8ed7` docs(41-04): apply the approved D-08 dispositions to their todo files

## Check output

`bash 41-check.sh V1 V2 V3 V7 V8 V9 V10 V11` printed `OK V1`, `OK V2`, `OK V3`, `OK V7`, `OK V8`, `OK V9`, `OK V10`,
`OK V11`. The task 1 and task 2 verify commands both ended with the files committed on branch
`issue37-telescope-runs-calendar`.

## Deviations from Plan

None - plan executed exactly as written. (Reasons in the three D-08 rows start in lower case because they are copied
verbatim from the approved `disposition_*` lines, as V9 and V3 require.)

## Known Stubs

None.

## Threat Flags

None. Only planning files changed; nothing outside `.planning/`, no evidence file staged, database untouched.

## Self-Check: PASSED

- `.planning/TRIAGE-v2.5.md` exists; `6fe9d2f` and `8ac8ed7` are ancestors of HEAD.
