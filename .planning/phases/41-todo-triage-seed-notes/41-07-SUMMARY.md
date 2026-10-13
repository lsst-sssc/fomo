---
phase: 41-todo-triage-seed-notes
plan: 07
subsystem: planning
tags: [triage, ui-accessibility, roadmap, gap-closure, G-41-5]
status: complete

requires:
  - phase: 41-todo-triage-seed-notes
    provides: the 41.1 review-findings scope list, success criterion 5 and the renamed triage note (41-06)
provides:
  - a Phase 40 UI group of four bullets (a)-(d) in the ROADMAP Phase 41.1 scope list, now 27 entries
  - Review findings header naming gaps G-41-2 and G-41-5, and success criterion 5 closing a UI item in the 40-UI-SPEC.md F6 row
  - the 41.1 checklist bullet, inserted-phase note and coverage line ("23 review findings and 4 Phase 40 UI items", still 42/42) naming the UI items
  - a G-41-5 paragraph in the triage note's "Not covered by this note" body and one STATE.md Roadmap Evolution line
  - pointers to Phase 41.1 and G-41-5 in the 40-UI-SPEC.md F6 row and the 40-UI-REVIEW.md btn-sm note
affects: [41.1]

actuals:
  tokens: 1700
  tasks: 2
  commits: 2

plan_head_before: 70cb3481e6f9a73164ce5678baa1a86a6f3fa071
plan_head_after: 2a7c0af5f766fbb28ea2418cf82da18987c13683

key-files:
  created: []
  modified:
    - .planning/ROADMAP.md
    - .planning/phases/40-notebook-isolation-attribution-page/40-UI-SPEC.md
    - .planning/v2.5-TRIAGE.md
    - .planning/STATE.md
    - .planning/phases/40-notebook-isolation-attribution-page/40-UI-REVIEW.md

key-decisions:
  - "41-07 (G-41-5): the four accessibility items Phase 40's UI design contract and UI review sent to Phase 41 (40-UI-SPEC.md F6 and 40-UI-REVIEW.md: colour-only band cue, unlabelled candidate checkbox, band select that submits on change, btn-sm under 44px on the attribution page) join the Phase 41.1 scope list as their own group with no REQ-IDs; success criterion 5 closes a UI item in the 40-UI-SPEC.md F6 row; the template fix is Phase 41.1's"

requirements-completed: [TRIAGE-01, TRIAGE-02]

coverage:
  - id: D1
    description: "The ROADMAP Phase 41.1 section lists the four Phase 40 UI items as (a)-(d) in their own group, with the header and success criterion 5 widened, and no new REQ-ID"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "Task 1 automated checker: OK: Phase 40 UI group (a)-(d), header, criterion 5 and the F6 row pointer; 41-06 checkers still OK"
        status: pass
    human_judgment: true
    rationale: "The wording of the four bullets is a human-check in the plan (Task 1); the developer approved it at the tracer checkpoint"
  - id: D2
    description: "Every sentence about which findings Phase 41.1 carries names the Phase 40 UI items: checklist bullet, inserted-phase note, coverage line, triage note paragraph, STATE.md line, 40-UI-SPEC.md F6 row and 40-UI-REVIEW.md pointer"
    requirement: TRIAGE-02
    verification:
      - kind: other
        ref: "Task 2 automated checker: OK: bullet, note, coverage, triage paragraph, STATE.md line and UI-REVIEW pointer; 41-06 checkers still OK"
        status: pass
    human_judgment: false
  - id: D3
    description: "The Phase 41 gate stays green and nothing outside .planning/ changes"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash .planning/phases/41-todo-triage-seed-notes/41-check.sh all -> ALL OK; roadmap validate -> warnings []"
        status: pass
    human_judgment: false

duration: 15min
completed: 2026-10-13
---

# Phase 41 Plan 07: Phase 40 UI items routed to Phase 41.1 (G-41-5) Summary

**Phase 41.1 now owns the four accessibility items Phase 40's UI design contract and UI review had sent to Phase 41 (colour-only band cue, unlabelled candidate checkbox, band select that submits on change, `btn-sm` under 44px on the attribution page), as their own group in the ROADMAP scope list with no REQ-IDs, and every sentence about which findings 41.1 carries is true again.**

This plan supersedes 41-06 must_haves truth 1 and 41-VERIFICATION.md truth 15: the 41.1 scope list holds 27 entries, the 23 review findings unchanged plus 4 Phase 40 UI items.

## Performance

- **Duration:** about 15 min (including the Task 1 tracer checkpoint round trip)
- **Completed:** 2026-10-13
- **Tasks:** 2
- **Files modified:** 5 (planning files only)

## Accomplishments

- Task 1 (tracer): the Phase 40 UI group (four bullets) went into the ROADMAP 41.1 scope list directly after the Phase 40 ledger group; the Review findings header now names gaps G-41-2 and G-41-5; success criterion 5 closes a UI item in the 40-UI-SPEC.md F6 row; the 40-UI-SPEC.md F6 row's Suggested handling cell points at Phase 41.1 and G-41-5. Checkpoint: the developer reviewed the wording of the group and the F6 row at the tracer feedback gate and answered "Approved". The orchestrator also checked the four bullets against the 40-UI-SPEC.md F6 row and the 40-UI-REVIEW.md btn-sm note, and they match.
- Task 2: the 41.1 checklist bullet, the inserted-phase note and the coverage line (now "23 review findings and 4 Phase 40 UI items", still 42/42) name the UI items; the triage note's "Not covered by this note" body relabels its list "(23 review findings, gap G-41-2)" and gains one G-41-5 paragraph; STATE.md Roadmap Evolution has one new "Phase 41.1 also takes the Phase 40 UI items 2026-10-13" line directly after the G-41-2 line; the 40-UI-REVIEW.md btn-sm line ends with the Phase 41.1 / G-41-5 pointer.

## The four UI items as routed

- (a) colour-only band cue: the sole High-band candidate shows its checkbox instead of the "High" badge, so its band is carried by the green bar and the score only (WCAG 1.4.1).
- (b) unlabelled checkbox: the candidate checkbox in both worklists has no accessible name.
- (c) band select submits on change: `select#band-filter` submits from an `onchange` handler and has no submit button (40-UI-REVIEW.md Priority Fix 1).
- (d) small buttons: the attribution page's `btn-sm` controls (about 31px) below 44px; scoped to this page, may be closed with a reason since 40-UI-SPEC.md already accepts the size for a desktop staff tool.

All four live in `src/templates/campaigns/attribution_queue.html`; the template fix is Phase 41.1's and was not touched here. Nothing else from 40-UI-REVIEW.md and nothing from the 39-RESEARCH.md create_todo note was routed.

## Task Commits

1. **Task 1 (tracer): Phase 40 UI group, header, criterion 5, F6 row pointer** - `6b9375b` (docs)
2. **Task 2: bullet, note, coverage line, triage paragraph, STATE.md line, UI-REVIEW pointer** - `2a7c0af` (docs)

**Plan metadata:** the final docs(41-07) commits (SUMMARY, then STATE.md, ROADMAP.md).

## Verification results (on the committed tree after Task 2)

`bash .planning/phases/41-todo-triage-seed-notes/41-check.sh all`:

```text
OK V1
OK V2
OK V3
OK V4
OK V5
OK V5b
OK V6
OK V7
OK V8
OK V9
OK V10
OK V11
ALL OK
```

`roadmap validate`: `{"warnings": []}`.

- Task 1 checker: `OK: Phase 40 UI group (a)-(d), header, criterion 5 and the F6 row pointer; 41-06 checkers still OK` (also re-run after Task 2, still OK).
- Task 2 checker: `OK: bullet, note, coverage, triage paragraph, STATE.md line and UI-REVIEW pointer; 41-06 checkers still OK`, followed by `OK: task files committed`.
- 41-06 Task 2 and Task 3 checkers: both embedded in the two 41-07 checkers and both reported "still OK".

## Files Created/Modified

- `.planning/ROADMAP.md` - Phase 40 UI group, widened header and criterion 5, bullet, inserted-phase note, coverage line
- `.planning/phases/40-notebook-isolation-attribution-page/40-UI-SPEC.md` - F6 row's Suggested handling cell (only changed line)
- `.planning/v2.5-TRIAGE.md` - relabelled line and G-41-5 paragraph in the Not-covered body
- `.planning/STATE.md` - one Roadmap Evolution line
- `.planning/phases/40-notebook-isolation-attribution-page/40-UI-REVIEW.md` - btn-sm note pointer (only changed line)

## Decisions Made

See `key-decisions`: the four UI items join the 41.1 scope list as their own group with no REQ-IDs; success criterion 5 closes a UI item in the 40-UI-SPEC.md F6 row.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## Note for re-verification

The Task 2 checker's rule "every docs(41-07) commit after the plan commit touches only the five plan files" applies to the two task commits. It printed OK at Task 2 time, when only `6b9375b` and `2a7c0af` existed. A re-run after completion will list extra files from the closing commits: `41-07-SUMMARY.md`, and `.planning/state.json` if the completion commit includes it. That is expected, not a regression. Likewise the clean-tree test (`git status --porcelain`) is limited to the plan's files, so the user's untracked files do not affect it.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

Re-run `/gsd-verify-work 41` for UAT test 5; then Phase 41.1 is ready for `/gsd-discuss-phase 41.1`, whose scope is the FIX requirements plus the review-findings and Phase 40 UI list in the ROADMAP section (a template change there meets the UI safety gate).

## Self-Check: PASSED

Files exist: the five plan files and this SUMMARY. Commits 6b9375b and 2a7c0af are ancestors of HEAD.
