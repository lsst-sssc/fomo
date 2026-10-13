---
phase: 41-todo-triage-seed-notes
plan: 03
subsystem: planning
tags: [triage, todos, fix-now, requirements-ids]

requires:
  - phase: 41-todo-triage-seed-notes
    provides: 41-check.sh with V3f/V3p/V7 and the pinned BASE (plan 41-01); the locked fix-now table in 41-CONTEXT.md
provides:
  - a "## Triage (Phase 41)" section naming FIX-01..FIX-13 in each of the 13 locked fix-now todos
  - the Reason text 41-04 copies verbatim into TRIAGE-v2.5.md, and the FIX ids 41-05 gives the requirements
affects: [41-04, 41-05, 41.1]

actuals:
  tokens: 6000
  tasks: 3
  commits: 3

plan_head_before: 4137bbc66a9bd25d0d7ad3b194ffc2d31c96ebc5
plan_head_after: 0453e5cdc0b02ec1e9e6e630974f4b73b87d90b6

key-files:
  created: []
  modified:
    - .planning/todos/pending/2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md
    - .planning/todos/pending/2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md
    - .planning/todos/pending/2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md
    - .planning/todos/pending/2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md
    - .planning/todos/pending/2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md
    - .planning/todos/pending/2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md
    - .planning/todos/pending/2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md
    - .planning/todos/pending/2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md
    - .planning/todos/pending/2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md
    - .planning/todos/pending/2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md
    - .planning/todos/pending/2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md
    - .planning/todos/pending/2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md
    - .planning/todos/pending/2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md

key-decisions:
  - "FIX-01..FIX-13 follow 41-CONTEXT's table order and are never renumbered; D-08 outcomes that come out fix now take FIX-14 on"

patterns-established:
  - "Append-only Triage section: Disposition, Reason and Decided lines after ## Solution, frontmatter untouched, checked as a byte prefix of BASE by V3f"

requirements-completed: [TRIAGE-01, TRIAGE-02]

coverage:
  - id: D1
    description: "All 13 locked fix-now todos carry exactly one Triage section with Disposition: fix now to FIX-NN, Phase 41.1, the plan's Reason text and a Decided line, appended only"
    requirement: TRIAGE-02
    verification:
      - kind: other
        ref: "bash 41-check.sh V3f prints OK V3f (red run after each of the first two commits listed exactly the not-yet-done FIX ids)"
        status: pass
    human_judgment: false
  - id: D2
    description: "Nothing outside .planning/ changed, the evidence files stay untracked, the database hash is unchanged"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash 41-check.sh V7 prints OK V7 after every task"
        status: pass
    human_judgment: false

duration: 8min
completed: 2026-10-12
status: complete
---

# Phase 41 Plan 03: Fix-now Triage Sections Summary

**Thirteen locked fix-now todos now each carry a `## Triage (Phase 41)` section naming FIX-01..FIX-13 and Phase 41.1, appended with the frontmatter, Problem and Solution untouched.**

## Accomplishments

- Appended the three-line section (Disposition with the U+2192 arrow, Reason, Decided 2026-10-12) to each file in 41-CONTEXT order, three commits, named paths only.
- The tracer step (FIX-01..04) proved the layout and V3f together: the red run listed exactly FIX-05..FIX-13; after the second commit exactly FIX-10..FIX-13; after the third `OK V3f`.
- The D-08 todos (failed-or-aborted window, D-07 cancelled cadence) were not touched.

## FIX id to file mapping

| FIX | File (under .planning/todos/pending/) |
|---|---|
| FIX-01 | 2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md |
| FIX-02 | 2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md |
| FIX-03 | 2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md |
| FIX-04 | 2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md |
| FIX-05 | 2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md |
| FIX-06 | 2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md |
| FIX-07 | 2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md |
| FIX-08 | 2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md |
| FIX-09 | 2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md |
| FIX-10 | 2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md |
| FIX-11 | 2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md |
| FIX-12 | 2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md |
| FIX-13 | 2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md |

## Task Commits

1. **Task 1 (tracer): FIX-01..FIX-04** - `847c43f`
2. **Task 2: FIX-05..FIX-09** - `2e996bf`
3. **Task 3: FIX-10..FIX-13** - `0453e5c`

Final check run: `OK V3f`, `OK V3p`, `OK V7`.

## Deviations from Plan

None - plan executed exactly as written. The Reason texts are the plan table's, word for word (none changed). The appends were done with a short script in the scratchpad rather than the Edit tool, to write 13 identical-layout sections without transcription slips; the sections were checked by V3f, which compares the file at BASE as a byte prefix.

## Issues Encountered

None. The plan-head ledger file (`gsd-plan-head-before-41-03`) did not exist, so `plan_head_before` is the commit before the first task commit (`4137bbc`), and `commits: 3` was measured with `git rev-list --count 4137bbc..HEAD`.

## Known Stubs

None.

## Threat Flags

None. Only `.planning/` text files changed.

## Next Phase Readiness

41-04 can copy each Reason verbatim into TRIAGE-v2.5.md (V3 compares them) and 41-05 can give REQUIREMENTS.md the FIX-01..FIX-13 lines. 41-02 is still awaiting its D-08 checkpoint decision; any D-08 fix-now item starts at FIX-14.

## Self-Check: PASSED

All 13 files carry the section (V3f OK); commits 847c43f, 2e996bf and 0453e5c are ancestors of HEAD.
