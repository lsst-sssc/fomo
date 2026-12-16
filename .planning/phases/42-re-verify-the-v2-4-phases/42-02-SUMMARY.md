---
phase: 42-re-verify-the-v2-4-phases
plan: 02
subsystem: testing
tags: [reverification, phase-34, verification-report, developer-checkpoint, planning-only]

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plan 42-01's check script, Phase 34 packet, verifier brief, baseline suite run and empty ledger
  - phase: 41.1-triage-fixes
    provides: FIX-12, FIX-14 and FIX-15 and 41.1-VERIFICATION.md, which the superseded entries cite
provides:
  - a refreshed, non-stale Phase 34 report (gaps_found, 91/94) with the v3 digest, the Phase 42 trigger and 12 superseded entries
  - the Phase 34 section of 42-REVERIFY-LEDGER.md, filled, with the developer's reply verbatim
  - the confirmed score rule every later report uses
affects: [42-03, 42-04, 42-05, 42-06, 42-07]

actuals:
  tokens: 34000   # chars/4 over `git diff 6ce801b3 HEAD` (136,421 chars); about three quarters of it is the verifier's rewrite of the report, not executor text
  tasks: 3
  commits: 2
plan_head_before: 6ce801b3587d68c1f077683f8cbefde57af05424
plan_head_after: 556449efd177e8cfea1576eb57aa7d321a2f24f7

tech-stack:
  added: []
  patterns:
    - "Executor completes the packet, stops at a blocking-human checkpoint, the orchestrating session dispatches the verifier and the developer decides, a continuation records it"

key-files:
  created: []
  modified:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-34.md
    - .planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md

key-decisions:
  - "Score rule confirmed (2026-12-16): superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately"
  - "All 12 superseded entries agreed (1-3 FIX-14, 4 FIX-15, 5-6 FIX-12, 7-12 Phase 40 D-03/D-04)"
  - "Gap G-34-R1 recorded, not fixed now: wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it"
  - "Human item 1 (SC 4 / SCHED-06 live narrowing) left open as a forward watch of a queued record on the branch calendar"

requirements-completed: []  # REVERIFY-01 and REVERIFY-02 span all five phases; plan 42-07 ticks them (check V11), so none is ticked here

coverage:
  - id: D1
    description: "Phase 34 report re-run against v2.5 HEAD: non-stale, v3 digest, Phase 42 trigger, 12 superseded entries with citations, one gap"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 34 post V3 V5 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "The developer's decision on every gap, superseded entry and human item recorded in the report and the ledger"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V10 34"
        status: pass
    human_judgment: false
  - id: D3
    description: "Human item 1 (SC 4 / SCHED-06): a queued record seen to narrow [Q] -> [S] -> [O] with the unattended runner as the only actor"
    verification: []
    human_judgment: true
    rationale: "Needs a real record to be placed and observed over real nights; no snapshot taken after the fact shows one record at all three stages. Left open by the developer as a forward watch"

duration: about 15 min of executor time (Task 1 on 2026-10-16, Task 3 on 2026-12-16); elapsed time two months because the plan paused at the checkpoint
completed: 2026-12-16
status: complete
---

# Phase 42 Plan 02: Phase 34 re-verification Summary

**Archived Phase 34 now has a non-stale report against v2.5 HEAD (gaps_found, 91/94 must-haves, 12 superseded entries each citing a FIX or a Phase 40 decision); the developer agreed all 12, recorded the one gap (a wording error in the demo notebook's SCHED-06 section), passed the 15 prohibition verdicts and left the live narrowing watch open; Phase 42.1 was not needed.**

## Performance

- **Duration:** about 15 min of executor time; the plan was interrupted for two months at the checkpoint (see below)
- **Started:** 2026-10-16 (Task 1)
- **Completed:** 2026-12-16 (Task 3)
- **Tasks:** 3 (Task 1 tracer, Task 2 orchestrator and developer, Task 3 continuation)
- **Files modified:** 3, all under `.planning/`

## Outcome of the re-verification

- **Status and score:** `gaps_found`, 91/94 must-haves verified. Verified `2026-12-16T23:18:54Z` (the finalise run). Trigger: Phase 42 re-verification against v2.5 HEAD `1003b8d3` (BASE `1003b8d301535f510f8095277fd9b395cc493486`; run at HEAD `643ba5c4`, whose code equals BASE). Previous report: passed 14/14 on 2026-09-15.
- **Score rule as confirmed:** superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately. Confirmed by the developer at the Phase 34 checkpoint, 2026-12-16.
- **Superseded entries (12, all agreed by the developer):**
  1. FIX-14: Phase 34 SC 1, CANCELED record with no stored block has no event
  2. FIX-14: 34-01 truth 1, saving such a record removes its event
  3. FIX-14: 34-01 truth 3, the one narrow exception to marked-never-dropped
  4. FIX-15: 34-01 truth 3, `[o]` instead of `[X]` for an expired record that took data
  5. FIX-12: 34-02 truth 11, request token instead of the coarse aperture token
  6. FIX-12: 34-02 truth 13, request token kept under `[O]`
  7. Phase 40 D-03/D-04 (WARN-05): 34-04 truth 2, takeover shown by the notebook
  8. Phase 40 D-03/D-04: 34-04 truth 5, first and second sweep lines differ
  9. Phase 40 D-03/D-04: 34-07 truth 1, takeover cell shows real work
  10. Phase 40 D-03/D-04: 34-07 truth 2, first sweep non-zero and second all zero
  11. Phase 40 D-03/D-04: 34-07 truth 3, an empty takeover fails loudly
  12. Phase 40 D-03/D-04: 34-07 truth 4, the notebook quotes the observed re-titled pair
- **Deferred (not counted):** 34-03 truth 2, the legacy bracket-word prefixes, addressed in Phase 37 (`solsys_code/status_vocabulary.py`).
- **Gap G-34-R1 (disposition: recorded):** the demo notebook `project_observation_calendar_demo.ipynb` calls the committed baseline JSON the evidence of SCHED-06's 2026-09-12 closure, but the JSON at HEAD is plan 35-11's 2026-09-15 recapture (50 records, neither 4378046 nor 4378332). The real evidence is the 2026-09-11 capture in git history (`a87f5f85`). Covers part of 34-04 truth 6 and 34-07 truth 4. Developer's reason: wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it.
- **Human items:**
  - Item 1 (SC 4 / SCHED-06, live narrowing `[Q]` -> `[S]` -> `[O]` with the unattended runner as the only actor): **left open** by the developer as a forward watch of a queued record on the branch calendar. The verifier's forward check names record 4472599 first, then 4472600, 4472601, 4472602, 4463881, 4463882, 4470764 and the other records now at `[Q]`, one read-only snapshot a day, passing when one record is seen at `[S]` then `[O]` with every write inside a logged tick. Phase 37.1 changed which block is stored, so the 2026-09-12 UAT pass is not carried.
  - Item 2 (the 15 judgment-tier prohibitions, including Phase 35's linked-run step calling `sun_event()` inside the `post_save` path, 35-CONTEXT D-11): **passed**.
- **Finalise dispatch:** yes. **Phase 42.1 inserted:** no (no gap is fix-now). **FIX ids:** none.

## The two-month interruption and the more-evidence run

- 2026-10-16: Task 1 committed the packet's leads; the orchestrator's first verifier dispatch wrote the report (gaps_found, 91/94); the session then ended before the developer replied.
- 2026-12-16: the plan resumed at the checkpoint and the report was shown. On human item 1 the developer asked for more evidence, in particular whether importing the requests made since 2026-10-16 would let the runner catch up. Per the plan's flagged assumption ("Developer replies more evidence") one more verifier dispatch ran with the same packet plus that question. It found that no import is needed (the runner's discovery step re-reads the whole of `KEY2026B-004` every tick and had already created 343 records since the 2026-10-16 snapshot; the portal's request-group count matched what the runner saw) and that a manual import would be a second actor, which SC 4 excludes. It also re-derived the runner's own history from new stamped snapshots and the log (including a recurring tick that holds the lock, which makes a record jump from `[Q]` straight to `[O]`), and gave the forward check above. The checkpoint was shown again; the developer answered and the finalise dispatch applied the answers.
- So the verifier ran three times in all: first run, one more-evidence run, one finalise run. After the finalise run `42-check.sh V4 34 pre V3 V5 V6` and V1 printed only OK lines, and `roadmap.get-phase 42.1` reported `found: false`.

## Task Commits

1. **Task 1 (tracer): the Phase 34 leads and pre-flight in the dispatch packet** - `643ba5c4` (docs)
2. **Task 2: dispatch, check, developer checkpoint** - no executor commit (orchestrator and developer); it produced the report, left uncommitted until Task 3
3. **Task 3: disposition keys on G-34-R1 and the ledger's Phase 34 section** - `556449ef` (docs)

The measured count from the persisted base `6ce801b3` (the parent of Task 1) to the Task 3 commit is 2 commits.

## Files modified

- `.planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-34.md`: `## Phase-specific leads` items a-h and the pre-flight line (Task 1).
- `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md`: rewritten by the verifier (not by the executor); the executor's only edit was `disposition: recorded`, `disposition_reason` and `decided_at: "2026-12-16T23:16:58Z"` on gap G-34-R1.
- `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md`: `score_rule:` line confirmed and the `## Phase 34` section filled, with the developer's reply in `developer_reply: |`.
- Not touched: `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md` (apart from the closing plan-progress update) and no Phase 42.1 directory, because no gap is fix-now.

## Deviations from Plan

None - plan executed as written. Step 4 of Task 3 did not apply (no fix-now gap). The only departure from the usual flow is that the plan resumed two months after its checkpoint was first reached and ran one extra verifier dispatch for the developer's question, as the plan's flagged assumptions allow.

## Verification

`bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 34 post V10 34 V3 V5 V6` printed `OK V4 34 post`, `OK V10 34`, `OK V3`, `OK V5`, `OK V6`; `roadmap validate` printed `"warnings": []`; no file under `.planning/milestones/` other than the report, no `.planning/REQUIREMENTS.md` and no `.planning/ROADMAP.md` change was left uncommitted; the branch is `issue37-telescope-runs-calendar`.

## Known Stubs

None.

## Threat Flags

None. No file outside `.planning/` was touched and no network or database access was made by the executor; no token, response body or exception message appears in any Phase 42 file (check V5).

## Issues for later plans

- Human item 1 stays open: someone must watch a queued record (record 4472599 first) narrow on the branch calendar. Plan 42-07's final status sweep should say Phase 34 is `gaps_found` with this one human item unresolved.
- Advisory notes in the report for later runbook edits: `docs/runbooks/telescope_runs_calendar.rst` lines 165-166 (FIX-14 residue) and 3388-3392 (FIX-12 residue).
- Operations note (Phase 36 scope): unattended ticks occasionally hold the lock for hours (2026-12-16T12:15Z to 16:45Z, 17 skipped ticks).

## Self-Check: PASSED

- FOUND: `643ba5c4` and `556449ef` are ancestors of HEAD.
- FOUND: `34-VERIFICATION.md` carries `disposition: recorded` on its one gap; `42-REVERIFY-LEDGER.md` has no `pending` value under `## Phase 34`.
