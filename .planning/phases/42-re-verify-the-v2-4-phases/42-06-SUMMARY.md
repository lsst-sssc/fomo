---
phase: 42-re-verify-the-v2-4-phases
plan: 06
subsystem: testing
tags: [reverification, phase-37-1, verification-report, developer-checkpoint, alloc-06, planning-only]

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plan 42-05's Phase 37 ledger section, FIX-16 to FIX-19 and the Phase 42.1 entry, plus the check script, brief and Phase 37.1 packet from 42-01
  - phase: 41.1-triage-fixes
    provides: FIX-08, FIX-12 and FIX-15 (the v2.5 changes to discovery that Phase 37.1's carried evidence had to be checked against)
provides:
  - a refreshed, non-stale Phase 37.1 report (gaps_found, 176/177, v3 digest, Phase 42 trigger, 16 superseded split parts, 1 gap recorded)
  - the Phase 37.1 section of 42-REVERIFY-LEDGER.md, filled, with the developer's reply verbatim
affects: [42-07, 42.1]

actuals:
  tokens: 34600   # chars/4 over `git diff 020fb423 HEAD` (138,317 chars); most of it is the verifier's rewrite of the report, not executor text
  tasks: 3
  commits: 2
plan_head_before: 020fb42365650baf2eb49806128b4ad39c65ef53
plan_head_after: 3d1cd5a6

tech-stack:
  added: []
  patterns:
    - "Executor completes the packet and its leads, stops at a blocking-human checkpoint, the orchestrating session dispatches the verifier (and one finalise dispatch) and the developer decides, a continuation records the outcome"

key-files:
  created: []
  modified:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.1.md
    - .planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
    - .planning/STATE.md
    - .planning/ROADMAP.md

key-decisions:
  - "Superseded entries 1-16 (FIX-08 x5, Phase 40 CONTEXT decisions x3, FIX-15 x4, notebook counts from FIX-12/FIX-08/FIX-15 x4, all split parts of truths whose remaining part is counted) agreed"
  - "Gap G1 (37.1-17 truth 10: a real LCO request id, 4378036, in an example failing-tick log line at docs/runbooks/telescope_runs_calendar.rst:2724) is recorded, not fixed: the developer adopted the verifier's proposed reason (wording in an example log line, not behaviour; a public portal request number, not a credential; the correction example IN-38 protects is fine)"
  - "Human item 1 (the ten judgment-tier prohibition verdicts J1-J10) passed"
  - "Phase 42.1 already existed; no new FIX id from this re-run"

requirements-completed: []  # REVERIFY-01 and REVERIFY-02 span all five phases; plan 42-07 ticks them (check V11), so none is ticked here

coverage:
  - id: D1
    description: "Phase 37.1 report re-run against v2.5 HEAD: non-stale, v3 digest, Phase 42 trigger, 16 superseded split parts with citations, one gap"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 37.1 post V3 V5 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "The developer's decision on each superseded entry, the gap and the human item recorded in the report and the ledger"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V10 37.1"
        status: pass
    human_judgment: false

duration: about 20 min of executor time (Tasks 1 and 3 on 2026-12-17); the plan paused at the checkpoint for the verifier dispatch and the developer's answers
completed: 2026-12-17
status: complete
---

# Phase 42 Plan 06: Phase 37.1 re-verification Summary

**Archived Phase 37.1 now has a non-stale report against v2.5 HEAD (gaps_found, 176/177 must-haves, 16 superseded split parts, 1 gap, no human item open). The one gap, a real request id in an example log line of the runbook, was recorded by the developer, not fixed. No fix-now gap came out of this re-run, but four came out of the five re-runs together (FIX-16 to FIX-19), so plan 42-07 waits for Phase 42.1.**

## Outcome of the re-verification

- **Status and score:** `gaps_found`, 176/177 must-haves verified. Verified `2026-12-17T23:54:15Z` (the finalise run). Trigger: Phase 42 re-verification against v2.5 HEAD `1003b8d3` (BASE `1003b8d301535f510f8095277fd9b395cc493486`; run at HEAD `6b18a081`, whose code equals BASE because every later commit touches only `.planning/`). Previous report: passed 186/186 on 2026-10-06. Fresh mode: the must-haves are the 17 plans' 174 truths plus the six success criteria, not the old 186-truth list.
- **Score rule as confirmed at the Phase 34 checkpoint:** superseded truths, and truths replaced within v2.4 by a later plan, count in neither the numerator nor the denominator. Three whole truths replaced within v2.4 by later Phase 37.1 plans or UAT decisions are named in the report body and left out of the count. The one failure is 37.1-17 truth 10 (G1).
- **Superseded entries (16, all agreed):** FIX-08 x5 (37.1-01's sweep-summary ending now reads `system links: N, links skipped: M, links failed: K`; a raised link write is a failed outcome; the unattended `step discovery:` line; `backfill_lco_observation_records`' summary ending; the runbook's wording of that line); Phase 40 decisions x3 (D-01 with D-04; D-06, D-08, D-10 and D-11; D-11, D-13 and D-14, the notebook scratch-database setup and the notebook guard); FIX-15 x4 (the `[X]` legend row, its runbook clause, and the took-data lookup in `_resolve_took_data()` with its second production caller); and the FIX-12, FIX-08 and FIX-15 notebook counts x4 (`backfill_lco_observations_demo.ipynb` now has 59 cells, 32 code cells and 31 PASS lines). All sixteen are split parts of truths whose remaining part is counted.
- **Carried UAT evidence:** `37.1-UAT.md` tests 11 and 12 were carried with stated checks that the system-link path and block selection are unchanged in effect at HEAD, against FIX-12's `request_site`, FIX-15's `took_data` and FIX-08's failed outcome. Test 13 was carried as history, tests 14 and 15 as history of decisions, and test 16 re-derived. The Didymos live re-run was not repeated.
- **Gap (1):** G1, 37.1-17 truth 10 (IN-38): the runbook's failing-tick example log at `docs/runbooks/telescope_runs_calendar.rst:2724` reads `observation_id=4378036 HTTPError 502`, and 4378036 is a real LCO request. The line dates from quick task 260927-eqs, before plan 37.1-17; no v2.5 commit touched it. **Disposition: recorded** (the developer adopted the verifier's reason: wording in an example log line, not behaviour; a public portal request number, not a credential; the correction example IN-38 protects is fine).
- **Human item (1):** the ten judgment-tier prohibition verdicts (J1 to J10) on code and notebooks changed since 37.1. The developer saw them in a table and answered **pass**. Nothing is left open.
- **Advisories (3):** carried in the report body.
- **Dispatches:** one verifier dispatch wrote the report and one finalise dispatch applied the developer's answers (`finalise_dispatch: yes`). No retry dispatch was needed. The verifier built no docs and ran no notebook.
- **Phase 42.1:** already existed, so nothing was inserted (`inserted_42_1: already`). No FIX id was added (`fix_ids: none`); REQUIREMENTS.md is untouched by this plan.

## Does plan 42-07 run next?

**No: 42-07 waits for Phase 42.1.** No gap in this re-run was fix-now, but across the five re-runs four gaps were called fix-now: FIX-16 and FIX-17 (Phase 36) and FIX-18 and FIX-19 (Phase 37). Per D-15 the milestone record cannot be written until Phase 42.1 has landed and the affected reports have been re-run. The route is: `/gsd-plan-phase 42.1`, then execute it, then re-run every v2.4 report whose covered files the fixes touch, then `/gsd-execute-phase 42 --wave 7`.

- **This report is affected:** FIX-16 edits `make_request` calls in `solsys_code/management/commands/backfill_lco_observations.py` and `solsys_code/observation_blocks.py`, and FIX-17 and FIX-18 touch `docs/runbooks/telescope_runs_calendar.rst`. All of these are in Phase 37.1's covered files, so its digest will go stale once they change. Phase 37.1 should be re-run after 42.1, together with Phases 34, 36 and 37, and Phase 35 for the runbook. FIX-18's `campaign_gap.py` change is not itself a Phase 37.1 covered file, but `campaign_attribution.py` is, so check that when 42.1 is planned.
- **Still open from plan 42-02:** Phase 34's human item 1, the live `[Q]` to `[S]` to `[O]` watch of record 4472599. Plan 42-07's final status sweep should still say so.

## Task Commits

1. **Task 1 (tracer): the Phase 37.1 leads, the earlier decisions and the pre-flight in the dispatch packet** - `6b18a081` (docs)
2. **Task 2: dispatch, check, developer checkpoint** - no executor commit (orchestrator and developer); it produced the report, left uncommitted until Task 3
3. **Task 3: the disposition keys on G1, the ledger's Phase 37.1 section** - `3d1cd5a6` (docs)

The measured count from the persisted base `020fb423` (the parent of Task 1) to the Task 3 commit is 2 commits.

## Files modified

- `.planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.1.md`: the earlier-decisions section, leads a to h and the pre-flight line (Task 1).
- `.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md`: rewritten and finalised by the verifier; the executor's only edit was the `disposition`, `disposition_reason` and `decided_at` keys on G1.
- `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md`: the `## Phase 37.1` section filled, with `reply_collected:` before `developer_reply: |`.
- `.planning/STATE.md` and `.planning/ROADMAP.md`: plan progress and position, in the closing commit.

## Deviations from Plan

None. Task 3 was executed as written; its fix-now step (4) did not apply because no gap was fix-now.

- Commit trailer: the commits carry the harness's Co-Authored-By line (`Claude Sonnet 5.5`) with the session URL.
- Paired docs (CLAUDE.md): no mapped module or runbook page changed here; none owed. The G1 wording fix, if the developer ever wants it, is a one-line runbook edit and is not filed.

## Verification

`bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 37.1 post V10 37.1 V3 V5 V6` printed `OK V4 37.1 post`, `OK V10 37.1`, `OK V3`, `OK V5`, `OK V6`; `roadmap validate` printed `"warnings": []`; nothing under `.planning/milestones`, the phase directory, `.planning/REQUIREMENTS.md` or `.planning/ROADMAP.md` was left uncommitted before the closing commit; the branch is `issue37-telescope-runs-calendar`.

## Known Stubs

None.

## Threat Flags

None. No file outside `.planning/` was touched by the executor and no command beyond read-only checks ran. The verifier's live-data check of request 4378036 came from a read-only snapshot with its time stamped (2026-12-17T23:12:35Z). No token, response body or exception message appears in any Phase 42 file (check V5).

## Self-Check: PASSED

- FOUND: `6b18a081` and `3d1cd5a6` are ancestors of HEAD.
- FOUND: `42-REVERIFY-LEDGER.md` has no `pending` value under `## Phase 37.1`; the one gap in the report carries `disposition: recorded`, a reason and `decided_at`.
