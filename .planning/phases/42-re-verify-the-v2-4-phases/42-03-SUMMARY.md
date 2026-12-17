---
phase: 42-re-verify-the-v2-4-phases
plan: 03
subsystem: testing
tags: [reverification, phase-35, verification-report, developer-checkpoint, d17-check, cr-05, planning-only]

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plan 42-02's confirmed score rule, the Phase 34 ledger section, and the check script, brief and Phase 35 packet from 42-01
  - phase: 41.1-triage-fixes
    provides: FIX-02 and 41.1-VERIFICATION.md, which superseded entries 1-3 cite
  - phase: 40-notebook-isolation-attribution-page
    provides: CONTEXT D-01, D-03 and D-04 (WARN-05), which superseded entries 4-6 cite
provides:
  - a refreshed, non-stale Phase 35 report (passed, 247/247, v3 digest, Phase 42 trigger, 6 superseded entries, no gap)
  - the Phase 35 section of 42-REVERIFY-LEDGER.md, filled, with the developer's reply verbatim and the d17_check line
  - the folded CR-05 todo's dated Checked line (0 trigger rows; the todo stays parked)
affects: [42-04, 42-05, 42-06, 42-07]

actuals:
  tokens: 38000   # chars/4 over `git diff 39ec7a64 HEAD` (152,549 chars); most of it is the verifier's rewrite of the report, not executor text
  tasks: 3
  commits: 2
plan_head_before: 39ec7a64e89480a19f06477a847487f566cb19db
plan_head_after: f954231f0c19d327972eb56ae64d277a39d2fb67

tech-stack:
  added: []
  patterns:
    - "Executor completes the packet and runs the read-only D-17 snapshot query, stops at a blocking-human checkpoint, the orchestrating session dispatches the verifier and the developer decides, a continuation records it"

key-files:
  created: []
  modified:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-35.md
    - .planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/35-VERIFICATION.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
    - .planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md

key-decisions:
  - "All six superseded entries agreed (1-3 FIX-02, 4-6 Phase 40 D-01/D-03/D-04)"
  - "D-17 agreed: the check found no human-confirmed allocation night that overlaps a linked observation's event, so the CR-05 todo stays parked and no gap was raised"
  - "Human item 1 (the eight judgment-tier prohibition verdicts J1-J8) passed"
  - "No gap, so no FIX id and no Phase 42.1"

requirements-completed: []  # REVERIFY-01 and REVERIFY-02 span all five phases; plan 42-07 ticks them (check V11), so none is ticked here

coverage:
  - id: D1
    description: "Phase 35 report re-run against v2.5 HEAD: non-stale, v3 digest, Phase 42 trigger, 6 superseded entries with citations, no gap, CR-05 named as the acknowledged narrowing of SC 3"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 35 post V3 V5 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "The developer's decision on every superseded entry, the D-17 result and the human item recorded in the report and the ledger"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V10 35"
        status: pass
    human_judgment: false
  - id: D3
    description: "D-17: the CR-05 trigger was checked on a stamped read-only snapshot and the todo carries the dated result"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V8"
        status: pass
    human_judgment: false

duration: about 25 min of executor time (Task 1 on 2026-12-16, Task 3 on 2026-12-17); the plan paused at the checkpoint overnight
completed: 2026-12-17
status: complete
---

# Phase 42 Plan 03: Phase 35 re-verification and the D-17 check Summary

**Archived Phase 35 now has a non-stale report against v2.5 HEAD (passed, 247/247 must-haves, 6 superseded split parts, no gap); the folded CR-05 trigger was checked on a fresh read-only snapshot and found nothing, so its todo stays parked; the developer agreed everything and passed the one human item; Phase 42.1 was not needed.**

## Performance

- **Duration:** about 25 min of executor time; the plan paused overnight at the checkpoint
- **Started:** 2026-12-16 (Task 1)
- **Completed:** 2026-12-17 (Task 3)
- **Tasks:** 3 (Task 1 tracer, Task 2 orchestrator and developer, Task 3 continuation)
- **Files modified:** 4, all under `.planning/`

## The D-17 check

`D-17 check (snapshot 2026-12-16T15:27:28-0800): 0 trigger rows; 30 ALLOC events; 0 human-confirmed ALLOC nights; 595 CampaignRunObservation rows.`

This is the query from the plan: a human-confirmed `ALLOC:` night (companion row `confirmed_by_id` set) that overlaps the event of an observation linked to the same run. It was run on a `mode=ro` online-backup copy of `src/fomo_db.sqlite3` taken through `snapshot_database()` into scratch, with plain `sqlite3` and no Django. The copy was deleted afterwards. The live database was never opened directly.

Result: no doubled night. The developer agreed (`d17: agree`) on 2026-12-17. The CR-05 todo `.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md` now ends with a dated `Checked:` line giving the snapshot time and the result, and stays parked under `.planning/todos/pending/`. Its frontmatter and earlier lines are unchanged. The report names CR-05 as the already-acknowledged narrowing of v2.4 SC 3 (acknowledged in 35-UAT test 6 on 2026-09-16), not as a new gap.

## Outcome of the re-verification

- **Status and score:** `passed`, 247/247 must-haves verified. Verified `2026-12-17T13:42:52Z` (the finalise run; the findings come from the 2026-12-16T23:42:04Z run). Trigger: Phase 42 re-verification against v2.5 HEAD `1003b8d3` (BASE `1003b8d301535f510f8095277fd9b395cc493486`; run at HEAD `5428fc9f`, whose code equals BASE because every commit after BASE touches only `.planning/`). Previous report: passed 253/253 on 2026-09-16. The digest is `v3:sha256:0a5a9425...`.
- **Score rule as confirmed at the Phase 34 checkpoint:** superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator. Here the six superseded entries are split parts of truths whose remaining part is counted, and 7 whole truths replaced within v2.4 by later Phase 35 gap-closure plans are named in the report body and left out of the count.
- **Superseded entries (6, all agreed by the developer):**
  1. FIX-02: 35-02 truth 4, detach-never-delete asserted for the run's own unconfirmed `RUN:{pk}` container
  2. FIX-02: 35-06 truth 8, the bare container's detach-never-delete rule
  3. FIX-02: 35-09 truth 6, "a four-element tuple" (now three)
  4. Phase 40 D-01/D-04 (WARN-05): 35-07 truth 5, throwaway copy of the developer database (now a fresh scratch database)
  5. Phase 40 D-03/D-04: 35-11 truth 4, "runs against the real developer database" (now a snapshot)
  6. Phase 40 D-03/D-04: 35-11 truth 8, the "un-routed" branch
- **Gaps:** none. No fix-now gap, so no FIX id.
- **Human item:** one, the eight judgment-tier prohibition verdicts (J1-J8). Passed by the developer on 2026-12-17; the report now marks it VERIFIED citing "Phase 42 checkpoint 2026-12-17". Nothing is left open.
- **Carried decisions, not re-asked:** the flagged prohibition (35-24 prohibition 2, `counterexample_found`) stays deferred as decided in 35-UAT test 5 (2026-09-16); `user_deferred` WR-01, WR-02 and WR-03 are carried; eight advisories are listed in the report.
- **Dispatches:** one verifier dispatch wrote the report, and one finalise dispatch applied the developer's answers (`finalise_dispatch: yes`). No retry dispatch was needed. The first `V4 35 pre` run failed on wording in superseded entry 1, and the verifier reworded the report itself before it returned. **Phase 42.1 inserted:** no. **FIX ids:** none.

## Task Commits

1. **Task 1 (tracer): the D-17 check and the Phase 35 leads, earlier decisions and pre-flight in the dispatch packet** - `5428fc9f` (docs)
2. **Task 2: dispatch, check, developer checkpoint** - no executor commit (orchestrator and developer); it produced the report, left uncommitted until Task 3
3. **Task 3: the ledger's Phase 35 section, the todo's Checked line, and the report as finalised** - `f954231f` (docs)

The measured count from the persisted base `39ec7a64` (the parent of Task 1) to the Task 3 commit is 2 commits. The disposition-key step had nothing to add (no gaps), so the report was committed exactly as the verifier left it.

## Files modified

- `.planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-35.md`: the earlier-decisions section, leads a-h with the D-17 line, and the pre-flight line (Task 1).
- `.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/35-VERIFICATION.md`: rewritten by the verifier (not by the executor); the executor made no edit.
- `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md`: the `## Phase 35` section filled, with `reply_collected:` before `developer_reply: |` and `d17_check:` after it.
- `.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md`: one `Checked:` line appended.
- Not touched: `.planning/REQUIREMENTS.md` and a Phase 42.1 directory, because no gap is fix-now.

## Deviations from Plan

None to the plan's tasks: it was executed as written, and the fix-now steps did not apply (no gap).

One thing the developer should know about, which happened during Task 2 (orchestrator side) and is not a plan deviation by the executor:

- To re-check three "docs build passes" truths, the verifier ran a Sphinx build into a scratch folder, and nbsphinx executed three notebooks that sit outside `docs/notebooks/pre_executed/`. One of them, `ESO_How_to_download_data.ipynb`, re-downloaded a public ESO file over the gitignored `docs/notebooks/data/ADP.2016-11-17T12:51:01.877.fits` (at about 2026-12-16T23:38Z). No pre-executed notebook was run and the developer database was not touched (`scout_lifecycle_exploration.ipynb` uses Django's in-memory test database). The developer raised no objection. The packets for later phases will tell the verifier to build the docs with notebook execution switched off.

## Verification

`bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 35 post V10 35 V8 V3 V5 V6` printed `OK V4 35 post`, `OK V10 35`, `OK V8`, `OK V3`, `OK V5`, `OK V6`; `roadmap validate` printed `"warnings": []`; nothing under `.planning/milestones`, `.planning/todos`, the phase directory, `.planning/REQUIREMENTS.md` or `.planning/ROADMAP.md` was left uncommitted; the branch is `issue37-telescope-runs-calendar`.

## Known Stubs

None.

## Threat Flags

None. No file outside `.planning/` was touched by the executor. The only database access was the read-only snapshot copy, which was deleted. No token, response body or exception message appears in any Phase 42 file (check V5).

## Issues for later plans

- The docs-build side effect above: later verifier packets (Phases 36, 37, 37.1) should say to build with notebook execution off.
- Eight advisories sit in the Phase 35 report for later runbook or wording edits (none is a gap), for example the "unrecorded-provenance night" staleness wording at `solsys_code/allocation_projector.py:739-750` and the loose fit of the `detach_declined` message for a declined retirement of a confirmed night.
- Phase 34's human item 1 (the live narrowing watch of record 4472599) is still open from plan 42-02; plan 42-07's final status sweep should still say so.

## Self-Check: PASSED

- FOUND: `5428fc9f` and `f954231f` are ancestors of HEAD.
- FOUND: `42-REVERIFY-LEDGER.md` has no `pending` value under `## Phase 35`; the todo's last line is the dated `Checked:` line and the file is still under `.planning/todos/pending/`.
