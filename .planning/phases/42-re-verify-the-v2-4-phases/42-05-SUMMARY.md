---
phase: 42-re-verify-the-v2-4-phases
plan: 05
subsystem: testing
tags: [reverification, phase-37, verification-report, developer-checkpoint, gapb-01, fix-18, fix-19, phase-42-1, planning-only]

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plan 42-04's Phase 36 ledger section and the existing Phase 42.1 entry, plus the check script, brief and Phase 37 packet from 42-01
  - phase: 41.1-triage-fixes
    provides: FIX-10, FIX-15 and the two GAPB-01 notes (41.1-10 Open Question 3, 41.1-17 accepted add-alongside debt) handed to this re-run
provides:
  - a refreshed, non-stale Phase 37 report (gaps_found, 92/95, v3 digest, Phase 42 trigger, 6 superseded split parts, 3 gaps)
  - the Phase 37 section of 42-REVERIFY-LEDGER.md, filled, with the developer's reply verbatim
  - FIX-18 and FIX-19 in REQUIREMENTS.md and the Phase 42.1 entry in ROADMAP.md extended to four fixes
affects: [42-06, 42-07, 42.1]

actuals:
  tokens: 39300   # chars/4 over `git diff 206e5425 HEAD` (157,050 chars); most of it is the verifier's rewrite of the report, not executor text
  tasks: 3
  commits: 2
plan_head_before: 206e5425c7d1fb654b8ab2cf01e5c480ecc19fad
plan_head_after: 1503aaa9e9206dbd44eca8aa2196f1ad2cb4e4fa

tech-stack:
  added: []
  patterns:
    - "Executor completes the packet and its leads, stops at a blocking-human checkpoint, the orchestrating session dispatches the verifier (and one finalise dispatch) and the developer decides, a continuation records it and extends the already inserted 42.1 phase by hand"

key-files:
  created: []
  modified:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.md
    - .planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
    - .planning/REQUIREMENTS.md
    - .planning/ROADMAP.md
    - .planning/STATE.md

key-decisions:
  - "Superseded entries 1-6 (FIX-15 x2, FIX-14 x1, FIX-10 x3, all split parts of truths whose remaining part is counted) agreed"
  - "Gap G1 (the gap analysis resolves LCO sites through the one-entry table {'coj': 'E10'}) is fix-now as FIX-18: '1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong.'"
  - "Gap G2 (a part-observed [o] night claims no night in the gap analysis) is recorded, not fixed: FOMO and the calendar cannot know whether the partial data met the observation's science goals, so such a night does not count as covered (Phase 37 D-16 kept)"
  - "Gap G3 (no dashed border that can be made out on a filled unused bar, and no legend entry for the status ring), created from failed human item 1, is fix-now as FIX-19"
  - "The classification of two truth clauses as replaced within v2.4 (advisory 2) agreed; Phase 42.1 already existed, so FIX-18 and FIX-19 were added to it"

requirements-completed: []  # REVERIFY-01 and REVERIFY-02 span all five phases; plan 42-07 ticks them (check V11), so none is ticked here

coverage:
  - id: D1
    description: "Phase 37 report re-run against v2.5 HEAD: non-stale, v3 digest, Phase 42 trigger, 6 superseded split parts with citations, three gaps"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 37 post V3 V5 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "The developer's decision on each superseded entry, gap and human item, including the two GAPB-01 questions, recorded in the report and the ledger"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V10 37"
        status: pass
    human_judgment: false
  - id: D3
    description: "Both fix-now gaps have a FIX id, a REQUIREMENTS.md line and traceability row, and are part of the Phase 42.1 roadmap entry; roadmap validate prints no warning"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "gsd-tools roadmap validate"
        status: pass
    human_judgment: false

duration: about 25 min of executor time (Tasks 1 and 3 on 2026-12-17); the plan paused at the checkpoint for the verifier dispatch and the developer's answers
completed: 2026-12-17
status: complete
---

# Phase 42 Plan 05: Phase 37 re-verification Summary

**Archived Phase 37 now has a non-stale report against v2.5 HEAD (gaps_found, 92/95 must-haves, 6 superseded split parts, 3 gaps). Two gaps are fix-now: the coverage-gap analysis counts a COJ 1-metre or 0.4-metre observation at E10 (the 2-metre) and leaves a class-wide 1-metre observation unplaced (FIX-18), and an unused night drawn as a filled bar shows no dashed border that can be made out while the status ring has no legend entry (FIX-19). The third, part-observed nights claiming no night, is recorded. FIX-18 and FIX-19 were added to the Phase 42.1 that plan 42-04 inserted.**

## Performance

- **Duration:** about 25 min of executor time; the plan paused at the checkpoint for the verifier dispatch and the developer's answers
- **Started:** 2026-12-17 (Task 1)
- **Completed:** 2026-12-17 (Task 3)
- **Tasks:** 3 (Task 1 tracer, Task 2 orchestrator and developer, Task 3 continuation)
- **Files modified:** 7, all under `.planning/`

## Outcome of the re-verification

- **Status and score:** `gaps_found`, 92/95 must-haves verified. Verified `2026-12-17T22:54:23Z` (the finalise run; the findings come from the 2026-12-17T22:14:00Z run). Trigger: Phase 42 re-verification against v2.5 HEAD `1003b8d3` (BASE `1003b8d301535f510f8095277fd9b395cc493486`; run at HEAD `1e37d5b5`, whose code equals BASE because every later commit touches only `.planning/`). Previous report: passed 5/5 on 2026-09-21. Fresh mode: the must-haves are the ten plans' 95 truths plus the five success criteria, not the old five-truth list.
- **Score rule as confirmed at the Phase 34 checkpoint:** superseded truths, and truths replaced within v2.4 by a later plan, count in neither the numerator nor the denominator. The six superseded entries are split parts of truths whose remaining part is counted; 1 whole truth and 3 split parts replaced within v2.4 are named in the report body and left out of the count. The 3 failures are SC 5 (G1 and G2), 37-03 truth 1 (G1) and SC 4 (G3).
- **Superseded entries (6, all agreed):** FIX-15 for 37-01 truth 3 (the legend order has ten entries, `[o]` after `[X]`); FIX-14 for 37-01 truth 4 (a CANCELED request that never held a block has no event); FIX-15 for 37-07 truth 1 (the runbook's marker table has ten markers); FIX-10 for 37-05 truth 1 (a run whose proposal has a line above the table drops its `[U]` segment), 37-10 truth 1 (the row no longer reads `[U] not yet known`) and 37-10 truth 4 (`render_progress()` drops the `[U]` segment for such a run). Proof cited: `41.1-VERIFICATION.md` truths 10, 14 and 15 and named tests.
- **The two GAPB-01 questions 41.1 handed to this re-run:**
  1. **Part-observed nights against SC 5** (`41.1-10-SUMMARY.md`, Open Question 3). `campaign_gap._CLAIMING_DISPLAY_STATES` is still `{OBSERVED, SCHEDULED}`, so a `[o] Part observed` night is analysed as a gap. Live data from a snapshot at 2026-12-17T22:03:21Z: records 48, 51 and 54 (WINDOW_EXPIRED, `took_data` true, `[o] LCO-2m0 Didymos COJ 2026 Field #14`, `#11` and `#06`) show their nights (2026-07-20, 2026-07-17, 2026-07-12) in `gap_dates` at E10 with nothing claimed. This is gap G2; the verifier proposed fix-now, and the developer decided **record**: a part-observed night does not count as covered, because FOMO and the calendar cannot know whether the partial data met the science goals. Phase 37 D-16 stays. The developer's later-upgrade idea is under "Issues for later" below.
  2. **The LCO site-code table** (`41.1-17-SUMMARY.md`, accepted add-alongside debt). `LCO_SITE_CODE_TO_OBSCODE = {'coj': 'E10'}` is read by rung 1 of `observation_site_obscode()` (`campaign_gap.py:183-190`), so a COJ 1-metre observation claims E10's night (the Faulkes Telescope South 2-metre) while the night stays a gap at Q63 and Q64, and a 1-metre observation of a class-wide run at LSC, CPT, ELP or TFN is counted as claimed-but-site-unknown and closes no gap at the site that took it. A COJ 0.4-metre observation reaches E10 the same way. On live data (snapshot 2026-12-17T22:03:52Z) KEY2026B-004's 10P has 34 COJ 1-metre nights at E10 and the same 34 as gaps at Q63 and Q64; across the database 116 records at `(coj, 1m0a)` resolve to E10 and 333 at `lsc|cpt|elp|tfn` `1m0a` resolve to no site. The "accepted debt" notes are not a supersession (no v2.5 decision or approval records them). This is gap G1, **fix-now** as FIX-18.
- **Gaps (3):**
  1. **G1** (SC 5 and 37-03 truth 1): LCO site resolution in the gap analysis; fix-now, FIX-18.
  2. **G2** (SC 5): part-observed nights claim no night; recorded, no FIX id.
  3. **G3** (SC 4 and 37-06 truth 2, created by the finalise dispatch from failed human item 1): no dashed border that can be made out on a filled all-day bar, and no legend entry for the status ring; fix-now, FIX-19.
- **Human item (1):** the unused night against an observed one. The developer opened the July 2026 calendar on this branch and sent a screenshot of the 13 July cell. The unused night can be told apart from the observed one of 8 July, its tooltip shows, and the `[U] Unused awarded night` legend entry toggles unused nights on and off correctly. It failed on two points: `[U] NTT EFOSC2`, a filled bar, shows no dashed border that can be made out (`[U] FTS MuSCAT4`, a timed chip on white, clearly does), and nothing in the legend explains the ring drawn round some chips. It became G3. Nothing is left open.
- **Advisories (4):** the `MAX_TABLE_PER_PAGE=100` query-cost note carried because it is still true at HEAD; two classifications that go beyond the brief's "replaced within v2.4" (the OCSState clause of 37-01 truth 6, and the "never the UTC date" clause of 37-04 truth 2), which the developer agreed (`classification: agree`); prose that still names retired spellings (`load_telescope_runs.py:19`, `campaign_views.py:1073`); the pop-up tally line not being pluralised.
- **Dispatches:** one verifier dispatch wrote the report, and one finalise dispatch applied the developer's answers (`finalise_dispatch: yes`). No retry dispatch was needed. The verifier built no docs and ran no notebook.
- **Phase 42.1:** already existed (inserted during plan 42-04), so nothing was inserted; FIX-18 and FIX-19 were added to it (`inserted_42_1: already`). **FIX ids:** FIX-18, FIX-19.

## Task Commits

1. **Task 1 (tracer): the Phase 37 leads, the two GAPB-01 questions and the earlier decisions in the dispatch packet** - `1e37d5b5` (docs)
2. **Task 2: dispatch, check, developer checkpoint** - no executor commit (orchestrator and developer); it produced the report, left uncommitted until Task 3
3. **Task 3: dispositions, the ledger's Phase 37 section, FIX-18 and FIX-19, the Phase 42.1 entry extended** - `1503aaa9` (docs)

The measured count from the persisted base `206e5425` (the parent of Task 1) to the Task 3 commit is 2 commits.

## Files modified

- `.planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.md`: the earlier-decisions section, leads a-h and the pre-flight line (Task 1).
- `.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md`: rewritten and finalised by the verifier; the executor's only edit was the disposition keys on each of the three gaps (`disposition`, `disposition_reason`, `decided_at`, and `fix_id` on the two fix-now gaps).
- `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md`: the `## Phase 37` section filled, with `reply_collected:` before `developer_reply: |`.
- `.planning/REQUIREMENTS.md`: FIX-18 and FIX-19 added under the existing "Re-verification fixes" heading, two `Pending` traceability rows, Coverage 46 total with Phase 42.1: 4, the explanatory sentence and the footer.
- `.planning/ROADMAP.md`: the Phase 42.1 entry extended (checklist bullet, Requirements line, Source, two Scope-note bullets, the "reports re-run" bullet naming the Phase 37 report and the Phase 34 files it shares, two new Success Criteria), the bullet in Phase 42's scope note, and the Current Milestone coverage sentence.
- `.planning/STATE.md`: the position and a Roadmap Evolution line, in the closing commit.

## Deviations from Plan

None to the plan's tasks: Task 3 was executed as written, including its fix-now step in the `inserted_42_1: already` form.

- Commit trailer: the orchestrator's note asked for a Co-Authored-By line naming the model I am; the commits carry the harness's line (`Claude Sonnet 5.5`) with the session URL.
- The paired-docs rule (CLAUDE.md) is written into the FIX lines, not done here, because the executor writes requirement lines and roadmap text only: FIX-18 names the runbook's gap section and its E10 troubleshooting entry, and `campaign_lifecycle_demo.ipynb` if the change reaches `campaign_attribution.py` behaviour; FIX-19 names the runbook's marker table and legend description.

## Verification

`bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 37 post V10 37 V3 V5 V6` printed `OK V4 37 post`, `OK V10 37`, `OK V3`, `OK V5`, `OK V6`; `roadmap validate` printed `"warnings": []`; nothing under `.planning/milestones`, the phase directory, `.planning/REQUIREMENTS.md` or `.planning/ROADMAP.md` was left uncommitted; the branch is `issue37-telescope-runs-calendar`. The task's verify block printed `OK: Phase 37 outcome recorded`.

## Known Stubs

None.

## Threat Flags

None. No file outside `.planning/` was touched by the executor, and no command beyond read-only checks ran. The verifier's live-data reads (gap counts, records 48, 51 and 54) came from read-only snapshots with their times stamped, never the live database. No token, response body or exception message appears in any Phase 42 file (check V5).

## Issues for later plans

- **An idea not yet filed as a todo (the developer's, from gap G2):** count a part-observed night as "partially covered", pending further data-quality checks, with a way for the user to say later whether the data was good enough, so the night then counts as covered or not. The report's G2 entry records it; it is not a FIX line and not a todo yet.
- The report also records wording for the runbook's gap section: "What does NOT claim a night" (about line 3255) could name an `[o] Part observed` record explicitly. FIX-18 rewrites that section anyway, so Phase 42.1's planning may fold it in; it is not a requirement.
- Phase 42.1 is not planned yet; run `/gsd-plan-phase 42.1`. FIX-16, FIX-17, FIX-18 and FIX-19 all edit `docs/runbooks/telescope_runs_calendar.rst`, so its plans run one after the other. FIX-18's 0.4-metre case needs a decision on which obscodes a 0.4-metre observation resolves to (`LCO_SITE_CLASS_OBSCODES` has no pair for it).
- After the fixes, re-run every report whose covered files they touch: Phase 36 (both gaps), Phase 37 (G1 and G3), Phase 34 (it covers `backfill_lco_observations.py`, `observation_blocks.py`, `unattended.py`, `campaign_attribution.py`, `calendar.html`, `status_vocabulary.py`, `calendar_display_extras.py` and the runbook), Phase 35 (the runbook). Phase 37.1 lists none of them (to be checked again when 42.1 is planned). Plan 42-07 waits for 42.1.
- Phase 34's human item 1 (the live narrowing watch of record 4472599) is still open from plan 42-02; plan 42-07's final status sweep should still say so.
- Plan 42-06 (Phase 37.1) is next.

## Self-Check: PASSED

- FOUND: `1e37d5b5` and `1503aaa9` are ancestors of HEAD.
- FOUND: `42-REVERIFY-LEDGER.md` has no `pending` value under `## Phase 37`; the three gaps in the report carry `disposition`, a reason and `decided_at`, and the two fix-now gaps carry a `fix_id` that is a `**FIX-NN**` line in REQUIREMENTS.md.
