---
phase: 42-re-verify-the-v2-4-phases
plan: 04
subsystem: testing
tags: [reverification, phase-36, verification-report, developer-checkpoint, wr-22, hung-tick, fix-16, fix-17, phase-42-1, planning-only]

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plan 42-03's Phase 35 ledger section, the confirmed score rule, and the check script, brief and Phase 36 packet from 42-01
  - phase: 41.1-triage-fixes
    provides: FIX-08 and 41.1-VERIFICATION.md (the superseded entry), and the 41.1-01 finding of a tick that hung for four days on a portal read
provides:
  - a refreshed, non-stale Phase 36 report (gaps_found, 82/85, v3 digest, Phase 42 trigger, 1 superseded entry, the WR-22 override carried, 2 gaps both fix-now)
  - the Phase 36 section of 42-REVERIFY-LEDGER.md, filled, with the developer's reply verbatim
  - FIX-16 and FIX-17 in REQUIREMENTS.md and the finished Phase 42.1 (Re-verification Fixes) entry in ROADMAP.md
affects: [42-05, 42-06, 42-07, 42.1]

actuals:
  tokens: 37900   # chars/4 over `git diff 68d63a65 HEAD` (151,507 chars); most of it is the verifier's rewrite of the report, not executor text
  tasks: 3
  commits: 2
plan_head_before: 68d63a650ed90950195288771182d838306ca05a
plan_head_after: 5776b31905692cc1482afb2fe563f940e211e197

tech-stack:
  added: []
  patterns:
    - "Executor completes the packet and its leads, stops at a blocking-human checkpoint, the orchestrating session dispatches the verifier (and one finalise dispatch) and the developer decides, a continuation records it and finishes the inserted 42.1 phase by hand"

key-files:
  created:
    - .planning/phases/42.1-re-verification-fixes/.gitkeep
  modified:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-36.md
    - .planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
    - .planning/REQUIREMENTS.md
    - .planning/ROADMAP.md
    - .planning/STATE.md
    - .planning/state.json

key-decisions:
  - "Superseded entry 1 (FIX-08, the clause 'fails only when at least one row failed' of 36-03 truth 6) agreed"
  - "The WR-22 override agreed and kept as it is, with its premise re-cited at HEAD"
  - "Gap G1 (no timeout on portal requests, so a stalled read holds the cron lock) is fix-now as FIX-16: '3 failures is at least 1 too many'"
  - "Gap G2 (fresh-host step 1 is 94 lines, too long to follow), created from failed human item 2, is fix-now as FIX-17: '42.1 is editing the runbook anyway'"
  - "Human items 1 (the heartbeat alerted in all three stalls) and 3 (J1-J6 prohibitions) passed"
  - "Phase 42.1 inserted after Phase 42; plan 42-07 waits for it"

requirements-completed: []  # REVERIFY-01 and REVERIFY-02 span all five phases; plan 42-07 ticks them (check V11), so none is ticked here

coverage:
  - id: D1
    description: "Phase 36 report re-run against v2.5 HEAD: non-stale, v3 digest, Phase 42 trigger, 1 superseded entry with citations, the WR-22 override carried with its lines re-cited, two gaps"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 36 post V3 V5 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "The developer's decision on the superseded entry, the override, each gap and each human item recorded in the report and the ledger"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V10 36"
        status: pass
    human_judgment: false
  - id: D3
    description: "Both fix-now gaps have a FIX id, a REQUIREMENTS.md line and traceability row, and a finished Phase 42.1 roadmap entry; roadmap validate prints no warning"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "gsd-tools roadmap validate"
        status: pass
    human_judgment: false

duration: about 20 min of executor time (Task 1 and Task 3 on 2026-12-17); the plan paused at the checkpoint for the verifier dispatch and the developer's answers
completed: 2026-12-17
status: complete
---

# Phase 42 Plan 04: Phase 36 re-verification Summary

**Archived Phase 36 now has a non-stale report against v2.5 HEAD (gaps_found, 82/85 must-haves, WR-22 override carried, 1 superseded entry, 2 gaps). Both gaps are fix-now: portal requests with no timeout let one stalled read stop the whole schedule (seen three times in live use), and step 1 of the fresh-host runbook section is too long to follow. Phase 42.1 was inserted for them as FIX-16 and FIX-17.**

## Performance

- **Duration:** about 20 min of executor time; the plan paused at the checkpoint for the verifier dispatch and the developer's answers
- **Started:** 2026-12-17 (Task 1)
- **Completed:** 2026-12-17 (Task 3)
- **Tasks:** 3 (Task 1 tracer, Task 2 orchestrator and developer, Task 3 continuation)
- **Files modified:** 8, all under `.planning/`

## Outcome of the re-verification

- **Status and score:** `gaps_found`, 82/85 must-haves verified. Verified `2026-12-17T21:47:36Z` (the finalise run; the findings come from the 2026-12-17T14:02Z run). Trigger: Phase 42 re-verification against v2.5 HEAD `1003b8d3` (BASE `1003b8d301535f510f8095277fd9b395cc493486`; run at HEAD `c587b050`, whose code equals BASE because every later commit touches only `.planning/`). Previous report: passed 88/88 on 2026-09-18. The digest is `v3:sha256:699561e1...`.
- **Score rule as confirmed at the Phase 34 checkpoint:** superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator. Here the one superseded entry is a split part of a truth whose remaining part is counted, and 3 whole truths replaced within v2.4 are named in the report body and left out of the count. The 3 failures are SC 1 (G1) and SC 5 with 36-05 truth 1 (G2).
- **WR-22 override, as re-cited:** kept with `accepted_by` "tlister (UAT round 2, Test 2)" and `accepted_at` 2026-09-18T09:04:00Z unchanged, `overrides_applied: 1`. The two `logger.debug()` sites that interpolate an exception are now `solsys_code/unattended.py:211` (the bare `except` around `reconcile_run()`) and `solsys_code/management/commands/backfill_lco_observations.py:383` (the observed-block lookup); the root logger entry of `LOGGING` is `src/fomo/settings.py:176` at INFO, so neither line is emitted under the shipped configuration. The override covers exactly those two sites and only while the root logger stays at INFO. The developer agreed (`wr22: agree`).
- **Superseded entry (1, agreed):** FIX-08, the clause "fails only when at least one row failed" of 36-03 truth 6 (the discovery step also fails when a link write failed); the rest of the truth is counted. Proof cited: 41.1-VERIFICATION.md truth 8 and named tests.
- **The hung tick and its disposition:** TOM's `make_request` passes no default timeout, and FOMO calls it without one at `backfill_lco_observations.py:101` and `observation_blocks.py:268` and `:275`. One stalled HTTPS read keeps a tick alive, it holds the cron lock, and every later tick only logs "lock held". The overlap half of SC 1 holds; the schedule half fails. Evidence from live use: the 2026-12-16T12:15Z tick wrote no END line and 17 skips followed (it ended when the developer rebooted the host for a kernel update), plus the earlier stalls of 2026-10-10 to 2026-10-14 (the one 41.1-01 recorded, unnoticed for four days) and 2026-10-16 to 2026-11-02. This is gap G1, `fix-now` as FIX-16 ("3 failures is at least 1 too many"). SC 3 holds: the heartbeat alerted in all three stalls (human item 1).
- **Gaps (2, both fix-now):**
  1. **G1** (SC 1): portal requests on the unattended path have no timeout; fix-now, FIX-16.
  2. **G2** (SC 5 and 36-05 truth 1, created by the finalise dispatch from failed human item 2): step 1 of "Setting it up on a fresh host" (`docs/runbooks/telescope_runs_calendar.rst` lines 2253-2346, 94 lines) is too long to follow; the developer wants about 10 lines. Fix-now, FIX-17 ("42.1 is editing the runbook anyway"). Steps 2-9 are unaffected and step 8 passed.
- **Human items (3):** item 1 (did the external heartbeat alert during the stalls) passed: the orchestrating session read the Healthchecks.io emails and found a DOWN email 20 minutes after each stalled tick's start ping (2026-10-10T07:35:08Z, 2026-10-16T06:35:09Z, 2026-12-16T12:35:06Z) and the matching UP emails; item 3 (the six judgment-tier prohibition verdicts J1-J6) passed; item 2 (the fresh-host steps) failed on step 1 and became G2. Nothing is left open.
- **Advisories:** six, none a gap. They include the live crontab line differing from the committed template (a lock-held skip exits 99 on this host) and two ticks that wrote a START line and no END.
- **Dispatches:** one verifier dispatch wrote the report, and one finalise dispatch applied the developer's answers (`finalise_dispatch: yes`). No retry dispatch was needed.
- **Phase 42.1 inserted:** yes, `.planning/phases/42.1-re-verification-fixes`. **FIX ids:** FIX-16, FIX-17.

## Task Commits

1. **Task 1 (tracer): the Phase 36 leads, the WR-22 lines at HEAD and the hung-tick evidence in the dispatch packet** - `c587b050` (docs)
2. **Task 2: dispatch, check, developer checkpoint** - no executor commit (orchestrator and developer); it produced the report, left uncommitted until Task 3
3. **Task 3: dispositions, the ledger's Phase 36 section, FIX-16 and FIX-17, the Phase 42.1 entry** - `5776b319` (docs)

The measured count from the persisted base `68d63a65` (the parent of Task 1) to the Task 3 commit is 2 commits.

## Files modified

- `.planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-36.md`: the earlier-decisions section, leads a-h and the pre-flight line (Task 1).
- `.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md`: rewritten and finalised by the verifier; the executor's only edit was the four disposition keys on each of the two gaps (`disposition`, `disposition_reason`, `decided_at`, `fix_id`).
- `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md`: the `## Phase 36` section filled, with `reply_collected:` before `developer_reply: |`.
- `.planning/REQUIREMENTS.md`: a new section "Re-verification fixes (FIX) — Phase 42.1" with FIX-16 and FIX-17, two `Pending` traceability rows, Coverage 44 total with Phase 42.1: 2, and the footer.
- `.planning/ROADMAP.md`: the placeholder the insert had left under Backlog replaced by a finished Phase 42.1 entry after Phase 42's section (Goal, Depends on, Requirements, Source, Scope note, Success Criteria), plus the checklist bullet, the Progress row, the Execution Order, a bullet in Phase 42's scope note that 42.1 follows it and 42-07 waits, and the Current Milestone sentence.
- `.planning/STATE.md` and `.planning/state.json`: the Roadmap Evolution line and counters the insert wrote, committed as they were.
- `.planning/phases/42.1-re-verification-fixes/.gitkeep`: the new phase directory.

## Deviations from Plan

None to the plan's tasks: Task 3 was executed as written, including its fix-now step.

- The insert left its placeholder 42.1 entry under the `## Backlog` heading at the end of ROADMAP.md. It was removed from there and the finished entry placed after Phase 42's section, where the Phase 41.1 entry sits.
- Commit trailer: the orchestrator's note named a model line other than the one the harness's attribution reminder gives for this agent. The Task 3 commit carries the harness's line (`Claude Sonnet 5.5`) with the same session URL, because the other line would misstate which model made the commit.

## Verification

`bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 36 post V10 36 V3 V5 V6` printed `OK V4 36 post`, `OK V10 36`, `OK V3`, `OK V5`, `OK V6`; the report still carries the WR-22 override with `accepted_at` 2026-09-18T09:04:00Z; `roadmap validate` printed `"warnings": []`; nothing under `.planning/milestones`, the phase directory, `.planning/REQUIREMENTS.md` or `.planning/ROADMAP.md` was left uncommitted; the branch is `issue37-telescope-runs-calendar`. The task's verify block printed `OK: Phase 36 outcome recorded`.

## Known Stubs

None.

## Threat Flags

None. No file outside `.planning/` was touched by the executor, and no command beyond read-only checks ran. No token, response body, email body or exception message appears in any Phase 42 file (check V5). The live crontab was only read by the verifier, the heartbeat endpoint and MPC were never called, and `### Commands run` in the report shows no `run_unattended` or `check_unattended`.

## Issues for later plans

- Phase 42.1 is not planned yet; run `/gsd-plan-phase 42.1`. FIX-16 and FIX-17 both edit `docs/runbooks/telescope_runs_calendar.rst`, so its plans run one after the other.
- After the fixes, re-run every report whose covered files they touch: Phase 36 (both gaps), Phase 34 (it covers `backfill_lco_observations.py`, `observation_blocks.py`, `unattended.py` and the runbook), Phase 35 (the runbook), and Phases 37 and 37.1 if their `covered_files` name any of those files once they are re-run (plans 42-05 and 42-06). Plan 42-07 waits for 42.1.
- Phase 34's human item 1 (the live narrowing watch of record 4472599) is still open from plan 42-02; plan 42-07's final status sweep should still say so.
- STATE.md's Progress line read `70/74 plans ([█████████░] 95%)` after the insert's counter update (a doubled bar); the closing commit corrects it.

## Self-Check: PASSED

- FOUND: `c587b050` and `5776b319` are ancestors of HEAD.
- FOUND: `42-REVERIFY-LEDGER.md` has no `pending` value under `## Phase 36`; both gaps in the report carry `disposition: fix-now`, a reason, `decided_at` and a `fix_id` that is a `**FIX-NN**` line in REQUIREMENTS.md.
