---
status: complete
phase: 41-todo-triage-seed-notes
source: [41-VERIFICATION.md]
reverified: 2026-10-13T18:05:21Z
started: 2026-10-13T04:41:34Z
updated: 2026-10-13T20:20:05.349Z
---

## Current Test

[testing complete]

## Tests

### 1. SEED-261007-5pe wording matches the TOM Toolkit Slack thread
expected: The two new bullets say no more than the thread did (no release date, no upstream driver, no proposed model or API); "no proposal model, API or issue was proposed" reads as intended beside the Outcome line about Carrie's possible Gemini/tom_lt user-profile issues, or is reworded.
result: pass

### 2. A home for the review findings routed "to Phase 41 triage"
expected: Either accept that the findings TRIAGE-v2.5.md lists under "Not covered by this note" (Phase 39 ledger WR-02, WR-03, IN-01..IN-08; 39.1-REVIEW.md IN-01..IN-06; STATE.md Decisions 39-05, 40-11, 40-14; 40-REVIEW-DISPOSITION.md IN-07 r1, IN-03 r2, IN-01 r5, IN-01/IN-02 r6) stay open in their ledgers with no owning phase, or give them a home (later triage, Phase 41.1, Phase 42 or backlog); STATE.md lines 139, 232, 233 updated so they no longer point at Phase 41.
result: issue
reported: "I want all of these items to go into Phase 41.1"
severity: major

### 3. No evidence-file content in the debug note or the D-07 todo
expected: .planning/debug/cancelled-cadence-and-expired-record-events.md and the D-07 todo carry counts, ids, request/block states, times, sites, group names and took-data yes/no only — no request bodies, configuration details, observation notes, submitter names or raw portal responses.
result: pass

### 4. Wording of the Phase 41.1 review-findings scope list and the triage note's "Not covered" body
expected: Each of the 23 bullets in the ROADMAP Phase 41.1 **Review findings** block, and the `.planning/v2.5-TRIAGE.md` "Not covered by this note" body, reads the way its ledger and review state it; round-1 WR-03, round-1 IN-04 and round-2 IN-03 are present; no finding has a REQ-ID. (Re-verification after 41-06; deferred human-check from 41-06 Task 2. Verifier's non-authoritative read: every bullet matches its review heading.)
result: pass

### 5. Do the Phase 40 accessibility items join Phase 41.1?
expected: Decide whether 40-UI-SPEC.md F6 ("Candidates for Phase 41 triage": colour-only band cue, unlabelled checkbox, band select that submits on change, small buttons) and 40-UI-REVIEW.md's btn-sm note ("noted for Phase 41") are added to the 41.1 scope list -- or accept them as they are, in which case the 41.1 bullet, the inserted-phase note and the triage note body should say the list covers code-review findings only (so "every review finding Phases 39, 39.1 and 40 sent to Phase 41's triage" is not an overstatement). Still present at HEAD: `src/templates/campaigns/attribution_queue.html:10` `onchange="this.form.submit()"`, no `aria-label`.
result: issue
reported: "Include those 2 UI things from Phase 40 in 41.1\'s scope"
severity: major

### 6. 41-06 commits were plain `SKIP=django-test git commit`, not `gsd_run query commit`
expected: Yes -- 493cd55, 24db0b7 and c39cecc carry exactly the plan's `-m` messages; the executor reported plain `SKIP=django-test git commit` with named paths for every commit, and was instructed never to use the commit helper. No check enforces this prohibition, so it needs your confirmation.
result: pass

## Summary

total: 6
passed: 4
issues: 2
pending: 0
skipped: 0
blocked: 0

## Gaps

- gap_id: G-41-2
  truth: "Every review finding TRIAGE-v2.5.md lists under 'Not covered by this note' (Phase 39 ledger WR-02, WR-03, IN-01..IN-08; 39.1-REVIEW.md IN-01..IN-06; STATE.md Decisions 39-05, 40-11, 40-14; 40-REVIEW-DISPOSITION.md IN-07 r1, IN-03 r2, IN-01 r5, IN-01/IN-02 r6) has an owning phase, and STATE.md lines 139, 232, 233 no longer point at Phase 41"
  status: resolved
  resolved_by: 41-06-PLAN.md
  resolved_at: 2026-10-13
  reason: "User reported: I want all of these items to go into Phase 41.1"
  severity: major
  test: 2
  root_cause: "Phase 41's intake was todo files only (TRIAGE-01 REQUIREMENTS.md:53, ROADMAP.md:395, 41-CONTEXT.md:11), while Phases 39, 39.1 and 40 routed these review findings 'to Phase 41 triage' only in prose (STATE.md lines 112, 139, 142, 232, 233; ledger Source cells; 40-07/09/11/14/16 summaries) and never as todo files; 41-04-PLAN.md:38 then forbade the triage note from deciding them, so TRIAGE-v2.5.md:114-124 lists them with no owner. The list is also incomplete (3 Phase 40 items routed only in summaries are missing) and 4 of its pointers are obsolete at HEAD after quick task 261012-g4y."
  artifacts:
    - path: ".planning/ROADMAP.md"
      issue: "Phase 41.1 bullet (151), note (154), section (423-444) and coverage line (527) name FIX-01..FIX-15 only"
    - path: ".planning/TRIAGE-v2.5.md"
      issue: "'Not covered by this note' (114-124) says the findings stay open in their ledgers; keep the heading (41-check V11) and the 22 disposition rows (V1)"
    - path: ".planning/STATE.md"
      issue: "Operator Next Steps 232-233 and Decisions 112, 139, 142 point at Phase 41 triage"
    - path: ".planning/REQUIREMENTS.md"
      issue: "Only if REQ-IDs are added: FIX section, traceability, coverage totals"
    - path: ".planning/phases/41-todo-triage-seed-notes/41-check.sh"
      issue: "V1 hard-codes 22 rows, V4 literal totals, V10 16 pending todos, V11 heading; any new REQ-ID, row or todo file breaks 'all' unless the script changes too"
    - path: "39-REVIEW-DISPOSITION.md, 39.1-REVIEW-DISPOSITION.md, 40-REVIEW-DISPOSITION.md"
      issue: "Source cells say 'Phase 41 triage'; repoint to 41.1"
  debug_session: .planning/debug/phase41-triage-findings-unowned.md
  missing:
    - "Developer decision (2026-10-13): route every live finding to Phase 41.1 - Phase 39 ledger WR-02, WR-03, IN-01..IN-08; 39.1 IN-01..IN-06; decision 39-05; 40 ledger IN-07 r1, IN-03 (round-1 finding, row 98), the IN-01 r6 README remnant; PLUS the three Phase 40 items the list missed: round-1 WR-03 (test_bootstrap5_rendering.py:545,564), round-1 IN-04 (campaign_views.py:1193 Undo drops per_page), round-2-review IN-03 (fomo_nb_utils.py:197-198,275 untested fail-closed branches)"
    - "Developer decision (2026-10-13): track them as a scope list in the ROADMAP Phase 41.1 section plus one success criterion (each listed finding fixed, or closed in its ledger with a reason) - NO new REQ-IDs; REQUIREMENTS.md and 41-check.sh logic unchanged (41-check.sh changes only for the rename path); keep the TRIAGE heading '## Not covered by this note' and the 22 disposition rows"
    - "Developer decision (2026-10-13): the gap plan closes the obsolete entries itself - 40-11 = 40-14 = 40 ledger IN-01 r5 (one finding) and 40 ledger IN-02 r6 - in their ledgers and STATE.md, citing quick task 261012-g4y (cc3a60e, ef0c58a)"
    - "Repoint STATE.md lines 112, 139, 142 (decisions, annotate or add a new Phase 41 decision), 232, 233 (Operator Next Steps) and the ledger Source cells in 39-, 39.1- and 40-REVIEW-DISPOSITION.md from 'Phase 41 triage' to Phase 41.1"
    - "Developer request (2026-10-13): rename .planning/TRIAGE-v2.5.md to .planning/v2.5-TRIAGE.md (git mv) to match the version-first convention (v2.4-INTENT-REVIEW.md, milestones/vX.Y-*.md); update live references in ROADMAP.md, REQUIREMENTS.md, STATE.md and 41-check.sh; leave frozen Phase 41 records (CONTEXT, RESEARCH, DISCUSSION-LOG, PATTERNS, PLAN/SUMMARY, VERIFICATION, VALIDATION, SECURITY, UAT) unchanged"

- gap_id: G-41-5
  truth: "The Phase 40 accessibility items routed to Phase 41 -- 40-UI-SPEC.md F6 ('Candidates for Phase 41 triage': colour-only band cue, unlabelled checkbox, band select that submits on change, small buttons) and 40-UI-REVIEW.md's btn-sm note ('noted for Phase 41') -- are in the Phase 41.1 scope list, so 'every review finding Phases 39, 39.1 and 40 sent to Phase 41's triage' is accurate"
  status: failed
  reason: "User reported: Include those 2 UI things from Phase 40 in 41.1's scope"
  severity: major
  test: 5
  artifacts: []
  missing: []
