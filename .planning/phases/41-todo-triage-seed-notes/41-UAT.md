---
status: testing
phase: 41-todo-triage-seed-notes
source: [41-VERIFICATION.md]
reverified: 2026-10-13T18:05:21Z
started: 2026-10-13T04:41:34Z
updated: 2026-10-13T22:35:03Z
---

## Current Test

number: 7
name: Re-test of test 5: the four Phase 40 UI items are in the Phase 41.1 scope list
expected: |
  The ROADMAP Phase 41.1 **Review findings** block ends with a "Phase 40 UI design contract and UI review" group of exactly four bullets -- (a) colour-only band cue, (b) unlabelled checkbox, (c) band select submits on change, (d) small `btn-sm` buttons on the attribution page, closable with a reason -- citing 40-UI-SPEC.md F6 and 40-UI-REVIEW.md; success criterion 5 says a UI item is fixed or closed with a reason in the 40-UI-SPEC.md F6 row; the 41.1 bullet, inserted-phase note, coverage line ("23 review findings and 4 Phase 40 UI items"), the triage note's "Not covered" body and STATE.md Roadmap Evolution name the UI items; the 40-UI-SPEC.md F6 row and the 40-UI-REVIEW.md btn-sm note point at Phase 41.1 (gap G-41-5, plan 41-07). The 23 review findings are unchanged; no REQ-ID was added. (The wording of (a)-(d) and the F6 row was already approved at the 41-07 Task 1 checkpoint.)
awaiting: user response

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

### 7. Re-test of test 5: the four Phase 40 UI items are in the Phase 41.1 scope list
expected: The ROADMAP Phase 41.1 **Review findings** block ends with a "Phase 40 UI design contract and UI review" group of exactly four bullets -- (a) colour-only band cue, (b) unlabelled checkbox, (c) band select submits on change, (d) small `btn-sm` buttons on the attribution page, closable with a reason -- citing 40-UI-SPEC.md F6 and 40-UI-REVIEW.md; success criterion 5 says a UI item is fixed or closed with a reason in the 40-UI-SPEC.md F6 row; the 41.1 bullet, inserted-phase note, coverage line ("23 review findings and 4 Phase 40 UI items"), the triage note's "Not covered" body and STATE.md Roadmap Evolution name the UI items; the 40-UI-SPEC.md F6 row and the 40-UI-REVIEW.md btn-sm note point at Phase 41.1 (gap G-41-5, plan 41-07). The 23 review findings are unchanged; no REQ-ID was added. (The wording of (a)-(d) and the F6 row was already approved at the 41-07 Task 1 checkpoint.)
result: [pending]

### 8. 41-07 commits were plain `SKIP=django-test git commit`, not `gsd_run query commit`
expected: Yes -- 6b9375b and 2a7c0af carry exactly the plan's `-m` messages; the executor reported plain `SKIP=django-test git commit` with named paths for every commit (task, summary bbe1cf5 and completion 99c4900), and was instructed never to use the commit helper. No check enforces this prohibition, so it needs your confirmation.
result: [pending]

## Summary

total: 8
passed: 4
issues: 2
pending: 2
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
  root_cause: "41-06's scope list was built only from code-review sources (STATE.md, the REVIEW-DISPOSITION ledgers, and G-41-2's named list), while 40-UI-SPEC.md:334 (F6, 'Candidates for Phase 41 triage') and 40-UI-REVIEW.md:88 ('noted for Phase 41') routed four accessibility items to Phase 41 only in their own text -- never in a ledger, STATE.md, a summary or a todo. 41-06 then wrote the universal claim 'every review finding Phases 39, 39.1 and 40 sent to Phase 41's triage' (ROADMAP.md:151,154; STATE.md:191; v2.5-TRIAGE.md:118), which these items make false. Four distinct items from two sources (UI-REVIEW btn-sm = F6 (d)), all still present at HEAD in src/templates/campaigns/attribution_queue.html: (a) colour-only band cue for the High candidate (:63,:65-77,:168,:170-178), (b) unlabelled candidate checkbox (:74-75,:175-176, no aria-label), (c) band select submits on change with no submit button (:8-16, :10), (d) btn-sm targets ~31px (:113,116,137,202,205,222; UI-SPEC:80 already accepts this for a desktop staff tool)."
  artifacts:
    - path: ".planning/ROADMAP.md"
      issue: ":151 milestone bullet and :154 inserted-phase note claim 'every review finding'; :439 Review findings header says each item is a ledger row; new UI group goes after :466 (before :468); :475 criterion 5 names only ledger/STATE.md closure; :562 coverage line says '23 review findings'; :406 '6/6 plans' plus plan bullet after :424"
    - path: ".planning/v2.5-TRIAGE.md"
      issue: ":118 'routed every one still live' and :123 '(23 findings)'; keep the :114 heading and the 22 rows; no new line may start with '| ' or 'Pending after this phase:'"
    - path: ".planning/STATE.md"
      issue: ":191 Roadmap Evolution says 'the 23 review findings'; any new line must NOT start with '- Phase 41.1 scope widened 2026-10-13' (41-06 Task 3 check requires exactly one)"
    - path: ".planning/phases/40-notebook-isolation-attribution-page/40-UI-SPEC.md"
      issue: ":334 F6 row has no pointer to Phase 41.1 (table cell, no '|' in the text)"
    - path: ".planning/phases/40-notebook-isolation-attribution-page/40-UI-REVIEW.md"
      issue: ":88 btn-sm note has no pointer to Phase 41.1 (optional)"
  debug_session: .planning/debug/phase41-ui-a11y-items-unowned.md
  missing:
    - "Developer decision (2026-10-13, UAT test 5): add the two Phase 40 UI sources to the Phase 41.1 scope -- one new group in the ROADMAP 41.1 Review findings block with four bullets (a) colour-only band cue, (b) unlabelled checkbox, (c) band select submits on change, (d) small btn-sm buttons scoped to the attribution page and allowed to close with a reason given 40-UI-SPEC.md:80; cite '40-UI-SPEC.md F6' (not bare 'F6', which collides with v2.4-INTENT-REVIEW.md F6 = FIX-03) and 40-UI-REVIEW.md; the group header must not name a *-REVIEW-DISPOSITION.md file"
    - "Same model as G-41-2: scope list only, NO new REQ-IDs, REQUIREMENTS.md and 41-check.sh unchanged, planning-only (nothing outside .planning/ -- the template fix itself belongs to Phase 41.1)"
    - "Widen criterion 5 (keep the prefix '  5. Each review finding' and the words 'closed' and 'ledger'; add that a UI item closes in the 40-UI-SPEC.md F6 row), the :151 bullet, the :154 note, the :439 header and the :562 coverage line (23 review findings and 4 Phase 40 UI items); bump :406 to 7/7 plans and add the plan bullet"
    - "Add a G-41-5 paragraph to v2.5-TRIAGE.md 'Not covered by this note'; annotate STATE.md :191 or add a differently-worded Roadmap Evolution line; annotate 40-UI-SPEC.md:334 F6 'Suggested handling' cell (and optionally 40-UI-REVIEW.md:88) with 'routed to Phase 41.1 (gap G-41-5)'"
    - "Must-haves state they supersede 41-06 truth 1 / 41-VERIFICATION truth 15 'exactly 23' (now 23 review findings + 4 UI items), so re-verification does not read 27 as a regression"
    - "Not in scope (other UI-REVIEW items never routed to Phase 41): placeholder-only reason input (:31,:43), solid red Dismiss (:33), no disabled state during POST (:89), hard-coded 5rem/max-width (:73-74); 39-RESEARCH.md:291 create_todo 500 is a research note, not a review finding"
