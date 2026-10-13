---
status: diagnosed
trigger: "UAT test 5 of Phase 41 (G-41-5): Phase 40 accessibility items (40-UI-SPEC.md F6, 40-UI-REVIEW.md btn-sm note) were routed to Phase 41 but are not in the Phase 41.1 scope list; developer: 'Include those 2 UI things from Phase 40 in 41.1's scope'"
created: 2026-10-13T20:30:00Z
updated: 2026-10-13T21:10:00Z
goal: find_root_cause_only
symptoms_prefilled: true
---

## Current Focus

hypothesis: CONFIRMED. The 41.1 scope list (41-06) was enumerated from code-review sources only (STATE.md, REVIEW-DISPOSITION ledgers, summaries), but 40-UI-SPEC.md:334 F6 and 40-UI-REVIEW.md:88 routed four accessibility items to Phase 41 only inside those UI documents. 41-06 then wrote "every review finding ... sent to Phase 41's triage" universally, which those items falsify.
bug_class: n/a (planning-scope gap, deterministic; no runtime fault)
test: done (file:line evidence; template checked at HEAD 2efa549; 41-check.sh and 41-06 checkers run on a scratch clone with candidate edits)
expecting: n/a
next_action: return ROOT CAUSE FOUND to the orchestrator (goal: find_root_cause_only); plan-phase --gaps 41 handles the fix

reasoning_checkpoint:
  hypothesis: "The four Phase 40 accessibility items have no owner because the only places that route them to Phase 41 are 40-UI-SPEC.md:334 (F6) and 40-UI-REVIEW.md:88, and every step that built the 41.1 list (41-04-PLAN.md:136 grep; the G-41-2 debug session's ledger-item hunt; G-41-2 missing:; 41-06-PLAN.md:30 'exactly 23') read code-review sources only."
  confirming_evidence:
    - "grep -rn 'Phase 41' over phases/40-* returns 40-UI-SPEC.md:334 and 40-UI-REVIEW.md:88; neither appears in 41-04-PLAN, the G-41-2 debug note, 41-UAT G-41-2, 41-06-PLAN or 41-06-SUMMARY"
    - "41-06-PLAN.md checker want-set (412-416) and len check (437) contain only code-review ids"
    - "41-VERIFICATION.md:43-48 independently found the same omission after 41-06"
  falsification_test: "A STATE.md line, ledger row, todo file or summary routing F6 / the btn-sm note to Phase 41 that 41-04 or 41-06 read would refute 'never reached a source they read'; none exists (grep across .planning)"
  fix_rationale: "Adding the four items to the 41.1 scope list (with a pointer in 40-UI-SPEC F6 / 40-UI-REVIEW as their record) gives them an owner and makes the 'every finding' sentences true; the code fix itself belongs to 41.1"
  blind_spots: "39-RESEARCH.md:291 (create_todo 500, 'note for Phase 41 triage if desired') is another non-ledger routing; it is not a review finding, so it does not falsify 'every review finding', but it would falsify a wider 'everything sent to Phase 41' wording. 'Those 2 UI things' is read as the two sources (F6 and the btn-sm note); 41-VERIFICATION human item 2 also offered the UI review's unlabelled reason input and solid red Dismiss, which were never routed to Phase 41."
  candidate_causes:
    - "process: 41-04 / G-41-2 / 41-06 enumerated code-review sources only (ledgers, STATE.md, summaries)"
    - "data: Phase 40 recorded the routing only as a design-contract cell and a review note, never as a todo file, STATE.md line or ledger row"
    - "doc wording: 41-06 wrote universal 'every review finding' sentences over a hand-enumerated list"
  and_gate: "yes: the ledger-only enumeration plus the universal wording. With the UI docs read, the items would be listed; with wording limited to code-review findings, the claim would be true and only an ownership choice would remain."

## Symptoms

expected: The Phase 40 accessibility items routed to Phase 41 -- 40-UI-SPEC.md F6 ("Candidates for Phase 41 triage": colour-only band cue, unlabelled checkbox, band select that submits on change, small buttons) and 40-UI-REVIEW.md's btn-sm note ("noted for Phase 41") -- are in the Phase 41.1 scope list, so "every review finding Phases 39, 39.1 and 40 sent to Phase 41's triage" is accurate.
actual: Developer decision at UAT test 5 (verbatim): "Include those 2 UI things from Phase 40 in 41.1's scope"
errors: None reported
reproduction: Test 5 in .planning/phases/41-todo-triage-seed-notes/41-UAT.md
started: Discovered during UAT (re-verification after gap-closure plan 41-06), 2026-10-13
gap_id: G-41-5
note: Still present at HEAD per the UAT test text: src/templates/campaigns/attribution_queue.html:10 onchange="this.form.submit()", no aria-label.

## Evidence

- timestamp: 2026-10-13T20:35:00Z
  checked: .planning/phases/40-notebook-isolation-attribution-page/40-UI-SPEC.md:322-336 (Flagged Notes table), :80 (spacing exceptions)
  found: F6 is one row at line 334, Type "Out of scope", Suggested handling "Candidates for Phase 41 triage; not required for 40-04". It names four pre-existing gaps "none introduced or worsened by this phase": (a) the sole High-band candidate shows a checkbox instead of the "High" badge, so its band is carried by the green bar and score only (colour-only cue, WCAG 1.4.1); (b) the candidate checkbox has no accessible name; (c) the band `select` auto-submits on change with no submit fallback; (d) `btn-sm` targets are under 44px. Line 80 separately says "Touch targets: btn-sm controls are about 31px tall, below 44px. This is a desktop staff tool and the size is pre-existing; no change in this phase."
  implication: F6 is one flagged note with four sub-items, routed to Phase 41 in the design contract itself, not in a review ledger

- timestamp: 2026-10-13T20:36:00Z
  checked: .planning/phases/40-notebook-isolation-attribution-page/40-UI-REVIEW.md (whole file, 107 lines)
  found: The only "Phase 41" text is line 88 (Pillar 6 Gaps): "Touch and click targets: btn-sm controls are about 31px tall, below 44px. Accepted in the spec for a desktop staff tool; noted for Phase 41." Lines 51 and 86 restate F6 (a) and (c) and say "This is F6 in the spec". Priority Fixes 1 (line 29, band select) and 2 (line 31, unlabelled checkbox AND placeholder-only reason input, plus the colour-only cue) give concrete fixes. Priority Fix 3 (line 33, solid red Dismiss on every row), line 43 (reason input placeholder-only), line 73 (hard-coded 5rem), line 74 (reason input max-width) and line 89 (no disabled state during POST, double-click) are NOT marked for Phase 41.
  implication: the btn-sm note (UI-REVIEW:88) is the same finding as F6 sub-item (d), seen twice (spec, then review). Routed set = four distinct items: colour-only band cue, unlabelled checkbox, band select auto-submit, btn-sm under 44px. The reason input's missing label (UI-REVIEW:31, :43) sits in the same Priority Fix 2 as the checkbox but was not itself routed to Phase 41.

- timestamp: 2026-10-13T20:38:00Z
  checked: src/templates/campaigns/attribution_queue.html at HEAD 2efa549 (274 lines)
  found: all four still present. (c) line 10 `onchange="this.form.submit()"` on `select#band-filter`, form lines 8-16 has no submit button. (b) checkboxes lines 74-75 (events) and 175-176 (records): `form-check-input`, no `aria-label`, no `<label>`, no `id`. (a) lines 63/168 put `border-0 border-start border-4 border-success` on a High row and lines 65-77/170-178 render the checkbox INSTEAD of the `High` badge for the sole High candidate, so the band is shown by colour plus score only. (d) `btn-sm` at 113, 116, 137, 202, 205, 222 (and Undo in solsys_code/campaign_tables.py). `grep -c aria-label` on the template = 0. Reason input lines 114-115 / 203-204 placeholder-only.
  implication: nothing has been fixed since Phase 40; every routed item is live code work for 41.1 (template-only for a-c; d is a staff-tool sizing decision)

- timestamp: 2026-10-13T20:40:00Z
  checked: grep across .planning/**/*.md for F6, UI-REVIEW, btn-sm, 44px, aria-label, colour-only, WCAG (milestones excluded)
  found: Outside the two Phase 40 UI files, the only mentions are 41-VERIFICATION.md:43-51 (advisory + human item 2) and 41-UAT.md:35/86. No STATE.md decision, no Operator Next Step, no review ledger row, no todo file, no 40-*-SUMMARY, no 40-VERIFICATION entry carries these items. Also: "F6" is ambiguous in this project -- v2.4-INTENT-REVIEW.md:705 F6 is the CampaignRun.telescope_class finding (now FIX-03 via todo 2026-10-07-explain-campaignrun-telescope-class...; 41-CONTEXT.md:129 cites it as "F6").
  implication: the UI routing lived only inside the two UI documents, which are not where 41-04 or 41-06 looked. Any new bullet must say "40-UI-SPEC.md F6", never a bare "F6".

- timestamp: 2026-10-13T20:42:00Z
  checked: bash .planning/phases/41-todo-triage-seed-notes/41-check.sh all at HEAD 2efa549
  found: ALL OK (V1..V11), exit 0, 1.2 s
  implication: baseline green before any gap-closure edit

- timestamp: 2026-10-13T20:50:00Z
  checked: how the 41.1 scope list was enumerated -- 41-04-PLAN.md:135-140; .planning/debug/phase41-triage-findings-unowned.md (blind_spots line 26, Evidence 2026-10-13T17:55); 41-UAT.md G-41-2 truth/missing (56, 79); 41-06-PLAN.md must_haves truth 1 (30), Task 2 checker `want` set (412-416) and `if len(want) != 23` (437)
  found: 41-04 built the "Not covered" list from `grep -n 'Phase 41'` over STATE.md and 40-REVIEW-DISPOSITION.md only. The G-41-2 debug session widened the hunt but framed it as "Ledger items routed to Phase 41 only inside summaries", and found three more code-review findings; the UI-SPEC/UI-REVIEW lines (which a `grep -rn 'Phase 41'` over phases/40-* does return: 40-UI-SPEC.md 1 hit, 40-UI-REVIEW.md 1 hit) were never recorded. G-41-2's `missing:` named findings one by one; 41-06 locked "exactly 23" in must_haves and enforced it in its checker. No 41-06 file mentions UI-SPEC, UI-REVIEW or accessibility (grep: 0 hits in 41-06-PLAN.md and 41-06-SUMMARY.md).
  implication: the UI items were outside every enumeration step; the 41-06 executor followed the plan

- timestamp: 2026-10-13T20:52:00Z
  checked: the universal wording 41-06 wrote -- ROADMAP.md:151, :154; STATE.md:154, :191; v2.5-TRIAGE.md:116-118, :123; ROADMAP.md:562
  found: ROADMAP:151 "each review finding Phases 39, 39.1 and 40 had sent to Phase 41's triage (a scope list in the 41.1 section)"; ROADMAP:154 "routed into it every review finding Phases 39, 39.1 and 40 had sent to Phase 41's triage"; STATE:191 "the 23 review findings Phases 39, 39.1 and 40 had sent to Phase 41's triage"; triage body 118 "routed every one still live to Phase 41.1", 123 "(23 findings)"; coverage 562 "23 review findings". 41-VERIFICATION.md:43-48 flagged exactly this overstatement as an advisory (not a gap, because it was outside the must-haves).
  implication: the claim "every finding sent to Phase 41" was written universally while the list was enumerated from ledgers only -- the two together produce G-41-5

- timestamp: 2026-10-13T20:55:00Z
  checked: other non-ledger "Phase 41" routings in phases 38, 39, 39.1, 40 (grep -rn 'Phase 41' over those directories, every non-ledger hit read)
  found: all are todo files (covered by TRIAGE-01), STATE blockers already recorded (38-VERIFICATION:59 -> STATE.md:177), or one conditional research note -- 39-RESEARCH.md:291 "create_todo returns None ... a 500 for a signed-in POST with description=' ' ... Out of scope; note for Phase 41 triage if desired" (upstream tom_calendar bug; not a review finding; "if desired"). No other UI-REVIEW (39-UI-REVIEW.md, 38-UI-REVIEW.md) routes anything to Phase 41.
  implication: after adding the four UI items, the only remaining "sent to Phase 41" text without an owner is the conditional 39-RESEARCH.md:291 note. It is not a review finding, so "every review finding" wording stays accurate; a wording of "everything sent to Phase 41" would not be.

- timestamp: 2026-10-13T21:00:00Z
  checked: 41-check.sh coupling (V1 120-195, V5 495-540, V5s 447-491, V7 611-700, V10 827-840, V11 845-866) and a scratch-clone experiment ($SCRATCH/clone of 2efa549; candidate edits: a new Phase 40 UI group of 4 bullets in the 41.1 Review findings block, criterion 5 widened, coverage line "23 review findings and 4 Phase 40 UI items", a triage-body paragraph, a STATE Roadmap Evolution line, a pointer in the 40-UI-SPEC F6 row; committed, then each check run)
  found: V1 V2 V3 V4 V5 V5s V5b V6 V8 V9 V10 V11 all OK; `roadmap validate` warnings []. V7 failed only on the missing dev DB in the clone (environmental; no "changed outside .planning" line). No 41-check.sh line hard-codes 23 or reads the Review findings block, 40-UI-SPEC.md or 40-UI-REVIEW.md.
  implication: 41-check.sh needs no change. Constraints that still apply: no new REQ-ID / disposition row / todo file / second "- Phase 41.1 inserted after Phase 41" STATE line; keep "## Not covered by this note"; no triage-body line starting "| " or "Pending after this phase:"; no file outside .planning (V7 since BASE) -- so the template fix itself must wait for 41.1.

- timestamp: 2026-10-13T21:05:00Z
  checked: 41-06-PLAN.md's own verify blocks (point-in-time, not part of 41-check.sh) extracted and run on HEAD and on the clone; then two negative edits in the clone
  found: Task 2 checker (404-481) and Task 3 checker (531-631) print OK at HEAD and with the candidate edits. Task 1 checker (365) already fails at HEAD regardless (41-SECURITY/UAT/VALIDATION/VERIFICATION changed after 54230c9). Negatives: (a) a STATE line starting "- Phase 41.1 scope widened 2026-10-13" for G-41-5 makes Task 3 fail ("needs one ... line", it counts 2); (b) a UI group header that names "40-REVIEW-DISPOSITION.md" makes Task 2 fail ("extra [('40', 'UI-SPEC F6 ...')]"). Task 2 also needs criterion 5 to keep the prefix "  5. Each review finding" and the words "closed" and "ledger".
  implication: the new list can be added without breaking 41-06's checkers if the plan respects (a) and (b); 41-06 must_haves truth 1 "exactly 23" and 41-VERIFICATION truth 15 are then superseded, which the new plan's must-haves should say so a re-verifier does not read 27 as a regression

- timestamp: 2026-10-13T21:08:00Z
  checked: tests, paired docs and gates a 41.1 fix will meet -- solsys_code/tests/test_attribution_template.py, test_bootstrap5_rendering.py, test_campaign_attribution_views.py; docs/runbooks/telescope_runs_calendar.rst:938-951; campaign_lifecycle_demo.ipynb cells wr15-high-band-marker (22), wr18-undo-return-state (53); btn-sm usage; .planning/config.json:28-29
  found: no test drives the band select's onchange (tests GET with ?band=), no test pins aria-label on this page, the notebook's marker cell only regex-reads `<tr class=...border-start...>`. Runbook 938-941 says the band filter "narrows either worklist"; 943-951 describe the checkbox gate. btn-sm appears in attribution_queue.html (6), campaign_list.html (2), tom_calendar/partials/calendar.html (4), campaign_tables.py (8, incl. both Undo buttons). config.json ui_phase true, ui_safety_gate true.
  implication: 41.1 can fix a-c in the template with a structure test in test_attribution_template.py; the runbook paragraph changes if the filter gains a submit button or the High badge shows beside the checkbox; btn-sm is site-wide, so the bullet should scope it to the attribution page and allow "closed with a reason" (UI-SPEC:80 already accepts it for a desktop staff tool); a template change in 41.1 will meet the UI safety gate (UI-SPEC or a recorded override, as Phase 39 did, STATE.md:111)

## Eliminated

- hypothesis: The UI items were fixed (fully or partly) after Phase 40, e.g. by quick task 261012-g4y.
  evidence: attribution_queue.html last changed in 40-04 (aeddf31); 261012-g4y touched the notebook guard/helper only; at HEAD line 10 still auto-submits and `grep -c aria-label` = 0.
  timestamp: 2026-10-13T20:38:00Z

- hypothesis: The 41-06 executor dropped the UI items by mistake.
  evidence: 41-06-PLAN.md truth 1 (line 30) and the Task 2 checker (412-416, 437) define exactly 23 code-review findings; neither 41-06-PLAN nor 41-06-SUMMARY mentions UI-SPEC, UI-REVIEW or accessibility. The executor followed the plan.
  timestamp: 2026-10-13T20:50:00Z

- hypothesis: Adding bullets to the 41.1 scope list breaks `41-check.sh all`, so 41-check.sh must change.
  evidence: scratch-clone experiment: every check except the environment-bound V7 printed OK with the candidate edits committed; no check hard-codes 23 or reads the Review findings block.
  timestamp: 2026-10-13T21:00:00Z

## Resolution

root_cause: "The Phase 41.1 scope list was enumerated from code-review sources only, while two Phase 40 UI documents routed four accessibility items to Phase 41 in their own text and nowhere else. 40-UI-SPEC.md:334 (Flagged Notes F6, 'Candidates for Phase 41 triage': colour-only band cue, unlabelled candidate checkbox, band select that submits on change, btn-sm under 44px) and 40-UI-REVIEW.md:88 ('noted for Phase 41', btn-sm -- the same item as F6 sub-item d) never reached a ledger, STATE.md, a summary or a todo file. 41-04's 'Not covered' list grepped STATE.md and 40-REVIEW-DISPOSITION.md only (41-04-PLAN.md:136); the G-41-2 debug session widened the hunt to 'ledger items routed only inside summaries'; G-41-2's missing: list named findings one by one; and 41-06 locked 'exactly 23' (41-06-PLAN.md:30, checker :437). At the same time 41-06 wrote universal sentences -- 'each/every review finding Phases 39, 39.1 and 40 had sent to Phase 41's triage' (ROADMAP.md:151, :154; STATE.md:191; v2.5-TRIAGE.md:118) -- which the four UI items falsify. AND-gate: yes -- the ledger-only enumeration and the universal wording together make the truth fail. All four items are still present at HEAD (attribution_queue.html:10, 63-77, 74-75, 168-178, 175-176; btn-sm at 113, 116, 137, 202, 205, 222)."
fix: (not applied; goal: find_root_cause_only)
verification: n/a
files_changed: []
