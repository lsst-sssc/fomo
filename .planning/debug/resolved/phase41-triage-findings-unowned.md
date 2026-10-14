---
status: diagnosed
trigger: "UAT test 2 of Phase 41 (G-41-2): review findings routed 'to Phase 41 triage' have no owning phase; developer: 'I want all of these items to go into Phase 41.1'"
created: 2026-10-13T17:10:00Z
updated: 2026-10-13T18:05:00Z
goal: find_root_cause_only
symptoms_prefilled: true
---

## Current Focus

hypothesis: CONFIRMED. Phase 41's intake was defined as todo files plus backlog 999.1 (TRIAGE-01, ROADMAP Phase 41 scope note, 41-CONTEXT), while Phases 39, 39.1 and 40 sent review findings "to Phase 41 triage" only as prose in STATE.md, the review ledgers, verification reports and summaries, never as todo files. 41-04-PLAN deliberately listed them as "Not covered" and left the call to the developer, which surfaced at UAT as G-41-2.
bug_class: n/a (planning-scope gap, deterministic; no runtime fault)
test: done (file:line evidence collected; 41-check.sh V1/V4 coupling reproduced on scratch copies)
expecting: n/a
next_action: return ROOT CAUSE FOUND to the orchestrator (goal: find_root_cause_only); plan-phase --gaps 41 handles the fix

reasoning_checkpoint:
  hypothesis: "The findings have no owner because the destination they were routed to (Phase 41 triage) only reads todo files and backlog 999.1 (TRIAGE-01 REQUIREMENTS.md:53, ROADMAP.md:395, 41-CONTEXT.md:11 and :124), and the routing phases recorded them only as prose, never as todo files; 41-04-PLAN.md:38 then forbade the note from deciding them."
  confirming_evidence:
    - "TRIAGE-v2.5.md:116-117 says they 'are review findings, not todo files, so TRIAGE-01 and 41-CONTEXT.md do not cover them'"
    - "41-04-PLAN.md:38 MUST NOT decide them; :135-140 builds the list with grep 'Phase 41' over STATE.md and 40-REVIEW-DISPOSITION.md only; :160 names the scope mismatch"
    - "40-VERIFICATION.md:156 already noticed that such an item 'would reach Phase 41 only as a todo', yet no todo file was created (V10 counts 16 pending todo files at HEAD, none of them a review finding)"
  falsification_test: "A todo file in .planning/todos/pending at BASE bc957ab, or a TRIAGE-01 / 41-CONTEXT clause naming review findings, would refute it; neither exists"
  fix_rationale: "Giving the findings an owner needs the 41.1 roadmap entry (and optionally REQ-IDs) to name them, the triage note and STATE.md to point at 41.1, and 41-check.sh to be kept green or deliberately amended"
  blind_spots: "Ledger items routed to Phase 41 only inside summaries may exist beyond the three found (40-07/40-09/40-11-SUMMARY); the grep covered every .md under .planning"
  candidate_causes:
    - "process/config: TRIAGE-01 and 41-CONTEXT scope the triage to todo files and 999.1"
    - "data: earlier phases wrote the routing as prose (STATE.md Decisions and Operator Next Steps, ledger Source cells, summaries) instead of todo files; ledger ID reuse silently replaced one open row"
  and_gate: "yes: both are needed. With todo files, TRIAGE-01 would have covered them; with a wider TRIAGE-01, the prose routing would have been enough."

## Symptoms

expected: Either the developer accepts the "Not covered" findings stay open with no owner, or they are given a home and STATE.md is repointed.
actual: Developer decision at UAT test 2 (verbatim): "I want all of these items to go into Phase 41.1"
errors: None reported
reproduction: Test 2 in .planning/phases/41-todo-triage-seed-notes/41-UAT.md
started: Discovered during UAT of Phase 41 (2026-10-13)
truth: Every review finding that .planning/TRIAGE-v2.5.md lists under "## Not covered by this note" (Phase 39 review ledger WR-02, WR-03, IN-01..IN-08; 39.1-REVIEW.md IN-01..IN-06; STATE.md Decisions 39-05, 40-11, 40-14; 40-REVIEW-DISPOSITION.md IN-07 r1, IN-03 r2, IN-01 r5, IN-01/IN-02 r6) has an owning phase, and .planning/STATE.md lines 139, 232, 233 no longer point at "Phase 41 triage".

## Eliminated

- hypothesis: The 41-04 executor dropped the findings by mistake.
  evidence: 41-04-PLAN.md:38 has the prohibition "MUST NOT decide, in this note, the review-ledger findings ..." and :135-140 tells it to list them under "Not covered by this note". The executor followed the plan (41-04-SUMMARY.md:68-70).
  timestamp: 2026-10-13T17:30:00Z

- hypothesis: The Phase 41 discussion considered the findings and chose to leave them out.
  evidence: 41-DISCUSSION-LOG.md has no mention of review ledgers or findings; its only "Findings" (line 69) is the bulk-fetch API question. 41-CONTEXT.md canonical_refs (line 124) read STATE.md "Deferred Items" only, not Decisions or Operator Next Steps.
  timestamp: 2026-10-13T17:30:00Z

- hypothesis: The "Not covered" list is the complete set of findings routed to Phase 41.
  evidence: The list was built from `grep -n 'Phase 41'` over STATE.md and 40-REVIEW-DISPOSITION.md only (41-04-PLAN.md:136). Phase 40 summaries also route round-1 WR-03, round-1 IN-04 and round-2 IN-03 to Phase 41 triage (40-07-SUMMARY.md:190, 40-09-SUMMARY.md:201, 40-11-SUMMARY.md:270). Their ledger rows carry no "Phase 41" text, and the round-2 IN-03 row was replaced silently when a later review reused the id (ledger rule, 40-REVIEW-DISPOSITION.md:84).
  timestamp: 2026-10-13T17:45:00Z

## Evidence

- timestamp: 2026-10-13T17:10:00Z
  checked: .planning/TRIAGE-v2.5.md:114-124
  found: "Not covered by this note" says the findings "are review findings, not todo files, so TRIAGE-01 and 41-CONTEXT.md do not cover them. This note does not decide them, and they stay open in their ledgers."
  implication: the triage note itself puts the gap down to the scope of TRIAGE-01 and 41-CONTEXT.md (todo files only)

- timestamp: 2026-10-13T17:10:00Z
  checked: .planning/STATE.md:112, 139, 142, 232, 233; ROADMAP.md:389-444
  found: STATE.md Decision 39-05 (line 112) "surfaced for Phase 41 todo triage"; 40-11 (139) "left for Phase 41 triage"; 40-14 (142) "recorded for Phase 41"; Operator Next Steps 232 (39.1 IN-01..IN-06) and 233 (Phase 39 WR-02, WR-03, IN-01..IN-08) "go to Phase 41 triage". ROADMAP Phase 41 scope note (395) lists only the 19 todo files plus 999.1. The Phase 41.1 Requirements line (427) lists FIX-01..FIX-15 only.
  implication: the routing in STATE.md and the scope of Phase 41 never met. Lines 112 and 142 also point at Phase 41, not only 139/232/233.

- timestamp: 2026-10-13T17:20:00Z
  checked: REQUIREMENTS.md:53-54 (TRIAGE-01/02); 41-CONTEXT.md:11, :124, :127; 41-04-PLAN.md:38, :135-140, :160
  found: TRIAGE-01 = "Every file under .planning/todos/pending/ (19 at milestone start) and backlog Phase 999.1". 41-CONTEXT domain item 1 = "every file in .planning/todos/pending/ (20 today), backlog Phase 999.1, and the new cancelled-cadence todo". 41-04-PLAN prohibition: MUST NOT decide the review-ledger findings; its deviation table (160) records the mismatch as "the developer's call outside this plan".
  implication: confirms the intake definition and that leaving the findings out was planned, not an execution slip

- timestamp: 2026-10-13T17:25:00Z
  checked: 40-VERIFICATION.md:154-156; 39-DISCUSSION-LOG.md:103; 39-VERIFICATION.md:54-70, 174-176, 198
  found: 40-VERIFICATION advisory for round-1 IN-03 says "Not in Phase 41's roadmap text; would reach Phase 41 only as a todo". 39-VERIFICATION routes IN-08, WR-02, WR-03, IN-06, IN-07 to "Phase 41 triage" as advisory text. No todo file was created for any of them.
  implication: the mismatch was visible before Phase 41 started, but no todo file was written to bridge it

- timestamp: 2026-10-13T17:35:00Z
  checked: Phase 39 findings at HEAD (event_form.html:1-12; test_calendar_template.py:1010-1020, 2077, 2138; pyproject.toml:20; calendar_access.py:15-17; test_calendar_write_access.py:106, 277-278, 289-296, 448-457; calendar_urls.py:7-10; runbook :2614-2637); review bodies from `git show bc0e22c:.../39-REVIEW.md` and the current 39-REVIEW.md (IN-08)
  found: all ten (WR-02, WR-03, IN-01..IN-08) are still open at HEAD with the text the review describes. None is fixed. No test calls logout (IN-03) or POSTs save_and_edit (IN-06).
  implication: all ten are live work for 41.1. Most are test, docstring or runbook items.

- timestamp: 2026-10-13T17:40:00Z
  checked: Phase 39.1 findings at HEAD (pyproject.toml:126; telescope_runs.py:236-254, 313, 351; test_campaign_views.py:47, 789, 875, 1598, 1659; test_telescope_runs.py:661-663)
  found: all six are still open. IN-01 is also quoted in CLAUDE.md:98 and .planning/codebase/TESTING.md:232 (`concurrency = ["multiprocessing"]`), so a fix must change those texts too.
  implication: all six are live. IN-02/IN-03 touch telescope_runs.py (paired doc telescope_runs_demo.ipynb under CLAUDE.md if behavior changes). IN-06 is a pure refactor.

- timestamp: 2026-10-13T17:45:00Z
  checked: STATE 39-05 at HEAD: campaign_attribution.py:624-644; attribution_display_extras.py:52; 39-05-SUMMARY.md:209
  found: candidates_for_event's docstring says "Never raises", but `CalendarEventDismissal.objects.filter(event=event)` at :644 raises ValueError for the empty-string placeholder. The tag guard (isinstance, :52) stops the template path. 39-05-SUMMARY says that changing it brings campaign_lifecycle_demo.ipynb into scope.
  implication: live. Fix it in code (isinstance guard) or narrow the docstring. Paired doc: campaign_lifecycle_demo.ipynb (CLAUDE.md map).

- timestamp: 2026-10-13T17:50:00Z
  checked: Phase 40 findings against quick task 261012-g4y (SUMMARY, OVERRIDE-DRAFT; commits c8a8b56, cc3a60e, a5ee3d2, ef0c58a, all ancestors of HEAD) and docs/notebooks/fomo_nb_utils.py:184-207 at HEAD
  found: The helper is back at 819321e with no logging (grep warn/logger: none), so the c45edbc warning text that 40-11, 40-14 and round-5 IN-01 refer to no longer exists. 40-11, 40-14 and IN-01 r5 are one finding (40-14-SUMMARY.md:274 "recorded for Phase 41 in 40-11-SUMMARY"). Its part (b), a non-dict alias stopping the switch loop, falls in the "close fails, switch skipped" class (round-2 WR-02), which the developer accepted when dropping c45edbc (40-VERIFICATION overrides, accepted_at 2026-10-12T20:54:36Z). IN-02 r6 (the automagic name set) refers to `_ipython_line_magic_names`, which is gone from the 8ab5247 guard (799 lines; no automagic/InteractiveShell). IN-01 r6 judged the 40-13/14 README and docstring, which were rolled back. The restored README:89-90 still leaves out R8/R10/R11 and the FOMO_DATABASE_PATH= keyword check, so a smaller version of it remains, doc-only.
  implication: of the five Phase 40 pointers plus the two STATE decisions, one cluster (40-11 = 40-14 = IN-01 r5) and IN-02 r6 are obsolete at HEAD. 41.1 closes them in the ledger with that reason, with no code change. IN-01 r6 is a doc-only remnant.

- timestamp: 2026-10-13T17:52:00Z
  checked: Phase 40 IN-07 r1 and IN-03 r2-table at HEAD (campaign_views.py:1188-1194, 1209-1234, 1317-1344; attribution_queue.html; runbook :967-978)
  found: The IN-07 remainder is still there (the _DISMISSED_TABLE_PREFIX/_CONFIRMED_TABLE_PREFIX aliases). For IN-03 (round-1 finding, held in the round-2 reuse table) there is still no worklist pager, and event_page/record_page are not in attribution_return_state(). The runbook's "each table's page and sort" still reads as if it covers the worklists.
  implication: both are live. IN-07 is a pure refactor (paired doc exempt). IN-03 is code+template+runbook, or runbook-only if the developer chooses the review's alternative.

- timestamp: 2026-10-13T17:55:00Z
  checked: findings routed to Phase 41 in summaries but missing from the "Not covered" list: 40-07-SUMMARY.md:190, 40-09-SUMMARY.md:201, 40-11-SUMMARY.md:270; review bodies `git show e129b4f:` (round 1) and `git show 269d8c5:` (round 2); HEAD test_bootstrap5_rendering.py:545, 564; campaign_views.py:1193; fomo_nb_utils.py:197-198, 275; test_notebook_helper.py
  found: Phase 40 round-1 WR-03 (functional marker test can pass vacuously), round-1 IN-04 (Undo redirect drops per_page) and round-2-review IN-03 (two untested fail-closed branches in the helper) are open at HEAD and were routed to Phase 41 triage. They are not in TRIAGE-v2.5.md's list. The round-2 IN-03 ledger row was replaced silently by a later id reuse.
  implication: if the developer means every finding routed to Phase 41, these three belong in 41.1 too. Needs developer confirmation.

- timestamp: 2026-10-13T18:00:00Z
  checked: .planning/phases/41-todo-triage-seed-notes/41-check.sh V1 (144-195), V4 (338-445), V5/V5s (447-540), V10 (827-843), V11 (845-866); ran `bash 41-check.sh all` at HEAD
  found: ALL OK at HEAD. V1 requires exactly 22 disposition rows in TRIAGE-v2.5.md. V4 requires the FIX requirement lines and traceability rows in REQUIREMENTS.md to equal the FIX ids in the triage note's disposition rows, and requires the literal strings "v1 requirements: {27+n} total", "Mapped to phases: {27+n} (" and "Phase 41.1: {n}". V11 requires the exact heading "## Not covered by this note". V10 requires 16 pending todo files. Scratch-copy runs of the V1/V4 Python: (A) FIX-16 added only in REQUIREMENTS.md gives 7 V4 failures; (B) FIX-16 also added as a triage-note row passes V4 but V1 fails ("23 disposition rows, expected 22"); (C) a new REV-01 family with raised totals fails V4's three total needles.
  implication: any new REQ-ID (FIX-16+ or a new prefix), any new disposition row, renaming the "Not covered" heading, or turning the findings into todo files breaks `41-check.sh all`. The gap-closure plan must either avoid those edits or amend 41-check.sh deliberately.

- timestamp: 2026-10-13T18:02:00Z
  checked: .planning/phases/41.1-triage-fixes/
  found: only .gitkeep. No CONTEXT, PLAN or RESEARCH yet. ROADMAP progress row 518 "0/TBD Not started".
  implication: no 41.1 plan has to be reworked. The new scope only needs to reach ROADMAP (and REQUIREMENTS if REQ-IDs are used) before /gsd-discuss-phase 41.1.

## Resolution

root_cause: "Scope mismatch between where the findings were sent and what Phase 41 reads. Phase 41's intake was defined as todo files in .planning/todos/pending/ plus backlog 999.1 (TRIAGE-01 REQUIREMENTS.md:53; ROADMAP.md:395; 41-CONTEXT.md:11, :124). Phases 39, 39.1 and 40 sent their open review findings 'to Phase 41 triage' only as prose (STATE.md:112, 139, 142, 232, 233; ledger Source cells 40-REVIEW-DISPOSITION.md:80, 98, 135, 150, 151; 39-VERIFICATION.md; 40-07/09/11/14/16-SUMMARY) and never as todo files. 41-04-PLAN.md:38 then forbade the triage note from deciding them, so it listed them as 'Not covered' (TRIAGE-v2.5.md:114-124) and nothing gave them an owner. AND-gate: both conditions were needed. In addition, the 'Not covered' list was built by grepping only STATE.md and 40-REVIEW-DISPOSITION.md (41-04-PLAN.md:136), so it misses three Phase 40 findings routed only in summaries (round-1 WR-03, round-1 IN-04, round-2-review IN-03). And because quick task 261012-g4y rolled the notebook helper and guard back, the 40-11 = 40-14 = IN-01 r5 cluster and IN-02 r6 are obsolete at HEAD."
fix: (not applied; goal: find_root_cause_only)
verification: n/a
files_changed: []
