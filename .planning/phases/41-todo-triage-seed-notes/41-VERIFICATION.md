---
phase: 41-todo-triage-seed-notes
verified: 2026-10-13T22:32:53Z
status: human_needed
score: 28/28 must-haves verified
covered_files:
  - .planning/REQUIREMENTS.md
  - .planning/ROADMAP.md
  - .planning/STATE.md
  - .planning/phases/39-calendar-write-access/39-REVIEW-DISPOSITION.md
  - .planning/phases/39.1-test-suite-speed-up/39.1-REVIEW-DISPOSITION.md
  - .planning/phases/40-notebook-isolation-attribution-page/40-REVIEW-DISPOSITION.md
  - .planning/phases/40-notebook-isolation-attribution-page/40-UI-REVIEW.md
  - .planning/phases/40-notebook-isolation-attribution-page/40-UI-SPEC.md
  - .planning/phases/41-todo-triage-seed-notes/41-01-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-01-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-02-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-02-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-03-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-03-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-04-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-04-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-05-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-05-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-06-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-06-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-07-PLAN.md
  - .planning/phases/41-todo-triage-seed-notes/41-07-SUMMARY.md
  - .planning/phases/41-todo-triage-seed-notes/41-SECURITY.md
  - .planning/phases/41-todo-triage-seed-notes/41-VALIDATION.md
  - .planning/phases/41-todo-triage-seed-notes/41-check.sh
  - .planning/v2.5-TRIAGE.md
  - src/templates/campaigns/attribution_queue.html
covered_digest: "v3:sha256:04e7c312c03ee9a79bd923f4422fb20267c789235f598dc8e95ad8dde234da78"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 21/21
  gaps_closed:
    - "G-41-5 (41-UAT.md test 5): the four Phase 40 accessibility items (40-UI-SPEC.md F6 and the 40-UI-REVIEW.md btn-sm note) are in the Phase 41.1 scope list as their own group, success criterion 5 says where their outcome is recorded, both UI documents point at Phase 41.1, and the sentences about what Phases 39, 39.1 and 40 sent to Phase 41's triage are accurate again"
    - "Previous advisory 1 and human item 2 (the same Phase 40 UI items): decided by the developer at UAT test 5 and carried out by 41-07"
  gaps_remaining: []
  regressions: []
human_verification:
  - test: "Re-run /gsd-verify-work 41 for UAT test 5 (gap G-41-5). Read the new '- Phase 40 UI design contract and UI review' group in the ROADMAP Phase 41.1 section, the widened success criterion 5, the 40-UI-SPEC.md F6 row and the G-41-5 paragraph in the triage note's 'Not covered by this note' body."
    expected: "The four items (a) colour-only band cue, (b) unlabelled checkbox, (c) band select that submits on change, (d) small btn-sm buttons scoped to the attribution page and allowed to close with a reason, are owned by Phase 41.1, and nothing else from the UI review was added. You already approved the wording of the group and the F6 row at the 41-07 Task 1 checkpoint, so this is the formal UAT sign-off that closes G-41-5 in 41-UAT.md."
    why_human: "G-41-5 was raised by the developer at UAT, and closing it in 41-UAT.md belongs to /gsd-verify-work, not to the verifier."
  - test: "Confirm the two 41-07 task commits (6b9375b, 2a7c0af) were made with plain `SKIP=django-test git commit`, not with `gsd_run query commit` (41-07 prohibition 4)."
    expected: "Yes. Both carry exactly the plan's -m subject lines, plus a short body and the session trailers, and touch only the five plan files."
    why_human: "Test-tier prohibition with no check that enforces how a commit was made, so the fail-closed rule flags it instead of passing it. You confirmed the same thing for 41-06 at UAT test 6."
---

# Phase 41: Todo Triage & Seed Notes Verification Report

**Phase Goal:** Every todo v2.4 carried forward, and backlog Phase 999.1, has a written decision (fix now, drop or park). The fix-now ones are set up as planned and verified work. The Proposal-record seed starts from what TOM Toolkit upstream is actually doing.
**Verified:** 2026-10-13T22:32:53Z
**Status:** human_needed
**Re-verification:** Yes. This run follows gap-closure plan 41-07 for UAT gap G-41-5. The previous report (2026-10-13T18:03:09Z, human_needed, 21/21) is replaced here.

## Goal Achievement

### Observable Truths

Truths 1-14 and 16-21 are the earlier must-haves, re-checked for regressions at HEAD `4f4e17f`. Truth 15 is the 41-06 "exactly 23" truth, restated as 41-07 must_haves truth 4 supersedes it. Truths 22-27 are the 41-07 must-haves, each checked in full. Truth 28 is the G-41-5 truth from 41-UAT.md.

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | **SC1:** One triage note gives every pending todo and 999.1 a decision with a reason. Dropped todos are closed, and parked ones keep their reason. | ✓ VERIFIED | `41-check.sh all`: V1 (22 rows), V2, V3, V3p and V10 OK. The only change to `.planning/v2.5-TRIAGE.md` since 54e512b is inside the Not-covered body (git diff read in full). |
| 2 | **SC2:** Each fix-now item has its own REQ-ID mapped to an inserted gap-closure phase. | ✓ VERIFIED | V4 and V5s OK. REQUIREMENTS.md unchanged since 54e512b (`git diff --stat` empty). No FIX id above FIX-15 in ROADMAP or REQUIREMENTS (grep count 0 in each). `roadmap get-phase 41.1` reports found. Coverage line still reads 42/42. |
| 3 | **SC3:** The seed records who, what and when, and no code changed. | ✓ VERIFIED | V6 OK. `.planning/seeds` unchanged since 54e512b. Fidelity passed at UAT test 1. |
| 4 | `41-check.sh` implements the V checks, has BASE and DB pins, and exits 0/1/2. | ✓ VERIFIED | `bash 41-check.sh all` printed V1-V11 OK and `ALL OK`, exit 0, in 1.2 s. The script is unchanged since 54e512b. |
| 5 | The four already-fixed todos are closed, and their BASE content is a byte prefix. | ✓ VERIFIED | V2 OK. `.planning/todos` unchanged since 54e512b. |
| 6 | The two parked todos have exactly one Triage section each. | ✓ VERIFIED | V3p OK. |
| 7 | The D-08 debug note is diagnosed with dispositions and fix sketches. | ✓ VERIFIED | V8, V9 OK. `.planning/debug` unchanged since 54e512b. |
| 8 | The D-08 approval came before anything downstream was written. | ✓ VERIFIED | V4, V5s OK (commit order history unchanged). |
| 9 | The D-07 cancelled-cadence todo exists with the required keys. | ✓ VERIFIED | V8 OK. |
| 10 | The 13 locked fix-now todos carry FIX-01..13 in order, then FIX-14. | ✓ VERIFIED | V3f, V3 OK. |
| 11 | Backlog 999.1 is removed from Backlog and cited in 41.1 as FIX-15. | ✓ VERIFIED | V5b OK. |
| 12 | STATE.md has one 41.1 inserted line and the Pending Todos list matches `pending/`. | ✓ VERIFIED | `grep -c '^- Phase 41.1 inserted after Phase 41'` = 1. V5, V10 OK. |
| 13 | Nothing outside `.planning/` changed, the evidence files are untracked, and the DB is unchanged. | ✓ VERIFIED | V7 OK. `git diff --stat 54e512b HEAD -- . ':!.planning'` is empty. `git status --porcelain` shows only the 5 untracked developer files. |
| 14 | The phase passes its own gate, and VALIDATION is filled. | ✓ VERIFIED | `ALL OK`. 41-VALIDATION.md: `status: validated`, `nyquist_compliant: true` (re-audited in 61fbcf4). 41-SECURITY.md: `status: verified`, `threats_open: 0` (re-audited in 4f4e17f). |
| 15 | **41-06 T1, as superseded by 41-07 truth 4:** The 41.1 section lists the 23 review findings, now with the 4 Phase 40 UI items (27 entries), and has success criterion 5. The Requirements line stays FIX-01..15, with no new REQ-ID, and coverage stays 42/42. | ✓ VERIFIED | I extracted the scope-list entries (`  - ` bullets plus the decision 39-05 line) from the 41.1 section at 54e512b and at HEAD: 23 and 27, and the first 23 at HEAD are identical to the 23 at 54e512b, byte for byte. The 4 new entries are (a)-(d). 27 is the intended outcome, as 41-07 must_haves truth 4 states. |
| 16 | **41-06 T2:** Round-5 IN-01 and round-6 IN-02 are `skipped` in the 40 ledger and annotated in STATE.md, citing 261012-g4y. | ✓ VERIFIED | 40-REVIEW-DISPOSITION.md unchanged since 54e512b; the 41-06 Task 3 checker, embedded in both 41-07 checkers, prints OK at HEAD. |
| 17 | **41-06 T3:** Every routed ledger row is `deferred` to 41.1 with G-41-2, the open counts are correct, STATE.md is repointed, and there is one scope-widened line. | ✓ VERIFIED | The three ledgers are unchanged since 54e512b. `grep -c '^- Phase 41.1 scope widened 2026-10-13'` = 1; the new G-41-5 line has its own prefix. 41-06 Task 3 checker OK. |
| 18 | **41-06 T4:** The note is `.planning/v2.5-TRIAGE.md` after a pure R100 rename, and live files name only the new path. | ✓ VERIFIED | Unchanged since the previous run; V5s and the 41-06 checkers pass at the new path. |
| 19 | **41-06 T5:** The triage note keeps its 22 rows and the exact `## Not covered by this note` heading, and only that body changed. | ✓ VERIFIED | 41-07 Task 2 checker compares the note with its 54e512b text outside the body: identical. V1 and V11 OK. |
| 20 | **41-06 T6:** The gate stays green, `roadmap validate` reports no warnings, and nothing outside `.planning/` changed. | ✓ VERIFIED | `ALL OK`, `{"warnings": []}`, V7 OK. |
| 21 | **G-41-2:** Every finding the note listed under 'Not covered' has an owning phase, and the STATE.md pointers no longer point at Phase 41. | ✓ VERIFIED | Still holds: the 23 findings are unchanged in the 41.1 list, the ledgers and STATE.md decision lines are unchanged since 54e512b. |
| 22 | **41-07 T1:** The 41.1 Review findings block has a new group, '- Phase 40 UI design contract and UI review', directly after the round-6 IN-01 remainder bullet and before the 'Closed at the same UAT' sentence, with exactly the four bullets (a)-(d), citing '40-UI-SPEC.md F6' and 40-UI-REVIEW.md; the group line names no ledger file. | ✓ VERIFIED | Read in the ROADMAP diff: the group line follows `  - round-6 IN-01 remainder:`, then (a)-(d), then a blank line and `Closed at the same UAT instead of routed here:`. The group line names 40-UI-SPEC.md F6, 40-UI-REVIEW.md, G-41-5 and attribution_queue.html, and no `*-REVIEW-DISPOSITION.md`. (d) is scoped to the attribution page and may close with a reason. 41-07 Task 1 checker OK (see spot-checks). |
| 23 | **41-07 T2:** Criterion 5 keeps '  5. Each review finding', 'closed' and 'ledger' and adds that a UI item is closed in the 40-UI-SPEC.md F6 row, which records each item's outcome; the header names G-41-2 and G-41-5; the F6 row and the 40-UI-REVIEW.md btn-sm note point at Phase 41.1 and G-41-5. | ✓ VERIFIED | Read in the diffs. 40-UI-SPEC.md: one changed line, the F6 row, still four cells with its closing pipe. 40-UI-REVIEW.md: one changed line, the btn-sm note, ending with the Phase 41.1 / G-41-5 pointer. |
| 24 | **41-07 T3:** The 41.1 bullet and the inserted-phase note name the Phase 40 UI items beside the review findings; the coverage line reads '23 review findings and 4 Phase 40 UI items' (still 42/42); the triage note has a G-41-5 paragraph; STATE.md has one G-41-5 Roadmap Evolution line directly after the G-41-2 line. | ✓ VERIFIED | ROADMAP lines 151, 154 and 570, v2.5-TRIAGE.md lines 139-146, STATE.md line 194 (directly after line 193, the scope-widened line). A wider grep for "every review finding", "sent to Phase 41" and "23 findings" over ROADMAP, STATE, the triage note, REQUIREMENTS and PROJECT finds no remaining sentence that leaves the UI items out of a claim about everything sent to Phase 41's triage; the remaining "23 review findings" mentions are dated records of G-41-2 that claim only those 23. |
| 25 | **41-07 T4:** The 41.1 scope list holds 27 entries, the same 23 review findings unchanged plus 4 UI items; 41-06's checkers still print OK. | ✓ VERIFIED | See truth 15. Both 41-06 checkers, run by both 41-07 checkers, pass at HEAD and at each task commit. |
| 26 | **41-07 T5:** No new REQ-ID or tracking record: Requirements line FIX-01..FIX-15; REQUIREMENTS.md, 41-check.sh, every todo and the 39, 39.1 and 40 ledgers byte-identical to 54e512b; '40-UI-SPEC.md F6' never shortened to a bare F6. | ✓ VERIFIED | `git diff --stat 54e512b HEAD` over those paths is empty. FIX-1[6-9] count 0. The bare-F6 check in both 41-07 checkers passes; every F6 in the 41.1 section is preceded by `40-UI-SPEC.md `. |
| 27 | **41-07 T6:** The gate stays green, `roadmap validate` has no warnings, nothing outside `.planning/` changes. | ✓ VERIFIED | `ALL OK` exit 0; `{"warnings": []}`; V7 OK; non-planning diff empty. `attribution_queue.html` last changed in aeddf31 (40-04); the fix stays with Phase 41.1. |
| 28 | **G-41-5 (41-UAT.md):** The Phase 40 accessibility items routed to Phase 41 are in the Phase 41.1 scope list, so the claim about what was sent to Phase 41's triage is accurate. | ✓ VERIFIED | Truths 22-24. I checked each bullet against its source: 40-UI-SPEC.md:334 (F6), 40-UI-REVIEW.md:29 (Priority Fix 1, the band select), :31, :86-88, and the template (line 10 `onchange="this.form.submit()"`; checkboxes at 74 and 175 with no `aria-label`; `btn-sm` at 113, 116, 137, 202, 205, 222). Nothing else from the UI review (placeholder-only reason input, red Dismiss, no disabled state, 5rem / max-width) and not the 39-RESEARCH create_todo note was added. The developer approved the wording at the Task 1 checkpoint. The formal close in 41-UAT.md is human item 1. |

**Score:** 28/28 truths verified (0 present but behavior-unverified)

### Prohibitions (41-07)

| Prohibition | Tier | Disposition | Evidence |
|---|---|---|---|
| No change outside `.planning/`, in particular attribution_queue.html | test | enforced, holds | V7 OK; `git diff --stat 54e512b HEAD -- . ':!.planning'` empty |
| No REQ-ID, disposition row, todo, ledger row, second inserted-after line or second scope-widened line; REQUIREMENTS.md and 41-check.sh unchanged | test | enforced, holds | Task 2 checker's `git diff --quiet 54e512b` clause; V1 22 rows; inserted-after count 1; scope-widened count 1; FIX-16+ count 0 |
| Do not route the UI review's other gaps or the create_todo note; do not word a sentence as a claim about all items of any kind | test | enforced, holds | Exactly four bullets (a)-(d) and 27 entries (checker); my grep of the 41.1 section finds none of the excluded items; no changed sentence says "everything" (checker) and each names "review finding and Phase 40 UI item" |
| No `gsd_run query commit`, no whole-file Write, no edit to a frozen record | test | partly enforced; commit method flagged (human item 2) | Frozen records: `git diff --name-only 54e512b HEAD` over the phase directory lists only 41-07-PLAN, 41-07-SUMMARY, and 41-VALIDATION.md / 41-SECURITY.md, which changed in the orchestrator's re-audit commits 61fbcf4 and 4f4e17f, not in a 41-07 commit. `.planning/debug` and 41-UAT.md unchanged. Scoped diffs and `roadmap validate` show no whole-file rewrite. No check can prove how a commit was made. |

### The commit-scope clause in the 41-07 checkers (orchestrator fact 2)

Run at HEAD, both 41-07 checkers print a single FAIL: `docs(41-07) commits touch files outside the plan: ['.planning/phases/41-todo-triage-seed-notes/41-07-SUMMARY.md', '.planning/state.json']`. **This is not a gap.** Reasons:

- The plan's `<verification>` asks for "Two `docs(41-07): ...` task commits touching only the five plan files". The two task commits, 6b9375b and 2a7c0af, together touch exactly ROADMAP.md, STATE.md, v2.5-TRIAGE.md, 40-UI-SPEC.md and 40-UI-REVIEW.md (`git show --name-only`).
- The extra files come from bbe1cf5 (the SUMMARY the plan's `<output>` requires) and 99c4900 (the completion commit the plan's Working rules and `<success_criteria>` expect: Plans line 7/7, bullet ticked, decision recorded). I read 99c4900's ROADMAP and STATE.md diffs: they touch only the Plans line, the plan bullet, the progress row, the frontmatter or position lines, the metrics row, the one decision line and the session lines. They do not touch the scope list or the routing sentences.
- The clause selects commits by subject prefix, so it cannot tell task commits from the closing commits the workflow always adds. The executor recorded this in 41-07-SUMMARY.md's "Note for re-verification". 41-06's closing commits (4a1c1a1, 24c876f) show the same pattern.
- Evidence: in a temporary detached worktree, the Task 1 checker passed in full at 6b9375b, and both checkers passed in full at 2a7c0af. At HEAD, with only bbe1cf5 and 99c4900 excluded from the commit list, both print OK in full, including both embedded 41-06 checkers.

### Required Artifacts

| Artifact | Expected | Status | Details |
|---|---|---|---|
| `.planning/ROADMAP.md` | contains `- Phase 40 UI design contract and UI review` | ✓ VERIFIED | 41.1 section; header, criterion 5, bullet (151), note (154) and coverage line (570) widened |
| `40-UI-SPEC.md` | contains `gap G-41-5` | ✓ VERIFIED | F6 row only (line 334) |
| `.planning/v2.5-TRIAGE.md` | contains `At the same UAT (gap G-41-5)` | ✓ VERIFIED | Not-covered body, lines 139-146 |
| `.planning/STATE.md` | contains `- Phase 41.1 also takes the Phase 40 UI items 2026-10-13` | ✓ VERIFIED | Line 194, once, right after the G-41-2 line |
| `40-UI-REVIEW.md` | contains `gap G-41-5` | ✓ VERIFIED | btn-sm note (line 88) only |
| Earlier artifacts (triage note rows, todos, seed, debug notes, REQUIREMENTS FIX section, ledgers, 41.1 directory, 41-check.sh) | as in the previous report | ✓ VERIFIED (regression) | Gate V1-V11 OK; no diff since 54e512b |

### Key Link Verification

| From | To | Via | Status |
|---|---|---|---|
| ROADMAP 41.1 Phase 40 UI group | 40-UI-SPEC.md F6 row | group cites 40-UI-SPEC.md F6; the row names Phase 41.1 and G-41-5 | ✓ WIRED |
| ROADMAP 41.1 success criterion 5 | 40-UI-SPEC.md F6 row | a UI item is closed with a reason in that row, which records each outcome | ✓ WIRED |
| Triage note 'Not covered' body | ROADMAP 41.1 scope list | the G-41-5 paragraph names the four items and Phase 41.1's scope list | ✓ WIRED |
| 40-UI-REVIEW.md btn-sm note | Phase 41.1 / 40-UI-SPEC.md F6 | appended pointer | ✓ WIRED |
| Earlier links (ledger rows to 41.1, 41-check.sh to the triage note, note rows to debug note and todos) | | V3, V4, V5s, V9, V10, 41-06 checkers | ✓ WIRED (regression) |

### Data-Flow Trace (Level 4)

Not applicable. The phase produces only planning documents.

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|---|---|---|---|
| Phase gate | `bash 41-check.sh all` | V1-V11 OK, `ALL OK`, exit 0, 1.2 s | ✓ PASS |
| Roadmap structure | `roadmap validate`; `roadmap get-phase 41.1` | `{"warnings": []}`; found | ✓ PASS |
| 41-07 Task 1 checker at HEAD | extracted `<automated>` Python block | one FAIL, the commit-scope clause only (see above) | ✓ PASS (closing commits) |
| 41-07 Task 2 checker at HEAD | extracted block | one FAIL, the commit-scope clause only | ✓ PASS (closing commits) |
| Both checkers at HEAD, bbe1cf5 and 99c4900 excluded | patched copy in the scratchpad | both print OK in full, 41-06 checkers OK | ✓ PASS |
| Task 1 checker at 6b9375b; both at 2a7c0af | temporary detached worktree, removed after | all print OK in full | ✓ PASS |
| 23 findings unchanged | Python comparison of scope-list entries at 54e512b and HEAD | 23 vs 27; first 23 identical | ✓ PASS |

### Probe Execution

| Probe | Command | Result | Status |
|---|---|---|---|
| `.planning/phases/41-todo-triage-seed-notes/41-check.sh` (declared phase gate) | `bash 41-check.sh all` | exit 0, `ALL OK` | PASS |

No `scripts/*/tests/probe-*.sh` probes are declared.

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|---|---|---|---|---|
| TRIAGE-01 | 41-01..41-07 | Every pending todo and 999.1 gets a disposition with a reason in one note | ✓ SATISFIED | Truths 1, 5-11, 19, 24 |
| TRIAGE-02 | 41-03..41-07 | Fix-now items become REQ-IDs in an inserted gap-closure phase | ✓ SATISFIED | Truths 2, 10-12, 15, 22-26 |
| TRIAGE-03 | 41-01 | The seed records the upstream Slack thread, with no code change | ✓ SATISFIED (fidelity passed at UAT test 1) | Truth 3 |

There are no orphaned requirements. REQUIREMENTS.md maps only TRIAGE-01..03 to Phase 41 (lines 132-134, all Complete), and every plan's `requirements:` field lists only these. 41-07 added no REQ-ID.

The CLAUDE.md paired-docs rule is not triggered: this phase changed no module behavior. The new UI group names the runbook paragraphs and `campaign_lifecycle_demo.ipynb` that a 41.1 template fix may have to update, so the rule carries into 41.1.

Code review was skipped by the workflow because every Phase 41 change is under `.planning/`. No 41-REVIEW.md is expected.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|---|---|---|---|---|
| `.planning/ROADMAP.md` | 41.1 `**Plans**: TBD` | TBD | ℹ️ Info | The standard GSD value for a phase not yet planned, which V5s requires. It is a formal follow-up entry, not a debt marker. No new TBD, FIXME or XXX was added by 41-07. |
| 41-07-PLAN.md checkers | commit-scope clause | selects commits by subject prefix only | ℹ️ Info | It reads the SUMMARY and completion commits as task commits after the plan finishes. Not a gap (see above). |
| `.planning/STATE.md` | Current Position, `last_activity_desc` | "Phase 41 execution started" | ℹ️ Info | The phase-start commit 915bd1e set this wording, and the completion commit left it. It is out of date beside "Completed 41-07-PLAN.md", but it is a workflow field and no must-have depends on it. |

### Human Verification Required

#### 1. UAT test 5 re-test (closes G-41-5 in 41-UAT.md)

**Test:** Run `/gsd-verify-work 41` and re-test UAT test 5: read the Phase 40 UI group in the ROADMAP 41.1 section, criterion 5, the 40-UI-SPEC.md F6 row and the triage note's G-41-5 paragraph.
**Expected:** The four items (a)-(d) are owned by Phase 41.1 as you decided, (d) is scoped to the attribution page and may close with a reason, and nothing else from the UI review was added. You already approved this wording at the 41-07 Task 1 checkpoint (2026-10-13), so that human-check is not repeated here.
**Why human:** You raised G-41-5 at UAT, and closing it in 41-UAT.md belongs to `/gsd-verify-work`.

#### 2. How the 41-07 task commits were made

**Test:** Confirm that 6b9375b and 2a7c0af were plain `SKIP=django-test git commit` commits.
**Expected:** Yes. The subject lines match the plan's exact `-m` strings, and the commits touch only the five plan files.
**Why human:** A test-tier prohibition that no check enforces, so the fail-closed rule flags it. It is the same as UAT test 6 for 41-06.

### Gaps Summary

There are no gaps. G-41-5 is closed in the planning files. Phase 41.1's roadmap entry now owns the four Phase 40 accessibility items as their own group (a)-(d) after the Phase 40 ledger group. The header and success criterion 5 say a UI item is fixed or closed with a reason in the 40-UI-SPEC.md F6 row. Both Phase 40 UI documents point at Phase 41.1. The 41.1 bullet, the inserted-phase note, the coverage line, the triage note and STATE.md now name the UI items beside the 23 review findings. Those 23 findings are byte-for-byte unchanged, so the scope list holds 27 entries, which is the outcome 41-07 intended. Nothing outside `.planning/` changed. REQUIREMENTS.md, 41-check.sh, the todos and the three ledgers are unchanged. The gate is green.

I checked these against the files and git history at HEAD, not the SUMMARY: I ran both 41-07 checkers at HEAD and at each task commit, compared the scope list with 54e512b, read every diff, and checked each UI bullet against 40-UI-SPEC.md, 40-UI-REVIEW.md and the template. The one FAIL both checkers print at HEAD comes from the closing SUMMARY and completion commits, which the plan itself requires; it is not a defect in the delivered work. All 21 earlier truths still hold, with truth 15 restated as 41-07 supersedes it.

The status is `human_needed` because of two items: the UAT test 5 re-test that formally closes G-41-5, and the commit-method prohibition that no check enforces.

---

_Verified: 2026-10-13T22:32:53Z_
_Verifier: Claude (gsd-verifier)_
