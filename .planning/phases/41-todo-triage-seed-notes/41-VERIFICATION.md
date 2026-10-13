---
phase: 41-todo-triage-seed-notes
verified: 2026-10-13T18:03:09Z
status: human_needed
score: 21/21 must-haves verified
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
  - .planning/phases/41-todo-triage-seed-notes/41-SECURITY.md
  - .planning/phases/41-todo-triage-seed-notes/41-VALIDATION.md
  - .planning/phases/41-todo-triage-seed-notes/41-check.sh
  - .planning/v2.5-TRIAGE.md
  - src/templates/campaigns/attribution_queue.html
covered_digest: "v3:sha256:2e623eba1e0036f080e624d398c2f085d61224233064e21782842fc2dac72fa7"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 14/14
  gaps_closed:
    - "G-41-2 (41-UAT.md test 2): every review finding the triage note listed under 'Not covered by this note' has an owning phase (Phase 41.1 scope list, or closed as obsolete in its ledger), and STATE.md no longer sends them to the Phase 41 triage"
  gaps_remaining: []
  regressions: []
advisory:
  - finding: "Phase 40's UI design contract and UI review also sent four accessibility items to Phase 41, and they are not in the 41.1 scope list: 40-UI-SPEC.md:334 F6 ('Candidates for Phase 41 triage': the High-band candidate's colour-only cue, the candidate checkbox with no accessible name, the band select that auto-submits with no submit button, btn-sm targets under 44px); 40-UI-REVIEW.md:88 ('noted for Phase 41', btn-sm). They are still present at HEAD: src/templates/campaigns/attribution_queue.html:10 still has onchange=\"this.form.submit()\", and the template has no aria-label."
    category: other
    reason: "The G-41-2 truth and the 41-06 must-haves list the findings to route one by one, and every one of them holds. But the new ROADMAP 41.1 bullet, the inserted-phase note and the triage note say every finding Phases 39, 39.1 and 40 sent to Phase 41's triage is in the list (the debug note's blind_spots line expected this kind of miss). These are UI-contract or UI-review items, not code-review ledger rows, and no todo covers them. To resolve: add them to the 41.1 scope list (41.1 already has 'UI hint: yes'), or record that they are accepted and reword the 'every finding' sentences. Raised as human item 2."
    evidence_status: "grep output only (40-UI-SPEC.md:334, 40-UI-REVIEW.md:88, attribution_queue.html:10); no test, and none of the cited files changed since the previous verification"
human_verification:
  - test: "Read the new **Review findings** block in the ROADMAP Phase 41.1 section and the body of the triage note's 'Not covered by this note' section (.planning/v2.5-TRIAGE.md)."
    expected: "Each finding reads the way its ledger and review state it. The three Phase 40 findings left out the first time (round-1 WR-03, round-1 IN-04, round-2 IN-03) are present. No finding gets a REQ-ID. My non-authoritative check found every bullet matches its review heading (39-REVIEW at bc0e22c and HEAD, 39.1-REVIEW, 40-REVIEW at e129b4f and 269d8c5)."
    why_human: "Deferred <human-check> in 41-06 Task 2 (end-of-phase mode). The checker confirms the set of findings, not that each bullet reads correctly."
  - test: "Decide whether the Phase 40 accessibility items join Phase 41.1: 40-UI-SPEC.md F6 (marked 'Candidates for Phase 41 triage') and 40-UI-REVIEW.md's btn-sm note ('noted for Phase 41'), plus, if you like, the UI review's other two top fixes (unlabelled row controls, the solid red Dismiss button)."
    expected: "Either they are added to the 41.1 scope list, or you accept them as they are. If you accept them, the 41.1 bullet, the inserted-phase note and the triage note should say the list covers code-review findings only, so that 'each review finding Phases 39, 39.1 and 40 had sent to Phase 41's triage' is not an overstatement."
    why_human: "A scope decision of the same kind as G-41-2. It is outside the must-haves the developer listed, so it is not a gap (see advisory)."
  - test: "Confirm the 41-06 commits were made with plain `SKIP=django-test git commit`, not with `gsd_run query commit` (test-tier prohibition 3 in 41-06)."
    expected: "Yes. The three task commits 493cd55, 24db0b7 and c39cecc have exactly the messages the plan specifies and landed normally. Nothing in the phase gate checks how a commit was made."
    why_human: "Test-tier prohibition with no check that enforces it, so the fail-closed rule flags it instead of passing it. The outcome is the same either way."
---

# Phase 41: Todo Triage & Seed Notes Verification Report

**Phase Goal:** Every todo v2.4 carried forward, and backlog Phase 999.1, has a written decision (fix now, drop or park). The fix-now ones are set up as planned and verified work. The Proposal-record seed starts from what TOM Toolkit upstream is actually doing.
**Verified:** 2026-10-13T18:03:09Z
**Status:** human_needed
**Re-verification:** Yes. This run follows gap-closure plan 41-06 for UAT gap G-41-2. The previous report (2026-10-13T04:39:28Z, human_needed, 14/14) is replaced here.

## Goal Achievement

### Observable Truths

Truths 1-14 are the earlier must-haves, re-checked for regressions. Truths 15-20 are the 41-06 must-haves, each checked in full at HEAD `d77b1fe`. Truth 21 is the G-41-2 truth from 41-UAT.md.

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | **SC1:** One triage note gives every pending todo and 999.1 a decision with a reason. Dropped todos are closed, and parked ones keep their reason. | ✓ VERIFIED | The note is now `.planning/v2.5-TRIAGE.md`. `41-check.sh all`: V1 (22 rows), V2, V3, V3p and V10 are OK at its new path. The 22 rows are unchanged; the Task 2 checker compared the note with 54230c9 outside the Not-covered body. |
| 2 | **SC2:** Each fix-now item has its own REQ-ID mapped to an inserted gap-closure phase. | ✓ VERIFIED | V4 and V5s are OK. The Requirements line still reads FIX-01..FIX-15. There is no FIX-16 or higher in ROADMAP or REQUIREMENTS (grep count 0). The only `41.*` phase directory is `41.1-triage-fixes`. Coverage is 42/42. |
| 3 | **SC3:** The seed records who, what and when, and no code changed. | ✓ VERIFIED | V6 is OK. The fidelity check against Slack passed at UAT test 1. |
| 4 | `41-check.sh` implements the V checks, has BASE and DB pins, and exits 0/1/2. | ✓ VERIFIED | `bash 41-check.sh all` printed 12 OK lines and `ALL OK`, exit 0, in 1.2 s. Since 54230c9 its diff is 2 lines added and 2 removed (the path lines only). |
| 5 | The four already-fixed todos are closed, and their BASE content is a byte prefix. | ✓ VERIFIED | V2 is OK. `git diff --name-status 54230c9 HEAD -- .planning/todos` is empty. |
| 6 | The two parked todos have exactly one Triage section each. | ✓ VERIFIED | V3p is OK. Todos are unchanged since 54230c9. |
| 7 | The D-08 debug note is diagnosed with dispositions and fix sketches. | ✓ VERIFIED | V8 and V9 are OK. `.planning/debug` has no changes since 54230c9 apart from the new G-41-2 debug note. |
| 8 | The D-08 approval came before anything downstream was written. | ✓ VERIFIED | V4 and V5s (commit order) are OK. This history is unchanged since the previous run. |
| 9 | The D-07 cancelled-cadence todo exists with the required keys. | ✓ VERIFIED | V8 is OK. |
| 10 | The 13 locked fix-now todos carry FIX-01..13 in order, then FIX-14. | ✓ VERIFIED | V3f and V3 are OK. |
| 11 | Backlog 999.1 is removed from Backlog and cited in 41.1 as FIX-15. | ✓ VERIFIED | V5b is OK. The 41.1 scope note still names 999.1 as FIX-15. |
| 12 | STATE.md has one 41.1 inserted line and the Pending Todos list matches `pending/`. | ✓ VERIFIED | `grep -c '^- Phase 41.1 inserted after Phase 41'` = 1. V5 and V10 are OK. |
| 13 | Nothing outside `.planning/` changed, the evidence files are untracked, and the DB is unchanged. | ✓ VERIFIED | V7 is OK. `git diff --stat 54230c9 HEAD -- . ':!.planning'` is empty. `git status --porcelain` shows only the 5 untracked developer files. |
| 14 | The phase passes its own gate, and VALIDATION is filled. | ✓ VERIFIED | `ALL OK`. 41-VALIDATION.md: `status: validated`, `nyquist_compliant: true`, with a G-41-2 row added at the a39debc re-audit. 41-SECURITY.md: `threats_open: 0`. |
| 15 | **41-06 T1 (decision 1-2):** The 41.1 section lists exactly 23 review findings and has success criterion 5. The Requirements line stays FIX-01..15, with no new REQ-ID, and coverage stays 42/42. | ✓ VERIFIED | The Task 2 automated checker ran at HEAD and printed `OK: 23 findings in the 41.1 scope list, criterion 5, bullet, note, coverage, triage body only`. I read the section (ROADMAP.md lines 426-480): 10 + 6 + 1 + 6 bullets, criterion 5 at line 475, and the coverage line at line 562 says `42/42` plus the scope-list clause. |
| 16 | **41-06 T2 (decision 3):** Round-5 IN-01 (= decisions 40-11 and 40-14) and round-6 IN-02 are `skipped` in the 40 ledger and annotated in STATE.md, citing 261012-g4y (cc3a60e, ef0c58a), with the HEAD evidence checked. | ✓ VERIFIED | Task 3's evidence clause printed `obsolescence evidence: yes`: both commits are ancestors of HEAD, `grep -cE 'logging\|logger\|warn' docs/notebooks/fomo_nb_utils.py` = 0, and no `.py` file under solsys_code or docs has `_ipython_line_magic_names` or `automagic`. The round-5 table IN-01 row and the round-6 table IN-02 row are `skipped` with that citation. STATE.md lines 140 and 143 are annotated. |
| 17 | **41-06 T3 (decision 4):** Every routed ledger row is `deferred` with a Source naming 41.1 and G-41-2. The open counts are correct (39: 0, 39.1: 1). No ledger line still waits for the Phase 41 triage. STATE.md is repointed, and there is one scope-widened line. | ✓ VERIFIED | The Task 3 checker printed `OK: ledgers and STATE.md route every live finding to Phase 41.1 and close the two obsolete ones`. I read the rows: the 39 ledger has 10 `deferred` rows and `open: 0`; the 39.1 ledger has IN-01..06 `deferred` and `open: 1` (WR-01 was accepted at the 39.1 UAT and is outside this gap). In the 40 ledger, main IN-07, round-2 IN-03, round-6 IN-01, round-7 WR-03 and IN-04, and the recovered row in the new closing section are `deferred`. Only the 13 main-table rows match the gate's row pattern. Operator Next Steps (STATE.md lines 235-236) point at 41.1 with G-41-2, and line 191 is the only scope-widened line. |
| 18 | **41-06 T4 (decision 5):** The note is `.planning/v2.5-TRIAGE.md` after a pure R100 rename in its own commit. Live files name only the new path. Frozen Phase 41 records are unchanged. | ✓ VERIFIED | `git log --follow --name-status` shows one line, `R100 .planning/TRIAGE-v2.5.md .planning/v2.5-TRIAGE.md`, in 493cd55 (0 content lines). `grep 'TRIAGE-v2\.5'` over ROADMAP, REQUIREMENTS, STATE and 41-check.sh finds nothing. numstat against 54230c9 is 2/2 for both REQUIREMENTS.md and 41-check.sh. `git diff --name-only 54230c9 24c876f -- <phase dir>` lists only 41-06-PLAN, 41-06-SUMMARY and 41-check.sh. The old name now appears only in frozen records and the G-41-2 debug note, which is expected. |
| 19 | **41-06 T5:** The triage note keeps its 22 rows and the exact `## Not covered by this note` heading. Only that body changed, and it names the routed and closed findings. | ✓ VERIFIED | The Task 2 checker compared the note with `git show 54230c9:.planning/TRIAGE-v2.5.md` outside the body and found it identical, with all 16 required tokens in the body. I read the body: it names Phase 41.1, G-41-2, the 23 findings by group and the two closures. No line starts with `\| ` or `Pending after this phase:`. |
| 20 | **41-06 T6:** The gate stays green, `roadmap validate` reports no warnings, and nothing outside `.planning/` changed. | ✓ VERIFIED | `ALL OK` (exit 0). `roadmap validate` printed `{"warnings": []}`. V7 is OK. |
| 21 | **G-41-2 (41-UAT.md):** Every finding the note listed under 'Not covered' has an owning phase, and the STATE.md pointers no longer point at Phase 41. | ✓ VERIFIED | 23 findings are owned by the 41.1 scope list plus SC5. The 3 obsolete pointers (40-11, 40-14 and round-5 IN-01, which are one finding, and round-6 IN-02) are closed. The old lines 139, 232 and 233 (now 140, 235 and 236): 40-11 is annotated as closed, and both Operator Next Steps lines say Phase 41.1. A wider search turned up items outside this enumerated truth; see the advisory. |

**Score:** 21/21 truths verified (0 present but behavior-unverified)

### Prohibitions (41-06)

| Prohibition | Tier | Disposition | Evidence |
|---|---|---|---|
| No new REQ-ID, disposition row, todo file or second inserted-after line, and 41-check.sh changed only in its two path lines | test | enforced, holds | V1 (22 rows), V4, V5, V10 OK. FIX-1[6-9] count is 0. `.planning/todos` diff is empty. inserted-after count is 1. 41-check.sh numstat is 2/2. |
| No edit to a frozen Phase 41 record, no whole-file Write of ROADMAP, REQUIREMENTS or STATE, and nothing outside `.planning/` | test | enforced, holds | Frozen records are unchanged at 24c876f. ROADMAP, REQUIREMENTS and STATE diffs are scoped (`roadmap validate` clean, REQUIREMENTS 2/2). V7 is OK. 41-VALIDATION.md and 41-SECURITY.md changed later, in the orchestrator's own re-audit commits a39debc and d77b1fe, not in plan 41-06. |
| No `gsd_run query commit`: every commit is `SKIP=django-test git commit` with named paths | test | flagged (no check enforces it). Human item 3 | The three commit messages match the plan's exact `-m` strings. This is not deterministic proof. |

### Advisory (New Scope, Unevidenced)

| # | Finding | Category | Why Advisory |
|---|---------|----------|--------------|
| 1 | Phase 40's UI-SPEC F6 and UI-REVIEW accessibility items were also sent "to Phase 41", are still present at HEAD (`attribution_queue.html:10` auto-submit, no aria-label), and are not in the 41.1 scope list. So the new "every finding Phases 39, 39.1 and 40 sent to Phase 41's triage" sentences overstate. | other | New scope: outside the enumerated G-41-2 truth and the 41-06 must-haves, which all hold. These are UI-contract items, not ledger rows. The evidence is grep only and no test fails. Routed to the developer as human item 2. |

### Required Artifacts

| Artifact | Expected | Status | Details |
|---|---|---|---|
| `.planning/v2.5-TRIAGE.md` | contains `## Not covered by this note` | ✓ VERIFIED | Tracked, pure R100 rename, body rewritten, 22 rows kept |
| `.planning/ROADMAP.md` | contains `**Review findings** (routed here at the Phase 41 UAT` | ✓ VERIFIED | Line 439. 23 bullets and SC5 |
| `40-REVIEW-DISPOSITION.md` | contains `## Routed at the Phase 41 UAT (2026-10-13, gap G-41-2)` | ✓ VERIFIED | Line 170. The recovered round-2 IN-03 row and the round-2 Severity column are present |
| `.planning/STATE.md` | contains `- Phase 41.1 scope widened 2026-10-13` | ✓ VERIFIED | Line 191, once |
| `41-check.sh` | contains `T=.planning/v2.5-TRIAGE.md` | ✓ VERIFIED | Gate green at the new path |
| Earlier artifacts (debug note, todos, seed, REQUIREMENTS FIX section, 41.1 directory) | as in the previous report | ✓ VERIFIED (regression) | Gate V1-V11 OK, no diff in todos, seeds or the D-08 debug note since 54230c9 |

### Key Link Verification

| From | To | Via | Status |
|---|---|---|---|
| ROADMAP 41.1 review-findings list | 39, 39.1 and 40 ledger rows | each row `deferred` with Source naming Phase 41.1 and G-41-2 | ✓ WIRED (Task 3 checker, plus a read of every row) |
| 41-check.sh (T and V5s) | `.planning/v2.5-TRIAGE.md` and the 41.1 Source line | reads the note by path; V5s greps for `v2.5-TRIAGE.md` | ✓ WIRED (`ALL OK`; the 41.1 `**Source**:` line names the new path) |
| Triage note 'Not covered' body | ROADMAP Phase 41.1 section | body says "a scope list in the ROADMAP Phase 41.1 section" | ✓ WIRED |
| Earlier links (note rows ↔ debug note, todo Reasons, FIX lines, STATE pending list) | | V3, V4, V9, V10 | ✓ WIRED (regression) |

### Data-Flow Trace (Level 4)

Not applicable. The phase produces only planning documents.

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|---|---|---|---|
| Phase gate | `bash 41-check.sh all` | 12 OK lines, `ALL OK`, exit 0, 1.2 s | ✓ PASS |
| 41-06 Task 1 verify | extracted `<automated>` block | prints `ALL OK`, then exit 1 | ✓ PASS (environmental) |
| 41-06 Task 2 verify | extracted `<automated>` block | `OK: 23 findings ...`, `OK: task files committed`, exit 0 | ✓ PASS |
| 41-06 Task 3 verify | extracted `<automated>` block | `obsolescence evidence: yes`, `ALL OK`, `OK: ledgers and STATE.md ...`, then exit 1 | ✓ PASS (environmental) |
| Roadmap structure | `roadmap validate` | `{"warnings": []}` | ✓ PASS |

The two "environmental" exits:

- **Task 1:** I ran each clause on its own and every one passes except the frozen-record clause (`git diff --name-only 54230c9`). That clause now also lists 41-VALIDATION.md and 41-SECURITY.md, which the orchestrator re-audited after the plan (a39debc, d77b1fe). Over 54230c9..24c876f, the plan's own range, the clause passes.
- **Task 3:** It fails only on `git status --porcelain`. The only output is the developer's untracked `.planning/phases/39.1-test-suite-speed-up/.gitkeep`, as the orchestrator described.

### Probe Execution

| Probe | Command | Result | Status |
|---|---|---|---|
| `.planning/phases/41-todo-triage-seed-notes/41-check.sh` (declared phase gate) | `bash 41-check.sh all` | exit 0, `ALL OK` | PASS |

No `scripts/*/tests/probe-*.sh` probes are declared.

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|---|---|---|---|---|
| TRIAGE-01 | 41-01..41-06 | Every pending todo and 999.1 gets a disposition with a reason in one note | ✓ SATISFIED | Truths 1, 5-11, 19 |
| TRIAGE-02 | 41-03..41-06 | Fix-now items become REQ-IDs in an inserted gap-closure phase | ✓ SATISFIED | Truths 2, 10-12, 15, 17, 20 |
| TRIAGE-03 | 41-01 | The seed records the upstream Slack thread, with no code change | ✓ SATISFIED (fidelity passed at UAT test 1) | Truth 3 |

There are no orphaned requirements. REQUIREMENTS.md maps only TRIAGE-01..03 to Phase 41 (lines 132-134, all Complete), and each is claimed by a plan. 41-06 added no REQ-ID, as the developer decided.

The CLAUDE.md paired-docs rule is not triggered: this phase changed no module behavior. The 41.1 scope list names the paired notebook or runbook each routed finding would touch, so the rule carries into 41.1.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|---|---|---|---|---|
| `.planning/ROADMAP.md` | 41.1 `**Plans**: TBD` | TBD | ℹ️ Info | The standard GSD value for a phase not yet planned, inside the formal follow-up entry, and V5s requires it. Not a debt marker. |
| `.planning/ROADMAP.md`, `.planning/v2.5-TRIAGE.md` | 151, 154; Not-covered body | "every review finding Phases 39, 39.1 and 40 had sent to Phase 41's triage" | ⚠️ Warning | Overstates by the Phase 40 UI-SPEC F6 and UI-REVIEW items (advisory 1, human item 2). |
| `.planning/STATE.md` | 113, 140, 143 | the original "for Phase 41 triage" wording kept, with an annotation added | ℹ️ Info | Done on purpose (annotate, not rewrite). Each line now ends with its 41.1 routing or its closure. |

No FIXME or XXX markers were found in files this round modified.

### Human Verification Required

#### 1. Scope-list wording (deferred human-check from 41-06 Task 2)

**Test:** Read the `**Review findings**` block in the ROADMAP 41.1 section and the 'Not covered by this note' body of `.planning/v2.5-TRIAGE.md`.
**Expected:** Each bullet reads the way its ledger and review state it. The three Phase 40 findings first left out are present. Nothing gets a REQ-ID. My non-authoritative read found each bullet matches its review heading.
**Why human:** The checker proves which findings are listed, not how each one is worded.

#### 2. Phase 40 accessibility items sent "to Phase 41"

**Test:** Look at `40-UI-SPEC.md:334` (F6, "Candidates for Phase 41 triage"), `40-UI-REVIEW.md` lines 27-35 and 86-88, and `src/templates/campaigns/attribution_queue.html:10`.
**Expected:** Either add them to the 41.1 scope list, or accept them and narrow the "every review finding" sentences in the 41.1 bullet, the inserted-phase note and the triage note to code-review findings.
**Why human:** This is a scope call outside the must-haves you set at UAT.

#### 3. How the 41-06 commits were made

**Test:** Confirm that 493cd55, 24db0b7 and c39cecc were plain `SKIP=django-test git commit` commits.
**Expected:** Yes. The messages match the plan's exact strings.
**Why human:** This is a test-tier prohibition that no check enforces, so the fail-closed rule flags it.

### Gaps Summary

There are no gaps. G-41-2 is closed. Phase 41.1's roadmap entry owns all 23 listed review findings through a scope list and success criterion 5, with no new REQ-ID. Every ledger row that mentioned them now says `deferred` to Phase 41.1 with G-41-2. The two obsolete Phase 40 findings are `skipped`, citing quick task 261012-g4y; the HEAD evidence for that was re-checked. STATE.md is repointed, and the triage note is `.planning/v2.5-TRIAGE.md` after a pure R100 rename, with every live reference following it. The phase gate is green.

I checked these against the files and git history at HEAD, not the SUMMARY: extracted and ran all three task checkers, ran each clause of the failing Task 1 verify on its own, and read the scope list, ledger rows and STATE.md lines myself. All 14 earlier truths still hold.

The status is `human_needed` for three reasons:

- the deferred human-check on the scope-list wording;
- a scope decision on Phase 40 accessibility items that were also sent "to Phase 41" but sit outside the enumerated gap;
- a commit-method prohibition that no check enforces.

---

_Verified: 2026-10-13T18:03:09Z_
_Verifier: Claude (gsd-verifier)_
