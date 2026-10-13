---
phase: "41"
slug: "todo-triage-seed-notes"
# status lifecycle: draft (seeded by plan-phase) → validated (set by validate-phase §6)
# audit-milestone §5.5 distinguishes NOT-VALIDATED (draft) from PARTIAL (validated + nyquist_compliant: false) (#2117)
status: validated
nyquist_compliant: true
wave_0_complete: true
created: "2026-10-12"
---

# Phase 41 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Source: `41-RESEARCH.md` § Validation Architecture (checks V1–V11). This phase changes no code, so
> every check is a deterministic script over planning files and git state; `python manage.py test`
> is deliberately not part of it.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | bash + `python3 -I` (stdlib only) + `gsd_run` verbs; no pytest (CLAUDE.md forbids reintroducing it), no Django import (would trigger the SPICE kernel download) |
| **Config file** | none — Wave 0 writes `.planning/phases/41-todo-triage-seed-notes/41-check.sh` |
| **Quick run command** | `bash .planning/phases/41-todo-triage-seed-notes/41-check.sh <V-number>` |
| **Full suite command** | `bash .planning/phases/41-todo-triage-seed-notes/41-check.sh all` |
| **Estimated runtime** | ~2 seconds |

`gsd_run` inside the script must use the absolute node path:
`gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }`

---

## Sampling Rate

- **After every task commit:** run the V-checks for the artifacts that task touched (e.g. the seed task runs V6 and V7).
- **After every plan wave:** run every check that can pass by then --
  Wave 1 (41-01): V2, V3p, V6, V7 · Wave 2 (41-02 and 41-03): V3f, V7, V8 · Wave 3 (41-04): V1, V2, V3, V8, V9, V10, V11 · Wave 4 (41-05): V4, V5, V5b, then all. · Wave 5 (41-06, gap closure G-41-2): all after every task, plus each task's own checker. · Wave 6 (41-07, gap closure G-41-5): all after every task, plus each task's own checker.
- **Before `/gsd-verify-work`:** `41-check.sh all` fully green.
- **Max feedback latency:** 5 seconds.

---

## Per-Task Verification Map

The Tasks column names the plan tasks that run each check (plan-task, for example 41-05-T3 is plan 41-05, task 3).

| Check | Tasks | Requirement | Behavior verified | Test Type | Automated Command | File Exists | Status |
|-------|-------|-------------|-------------------|-----------|-------------------|-------------|--------|
| V1 | 41-04-T1, 41-04-T2, 41-05-T3 | TRIAGE-01 | Every todo (20 baseline + the D-07 todo) and Phase 999.1 has exactly one triage-note row with a valid disposition | script | `41-check.sh V1` | ✅ | ✅ green |
| V2 | 41-01-T1, 41-01-T2, 41-04-T2, 41-05-T3 | TRIAGE-01 | Closed/dropped files are in `completed/`, gone from `pending/`, and carry `## Closed (` | script | `41-check.sh V2` | ✅ | ✅ green |
| V3 | 41-04-T2, 41-05-T3 (V3p: 41-01-T2, 41-03-T3; V3f: 41-03-T1..T3, 41-04-T1) | TRIAGE-01, TRIAGE-02 | Fix-now and parked files stay in `pending/` with `## Triage (Phase 41)` and a `Disposition:` line; fix-now files name their FIX id | script | `41-check.sh V3` | ✅ | ✅ green |
| V4 | 41-05-T1, 41-05-T3 | TRIAGE-02 | `### Triage fixes (FIX)` section, one line per fix-now id, matching traceability rows, coverage total raised | script | `41-check.sh V4` | ✅ | ✅ green |
| V5 | 41-05-T2, 41-05-T3 (V5s: 41-05-T1) | TRIAGE-02 | Phase 41.1 exists exactly once (no 41.2), placeholders replaced, FIX ids and `TRIAGE-v2.5.md` in its entry, checklist + progress row present, `roadmap validate` clean, STATE.md roadmap-evolution line | script | `41-check.sh V5` | ✅ | ✅ green |
| V5b | 41-05-T2, 41-05-T3 | TRIAGE-01 | Backlog 999.1 handled to match its disposition (moved into 41.1 / removed / left with a parked note) | script | `41-check.sh V5b` | ✅ | ✅ green |
| V6 | 41-01-T3, 41-05-T3 | TRIAGE-03 | Seed carries the "Expected release" and "driving a proposal model" lines, insert-only, still `status: dormant` | script | `41-check.sh V6` | ✅ | ✅ green |
| V7 | every task with an automated verify | all | Nothing outside `.planning/` changed or committed; evidence JSON files untracked and never committed; dev database sha256 unchanged, no journal/WAL | script | `41-check.sh V7` | ✅ | ✅ green |
| V8 | 41-02-T2, 41-04-T1, 41-05-T3 | TRIAGE-01 (D-08) | Debug note exists, `status: diagnosed`, `files_changed: []`, three `disposition_*` keys, committed no later than the triage note | script | `41-check.sh V8` | ✅ | ✅ green |
| V9 | 41-04-T1, 41-05-T3 | TRIAGE-01 | The three D-08 dispositions in the triage note equal the debug note's | script | `41-check.sh V9` | ✅ | ✅ green |
| V10 | 41-04-T2, 41-05-T3 | TRIAGE-01 | `list-todos` count equals 20 + 1 − closed − dropped | script | `41-check.sh V10` | ✅ | ✅ green |
| V11 | 41-04-T1, 41-05-T3 | TRIAGE-01 | Triage note states the D-03 single-phase decision and the four labels | script | `41-check.sh V11` | ✅ | ✅ green |
| G-41-2 | 41-06-T1, 41-06-T2, 41-06-T3 | TRIAGE-01, TRIAGE-02 | Gap closure (UAT test 2): triage note renamed to `.planning/v2.5-TRIAGE.md` as a pure R100 rename with live references repointed; ROADMAP Phase 41.1 lists the 23 routed review findings with success criterion 5 and no new REQ-ID; the 39, 39.1 and 40 ledger rows are `deferred` to 41.1 (two obsolete Phase 40 findings `skipped` citing 261012-g4y); STATE.md repointed | script | each 41-06 task `<automated>` block (runs `41-check.sh all` plus the plan's inline checker) | ✅ | ✅ green |
| G-41-5 | 41-07-T1, 41-07-T2 | TRIAGE-01, TRIAGE-02 | Gap closure (UAT test 5): the four Phase 40 UI items (40-UI-SPEC.md F6 and 40-UI-REVIEW.md) join the ROADMAP Phase 41.1 scope list as their own group (27 entries), success criterion 5 and the Review findings header widened, the 40-UI-SPEC.md F6 row and the 40-UI-REVIEW.md btn-sm note point at 41.1, the 41.1 bullet, inserted-phase note, coverage line, triage note and STATE.md name the UI items; no REQ-ID; Task 1 wording `<human-check>` approved by the developer at the tracer checkpoint | script | each 41-07 task `<automated>` block (runs `41-check.sh all`, `roadmap validate` and the plan's inline checker, which re-runs both 41-06 checkers) | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

Each check prints nothing (or `OK Vn`) on success; any `FAIL Vn ...` line or non-zero exit is the failure signal.

---

## Wave 0 Requirements

- [x] `.planning/phases/41-todo-triage-seed-notes/41-check.sh` — V1–V11 (exact commands and failure signals in `41-RESEARCH.md` § Validation Architecture), started red; pins `BASE` to the commit before Phase 41's first plan commit and records the dev-database sha256 baseline for V7.
- [x] No framework install, no fixtures, nothing under `solsys_code/tests/`.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| The D-08 dispositions (cancelled cadence, failed-or-aborted window, backlog 999.1) are the right calls | TRIAGE-01 | A judgement on evidence, not a mechanical property; CONTEXT leaves confirmation to the developer | Read `.planning/debug/<slug>.md` Resolution section and approve or amend before the triage note is written |
| SEED-261007-5pe wording matches what TOM Toolkit upstream said | TRIAGE-03 | Source is a Slack thread the phase cannot read | Developer reads the two added seed lines against the thread |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 5s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-10-13 (validate-phase State B, orchestrator-side: 12/12 checks green on `41-check.sh all`, 13/13 automated tasks + one blocking-human checkpoint covered by Manual-Only row 1, `check verify-failure-directions 41` ok 0 blockers, full gate 3.5 s); re-audited 2026-10-13 (State A, orchestrator-side) after gap-closure plan 41-06: 41-06-T1..T3 automated blocks re-run green on 24c876f (Task 3's final `git status --porcelain` clause reports only the developer's untracked `.planning/phases/39.1-test-suite-speed-up/.gitkeep`, not a task file), `41-check.sh all` ALL OK, 0 gaps; re-audited 2026-10-13 (State A, orchestrator-side) after gap-closure plan 41-07: 41-07-T1 and T2 automated blocks re-run on 99c4900 -- `41-check.sh all` ALL OK, every content clause and both 41-06 checkers OK; the one red clause, "docs(41-07) commits touch only the plan files", counts the SUMMARY and completion commits (bbe1cf5 41-07-SUMMARY.md, 99c4900 state.json) as well as the two task commits, and with those two closing commits left out both blocks print OK (the clause is defined for the task commits, see 41-07-SUMMARY.md "Note for re-verification"); 0 gaps

## Validation Audit 2026-10-13

| Metric | Count |
|---|---|
| Gaps found | 0 |
| Resolved | 0 |
| Escalated | 0 |
| Checks green | 12 |
| Manual-only | 2 |

## Validation Audit 2026-10-13

| Metric | Count |
|---|---|
| Gaps found | 0 |
| Resolved | 0 |
| Escalated | 0 |
| Checks green | 13 |
| Manual-only | 2 |

## Validation Audit 2026-10-13

| Metric | Count |
|---|---|
| Gaps found | 0 |
| Resolved | 0 |
| Escalated | 0 |
| Checks green | 14 |
| Manual-only | 2 |
