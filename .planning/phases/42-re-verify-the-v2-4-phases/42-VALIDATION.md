---
phase: "42"
slug: "re-verify-the-v2-4-phases"
# status lifecycle: draft (seeded by plan-phase) → validated (set by validate-phase §6)
# audit-milestone §5.5 distinguishes NOT-VALIDATED (draft) from PARTIAL (validated + nyquist_compliant: false) (#2117)
status: validated
nyquist_compliant: true
wave_0_complete: true
created: "2026-10-16"
---

# Phase 42 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Django test runner (`python manage.py test`, Python 3.11) for the suite; `.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh` (bash plus `python3 -I`, written in 42-01) for every planning-artifact check |
| **Config file** | `pyproject.toml` (`[tool.coverage.run]`), `src/fomo/settings.py` test block; the check script's pins (BASE, phase map) at its top |
| **Quick run command** | `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh all` (V1 V3 V5 V6; a few seconds) |
| **Full suite command** | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` and `python manage.py test --tag functional` (run once at BASE in 42-01, again in 42-07 only if code changed since BASE, D-11) |
| **Estimated runtime** | check script: under 10 seconds per call; suite: about 90 seconds (2649 unit tests about 54 s, 15 functional about 31 s at research time) |

---

## Sampling Rate

- **After every task commit:** the task's own `42-check.sh` ids (V0-V11) plus `V3 V5 V6` -- archive unchanged, no leak, nothing outside `.planning/` changed
- **After every plan wave:** `42-check.sh V4 <N> post V10 <N>` for the phase just re-run; `V7` once all five are done
- **Before `/gsd-verify-work`:** `42-check.sh all V7 V9 V11` prints `ALL OK`; the suite is green at the final HEAD (42-BASELINE.md, or the 42-07 re-run when code changed)
- **Max feedback latency:** under 10 seconds for every check; about 90 seconds for the two suite runs in 42-01 Task 3 (and 42-07 Task 1 only if 42.1 changed code)

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 42-01-01 | 01 | 1 | REVERIFY-01 | T-42-01, T-42-02 | archived text hashed; Phase 34 packet cut by script | tracer / script | `42-check.sh V0 V2 34 V3 V6` + tracer log | ✅ (created by this task) | ✅ green |
| 42-01-02 | 01 | 1 | REVERIFY-01 | T-42-02 | four packets byte-equal to the archived roadmap; brief states D-01..D-09, D-13, D-14 | script + grep | `42-check.sh V2 35 V2 36 V2 37 V2 37.1 V3 V6` + brief term loop | ✅ (after 42-01-01) | ✅ green |
| 42-01-03 | 01 | 1 | REVERIFY-01 | T-42-03 | suite at BASE (D-11); checks discriminate | suite + script | `42-check.sh all V0`; `! 42-check.sh V4 34 pre / V7 / V8 / V9 / V10 34 / V11` | ✅ | ✅ green |
| 42-02-01 | 02 | 2 | REVERIFY-01 | T-42-04 | Phase 34 packet leads; pre-flight | tracer / script | `42-check.sh V0 34 V1 V2 34 V3 V6` + lead terms | ✅ | ✅ green |
| 42-02-02 | 02 | 2 | REVERIFY-01, REVERIFY-02 | T-42-04..T-42-07 | orchestrator dispatch; report checked before the developer sees it | checkpoint (blocking-human) | `42-check.sh V4 34 pre V3 V5 V6` (orchestrator-run) | ✅ | ✅ green |
| 42-02-03 | 02 | 2 | REVERIFY-01, REVERIFY-02 | T-42-07 | dispositions recorded; FIX/42.1 only when fix-now | script | `42-check.sh V4 34 post V10 34 V3 V5 V6` + `roadmap validate` | ✅ | ✅ green |
| 42-03-01 | 03 | 3 | REVERIFY-01 | T-42-08 | D-17 on a stamped read-only snapshot; Phase 35 packet | tracer / script | `42-check.sh V0 35 V1 V2 35 V3 V6 V10 34` + D-17 line regex + snapshot dir gone | ✅ | ✅ green |
| 42-03-02 | 03 | 3 | REVERIFY-01, REVERIFY-02 | T-42-09..T-42-11 | orchestrator dispatch; report checked | checkpoint (blocking-human) | `42-check.sh V4 35 pre V3 V5 V6` (orchestrator-run) | ✅ | ✅ green |
| 42-03-03 | 03 | 3 | REVERIFY-01, REVERIFY-02 | T-42-11 | dispositions, d17_check, todo Checked line | script | `42-check.sh V4 35 post V10 35 V8 V3 V5 V6` + `roadmap validate` | ✅ | ✅ green |
| 42-04-01 | 04 | 4 | REVERIFY-01 | T-42-12 | WR-22 premise at HEAD; hung-tick lead | tracer / script | `42-check.sh V0 36 V1 V2 36 V3 V6 V10 35` + file:line greps | ✅ | ✅ green |
| 42-04-02 | 04 | 4 | REVERIFY-01, REVERIFY-02 | T-42-12..T-42-15 | no cron, heartbeat or run_unattended touched; report checked | checkpoint (blocking-human) | `42-check.sh V4 36 pre V3 V5 V6` (orchestrator-run) | ✅ | ✅ green |
| 42-04-03 | 04 | 4 | REVERIFY-01, REVERIFY-02 | T-42-15 | dispositions; WR-22 override survives | script | `42-check.sh V4 36 post V10 36 V3 V5 V6` + override greps | ✅ | ✅ green |
| 42-05-01 | 05 | 5 | REVERIFY-01 | T-42-16 | GAPB-01 leads from 41.1's notes | tracer / script | `42-check.sh V0 37 V1 V2 37 V3 V6 V10 36` + lead terms | ✅ | ✅ green |
| 42-05-02 | 05 | 5 | REVERIFY-01, REVERIFY-02 | T-42-16..T-42-19 | snapshot-only GAPB-01 read; report checked | checkpoint (blocking-human) | `42-check.sh V4 37 pre V3 V5 V6` (orchestrator-run) | ✅ | ✅ green |
| 42-05-03 | 05 | 5 | REVERIFY-01, REVERIFY-02 | T-42-19 | dispositions recorded | script | `42-check.sh V4 37 post V10 37 V3 V5 V6` + `roadmap validate` | ✅ | ✅ green |
| 42-06-01 | 06 | 6 | REVERIFY-01 | T-42-20 | Phase 37.1 packet leads | tracer / script | `42-check.sh V0 37.1 V1 V2 37.1 V3 V6 V10 37` + lead terms | ✅ | ✅ green |
| 42-06-02 | 06 | 6 | REVERIFY-01, REVERIFY-02 | T-42-20..T-42-23 | no live backfill; report checked | checkpoint (blocking-human) | `42-check.sh V4 37.1 pre V3 V5 V6` (orchestrator-run) | ✅ | ✅ green |
| 42-06-03 | 06 | 6 | REVERIFY-01, REVERIFY-02 | T-42-23 | dispositions; 42-07 next or 42.1 first | script | `42-check.sh V4 37.1 post V10 37.1 V3 V5 V6` + `roadmap validate` | ✅ | ✅ green |
| 42-07-01 | 07 | 7 | REVERIFY-01, REVERIFY-02, REVERIFY-03 | T-42-24, T-42-26 | record written only after 42.1 and with no stale report | tracer / script | `42-check.sh V7 V9 V3 V5 V6` + ledger Final keys | ✅ | ✅ green |
| 42-07-02 | 07 | 7 | REVERIFY-03 | T-42-25 | one audit line; requirements flipped | script | `42-check.sh all V7 V9 V11` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh` — checks V0-V11 (42-01 Tasks 1 and 3)
- [x] `.planning/phases/42-re-verify-the-v2-4-phases/42-D04-MANIFEST.sha256` — the D-04 baseline (42-01 Task 1)
- [x] `42-DISPATCH-34.md`, `-35`, `-36`, `-37`, `-37.1` — script-cut verifier prompts (42-01 Tasks 1 and 2)
- [x] `42-VERIFIER-BRIEF.md` — the shared verifier rules (42-01 Task 2)
- [x] `42-BASELINE.md` and `42-REVERIFY-LEDGER.md` — the D-11 run and the decision record (42-01 Task 3)

No test framework install and no new test file: the phase writes no application code (42.1, if inserted, plans its own tests).

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Dispatching `gsd-verifier` for each archived phase | REVERIFY-01 | `gsd-executor` has no Agent tool; the orchestrating session dispatches (Task 2 of 42-02..42-06) | follow the plan's ORCHESTRATOR steps; then `42-check.sh V4 <N> pre V3 V5 V6` |
| Deciding each gap fix-now or recorded, each human item, each contested supersession | REVERIFY-02 | a developer decision under D-13/D-14 at a `blocking-human` checkpoint | present verdict, superseded list, gaps with proposed dispositions, human items; record the reply verbatim (V10) |
| Inserting Phase 42.1 at the first fix-now gap | REVERIFY-02 | a `/gsd-phase --insert` run by the orchestrator (D-15) | `/gsd-phase --insert 42 "Re-verification Fixes"`; Task 3 finishes the entry; `gsd_run roadmap validate` |
| Reviewing the verifier's `### Commands run` for D-06/D-08 compliance | REVERIFY-01 | no git-visible trace of a database read or a portal GET (the database is gitignored, the cron writes it) | read the section at each checkpoint: only `manage.py test`, snapshot reads with times, at most five GETs |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies (the five checkpoint tasks are manual-only above, each with an orchestrator-run check)
- [x] Sampling continuity: no 3 consecutive tasks without automated verify (each checkpoint sits between two automated tasks)
- [x] Wave 0 covers all MISSING references (42-01 creates the check script and every artifact the later plans call)
- [x] No watch-mode flags
- [x] Feedback latency: under 10 s for every check; the two suite runs (about 90 s) happen once at BASE and again only if code moved
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** validated 2026-12-19 (execute-phase verify:post audit). All 20 tasks are green. Evidence at HEAD 66b0f165: `42-check.sh all V7 V8 V9 V11`, `V10` and `V4 <N> post` for all five phases print only OK lines and `ALL OK`; `check verify-failure-directions 42` reports 0 blockers and 0 warnings over 15 commands. The point-in-time checks (`V0`, `V2`, `V4 <N> pre`) describe the state before each re-run and rest on the passing self-check each plan summary records; the five checkpoint tasks stay manual-only, as listed above.

## Validation Audit 2026-12-20

| Metric | Count |
|---|---|
| Gaps found | 0 |
| Resolved | 0 |
| Escalated | 0 |
