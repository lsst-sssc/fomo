---
phase: 41-todo-triage-seed-notes
plan: 05
subsystem: planning
tags: [triage, requirements, roadmap, phase-insert, validation]
status: complete

requires:
  - phase: 41-todo-triage-seed-notes
    provides: the triage note TRIAGE-v2.5.md with 15 fix-now rows and the approved D-08 dispositions (41-04)
provides:
  - FIX-01..FIX-15 requirements, traceability rows and coverage 42 in REQUIREMENTS.md
  - Phase 41.1 (Triage Fixes) inserted once and its ROADMAP entry finished by hand
  - backlog Phase 999.1 moved out of the Backlog section into 41.1 as FIX-15
  - the 41.1 Roadmap Evolution line and a refreshed Pending Todos list in STATE.md
  - a green 41-check.sh all and a filled 41-VALIDATION.md map
affects: [41.1, 42]

actuals:
  tokens: 22000
  tasks: 3
  commits: 3

plan_head_before: 1a65bfcbcaf1606deea305950b627764a3a240ed
plan_head_after: def36000a19a8330b706f8c61a003c05a54badd7

key-files:
  created:
    - .planning/phases/41.1-triage-fixes/.gitkeep
  modified:
    - .planning/REQUIREMENTS.md
    - .planning/ROADMAP.md
    - .planning/STATE.md
    - .planning/state.json
    - .planning/phases/41-todo-triage-seed-notes/41-VALIDATION.md

key-decisions:
  - "N = 15: FIX-01..FIX-13 follow 41-CONTEXT's table, FIX-14 is the cancelled-cadence stage rule, FIX-15 is backlog 999.1 (the [o] part-observed marker)"
  - "Backlog 999.1 is fix now: its block is removed from ROADMAP Backlog and cited in the 41.1 scope note and the FIX-15 line"

requirements-completed: [TRIAGE-02, TRIAGE-01]

duration: 15 min
completed: 2026-10-13
---

# Phase 41 Plan 05: FIX requirements, Phase 41.1 insertion and the phase gate Summary

**FIX-01..FIX-15 are requirements mapped to a once-inserted, hand-finished Phase 41.1 (Triage Fixes), backlog 999.1 moved into it as FIX-15, and `41-check.sh all` prints `ALL OK`.**

## What was done

- **N and the ids:** N = 15, FIX-01..FIX-15 (no gap, ascending). REQUIREMENTS.md gained the `### Triage fixes (FIX)` section
  between the TRIAGE and v2 sections, 15 traceability rows between TRIAGE-03 and REVERIFY-01, coverage 42 total with
  `Phase 41.1: 15`, a rewritten closing TRIAGE-02 paragraph and footer.
- **The insert:** `gsd_run roadmap get-phase 41.1` reported not found and `phase next-decimal 41` reported `next: 41.1`,
  `existing: []`, so `gsd_run phase insert 41 "Triage Fixes"` ran once. It wrote the directory
  `.planning/phases/41.1-triage-fixes/` with `.gitkeep`, the placeholder section in ROADMAP.md and `.planning/state.json`
  (an `updated_at` change only). Nothing else. No 41.2.
- **Entry finished by hand:** Goal, Depends on, Requirements (all 15 ids), Source (the triage note), a scope note stating
  D-03 (one phase, plans grouped by module, no 41.2), the 999.1 bullet with the `[o]` preference, four Success Criteria,
  `**Plans**: TBD`, `**UI hint**: yes`.
- **Other roadmap places:** checklist bullet, progress row (`0/TBD | Not started`), Execution Order
  `... → 41 → 41.1 (inserted) → 42`, and the coverage line (`42/42`, `FIX-01..FIX-15 → 41.1`, the "inserted only if"
  sentence removed). `gsd_run roadmap validate` prints `{"warnings": []}`.
- **Backlog 999.1: fix now (FIX-15).** The `### Phase 999.1` block is removed and `## Backlog` stays empty.
- **STATE.md:** `state.add-roadmap-evolution` answered `added: true`. Pending Todos replaced with the
  `pending_todos_markdown` string (16 files, matching `pending/`), the resolved TRIAGE-03 blocker line removed,
  `current_phase` untouched, no `state.patch`.
- **Gate:** `bash 41-check.sh all` printed `OK V1` through `OK V11` (with V5b) and `ALL OK`, exit 0.
  41-VALIDATION.md has the Tasks column, 12 rows at File Exists `✅` / Status `✅ green`, the four-wave line and both
  Wave 0 boxes ticked; frontmatter `status` and `nyquist_compliant` left for validate-phase.

## Commits

- `f1faefa` docs(41-05): add FIX-01..FIX-15 and insert Phase 41.1 (Triage Fixes)
- `ca99838` docs(41-05): finish the Phase 41.1 roadmap places, settle backlog 999.1, record the insertion in STATE.md
- `def3600` docs(41-05): phase 41 gate green, validation map filled

## Deviations from Plan

None - plan executed exactly as written. The `TRIAGE-03` traceability row already read `Complete` (not `Pending`); the FIX
rows were inserted after it as specified. The ROADMAP line 153 paragraph ("An inserted phase follows Phase 41 ... expected
41.1") and the Phase 41 entry's wording about the inserted phase were left as they are, per the plan's stale-wording note.

## Known Stubs

None.

## Threat Flags

None. Only `.planning/` files changed; no evidence file, `agent-history.json` or the 39.1 `.gitkeep` was staged.

## Next

Phase 41.1 is ready for `/gsd-discuss-phase 41.1` once Phase 41 is verified.

## Self-Check: PASSED

- `.planning/phases/41.1-triage-fixes/.gitkeep` is tracked; `f1faefa`, `ca99838`, `def3600` are ancestors of HEAD.
