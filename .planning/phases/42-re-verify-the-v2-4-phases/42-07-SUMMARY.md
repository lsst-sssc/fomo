---
phase: 42-re-verify-the-v2-4-phases
plan: 07
subsystem: testing
tags: [reverification, milestone-record, v2.4, reverify-03, planning-only]
status: complete

requires:
  - phase: 42-re-verify-the-v2-4-phases
    provides: plans 42-02 to 42-06's five refreshed reports and ledger sections
  - phase: 42.1-re-verification-fixes
    provides: FIX-16 to FIX-19 (landed code, and the five re-runs at its code head 0d8fa71b)
provides:
  - the D-16 re-verification table, the recorded-gap bullets and the open-item bullet in the v2.4 entry of MILESTONES.md
  - one dated postscript in v2.4-MILESTONE-AUDIT.md
  - REVERIFY-01..03 Complete
  - the ledger's Final section (final head, both suites at HEAD, status sweep, milestones_written)
affects: [phase-42-verification, v2.5-milestone-close]

actuals:
  tokens: 14000   # chars/4 over the planning files this plan changed (MILESTONES.md, audit, REQUIREMENTS.md, ledger)
  tasks: 2
  commits: 2
plan_head_before: 81009c4c586be07259b95b71c5cd90402817a83b
plan_head_after: 175738f1

tech-stack:
  added: []
  patterns:
    - "milestone record written last, after every re-run and Phase 42.1 landed, and checked by script (42-check.sh V7, V9, V3, V11)"

key-files:
  created:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-07-SUMMARY.md
  modified:
    - .planning/MILESTONES.md
    - .planning/milestones/v2.4-MILESTONE-AUDIT.md
    - .planning/REQUIREMENTS.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
    - .planning/STATE.md
    - .planning/ROADMAP.md

key-decisions:
  - "Phase 42.1 landed first (FIX-16, FIX-17, FIX-18, FIX-19 all Complete), so the D-15 gate was met and the record was written against the final code"
  - "Code changed since BASE (28 files from Phase 42.1), so D-11 required both suites at HEAD: unit 2708 tests OK, functional 15 tests OK"
  - "Recorded-gap bullets show both dates: the original Phase 42 decision and the 2026-12-19 confirmation in the 42.1 re-run, since the reports' decided_at is the later date"

requirements-completed: [REVERIFY-01, REVERIFY-02, REVERIFY-03]

coverage:
  - id: D1
    description: "D-15 gate and D-11 suites: no report stale, every trigger sha's code equals HEAD, both suites re-run at HEAD"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V7"
        status: pass
      - kind: other
        ref: "python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel (Ran 2708 tests, OK, exit 0) and python manage.py test --tag functional (Ran 15 tests, OK, exit 0)"
        status: pass
    human_judgment: false
  - id: D2
    description: "The D-16 table, recorded-gap and open-item bullets in the v2.4 entry of MILESTONES.md"
    requirement: REVERIFY-03
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V9"
        status: pass
    human_judgment: false
  - id: D3
    description: "The audit postscript, the REVERIFY flips and the D-04 proof across the phase"
    requirement: REVERIFY-02
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh all V7 V9 V11 (ALL OK)"
        status: pass
    human_judgment: false
---

# Phase 42 Plan 07: the v2.4 milestone record Summary

**The v2.4 entry of MILESTONES.md no longer rests on a stale-reports override: it holds a five-row re-verification table (34, 35, 36, 37, 37.1), three recorded gaps and one open human item, written after Phase 42.1 landed and both suites passed at HEAD.**

## Performance

- Tasks: 2 of 2; files changed: 4 planning files plus this summary and the state files
- Phase 42.1 ran first: FIX-16, FIX-17, FIX-18 and FIX-19 all read Complete; the five reports were re-run at its code head `0d8fa71b`, and nothing outside `.planning/` differs between that head and the HEAD this plan ran at (`81009c4c`)

## Accomplishments

- D-15 gate met: `roadmap.get-phase 42.1` found, checked off `[x]`, FIX-16..19 Complete; `42-check.sh V7` printed `OK V7`.
- D-11: code had changed since BASE (28 files outside `.planning/`), so both suites were run at HEAD: the unit suite `Ran 2708 tests in 17.475s`, OK, exit 0; the functional suite `Ran 15 tests in 11.878s`, OK, exit 0. Logs in `$HOME/tmp/phase42/logs/final-unit.log` and `final-functional.log`.
- Status sweep at HEAD: phase 34: gaps_found; phase 35: passed; phase 36: passed; phase 37: gaps_found; phase 37.1: gaps_found.
- Replaced the stale-reports bullet with a dated lead sentence, the D-16 table, three `Recorded gap` bullets (Phases 34, 37, 37.1) and one `Open human item` bullet (Phase 34, the live narrowing watch).
- Added the one postscript line to the audit; ticked REVERIFY-01..03 and dated the requirements footer; filled the ledger's `## Final` section.

## The table as written

| Phase | Re-verified (date, HEAD sha) | Status | Score | Gaps |
|-------|------------------------------|--------|-------|------|
| 34 | 2026-12-18, 0d8fa71b | gaps_found | 91/94 (12 superseded) | recorded: notebook wording; open human item: live narrowing watch |
| 35 | 2026-12-19, 0d8fa71b | passed | 247/247 (6 superseded) | none |
| 36 | 2026-12-19, 0d8fa71b | passed | 86/86 (1 superseded) | fixed in 42.1: FIX-16, FIX-17 |
| 37 | 2026-12-19, 0d8fa71b | gaps_found | 94/95 (6 superseded) | fixed in 42.1: FIX-18, FIX-19; recorded: part-observed `[o]` night claims no night |
| 37.1 | 2026-12-19, 0d8fa71b | gaps_found | 176/177 (16 superseded) | recorded: real LCO request id in an example log line |

The full table, with the superseded-truth cells, is in `.planning/MILESTONES.md`.

## Task Commits

1. Task 1 (tracer): the D-15 gate, both suites at HEAD, the D-16 table and the ledger's Final section -- `30e925ec`
2. Task 2: the audit postscript, REVERIFY-01..03 flips, `milestones_written` -- `175738f1`

## Deviations from Plan

None - plan executed exactly as written. One choice worth naming: each recorded-gap bullet reads `(decided <first date>, confirmed 2026-12-19; see the report)` instead of the plan's `(decided <date>; ...)`, because each report's `decided_at` is the 42.1 re-run's confirmation date while the developer first decided at the Phase 42 checkpoint (2026-12-16 or 2026-12-17).

## Issues Encountered

None. The tracer's `<verify>` and the plan-level `42-check.sh all V7 V9 V11` both passed.

## Known Stubs

None. This plan changed planning files only.

## Threat Flags

None. No code, endpoint or schema was touched.

## Next Phase Readiness

All seven Phase 42 plans have a summary; the phase is ready for verification. The open items that remain are the Phase 34 forward watch (record 4463881's `[O]` step can be read after 2026-12-24) and the advisories listed in the ledger's Phase 36 and Phase 37 re-run sections, none of which is a gap.

## Self-Check: PASSED

- `30e925ec` and `175738f1` are ancestors of HEAD.
- `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh all V7 V9 V11` printed `ALL OK`, `OK V7`, `OK V9`, `OK V11`.
