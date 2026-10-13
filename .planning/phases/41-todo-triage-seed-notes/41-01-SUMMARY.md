---
phase: 41-todo-triage-seed-notes
plan: 01
subsystem: planning
tags: [triage, todos, seed, validation-script, bash]

requires:
  - phase: 41-todo-triage-seed-notes
    provides: 41-CONTEXT.md decisions D-05, D-11, D-12, D-15 and the five Phase 41 plans (commit bc957ab)
provides:
  - 41-check.sh, the phase's validation script (V1-V11, V3p, V3f, V5s, V5b) with pinned BASE and DB_SHA256
  - four already-fixed todos closed into completed/ with dated Closed sections
  - two parked todos with Triage sections
  - SEED-261007-5pe expected-release and who-is-driving lines
affects: [41-02, 41-03, 41-04, 41-05, 41.1]

actuals:
  tokens: 11000
  tasks: 3
  commits: 3

plan_head_before: bc957ab8dfcb4b33bd31f4f8041ba461036b963c
plan_head_after: 48826f4f639a7b46768cef5823bae8dfc8e5eef5

tech-stack:
  added: []
  patterns:
    - "check script per phase: OK <id> / FAIL <id> <item> <why> lines, exit 0/1/2, BASE read from git"
    - "close a todo with git mv plus an appended Closed section; frontmatter untouched"

key-files:
  created:
    - .planning/phases/41-todo-triage-seed-notes/41-check.sh
  modified:
    - .planning/todos/completed/2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md
    - .planning/todos/completed/2026-10-02-run-pre-executed-demo-notebooks-against-a-scratch-db-copy-ne.md
    - .planning/todos/completed/2026-10-07-isolate-the-campaign-table-query-count-test-from-the-shared.md
    - .planning/todos/completed/2026-09-01-skip-sun-event-computation-for-already-existing-reconciler-n.md
    - .planning/todos/pending/2026-09-01-add-ttl-cache-to-attribution-banner-count.md
    - .planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md
    - .planning/seeds/SEED-261007-5pe-proposal-centric-model-a-fomo-proposal-record-linking-watche.md

key-decisions:
  - "V2 reports at most one problem per todo file, so the red run in Task 1 shows exactly one FAIL line per not-yet-closed file"
  - "Closed sections cite the commit that introduced the fixing symbol: 0e0985d (lru_cache), fe70d1a (LocMemCache), 55e51e8 (setup_scratch_django)"

patterns-established:
  - "Fixture-tested validation: every check was run against a complete synthetic Phase 41 end state in a scratch clone and against about twenty single-fault mutations before the script was committed"

requirements-completed: [TRIAGE-01, TRIAGE-03]

coverage:
  - id: D1
    description: "41-check.sh implements every check in the contract, pins BASE and DB_SHA256, and exits 0/1/2 as specified"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash 41-check.sh V2 (3 FAIL lines in the red run), V7, all (exit 1), V99 (exit 2); fixture clone: all checks OK on a full end state and the expected FAIL on twenty mutations"
        status: pass
    human_judgment: false
  - id: D2
    description: "Four already-fixed todos are in completed/ with one Closed section each naming SPEED-01..04, WARN-05, SPEED-03 and the Phase 35 removal"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash 41-check.sh V2 prints OK V2"
        status: pass
    human_judgment: false
  - id: D3
    description: "The two parked todos stay in pending/ with one Triage section holding Disposition: park, the CONTEXT reason and a Decided line"
    requirement: TRIAGE-01
    verification:
      - kind: other
        ref: "bash 41-check.sh V3p prints OK V3p"
        status: pass
    human_judgment: false
  - id: D4
    description: "SEED-261007-5pe gains the Expected release and Who is driving a proposal model bullets, insert only"
    requirement: TRIAGE-03
    verification:
      - kind: other
        ref: "bash 41-check.sh V6 prints OK V6; git diff --numstat reads 2 0"
        status: pass
    human_judgment: true
    rationale: "Only the developer can compare the two bullets with the Slack thread summary, which the phase cannot read (41-VALIDATION.md manual-only row)"

duration: 9min
completed: 2026-10-12
status: complete
---

# Phase 41 Plan 01: Check Script, Closes, Parks and Seed Lines Summary

**A 40 KB fixture-tested bash check harness for Phase 41 pinned to BASE bc957ab, with four already-fixed todos closed (SPEED-01..04, WARN-05, SPEED-03, Phase 35 obsolescence), two parked, and the two D-15 lines added to SEED-261007-5pe.**

## Performance

- **Duration:** 9 min
- **Started:** 2026-10-13T04:00:00Z
- **Completed:** 2026-10-13T04:09:30Z
- **Tasks:** 3
- **Files modified:** 8 (one new, seven changed or moved)

## Accomplishments

- `41-check.sh` implements V1-V11, V3p, V3f, V5s and V5b to the contract, with `BASE` and `DB_SHA256` as literal lines. It was tested before the first commit against a complete synthetic end state in a scratch clone (all checks `OK`, with two different D-08 outcome mixes) and against about twenty single-fault mutations (each produced the intended `FAIL`).
- Four already-fixed todos moved to `completed/` with a `## Closed (2026-10-12, Phase 41 triage)` section; the V2 fact checks (lru_cache, LocMemCache, setup_scratch_django, `_mint_fields`, `_span_needs_remint`, no `_reconcile_classical_nights` definition) ran first and passed.
- The banner-TTL-cache and doubled-night todos carry a `## Triage (Phase 41)` section with `Disposition: park`, the CONTEXT reason and a `Decided:` line; they are append-only on top of BASE.
- The seed gained `**Expected release:**` and `**Who is driving a proposal model:**` bullets between `**Outcome:**` and `### What this means for the seed`; numstat reads 2 added, 0 removed; `status: dormant` is unchanged.

## Pins and evidence

- `BASE` = `bc957ab8dfcb4b33bd31f4f8041ba461036b963c` (the commit that added the Phase 41 plans).
- `DB_SHA256` = `69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3`, equal to the research value (no re-pin).
- `run_unattended` pid 2776088 (with parents 2776085 and 2776087) was still running when the hash was measured and when the plan finished; the database hash did not change.
- Final check run: `OK V2`, `OK V3p`, `OK V6`, `OK V7`. `bash 41-check.sh all` exits 1 as expected (no triage note, debug note, FIX requirements or Phase 41.1 yet).
- V7 printed no `NOTE` line, so the token scan ran against a literal `LCO_API_KEY` and found it nowhere under `.planning/` or in the git history since BASE.

## Task Commits

1. **Task 1 (tracer): check script and the sun-event cache todo closed** - `89d640d` (docs)
2. **Task 2: three more todos closed, two parked** - `0f22dfc` (docs)
3. **Task 3: seed lines** - `48826f4` (docs)

Closed sections cite: `0e0985d` (SPEED-01, `lru_cache(maxsize=4096)`), `55e51e8` (WARN-05, `setup_scratch_django`), `fe70d1a` (SPEED-03, `LocMemCache`). The skip-sun-event todo cites no hash.

## Files Created/Modified

- `.planning/phases/41-todo-triage-seed-notes/41-check.sh` - the phase's validation script
- four files under `.planning/todos/completed/` (moved from `pending/`, Closed section appended)
- two files under `.planning/todos/pending/` (Triage section appended)
- the SEED-261007-5pe file (two bullets inserted)

## Decisions Made

- V2 stops at the first problem per file so each unclosed todo yields one `FAIL V2` line, which the Task 1 verify counts.
- For a todo marked closed or dropped in the triage note that is not in the locked four, V2 requires a `Closed: ` line (closed) or `Dropped:` line (dropped) in its Closed section, since the contract names no token for those.

## Deviations from Plan

None - plan executed exactly as written. (One slip fixed before the first run: a `local` declaration in `closed_file_check` read a variable declared in the same statement, which `set -u` rejected; no commit was affected.)

## Issues Encountered

None. The commit helper was not used; each commit was a plain `SKIP=django-test git commit` of named paths, and the hooks that run on `.planning/` files passed.

## Known Stubs

None.

## Threat Flags

None. The plan touched only `.planning/` files; V7 confirmed nothing outside `.planning/` changed, the two evidence JSON files are untracked and in no commit, and the database hash is unchanged.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

Ready for 41-02 (the D-08 investigation). The seed bullets await the developer's read against the Slack thread summary (end-of-phase human check).

---
*Phase: 41-todo-triage-seed-notes*
*Completed: 2026-10-12*

## Self-Check: PASSED
