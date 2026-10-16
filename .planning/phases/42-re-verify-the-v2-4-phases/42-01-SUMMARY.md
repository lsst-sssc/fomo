---
phase: 42-re-verify-the-v2-4-phases
plan: 01
subsystem: testing
tags: [reverification, verification-baseline, dispatch-packets, check-script, planning-only]

requires:
  - phase: 41.1-triage-fixes
    provides: the FIX-01..FIX-15 decisions and 41.1-VERIFICATION.md that superseded v2.4 truths cite
provides:
  - 42-check.sh with checks V0 to V11 (the one place later plans and the orchestrator test a report, the archive and the record)
  - 42-D04-MANIFEST.sha256, the byte-identity baseline of 222 archived v2.4 planning files
  - five script-cut verifier packets 42-DISPATCH-34/35/36/37/37.1.md
  - 42-VERIFIER-BRIEF.md, the shared verifier rules and stock-trap overrides
  - 42-BASELINE.md, the one full-suite run at BASE that every refreshed report cites
  - 42-REVERIFY-LEDGER.md, the empty ledger the re-run plans fill
affects: [42-02, 42-03, 42-04, 42-05, 42-06, 42-07]

actuals:
  tokens: 29000
  tasks: 3
  commits: 3
plan_head_before: 1003b8d301535f510f8095277fd9b395cc493486
plan_head_after: 067af56bdaf2c80e8de1791d97efb0292e4308ac

tech-stack:
  added: []
  patterns:
    - "Verifier prompt cut by script from the archived roadmap and compared line by line by a check (V2)"
    - "Check script with OK/FAIL lines and exit 0/1/2, one embedded Python program for the report, ledger and MILESTONES checks"

key-files:
  created:
    - .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh
    - .planning/phases/42-re-verify-the-v2-4-phases/42-D04-MANIFEST.sha256
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-34.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-35.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-36.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-DISPATCH-37.1.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
    - .planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md
  modified: []

key-decisions:
  - "BASE is pinned to 1003b8d301535f510f8095277fd9b395cc493486; its code equals the last code commit 9517db00, so one suite run describes it"
  - "The packet's first line carries the full 40-hex BASE; V2 matches its first 8 characters and V4 accepts 7 to 40 hex"
  - "Check script V3 reads the audit postscript placement as: after the paragraph that wraps over two lines ending 'one by' / 'one against the current files.', and before the next '---' line after it"

requirements-completed: []

coverage:
  - id: D1
    description: "Phase 34 packet and every executor-side step a re-run rests on (init.phase-op, V0, throwaway fingerprint) work end to end"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V0 V2 34 V3 V6"
        status: pass
    human_judgment: false
  - id: D2
    description: "Five verifier packets cut by script, byte-identical to the archived roadmap lines"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V2 34 V2 35 V2 36 V2 37 V2 37.1"
        status: pass
    human_judgment: false
  - id: D3
    description: "Verifier brief stating D-01..D-09, D-13, D-14 and the eight stock-verifier trap overrides"
    requirement: REVERIFY-01
    verification: []
    human_judgment: true
    rationale: "Whether the brief makes a verifier behave correctly is only shown when the Phase 34 dispatch in plan 42-02 runs"
  - id: D4
    description: "One full-suite run at BASE recorded: unit 2649, functional 15, notebook guard 38, all OK"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel; --tag functional; solsys_code.tests.test_pre_executed_notebooks"
        status: pass
    human_judgment: false
  - id: D5
    description: "Check script V0-V11, shown to fail on today's stale state and to pass on synthetic good input"
    requirement: REVERIFY-01
    verification:
      - kind: other
        ref: "bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh all V0"
        status: pass
    human_judgment: false

duration: 10min
completed: 2026-10-16
status: complete
---

# Phase 42 Plan 01: Re-verification baseline Summary

**Pinned BASE `1003b8d3`, recorded one green full-suite run (2649 unit, 15 functional, 38 notebook-guard tests), hashed 222 archived v2.4 planning files, cut five verifier packets by script from the archived roadmap, and wrote the shared verifier brief, the V0-V11 check script and the empty ledger.**

## Performance

- **Duration:** about 10 min
- **Started:** 2026-10-16T15:31:30Z
- **Completed:** 2026-10-16T15:41Z
- **Tasks:** 3 (Task 1 was the tracer)
- **Files created:** 10, all under `.planning/phases/42-re-verify-the-v2-4-phases/`

## Accomplishments

- **BASE:** `1003b8d301535f510f8095277fd9b395cc493486` (code equals last code commit `9517db00`). `suite_head` is `e1956122b8d5320cd6fbf4470efbdeb93649d9c9`; no code differs between BASE and it.
- **Suite lines (D-11, in `42-BASELINE.md`):**
  - unit: `Ran 2649 tests in 16.621s`, OK, exit 0, wall 21 s
  - functional (Playwright): `Ran 15 tests in 12.920s`, OK, exit 0, wall 17 s
  - notebook guard: `Ran 38 tests in 0.391s`, OK, exit 0, wall 2 s
  - No notebook re-executed, no `manage.py` subcommand other than `test`, `src/fomo_db.sqlite3` not opened.
- **D-04 manifest:** 222 files (every tracked file under `v2.4-phases/` except the five reports being refreshed, Phase 33's report included, plus `v2.4-ROADMAP.md` and `v2.4-REQUIREMENTS.md`); `sha256sum -c` passes.
- **Tracer results (Task 1, log `/home/tlister/tmp/phase42/logs/tracer.txt`):**
  - `init.phase-op 34` resolves `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger`.
  - `42-check.sh V0` prints `OK V0` (five reports `stale`, Phase 33 `passed`).
  - Throwaway `verification.fingerprint` over Phase 34's 21 HEAD-existing moved files (minus `CLAUDE.md` and `.planning/REQUIREMENTS.md`): exit 0, 35 covered files, digest prefix `v3:`. The digest is written nowhere.
- **Packets (D-10):** `make_packet.py` (scratch, not committed) asserts every prefix and line number and wrote 5, 5, 5, 5 and 6 success criteria; moved-file counts 23, 18, 19, 21 and 17. `42-check.sh V2 <N>` prints `OK V2 <N>` for all five.
- **Brief:** 14 numbered sections covering D-01 to D-09, D-13, D-14 and the eight stock-verifier traps.
- **Check script:** V0 to V11 with `OK`/`FAIL` lines and exit 0/1/2. Discrimination proven on today's state (kept in `/home/tlister/tmp/phase42/logs/discrimination.txt`):
  - `V4 34 pre` exit 1: status reads `stale`, `verified` before BASE, no Phase 42 trigger, digest not `v3:`, 17 covered paths no longer exist, `CLAUDE.md` in `covered_files`, no `### Commands run` heading.
  - `V7` exit 1: phases 34, 35, 36, 37 and 37.1 read `stale`.
  - `V8` exit 1: no dated `Checked:` line on the CR-05 todo.
  - `V9` exit 1: the stale-reports bullet is still there; table header occurs 0 times.
  - `V10 34` exit 1: 12 keys still read `pending`.
  - `V11` exit 1: REVERIFY-01..03 not ticked or Complete, no audit postscript.
  - `all` prints `ALL OK` (V1, V3, V5, V6) and `V0` prints `OK V0`.
- **Positive paths proven on synthetic input** (scratch copies inside the phase directory, removed afterwards; real files restored with `git checkout -- <file>`): V4 pre and post, V8, V9, V10, V11 and the V3 audit-postscript placement all pass on good input and fail on the bad cases tried (no citation, `counted_against_score: true`, unknown FIX id, missing heading, fix-now without `fix_id`, token text, wrong status cell, blank cell, misplaced or deleted audit line).

## Task Commits

1. **Task 1 (tracer): pin BASE, manifest, check script V0/V2/V3/V6, Phase 34 packet** - `44fde798` (docs)
2. **Task 2: four remaining packets and the verifier brief** - `e1956122` (docs)
3. **Task 3: BASE suite run, remaining checks, baseline and ledger** - `067af56b` (docs)

**Plan metadata:** the SUMMARY commit and the STATE/ROADMAP commit follow this file.

## Decisions Made

- The packet's first line carries the full 40-hex BASE rather than the 8-character abbreviation; V2 matches the first 8 characters, V4 accepts a 7 to 40 character sha, so either form works for the verifier's `trigger`.
- V3 treats the audit postscript as correctly placed only when it sits after the (two-line) paragraph ending `one by one against the current files.` and before the next `---` line after that paragraph; the first version of the check wrongly accepted a line after the `---` and was fixed (see Deviations).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] V3 audit check accepted a misplaced postscript and missed a deleted line**
- **Found during:** Task 3 (discrimination tests with synthetic audit edits)
- **Issue:** the first V3 version looked for the next `---` after the postscript instead of after the paragraph, and parsed the diff so that a deleted `---` line was filtered out as a header.
- **Fix:** the next `---` is now searched from the paragraph end and the postscript must precede it; diff lines are classified only after the first `@@` hunk marker.
- **Files modified:** `.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh`
- **Verification:** good placement passes; misplaced and deleted-line cases fail; `all` prints `ALL OK`.
- **Commit:** `067af56b` (the fix landed before Task 3's commit, so it is part of the shipped script)

**2. [Rule 1 - Bug] Brief wording missed a required term by a line wrap**
- **Found during:** Task 2 verify
- **Issue:** `class names only` was split across two lines, so the required-term grep failed.
- **Fix:** reworded so the phrase is on one line.
- **Commit:** `e1956122` (fixed before the commit)

**3. [Rule 3 - Blocking] Positive-path tests could not use an out-of-repo scratch directory**
- **Found during:** Task 3
- **Issue:** `verification.fingerprint` refuses a directory outside the project root.
- **Fix:** the synthetic reports were built in a temporary untracked directory inside the phase directory, then removed; no archived file was left modified.

**Total deviations:** 3 auto-fixed (2 bugs, 1 blocking). **Impact:** none on scope; all three were caught before their commit.

## Authentication Gates

None. The leak scan reads `src/fomo/local_settings.py` with `ast` only to compare, and prints only `token check: done`.

## Known Stubs

None. The ledger values read `pending` on purpose; plans 42-02 to 42-06 fill them.

## Issues Encountered

None. The plan's two "pending" notes: `status_before` in the baseline records 34, 35, 36, 37 and 37.1 as `stale` and 33 as `passed`; V0 passes only while that is true, so it is a pre-dispatch check and stops being meaningful once plan 42-02 refreshes Phase 34.

## Threat Flags

None. No network endpoint, auth path or file-access surface was added; the check script never prints the API key.

## Next Phase Readiness

Ready for 42-02 (Phase 34 re-run). Its Task 2 is an orchestrator-side verifier dispatch of `42-DISPATCH-34.md`, which already names the brief and the baseline. Note for the orchestrator: the tracked working tree keeps the orchestrator's own uncommitted `.planning/STATE.md` and `.planning/state.json` changes; this plan did not touch other uncommitted files.

## Self-Check: PASSED

All ten files exist and are tracked; commits `44fde798`, `e1956122` and `067af56b` are ancestors of HEAD; `42-check.sh all V0 V2 34 V2 35 V2 36 V2 37 V2 37.1` prints `ALL OK`, `OK V0` and five `OK V2` lines; nothing outside `.planning/phases/42-re-verify-the-v2-4-phases/` changed against BASE.
