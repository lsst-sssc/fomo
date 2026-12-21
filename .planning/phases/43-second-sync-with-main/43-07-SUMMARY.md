---
phase: 43-second-sync-with-main
plan: 07
subsystem: testing
tags: [python-3.11, python-3.14, uv, playwright, proof-head, commit-ledger]
status: complete

requires:
  - phase: 43-06
    provides: the final code head 3bec91ba (the last commit that changed a file outside .planning/)
provides:
  - the full unit and functional suites green in a brand-new Python 3.11 environment (D-12)
  - the unit suite green on a throwaway Python 3.14 environment before any push (D-13)
  - the ledger header proof_head set to the code head both environments passed on (D-18 precondition)
affects: [43-08, 43-09, 44]

plan_head_before: 1856b6e05bec12170f5568b4208a947aa2469634
plan_head_after: ecde5ea00246fe154ad890bbc6cfa9a54a426774
actuals:
  tokens: 0        # no file outside .planning/ was changed; the one tracked edit is a single ledger header line
  tasks: 2
  commits: 1       # MEASURED: git rev-list --count plan_head_before..plan_head_after (the proof_head ledger commit; this SUMMARY's commit comes after)

tech-stack:
  added: []
  patterns:
    - "proof_head is the last commit touching a file outside .planning/, and each proof run records the head it ran on in a shared proof file"

key-files:
  created: []
  modified:
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md

key-decisions:
  - "proof_head is 3bec91ba00954ba8eab13d2ef1748b94d105eaa4: the 3.11 unit, 3.11 functional and 3.14 unit runs all ran on it, and the proof file's last CODE_HEAD= and PY314_HEAD= lines both equal it."
  - "No D-14 checkpoint was needed: the 3.14 install and unit run had no failure in any package, branch-only or main's."

requirements-completed: [SYNC-16, SYNC-18]

duration: about 6 min of command time (about 10 min elapsed)
completed: 2026-12-21
---

# Phase 43 Plan 07: Prove the synced tree on Python 3.11 and 3.14 Summary

The synced tree passes every test it has: 2708 unit and 15 functional tests in a brand-new Python 3.11 environment and the same 2708 unit tests on Python 3.14.8, nothing skipped, all on code head 3bec91ba, which is now recorded as `proof_head`.

## Performance

- **Duration:** about 10 min elapsed (the 3.11 runs took 18 s and 15 s, the 3.14 environment build 73 s, the 3.14 unit run 114 s)
- **Tasks:** 2 of 2
- **Files modified:** 1 (the ledger header line), none outside `.planning/`

## Accomplishments

- **Task 1 (tracer), Python 3.11.13 in `$HOME/venv/fomo_phase43_fresh`.**
  - Floors re-checked with `packaging.version`: tomtoolkit 3.2.2 (a final release), whitenoise 6.12.0, ruff 0.17.8; `pip check` reported no broken requirements.
  - `playwright install chromium` downloaded the new build (chromium-headless-shell v1260, 131.6 MiB) into `~/.cache/ms-playwright` beside the older builds (assumption A1 held).
  - Unit run: `Ran 2708 tests in 18.243s`, `OK`.
  - Functional run: `Ran 15 tests in 15.284s`, `OK`. The known flaky test did not fail, so no re-run was needed (A2 not exercised).
  - `43-check.sh S16` printed `OK S16`.
- **Task 2, Python 3.14.8 in `$HOME/venv/fomo_phase43_py314`** (uv 0.13.4, `uv venv --python 3.14`, `uv pip install -e '.[dev]'`, 73 s, no failure).
  - Versions: tomtoolkit 3.2.2, numpy 2.1.3, timezonefinder 9.0.0, h3 4.5.1, cffi 2.1.1, flatbuffers 26.12.11, tblib 3.2.2, graphifyy 0.9.132, sorcha 1.2.1, assist 1.2.3, rebound 4.6.0, whitenoise 6.12.0, ruff 0.17.8, Django 5.2.20.
  - Unit run: `Ran 2708 tests in 104.531s`, `OK`.
  - `proof_head: 3bec91ba00954ba8eab13d2ef1748b94d105eaa4` written to the ledger header and committed (ecde5ea0).
- **Test counts against the rehearsal.** 2708 unit tests (rehearsal 2708) and 15 functional tests (rehearsal 15): identical, so there is nothing to explain.
- **Shared cache (D-26).** `~/.cache/sorcha/ObsCodes.json` still reads `2026-12-01 05:23:01.780604638 -0800`, equal to the line in `$HOME/tmp/phase43-protected.txt`; `refresh_obscodes.sh` and `install_service.sh` were not run, and nothing was installed outside the two throwaway environments.
- **Proof file `$HOME/tmp/phase43-07-proof.txt`:** one `CODE_HEAD=3bec91ba...` line and one `PY314_HEAD=3bec91ba...` line, so both equal `proof_head`; no code commit landed between the runs.

## Task Commits

1. **Task 1 (tracer): 3.11 unit and functional suites.** No commit: no tracked file changed (logs live under `$HOME/tmp`).
2. **Task 2: 3.14 unit suite and proof_head.** `ecde5ea0` (`docs(43-07): proof_head -- unit and functional green on 3.11, unit green on 3.14`), a `.planning`-only commit. The full `django-test` hook ran on it (no `SKIP`) and passed.

## Deviations from Plan

None - plan executed exactly as written. No D-14 or SYNC-18 checkpoint was returned: the 3.14 install and test run had no failure.

## Observations (not deviations)

- **The 3.14 run was effectively serial.** `--parallel` was given, but the log shows a single test database created and destroyed (the 3.11 run destroyed 33), and the run took 104 s against 18 s on 3.11. Python 3.14 changed the default multiprocessing start method on Linux from `fork` to `forkserver`, and Django's parallel runner falls back to serial when its workers cannot be started that way. The result is the same 2708 tests passing; only the speed differs. CI's 3.14 leg will pay the same cost, which is worth knowing if it looks slow. No change was made.
- The `django-test` hook ran on the ledger commit (about 80 s) because the commit was made with plain `git commit` rather than `SKIP=django-test`; it passed, so nothing is affected.

## Auth Gates

None.

## Known Stubs

None (no code written).

## Threat Flags

None. No file outside `.planning/` changed, and no new network, auth or file-access surface was introduced.

## Issues Encountered

None.

## Next Phase Readiness

Ready for 43-08. `proof_head` equals the code head, so 43-09's S23 check (the snapshot's tree equals `proof_head` outside `.planning/`) can pass as long as no code commit lands before the snapshot. The 3.14 environment `$HOME/venv/fomo_phase43_py314` is kept for `/gsd-verify-work`.

## Self-Check: PASSED

- `$HOME/tmp/phase43-07-py311-unit.log`, `phase43-07-py311-functional.log`, `phase43-07-py314-unit.log` and `phase43-07-proof.txt` exist; each log has a non-zero `Ran N tests` line, an exact `OK` line, and no `FAILED` or `skipped=`.
- Commit ecde5ea0 is an ancestor of HEAD; `proof_head` in the ledger equals `git log -1 --format=%H -- . ':(exclude).planning'`.
- The Task 2 verify block and Task 1's verify block both printed their OK lines.
