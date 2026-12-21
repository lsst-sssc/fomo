---
phase: 43-second-sync-with-main
plan: 04
subsystem: tooling
tags: [ruff, pre-commit, lint, tool-only-commits, commit-ledger]
status: complete

requires:
  - phase: 43-03
    provides: a working environment that runs the suite (tomtoolkit 3.2.2, whitenoise), red on exactly two known faults
provides:
  - a hand commit that fixes the three findings ruff 0.17.6 cannot fix itself (F821 x2, SIM102)
  - a tool-only commit holding exactly the output of `pre-commit run ruff --all-files` (43 files)
  - a tool-only commit holding exactly the output of `pre-commit run ruff-format --all-files` (2 files)
  - ledger rows 2 to 4, with S11, S13 and S25 all OK
affects: [43-05, 43-07, 44]

plan_head_before: d73179da56b8b261b1013895579683a35e32e670
plan_head_after: d18fb9f6b9797ad98a0258a9cac1d74ea227383e
actuals:
  tokens: 80659    # chars/4 over the realized non-.planning diff (322637 chars), the same scale as the estimate
  tasks: 3
  commits: 6       # MEASURED: git rev-list --count plan_head_before..plan_head_after (3 code commits + 3 ledger commits; this SUMMARY's commit comes after)

tech-stack:
  added: []
  patterns:
    - "tool-only commit: clean tree, run the pinned hook until it passes, stage the changed files by name, skip only the hooks whose output is the next commit, prove purity by re-running on the parent in a throwaway worktree"
    - "fix findings the hook cannot fix by hand first, in files the rewrite does not touch, so the tool-only run ends with nothing remaining"

key-files:
  created: []
  modified:
    - solsys_code/solsys_code_observatory/tests/test_utils.py
    - solsys_code/tests/test_pre_executed_notebooks.py
    - solsys_code/tests/test_allocation_projector.py
    - solsys_code/tests/test_campaign_approval.py
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md

key-decisions:
  - "No rule was added to the ruff ignore or per-file-ignores lists and no noqa was used (D-08); `git diff <merge_commit> HEAD -- pyproject.toml` is empty."
  - "The probe and the pinned hook agree with research: exactly the three flagged findings remained, so the flagged SYNC-14 assumption held and no checkpoint was needed."

requirements-completed: [SYNC-12, SYNC-13, SYNC-14]

duration: 3 min
completed: 2026-12-21
---

# Phase 43 Plan 04: Ruff 0.17.6 clean state in hand, tool-only and tool-only commits Summary

**Hand fix of two F821 and one SIM102, then the pinned hook's 43-file `ruff` rewrite and 2-file `ruff-format` rewrite as two tool-only commits, each proven pure by re-running its command on its parent; both hooks now exit 0 on the whole tree.**

## Performance

- **Duration:** 3 min
- **Started:** 2026-12-21T21:37:33Z
- **Completed:** 2026-12-21T21:41Z
- **Tasks:** 3
- **Files modified:** 45 distinct files outside `.planning/` (2 by hand, 43 by `ruff`, 2 by `ruff-format`; the two `ruff-format` files were also in the 43)

## Accomplishments

- Red-first: `pre-commit run ruff --files` on the two files exited 1 and reported two `F821 Undefined name timezone` (test_utils.py lines 158 and 159) and one `SIM102` (test_pre_executed_notebooks.py line 313), `Found 3 errors.` (log: `$HOME/tmp/phase43-04-red.txt`). The pinned hook fixed nothing in them.
- Probe in a throwaway worktree of HEAD (`$HOME/tmp/phase43-04-probe.txt`): `Found 958 errors (955 fixed, 3 remaining).` The three remaining were exactly those above, so the flagged SYNC-14 assumption held. The worktree was removed.
- Hand commit `bcf8c31d`: `tzinfo=timezone.utc` became `tzinfo=UTC` twice (the file already imported `UTC` from main's change), and the nested `if any(...)` was folded into the `elif` condition with `and`. Both hooks then passed on the two files and changed nothing; the two test modules ran 49 tests, OK.
- Tool-only commit `4ec37e8c`: `pre-commit run ruff --all-files`, run twice. Run 1: `Found 955 errors (955 fixed, 0 remaining).` and exit 1 (files modified); run 2: Passed. 43 files, all `.py`, none under `.planning/`, none a notebook; the list is identical to the plan's `files_modified` set (no path added or missing). `43-check.sh S13` re-ran the command on the parent and got the identical tree.
- Tool-only commit `fd56f2b6`: `pre-commit run ruff-format --all-files`, run twice. Run 1: `2 files reformatted, 146 files left unchanged` and exit 1; run 2: Passed. Files: `solsys_code/tests/test_allocation_projector.py` and `solsys_code/tests/test_campaign_approval.py`, the two the plan named; no notebook changed. Both are files the first tool-only commit had already rewritten, which the plan allows (each commit is judged on its own parent). S13 over both rows: OK.
- Whole tree: `pre-commit run ruff --all-files` and `pre-commit run ruff-format --all-files` both exit 0 and `git diff --quiet` holds after them. `git diff <merge_commit> HEAD -- pyproject.toml` is empty; `.pre-commit-config.yaml` has `rev: v0.17.6` twice; the dev extra is `ruff>=0.17.6`.

## Task Commits

1. **Task 1 (tracer): hand fix for F821 x2 and SIM102** - `bcf8c31d914dc37301149aeb8aa2244255dcf11f` (fix); ledger row `6b8b252b`
2. **Task 2: tool-only `pre-commit run ruff --all-files`** - `4ec37e8c1dfbc72e9f282d97fa456ef03ef0f1a0` (style); ledger row `a0031623`
3. **Task 3: tool-only `pre-commit run ruff-format --all-files`** - `fd56f2b62e75c91627da02ed91426d033a1fdf52` (style); ledger row `d18fb9f6`

**Plan metadata:** recorded in the `docs(43-04): plan summary` commit that follows this file.

## By-hand suite results (CI unit form, migration tests included, `--parallel`)

| After commit | Result line | Failures |
|--------------|-------------|----------|
| bcf8c31d (hand) | `Ran 2708 tests in 18.140s` / `FAILED (failures=1)` | only `test_body_diff_matches_pinned_snapshot` |
| 4ec37e8c (ruff) | `Ran 2708 tests in 19.006s` / `FAILED (failures=1)` | only `test_body_diff_matches_pinned_snapshot` |
| fd56f2b6 (ruff-format) | `Ran 2708 tests in 19.682s` / `FAILED (failures=1)` | only `test_body_diff_matches_pinned_snapshot` |

The `timezone` NameError error that the orchestrator saw at d73179da (`test_to_satellite_observatory`) is gone after the hand commit; the tomtoolkit pin test is the one red test left, and 43-05 re-pins it.

## S-check results

- After Task 1: `43-check.sh S25` printed `OK S25`.
- After Task 2: `43-check.sh S13 4ec37e8c... S25` printed `OK S13 4ec37e8c1dfbc72e9f282d97fa456ef03ef0f1a0` and `OK S25`.
- After Task 3: `43-check.sh S13 S25 S11` printed `OK S13`, `OK S25`, `OK S11`. `git worktree list` showed only the primary checkout afterwards.

## Commands used for every lint and format verdict

All through `pre-commit run` (the hook pins ruff 0.17.6): `pre-commit run ruff --files ...`, `pre-commit run ruff-format --files ...`, `pre-commit run ruff --all-files`, `pre-commit run ruff-format --all-files`. The PATH ruff (0.17.8) was never run.

## Decisions Made

None beyond the plan; the commit order (hand, ruff, ruff-format, all before 43-05's pin fix) and the skip values (`django-test` on all three code commits, plus `ruff-format` on the ruff commit) are as the plan specified.

## Deviations from Plan

None - plan executed exactly as written.

## Paired docs

None required, as the plan states: the rewrite replaces `timezone.utc` with `datetime.UTC` (the same object) in six mapped modules but changes no behaviour, so no notebook or runbook was re-executed or edited; no notebook file is in either tool-only commit.

## Issues Encountered

None.

## Known Stubs

None.

## Threat Flags

None. No network endpoint, auth path, file access or schema change was introduced; the changes are lint rewrites and two test expressions.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- 43-05 can now re-pin `EventFormHeaderMatchesUpstreamTest` in `solsys_code/tests/test_calendar_template.py` (that file was rewritten by the ruff commit, so the hand fix comes after, as ledger rule 2 requires). It is the only red test.
- The ledger holds rows 1 to 4 (merge, hand, tool-only, tool-only); next seq is 5.

## Self-Check: PASSED

- Commits `bcf8c31d914dc37301149aeb8aa2244255dcf11f`, `4ec37e8c1dfbc72e9f282d97fa456ef03ef0f1a0`, `fd56f2b62e75c91627da02ed91426d033a1fdf52` are ancestors of HEAD; the three ledger rows have their hashes.
- Modified files exist; the red-first log, probe log and the three suite logs are under `$HOME/tmp` (`phase43-04-*`).
- `43-check.sh S11`, `S13`, `S25` all print OK; both ruff hooks exit 0 on the whole tree with no file changed.

---
*Phase: 43-second-sync-with-main*
*Completed: 2026-12-21*
