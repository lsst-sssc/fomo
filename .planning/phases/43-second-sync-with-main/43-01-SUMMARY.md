---
phase: 43-second-sync-with-main
plan: 01
subsystem: testing
tags: [git, shell, ledger, merge-purity, validation]

requires:
  - phase: 38-sync-with-main
    provides: a real merge (e12158c3) and a real tool-only reformat commit (ff8dd3c2) to prove the checks on
provides:
  - 43-COMMIT-LEDGER.md, the D-30 ledger skeleton (six pending header keys, the two rules, an empty commit table)
  - 43-check.sh with S09, S11, S13, S15, S16, S23, S24, S25 and all, reading every hash from the ledger
  - $HOME/tmp/phase43-protected.txt, the D-26 before-state of the two protected files and local_settings.py
affects: [43-02, 43-03, 43-04, 43-05, 43-06, 43-07, 43-08, 43-09, 44]

plan_head_before: f2281be479c84e87410ac9aa0e1868e0bd702426
plan_head_after: f1994b56186bb5945cc6cc78b17f3be13412be20
actuals:
  tokens: 9000
  tasks: 2
  commits: 2

tech-stack:
  added: []
  patterns:
    - "git-evidence check script that reads every hash from a ledger header (no pinned hashes)"
    - "S13 re-run in a mktemp worktree under $HOME/tmp with a trap that removes it on every exit path"

key-files:
  created:
    - .planning/phases/43-second-sync-with-main/43-check.sh
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md
  modified: []

key-decisions:
  - "A header value of conflicted may be `none` for a merge with no conflicts; the script treats it as an empty list."
  - "S25 expects the snapshot row last and compares only the non-snapshot rows with the first-parent history."
  - "S13 with no commit argument passes when the ledger has no tool-only row yet (the early case in `all`); with an argument it fails if no such row exists."

patterns-established:
  - "Every check is read-only over git objects and planning files; git status of the primary checkout is identical before and after."

requirements-completed: [SYNC-25]

coverage:
  - id: D1
    description: "43-COMMIT-LEDGER.md exists with the six pending header keys, the two rules and the seven-column empty table"
    requirement: SYNC-25
    verification:
      - kind: other
        ref: "Task 1 automated verify (grep of keys and table header)"
        status: pass
    human_judgment: false
  - id: D2
    description: "S09 and S25 proven on Phase 38's merge in both directions (OK on the full ledger, FAIL naming ff8dd3c when its row is left out)"
    requirement: SYNC-25
    verification:
      - kind: other
        ref: "LEDGER=l38.md HEAD_REF=e12158c3 43-check.sh S09; HEAD_REF=ff8dd3c2 43-check.sh S25 and the missing-row ledger"
        status: pass
    human_judgment: false
  - id: D3
    description: "S11, S13, S15, S16, S23 and S24 each seen to pass on good data and fail on bad data before the merge"
    requirement: SYNC-25
    verification:
      - kind: other
        ref: "Task 2 automated verify and the self-test table below"
        status: pass
    human_judgment: false
  - id: D4
    description: "D-26 protected-files baseline recorded without printing or storing any local_settings.py value"
    verification:
      - kind: other
        ref: "$HOME/tmp/phase43-protected.txt has three lines (two stat lines, one sha256 line)"
        status: pass
    human_judgment: false

duration: 15min
completed: 2026-12-21
status: complete
---

# Phase 43 Plan 01: Commit Ledger and Git-Evidence Checks Summary

**A D-30 commit ledger skeleton and `43-check.sh` (S09, S11, S13, S15, S16, S23, S24, S25), each check proven on real Phase 38 history and on git's predicted merge tree before Phase 43's merge exists.**

## Performance

- **Duration:** about 15 min
- **Completed:** 2026-12-21T14:01Z
- **Tasks:** 2 (Task 1 a tracer, Task 2 auto)
- **Files created:** 2 in the repo, plus `$HOME/tmp/phase43-protected.txt` and `$HOME/tmp/phase43-selftest/` outside it

## Accomplishments

- The ledger skeleton Phase 44 will read: header keys `merged_main`, `pre_merge_head`, `merge_commit`, `conflicted`, `proof_head`, `snapshot_commit` (all `pending`), the two purity and ordering rules, and an empty seven-column table.
- `43-check.sh`: git and planning-file evidence only (no Django, no sqlite3 client, no read of `local_settings.py`). A pending key a check needs is a setup failure (exit 2, `FAIL setup ... key X is still pending`), never a silent pass.
- Tracer gate passed end to end before expansion: S09 on Phase 38's merge, S25 on its two ledger rows, and S25 failing on the ledger that omits ff8dd3c2.
- Assumption A1 held: Phase 38's merge e12158c3 still equals `git merge-tree --write-tree 088f73b9 a910c178` outside its nine conflicted paths with git 2.52.1. No checkpoint was needed.
- Beyond the plan: the S13 worktree re-run half was tried on ff8dd3c2 (assumption A3 said this was unknown). It reproduces: `pre-commit run ruff-format --all-files` on the parent (ruff 0.16.9 hook, cached) fails once because it modified 12 files, passes on the second run, and the tree after `git add -u` equals ff8dd3c2's tree (9afeff31...). A stub `pre-commit` that does nothing made S13 print `re-run tree differs` and list the differing paths, and the worktree and `$HOME/tmp/phase43-s13-*` directory were gone afterwards.

## Self-tests (commands run from the repo root; `S=$HOME/tmp/phase43-selftest`, `P=.planning/phases/43-second-sync-with-main`)

| Id | Command | Result |
|----|---------|--------|
| a | `LEDGER=$S/l38.md HEAD_REF=e12158c3... bash $P/43-check.sh S09` | `OK S09`, exit 0 |
| b | `LEDGER=$S/l38.md HEAD_REF=ff8dd3c2... bash $P/43-check.sh S25` | `OK S25`, exit 0 |
| c | `LEDGER=$S/l38-missing.md HEAD_REF=ff8dd3c2... bash $P/43-check.sh S25` | `FAIL S25 ff8dd3c2 changed a file outside .planning/ but has no ledger row`, exit 1 |
| d | `SKIP_RERUN=1 LEDGER=$S/l38.md HEAD_REF=ff8dd3c2... bash $P/43-check.sh S13` | exactly one line, `FAIL S13 ff8dd3c2 commit message does not name the command pre-commit run ruff-format --all-files`, exit 1 |
| e | `bash $P/43-check.sh S15 <T>` with T the first line of `git merge-tree --write-tree HEAD origin/main` | `OK S15 150e977f3e240f928277f55dac38662f2ea96b8c`, exit 0 |
| f | `bash $P/43-check.sh S15` (pre-merge HEAD) | 15 FAIL lines (3.14 matrix, timeouts, Seed MPC steps, apt-get update, rev count), exit 1 |
| g | `LEDGER=$S/l43pre.md bash $P/43-check.sh S11` (merged_main = origin/main e232274e) | FAIL lines for the floors and ruff target version (36 lines), exit 1 |
| h | `bash $P/43-check.sh S24` (pre-merge tree) | exit 1, **33 FAIL lines: 27 stale-version matches plus 6 wording checks** |
| i | `LEDGER=$S/l38.md HEAD_REF=e12158c3... bash $P/43-check.sh S16` | `OK S16`, exit 0 |
| j | `bash $P/43-check.sh S23` (snapshot_commit pending) | `FAIL setup S23: key merged_main is still pending ...`, exit 2 |

Extra proofs (not required by the plan):

- S11 passes on a synthetic resolved `pyproject.toml` (main's file plus exactly the branch's additions, written to a tree with `git mktree`): `OK S11 b82de6d2...`; with one changed floor (`gunicorn>=23`) it fails with four lines naming gunicorn. This proves S11 can pass, including the D-06 by-name values for merged_main e232274e.
- S25 negative cases each fail with the right line: rows out of order, a wrong `files` count (11 against 12), a tool-only row naming hook `ruff` for a commit that changed `.ipynb` files, a pending key (exit 2), and an unknown check id (exit 2).
- S09 fails with `first parent ... is not pre_merge_head` when pre_merge_head is wrong.
- `git status --porcelain` and `git worktree list` were identical before and after every run.

The six S24 wording failures at the pre-merge HEAD are: the `## Conventions` bullet does not name `src/fomo/local_settings.py`, does not say `fomo.local_settings`, the `coverage erase`/`coverage combine` CI wording is still present, `v0.17.6` and `3.11–3.14` are absent, and `docs/index.rst:25` is not cited (the file's line is 25 now; CLAUDE.md says 24). Plan 43-06 is what makes S24 pass.

`local_settings` occurs in `43-check.sh` at line 5 (the header comment saying the script never reads the file), line 649 (S23's leak pattern) and lines 683 and 684 (S24's CLAUDE.md wording check). All are text the script searches for or states; none reads the file.

## Task Commits

1. **Task 1 (tracer): ledger skeleton and S09/S25** - `225daa7f` (docs)
2. **Task 2: S11, S13, S15, S16, S23, S24 and the D-26 baseline** - `f1994b56` (docs); the baseline file is outside the repo

**Plan metadata:** the SUMMARY commit and the STATE and ROADMAP update follow this file.

## Files Created/Modified

- `.planning/phases/43-second-sync-with-main/43-check.sh` - the check script, executable
- `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` - the D-30 ledger skeleton
- `$HOME/tmp/phase43-protected.txt` (outside the repo) - modification times of `fomo.service` and `ObsCodes.json`, sha256 of `local_settings.py` (not its content)
- `$HOME/tmp/phase43-selftest/` (outside the repo) - synthetic ledgers `l38*.md`, `l43pre.md`, and the negative-run outputs

## Decisions Made

- `conflicted` may hold `none` for a conflict-free merge; the ledger paragraph says so.
- S25 puts a snapshot row last and compares only the non-snapshot rows with the first-parent history, because the snapshot commit is on `issue37-code-only`, not on the branch's first-parent line.
- S13 with no argument and no tool-only rows passes (nothing to judge yet, as in an early `all`); with an argument and no matching row it fails.
- Unresolvable or non-40-hex header hashes are setup failures (exit 2), not FAIL lines.

## Deviations from Plan

None - plan executed exactly as written. The extra self-tests above are additions, not changes to the plan's checks. The ledger paragraph gained the clause about `none` before Task 1's commit.

## Issues Encountered

None. The plan's stated assumptions A1 (Phase 38's merge reproduces) and A2 (`/usr/bin/python3.11` with `tomllib`) held; A3 turned out better than assumed (the re-run reproduces ff8dd3c2).

## Known Stubs

None.

## Threat Flags

None. The script reads git objects and planning files only; S13's worktree is created under `$HOME/tmp` and removed by a trap on every exit path (T-43-02); no value from `local_settings.py` was read, printed or stored (T-43-01).

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

Plan 43-02 (the rehearsal and the merge) can run. It needs to record `pre_merge_head`, `merged_main`, `merge_commit` and `conflicted` in the ledger and add the merge row; S09 and S25 then judge the merge. Until the working environment has whitenoise (43-03), every commit needs `SKIP=django-test`.

---
*Phase: 43-second-sync-with-main*
*Completed: 2026-12-21*

## Self-Check: PASSED

- 43-check.sh and 43-COMMIT-LEDGER.md exist and are tracked.
- Commits 225daa7f and f1994b56 are ancestors of HEAD.
- Task 1 and Task 2 automated verify commands both printed their OK lines; `bash 43-check.sh S23` exits 2.
