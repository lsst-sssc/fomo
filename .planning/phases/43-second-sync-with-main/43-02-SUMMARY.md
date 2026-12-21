---
phase: 43-second-sync-with-main
plan: 02
subsystem: infra
tags: [git, merge, conflict-resolution, ledger, whitenoise, pyproject]

requires:
  - phase: 43-01
    provides: 43-COMMIT-LEDGER.md skeleton and 43-check.sh (S09, S11, S15, S25)
provides:
  - the merge commit c940d2d0 of origin/main (e232274e) into issue37-telescope-runs-calendar, unpushed
  - 43-MERGE-RESOLUTION.diff, the two-view resolved diff of the four conflicted files (tracked)
  - the ledger header (merged_main, pre_merge_head, merge_commit, conflicted) and row 1
affects: [43-03, 43-04, 43-05, 43-06, 43-09, 44]

plan_head_before: a4ed05dd9ea34a3a404bfb6e532ac4ab3a122ca3
plan_head_after: 09a1ab76c0481b046de7bc1e5c1c7e72d876b4cf
actuals:
  tokens: 90000
  tasks: 3
  commits: 53

tech-stack:
  added: []
  patterns:
    - "merge with --no-commit, resolve inside the conflict hunks only, developer reviews the resolved diff, then one SKIP-ed merge commit"
    - "merge facts kept in $HOME/tmp while MERGE_HEAD exists, moved into the tracked ledger after the commit"

key-files:
  created:
    - .planning/phases/43-second-sync-with-main/43-MERGE-RESOLUTION.diff
  modified:
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md
    - CLAUDE.md
    - pyproject.toml
    - solsys_code/views.py
    - src/fomo/settings.py

key-decisions:
  - "Developer approved the staged resolution and the package list at 2026-12-21T19:18:40Z (answer: approve)."
  - "The merge commit was made with SKIP=django-test,ruff,ruff-format (D-03); the other hooks ran and passed."

patterns-established:
  - "A ledger row's files count is `git diff --name-only HEAD^1 HEAD -- . ':(exclude).planning' | wc -l` (36 for the merge)."

requirements-completed: [SYNC-09, SYNC-11]

coverage:
  - id: D1
    description: "One merge commit with parents pre_merge_head then merged_main, holding main plus the approved resolution only"
    requirement: SYNC-09
    verification:
      - kind: other
        ref: "43-check.sh S09 prints OK S09; rev-list --parents lists three hashes"
        status: pass
    human_judgment: false
  - id: D2
    description: "Floors are main's plus the three branch-only packages; CI and hooks carry main's hardening and the branch's divergences"
    requirement: SYNC-11
    verification:
      - kind: other
        ref: "43-check.sh S11 and S15 print OK on the merge commit and on the index before it"
        status: pass
    human_judgment: false
  - id: D3
    description: "Resolutions of settings.py, views.py and CLAUDE.md keep both sides (the two SYNC-10 tests run in 43-03)"
    requirement: SYNC-10
    verification:
      - kind: other
        ref: "Task 1 automated verify (one absolute local_settings import with its guard, one WhiteNoise middleware line, one WHITENOISE_ROOT) and the developer's approval of the diff"
        status: pass
    human_judgment: true
  - id: D4
    description: "Ledger records merged_main, pre_merge_head, merge_commit, conflicted and row 1; S25 passes"
    requirement: SYNC-09
    verification:
      - kind: other
        ref: "43-check.sh S25 prints OK S25"
        status: pass
    human_judgment: false

duration: 5h 16min elapsed (almost all of it the Task 2 checkpoint wait)
completed: 2026-12-21
status: complete
---

# Phase 43 Plan 02: Merge origin/main Summary

**`origin/main` (e232274e) merged into `issue37-telescope-runs-calendar` as one commit, c940d2d0, with the four conflicted files resolved by keeping both sides, approved by the developer before the commit, and proven pure by S09, S11, S15 and S25.**

## Performance

- **Duration:** 5h 16min elapsed since 2026-12-21T14:03:36Z, including the wait at the Task 2 checkpoint
- **Completed:** 2026-12-21T19:25Z
- **Tasks:** 3 (Task 1 a tracer, Task 2 a blocking-human decision, Task 3 auto)
- **Files modified:** 36 outside `.planning/` (the merge), plus the ledger and the resolution diff

## Accomplishments

- Hashes: pre-merge head `a4ed05dd9ea34a3a404bfb6e532ac4ab3a122ca3`; merged hash `e232274e9e93f259f78622093af337ffeaca15de`. `origin/main` had not moved past e232274e, so D-01's re-prediction was not needed.
- Conflicted paths (exactly the four predicted): `CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py`. Each was resolved by keeping both sides (D-04); everything outside them is git's own automatic merge.
- Merge commit `c940d2d0a5ab4da7a6e009dc571530011690766e`: `^1` is the pre-merge head, `^2` is the merged hash, no third parent. `SKIP=django-test,ruff,ruff-format`; the other hooks ran and passed (the "template version" hook only printed that LINCC template 2.3.5 exists, which is not a failure). It is not on origin.
- Ledger commit `09a1ab76` holds the filled header, row 1 and `43-MERGE-RESOLUTION.diff`.

## Developer decision (Task 2), recorded verbatim

The developer (Tim Lister) answered **approve** at 2026-12-21T19:18:40Z. The answer covers both parts: commit the merge as staged, and the package-legitimacy confirmation for the packages plan 43-03 installs (tomtoolkit >=3.2.2, whitenoise >=6.12.0, gunicorn >=27.0.1, ruff >=0.17.6, factory_boy >=3.3.3,<3.4, setuptools >=84.2.1, setuptools_scm >=10.3.4). Before approving, the developer asked to see both sides of each conflict together with the result; the orchestrator showed `git diff <merge-tree tree> <index tree> -- <the four paths>` and the developer approved after reading it. No revision was requested. At the moment of the answer HEAD equalled the pre-merge head and MERGE_HEAD existed.

## Checks

Task 1 (before the commit, on the index): `43-check.sh S15 index` and `S11 index` printed OK; no conflict marker; `git diff --cached --check` printed nothing; outside the four paths the index equalled `git merge-tree --write-tree`.

`python manage.py check` (tomtoolkit 3.1.0, before the commit) printed only:

```
?: (urls.W005) URL namespace 'calendar' isn't unique. You may not be able to reverse all URLs in this namespace
System check identified 1 issue (0 silenced).
```

Read-only F-rule findings with ruff 0.17.6 (`$HOME/tmp/phase43-02-ruff-F.txt`), not fixed in the merge commit (D-03), left for plan 43-04:

```
solsys_code/solsys_code_observatory/tests/test_utils.py:158:79: F821 Undefined name `timezone`
solsys_code/solsys_code_observatory/tests/test_utils.py:159:81: F821 Undefined name `timezone`
```

Task 3 (after the commit): `bash 43-check.sh S09 S11 S15 S25` printed `OK S09`, `OK S11`, `OK S15`, `OK S25`; the Task 3 automated verify printed `OK: one merge commit, right parents, pure, recorded, not pushed`.

## Task Commits

1. **Task 1 (tracer): merge staged, conflicts resolved** - no commit by design (the merge was held staged for the checkpoint)
2. **Task 2: developer approval** - no commit (decision)
3. **Task 3: the merge commit** - `c940d2d0a5ab4da7a6e009dc571530011690766e` (merge), then the ledger and resolution diff - `09a1ab76` (docs)

**Plan metadata:** this SUMMARY and the STATE and ROADMAP update follow in a separate commit.

`commits: 53` in the frontmatter is the measured `git rev-list --count a4ed05dd..HEAD`; it counts the 51 commits that arrived from `main` through the merge. The plan's own commits on the first-parent line are two: the merge and the ledger commit.

## Files Created/Modified

- `CLAUDE.md`, `pyproject.toml`, `solsys_code/views.py`, `src/fomo/settings.py` - conflict resolutions (inside the merge commit)
- `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` - header keys and row 1
- `.planning/phases/43-second-sync-with-main/43-MERGE-RESOLUTION.diff` - both views of the resolution
- Outside the repo: `$HOME/tmp/phase43-merge-facts.txt`, `$HOME/tmp/phase43-02-ruff-F.txt`, `$HOME/tmp/phase43-02-check.txt`, `$HOME/tmp/phase43-ledger-scratch.md`

## Decisions Made

- Approval recorded at 2026-12-21T19:18:40Z as stated above.
- Merge commit made with the three SKIPs the plan names; no hook rewrote a file.

## Deviations from Plan

None in the resolution or the commit. Two notes for the record:

1. **Task 1 verify-pattern miscount (plan text, not a resolution fault).** The plan's check `grep -c 'local_settings import' src/fomo/settings.py` expects 1 but reads 2, because a comment on the branch's side quotes the import. There is exactly one non-comment import line, the absolute `from fomo.local_settings import *  # noqa` at line 449, with its `exc.name != 'fomo.local_settings'` guard and the `LCO_API_KEY` fold. The resolution is correct; the count in the plan text is off by the comment.
2. **Ledger commit needed an explicit `git add`.** The plan's `git commit -- <paths>` form fails on the untracked `43-MERGE-RESOLUTION.diff` (`pathspec ... did not match`); no commit was made by that attempt. The diff was added by name and the same commit command then succeeded. No effect on content.

## Left for later plans

- Two `F821` lines in `solsys_code/solsys_code_observatory/tests/test_utils.py` (158, 159): a `main` change meeting a branch test, fixed by hand in plan 43-04.
- Two CLAUDE.md wordings, corrected in plan 43-06: the `local_settings.py` bullet carries main's wording (untrue for this branch, which imports `fomo.local_settings`), and the divergence bullet's `coverage erase` claim for the CI unit-test step is the branch's old wording (the CI step has `--parallel` and `coverage combine` without `coverage erase`).
- The ruff 0.17.6 rewrite, the tomtoolkit pin test fix, the environment upgrade and database migrate come in 43-03 to 43-05.

## Issues Encountered

None.

## Known Stubs

None.

## Threat Flags

None. The merge adds `main`'s deploy files (`deploy/gunicorn.conf.py`, `deploy/install_service.sh`, `deploy/refresh_obscodes.sh`) and WhiteNoise settings, all reviewed by the developer as part of the approved diff; no new trust boundary beyond those in the plan's threat model (T-43-03 to T-43-06 mitigated as planned; T-43-SC: nothing installed).

## User Setup Required

- The development server on port 3200 will fail web requests until plan 43-03 installs whitenoise; restart it after 43-03.
- The `run_unattended` cron line was not paused (research Q-B: management commands run on the merged tree with tomtoolkit 3.1.0).
- Nothing was pushed.

## Next Phase Readiness

Plan 43-03 can start: the environment upgrade (the packages are confirmed) and the database migrate. Until whitenoise is installed every commit needs `SKIP=django-test`.

---
*Phase: 43-second-sync-with-main*
*Completed: 2026-12-21*

## Self-Check: PASSED

- FOUND: `.planning/phases/43-second-sync-with-main/43-MERGE-RESOLUTION.diff`, `43-COMMIT-LEDGER.md`
- FOUND commits c940d2d0 (merge) and 09a1ab76 (ledger), both ancestors of HEAD; c940d2d0 has two parents; MERGE_HEAD absent.
