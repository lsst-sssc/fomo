# Phase 43 commit ledger (D-30)

Every Phase 43 commit that changes a file outside `.planning/`, oldest first, so the re-verification phase (Phase 44)
can tell tool-only commits from hand edits without re-deriving it. A commit that changes only `.planning/` files is
never a row. A commit that changes both `.planning/` and another file is a row (only the files outside `.planning/`
are counted). Every requirement that compares the branch with `main` reads the merged hash from the `merged_main:`
line below (D-05). Each key starts as `pending` and is replaced by the plan that records it; `conflicted` later holds
space-separated paths, or `none` when the merge had no conflicts. The checks in `43-check.sh` read this file.

merged_main: e232274e9e93f259f78622093af337ffeaca15de
pre_merge_head: a4ed05dd9ea34a3a404bfb6e532ac4ab3a122ca3
merge_commit: c940d2d0a5ab4da7a6e009dc571530011690766e
conflicted: CLAUDE.md pyproject.toml solsys_code/views.py src/fomo/settings.py
proof_head: 3bec91ba00954ba8eab13d2ef1748b94d105eaa4
snapshot_commit: 93ba408436bc82c90ade3470f3928be0f6759e5b

## Rules the re-verification phase relies on

1. A `tool-only` row's commit holds only the files its named command rewrote, and re-running that command on the
   commit's parent gives the identical tree (D-07).
2. A `hand` row that touches a file an earlier `tool-only` row rewrote comes after that row (the one expected case at
   planning time: `solsys_code/tests/test_calendar_template.py`, the pin fix in 43-05).

## Commits

| seq | commit | kind | files | command | skip | suite_after |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | c940d2d0a5ab4da7a6e009dc571530011690766e | merge | 36 | git merge --no-ff --no-commit e232274e9e93f259f78622093af337ffeaca15de (conflicts in 4 files resolved per D-04) | django-test,ruff,ruff-format: D-03 keeps the rewrite and the suite out of the merge; whitenoise is not installed until 43-03 | n/a: the working environment cannot run the suite until 43-03 installs whitenoise |
| 2 | bcf8c31d914dc37301149aeb8aa2244255dcf11f | hand | 2 | hand fix of F821 x2 in test_utils.py and SIM102 in test_pre_executed_notebooks.py | django-test: the tomtoolkit pin test is red until 43-05 | Ran 2708 tests in 18.140s; FAILED (failures=1): only test_body_diff_matches_pinned_snapshot |
| 3 | 4ec37e8c1dfbc72e9f282d97fa456ef03ef0f1a0 | tool-only | 43 | pre-commit run ruff --all-files | django-test,ruff-format: the pin test is red until 43-05; ruff-format output is the next tool-only commit | Ran 2708 tests in 19.006s; FAILED (failures=1): only test_body_diff_matches_pinned_snapshot |
| 4 | fd56f2b62e75c91627da02ed91426d033a1fdf52 | tool-only | 2 | pre-commit run ruff-format --all-files | django-test: the pin test is red until 43-05 | Ran 2708 tests in 19.682s; FAILED (failures=1): only test_body_diff_matches_pinned_snapshot |
| 5 | 84560de7db20c8fdef49261ad7f366bdf7e66856 | hand | 3 | hand re-pin of EventFormHeaderMatchesUpstreamTest to tomtoolkit 3.2.2 | none | Ran 2708 tests in 17.931s ; OK (by-hand CI form); the full django-test hook passed |
| 6 | d94bebd183e54642998ade8641a63ad03e4993bf | docs | 3 | hand edit of the deployment guide, the runbook's fresh-host section and the crontab example | none | Ran 2708 tests in 19.964s ; OK (by-hand CI form); the full django-test hook passed |
| 7 | 3bec91ba00954ba8eab13d2ef1748b94d105eaa4 | docs | 1 | hand edit of CLAUDE.md wording (with the .planning/codebase maps) | none | Ran 2708 tests in 20.481s ; OK (by-hand CI form); the full django-test hook passed |
| 8 | 93ba408436bc82c90ade3470f3928be0f6759e5b | snapshot | 135 | read-tree of issue37-telescope-runs-calendar minus .planning/ after git merge -s ours e232274e9e93f259f78622093af337ffeaca15de | django-test: the tree equals proof_head's, which passed every suite in 43-07 | n/a: CI on PR #43 after the push (43-09 Task 3) |

Column meanings:

- seq: 1..N in the order of `git rev-list --first-parent --reverse <pre_merge_head>..HEAD`.
- commit: the full 40-hex hash.
- kind: one of `merge`, `tool-only`, `hand`, `docs`, `snapshot`.
- files: the count of changed paths outside `.planning/` against the first parent (for a snapshot row, all changed
  paths).
- command: the exact command for a tool-only row (`pre-commit run <hook-id> --all-files`), a short description
  otherwise.
- skip: the hooks skipped and why, or `none`.
- suite_after: the `Ran N tests ...` result line seen after the commit, or `n/a: <reason>`.

No cell holds a pipe character.
