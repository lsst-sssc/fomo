# Phase 43 commit ledger (D-30)

Every Phase 43 commit that changes a file outside `.planning/`, oldest first, so the re-verification phase (Phase 44)
can tell tool-only commits from hand edits without re-deriving it. A commit that changes only `.planning/` files is
never a row. A commit that changes both `.planning/` and another file is a row (only the files outside `.planning/`
are counted). Every requirement that compares the branch with `main` reads the merged hash from the `merged_main:`
line below (D-05). Each key starts as `pending` and is replaced by the plan that records it; `conflicted` later holds
space-separated paths, or `none` when the merge had no conflicts. The checks in `43-check.sh` read this file.

merged_main: pending
pre_merge_head: pending
merge_commit: pending
conflicted: pending
proof_head: pending
snapshot_commit: pending

## Rules the re-verification phase relies on

1. A `tool-only` row's commit holds only the files its named command rewrote, and re-running that command on the
   commit's parent gives the identical tree (D-07).
2. A `hand` row that touches a file an earlier `tool-only` row rewrote comes after that row (the one expected case at
   planning time: `solsys_code/tests/test_calendar_template.py`, the pin fix in 43-05).

## Commits

| seq | commit | kind | files | command | skip | suite_after |
| --- | --- | --- | --- | --- | --- | --- |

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
