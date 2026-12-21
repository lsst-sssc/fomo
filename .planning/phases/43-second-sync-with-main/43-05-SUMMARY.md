---
phase: 43-second-sync-with-main
plan: 05
subsystem: testing
tags: [tomtoolkit, pin-test, snapshot, override-comparison, commit-ledger]
status: complete

requires:
  - phase: 43-04
    provides: ruff-clean tree with both tool-only commits in the ledger, one known red test (the event-form pin)
provides:
  - EventFormHeaderMatchesUpstreamTest pinned to tomtoolkit 3.2.2, snapshot renamed and regenerated, header comment updated
  - the django-test hook green again (first time since the merge), by-hand CI form ending OK
  - 43-OVERRIDE-COMPARISON.md (D-11): the five shadowed files against tomtoolkit 3.2.2, no hidden upstream change
  - ledger row 5 (hand, skip none)
affects: [43-06, 43-07, 44]

plan_head_before: 45e7374c520ebb72883734247cef0cdea9cb7437
plan_head_after: 7463e129ad758e17a6db6d85a3462d985b5f956d
actuals:
  tokens: 1093     # chars/4 over the realized non-.planning diff (4371 chars), same scale as the estimate
  tasks: 2
  commits: 3       # MEASURED: git rev-list --count plan_head_before..plan_head_after (1 code commit + 1 ledger commit + 1 comparison note commit; this SUMMARY's commit comes after)

tech-stack:
  added: []
  patterns:
    - "re-pin a pinned-upstream snapshot test: cmp the upstream file between versions, bump the pin, git mv the snapshot, regenerate it with the test's own command, check that only the header-hash line moved"

key-files:
  created:
    - .planning/phases/43-second-sync-with-main/43-OVERRIDE-COMPARISON.md
  modified:
    - solsys_code/tests/test_calendar_template.py
    - src/templates/tom_calendar/partials/event_form.html
    - solsys_code/tests/data/event_form_vs_tomtoolkit_3_2_2.diff
    - .planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md

key-decisions:
  - "The pin test was kept as designed (D-10): the version check still runs first, the snapshot equality is exact, nothing is skipped or tagged; only the pin, the snapshot name and content, the header text, the sibling test's hard-coded string and the WR-03 test's docstring changed."
  - "No override hides an upstream change (D-11): all five upstream counterparts are byte-identical between tomtoolkit 3.1.0 and 3.2.2, so nothing needed fixing and no checkpoint was returned."

requirements-completed: [SYNC-17, SYNC-16]

duration: 12 min
completed: 2026-12-21
---

# Phase 43 Plan 05: Re-pin the event-form snapshot to tomtoolkit 3.2.2 and compare the overrides Summary

The last test the tomtoolkit 3.2.2 upgrade broke is fixed in FOMO code without loosening it (the pin moved from 3.1.0 to 3.2.2 over a byte-identical upstream file), the hook is green again, and a D-11 note records that none of the five files FOMO shadows hides an upstream change.

## Performance

- **Duration:** 12 min
- **Tasks:** 2 of 2
- **Files modified:** 3 outside `.planning/` (one of them a rename), plus the ledger and the new comparison note

## Accomplishments

- Red first (`$HOME/tmp/phase43-05-red.txt`): `EventFormHeaderMatchesUpstreamTest` ran 7 tests, 1 failure, `AssertionError: '3.2.2' != '3.1.0'`, with the message "tomtoolkit 3.2.2 is installed but event_form.html is pinned against 3.1.0: the installed upstream tomtoolkit changed, not FOMO's body." It blames the upgrade, not FOMO's body, as designed.
- Upstream check (D-11): `cmp` of the installed 3.2.2 `tom_calendar/partials/event_form.html` against the 3.1.0 copy in `/home/tlister/venv/fomo_phase38_fresh` (its `tomtoolkit-3.1.0.dist-info` exists; read only) printed no difference: byte-identical. No checkpoint was needed.
- Four permitted edits in the test class: `PINNED_TOMTOOLKIT = '3.2.2'`; `SNAPSHOT` now `event_form_vs_tomtoolkit_3_2_2.diff`; `test_an_edited_header_no_longer_matches_the_pinned_snapshot` builds its replaced and replacement text from `PINNED_TOMTOOLKIT` (a one-line form would be 133 columns, so it uses a `pinned_name` local); the WR-03 test's docstring names `PINNED_TOMTOOLKIT` instead of 3.1.0 (its patched `'3.1.1'` and its three assertions untouched; `grep -cF "return_value='3.1.1'"` prints 1).
- Template header comment in `src/templates/tom_calendar/partials/event_form.html`: line 4 now reads "tomtoolkit 3.2.2 (Phase 39, WARN-01; re-pinned in Phase 43, upstream file unchanged since 3.1.0)." and the snapshot path names the 3.2.2 file; the numbered list 1 to 6 is untouched.
- Snapshot: `git mv` of the 3.1.0 file, then regenerated with the test's own command (never hand-edited). Header-hash line:
  - old: `# header-sha256 d2f7e91f92b94cf9dd73e073d55323483233809e42edbd0587bb1bd30b5e3401`
  - new: `# header-sha256 ff34e35172be485d82f7492dac336662f1d523baa31cd3ac1d1d18380b78e36f`
  - everything after line 1 is identical to the old file.
- Green: the class ran 7 tests, OK; both ruff hooks passed on the file and changed nothing; the by-hand CI form `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` ended `Ran 2708 tests in 17.931s` and `OK` (`$HOME/tmp/phase43-05-suite.log`).
- D-11 note `43-OVERRIDE-COMPARISON.md`: `diff -rq -x __pycache__` of `tom_calendar/` (3.1.0 against 3.2.2) reports only `tests.py`; `cmp` shows `tom_calendar/urls.py`, `calendar.html`, `event_form.html`, `tom_common/index.html` and `tom_targets/partials/module_buttons.html` byte-identical across the two versions. Conclusion: no override hides an upstream change. Of Phase 38's two carried observations, the Bootstrap 4 class names no longer hold (Phase 39 moved `calendar.html` to Bootstrap 5 names) and the `data-bs-url` against `data-url` one still holds. `find src/templates -type f` counts 27 files, four shadowing an upstream path.

## Task Commits

1. **Task 1 (tracer): re-pin to tomtoolkit 3.2.2** - `84560de7db20c8fdef49261ad7f366bdf7e66856` (fix), through the full `django-test` hook with no SKIP; ledger row `e92473dc` (row 5, kind `hand`, files 3, skip `none`)
2. **Task 2: 43-OVERRIDE-COMPARISON.md** - `7463e129ad758e17a6db6d85a3462d985b5f956d` (docs, `.planning`-only, `SKIP=django-test`)

**Plan metadata:** recorded in the `docs(43-05): plan summary` commit that follows this file.

## Checks

- `43-check.sh S25 S16`: `OK S25`, `OK S16`. `43-check.sh S13 S11` re-run at HEAD: `OK S13`, `OK S11`.
- Task 1's `<verify>` command, run in full after both commits, printed `OK: pin at 3.2.2, snapshot body unchanged, class and suite green, ledger row recorded`; Task 2's headings, five file names, both version names and the absence of main's environment path were checked by hand with the same greps and passed.
- The `django-test` hook ran in the pin commit and printed Passed (the first unskipped green hook since the merge).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] First `git commit` attempt failed because a stale path was in the `git add` list**
- **Found during:** Task 1 step 7
- **Issue:** `git add` was given the old `..._3_1_0.diff` path after `git mv`, which no longer exists in the working tree, so it aborted (`fatal: pathspec ... did not match any files`) before staging the other three paths; the commit then ran with only the rename staged, the other changes stashed by pre-commit, and the `django-test` hook failed (the suite ran against the old pin). No commit was created and the stash was restored.
- **Fix:** staged the test file, the template and the new snapshot path by name (the rename was already staged by `git mv`) and re-ran the commit; the hook passed.
- **Files modified:** none beyond the plan's list
- **Commit:** `84560de7`

**Total deviations:** 1 auto-fixed (1 blocking, a mis-built `git add` command, no change to content). **Impact:** none on the result; one extra ~80 second hook run.

## Authentication Gates

None.

## Known Stubs

None.

## Threat Flags

None. No new network endpoint, auth path or schema; the template change is inside a `{% comment %}` header.

## Issues Encountered

None beyond the deviation above.

## Next Phase Readiness

The hook is green, so every later code commit in Phase 43 runs it unskipped. Ready for 43-06.

## Self-Check: PASSED

- FOUND: `solsys_code/tests/data/event_form_vs_tomtoolkit_3_2_2.diff` (tracked; the 3.1.0 file is no longer tracked)
- FOUND: `.planning/phases/43-second-sync-with-main/43-OVERRIDE-COMPARISON.md`
- FOUND commits `84560de7`, `e92473dc`, `7463e129` (ancestors of HEAD)
