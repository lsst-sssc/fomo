# Phase 42 Baseline: the one full-suite run every v2.4 re-verification report cites (D-11)

base: 1003b8d301535f510f8095277fd9b395cc493486
base_date: 2026-10-16
last_code_commit: 9517db00339f2d7118df300c7d298b9d2860c269 (docs(41.1-25): show the different-camera checkbox refusal in the campaign lifecycle notebook and re-execute it (WR-07, IN-09))
suite_head: e1956122b8d5320cd6fbf4470efbdeb93649d9c9
unit_suite: Ran 2649 tests in 16.621s, OK, exit 0 (command `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel`, log /home/tlister/tmp/phase42/logs/unit.log, wall 21s)
functional_suite: Ran 15 tests in 12.920s, OK, exit 0 (command `python manage.py test --tag functional`, log /home/tlister/tmp/phase42/logs/functional.log, wall 17s)
notebook_guard: Ran 38 tests in 0.391s, OK, exit 0 (command `python manage.py test solsys_code.tests.test_pre_executed_notebooks`, log /home/tlister/tmp/phase42/logs/notebook_guard.log, wall 2s)
status_before: 34 stale, 35 stale, 36 stale, 37 stale, 37.1 stale, 33 passed
fingerprint_preflight_34: exit 0, 35 covered files, v3 (a throwaway run over Phase 34's HEAD-existing moved files; nothing written)
manifest: 42-D04-MANIFEST.sha256 (222 files)

`suite_head` is the commit the suites ran at. Its code equals BASE: every commit between BASE and `suite_head` touches
only `.planning/`, so the three runs above describe BASE's code. No notebook was re-executed (D-07); the notebook guard
reads notebook JSON only.

Every refreshed report cites this run, plus whatever targeted test modules its verifier ran itself. A 42.1 code change
requires a new full run at the new HEAD, and the reports it touches must cite that run instead (D-11).
