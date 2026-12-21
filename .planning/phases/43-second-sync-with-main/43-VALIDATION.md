---
phase: "43"
slug: "second-sync-with-main"
# status lifecycle: draft (seeded by plan-phase) → validated (set by validate-phase §6)
# audit-milestone §5.5 distinguishes NOT-VALIDATED (draft) from PARTIAL (validated + nyquist_compliant: false) (#2117)
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-12-20"
---

# Phase 43 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.
> Source: `43-RESEARCH.md`, section "Validation Architecture".
> Reconciled with `43-CONTEXT.md` on 2026-12-20 (its "Post-research notes"): the requirement ids are SYNC-09 to SYNC-25 as written in `.planning/REQUIREMENTS.md`; the CI unit-test step has `coverage combine` and no `coverage erase` (D-09); the hand-fix commit and the two tool-only commits use `SKIP=django-test` with the suite run by hand and its result line recorded in the ledger (D-07, D-30); the snapshot merge into `issue37-code-only` is `git merge -s ours` of the merged hash (D-18); the fresh-environment check asserts a final tomtoolkit release (D-12).
> Reconciled with the plans on 2026-12-21: `src/fomo/local_settings.py` is ignored by git, so SYNC-22 compares its sha256 and modification time with the baseline plan 43-01 records, not `git status`; the tool-only `ruff` commit is made with `SKIP=django-test,ruff-format`, because the `ruff-format` hook would otherwise reformat two of its staged files inside that commit (their reformat is the next tool-only commit); `43-check.sh` also carries checks for SYNC-16 (no new skips) and SYNC-23 (snapshot leak and equality).

In this file, *the merged hash* is `main`'s head at the time of the merge and *the pre-merge head* is the branch head the merge started from; both are recorded in `43-COMMIT-LEDGER.md` (`e232274e` for the merged hash at planning time).

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Django test runner (`python manage.py test`), the only runner (CLAUDE.md); Django 5.2, tomtoolkit 3.2.2 once the working environment is upgraded; coverage 7 |
| **Config file** | `pyproject.toml` (`[tool.coverage.run]`); `src/fomo/settings.py` (the test-only block above the `local_settings` import) |
| **Quick run command** | `python manage.py test solsys_code.tests.test_calendar_template.EventFormHeaderMatchesUpstreamTest solsys_code.solsys_code_observatory.tests.test_utils solsys_code.tests.test_runbook_fresh_host solsys_code.tests.test_check_unattended solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_settings_test_overrides solsys_code.tests.test_pre_executed_notebooks` |
| **Hook command** | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel` (what `django-test` runs; 2690 tests in the rehearsal) |
| **Full suite command** | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` (2708 tests in the rehearsal), then `python manage.py test --tag functional` (15 tests; needs `playwright install chromium` in that environment) |
| **Estimated runtime** | quick under 30 seconds; full unit suite about 20 to 30 seconds on Python 3.11 and about 100 seconds on 3.14; `django-test` hook about 80 seconds under `pre-commit`; functional suite about 20 seconds |

The working environment cannot run the suite between the merge commit and its own upgrade: every test process fails on `No module named 'whitenoise'`. Until the upgrade, checks are git and shell evidence (`43-check.sh`, greps, `manage.py check`), not suite runs.

---

## Sampling Rate

- **After every task commit:** the task's own targeted command (a quick-command subset, a `43-check.sh` check or a grep), plus `git status --short` and `git branch --show-current`
- **After every plan wave:** once the working environment is upgraded, the hook command; before it, `SKIP=django-test pre-commit run --all-files`
- **Before `/gsd-verify-work`:** the full suite and the functional suite green in the brand-new Python 3.11 environment (D-12); the unit suite green on Python 3.14 (D-13); `pre-commit run ruff --all-files` and `pre-commit run ruff-format --all-files` clean; `bash .planning/phases/43-second-sync-with-main/43-check.sh` with every check passing; `gh pr checks 43` all passing
- **Max feedback latency:** 80 seconds (the `django-test` hook); 100 seconds for the 3.14 unit run

---

## Per-Task Verification Map

Task ids, plans and waves are filled in when the plans exist; the rows below are per requirement.

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| set at planning | — | — | SYNC-09 | — | N/A | git evidence | `git cat-file -p <merge commit>` shows two `parent` lines (the pre-merge head, the merged hash); `git merge-base --is-ancestor <merged hash> HEAD`; `43-check.sh` compares the merge commit's tree with a fresh `git merge-tree` of its parents outside the conflicted files | ❌ W0 (`43-check.sh`) | ⬜ pending |
| set at planning | — | — | SYNC-10 | — | The absolute `fomo.local_settings` import and its `exc.name` guard survive, so a checkout without the file still starts | unit + grep + developer checkpoint | `python manage.py test solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_settings_test_overrides`; `grep -n 'from fomo.local_settings import' src/fomo/settings.py`; `grep -n 'from datetime import UTC, date, timedelta' solsys_code/views.py` | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-11 | — | N/A | git evidence | `git diff <merged hash>:pyproject.toml HEAD:pyproject.toml` lists only the branch-only lines (`43-check.sh`) | ❌ W0 | ⬜ pending |
| set at planning | — | — | SYNC-12 | — | N/A | hook run | `grep -c 'rev: v0.17.6' .pre-commit-config.yaml` prints 2; `pre-commit run ruff --all-files && pre-commit run ruff-format --all-files` exit 0 and `git diff --quiet` afterwards | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-13 | — | N/A | git evidence | for each tool-only commit: `git diff --stat <parent> <commit>` lists only `.py` files, and the named command run on the parent's tree in a throwaway worktree gives `git write-tree` equal to `<commit>^{tree}` (`43-check.sh`) | ❌ W0 | ⬜ pending |
| set at planning | — | — | SYNC-14 | — | N/A | hook + unit | `pre-commit run ruff --files <the two files>` and `pre-commit run ruff-format --files <the two files>` pass; `python manage.py test solsys_code.solsys_code_observatory.tests.test_utils solsys_code.tests.test_pre_executed_notebooks` | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-15 | — | N/A | grep + hook | one grep per divergence in the list (`43-check.sh`); `pre-commit run check-github-workflows --all-files` | ❌ W0 | ⬜ pending |
| set at planning | — | — | SYNC-16 | — | N/A | environment + suite | in the fresh environment: `pip show tomtoolkit whitenoise ruff`; both full-suite commands end `OK`; `git diff <pre-merge head> HEAD -- solsys_code` adds no skip, `expectedFailure` or exclusion tag beyond what `main` brought | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-17 | — | N/A | unit + note | `python manage.py test solsys_code.tests.test_calendar_template.EventFormHeaderMatchesUpstreamTest`; `43-OVERRIDE-COMPARISON.md` exists and names all five files | ✅ (test) | ⬜ pending |
| set at planning | — | — | SYNC-18 | — | N/A | environment + suite | in a `uv venv --python 3.14` environment: `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` ends `OK` | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-19 | — | The backup is taken and checked before the real migrate; no database or backup file is tracked by git | shell + developer checkpoint | `PRAGMA integrity_check` on the backup prints `ok`; `python manage.py migrate --check` exits 0; the per-user query of research item 9 lists only `NON_SIDEREAL`; `git check-ignore` on the backup path | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-20 | — | The crontab is restored exactly; no secret from it is printed into a tracked file | shell | `cmp -s <saved copy> <(crontab -l)`; no paused-marker line in `crontab -l` | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-21 | — | Doc examples carry placeholders only (no key, no heartbeat address) | unit + docs build | `python manage.py test solsys_code.tests.test_runbook_fresh_host solsys_code.tests.test_check_unattended`; the CI docs `build` check | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-22 | — | `DEBUG=False` comes from a scratch settings module; `local_settings.py` and the developer database are not written | developer checkpoint + shell | `curl -s -o /dev/null -w '%{http_code}'` for `/`, `/calendar/`, `/campaigns/`, `/targets/` and one static file; `stat -c %y` of `~/.config/systemd/user/fomo.service` and `~/.cache/sorcha/ObsCodes.json` before and after; sha256 and modification time of `src/fomo/local_settings.py` equal to the plan 43-01 baseline (the file is ignored by git, so `git status` cannot show a change) | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-23 | — | The snapshot holds nothing under `.planning/`, no database, no `local_settings.py`, no `reqgroup_*.json` or `proposal_*.json` | git + gh + developer checkpoint | the snapshot leak check of research item 13; `git diff --quiet <synced branch commit> origin/issue37-code-only -- . ':(exclude).planning'`; `gh pr checks 43`; `gh pr view 43 --json isDraft` | ✅ | ⬜ pending |
| set at planning | — | — | SYNC-24 | — | N/A | grep | `grep -rn -E '0\.16|3\.10|py310' CLAUDE.md .planning/codebase` reports only history lines the plan chose to keep (`43-check.sh`) | ❌ W0 | ⬜ pending |
| set at planning | — | — | SYNC-25 | — | The ledger holds hashes and commands only, no secret | git evidence | every hash in `43-COMMIT-LEDGER.md` resolves (`git cat-file -e`), and each row's kind matches what `git diff --stat` shows for it (`43-check.sh`) | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `.planning/phases/43-second-sync-with-main/43-check.sh` — a shell script in the manner of `42-check.sh` (`bash 43-check.sh <check>`), holding the git-evidence checks for SYNC-09, SYNC-11, SYNC-13, SYNC-15, SYNC-16 (no new skips), SYNC-23 (snapshot leak and equality), SYNC-24 and SYNC-25. It imports no Django and opens no database. It can be written before the merge and run as each commit lands.
- [ ] `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` — started by the merge task (the merged hash, the pre-merge head, the merge commit) and added to by every later task that commits outside `.planning/`.

No new Django test file is needed: every behaviour-level requirement is covered by an existing test class, each seen green in the research rehearsal after the two suite fixes.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| The resolved diff of each conflicting file is what the developer wants in the merge commit | SYNC-09, SYNC-10 | D-02: the developer approves before the commit | The merge task stops with `git status` and `git diff --cached` for each conflicting file and the recorded merged hash; the developer types "approved" or describes changes |
| The cron line is paused and restored, and the developer knows when | SYNC-20 | D-17: each missed tick is a missed heartbeat ping | The pause task prints the start time, the dry run of the install, then the end time; the developer confirms the restored `crontab -l` |
| The real database migrate | SYNC-19 | D-15: costly to undo | The trial's result on the scratch copy is shown first; the developer approves before the real migrate |
| A Python 3.14 failure inside a branch-only package | SYNC-18 | D-14: the developer chooses; nothing is pinned or dropped without that | Only if it happens: the task stops with the failure, the package and version, and the choices it can see |
| The branch under gunicorn with `DEBUG=False` | SYNC-22 | D-25: for the developer's eyes | The task starts gunicorn on a spare port and gives the addresses; the developer looks at the calendar, the campaign pages, the target list and the front page, then the task stops the process |
| The PR body's v2.5 section, the snapshot and both pushes | SYNC-23 | D-18, D-19, D-21: published and costly to undo | The task shows `43-PR43-BODY.md`, the snapshot commit's `git diff --stat` and the two push commands; the developer approves before any push or PR edit |
| The two operations pages read as one procedure | SYNC-21 | Prose judgement | The developer reads the new cron section of `docs/deploy/gunicorn_systemd.rst` and the runbook's link back at the phase UAT |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 100s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
