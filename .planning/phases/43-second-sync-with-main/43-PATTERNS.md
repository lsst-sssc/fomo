# Phase 43: Second sync with main - Pattern Map

**Mapped:** 2026-12-20
**Files analyzed:** 22 (new or modified)
**Analogs found:** 22 / 22 (most are Phase 38 / 42 / 42.1 phase files, not application code)

Every analog path below is git-tracked. `main`-only files are read with `git show origin/main:<path>`.

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `.planning/phases/43-second-sync-with-main/43-check.sh` | utility (shell check script) | batch | `.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh` | exact |
| `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` | doc (ledger) | transform | `42-REVERIFY-LEDGER.md` (key: value header) and `42.1-BASELINE.md` (hash plus command plus result lines) | role-match |
| `.planning/phases/43-second-sync-with-main/43-OVERRIDE-COMPARISON.md` | doc (comparison note) | transform | `.planning/phases/38-sync-with-main/38-OVERRIDE-COMPARISON.md` | exact |
| `.planning/phases/43-second-sync-with-main/43-PR43-BODY.md` | doc (PR body) | request-response | `.planning/phases/38-sync-with-main/38-PR43-BODY.md` | exact |
| Merge task (merge, resolve four conflicts, approval checkpoint) | plan task | event-driven | `38-01-PLAN.md` Tasks 1 to 3 | exact |
| Cron pause, env upgrade, backup, migrate, restore | plan task | batch | `38-01-PLAN.md` Task 1 step 3, `38-03-PLAN.md` Tasks 1 and 2 | exact |
| Fresh Python 3.11 / 3.14 environment proof | plan task | batch | `38-03-PLAN.md` Task 1 and its `<automated>` block | exact |
| Snapshot worktree, approval checkpoint, push, CI proof | plan task | event-driven | `38-04-PLAN.md` Tasks 1 to 3; `38-06-PLAN.md` Tasks 1 to 3 | exact |
| `solsys_code/tests/test_calendar_template.py` (`EventFormHeaderMatchesUpstreamTest` pin) | test | request-response | the class itself, lines 2151 to 2330 | exact |
| `solsys_code/tests/data/event_form_vs_tomtoolkit_3_1_0.diff` (renamed) | test fixture | transform | itself | exact |
| `src/templates/tom_calendar/partials/event_form.html` (header text names 3.1.0) | template | transform | itself, lines 1 to 12 | exact |
| `solsys_code/solsys_code_observatory/tests/test_utils.py` (hand lint fix) | test | CRUD | lines 103 to 104 and 158 to 159 | exact |
| `solsys_code/tests/test_pre_executed_notebooks.py` (hand lint fix) | test | transform | line 313 | exact |
| `docs/deploy/gunicorn_systemd.rst` (cron section added) | doc | transform | `git show origin/main:docs/deploy/gunicorn_systemd.rst` | exact |
| `docs/runbooks/telescope_runs_calendar.rst` (link back) | doc | transform | itself, "Setting it up on a fresh host" | exact |
| `deploy/cron/fomo.crontab.example` (add `refresh_obscodes`, fix lock wording) | config | batch | itself | exact |
| `solsys_code/tests/test_runbook_fresh_host.py`, `test_check_unattended.py` | test | transform | pin the docs above; read-only constraints | exact |
| `CLAUDE.md` wording commit | doc | transform | `38-02-SUMMARY.md` Task 3 | exact |
| `.planning/codebase/STACK.md`, `CONVENTIONS.md` | doc | transform | `38-02-SUMMARY.md` Task 3 | exact |
| `pyproject.toml`, `.pre-commit-config.yaml`, `src/fomo/settings.py`, `solsys_code/views.py` | config (conflict resolution) | transform | `origin/main` versions plus the D-04 keep-both list | role-match |
| Tool-only ruff commits | commit | batch | `38-02-SUMMARY.md` commit 1 (`ff8dd3c`) | exact |
| `.planning/REQUIREMENTS.md` SYNC-09 to SYNC-25 | doc | CRUD | already written 2026-12-20; nothing to copy | n/a |

## Pattern Assignments

### `43-check.sh` (utility, batch)

**Analog:** `.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh` (860 lines; read lines 1 to 60 only)

**Header, usage block and exit-code contract** (lines 1 to 26): the file opens with a comment that says what the checks never do, then a `Usage:` list of check ids, then the output contract. Copy this form.
```bash
#!/usr/bin/env bash
# Phase 42 (Re-verify the v2.4 Phases) validation checks.
# ... never import Django or solsys_code, never open src/fomo_db.sqlite3 and never print, log or write the API key.
# Usage: bash 42-check.sh <check> [args] [<check> [args]]...     (or `all`)
# Output: `OK <label>` for each passing check (the label is the id plus its arguments, e.g. `OK V4 34 post`),
# else one `FAIL <label> <item> <why>` line per problem.
# Exit status: 0 every check passed, 1 at least one FAIL line, 2 setup failure ..., unknown id or bad argument
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
```

**Pins written once** (lines 29 to 40): `BASE=<40-char hash>`, `P=.planning/phases/...`, `ABS=/home/tlister/git/fomo_devel`. For 43 the pin is the merged `main` hash (D-05, D-30) and the pre-merge head.

**Helpers** (lines 55 to 63):
```bash
gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }
FAILS=0
fail() { echo "FAIL $LABEL $*"; FAILS=$((FAILS + 1)); }
```
Use the absolute v24 node path (memory: shell default node is sometimes v14).

Suggested Phase 43 check ids, same style: merged hash is an ancestor of HEAD; merge commit has two parents and its tree differs from `git merge-tree` only in the four resolved files; no `.planning/` path in the snapshot tree; ledger kinds match `git show --stat` (a "tool-only" commit holds no hand edit); crontab equals the saved copy.

---

### `43-COMMIT-LEDGER.md` (doc, transform)

**Analogs:** `42-REVERIFY-LEDGER.md` (header keys) and `42.1-BASELINE.md` (one record per commit with hash, command, result).

**Header form** (42-REVERIFY-LEDGER.md lines 1 to 8):
```
base: 1003b8d301535f510f8095277fd9b395cc493486
score_rule: "..."
## Phase 34
archived_dir: ...
```
Plain `key: value` lines, no table, so a later phase can read them by `grep`. Use `merged_main: <hash>`, `pre_merge_head: <hash>`, `merge_commit: <hash>`.

**Per-record form** (42.1-BASELINE.md lines 1 to 12): `unit_suite: Ran 2708 tests in 21.602s, OK, exit 0 (command \`...\`, log /home/tlister/tmp/..., wall 27s)` and the bullet form `  - WR-01 (warning): fix-now -- ... 3c64c8b1`. For 43 write one bullet per commit: `<hash> kind: tool-only | hand | merge | docs | planning -- command: \`pre-commit run ruff --all-files\` -- suite: Ran N tests ... OK`. The three `SKIP=django-test` commits record why and the by-hand suite result line (RESEARCH item 5).

---

### `43-OVERRIDE-COMPARISON.md` (doc, transform)

**Analog:** `38-OVERRIDE-COMPARISON.md` (42 lines). Copy the section order exactly: title line naming the plan and date, `## Method`, `## The three tom_calendar overrides` (table with columns `FOMO file | Upstream path (in the wheel) | Upstream changed <old> to <new>? | How FOMO's copy differs`), a "What the next phase needs" bullet list, `## Other FOMO overrides of tomtoolkit templates` (a second table, plus the count of files under `src/templates/`), `## Conclusion`.

**Method excerpt to repeat with 3.1.0 as the old version and 3.2.2 as the new one:**
```
- Downloaded the `tomtoolkit==3.0.1` and `tomtoolkit==3.1.0` wheels with `pip download --no-deps --only-binary :all:`, each into its own new directory under `$HOME/tmp/phase38-wheels/`, and unpacked each into its own new directory with `python -I -m zipfile -e`, run from the repo root. Nothing from the wheels was imported, installed or executed; they were only compared with `diff`/`cmp`.
- `diff -rq -x __pycache__` of the 3.1.0 wheel's `tom_calendar/` against the `tom_calendar/` installed in the dev venv ...
```
Rows: `solsys_code/calendar_urls.py`, `src/templates/tom_calendar/partials/calendar.html`, `src/templates/tom_calendar/partials/event_form.html`, `src/templates/tom_common/index.html`, `src/templates/tom_targets/partials/module_buttons.html`. RESEARCH already found `event_form.html` byte-identical between 3.1.0 and 3.2.2. The Phase 38 note's two carried observations (Bootstrap 4 class names; `data-bs-url` against `data-url`) can be re-checked rather than re-derived. Use the unattended-safe download rule: each wheel in its own empty directory, `python -I`.

---

### `43-PR43-BODY.md` (doc, request-response)

**Analog:** `38-PR43-BODY.md` (47 lines). Keep its headings: `## Change Description`, `## Solution Description` (with `###` subsections), `## Code Quality`, `## FOMO-Specific Checklist`. Keep the v2.4 sections; D-19 asks for one short v2.5 section.

**Sentences to change** (lines 5 to 9):
```
As of v2.5 Phase 38 the branch also carries main's tooling (tomtoolkit 3.1.0, tom_jpl 0.3.0, ruff 0.16.9, ...
**This PR stays a draft until v2.5's Phases 39-42 land.**
```
Replace the tooling list with the new floors (D-06) and the draft sentence with one that is true. Code Quality line `(ruff 0.16.9 through \`pre-commit run\`)` becomes 0.17.6. The Settings checklist item about `fomo.local_settings` versus main's relative import still applies unchanged (main's wording differs; keep the absolute import, D-04). The Dependencies item lists `timezonefinder`; add nothing else (D-06).

---

### Merge task with approval checkpoint

**Analog:** `38-01-PLAN.md`.

**Task layout:** Task 1 is `<task type="tracer">` ("merge origin/main and resolve the conflicts, staged but not committed"); Task 2 is `<task type="checkpoint:decision" gate="blocking-human">`; Task 3 is `<task type="auto">` (install floors, prove the staged tree, commit, run the full suite). Phase 43 swaps "nine conflicts" for four.

**Checkpoint form** (38-01-PLAN.md lines 294 to 332):
```
<task type="checkpoint:decision" gate="blocking-human">
  <name>Task 2: developer approves the staged resolution (D-01) and confirms the packages before install</name>
  <read_first> ...MERGE-RESOLUTION.diff ... </read_first>
  <decision>Commit the staged merge as resolved, and allow Task 3 to install ...?</decision>
  <context> Show the developer, inline: (a) `git status --short`; (b) `git diff --cached --stat`; (c) the full `git diff --cached -- <paths>` ... (e) whether origin/main moved ...
    Reversibility (D-01): costly -- once pushed ..., the merge commit is a published parent of every later commit; undo means `git revert -m 1` plus a re-merge.
    While this checkpoint waits, MERGE_HEAD exists: no `git commit` of any kind (including GSD state or doc commits) may run ...
  </context>
  <options> approve / revise / abort ... </options>
  <acceptance_criteria>
    - The developer's answer ... is recorded verbatim in the SUMMARY.
    - At the moment of the answer, `git rev-parse HEAD` equals the pre-merge head and MERGE_HEAD exists.
  </acceptance_criteria>
  <resume-signal>Type "approve", "revise: <file and change>", or "abort"</resume-signal>
</task>
```
Abort option text: `git merge --abort` returns the tree to the pre-merge head.

**Commit form for the merge** (38-04-PLAN.md line 133 shows the same environment variable use): `SKIP=django-test,ruff,ruff-format git commit` (D-03). Add to the checkpoint that CLAUDE.md's `local_settings.py` line merges without conflict and is corrected later (CONTEXT post-research note).

**Pre-merge steps to repeat** (38-01-PLAN.md line 210): `git fetch origin`; record `git rev-parse HEAD` and `git rev-parse origin/main` in the SUMMARY; if `origin/main` is not `e232274e`, re-run `git merge-tree --write-tree --name-only HEAD origin/main` and compare with the four predicted paths; if different, stop at a checkpoint (D-01). Every checkpoint run while the cron line is paused names the paused line and the restore command.

Also copy the plan front matter notes: worktree parallelism off (`use_worktrees` false for the phase, 38-01-PLAN.md lines 120 to 124), no push in this plan, and a package-legitimacy gate before any install.

---

### Cron pause, environment upgrade, backup, migrate, restore

**Analogs:** `38-01-PLAN.md` line 209 (pause), `38-03-PLAN.md` lines 134 to 136 and 185 and 201 (backup, migrate, restore).

**Pause recipe** (38-01-PLAN.md line 209, condensed): save `crontab -l` to `$HOME/tmp/phase38-crontab.bak`; count active lines containing `fomo_devel/manage.py run_unattended`; if not exactly one, stop at a blocking-human checkpoint; otherwise install a crontab identical except that the line is prefixed `#PHASE38-PAUSED `. Phase 43 uses `phase43` names. Also wait on the cron flock before upgrading (RESEARCH).

**Backup and migrate** (38-03-PLAN.md line 134): with `FOMO_DATABASE_PATH` unset, copy `src/fomo_db.sqlite3` to `src/fomo_db_$(date +%Y%m%d)_pre_phase43.sqlite3` using Python's `sqlite3.Connection.backup`, run `PRAGMA integrity_check` on the copy (must return `ok`), confirm `git check-ignore -q` matches (rule `fomo_db_20*.sqlite3`), then `python manage.py migrate`, then `python manage.py migrate --check` exits 0. Quote applied migration lines in the SUMMARY (here: `tom_common` 0007 to 0013, `tom_dataproducts` 0021). Add the D-15 trial first: same steps on a scratch copy through `FOMO_DATABASE_PATH`, in a throwaway environment. Add the D-16 check of each user's stored default target type against `settings.TARGET_TYPE` after each migrate.

**Automated check for the restore** (38-03-PLAN.md line 201):
```
crontab -l > "$HOME/tmp/phase38-crontab.now" && cmp -s "$HOME/tmp/phase38-crontab.now" "$HOME/tmp/phase38-crontab.bak" && ! grep -q '^#PHASE38-PAUSED ' "$HOME/tmp/phase38-crontab.now" && echo "OK: crontab restored"
```
Acceptance: `crontab -l` byte-identical to the saved copy. Phase 43 adds that the task tells the developer when the pause starts and ends (D-17) and prints a dry run of the install first.

---

### Fresh-environment proof

**Analog:** `38-03-PLAN.md` Task 1 `<automated>` (lines 134 to 160):
```
F="$HOME/venv/fomo_phase38_fresh/bin/python"; "$F" - <<'PY'
from importlib.metadata import version
def major_minor(name): return tuple(int(x) for x in version(name).split('.')[:2])
assert major_minor('tomtoolkit') >= (3, 1), version('tomtoolkit')
print('OK: fresh venv has tomtoolkit', version('tomtoolkit'), ...)
PY
"$F" -m pip check
```
Change the thresholds to tomtoolkit 3.2.2, whitenoise 6.12.0, ruff 0.17.6, a final release (no pre-release, CONTEXT post-research), Python 3.11. Then repeat with a 3.14 environment (D-13); a failure in `timezonefinder`, `h3`, `cffi`, `flatbuffers`, `tblib` or `graphifyy` stops at a checkpoint (D-14). Use a new empty directory under `$HOME/venv/`, install with `pip install -e '.[dev,deploy]'`.

---

### Snapshot worktree, checkpoint, push

**Analogs:** `38-04-PLAN.md` Tasks 1 to 3; `38-06-PLAN.md` (same shape, re-snapshot).

**Worktree steps** (38-04-PLAN.md lines 130 to 137):
```
1. Primary checkout: `git branch --show-current` (issue37-telescope-runs-calendar) and `git status --porcelain -- . ':(exclude).planning'` empty. `git fetch origin`.
3. `git worktree add ../fomo_code_only issue37-code-only`, then `git -C ../fomo_code_only branch --show-current` must print issue37-code-only.
4. `SKIP=django-test git -C ../fomo_code_only merge -s ours --no-edit -m "Merge origin/main into issue37-code-only (tree superseded by the snapshot commit that follows)" origin/main`.
6. Leak check: `git -C ../fomo_code_only ls-files` must list no `.planning/` path, no `*.sqlite3`, no `local_settings.py` and no `reqgroup_*.json`.
7. `SKIP=django-test git -C ../fomo_code_only commit` with subject "Sync code-only branch with issue37-telescope-runs-calendar through ... (merged with main)"
```
Use the merged hash for `-s ours` (CONTEXT: "merge of the merged hash"). Final tree must equal the synced branch outside `.planning/`; the automated check at 38-04-PLAN.md line 141 uses `git -C ../fomo_code_only diff --quiet issue3...`.

**Checkpoint** (38-04-PLAN.md lines 164 to 196): `<task type="checkpoint:decision" gate="blocking-human">`, options `publish` / `revise` / `hold`, resume signal `Type "publish", "revise: <change>", or "hold"`. Context shows (a) count and first/last of commits not on origin (400 at planning), (b) `git log --oneline origin/issue37-code-only..issue37-code-only`, (c) `git diff --shortstat origin/main...issue37-code-only` and the leak result, (d) the full PR body. Reversibility line: "costly -- a pushed snapshot on a public PR branch can only be undone by a further commit or a force-push, which ... rules out". Acceptance: nothing pushed at the time of the answer, the two `origin/...` refs unchanged. Task 3 pushes both branches plainly (D-21), edits the PR body, confirms the PR is still a draft, proves CI on the PR push, removes the worktree. Phase 43 CI proof covers the three unit-test jobs (3.11, 3.12, 3.14), functional tests, pre-commit and the docs build.

---

### `EventFormHeaderMatchesUpstreamTest` pin fix (test, request-response)

**Analog:** the class at `solsys_code/tests/test_calendar_template.py` lines 2151 to 2330. Edit these places, nothing else:

- Line 2160: `PINNED_TOMTOOLKIT = '3.1.0'` becomes `'3.2.2'`.
- Line 2162: `SNAPSHOT = ... / 'data' / 'event_form_vs_tomtoolkit_3_1_0.diff'` becomes `event_form_vs_tomtoolkit_3_2_2.diff`. Rename the file with `git mv`, then regenerate (the hash line changes only if the header text changes). Regeneration command, from the test's own failure message (about lines 2296 to 2302):
```
python manage.py shell -c "from solsys_code.tests.test_calendar_template import EventFormHeaderMatchesUpstreamTest as T; T.SNAPSHOT.write_text(T.current_diff())"
```
- Line 2312: `header.replace('tomtoolkit 3.1.0', 'tomtoolkit 3.1.0 (an edited header)', 1)`: the hard-coded string must match the header text.
- Lines 2321 to 2329: the WR-03 test docstring says "pins tomtoolkit 3.1.0", and it patches `importlib.metadata.version` to `'3.1.1'`. Keep the patched value different from the new pin (use `'3.2.3'`) and update the docstring and the `assertIn('3.1.1', message)` to match.
- Line 2043 and 2351 docstrings mention 3.1.0 as upstream wording only; leave them unless the planner wants consistency (they do not affect the pin).

**Header consequence.** `test_header_names_the_pinned_upstream` (lines 2226 to 2238) asserts `f'tomtoolkit {self.PINNED_TOMTOOLKIT}'` is in the template header and that `'3.0.1'`, `'3.0.0a9'`, `'exact copy'` are not. So `src/templates/tom_calendar/partials/event_form.html` lines 3 to 12 must also change `tomtoolkit 3.1.0` to `tomtoolkit 3.2.2` and the snapshot path `event_form_vs_tomtoolkit_3_1_0.diff` to the new name (line 11). This changes the header hash on the snapshot's first line (`# header-sha256 d2f7e91f...`), which is why the snapshot is regenerated, not just renamed. The header text must stay free of `{%` and `#}` (lines 2236 to 2238). Order: this commit comes after both tool-only ruff commits (the file is one of the 43 rewritten; 120 `UP017`).

**Pin-test mechanics to keep:** the snapshot's first line must match `^# header-sha256 [0-9a-f]{64}$` (line 2308) and `current_diff()` (lines 2196 to 2199) builds `f'# header-sha256 {header_hash}\n' + normalized_upstream_diff(...)`.

---

### Hand lint fixes (test, CRUD / transform)

**`solsys_code/solsys_code_observatory/tests/test_utils.py`** lines 158 to 159 (two F821, undefined name `timezone`; `main` replaced the import with `UTC`, the file already imports `UTC`):
```python
self.assertEqual(obs.created, datetime(2019, 5, 25, 0, 11, 21, tzinfo=timezone.utc))
self.assertEqual(obs.modified, datetime(2026, 5, 26, 20, 34, 56, tzinfo=timezone.utc))
```
Fix: `tzinfo=UTC` on both. The merged-tree view of this file has `UTC` imported where line 1 on the branch is `from datetime import datetime, timezone`; the other two uses at lines 103 to 104 are rewritten by the tool-only hook, so the hand commit must touch only lines 158 to 159 (check the file on the merged tree before editing). Reference for the style: the same file after `main`'s rewrite.

**`solsys_code/tests/test_pre_executed_notebooks.py`** line 313 (SIM102, new in ruff 0.17.x). Current text, lines 311 to 316:
```python
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == 'shutil':
                if any(alias.name in (*FORBIDDEN_COPY_NAMES, '*') for alias in node.names):
                    problems.append(f'code cell {number} imports a shutil copy function; a notebook must never copy')
```
Fix (RESEARCH): fold the inner `if any(...)` into the `elif` condition joined by `and`, in parentheses, with the single `problems.append`. Lines stay within 120 columns (D-08, no ignore-list growth). Neither file is in CLAUDE.md's notebook map, so no paired doc. Commit both before the tool-only commits, with `SKIP=django-test`.

---

### `docs/deploy/gunicorn_systemd.rst` (doc, transform)

**Analog:** the file on `main` (`git show origin/main:docs/deploy/gunicorn_systemd.rst`). Its page title is "Single-host Deployment with gunicorn and systemd", and its last section is "Refreshing the MPC observatory codes" (about line 134). Add the new short section on the unattended cron line after that one, using the same heading underline style as the existing sections (read the file on the merged tree first for the exact underline characters). Link to the runbook with the Sphinx role used elsewhere in the docs (check `docs/index.rst:24` toctree and existing `:doc:` use), not a bare path. State each shared fact once (D-22). This file arrives from `main`, so the edit commit comes after the merge (D-24).

### `docs/runbooks/telescope_runs_calendar.rst` (doc, transform)

**Analog:** itself. Section "How do I run everything unattended?" and subsection "Setting it up on a fresh host". Step 1 is pinned: `test_runbook_fresh_host.py` has `test_step_one_is_about_ten_lines` (12-line cap), `test_step_one_keeps_the_sudo_note_for_the_log_directory`, `test_step_one_sets_both_directories_by_absolute_path` (tokens `FOMO_LOCK_DIR`, `FOMO_STATE_DIR`, `local_settings.py`, `/var/lock/fomo`, `reboot`, `mkdir -p`, line 78), `test_step_eight_still_refers_back_to_step_one`, and the 36-08 and 36-09 token and order gates. The link back to the deployment guide must go in a step other than step 1, or replace words without growing step 1 past 12 lines. Run `python manage.py test solsys_code.tests.test_runbook_fresh_host` after each edit.

### `deploy/cron/fomo.crontab.example` (config, batch)

**Analog:** itself. Add `main`'s monthly `refresh_obscodes` line (read it from `git show origin/main:docs/deploy/gunicorn_systemd.rst` and `git show origin/main:deploy/refresh_obscodes.sh`, not from memory). Header comment at lines 7 to 9 says `FOMO_LOCK_DIR ... still their defaults (/var/lock/fomo, ...)`; D-23 brings that in step with runbook step 1, which calls `/var/lock/fomo` unsafe after a reboot. Test pins: `test_check_unattended.py` reads the file at lines 632 and 685 and looks for the schedule line by `_TEMPLATE_SCHEDULE_PREFIX` (about line 636), then runs the 0/1/99 exit matrix on it (`test_committed_template_lock_held_exit_is_normalized_to_zero`). Do not change the `run_unattended` schedule line's start, its `flock -n -E 99` form or the `rc=0` grouping. Add new lines as comments or as a separate line that does not start with that prefix. Run `python manage.py test solsys_code.tests.test_check_unattended` after the edit.

---

### `CLAUDE.md` and `.planning/codebase/*.md` wording (doc, transform)

**Analog:** `38-02-SUMMARY.md` "Task 3: CLAUDE.md, installation, maps" (lines 93 to 99):
```
- CLAUDE.md: note now says `enforces (v0.16.9)`; the test command lines are the five from the plan ...; Key Dependencies names `tomtoolkit>=3.1.0`, `tom_jpl>=0.3.0`, `ruff 0.16.9` ...
- `.planning/codebase/STACK.md` and `CONVENTIONS.md` updated for the same stale lines (A9) so the next `generate-claude-md` does not bring them back.
- Runbook check: `python manage.py check` reports only `urls.W005` ..., so `docs/runbooks/telescope_runs_calendar.rst` is unchanged.
```
38-02 made five commits, each with `SKIP=django-test`: reformat, hand lint fix, CI and hooks, notebook marks, then docs (hashes `ff8dd3c`, `398fa26`, `d535ef4`, `1ac9a50`, `22e1b0a`). Phase 43's order differs (hand fix first, see CONTEXT post-research) but the split into one commit per kind is the same.

Phase 43 wording edits: every `v0.16.9` becomes `v0.17.6` (Commands comment, D-07 note, Technology Stack line `ruff 0.16.9`); Python range 3.10 to 3.12 becomes 3.11 to 3.14 (Runtime, Conventions "CI ... tests Python 3.10-3.12"); `tomtoolkit>=3.1.0` becomes `>=3.2.2`; add `whitenoise` and the `deploy` extra; correct the sentence saying the CI unit-test step has `coverage erase` (only the hook has it); fix the `local_settings.py` line (path `src/fomo/local_settings.py`, imported as `fomo.local_settings`); the "Target type" test caveat on the target list from `f2acfb89` if it is relevant. `.planning/codebase/STACK.md` and `CONVENTIONS.md` get the same lines. Per the paired-docs rule, none of the edited modules is in the notebook map; the runbook is edited anyway under D-22.

---

### Conflict resolutions (config, transform)

**Analog:** the staged files from `origin/main` plus the branch's kept lines (D-04). Read `git show origin/main:<path>` and the branch version at the checkpoint. Keep-both lists:

- `pyproject.toml`: `main`'s floors (D-06) and `deploy` extra; keep `timezonefinder>=6.0`, `tblib`, `graphifyy`, the wider `[tool.ruff] exclude`, and the `[tool.coverage.run]` keys `concurrency = ["multiprocessing", "thread"]` and `parallel = true`.
- `src/fomo/settings.py`: `main`'s WhiteNoise middleware and `WHITENOISE_ROOT`; keep the branch's absolute `from fomo.local_settings import *` with its `exc.name` guard (38-REVIEW WR-02) and the test-only cache and hasher block above it (CLAUDE.md "Testing").
- `solsys_code/views.py`: `main`'s `UTC` import plus the branch's own edits (the file has no remaining `timezone.utc` use that still compiles without a `timezone` import; check with `ruff check --select F821` read-only after resolution).
- Merge-faults no conflict marker shows (post-research): `test_utils.py` `timezone.utc` after `main` dropped the `timezone` import; look for the same kind of fault with `ruff check --no-fix --select F821 .` only if run through a read-only invocation, never `--fix`.

---

### Tool-only ruff commits (commit, batch)

**Analog:** `38-02-SUMMARY.md` commit 1 (`ff8dd3c`, "style: reformat with ruff 0.16.9 (ruff-format hook, no other change)"). Subject names the command and says no hand edit. Phase 43 sequence (RESEARCH item 5): `pre-commit run ruff --all-files` (exits 1 the first time, 955 fixed, 0 remaining), `git add -u`, run again (Passed), `SKIP=django-test git commit`; then the same for `ruff-format` (2 files). Run `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` by hand at each and put the result line in the ledger.

---

## Shared Patterns

### Commit hook handling
**Source:** CLAUDE.md "Conventions" plus memory (GSD commit helper times out).
**Apply to:** every commit in the phase.
- Never use `gsd_run query commit` for code commits (30 s cap against the roughly 80 s hook). Plain `git commit`, in the background for code.
- `.planning`-only commits: `SKIP=django-test git commit`.
- Deliberately red commits (hand lint fix, two tool-only commits): `SKIP=django-test`; the merge commit: `SKIP=django-test,ruff,ruff-format`.
- Run `git branch --show-current` before any branch-implicit command (CLAUDE.md "Conventions"); do it at the top of each merge, snapshot and push task, as 38-04-PLAN.md step 1 does.

### Checkpoint form
**Source:** `38-01-PLAN.md` lines 294 to 332 and `38-04-PLAN.md` lines 164 to 196.
**Apply to:** the merge approval, the 3.14 package failure stop (D-14), the real-database migrate if the trial surprises, and the push approval.
`<task type="checkpoint:decision" gate="blocking-human">` with `<decision>`, `<context>` (what to show, a `Reversibility:` line), `<options>` each with `<pros>`/`<cons>`, `<acceptance_criteria>` that includes "the developer's answer is recorded verbatim in the SUMMARY", and a `<resume-signal>`.

### Automated verify blocks
**Source:** `38-03-PLAN.md` lines 158 to 202.
**Apply to:** every auto task.
`<verify><automated>...</automated><fails_when>non-zero exit ... or no "OK: ..." line</fails_when></verify>`, each command printing an `OK:` line on success.

### Crontab pause and restore
**Source:** 38-01 line 209 and 38-03 line 201 (above).
**Apply to:** the one pause-window task (D-17), and every checkpoint that can fall inside it (name the paused line and the restore command).

### Read-only inspection of other versions
**Source:** 38-OVERRIDE-COMPARISON.md Method.
**Apply to:** wheel comparisons and any work on downloaded files: each download in its own new empty directory, `python -I`, nothing imported or executed.

### Planning-doc wording
**Source:** CLAUDE.md "Planning-doc terminology".
**Apply to:** every planning artifact above. "Create or update", never the database-jargon word; "model" for data models.

## No Analog Found

| File | Role | Data Flow | Reason |
|------|------|-----------|--------|
| Python 3.14 trial environment steps | plan task | batch | No earlier phase ran a second interpreter; reuse the fresh-environment recipe with a uv-fetched 3.14.8 (D-13) |
| Hand-run of gunicorn with `deploy/gunicorn.conf.py` on a non-6729 port (D-25) | plan task | request-response | Phase 38 had no deployment guide; read `git show origin/main:deploy/gunicorn.conf.py` and use RESEARCH's recipe |
| Scratch-copy migration trial (D-15, D-16) | plan task | batch | Phase 38 migrated the real database after a backup only; the trial reuses `FOMO_DATABASE_PATH` (`src/fomo/settings.py`, DATABASES NAME) |

## Metadata

**Analog search scope:** `.planning/phases/38-sync-with-main`, `42-re-verify-the-v2-4-phases`, `42.1-re-verification-fixes`, `solsys_code/tests`, `solsys_code/solsys_code_observatory/tests`, `src/templates/tom_calendar`, `deploy/`, `docs/runbooks`, `.planning/codebase`; `origin/main` via `git show`.
**Files scanned:** about 25 (large files read by line range or by `grep` first).
**Pattern extraction date:** 2026-12-20
