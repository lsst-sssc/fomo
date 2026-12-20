---
status: complete
phase: 38-sync-with-main
source: [38-VERIFICATION.md]
started: 2026-10-08T00:40:00Z
updated: 2026-12-20T16:16:20.439Z
---

## Current Test

[testing complete]

## Tests

### 1. WR-01 decision — where local_settings.py lives
The merged settings import `fomo.local_settings` (branch commit c0f883d, deliberate per 36-REVIEW WR-32); main imports top-level `local_settings`. Neither docs/installation.rst nor the PR #43 body tells a host set up for main that the file must now live at src/fomo/local_settings.py, and a missing file falls back silently to dev defaults. (Carried unchanged from the first verification; src/fomo/settings.py not modified since.)
expected: Developer chooses: (a) document the location in docs/installation.rst and 38-PR43-BODY.md / PR #43, or (b) accept both locations during the transition. Either is a follow-up before PR #43 leaves draft.
result: issue
reported: "I think `local_settings.py` is supposed to be in src/fomo/ alongside `settings.py` - not sure why it's not in `main`"
severity: minor
decision: "(a) — src/fomo/local_settings.py is the canonical location; main's bare `from local_settings import *` only ever found it via sys.path (repo root), the branch's `from fomo.local_settings import *` pins it. Follow-up: document the location in docs/installation.rst and the PR #43 body."

### 2. WR-02 decision — no CI job runs TestEphemeris
No CI job runs `TestEphemeris` (tagged `ephemeris_segfault`); main's unit-test matrix ran it. Locked decision D-05 set the CI form `--exclude-tag functional --exclude-tag ephemeris_segfault`, and the phase implemented it exactly (the CI log on 846be34 shows that command in all three build jobs). (Carried unchanged; .github/workflows not modified since the first verification.)
expected: Developer decides whether to add a separate (possibly non-blocking) `python manage.py test --tag ephemeris_segfault` step, or accept the coverage loss as the cost of D-05.
result: pass
decision: "Accept the coverage loss — TestEphemeris segfaults the native ASSIST integrator anyway, so a CI step running it would not produce a usable signal. No separate step added."

### 3. Judgment-tier prohibitions — confirm from the session
Non-authoritative LLM verdicts flagged unverified-prohibition: (1) nothing installed before the developer confirmed the packages at 38-01 Task 2; (2) developer DB not migrated before a verified backup and never with the cron line active; (3) no live LCO/SOAR portal call, real email or heartbeat ping from an executor run; (4) downloaded tomtoolkit wheels only unzipped and diffed; (5) primary checkout never switched to issue37-code-only (38-04 and 38-06).
expected: Developer confirms each from memory of the session. Verifier evidence: SUMMARYs record `approve` and `publish` verbatim; backup src/fomo_db_20261007_pre_phase38.sqlite3 exists (mtime 11:10 PDT, after the 10:19 merge); crontab has no PHASE38-PAUSED line; HEAD's reflog for 2026-10-07 holds only commit entries (no checkout, switch, reset, rebase or amend), including through the 38-06 publish window.
result: pass
note: "Developer confirmed all five prohibitions from the session. On-disk evidence re-checked at UAT time: backup present (2026-10-07 11:10), crontab has 0 PHASE38 lines, every 2026-10-07 HEAD reflog entry is a plain commit (plus the 10:19 commit (merge))."

### 4. WR-01 (2026-10-08 review) — keep or fix the PR #58 sentence in the installation warning
expected: PR #58 is still OPEN and origin/main still has the bare `from local_settings import *`, so the sentence added by 38-07 (`a060f9d`) is false today, though no must-have asserts it and the commits are unpushed. Either accept it as forward-looking (override) or make a one-line docs fix before the next push or snapshot refresh. Source: 38-VERIFICATION.md (2026-10-08, human item 1), 38-REVIEW.md WR-01/WR-02.
result: pass
decision: "pass (the first option) — keep the sentence as a forward-looking statement; override recorded. PR #58 (production-deploy → main) standardises src/fomo/local_settings.py on main; until it merges, main still has the bare import. Advisory WR-02 (keep the absolute `fomo.local_settings` import when PR #58's settings.py conflict is resolved) is recorded in STATE.md Operator Next Steps."

### 5. main has moved since the merge — how to read the truths that compare the branch with main
main has moved since Phase 38's merge. Decide how the truths that compare this branch with `main` are read. origin/main was a910c178 when Phase 38 merged it (e12158c, 2026-10-07). It is now e232274e (PR #79, tomtoolkit-3.2.2, 2026-12-17; `git ls-remote` agrees), 51 commits further on. Affected: the phase goal ('carries everything `main` already has'); ROADMAP SC 1 (`git merge-base --is-ancestor origin/main HEAD`); SYNC-01 ('no `main` commit since 756680f is missing'); 38-01 truth 4 (same check); 38-03 truth 2 (`git diff origin/main -- pyproject.toml` adds only `timezonefinder>=6.0`); 38-02 truth 7 (`git diff --numstat origin/main -- .github/workflows` is one line per file); 38-04 truth 4 (origin/main is an ancestor of origin/issue37-code-only); and the 'as `main` has it' clause of SYNC-03 (`ruff>=0.16`).
expected: Reading 1, main at the merge (a910c17): every one of these holds. a910c17 and fb07a66 are ancestors of HEAD; e12158c's parents are 088f73b and a910c17; `git diff a910c17 HEAD -- pyproject.toml` adds exactly one versioned line (`timezonefinder>=6.0`) and removes none; the workflow numstat against a910c17 is smoke-test 1/1 and testing-and-coverage 2/1 (the extra line is SPEED-03's `coverage combine`, recorded as superseded); a910c17 is an ancestor of origin/issue37-code-only. Reading 2, origin/main today (e232274e): `git merge-base --is-ancestor origin/main HEAD` fails and 51 main commits are missing (merge base is still a910c17). main now has `requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, a `deploy` extra with gunicorn, `ruff>=0.17.6` and ruff-pre-commit rev v0.17.6, `factory_boy >=3.3.3`, setuptools>=84.2.1, PR #58's settings.py (relative local_settings import, whitenoise), and CI changes (job timeouts, a Python 3.11/3.12/3.14 matrix, an ObsCodes seed step). On both readings, these hold: no floor in pyproject.toml is higher than main's, `.copier-answers.yml` is v2.2.0, the hook ids are the same, the PR template and `src/_static/` ignore are present, CI uses the Django runner with coverage, and the URL route strings are main's plus the branch's three. Choose one: (a) accept these truths as true at the merge (Reading 1, the evidence above). Then record main's move as the input to the next sync (a new phase or a follow-up milestone item), together with the WR-02 advisory and the tomtoolkit-floor reliance item. Or (b) treat today's distance as a gap in this milestone and plan a second sync with main before v2.5 closes.
why_human: Most of the wording does not say whether 'main' means main at the merge or main as it moves. SC 1 pins the merge commit's parents to 'origin/main's head at merge time' but leaves the is-ancestor check unpinned, and SYNC-01's 'no main commit ... is missing' has no date. No decision has changed these truths, so 'superseded' does not apply. Whether v2.5 owes a second sync is a release-planning call.
source: 38-VERIFICATION.md (2026-12-20 re-verification at HEAD 025b4ff7, human item 1)
result: pass
decision: "(a) — accepted on Reading 1: the truths that compare the branch with `main` are read against main at the merge (a910c17), where every one holds, so main's move to e232274e (51 commits, PR #79) is not a Phase 38 gap. Developer decision 2026-12-20: no milestone is planned after v2.5, so the second sync with main is done now, as a new v2.5 phase added before the milestone closes, rather than deferred. Inputs to that phase: main's new floors (`requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, `ruff>=0.17.6` with ruff-pre-commit rev v0.17.6, `factory_boy >=3.3.3`, setuptools>=84.2.1), the `deploy` extra, the CI changes (job timeouts, the Python 3.11/3.12/3.14 matrix, the ObsCodes seed step), PR #58's settings.py (keep the absolute `fomo.local_settings` import, 38-REVIEW WR-02), and the tomtoolkit-floor reliance item."

## Summary

total: 5
passed: 4
issues: 1
pending: 0
skipped: 0
blocked: 0

## Gaps

- gap_id: G-38-1
  truth: "docs/installation.rst and the PR #43 body (38-PR43-BODY.md) state that local_settings.py lives at src/fomo/local_settings.py, so a host set up for main (file at the repo root, found via the bare `from local_settings import *`) is told to move it before PR #43 merges"
  status: resolved
  resolved_by: 38-07-PLAN.md
  resolved_at: 2026-10-07
  reason: "User reported: I think `local_settings.py` is supposed to be in src/fomo/ alongside `settings.py` - not sure why it's not in `main`. Decision (a): src/fomo/ is canonical; the documentation follow-up WR-01 names is still outstanding."
  severity: minor
  test: 1
  root_cause: "Branch commit c0f883d (36-REVIEW WR-32) changed src/fomo/settings.py from main's bare `from local_settings import *` (resolved via sys.path, i.e. wherever `python manage.py` is run from — the repo root on hosts set up for main) to `from fomo.local_settings import *`, which only resolves src/fomo/local_settings.py. The two documents a deploying host reads were not updated to say so: docs/installation.rst:115 names `local_settings.py` with no path, and 38-PR43-BODY.md:45 (the PR #43 'Settings' checklist line) lists the new settings a deployment must mirror but not that the file's required location changed. A host that keeps the file at the repo root gets no error — the ImportError guard swallows exactly the missing-module case — and silently runs every dev default."
  artifacts:
    - path: "docs/installation.rst"
      issue: "line 115 says 'in this host's local_settings.py' with no path; nothing in the Installation guide states the file lives at src/fomo/local_settings.py alongside settings.py"
    - path: ".planning/phases/38-sync-with-main/38-PR43-BODY.md"
      issue: "line 45 (Settings checklist) calls out new settings to mirror but not the import-path change from `local_settings` to `fomo.local_settings`; the live PR #43 body (draft) carries the same omission"
  missing:
    - "docs/installation.rst: state that production overrides go in src/fomo/local_settings.py (next to settings.py, gitignored), and that FOMO imports it as fomo.local_settings so a file at the repo root is no longer found"
    - "38-PR43-BODY.md Settings line: add that the local_settings import moved to fomo.local_settings (c0f883d), so a host upgraded from main must move its file from the repo root to src/fomo/"
    - "Mirror the 38-PR43-BODY.md change onto the live PR #43 body (externally visible — confirm with the developer before editing the PR)"
  debug_session: ".planning/debug/local-settings-location-undocumented.md"
