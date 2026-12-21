# Requirements: Telescope Runs Calendar — v2.5 Main Sync & Consolidation

**Defined:** 2026-10-06
**Core Value (this milestone):** The `issue37-telescope-runs-calendar` branch is back in step with `main` — same dependency floors, same tooling, same CI runner — and the debt v2.4 carried forward is either fixed or has a written disposition, so the next feature milestone starts from a current, clean base.

## v1 Requirements

Requirements for this milestone. Each maps to a roadmap phase.

### Sync with main (SYNC)

- [x] **SYNC-01**: `origin/main` is merged into `issue37-telescope-runs-calendar` with `git merge` (not rebase); the merge commit's parents are the branch head and `origin/main`'s head at merge time, and no `main` commit since the `756680f` merge base is missing from the branch history.
- [x] **SYNC-02**: `pyproject.toml` carries `main`'s dependency floors — `tomtoolkit>=3.1.0` and `tom_jpl>=0.3.0` — and the dev environment runs tomtoolkit 3.1.0 (`pip show tomtoolkit` reports 3.1.0 or later). No other version floor is raised beyond what `main` already requires.
- [x] **SYNC-03**: ruff is 0.16.9 everywhere it is referenced — `.pre-commit-config.yaml`'s `ruff-pre-commit` rev, the dev extra (`ruff>=0.16`, as `main` has it), and the lint/format commands and D-07 note in `CLAUDE.md` — and `pre-commit run ruff --all-files` and `pre-commit run ruff-format --all-files` are clean on the merged tree.
- [x] **SYNC-04**: The repository follows LINCC python-project-template v2.2.0 as `main` does (PR template, hooks, `.gitignore` for the collectstatic output directory), with no FOMO-specific file from the branch lost in the merge.
- [x] **SYNC-05**: CI (`.github/workflows/`) runs `python manage.py test solsys_code --exclude-tag=ephemeris_segfault` as `main` does, with `coverage` reporting; the pytest-based CI job is gone.
- [x] **SYNC-06**: The dead pytest configuration is removed — `[tool.pytest.ini_options]`, the `pytest`/`pytest-cov` dev extras, and the legacy `tests/` directory — and `CLAUDE.md`'s Testing section no longer describes a pytest suite as present.
- [x] **SYNC-07**: The full suite (`python manage.py test solsys_code --exclude-tag=ephemeris_segfault`) passes on the merged tree with tomtoolkit 3.1.0; any failure caused by a tomtoolkit 3.0.1→3.1.0 or `main` change is fixed in FOMO code, not by skipping the test.
- [x] **SYNC-08**: Draft PR #43's description is rewritten to describe what the branch delivers as of v2.4 (observation projector, allocation layer, unattended operation, tallies) and links `docs/runbooks/telescope_runs_calendar.rst`; the PR remains a draft.

#### Second sync — Phase 43, added 2026-12-20

Minted at planning from `.planning/phases/43-second-sync-with-main/43-CONTEXT.md` (D-01 to D-30) and `43-RESEARCH.md`. In SYNC-09 to SYNC-25, *the merged hash* is `main`'s head at the time of the merge, recorded in `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` (`e232274e` at planning time), and *the pre-merge head* is the branch head the merge started from, recorded in the same ledger. A move of `main` after the merge is neither a gap nor an owed sync (D-05). Counts given "at planning time" come from the research's scratch rehearsal and are re-measured when the task runs.

- [x] **SYNC-09**: `main`'s head at merge time (the merged hash) is merged into `issue37-telescope-runs-calendar` with `git merge` (not rebase) as one merge commit whose parents are the pre-merge head and the merged hash; `git merge-base --is-ancestor <merged hash> HEAD` exits 0; the merge commit holds `main`'s changes plus the resolutions of the files that conflicted at that hash and nothing else (no ruff rewrite, no hand lint fix, no wording edit outside a conflict hunk); the developer approved the resolved diff of each conflicting file before the commit. (D-01, D-02, D-03, D-05)
- [x] **SYNC-10**: The conflicts are resolved keeping both sides. For the four predicted at `e232274e`: `pyproject.toml` has every floor `main` has at the merged hash and the `deploy` extra, plus `timezonefinder>=6.0`, `tblib`, `graphifyy`, the branch's wider `[tool.ruff] exclude` list and the `[tool.coverage.run]` `concurrency` / `parallel` keys; `src/fomo/settings.py` has `main`'s WhiteNoise middleware lines and `WHITENOISE_ROOT` and the branch's absolute `from fomo.local_settings import *` with its `exc.name` guard, the test-only cache and hasher block still above that import; `solsys_code/views.py` has `main`'s `UTC` import and the branch's own changes; `CLAUDE.md` carries `main`'s CI-hardening sentence and the 3.11 to 3.14 wording inside the branch's list of deliberate divergences. `solsys_code.tests.test_settings_api_key_fold` and `solsys_code.tests.test_settings_test_overrides` pass. (D-04)
- [x] **SYNC-11**: `pyproject.toml` differs from `main`'s at the merged hash only by the branch-only additions (`timezonefinder>=6.0`, `tblib`, `graphifyy`, the wider ruff `exclude` list, the coverage keys): `git diff <merged hash>:pyproject.toml HEAD:pyproject.toml` shows nothing else, so `requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, the `deploy` extra with `gunicorn>=27.0.1`, `factory_boy >=3.3.3,<3.4`, `ruff>=0.17.6`, `setuptools>=84.2.1`, `setuptools_scm>=10.3.4` and `target-version = "py311"` are all present and no other floor is raised. (D-06)
- [x] **SYNC-12**: ruff is 0.17.6 everywhere it is referenced: both `ruff-pre-commit` hooks at `rev: v0.17.6`, the dev extra, and the lint/format commands and D-07 note in `CLAUDE.md`; `pre-commit run ruff --all-files` and `pre-commit run ruff-format --all-files` exit 0 and change no file; no rule was added to the `[tool.ruff.lint]` `ignore` or `per-file-ignores` lists to silence a finding (both lists are the same as in the merge commit). (D-06, D-08)
- [x] **SYNC-13**: Each ruff rewrite is a tool-only commit that holds only the output of its named hook command (`pre-commit run ruff --all-files`, then `pre-commit run ruff-format --all-files`): its changed files are exactly the files that command rewrote (43 and 2 at planning time), running the command again on the commit's parent gives the identical tree, no hand edit is inside either commit, and the commit message names the command. (D-07, D-30)
- [x] **SYNC-14**: The ruff findings the hook cannot fix (at planning time: two `F821` in `solsys_code/solsys_code_observatory/tests/test_utils.py` and one `SIM102` in `solsys_code/tests/test_pre_executed_notebooks.py`) are fixed in the code, in hand commits separate from the tool-only commits; none changes behaviour, and one that would is put to the developer first; if any touches a module in CLAUDE.md's notebook map, its paired notebook or runbook page is in the same plan. (D-08)
- [x] **SYNC-15**: CI and the hooks follow `main`'s files at the merged hash with the branch's deliberate divergences kept. From `main`: the Python `3.11` / `3.12` / `3.14` matrix, the job and step timeouts, the ObsCodes seed steps, and no `sudo apt-get update` outside the docs build. Kept from the branch: `--exclude-tag ephemeris_segfault` on every test step, `--parallel` with `coverage combine` on the CI unit-test step, `coverage erase` / `coverage combine` and `--exclude-tag migration` on the `django-test` hook, the smoke test left serial, and the `docs/notebooks/pre_executed/` hook path. The merged workflow and hook files were read line by line against this list. (D-09)
- [x] **SYNC-16**: In a brand-new Python 3.11 environment that installed the dev extras from the merged tree, `pip show` reports tomtoolkit 3.2.2 or later (a final release, not a pre-release), whitenoise 6.12.0 or later and ruff 0.17.6 or later, and `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` and `python manage.py test --tag functional` both end `OK`. Every test broken by tomtoolkit 3.1.0 to 3.2.2 or by a `main` change is fixed in FOMO code: between the pre-merge head and HEAD no skip decorator, `skipTest`, `expectedFailure` or new exclusion tag was added under `solsys_code/` other than what `main` brought. (D-10, D-12)
- [x] **SYNC-17**: `.planning/phases/43-second-sync-with-main/43-OVERRIDE-COMPARISON.md` compares the three `tom_calendar` overrides (`solsys_code/calendar_urls.py`, `src/templates/tom_calendar/partials/calendar.html`, `src/templates/tom_calendar/partials/event_form.html`), and the two other templates that shadow tomtoolkit's (`tom_common/index.html`, `tom_targets/partials/module_buttons.html`), with tomtoolkit 3.2.2's installed copies and records the result; an upstream change an override hides is fixed in this phase; `EventFormHeaderMatchesUpstreamTest` is pinned to 3.2.2, with its snapshot renamed and regenerated, and passes. (D-11)
- [x] **SYNC-18**: The unit suite passes in a throwaway Python 3.14 environment that installed the dev extras from the merged tree, before anything is pushed; a 3.14 failure in FOMO's own code is fixed in code, and one inside `timezonefinder`, `h3`, `cffi`, `flatbuffers`, `tblib` or `graphifyy` was put to the developer at a checkpoint, with nothing pinned or dropped without that. (D-13, D-14)
- [x] **SYNC-19**: The developer database is on tomtoolkit 3.2.2's schema. The migration was run first on a scratch copy (through `FOMO_DATABASE_PATH`, in a separate environment) and that trial's result is stated in the plan summary; the real database was backed up (`sqlite3` backup plus `PRAGMA integrity_check` returning `ok`, the backup file ignored by git) before `python manage.py migrate`; `python manage.py migrate --check` exits 0 afterwards; after each migrate every user's stored default target type equals `settings.TARGET_TYPE` (`NON_SIDEREAL`), and the summary lists the rows that had to be changed (none expected) and says whether 3.2.2's fix for TOMToolkit/tom_base#1753 covered this database. (D-15, D-16)
- [x] **SYNC-20**: The `run_unattended` cron line was paused for one short window that covered the working environment's upgrade, the backup and the migrate; the crontab afterwards is byte-identical to the copy saved before the pause (`cmp` succeeds and no paused-marker line is left); the task told the developer when the pause started and ended, and the summary records both times. (D-17)
- [x] **SYNC-21**: `main`'s deployment guide and the runbook read as one procedure: `docs/deploy/gunicorn_systemd.rst` has a short section on the unattended cron line that links to the runbook; the runbook's "Setting it up on a fresh host" steps keep their tested form and link back for the web-process side; a fact both pages need is stated once and referenced from the other; `deploy/cron/fomo.crontab.example` is the one crontab example, with `main`'s monthly `refresh_obscodes` line and `/var/lock/fomo` wording in step with runbook step 1; `solsys_code.tests.test_runbook_fresh_host` and `solsys_code.tests.test_check_unattended` pass; these edits are commits after the merge commit. (D-22, D-23, D-24)
- [x] **SYNC-22**: The branch was run once by hand under gunicorn from this checkout with `deploy/gunicorn.conf.py`, on a port other than 6729, with `DEBUG=False`, collected static files and a copy of the database; the developer looked at the calendar and campaign pages, the target list and the front page with their styles and scripts loading; `src/fomo/local_settings.py` is unchanged afterwards and the developer database was not written by the run; `deploy/install_service.sh` and `deploy/refresh_obscodes.sh` were not run from this checkout (`~/.config/systemd/user/fomo.service` and `~/.cache/sorcha/ObsCodes.json` carry the same modification times before and after the hand-run). (D-25, D-26)
- [ ] **SYNC-23**: `issue37-code-only` has the merged hash as an ancestor and one new snapshot commit whose tree equals the synced branch's outside `.planning/` (`git diff --quiet <synced branch commit> origin/issue37-code-only -- . ':(exclude).planning'`), pushed with a plain push, never a force-push, after the developer approved; `issue37-telescope-runs-calendar` is pushed with a plain push at the same checkpoint; draft PR #43 is still a draft, all of its checks pass (at planning time: `build (3.11)`, `build (3.12)`, `build (3.14)`, `functional-tests`, `pre-commit-ci` and the docs `build`), and its body has a short v2.5 section, approved by the developer from `43-PR43-BODY.md`, with the sentence about staying a draft until Phases 39-42 land replaced by one that is true. (D-18, D-19, D-21)
- [x] **SYNC-24**: `CLAUDE.md`, `.planning/codebase/*.md` and (only if it is being edited anyway) `docs/installation.rst` name ruff 0.17.6, the Python 3.11 floor and the 3.11 to 3.14 CI range; `CLAUDE.md`'s `local_settings.py` line gives the path `src/fomo/local_settings.py` and says truthfully that this branch imports it as `fomo.local_settings`, not by relative import; its sentence on the CI unit-test step no longer claims a `coverage erase` that step does not have. (D-04, D-08)
- [ ] **SYNC-25**: `.planning/phases/43-second-sync-with-main/43-COMMIT-LEDGER.md` records the merged hash, the pre-merge head, the merge commit, and for every later Phase 43 commit that changes a file outside `.planning/` its hash, its kind (merge, tool-only, hand, docs or snapshot), the command that produced a tool-only commit, the hooks skipped and why, and the suite's result line after it, so the re-verification phase can read which commits are tool-only without re-deriving it. (D-30)

### Calendar write access (ACCESS)

- [x] **ACCESS-01**: An anonymous `POST` to any write endpoint wired in `solsys_code/calendar_urls.py` — `create-event`, `update-event`, `delete-event`, `create-todo`, `update-todo` — does not create, change or delete a row; the request is redirected to login (or refused), and a test per endpoint asserts the row count and the targeted row are unchanged. Which signed-in users may still write (any, or staff only) is decided in discuss-phase. (Phase 33 review WR-05, never fixed.)
- [x] **ACCESS-02**: The month-view template's create/update click targets (`src/templates/tom_calendar/partials/calendar.html`) are hidden from anonymous users, so the public calendar does not advertise a write it will refuse.

### Review warnings (WARN) — Phase 37.1 ledger, all still `open`

- [x] **WARN-01** (WR-05): The header comment on `src/templates/tom_calendar/partials/event_form.html` states accurately which blocks differ from the upstream `tom_calendar` template, instead of claiming it is an exact copy apart from one block.
- [x] **WARN-02** (WR-13): The pre-executed-notebook guard fails a notebook whose *current source* routes Django to the developer database, regardless of whether its committed output is stale.
- [x] **WARN-03** (WR-14): No pre-executed notebook relies on `assert` to protect the resolved database path before running `migrate`; the check raises an ordinary exception that survives `python -O`.
- [x] **WARN-04** (WR-15): The attribution page (`src/templates/campaigns/attribution_queue.html` and partials) uses Bootstrap 5.3 class names only; the High-band row marker renders again, and a template test asserts it is present in the rendered HTML.
- [x] **WARN-05** (WR-16): Every notebook under `docs/notebooks/pre_executed/` is audited for live developer-database access and the three that byte-copy it are rebuilt on one shared helper. No pre-executed notebook byte-copies or writes the developer database (`src/fomo_db.sqlite3`); a notebook that needs real rows reads it only through a read-only online-backup snapshot, and every other notebook starts from a fresh migrated database. `docs/notebooks/README.md` states that rule in the same words and lists which notebooks snapshot and which start fresh. (Also closes pending todo 2026-10-02 "Run pre-executed demo notebooks against a scratch DB copy".)
- [x] **WARN-06** (WR-17): `telescope_runs_demo.ipynb`'s committed output reports the horizon dip in a single unit (degrees or arcminutes), not "arcmin deg"; the notebook is re-executed and committed.
- [x] **WARN-07** (WR-18): Pressing Undo on a Dismissed row in the attribution queue leaves the Dismissed section open and on the same page, so working down the list needs no re-open or re-page per row.

### Test-suite speed (SPEED) — Phase 39.1, inserted 2026-10-09

Source: pending todo `2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md` (cProfile of the suite on PR #43: `sun_event()` 80%, migrations 6%, password hashing 3.7%).

- [x] **SPEED-01**: `telescope_runs.sun_event()` memoises the crossing search per process, keyed on site coordinates, timezone, date and threshold, behind the existing validation and `to_earth_location()` check; a second call for the same site and night does no new AltAz transform, returned `Time` objects are copies so a caller cannot corrupt the cache, and the 28 `patch(...sun_event...)` call-counting tests (Phase 35 D-13) pass unchanged. `telescope_runs_demo.ipynb` is re-executed and committed with output.
- [x] **SPEED-02**: Each crossing search is cheaper (coarse scan plus bisection instead of 1,441 one-minute samples) while the Phase 1 accuracy contract holds: sunset, sunrise and the -15° dark crossings for the three Stage 1 sites stay within 2 minutes of the LCO skycalc reference values and the horizon dip at 2402 m stays 1.44° ± 0.02°, proven by the existing precision tests passing unchanged.
- [x] **SPEED-03**: The CI unit-test step and the `django-test` pre-commit hook run the suite with `--parallel`, coverage still reports a combined figure, and the shared-file-cache race in `test_page_query_count_grows_by_a_bounded_per_row_amount_not_unboundedly` (todo 2026-10-07) is fixed so parallel runs are deterministic.
- [x] **SPEED-04**: Test-only fixture costs are cut — a fast password hasher applies only when the test runner is active (production settings unchanged) and the migration tests carry a tag the pre-commit hook excludes while CI keeps running them — and the hook's `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault` run finishes in about one minute on the developer machine, with before and after timings recorded in the phase summary.

### Re-verify the stale v2.4 reports (REVERIFY)

- [x] **REVERIFY-01**: After the `main` sync (SYNC-07) and the cleanup phases have landed, each v2.4 verification report that `verification.status` reads as `stale` (phases 34, 35, 36, 37 and 37.1, under `.planning/milestones/v2.4-phases/`) is re-run by the verifier against HEAD, goal-backward against that phase's own must-haves, and the refreshed report is written back into the archived phase directory with a status of `passed`, `gaps_found` or `human_needed` — never left `stale`.
- [x] **REVERIFY-02**: Any gap a re-verification finds is either fixed in this milestone — as a REQ-ID in a gap-closure phase inserted after Phase 42, followed by a re-run of that phase's report — or recorded with a reason in the report's gaps section and in `.planning/MILESTONES.md`'s v2.4 "Known Gaps" entry, so the v2.4 override close is replaced by an honest statement of what still holds.
- [x] **REVERIFY-03**: `.planning/MILESTONES.md`'s v2.4 entry no longer lists "stale verification reports" as a known gap; it records the re-verification date and outcome per phase.

### Todo triage (TRIAGE)

- [x] **TRIAGE-01**: Every file under `.planning/todos/pending/` (19 at milestone start) and backlog Phase 999.1 has a written disposition — *fix now*, *drop* or *park* — with a one-line reason, recorded in a single triage note under `.planning/`; dropped todos are closed, parked ones stay pending with the reason added to the file.
- [x] **TRIAGE-02**: Each *fix now* item is turned into a requirement with its own REQ-ID and inserted as a gap-closure phase (`/gsd-phase --insert`) after the triage phase, so the fixes are planned and verified like any other work rather than done ad hoc.
- [x] **TRIAGE-03**: `SEED-261007-5pe` records (done early, 2026-10-06, commit be11549 — the triage phase confirms the entry reads correctly) the gist of the TOM Toolkit Slack "multi proposal support" thread (who is driving it, what model or API is proposed, expected release) so the Proposal-record design in a later milestone starts from it. No code change.

### Triage fixes (FIX) — Phase 41.1, inserted 2026-10-12

Source: `.planning/v2.5-TRIAGE.md` (Phase 41), one requirement per fix-now item; each cites its source todo file.

- [x] **FIX-01**: `AttributionDecisionView._dismiss()` (`solsys_code/campaign_views.py`) checks `campaign_attribution.is_offered_candidate()` before writing, as `_confirm()` does, so a never-offered (event, run) pair or a nonexistent pk is refused and nothing is written; regression tests cover both cases. Paired docs: `campaign_lifecycle_demo.ipynb`. (Source todo: `2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md`.)
- [x] **FIX-02**: When a run is re-classified from container back to per-night, the reconciler deletes its own unconfirmed `RUN:{pk}` container (url equal to `run_container_url(run)`) and counts it in `legacy_deleted`; adopted or hand-entered containers keep the detach rule (`_split_stale_owned_events`, `_stale_attributions`, `_detach_stale_family_events` in `solsys_code/campaign_reconciler.py`); a round-trip test covers container, per-night, container. Paired docs: `reconcile_campaign_runs_demo.ipynb`; the runbook's `legacy_deleted` wording. (Source todo: `2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md`.)
- [x] **FIX-03**: `CampaignRun.telescope_class` has `help_text` (a no-op AlterField migration) saying what setting it on a site-resolved run does, the runbook says the same beside the run_status edit notes, and saving a run with both `site` and `telescope_class` set shows a non-blocking warning, never a validation error (CR-01). Paired docs: the runbook. (Source todo: `2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md`.)
- [x] **FIX-04**: `WatchedProposal.attributed_to` is relabelled (for example "Owner of discovered records") with `help_text` saying it applies only to newly discovered records (a migration), and the runbook's "Adding a proposal" step says the same. Paired docs: the runbook; `backfill_lco_observations_demo.ipynb` if it shows the label. (Source todo: `2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md`.)
- [x] **FIX-05**: Documentation only: `CampaignRun.run_status` `help_text` and one runbook line say `planned` covers "awarded, ongoing"; no new `RunStatus` value is added and `run_status` stays a staff decision (TALLY-03). Paired docs: the runbook. (Source todo: `2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md`.)
- [x] **FIX-06**: `project_observation_calendar --dry-run` reports the site-lookup counts as "not attempted (dry run)" instead of `site_lookups: 0`. Paired docs: `project_observation_calendar_demo.ipynb`. (Source todo: `2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md`.)
- [x] **FIX-07**: Schedule-file lines starting with `#` are skipped and counted separately (`comments: N`), and a line whose leading token is a bare proposal code raises a `ValueError` telling the operator to bracket it, before the status check runs (`telescope_runs.parse_run_line` / `_resolve_status`). Paired docs: `load_telescope_runs_demo.ipynb`, `telescope_runs_demo.ipynb`, the runbook's schedule-file section. (Source todo: `2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md`.)
- [x] **FIX-08**: `step_discovery` (`solsys_code/unattended.py`) reports linked, links skipped and links failed counts in its tick summary; whether a link failure sets the step's `failed` flag is decided and documented in 41.1. Paired docs: the runbook's "How do I run everything unattended?" section. (Source todo: `2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md`.)
- [x] **FIX-09**: The campaign gap analysis form (`solsys_code/campaign_forms.py`) has a start-date field defaulting to today beside the optional end date, and `clamp_date_range` (`solsys_code/campaign_gap.py`) no longer forces the start to today, so a past window (Didymos, July 2026, for Phase 42's GAPB-01 check) can be analysed. Paired docs: none mapped. (Source todo: `2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md`.)
- [x] **FIX-10**: The proposal-level unused-nights figure is rendered once per proposal code (a grouped row or header) instead of on every run row (`_apply_unused_fields` in `solsys_code/campaign_tally.py`, `solsys_code/campaign_tables.py`). Paired docs: the runbook's "The unused figure says it is not yet known" entry if its wording changes. (Source todo: `2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md`.)
- [x] **FIX-11**: 41.1 first checks which filters the production portal's `/api/observations/` accepts (proposal, request_id, state, start_after/before, page size); if blocks can be listed per proposal, the per-request block lookups in `_resolve_schedule` / `resolve_placement_block` are replaced by a per-proposal listing with the per-request call kept as the fallback; if they cannot, the item is parked inside 41.1 and this requirement records the portal finding as its outcome. Paired docs: `backfill_lco_observations_demo.ipynb`. (Source todo: `2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md`.) **Outcome (41.1-03, 2026-10-14):** parked inside 41.1 -- the item-fields condition failed: no `/api/observations/` listing item carries a `configuration_statuses` list (0 of 100 on the first page, 0 of 4 for request 4378041, against 4 of 4 from `/api/requests/4378041/observations/`), so the took-data test for a FAILED or ABORTED block cannot be served from the listing, and `request` is a nested object rather than an integer id; paging was not shown (the `next` link was not followed); and KEY2026B-004 has 77,307 blocks in the listing (about 774 pages of 100), more calls than the roughly 114 per-request calls per tick it would replace; evidence in .planning/phases/41.1-triage-fixes/41.1-FIX11-PORTAL-FINDINGS.md.
- [x] **FIX-12**: `_build_parameters()` (`backfill_lco_observations.py`) keeps the request's `location.site`, and the event title token (`telescope_token` in `solsys_code/observation_projector.py`) shows the restricted site when there is one, `LCO-1m0` (class-prefixed) when there is not, and the observed site once a block is placed. Paired docs: `backfill_lco_observations_demo.ipynb`, `project_observation_calendar_demo.ipynb`. (Source todo: `2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md`.)
- [x] **FIX-13**: Each campaign table row's instrument cell links to its run; `telescope_instrument` content and the `unique_campaign_run_resolved_window` constraint are unchanged, with no target column and no data change. Paired docs: none mapped. (Source todo: `2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md`.)
- [x] **FIX-14**: In `solsys_code/observation_projector.py`, `stage_for()` gains a stage for a CANCELED record with no stored block (for example `cancelled-unplaced`); `project_record()` / `project_queryset()` mint no event for it and delete the record's existing event and CalendarEventMeta row, counted in a new sweep counter beside `SWEEP_COUNTER_KEYS` (the dry run reports the same count); a CANCELED record that holds a block keeps its `[C]` over the stored block; regression tests cover no event minted, an existing `[C]` event removed on the next sweep, a block-holding CANCELED record unchanged, and dry-run and real counts agreeing; no migration. Paired docs: `project_observation_calendar_demo.ipynb` re-executed; the runbook's `[C]` marker wording and sweep-counter list in `docs/runbooks/telescope_runs_calendar.rst`. (Source todo: `2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md`.)
- [x] **FIX-15**: A new `DisplayState.PART_OBSERVED` with marker `[o]` and label "Part observed" is added in `solsys_code/status_vocabulary.py` (MARKER, LABEL, LEGEND after "Window expired", `RING_TERMINAL_STATES`) and to `_NIGHT_CLAIMING_STATES` in `solsys_code/campaign_tally.py` with `TALLY_CACHE_KEY_VERSION` bumped; `_failure_marker()` / `title_for()` give `[o]` instead of `[X]` for a WINDOW_EXPIRED record whose `parameters['took_data']` is true, a key written once by extending `resolve_observed_site()` in `project_observation_calendar.py` to WINDOW_EXPIRED records that hold stored times (one portal GET through `calendar_utils.resolve_placement_block`, using the took-data test in `observation_blocks.py`); a missing or false key, or a failed lookup, stays `[X]`; regression tests cover a took-data expired record (`[o]`), a leftover-PENDING one and a never-scheduled one (`[X]`), the legend and ring including `[o]`, `state_for_title('[o] ...')` resolving it and `[O]` still meaning Observed; no migration. Paired docs: `project_observation_calendar_demo.ipynb` re-executed; the runbook's marker table and legend in `docs/runbooks/telescope_runs_calendar.rst`. (Source: backlog Phase 999.1, moved here from the Backlog section; .planning/debug/cancelled-cadence-and-expired-record-events.md.)

### Re-verification fixes (FIX) — Phase 42.1, inserted 2026-12-17

Source: `.planning/phases/42-re-verify-the-v2-4-phases/42-REVERIFY-LEDGER.md` (Phase 42's re-runs); each line cites the v2.4 report and truth it closes. FIX-16, FIX-17, FIX-18 and FIX-19 all edit `docs/runbooks/telescope_runs_calendar.rst`, so plan them one after the other.

- [x] **FIX-16**: Every portal request the unattended path makes passes a finite timeout, so a stalled read surfaces as a step failure instead of a held cron lock: `make_request(...)` in `solsys_code/management/commands/backfill_lco_observations.py` (`_iter_request_groups`, line 101 at the time of the re-run) and the two in `solsys_code/observation_blocks.py` (`ScheduleBlockRuleMixin.get_observation_status`, lines 268 and 275), plus any other `make_request` call a step reaches, take a timeout constant in the style of `_API_TIMEOUT_SECONDS` in `solsys_code/calendar_utils.py` and `solsys_code/proposal_allocation.py` (`backfill_lco_observation_records.py` makes the same untimed call but is a manual command no step reaches; 42.1 decides whether to cover it); a regression test asserts that each such call passes a finite timeout, and that a timed-out read is a failed step, not an exception that escapes the tick; no migration. Paired docs: the runbook's "Repeated "lock held" lines in the unattended log" entry and its "How do I run everything unattended?" section in `docs/runbooks/telescope_runs_calendar.rst` say that a tick stuck on a portal read does not end by itself and how to end it; `backfill_lco_observations_demo.ipynb` re-executed if its output changes. (Source: `.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md`, gap: "the projector sweep, the LCO/SOAR discovery backfill and the reconciler run on their documented recurring schedule with no operator action, and two invocations of the same job never overlap" (Phase 36 success criterion 1). Seen three times in live use: 2026-10-10, 2026-10-16 and 2026-12-16.)
- [x] **FIX-17**: Documentation only: step 1 of "Setting it up on a fresh host" in `docs/runbooks/telescope_runs_calendar.rst` (94 lines at the time of the re-run, lines 2253-2346) is rewritten to about 10 lines: make a directory that is not cleared on reboot and is owned by the cron account, point `FOMO_LOCK_DIR` and `FOMO_STATE_DIR` at it in `local_settings.py`, and create `/var/log/fomo` with sudo; the longer reasoning (why `/var/lock/fomo` is unsafe, the `tmpfiles.d` alternative, the state-file fallback, atomic writes and file modes) moves out of the numbered step or is dropped. The rewrite keeps the sudo note for `/var/log/fomo` (36-07 truth 6) and step 8's reference back to step 1, and the plan 36-07 and 36-08 runbook shell gates still pass (the settings-value order, the `LCO_API_KEY` placeholder, no bracketed settings subscript). Paired docs: the runbook is the deliverable. (Source: `.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md`, gap: "an operator can set up, or verify, the whole schedule on a fresh host from one runbook section without reading source" (Phase 36 success criterion 5 and 36-05 truth 1); failed human item 2 at the Phase 42 checkpoint, 2026-12-17.)
- [x] **FIX-18**: `solsys_code/campaign_gap.py` resolves an LCO observation's site and aperture class through `LCO_SITE_CLASS_OBSCODES` (`solsys_code/campaign_attribution.py`, line 128 at the time of the re-run) instead of the one-entry site table `LCO_SITE_CODE_TO_OBSCODE = {'coj': 'E10'}` that rung 1 of `observation_site_obscode()` reads (`campaign_gap.py` lines 183-190; `campaign_attribution.py` lines 92-94), so a COJ 1-metre or 0.4-metre observation is never counted at E10 (the 2-metre) and claims its night only at the telescopes of that class and site (Q63 and Q64 for the 1-metre), and a 1-metre observation of a class-wide run (site None) at LSC, CPT, ELP or TFN claims its night at that site's telescopes instead of being counted as claimed-but-site-unknown; `LCO_SITE_CODE_TO_OBSCODE` is retired (it has no other reader) or narrowed so no COJ 1-metre or 0.4-metre observation reaches E10; the 0.4-metre case is in scope, but `LCO_SITE_CLASS_OBSCODES` has no 0.4-metre pair yet (its own rule, `campaign_attribution.py` lines 126-127, wants the developer to confirm each list), so which obscodes a 0.4-metre observation resolves to, and whether a pair-level match is enough when the dome is not known, are decisions for Phase 42.1's planning (the seven existing pairs were developer-approved on 2026-10-15); regression tests in `solsys_code/tests/test_campaign_gap.py` cover a COJ 1-metre observation (nothing at E10, a claim at Q63 and Q64), a COJ 0.4-metre observation (nothing at E10), an LSC 1-metre observation of a class-wide run (a claim at W85, W86 and W87), and a record with no observed site still falling through to the run's site and then to site-unknown; no migration. Paired docs: the gap section of `docs/runbooks/telescope_runs_calendar.rst` (from about line 3206) and its troubleshooting entry "The gap page and the attribution evidence disagree about E10" (about lines 3792-3810) are rewritten to the new rule, and `campaign_lifecycle_demo.ipynb` is re-executed if the change reaches `campaign_attribution.py` behaviour (CLAUDE.md map). (Source: `.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md`, gap G1: "Coverage-gap analysis counts every observation on the campaign calendar" (Phase 37 success criterion 5 and 37-03 truth 1); on live data, KEY2026B-004's 10P puts 34 COJ 1-metre nights at E10 and leaves the same 34 as gaps at Q63 and Q64. The developer's reason, 2026-12-17: "1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong.")
- [x] **FIX-19**: In `src/templates/tom_calendar/partials/calendar.html`, an unused awarded night drawn as a filled all-day bar gets a dashed border that can be seen on any proposal colour (`.cal-event-unused`, lines 185-188 at the time of the re-run, is a 1-pixel dashed border at 45% black on a chip at 55% opacity, which cannot be made out on the all-day bars filled in a proposal colour, lines 282 and 285; the timed chips on the white cell, lines 302 and 309, already show it), for example a heavier or contrasting dash or one chosen from the fill's luminance as the text colour already is, without adding a status-ring colour for the unused state (Phase 37 D-13 keeps three ring colours); and the calendar legend (lines 356-374, built from `status_vocabulary.LEGEND`) gains an entry explaining the status ring: what the grey ring (a queued state) and the red ring (an expired, part-observed, cancelled, failed, weathered or inconsistent record) mean, read from `RING_QUEUED_STATES` and `RING_TERMINAL_STATES` in `solsys_code/status_vocabulary.py` (lines 158-168) so that it cannot drift from `status_border_css()` in `solsys_code/templatetags/calendar_display_extras.py` (lines 188-229); tests cover the unused all-day bar's border style and the ring entries rendered on the calendar page (`test_calendar_template.py` and `test_calendar_display_extras.py`); no migration. Paired docs: the runbook's marker table and legend description in `docs/runbooks/telescope_runs_calendar.rst` describe the rings and the unused border. (Source: `.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md`, gap G3: "An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a night that was actually observed" (Phase 37 success criterion 4 and 37-06 truth 2); failed human item 1 at the Phase 42 checkpoint, 2026-12-17, after the developer looked at the 13 July 2026 cell, where `[U] NTT EFOSC2`, a filled bar, shows no dashed border that can be made out while `[U] FTS MuSCAT4`, a timed chip on white, does. The unused night can already be told apart from an observed one, its tooltip shows, and the `[U]` legend entry toggles unused nights correctly; those parts passed.)

## v2 Requirements

Deferred to a later milestone. Tracked but not in this roadmap.

### Proposal record

- **PROP-01**: A `Proposal` record links `WatchedProposal`, `ProposalTimeAllocation` and runs (SEED-261007-5pe), aligned with whatever TOM Toolkit's multi-proposal work lands.

### Site codes

- **SITE-10**: Per-site obscode sets for LCO site codes with a membership check (SEED-261007-j63).

### Dependency currency

- **DEP-01**: Django, astropy, sorcha and the other scientific dependencies are bumped to current releases, with the suite re-run — only after v2.5 has settled the `main` sync.

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Merging PR #43 to `main` | A human decision about the repository's release line; this milestone makes the PR current and keeps it a draft. |
| Version bumps beyond `main`'s floors (Django 5.2.18 etc.) | One source of breakage at a time: first match `main`, then bump separately (DEP-01). |
| Implementing SEED-261007-5pe or SEED-261007-j63 | Feature work; the Proposal record should be designed after upstream's multi-proposal direction is known. |
| ESO sync (SEED-001/002), SEED-004 (upstreaming the projector), SUBMIT-06/07 | Unchanged from the v2.4 close; not part of this housekeeping ask. |
| Fixing every pending todo | TRIAGE-01 decides which are worth fixing; the rest are dropped or parked with a reason. |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| SYNC-01 | Phase 38 | Complete |
| SYNC-02 | Phase 38 | Complete |
| SYNC-03 | Phase 38 | Complete |
| SYNC-04 | Phase 38 | Complete |
| SYNC-05 | Phase 38 | Complete |
| SYNC-06 | Phase 38 | Complete |
| SYNC-07 | Phase 38 | Complete |
| SYNC-08 | Phase 38 | Complete |
| SYNC-09 | Phase 43 | Complete |
| SYNC-10 | Phase 43 | Complete |
| SYNC-11 | Phase 43 | Complete |
| SYNC-12 | Phase 43 | Complete |
| SYNC-13 | Phase 43 | Complete |
| SYNC-14 | Phase 43 | Complete |
| SYNC-15 | Phase 43 | Complete |
| SYNC-16 | Phase 43 | Complete |
| SYNC-17 | Phase 43 | Complete |
| SYNC-18 | Phase 43 | Complete |
| SYNC-19 | Phase 43 | Complete |
| SYNC-20 | Phase 43 | Complete |
| SYNC-21 | Phase 43 | Complete |
| SYNC-22 | Phase 43 | Complete |
| SYNC-23 | Phase 43 | Pending |
| SYNC-24 | Phase 43 | Complete |
| SYNC-25 | Phase 43 | Pending |
| ACCESS-01 | Phase 39 | Complete |
| ACCESS-02 | Phase 39 | Complete |
| WARN-01 | Phase 39 | Complete |
| WARN-02 | Phase 40 | Complete |
| WARN-03 | Phase 40 | Complete |
| WARN-04 | Phase 40 | Complete |
| WARN-05 | Phase 40 | Complete |
| WARN-06 | Phase 40 | Complete |
| WARN-07 | Phase 40 | Complete |
| SPEED-01 | Phase 39.1 | Complete |
| SPEED-02 | Phase 39.1 | Complete |
| SPEED-03 | Phase 39.1 | Complete |
| SPEED-04 | Phase 39.1 | Complete |
| TRIAGE-01 | Phase 41 | Complete |
| TRIAGE-02 | Phase 41 | Complete |
| TRIAGE-03 | Phase 41 | Complete |
| FIX-01 | Phase 41.1 | Complete |
| FIX-02 | Phase 41.1 | Complete |
| FIX-03 | Phase 41.1 | Complete |
| FIX-04 | Phase 41.1 | Complete |
| FIX-05 | Phase 41.1 | Complete |
| FIX-06 | Phase 41.1 | Complete |
| FIX-07 | Phase 41.1 | Complete |
| FIX-08 | Phase 41.1 | Complete |
| FIX-09 | Phase 41.1 | Complete |
| FIX-10 | Phase 41.1 | Complete |
| FIX-11 | Phase 41.1 | Complete |
| FIX-12 | Phase 41.1 | Complete |
| FIX-13 | Phase 41.1 | Complete |
| FIX-14 | Phase 41.1 | Complete |
| FIX-15 | Phase 41.1 | Complete |
| FIX-16 | Phase 42.1 | Complete |
| FIX-17 | Phase 42.1 | Complete |
| FIX-18 | Phase 42.1 | Complete |
| FIX-19 | Phase 42.1 | Complete |
| REVERIFY-01 | Phase 42 | Complete |
| REVERIFY-02 | Phase 42 | Complete |
| REVERIFY-03 | Phase 42 | Complete |

**Coverage:**
- v1 requirements: 63 total
- Mapped to phases: 63 (Phase 38: 8, Phase 39: 3, Phase 39.1: 4, Phase 40: 6, Phase 41: 3, Phase 41.1: 15, Phase 42: 3, Phase 42.1: 4, Phase 43: 17)
- Unmapped: 0 ✓

TRIAGE-02 is delivered by Phase 41: its triage note (`.planning/v2.5-TRIAGE.md`) produced FIX-01..FIX-15, mapped above to Phase 41.1, inserted after Phase 41 on 2026-10-12.

FIX-16 and FIX-17 come from Phase 42's re-run of the archived Phase 36 report (gaps G1 and G2), and FIX-18 and FIX-19 from its re-run of the archived Phase 37 report (gaps G1 and G3); they are mapped above to Phase 42.1, inserted after Phase 42 on 2026-12-17.

SYNC-09 to SYNC-25 were minted on 2026-12-20 at the planning of Phase 43 (the second sync with `main`, added that day), from `43-CONTEXT.md` and `43-RESEARCH.md`; they are mapped above to Phase 43. Phase 44 (re-verify after the second sync) has no requirement ids yet.

---
*Requirements defined: 2026-10-06*
*Last updated: 2026-12-20 — SYNC-09..25 added for Phase 43 (second sync with main)*
