---
gsd_state_version: "1.0"
milestone: v2.5
milestone_name: Main Sync & Consolidation
current_phase: 43
current_phase_name: Second sync with main
status: executing
stopped_at: Completed 43-08-PLAN.md
last_updated: "2026-12-21T23:10:28.533Z"
last_activity: 2026-12-21
last_activity_desc: Phase 43 execution started
state_head: c48d3e3609ca2752640b69b59b02f35f8a2d3eaf
progress:
  total_phases: 10
  completed_phases: 47
  total_plans: 93
  completed_plans: 92
  percent: 99
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-12-19 — Phase 42 complete)

**Core value:** The `issue37-telescope-runs-calendar` branch is back in step with `main` — same dependency floors, same tooling, same CI runner — and the debt v2.4 carried forward is either fixed or has a written decision, so the next feature milestone starts from a current, clean base.
**Current focus:** Phase 43 — Second sync with main

## Current Position

Phase: 43 (Second sync with main) — EXECUTING
Plan: 8 of 9 complete (43-08); 43-09 next
Status: Ready to execute
Last activity: 2026-12-21 — Completed 43-08 (the synced branch hand-run under gunicorn on port 6731 with DEBUG off, collected static files and a database copy: four pages 200, static files served with their types, unknown path a plain 404; the developer looked and answered "Looks right" at 2026-12-21T23:08:27Z; gunicorn stopped, copy deleted, fomo.service, ObsCodes.json, local_settings.py and the real database unchanged)

Progress: [███████████████████░] 92/93 plans ([█████████░] 99%) — the eight earlier v2.5 phases are complete (38, 39, 39.1, 40, 41, 41.1, 42 and 42.1); Phase 43 (second sync with `main`) is planned, 9 plans, 8 executed (43-01, 43-02, 43-03, 43-04, 43-05, 43-06, 43-07, 43-08); Phase 44 (re-verify after the second sync) is added and not yet discussed

## Performance Metrics

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|
| - | - | - | - |
| Phase 38 P01 | 35min | 3 tasks | 9 files |
| Phase 38 P02 | 8 min | 3 tasks | 31 files |
| Phase 38 P03 | 21 min | 3 tasks | 1 files |
| Phase 38 P04 | 32 min | 3 tasks | 1 files |
| Phase 38 P05 | 21 min | 2 tasks | 6 files |
| Phase 38 P06 | 55 min | 3 tasks | 0 files |
| Phase 38 P07 | 80min elapsed | 3 tasks | 3 files |
| Phase 39 P01 | 34 min | 2 tasks | 5 files |
| Phase 39 P02 | 36 min | 3 tasks | 7 files |
| Phase 39 P03 | 45 min | 2 tasks | 3 files |
| Phase 39 P04 | 2h | 3 tasks | 9 files |
| Phase 39 P05 | 30 min | 2 tasks | 6 files |
| Phase 39 P06 | 41 min | 2 tasks | 2 files |
| Phase 39.1 P01 | 90 min | 3 tasks | 6 files |
| Phase 39.1 P02 | 4h 28m | 3 tasks | 9 files |
| Phase 39.1 P03 | 22 min | 3 tasks | 11 files |
| Phase 39.1 P04 | 45 min | 3 tasks | 2 files |
| Phase 40 P01 | 70 min | 2 tasks | 7 files |
| Phase 40 P02 | 20 min | 2 tasks | 9 files |
| Phase 40 P03 | 30 min | 3 tasks | 12 files |
| Phase 40 P04 | 11 min | 3 tasks | 10 files |
| Phase 40 P05 | 15min | 3 tasks | 3 files |
| Phase 40 P06 | 6 min | 2 tasks | 1 files |
| Phase 40 P07 | 20 min | 3 tasks | 9 files |
| Phase 40 P08 | 12 min | 3 tasks | 5 files |
| Phase 40 P09 | 19 min | 3 tasks | 10 files |
| Phase 40 P10 | 16 min | 3 tasks | 2 files |
| Phase 40 P11 | 9 min | 2 tasks | 8 files |
| Phase 40 P12 | 2 min | 3 tasks | 1 files |
| Phase 40 P13 | 11 min | 3 tasks | 2 files |
| Phase 40 P14 | 12 min | 3 tasks | 4 files |
| Phase 40 P15 | 8 min | 2 tasks | 1 files |
| Phase 40 P16 | 35min | 3 tasks | 4 files |
| Phase 40 P17 | 12 min | 3 tasks | 1 files |
| Phase 40 P18 | 12 min | 3 tasks | 4 files |
| Phase 41 P01 | 9 min | 3 tasks | 8 files |
| Phase 41 P03 | 8 min | 3 tasks | 13 files |
| Phase 41 P02 | 25min | 3 tasks | 2 files |
| Phase 41 P04 | 15min | 2 tasks | 4 files |
| Phase 41 P05 | 15 min | 3 tasks | 6 files |
| Phase 41 P06 | 8 min | 3 tasks | 8 files |
| Phase 41 P07 | 15min | 2 tasks | 5 files |
| Phase 41.1 P01 | 68 min elapsed | 2 tasks | 1 files |
| Phase 41.1 P02 | 10min | 3 tasks | 11 files |
| Phase 41.1 P03 | 3min | 2 tasks | 3 files |
| Phase 41.1 P04 | 14 min | 3 tasks | 12 files |
| Phase 41.1 P05 | 10 min | 3 tasks | 17 files |
| Phase 41.1 P06 | 22min | 3 tasks | 13 files |
| Phase 41.1 P07 | 12min | 3 tasks | 10 files |
| Phase 41.1 P08 | 11 min | 3 tasks | 11 files |
| Phase 41.1 P09 | 12min | 3 tasks | 13 files |
| Phase 41.1 P10 | 10min | 3 tasks | 13 files |
| Phase 41.1 P11 | 17min | 3 tasks | 11 files |
| Phase 41.1 P12 | 18min | 3 tasks | 9 files |
| Phase 41.1 P13 | 17min | 3 tasks | 11 files |
| Phase 41.1 P14 | 63min | 3 tasks | 2 files |
| Phase 41.1 P15 | 8 min | 3 tasks | 13 files |
| Phase 41.1 P16 | 8 min | 3 tasks | 7 files |
| Phase 41.1 P17 | 75m | 3 tasks | 4 files |
| Phase 41.1 P18 | 26 min | 3 tasks | 6 files |
| Phase 41.1 P19 | 17 min | 3 tasks | 8 files |
| Phase 41.1 P20 | 25 min | 3 tasks | 8 files |
| Phase 41.1 P21 | 40 min | 3 tasks | 5 files |
| Phase 41.1 P22 | 10 min | 3 tasks | 8 files |
| Phase 41.1 P23 | 9 min | 3 tasks | 6 files |
| Phase 41.1 P24 | 8 min | 3 tasks | 7 files |
| Phase 41.1 P25 | 15 min | 3 tasks | 10 files |
| Phase 42 P01 | 10 min | 3 tasks | 10 files |
| Phase 42 P02 | 15min | 3 tasks | 3 files |
| Phase 42 P03 | 25 min | 3 tasks | 4 files |
| Phase 42 P04 | 20min | 3 tasks | 8 files |
| Phase 42 P05 | 25 min | 3 tasks | 7 files |
| Phase 42 P06 | 20 min | 3 tasks | 5 files |
| Phase 42.1 P01 | 15 min | 3 tasks | 10 files |
| Phase 42.1 P02 | 12 min | 2 tasks | 2 files |
| Phase 42.1 P03 | 22 min | 3 tasks | 5 files |
| Phase 42.1 P04 | 9 min | 3 tasks | 10 files |
| Phase 42.1 P05 | 40 min (executor), about 7 h elapsed | 3 tasks | 23 files |
| Phase 42.1 P06 | 95 min | 3 tasks | 4 files |
| Phase 42.1 P07 | about 2 hours | 3 tasks | 4 files |
| Phase 42.1 P08 | 5h 20m | 3 tasks | 4 files |
| Phase 42.1 P09 | 12h 30m | 3 tasks | 4 files |
| Phase 42.1 P10 | 33 min | 3 tasks | 4 files |
| Phase 42 P07 | 25 min | 2 tasks | 5 files |
| Phase 43 P01 | 15 min | 2 tasks | 2 files |
| Phase 43 P02 | 5h 16min elapsed (checkpoint wait included) | 3 tasks | 38 files |
| Phase 43 P03 | 9 min | 3 tasks | 0 files |
| Phase 43 P04 | 3 min | 3 tasks | 45 files |
| Phase 43 P05 | 12 min | 2 tasks | 3 files |
| Phase 43 P06 | 12 min | 2 tasks | 10 files |
| Phase 43 P07 | 10 min | 2 tasks | 1 files |
| Phase 43 P08 | 65 min elapsed | 3 tasks | 0 files |

*v2.4 per-plan timings are in the v2.4 phase summaries under `.planning/milestones/v2.4-phases/`.*

## Accumulated Context

### Decisions

Full decision log: `.planning/PROJECT.md` (Key Decisions). Roadmap decisions for v2.5:

- [Roadmap]: Order is 38 sync → 39 calendar write access → 40 notebooks + attribution page → 41 triage → (inserted 41.1 if anything is fix-now) → 42 re-verify. Sync first and re-verify last are the developer's decisions.
- [Roadmap]: ACCESS-01/02 share Phase 39 with WARN-01 (all three are FOMO's `tom_calendar` overrides, compared against tomtoolkit 3.1.0's upstream copies). WARN-04/07 sit with the notebook work in Phase 40 because `campaign_lifecycle_demo.ipynb` is both a byte-copier (WARN-05) and the attribution page's paired notebook, so it is rebuilt and re-executed once.
- [Roadmap]: Five phases under `granularity: coarse` — four are forced by the ordering constraints; the fifth keeps the security gate (Phase 39) verifiable on its own.
- [Phase 38]: 38-01: merge landed with SKIP=django-test,ruff,ruff-format so no reformat rides in the merge commit (D-02); developer approved staged resolution at Task 2
- [Phase 38]: 38-01: run_unattended cron line stays paused (restore: crontab $HOME/tmp/phase38-crontab.bak) until 38-03 restores it after the database migrate
- [Phase 38]: 38-02: SIM103 fixed in code (not by widening ruff ignores); smoke-test.yml gets the same ephemeris_segfault exclusion as the CI matrix; codebase maps edited alongside CLAUDE.md
- [Phase 38]: 38-03: no upstream file FOMO shadows changed between tomtoolkit 3.0.1 and 3.1.0; no SYNC-07 fix from the override comparison
- [Phase 38]: 38-03: fresh venv $HOME/venv/fomo_phase38_fresh kept for /gsd-verify-work (tomtoolkit 3.1.0, tom_jpl 0.3.0, full suite 2178 OK); dev DB migrated, backup src/fomo_db_20261007_pre_phase38.sqlite3; cron restored 18:29Z
- [Phase 38]: 38-04: PR #43 refreshed by publishing 372d02c, a merge -s ours of origin/main and a tree snapshot on issue37-code-only (plain fast-forward pushes); developer answered publish; CI (Django runner, pre-commit, docs) green on the snapshot
- [Phase 38]: 38-05: took main's side for the alerts/ include (deleted the four lines, ada2000) instead of re-adding tom_alerts to INSTALLED_APPS; D-03 not reopened
- [Phase 38]: 38-06: developer approved publish; issue37-code-only re-snapshotted (846be34) without the alerts/ route, plain fast-forward pushes, PR #43 still a draft, CI green on 3.10-3.12
- [Phase 38]: 38-07: G-38-1 closed by documentation only; src/fomo/local_settings.py is the canonical location and the wording names both old locations (repo root and src/) and main's PR #58
- [Phase 39]: 39-01: any logged-in user may write the calendar (D-01); five routes guarded at FOMO's URL conf, require_POST on delete-event/create-todo/update-todo, login next=/calendar/
- [Phase 39]: 39-01: CSRF failure on a signed-in calendar POST surfaces as 302 to login (tom_common Raise403Middleware), not 403; nothing is written
- [Phase 39]: 39-02: read-only visitor card lives inside event_form.html (one file, series/campaign blocks render once); a non-web URL value is never echoed on the anonymous card; todos stay readable to visitors
- [Phase 39]: 39-03: edit step counts form[hx-post*='/calendar/update/'] because the saved-event pop-up also holds upstream's add-a-todo form
- [Phase 39]: 39-04: gap 1 closed by docs and tests, not a CSRF_FAILURE_VIEW; CR-01 open self-registration recorded as an accepted risk (Tim Lister 2026-10-08); upstream Save and Edit label restored with a pinned body diff snapshot
- [Phase 39]: wave 3 ui.safety-gate block ("UI files changed, no UI-SPEC.md") overridden by the developer (2026-10-08): the only UI change is 65ba57c restoring a one-word button label, and 39-UI-REVIEW.md already audits the phase against the abstract standards
- [Phase 39]: 39-05: G-39-4 fixed minimally with an isinstance guard on high_band_attribution_candidates plus an action-first gate on the staff hint in event_form.html; header item 4 and the pinned snapshot updated in the same commit
- [Phase 39]: 39-05: G-39-3 is runbook-only; the template method=post hardening (39-REVIEW WR-01 item 2) was offered at UAT and not requested. campaign_attribution.candidates_for_event missing guard surfaced for Phase 41 todo triage (routed to Phase 41.1 at the Phase 41 UAT, gap G-41-2, 2026-10-13); guard added in 41.1-06 (ccf21ab)
- [Phase 39]: 39-06: G-39-7 closed test-only; the hint gate in event_form.html is correct and the staff conjunct is now pinned at view and template level (WR-04 fixed)
- [Phase 39.1]: 39.1-01: sun_event() crossing search memoised per process via lru_cache(maxsize=4096) helper below the validation, returning Time copies; _find_crossing is a 10-minute scan plus 14-step vectorised bisection, within 0.044 s of the pre-phase 1-minute scan
- [Phase 39.1]: Phase 39.1: race fixed by a per-process LocMemCache under manage.py test (argv[1]=='test' block above the local_settings fold tail) plus override_settings on the two cache-clearing classes
- [Phase 39.1]: Phase 39.1: --parallel with no worker count in the django-test hook and CI, hook keeps coverage, daily smoke test stays serial on purpose
- [Phase 39.1]: Phase 39.1: coverage config-file form (concurrency multiprocessing, parallel true) works; hook starts with coverage erase and runs coverage combine before reporting
- [Phase 39.1]: Phase 39.1: tblib approved by the developer and added to the dev extra
- [Phase 39.1]: 39.1-03: migration tests = the six MigrationExecutor TransactionTestCase classes, tagged @tag('migration'); excluded in the django-test hook only, CI keeps all 18
- [Phase 39.1]: 39.1-03: MD5PasswordHasher lives in the argv[1]=='test' block of settings.py only; django-test hook measured 2276 s -> 78 s (29.2x), coverage 93% -> 93%, so coverage stays in the hook
- [Phase 39.1]: 39.1-04: developer published the snapshot (commit 8cb2d2f) to draft PR #43; CI run 37941525172 green on 3.10-3.12 with --parallel, unit step 1019/1171/1140 s -> 163/110/160 s
- [Phase 39.1]: UAT (2026-10-09): code-review WR-01 (a dark window shorter than one 10-minute coarse step, possible above about 51.5° latitude, returns no crossings and campaign_gap files that date as unknown) accepted as shipped; no code or doc change requested; no currently stored site is affected
- [Phase 40]: Phase 40-01: notebook DB setup moved into docs/notebooks/fomo_nb_utils.py (setup_scratch_django / teardown_scratch_django); RuntimeError path check survives python -O; reconcile_campaign_runs_demo uses mode='snapshot' (mode=ro online backup), load_telescope_runs, backfill_lco and campaign_lifecycle use mode='fresh'
- [Phase 40]: 40-02: notebook guard checks current source (AST rules R0-R11) rather than committed output; all eight notebooks call setup_scratch_django; README/ROADMAP/REQUIREMENTS share one isolation-rule sentence pinned by a test
- [Phase 40]: 40-03: High-band attribution marker is border-0 border-start border-4 border-success; template class guard scans every repo-owned template directory (DIRS plus in-repo app dirs), never third-party apps
- [Phase 40]: 40-04: attribution return state travels as hidden form inputs plus one whitelisted redirect (attribution_return_state); the table prefixes live in campaign_tables.py so an unconfigured table still posts dismissed-page/confirmed-page — Keeps the tables free of any view import, and makes request=None tables post the same keys; a page past the end is kept as posted and django-tables2 renders the last page with rows
- [Phase 40]: 40-04: UI-SPEC F1 (scroll-margin-top 5rem on both section divs) and F3 (Undo-confirmation prompt says above; flash says the pair is now in Dismissed) applied in 66c1285 — User adopted both on 2026-10-09; they post-date the plan text
- [Phase 40]: 40-05: WR-02 decision -- notebook setup refuses any DATABASES alias other than default and any DATABASE_ROUTERS (refuse, not support)
- [Phase 40]: 40-05: helper fails closed -- settings checked before django.setup(); any later failure switches every alias to the dummy backend; _active_setup module-level record carries scratch dir and previous env to teardown
- [Phase 40]: 40-06: R12 reports database-routing names (not intent) in every notebook, Django-backed or not; its names also feed R0's unparseable-cell list so the two cannot drift
- [Phase 40]: 40-07: spiceypy 'Using fallback library' stderr line (a /home/ path) in campaign_lifecycle_demo is third-party log output, listed in the SUMMARY and left in place
- [Phase 40]: 40-08: R12/R0 guard extended to whole capabilities (process, environment, connection replacement, code from a string, ATTACH); the 40-06 completeness claim is withdrawn and the residual named in the docstring (D-G1)
- [Phase 40]: 40-08: helper switches every alias to the dummy backend before a best-effort close and re-raises its own error; teardown second line says what setup checked (D-G2)
- [Phase 40]: 40-09: all eight pre-executed notebooks re-executed on the exception-safe helper; teardown and refusal prose narrowed to what the helper checks (D-G2, D-G3); NF-14 labels and requirement-table citations made data-independent (D-G4); developer override for the residual WARN-02 risk recorded last (D-G1)
- [Phase 40]: 40-10: R12 matches every listed name at every identifier, in every dotted part of a str or bytes constant and in code inside strings (two levels); a string counts as code only when it holds a statement or a call
- [Phase 40]: 40-10: R0 is an allow-list over IPython's own TransformerManager (harmless only: %matplotlib inline, a first-line %%time or %%capture; %config is not harmless) plus an automagic rule for one-line cells built from IPython's live magic registry
- [Phase 40]: 40-10: R12 adds connection, _connections, Database, getoutputerror, get_output_error_code, process_handler, import_string, resolve_name, locate, Macro and ATTACH (; R6 adds copytree, copyfileobj, move and write_bytes
- [Phase 40]: 40-11: the guard module docstring and README describe the guard as 40-10 left it, rule by rule, and name exactly the residual RES; string code is described with 40-10's test (a string that parses and holds a statement or a call)
- [Phase 40]: 40-11: the _disable_django_databases docstring change is a docstring only, so no notebook is re-executed for IN-01 (D-G6 c); the matching warning text in the helper's code is left for Phase 41 triage; closed as obsolete at the Phase 41 UAT (gap G-41-2, 2026-10-13): quick task 261012-g4y (cc3a60e, ef0c58a) put the helper back to 819321e, which logs no clean-up warning (40-REVIEW-DISPOSITION.md, round-5 IN-01)
- [Phase 40]: D-G5 (5): Tim Lister approved the corrected WARN-02 override reason verbatim (2026-10-10T19:14:57Z); it names only what 40-10's tests and 40-11's guard docstring support, and the accepted residual is exactly the docstring's 'What the guard does not see' paragraph — Recorded in 40-VERIFICATION.md's one overrides: entry (44c33c6); the verifier applies or rejects it at re-verification
- [Phase 40]: 40-13: R0 automagic rule no longer exempts a name an earlier cell binds (IPython decides from the namespace at run time); R6 follows shutil names notebook-wide and reports distinctive copy names everywhere; R5/R7 read bytes; ipykernel>=7 in dev extra
- [Phase 40]: 40-14: developer (Tim Lister) approved the guard docstring, README paragraph and reworded override reason as drafted (accepted_at 2026-10-10T23:20:47Z); IN-01 stays open and out of scope, recorded for Phase 41; closed as obsolete at the Phase 41 UAT (gap G-41-2, 2026-10-13), the same finding as 40-11 (quick task 261012-g4y, cc3a60e and ef0c58a)
- [Phase 40]: 40-15 D-G11: R6 reports shutil, _shutil and write_bytes at every identifier and string part; shutil.which look-alike superseded on purpose
- [Phase 40]: 40-15 D-G13: IPyAutocall added to R12 DYNAMIC_CODE_NAMES; exit/quit autocall exception pinned, not closed; D-G12 gate unchanged and pinned
- [Phase 40]: 40-16: guard docstring, README and WARN-02 override reason recorded as developer-approved (approve, 2026-10-11T03:35:54Z); WARN-02/WARN-05 left for the verifier
- [Phase 40]: 40-17: IPython shell names join R12; is_django_backed, R3 and R4 read code inside strings; write_bytes keyed per cell (first text kept); every SHUTIL_MODULE_NAMES import followed (D-G16, WR-01, IN-01)
- [Phase 40]: 40-18: developer approved the guard docstring, comment, README and override-reason wording as drafted (approved_at 2026-10-11T13:37:50Z); residual is one class, any route through a name or form the lists do not contain
- [Phase 41]: 41-01: check script V2 reports one problem per todo file; todos closed with git mv plus a Closed section citing the introducing commit (0e0985d, 55e51e8, fe70d1a); the two parked todos carry a Triage section; seed gains the D-15 lines
- [Phase 41]: FIX-01..FIX-13 follow 41-CONTEXT table order and are never renumbered; D-08 fix-now outcomes take FIX-14 on
- [Phase 41]: D-08 approved 2026-10-13T04:21:50Z: cancelled cadence fix now (FIX-14), failed/aborted window drop, backlog 999.1 fix now with [o] (FIX-15)
- [Phase 41]: 41-04: the triage note (now .planning/v2.5-TRIAGE.md) written with 22 dispositions (4 closed, 15 fix now FIX-01..FIX-15, 2 park, 1 drop); Pending after this phase: 16
- [Phase 41]: 41-05: FIX-01..FIX-15 added and Phase 41.1 (Triage Fixes) inserted once; backlog 999.1 moved into 41.1 as FIX-15 (the [o] marker); 41-check.sh all green
- [Phase 41]: 41-06 (G-41-2): the 23 review findings Phases 39, 39.1 and 40 sent to Phase 41's triage are routed to Phase 41.1 as a ROADMAP scope list with one success criterion and no REQ-IDs; round-5 IN-01 (decisions 40-11 and 40-14) and round-6 IN-02 are closed as obsolete after quick task 261012-g4y; the triage note is now .planning/v2.5-TRIAGE.md
- [Phase 41]: 41-07 (G-41-5): the four accessibility items Phase 40's UI design contract and UI review sent to Phase 41 (40-UI-SPEC.md F6 and 40-UI-REVIEW.md: colour-only band cue, unlabelled candidate checkbox, band select that submits on change, btn-sm under 44px on the attribution page) join the Phase 41.1 scope list as their own group with no REQ-IDs; success criterion 5 closes a UI item in the 40-UI-SPEC.md F6 row; the template fix is Phase 41.1's
- [Phase 41.1]: 41.1-01: FIX-11 verdict PARK -- /api/observations/ honours proposal/request_id/request_state/start_after but its items carry no configuration_statuses and give request as a nested object; 41.1-03 parks FIX-11 and records the finding
- [Phase 41.1]: 41.1-01: run_unattended cron paused 2026-10-14T15:17:53Z (developer-installed); restore in 41.1-14 with crontab "$HOME/tmp/phase41.1-crontab.bak"
- [Phase 41.1]: 41.1-01: a run_unattended tick hung 4 days on a portal read with no timeout, holding the cron lock and silently skipping every tick; stopped with SIGTERM 2026-10-14T15:18:30Z, DB unchanged; needs a todo (outside 41.1 scope)
- [Phase 41.1]: 41.1-02: FIX-07 bare-code rule refuses a leading token that contains a digit and is not a SITES key or the start of one; a test asserts no SITES key contains a digit so a future digit-bearing telescope name forces a revisit
- [Phase 41.1]: 41.1-02: IN-03 exact-zero handling reports a shared zero sample once and drops a touch without a sign change, matching the dense-scan oracle; default-step results stay bit-identical
- [Phase 41.1]: 41.1-03: FIX-11 parked inside 41.1 on the 41.1-01 verdict (PARK) -- /api/observations/ items carry no configuration_statuses (0 of 100), request is a nested object, paging not shown, 77,307 blocks (about 774 pages) vs about 114 per-request calls per tick; per-request lookup stays
- [Phase 41.1]: FIX-02: a re-classified run's own unconfirmed RUN:{pk} container is deleted on the next reconcile (legacy_deleted); a confirmed one is kept (detach_declined), one attributed to another run is left alone (blocked); detached is always 0 and stays in the result for compatibility
- [Phase 41.1]: 41.1-05: FIX-03 warning is advisory only -- CampaignRunAdmin.save_model saves first, then shows the Surface 7 WARNING only when this save changed telescope_class or site and both are set; never a ValidationError, never clears the class (CR-01)
- [Phase 41.1]: 41.1-05: the notebook helper's configured-but-not-ready refusal leaves a configuration it did not make untouched (by design); its fail-closed proof is the settings-import-failure test, whose second setup meets that refusal
- [Phase 41.1]: 41.1-06: FIX-01 Dismiss of a pair not on offer reuses the confirm path's warning and writes no dismissal row; a second Dismiss of an already-dismissed pair now warns
- [Phase 41.1]: 41.1-06: the event_form snapshot's first line is the header sha256 and its test asserts tomtoolkit 3.1.0 first (39 WR-02, WR-03)
- [Phase 41.1]: 41.1-06: the stale-tab CSRF test logs out through /accounts/logout/ because Client.logout() also drops the CSRF cookie
- [Phase 41.1]: 41.1-07: worklist pages are read from the validated return state, so a dropped value (even 0) renders page 1 and the pager agrees; an in-pattern page past the end renders the last page with rows
- [Phase 41.1]: 41.1-07: data-candidate-run sits after class on each candidate tr, so the notebook's <tr class="..." regex still matches the High row
- [Phase 41.1]: FIX-14: a CANCELED record with no stored block is stage 'cancelled-unplaced'; it gets no event, its old event is removed with its companion row and counted in cancelled_unplaced, a staff-confirmed one kept and counted in cancelled_unplaced_kept
- [Phase 41.1]: One summary formatter, observation_projector.format_sweep_counters(counters, *, dry_run), for project_observation_calendar and unattended.step_project_sweep; a dry run prints both site-lookup counters as 'not attempted (dry run)' (FIX-06)
- [Phase 41.1]: FIX-08: a raised link write is OUTCOME_FAILED (a raised match check stays OUTCOME_SKIPPED); the discovery tick summary is 'swept, failed[ (codes)], linked (would link in a dry run), links skipped, links failed'; only a failed write fails the step; counts ride as a LinkCounts keyword, never parsed from a summary
- [Phase 41.1]: FIX-12 write side: both discovery commands store location.site as parameters['request_site'] only when set, never under 'site'
- [Phase 41.1]: FIX-15: took_data is preserved by the discovery sweep (membership, False included) one plan before its writer in 41.1-10
- [Phase 41.1]: FIX-15: status_vocabulary.is_part_observed() (WINDOW_EXPIRED and parameters['took_data'] is True) is the one predicate the title rule and classify_record() share, so [o] on the calendar and PART_OBSERVED in the tally never disagree
- [Phase 41.1]: FIX-15: the sweep's took-data lookup (resolve_observed_site, before the successful-terminal check) runs once per WINDOW_EXPIRED record with both stored times; a stored True or False is final, a failed lookup is retried, and it counts under site_lookups / site_lookup_failed (A5)
- [Phase 41.1]: FIX-15: PART_OBSERVED counts in nights_failed (UI-SPEC F5) and TALLY_CACHE_KEY_VERSION is v3; campaign_gap._CLAIMING_DISPLAY_STATES is unchanged (Open Question 3, left for Phase 42)
- [Phase 41.1]: FIX-12 (D-11): title token order is observed site (observed/completed-no-block, unchanged) > restricted site via SITE_TELESCOPE_MAP (LSC-1m0, FTN/FTS per A2; else <SITE>-<class>) > LCO-<class>; SOAR stays SOAR (A3); calendar_utils.request_telescope_label()
- [Phase 41.1]: FIX-12 F4 (41.1-11): campaign_attribution.py unchanged -- LCO-1m0 falls through to the aperture class; LSC-1m0 and other multi-telescope site tokens get no site tier since LCO_SITE_CODE_TO_OBSCODE holds coj only; a site-to-obscodes table is a developer decision (deferred-items.md)
- [Phase 41.1]: 41.1-11 notebook: project_observation_calendar_demo makes no portal request -- a stand-in answers the sweep's block lookup ('no block') and make_request is patched to raise; [o] is shown on rolled-back throwaway records
- [Phase 41.1]: FIX-13: the campaign table instrument cell picks its link from the row type -- model rows (staff) to the admin change page, .values() dict rows (public) to #run-<pk>; blank text reads 'Run <pk>'
- [Phase 41.1]: FIX-10: rollup['unused_by_proposal'] drives one line per proposal code above the campaign table; a rendered run drops its [U] when its code has a line and it has no allocation events of its own; TALLY_CACHE_KEY_VERSION stays v3 (the list is live, cached as [])
- [Phase 41.1]: 41.1-13 FIX-09: the gap window starts at the form's start date (default today, any date); clamp_date_range(start, requested_end) anchors the 90-day default, 180-day cap and floor on it; the page shows Window analysed: YYYY-MM-DD to YYYY-MM-DD
- [Phase 41.1]: 41.1-13: campaign_lifecycle_demo.ipynb's new Phase 41.1 page reads use a private LocMemCache; the scratch notebooks' shared /tmp file cache is deferred (deferred-items.md)
- [Phase 41.1]: 41.1-14: the developer approved the one real tick (run-tick, 2026-10-14T19:16:34Z); A2, the placed-[S] token and A7 stand as accepted defaults
- [Phase 41.1]: 41.1-14: the developer wants the attribution site tier for LSC/CPT/ELP/TFN/OGG tokens fixed inside Phase 41.1 by a gap-closure plan after phase verification (evidence in 41.1-ROLLOUT.md site_tier_evidence); no code changed in 41.1-14
- [Phase 41.1]: GC-01: no throttle on the gap view; the 5-year start-date bound answers WR-02 (developer decision 2026-10-14)
- [Phase 41.1]: Table page, size and sort values go through one shared sanitiser (sanitised_table_query) before every RequestConfig (GC-03)
- [Phase 41.1]: GC-02 supersedes 41.1-08's A7 truth: a staff-confirmed event of a cancelled-unplaced request is kept untouched except its title's leading marker, re-marked [C] by project_record() and the real sweep
- [Phase 41.1]: 41.1-17: LCO site tier keys on the developer-approved (site, class) telescope sets (seven pairs, 14 obscodes; decision narrow = all kept, 2026-10-15T01:40:42Z; rows approved yes: Q63 Q64 W85 W86 W87 K91 Z31 Z24 for 41.1-18); gap analysis left on LCO_SITE_CODE_TO_OBSCODE as accepted debt (SEED-261007-j63, Phase 42 GAPB-01)
- [Phase 41.1]: 41.1-18: created the eight approved LCO telescope Observatory rows on the developer database (create-only, cron lock, backup first); proof passes each event its own instrument; allocation reads LCO_SITE_CLASS_OBSCODES
- [Phase 41.1]: 41.1-19: the record worklist scores a record with its own telescope token (event telescope, else observation_projector.telescope_token()); WR-06 developer decision 2026-10-14; table and softened rule unchanged
- [Phase 41.1]: 41.1-19: sanitised_table_query writes a plain-digit page size and keeps one value (the last) per page, size and sort key, so tables and return state agree (IN-08/GC-03)
- [Phase 41.1]: WR-05 (developer, 2026-10-14): GC-02 stands; a kept confirmed event re-marked [C] keeps its Status:/Stage: lines; no code change, runbook [C] row records it, ledger row skipped
- [Phase 41.1]: IN-07: the gap form start-date initial is assigned from the _today seam in __init__ (a class-level reference keeps the callable Django captured and ignores a test patch)
- [Phase 41.1]: 41.1-21 WR-02 (developer 2026-10-15): a step-2 site mismatch gets no sole-High bulk-confirm checkbox at render or POST but stays High, listed and single-confirmable; HIGH_BAND_MIN and band_for_score unchanged
- [Phase 41.1]: 41.1-21 IN-03 (developer 2026-10-15): step 4 reads the orphan's aperture class from its LSC-1m0/COJ-1m0/LCO-1m0 token before its instrument; supersedes 41.1-20 truth 8 for OGG-0m4
- [Phase 41.1]: 41.1-22 IN-01: the gap view reads today through campaign_forms._today() looked up via the module at call time (one seam for the form initial, its 5-year bound and the view default)
- [Phase 41.1]: The LCO family word SCICAM is partial instrument evidence (0.50); the model token decides a full match
- [Phase 41.1]: Bulk-confirm server gate delegates to _sole_high_candidate_pk(); gate refusals warn apart from claimed pairs
- [Phase 41.1]: WR-02 decided keep-step-2 (developer, 2026-10-15T18:05:41Z): the sole-High checkbox gate stays on step 2's site mismatch; other telescope mismatches keep the checkbox, runbook says so, test pins it, AR-41.1-06 accepts T-41.1-71
- [Phase 41.1]: WR-07 option (b) (developer, 2026-10-15), executed in 41.1-25: a different camera at a matching site stays High 0.82 and listed with its own Confirm but gets no bulk-confirm checkbox; AttributionCandidate.checkbox_eligible requires instrument similarity strictly above INSTRUMENT_FAMILY_ONLY_SIMILARITY, read by _sole_high_candidate_pk() at the page and the server; band, score, weights and HIGH_BAND_MIN unchanged
- [Phase 42]: BASE for Phase 42 is 1003b8d3; one suite run (2649 unit, 15 functional, 38 notebook guard, all OK) is cited by every v2.4 re-verification report (D-11) — The code at BASE equals the last code commit 9517db00, so one run describes it; a 42.1 code change needs a new run
- [Phase 42]: Phase 34 re-verification: score rule confirmed (superseded truths count in neither numerator nor denominator); all 12 superseded entries agreed; gap G-34-R1 recorded not fixed; human item 1 left open as a forward watch; Phase 42.1 not inserted
- [Phase 42]: Phase 35 re-verified: passed 247/247, 6 superseded entries agreed, D-17 check found 0 trigger rows (CR-05 todo stays parked), human item 1 passed, no Phase 42.1
- [Phase 42]: 42-04: Phase 36 re-verified (gaps_found 82/85, WR-22 override carried); both gaps fix-now as FIX-16 (portal request timeouts) and FIX-17 (fresh-host step 1 cut to about 10 lines); Phase 42.1 inserted and 42-07 waits for it
- [Phase 42]: Phase 37 re-verified (gaps_found 92/95): six split parts superseded and agreed; G1 (LCO site resolution in the gap analysis) fix-now as FIX-18, G2 (part-observed nights claim no night) recorded, G3 (unused-night border on filled bars and no status-ring legend entry) fix-now as FIX-19; FIX-18 and FIX-19 added to Phase 42.1
- [Phase 42]: Plan 42-06: Phase 37.1 re-verified (gaps_found 176/177, 16 superseded split parts agreed); G1 (a real request id in an example log line) recorded, human item 1 passed; no fix-now gap. Plan 42-07 waits for Phase 42.1 (FIX-16..FIX-19 from Phases 36 and 37).
- [Phase 42.1]: 42.1-01: every portal make_request carries a named timeout (10 s per-request via observation_blocks._API_TIMEOUT_SECONDS, shared by the manual records command; 30 s per request-group listing page); a timed-out block lookup stays a counted failed lookup, a timed-out listing or status refresh fails its step; whole-tick limit deferred to a todo (D-25)
- [Phase 42.1]: FIX-17: fresh-host step 1 cut to 11 lines; fallback reasoning moved to one sentence in step 6, tmpfiles.d and file-mode detail dropped from the runbook
- [Phase 42.1]: FIX-19: unused-night dash is 2px currentColor (text colour from fill luminance), contrast floor 2.3:1 pinned by TestUnusedNightDashContrast; no fourth ring colour (D-13)
- [Phase 42.1]: FIX-19: ring CSS strings named QUEUED_RING_CSS/TERMINAL_RING_CSS in calendar_display_extras.py, shared by status_border_css() and status_ring_legend()
- [Phase 42.1]: wave 3 ui.safety-gate block ("UI files changed, no UI-SPEC.md") overridden by the developer (2026-12-18): the UI change is plan 42.1-03's D-21 dashed border and the status-ring legend in calendar.html and calendar_display_extras.py, covered by a contrast test, with the developer's look at the 13 July 2026 cell scheduled for the Phase 37 re-run checkpoint (plan 42.1-09); the override carries to later waves that change no further UI files
- [Phase 42.1]: FIX-18: the gap analysis matches an observation on its (site, aperture class) pair through LCO_SITE_CLASS_OBSCODES (13 pairs, 26 obscodes, six developer-confirmed 0.4-metre pairs added); a COJ 1-metre night claims at Q63 and Q64, never E10; the one-entry site table is retired; dome-exact matching is a todo (D-18, D-19)
- [Phase 42.1]: Plan 42.1-05 pinned code_head 0d8fa71b after a six-round pre-freeze review (17 findings, all fix-now, 16 fix commits); suites and the django-test hook recorded green in 42.1-BASELINE.md
- [Phase 42.1]: 42-check.sh V0 cannot print OK for reports whose Phase 42 status is gaps_found (verification.status reports stale only for a passed report); 42.1-BASELINE.md records the real status_before, and the V0 preconditions of plans 42.1-08 to 42.1-10 need the orchestrator's attention
- [Phase 42.1]: wave 5 ui.safety-gate block carried under the wave 3 override, as an orchestrator judgment (2026-12-18): the one further UI change is the 'Claimed at another telescope' line in campaignrun_gap_analysis.html (12 lines), which the developer chose at the pre-freeze review (WR-01, option b) and which was reviewed in rounds 2 to 6; the code head is pinned at 0d8fa71b, so a design contract that changed a template would repeat plan 42.1-05 Task 3 and all five re-runs
- [Phase 42.1]: 42.1-06: Phase 34 re-run (full mode) is gaps_found 91/94 with no new gap; G-34-R1 recorded again; human item 1 stays open (forward watch on record 4463881, read after 2026-12-24)
- [Phase 42.1]: 42.1-07: Phase 35 delta re-run (D-23) is passed 247/247 with no gap and no new supersession; 42 truths re-derived and 205 carried on two git diff --quiet checks; the delta was two covered files (the runbook and campaign_views.py), not the runbook alone
- [Phase 42.1]: Phase 36 42.1 re-run: passed 86/86; G1 (FIX-16) and G2 (FIX-17) closed with the developer's agreement; WR-22 override carried; both runbook readings passed (research assumption A1 still untested on a live stall; advisories 7 and 8 open)
- [Phase 42.1]: Phase 37 42.1 re-run: gaps_found 94/95; G1 (FIX-18) and G3 (FIX-19) closed and agreed; G2 (part-observed nights) recorded again; 13 July look and ring legend passed
- [Phase 42.1]: Phase 37.1 delta re-run (42.1-10): gaps_found 176/177, delta split 142 re-derived and 35 carried agreed, all 16 superseded entries agreed, G1 (IN-38) recorded again; V7 prints OK for all five re-runs; no phase inserted and no code change after code head 0d8fa71b, so plan 42-07 may run once Phase 42.1 is verified
- [Phase 42.1]: Phase 42.1 closed 2026-12-19: verification passed (93/94 at the report, the A1 backstop truth then confirmed at UAT); UAT 3/3 — A1 confirmed by a scratch reproduction (flock 2.37.4: both locks free after `kill` of the Python process, the flock wrapper exits), the T-37-09 `.only()` prohibition accepted on the reading at HEAD (option (a), no pinning test planned), and the 14 judgment-tier prohibition verdicts confirmed; security 35 threats / 0 open; plan 42-07 may run next
- [Phase 42]: 42-07: the v2.4 record was written after Phase 42.1 landed; both suites passed at HEAD (unit 2708 tests, functional 15 tests); table rows 34, 35, 36, 37, 37.1 and recorded-gap bullets written
- [Phase 42]: Phase 42 closed 2026-12-19: verification passed 12/12; UAT 1/1 — the developer confirmed the three judgment-only prohibition groups J1 to J3 (no executor-side verifier dispatch; no live-database read, management command, crontab change, heartbeat or MPC call; no hand edit of a verifier-written report field); security 0 threats open; the last v2.5 phase, so the milestone is ready for /gsd-complete-milestone
- [Phase 38]: Phase 38 re-verified at HEAD 2026-12-20 after its report went stale: 71/76 must-haves (3 superseded), no gaps; UAT 5/5 answered (4 pass, 1 issue already closed by 38-07); report status set to passed. Test 5 decision: the truths that compare the branch with `main` are read against main at the merge (a910c17), where every one holds. `main` has since moved to e232274e (51 commits, PR #79); with no milestone planned after v2.5, the developer chose to do a second sync with `main` now, as a new v2.5 phase, before the milestone closes
- [Phase 43]: 43-01: conflicted may be 'none'; S25 puts a snapshot row last; S13 re-run half proven on ff8dd3c2 (reproduces)
- [Phase 43]: 43-02: developer approved the staged merge resolution and the package list for 43-03 at 2026-12-21T19:18:40Z; merge commit c940d2d0 (parents a4ed05dd, e232274e) made with SKIP=django-test,ruff,ruff-format; S09, S11, S15, S25 OK; not pushed
- [Phase 43]: 43-03: developer approved the pause window at 2026-12-21T21:24:35Z (answer: Approve: run it now); cron line paused 2026-12-21T13:25:36-08:00, restored 13:26:07-08:00 (31 s, 0 ticks missed); real database migrated to tomtoolkit 3.2.2 with every user NON_SIDEREAL
- [Phase 43]: 43-04: no rule added to the ruff ignore lists and no noqa; the three unfixable findings were fixed by hand before the two tool-only commits, each proven pure by an S13 re-run on its parent
- [Phase 43]: 43-05: pin test re-pinned to tomtoolkit 3.2.2 without loosening it; all five shadowed files byte-identical between 3.1.0 and 3.2.2, no override hides an upstream change (D-10, D-11)
- [Phase 43]: 43-06: the deployment guide owns the web-process settings (SECRET_KEY, DEBUG, ALLOWED_HOSTS and the 400 warning) and the runbook points at it; one crontab example carries the runner line and the monthly refresh line; CLAUDE.md and the codebase maps name ruff 0.17.6, Python 3.11 to 3.14, tomtoolkit 3.2.2 and the real fomo.local_settings import
- [Phase 43]: 43-08: the developer looked at the synced branch under gunicorn (port 6731, DEBUG off, a database copy) and answered 'Looks right' at 2026-12-21T23:08:27Z (15:08:27 PST); gunicorn stopped, copy deleted, main's deployment, local_settings.py and the real database unchanged (SYNC-22)

### Pending Todos

- [2026-09-01] [general] Add TTL cache to attribution banner count — [todo file](.planning/todos/pending/2026-09-01-add-ttl-cache-to-attribution-banner-count.md)
- [2026-10-07] [allocation-projector] "Revisit 'a human-confirmed allocation night is not retired' if a real doubled night ap… — [todo file](.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md)
- [2026-12-17] [unattended] "Bound a whole unattended tick with a wall-clock limit" — [todo file](.planning/todos/pending/2026-12-17-bound-a-whole-unattended-tick-with-a-wall-clock-limit.md)
- [2026-12-17] [campaign-gap] "Match gap-analysis claims to the dome when the enclosure is stored" — [todo file](.planning/todos/pending/2026-12-17-match-gap-analysis-claims-to-the-dome-when-the-enclosure-is-stored.md)

### Blockers/Concerns

- [Phase 39+]: PR #58 (`production-deploy` → `main`) switches `main`'s `settings.py` to `from .local_settings import *`. At the next sync with `main`, keep the branch's absolute `from fomo.local_settings import *` — its `ImportError` guard tolerates only that module name, and the relative form crashes every checkout without the file under `manage.py` (38-REVIEW WR-02).
- [Phase 38 follow-ups]: 38-07's docs commits reached PR #43 in the 39.1-04 snapshot (8cb2d2f); still open: REQUIREMENTS.md traceability table lacks PROP-01, SITE-10, DEP-01 (phase.complete warning).
- [Phase 41.1]: the review ledger (41.1-REVIEW-DISPOSITION.md) leaves six info findings open — IN-05, IN-06, IN-10, IN-12 (earlier rounds) and IN-13, IN-14 (round 5: one unqualified runbook sentence and a docstring clause about alike-spelt camera models; three sole-candidate test premises never asserted). Documentation and test hygiene, no code defect; pick them up at the next touch of the attribution files.
- [Phase 42]: part-observed ([o]) nights still count as gaps in the gap analysis (campaign_gap._CLAIMING_DISPLAY_STATES is OBSERVED and SCHEDULED; 41.1 Open Question 3); GAPB-01 on Didymos July 2026 will list records 48, 51 and 54 as gaps -- recorded as Phase 37 gap G2 at both re-runs (Phase 42 and Phase 42.1), not fixed this milestone.

### Quick Tasks Completed

| # | Description | Date | Commit | Directory |
|---|-------------|------|--------|-----------|
| 261012-g4y | End Phase 40 at 40-04 plus the 40-05 helper fix: guard and pyproject back to 40-04, helper and tests back to 40-05, README IN-01 fix, all eight notebooks re-executed; override drafted for approval | 2026-10-12 | ef0c58a | [261012-g4y-end-phase-40-at-40-04-plus-the-40-05-hel](./quick/261012-g4y-end-phase-40-at-40-04-plus-the-40-05-hel/) |

### Roadmap Evolution

- Phase 39.1 inserted after Phase 39: Test-Suite Speed-Up: memoise sun_event(), cheaper crossing search, --parallel in CI and the django-test hook, fast test hasher and tagged migration tests, so the hook drops from ~10 min to ~1 min and commits stop needing SKIP=django-test (source: todo 2026-10-08) (URGENT)
- Phase 41.1 inserted after Phase 41: Triage Fixes: the 15 fix-now items of Phase 41's triage (FIX-01..FIX-15; scope in .planning/v2.5-TRIAGE.md), one phase with plans grouped by module (D-03) (source: Phase 41 triage) (URGENT)
- Phase 41.1 scope widened 2026-10-13 (Phase 41 UAT, gap G-41-2): the 23 review findings Phases 39, 39.1 and 40 had sent to Phase 41's triage join it as a scope list in its ROADMAP section, with one success criterion and no new REQ-IDs; two obsolete Phase 40 findings were closed in their ledger instead
- Phase 41.1 also takes the Phase 40 UI items 2026-10-13 (Phase 41 UAT, gap G-41-5): the four accessibility items 40-UI-SPEC.md F6 and 40-UI-REVIEW.md had sent to Phase 41 (colour-only band cue, unlabelled candidate checkbox, band select that submits on change, `btn-sm` below 44px on the attribution page) join its ROADMAP scope list as their own group, with no new REQ-IDs; the template fix is Phase 41.1's
- Phase 42.1 inserted after Phase 42: Re-verification Fixes (URGENT)
- Phase 42.1 scope widened 2026-12-17 (Phase 42 re-run of Phase 37): FIX-18 (LCO site and aperture resolution in the coverage-gap analysis) and FIX-19 (visible dashed border on a filled unused night and a legend entry for the status ring) join FIX-16 and FIX-17; Phase 37 gap G2 (part-observed nights claim no night) is recorded, not fixed
- Phase 43 added: Second sync with main
- Phase 44 added: Re-verify after the second sync

## Deferred Items

Items acknowledged and deferred at the v2.4 close, most recent first. (Before that close, 7 quick tasks
and 4 debug sessions the audit flagged were found to be complete and closed in f45e17e rather than deferred.)

| Category | Item | Status | Deferred At | Milestone |
|----------|------|--------|-------------|-----------|
| deferred_items | 33/deferred-items.md: flaky `test_observatory_create_form_submits_to_observatory_url` (live MPC call timed out) | acknowledged | 2026-10-06 | v2.4 |
| deferred_items | 37/deferred-items.md: flaky `test_observatory_create_form_submits_to_observatory_url` (order-dependent Playwright failure in full run) | acknowledged | 2026-10-06 | v2.4 |
| seeds | SEED-003 | dormant | 2026-10-06 | v2.4 |
| seeds | SEED-004 | dormant | 2026-10-06 | v2.4 |
| seeds | SEED-261007-5pe | dormant | 2026-10-06 | v2.4 |
| seeds | SEED-261007-j63 | dormant | 2026-10-06 | v2.4 |
| todos | 2026-09-01-add-ttl-cache-to-attribution-banner-count.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-09-01-skip-sun-event-computation-for-already-existing-reconciler-n.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-02-run-pre-executed-demo-notebooks-against-a-scratch-db-copy-ne.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-a-failed-or-aborted-record-keeps-its-last-scheduled-window-i.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-isolate-the-campaign-table-query-count-test-from-the-shared.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md | (presence-only) | 2026-10-06 | v2.4 |
| todos | 2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md | (presence-only) | 2026-10-06 | v2.4 |

## Session

**Last session:** 2026-12-21T23:10:27.856Z
**Stopped at:** Completed 43-08-PLAN.md
**Resume file:** None

## Operator Next Steps

- Next command: `/gsd-execute-phase 43` (after `/clear`); Phase 43 was planned 2026-12-21 (9 sequential plans; developer checkpoints at the merge approval, the cron-pause window and real migrate, the gunicorn hand-run, and the snapshot and pushes). Its context was gathered 2026-12-20 (43-CONTEXT.md) and Phase 44 (Re-verify after the second sync) was added the same day and still needs `/gsd-discuss-phase 44`. Two side items from that discussion: a todo on healthcheck alerts for LCO reads that recover on re-check (`.planning/todos/pending/2026-12-21-a-slow-lco-read-that-recovers-on-re-check-still-fails-the-tick.md`), and Phase 34's human item 1, which the developer watched on request 4483480 on 2026-12-21 and judged equivalent (evidence in `34-HUMAN-ITEM-1-EVIDENCE-4483480.md` beside the archived Phase 34 report; the report itself is updated by Phase 44). Do not run `/gsd-complete-milestone v2.5` yet: at the Phase 38 UAT (2026-12-20) the developer chose to bring the branch up to today's `main` (e232274e, 51 commits past the a910c17 merge) before v2.5 closes, because no later milestone is planned. Inputs to that phase: main's new floors (`requires-python >=3.11`, `tomtoolkit>=3.2.2`, `whitenoise>=6.12.0`, `ruff>=0.17.6` with ruff-pre-commit rev v0.17.6, `factory_boy >=3.3.3`, setuptools>=84.2.1), the `deploy` extra, the CI changes (job timeouts, the Python 3.11/3.12/3.14 matrix, the ObsCodes seed step), PR #58's settings.py, and the tomtoolkit-floor reliance item; expect the merge to make some verification reports stale again. The eight v2.5 phases so far are complete and verified; Phase 42 closed 2026-12-19 with UAT 1/1. Phase 34's human item 1 (the live [Q] to [S] to [O] watch on record 4463881, whose [O] step can be read after 2026-12-24) is still open and is recorded in the v2.4 entry of MILESTONES.md. Code commits run the full django-test hook in about 80 s; `SKIP=django-test` is only for .planning-only commits or a deliberately red work-in-progress commit
- Phase 41.1 closed every routed review finding and Phase 40 UI item except six open info findings in 41.1-REVIEW-DISPOSITION.md (IN-05, IN-06, IN-10, IN-12, IN-13, IN-14 — doc and test hygiene); FIX-11 is parked inside 41.1 by the 41.1-01 verdict (portal API carries no configuration_statuses)
- Carried from Phase 38: REQUIREMENTS.md traceability table lacks PROP-01, SITE-10, DEP-01
