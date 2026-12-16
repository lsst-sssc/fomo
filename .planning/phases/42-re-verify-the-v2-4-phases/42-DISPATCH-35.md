Verify phase 35 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 251):
**Goal**: An allocation — classical schedule line, approved submission, TBD/range run, campaign or no campaign — draws its own sunset→sunrise intent nights and hands each night over the moment a real observation links to it; `load_telescope_runs` writes allocations instead of calendar events.
Phase requirement IDs (verbatim, line 253):
**Requirements**: ALLOC-01, ALLOC-02, ALLOC-03, ALLOC-04, ALLOC-05
Success criteria -- the roadmap contract, verbatim from lines 258-262. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. An allocation with a resolved site and an awarded window shows one sunset→sunrise event per window night at that site; a queue-scheduled, class-wide or satellite run keeps its single whole-window entry instead of being fanned out per night
  2. Allocation nights follow the site-local observing night, verified for a Chilean and an Australian site, so a night never lands on the wrong calendar day
  3. Linking an `ObservationRecord` to an allocation night removes that night's allocation event and leaves the observation's own event untouched; unlinking restores the allocation night, and neither transition edits the observation's event
  4. Importing a classical schedule file with `load_telescope_runs` produces the same per-night calendar it produced before — but by way of an allocation record, not a direct event write — and re-running the import changes nothing
  5. After the stated cutover step runs, an operator looking at the calendar sees one event per night: no duplicate and no orphan left behind from the old `load_telescope_runs` events or the reconciler's `RUN:{pk}:{date}` events
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/35-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 253/253 must-haves verified, verified 2026-09-16T19:14:26Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- CLAUDE.md
- docs/notebooks/pre_executed/reconcile_campaign_runs_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/admin.py
- solsys_code/allocation_projector.py
- solsys_code/campaign_reconciler.py
- solsys_code/campaign_views.py
- solsys_code/management/commands/load_telescope_runs.py
- solsys_code/management/commands/reconcile_campaign_runs.py
- solsys_code/models.py
- solsys_code/observation_projector.py
- solsys_code/telescope_runs.py
- solsys_code/tests/test_campaign_reconciler.py
- solsys_code/tests/test_load_telescope_runs.py
- solsys_code/tests/test_observation_projector_signals.py
- solsys_code/tests/test_reconcile_campaign_runs.py
- solsys_code/tests/test_telescope_runs.py
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/35-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 249-262 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
## Decisions from earlier Phase 42 checkpoints
Score rule, as the ledger's `score_rule:` line now reads (confirmed at the Phase 34 checkpoint, 2026-12-16): "superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately (confirmed at the Phase 34 checkpoint, 2026-12-16)". Apply it here.
No FIX id is queued for Phase 42.1: Phase 34 ended with `fix_ids: none` and no Phase 42.1 exists (its one gap was recorded, not fixed now). So no un-landed fix touches any file in this packet's moved-files list, and every Phase 35 truth is judged against HEAD as it stands.
## Phase-specific leads
Leads, not findings. Decide each under the brief's sections 5 and 6 (D-02, D-05).
a. FIX-02 against 35-02's truth (the re-classification convergence tests assert D-14's delete for leftover `ALLOC:{pk}:*` nights and the unchanged detach-never-delete rule for `RUN:{pk}` containers) and 35-06's truth (the bare `RUN:{pk}` container keeps the existing detach-never-delete rule). Under FIX-02 a re-classified run's own unconfirmed `RUN:{pk}` container (url equal to `run_container_url(run)`) is deleted on the next reconcile and counted in `legacy_deleted`; a confirmed one is kept (`detach_declined`); one attributed to another run is left alone (`blocked`); adopted or hand-entered containers keep the detach rule. Read `solsys_code/campaign_reconciler.py` `_split_stale_owned_events`, `_detach_stale_family_events` and the attribution-release step beside them (the name `_stale_attributions` in the plan text does not exist as a function at HEAD; find the step by what it does). Split the truth (brief 6): the reconciler's own unconfirmed container goes under `superseded:` citing FIX-02, while adopted, hand-entered, confirmed and other-run containers keeping the detach-never-delete rule stay verified or gapped. Never drop the whole truth.
b. FIX-07 against the classical-ingest truths: schedule-file lines starting `#` are skipped and counted (`comments: N`) and a bare proposal code raises `ValueError` before the status check (`solsys_code/telescope_runs.py` `parse_run_line`, `_resolve_status`; the count is in `load_telescope_runs.py`). SC 4 (re-running the import changes nothing) still has to hold.
c. FIX-03 (`CampaignRun.telescope_class` help text and a non-blocking admin warning when site and class are both set, never a validation error) and FIX-05 (`run_status` help text: `planned` covers awarded and ongoing) touch Phase 35's admin and run truths.
d. Phase 41.1 plans 41.1-17 and 41.1-18: `LCO_SITE_CLASS_OBSCODES` (seven site and class pairs, developer-approved 2026-10-15) is defined in `solsys_code/campaign_attribution.py` and read at HEAD by attribution and by `proposal_allocation.py`. Find where the allocation path resolves a run's site and whether it now rests on that table, and test SC 1 and SC 2 (nights at the resolved site, site-local observing night, a Chilean and an Australian site) at HEAD.
e. CR-05: v2.4 SC 3 was narrowed by design -- a human-confirmed allocation night is not retired when an observation links to it (the "Allocation retire declined ... human-confirmed" branch in `solsys_code/allocation_projector.py`). Name it in the report as the already-acknowledged narrowing of SC 3 / ALLOC-03, not a new gap. D-17 result, read-only snapshot taken by the executor with `snapshot_database()` (the copy was deleted afterwards):
D-17 check (snapshot 2026-12-16T15:27:28-0800): 0 trigger rows; 30 ALLOC events; 0 human-confirmed ALLOC nights; 595 CampaignRunObservation rows.
State this result and its snapshot time in the report. There is no trigger row, so the check adds no gap; a row (a human-confirmed allocation night overlapping the event of an observation linked to the same run) would have been a gap against SC 3 / CR-05 for the developer under D-14.
f. Carry and re-assess from the old report: the `flagged_prohibition_items` entry (35-24 prohibition 2, `counterexample_found`, `verification: backstop`), the `user_deferred` WR-01, WR-02 and WR-03 residue, each `human_verification` item (the cross-plan seam decision and the CR-05 acknowledgement) and each `coincidental_reliance_items` entry.
g. 25 plans and 253 old truths: enumerate per plan group (for example 35-01..35-07 the first scope, the later plans gap closures), keep `$HOME/tmp/phase42/verifier-35/notes.md` current so a second run can resume from it, treat a truth a later 35 gap-closure plan replaced as replaced within v2.4; the denominator is whatever you enumerate.
h. The old report's cutover numbers (241 -> 233 on the real database) are history; SC 5 (one event per night, no duplicate, no orphan) is re-derived from code and tests, with any live count from a snapshot and its time (D-06).
Pre-flight 2026-12-16: verification.status stale; fingerprint over 16 HEAD-existing moved files exits 0 (v3).
