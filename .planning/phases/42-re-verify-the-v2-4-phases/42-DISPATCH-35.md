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
