Verify phase 37 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 375):
**Goal**: The layered calendar reads correctly to everyone — one status vocabulary instead of three that agree by convention, an ongoing public tally of what each run and campaign actually got, unused awarded nights that look unused, and coverage gaps that count every observation.
Phase requirement IDs (verbatim, line 377):
**Requirements**: STATUS-01, STATUS-02, TALLY-01, TALLY-02, TALLY-03, UNUSED-01, GAPB-01
Success criteria -- the roadmap contract, verbatim from lines 382-386. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. One status vocabulary drives every calendar title prefix and status ring — the three parallel prefix maps are gone, a placed-but-unobserved night has its own named state, and terminal-state detection goes through one facility-aware classifier instead of a hardcoded `status == 'COMPLETED'` check
  2. Any visitor — not only staff — sees on each run a live tally of linked observation groups and records and of nights observed / scheduled / expired-or-failed / unused so far, updating as the projector narrows, and the campaign page rolls the same tally up across its runs
  3. A run's `run_status` never changes by itself: whatever its linked records did, it stays what a staff member set
  4. An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a night that was actually observed
  5. Coverage-gap analysis counts every observation on the campaign calendar, so classical and queue time is no longer reported as unclaimed
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 5/5 must-haves verified, verified 2026-09-21T18:41:52Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/allocation_projector.py
- solsys_code/calendar_utils.py
- solsys_code/campaign_gap.py
- solsys_code/campaign_reconciler.py
- solsys_code/campaign_tables.py
- solsys_code/campaign_tally.py
- solsys_code/campaign_views.py
- solsys_code/observation_projector.py
- solsys_code/proposal_allocation.py
- solsys_code/status_vocabulary.py
- solsys_code/templatetags/calendar_display_extras.py
- solsys_code/tests/test_campaign_tally.py
- solsys_code/tests/test_campaign_views.py
- solsys_code/unattended.py
- src/templates/campaigns/campaign_list.html
- src/templates/campaigns/campaignrun_table.html
- src/templates/tom_calendar/partials/calendar.html
- src/templates/tom_calendar/partials/event_form.html
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 373-386 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
