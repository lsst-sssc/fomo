Verify phase 37.1 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 429):
**Goal**: A newly ingested observation record that matches exactly one approved run — same proposal code, same target (or, when that proposal code belongs to exactly one run in the campaign the target is a member of, campaign membership) and a window inside the run's — is linked to that run automatically as a system link, so its allocation night retires with no staff action. Anything partial or ambiguous stays in the attribution queue for a person, exactly as today.
Phase requirement IDs (verbatim, line 431):
**Requirements**: ALLOC-06
Success criteria -- the roadmap contract, verbatim from lines 437-442. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. Running the discovery backfill over a watched proposal whose new records each match exactly one approved run by proposal code + target + window creates a `CampaignRunObservation` with `confirmed_by=None` for each, the records' allocation nights retire on that same tick, and the attribution queue shows none of them
  2. A new record whose proposal code is shared by several runs in its campaign, or whose target matches no run and whose proposal is not unique within the campaign, or whose window falls outside the only matching run's, is NOT linked and appears in the attribution queue exactly as today
  3. A record previously dismissed against a run is never system-linked to that run
  4. Staff can undo a system link from the attribution page's Confirmed list the same way as a staff-confirmed one, and the allocation night comes back
  5. The campaign-list banner and the attribution page count a record and its own projected calendar event as one orphan, and the count is still produced by the one shared helper
  6. Re-running the backfill over the same records is idempotent: no duplicate links, no churn in `confirmed_at`
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 186/186 must-haves verified, verified 2026-10-06T19:05:00Z, digest v3.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- docs/notebooks/pre_executed/backfill_lco_observations_demo.ipynb
- docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/allocation_projector.py
- solsys_code/calendar_utils.py
- solsys_code/campaign_gap.py
- solsys_code/campaign_system_links.py
- solsys_code/campaign_utils.py
- solsys_code/management/commands/backfill_lco_observation_records.py
- solsys_code/management/commands/backfill_lco_observations.py
- solsys_code/management/commands/project_observation_calendar.py
- solsys_code/observation_blocks.py
- solsys_code/observation_projector.py
- solsys_code/tests/test_calendar_utils.py
- solsys_code/tests/test_observation_blocks.py
- solsys_code/tests/test_project_observation_calendar.py
- solsys_code/unattended.py
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 427-442 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
