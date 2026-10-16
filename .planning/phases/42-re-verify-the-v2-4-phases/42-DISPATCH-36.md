Verify phase 36 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 327):
**Goal**: The projector sweep, the LCO/SOAR discovery backfill and the reconciler run on the real host on a documented schedule with nobody typing anything, against a watched-proposal list an operator edits in the admin — and when it breaks, an operator finds out.
Phase requirement IDs (verbatim, line 329):
**Requirements**: SCHED-08, SCHED-09, SCHED-10, DISCOVER-01
Success criteria -- the roadmap contract, verbatim from lines 334-338. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. With no operator action, the projector sweep, the LCO/SOAR discovery backfill and the reconciler all run on their documented recurring schedule, and two invocations of the same job never overlap
  2. Adding a proposal in the admin is enough for its robotically scheduled observations to start appearing — discovery takes no per-invocation arguments and needs no redeploy
  3. A failed unattended run reaches an operator two independent ways: a notification from the command itself, and a heartbeat that also fires when the scheduler never invoked the job at all
  4. No API key or password appears in any log line, notification or error message the unattended path produces
  5. An operator can set up, or verify, the whole schedule on a fresh host from one runbook section without reading source
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 88/88 must-haves verified, verified 2026-09-18T21:05:00Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- CLAUDE.md
- docs/conf.py
- docs/installation.rst
- docs/notebooks.rst
- docs/notebooks/pre_executed/backfill_lco_observations_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/admin.py
- solsys_code/campaign_views.py
- solsys_code/management/commands/backfill_lco_observations.py
- solsys_code/management/commands/check_unattended.py
- solsys_code/models.py
- solsys_code/notifications.py
- solsys_code/tests/test_admin.py
- solsys_code/tests/test_backfill_lco_observations.py
- solsys_code/tests/test_unattended.py
- solsys_code/tests/test_watched_proposal.py
- solsys_code/unattended.py
- src/fomo/settings.py
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 325-338 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
