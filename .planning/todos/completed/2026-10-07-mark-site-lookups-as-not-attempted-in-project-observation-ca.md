---
created: 2026-10-07T02:59:35.000Z
title: "Mark site lookups as 'not attempted' in project_observation_calendar --dry-run output"
area: observation-projector
severity: cosmetic
files:
  - solsys_code/management/commands/project_observation_calendar.py
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

A dry-run sweep reports `site_lookups: 0`, which reads as "none needed" rather than "not attempted in a dry run".

Source: `.planning/v2.4-INTENT-REVIEW.md`, Q6 (34-UAT test 2 note) (v2.4 intent review walkthrough, 2026-10-06).

## Solution

Print a clear "not attempted (dry run)" marker for the site-lookup counts in `--dry-run` mode.

## Triage (Phase 41)

Disposition: fix now → FIX-06, Phase 41.1
Reason: Misleading output: a dry run prints site_lookups: 0, which reads as none needed rather than not attempted.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-06)

Closed: fixed in Phase 41.1 (FIX-06). observation_projector.format_sweep_counters(counters, dry_run=True) prints site_lookups and site_lookup_failed as 'not attempted (dry run)' for every facility, and both project_observation_calendar --dry-run and run_unattended --dry-run's project_sweep step use it; a real run still prints the numbers, and the runbook says so. (772b804, 4d73c8d)
