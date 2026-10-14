---
created: 2026-10-07T02:59:35.000Z
title: "Decide whether CampaignRun.run_status needs an awarded-and-in-progress value"
area: campaign-runs
severity: minor
files:
  - solsys_code/models.py
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

`RunStatus` is the v2.2 one-off lifecycle (requested → planned → observed …). A semester-long queue allocation accruing observations nightly is neither `planned` nor `observed`. Per-target runs mostly avoid it for KEY2026B-004. `run_status` stays a staff decision (TALLY-03).

Source: `.planning/v2.4-INTENT-REVIEW.md`, F3 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

Either add an in-progress value (and say who sets it), or document `planned` as "awarded, ongoing".

## Triage (Phase 41)

Disposition: fix now → FIX-05, Phase 41.1
Reason: No run_status value describes a semester-long queue allocation that is awarded and ongoing; documenting that planned covers it answers the operator's question without a new RunStatus value (TALLY-03 unchanged).
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-05)

Closed: fixed in Phase 41.1 (FIX-05). Documented rather than a new value: CampaignRun.run_status help text says Planned covers an allocation that is awarded and ongoing, RunStatus gains no member (a test pins the eight values), and the runbook's run-status notes say the same; migration 0026 carries the help text. (8d3aa64, 6cae1b9)
