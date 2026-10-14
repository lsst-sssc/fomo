---
created: 2026-10-07T02:59:35.000Z
title: "Explain CampaignRun.telescope_class: setting it on a site-resolved run switches it to one container and deletes its nights"
area: campaign-runs
severity: minor
files:
  - solsys_code/models.py:415
  - solsys_code/admin.py
  - docs/runbooks/telescope_runs_calendar.rst
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

Setting *Telescope class allocation* on a site-resolved run (natural reading: "it is a 2m0 proposal") routes it to the whole-window container on the next reconcile and deletes its per-night `ALLOC:` events, with nothing at the edit point saying so. Hit live on run 1, 2026-10-02.

Source: `.planning/v2.4-INTENT-REVIEW.md`, F6 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

`help_text` on the field and admin form: for class-wide, site-less allocations only; on a site-resolved run it replaces the per-night events with one container. A runbook line beside the `run_status` edit notes. Consider a `clean()` warning (not an error — CR-01) when both `site` and `telescope_class` are set.

## Triage (Phase 41)

Disposition: fix now → FIX-03, Phase 41.1
Reason: Misled the operator in live use (run 1, 2026-10-02): setting telescope_class on a site-resolved run moves it to the whole-window container and deletes its per-night events, with nothing at the edit point saying so.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-03)

Closed: fixed in Phase 41.1 (FIX-03). CampaignRun.telescope_class has help text saying that setting it on a site-resolved run makes the run one whole-window container at the next reconcile and removes its per-night events; CampaignRunAdmin.save_model shows a non-blocking warning after a save that changed telescope_class or site and left both set (never a validation error, the class is never cleared, CR-01); migration 0026 and the runbook updated. (8d3aa64, 6cae1b9)
