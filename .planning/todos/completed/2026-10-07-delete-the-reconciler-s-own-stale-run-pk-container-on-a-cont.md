---
created: 2026-10-07T02:59:35.000Z
title: "Delete the reconciler's own stale RUN:{pk} container on a container-to-per-night re-classification"
area: campaign-reconciler
severity: major
files:
  - solsys_code/campaign_reconciler.py:543
  - docs/notebooks/pre_executed/reconcile_campaign_runs_demo.ipynb
  - docs/runbooks/telescope_runs_calendar.rst
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

Re-classifying a run from container back to per-night leaves its own reconciler-minted `RUN:{pk}` event on the calendar: `_stale_attributions()` only detaches a stale bare container, so the duplicate span stays and the attribution queue re-offers it to the same run at HIGH band (a confirm would make it permanent). Hit once live (run 1, event 418, deleted by hand 2026-10-02).

Source: `.planning/v2.4-INTENT-REVIEW.md`, F8 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

In the convergence step, a stale bare container whose url is the run's OWN `run_container_url(run)` and whose companion row has no `confirmed_by` is deleted and counted under `legacy_deleted`, like the two per-night families; an adopted/hand-entered container keeps the detach rule. Test a per-night → container → per-night round trip; paired notebook cell; runbook `legacy_deleted` wording.

## Triage (Phase 41)

Disposition: fix now → FIX-02, Phase 41.1
Reason: Correctness bug hit live (D-04: run 1, event 418): re-classifying a run from container to per-night leaves the reconciler's own RUN:{pk} container on the calendar, and the attribution queue re-offers it at HIGH band.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-02)

Closed: fixed in Phase 41.1 (FIX-02). The reconciler now deletes a re-classified run's own unconfirmed RUN:{pk} container (counted in legacy_deleted, detached stays 0, the attribution queue no longer offers it), keeps a staff-confirmed one (detach_declined) and leaves one attributed to another run alone (blocked), in the real and dry-run paths; round-trip test, command wording, notebook and runbook updated. (f5f73a0, 990cd02, 6355d97)
