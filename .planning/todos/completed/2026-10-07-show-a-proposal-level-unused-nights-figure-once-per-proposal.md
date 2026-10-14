---
created: 2026-10-07T02:59:35.000Z
title: "Show a proposal-level unused-nights figure once per proposal, not on every run row"
area: campaign-tally
severity: minor
files:
  - solsys_code/campaign_tally.py:406
  - solsys_code/campaign_tables.py
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

`_apply_unused_fields()` gives every run the whole proposal's unused-nights estimate, so all seven KEY2026B-004 rows read `[U] 14` (confirmed live 2026-10-06); the roll-up correctly counts it once.

Source: `.planning/v2.4-INTENT-REVIEW.md`, F4 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

Render the estimate once per proposal code, or label the per-row figure as the proposal's ("proposal: 14").

## Triage (Phase 41)

Disposition: fix now → FIX-10, Phase 41.1
Reason: Misleading figure seen live (2026-10-06): every KEY2026B-004 run row shows the whole proposal's unused-nights estimate ([U] 14), so it reads as a per-run figure.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-10)

Closed: fixed in Phase 41.1 (FIX-10). The campaign roll-up card shows one line per proposal code whose runs have no allocation events of their own ("KEY2026B-004: [U] ≈14 unused nights", or "[U] unused nights not yet known"), from the new rollup unused_by_proposal list; those runs' Progress cells drop their [U] segment (three segments), a run with its own allocation events keeps [U] n and a blank-code run keeps [U] not yet known; runbook updated. (64164a7, 913efee)
