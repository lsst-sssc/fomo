---
created: 2026-10-07T02:59:35.000Z
title: "Report system-link outcomes in the discovery step's tick summary"
area: unattended-discovery
severity: minor
files:
  - solsys_code/unattended.py:427
  - solsys_code/campaign_system_links.py
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

`step_discovery` builds its `StepResult` from swept/failed counts only; a skipped or failed ALLOC-06 system link shows only as a captured INFO line, not in the summary an operator reads nor in the `failed` flag.

Source: `.planning/v2.4-INTENT-REVIEW.md`, v2.4 milestone audit, finding 1 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

Carry `linked` / `links skipped` / `links failed` counts into the discovery summary; decide whether a link failure marks the step failed.

## Triage (Phase 41)

Disposition: fix now → FIX-08, Phase 41.1
Reason: Failure the operator cannot see: a skipped or failed system link shows only as an INFO log line, not in the discovery step's tick summary or its failed flag.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-08)

Closed: fixed in Phase 41.1 (FIX-08). The discovery tick summary now reads `swept: N, failed: M[ (codes)], linked: N, links skipped: N, links failed: N` (`would link` in a dry run); a raised match check counts as links skipped, a raised link write as links failed, only a failed link write sets the step's failed flag, and both link-failure lines are logged at WARNING with the class name only. (5848752, 3303c01)
