---
created: 2026-10-07T02:59:35.000Z
title: "Keep a request's site restriction and show it in the event title from the start (LCO- for any site)"
area: observation-projector
severity: minor
files:
  - solsys_code/management/commands/backfill_lco_observations.py:274
  - solsys_code/observation_projector.py:225
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---

## Problem

Discovery's `_build_parameters()` drops `location`, so a site-restricted request (e.g. `site: lsc` or `site: coj`) is titled with the coarse class (`1m0 11P`, `2m0 Didymos …`) until a block is placed; an unrestricted unplaced/expired record reads `[X] 1m0 11P` beside placed `[O] CPT-1m0 11P`.

Source: `.planning/v2.4-INTENT-REVIEW.md`, F10 (v2.4 intent review walkthrough, 2026-10-06).

## Solution

Store `location.site`; the title token is the restricted site when there is one, `LCO-1m0` when there is not, and the observed site once a block is placed. Same width as today's site-prefixed token.

## Triage (Phase 41)

Disposition: fix now → FIX-12, Phase 41.1
Reason: Misleading titles: discovery drops a request's location, so a site-restricted request shows the coarse class (1m0 11P) until a block is placed, beside placed CPT-1m0 events.
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-12)

Closed: fixed in Phase 41.1 (FIX-12). Write side (41.1-09, 3303c01): both discovery commands store a site-restricted request's `location.site` as `parameters['request_site']`, only when it is set. Read side (41.1-11, ad454ef, 20b8607): `calendar_utils.request_telescope_label()` gives the title token and `CalendarEvent.telescope` -- the observed site where it is stored (observed and completed-no-block records, unchanged), else the restricted site (`LSC-1m0`, `FTN`/`FTS` for the 2m0 sites, `<SITE>-<class>` for an unknown site), else `LCO-<class>`; SOAR stays `SOAR`. A placed `[S]` record shows its restricted site or `LCO-<class>` until it is observed, since the observed-site lookup runs only for observed records. The projector notebook and the runbook's telescope-token paragraph show it (956bbd9).
