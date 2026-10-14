# Phase 41.1 — API Coverage Matrix

The detector fired on the phase scope (the FIX-11 portal filter check and its possible per-proposal block listing).
Phase 41.1 integrates no new external service: it reads the LCO Observation Portal through the integration FOMO already
has (TOM Toolkit's LCO facility, the existing discovery and projector sweeps). The one possible new capability is the
per-proposal block listing (`GET /api/observations/`, FIX-11), built only if 41.1-01's findings note says BUILD. The rows
below are the portal capabilities FOMO's read paths touch, plus the write and reference capabilities this phase
deliberately leaves alone. If 41.1-03 parks FIX-11, it changes the `/api/observations/` row to `OPT-OUT` with the
portal finding as the reason.

| capability | decision | reason |
|---|---|---|
| `GET /api/requestgroups/` (list a proposal's request groups) | INTEGRATE | existing discovery listing, unchanged except that a request's `location.site` is now kept (FIX-12) |
| `GET /api/requests/{id}` (one request's state) | INTEGRATE | existing per-request fallback lookup, unchanged |
| `GET /api/requests/{id}/observations/` (one request's blocks) | INTEGRATE | existing per-request fallback and the projector's one-time lookup (now also the FIX-15 took-data check) |
| `GET /api/observations/` (blocks listed per proposal, with filters) | OPT-OUT | parked in 41.1-03: the listing's items carry no `configuration_statuses` (0 of 100) and give `request` as a nested object, paging was not shown, and KEY2026B-004's 77,307 blocks (about 774 pages) outnumber the roughly 114 per-request calls per tick it would replace (41.1-FIX11-PORTAL-FINDINGS.md) |
| `GET /api/proposals/{id}` (time allocation) | INTEGRATE | existing proposal_allocation step, unchanged by this phase |
| `POST /api/requestgroups/` (submit observations) | OPT-OUT | explicitly out of scope: submission stays with TOM Toolkit's facility form, untouched by this phase |
| `POST /api/requestgroups/{id}/cancel/` (cancel a request group) | OPT-OUT | explicitly out of scope: FOMO never cancels on the portal; FIX-14 only reacts to a CANCELED state |
| `GET /api/instruments/` (instrument catalogue) | OPT-OUT | not needed: instrument types come from each request's configurations |
| `GET /api/semesters/` (semester calendar) | OPT-OUT | not needed: run windows come from the requests and the schedule file |
| `GET /api/profile/` (account profile) | OPT-OUT | not needed: the existing API token is used as configured |
