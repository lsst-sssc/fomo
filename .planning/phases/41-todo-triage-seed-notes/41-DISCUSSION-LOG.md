# Phase 41: Todo Triage & Seed Notes - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-10-12
**Phase:** 41-todo-triage-seed-notes
**Areas discussed:** Fix-now bar & 41.1 size, Per-todo dispositions, Closing mechanics & note, Backlog 999.1 & seed (plus a new item the developer raised: cancelled cadences on the calendar)

---

## Fix-now bar & 41.1 size

| Option | Description | Selected |
|--------|-------------|----------|
| Bugs + misleading wording | Correctness bugs plus help text and runbook wording that misled the operator live | ✓ |
| Correctness bugs only | Wording, UI and performance items parked | |
| Anything small | Also small UI and reporting items | |

| Option | Description | Selected |
|--------|-------------|----------|
| Park medium items by default | Unless marked fix-now in the per-todo pass | |
| Judge each on merit | No default | ✓ |

| Option | Description | Selected |
|--------|-------------|----------|
| One 41.1, several plans | Plans grouped by module | ✓ |
| 41.1 bugs, 41.2 wording/UI | Two inserted phases | |

| Option | Description | Selected |
|--------|-------------|----------|
| Cancelled cadence: fix now | Into 41.1 directly | |
| Debug session first | Investigate before deciding | ✓ |
| Park | | |

| Option | Description | Selected |
|--------|-------------|----------|
| Debug inside Phase 41 | Its result decides whether the item goes into 41.1 | ✓ |
| Now, before planning | | |
| Provisional fix-now | Debug as 41.1's first plan | |

**Notes:** In the gray-area selection the developer added a new problem: cadences cancelled before any observation was taken (possibly never scheduled) appear on the calendar with many events per day.

---

## Per-todo dispositions

Four todos were presented as already closed and not re-asked: scratch-DB notebooks (WARN-05), the query-count cache (SPEED-03), the sun-event cache (39.1), and the reconciler sun-event todo (obsolete since Phase 35).

| Item | Options presented | Selected |
|------|-------------------|----------|
| Dismiss guard | Fix now / Park | Fix now |
| Stale RUN:{pk} container | Fix now / Park | Fix now |
| Banner TTL cache | Park / Fix now / Drop | Park |
| Failed/aborted window | Fold into cancelled debug / Park / Drop | Fold into cancelled debug |
| telescope_class | Help text + runbook / also clean() warning / Park | Also clean() warning |
| attributed_to | Fix now / Park | Fix now |
| RunStatus in-progress | Document 'planned' / Park new value / Drop | Document 'planned' |
| Dry-run site lookups | Fix now / Park / Drop | Fix now |
| load_telescope_runs | Fix now / Comments only / Park | Fix now (both) |
| Discovery link counts | Fix now / Park | Fix now |
| Gap start date | Fix now / Park | Fix now |
| Unused [U] figure | Label it / Once per proposal / Park | Once per proposal |
| Site restriction in title | Park (rec) / Fix now / Drop | Fix now |
| Row links | Park (rec) / Link only / Drop | Link only |
| Doubled night | Park / Drop | Park |
| Bulk LCO block fetch | Park / Fix now / Drop → (after follow-up) Fix now with portal check first / Park / Check portal now | Fix now, portal check first |

**Notes:** On the bulk-fetch question the developer asked whether TOM Toolkit supports `GET /api/requestgroups/` (https://developers.lco.global/#get-all-requestgroups). Findings:
- TOM Toolkit 3.1.0's `OCSFacility` has no public method to list request groups.
- FOMO already pages that listing itself (`_iter_request_groups`).
- The developer's `proposal_KEY2026B-004.json` (446 requests) has no `observations` blocks, so placement still needs a per-request lookup. That is about 114 PENDING lookups per tick for this proposal.

The question was re-asked with those findings and the developer chose fix-now with a portal check first.

---

## Closing mechanics & note

| Question | Options | Selected |
|----------|---------|----------|
| Note location | Phase dir 41-TRIAGE.md / .planning/TRIAGE-v2.5.md | .planning/TRIAGE-v2.5.md |
| Fix-now todo files | Stay pending until 41.1 / Move to completed now | Stay pending until 41.1 |
| REQ-ID prefix | FIX-01.. / Topic prefixes | FIX-01.. |
| Already-done label | 'Closed: already fixed' / Count as drop | 'Closed: already fixed' |

---

## Backlog 999.1 & seed

| Question | Options | Selected |
|----------|---------|----------|
| 999.1 disposition | Fold into debug cluster / Fix now / Park | Fold into debug cluster |
| Marker | [P] / [o] / Decide in 41.1 | [o] |
| Seed | Nothing new, add release line / Newer info | Nothing new, add release line |

---

## Claude's Discretion

- Wording of the reasons and the triage note's layout
- The new cancelled-cadence todo's filename and title
- How Phase 41's plans are split, provided the debug investigation comes first

## Deferred Ideas

- A tom_base issue for a public request-group / observation-block listing method on `OCSFacility`
- A new RunStatus value (revisit with SEED-261007-5pe)
- A target column and removing the target from `telescope_instrument` (revisit with SEED-261007-5pe)
