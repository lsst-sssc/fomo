---
created: 2026-10-13T04:15:38.160Z
title: "Cancelled cadences leave one calendar event per request window"
area: observation-projector
severity: minor
files:
  - solsys_code/observation_projector.py
  - solsys_code/calendar_utils.py
  - solsys_code/status_vocabulary.py
---

## Problem

A cadence that is cancelled before any observation is taken leaves one calendar event for every request in it, each over that request's original window. The events are marked `[C]` (CANCELED maps to `[C]` in `FAILURE_MARKER_BY_STATUS` in `solsys_code/status_vocabulary.py`; 41-CONTEXT.md D-07 wrote `[X]`, which was a slip).

The Phase 41 investigation (`.planning/debug/cancelled-cadence-and-expired-record-events.md`) found, in the developer database (file dated 2026-10-10 00:16) and the proposal listing of 2026-10-12:

- 75 CANCELED records, 75 `[C]` events, none of the 75 with a stored block; every event starts at the request's own start.
- Two cadences make up 68 of them: group 2710405 (39 requests of 15 minutes, 6 to 10 a day over 2026-10-07 to 10-11) and group 2710035 (29 requests of 8.5 to 17 h, one a day to 2026-11-06). Together they put 8, 11, 11, 11 and 4 events on 2026-10-07 to 10-11.
- Both were cancelled within 1 and 8 minutes of submission and resubmitted as new groups (2710412 and 2710043) over the same windows, so the superseded set sits beside the live one.

Cause: the projector makes one event per request; `stage_for()` treats every failed-state record as terminal-negative without looking at whether a block is stored, and `record_time_window()` gives a record with no block its original request window.

Source: `.planning/debug/cancelled-cadence-and-expired-record-events.md` and `.planning/phases/41-todo-triage-seed-notes/41-CONTEXT.md` D-07.

## Solution

Proposed (debug note): fix now. In `solsys_code/observation_projector.py`, a CANCELED record with no stored block mints no event and its existing event is deleted, counted in a new sweep counter; a CANCELED record that holds a block keeps its `[C]` over the stored block. This is the one narrow exception to the v2.4 rule that terminal-negative records are marked, never silently dropped, so the developer approves it. Tests: no event minted, an existing event removed, a block-holding cancel unchanged, dry-run and real counts agree. Paired docs: `project_observation_calendar_demo.ipynb` and the `[C]` wording in `docs/runbooks/telescope_runs_calendar.rst`. No migration.

## Triage (Phase 41)

Disposition: fix now → FIX-14, Phase 41.1
Reason: both live cancelled cadences (68 of the 75 `[C]` events) were cancelled minutes after submission and resubmitted over the same windows, none of the 75 ever had a block, so they mark nothing that happened and crowd the live events (11 a day on 2026-10-08 to 10-10).
Decided: 2026-10-12 (Phase 41 triage)

## Closed (2026-10-14, Phase 41.1 FIX-14)

Closed: fixed in Phase 41.1 (FIX-14). stage_for() returns 'cancelled-unplaced' for a CANCELED record with neither stored time; project_record() (post_save) and project_queryset() (sweep) mint no event for it and delete the event at the record's own url with its CalendarEventMeta row, keeping a staff-confirmed one; the sweep counts removals in cancelled_unplaced and kept confirmations in cancelled_unplaced_kept, the same in a dry run, through the shared format_sweep_counters(); a block-holding CANCELED record keeps its [C] over the block; the runbook and the spike manifest state the exception. The live removal waits for 41.1-14. (772b804, 4d73c8d)
