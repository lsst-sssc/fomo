---
status: investigating
trigger: "cadences cancelled before any observation was taken (possibly never scheduled) appear on the calendar as many events per day"
created: 2026-10-13T04:13:00Z
updated: 2026-10-13T04:13:00Z
---

## Current Focus
<!-- OVERWRITE on each update - always reflects NOW -->

hypothesis: stage_for() classes every failed-state record as terminal-negative without looking at whether a block is stored, and record_time_window() then gives the event the request's original window, so a cancelled cadence of N short-window requests leaves N events.
test: trace one record (104, WINDOW_EXPIRED with stored block times) through the database, the listing and one portal GET, to prove the tooling before the four populations are examined.
expecting: database event span equals the stored block; the listing shows the request state and the original window; the portal shows which block the stored times came from.
next_action: examine the four populations together (cancelled never placed; FAILURE_LIMIT_REACHED; WINDOW_EXPIRED with stored times; WINDOW_EXPIRED never scheduled) with queries Q1-Q6 and the four remaining portal look-ups.
bug_class: bohrbug
reasoning_checkpoint: null
tdd_checkpoint: null

## Symptoms
<!-- Written during gathering, then immutable -->

expected: a cadence cancelled before any observation was taken leaves a small, readable trace on the calendar.
actual: the developer reports many events per day for cancelled cadences (relayed in 41-CONTEXT.md D-07; the three items to decide are in D-08).
errors: none
reproduction: open the calendar around 2026-10-07 to 2026-10-11 and look at the events of proposal KEY2026B-004.
started: noticed 2026-10-12 after the 10P and 11P cadences of 2026-10-07 were cancelled.

## Glossary
<!-- Three different things are called "state" in this note; each entry below says which one it means. -->

- request state: what `ObservationRecord.status` stores: PENDING, COMPLETED, WINDOW_EXPIRED, CANCELED, FAILURE_LIMIT_REACHED, NOT_ATTEMPTED.
- block state: the state of one scheduled block on the portal (`/api/requests/{id}/observations/`): PENDING, IN_PROGRESS, NOT_ATTEMPTED, COMPLETED, ABORTED, FAILED, CANCELED. FOMO does not store it. "FAILED" in 41-CONTEXT D-08 can mean the request states FAILURE_LIMIT_REACHED or NOT_ATTEMPTED (marker `[F]`), or a FAILED block; this note says which each time.
- marker: the prefix of the event title, from `FAILURE_MARKER_BY_STATUS` in `solsys_code/status_vocabulary.py`: CANCELED gives `[C]`, WINDOW_EXPIRED gives `[X]`, FAILURE_LIMIT_REACHED and NOT_ATTEMPTED give `[F]`.
- slip recorded: 41-CONTEXT D-07 says the projector mints an `[X]` event for a cancelled cadence; the marker is `[C]` (database: every CANCELED record's event title starts with `[C]`).

## Eliminated
<!-- APPEND only - prevents re-investigating after /clear -->

## Evidence
<!-- APPEND only - facts discovered during investigation -->

- timestamp: 2026-10-13T04:12:00Z
  checked: database (`src/fomo_db.sqlite3`, file dated 2026-10-10 00:16), record 104 through db_ro.py
  found: status WINDOW_EXPIRED, request 4378041, proposal KEY2026B-004; stored block 2026-09-07 16:31:14 to 16:44:36; original window (parameters) 2026-09-07T00:21Z to 17:21Z; event `[X] 1m0 10P` spans 16:31:14 to 16:44:36.
  implication: the event follows the stored block, not the original window, whenever both stored times exist (record_time_window).

- timestamp: 2026-10-13T04:12:00Z
  checked: listing `proposal_KEY2026B-004.json` (2026-10-12), request 4378041
  found: state WINDOW_EXPIRED, window 2026-09-07T00:21Z to 17:21Z (17 h), location telescope_class 1m0 (no site), in group 2682236 (state COMPLETED).
  implication: the request state agrees with the database; the original window is 17 h and the event is 13 minutes.

- timestamp: 2026-10-13T04:12:00Z
  checked: portal GET `/api/requests/4378041/observations/` (2026-10-12 local), 1 GET
  found: 4 blocks at site coj telescope 1m0a: NOT_ATTEMPTED 15:11, CANCELED 15:40 (took data: yes), FAILED 16:31:14 to 16:44:36 (took data: yes), NOT_ATTEMPTED 16:34. The stored times equal the FAILED block.
  implication: record 104's stored times are a block that took data (FAILED-with-data picked by select_schedule_block's started tier), not a leftover PENDING block.

## Resolution
<!-- OVERWRITE as understanding evolves -->

root_cause: (open)
fix: (not applied -- find_root_cause_only)
verification:
oracle_type:
files_changed: []
db_sha256_before: 69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3
db_sha256_after: 69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3
portal_gets: 1 GET (records 104)
evidence_dates: listing 2026-10-12; database file 2026-10-10 00:16; portal 2026-10-12
