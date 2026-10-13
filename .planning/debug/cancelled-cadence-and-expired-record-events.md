---
status: diagnosed
trigger: "cadences cancelled before any observation was taken (possibly never scheduled) appear on the calendar as many events per day"
created: 2026-10-13T04:13:00Z
updated: 2026-10-13T04:24:24Z
---

## Current Focus
<!-- OVERWRITE on each update - always reflects NOW -->

hypothesis: CONFIRMED -- the projector makes one event per request. stage_for() sends every failed-state record to 'terminal-negative' without looking at whether a block is stored, and record_time_window() gives a record with no stored block the request's original window whatever its status. A cancelled cadence of N requests therefore leaves N `[C]` events. The same status-only marker rule makes a part-observed expired record look like a never-scheduled one (both `[X]`).
test: done -- read-only database queries Q1-Q6, listing statistics, the submission-time snapshot and 8 bounded portal GETs for records 104, 48, 51, 54 and 189.
expecting: n/a
next_action: await the developer's approval or amendment of the three proposed dispositions (blocking-human checkpoint, 41-02 Task 3); nothing is recorded in the triage note, the FIX requirements or the roadmap until then.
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
- block state: the state of one scheduled block on the portal (`/api/requests/{id}/observations/`): PENDING, IN_PROGRESS, NOT_ATTEMPTED, COMPLETED, ABORTED, FAILED, CANCELED. FOMO does not store it. "FAILED" in 41-CONTEXT D-08 can mean the request states FAILURE_LIMIT_REACHED or NOT_ATTEMPTED (marker `[F]`) or a FAILED block; this note says which each time.
- marker: the prefix of the event title, from `FAILURE_MARKER_BY_STATUS` in `solsys_code/status_vocabulary.py`: CANCELED gives `[C]`, WINDOW_EXPIRED gives `[X]`, FAILURE_LIMIT_REACHED and NOT_ATTEMPTED give `[F]`.
- slip recorded: 41-CONTEXT D-07 says the projector mints an `[X]` event for a cancelled cadence; the marker is `[C]` (database: all 75 CANCELED records have an event and its title starts with `[C]`; the todo and this note use `[C]`).
- took data: the chosen block reports some configuration with `time_completed` above 0 (the test in `solsys_code/observation_blocks.py`). Only the portal can show it; the database stores no block state.

## Eliminated
<!-- APPEND only - prevents re-investigating after /clear -->

- hypothesis: cancelled requests were scheduled and their stored block times are shown as many short events
  evidence: all 75 CANCELED records have no stored block (database Q1, file dated 2026-10-10 00:16); all 75 events start at the request's own start (Q3)
  timestamp: 2026-10-13T04:15:00Z

- hypothesis: a WINDOW_EXPIRED record's stored times are a leftover PENDING block (the A-33 rule), so the todo's "keep the request window" wish conflicts with live data
  evidence: portal GETs (2026-10-12) for the four records with stored times (48, 51, 54, 104): each stored block is a FAILED block that took data; none is PENDING
  timestamp: 2026-10-13T04:15:00Z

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
  checked: portal GET `/api/requests/4378041/observations/` (2026-10-12 local, 1 GET), record 104
  found: 4 blocks at coj 1m0a: NOT_ATTEMPTED 15:11, CANCELED 15:40 (took data: yes), FAILED 16:31:14 to 16:44:36 (took data: yes), NOT_ATTEMPTED 16:34. The stored times equal the FAILED block.
  implication: record 104's stored times are a block that took data (the started tier of select_schedule_block), not a leftover PENDING block; and a CANCELED block can also report data, so a took-data flag must read the chosen block only.

- timestamp: 2026-10-13T04:15:00Z
  checked: database Q1 (events per request state and stored-block presence), file dated 2026-10-10 00:16
  found: CANCELED, no block: 75 records, 75 events. FAILURE_LIMIT_REACHED, no block: 1, 1. WINDOW_EXPIRED, no block: 56, 56. WINDOW_EXPIRED, with block: 4, 4. Every failure-state record has an event; none of the 75 CANCELED has a block.
  implication: the parenthetical "possibly never scheduled" holds for every cancelled record in the database.

- timestamp: 2026-10-13T04:15:00Z
  checked: database Q3 (does the event start at the request's own start?), file dated 2026-10-10 00:16
  found: CANCELED 75 of 75, FAILURE_LIMIT_REACHED 1 of 1, WINDOW_EXPIRED without block 56 of 56 start at the request start; WINDOW_EXPIRED with block 0 of 4.
  implication: events without a stored block span the original request window; events with one span the stored block.

- timestamp: 2026-10-13T04:16:00Z
  checked: listing (2026-10-12) statistics: 38 groups, 446 requests; 74 CANCELED requests, window length min/median/max 0.25/0.25/48 h; CANCELED requests start on 34 distinct UTC days
  found: group 2710405 (10P_1M0-cad-20261007-1011): 39 CANCELED, all 15 minutes, per UTC day 6, 10, 10, 10, 3 over 2026-10-07 to 10-11. Group 2710035 (11P_1M0-cad-20261007-1108): 29 CANCELED, 8.5 to 17 h, 1 or 2 per day over 28 days to 2026-11-07. The other 6 are in groups 2645240 (4), 2698666 (1), 2628450 (1).
  implication: 68 of the 75 `[C]` events come from two cadences; the database (Q2) shows 8 events on 2026-10-07, 11 on each of 10-08, 10-09 and 10-10, 4 on 10-11, then 1 a day to 2026-11-06. 22 of the 74 cancelled requests have a window that starts on or after 2026-10-13.

- timestamp: 2026-10-13T04:17:00Z
  checked: listing (2026-10-12), groups created and modified times
  found: group 2710405 was created 2026-10-07T09:14Z and last modified 09:23Z; group 2710412 (10P_1M0-cad-20261007-1009, 13 COMPLETED and 6 WINDOW_EXPIRED) was created 09:30Z. Group 2710035 was created 2026-10-06T19:21Z and last modified 19:22Z; group 2710043 (11P_1M0-cad-20261007-1108_dither, 5 COMPLETED, 2 WINDOW_EXPIRED, 22 PENDING) was created 20:02Z with the same first start (2026-10-07T00:00Z) and last end (2026-11-07T08:30Z).
  implication: both cancelled cadences were cancelled within 1 and 8 minutes of submission and resubmitted as new groups over the same windows. On 2026-10-08 to 10-10 the listing has 11 CANCELED requests starting each day beside 14, 11 and 10 non-cancelled ones, so the calendar shows the superseded set next to the live one.

- timestamp: 2026-10-13T04:18:00Z
  checked: snapshot `reqgroup_2682493.json` (submission time of group 2682493, created 2026-09-03T18:11Z) against the listing (2026-10-12)
  found: 28 requests, all PENDING then, windows 8.5 to 17 h; now 14 COMPLETED and 14 WINDOW_EXPIRED; all 28 windows identical to the listing's.
  implication: windows never change after submission, so a window-sized event for a request is stable; the snapshot carries no block data and shows nothing about outcomes.

- timestamp: 2026-10-13T04:14:00Z
  checked: portal GETs (2026-10-12) `/api/requests/{id}` and `/observations/` for records 48, 51, 54 (WINDOW_EXPIRED, Didymos, coj 2m0a; request ids 4282342, 4272067, 4253588; not in the KEY2026B-004 listing, so the request state came from the portal)
  found: each has 1 block, FAILED, took data: yes, start and end equal the stored times (about 5 to 6 h inside a 24 h window); request state WINDOW_EXPIRED.
  implication: three more records whose `[X]` event is a part-observed night: the todo's premise (a placed block should set the span) already holds for them.

- timestamp: 2026-10-13T04:14:00Z
  checked: portal GET `/observations/` (2026-10-12) for record 189 (FAILURE_LIMIT_REACHED, request 4318989; state from the listing) and database Q6
  found: 3 blocks at cpt 1m0a on 2026-08-03 00:49, 01:06 and 01:14 (7.5 minutes each), all FAILED, took data: no for all three. No stored times; event `[F] 1m0 10P` spans the request window 2026-08-02 14:55 to 08-03 07:55 (17 h).
  implication: a request that failed three times with no data keeps its request window, as the 2026-10-05 decision says (a FAILED block with no time completed gives no times). The todo's remaining case contradicts that decision.

- timestamp: 2026-10-13T04:21:00Z
  checked: database Q4 and Q5 (file dated 2026-10-10 00:16) and listing state counts (2026-10-12)
  found: WINDOW_EXPIRED records with stored times: 4 (records 48, 51, 54, 104), 4 of 60 expired records. WINDOW_EXPIRED never scheduled: 56 events, at most 7 on one day (2026-10-02), 5 on 2026-10-09; group 2706487 holds 9 expired 15-minute requests. The listing (newer) has 63 WINDOW_EXPIRED requests.
  implication: today the 4 part-observed records and the 56 misses all carry `[X]`; the 56 misses are real outcomes the operator needs to see, unlike a cancel.

- timestamp: 2026-10-13T04:22:00Z
  checked: code, `solsys_code/observation_projector.py:stage_for` (line 136), `event_fields_for` (275), `title_for` (226), `telescope_token` (199), `_failure_marker` (120); `solsys_code/calendar_utils.py:record_time_window` (564)
  found: stage_for returns 'terminal-negative' for any failed-state status before looking at has_block; event_fields_for calls record_time_window for every stage except 'inconsistent'; record_time_window uses the stored block if both times are set, else parameters start/end, and never reads status; title_for lets the status marker win; telescope_token uses the observed site only for 'observed' and 'completed-no-block'.
  implication: root cause of the many cancelled events (one event per request, original window) and of `[X]` for a part-observed record (the marker reads the status only, and no block state is stored).

- timestamp: 2026-10-13T04:23:00Z
  checked: code, `solsys_code/observation_blocks.py:select_schedule_block`, `is_request_finished`, `_block_took_data` and the module docstring; TOM's own cancel and update routes
  found: for a finished request the order is first COMPLETED, then the last ABORTED, IN_PROGRESS or FAILED-with-data block, then a leftover PENDING block (A-33, 37.1-15); CANCELED and NOT_ATTEMPTED blocks never give times; TOM's own routes keep the first COMPLETED or the last PENDING block and nothing else.
  implication: since 37.1 a FAILED block that took data already feeds scheduled_start and scheduled_end, which is why the four expired records show their block times; a record cancelled through TOM could keep a PENDING block's times, but none of the 75 does.

- timestamp: 2026-10-13T04:24:00Z
  checked: code, `solsys_code/status_vocabulary.py` (MARKER, LEGEND, RING_TERMINAL_STATES, `_MARKER_STATE`, `state_for_title`) and `solsys_code/campaign_tally.py:_NIGHT_CLAIMING_STATES` (line 67, with `TALLY_CACHE_KEY_VERSION`)
  found: one display state per marker, the legend and the ring buckets are built from the same enum, a title's marker is resolved case-sensitively with a trailing space (so `[o]` and `[O]` are distinct); the campaign tally counts a linked record's night by display state.
  implication: `[o]` is a new display state; it must join the ring and tally sets and the tally cache version must change, but it needs no new column.

- timestamp: 2026-10-13T04:25:00Z
  checked: the design rule in the spike findings (`.claude/skills/spike-findings-fomo_devel/references/observation-projector.md`: "Terminal-negative records are marked on the calendar, never silently dropped"), and 37.1-UAT.md test 1 (2026-10-04) and its deferred follow-up
  found: the developer asked on 2026-10-04 for a way to separate expired-but-part-observed from expired-and-never-scheduled ("maybe '[P]' ... or a lower case '[o]'"); 41-CONTEXT D-09 prefers `[o]`.
  implication: the part-observed marker is the developer's own standing request; skipping events for never-placed cancels would be the one narrow exception to the marked-never-dropped rule, and is a design call.

## Resolution
<!-- OVERWRITE as understanding evolves -->

root_cause: The projector makes one event per request, keyed on the request's URL. stage_for() sends every failed-state record to 'terminal-negative' without looking at whether a block is stored, and record_time_window() gives a record without a stored block the request's original window whatever its status, so a cancelled cadence of N requests leaves N `[C]` events over their N windows; both live cancelled cadences (39 and 29 requests, 68 of the 75 events) were cancelled within minutes of submission and resubmitted over the same windows, so the superseded set sits beside the live one. The marker rule reads only the request state and FOMO stores no block state, so an expired request that took data (4 of 60 in the database, all FAILED blocks per the portal) shows the same `[X]` as one that was never scheduled (56). Stored block times already reach the event for the part-observed records, so the "keeps its last scheduled window" todo is already delivered by 37.1; the one record it could still change (189, three FAILED blocks with no data) is kept on the request window by the developer's 2026-10-05 decision.
fix: (not applied -- find_root_cause_only)
verification: read-only queries and 8 portal GETs reproduce every count above; no code was run against the developer database through Django.
oracle_type: derived
files_changed: []
disposition_cancelled_cadence: fix now — both live cancelled cadences (68 of the 75 `[C]` events) were cancelled minutes after submission and resubmitted over the same windows, none of the 75 ever had a block, so they mark nothing that happened and crowd the live events (11 a day on 2026-10-08 to 10-10).
disposition_failed_aborted_window: drop — 37.1's select_schedule_block already stores the block that took data and the event follows it (4 of 4 failure-state records with stored times; portal 2026-10-12: all four are FAILED blocks with data), and the one other case (record 189, three FAILED blocks with no data) keeps the request window by the developer's 2026-10-05 decision.
disposition_backlog_999_1: fix now — 4 of the 60 expired records in the database took data (portal 2026-10-12: records 48, 51, 54 and 104) yet show the same `[X]` as the 56 never scheduled; the developer asked for the marker at the 37.1 UAT (2026-10-04) and chose `[o]` in D-09.
notes_cancelled_cadence: this is the one narrow exception to the v2.4 rule that terminal-negative records are marked, never silently dropped: a CANCELED request with no stored block would leave no event (the cancel is the operator's own act, the record stays in TOM's observation list as CANCELED, and the sweep counts the skip). A cancelled request that did hold a block keeps its `[C]`. The WINDOW_EXPIRED never-scheduled records (56) keep `[X]`: a miss is an outcome the operator must see. The alternative, park with revisit "when a request group becomes an object one event can stand for (SEED-261007-5pe)", leaves the clutter in place until then; the developer chooses.
fix_sketch_cancelled_cadence: in `solsys_code/observation_projector.py`, `stage_for()` gains a stage for a CANCELED record with no stored block (for example 'cancelled-unplaced'), and `project_record()` / `project_queryset()` mint no event for it and delete the record's existing event and CalendarEventMeta row, counted in a new sweep counter beside `SWEEP_COUNTER_KEYS` (the dry run reports the same count); a CANCELED record that holds a block keeps its `[C]` over the stored block. Regression tests (projector tests under `solsys_code/tests/`): no event minted; an existing `[C]` event removed on the next sweep; a block-holding CANCELED record unchanged; dry-run and real counts agree. Paired docs: `project_observation_calendar_demo.ipynb` re-executed, and the runbook's `[C]` marker wording and sweep-counter list in `docs/runbooks/telescope_runs_calendar.rst`. Migration: no.
fix_sketch_backlog_999_1: add `DisplayState.PART_OBSERVED` with marker `[o]` and label "Part observed" in `solsys_code/status_vocabulary.py` (MARKER, LABEL, LEGEND after "Window expired", `RING_TERMINAL_STATES`); add it to `_NIGHT_CLAIMING_STATES` in `solsys_code/campaign_tally.py` and bump `TALLY_CACHE_KEY_VERSION`. `_failure_marker()` / `title_for()` in `solsys_code/observation_projector.py` give `[o]` instead of `[X]` for a WINDOW_EXPIRED record whose `parameters['took_data']` is true. That key is written once by extending `resolve_observed_site()` in `solsys_code/management/commands/project_observation_calendar.py` (one portal GET through `calendar_utils.resolve_placement_block`, reading the chosen block only, using the took-data test in `observation_blocks.py`) to WINDOW_EXPIRED records that hold stored times; a missing or false key, or a failed lookup, stays `[X]`, so an A-33 leftover PENDING block stays `[X]` over its times. Regression tests: a took-data expired record gets `[o]`, a leftover-PENDING one `[X]`, a never-scheduled one `[X]`, the legend and ring include `[o]`, `state_for_title('[o] ...')` resolves it and `[O]` still means Observed. Paired docs: `project_observation_calendar_demo.ipynb` re-executed, and the runbook's marker table and legend in `docs/runbooks/telescope_runs_calendar.rst`. Migration: no (`took_data` is a key in the `parameters` JSON, as `observed_site` is).
notes_failed_aborted_window: A-33 conflict. The todo's "keep the request window for window-expired ones" would reverse A-33 (37.1-15), but no live record is an A-33 case: the four expired records with stored times are all FAILED blocks that took data (portal 2026-10-12), and moving them to the request window would pull their events off the real block, the opposite of what the developer asked for in 999.1. So A-33 stays as built and the todo's two halves are not adopted; the 999.1 `took_data` key is what would tell a leftover-PENDING record (`[X]`) from a block that ran (`[o]`) if one appears. This item rests on the same v2.4 rule: no event is removed or moved.
db_sha256_before: 69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3
db_sha256_after: 69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3
portal_gets: 8 GET (records 104, 48, 51, 54, 189)
evidence_dates: listing 2026-10-12; snapshot reqgroup_2682493.json (group created 2026-09-03); database file 2026-10-10 00:16; portal 2026-10-12 (GETs at 2026-10-13T04:12Z to 04:15Z)
approval: approve
approved_at: 2026-10-13T04:21:50Z
approved_by: Tim Lister
