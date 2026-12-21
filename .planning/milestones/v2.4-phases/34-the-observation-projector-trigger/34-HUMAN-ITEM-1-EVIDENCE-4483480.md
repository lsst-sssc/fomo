# Phase 34 human item 1: evidence from request 4483480

**Written:** 2026-12-21 (during the Phase 43 discussion), from a read-only look at the developer database
(`src/fomo_db.sqlite3`, opened `mode=ro`) and `/var/log/fomo/unattended.log`.
**Status of the item:** not yet updated in `34-VERIFICATION.md`, `34-UAT.md` or `.planning/MILESTONES.md`.
This file saves the evidence before the tick log is rotated away (the oldest rotated copy on disk on
2026-12-20 was 13 days old). The re-verification phase that follows Phase 43 re-runs the Phase 34 report
and records the result there.

## The item

SC 4a / SCHED-06: over real nights a user watches a `KEY2026B-004` record's event narrow
queued -> scheduled -> observed with nobody running anything. The Phase 42.1 re-run left it open for a
forward watch and named record 4463881 (with 4472599 as the other candidate).

## Developer decision (2026-12-21)

The developer watched https://observe.lco.global/requests/4483480 go `[Q]` -> `[S]` -> `[O]` on the
calendar and said: 4463881 was only a handy example at the time of a real observing request that might
get observed; nothing was specific to it, and the watched transition on 4483480 can be treated as
equivalent.

## What the stored data shows for 4483480

| Fact | Value |
|---|---|
| ObservationRecord | pk 897, facility LCO, target 151 (112P), proposal `KEY2026B-004` |
| Record created | 2026-12-20T14:31:13.94Z |
| Record status now | `COMPLETED`, modified 2026-12-21T05:30:04.91Z |
| Stored block | 2026-12-21T04:31:01Z to 05:21:59Z |
| Request window | 2026-12-21T01:22:00Z to 06:38:00Z |
| Site fields | `request_site: tfn`, `observed_site: tfn`, `observed_telescope: 1m0a` |
| CalendarEvent | id 1052, url `https://observe.lco.global/requests/4483480`, created 2026-12-20T14:31:13.94Z |
| Event now | title `[O] TFN-1m0 112P`, 04:31:01Z to 05:21:59Z, `Status: COMPLETED`, `Stage: observed`, modified 2026-12-21T05:30:04.92Z |
| Admin log | no `django_admin_log` entry with `action_time` on or after 2026-12-20 14:00Z |

## The two ticks, copied from the log

Creation, inside the 14:30Z tick of 2026-12-20 (the discovery step made the record):

```
=== FOMO unattended run START 2026-12-20T14:30:03+00:00 (local 2026-12-20T06:30:03-08:00) ===
step status_refresh: ok | LCO: failed 0 | SOAR: failed 0
observation_id='4408528': observed-site lookup unavailable -- using fallback label.
step project_sweep: ok | failed: 0 | LCO: created: 0, updated: 0, unchanged: 833, unprojectable: 0, cancelled_unplaced: 0, cancelled_unplaced_kept: 0, site_lookups: 0, site_lookup_failed: 1
Observation change state hook: 112P @ LCO from None to PENDING
step discovery: ok | swept: 1, failed: 0, linked: 0, links skipped: 0, links failed: 0
step reconcile: ok | runs: 41, failed: 0
step proposal_allocation: ok | proposals: 2, rows written: 16, failed: 0, not fetchable: 1
=== FOMO unattended run END 2026-12-20T14:32:26+00:00 (local 2026-12-20T06:32:26-08:00) exit=0 duration=143s ===
```

Observed, inside the 05:30Z tick of 2026-12-21 (the status refresh's save narrowed the event):

```
=== FOMO unattended run START 2026-12-21T05:30:03+00:00 (local 2026-12-20T21:30:03-08:00) ===
Observation change state hook: 112P @ LCO from PENDING to COMPLETED
step status_refresh: ok | LCO: failed 0 | SOAR: failed 0
observation_id='4408528': observed-site lookup unavailable -- using fallback label.
step project_sweep: ok | failed: 0 | LCO: created: 0, updated: 0, unchanged: 834, unprojectable: 0, cancelled_unplaced: 0, cancelled_unplaced_kept: 0, site_lookups: 1, site_lookup_failed: 1
step discovery: ok | swept: 1, failed: 0, linked: 0, links skipped: 0, links failed: 0
step reconcile: ok | runs: 41, failed: 0
step proposal_allocation: ok | proposals: 2, rows written: 16, failed: 0, not fetchable: 1
=== FOMO unattended run END 2026-12-21T05:32:25+00:00 (local 2026-12-20T21:32:25-08:00) exit=0 duration=143s ===
```

## What this does and does not show

Shown by stored data and the log:

- The record and its event were created by the runner (creation time inside a logged tick, exit 0).
- The `[O]` state was written by the runner (event `modified` inside a logged tick, exit 0, with the
  `PENDING to COMPLETED` hook line), over the stored block and with the observing site in the title.
- No admin action in the period.

Not shown by stored data:

- The `[Q]` and `[S]` stages. An event row keeps only its latest state, so those two stages rest on what
  the developer saw on the calendar. The tick in which the block was first stored was not identified.
- Condition 3 of the report's forward check (every write between the stages inside a tick) was not checked
  write by write. Only the creation and the final write were matched to ticks.

One point for the verifier to judge: the report's pass condition 2 asks for a `project_sweep` line with
`updated` equal to `site_lookups`. The 05:30Z tick reads `updated: 0, site_lookups: 1`. The two other
completions in the same log (P/2026 T1 and 2P) read `updated: 1, site_lookups: 1`. A likely reason, not
confirmed: 4483480 already carried `request_site: tfn` (FIX-12), so its title already named the site and
the sweep's site lookup changed nothing.

One more fact about this record: in one tick on 2026-12-20 its status read failed once and succeeded on
the re-check (`observation_id=4483480 no exception on re-check`), which failed that tick's
`status_refresh` step. See the todo
`.planning/todos/pending/2026-12-21-a-slow-lco-read-that-recovers-on-re-check-still-fails-the-tick.md`.

## Record 4463881

Still `PENDING` on 2026-12-21 with its block at 2026-12-24T06:00:00Z to 06:15:50Z. Its `[O]` step can
still be read after that date as a second instance, but by the decision above the item no longer waits
for it.
