---
created: 2026-12-21T06:05:00.000Z
title: A slow LCO read that recovers on re-check still fails the tick
area: unattended
severity: minor
files:
  - solsys_code/unattended.py
  - solsys_code/tests/test_unattended.py
  - docs/runbooks/telescope_runs_calendar.rst
---

## Problem

Since the evening of 2026-12-18 the unattended runner has been sending healthcheck failure emails for
ticks whose only fault is a status read that failed once and then succeeded.

Evidence, from `/var/log/fomo/unattended.log` and its rotated copies, read on 2026-12-20:

- 18 of 87 ticks on 2026-12-20 (local) ended `exit=1`, spread from 00:03 to 20:32. 4 ticks failed on the
  evening of 2026-12-18, the first at 20:02 local. The six days before that had no failed tick
  (95 or 96 ticks a day, `exit=1` count 0).
- Every failed tick has the same form: `step status_refresh: FAILED | LCO: failed N` with N from 1 to 4,
  every other step `ok`, no gap between ticks and no "lock held" line.
- Almost every failed record is logged `observation_id=<id> no exception on re-check`: the first read
  failed, and the re-read in `_refresh_one_facility()` a few seconds later succeeded. Two records are
  logged `ReadTimeout` (4463692 and 4470776), so for those the re-read timed out as well.
- The failing ids change from tick to tick (4470776, 4470763, 4470764, 4465460, 4463671 and others), so
  it is not one broken record.

Likely cause, not proved: Phase 42.1's FIX-16 gave the per-request portal reads a 10-second timeout
(commits `1d856c76` and `e2de898d` on 2026-12-17, `d9e689de` and `00c20beb` on 2026-12-18). Before that a
slow read waited; now it is a failed record. Phase 42.1 decision D-24 says a timed-out read fails its step
for the status refresh, so the runner is doing what was decided. The first-pass failure class is not known
from the log, because `_refresh_one_facility()` discards the first-pass message (SCHED-10) and names an
exception only from the re-check.

The effect is one alert email for each slow read that recovers by itself, about one tick in five on
2026-12-20. Alerts that fire this often stop being read.

## Solution

Decide what a record that succeeds on re-check should count as. Options to weigh:

1. A record whose re-check succeeds is counted as recovered, reported in the step line (for example
   `LCO: failed 0, recovered 2`), and does not fail the step. A record whose re-check also fails still
   fails the step, as now. Records past `_MAX_STATUS_RECHECKS` (20) are never re-checked, so they must
   still count as failed.
2. Keep the step failed but raise the per-request timeout for the status refresh above 10 seconds.
3. Leave the runner alone and change the alert side: tell the heartbeat about a failed tick only after
   a number of failed ticks in a row.

Whichever is chosen: a regression test in `solsys_code/tests/test_unattended.py` for a first-pass
failure that recovers, and the runbook's "How do I run everything unattended?" section updated to say
what a recovered read looks like in the log (CLAUDE.md paired-docs rule: `solsys_code/unattended.py`
pairs with that runbook section, not a notebook).

Before choosing, confirm the cause: log the first-pass exception class name (name only, never the
message) so the next slow spell shows whether these are timeouts.

Found 2026-12-20 during the Phase 43 discussion, when the developer asked whether the healthcheck emails
came from the Phase 38 re-verification. They did not: the first failure of the day was at 00:03 local,
hours before that verifier ran. Outside Phase 43's scope (the second sync with `main`).
