---
created: 2026-12-18T05:44:35.000Z
title: Bound a whole unattended tick with a wall-clock limit
area: unattended
severity: minor
files:
  - deploy/cron/fomo.crontab.example
  - solsys_code/management/commands/check_unattended.py
  - solsys_code/tests/test_check_unattended.py
---

## Problem

Phase 42.1 (FIX-16) gave every portal request the unattended runner makes a timeout: 10 seconds for a
per-request read, 30 seconds for a page of a request-group listing. A timeout like that bounds each wait on
the network, not the tick. A portal that answers every request slowly, or sends a few bytes just often
enough to keep each read alive, can still hold one tick past its 15-minute slot, and a tick held that long
does not end by itself. The runbook now says how an operator ends such a tick by hand (`pgrep -af
run_unattended`, then `kill <pid>` of the Python process), but nothing ends it automatically.

## Solution

Put a whole-tick wall-clock limit on the cron line, for example `timeout <seconds>` in front of the Python
interpreter inside the `flock` command, with the limit set a little under the 15-minute interval. That
changes the crontab template (`deploy/cron/fomo.crontab.example`), the cron line that `check_unattended`
prints for an operator to paste (`solsys_code/management/commands/check_unattended.py`) and their tests
(`solsys_code/tests/test_check_unattended.py`), and the runbook's "lock held" entry. Decide at the same time
what a tick ended by the limit logs (the runner writes no END banner when it is killed) so the heartbeat and
the log both show it.

Deferred by Phase 42.1 decision D-25 on 2026-12-17: that phase added the per-request timeouts and the
runbook wording only.
