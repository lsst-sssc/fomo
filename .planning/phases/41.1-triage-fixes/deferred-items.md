# Phase 41.1 deferred items

Out-of-scope findings logged by executors (not fixed in the plan that found them).

## From 41.1-04 (FIX-02)

- **Staff-action warning wording (`solsys_code/campaign_views.py` `_message_reconcile_side_effects`, about line 621).**
  The `legacy_deleted` warning reads "N leftover per-night calendar entr(y/ies) deleted -- this run now keeps a single
  whole-window entry." Since FIX-02 the same counter also covers a run's own whole-window `RUN:{pk}` container deleted
  after the run went back to per-night entries, so for that case both halves of the sentence are false. It only shows
  when a staff action (approve, resolve site, mark cancelled, mark weather failure) is the first reconcile after an admin
  re-classification, which is rare because the unattended tick reconciles every 15 minutes. Not changed in 41.1-04:
  `campaign_views.py` is outside the plan's files and the UI-SPEC lists FIX-02 as "no screen changes". Suggested fix:
  reuse the command's direction-neutral wording ("leftover calendar entr(y/ies) deleted -- left over from a calendar
  form this run no longer uses") and update `test_campaign_approval.py`'s `'leftover per-night calendar entry'`
  assertion.
- **Runbook skip-the-night paragraph (`docs/runbooks/telescope_runs_calendar.rst`, "The rule applies whether or not the
  reconciler had already made its own entry for that night", about line 1895).** It still says a superseded reconciler
  entry "is released (never deleted) back into the attribution queue". That describes the Phase 33 skip rule, which has
  had no caller since Phase 35 (`_attributed_nights()`; `skipped_nights` is permanently 0), so the paragraph was already
  stale before FIX-02; after FIX-02 it also contradicts "`detached` is always 0". Needs a rewrite against the current
  `ALLOC:` handoff behavior rather than a one-word fix.
