Verify phase 36 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 327):
**Goal**: The projector sweep, the LCO/SOAR discovery backfill and the reconciler run on the real host on a documented schedule with nobody typing anything, against a watched-proposal list an operator edits in the admin — and when it breaks, an operator finds out.
Phase requirement IDs (verbatim, line 329):
**Requirements**: SCHED-08, SCHED-09, SCHED-10, DISCOVER-01
Success criteria -- the roadmap contract, verbatim from lines 334-338. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. With no operator action, the projector sweep, the LCO/SOAR discovery backfill and the reconciler all run on their documented recurring schedule, and two invocations of the same job never overlap
  2. Adding a proposal in the admin is enough for its robotically scheduled observations to start appearing — discovery takes no per-invocation arguments and needs no redeploy
  3. A failed unattended run reaches an operator two independent ways: a notification from the command itself, and a heartbeat that also fires when the scheduler never invoked the job at all
  4. No API key or password appears in any log line, notification or error message the unattended path produces
  5. An operator can set up, or verify, the whole schedule on a fresh host from one runbook section without reading source
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 88/88 must-haves verified, verified 2026-09-18T21:05:00Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- CLAUDE.md
- docs/conf.py
- docs/installation.rst
- docs/notebooks.rst
- docs/notebooks/pre_executed/backfill_lco_observations_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/admin.py
- solsys_code/campaign_views.py
- solsys_code/management/commands/backfill_lco_observations.py
- solsys_code/management/commands/check_unattended.py
- solsys_code/models.py
- solsys_code/notifications.py
- solsys_code/tests/test_admin.py
- solsys_code/tests/test_backfill_lco_observations.py
- solsys_code/tests/test_unattended.py
- solsys_code/tests/test_watched_proposal.py
- solsys_code/unattended.py
- src/fomo/settings.py
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 325-338 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
## Decisions from earlier Phase 42 checkpoints
Score rule, as the ledger's `score_rule:` line now reads (confirmed at the Phase 34 checkpoint, 2026-12-16): "superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately (confirmed at the Phase 34 checkpoint, 2026-12-16)". Apply it here.
No FIX id is queued for Phase 42.1: Phase 34 ended with `fix_ids: none` (its one gap, G1, was recorded, not fixed now), Phase 35 ended with `fix_ids: none` and no gap, and no Phase 42.1 exists. So no un-landed fix touches any file in this packet's moved-files list, and every Phase 36 truth is judged against HEAD as it stands.
For the verifier: if you build the docs to re-check a "docs build passes" truth, build into scratch with notebook execution off (`-D nbsphinx_execute=never`). In the Phase 35 re-run a plain Sphinx build executed the three notebooks outside `docs/notebooks/pre_executed/`, and one of them re-downloaded a public file over a gitignored file under `docs/notebooks/data/`. No notebook is to be executed by any route (D-07).
## Phase-specific leads
Leads, not findings. Decide each under the brief's sections 4-6 (D-02, D-05).
a. The WR-22 override. The old report carries one human-accepted override, and the developer recorded it as "must not be re-asked". Copy it forward by hand into the new report's `overrides:` with `must_have`, `accepted_by` and `accepted_at` unchanged, set `overrides_applied: 1`, and write the `reason` to cite the HEAD lines found by grep at Task 1 (the old reason cites `backfill_lco_observations.py:349` and `unattended.py:201`, which have moved):
```yaml
overrides:
  - must_have: "Plan 36-01 truth 10 -- no log line on the unattended path interpolates a raw exception message (WR-22)"
    reason: "<rewrite: the two logger.debug() sites that still interpolate the exception are now solsys_code/unattended.py:211 (the bare except around reconcile_run()) and solsys_code/management/commands/backfill_lco_observations.py:383 (the observed-block lookup, a live authenticated portal call); the root logger entry of LOGGING is src/fomo/settings.py:176 at level INFO (LOGGING starts at :168), so neither line is emitted under the shipped configuration; it does not falsify SC 4. Keep the old sentences about the developer's acceptance and the IN-38 comment in step_discovery() if you re-confirm them at HEAD.>"
    accepted_by: "tlister (UAT round 2, Test 2)"
    accepted_at: "2026-09-18T09:04:00Z"
```
Premise to re-confirm at HEAD, not to trust: (1) both sites are still `logger.debug` calls that interpolate the exception object (unattended.py:211 `'reconcile_run() raised for run pk=%s: %s', run.pk, exc`; backfill_lco_observations.py:383 an f-string ending `{exc}`); (2) the root logger in `src/fomo/settings.py` is still INFO (line 176: `'loggers': {'': {'handlers': ['console'], 'level': 'INFO'}}`), so neither is emitted; (3) there is no handler or setting anywhere that lowers the level on the unattended path. If any part no longer holds, evaluate 36-01 truth 10 fresh against SC 4 and say why in the report. The override covers exactly those two sites and only while the root stays at INFO; any other line on the unattended path that writes an exception's text is tested against SC 4 as a truth of its own, never folded into the override. Grep found one more `logger.debug` that mentions an exception, at `backfill_lco_observations.py:1124`, but it writes `type(exc).__name__` only (the class name), so it is not an exception-text site; check that reading rather than assume it. Phase 41.1's FIX-08 lines log link failures at WARNING with the exception class name only (41.1-09's prohibition); read them directly against SC 4. The `logger.warning`/`logger.error` lines in `unattended.py` (178, 981, 1030, 1065) also use `type(exc).__name__`.
b. The hung tick. `.planning/phases/41.1-triage-fixes/41.1-01-SUMMARY.md`, section "New defect, outside 41.1's scope: a portal request in the run_unattended path has no timeout", records a `run_unattended` tick blocked on one stalled HTTPS read to observe.lco.global from 2026-10-10T07:15Z to 2026-10-14T15:18Z (about 4 days 8 hours). It held the cron `flock` lock, so every later tick logged `run_unattended skipped: lock held` and did nothing, and "the absence of ticks went unnoticed for four days". The summary says "Either the heartbeat check was not alerting on it, or the skipped ticks still counted as alive" and that the defect "should become a todo or backlog item"; no todo was found for it when this phase was planned. Test it against SC 1 (the jobs run on schedule and never overlap) and SC 3 (a failed run reaches an operator two ways; the heartbeat also fires when the job was not invoked): read which portal requests on the unattended path pass a timeout and which do not, and whether a lock-held skip pings the heartbeat. What Task 1's grep saw, to re-derive and not to cite: `ping_heartbeat()` passes `timeout=_HEARTBEAT_TIMEOUT_SECONDS` (unattended.py:170); `proposal_allocation.py:184` passes `timeout=_API_TIMEOUT_SECONDS`; the word "timeout" does not appear in `backfill_lco_observations.py`, whose portal calls go through `make_request` imported from `tom_observations.facilities.ocs` (line 25; the request-group lookup at line 99-101) and `facility.get_observation_status()` (line 381), so find out whether the library's `make_request` sets a timeout; in `unattended.py` the two heartbeat pings (lines 1020 and 1066) sit inside the lock, and the `LockContended` branch at line 1071 returns after writing a stderr line and `logger.warning` without any `ping_heartbeat` call; the cron guard in `deploy/cron/fomo.crontab.example:67` only appends `run_unattended skipped: lock held` to the log. If it is a gap, give it deterministic evidence and a proposed disposition under D-14 (a failure the operator could not see is the fix-now case). It is not yet a todo.
   Later evidence (a lead, not a finding), recorded in `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md` advisory 4 (Phase 42 re-run, 2026-12-16): a second stall held the lock from 2026-10-16T06:15Z until a catch-up tick on 2026-11-02T17:15Z, and a third, shorter one from the 2026-12-16T12:15Z tick until 16:45Z; in /var/log/fomo/unattended.log and its rotated copies (2026-12-02 onward only) two other ticks printed START and nothing else. Re-derive from the log before citing; the developer was away from the branch from 2026-10-16 to 2026-12-16, so ask as a human item whether any alert reached them.
c. Carried human evidence. `36-UAT.md` round 3 Test 4 (the live heartbeat dead-man re-run, pass: a check configured only from the runbook's guidance went late about 15 minutes after the missed tick and alerted about 35 minutes after the last successful ping) may be carried forward only with a stated check that the heartbeat path is unchanged in effect at HEAD (read `ping_heartbeat()`, its two call sites and `check_unattended.py`'s heartbeat check; `unattended.py` and `check_unattended.py` are both in the moved-files list) and with a statement of how lead b bears on it: a dead-man check that alerts when pings stop would be expected to alert during a held lock, so say whether the 2026-10-10..14 silence contradicts that. Round 3 Tests 2 and 3 (the fresh-host read-through for SC 5, and following step 2's API-key assignment verbatim) are carried the same way against the runbook at HEAD. Do not call the heartbeat endpoint (D-08). A question only the developer can answer, such as whether the external check alerted during 2026-10-10..14, is a human item.
d. The old open human item and the six judgment-tier prohibitions. The old report's one open `human_verification` test was a fresh-eyes skim of the runbook's step-6 stream-routing passage in "Setting it up on a fresh host" (the paragraph added by plan 36-09, which landed after UAT round 3's read-through); its second item asked a person to confirm the six judgment-tier prohibitions of plan 36-09 (`prohibitions_flagged`, 36-09, count 6). Re-assess both against HEAD: show the skim item resolved with evidence (the old report says UAT round 4 of 2026-09-18 confirmed both items, so look for that record in `36-UAT.md` and cite it) or keep it for the developer; whatever still needs a person goes to `human_verification`.
e. FIX-08 (the discovery tick summary reports linked, links skipped and links failed; only a failed link write fails the step), FIX-04 (`WatchedProposal.attributed_to` labelled "Owner of discovered records", help text saying it applies only to newly discovered records, a migration) and FIX-11 (parked inside 41.1: the per-request block lookup is unchanged, outcome recorded in `.planning/REQUIREMENTS.md`) touch SCHED-08..10 and DISCOVER-01 truths. They are candidates to test under D-02: a changed v2.4 truth goes under `superseded:` only with the FIX id (or a v2.5 CONTEXT D-nn, or a recorded approval) and the 41.1 proof, with `counted_against_score: false`, and also under `### Superseded`.
f. CR-03: `docs/conf.py:69` reads `autoapi_ignore = ['*/__main__.py', '*/local_settings.py']`, so `*/local_settings.py` is still excluded (the old report named `*/_version.py` too; a later change took it out, with the comment at line 79 explaining `fomo._version` must stay parsed). `deploy/cron/fomo.crontab.example` and `deploy/logrotate/fomo.example` exist. The live crontab may be read with `crontab -l`, never changed, and never paused (D-06, D-08).
g. The runbook (`docs/runbooks/telescope_runs_calendar.rst`) is the most-changed covered file. SC 5 is read against its "Setting it up on a fresh host" section and "How do I run everything unattended?" at HEAD, including the troubleshooting entry for a repeated "lock held" line (around line 2824 at HEAD).
h. The old advisory that `.planning/REQUIREMENTS.md` still marked SCHED-09 and DISCOVER-01 as open is closed (`v2.4-REQUIREMENTS.md` reads Complete); do not raise it again.
Pre-flight 2026-12-17: verification.status stale; fingerprint over 17 HEAD-existing moved files exits 0 (v3).
