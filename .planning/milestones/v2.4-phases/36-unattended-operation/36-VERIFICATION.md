---
phase: 36-unattended-operation
verified: 2026-12-17T21:47:36Z
status: gaps_found
score: "82/85 must-haves verified (1 superseded, listed under superseded: -- a split part of 36-03 truth 6, whose remaining part is counted; 3 whole truths replaced within v2.4 are out of the count and named in the body; 3 failed: SC1 in gap G1, and SC5 with 36-05 truth 1 in gap G2, both gaps fix-now by the developer at the Phase 42 checkpoint 2026-12-17; score rule as confirmed at the Phase 34 checkpoint, 2026-12-16)"
covered_files: [".planning/milestones/v2.4-phases/36-unattended-operation/36-01-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-01-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-02-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-02-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-03-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-03-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-04-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-04-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-05-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-05-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-06-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-06-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-07-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-07-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-08-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-08-SUMMARY.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-09-PLAN.md", ".planning/milestones/v2.4-phases/36-unattended-operation/36-09-SUMMARY.md", "deploy/cron/fomo.crontab.example", "deploy/logrotate/fomo.example", "docs/conf.py", "docs/installation.rst", "docs/notebooks.rst", "docs/notebooks/pre_executed/backfill_lco_observations_demo.ipynb", "docs/runbooks/telescope_runs_calendar.rst", "solsys_code/admin.py", "solsys_code/campaign_system_links.py", "solsys_code/campaign_views.py", "solsys_code/constants.py", "solsys_code/management/commands/backfill_lco_observations.py", "solsys_code/management/commands/check_unattended.py", "solsys_code/management/commands/run_unattended.py", "solsys_code/migrations/0022_watchedproposal.py", "solsys_code/migrations/0026_field_help_text_and_owner_label.py", "solsys_code/models.py", "solsys_code/notifications.py", "solsys_code/observation_blocks.py", "solsys_code/observation_projector.py", "solsys_code/proposal_allocation.py", "solsys_code/tests/test_admin.py", "solsys_code/tests/test_backfill_lco_observations.py", "solsys_code/tests/test_campaign_submission.py", "solsys_code/tests/test_check_unattended.py", "solsys_code/tests/test_settings_api_key_fold.py", "solsys_code/tests/test_unattended.py", "solsys_code/tests/test_watched_proposal.py", "solsys_code/unattended.py", "src/fomo/settings.py"]
covered_digest: "v3:sha256:699561e15b96efc4c2fe8f3f5baf771388e21bb6fbfa80a91f322b190507cb24"
behavior_unverified: 0
overrides_applied: 1
overrides:
  - must_have: "Plan 36-01 truth 10 -- no log line on the unattended path interpolates a raw exception message (WR-22)"
    reason: "Re-confirmed at HEAD c587b050 (code equal to BASE 1003b8d3). The two logger.debug() sites that still interpolate the exception are now solsys_code/unattended.py:211 (the bare except around reconcile_run(): 'reconcile_run() raised for run pk=%s: %s', run.pk, exc) and solsys_code/management/commands/backfill_lco_observations.py:383 (the observed-block lookup, a live authenticated portal call: an f-string ending {exc}). The root logger entry of LOGGING is src/fomo/settings.py:176 at level INFO (LOGGING starts at :168, with a comment at :161-167 recording this acceptance and its condition); src/fomo/local_settings.py assigns no LOGGING (assignment names read with ast, no values), and no setLevel/DEBUG configuration exists under solsys_code/ or src/ outside tests, so neither line is emitted under the shipped configuration and it does not falsify SC 4. The developer recorded explicit acceptance, option (b), in UAT round 2 Test 2. step_discovery()'s comment at unattended.py:460-472 still names WR-22 as the reason not to lower the global level to DEBUG. The override covers exactly these two sites and only while the root logger stays at INFO; every other exception-text site on the unattended path was tested against SC 4 on its own (see the body)."
    accepted_by: "tlister (UAT round 2, Test 2)"
    accepted_at: "2026-09-18T09:04:00Z"
re_verification:
  previous_status: passed
  previous_score: 88/88 must-haves verified
  previous_verified: 2026-09-18T21:05:00Z
  trigger: "Phase 42 re-verification against v2.5 HEAD 1003b8d3 (BASE 1003b8d301535f510f8095277fd9b395cc493486; run at HEAD c587b050, whose code equals BASE -- every commit after BASE touches only .planning/). Fresh mode per 42-VERIFIER-BRIEF.md section 2: the must-haves are the 9 plans' must_haves (83 truths) plus the five roadmap success criteria, not the old 88-truth list."
  gaps_closed:
    - "Old advisory 4 (docutils warning at the runbook's '.gitignore'd' literal): closed by quick task 260922-d0w (314fd2ed); the line now reads '.gitignore``\\ d' and a docutils parse of the whole page at HEAD gives 0 messages other than the Sphinx-only roles"
    - "Old advisory 3 (REQUIREMENTS.md bookkeeping for SCHED-09 and DISCOVER-01): closed; v2.4-REQUIREMENTS.md reads Complete for all four ids (not raised again, per the packet)"
  gaps_remaining: []
  regressions:
    - "SC 1 'run on their documented recurring schedule with no operator action' fails in live use: the unattended path makes portal requests with no timeout, and three stalls held the cron lock for hours to weeks (G1). Not a code regression since 93ef89c -- the untimed calls predate it -- but a failure first observed in live use after the last pass (2026-10-10)."
  history:
    - "initial (b5e0701c, verified 2026-09-17T17:20:00Z): human_needed 48/48"
    - "round 1 (47f93ec8, 2026-09-18T02:05:00Z): human_needed 54/56 (G-36-3 heartbeat guidance, WR-22 accepted)"
    - "round 2 (7d61d6b6, 2026-09-18T05:55:00Z): gaps_found 61/65 (G-36-4 runbook API-key path)"
    - "round 3 (21dc3f88, 2026-09-18T07:30:00Z): human_needed 75/77 (SC-5 read-through, live heartbeat re-run, CR-03)"
    - "round 4 (7fd9643f at HEAD 93ef89c, 2026-09-18T21:05:00Z): human_needed 88/88 (step-6 skim, 36-09 prohibitions)"
    - "UAT round 4 close-out (7d1d1ea1 / ebbb27f5, 2026-09-18): passed 88/88"
    - "Phase 42 fresh re-verification (HEAD c587b050, code at BASE 1003b8d3, 2026-12-17T14:02:00Z): gaps_found 84/85, 1 superseded split part, 3 whole truths replaced within v2.4, 1 gap (G1, portal requests with no timeout stall the schedule), 3 human items"
    - "Phase 42 finalise after the Phase 42 checkpoint 2026-12-17 (this report, HEAD c587b050, code still at BASE 1003b8d3, 2026-12-17T21:47:36Z): gaps_found 82/85; superseded entry 1 agreed; WR-22 override agreed; gap G1 fix-now; human item 1 passed (the heartbeat alerted in all three stalls; the third ended with the developer's host reboot); human item 3 passed (J1-J6 confirmed); human item 2 failed on step 1 (step 8 passed), so SC5 and 36-05 truth 1 fail in new gap G2, fix-now; no human item left open; nothing else re-verified"
gaps:
  - truth: "With no operator action, the projector sweep, the LCO/SOAR discovery backfill and the reconciler all run on their documented recurring schedule, and two invocations of the same job never overlap (v2.4-ROADMAP.md Phase 36 SC 1)"
    status: partial
    reason: "The overlap half holds (cron flock -n -E 99 on run_unattended.cron.lock plus command_lock('run_unattended') and per-step locks). The schedule half fails: several portal requests on the unattended path are made with no timeout, so one stalled HTTPS read keeps a tick alive indefinitely, it holds the cron lock, and every later tick only logs 'run_unattended skipped: lock held'. Nothing in the runner ends such a tick; it stops when the process is killed. Evidence: TOM's make_request (tom_observations/facilities/ocs.py:180-187, tomtoolkit 3.1.0) passes its arguments straight to requests.request with no default timeout; FOMO calls it without one at backfill_lco_observations.py:101 (_iter_request_groups, the discovery listing) and at observation_blocks.py:268 and :275 (ScheduleBlockRuleMixin.get_observation_status, reached from status_refresh through TOM's update_all_observation_statuses and from discovery through _resolve_schedule at backfill_lco_observations.py:381). By contrast the heartbeat (unattended.py:170), proposal_allocation.py:184 and calendar_utils.py:360 all pass a timeout. Live: in /var/log/fomo/unattended.log and its rotated copies (2026-12-03T08:00:08Z onward, read 2026-12-17), the 2026-12-16T12:15:03Z tick logged its status_refresh and project_sweep lines and then nothing; 17 cron 'lock held' skips follow; the next START is 2026-12-16T16:45:05Z and the 12:15 tick never wrote an END line. It ended because the developer rebooted the host for a security kernel update (Phase 42 checkpoint 2026-12-17; uptime -s reads 2026-12-16 08:32:20 local, which is 16:32:20Z, 13 minutes before the 16:45Z tick), not by anything in FOMO. Earlier stalls, outside the surviving logs: 2026-10-10T07:15Z to 2026-10-14T15:18Z (41.1-01-SUMMARY.md, 'New defect, outside 41.1's scope', which records it went unnoticed for four days) and 2026-10-16T06:15Z to 2026-11-02T17:15Z (34-VERIFICATION.md advisory 4, from record write times). No later v2.4 phase (37, 37.1) added a timeout, and no todo exists for it (.planning/todos/pending holds two unrelated todos)."
    artifacts:
      - path: "solsys_code/management/commands/backfill_lco_observations.py"
        issue: "line 101: make_request('GET', url, headers=...) with no timeout (request-group listing, every page, every watched proposal, every tick)"
      - path: "solsys_code/observation_blocks.py"
        issue: "lines 268 and 275: two make_request GETs with no timeout per record (status_refresh, and discovery's live block lookup via backfill_lco_observations.py:381)"
      - path: "docs/runbooks/telescope_runs_calendar.rst"
        issue: "'Repeated \"lock held\" lines in the unattended log' (3551-3609) tells the operator to find the tick with pgrep and 'investigate why it is stuck (for example, a slow portal response)'; it does not say that a tick blocked on a portal read never ends by itself or how to end it"
    missing:
      - "A finite timeout on every portal request the unattended path makes: backfill_lco_observations.py:101 and observation_blocks.py:268/:275 (and any other make_request call reached from a step), matching calendar_utils.py:360 and proposal_allocation.py:184"
      - "A regression test that asserts each of those calls passes a finite timeout (a stalled read must surface as a step failure, not a held lock)"
      - "Runbook wording in the 'Repeated lock held' entry (and the paired 'How do I run everything unattended?' section, per CLAUDE.md) saying a tick stuck on a portal read does not resume by itself and how to end it"
    proposed_disposition: fix-now
    proposed_reason: "Wrong behaviour in live use, observed three times: the whole schedule (status refresh, sweep, discovery, reconcile, allocation refresh) stopped for 4 days 8 hours, about 17 days and 4.5 hours. The heartbeat did alert each time (human item 1, passed at the Phase 42 checkpoint 2026-12-17), but nothing in FOMO ends the stuck tick: the third stall ended only because the developer happened to reboot the host. The fix is small and local (a timeout argument on three calls plus a test), and the timed calls elsewhere in the same path show the pattern. Developer decision at the Phase 42 checkpoint 2026-12-17: fix-now -- '3 failures is at least 1 too many'."
    disposition: fix-now
    disposition_reason: "3 failures is at least 1 too many"
    decided_at: "2026-12-17T21:45:59Z"
    fix_id: FIX-16
  - truth: "An operator can set up, or verify, the whole schedule on a fresh host from one runbook section without reading source (v2.4-ROADMAP.md Phase 36 SC 5), together with 36-05-PLAN.md truth 1, which rests on the same runbook section: 'An operator can set up, or verify, the whole unattended schedule on a fresh host from one runbook section — copy the template, run `check_unattended`, install the printed line, read the log, watch the heartbeat — without reading any source (SC 5, D-05).'"
    status: partial
    reason: "Human item 2 failed on step 1 at the Phase 42 checkpoint 2026-12-17; step 8 passed. The developer read step 1 of 'Setting it up on a fresh host' (docs/runbooks/telescope_runs_calendar.rst:2253-2346, 94 lines at HEAD c587b050) as a fresh-host operator and judged it too long to follow: 'step 1. is incredibly wordy and verbose, it's taking 100 lines to basically say `mkdir -p <someplace that doesn't get wiped on reboot>`. It's a run*book* not run-war-and-peace... I think it should be rewritten to be much shorter, maybe 10 lines max, otherwise anyone trying to follow it is going to lose the will to live and quit at the first hurdle before trying to install it'. Step 1 is the first step of the section, so an operator who gives up there never reaches the remaining steps; the section therefore does not meet SC 5 as written. Its facts still match the code (settings.py:431/434, unattended.py:141-142), and steps 2-9 are unaffected (steps 2, 3 and 6 carried from 36-UAT round 3 Tests 2, 3 and round 4 Test 1; step 8 passed at this checkpoint). The step was rewritten by v2.4 quick task 260922-dva (6cd9c81f, 2026-09-22) after the last human read-through, which is why it was a human item."
    artifacts:
      - path: "docs/runbooks/telescope_runs_calendar.rst"
        issue: "step 1 of 'Setting it up on a fresh host' (lines 2253-2346, 94 lines) for what amounts to: create a durable directory owned by the cron account for locks and state, point FOMO_LOCK_DIR and FOMO_STATE_DIR at it, and create /var/log/fomo with sudo"
    missing:
      - "Step 1 rewritten to about 10 lines: make a durable directory owned by the cron account (one that is not cleared on reboot), point FOMO_LOCK_DIR and FOMO_STATE_DIR at it in local_settings.py, and create /var/log/fomo with sudo; the longer reasoning (why /var/lock/fomo is unsafe, the tmpfiles.d alternative, the state-file fallback, atomic writes and file modes) moved out of the numbered step or dropped"
      - "The rewrite keeps the facts the other steps and gates rely on: step 1 still says the /var/log/fomo step needs root (36-07 truth 6), step 8's 'a host that followed step 1 above' still makes sense, and the 36-07 and 36-08 runbook gates still pass"
    proposed_disposition: fix-now
    proposed_reason: "Runbook wording the developer, reading as a fresh-host operator, judged would make an operator quit at the first step -- a failure of SC 5 itself rather than polish. Developer decision at the Phase 42 checkpoint 2026-12-17: fix-now -- '42.1 is editing the runbook anyway'."
    disposition: fix-now
    disposition_reason: "42.1 is editing the runbook anyway"
    decided_at: "2026-12-17T21:45:59Z"
    fix_id: FIX-17
superseded:
  - truth: "The discovery step sweeps every active `WatchedProposal` through `sweep_proposal()` and fails only when at least one row failed; with zero active rows it logs one INFO line and the step is healthy (D-08, D-09)."
    source: "36-03-PLAN.md must_haves truth 6 (the clause 'fails only when at least one row failed' only)"
    superseded_by: "FIX-08: the discovery step also fails when a system-link write raised (links failed > 0); a skipped link check never fails it. The rest of the truth -- every active row swept through sweep_proposal(), a failed row fails the step, zero active rows is one INFO line and a healthy step -- is unchanged and counted as verified (unattended.py:477-510)"
    decided_in: ".planning/REQUIREMENTS.md FIX-08; 41.1-CONTEXT.md D-05 (only a failed link write sets the discovery step's failed flag), D-04, D-06"
    replacement_proved_by: "41.1-VERIFICATION.md truth 8 (FIX-08); test_a_failed_link_write_fails_the_step_and_is_logged_at_warning, test_a_skipped_link_check_is_counted_and_logged_but_does_not_fail_the_step, test_system_links_reach_the_log_and_the_step_summary_counts_them, test_dry_run_summary_says_would_link (solsys_code.tests.test_unattended.TestDiscoveryStep); test_a_failing_write_is_failed_and_never_leaks_the_message (solsys_code.tests.test_campaign_system_links)"
    counted_against_score: false
deferred: []
advisory:
  - finding: "The live crontab line on this host differs from the committed template: it ends '[ $rc -eq 99 ] && echo \"$(date -Is) run_unattended skipped: lock held\" >> /var/log/fomo/unattended.log; exit $rc' without the template's '{ ...; rc=0; }' normalization (deploy/cron/fomo.crontab.example:67, WR-16), so on this host a lock-held skip exits 99, not 0. The lock path (~/.local/state/fomo/run_unattended.cron.lock) follows runbook step 1's recommendation."
    category: other
    reason: "Host configuration, not code; read with crontab -l and not changed (D-06). It has no effect on the heartbeat (a skip pings nothing either way) and cron's output is redirected, so nothing mails on the 99. Recorded so the runbook's statement that a skip exits 0 is not read as true of this host."
    evidence_status: "crontab -l, 2026-12-17 (values redacted in the read)"
  - finding: "Two later v2.4 changes (not v2.5) differ from the literal words of Phase 36 truths: (a) a tick now runs five steps, not four -- proposal_allocation was added as the fifth by Phase 37 (37-02, aeef307a; unattended.py:515-557, 'Phase 37 D-07'); (b) the status refresh constructs FomoLCOFacility()/FomoSOARFacility(), FOMO subclasses of LCOFacility/SOARFacility with FOMO's block rule (37.1-07, 5e622e70; unattended.py:349-350)."
    category: other
    reason: "Both are deliberate v2.4 decisions inside the milestone that shipped, so neither is a v2.5 supersession nor a regression. 36-03 truths 1 and 2 are counted as verified on their unchanged purpose: a fixed order with status refresh, sweep, discovery and reconcile in that relative order in one process; a fresh instance per facility per call. TestProposalAllocationStep.test_registered_as_the_fifth_and_final_step pins the fifth step."
    evidence_status: "unattended.py:551-557 read at HEAD; git log of the two commits"
  - finding: "Two other ticks in the surviving log printed START and nothing else and wrote no END: 2026-12-07T17:30:03Z and 2026-12-09T16:15:04Z. In both cases the next tick started 15 minutes later with no 'lock held' skip, so the process ended within the interval without finishing. Two more ticks overran their interval but finished (2026-12-10T03:45:09Z, END 04:00:21Z; 2026-12-14T00:45:02Z, END 01:03:29Z), each causing one skip. Log totals 2026-12-03T08:00:08Z to 2026-12-17: 1,348 START, 1,345 END, 20 cron 'lock held' skips, 2 exit=1 ticks (2026-12-03T09:15Z status_refresh, 2026-12-04T16:30Z)."
    category: other
    reason: "Not a must-have breach on its own (a tick that dies is the case the heartbeat backstops by design), and its cause is not recorded. For human item 1 the orchestrating session read the Healthchecks.io emails: besides the three stalls, five short DOWN/UP pairs since 2026-10-10 are failed or overrun ticks, among them 2026-12-03T09:35Z and 2026-12-04T16:34Z 'received a failure signal', so these short failures did reach the developer. I changed nothing (D-06)."
    evidence_status: "python3 -I scan of /var/log/fomo/unattended.log and unattended.log-* (START/END/skip lines and step names only), 2026-12-17; Healthchecks.io emails as read by the orchestrating session at the Phase 42 checkpoint 2026-12-17"
  - finding: "Carried and re-confirmed: the runbook gates of plans 36-07, 36-08 and 36-09 are still task-time shell gates only; no committed test slices 'Setting it up on a fresh host' (grep over solsys_code/ and src/ finds no file). I re-ran all three gates by hand this pass and all pass."
    category: other
    reason: "None falsifies a success criterion. A future edit that reintroduces a bracketed settings subscript or breaks the heartbeat ordering in the procedure would ship unblocked. Relevant to the G2 rewrite of step 1, which must keep the 36-07 and 36-08 gates passing."
    evidence_status: "grep -rln 'Setting it up on a fresh host' solsys_code/ src/ --include=*.py returns nothing"
  - finding: "Carried: UAT round 3 Test 2's expected text names the one-line ~35-minute alert arithmetic in step 3, which review fix IN-25 had already moved to 'The two failure signals'. Step 3 at HEAD still states the values and points at that paragraph; the '35 minutes' arithmetic lives only there (runbook:2786-2788) and in 'When nothing has appeared' item 3."
    category: other
    reason: "36-07 truth 4's arithmetic clause is counted as replaced within v2.4 (IN-25); the human pass covered this exact text."
    evidence_status: "slice read at HEAD (runbook:2377-2412)"
  - finding: "Later phases added real proposal codes to the runbook and notebook prose (for example LCO2026A-003 at runbook:540-541, Phase 37.1; KEY2026B-004 at runbook:85, Phase 41.1; LCO2026A-003 in two notebook markdown cells). Plan 36-05's own worked examples still use LCO2026A-001 and BACKFILL-DEMO-2026A. The backfill section's prose at runbook:640 still says 'attributed-to user' where FIX-04 relabelled the field 'Owner of discovered records' (the 'Adding a proposal to watch' step, runbook:2518, uses the new label)."
    category: other
    reason: "36-05 prohibition 3 bound plan 36-05's own examples, which still comply; no credential is involved. Wording only."
    evidence_status: "git blame of runbook lines 85, 540, 702; grep of the notebook"
prohibitions_flagged:
  - plan: "36-01, 36-02, 36-03"
    count: 6
    tier: judgment
    note: "J1-J6, re-assessed at HEAD because their code changed after the UAT that covered them; all six confirmed Upheld by the developer at the Phase 42 checkpoint 2026-12-17 (human item 3, pass), J4 as bounded to 36-02's own restructure. Now VERIFIED citing Phase 42 checkpoint 2026-12-17; no longer flagged."
  - plan: "36-09"
    count: 6
    tier: judgment
    note: "Carried, not re-asked: confirmed by the developer in 36-UAT.md round 4 Test 2 (pass, 2026-09-18). The code and runbook text they cover are unchanged in effect (check_unattended.py and its test changed since 7d1d1ea1 only by dbd58d75, a test sandbox fix, and ff8dd3c2, a ruff reformat; the step-6 passage is byte-identical); P4's UUID scan re-run at HEAD returns 0."
phase42_checkpoint:
  date: "2026-12-17"
  superseded_1: "agree"
  wr22_override: "agree -- kept as it is"
  gap_1_G1: "fix-now -- 3 failures is at least 1 too many"
  human_1_heartbeat: "pass -- the heartbeat alerted in all three stalls (DOWN emails 20 minutes after each stalled tick's start ping: 2026-10-10T07:35:08Z, 2026-10-16T06:35:09Z, 2026-12-16T12:35:06Z; UP emails 2026-10-14T19:25:55Z, 2026-11-02T17:22:55Z, 2026-12-16T16:47:02Z); the 2026-12-16 12:15Z tick ended with the developer's host reboot (security kernel update; uptime -s 16:32:20Z). Now VERIFIED citing Phase 42 checkpoint 2026-12-17"
  human_2_fresh_host_steps: "fail -- step 8 (runbook:2490-2502) is fine; step 1 (runbook:2253-2346) is far too long ('100 lines to basically say mkdir -p <someplace that doesn't get wiped on reboot>') and should be about 10 lines at most. Becomes gap G2; fix-now -- 42.1 is editing the runbook anyway"
  human_3_prohibitions: "pass -- J1-J6 confirmed Upheld; now VERIFIED citing Phase 42 checkpoint 2026-12-17"
---

# Phase 36: Unattended Operation -- Verification Report

**Phase Goal:** The projector sweep, the LCO/SOAR discovery backfill and the reconciler run on the real host on a documented schedule with nobody typing anything, against a watched-proposal list an operator edits in the admin — and when it breaks, an operator finds out.
**Verified:** 2026-12-17T21:47:36Z (finalised after the Phase 42 checkpoint 2026-12-17; the findings below are from the 2026-12-17T14:02:00Z run) at HEAD `c587b050`; packet BASE `1003b8d3`; the last commit outside `.planning/` is `9517db00` (2026-10-15), so the code under test equals BASE.
**Status:** gaps_found (two gaps, both fix-now by the developer at the Phase 42 checkpoint 2026-12-17: G1, portal requests with no timeout stall the schedule; G2, fresh-host step 1 too long to follow. Human items 1 and 3 passed; human item 2 failed on step 1 and is G2; no human item left open)
**Re-verification:** Phase 42, fresh mode (42-VERIFIER-BRIEF.md section 2). Must-haves: the 83 truths in the 9 plans' `must_haves` plus the five roadmap success criteria.

**Suite evidence:** `42-BASELINE.md` (BASE code): unit suite `Ran 2649 tests in 16.621s, OK`; functional suite `Ran 15 tests in 12.920s, OK`; notebook guard `Ran 38 tests in 0.391s, OK`. My own targeted run of 8 modules at HEAD (2026-12-17T13:56:43Z): `Ran 477 tests in 2.857s, OK`.

## Goal Achievement

Most of the phase goal holds at HEAD. The runner, its locks, the watched-proposal list, the two failure signals, the credential discipline and steps 2-9 of the fresh-host runbook section all match their must-haves, and the targeted tests pass. Two parts of the goal fail.

First, "run on the real host on a documented schedule with nobody typing anything" fails in live use. Portal requests on the unattended path have no timeout, so one stalled read stops the whole schedule until the process is killed. That has happened three times since the last pass (G1). The overlap guarantee itself holds; it is what turns a single stuck tick into a stopped schedule. "When it breaks, an operator finds out" holds: the developer confirmed at the checkpoint that the heartbeat alerted in all three stalls (human item 1). The third stall ended only because the developer rebooted the host for a kernel update.

Second, SC 5 ("set up ... on a fresh host from one runbook section") fails on step 1 of that section. The developer read it as a fresh-host operator and judged its 94 lines too long to follow for what is, in effect, "make a durable directory and the log directory" (G2). Step 8 passed the same read.

At the Phase 42 checkpoint 2026-12-17 the developer agreed with the superseded entry and the WR-22 override, chose fix-now for G1, passed human items 1 and 3, and failed human item 2 on step 1 with fix-now (Phase 42.1 is editing the runbook anyway). Nothing else was re-verified in this finalise.

### Observable Truths

Status key: VERIFIED; FAILED (gap); PASSED (override). "Re-derived" means read and tested at HEAD in this pass; "carried" names the UAT test whose result is carried forward under D-05, with how I checked that the path is unchanged; "Phase 42 checkpoint 2026-12-17" names a developer answer given at that checkpoint.

#### Roadmap success criteria

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| SC1 | The projector sweep, the discovery backfill and the reconciler run on their documented schedule with no operator action, and two invocations never overlap | **FAILED (partial) -- G1** | Overlap half holds: `deploy/cron/fomo.crontab.example:67` (`flock -n -E 99` on `run_unattended.cron.lock`), `command_lock('run_unattended')` at `unattended.py:1017` (taken also by `--step`), per-step locks at `:200`, `:348`, `:403`, `:449`, `:537`; `TestLocking.test_contended_lock_skips_every_step` and `TestCronLine.test_cron_lock_differs_from_the_runner_internal_lock` pass. Schedule half fails: untimed portal calls at `backfill_lco_observations.py:101` and `observation_blocks.py:268`/`:275`; live stall 2026-12-16T12:15:03Z to 16:45:05Z (17 skips, no END line), ended by the developer's host reboot (`uptime -s` 16:32:20Z; Phase 42 checkpoint 2026-12-17), plus the two October stalls (see G1) | re-derived |
| SC2 | Adding a proposal in the admin is enough; discovery takes no arguments and needs no redeploy | VERIFIED | `WatchedProposal` (`models.py:805-835`, unique code, strip on save, ordering by code); `WatchedProposalAdmin` with `list_editable = ['is_active']` (`admin.py:549-558`, registered `:642`); `--proposal` `required=False` (`backfill_lco_observations.py:1249-1250`); bare run goes to `sweep_watched_rows()` (`:1064-1139`); `step_discovery()` calls it with no arguments (`unattended.py:477`). `TestWatchedListSweep`, `TestDiscoveryStep.test_sweeps_every_active_row`, `WatchedProposalAdminTests` pass | re-derived |
| SC3 | A failed run reaches an operator two ways: the command's own notification, and a heartbeat that also fires when the job was never invoked | VERIFIED | Email: `run_tick()` `:1043-1066` with `decide_notification()` `:804-848` and `notifications.notify_staff()`; Heartbeat: `ping_heartbeat('start')` `:1020` and `ping_heartbeat(str(exit_code))` `:1066`; a lock-held skip (`:1071-1080`) and the cron skip pings nothing, so a held lock leaves the check without pings and it goes late. `TestNotification`, `TestHeartbeat` pass. Live dead-man behaviour carried from 36-UAT round 3 Test 4 (commit 473d2e22, pass): `ping_heartbeat()` last changed 178460bc (2026-09-17); `run_tick()` changed after the UAT only by 911e770f and 4d070727 (banner timestamps); `check_heartbeat()` last changed c3a545f3 (2026-09-18T14:53Z, before the round-3 window from 16:38Z). Live alerting during all three stalls confirmed (human item 1, pass): DOWN emails "success signal did not arrive on time, grace time passed" 20 minutes after each stalled tick's start ping (2026-10-10T07:35:08Z, 2026-10-16T06:35:09Z, 2026-12-16T12:35:06Z; the last states Period 15 minutes and last ping type Start) | re-derived + carried (36-UAT round 3 Test 4) + Phase 42 checkpoint 2026-12-17 |
| SC4 | No API key or password appears in any log line, notification or error message the unattended path produces | VERIFIED (1 accepted deviation, WR-22 override) | Class-name-only sites: `unattended.py:178`, `:289`, `:301`, `:981`, `:1030`, `:1065`; `backfill_lco_observations.py:1123-1126` (the 1124 debug line writes `type(exc).__name__` only); FIX-08 link lines `campaign_system_links.py:276`, `:291-294` (class name, WARNING); `proposal_allocation.py:193` (`PortalUnavailable(type(exc).__name__)`, so the summary's `first error` is a class name). `observation_projector.py:739-741` writes the message of an exception from `event_fields_for()`, which is FOMO's own title/instrument code with no portal call (the hook runs outside that try, `:726-727`), D-17's second bucket. `check_unattended` prints names and set/unset only (`test_output_never_contains_a_seeded_value`). `TestCredentialHygiene` (9 cases) passes. UUID-shaped string scan returns 0 in the runbook, both deploy files, settings, the two commands and the notebook. `docs/conf.py:69` still excludes `*/local_settings.py` (CR-03). The two DEBUG sites are covered by the override (agreed again at the Phase 42 checkpoint 2026-12-17) | re-derived |
| SC5 | An operator can set up or verify the whole schedule on a fresh host from one runbook section | **FAILED (partial) -- G2** | Nine numbered steps in "Setting it up on a fresh host" (`runbook:2250-2507`); gates re-run (36-07 tokens and order Period@143 < ping URL@154 < export anchor@164 in the slice; 36-08: `LCO_API_KEY = '<your key>'` present, `NameError` named, 0 bracketed subscripts); claims checked against `settings.py:425-438`, `unattended.py:141-142`, `check_unattended.py`. Steps 2, 3 and 6 carried from 36-UAT round 3 Tests 2 and 3 and round 4 Test 1 (the slice diff 7d1d1ea1..HEAD leaves steps 3 and 6 unchanged; step 2 gained only the path qualifier `src/fomo/local_settings.py` and a `:ref:`, 5421abb3, Phase 38 G-38-1). Step 8 (`runbook:2490-2502`) passed the developer's read (Phase 42 checkpoint 2026-12-17). Step 1 (`runbook:2253-2346`, 94 lines) failed it: too long to follow, should be about 10 lines (G2). The "verify" side also has a gap in the stuck-tick entry, recorded under G1 | re-derived + carried (36-UAT round 3 Tests 2, 3; round 4 Test 1) + Phase 42 checkpoint 2026-12-17 |

#### 36-01 (runner, lock, heartbeat, notification, crontab template, shared mailer)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 01-T1 | Healthy tick exits 0, pings /start then /0, no email | VERIFIED | `test_pings_start_then_exit_code`, `test_healthy_tick_exits_zero` | re-derived |
| 01-T2 | Failing tick exits non-zero, pings /start then /<code>, one email to every staff user with an email | VERIFIED | `test_step_failure_sets_exit_code`, `test_failing_tick_mails_staff_once`; `notifications.py:26` recipient rule | re-derived |
| 01-T3 | Same failing set: no second email; recovery sends one "recovered" email | VERIFIED | `test_repeat_failure_is_suppressed`, `test_recovery_mails_once`, `test_reminder_after_interval` | re-derived |
| 01-T4 | A ping that raises never changes the exit code; URL and message never leak | VERIFIED | `unattended.py:169-178`; `test_ping_failure_never_fails_the_tick`, `test_heartbeat_ping_failure_leaks_nothing` | re-derived |
| 01-T5 | Unset URL: one INFO line, no HTTP call, exit unaffected | VERIFIED | `:165-168`; `test_unset_url_skips_pinging` | re-derived |
| 01-T6 | Email subject and body as D-14 specifies, no traceback, URL or portal text | VERIFIED | `_build_notification_body()` `:933-960`; `test_failure_email_body_carries_no_secret_and_no_traceback` | re-derived |
| 01-T7 | A second invocation while the lock is held runs no step and logs one skip line | VERIFIED | `:1071-1080`; `TestLocking` | re-derived |
| 01-T8 | A tick with nothing to do exits 0, pings, sends no email | VERIFIED | `test_empty_database_tick_is_healthy` | re-derived |
| 01-T9 | Fixed step order on every tick; the end-of-tick lines list steps in that order | VERIFIED | `STEPS` `:551-557`; per-step lines logged in registry order before END (`:1026-1033`); `test_step_failure_does_not_abort_the_tick` | re-derived |
| 01-T10 | No unattended-path log line, email or stdout/stderr write formats a caught `requests`/portal/`send_mail()` exception's message | PASSED (override, WR-22) | Exactly two DEBUG sites, `unattended.py:211` and `backfill_lco_observations.py:383`, not emitted at the INFO root (`settings.py:176`); every other site class-name-only (see SC4). Override agreed at the Phase 42 checkpoint 2026-12-17 | re-derived |

#### 36-02 (WatchedProposal, admin, sweep_proposal() extraction, bare-invocation sweep)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 02-T1 | Staff add a code in the admin and toggle `is_active` from the changelist | VERIFIED | `admin.py:549-558`; `WatchedProposalAdmin` test asserts `is_active` in `list_editable` (`test_admin.py:1451`) | re-derived |
| 02-T2 | Bare run sweeps every active row with its own target-list override and owner | VERIFIED | `sweep_watched_rows()` `:1112-1121`; `TestWatchedListSweep` | re-derived |
| 02-T3 | `--proposal X` still sweeps exactly X with the old flags; X need not be watched | VERIFIED | `handle()` `:1381-1394`; `TestSweepProposalFunction` and the override tests | re-derived |
| 02-T4 | After a bare sweep every active row has `last_run_at` and a counter line or `failed: <Class>` | VERIFIED | `:1131-1135`; notebook cell 16 output `A last_run_summary: failed: ConnectionError` | re-derived |
| 02-T5 | A portal error on one row is caught, recorded and counted; the rest still run; exit non-zero only because a row failed | VERIFIED | `:1119-1128`, `CommandError` only on `failed_count` (`:1411-1415`); `TestPerProposalIsolation` | re-derived |
| 02-T6 | Two rows can never share a code | VERIFIED | `unique=True` (`models.py:805`); `test_duplicate_code_rejected` | re-derived |
| 02-T7 | Zero active rows: one INFO line, nothing written, exit 0 | VERIFIED | `:1401-1407`; `TestEmptyWatchedList` | re-derived |
| 02-T8 | Exact, case-sensitive match; whitespace stripped on save | VERIFIED | `models.py:827-835`; `test_code_is_stripped_on_save`, `test_code_comparison_is_case_sensitive` | re-derived |
| 02-T9 | Active rows swept in `proposal_code` order | VERIFIED | `Meta.ordering = ['proposal_code']` (`models.py:825`), used by `watched_rows()` (`:1050-1061`) | re-derived |

#### 36-03 (the steps, STEPS order, failure isolation, credential hygiene)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 03-T1 | One tick runs status refresh, sweep, discovery, reconcile in that fixed order in one process, no subprocess | VERIFIED (literal "four steps" now five, Phase 37; advisory 2) | `STEPS` `:551-557`; no `subprocess`/`call_command` in `unattended.py`; `test_all_four_steps_run_in_order`, `test_registered_as_the_fifth_and_final_step` | re-derived |
| 03-T2 | Status refresh uses a fresh LCO and a fresh SOAR facility instance; a non-empty failure list fails the step | VERIFIED (FOMO subclasses since 37.1-07; advisory 2) | `:349-350`, `:380`; `test_calls_both_facilities_with_fresh_instances`, `test_non_empty_failure_list_is_a_step_failure` | re-derived |
| 03-T3 | A status-refresh failure is logged as id plus class name; TOM's message half never reaches any output | VERIFIED | `:294-304` (message discarded before any string building); `test_failure_is_reported_by_class_name_not_message`, `test_status_refresh_portal_error_leaks_nothing` | re-derived |
| 03-T4 | A raising step never stops later steps; each outcome recorded | VERIFIED | `:1026-1033`; `test_step_failure_does_not_abort_the_tick` | re-derived |
| 03-T5 | Sweep step calls `project_queryset()` directly with the observed-site hook; `unprojectable` is a failure | VERIFIED | `:402-420`; `test_step_never_calls_the_management_command`, `test_unprojectable_row_is_a_failure`, `test_site_lookup_hook_is_passed_on_a_real_run_and_omitted_on_dry_run` | re-derived |
| 03-T6 | Discovery sweeps every active row through `sweep_proposal()`; zero rows is one INFO line and healthy (the clause "fails only when at least one row failed" is superseded, FIX-08) | VERIFIED (remaining part) | `:477-495`; `test_sweeps_every_active_row`, `test_empty_list_is_healthy`, `test_one_failing_row_does_not_stop_the_others` | re-derived |
| 03-T7 | `unchanged`, `skipped`, `detach_declined`, `remint_declined` never make the tick non-zero or mail | VERIFIED | `test_expected_data_shape_outcomes_are_not_failures` | re-derived |
| 03-T8 | Seeded fake key, mail password and heartbeat URL appear in no output on any forced failure path | VERIFIED | `TestCredentialHygiene.test_no_seeded_secret_in_any_output` and siblings | re-derived |

#### 36-04 (check_unattended, cron_line(), --send-test-email, logrotate)

`check_unattended.py` changed since the last pass only by ff8dd3c2 (ruff reformat of two strings); its test module only by dbd58d75 (the lock-held test now writes into a temp log instead of the live one).

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 04-T1 | One run reports flock, lock dir, log dir, non-console email backend, a staff email, heartbeat URL, an active WatchedProposal | VERIFIED | `check_flock` `:103`, `check_lock_dir` `:251`, `check_log_dir` `:256`, `check_email` `:332`, `check_heartbeat` `:372`, `check_watched_proposals` `:543` (plus state dir, base URL, credentials) | re-derived |
| 04-T2 | A missing hard prerequisite exits non-zero naming the check | VERIFIED | `test_missing_flock_fails`, `test_warnings_do_not_mask_a_hard_failure` | re-derived |
| 04-T3 | Unset heartbeat URL and empty watched list are warnings; exit 0 | VERIFIED | `test_unset_heartbeat_is_a_warning`, `test_empty_watched_list_is_a_warning` | re-derived |
| 04-T4 | Prints the exact cron line with the real interpreter and `manage.py` | VERIFIED | `cron_line()` `:425`; `TestCronLine` (incl. `test_flock_path_is_resolved_not_hardcoded`) | re-derived |
| 04-T5 | Prints names and set/unset, never a value | VERIFIED | `test_output_never_contains_a_seeded_value`, `test_line_carries_no_setting_value` | re-derived |
| 04-T6 | `--send-test-email` sends one message to the same recipients the failure notice uses | VERIFIED | `_send_test_email()` `:484-509` via `notifications.notify_staff()`; `test_send_test_email_sends_one_message` | re-derived |
| 04-T7 | Reads only: creates nothing, writes nothing, changes no row | VERIFIED | `test_command_writes_nothing` | re-derived |

#### 36-05 (runbook section, backfill contract, demo notebook, CLAUDE.md map)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 05-T1 | Set up or verify the whole schedule from one runbook section | **FAILED (partial) -- G2** | Same evidence as SC5: step 1 failed the developer's read at the Phase 42 checkpoint 2026-12-17; the rest holds | re-derived + carried + Phase 42 checkpoint 2026-12-17 |
| 05-T2 | Both failure signals documented, plus the nothing-has-appeared checklist | VERIFIED | "The two failure signals" `runbook:2732-2790`; "When nothing has appeared" `:2791-2850` | re-derived |
| 05-T3 | The backfill section says `--proposal` is optional, bare sweeps every active row, with per-row overrides and isolation | VERIFIED | `runbook:635-660` ("--proposal is now optional ...") | re-derived |
| 05-T4 | Cheat sheet rows for `run_unattended`, `check_unattended`, and the new backfill contract | VERIFIED | `runbook:3301-3327` | re-derived |
| 05-T5 | Overlap guarantee stated at its true strength, `--step` as the exclusive manual route | VERIFIED | `runbook:2865-2880` | re-derived |
| 05-T6 | Notebook has executed cells seeding rows, a bare run, `last_run_summary`, one proposal failing without stopping the other, mocked portal | VERIFIED | 32 code cells, `execution_count` 1..32, 0 error outputs, `nbsphinx: execute: never`, `Resolved database: '/tmp/fomo-notebook-db-ou7nmxck/fomo_db.sqlite3' (fresh scratch database, migrated from empty)`; cells 13, 15, 16 (`Swept 2 watched proposal(s), failed: 1`, `Proposal 'BACKFILL-DEMO-2026A': failed: ConnectionError`) | re-derived |
| 05-T7 | `docs/notebooks.rst` lists the notebook | VERIFIED | `docs/notebooks.rst:17` | re-derived |
| 05-T8 | `CLAUDE.md`'s map records the runbook (not a notebook) as the paired doc for the runner and `check_unattended`, and why | VERIFIED | CLAUDE.md "Paired docs" entry for `unattended.py`, `notifications.py`, `run_unattended.py`, `check_unattended.py` (read at HEAD; not fingerprinted, per brief section 11) | re-derived |
| 05-T9 | No committed doc, cell or example quotes a live setting or credential | VERIFIED | UUID scan 0; placeholders `'<your key>'`, `hc-ping.com/<uuid>` intact; real codes added by later phases are advisory 6 | re-derived |

#### 36-06 (heartbeat two-knob guidance)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 06-T1 | A check configured from the runbook alone goes late ~15 min after a missed tick and alerts ~35 min after the last ping | VERIFIED | Carried from 36-UAT round 3 Test 4 (pass); heartbeat path unchanged in effect (see SC3). Confirmed in live use at the Phase 42 checkpoint 2026-12-17 (human item 1, pass): in each of the three stalls the DOWN email arrived 20 minutes after the stalled tick's start ping, and the 2026-12-16 email states Period 15 minutes | carried (36-UAT round 3 Test 4) + Phase 42 checkpoint 2026-12-17 |
| 06-T2 | Both knobs named, the arithmetic stated, the 1-day default named as the trap | VERIFIED | `runbook:2762-2790` | re-derived |
| 06-T3 | Cron-type alternative; grace stays ~20 min because it also bounds /start-to-completion | VERIFIED | `runbook:2776-2783` | re-derived |
| 06-T4 | The nothing-has-appeared item judges a stale ping against interval + grace (~35 min) | VERIFIED | `runbook:2820-2823` | re-derived |
| 06-T5 | Troubleshooting entry for "schedule stopped and heartbeat never alerted" | VERIFIED | `runbook:3703` | re-derived |
| 06-T6 | Crontab template and the preflight's `[ok]` line both carry both knobs | VERIFIED | `fomo.crontab.example:41-44`; `check_heartbeat()` `:381-389`; `test_set_heartbeat_reminds_about_the_check_period` | re-derived |
| 06-T8 | The runbook still builds with no new warning; `test_check_unattended` green | VERIFIED | docutils parse of the whole page: 14 messages, all Sphinx-only roles/directives, 0 others; module green in my run | re-derived |

#### 36-07 (fresh-host heartbeat step, ordering gate)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 07-T1 | A top-down reader reaches the export step already knowing the heartbeat, the service, one check, both values and which URL | VERIFIED | Step 3 `runbook:2377-2412` precedes step 4 `:2413`; carried from 36-UAT round 3 Test 2 (step 3 unchanged since) | re-derived + carried |
| 07-T2 | Service class and ping-URL placeholder named | VERIFIED | `runbook:2386-2405` | re-derived |
| 07-T3 | Each environment variable has its own step | VERIFIED | Steps 4 and 5 (`:2413-2427`) | re-derived |
| 07-T4 | One home for the reasoning; the step states the values and points there (the arithmetic clause was moved within v2.4 by IN-25) | VERIFIED (remaining part) | Values at `:2391-2396`, pointer `:2397-2399`; marker phrase "maximum allowed gap" 0 times in the slice, 1 in the file | re-derived |
| 07-T5 | Template's variable listing and both "full setup" pointers name the subsection | VERIFIED | `fomo.crontab.example:20-24`, `:43-44`, `:73-75` | re-derived |
| 07-T6 | The two root-privilege steps say so (the nested `FACILITIES[...]` wording was replaced within v2.4 by 36-08) | VERIFIED (remaining part) | Step 1 (`sudo` for `/var/log/fomo`, `:2306-2310`), step 9 (`:2503-2506`). The G2 rewrite of step 1 must keep this | re-derived |
| 07-T7 | `check_heartbeat()`, its reminder and its test untouched and green | VERIFIED | `check_heartbeat` last changed c3a545f3 (2026-09-18, before 36-07's verification); test passes | re-derived |
| 07-T9 | Presence and order gate over the slice; docs parse, ruff and the module green | VERIFIED | Gate re-run (see SC5); docutils clean; pinned ruff 0.16.9 `check --no-fix` and `format --check` pass on 15 phase files | re-derived |

#### 36-08 (flat LCO_API_KEY, both-facility fold, committed fold test)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 08-T1 | Step 2 verbatim gives a Django that starts; flat `LCO_API_KEY`; no bracketed subscript | VERIFIED | `runbook:2348-2366`; 0 bracketed subscripts; carried 36-UAT round 3 Test 3 | re-derived + carried |
| 08-T2 | Step 2 says why the name is flat (`NameError`) | VERIFIED | `runbook:2353-2359` | re-derived |
| 08-T3 | Step 2 says the key reaches LCO and SOAR, matching the code | VERIFIED | `runbook:2359-2361`; `settings.py:455-465` | re-derived |
| 08-T4 | The SOAR half is proven by a test executing the real fold | VERIFIED | `TestFlatKeyReachesBothFacilities.test_flat_key_fills_lco_and_soar` | re-derived |
| 08-T5 | `SOARSettings('SOAR').get_setting('api_key')` reads the fold target, pinned by a test | VERIFIED | `TestSoarAccessorReadsFoldTarget` | re-derived |
| 08-T6 | The old instruction's failure mode is pinned by an executable test | VERIFIED | `TestFoldTailUsesStarImportIntoOwnNamespace` (the plan's literal "execute the subscript" case was replaced within v2.4 by review fix WR-30, 55a30251, as tautological; the replacement pins the star import and the absence of a bare `except`) | re-derived |
| 08-T7 | Omitting the setting is a clean no-op | VERIFIED | `TestAbsentKeyIsCleanNoop` | re-derived |
| 08-T8 | Slice gate: placeholder assignment, `NameError`, no bracketed subscript | VERIFIED | Re-run (see SC5) | re-derived |
| 08-T9 | 36-07's gate still passes after the edit | VERIFIED | Re-run at HEAD | re-derived |
| 08-T10 | No committed file gains a credential value | VERIFIED | UUID scan 0; `grep SOAR_API_KEY` finds nothing outside `.planning/` | re-derived |
| 08-T11 | The unattended path untouched by 36-08; both regression modules green | VERIFIED | Both modules green in my run | re-derived |

#### 36-09 (G-36-5 stream routing)

| # | Truth | Status | Evidence | Re-derived or carried |
|---|-------|--------|----------|-----------------------|
| 09-T1 | Each result printed once; `[WARN] watched_proposals` once in a merged destination | VERIFIED | `test_watched_proposals_warning_appears_exactly_once_in_merged_capture` | re-derived |
| 09-T2 | One stream per line by status | VERIFIED | `check_unattended.py:612-626`; `test_warning_and_passing_lines_route_to_separate_streams` | re-derived |
| 09-T3 | Stdout flushed before each stderr write | VERIFIED | `:625` | re-derived |
| 09-T4 | No escape bytes in a non-terminal sink | VERIFIED | `test_merged_capture_has_no_escape_bytes` | re-derived |
| 09-T5 | Merged-sink regression plus a multi-failure case | VERIFIED | `_run_merged()` `test_check_unattended.py:91`; `test_multiple_non_ok_results_produce_no_duplicate_lines` | re-derived |
| 09-T6 | A dedicated routing test states the contract | VERIFIED | `TestResultStreamRouting` `:519` | re-derived |
| 09-T7 | The three dual-write assertions are gone; a merged helper exists | VERIFIED | Module unchanged since the last pass except dbd58d75 (temp log) | re-derived |
| 09-T8 | Warning-presence tests use the merged capture | VERIFIED | Same | re-derived |
| 09-T9 | The runbook's step 6 states the routing, what `>` drops, and `2>&1` | VERIFIED | `runbook:2473-2487`; carried 36-UAT round 4 Test 1 (passage byte-identical since) | re-derived + carried |
| 09-T10 | The operator's step-2 wording survives as its own commit | VERIFIED | db8a1cc; wording present at `runbook:2349-2352` | re-derived |
| 09-T11 | Nothing else moves; gates, ruff and suite green | VERIFIED (at its plan's scope) | 36-07/36-08 gates re-run green; ruff clean; modules green | re-derived |

**Score:** 82/85 must-haves verified (1 superseded, listed under superseded:). Enumerated: 83 plan truths + 5 success criteria = 88. Three whole truths replaced within v2.4 are out of the count (06-T7, 07-T8, 08-T12). The one superseded entry is a split part of 03-T6, so that truth stays in the count on its remaining part. Three truths fail: SC1 (G1), and SC5 with 05-T1, which rest on the same runbook section (G2). 0 behaviour-unverified.

**Replaced within v2.4 (body notes, not supersessions):** 36-06 T7, 36-07 T8 and 36-08 T12 are truths about the text of `36-VERIFICATION.md` itself (the corrected time-to-alert in its test script, the read-through ordering, the hold release naming 36-08). That file was rewritten by the round-3 and round-4 re-verifications of this same phase, which own it (36-09 prohibition 6), and is rewritten again by this report. UAT round 3 Tests 26, 28 and 30 passed them at the time (473d2e22). This report keeps their substance: the ~35-minute figure, the read-through before the live test in the carried evidence, and no hold. Partial replacements whose rest is counted: 36-07 T4 (arithmetic clause, review fix IN-25), 36-07 T6 (nested-key wording, plan 36-08), 36-08 T6 (the literal executable case, review fix WR-30).

### Superseded

The developer agreed with this entry at the Phase 42 checkpoint 2026-12-17; it was not contested, so it does not become a gap.

| Truth | Source | Superseded by | Decided in | Replacement proved by |
|-------|--------|---------------|------------|-----------------------|
| "The discovery step sweeps every active `WatchedProposal` through `sweep_proposal()` and fails only when at least one row failed; with zero active rows it logs one INFO line and the step is healthy (D-08, D-09)." | 36-03-PLAN.md must_haves truth 6 (the clause "fails only when at least one row failed" only) | FIX-08: a failed system-link write also fails the step; a skipped link check does not. The rest is counted as verified | `.planning/REQUIREMENTS.md` FIX-08; 41.1-CONTEXT.md D-04, D-05, D-06 | 41.1-VERIFICATION.md truth 8; `test_a_failed_link_write_fails_the_step_and_is_logged_at_warning`, `test_a_skipped_link_check_is_counted_and_logged_but_does_not_fail_the_step`, `test_system_links_reach_the_log_and_the_step_summary_counts_them`, `test_dry_run_summary_says_would_link`, `test_a_failing_write_is_failed_and_never_leaks_the_message` |

Not superseding: FIX-04 relabelled `attributed_to` "Owner of discovered records" with help text (migration 0026; `TestWatchedProposalOwnerLabel`), but no Phase 36 must-have names the old label, so no truth changed. FIX-11 was parked inside 41.1 (the per-request block lookup is unchanged; outcome recorded in `.planning/REQUIREMENTS.md`), so it changes no Phase 36 truth. FIX-12 and FIX-15 added keys to a record's parameters; 36-02 prohibition 7 bound only that plan's own restructure (J4).

### What changed since the last pass

Starting from the packet's moved files (code at BASE; the last pass was at 93ef89c):

- `solsys_code/unattended.py`: quick task 260927-eqs (status codes in failure labels, `_exception_label()`; host-local banner times and duration); Phase 37 added `step_proposal_allocation` as the fifth step; 37.1-07 switched the status refresh to `FomoLCOFacility`/`FomoSOARFacility`; FIX-08 added link counts and WARNING lines to `step_discovery`; FIX-14/FIX-06 changed the sweep summary formatter. `ping_heartbeat()`, the lock and the notification logic are unchanged in effect.
- `solsys_code/management/commands/backfill_lco_observations.py`: 37.1 (FOMO's block rule, `--recheck-unscheduled`, failed-lookup markers), F1/F2 quick tasks, FIX-08 (link counts), FIX-12/FIX-15 (request site, `took_data`), ruff fixes. The watched-list sweep and its isolation are unchanged. The WR-22 line moved from 349 to 383.
- `check_unattended.py`, `notifications.py`: ruff reformat only. `test_check_unattended.py`: dbd58d75 stops the lock-held test writing into the live log.
- `models.py`, `admin.py`, migration 0026: FIX-04 label and help text (plus other phases' models). `src/fomo/settings.py`: Phase 39.1 test-only settings block and the WR-22 comment at :161-167; the fold is unchanged.
- `docs/runbooks/telescope_runs_calendar.rst`: five steps described; fresh-host steps 1 and 8 rewritten (260922-dva); step 2 path qualifier (38-07); FIX-08 wording; the `.gitignore`\ d warning fixed. `docs/conf.py:69` no longer lists `*/_version.py` (7621227b, explained at :78-82); `*/local_settings.py` still excluded.
- Notebook re-executed by 41.1-09 (43583e44) after the last backfill command change; no command change since (`git log 43583e44..HEAD -- backfill_lco_observations.py campaign_system_links.py fomo_nb_utils.py` is empty).
- New since the last pass, from live use: the three stalls of G1.
- Between the 14:02Z run and this finalise: no commit outside `.planning/` (HEAD still `c587b050`); the fingerprint re-run over the same 30 files gives the same digest.

### Requirements Coverage

Against `.planning/milestones/v2.4-REQUIREMENTS.md` (all four read Complete there).

| Requirement | Source plans | Description | Status | Evidence |
|-------------|--------------|-------------|--------|----------|
| SCHED-08 | 36-01, 36-03, 36-04, 36-05, 36-09 | Sweep, discovery and reconciler on a documented cron + `flock -n` schedule, no operator action, no overlap | **BLOCKED in part (G1, G2)** | Overlap guarantee and schedule hold in code; untimed portal calls stop the schedule in live use until the process is killed (G1); the documentation of the schedule's setup fails its first step in the developer's read (G2) |
| SCHED-09 | 36-01, 36-03, 36-04, 36-06, 36-07 | Two independent failure layers: email and a dead-man heartbeat | SATISFIED | SC3 evidence; live dead-man re-proof carried (36-UAT round 3 Test 4); alerting in all three stalls confirmed (human item 1, Phase 42 checkpoint 2026-12-17) |
| SCHED-10 | 36-01, 36-03, 36-04, 36-08, 36-09 | No credential value in any log line or notification on the unattended path | SATISFIED (WR-22 override) | SC4 evidence |
| DISCOVER-01 | 36-02, 36-03, 36-05 | Admin-editable watched list replaces per-invocation arguments | SATISFIED | SC2 evidence |

No orphaned requirement: v2.4-REQUIREMENTS.md maps exactly these four ids to Phase 36 (lines 132-135), each claimed by at least one plan.

### Prohibitions

All Phase 36 prohibitions are judgment-tier (`verification: flagged-unverified`), 52 in all (36-01: 8, 36-02: 7, 36-03: 6, 36-04: 4, 36-05: 5, 36-06: 4, 36-07: 5, 36-08: 7, 36-09: 6). I re-assessed every one at HEAD; all read as upheld. The previous report carried only 36-09's six as open; the developer confirmed them (UAT round 4 Test 2) and they are carried. Six others had their code changed after the UAT that covered them, so they were flagged again (J1-J6, human item 3). The verdicts were the verifier's and not authoritative until the developer passed human item 3 at the Phase 42 checkpoint 2026-12-17: all six confirmed. Each is now VERIFIED citing that checkpoint. The rest bound only their own plan's edits and those edits are unchanged.

| # | Prohibition | Verdict | Evidence | Flag |
|---|-------------|---------|----------|------|
| J1 | 36-01 P1 / 36-03 P6: no credential value in any log line, email or stdout/stderr; no runtime redaction filter | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld (with the WR-22 override for two DEBUG sites) | New exception-handling lines since the UAT (`_exception_label()`, FIX-08 link lines, `proposal_allocation` summary) write a class name and at most an integer status code; `LOGGING` has no filter (`settings.py:168-177`); `TestCredentialHygiene` and `test_summary_leaks_no_api_key_or_response_body` pass | confirmed |
| J2 | 36-01 P2: a caught `requests`/portal/`send_mail()` exception contributes its class name only | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld except the two accepted DEBUG sites | Every site listed under SC4; `observation_projector.py:739-741` is FOMO's own code (no portal call in that try) | confirmed |
| J3 | 36-03 P2: TOM's failure message half never reaches any output | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld | `unattended.py:294-304` discards `_message` before string building; the label adds only `response.status_code` as an int (`:250-257`) | confirmed |
| J4 | 36-02 P7: the wire format each RequestGroup produces must not change through the restructure | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld for 36-02's restructure; later deliberate changes are outside it | Parameters have since gained keys by 37.1-08 (block rule), FIX-12 (`request_site`) and FIX-15 (`took_data`), each its own decision with its own tests | confirmed |
| J5 | 36-03 P3: one fresh facility instance per facility per call | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld | `FomoLCOFacility()` and `FomoSOARFacility()` built inside `step_status_refresh()` per tick (`:349-350`); discovery builds its own (`backfill_lco_observations.py:743`); `test_calls_both_facilities_with_fresh_instances` | confirmed |
| J6 | 36-03 P4: the runner never parses `failed: N` from captured text | VERIFIED (Phase 42 checkpoint 2026-12-17): Upheld | Discovery reads `(rows_swept, failed_count, failed_codes)` and a `LinkCounts` object passed by keyword (`:476-479`); captured text is only logged | confirmed |
| P36-09 x6 | Plan 36-09's six | Satisfied (carried) | Confirmed by the developer, 36-UAT round 4 Test 2; paths unchanged in effect (see `prohibitions_flagged`) | confirmed |
| others | 36-01 P3-P8, 36-02 P1-P6, 36-03 P1/P5, 36-04 P1-P4, 36-05 P1-P5, 36-06 P1-P4, 36-07 P1-P5, 36-08 P1-P7 | Upheld | No subprocess or `call_command` in `unattended.py`; no Celery/huey/APScheduler anywhere; `test_ping_failure_never_fails_the_tick`; template and live crontab carry no credential; `send_mail` only in `notifications.py`; `--proposal` override needs no watched row; `test_command_writes_nothing`; notebook mocks the portal and runs on a fresh scratch database; UUID scan 0; grace ~20 min; marker phrase absent from the slice; no `SOAR_API_KEY`; no `Target` fixture uses `SiderealTargetFactory` in the phase's test modules | not re-flagged |

### Human Verification

All three items were answered at the Phase 42 checkpoint 2026-12-17; none is left open.

**1. Did the heartbeat alert during the three stalls? VERIFIED (Phase 42 checkpoint 2026-12-17)**
Asked: whether the external check alerted during 2026-10-10T07:15Z to 10-14T15:18Z, 2026-10-16T06:15Z to 11-02T17:15Z, and 2026-12-16T12:15Z to 16:45Z; whether the check is still set to Period 15 min with Grace about 20 min and a working notification channel; and how the 2026-12-16 12:15 tick ended.
Answer: pass. At the developer's request the orchestrating session read the Healthchecks.io emails in the developer's inbox (I did not read them and made no heartbeat call, D-08). For each stall a DOWN email "success signal did not arrive on time, grace time passed" arrived 20 minutes after the stalled tick's start ping: 2026-10-10T07:35:08Z, 2026-10-16T06:35:09Z and 2026-12-16T12:35:06Z. UP emails followed at 2026-10-14T19:25:55Z ("downtime lasted 4 days, 11 hours"), 2026-11-02T17:22:55Z ("17 days, 10 hours") and 2026-12-16T16:47:02Z ("4 hours, 11 minutes"). The 2026-12-16 DOWN email states Period 15 minutes and last ping type Start, 20 minutes before, which matches the runbook's values and shows the channel works. The developer rebooted the host for a security kernel update, which ended the third stall; `uptime -s` reads 2026-12-16 08:32:20 local (16:32:20Z), 13 minutes before the 16:45Z tick. So 36-UAT round 3 Test 4 stands, SC3 and 06-T1 hold in live use, and the October "went unnoticed for four days" was an alert that arrived but was not acted on, not a silent check. G1 stays a gap: the alert fires, but nothing in FOMO ends the stuck tick.

**2. Read the rewritten fresh-host steps 1 and 8. FAILED on step 1 (Phase 42 checkpoint 2026-12-17) -- now gap G2**
Asked: read `runbook:2253-2346` and `2490-2502` as a fresh-host operator.
Answer: step 8 (`2490-2502`) is fine. Step 1 fails: in the developer's words, "step 1. is incredibly wordy and verbose, it's taking 100 lines to basically say `mkdir -p <someplace that doesn't get wiped on reboot>`. It's a run*book* not run-war-and-peace... I think it should be rewritten to be much shorter, maybe 10 lines max, otherwise anyone trying to follow it is going to lose the will to live and quit at the first hurdle before trying to install it". Disposition: fix-now -- "42.1 is editing the runbook anyway". SC5 and 05-T1 are FAILED (partial) under G2.

**3. Confirm prohibition verdicts J1-J6. VERIFIED (Phase 42 checkpoint 2026-12-17)**
Answer: pass. All six confirmed Upheld, J4 as bounded to 36-02's own restructure (table above).

### Gaps

**G1 -- SC 1, the schedule stops when a portal read stalls. Developer decision (Phase 42 checkpoint 2026-12-17): fix-now -- "3 failures is at least 1 too many".** Three call sites on the unattended path make a portal request with no timeout: `backfill_lco_observations.py:101` and `observation_blocks.py:268` and `:275`. TOM's `make_request` (`tom_observations/facilities/ocs.py:180-187`) adds none, and `requests` has no default. A server that accepts the connection and never answers therefore holds the tick, and with it the cron `flock`, until the process is killed. Every later tick only logs `run_unattended skipped: lock held`. The overlap guard is working as designed, so a single stuck read becomes a stopped schedule. The surviving log shows the 2026-12-16T12:15:03Z tick stuck after `project_sweep` (in discovery, whose calls are the untimed ones), 17 skips, and no END line before the next START at 16:45:05Z; the developer's reboot at 16:32:20Z ended it. The 41.1-01 summary and 34-VERIFICATION.md advisory 4 record two earlier stalls of about 4 days 8 hours and about 17 days. The heartbeat alerted in all three (human item 1). The runbook's stuck-tick entry tells the operator to "investigate" but not that such a tick never ends by itself. What would close it: a finite timeout on each of those calls (as `calendar_utils.py:360` and `proposal_allocation.py:184` already do), a regression test asserting it, and the runbook wording. This cannot be deferred: no later v2.4 phase delivered it, and v2.5 phases are not successors (brief section 3).

The packet's lead about whether a lock-held skip pings the heartbeat: it does not, by design (`unattended.py:1071-1080`; the cron guard only appends a line). That is correct for a dead-man check, which alerts on the absence of pings, and the checkpoint answer to human item 1 confirms it alerted.

**G2 -- SC 5 and 36-05 truth 1, fresh-host step 1 is too long to follow. Developer decision (Phase 42 checkpoint 2026-12-17): fix-now -- "42.1 is editing the runbook anyway".** Step 1 of "Setting it up on a fresh host" (`docs/runbooks/telescope_runs_calendar.rst:2253-2346`, 94 lines at HEAD `c587b050`) failed the developer's read as a fresh-host operator: it takes about 100 lines to say "make a directory that is not cleared on reboot", and an operator is likely to give up at the first step, so the section does not let an operator set up the schedule as SC 5 requires. Its facts match the code, and steps 2-9 hold (step 8 passed the same read). What would close it: step 1 rewritten to about 10 lines (a durable directory owned by the cron account, `FOMO_LOCK_DIR` and `FOMO_STATE_DIR` pointed at it, `/var/log/fomo` created with `sudo`), with the longer reasoning moved out of the numbered step or dropped. The rewrite must keep the root-privilege note (07-T6), keep step 8's reference to step 1 accurate, and keep the 36-07 and 36-08 runbook gates passing. The runbook is this phase's paired doc for `unattended.py` and `check_unattended.py` (CLAUDE.md), so the edit is in scope for the same fix phase as G1's runbook wording.

The `disposition`, `disposition_reason`, `decided_at` and `fix_id` keys for both gaps are added by the Phase 42 continuation once the fix ids exist, not by this report (as for Phase 34).

### Commands run

| What | Command | Result |
|------|---------|--------|
| Targeted tests (D-09), 2026-12-17T13:56:43Z | `python manage.py test solsys_code.tests.test_unattended solsys_code.tests.test_check_unattended solsys_code.tests.test_backfill_lco_observations solsys_code.tests.test_watched_proposal solsys_code.tests.test_admin solsys_code.tests.test_settings_api_key_fold solsys_code.tests.test_campaign_submission solsys_code.tests.test_pre_executed_notebooks --parallel` | `Ran 477 tests in 2.857s`, `OK`; working tree unchanged; no line added to the live log (0 `lock held` lines in today's log afterwards) |
| Lint (read-only) | pinned pre-commit ruff 0.16.9 binary: `ruff check --no-fix` and `ruff format --check` on 15 phase files | `All checks passed!`; `15 files already formatted` |
| Runbook structure (read-only) | `docutils.core.publish_doctree` on the whole page, `report_level=2`, from the scratch directory | 14 messages, all Sphinx-only roles/directives; 0 others |
| Runbook gates | awk slice of "Setting it up on a fresh host" at HEAD and at 7d1d1ea1; token, order and subscript greps; `diff` of the two slices | see SC5; steps 1, 2 (path only) and 8 changed |
| Credential scan | `grep -ciE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-'` over the runbook, both deploy files, settings, `check_unattended.py`, `unattended.py`, the notebook | 0 each |
| Notebook JSON (read-only, D-07) | `python3 -I` read of `backfill_lco_observations_demo.ipynb` | 32 code cells, exec 1..32, 0 errors, `Resolved database: ...fomo-notebook-db-... (fresh scratch database, migrated from empty)` |
| Live log (read-only) | `python3 -I` scan of `/var/log/fomo/unattended.log` and `unattended.log-*` (START/END/skip lines and step names only) | 1,348 START, 1,345 END, 20 cron skips, 2 exit=1 (2026-12-03T08:00:08Z onward) |
| Crontab (read-only, D-06) | `crontab -l`, ping URLs redacted in the read | FOMO line present, unchanged; see advisory 1 |
| local_settings names (read-only) | `python3 -I` with `ast`: module-level assignment names, and whether `FOMO_HEARTBEAT_URL` is a non-empty string constant | names only (incl. `FOMO_HEARTBEAT_URL`, `FOMO_LOCK_DIR`, `FOMO_STATE_DIR`, `LCO_API_KEY`; no `LOGGING`); heartbeat URL set; no value read into output |
| TOM library (read-only) | `grep` of `tom_observations/facilities/ocs.py`, `lco.py`, `soar.py`, `facility.py` for `make_request` and `timeout` | `make_request` at ocs.py:180-187 adds no timeout; the word does not occur in those files |
| Fingerprint (14:02Z run) | `gsd_run query verification.fingerprint <archived dir> <30 files>` | exit 0, v3 digest above |
| Finalise: HEAD and tree (read-only), 2026-12-17T21:46:59Z | `git rev-parse --short HEAD`; `git status --short` | `c587b050`; only `.planning/` paths and the two allowed untracked JSON files changed |
| Finalise: runbook slice (read-only) | `awk` print of `docs/runbooks/telescope_runs_calendar.rst` lines 2248-2256, 2340-2350, 2488-2504 | step 1 spans 2253-2346 (94 lines); step 8 spans 2490-2502 |
| Finalise: host boot time (read-only) | `uptime -s` | `2026-12-16 08:32:20` local (16:32:20Z) |
| Finalise: fingerprint re-run, 2026-12-17T21:47Z | `gsd_run query verification.fingerprint .planning/milestones/v2.4-phases/36-unattended-operation <the same 30 files>` | exit 0; `covered_files` and `covered_digest` copied verbatim; digest unchanged (`v3:sha256:699561e1...cb24`) |
| Finalise: Healthchecks.io emails | read by the orchestrating session from the developer's inbox at the developer's request, not by me | DOWN/UP times quoted under human item 1 |
| Report checks (finalise) | `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 36 pre V3 V5 V6` | see the return summary; `V4 36 post` would fail only on the two gaps' missing `disposition`, `disposition_reason`, `decided_at` and `fix_id`, which the Phase 42 continuation adds |
| Database snapshots | none | no truth needed a database read |
| Portal GETs (D-08) | none | 0 of 5 used |
| Management commands other than `test` | none | -- |

---

_Verified: 2026-12-17T21:47:36Z (finalised after the Phase 42 checkpoint 2026-12-17; findings from 2026-12-17T14:02:00Z) at `c587b050` (code at BASE `1003b8d3`)_
_Verifier: Claude (gsd-verifier), Phase 42 fresh re-verification_
