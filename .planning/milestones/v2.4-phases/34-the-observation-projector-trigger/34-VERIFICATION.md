---
phase: 34-the-observation-projector-trigger
verified: 2026-12-16T23:18:54Z
status: gaps_found
score: "91/94 must-haves verified (12 superseded, listed under superseded: -- 3 whole truths out of the count and 9 split parts; 1 deferred to Phase 37 out of the count; 2 failed in gap G-34-R1, recorded by the developer; 1 human, SC4a, left open at the Phase 42 checkpoint 2026-12-16; score rule confirmed at that checkpoint)"
covered_files: [".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-01-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-01-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-02-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-02-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-03-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-03-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-04-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-04-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-05-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-05-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-06-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-06-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-07-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-07-SUMMARY.md", "docs/notebooks.rst", "docs/notebooks/fomo_nb_utils.py", "docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb", "docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb", "docs/notebooks/pre_executed/project_observation_calendar_demo.sched06-baseline.json", "docs/notebooks/pre_executed/sync_gemini_observation_calendar_demo.ipynb", "docs/runbooks/telescope_runs_calendar.rst", "solsys_code/allocation_projector.py", "solsys_code/apps.py", "solsys_code/calendar_utils.py", "solsys_code/campaign_attribution.py", "solsys_code/management/commands/backfill_lco_observations.py", "solsys_code/management/commands/project_observation_calendar.py", "solsys_code/management/commands/sync_gemini_observation_calendar.py", "solsys_code/models.py", "solsys_code/observation_blocks.py", "solsys_code/observation_projector.py", "solsys_code/status_vocabulary.py", "solsys_code/templatetags/calendar_display_extras.py", "solsys_code/tests/test_calendar_display_extras.py", "solsys_code/tests/test_calendar_template.py", "solsys_code/tests/test_calendar_utils.py", "solsys_code/tests/test_campaign_attribution.py", "solsys_code/tests/test_observation_projector.py", "solsys_code/tests/test_observation_projector_signals.py", "solsys_code/tests/test_pre_executed_notebooks.py", "solsys_code/tests/test_project_observation_calendar.py", "solsys_code/tests/test_projector_demo_notebook.py", "solsys_code/tests/test_status_vocabulary.py", "solsys_code/unattended.py", "src/templates/tom_calendar/partials/calendar.html", "src/templates/tom_calendar/partials/event_form.html"]
covered_digest: "v3:sha256:3a1d8cc2973f612d2260e5c3ba6fefeafa840f355349d44b61e6976f4f037c6f"
behavior_unverified: 0
overrides_applied: 0
overrides: []
re_verification:
  previous_status: passed
  previous_score: 14/14 must-haves verified
  previous_verified: 2026-09-15T02:14:56Z
  trigger: "Phase 42 re-verification against v2.5 HEAD 1003b8d3 (BASE 1003b8d301535f510f8095277fd9b395cc493486; run at HEAD 643ba5c4, whose code equals BASE -- every commit after BASE touches only .planning/). Fresh mode per 42-VERIFIER-BRIEF.md section 2: the must-haves are the seven plans' must_haves plus the five roadmap success criteria, not the old 14-truth list."
  gaps_closed: []
  gaps_remaining: []
  regressions:
    - "34-04 truth 6 and 34-07 truth 4 (the notebook's SCHED-06 section and its prose) no longer hold: plan 37.1-06 (753b647e) rewrote the section to say the committed baseline JSON is the evidence of SCHED-06's 2026-09-12 closure, but the JSON at HEAD is plan 35-11's 2026-09-15 recapture, which does not hold the two records whose narrowing closed SCHED-06 (gap G-34-R1)"
  history:
    - "initial (6a5aac85, verified 2026-09-11T05:33:49Z): human_needed 11/14"
    - "round 1 after G-34-2 closure (8b74cb6d, 2026-09-11T23:05:00Z): gaps_found 11/14 (notebook takeover evidence)"
    - "round 2 after G-34-3 closure (84e89362, 2026-09-12T00:20:00Z): human_needed 12/14"
    - "UAT close-out (4884f026, 2026-09-12T00:20:00Z): passed 14/14"
    - "round 3 against Phase 35 drift (0793233a, 2026-09-14T22:39:20Z): human_needed 14/14 (F-34-1)"
    - "round 4 (53315f63, 2026-09-15T00:35:15Z): passed 14/14 (F-34-1 closed)"
    - "round 5 (588cf22b, 2026-09-15T01:56:16Z): passed 14/14"
    - "round 6 (e903b6b7, 2026-09-15T02:14:56Z): passed 14/14 (PROJ-04 traceability orphan closed)"
    - "Phase 42 fresh re-verification (HEAD 643ba5c4, code at BASE 1003b8d3, 2026-10-16T16:05:00Z): gaps_found 91/94, 12 superseded entries, 1 deferred"
    - "Phase 42 continuation after the 2026-12-16 checkpoint question on human item 1 (HEAD 643ba5c4, code still at BASE 1003b8d3, 2026-12-16T22:05:00Z): gaps_found 91/94 unchanged; human item 1 re-evidenced from new stamped snapshots, the runner log and one portal GET; advisory 4 restated"
    - "Phase 42 finalise after the Phase 42 checkpoint 2026-12-16 (this report, HEAD 643ba5c4, code still at BASE 1003b8d3, 2026-12-16T23:18:54Z): gaps_found 91/94; score rule confirmed; superseded entries 1-12 agreed; gap G-34-R1 recorded; human item 2 passed (all 15 prohibition verdicts confirmed, the Phase 35 D-11 sun_event() extension accepted); human item 1 left open (forward watch); nothing else re-verified; fingerprint re-run, digest unchanged"
gaps:
  - truth: "34-04-PLAN.md truth 6: 'The notebook carries a SCHED-06 baseline section: a committed snapshot of each pending KEY2026B-004 record's status, schedule fields and event span/title, with the instruction that only TOM's own updatestatus is run between the baseline and the re-execution (D-20).' together with the part of 34-07-PLAN.md truth 4 that v2.5 did not change: 'The notebook's own prose matches its own output'."
    status: partial
    reason: "The SCHED-06 section still prints a committed snapshot with each record's status, schedule fields and event span/title, but (a) the D-20 instruction is gone and (b) the notebook's prose names the committed JSON as the evidence of SCHED-06's 2026-09-12 closure, which its own output contradicts. Cell 6a9bd576 (ipynb line 1859) says the baseline JSON 'is that evidence'; the closing table cell 35debc54 (ipynb line 1950) says 'the committed baseline JSON is the evidence'; cell 250b5d0b prints captured_at='2026-09-15T15:04:51.716779+00:00' and 50 records (12 placed, 38 queued). The JSON at HEAD is plan 35-11's recapture (5eb27183, 2026-09-15): 50 records, and neither 4378046 nor 4378332, the two records whose narrowing closed SCHED-06 (34-UAT.md test 3). The evidence of that closure is the 34-04 capture (a87f5f85: captured_at 2026-09-11T04:44:59Z, 74 records, both present), which now exists only in git history. The prose was written by plan 37.1-06 (753b647e, 2026-10-03), a v2.4 change; no FIX, v2.5 D-nn or recorded approval covers it, so under D-02 it is a gap."
    artifacts:
      - path: "docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb"
        issue: "cells 789421ef, 6a9bd576 and 35debc54 call the committed baseline JSON the SCHED-06 closure evidence; cell 250b5d0b's own output (captured_at 2026-09-15, 50 records) shows it postdates the closure and lacks the two narrowed records"
      - path: "docs/notebooks/pre_executed/project_observation_calendar_demo.sched06-baseline.json"
        issue: "captured_at 2026-09-15T15:04:51Z, record_count 50; keys 4378046 and 4378332 absent (python3 -I json read at HEAD); last commit 5eb27183 (35-11)"
    missing:
      - "Say in the SCHED-06 prose and the closing table that the committed JSON is the 2026-09-15 snapshot of the records still pending then, and that the closure evidence is the 2026-09-11T04:44:59Z capture in git history (a87f5f85) plus 34-UAT.md test 3; or restore that capture as a second, read-only file. Re-execute the notebook under the CLAUDE.md paired-docs rule"
      - "Either restore a one-line note on how a future re-check would be run (the D-20 rule, now that the unattended runner does the status refresh and the sweep every tick), or record that the instruction was retired when SCHED-06 closed"
    proposed_disposition: record
    proposed_reason: "Wording in a demo notebook, not wrong behaviour: the projector and sweep are correct, and no operator decision in live use is known to have rested on the misattribution. Phase 41 D-01 reserves fix-now for wrong behaviour or wording that already misled the operator."
    disposition: recorded
    disposition_reason: "wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it"
    decided_at: "2026-12-16T23:16:58Z"
superseded:
  - truth: "Every LCO/SOAR `ObservationRecord` has exactly one calendar event, keyed by its facility observation URL, spanning the request window while queued, the placed block once scheduled, and the observed block once observed -- proven across all 146 real `KEY2026B-004` records; a terminal-negative record (expired / cancelled / failure limit) keeps a visibly marked event on its window night instead of vanishing"
    source: "v2.4-ROADMAP.md Phase 34 SC 1 (the part for a CANCELED record with no stored block only)"
    superseded_by: "FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md): a CANCELED record with no stored block is stage cancelled-unplaced and has no event; a staff-confirmed one is kept and re-marked [C] (GC-02)"
    decided_in: ".planning/REQUIREMENTS.md FIX-14; .planning/debug/cancelled-cadence-and-expired-record-events.md approval block (approved_at: 2026-10-13T04:21:50Z)"
    replacement_proved_by: "41.1-VERIFICATION.md truth 14 (FIX-14); test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event, test_canceled_holding_a_block_spans_the_block_and_titles_c, test_a_staff_confirmed_event_is_kept_with_its_staff_fields_and_re_marked, test_a_staff_confirmed_event_is_kept_counted_and_re_marked_only_by_the_real_sweep"
    counted_against_score: false
  - truth: "Saving an LCO or SOAR ObservationRecord creates or updates exactly one CalendarEvent whose url equals `facility.get_observation_url(record.observation_id)`, with no operator command (PROJ-01, TRIG-01, D-16)."
    source: "34-01-PLAN.md must_haves truth 1 (the part for a CANCELED record with no stored block only)"
    superseded_by: "FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md): saving such a record removes its event instead of creating or updating one"
    decided_in: ".planning/REQUIREMENTS.md FIX-14; .planning/debug/cancelled-cadence-and-expired-record-events.md approval block (approved_at: 2026-10-13T04:21:50Z)"
    replacement_proved_by: "41.1-VERIFICATION.md truth 14 (FIX-14); test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event"
    counted_against_score: false
  - truth: "A record in a facility failure state keeps its full submitted window and a visible marker — `[X]` WINDOW_EXPIRED, `[C]` CANCELED, `[F]` FAILURE_LIMIT_REACHED and NOT_ATTEMPTED — never a dropped or unmarked event (PROJ-03, D-02, D-11)."
    source: "34-01-PLAN.md must_haves truth 3 (the CANCELED-with-no-stored-block case only)"
    superseded_by: "FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md): the one narrow exception to the marked-never-dropped rule; a CANCELED record that holds a block keeps [C] over the block"
    decided_in: ".planning/REQUIREMENTS.md FIX-14; .planning/debug/cancelled-cadence-and-expired-record-events.md notes_cancelled_cadence and approval block (approved_at: 2026-10-13T04:21:50Z)"
    replacement_proved_by: "41.1-VERIFICATION.md truth 14 (FIX-14); test_canceled_holding_a_block_spans_the_block_and_titles_c, test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event"
    counted_against_score: false
  - truth: "A record in a facility failure state keeps its full submitted window and a visible marker — `[X]` WINDOW_EXPIRED, `[C]` CANCELED, `[F]` FAILURE_LIMIT_REACHED and NOT_ATTEMPTED — never a dropped or unmarked event (PROJ-03, D-02, D-11)."
    source: "34-01-PLAN.md must_haves truth 3 (the marker of a WINDOW_EXPIRED record whose parameters['took_data'] is true only)"
    superseded_by: "FIX-15 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md disposition_backlog_999_1): such a record reads [o] Part observed instead of [X]"
    decided_in: ".planning/REQUIREMENTS.md FIX-15; 41-CONTEXT.md D-09; .planning/debug/cancelled-cadence-and-expired-record-events.md approval block (approved_at: 2026-10-13T04:21:50Z)"
    replacement_proved_by: "41.1-VERIFICATION.md truth 15 (FIX-15); test_an_expired_request_whose_block_took_data_reads_part_observed_after_one_sweep, test_a_second_sweep_makes_no_lookup_and_leaves_the_record_unchanged"
    counted_against_score: false
  - truth: "A failed or unmapped lookup leaves the coarse aperture token in place, is counted as `site_lookup_failed`, and is retried on the next sweep — one bucket for both outcomes (D-08)."
    source: "34-02-PLAN.md must_haves truth 11 (the words 'coarse aperture token' only)"
    superseded_by: "FIX-12: before an observed site is stored the token is the request's restricted site (LSC-1m0) or LCO-<class>, not the bare aperture class"
    decided_in: ".planning/REQUIREMENTS.md FIX-12; 41.1-CONTEXT.md D-11"
    replacement_proved_by: "41.1-VERIFICATION.md truth 12 (FIX-12); test_fix12_request_tokens_get_palette_colours, test_observed_stage_with_no_stored_site_keeps_request_token"
    counted_against_score: false
  - truth: "A successful-terminal record whose lookup has not succeeded yet keeps the coarse token under its `[O]` marker (D-07)."
    source: "34-02-PLAN.md must_haves truth 13 (the word 'coarse' only)"
    superseded_by: "FIX-12: the token kept under [O] is the request token (restricted site or LCO-<class>)"
    decided_in: ".planning/REQUIREMENTS.md FIX-12; 41.1-CONTEXT.md D-11"
    replacement_proved_by: "41.1-VERIFICATION.md truth 12 (FIX-12); test_fix12_request_tokens_get_palette_colours, test_an_unrestricted_queued_request_is_titled_lco_and_its_class"
    counted_against_score: false
  - truth: "The notebook shows the first sweep taking over the legacy URL-keyed events in place: every event's url, title, start, end and companion-row links snapshotted before and after, with no migration script involved (D-19)."
    source: "34-04-PLAN.md must_haves truth 2 (the words 'shows the first sweep taking over' only)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05): the notebook runs only on a read-only snapshot of the developer database, which was taken over on 2026-09-14, so a re-execution can no longer show a takeover; first made so in v2.4 by plan 37.1-06 (UAT gap G-37.1-3, confirmed in 37.1-UAT.md test 4)"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left, test_notebook_names_which_database_the_run_used (solsys_code.tests.test_projector_demo_notebook); test_pre_executed_notebooks green in 42-BASELINE.md"
    counted_against_score: false
  - truth: "The notebook's first and second sweep summary lines are printed together and differ — the first carries non-zero `created`/`updated` and `site_lookups`, the second zeros — so an all-unchanged second run reads as convergence rather than as silence (TRIG-03, D-08, D-17)."
    source: "34-04-PLAN.md must_haves truth 5 (the words 'and differ -- the first carries non-zero created/updated and site_lookups' only)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05): on an already-converged snapshot both sweeps report zero work and the cells say so"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left, test_second_sweep_reports_zero_per_facility_segment (solsys_code.tests.test_projector_demo_notebook)"
    counted_against_score: false
  - truth: "The committed `project_observation_calendar_demo.ipynb` shows a takeover that actually took something over: the takeover-diff cell (id `05528b38`) reports a non-zero re-titled count and lists at least one before -> after title pair (G-34-3, D-19, PROJ-05)."
    source: "34-07-PLAN.md must_haves truth 1 (whole truth)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05): snapshot-only execution of an already-converged database; cell 05528b38 now prints '0 of 399 ... re-titled' and the nothing-left-to-take-over line"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left passes on the committed notebook and fails on a copy with cell 05528b38 emptied (this report, Commands run)"
    counted_against_score: false
  - truth: "The committed notebook's first and second sweep summary lines differ: the first carries a non-zero created+updated total for at least one facility and the second is all zeros for every facility segment (G-34-3, TRIG-03, D-08)."
    source: "34-07-PLAN.md must_haves truth 2 (whole truth; the all-zero second sweep still holds and is checked under 34-04 truth 5)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05)"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_second_sweep_reports_zero_per_facility_segment, test_takeover_cells_show_real_work_or_say_nothing_was_left"
    counted_against_score: false
  - truth: "A scratch-routed re-execution that takes nothing over fails loudly instead of committing empty evidence: the takeover-diff cell (id `05528b38`) and the second-sweep cell (id `556d2a9f`) each raise when the notebook is routed to a copy and the first sweep did no work (G-34-3)."
    source: "34-07-PLAN.md must_haves truth 3 (whole truth)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05): every run is routed to a copy, so the cells print a nothing-left statement instead of raising; silence is still refused by the repo guard"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left (fails on an emptied copy, this report)"
    counted_against_score: false
  - truth: "The notebook's own prose matches its own output: the takeover framing cell (id `8eeddc83`) quotes this run's observed re-titled pair instead of an expectation its output falsifies, and the closing table cell (id `35debc54`) carries this run's numbers in its PROJ-05 and TRIG-03 evidence entries (G-34-3, ANNOT-03)."
    source: "34-07-PLAN.md must_haves truth 4 (the words 'quotes this run's observed re-titled pair' only; the rest is counted and fails, gap G-34-R1)"
    superseded_by: "Phase 40 CONTEXT D-03 and D-04 (WARN-05): with no takeover there is no re-titled pair to quote; cell 8eeddc83 says the converged copy has nothing to take over"
    decided_in: ".planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md D-03, D-04; .planning/REQUIREMENTS.md WARN-05"
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left"
    counted_against_score: false
deferred:
  - truth: "34-03-PLAN.md truth 2: 'The reconciler's `[CANCELLED]` / `[WEATHERED]` and the classical `[EXPIRED]` / `[FAILED]` prefixes keep matching exactly as before -- no existing ring is lost when the new tokens are added (D-02).'"
    addressed_in: "Phase 37"
    evidence: "v2.4-ROADMAP.md line 211 (Phase 34 scope note): 'Title prefixes ship provisionally here ...; Phase 37 owns the final vocabulary.' At HEAD Phase 37 Plan 07 retired the bracket-word prefixes (solsys_code/status_vocabulary.py:170-178); the reconciler and classical producers now write [C]/[W]/[X]/[F], which keep the terminal ring (test_all_pre_existing_bracket_word_assertions_still_hold, test_cancelled_returns_terminal_box_shadow, test_weathered_returns_terminal_box_shadow); 0 of 453 events carry a bracket-word title (snapshot 2026-10-16T15:57:31Z). Not counted in the score."
advisory:
  - finding: "Re-derived from the old advisory 1: PROJ-06's tested contract is the marker and the telescope token both inside title[:16], not a 16-character title. Every one of the 401 facility-URL events meets it (snapshot 2026-10-16T15:49:15Z); the longest such title is 38 characters; the longest marker plus token is 11 characters ('[O] CPT-1m0', '[o] LCO-1m0', '[C] TFN-0m4' in the scratch probe)."
    category: other
    reason: "Restated with HEAD numbers so a later MAX(LENGTH(title)) is not read as a PROJ-06 regression."
    evidence_status: "re-derived at HEAD (snapshot plus probe test_width_of_every_token_form_in_title_head)"
  - finding: "docs/runbooks/telescope_runs_calendar.rst:165-166 still lists 'a marked event on the original window if the record expires, is cancelled, or fails' as a stage of the narrowing. Since FIX-14 a request cancelled with no block has no event, and a cancelled request with a block is drawn over the block. The [C] marker row (line 271 onward) is correct."
    category: other
    reason: "A residue of FIX-14's paired runbook update, outside Phase 34's own must-haves (34-04 truth 9 still holds). Fix with the next runbook edit."
    evidence_status: "file:line read at HEAD"
  - finding: "docs/runbooks/telescope_runs_calendar.rst:3388-3392 (troubleshooting) says a record whose observed-telescope lookup has not succeeded 'keeps its coarse aperture-class label'. Since FIX-12 it keeps its request token (LCO-1m0 or the restricted site)."
    category: other
    reason: "A residue of FIX-12's paired docs; 34-04 truth 14 (troubleshooting names unprojectable and site_lookup_failed, no [UNVERIFIED]) still holds."
    evidence_status: "file:line read at HEAD"
  - finding: "Restated 2026-12-16. The 2026-10-16 stall (a tick that started 2026-10-16T06:15:07Z and held the lock) has passed: no record was written between 2026-10-16T03:30:21Z and 2026-11-02T17:15:06Z, when one catch-up tick wrote 62 of the records that were pending at 2026-10-16 (17:15-17:18; snapshots 2026-12-16T22:00:19Z and 2026-12-16T22:00:35Z) and discovery then created 121 new ones from 17:19 (snapshot 2026-12-16T22:00:19Z; first creation 2026-11-02T17:19:28Z, snapshot 2026-12-16T21:57:28Z). What ended the stall is not recorded: logs before 2026-12-02 have rotated away. The runner has ticked since. In the log span 2026-12-02T08:00:09Z to 2026-12-16T21:45:02Z (/var/log/fomo/unattended.log and its rotated copies): 1,379 START lines and 1,376 END lines; 21 'lock held' skips; 2 exit=1 ticks (2026-12-03T09:15Z, status_refresh failed on one record, 'no exception on re-check'; 2026-12-04T16:30Z, proposal_allocation ReadTimeout). The same kind of stall recurred, shorter: the 2026-12-16T12:15:03Z tick printed its status_refresh and project_sweep lines, then no discovery line and no END line, and held the lock until the next tick at 16:45:05Z (17 of the 21 skips). Two other ticks (2026-12-07T17:30Z, 2026-12-09T16:15Z) printed START and nothing else. I changed nothing (D-06)."
    category: other
    reason: "Operations and Phase 36 scope, not a Phase 34 must-have. It matters to human item 1: while a tick holds the lock, nothing refreshes, and a record placed and observed during a stall jumps from [Q] straight to [O] (the 2026-11-02 catch-up did that for 62 records)."
    evidence_status: "log read 2026-12-16T21:5xZ (parsed by tick with a scratch script); snapshots 2026-12-16T21:57:28Z and 2026-12-16T22:00:35Z; ps shows no run_unattended process at 2026-12-16T21:55Z"
  - finding: "34-01 truths 12 and 18 say the receiver 'returns immediately' for a non-LCO/SOAR record and that such a save 'writes no calendar event at all'. Since Phase 35 (35-CONTEXT.md D-11; 35-REVIEW WR-01, NF-04) the receiver goes on to re-project every linked CampaignRun for any facility, so a Gemini record linked to a run can retire or restore that run's ALLOC nights. An unlinked Gemini save writes no event (probe test_an_unlinked_gemini_save_writes_no_calendar_event), and no Gemini record ever gets a projector event of its own."
    category: other
    reason: "A deliberate v2.4 extension by a later phase; both truths are counted as verified on their projector-event meaning, and this records the wording difference."
    evidence_status: "code read (observation_projector.py:882-930) and test_gemini_record_save_still_reprojects_its_linked_run"
human_verification:
  - test: "SC 4 / SCHED-06: watch a pending KEY2026B-004 record narrow queued -> placed -> observed over real nights with the unattended runner as the only actor (status_refresh through FomoLCOFacility, then the project_sweep step; discovery also creates the record and can update it)."
    expected: "The record's own event narrows to the block the status refresh stores, and the project_sweep line that follows reports updated: 0 for that record unless its one-time observed-site lookup ran in the same tick (then updated equals site_lookups). Title marker [Q] -> [S] -> [O]; the span follows scheduled_start/scheduled_end."
    why_human: "34-UAT.md test 3 (pass, 2026-09-12) exercised TOM's updatestatus with TOM's block rule. Since then Phase 37.1 (5e622e70, e852b446, 95f8ee83, 292486c1) changed which block lands in scheduled_start/scheduled_end (observation_blocks.select_schedule_block through FomoLCOFacility in unattended.step_status_refresh), so the narrowing path is not unchanged in effect (D-05, D-13). The receiver, project_record and record_time_window are unchanged in effect for this case (git log -L since 2026-09-12: only the FIX-14 branch of project_record changed). Re-derived 2026-12-16: the runner is ticking and has caught up by itself, and it narrowed records by itself: queued -> observed for 16 named records, and placed blocks written for the 24 records now at [S]. No single record can be shown at all three stages after the fact, because the database keeps only each event's current title and the log names no record when a block is placed. The forward check in the body (Human Verification 1) closes it."
    answer_to_developer_question: "No import is needed, and a manual import would add no evidence. The runner's discovery step re-reads the whole of KEY2026B-004 (its only active WatchedProposal) every tick and has imported every request made since 2026-10-16 by itself: 343 records created since the 2026-10-16 snapshot, all KEY2026B-004 (snapshot 2026-12-16T21:57:28Z), and the portal's request-group count (79, GET 2026-12-16T21:59:55Z) equals what the 21:47Z tick saw ('requestgroups seen: 79 ... created: 0'), so nothing is left to import. A request imported after it finished arrives at its end state and shows no narrowing (41 of the 343 arrived with their block already past), and a manual import is a second actor, which SC 4 excludes. What the runner's own record already shows is set out under Human Verification 1."
    checkpoint_answer: "open -- forward watch of a queued record on the branch calendar (Phase 42 checkpoint 2026-12-16; left open by the developer, so this item stays human)"
    forward_check: "From snapshot 2026-12-16T21:57:28Z, record 4472599 (C/2026 W2, PENDING, [Q] over its request window 2026-12-18T04:47Z to 2026-12-19T16:47Z, no stored block, created by the runner's discovery step in the 2026-12-09T23:00Z tick) is the first to watch; then 4472600, 4472601, 4472602, 4463881, 4463882, 4470764 and the other 46 records now at [Q]. Take one read-only snapshot a day (snapshot_database) until it is COMPLETED. Pass when (1) a snapshot shows it PENDING with scheduled_start/scheduled_end set and its event [S] over exactly that block, with the event's modified time inside a logged run_unattended tick; (2) a later snapshot shows it COMPLETED with an [O] <site> event over the stored block, modified in a tick whose log has 'Observation change state hook: C/2026 W2 @ LCO from PENDING to COMPLETED' and a project_sweep line with updated equal to site_lookups; (3) between the two, every record and event write falls inside a tick, with no admin log entry and no manual command. If the block is placed and observed within one day, the [S] snapshot can be missed: move to the next record."
phase42_checkpoint:
  date: "2026-12-16"
  score_rule: "confirm"
  superseded_1_to_12: "agree"
  gap_1_G-34-R1: "record -- wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it"
  human_1_SC4a: "open -- forward watch of a queued record on the branch calendar"
  human_2_prohibitions: "pass -- all 15 verdicts confirmed and the D-11 sun_event() extension accepted; now VERIFIED citing Phase 42 checkpoint 2026-12-16"
---

# Phase 34: The Observation Projector & Trigger -- Verification Report

**Phase Goal:** Every LCO/SOAR observation record draws its own calendar event and keeps it current on every save with no operator command, and the old LCO sync command is retired in its favour — one writer for observation-backed nights.
**Verified:** 2026-12-16T23:18:54Z (finalised after the Phase 42 checkpoint 2026-12-16; the findings below are from 2026-10-16T16:05:00Z and 2026-12-16T22:05:00Z), at HEAD 643ba5c4 (packet BASE 1003b8d3; the last commit outside `.planning/` is 9517db00, and `git diff 1003b8d3 HEAD -- . ':!.planning'` is empty). Every finding is from the 2026-10-16T16:05:00Z run, apart from human item 1 and advisory 4, which were re-derived on 2026-12-16 after the developer's checkpoint question. No commit has been made on this branch since 2026-10-16, so the code is the same.
**Status:** gaps_found (one gap, G-34-R1, recorded by the developer at the Phase 42 checkpoint 2026-12-16; one human item, SC4a, left open by the developer; human item 2 passed)
**Re-verification:** Phase 42, fresh mode (42-VERIFIER-BRIEF.md section 2). The previous report (2026-09-15T02:14:56Z, passed 14/14) is used only for history, its deferred item and its advisories.
**Suite evidence:** 42-BASELINE.md: unit suite `Ran 2649 tests in 16.621s, OK` (`--exclude-tag functional --exclude-tag ephemeris_segfault --parallel`), functional suite `Ran 15 tests ... OK`, notebook guard `Ran 38 tests ... OK`, all at code equal to BASE. My own targeted run: 10 modules, `Ran 620 tests in 4.101s, OK`.

## Goal Achievement

The projector does what the goal says. Every LCO record on the developer database (488 in the snapshot of 2026-10-16T15:49:15Z, 475 of them `KEY2026B-004`) has exactly one event at its facility URL, except the 87 cancelled requests that never held a block, which have none by FIX-14's approved exception. A dry run of `project_queryset()` over the snapshot reports `created: 0, updated: 0, unchanged: 488, unprojectable: 0`. The `post_save`, `m2m_changed` and `pre_delete` receivers are wired with `dispatch_uid` in `apps.ready()`, every behaviour truth has a passing test, and `sync_lco_observation_calendar` does not exist anywhere in code, tests, notebooks or the runbook.

One thing is wrong. The demo notebook's SCHED-06 section says the committed baseline JSON is the evidence of SCHED-06's closure. The JSON at HEAD is a 2026-09-15 recapture that does not contain the two records whose narrowing closed it (gap G-34-R1, proposed `record`). The live narrowing claim (SC 4) goes to a human, because Phase 37.1 changed how the stored block is chosen since 34-UAT test 3 passed. On 2026-12-16 the unattended runner was ticking again and had caught up by itself. Its own record shows each narrowing step on separate records, but no single record seen at all three stages; Human Verification 1 gives the evidence and the forward check that would close it.

At the Phase 42 checkpoint 2026-12-16 the developer confirmed the score rule, agreed with all twelve superseded entries, recorded gap G-34-R1 (wording in a demo notebook, not wrong behaviour), passed human item 2 (the fifteen prohibition verdicts, with the Phase 35 D-11 extension accepted) and left human item 1 open as a forward watch of a queued record on the branch calendar. Nothing else was re-verified in the finalise run.

### Observable Truths

Columns: **R** = re-derived at HEAD (test, code, snapshot or committed output); **C** = carried forward from a UAT test, with the check that its code path is unchanged in effect.

#### Roadmap success criteria and the old deferred item

| # | Truth | Status | Evidence | R/C |
|---|-------|--------|----------|-----|
| SC1 | Every LCO/SOAR record has exactly one event keyed by its facility URL, spanning request window / placed block / observed block; proven across the real `KEY2026B-004` records; a terminal-negative record keeps a visibly marked event on its window night | VERIFIED (cancelled-unplaced part superseded, FIX-14) | Snapshot 2026-10-16T15:49:15Z: 488 records, 401 non-cancelled-unplaced records each with exactly one event (0 with another count, 0 duplicate URLs), every event equal to the projector's own fields (`preview_calendar_event_action` = unchanged for 401 of 401), companion row linked and `is_verified` for all. Status x marker: COMPLETED with block `[O]` 232, COMPLETED no block `[O]` 1, PENDING with block `[S]` 14, PENDING no block `[Q]` 65, WINDOW_EXPIRED no block `[X]` 84 (over the request window), WINDOW_EXPIRED with block `[o]` 4 (FIX-15), FAILURE_LIMIT_REACHED `[F]` 1. 87 CANCELED records with no block have no event (FIX-14). The corpus is 475 `KEY2026B-004` records now, not 146; the claim holds over all of them | R |
| SC2 | Saving a record updates its event with no command, including the schedule-only save and the `updatestatus` path; a no-change save writes nothing; a projector error is logged, never aborts the save | VERIFIED | Behaviour-dependent; proved by passing tests in my run: `test_schedule_only_save_narrows_the_same_event_row`, `test_updatestatus_narrows_the_event_with_no_command_run`, `test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn`, `test_raising_projector_does_not_block_a_save`, `test_linked_run_lookup_raising_does_not_abort_the_records_own_save_or_projection`. Live supporting evidence: record 4408528 (11P, COMPLETED 2026-10-15 by the unattended status refresh) has `CalendarEvent.modified` 6 ms after `ObservationRecord.modified` (snapshot 2026-10-16T15:56:51Z) | R |
| SC3 | One sweep command re-projects any set (`--dry-run`, per-record failures isolated); a second sweep reports everything unchanged; nothing outside the projector's key namespace is touched | VERIFIED | `TestDryRun`, `TestFailureIsolation`, `test_second_sweep_over_unchanged_data_reports_created_zero_updated_zero`, `TestNamespaceIsolation` (both modules) pass. Snapshot: RUN: 22, ALLOC: 30, GEM: 0, blank 0, other 0 events; the dry run over 488 records reports 0 created/updated. Under FIX-14/GC-02 a second sweep can still print `cancelled_unplaced_kept: N` for staff-confirmed events; that is a count, not a write (`test_a_second_project_record_on_a_re_marked_event_writes_nothing`) | R |
| SC4a | Over real nights a user watches a `KEY2026B-004` record's event narrow queued -> scheduled -> observed with nobody running anything | HUMAN (left open at the Phase 42 checkpoint 2026-12-16) | 34-UAT.md test 3 passed on 2026-09-12 through TOM's `updatestatus`. The block-selection part of that path changed in Phase 37.1, so it is not carried (D-05). Re-derived 2026-12-16 from snapshots, the runner log and one GET: each step shown separately on runner-only records, never all three on one record; see Human Verification 1 | - |
| SC4b | Every event title is short enough to read in a month cell | VERIFIED | `test_marker_and_token_within_first_16_characters` passes; scratch probe `test_width_of_every_token_form_in_title_head` (every FIX-12/FIX-15 token form) passes, longest marker plus token 11 characters; all 401 live titles have both inside `title[:16]`; `calendar.html:288,321` still truncate at 18/16 | R |
| SC5 | `sync_lco_observation_calendar` no longer exists; the same events come from the projector and sweep in the same key namespace; runbook, notebook and tests migrated, not duplicated; `sync_gemini_observation_calendar` stays submission-echo with its caveat documented | VERIFIED | No command module, no test module, no notebook (`ls`; deleted in d2e9dafe and 34-04); 0 mentions in the runbook, `docs/notebooks.rst` and CLAUDE.md; mentions remain only in `docs/design/` history pages and in the projector notebook's statement that it replaced the old notebook. Events keyed by `facility.get_observation_url()` (`observation_projector.event_url`). Runbook "How do LCO/SOAR queue observations get onto the calendar?" and "When would I run the sweep?"; Gemini caveat at runbook:921-931 and in `sync_gemini_observation_calendar_demo.ipynb` cell b3a86c05; the Gemini command's last change is 5e9ab1ba (2026-06-27) | R |
| V1 | (Old `deferred:`, re-tested) The two title-prefix vocabularies are unified into one vocabulary | VERIFIED | Phase 37 delivered `solsys_code/status_vocabulary.py`: `MARKER`, `LABEL`, `LEGEND`, `STAGE_MARKER`, `FAILURE_MARKER_BY_STATUS`, `RING_TERMINAL_STATES`, `state_for_title()`; the projector (`observation_projector.py:46-56`) and the ring/legend tags (`calendar_display_extras.py:217-220, 509`) read only from it; `test_status_vocabulary` passes; 0 bracket-word titles on the database (snapshot 2026-10-16T15:57:31Z) | R |

#### 34-01 (projector and receivers)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 01-1 | A save creates or updates exactly one event at the facility URL, no command | VERIFIED (cancelled-unplaced part superseded) | `test_create_projects_a_queued_event_over_the_request_window`, `test_schedule_only_save_narrows_the_same_event_row` | R |
| 01-2 | Span follows stage: request window while both schedule fields are null, the block once both are set | VERIFIED | `test_queued_spans_request_window_and_titles_q`, `test_placed_spans_block_and_titles_s`; `calendar_utils.record_time_window` | R |
| 01-3 | A failure-state record keeps its window and a visible marker, never dropped or unmarked | VERIFIED (cancelled-unplaced and `[o]` parts superseded) | `test_window_expired_keeps_full_window_and_titles_x`, `test_canceled_holding_a_block_spans_the_block_and_titles_c`, `test_failure_limit_reached_keeps_full_window_and_titles_f`, `test_not_attempted_keeps_full_window_and_titles_f`, `test_other_failed_states_without_a_block_keep_their_marked_event`; snapshot: 84 `[X]` over the request window, 1 `[F]` (D-11's block-holding case keeps the block) | R |
| 01-4 | Successful terminal with no block is `[O]` over the request window | VERIFIED | `test_completed_no_block_spans_request_window_and_titles_o_never_q`; snapshot: 1 such record `[O]` | R |
| 01-5 | Every title has exactly one marker, form `[marker] <token> <target>`; observed is `[O]` | VERIFIED | `title_for()` (observation_projector.py:244-269); `test_observed_with_block_titles_o`, `test_titles_stay_marker_token_target_and_at_most_200_characters`; all 401 live titles start with one marker | R |
| 01-6 | Half-set schedule projects as `[?]` over the request window | VERIFIED | `test_half_set_schedule_projects_as_question_mark_and_does_not_raise` | R |
| 01-7 | No usable window: unprojectable, nothing written, existing event untouched, save succeeds | VERIFIED | `test_missing_window_is_unprojectable_and_writes_no_event`, `test_missing_window_leaves_a_preexisting_event_untouched`, `test_unparsable_dates_is_unprojectable` | R |
| 01-8 | Nothing group-derived in title or description | VERIFIED | `test_grouped_record_sets_observation_group_and_omits_name_from_title_and_description` | R |
| 01-9 | Meta row carries `observation_record`, `observation_group`, `is_verified=True`, never the attribution link or stamps | VERIFIED | `write_event_meta()` (observation_projector.py:371-393); GC-02 re-marking changes the title only (`_remove_cancelled_unplaced_events`, :416-471); `test_existing_campaign_attribution_survives_projection_and_is_verified_becomes_true`, `test_a_staff_confirmed_event_is_kept_with_its_staff_fields_and_re_marked` | R |
| 01-10 | Deleting a record deletes its own event, only when the URL matches | VERIFIED | `receiver_on_record_delete` (:1038); `test_delete_deletes_owned_event_and_companion_row`, `test_delete_leaves_a_run_prefixed_companion_event_alive` | R |
| 01-11 | Group membership changes re-project only the `pk_set` records | VERIFIED | `TestGroupMembershipReceiver` (6 tests) | R |
| 01-12 | Receiver returns at once for `raw=True` and for non-LCO/SOAR, so Gemini stays with the submission-echo command | VERIFIED (wording note, advisory 5) | `test_raw_save_writes_no_calendar_event`; base projection guarded by `PROJECTED_FACILITIES` (:886); probe `test_an_unlinked_gemini_save_writes_no_calendar_event`; Phase 35's linked-run step continues for any facility | R |
| 01-13 | Touching windows give two separate events | VERIFIED | `test_two_records_whose_windows_exactly_abut_produce_two_separate_events` | R |
| 01-14 | Any projection order gives the same events; re-projection re-derives from the record alone | VERIFIED | No repo test; scratch probes `test_any_projection_order_gives_the_same_events` and `test_reprojection_ignores_the_stored_event` pass | R |
| 01-15 | Null schedule plus parseable window spans the window; neither is unprojectable | VERIFIED | `test_queued_spans_request_window_and_titles_q`, `test_missing_window_is_unprojectable_and_writes_no_event` | R |
| 01-16 | A placed block always wins, also when it abuts a window boundary | VERIFIED | No repo test for the abutting case; probe `test_block_wins_when_it_abuts_a_window_boundary` (4 cases: block at window start, at window end, just after, just before) passes | R |
| 01-17 | A no-change save writes nothing; `modified` untouched | VERIFIED | `test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn`, `test_updatestatus_event_span_matches_the_reloaded_record_no_churn` | R |
| 01-18 | A non-LCO/SOAR save or a `raw=True` load writes no event | VERIFIED (wording note, advisory 5) | `test_raw_save_writes_no_calendar_event`, `test_gemini_record_added_to_group_writes_no_calendar_event`, probe `test_an_unlinked_gemini_save_writes_no_calendar_event` | R |
| 01-19 | Save-then-add and add-then-save leave the same links | VERIFIED | `test_group_add_after_save_sets_observation_group`; probe `test_save_then_add_and_add_then_save_leave_the_same_links` | R |
| 01-20 | A save rolled back leaves no event | VERIFIED | `test_record_saved_inside_a_rolled_back_transaction_leaves_no_event` | R |
| 01-21 | No HTTP call during a save | VERIFIED | `test_make_request_is_never_called_during_a_record_save`, `test_linked_run_reproject_makes_no_network_call` | R |
| 01-22 | A projection failure is logged, returns `unprojectable`, never escapes any of the three receivers | VERIFIED | `test_raising_projector_does_not_block_a_save`, `..._a_group_membership_change`, `..._a_delete`, `test_group_add_with_write_failure_logs_a_membership_specific_warning` | R |
| 01-B | (backstop) Two interleaved saves leave an event matching the record's final persisted state | VERIFIED | 34-UAT.md test 1 (pass, 2026-09-12): two overlapping real `updatestatus` runs, 0 `AttributeError`, 0 `unprojectable`. Path check: `git log -L` since 2026-09-12 shows `event_fields_for`, `record_time_window`, `coerce_schedule_datetime` and `insert_or_create_calendar_event` unchanged; `project_record` changed only by the FIX-14 branch (772b8045, 549fe919), which those PENDING/COMPLETED records never take; titles differ only by token (FIX-12) | C |

#### 34-02 (sweep command, retirement, observed-site lookup)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 02-1 | Bare sweep projects every LCO/SOAR record and prints the per-facility counters | VERIFIED | `test_bare_invocation_projects_every_record_and_prints_full_summary`; summary from `format_sweep_counters` (FIX-14 added two counters, FIX-06 changes only the dry run's display) | R |
| 02-2 | `--proposal` exact codes; `--facility` narrows | VERIFIED | `TestProposalAndFacilityFiltering` (7 tests) | R |
| 02-3 | `--dry-run` writes nothing and does no site lookup | VERIFIED | `test_dry_run_writes_nothing_and_matches_the_subsequent_real_run`, `test_dry_run_performs_no_lookup_and_writes_nothing_to_parameters`, `test_a_dry_run_makes_no_took_data_lookup` | R |
| 02-4 | A failing record is logged and skipped; the rest project; exit 0 | VERIFIED | `test_one_raising_record_is_reported_and_isolated_command_exits_0`, `test_write_failure_is_counted_unprojectable_not_updated` | R |
| 02-5 | A second sweep reports created 0 / updated 0 | VERIFIED | `test_second_sweep_over_unchanged_data_reports_created_zero_updated_zero`; snapshot dry run 0/0 over 488 | R |
| 02-6 | Counted action compares final fields with the event before the sweep touched it | VERIFIED | `project_queryset` reads `before` first (observation_projector.py:724) and counts `preview_calendar_event_action(before, fields)`; `test_first_sweep_resolves_site_once_and_counts_updated_and_site_lookups` | R |
| 02-7 | First sweep over a newly observed record: `updated`, `site_lookups: 1`; second: unchanged, no lookup | VERIFIED | same test plus `test_second_sweep_issues_no_portal_call_and_reports_unchanged` | R |
| 02-8 | RUN:/GEM:/blank-url events untouched by a sweep | VERIFIED | `test_run_gem_and_blank_url_events_are_untouched_by_a_sweep` | R |
| 02-9 | Successful terminal: one lookup through the portal-block resolver, stored, never repeated | VERIFIED | `resolve_observed_site` (project_observation_calendar.py:101-195); `test_resolve_observed_site_returns_none_none_when_already_resolved`; since 37.1-16 the lookup reads the block that starts at the stored start (`test_the_observed_site_comes_from_the_block_the_records_times_came_from`) | R |
| 02-10 | Keys `observed_site`/`observed_telescope`/`observed_enclosure`, no collision with `site` | VERIFIED | `calendar_utils.OBSERVED_SITE_PARAMETER_KEYS` (:95); FIX-12's `request_site` is a separate key | R |
| 02-11 | Failed or unmapped lookup keeps the pre-lookup token, counted `site_lookup_failed`, retried | VERIFIED ('coarse' superseded, FIX-12) | `test_none_block_and_unmapped_pair_both_count_site_lookup_failed_and_are_retried` | R |
| 02-12 | Observed titles `[O] FTN` / `FTS` / `SOAR` / SITE-aperture | VERIFIED | `SITE_TELESCOPE_MAP` (calendar_utils.py:56-71); `test_observed_stage_with_stored_site_titles_the_observed_token`; snapshot tokens CPT-1m0, COJ-1m0, ELP-1m0, LSC-1m0, TFN-1m0, FTS | R |
| 02-13 | A successful-terminal record without a lookup keeps its pre-lookup token under `[O]` | VERIFIED ('coarse' superseded, FIX-12) | `test_observed_stage_with_no_stored_site_keeps_request_token` | R |
| 02-14 | `sync_lco_observation_calendar` and its tests are gone; same events from projector and sweep, same namespace | VERIFIED | see SC5 | R |
| 02-15 | The retired command's helpers stay in `calendar_utils` and are reused | VERIFIED | command imports `resolve_placement_block`, `derive_telescope` (project_observation_calendar.py:32-37); `derive_telescope` uses `aperture_class_from_telescope_code` and `SITE_TELESCOPE_MAP` (calendar_utils.py:292-295) | R |
| 02-16 | The old 38 tests' behaviours re-expressed | VERIFIED | 34-UAT.md test 9 classification (pass); at HEAD: no-churn (`test_projecting_unchanged...`), per-facility dispatch (`test_lco_and_soar_records_use_distinct_facility_instances_and_urls`), exact-code filter (`test_proposal_filter_matches_exact_code_only`), failure-marker priority (`test_failure_marker_wins_over_stage_marker_when_block_is_placed`), credential-free logging (`test_failure_message_is_fixed_and_never_leaks_exception_content`) | R |
| 02-17 | FTN/FTS/SOAR labels still give a site-level attribution match | VERIFIED | `test_telescope_match_d07_renamed_observed_labels_still_resolve_site_level`; `campaign_attribution.OBSERVED_TELESCOPE_OBSCODES` (:112) | R |
| 02-18 | Site-lookup failure message names only the observation_id | VERIFIED | fixed f-strings at project_observation_calendar.py:94, :181; no `except` in that path; `test_failure_message_is_fixed_and_never_leaks_exception_content` | R |
| 02-19 | Sweep order does not change the events; pk order | VERIFIED | `test_rows_are_returned_in_primary_key_order`; probe `test_sweep_input_order_does_not_change_rows_or_events` (`-pk` and random input order) | R |
| 02-20 | Empty record set: all counters zero, exit 0 | VERIFIED | `test_empty_record_set_reports_every_counter_zero` | R |
| 02-B | (backstop) An interrupted sweep leaves processed records correct; a re-run converges with no repair | VERIFIED | Held-out probe `test_interrupted_sweep_then_rerun_converges`: six records bulk-updated to COMPLETED with `QuerySet.update()`, sweep killed by `KeyboardInterrupt` on the 4th record: first three `[O]` over the block, last three still `[Q]`; re-run `updated: 3, unchanged: 3`; dry run after it `unchanged: 6` | R |

#### 34-03 (calendar display)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 03-1 | Rings: `[Q]` queued; `[X]`/`[C]`/`[F]` terminal; `[S]`/`[O]` none | VERIFIED | `TestProjectorMarkerRings` (8 tests); `[o]` also terminal (FIX-15) | R |
| 03-2 | Legacy `[CANCELLED]`/`[WEATHERED]`/`[EXPIRED]`/`[FAILED]` keep matching | DEFERRED (Phase 37), not counted | see `deferred:` | - |
| 03-3 | The calendar page carries a legend, including `[?]` | VERIFIED | `{% observation_status_legend %}` at calendar.html:358; `test_returns_ten_entries_covering_every_marker`, `test_calendar_page_renders_every_legend_marker_and_label` | R |
| 03-4 | The modal shows night n of N, group name and link, read at request time | VERIFIED | `observation_series_decoration` (calendar_display_extras.py:778) wired at event_form.html:215; `test_three_member_group_returns_name_index_size_and_links`. Since Phase 37 the block needs a logged-in viewer (`test_unattributed_group_hides_name_from_anonymous_viewer_but_shows_it_authenticated`; runbook "Observation series") | R |
| 03-5 | Siblings numbered by window start | VERIFIED | `test_members_numbered_by_window_start_independent_of_pk_order` | R |
| 03-6 | Adding or removing a sibling never changes another's stored title | VERIFIED | `test_render_then_reproject_leaves_title_and_description_byte_identical`, `test_rendering_the_month_view_leaves_stored_titles_byte_identical` | R |
| 03-7 | Decoration returns None for no meta, no group, single member | VERIFIED | `test_returns_none_for_no_companion_row`, `..._with_no_group`, `..._single_member_group`, `..._non_calendar_event_value` | R |
| 03-8 | Campaign and series decorations render side by side | VERIFIED | `test_grouped_and_attributed_event_shows_both_decorations` | R |
| 03-9 | No per-event query fan-out | VERIFIED | `test_modal_query_count_does_not_grow_with_group_size`, `test_query_count_does_not_grow_with_number_of_attributed_events` | R |
| 03-10 | Month-cell `truncatechars` unchanged; marker and token readable | VERIFIED | calendar.html:288 (`:18`), :321 (`:16`); see SC4b | R |

#### 34-04 (paired notebook, runbook, retirement docs)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 04-1 | Paired pre-executed notebook, registered in `docs/notebooks.rst` and CLAUDE.md's map | VERIFIED | docs/notebooks.rst:16; CLAUDE.md:172; code cells `execution_count` 1..20, 0 error outputs, `Resolved database: '/tmp/fomo-notebook-db-1la9bb4a/fomo_db.sqlite3'`; re-executed at b666409e after the last change to its paired modules (549fe919, f3821288 are ancestors; nothing paired changed after) | R |
| 04-2 | The notebook snapshots every event's url, title, start, end and meta links before and after the first sweep, no migration script | VERIFIED ('shows a takeover' superseded) | cell 70c95ebf `snapshot_by_namespace()` and cells 65e111fa/05528b38 | R |
| 04-3 | RUN:/GEM:/blank-url sets identical across the sweep | VERIFIED | cell 05528b38 asserts and prints `unchanged: True` for RUN: (22), GEM: (0), blank-url (0) | R |
| 04-4 | Whole corpus reconciled, arithmetic shown, every record without an event explained | VERIFIED | cell 5b5a036e: `486 - 87 = 399; matches event count: True`, 87 counted as FIX-14 no-event-by-design, `unprojectable: 0` | R |
| 04-5 | First and second sweep lines printed together, second all zero | VERIFIED ('differ' superseded) | cell 556d2a9f prints both lines and asserts zero per facility segment; `test_second_sweep_reports_zero_per_facility_segment` | R |
| 04-6 | SCHED-06 baseline section with committed snapshot and the updatestatus-only instruction | FAILED (gap G-34-R1, recorded) | snapshot present; instruction gone; prose names the JSON as closure evidence it is not | R |
| 04-7 | 34-UAT.md records the baseline date and the watched nights | VERIFIED | 34-UAT.md:306-349 (baseline 2026-09-11T04:44Z; dated re-check row 2026-09-12) | R |
| 04-8 | `sync_lco_observation_calendar_demo.ipynb` is gone | VERIFIED | not in `docs/notebooks/pre_executed/` | R |
| 04-9 | Runbook section replaced by projector-and-sweep narrative | VERIFIED | runbook:150-200, 396-480 (advisory 2 on line 165) | R |
| 04-10 | Runbook documents the on-page marker legend | VERIFIED | runbook:315-325 | R |
| 04-11 | Runbook describes the Observation series block, read at request time | VERIFIED | runbook:360-381 | R |
| 04-12 | Runbook carries the one-time title change note | VERIFIED | runbook:385-394 | R |
| 04-13 | Cheat-sheet lists the sweep, not the retired command | VERIFIED | runbook:3281-3310 (`project_observation_calendar` at :3294) | R |
| 04-14 | Troubleshooting drops `[UNVERIFIED]`/`telescope_api_failed`, describes `unprojectable`/`site_lookup_failed` | VERIFIED | runbook:3382-3393 (advisory 3 on the word 'coarse') | R |
| 04-15 | Gemini section and Gemini notebook state the no-read-back caveat | VERIFIED | runbook:921-931; notebook cell b3a86c05 (13 code cells 1..13, fresh scratch database) | R |
| 04-16 | The Gemini command's behaviour is unchanged | VERIFIED | last commit to `sync_gemini_observation_calendar.py` is 5e9ab1ba (2026-06-27) | R |
| 04-17 | `campaign_lifecycle_demo.ipynb` resolves FTN/FTS/SOAR and scores a site-level match with executed output | VERIFIED | cell after "D-07: the renamed FTN/FTS/SOAR telescope labels...": `FTN -> 'F65'`, `FTS -> 'E10'`, `SOAR -> 'I33'`, `FTN match level: 1.0`; it resolves to the sites' MPC codes, the bridge Phase 34's own review fix chose (a4320946); 44 code cells 1..44, 0 errors | R |
| 04-18 | The two folded todos are closed | VERIFIED | both under `.planning/todos/completed/` | R |

#### 34-05, 34-06, 34-07 (gap closures)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 05-1 | A real `update_observation_status()` with ISO strings narrows the event, no `unprojectable` warning | VERIFIED | `test_updatestatus_narrows_the_event_with_no_command_run` (`assertNoLogs` WARNING) | R |
| 05-2 | `record_time_window()` returns aware UTC for datetimes and for portal strings | VERIFIED | `test_in_memory_instance_with_portal_iso_strings_returns_aware_utc_pair`, `TestCoerceScheduleDatetime` | R |
| 05-3 | An unparseable value raises and is counted `unprojectable` | VERIFIED | `test_unparseable_string_raises_value_error`, `test_updatestatus_with_unparseable_schedule_value_leaves_the_event_untouched` | R |
| 05-4 | The receiver still never raises | VERIFIED | `TestReceiverSafetyContract` | R |
| 05-5 | The updatestatus test feeds portal value types | VERIFIED | ISO `...Z` strings in `fake_get_observation_status` (test_observation_projector_signals.py:126-131) | R |
| 06-1 | The notebook's receiver demo assigns portal ISO strings and the event narrows | VERIFIED | cell 67ba88e2: `assigned scheduled_start='2026-09-20T03:00:00Z'`, `[S]` then `[O]` with the block span | R |
| 06-2 | Re-executable on a scratch copy without writing the developer database or the baseline, and says which database it used | VERIFIED | `setup_scratch_django(repo_root_path, mode='snapshot')`; no write to the JSON in any code cell (no `open(..., 'w')`, `json.dump` or `write_text`); `test_notebook_names_which_database_the_run_used` | R |
| 06-3 | The baseline JSON is byte-identical after this plan (the 2026-09-11 evidence) | VERIFIED (scoped to the plan) | git: a87f5f85 (34-04) to 5eb27183 (35-11) with no commit between, so 34-06 and 34-07 left it as committed. The 35-11 rewrite was the un-routed re-execution 34-UAT.md:320 and :374 asked for; the notebook prose about it is gap G-34-R1 | R |
| 06-4 | The developer database was unmodified by this plan | VERIFIED | 34-UAT.md test 28 (pass); a statement about the plan's own run, which no later code can change | C |
| 06-5 | A real updatestatus run on a copy logs no `unprojectable`; the dry run that follows reports `updated: 0` | VERIFIED | 34-UAT.md test 29 (pass). Path check as for 01-B: coercion, window and write helpers unchanged since 2026-09-12; the same contract is pinned at HEAD by `test_updatestatus_narrows_the_event_with_no_command_run` | C |
| 06-6 | Runbook checked and outcome recorded | VERIFIED | 34-06-SUMMARY.md:14, :121; 34-UAT.md test 2 (pass) | R |
| 07-1 | Takeover cell shows a non-zero re-titled count | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-2 | First and second sweep lines differ | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-3 | Cells raise when nothing was taken over | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-4 | The notebook's prose matches its output; closing table carries this run's numbers | FAILED (gap G-34-R1, recorded; 're-titled pair' part superseded) | closing table carries `0 of 399` and `first sweep created+updated total 0` (matches); the SCHED-06 prose and table row contradict cell 250b5d0b's output | R |
| 07-5 | Baseline JSON byte-identical after this plan | VERIFIED (scoped to the plan) | as 06-3 | R |
| 07-6 | Developer database unmodified by this plan | VERIFIED | 34-UAT.md test 35 (pass) | C |
| 07-7 | The guard passes on the committed notebook and fails on a copy with the takeover evidence emptied | VERIFIED | in my run all 5 guard tests pass; with `FOMO_DEMO_NOTEBOOK_PATH` at a scratch copy whose cell 05528b38 outputs were emptied: `FAIL: test_takeover_cells_show_real_work_or_say_nothing_was_left`, `Ran 5 tests`, `FAILED (failures=1)` | R |
| 07-8 | Runbook checked and outcome recorded | VERIFIED | 34-07-SUMMARY.md:102-105, :134; 34-UAT.md test 37 (pass) | R |

**Score:** 91/94 must-haves verified. Counted: 6 success-criterion rows (SC 4 split into 4a and 4b), the old deferred item, and 87 plan truths (34-01: 23, 34-02: 21, 34-03: 9, 34-04: 18, 34-05: 5, 34-06: 6, 34-07: 5). Not counted: 3 whole truths superseded (07-1, 07-2, 07-3) and 1 deferred to Phase 37 (03-2). Not verified: 04-6 and 07-4 (gap G-34-R1) and SC4a (human). 9 further superseded entries are parts of truths that stay counted on their remaining wording. Behaviour-dependent truths (SC2, 01-17, 01-20, 01-22, 02-B, 05-1) each rest on a named passing test, so none is present-but-unproved (`behavior_unverified: 0`). The score rule (superseded truths, and truths replaced within v2.4, count in neither numerator nor denominator) was confirmed by the developer at the Phase 42 checkpoint 2026-12-16.

### Superseded

Twelve entries, all in the `superseded:` frontmatter list with `counted_against_score: false`. I did not re-check the replacement behaviour (D-03); I cite where it was proved. The developer agreed with all twelve at the Phase 42 checkpoint 2026-12-16; none was contested.

| # | Truth (source) | Changed part | Superseded by | Decided in | Proved by |
|---|---|---|---|---|---|
| 1 | SC 1 | a CANCELED record with no block has no event | FIX-14 | REQUIREMENTS.md FIX-14; debug approval 2026-10-13T04:21:50Z | 41.1-VERIFICATION.md truth 14; `test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event` and three more |
| 2 | 34-01 truth 1 | same | FIX-14 | same | same |
| 3 | 34-01 truth 3 | same | FIX-14 | same | `test_canceled_holding_a_block_spans_the_block_and_titles_c` |
| 4 | 34-01 truth 3 | `[o]` instead of `[X]` when `took_data` is true | FIX-15 | REQUIREMENTS.md FIX-15; 41-CONTEXT.md D-09; same approval | 41.1-VERIFICATION.md truth 15; `test_an_expired_request_whose_block_took_data_reads_part_observed_after_one_sweep` |
| 5 | 34-02 truth 11 | 'coarse aperture token' | FIX-12 | REQUIREMENTS.md FIX-12; 41.1-CONTEXT.md D-11 | 41.1-VERIFICATION.md truth 12; `test_fix12_request_tokens_get_palette_colours` |
| 6 | 34-02 truth 13 | 'coarse token' | FIX-12 | same | same |
| 7 | 34-04 truth 2 | 'shows the first sweep taking over' | Phase 40 D-03, D-04 (WARN-05) | 40-CONTEXT.md D-03, D-04 | `test_takeover_cells_show_real_work_or_say_nothing_was_left` |
| 8 | 34-04 truth 5 | 'and differ' | Phase 40 D-03, D-04 | same | same, `test_second_sweep_reports_zero_per_facility_segment` |
| 9 | 34-07 truth 1 | whole | Phase 40 D-03, D-04 | same | guard test, which fails on an emptied copy |
| 10 | 34-07 truth 2 | whole | Phase 40 D-03, D-04 | same | same |
| 11 | 34-07 truth 3 | whole | Phase 40 D-03, D-04 | same | same |
| 12 | 34-07 truth 4 | 'quotes this run's observed re-titled pair' | Phase 40 D-03, D-04 | same | same |

Entries 7-12: plan 37.1-06 (UAT gap G-37.1-3, user-confirmed in 37.1-UAT.md test 4) first moved this notebook onto a read-only snapshot of a database that was already taken over on 2026-09-14. Phase 40's D-03 then kept that snapshot as the reference pattern and D-04 made it the rule for every notebook. The takeover evidence 34-07 asked for therefore exists only in git history (37ffe2bc, 87577504). The repo guard still refuses an empty takeover cell.

### What changed since the last pass

Starting from the packet's moved files (BASE 1003b8d3 against the old report's HEAD 5b66202):

- `solsys_code/observation_projector.py`: Phase 37 status vocabulary (2adcd8c8, 47f8c6ff, 99588c58, dea1d3e7); 37.1 WR-09 savepoint around each linked-run re-projection (8ade3614); 41.1 FIX-14 cancelled-unplaced stage and removal (772b8045), FIX-15 `[o]` (bbb4af55), FIX-12 request token (ad454efa), GC-02 re-mark (549fe919). These produce entries 1-6.
- `solsys_code/management/commands/project_observation_calendar.py`: 37.1 block lookup reads the request state and the stored start (WR-20, WR-21); FIX-15 took-data lookup; FIX-06 dry-run counters printed as `not attempted (dry run)` through the shared `format_sweep_counters`. FIX-06 supersedes no Phase 34 truth: no Phase 34 must-have asserts `site_lookups: 0` in a dry run, and 02-3 (a dry run writes nothing and makes no lookup) still holds.
- `solsys_code/calendar_utils.py`: 37.1 FOMO block rule in `resolve_placement_block`; FIX-12 `request_telescope_label`; FIX-15 `TOOK_DATA_PARAMETER_KEY`. `coerce_schedule_datetime`, `record_time_window` and `insert_or_create_calendar_event` are unchanged since 2026-09-12 (`git log -L`).
- `solsys_code/campaign_attribution.py`: 37.1 and 41.1 attribution changes; 02-17 still holds.
- `solsys_code/allocation_projector.py`, `solsys_code/apps.py`: Phase 35/37/37.1 changes and a merge; receivers and `dispatch_uid`s intact.
- `solsys_code/templatetags/calendar_display_extras.py`, `src/templates/tom_calendar/partials/calendar.html`, `event_form.html`: Phase 37 vocabulary and provenance gate, 37.1, Phase 39 template work; 03-1..03-10 hold (03-2 deferred).
- Tests (7 moved test modules): all pass in my 620-test run.
- Notebooks: the projector notebook moved to the shared helper in snapshot mode (37.1-06, 40-07, 40-09, quick-261012-g4y) and was re-executed for 41.1 (956bbd96, b666409e); the Gemini and lifecycle notebooks moved to the helper in fresh mode. Entries 7-12 and gap G-34-R1 come from here.
- `docs/runbooks/telescope_runs_calendar.rst`: 100+ commits across Phases 35-41.1; Phase 34 truths 04-9..04-15 hold; advisories 2 and 3.
- `docs/notebooks.rst`, `CLAUDE.md`, `.planning/REQUIREMENTS.md`: registration and map lines still present; REQUIREMENTS.md is cited only for FIX/WARN ids.
- Not in the moved list but read: `project_observation_calendar_demo.sched06-baseline.json` was rewritten by 35-11 (5eb27183) before the old report's fingerprint could see it (the old report's HEAD 5b66202 is earlier); `solsys_code/observation_blocks.py` and `solsys_code/unattended.py` (37.1 block rule) drive the SC 4 human item.
- 2026-12-16 continuation: no code change since the 2026-10-16 run (HEAD 643ba5c4; `git diff HEAD -- . ':!.planning'` empty). `solsys_code/management/commands/backfill_lco_observations.py` (`sweep_watched_rows`, the runner's discovery step) is added to the covered files because human item 1 now cites it.

Old advisories: advisory 1 is re-derived above (advisory 1). Advisories 2 and 3 are dropped. They described a dated debug-doc entry (the `modified == modified` signature of records 4378332 and 4378046 after the 2026-09-14 sweep) and the wording of that doc's summary sentence. Neither is a Phase 34 must-have, both rested on a byte-identical database that D-06 no longer allows me to assume, and the closure they describe is now evidenced by 34-UAT.md test 3 alone.

Old `deferred:` (vocabulary unification, Phase 37): delivered, verified as V1. Old `overrides:`, `user_deferred:` and flagged prohibitions: none existed.

### Requirements Coverage

Against `.planning/milestones/v2.4-REQUIREMENTS.md`, where all eleven ids read Complete.

| Requirement | Plans | Status | Evidence |
|---|---|---|---|
| PROJ-01 | 34-01, 34-02 | SATISFIED (FIX-14 exception) | SC1, 01-1, 01-13, 01-14; snapshot 401/401 one event each |
| PROJ-02 | 34-01, 34-05, 34-06 | SATISFIED | 01-2, 01-16, 05-1..05-5 |
| PROJ-03 | 34-01, 34-03 | SATISFIED (FIX-14 exception, FIX-15 marker) | 01-3, 03-1; 84 `[X]`, 1 `[F]`, 4 `[o]` live |
| PROJ-04 (Phase 34's title-stem clause; the carrier fields are Phase 33's) | 34-01, 34-03 | SATISFIED | 01-8, 01-9, 03-4..03-6. Mapped to two v2.4 phases, not orphaned |
| PROJ-05 | 34-01, 34-02, 34-03, 34-07 | SATISFIED | 01-17, 02-5, 02-8, 03-6; namespace counts in SC3 |
| PROJ-06 | 34-01, 34-03 | SATISFIED | SC4b, 03-10 |
| SCHED-06 | 34-04..34-07 | NEEDS HUMAN (left open at the Phase 42 checkpoint 2026-12-16) | SC4a; human item 1 |
| TRIG-01 | 34-01, 34-05, 34-06 | SATISFIED | SC2, 01-1, 01-19; receivers in `apps.ready()` with `dispatch_uid` |
| TRIG-02 | 34-01, 34-05, 34-06 | SATISFIED | 01-20..01-22, 05-4 |
| TRIG-03 | 34-02, 34-04, 34-07 | SATISFIED | SC3, 02-1..02-B, 04-1 |
| ANNOT-03 | 34-02, 34-04, 34-07 | SATISFIED | SC5, 02-14, 04-8, 04-13, 04-15 |

### Prohibitions

All fifteen are judgment-tier. The verdicts were the verifier's and not authoritative until the developer passed human item 2 at the Phase 42 checkpoint 2026-12-16: all fifteen confirmed, and for 34-01 prohibition 1 the Phase 35 linked-run step's possible `sun_event()` inside the post_save path when it mints a night (35-CONTEXT.md D-11) accepted as a decided extension. Each is now VERIFIED citing that checkpoint; none is flagged.

| Plan | Prohibition (short) | Verdict | Evidence |
|---|---|---|---|
| 34-01 | No network call or sun event in the post_save path | VERIFIED (Phase 42 checkpoint 2026-12-16): holds for the projector; the D-11 sun_event() extension on the path accepted | `test_make_request_is_never_called_during_a_record_save`, `test_linked_run_reproject_makes_no_network_call`; the Phase 35 linked-run step can call `sun_event()` when it mints a night (35-CONTEXT.md D-11) |
| 34-01 | Never touch an event outside its own namespace | VERIFIED (Phase 42 checkpoint 2026-12-16) | `TestNamespaceIsolation`, `test_only_the_records_own_url_is_touched`, `test_confirmed_events_at_other_urls_keep_their_titles` |
| 34-01 | A projector failure never aborts the save | VERIFIED (Phase 42 checkpoint 2026-12-16) | `TestReceiverSafetyContract`, `test_a_failing_linked_run_write_does_not_roll_back_the_records_own_save` |
| 34-01 | Never write the attribution link or its stamps | VERIFIED (Phase 42 checkpoint 2026-12-16) | `write_event_meta`; GC-02 writes `title` only (`update_fields=['title', 'modified']`) |
| 34-02 | No portal exception text in any log or output | VERIFIED (Phase 42 checkpoint 2026-12-16) | fixed messages; `test_failure_message_is_fixed_and_never_leaks_exception_content` |
| 34-02 | `--dry-run` writes nothing | VERIFIED (Phase 42 checkpoint 2026-12-16) | 02-3; FIX-14 counts with `write=False` |
| 34-02 | No repeat portal lookup once the site is stored | VERIFIED (Phase 42 checkpoint 2026-12-16) | `test_second_sweep_issues_no_portal_call_and_reports_unchanged`, `test_a_record_already_holding_took_data_is_never_looked_up` |
| 34-02 | Retirement drops no protected behaviour silently | VERIFIED (Phase 42 checkpoint 2026-12-16) | 02-16 |
| 34-03 | Series identity never written to an event | VERIFIED (Phase 42 checkpoint 2026-12-16) | 03-6 tests; the tag returns a dict and makes no write |
| 34-03 | No existing ring removed or weakened | VERIFIED (Phase 42 checkpoint 2026-12-16) | `[C]`/`[W]` campaign nights keep the terminal ring; the retired bracket words have no producer and no stored title (deferred entry) |
| 34-03 | The series block exposes no contact, submitter or provenance field | VERIFIED (Phase 42 checkpoint 2026-12-16) | return keys at calendar_display_extras.py:868-875: group name, pk, index, size, two URLs |
| 34-04 | No credential, key, raw body or contact detail in committed output | VERIFIED (Phase 42 checkpoint 2026-12-16) | `test_no_credential_shaped_text_in_the_notebook_file`; my scan found no `api_key`, `Authorization` or `token=` |
| 34-04 | The SCHED-06 section never runs the sweep | VERIFIED (Phase 42 checkpoint 2026-12-16) | the section only reads the JSON (cell 250b5d0b) |
| 34-04 | The retired notebook is not left in the tree | VERIFIED (Phase 42 checkpoint 2026-12-16) | 04-8 |
| 34-04 | The Gemini caveat is not a defect report | VERIFIED (Phase 42 checkpoint 2026-12-16) | runbook:929-931 "an operating limitation ..., not a defect in this command" |

### Human Verification

**1. SC 4 / SCHED-06 live narrowing under the current status refresh (left open at the Phase 42 checkpoint 2026-12-16)**
- **Checkpoint answer:** "open -- forward watch of a queued record on the branch calendar". The item stays human; the forward check below is the watch that would close it.
- **Test:** Watch a pending `KEY2026B-004` record over real nights with no manual command. Read its event title and span after the tick in which its status refresh stores a placed block, and again after it is observed. Read that tick's `project_sweep` line.
- **Expected:** `[Q]` -> `[S]` -> `[O]`, the span following the stored block. The sweep line reports `updated: 0` for it, or `updated` equal to `site_lookups` in the tick where the one-time observed-site lookup runs.
- **Why human:** 34-UAT.md test 3 passed through TOM's `updatestatus`. Phase 37.1 changed which block is stored (`select_schedule_block` through `FomoLCOFacility`), so that evidence cannot be carried forward (D-05, D-13). SC 4 asks for one record watched through all three stages; that cannot be read back after the fact (below).

**The developer's question (2026-12-16 checkpoint):** "if we imported more recent requests and requestgroups from the ObsPortal for KEY2026B-004 since 2026-10-16, would the runner catch up and provide the evidence needed".

**Answer.** It has already caught up on its own, and an import would add no evidence. The runner's discovery step (`unattended.step_discovery` -> `backfill_lco_observations.sweep_watched_rows`) re-reads every request group of each active watched proposal on every tick, with no created-after filter. KEY2026B-004 is the only active watched proposal. Since 2026-10-16 it has created 343 KEY2026B-004 records by itself, and the portal holds no request group it has not seen. A request imported after it finished arrives at its end state (`[O]` or `[X]`) and shows no narrowing: 41 of those 343 arrived with their block already in the past. A manual import is also a second actor, which SC 4 rules out. What the runner's own record shows, and what it cannot show, is below.

**Evidence (re-derived 2026-12-16; database only through stamped read-only snapshots, log read-only, one GET):**

| What | Where from | Snapshot or log date | What it shows |
|---|---|---|---|
| Watched proposals | `WatchedProposal` rows | snapshot 2026-12-16T21:57:28Z | one row, pk 3, `KEY2026B-004`, active; `last_run_at` 2026-12-16T21:47:06Z; summary begins `requestgroups seen: 79, created: 0, updated: 0, unchanged: 818` |
| Nothing left to import | GET `/api/requestgroups/?proposal=KEY2026B-004&limit=1` | GET 2026-12-16T21:59:55Z | HTTP 200, `count` 79, the same 79 the runner saw at 21:47Z |
| The runner imported the new requests | `ObservationRecord.created` | snapshot 2026-12-16T21:57:28Z | 831 LCO records (818 KEY2026B-004: COMPLETED 445, PENDING 77, WINDOW_EXPIRED 209, CANCELED 86, FAILURE_LIMIT_REACHED 1), up from 488 in the 2026-10-16 snapshot. 343 created since then, all KEY2026B-004. 295 were created before the log starts and 48 inside logged ticks, none outside one |
| The 48 logged creations were the runner's | log hook lines `Observation change state hook: <target> @ LCO from None to PENDING` | log 2026-12-02 to 2026-12-16 | 48 lines, all in a tick's discovery step. Grouped by (tick, target) they match the 48 records created in those ticks exactly |
| Caught up | dry-run `project_queryset()` over the snapshot; event fields against the projector's | snapshot 2026-12-16T21:57:28Z | `created: 0, updated: 0, unchanged: 831, unprojectable: 0`; 744 of 744 events equal the projector's fields; 87 records without an event, all cancelled-unplaced (FIX-14). All 79 records pending at 2026-10-16 are now terminal (49 COMPLETED, 30 WINDOW_EXPIRED) |
| Writes resumed after the 2026-10-16 stall | record and event `modified` and `created` times | snapshots 2026-12-16T22:00:19Z (counts by day) and 2026-12-16T22:00:35Z (first and last writes) | last record write 2026-10-16T03:30:21Z; none until 2026-11-02T17:15:06Z (first event write 17:15:36Z). Then 62 of the records pending at 2026-10-16 were written in 17:15-17:18 and 121 records were created on 2026-11-02 from 17:19. Those 62 jumped straight to their end state, so they show no narrowing |
| Queued -> observed by the runner alone | the snapshot rows, matched to tick lines | snapshot 2026-12-16T21:57:28Z; log 2026-12-02 to 2026-12-16 | 16 records were created by discovery in a logged tick while PENDING, with their stored block starting after that. Each is now COMPLETED with `[O] <site>` over the block, and its event was last changed in the tick whose status_refresh logged `PENDING to COMPLETED` for its target, followed by `project_sweep ... updated: 1 ... site_lookups: 1`. The records are 4465440, 4465443, 4465444, 4465445, 4465447, 4465448, 4465449, 4465450, 4465451 (2P), 4470761, 4470762 (6993), 4470775 (248370), 4472596, 4472597, 4472598 (C/2026 W2) and 4473444 (2026 XP3). For example, 4472596 was created at 2026-12-09T23:01:23Z, its block started at 23:27:21Z, and it was `[O] TFN-1m0` at the 23:45Z tick |
| Every completion in the log accounted for | the 41 `PENDING to COMPLETED` hook lines and 40 sweep lines with `updated` > 0 (41 updates, each equal to `site_lookups`) | log 2026-12-02 to 2026-12-16 | 41 hook lines (40 from status_refresh, 1 from discovery) for 41 COMPLETED events last changed in a logged tick. All match by tick and target except one P/2026 T1 record: discovery completed it in the 19:15Z tick of 2026-12-09, and the site lookup rewrote its event in the next tick at 19:30Z. `created` is 0 in all 1,377 sweep lines |
| Placed blocks written by the runner | the 24 records now at `[S]` | snapshot 2026-12-16T21:57:28Z; log | every one is PENDING with its event `[S]` over exactly the stored block, and its event was last changed inside a logged tick (for example 4463687, block 2026-12-16T22:45Z, written in the 21:45Z tick). The 53 records at `[Q]` hold no block and span their request windows |
| Older picture | `project_observation_calendar_demo.sched06-baseline.json` (captured 2026-09-15) against the snapshot | snapshot 2026-12-16T21:57:28Z | of its 50 then-pending records: 12 `[S]` -> `[O]` COMPLETED, 29 `[Q]` -> `[O]` COMPLETED, 9 `[Q]` -> `[X]` WINDOW_EXPIRED, none missing. Not runner-only evidence: many were last written in one batch (for example 2026-09-30T04:06Z), while development work was still running commands |
| Other writers | `django_admin_log`, `auth_user.last_login`, write times against tick windows | snapshot 2026-12-16T21:57:28Z | 0 admin log entries after 2026-10-16 (the last is 2026-10-02T18:50:34Z) and 0 logins after 2026-10-16. Since the log starts (2026-12-02T08:00:09Z), all 138 record writes and all 104 event writes fall inside a tick. From 2026-10-16 to 2026-12-02 (284 record and 318 event writes) every write is 0-8 minutes past a quarter hour, which fits the tick pattern but does not prove it |
| Other processes | `ps`, `/proc/<pid>/cwd` and environ, `crontab -l`, settings | 2026-12-16T21:55Z | the running dev server (pids 147096, 147142) is the `fomo_fresh` checkout with its own `src/fomo_db.sqlite3`; `FOMO_DATABASE_PATH` is set nowhere. The `fomo_fresh` cron lines run `fomo_fresh/manage.py`. The only cron line on this checkout is `run_unattended` |

**What remains unproven.**
- No record can be shown at all three stages. The database keeps only each event's current title. A placement changes no status, so the log has no line for it, and sweep lines are totals.
- For the 16 records, `[Q]` at creation is not proved: discovery may have created a record already placed.
- For the 24 `[S]` records, which write was the first placement is not proved: a later re-placement overwrites the event's `modified` time.
- From 2026-10-16 to 2026-12-02 there is no log, so "runner only" rests on the timing pattern alone.
- Someone used the runner's virtual environment during the developer's absence: `pip` and `certifi` were upgraded on 2026-10-20 and `rstformat` installed on 2026-12-10. None of these is TOM or FOMO code, and no record or event was written outside a tick after 2026-12-02, but "nobody touched anything" cannot be claimed.
- The runner itself stalls at times (advisory 4).

**Forward check that would close it.** Start from snapshot 2026-12-16T21:57:28Z, where record 4472599 (C/2026 W2) is PENDING, `[Q]` over its request window 2026-12-18T04:47Z to 2026-12-19T16:47Z, with no stored block; discovery created it in the 2026-12-09T23:00Z tick. Take one read-only snapshot (`snapshot_database`) a day until it is COMPLETED. It passes when:
1. A snapshot shows it PENDING with `scheduled_start`/`scheduled_end` set and its event `[S]` over exactly that block, with the event's `modified` time inside a logged `run_unattended` tick.
2. A later snapshot shows it COMPLETED with `[O] <site>` over the stored block, modified in a tick whose log has `Observation change state hook: C/2026 W2 @ LCO from PENDING to COMPLETED` and a `project_sweep` line with `updated` equal to `site_lookups`.
3. Between the two, every record and event write falls inside a tick, with no admin log entry and no manual command.

If it is placed and observed within one day, or expires, move to the next record: 4472600, 4472601, 4472602 (C/2026 W2), 4463881, 4463882 (C/2026 C1), 4470764 (6993), then the 2P, 11P and 220P records now at `[Q]`. Alternatively, the developer may decide at the checkpoint that the stage-by-stage evidence above is enough. That is a decision for the developer, not one I make (brief section 9).

**2. Judgment-tier prohibition verdicts: VERIFIED (Phase 42 checkpoint 2026-12-16)**
- **Checkpoint answer:** pass. All fifteen verdicts in the Prohibitions table confirmed, and the Phase 35 D-11 `sun_event()` extension on the post_save path accepted. No longer a human item.

### Gaps

**G-34-R1 (proposed `record`).** The demo notebook's SCHED-06 section no longer matches its own output. Cells 6a9bd576 and 35debc54 say the committed baseline JSON is the evidence of SCHED-06's 2026-09-12 closure. Cell 250b5d0b prints `captured_at='2026-09-15T15:04:51.716779+00:00'` and 50 records, and the JSON holds neither 4378046 nor 4378332. Plan 35-11 rewrote the JSON on 2026-09-15 (5eb27183), as 34-UAT.md had asked. Plan 37.1-06 (753b647e) then wrote prose that treats the rewritten file as the closure evidence. The real evidence is the 2026-09-11T04:44:59Z capture (a87f5f85, 74 records, both present) plus 34-UAT.md test 3. The D-20 instruction 34-04 truth 6 asked for is also gone. The projector and sweep behave correctly, so the fix is notebook wording plus a re-execution.

**Developer decision (Phase 42 checkpoint 2026-12-16): record** -- "wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it". The gap stays in `gaps:`, so the status is `gaps_found`; the `disposition`, `disposition_reason` and `decided_at` keys are added to the gap entry by the plan 42-02 continuation, not by this report.

### Commands run

| What | Command | Result |
|---|---|---|
| Targeted tests | `python manage.py test solsys_code.tests.test_observation_projector solsys_code.tests.test_observation_projector_signals solsys_code.tests.test_project_observation_calendar solsys_code.tests.test_calendar_utils solsys_code.tests.test_campaign_attribution solsys_code.tests.test_calendar_display_extras solsys_code.tests.test_calendar_template solsys_code.tests.test_projector_demo_notebook solsys_code.tests.test_pre_executed_notebooks solsys_code.tests.test_status_vocabulary --parallel` | `Ran 620 tests in 4.101s`, `OK` (2026-10-16) |
| Guard against an emptied copy | `FOMO_DEMO_NOTEBOOK_PATH=$HOME/tmp/phase42/verifier-34/emptied/project_observation_calendar_demo.ipynb python manage.py test solsys_code.tests.test_projector_demo_notebook` (copy plus baseline JSON in scratch; cell 05528b38 outputs emptied) | `FAIL: test_takeover_cells_show_real_work_or_say_nothing_was_left`; `Ran 5 tests`; `FAILED (failures=1)` (2026-10-16) |
| Scratch probes (outside the repo, Django test database) | `python manage.py test $HOME/tmp/phase42/verifier-34/probe_tests` | `Ran 8 tests`, `OK` (order, re-derivation, abutting block, group links, unlinked Gemini save, sweep input order, token width, interrupted sweep) (2026-10-16) |
| Snapshot read 1 (Django over real rows) | `python -I scripts/measure.py` using `setup_scratch_django(<repo>, mode='snapshot')` and `teardown_scratch_django()` | snapshot 2026-10-16T15:49:15Z; scratch removed; helper printed that the developer database was never opened for writing |
| Snapshot read 2 | `python -I scripts/rec4408528.py` using `snapshot_database()` into the scratch directory, plain `sqlite3` read of record 4408528 | snapshot 2026-10-16T15:56:51Z; copy deleted |
| Snapshot read 3 | `python -I scripts/legacy.py` using `snapshot_database()`; count of bracket-word titles | snapshot 2026-10-16T15:57:31Z; 453 events, 0 legacy titles; copy deleted |
| Logs and processes (read only, 2026-10-16) | `crontab -l`; `ps -eo pid,lstart,etime,args`; `zcat -f /var/log/fomo/unattended.log*` (grep counts and step lines only) | the 2026-10-16 state that advisory 4 now restates; nothing changed |
| Snapshot read 4 (Django over real rows, 2026-12-16) | `/home/tlister/venv/devel_fomo311_venv/bin/python -I scripts/h1_snapshot.py` using `setup_scratch_django(<repo>, mode='snapshot')`, the projector's `stage_for`/`event_fields_for`/`project_queryset(dry_run=True)` and `teardown_scratch_django()` | snapshot 2026-12-16T21:57:28Z; scratch `/tmp/fomo-notebook-db-kuukphvv` removed; helper printed that the developer database was never opened for writing |
| Snapshot read 5 | `python3 -I scripts/resume.py` using `snapshot_database()` into the scratch directory, plain read-only `sqlite3` counts of writes by day | snapshot 2026-12-16T22:00:19Z; copy deleted |
| Snapshot read 6 | `python3 -I` inline script, same method; first and last writes around the 2026-10-16 stall | snapshot 2026-12-16T22:00:35Z; copy deleted |
| Logs and processes (read only, 2026-12-16) | `ls -la /var/log/fomo`; `zcat -f` of `unattended.log-202612*.gz`, `unattended.log-20261216` and `unattended.log` into a scratch file, parsed by tick with `python3 -I scripts/parse_log.py` and `scripts/ticks.py`; `crontab -l`; `ps -eo pid,lstart,etime,args`; `readlink /proc/<pid>/cwd`; a count of `FOMO_DATABASE_PATH` in `/proc/<pid>/environ` | 1,379 ticks 2026-12-02T08:00:09Z to 2026-12-16T21:45:02Z, 21 skips; no `run_unattended` process at 21:55Z; nothing changed |
| Git and environment (read only, 2026-12-16) | `git log --all --since=2026-10-16T16:05Z`; `git diff HEAD -- . ':!.planning'`; `ls -ld` of the runner venv's site-packages entries newer than 2026-10-16 | one commit after 2026-10-16 anywhere (96e30a87, CI files, only on `origin/production-deploy`); no code diff; pip and certifi 2026-10-20, rstformat 2026-12-10 |
| Fingerprint | `gsd_run query verification.fingerprint ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger" <32 files>` (the 2026-10-16 list plus `solsys_code/management/commands/backfill_lco_observations.py`) | exit 0, 46 covered files, v3 digest copied verbatim (2026-12-16) |
| Fingerprint (finalise, 2026-12-16) | the same command over the same 32 files | exit 0, 46 covered files, digest `v3:sha256:3a1d8cc2...` unchanged; `covered_files` and `covered_digest` copied verbatim |
| Report checks (finalise) | `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 34 pre V3 V5 V6` | `OK V4 34 pre`, `OK V3`, `OK V5`, `OK V6`, exit 0. `V4 34 post` fails only on gap 1's missing `disposition`, `disposition_reason` and `decided_at`, which the plan 42-02 continuation adds |

Portal GETs (1 of 5 allowed, 2026-12-16; none on 2026-10-16). The API key was read from `src/fomo/local_settings.py` with `ast` and kept in memory only.

| # | Path | Filters | HTTP status | Count | Field names |
|---|---|---|---|---|---|
| 1 | `https://observe.lco.global/api/requestgroups/` | `proposal=KEY2026B-004`, `limit=1` | 200 | 79 | `count`, `next`, `previous`, `results` |

No management command other than `test` was run. No notebook was executed. No file in the repository other than this report was written. The finalise run after the Phase 42 checkpoint 2026-12-16 ran only the fingerprint and `42-check.sh`: no test, no snapshot, no portal GET.

---

_Verified: 2026-12-16T23:18:54Z (finalised after the Phase 42 checkpoint 2026-12-16; continuation 2026-12-16T22:05:00Z; first written 2026-10-16T16:05:00Z)_
_Verifier: Claude (gsd-verifier, Phase 42 dispatch)_
