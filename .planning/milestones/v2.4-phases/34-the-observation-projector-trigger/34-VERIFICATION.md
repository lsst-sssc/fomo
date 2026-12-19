---
phase: 34-the-observation-projector-trigger
verified: 2026-12-18T23:20:00Z
status: gaps_found
score: "91/94 must-haves verified (12 superseded, listed under superseded: -- 3 whole truths out of the count and 9 split parts; 1 deferred to Phase 37 out of the count; 2 failed in gap G-34-R1, recorded at the Phase 42 checkpoint 2026-12-16 and still true; 1 human, SC4a, still open; score rule as confirmed at the Phase 42 checkpoint)"
covered_files: [".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-01-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-01-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-02-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-02-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-03-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-03-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-04-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-04-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-05-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-05-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-06-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-06-SUMMARY.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-07-PLAN.md", ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-07-SUMMARY.md", "docs/notebooks.rst", "docs/notebooks/fomo_nb_utils.py", "docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb", "docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb", "docs/notebooks/pre_executed/project_observation_calendar_demo.sched06-baseline.json", "docs/notebooks/pre_executed/sync_gemini_observation_calendar_demo.ipynb", "docs/runbooks/telescope_runs_calendar.rst", "solsys_code/allocation_projector.py", "solsys_code/apps.py", "solsys_code/calendar_utils.py", "solsys_code/campaign_attribution.py", "solsys_code/constants.py", "solsys_code/management/commands/backfill_lco_observations.py", "solsys_code/management/commands/project_observation_calendar.py", "solsys_code/management/commands/sync_gemini_observation_calendar.py", "solsys_code/models.py", "solsys_code/observation_blocks.py", "solsys_code/observation_projector.py", "solsys_code/status_vocabulary.py", "solsys_code/templatetags/calendar_display_extras.py", "solsys_code/tests/test_backfill_lco_observations.py", "solsys_code/tests/test_calendar_display_extras.py", "solsys_code/tests/test_calendar_template.py", "solsys_code/tests/test_calendar_utils.py", "solsys_code/tests/test_campaign_attribution.py", "solsys_code/tests/test_observation_blocks.py", "solsys_code/tests/test_observation_projector.py", "solsys_code/tests/test_observation_projector_signals.py", "solsys_code/tests/test_pre_executed_notebooks.py", "solsys_code/tests/test_project_observation_calendar.py", "solsys_code/tests/test_projector_demo_notebook.py", "solsys_code/tests/test_status_vocabulary.py", "solsys_code/unattended.py", "src/templates/tom_calendar/partials/calendar.html", "src/templates/tom_calendar/partials/event_form.html"]
covered_digest: "v3:sha256:fa77fbf14831c991c586672c3a8004cccdf6e7b10f0e88e8a65b37c69fd75bee"
behavior_unverified: 0
overrides_applied: 0
overrides: []
re_verification:
  previous_status: gaps_found
  previous_score: "91/94 must-haves verified (12 superseded, listed under superseded: -- 3 whole truths out of the count and 9 split parts; 1 deferred to Phase 37 out of the count; 2 failed in gap G-34-R1, recorded by the developer; 1 human, SC4a, left open at the Phase 42 checkpoint 2026-12-16; score rule confirmed at that checkpoint)"
  previous_verified: 2026-12-16T23:18:54Z
  trigger: "Phase 42 re-verification against v2.5 HEAD 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014 (Phase 42.1 re-run, full mode; previous report verified 2026-12-16T23:18:54Z at trigger 1003b8d3)"
  gaps_closed: []
  gaps_remaining:
    - "G-34-R1: the demo notebook calls the committed 2026-09-15 baseline JSON the SCHED-06 closure evidence (34-04 truth 6, 34-07 truth 4); recorded at the Phase 42 checkpoint 2026-12-16; the notebook and the JSON are unchanged since 1003b8d3"
  regressions: []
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
    - "Phase 42 finalise after the Phase 42 checkpoint 2026-12-16 (HEAD 643ba5c4, code still at BASE 1003b8d3, 2026-12-16T23:18:54Z): gaps_found 91/94; score rule confirmed; superseded entries 1-12 agreed; gap G-34-R1 recorded; human item 2 passed; human item 1 left open"
    - "Phase 42.1 re-run, full mode (this report; HEAD 1e21ff83, code head 0d8fa71b, 2026-12-18T23:20:00Z): gaps_found 91/94; every truth re-derived at the code head; no truth superseded by FIX-16 to FIX-19; G-34-R1 carried as recorded; human item 1 still open (record 4463881 reached [S] in a logged tick on 2026-12-18, record 4472599 still [Q]); advisories 6 and 7 new"
gaps:
  - truth: "34-04-PLAN.md truth 6: 'The notebook carries a SCHED-06 baseline section: a committed snapshot of each pending KEY2026B-004 record's status, schedule fields and event span/title, with the instruction that only TOM's own updatestatus is run between the baseline and the re-execution (D-20).' together with the part of 34-07-PLAN.md truth 4 that v2.5 did not change: 'The notebook's own prose matches its own output'."
    status: partial
    reason: "Unchanged since the Phase 42 report: `git diff --quiet 1003b8d3 0d8fa71b -- docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb docs/notebooks/pre_executed/project_observation_calendar_demo.sched06-baseline.json` exits 0. The SCHED-06 section still prints a committed snapshot with each record's status, schedule fields and event span/title, but (a) the D-20 instruction is gone and (b) the notebook's prose names the committed JSON as the evidence of SCHED-06's 2026-09-12 closure, which its own output contradicts. Markdown cell 6a9bd576 (ipynb line 1859) says the baseline JSON 'is that evidence'; the closing table cell 35debc54 (its output, ipynb line 1898) says 'the committed baseline JSON is the evidence'; cell 250b5d0b prints captured_at='2026-09-15T15:04:51.716779+00:00' and the stage tally placed 12, queued 38. The JSON at HEAD (last commit 5eb27183, plan 35-11, 2026-09-15) holds 50 records and neither 4378046 nor 4378332, the two records whose narrowing closed SCHED-06 (34-UAT.md test 3; python3 -I json read at HEAD 2026-12-18). The closure evidence is the 34-04 capture (a87f5f85: captured_at 2026-09-11T04:44:59Z, 74 records, both present), which exists only in git history. The prose was written by plan 37.1-06 (753b647e), a v2.4 change; no FIX, v2.5 D-nn or recorded approval covers it."
    artifacts:
      - path: "docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb"
        issue: "cells 6a9bd576 and 35debc54 call the committed baseline JSON the SCHED-06 closure evidence; cell 250b5d0b's own output (captured_at 2026-09-15, 50 records) shows it postdates the closure and lacks the two narrowed records"
      - path: "docs/notebooks/pre_executed/project_observation_calendar_demo.sched06-baseline.json"
        issue: "captured_at 2026-09-15T15:04:51Z, record_count 50; keys 4378046 and 4378332 absent; last commit 5eb27183 (35-11)"
    missing:
      - "Say in the SCHED-06 prose and the closing table that the committed JSON is the 2026-09-15 snapshot of the records still pending then, and that the closure evidence is the 2026-09-11T04:44:59Z capture in git history (a87f5f85) plus 34-UAT.md test 3; or restore that capture as a second, read-only file. Re-execute the notebook under the CLAUDE.md paired-docs rule"
      - "Either restore a one-line note on how a future re-check would be run (the D-20 rule, now that the unattended runner does the status refresh and the sweep every tick), or record that the instruction was retired when SCHED-06 closed"
    proposed_disposition: record
    proposed_reason: "wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it"
    disposition: recorded
    disposition_reason: "wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it"
    decided_at: "2026-12-19T00:39:23Z"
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
    replacement_proved_by: "test_takeover_cells_show_real_work_or_say_nothing_was_left, test_notebook_names_which_database_the_run_used (solsys_code.tests.test_projector_demo_notebook); test_pre_executed_notebooks green in 42.1-BASELINE.md"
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
    evidence: "v2.4-ROADMAP.md line 211 (Phase 34 scope note): 'Title prefixes ship provisionally here ...; Phase 37 owns the final vocabulary.' Re-tested at HEAD 2026-12-18: Phase 37 Plan 07 retired the bracket-word prefixes (solsys_code/status_vocabulary.py:170); the reconciler and classical producers write [C]/[W]/[X]/[F], which keep the terminal ring (test_all_pre_existing_bracket_word_assertions_still_hold, test_cancelled_returns_terminal_box_shadow, test_weathered_returns_terminal_box_shadow pass in this run); 0 of 798 events carry a bracket-word title (snapshot 2026-12-18T23:11:34Z). FIX-19 moved the two ring strings into the named constants QUEUED_RING_CSS and TERMINAL_RING_CSS with the same values (calendar_display_extras.py:193, :200; test_ring_constants_are_what_status_border_css_returns_and_the_test_pins). Not counted in the score."
advisory:
  - finding: "Re-derived from the old advisory 1: PROJ-06's tested contract is the marker and the telescope token both inside title[:16], not a 16-character title. Every one of the 746 facility-URL events meets it (snapshot 2026-12-18T23:11:34Z); the longest such title is 38 characters; over 120 probe events covering every token form and every marker the widest marker plus token is 11 characters (scratch probe test_width_of_every_token_form_in_title_head)."
    category: other
    reason: "Restated with HEAD numbers so a later MAX(LENGTH(title)) is not read as a PROJ-06 regression."
    evidence_status: "re-derived at HEAD (snapshot plus probe)"
  - finding: "docs/runbooks/telescope_runs_calendar.rst:165-166 still lists 'a marked event on the original window if the record expires, is cancelled, or fails' as a stage of the narrowing. Since FIX-14 a request cancelled with no block has no event, and a cancelled request with a block is drawn over the block. The [C] marker row (runbook:271-292) is correct. 42.1 did not touch these lines."
    category: other
    reason: "A residue of FIX-14's paired runbook update, outside Phase 34's own must-haves (34-04 truth 9 still holds). Fix with the next runbook edit."
    evidence_status: "file:line read at HEAD 2026-12-18"
  - finding: "docs/runbooks/telescope_runs_calendar.rst:3378-3382 (troubleshooting) says a record whose observed-telescope lookup has not succeeded 'keeps its coarse aperture-class label'. Since FIX-12 it keeps its request token (LCO-1m0 or the restricted site). 42.1 did not touch these lines."
    category: other
    reason: "A residue of FIX-12's paired docs; 34-04 truth 14 (troubleshooting names unprojectable and site_lookup_failed, no [UNVERIFIED]) still holds."
    evidence_status: "file:line read at HEAD 2026-12-18"
  - finding: "Restated 2026-12-18. The unattended runner keeps ticking on this checkout. In the log since the Phase 42 report (/var/log/fomo/unattended.log and its rotated copies, read 2026-12-18T23:1xZ): 197 START lines from 2026-12-16T22:00:03Z to 2026-12-18T23:00:03Z and 198 END lines, every END exit=0, and no 'lock held' line after the 2026-12-16 stall the Phase 42 report recorded (the last of the 19 in the retained logs is 2026-12-16T08:30:01-08:00). Since 42.1 (FIX-16) a stalled portal read in the status refresh raises after 10 seconds per socket wait and fails that step instead of holding the lock (test_both_portal_reads_pass_the_per_request_timeout passes in this run)."
    category: other
    reason: "Operations and Phase 36 scope, not a Phase 34 must-have. It matters to human item 1: while a tick holds the lock nothing refreshes, and a record placed and observed during a stall jumps from [Q] straight to [O]."
    evidence_status: "log read 2026-12-18 (counted with a scratch script); nothing changed"
  - finding: "34-01 truths 12 and 18 say the receiver 'returns immediately' for a non-LCO/SOAR record and that such a save 'writes no calendar event at all'. Since Phase 35 (35-CONTEXT.md D-11; 35-REVIEW WR-01, NF-04) the receiver goes on to re-project every linked CampaignRun for any facility, so a Gemini record linked to a run can retire or restore that run's ALLOC nights. An unlinked Gemini save writes no event (probe test_an_unlinked_gemini_save_writes_no_calendar_event, this run), and no Gemini record ever gets a projector event of its own."
    category: other
    reason: "A deliberate v2.4 extension by a later phase; both truths are counted as verified on their projector-event meaning, and this records the wording difference."
    evidence_status: "code read (observation_projector.py:821-940) and test_gemini_record_save_still_reprojects_its_linked_run (passes in this run)"
  - finding: "New in this run. src/templates/tom_calendar/partials/event_form.html:176, a template comment written in Phase 27 (e22461db, 2026-07-30), still names 'raw sync_lco_observation_calendar/sync_gemini_observation_calendar/ load_telescope_runs output' as a pipeline whose events carry no run link. The command was retired in Phase 34; the same text is in the comparison fixture solsys_code/tests/data/event_form_vs_tomtoolkit_3_1_0.diff:92. It is a comment, not rendered output; the Phase 42 report's SC 5 evidence said mentions remain only in docs/design/ and the projector notebook, and missed this one."
    category: other
    reason: "Outside SC 5's own scope (the command, its tests, its runbook section and its notebook are gone, and no operator reads the template comment). Fix with the next edit of event_form.html, together with its comparison fixture."
    evidence_status: "git grep -n sync_lco_observation_calendar at HEAD 2026-12-18; git log -L176,176 on event_form.html"
  - finding: "New in this run. Record 4408528 (11P, KEY2026B-004, COMPLETED with no stored block, event '[O] LCO-1m0 11P' over its request window; snapshot 2026-12-18T23:12:20Z) is the only COMPLETED LCO record without an observed site. Its one-time observed-site lookup fails on every tick: the line \"observation_id='4408528': observed-site lookup unavailable -- using fallback label.\" appears in 1,384 of the 1,386 ticks in the retained log (2026-12-02 to 2026-12-18), and each tick's project_sweep line counts it under site_lookup_failed: 1. So the sweep makes one portal read for this record on every tick with no end in sight."
    category: other
    reason: "This is the designed behaviour (34-02 truth 11: a failed lookup is retried on the next sweep), and the 34-02 prohibition's statement holds (no record whose site is stored is looked up again), so it is not a gap. It does touch that prohibition's stated reason ('a routine backstop must not grow into a per-record network call on every run forever') for a record whose lookup can never succeed. Why it fails would need a portal read, which this run did not make. A possible later change: stop retrying a COMPLETED record with no stored block after N failures, or store a 'no block' answer."
    evidence_status: "log count (scratch script) and snapshot 2026-12-18T23:12:20Z; no portal GET made"
human_verification:
  - test: "SC 4 / SCHED-06: watch a pending KEY2026B-004 record narrow queued -> placed -> observed over real nights with the unattended runner as the only actor (status_refresh through FomoLCOFacility, then the project_sweep step; discovery also creates the record and can update it)."
    expected: "The record's own event narrows to the block the status refresh stores, and the project_sweep line that follows reports updated: 0 for that record unless its one-time observed-site lookup ran in the same tick (then updated equals site_lookups). Title marker [Q] -> [S] -> [O]; the span follows scheduled_start/scheduled_end."
    why_human: "34-UAT.md test 3 (pass, 2026-09-12) exercised TOM's updatestatus with TOM's block rule. Phase 37.1 changed which block lands in scheduled_start/scheduled_end (observation_blocks.select_schedule_block through FomoLCOFacility in unattended.step_status_refresh), so the narrowing path is not unchanged in effect since that UAT (D-05, D-13). Phase 42.1 (FIX-16) added a 10-second timeout to the two GETs of FomoLCOFacility.get_observation_status() (observation_blocks.py:282-295, from solsys_code.constants.PORTAL_REQUEST_TIMEOUT_SECONDS): a successful read is unchanged in effect (the same two GETs, the same select_schedule_block rule; test_both_portal_reads_pass_the_per_request_timeout passes in this run), and a stalled read now raises after the timeout and fails the status_refresh step instead of holding the cron lock. TOM's own updatestatus uses TOM's LCOFacility (src/fomo/settings.py:284) and is untouched by 42.1. No single record has yet been seen at all three stages."
    checkpoint_answer: "open -- forward watch of a queued record on the branch calendar (Phase 42 checkpoint 2026-12-16; still open in this 42.1 re-run; the developer may answer it at the 42.1 checkpoint)"
    forward_check: "Progress at snapshot 2026-12-18T23:11:34Z. Record 4472599 (C/2026 W2) is still PENDING with no stored block and '[Q] LCO-1m0 C/2026 W2' over its request window 2026-12-18T04:47Z to 2026-12-19T16:47Z; its record was saved by the 23:00Z tick (modified 23:00:05Z) while its event was last changed on 2026-12-09T23:15:06Z, so that save wrote nothing. Record 4463881 (C/2026 C1), [Q] in the Phase 42 snapshot of 2026-12-16T21:57:28Z, is now PENDING with scheduled_start 2026-12-24T06:00:00Z and scheduled_end 2026-12-24T06:15:50Z and its event '[S] LCO-1m0 C/2026 C1' over exactly that block, modified 2026-12-18T22:30:34Z inside the logged tick 22:30:03Z to 22:32:57Z (exit=0), whose project_sweep line reads 'updated: 0, unchanged: 833'. That is pass condition 1 for 4463881. Pass condition 2 (a later snapshot showing it COMPLETED as '[O] <site>' over the stored block, written in a tick whose log has 'Observation change state hook: C/2026 C1 @ LCO from PENDING to COMPLETED' and a project_sweep line with updated equal to site_lookups) can be read after its block on 2026-12-24. Condition 3 (every record and event write inside a tick, no admin log entry, no manual command) is read over the same span. Keep watching 4472599 too; if it is placed and observed within one day, or expires, 4463881 is the record to close the item on."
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
**Verified:** 2026-12-18T23:20:00Z, at HEAD 1e21ff83 (code head 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014, the last commit outside `.planning/`; `git diff --name-only 0d8fa71b HEAD -- . ':(exclude).planning'` is empty). The previous report's trigger and the Phase 42 packet BASE is 1003b8d301535f510f8095277fd9b395cc493486; 28 files outside `.planning/` changed between it and the code head.
**Status:** gaps_found (gap G-34-R1, recorded by the developer at the Phase 42 checkpoint 2026-12-16 and still true at the code head; human item 1, SC4a, still open)
**Re-verification:** Phase 42.1 re-run, full mode (42.1 D-23; the addendum's section 5 delta mode does not apply). Every truth was re-derived at the code head. The previous report (2026-12-16T23:18:54Z, gaps_found 91/94) is used only for the carried items: the superseded entries, the deferred entry, the gap's recorded reason, human item 1, the prohibition verdicts and the checkpoint record.
**Suite evidence:** 42.1-BASELINE.md (suites run at 0cbec330, whose code equals the code head 0d8fa71b): unit suite `Ran 2708 tests in 21.602s, OK` (`--exclude-tag functional --exclude-tag ephemeris_segfault --parallel`), functional suite `Ran 15 tests in 11.982s, OK`, notebook guard `Ran 38 tests in 0.482s, OK`, django-test hook `Ran 2690 tests in 28.894s, OK`. My own targeted run: 12 modules, `Ran 838 tests in 5.056s, OK`.

## Goal Achievement

The projector still does what the goal says, at the code head. Phase 42.1 changed none of the projector's own files: `git log 1003b8d3..0d8fa71b` is empty for `observation_projector.py`, `project_observation_calendar.py`, `apps.py`, `status_vocabulary.py`, `unattended.py`, `models.py`, `allocation_projector.py`, `event_form.html`, the Gemini command, the projector and Gemini notebooks, the SCHED-06 baseline JSON and `docs/notebooks.rst`. It changed eleven covered files around them: timeouts on portal reads, the LCO telescope table, the unused-night dash and a second legend block. None of those changes alters a Phase 34 truth. None pins the 1-pixel dash or a single obscode per LCO site, so nothing new is superseded.

On a fresh read-only snapshot (2026-12-18T23:11:34Z) the developer database holds 833 LCO records, 820 of them `KEY2026B-004`. Each of the 746 records that is not a cancelled request without a block has exactly one event at its facility URL. The 87 cancelled-unplaced records have none, by FIX-14's approved exception. There are no duplicate URLs, and every companion row is linked and verified. A dry run of `project_queryset()` reports `created: 0, updated: 0, unchanged: 833, unprojectable: 0`. The runner is still ticking, with every logged tick since the Phase 42 report ending exit=0. On 2026-12-18 it narrowed one of the watched records, 4463881, from `[Q]` to `[S]` inside a logged tick. That record has not yet been observed, so human item 1 stays open.

The one thing wrong is unchanged: the demo notebook's SCHED-06 section calls the committed baseline JSON the evidence of SCHED-06's closure (G-34-R1). The developer recorded that gap at the Phase 42 checkpoint, and it is carried with the developer's reason.

### Observable Truths

Columns: **R** = re-derived at the code head (test, code, snapshot, probe or committed output); **C** = carried forward from a UAT test, with the check that its code path is unchanged in effect.

#### Roadmap success criteria and the old deferred item

| # | Truth | Status | Evidence | R/C |
|---|-------|--------|----------|-----|
| SC1 | Every LCO/SOAR record has exactly one event keyed by its facility URL, spanning request window / placed block / observed block; proven across the real `KEY2026B-004` records; a terminal-negative record keeps a visibly marked event on its window night | VERIFIED (cancelled-unplaced part superseded, FIX-14) | Snapshot 2026-12-18T23:11:34Z: 833 records; 746 non-cancelled-unplaced records each with exactly one event (0 with another count, 0 duplicate URLs), 0 cancelled-unplaced records with an event, every companion row linked to its record and `is_verified`; dry run `unchanged: 833`, so every event equals the projector's own fields. Status x marker: COMPLETED with block `[O]` 453, COMPLETED no block `[O]` 1, PENDING with block `[S]` 24, PENDING no block `[Q]` 47, WINDOW_EXPIRED no block `[X]` 211 (over the request window), WINDOW_EXPIRED with block `[o]` 9 (FIX-15), FAILURE_LIMIT_REACHED `[F]` 1, CANCELED no block: no event 87 (FIX-14). The corpus is 820 `KEY2026B-004` records now, not 146; the claim holds over all of them | R |
| SC2 | Saving a record updates its event with no command, including the schedule-only save and the `updatestatus` path; a no-change save writes nothing; a projector error is logged, never aborts the save | VERIFIED | Behaviour-dependent; proved by tests passing in my run: `test_schedule_only_save_narrows_the_same_event_row`, `test_updatestatus_narrows_the_event_with_no_command_run`, `test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn`, `test_raising_projector_does_not_block_a_save`, `test_linked_run_lookup_raising_does_not_abort_the_records_own_save_or_projection`. Live supporting evidence (snapshot 2026-12-18T23:11:34Z): record 4472599 was saved by the 23:00Z tick (`modified` 23:00:05Z) and its event is unchanged since 2026-12-09T23:15:06Z; record 4463881's event was rewritten to `[S]` at 22:30:34Z inside the 22:30Z tick, whose project_sweep line reports `updated: 0`, so the save itself did the write | R |
| SC3 | One sweep command re-projects any set (`--dry-run`, per-record failures isolated); a second sweep reports everything unchanged; nothing outside the projector's key namespace is touched | VERIFIED | `TestDryRun`, `TestFailureIsolation`, `test_second_sweep_over_unchanged_data_reports_created_zero_updated_zero`, `TestNamespaceIsolation` (both modules) pass. Snapshot: 798 events, 746 at facility URLs, RUN: 22, ALLOC: 30, GEM: 0, blank 0, other 0; the dry run over 833 records reports 0 created/updated. Every logged tick's project_sweep line since the Phase 42 report reads `created: 0` | R |
| SC4a | Over real nights a user watches a `KEY2026B-004` record's event narrow queued -> scheduled -> observed with nobody running anything | HUMAN (still open) | 34-UAT.md test 3 passed on 2026-09-12 through TOM's `updatestatus`. The block-selection part of the runner's path changed in Phase 37.1, so that evidence is not carried (D-05). New since the Phase 42 report: record 4463881 went `[Q]` -> `[S]` in the 22:30Z tick of 2026-12-18 (pass condition 1 of the forward check). It is not yet observed; see Human Verification 1 | - |
| SC4b | Every event title is short enough to read in a month cell | VERIFIED | `test_marker_and_token_within_first_16_characters` passes; scratch probe `test_width_of_every_token_form_in_title_head` (120 events, every marker over 12 token forms, including the 0.4-metre forms) passes, widest marker plus token 11 characters; all 746 live titles have both inside `title[:16]`, longest title 38; calendar.html:301 and :334 still truncate at 18 and 16 | R |
| SC5 | `sync_lco_observation_calendar` no longer exists; the same events come from the projector and sweep in the same key namespace; runbook, notebook and tests migrated, not duplicated; `sync_gemini_observation_calendar` stays submission-echo with its caveat documented | VERIFIED | No command module, test module or notebook (`ls` of `solsys_code/management/commands/`, `solsys_code/tests/`, `docs/notebooks/pre_executed/`); `git grep` finds the name only in `docs/design/` history pages, the projector notebook's statement that it replaced the old notebook (cell 35debc54), and a Phase 27 template comment (advisory 6). Events keyed by `facility.get_observation_url()` (`observation_projector.event_url`, :272). Runbook "How do LCO/SOAR queue observations get onto the calendar?" (:149) and "When would I run the sweep?" (:400); Gemini caveat at runbook:925-935 and in `sync_gemini_observation_calendar_demo.ipynb` cell b3a86c05; the Gemini command's last change is 5e9ab1ba (2026-06-27) | R |
| V1 | (Old `deferred:`, re-tested) The two title-prefix vocabularies are unified into one vocabulary | VERIFIED | `solsys_code/status_vocabulary.py`: `MARKER` (:68), `LABEL` (:83), `LEGEND` (:103), `STAGE_MARKER` (:123), `FAILURE_MARKER_BY_STATUS` (:135), `RING_QUEUED_STATES`/`RING_TERMINAL_STATES` (:158-159), `state_for_title()` (:202); the projector (`observation_projector.py:49`), `status_border_css()` and both legend tags read only from it (the new `status_ring_legend()` builds its captions from `LEGEND`, `MARKER` and the ring sets); `test_status_vocabulary` passes; 0 bracket-word titles (snapshot 2026-12-18T23:11:34Z) | R |

#### 34-01 (projector and receivers)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 01-1 | A save creates or updates exactly one event at the facility URL, no command | VERIFIED (cancelled-unplaced part superseded) | `test_create_projects_a_queued_event_over_the_request_window`, `test_schedule_only_save_narrows_the_same_event_row`; SC1 snapshot | R |
| 01-2 | Span follows stage: request window while both schedule fields are null, the block once both are set | VERIFIED | `test_queued_spans_request_window_and_titles_q`, `test_placed_spans_block_and_titles_s`; `calendar_utils.record_time_window` (:608) | R |
| 01-3 | A failure-state record keeps its window and a visible marker, never dropped or unmarked | VERIFIED (cancelled-unplaced and `[o]` parts superseded) | `test_window_expired_keeps_full_window_and_titles_x`, `test_canceled_holding_a_block_spans_the_block_and_titles_c`, `test_failure_limit_reached_keeps_full_window_and_titles_f`, `test_not_attempted_keeps_full_window_and_titles_f`, `test_other_failed_states_without_a_block_keep_their_marked_event`; snapshot: 211 `[X]` over the request window, 1 `[F]` | R |
| 01-4 | Successful terminal with no block is `[O]` over the request window | VERIFIED | `test_completed_no_block_spans_request_window_and_titles_o_never_q`; snapshot: the one such record (4408528) is `[O] LCO-1m0 11P` over 2026-10-14T15:30Z to 2026-10-15T08:30Z (see advisory 7) | R |
| 01-5 | Every title has exactly one marker, form `[marker] <token> <target>`; observed is `[O]` | VERIFIED | `title_for()` (observation_projector.py:244); `test_observed_with_block_titles_o`, `test_titles_stay_marker_token_target_and_at_most_200_characters`; all 746 live titles start with one marker followed by the event's own telescope token | R |
| 01-6 | Half-set schedule projects as `[?]` over the request window | VERIFIED | `test_half_set_schedule_projects_as_question_mark_and_does_not_raise` | R |
| 01-7 | No usable window: unprojectable, nothing written, existing event untouched, save succeeds | VERIFIED | `test_missing_window_is_unprojectable_and_writes_no_event`, `test_missing_window_leaves_a_preexisting_event_untouched`, `test_unparsable_dates_is_unprojectable` | R |
| 01-8 | Nothing group-derived in title or description | VERIFIED | `test_grouped_record_sets_observation_group_and_omits_name_from_title_and_description` | R |
| 01-9 | Meta row carries `observation_record`, `observation_group`, `is_verified=True`, never the attribution link or stamps | VERIFIED | `write_event_meta()` (observation_projector.py:371-393) writes exactly those three fields; GC-02 re-marking changes the title only (`_remove_cancelled_unplaced_events`, :416); `test_existing_campaign_attribution_survives_projection_and_is_verified_becomes_true`, `test_a_staff_confirmed_event_is_kept_with_its_staff_fields_and_re_marked` | R |
| 01-10 | Deleting a record deletes its own event, only when the URL matches | VERIFIED | `receiver_on_record_delete` (:1038); `test_delete_deletes_owned_event_and_companion_row`, `test_delete_leaves_a_run_prefixed_companion_event_alive` | R |
| 01-11 | Group membership changes re-project only the `pk_set` records | VERIFIED | `TestGroupMembershipReceiver` passes | R |
| 01-12 | Receiver returns at once for `raw=True` and for non-LCO/SOAR, so Gemini stays with the submission-echo command | VERIFIED (wording note, advisory 5) | `test_raw_save_writes_no_calendar_event`; base projection guarded by `PROJECTED_FACILITIES` (:65); probe `test_an_unlinked_gemini_save_writes_no_calendar_event`; Phase 35's linked-run step continues for any facility | R |
| 01-13 | Touching windows give two separate events | VERIFIED | `test_two_records_whose_windows_exactly_abut_produce_two_separate_events` | R |
| 01-14 | Any projection order gives the same events; re-projection re-derives from the record alone | VERIFIED | No repo test; scratch probes `test_any_projection_order_gives_the_same_events` (pk, reversed and shuffled order over six records at every stage) and `test_reprojection_ignores_the_stored_event` (a tampered stored title and span, a status change by `QuerySet.update()`, one `project_record()`: the event matches `event_fields_for()` of the record) pass | R |
| 01-15 | Null schedule plus parseable window spans the window; neither is unprojectable | VERIFIED | `test_queued_spans_request_window_and_titles_q`, `test_missing_window_is_unprojectable_and_writes_no_event` | R |
| 01-16 | A placed block always wins, also when it abuts a window boundary | VERIFIED | No repo test for the abutting case; probe `test_block_wins_when_it_abuts_a_window_boundary` (block at window start, at window end, just after, just before: span equals the block, title `[S]`) passes | R |
| 01-17 | A no-change save writes nothing; `modified` untouched | VERIFIED | `test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn`, `test_updatestatus_event_span_matches_the_reloaded_record_no_churn`; live: record 4472599 saved 2026-12-18T23:00:05Z, its event unchanged since 2026-12-09 (snapshot 2026-12-18T23:11:34Z) | R |
| 01-18 | A non-LCO/SOAR save or a `raw=True` load writes no event | VERIFIED (wording note, advisory 5) | `test_raw_save_writes_no_calendar_event`, `test_gemini_record_added_to_group_writes_no_calendar_event`, probe `test_an_unlinked_gemini_save_writes_no_calendar_event` | R |
| 01-19 | Save-then-add and add-then-save leave the same links | VERIFIED | `test_group_add_after_save_sets_observation_group`; probe `test_save_then_add_and_add_then_save_leave_the_same_links` (both records end with the same `observation_record`, `observation_group` and `is_verified=True`) | R |
| 01-20 | A save rolled back leaves no event | VERIFIED | `test_record_saved_inside_a_rolled_back_transaction_leaves_no_event` | R |
| 01-21 | No HTTP call during a save | VERIFIED | `test_make_request_is_never_called_during_a_record_save`, `test_linked_run_reproject_makes_no_network_call` | R |
| 01-22 | A projection failure is logged, returns `unprojectable`, never escapes any of the three receivers | VERIFIED | `test_raising_projector_does_not_block_a_save`, `test_raising_projector_does_not_block_a_group_membership_change`, `test_raising_projector_does_not_block_a_delete`, `test_group_add_with_write_failure_logs_a_membership_specific_warning` | R |
| 01-B | (backstop) Two interleaved saves leave an event matching the record's final persisted state | VERIFIED | 34-UAT.md test 1 (pass, 2026-09-12): two overlapping real `updatestatus` runs, 0 `AttributeError`, 0 `unprojectable`. Path check: `git log -L` since 2026-09-12 shows `event_fields_for`, `record_time_window`, `coerce_schedule_datetime` and `insert_or_create_calendar_event` unchanged; `project_record` changed only by the FIX-14 branch (772b8045, 549fe919), which PENDING/COMPLETED records never take; `receiver_on_record_save` gained only the Phase 35/37.1 linked-run step after the base projection. TOM's `updatestatus` uses TOM's own `LCOFacility` (settings.py:284), so 42.1's timeout does not touch this path; nothing in the path changed between 1003b8d3 and the code head | C |

#### 34-02 (sweep command, retirement, observed-site lookup)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 02-1 | Bare sweep projects every LCO/SOAR record and prints the per-facility counters | VERIFIED | `test_bare_invocation_projects_every_record_and_prints_full_summary`; summary from `format_sweep_counters` (:549); the runner prints the same line every tick | R |
| 02-2 | `--proposal` exact codes; `--facility` narrows | VERIFIED | `TestProposalAndFacilityFiltering` passes | R |
| 02-3 | `--dry-run` writes nothing and does no site lookup | VERIFIED | `test_dry_run_writes_nothing_and_matches_the_subsequent_real_run`, `test_dry_run_performs_no_lookup_and_writes_nothing_to_parameters`, `test_a_dry_run_makes_no_took_data_lookup`; the command passes no hook in a dry run (project_observation_calendar.py:290) | R |
| 02-4 | A failing record is logged and skipped; the rest project; exit 0 | VERIFIED | `test_one_raising_record_is_reported_and_isolated_command_exits_0`, `test_write_failure_is_counted_unprojectable_not_updated` | R |
| 02-5 | A second sweep reports created 0 / updated 0 | VERIFIED | `test_second_sweep_over_unchanged_data_reports_created_zero_updated_zero`; snapshot dry run 0/0 over 833 | R |
| 02-6 | Counted action compares final fields with the event before the sweep touched it | VERIFIED | `project_queryset` reads `before` first (observation_projector.py:724) and counts `preview_calendar_event_action(before, fields)`; `test_first_sweep_resolves_site_once_and_counts_updated_and_site_lookups` | R |
| 02-7 | First sweep over a newly observed record: `updated`, `site_lookups: 1`; second: unchanged, no lookup | VERIFIED | the same test plus `test_second_sweep_issues_no_portal_call_and_reports_unchanged` | R |
| 02-8 | RUN:/GEM:/blank-url events untouched by a sweep | VERIFIED | `test_run_gem_and_blank_url_events_are_untouched_by_a_sweep` | R |
| 02-9 | Successful terminal: one lookup through the portal-block resolver, stored, never repeated | VERIFIED | `resolve_observed_site` (project_observation_calendar.py:101); `test_resolve_observed_site_returns_none_none_when_already_resolved`; since 37.1-16 the lookup reads the block that starts at the stored start (`test_the_observed_site_comes_from_the_block_the_records_times_came_from`). The resolver's portal read is `calendar_utils.resolve_placement_block` (:299), whose timeout now reads the shared constant at the same value, 10 (calendar_utils.py:107, :361) | R |
| 02-10 | Keys `observed_site`/`observed_telescope`/`observed_enclosure`, no collision with `site` | VERIFIED | `calendar_utils.OBSERVED_SITE_PARAMETER_KEYS` (:96); FIX-12's `request_site` is a separate key | R |
| 02-11 | Failed or unmapped lookup keeps the pre-lookup token, counted `site_lookup_failed`, retried | VERIFIED ('coarse' superseded, FIX-12) | `test_none_block_and_unmapped_pair_both_count_site_lookup_failed_and_are_retried`; live: record 4408528 is retried each tick and counted `site_lookup_failed: 1` (advisory 7) | R |
| 02-12 | Observed titles `[O] FTN` / `FTS` / `SOAR` / SITE-aperture | VERIFIED | `SITE_TELESCOPE_MAP` (calendar_utils.py:57); `test_observed_stage_with_stored_site_titles_the_observed_token`; probe titles `[O] FTN`, `[O] CPT-1m0`, `[O] TFN-0m4` | R |
| 02-13 | A successful-terminal record without a lookup keeps its pre-lookup token under `[O]` | VERIFIED ('coarse' superseded, FIX-12) | `test_observed_stage_with_no_stored_site_keeps_request_token`; live: 4408528 `[O] LCO-1m0 11P` | R |
| 02-14 | `sync_lco_observation_calendar` and its tests are gone; same events from projector and sweep, same namespace | VERIFIED | see SC5 | R |
| 02-15 | The retired command's helpers stay in `calendar_utils` and are reused | VERIFIED | the command imports `derive_telescope` and `resolve_placement_block` (project_observation_calendar.py:32-37); `derive_telescope` (calendar_utils.py:276) uses `aperture_class_from_telescope_code` (:133) and `SITE_TELESCOPE_MAP` | R |
| 02-16 | The old 38 tests' behaviours re-expressed | VERIFIED | 34-UAT.md test 9 classification (pass); at HEAD: no-churn (`test_projecting_unchanged_record_twice_reports_unchanged_with_no_modified_churn`), per-facility dispatch (`test_lco_and_soar_records_use_distinct_facility_instances_and_urls`), exact-code filter (`test_proposal_filter_matches_exact_code_only`), failure-marker priority (`test_failure_marker_wins_over_stage_marker_when_block_is_placed`), credential-free logging (`test_failure_message_is_fixed_and_never_leaks_exception_content`), all passing | R |
| 02-17 | FTN/FTS/SOAR labels still give a site-level attribution match | VERIFIED | `test_telescope_match_d07_renamed_observed_labels_still_resolve_site_level` passes; `campaign_attribution.OBSERVED_TELESCOPE_OBSCODES` (:80) unchanged by 42.1. FIX-18 retired the one-entry site table and added six 0.4-metre pairs to `LCO_SITE_CLASS_OBSCODES`, but the three labels resolve through the label-keyed table before that step; FTN F65 and FTS E10 also sit at their pairs in `LCO_SITE_CLASS_OBSCODES`, pinned by `TestLcoTelescopeTable` (including the new `test_every_lco_site_telescope_map_pair_is_listed`) | R |
| 02-18 | Site-lookup failure message names only the observation_id | VERIFIED | fixed f-strings at project_observation_calendar.py:94 and :181; `test_failure_message_is_fixed_and_never_leaks_exception_content`; the live log line for 4408528 carries only the id | R |
| 02-19 | Sweep order does not change the events; pk order | VERIFIED | `test_rows_are_returned_in_primary_key_order`; probe `test_sweep_input_order_does_not_change_rows_or_events` (`pk`, `-pk` and random input order: same rows in pk order, same events, same counters) | R |
| 02-20 | Empty record set: all counters zero, exit 0 | VERIFIED | `test_empty_record_set_reports_every_counter_zero` | R |
| 02-B | (backstop) An interrupted sweep leaves processed records correct; a re-run converges with no repair | VERIFIED | Held-out probe `test_interrupted_sweep_then_rerun_converges`: six `[Q]` records moved to COMPLETED with `QuerySet.update()`, the sweep stopped by `KeyboardInterrupt` on the 4th record: the first three `[O]` over the block, the last three still `[Q]`; re-run `created: 0, updated: 3, unchanged: 3`; dry run after it `unchanged: 6` | R |

#### 34-03 (calendar display)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 03-1 | Rings: `[Q]` queued; `[X]`/`[C]`/`[F]` terminal; `[S]`/`[O]` none | VERIFIED | `TestProjectorMarkerRings` passes; FIX-19 moved the two ring strings into `QUEUED_RING_CSS` and `TERMINAL_RING_CSS` (calendar_display_extras.py:193, :200) with the same values, and `status_border_css()` returns them at the same three sites (`test_ring_constants_are_what_status_border_css_returns_and_the_test_pins`); `[o]` also terminal (FIX-15) | R |
| 03-2 | Legacy `[CANCELLED]`/`[WEATHERED]`/`[EXPIRED]`/`[FAILED]` keep matching | DEFERRED (Phase 37), not counted | see `deferred:` | - |
| 03-3 | The calendar page carries a legend, including `[?]` | VERIFIED | `{% observation_status_legend %}` at calendar.html:371, the marker block unchanged by 42.1; the new ring legend (`{% status_ring_legend %}`, :389) is a second block after it, not a replacement; `test_returns_ten_entries_covering_every_marker`, `test_calendar_page_renders_every_legend_marker_and_label`, `test_calendar_page_renders_the_status_ring_legend_after_the_markers` pass | R |
| 03-4 | The modal shows night n of N, group name and link, read at request time | VERIFIED | `observation_series_decoration` (calendar_display_extras.py:821) wired at event_form.html:215; `test_three_member_group_returns_name_index_size_and_links`. Since Phase 37 the block needs a logged-in viewer (`test_unattributed_group_hides_name_from_anonymous_viewer_but_shows_it_authenticated`; runbook:378-387) | R |
| 03-5 | Siblings numbered by window start | VERIFIED | `test_members_numbered_by_window_start_independent_of_pk_order` | R |
| 03-6 | Adding or removing a sibling never changes another's stored title | VERIFIED | `test_render_then_reproject_leaves_title_and_description_byte_identical`, `test_rendering_the_month_view_leaves_stored_titles_byte_identical` | R |
| 03-7 | Decoration returns None for no meta, no group, single member | VERIFIED | `test_returns_none_for_no_companion_row`, `test_returns_none_for_companion_row_with_no_group`, `test_returns_none_for_single_member_group`, `test_returns_none_for_non_calendar_event_value` | R |
| 03-8 | Campaign and series decorations render side by side | VERIFIED | `test_grouped_and_attributed_event_shows_both_decorations` | R |
| 03-9 | No per-event query fan-out | VERIFIED | `test_modal_query_count_does_not_grow_with_group_size`, `test_query_count_does_not_grow_with_number_of_attributed_events` | R |
| 03-10 | Month-cell `truncatechars` unchanged; marker and token readable | VERIFIED | calendar.html:301 (`:18`), :334 (`:16`); FIX-19 changed only the `.cal-event-unused` border and added the ring legend; see SC4b | R |

#### 34-04 (paired notebook, runbook, retirement docs)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 04-1 | Paired pre-executed notebook, registered in `docs/notebooks.rst` and CLAUDE.md's map | VERIFIED | docs/notebooks.rst:16; CLAUDE.md:172; 36 cells, code cells `execution_count` 1..20, 0 error outputs, `Resolved database: '/tmp/fomo-notebook-db-1la9bb4a/fomo_db.sqlite3'`; none of its paired modules changed between 1003b8d3 and the code head | R |
| 04-2 | The notebook snapshots every event's url, title, start, end and meta links before and after the first sweep, no migration script | VERIFIED ('shows a takeover' superseded) | cell 70c95ebf `snapshot_by_namespace()`, cells 65e111fa/05528b38 | R |
| 04-3 | RUN:/GEM:/blank-url sets identical across the sweep | VERIFIED | cell 05528b38 prints `unchanged: True` for RUN: (22), GEM: (0), blank-url (0) | R |
| 04-4 | Whole corpus reconciled, arithmetic shown, every record without an event explained | VERIFIED | cell 5b5a036e: `486 - 87 = 399; matches event count: True`, 87 counted as FIX-14 no-event-by-design, `unprojectable: 0` | R |
| 04-5 | First and second sweep lines printed together, second all zero | VERIFIED ('differ' superseded) | cell 556d2a9f prints both lines, second all zero per facility; `test_second_sweep_reports_zero_per_facility_segment` | R |
| 04-6 | SCHED-06 baseline section with committed snapshot and the updatestatus-only instruction | FAILED (gap G-34-R1, recorded) | snapshot present (cell 250b5d0b); instruction gone; prose (cells 6a9bd576, 35debc54) names the JSON as closure evidence it is not | R |
| 04-7 | 34-UAT.md records the baseline date and the watched nights | VERIFIED | 34-UAT.md:297-349 (baseline 2026-09-11T04:44Z; dated re-check table) | R |
| 04-8 | `sync_lco_observation_calendar_demo.ipynb` is gone | VERIFIED | not in `docs/notebooks/pre_executed/` | R |
| 04-9 | Runbook section replaced by projector-and-sweep narrative | VERIFIED | runbook:149-201 (narrowing, block rule) and :400-482 (flags, counters, when to run it); advisory 2 on :165-166 | R |
| 04-10 | Runbook documents the on-page marker legend | VERIFIED | runbook:318-329; FIX-19 rewrote the ring sentences (a grey ring for `[Q]`, a red ring for `[X]`, `[o]`, `[C]`, `[F]`, `[W]`, `[?]`) and the marker table's `[U]` row (:307-316), and the legend part still says the calendar carries its own legend of every marker | R |
| 04-11 | Runbook describes the Observation series block, read at request time | VERIFIED | runbook:364-387 | R |
| 04-12 | Runbook carries the one-time title change note | VERIFIED | runbook:389-398 | R |
| 04-13 | Cheat-sheet lists the sweep, not the retired command | VERIFIED | runbook:3270-3316 (`project_observation_calendar` at :3283) | R |
| 04-14 | Troubleshooting drops `[UNVERIFIED]`/`telescope_api_failed`, describes `unprojectable`/`site_lookup_failed` | VERIFIED | runbook:3371-3382; `telescope_api_failed` appears nowhere in the runbook (advisory 3 on the word 'coarse') | R |
| 04-15 | Gemini section and Gemini notebook state the no-read-back caveat | VERIFIED | runbook:925-935; notebook cell b3a86c05 (26 cells, code cells 1..13, 0 errors, fresh scratch database) | R |
| 04-16 | The Gemini command's behaviour is unchanged | VERIFIED | last commit to `sync_gemini_observation_calendar.py` is 5e9ab1ba (2026-06-27) | R |
| 04-17 | `campaign_lifecycle_demo.ipynb` resolves FTN/FTS/SOAR and scores a site-level match with executed output | VERIFIED | cell e3afd218 (index 24): `FTN -> obscode 'F65'`, `FTS -> obscode 'E10'`, `SOAR -> obscode 'I33'`, `FTN match level: 1.0`; its source and output are unchanged by 42.1 (only the markdown above it, cell 32a7b0c9, was reworded). The notebook now has 92 cells, code cells `execution_count` 1..45, 0 errors, `Resolved database: '/tmp/fomo-notebook-db-9nvzbb82/fomo_db.sqlite3'` (fresh scratch database) | R |
| 04-18 | The two folded todos are closed | VERIFIED | both under `.planning/todos/completed/` | R |

#### 34-05, 34-06, 34-07 (gap closures)

| # | Truth (short form) | Status | Evidence | R/C |
|---|---|---|---|---|
| 05-1 | A real `update_observation_status()` with ISO strings narrows the event, no `unprojectable` warning | VERIFIED | `test_updatestatus_narrows_the_event_with_no_command_run` (`assertNoLogs` WARNING) | R |
| 05-2 | `record_time_window()` returns aware UTC for datetimes and for portal strings | VERIFIED | `test_in_memory_instance_with_portal_iso_strings_returns_aware_utc_pair`, `TestCoerceScheduleDatetime` | R |
| 05-3 | An unparseable value raises and is counted `unprojectable` | VERIFIED | `test_unparseable_string_raises_value_error`, `test_updatestatus_with_unparseable_schedule_value_leaves_the_event_untouched` | R |
| 05-4 | The receiver still never raises | VERIFIED | `TestReceiverSafetyContract` | R |
| 05-5 | The updatestatus test feeds portal value types | VERIFIED | ISO `...Z` strings in `fake_get_observation_status` (test_observation_projector_signals.py, unchanged since 1003b8d3) | R |
| 06-1 | The notebook's receiver demo assigns portal ISO strings and the event narrows | VERIFIED | cell 67ba88e2: `assigned scheduled_start='2026-09-20T03:00:00Z'`, `[S]` then `[O]` over the block span, rolled back | R |
| 06-2 | Re-executable on a scratch copy without writing the developer database or the baseline, and says which database it used | VERIFIED | `setup_scratch_django(repo_root_path, mode='snapshot')`; no code cell writes the JSON; `test_notebook_names_which_database_the_run_used` | R |
| 06-3 | The baseline JSON is byte-identical after this plan (the 2026-09-11 evidence) | VERIFIED (scoped to the plan) | git: a87f5f85 (34-04) to 5eb27183 (35-11) with no commit between, so 34-06 and 34-07 left it as committed. The 35-11 rewrite was the re-execution 34-UAT.md asked for; the notebook prose about it is gap G-34-R1 | R |
| 06-4 | The developer database was unmodified by this plan | VERIFIED | 34-UAT.md test 28 (pass); a statement about the plan's own run, which no later code can change | C |
| 06-5 | A real updatestatus run on a copy logs no `unprojectable`; the dry run that follows reports `updated: 0` | VERIFIED | 34-UAT.md test 29 (pass). Path check as for 01-B (coercion, window and write helpers unchanged since 2026-09-12; TOM's `updatestatus` path untouched by 42.1); the same contract is pinned at HEAD by `test_updatestatus_narrows_the_event_with_no_command_run` | C |
| 06-6 | Runbook checked and outcome recorded | VERIFIED | 34-06-SUMMARY.md:14, :121; 34-UAT.md test 2 (pass) | R |
| 07-1 | Takeover cell shows a non-zero re-titled count | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-2 | First and second sweep lines differ | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-3 | Cells raise when nothing was taken over | SUPERSEDED (not counted) | Phase 40 D-03/D-04 | - |
| 07-4 | The notebook's prose matches its output; closing table carries this run's numbers | FAILED (gap G-34-R1, recorded; 're-titled pair' part superseded) | the closing table carries `0 of 399` and a first-sweep created+updated total of 0 (matches its cells); the SCHED-06 prose and table row contradict cell 250b5d0b's output | R |
| 07-5 | Baseline JSON byte-identical after this plan | VERIFIED (scoped to the plan) | as 06-3 | R |
| 07-6 | Developer database unmodified by this plan | VERIFIED | 34-UAT.md test 35 (pass); a statement about the plan's own run | C |
| 07-7 | The guard passes on the committed notebook and fails on a copy with the takeover evidence emptied | VERIFIED | committed: `Ran 5 tests`, `OK`; with `FOMO_DEMO_NOTEBOOK_PATH` at a scratch copy (with its baseline JSON) whose cell 05528b38 outputs were emptied: `FAIL: test_takeover_cells_show_real_work_or_say_nothing_was_left`, `Ran 5 tests`, `FAILED (failures=1)` | R |
| 07-8 | Runbook checked and outcome recorded | VERIFIED | 34-07-SUMMARY.md:102-105, :134; 34-UAT.md test 37 (pass) | R |

**Score:** 91/94 must-haves verified (12 superseded, listed under superseded:). Counted: 6 success-criterion rows (SC 4 split into 4a and 4b), the old deferred item, and 87 plan truths (34-01: 23, 34-02: 21, 34-03: 9, 34-04: 18, 34-05: 5, 34-06: 6, 34-07: 5). Not counted: 3 whole truths superseded (07-1, 07-2, 07-3) and 1 deferred to Phase 37 (03-2). Not verified: 04-6 and 07-4 (gap G-34-R1) and SC4a (human). The other 9 superseded entries are parts of truths that stay counted on their remaining wording. The behaviour-dependent truths (SC2, 01-14, 01-17, 01-20, 01-22, 02-B, 05-1) each rest on a named passing test or probe, so none is present-but-unproved (`behavior_unverified: 0`). Score rule: the ledger's `score_rule:` line, confirmed at the Phase 42 checkpoint 2026-12-16. Four truths (01-B, 06-4, 06-5, 07-6) are carried from 34-UAT tests with their path checks; all others were re-derived at the code head.

### Superseded

Twelve entries, all in the `superseded:` frontmatter list with `counted_against_score: false`. They were agreed at the Phase 42 checkpoint 2026-12-16 and are re-checked here, not re-asked (addendum section 7). Each FIX id is still a `**FIX-NN**` line in `.planning/REQUIREMENTS.md`, the debug approval block still carries `approved_at: 2026-10-13T04:21:50Z`, and every named replacement test exists at the code head. I did not re-check the replacement behaviour (D-03).

No new entry. FIX-16 to FIX-19 change no Phase 34 truth. No Phase 34 must-have pins the unused-night dash (that is Phase 37's), and none rests on a single obscode per LCO site: 02-17 and 04-17 resolve FTN/FTS/SOAR through the label-keyed `OBSERVED_TELESCOPE_OBSCODES`, which FIX-18 left alone.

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
| 9 | 34-07 truth 1 | whole | Phase 40 D-03, D-04 | same | guard test, which fails on an emptied copy (this run) |
| 10 | 34-07 truth 2 | whole | Phase 40 D-03, D-04 | same | same |
| 11 | 34-07 truth 3 | whole | Phase 40 D-03, D-04 | same | same |
| 12 | 34-07 truth 4 | 'quotes this run's observed re-titled pair' | Phase 40 D-03, D-04 | same | same |

Entries 7-12: plan 37.1-06 (UAT gap G-37.1-3, user-confirmed in 37.1-UAT.md test 4) first moved this notebook onto a read-only snapshot of a database that was already taken over on 2026-09-14. Phase 40's D-03 then kept that snapshot as the reference pattern, and D-04 made it the rule for every notebook. The takeover evidence 34-07 asked for therefore exists only in git history (37ffe2bc, 87577504).

### What changed since the last pass

Start: the packet's eleven covered files changed between 1003b8d3 and 0d8fa71b (`git diff --name-only 1003b8d3 0d8fa71b -- . ':(exclude).planning'` lists 28 files; eleven of them are in the previous report's `covered_files`). Each, with what changed and the Phase 34 truths that read it:

- `solsys_code/observation_blocks.py` (FIX-16, D-22): both GETs in `ScheduleBlockRuleMixin.get_observation_status()` now pass `timeout=_API_TIMEOUT_SECONDS`, which is `solsys_code.constants.PORTAL_REQUEST_TIMEOUT_SECONDS` (10); the docstring names the exceptions. A successful read is unchanged in effect: the same two GETs, the same `select_schedule_block` rule (`git diff` shows only the keyword, the import, the constant and comments). This is the runner's status-refresh path that human item 1 watches; no counted truth rests on it. `test_both_portal_reads_pass_the_per_request_timeout` and `test_the_per_request_timeout_is_ten_seconds` pass in my run.
- `solsys_code/calendar_utils.py` (IN-04): `_API_TIMEOUT_SECONDS` now reads the shared constant; its value is still 10. `record_time_window`, `coerce_schedule_datetime`, `insert_or_create_calendar_event`, `derive_telescope`, `SITE_TELESCOPE_MAP` and `OBSERVED_SITE_PARAMETER_KEYS` are unchanged. Truths 01-2, 02-9, 02-10, 02-12, 02-15 and 05-2 still hold.
- `solsys_code/management/commands/backfill_lco_observations.py` (FIX-16, D-22, D-24): a 30-second timeout on each request-group listing page, plus docstrings. No Phase 34 truth rests on it. It was covered only because human item 1 cites the discovery step, which is unchanged apart from the timeout.
- `solsys_code/campaign_attribution.py` (FIX-18, D-18, D-19): the one-entry `{'coj': 'E10'}` site table is gone; `LCO_SITE_CLASS_OBSCODES` gains six 0.4-metre pairs (13 pairs, 26 obscodes); `_lco_site_and_class` is now the public `lco_site_and_class`. `OBSERVED_TELESCOPE_OBSCODES` (:80) and `_extract_lco_site_code` (:329) are unchanged. 02-17 still holds (test passes). The title's telescope token comes from `observation_projector.telescope_token()` (:214), which does not read this module.
- `solsys_code/templatetags/calendar_display_extras.py` and `src/templates/tom_calendar/partials/calendar.html` (FIX-19, D-21): the ring strings are named constants with unchanged values; a new `status_ring_legend()` tag; the `.cal-event-unused` border is `2px dashed currentColor`; a `.cal-legend-ring` swatch; the ring legend is a second block after the unchanged marker legend. 03-1, 03-3 and 03-10 still hold; no Phase 34 truth pins the dash.
- `solsys_code/tests/test_calendar_display_extras.py`, `test_calendar_template.py`, `test_campaign_attribution.py`: 42.1 added `TestUnusedNightDashContrast`, `TestStatusRingLegend`, `test_the_unused_rule_declares_a_two_pixel_dash_in_the_text_colour`, `test_calendar_page_renders_the_status_ring_legend_after_the_markers`, `test_a_0m4_token_reaches_the_site_tier_now_that_its_pair_is_listed`, `test_the_0m4_sets_are_the_developer_confirmed_lists` and `test_every_lco_site_telescope_map_pair_is_listed`, and removed `test_the_legacy_site_table_is_unchanged_for_gap_analysis`. No Phase 34 truth cited the removed test. Every test name this report cites exists at the code head (grep), and the three modules pass.
- `docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb`: 90 -> 92 cells. Source changed in cells 32a7b0c9 (markdown, index 23), gc-fix12-site-tier-md (25) and gc-fix12-site-tier (26), and in bbf027b0 (79); new cells 0485abb9 and b2d7e365 (77, 78); outputs changed only in ten code cells (scratch paths and dates). The 04-17 cell e3afd218 is unchanged in source and output. Execution counts 1..45, no errors (read from the committed JSON; not executed).
- `docs/runbooks/telescope_runs_calendar.rst` (160 insertions, 141 deletions): in Phase 34's sections only the `[U]` row (:312-315) and the legend paragraph (:321-329) changed (FIX-19). The other hunks are in the attribution passage (:1104), the unattended section (:2196-2400), "When nothing has appeared" (:2803), the gap section (:3216-3258) and three troubleshooting entries (:3599, :3764, :3798). None of them is a section a Phase 34 truth quotes. 04-9 to 04-15 hold at the new line numbers; advisories 2 and 3 are unchanged.

Read but not changed since 1003b8d3: the projector, the sweep command, `apps.py`, `status_vocabulary.py`, `unattended.py`, `models.py`, `allocation_projector.py`, `event_form.html`, the Gemini command and notebook, `docs/notebooks.rst`, `fomo_nb_utils.py`, the projector notebook and its baseline JSON. `solsys_code/constants.py` and `solsys_code/tests/test_observation_blocks.py` are added to the covered files because the human item now cites the shared timeout constant and its test.

The old advisories: 1, 2, 3 and 5 are re-derived above; 4 is restated with the log since 2026-12-16. Advisories 6 (a stale template comment) and 7 (a lookup retried every tick) are new. The old `deferred:` entry is re-tested above. The old `overrides:`, `user_deferred:` and flagged prohibitions: none existed.

### Requirements Coverage

Against `.planning/milestones/v2.4-REQUIREMENTS.md`, where all eleven ids read Complete.

| Requirement | Plans | Status | Evidence |
|---|---|---|---|
| PROJ-01 | 34-01, 34-02 | SATISFIED (FIX-14 exception) | SC1, 01-1, 01-13, 01-14; snapshot 746/746 one event each |
| PROJ-02 | 34-01, 34-05, 34-06 | SATISFIED | 01-2, 01-16, 05-1..05-5 |
| PROJ-03 | 34-01, 34-03 | SATISFIED (FIX-14 exception, FIX-15 marker) | 01-3, 03-1; live 211 `[X]`, 1 `[F]`, 9 `[o]` |
| PROJ-04 (Phase 34's title-stem clause; the carrier fields are Phase 33's) | 34-01, 34-03 | SATISFIED | 01-8, 01-9, 03-4..03-6. Mapped to two v2.4 phases, not orphaned |
| PROJ-05 | 34-01, 34-02, 34-03, 34-07 | SATISFIED | 01-17, 02-5, 02-8, 03-6; namespace counts in SC3 |
| PROJ-06 | 34-01, 34-03 | SATISFIED | SC4b, 03-10 |
| SCHED-06 | 34-04..34-07 | NEEDS HUMAN (still open) | SC4a; human item 1 (pass condition 1 now met on record 4463881) |
| TRIG-01 | 34-01, 34-05, 34-06 | SATISFIED | SC2, 01-1, 01-19; receivers in `apps.ready()` with `dispatch_uid` (apps.py:46-62) |
| TRIG-02 | 34-01, 34-05, 34-06 | SATISFIED | 01-20..01-22, 05-4 |
| TRIG-03 | 34-02, 34-04, 34-07 | SATISFIED | SC3, 02-1..02-B, 04-1 |
| ANNOT-03 | 34-02, 34-04, 34-07 | SATISFIED | SC5, 02-14, 04-8, 04-13, 04-15 |

Key links (from the plans' `must_haves.key_links`): `post_save` -> `receiver_on_record_save` -> `project_record` -> `insert_or_create_calendar_event` (WIRED, apps.py:46-50, observation_projector.py:821, :474); `project_record` -> `write_event_meta` (WIRED, :371); `SolsysCodeConfig.ready()` connects the three receivers (WIRED, apps.py:46-62); the m2m receiver (WIRED, :942); `telescope_token()` -> `CalendarEvent.telescope` and the title (WIRED, :214, :299). The 34-02 link `calendar_utils.OBSERVED_TELESCOPE_SITE_CODES` -> `campaign_attribution._extract_lco_site_code()` was replaced within v2.4 by Phase 34's own review fix (a4320946): attribution resolves the three labels through `OBSERVED_TELESCOPE_OBSCODES` (campaign_attribution.py:80), and `_extract_lco_site_code`'s docstring (:329-341) says so. The intent, a site-level match for FTN/FTS/SOAR, holds (02-17). The 34-03 links (`status_border_css()` -> the cell style, `observation_series_decoration()` -> event_form.html:215, the month view's prefetch) are WIRED and tested (03-1, 03-4, 03-9).

### Prohibitions

All fifteen are judgment-tier. The developer passed them at the Phase 42 checkpoint 2026-12-16 (human item 2), with the Phase 35 D-11 `sun_event()` extension accepted. I re-assessed each at the code head; none is flagged. Phase 42.1 touched none of their paths except the ring constants (same values), the new ring legend (constants and vocabulary text only, autoescaped) and the observed-site lookup's timeout (same value).

| Plan | Prohibition (short) | Verdict | Evidence at the code head |
|---|---|---|---|
| 34-01 | No network call or sun event in the post_save path | VERIFIED (Phase 42 checkpoint 2026-12-16; holds at the code head) | `test_make_request_is_never_called_during_a_record_save`, `test_linked_run_reproject_makes_no_network_call` pass; the Phase 35 linked-run step can call `sun_event()` when it mints a night (35-CONTEXT.md D-11, accepted) |
| 34-01 | Never touch an event outside its own namespace | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | `TestNamespaceIsolation`, `test_only_the_records_own_url_is_touched`, `test_confirmed_events_at_other_urls_keep_their_titles` pass |
| 34-01 | A projector failure never aborts the save | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | `TestReceiverSafetyContract`, `test_a_failing_linked_run_write_does_not_roll_back_the_records_own_save` pass |
| 34-01 | Never write the attribution link or its stamps | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | `write_event_meta` (:371-393) writes three fields only; GC-02 writes the title only |
| 34-02 | No portal exception text in any log or output | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | fixed messages at project_observation_calendar.py:94, :181; `test_failure_message_is_fixed_and_never_leaks_exception_content`; the live log line names only the id |
| 34-02 | `--dry-run` writes nothing | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | 02-3 |
| 34-02 | No repeat portal lookup once the site is stored | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | `test_second_sweep_issues_no_portal_call_and_reports_unchanged`, `test_a_record_already_holding_took_data_is_never_looked_up`. Advisory 7: a record whose lookup never succeeds (4408528) is retried every tick, which the statement allows and 02-11 asks for |
| 34-02 | Retirement drops no protected behaviour silently | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | 02-16 |
| 34-03 | Series identity never written to an event | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | 03-6 tests; the tag returns a dict and makes no write |
| 34-03 | No existing ring removed or weakened | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | the ring strings are unchanged in value as named constants (`test_ring_constants_are_what_status_border_css_returns_and_the_test_pins`); `[C]`/`[W]` campaign nights keep the terminal ring; the retired bracket words have no producer and no stored title (deferred entry) |
| 34-03 | The series block exposes no contact, submitter or provenance field | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | return keys at calendar_display_extras.py:911-918: group name, group pk, index, size, two URLs |
| 34-04 | No credential, key, raw body or contact detail in committed output | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | `test_no_credential_shaped_text_in_the_notebook_file` passes; the projector notebook is unchanged since 1003b8d3 |
| 34-04 | The SCHED-06 section never runs the sweep | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | the section only reads the JSON (cell 250b5d0b) |
| 34-04 | The retired notebook is not left in the tree | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | 04-8 |
| 34-04 | The Gemini caveat is not a defect report | VERIFIED (Phase 42 checkpoint 2026-12-16; holds) | runbook:934-935 "an operating limitation ..., not a defect in this command" |

### Human Verification

**1. SC 4 / SCHED-06 live narrowing under the current status refresh (still open)**
- **Checkpoint answer so far:** "open -- forward watch of a queued record on the branch calendar" (Phase 42 checkpoint 2026-12-16). Carried open; the developer may answer it at this re-run's checkpoint.
- **Test:** Watch a pending `KEY2026B-004` record over real nights with no manual command. Read its event title and span after the tick in which the status refresh stores a placed block, and again after it is observed. Read that tick's `project_sweep` line.
- **Expected:** `[Q]` -> `[S]` -> `[O]`, the span following the stored block. The sweep line reports `updated: 0` for it, or `updated` equal to `site_lookups` in the tick where the one-time observed-site lookup runs.
- **Why human:** 34-UAT.md test 3 passed through TOM's `updatestatus`. Phase 37.1 changed which block the runner stores (`select_schedule_block` through `FomoLCOFacility`), so that evidence cannot be carried forward (D-05, D-13). SC 4 asks for one record watched through all three stages, which cannot be read back after the fact.
- **What 42.1 changed on this path:** FIX-16 added a 10-second timeout to the two GETs of `FomoLCOFacility.get_observation_status()` (observation_blocks.py:282-295). A successful read is unchanged in effect: the same two GETs and the same block rule. A stalled read now raises after the timeout and fails the status_refresh step instead of holding the cron lock (42.1-01-SUMMARY.md; `TestPortalRequestTimeout` passes in my run). TOM's own `updatestatus` uses TOM's `LCOFacility` (settings.py:284) and is not affected.

**Progress since the Phase 42 report (snapshot 2026-12-18T23:11:34Z; log read 2026-12-18):**

| Record | Then (snapshot 2026-12-16T21:57:28Z, Phase 42 report) | Now | What it shows |
|---|---|---|---|
| 4472599 (C/2026 W2) | PENDING, `[Q]` over 2026-12-18T04:47Z to 2026-12-19T16:47Z, no block | unchanged: PENDING, no block, `[Q] LCO-1m0 C/2026 W2`; record saved 2026-12-18T23:00:05Z, event last changed 2026-12-09T23:15:06Z | its window is open now and it has not been placed; the saves wrote nothing |
| 4463881 (C/2026 C1) | PENDING, `[Q]`, no block | PENDING, block 2026-12-24T06:00:00Z to 06:15:50Z, event `[S] LCO-1m0 C/2026 C1` over exactly that block, event modified 2026-12-18T22:30:34Z | written inside the logged tick 22:30:03Z to 22:32:57Z (exit=0), whose project_sweep line reads `created: 0, updated: 0, unchanged: 833`, so the status refresh's save narrowed it. This is pass condition 1 of the forward check |
| 4472600, 4472601, 4472602, 4463882, 4470764 | PENDING, `[Q]` | unchanged | - |

**Forward check that would close it.** For 4463881: after its block on 2026-12-24, a read-only snapshot showing it COMPLETED as `[O] <site>` over the stored block, written in a tick whose log has `Observation change state hook: C/2026 C1 @ LCO from PENDING to COMPLETED` and a `project_sweep` line with `updated` equal to `site_lookups` (pass condition 2). Between the two, every record and event write must fall inside a tick, with no admin log entry and no manual command (pass condition 3). Keep 4472599 as the other candidate. If the developer judges the evidence enough at the checkpoint, that is the developer's decision, not mine (brief section 9).

**What remains unproven.** Whether 4463881 was ever placed before this tick (a re-placement overwrites the event's `modified` time); its observed stage; and condition 3 over 2026-12-16 to 2026-12-18, which I did not check write by write (no admin log entry or login check was run this time).

**2. Judgment-tier prohibition verdicts: VERIFIED (Phase 42 checkpoint 2026-12-16)**, re-assessed above. No longer a human item.

### Gaps

**G-34-R1 (proposed `record`, carried).** The demo notebook's SCHED-06 section still does not match its own output. Cells 6a9bd576 (ipynb line 1859) and 35debc54 (its output, line 1898) say the committed baseline JSON is the evidence of SCHED-06's 2026-09-12 closure. Cell 250b5d0b prints `captured_at='2026-09-15T15:04:51.716779+00:00'`, and the JSON holds 50 records, with neither 4378046 nor 4378332 among them. The real evidence is the 2026-09-11T04:44:59Z capture (a87f5f85) plus 34-UAT.md test 3. The D-20 instruction is also gone. Neither file changed since the Phase 42 report (`git diff --quiet 1003b8d3 0d8fa71b -- <both files>` exits 0). The developer recorded this gap at the Phase 42 checkpoint 2026-12-16 with the reason "wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it". The same reason is carried as `proposed_reason`, and the gap stays in `gaps:`, so the status is `gaps_found`. Its `disposition` keys for this round are for the 42.1 continuation to add.

No new gap.

### Commands run

| What | Command | Result |
|---|---|---|
| Targeted tests | `python manage.py test solsys_code.tests.test_observation_projector solsys_code.tests.test_observation_projector_signals solsys_code.tests.test_project_observation_calendar solsys_code.tests.test_calendar_utils solsys_code.tests.test_campaign_attribution solsys_code.tests.test_calendar_display_extras solsys_code.tests.test_calendar_template solsys_code.tests.test_projector_demo_notebook solsys_code.tests.test_pre_executed_notebooks solsys_code.tests.test_status_vocabulary solsys_code.tests.test_observation_blocks solsys_code.tests.test_backfill_lco_observations --parallel` (started 2026-12-18T23:09:48Z) | `Ran 838 tests in 5.056s`, `OK` |
| Guard against an emptied copy | `FOMO_DEMO_NOTEBOOK_PATH=$HOME/tmp/phase42.1/verifier-34/emptied/project_observation_calendar_demo.ipynb python manage.py test solsys_code.tests.test_projector_demo_notebook` (copy and baseline JSON in scratch; cell 05528b38 outputs emptied), then the same without the variable | emptied: `FAIL: test_takeover_cells_show_real_work_or_say_nothing_was_left`, `Ran 5 tests`, `FAILED (failures=1)`; committed: `Ran 5 tests`, `OK` |
| Scratch probes (outside the repository, Django test database) | `python manage.py test $HOME/tmp/phase42.1/verifier-34/probe_tests` | `Ran 8 tests`, `OK` (projection order, re-derivation, abutting block, group links, unlinked Gemini save, sweep input order, token width, interrupted sweep); written fresh for this run |
| Snapshot read 1 (Django over real rows) | `python -I scripts/sc1_snapshot.py` in the scratch directory, using `setup_scratch_django(<repo>, mode='snapshot')`, the projector's `facility_for`/`event_url`/`stage_for`/`project_queryset(dry_run=True)` and `teardown_scratch_django()` | snapshot 2026-12-18T23:11:34Z; scratch `/tmp/fomo-notebook-db-hh2e5gru` removed; the helper printed that the developer database was never opened for writing |
| Snapshot read 2 | `python3 -I scripts/rec4408528.py` using `snapshot_database()` into the scratch directory, a read-only `sqlite3` read of record 4408528, its event and a count | snapshot 2026-12-18T23:12:20Z; copy deleted |
| Logs (read only) | `ls -la /var/log/fomo`; `zcat -f /var/log/fomo/unattended.log*` into a scratch file; `grep` and a `python3 -I` count of START, END, exit, 'lock held' and lookup-failure lines | 1,386 ticks in the retained log; 197 START since 2026-12-16T21:46Z; nothing changed |
| Notebook JSON reads (no execution) | `python3 -I` over the three notebooks' committed JSON (execution counts, errors, `Resolved database` lines, cell outputs) and over the baseline JSON; a cell-by-cell comparison of `campaign_lifecycle_demo.ipynb` against `git show 1003b8d3:<path>` | as cited above |
| Git (read only) | `git diff --name-only`, `git diff`, `git log`, `git log -L`, `git grep`, `git diff --quiet 1003b8d3 0d8fa71b -- <G1 files>` | G1 files: exit 0 |
| Fingerprint | `gsd_run query verification.fingerprint ".planning/milestones/v2.4-phases/34-the-observation-projector-trigger" <35 files>` (the Phase 42 list plus `solsys_code/constants.py`, `solsys_code/tests/test_observation_blocks.py`, `solsys_code/tests/test_backfill_lco_observations.py`) | exit 0, 49 covered files, v3 digest copied verbatim |
| Report checks | `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 34 pre V3 V5 V6` | see the return summary |

Portal GETs: none (0 of 5 allowed). No truth needed a live read.

| # | Path | Filters | HTTP status | Count | Field names |
|---|---|---|---|---|---|
| - | none | - | - | - | - |

No management command other than `test` was run. No notebook was executed, and no docs build was run. No file in the repository other than this report was written. Scratch files are under `$HOME/tmp/phase42.1/verifier-34/`.

---

_Verified: 2026-12-18T23:20:00Z (Phase 42.1 re-run, full mode, code head 0d8fa71b)_
_Verifier: Claude (gsd-verifier, Phase 42.1 dispatch)_
