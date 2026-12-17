---
phase: 37-status-vocabulary-public-tallies-provenance-blind-gaps
verified: 2026-12-17T22:54:23Z
status: gaps_found
score: "92/95 must-haves verified (6 superseded, listed under superseded: -- split parts of 37-01 truths 3 and 4, 37-05 truth 1, 37-07 truth 1 and 37-10 truths 1 and 4, whose remaining parts are counted; 1 whole truth and 3 split parts replaced within v2.4 are out of the count and named in the body, a classification the developer agreed at the Phase 42 checkpoint 2026-12-17; 3 failed: SC 5 (gaps G1 and G2), 37-03 truth 1 (gap G1) and SC 4 (gap G3, from human item 1, failed at that checkpoint); score rule as confirmed at the Phase 34 checkpoint, 2026-12-16)"
covered_files: [".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-01-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-01-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-02-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-02-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-03-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-03-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-04-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-04-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-05-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-05-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-06-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-06-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-07-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-07-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-08-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-08-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-09-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-09-SUMMARY.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-10-PLAN.md", ".planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-10-SUMMARY.md", ".pre-commit-config.yaml", "docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb", "docs/notebooks/pre_executed/load_telescope_runs_demo.ipynb", "docs/notebooks/pre_executed/reconcile_campaign_runs_demo.ipynb", "docs/runbooks/telescope_runs_calendar.rst", "solsys_code/allocation_projector.py", "solsys_code/calendar_utils.py", "solsys_code/campaign_attribution.py", "solsys_code/campaign_gap.py", "solsys_code/campaign_reconciler.py", "solsys_code/campaign_tables.py", "solsys_code/campaign_tally.py", "solsys_code/campaign_views.py", "solsys_code/management/commands/load_telescope_runs.py", "solsys_code/models.py", "solsys_code/observation_blocks.py", "solsys_code/observation_projector.py", "solsys_code/proposal_allocation.py", "solsys_code/status_vocabulary.py", "solsys_code/templatetags/calendar_display_extras.py", "solsys_code/tests/test_admin.py", "solsys_code/tests/test_allocation_projector.py", "solsys_code/tests/test_calendar_display_extras.py", "solsys_code/tests/test_calendar_template.py", "solsys_code/tests/test_calendar_utils.py", "solsys_code/tests/test_campaign_approval.py", "solsys_code/tests/test_campaign_gap.py", "solsys_code/tests/test_campaign_tally.py", "solsys_code/tests/test_campaign_views.py", "solsys_code/tests/test_load_telescope_runs.py", "solsys_code/tests/test_observation_projector.py", "solsys_code/tests/test_proposal_allocation.py", "solsys_code/tests/test_status_vocabulary.py", "solsys_code/tests/test_unattended.py", "solsys_code/unattended.py", "src/templates/campaigns/campaign_list.html", "src/templates/campaigns/campaignrun_gap_analysis.html", "src/templates/campaigns/campaignrun_table.html", "src/templates/tom_calendar/partials/calendar.html", "src/templates/tom_calendar/partials/event_form.html"]
covered_digest: "v3:sha256:3b9bfc1fa6e8e1c304cf23eeb4a5e737edd500e582563459c25d9c81775400f9"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: passed
  previous_score: 5/5 must-haves verified
  previous_verified: 2026-09-21T18:41:52Z
  trigger: "Phase 42 re-verification against v2.5 HEAD 1003b8d3 (BASE 1003b8d301535f510f8095277fd9b395cc493486; run at HEAD 1e37d5b5, whose code equals BASE -- every commit after BASE touches only .planning/). Fresh mode per 42-VERIFIER-BRIEF.md section 2: the must-haves are the 10 plans' must_haves (95 truths) plus the five roadmap success criteria, with 37-06 truth 2 (a verbatim copy of SC 4) folded into SC 4, not the old 5-truth list."
  gaps_closed:
    - "Old advisory 2 (REQUIREMENTS.md bookkeeping for TALLY-03, STATUS-01, STATUS-02 and GAPB-01): closed; v2.4-REQUIREMENTS.md reads Complete for all seven Phase 37 ids (not raised again, per the packet)"
    - "Old anti-pattern Info (the bare block.get('state') == 'COMPLETED' in backfill_lco_observations.py): closed; no such comparison remains in the file at HEAD, and block selection reads observation_blocks.BlockState (observation_blocks.py:84-97, :227-230)"
  gaps_remaining: []
  regressions:
    - "SC 5 and 37-03 truth 1: on live data the gap analysis puts a COJ 1-metre observation at E10 (the FTS 2-metre) and leaves the night a gap at Q63/Q64, and leaves an LSC/CPT/ELP/TFN 1-metre observation of a class-wide run unplaced (gap G1). Not a code regression since the last pass -- campaign_gap.py's rung 1 and LCO_SITE_CODE_TO_OBSCODE predate it -- but first visible on live data once class-wide LCO 1m0 runs gained linked observations (KEY2026B-004, campaign 8)."
    - "SC 5: a window-expired request that took data, now marked [o] Part observed (FIX-15), claims no night in the gap analysis (gap G2). FIX-15 created the state after the last pass; the gap rule was not changed with it."
    - "SC 4: the developer's look at the July 2026 calendar at the Phase 42 checkpoint 2026-12-17 found the unused night's dashed border not visible on a filled bar and no legend entry for the status ring (gap G3). The unused-night CSS is unchanged since 37-UAT test 1; what changed is the chip around it (allocation nights drawn in their proposal colour since quick task 261006-lsf), so this is first visible, not shown to be a code regression."
  history:
    - "initial (ef78fb1c, verified 2026-09-19T17:05:00Z): human_needed 5/5 (37-UAT tests 1-4; test 4 led to G-37-4, option (b))"
    - "round 1 (f29210c6, 2026-09-20T23:10:00Z): gaps_found 4/5 (G-37-5 sorted/paged Progress cells, G-37-6 roll-up unknown absorbed as zero)"
    - "round 2 (4eb75dbe, 2026-09-21T18:41:52Z): passed 5/5 (after plans 37-08, 37-09, 37-10 and 37-REVIEW-FIX)"
    - "Phase 42 fresh re-verification (HEAD 1e37d5b5, code at BASE 1003b8d3, 2026-12-17T22:14:00Z): gaps_found 92/95, 6 superseded split parts, 1 whole truth and 3 split parts replaced within v2.4, 2 gaps (G1 gap-analysis site resolution for LCO 1-metre observations, G2 part-observed nights claim nothing), 1 human item (SC 4 look)"
    - "Phase 42 finalise after the Phase 42 checkpoint 2026-12-17 (this report, HEAD 1e37d5b5, code still at BASE 1003b8d3, 2026-12-17T22:54:23Z): gaps_found 92/95; superseded entries 1-6 agreed; gap G1 fix-now (the verifier's reason, and COJ 0.4-metre observations named too); gap G2 record (a part-observed night does not count as covered; D-16 kept); human item 1 failed (no dashed border of sufficient contrast on filled bars, no legend entry for the status ring), so SC 4 fails in new gap G3, fix-now; the replaced-within-v2.4 classification of advisory 2 agreed; no human item left open; nothing else re-verified"
gaps:
  - truth: "Coverage-gap analysis counts every observation on the campaign calendar, so classical and queue time is no longer reported as unclaimed (v2.4-ROADMAP.md Phase 37 SC 5), together with 37-03-PLAN.md truth 1: 'Coverage-gap analysis claims a night for every observed or scheduled observation block on the campaign calendar, not only for approved `CampaignRun` windows, so classical and queue time is no longer reported as unclaimed (GAPB-01, D-16).'"
    status: partial
    reason: "Rung 1 of the gap analysis' site ladder (campaign_gap.observation_site_obscode(), campaign_gap.py:183-190) maps an LCO SITECODE-CLASS label through the one-obscode-per-site table LCO_SITE_CODE_TO_OBSCODE = {'coj': 'E10'} (campaign_attribution.py:92-94). So (a) a COJ 1-metre observation resolves to E10, the Faulkes Telescope South 2-metre, and claims E10's night, while the night stays a gap at Q63 and Q64, the COJ 1-metre telescopes (LCO_SITE_CLASS_OBSCODES, campaign_attribution.py:128-129); it is not counted as site-unknown either, so nothing on the Q63/Q64 page says an observation was left out; (b) an LSC, CPT, ELP or TFN 1-metre observation of a class-wide run (site None) falls to rung 3 and is counted as claimed-but-site-unknown, so it closes no gap at the site that took it, although the record stores that site. Scratch probe (Django test database): observation_site_obscode() gives E10 for (coj, 1m0a) and (coj, 2m0a) and None for (lsc|cpt|elp|tfn, 1m0a). By the same site-keyed rule a COJ 0.4-metre observation also reaches E10 (code reading at the finalise, after the developer named it): its label is 'COJ-0m4' (calendar_utils.py:59), _extract_lco_site_code() returns 'coj', and the table gives E10; LCO_SITE_CLASS_OBSCODES lists no 0m4 pair yet (campaign_attribution.py:126-127). Live data (snapshot 2026-12-17T22:03:52Z): campaign 8 'KEY2026B-004_targets', target 10P, window 2026-08-01..2026-10-29: E10 page observation_claimed 34 (all 34 COJ 1-metre observed nights); Q63 and Q64 pages 90 gaps of 90 observable nights, all 34 COJ 1-metre observed nights among them; W85, W86 and W87 pages 90 gaps of 90, all 18 LSC 1-metre observed nights among them; site_unknown 99 on every page. Across the whole database (snapshot 2026-12-17T22:02:45Z) 116 OBSERVED records at (coj, 1m0a) resolve to E10 and 333 at lsc/cpt/elp/tfn 1m0a resolve to no site. The code comment at campaign_attribution.py:86-91 and the runbook entry 'The gap page and the attribution evidence disagree about E10' (telescope_runs_calendar.rst:3792-3810) both record this as known and say it 'is closed by Phase 42's GAPB-01'; no v2.5 CONTEXT D-nn or recorded approval accepts it, so it is not a supersession (41.1-17-SUMMARY.md calls it accepted add-alongside debt; v2.5's SITE-10 is a deferred v2 requirement, not a decision)."
    artifacts:
      - path: "solsys_code/campaign_gap.py"
        issue: "observation_site_obscode() rung 1 (lines 183-190) reads LCO_SITE_CODE_TO_OBSCODE, a site-keyed table that cannot name a telescope at any LCO site with more than one aperture"
      - path: "solsys_code/campaign_attribution.py"
        issue: "LCO_SITE_CODE_TO_OBSCODE = {'coj': 'E10'} (line 92) is kept only for gap analysis; attribution and proposal allocation read LCO_SITE_CLASS_OBSCODES (line 128)"
      - path: "docs/runbooks/telescope_runs_calendar.rst"
        issue: "'The gap page and the attribution evidence disagree about E10' (3792-3810) tells the operator there is nothing to fix and that Phase 42's GAPB-01 closes it; the gap section (3206 onward) does not say that a 1-metre observation of a class-wide run is reported as site-unknown"
    missing:
      - "Rung 1 resolves an observation's (site, aperture class) through LCO_SITE_CLASS_OBSCODES, so an observation at (coj, 1m0) can claim a night only for a selected Observatory whose obscode is in that pair's set (Q63/Q64), never E10; the developer decides whether a pair-level match is enough when the dome is not known"
      - "A COJ 0.4-metre observation never reaches E10 either: with no ('coj', '0m4') pair in LCO_SITE_CLASS_OBSCODES it falls through to the run's site, then site-unknown, until the developer confirms a 0m4 list (that table's own rule, campaign_attribution.py:126-127)"
      - "LCO_SITE_CODE_TO_OBSCODE retired (it has no other reader) or narrowed so no COJ 1-metre or 0.4-metre observation reaches E10"
      - "Regression tests in solsys_code/tests/test_campaign_gap.py: a COJ 1-metre observation claims nothing at E10 and claims at Q63/Q64 under the chosen rule; a COJ 0.4-metre observation claims nothing at E10; an LSC 1-metre observation of a class-wide run claims at W85/W86/W87 under the chosen rule; a record with no observed site still falls through to the run's site, then site-unknown"
      - "The runbook's gap section and the E10 troubleshooting entry rewritten to the new rule (CLAUDE.md paired-docs rule, docs/runbooks/)"
    proposed_disposition: fix-now
    proposed_reason: "Wrong behaviour on live data: the gap page counts 34 nights of KEY2026B-004's 10P at a telescope that took none of them and reports the same 34 nights as gaps at the two telescopes that did, with no site-unknown signal for that case. The code comment and the runbook both promise that Phase 42's GAPB-01 closes it. The fix is local (one rung, one table, tests, runbook). The alternative is record, deferring to v2.5's SITE-10 (SEED-261007-j63). Developer decision at the Phase 42 checkpoint 2026-12-17: fix-now, for the verifier's reason, and: '1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong.'"
    disposition: fix-now
    disposition_reason: "verifier's reason. 1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong."
    decided_at: "2026-12-17T22:52:48Z"
    fix_id: FIX-18
  - truth: "Coverage-gap analysis counts every observation on the campaign calendar, so classical and queue time is no longer reported as unclaimed (v2.4-ROADMAP.md Phase 37 SC 5)"
    status: partial
    reason: "A window-expired request one of whose blocks took data classifies as DisplayState.PART_OBSERVED (status_vocabulary.py:181-199, :307-309; FIX-15), but campaign_gap._CLAIMING_DISPLAY_STATES is still frozenset({OBSERVED, SCHEDULED}) (campaign_gap.py:57, read at :250), so the night that observation took data on is reported as a gap. FIX-15 named only campaign_tally._NIGHT_CLAIMING_STATES (where PART_OBSERVED counts in the failed set); 41.1-10-SUMMARY.md 'Note for the Phase 42 planner (Open Question 3)' handed the decision here. Live data (snapshot 2026-12-17T22:03:21Z): records 48, 51 and 54 (WINDOW_EXPIRED, parameters took_data True, titles '[o] LCO-2m0 Didymos COJ 2026 Field #14/#11/#06', resolved to E10 through run 1's site) -- on the Didymos 2026 gap page at E10 for July 2026, each record's own target shows its night (2026-07-20, 2026-07-17, 2026-07-12) in gap_dates, with observation_claimed empty and site_unknown 0. The debug session's portal evidence (.planning/debug/cancelled-cadence-and-expired-record-events.md, 2026-10-12) shows each of those blocks took data. Phase 37's own D-16 (37-CONTEXT.md) and 37-03 truth 3 say an expired record claims nothing; both were written before a part-observed state existed, and nothing in v2.5 decided whether one should claim, so this is no supersession. At the Phase 42 checkpoint 2026-12-17 the developer decided that it should not: a part-observed night does not count as covered, and D-16 stays."
    artifacts:
      - path: "solsys_code/campaign_gap.py"
        issue: "_CLAIMING_DISPLAY_STATES (line 57) omits DisplayState.PART_OBSERVED -- the developer's chosen behaviour (Phase 42 checkpoint 2026-12-17), recorded, not to be changed now"
      - path: "docs/runbooks/telescope_runs_calendar.rst"
        issue: "the gap section's 'What does NOT claim a night' (about line 3255) lists an expired record's window without saying that an [o] Part observed record claims no night either"
    missing:
      - "Nothing to change in the gap rule now: the developer decided at the Phase 42 checkpoint 2026-12-17 that a part-observed night does not count as covered, because FOMO and the calendar have no way of knowing whether the partial data met the observation's science goals (Phase 37 D-16 kept)"
      - "Recorded for a possible later upgrade (the developer's suggestion): count such a night as 'partially covered', pending further data-quality checks, with a way for the user to say later whether the data was good enough, so the night then counts as covered or not"
      - "Recorded wording: the runbook's 'What does NOT claim a night' list could name an [o] Part observed record explicitly"
    proposed_disposition: fix-now
    proposed_reason: "Wrong behaviour against SC 5 on live data: three Didymos nights on which the 2-metre took data are reported as unclaimed coverage gaps. The change is one set member plus a test and a runbook line. If the developer prefers that a part-observed night stays unclaimed (D-16 read literally), the disposition becomes record, with the runbook naming [o] under 'What does NOT claim a night'. Developer decision at the Phase 42 checkpoint 2026-12-17: record -- 'part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not'."
    disposition: recorded
    disposition_reason: "part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not"
    decided_at: "2026-12-17T22:52:48Z"
  - truth: "An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a night that was actually observed (v2.4-ROADMAP.md Phase 37 SC 4), together with 37-06-PLAN.md truth 2, folded into it: 'An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a realised night (UNUSED-01).'"
    status: partial
    reason: "Human item 1 failed at the Phase 42 checkpoint 2026-12-17. The developer looked at the July 2026 calendar on this branch (screenshot of the 13 July cell) and judged that the unused night can be told apart from the observed night of 8 July, that the tooltip shows, and that clicking the legend entry '[U] Unused awarded night' toggles unused nights on and off correctly. It fails on two things: (a) on a filled all-day bar the dashed border cannot be made out -- '[U] NTT EFOSC2', a bar filled in a salmon-red proposal colour, shows no dashed border that can be seen, while '[U] FTS MuSCAT4 07:22', a faded timed chip on the white cell, shows a clear one; (b) a status ring is drawn around some chips and nothing in the legend explains it: 'Not clear what the status is supposed to show; there is no explanation in the legend. Is it for blocks that had issues in some way.' Code at HEAD 1e37d5b5: .cal-event-unused is 'opacity: 0.55; border: 1px dashed rgba(0, 0, 0, 0.45);' (src/templates/tom_calendar/partials/calendar.html:185-188), one rule for both chip kinds -- the cal-event-all-day bars, whose background is the proposal colour (calendar.html:282, :285; allocation nights carry their run's proposal code since quick task 261006-lsf), and the cal-event-timed chips on the white cell (:302, :309). A 1-pixel dash at 45% black on a saturated fill, with the whole chip at 55% opacity, has too little contrast there. The rings come from status_border_css() (solsys_code/templatetags/calendar_display_extras.py:188-229): a grey 2-pixel box-shadow for the queued states (status_vocabulary.RING_QUEUED_STATES, status_vocabulary.py:158) and a red 3-pixel box-shadow for the terminal states (RING_TERMINAL_STATES, :159). The legend (calendar.html:356-374, from status_vocabulary.LEGEND at status_vocabulary.py:103-118) lists each state's marker and label as text only, with no ring sample, so nothing on the page says what a ring means. The markup tests (MonthCellUnusedNightRenderTest, TestUnusedNightDecoration) check the class and token, not the contrast."
    artifacts:
      - path: "src/templates/tom_calendar/partials/calendar.html"
        issue: ".cal-event-unused (lines 185-188) draws a 1px rgba(0, 0, 0, 0.45) dashed border that cannot be seen on a filled all-day bar in a proposal colour (lines 282, 285); the legend (lines 356-374) has no entry for the grey queued ring or the red terminal ring"
      - path: "solsys_code/status_vocabulary.py"
        issue: "LEGEND (lines 103-118) carries marker and label only; nothing describes RING_QUEUED_STATES / RING_TERMINAL_STATES (lines 158-168)"
      - path: "solsys_code/templatetags/calendar_display_extras.py"
        issue: "status_border_css() (lines 188-229) draws the two rings; no legend helper describes them"
    missing:
      - "A dashed border on an unused all-day bar with enough contrast to be seen on any proposal colour (for example a heavier or contrasting dash, or one chosen from the fill's luminance as the text colour already is), keeping D-13's rule that the unused state adds no fourth ring colour"
      - "A legend entry explaining the status rings: what the grey ring (queued) and the red ring (expired, part observed, cancelled, failed, weathered, inconsistent) mean, read from status_vocabulary so it cannot drift from status_border_css()"
      - "Tests: the unused all-day bar's border style, and the ring legend entries rendered on the calendar page (test_calendar_template / test_calendar_display_extras)"
      - "The runbook's marker table / legend description (docs/runbooks/telescope_runs_calendar.rst) updated to describe the rings and the unused border (CLAUDE.md paired-docs rule)"
    proposed_disposition: fix-now
    proposed_reason: "SC 4 is a visual criterion and it failed the developer's look in live use: on a filled bar one of the unused night's two style cues cannot be seen, and the developer could not tell from the page what a ring means, which is a label that already misled in live use (Phase 41 D-01). Developer decision at the Phase 42 checkpoint 2026-12-17: fix-now -- 'no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks'."
    disposition: fix-now
    disposition_reason: "no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks"
    decided_at: "2026-12-17T22:52:48Z"
    fix_id: FIX-19
superseded:
  - truth: "The calendar legend lists every visible state in one fixed order `[Q] [S] [O] [X] [C] [F] [W] [?] [U]`, read from `status_vocabulary.LEGEND`, never from a database query (D-04)."
    source: "37-01-PLAN.md must_haves truth 3 (the nine-entry order only)"
    superseded_by: "FIX-15 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md): the legend has ten entries, [o] Part observed directly after [X] Window expired. The rest of the truth -- one fixed order, read from status_vocabulary.LEGEND, never from a database query -- is unchanged and counted as verified (status_vocabulary.py:103-118, calendar_display_extras.py:509)"
    decided_in: ".planning/REQUIREMENTS.md FIX-15; 41-CONTEXT.md D-09 (marker [o]); debug approval approved_at 2026-10-13T04:21:50Z"
    replacement_proved_by: "41.1-VERIFICATION.md truth 15 (FIX-15); test_legend_has_ten_entries_in_fixed_order (test_status_vocabulary), test_returns_ten_entries_covering_every_marker (test_calendar_display_extras), test_calendar_page_renders_every_legend_marker_and_label (test_calendar_template)"
    counted_against_score: false
  - truth: "A staff-cancelled run night and a portal-cancelled observation record both render `[C]`; a weather/technical-failure run night renders `[W]` (D-02)."
    source: "37-01-PLAN.md must_haves truth 4 (the portal-cancelled record clause only)"
    superseded_by: "FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md): a CANCELED request that never held a block gets no calendar event (stage 'cancelled-unplaced'); only a cancelled request that held a block, or a staff-confirmed event kept for one, reads [C]. The rest -- a staff-cancelled run night reads [C], a weathered run night reads [W], and a block-holding portal-cancelled record reads [C] -- is unchanged and counted as verified (status_vocabulary.py:150-153, campaign_reconciler.py:260, allocation_projector.py:205, observation_projector.py:174-178)"
    decided_in: ".planning/REQUIREMENTS.md FIX-14; 41-CONTEXT.md D-07 and D-08 (the cancelled-cadence todo and its debug session); debug approval approved_at 2026-10-13T04:21:50Z"
    replacement_proved_by: "41.1-VERIFICATION.md truth 14 (FIX-14); test_canceled_holding_a_block_spans_the_block_and_titles_c (test_observation_projector), test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event (test_observation_projector_signals)"
    counted_against_score: false
  - truth: "The operator runbook documents the final status vocabulary — nine markers with their meanings, including the placed-but-unobserved state and the unused awarded night — with no remaining claim that the letters are provisional (STATUS-01)."
    source: "37-07-PLAN.md must_haves truth 1 (the count 'nine markers' only)"
    superseded_by: "FIX-15: the runbook's marker table now has ten markers, [o] Part observed added (telescope_runs_calendar.rst:256-268). The rest -- the final vocabulary with meanings, including [S] Scheduled and [U] Unused awarded night, and no claim that the letters are provisional -- is unchanged and counted as verified"
    decided_in: ".planning/REQUIREMENTS.md FIX-15 (paired docs: the runbook's marker table and legend); 41-CONTEXT.md D-09"
    replacement_proved_by: "41.1-VERIFICATION.md truth 15 (FIX-15); test_legend_has_ten_entries_in_fixed_order"
    counted_against_score: false
  - truth: "Any visitor — not only staff — sees on each run row a compact tally of linked observation groups and records and of nights observed / scheduled / expired-or-failed / unused so far (TALLY-01)."
    source: "37-05-PLAN.md must_haves truth 1 (the 'unused so far on each run row' clause, for a run whose figure is its proposal's estimate)"
    superseded_by: "FIX-10: a run with no allocation events of its own whose proposal code has a line above the table drops its [U] segment; the proposal's figure is shown once per code above the table (campaign_views.py:395-398, campaign_tables.py:226-227, campaignrun_table.html per-proposal lines). The rest -- any visitor sees on each row the group and record counts and the observed, scheduled and expired-or-failed nights, and the [U] segment for a run with its own allocation events or a blank code -- is unchanged and counted as verified"
    decided_in: ".planning/REQUIREMENTS.md FIX-10; 41.1-CONTEXT.md D-08"
    replacement_proved_by: "41.1-VERIFICATION.md truth 10 (FIX-10); test_own_allocation_run_keeps_its_count_beside_an_estimate_run_of_the_same_code, test_no_line_and_no_heading_when_no_code_has_an_estimate (test_campaign_views.TestProposalUnusedLines), test_unused_segment_reads_not_yet_known_before_any_fetch, test_a_pending_review_run_never_puts_its_code_on_a_line (test_campaign_tally.TestRollupUnusedByProposal)"
    counted_against_score: false
  - truth: "G-37-6's decided outcome, per D-20: the campaign roll-up strip never absorbs an unknown contributor into a displayed total as zero. On the developer's own reproduction -- one allocation run with two elapsed still-standing `ALLOC:` nights, plus one container run whose `proposal_code` is non-blank and whose `ProposalTimeAllocation` has never been fetched -- the strip reads `[U] at least 2 (1 run not yet known)` directly above rows reading `[U] 2` and `[U] not yet known`. It no longer reads `[U] ≈2` above those same two rows."
    source: "37-10-PLAN.md must_haves truth 1 (the clause 'rows reading ... [U] not yet known' only)"
    superseded_by: "FIX-10: the container run's row drops its [U] segment and its proposal's line above the table reads '[U] unused nights not yet known'. The rest -- the strip reads '[U] at least 2 (1 run not yet known)' above the row '[U] 2' and never '[U] ≈2' -- is unchanged and counted as verified (test_an_unknown_contributor_is_never_absorbed_as_zero_into_the_strip_total, test_campaign_views.py:1845-1877)"
    decided_in: ".planning/REQUIREMENTS.md FIX-10; 41.1-CONTEXT.md D-08"
    replacement_proved_by: "41.1-VERIFICATION.md truth 10 (FIX-10); test_an_unknown_contributor_is_never_absorbed_as_zero_into_the_strip_total (asserts the proposal line and assertNotIn the row's '[U] not yet known', updated by 41.1-12)"
    counted_against_score: false
  - truth: "The strip gets its own not-fully-known rendering (D-20) and the per-run surfaces keep theirs. `tally_segments()`'s unused segment gains an `unknown_runs` field, defaulting to 0 through `tally.get('unused_unknown_runs', 0)` so a per-run tally dict -- which never carries the key -- is unaffected; the other three segments carry `unknown_runs: 0` explicitly so the segment contract stays uniform. Only `src/templates/campaigns/campaignrun_table.html`'s roll-up strip branches on it. `campaign_tables.render_progress()` and `src/templates/tom_calendar/partials/event_form.html` are NOT changed, and a rendered Progress cell for a run with no allocation events and an unfetched code still reads exactly `[U] not yet known`."
    source: "37-10-PLAN.md must_haves truth 4 (the clauses 'render_progress() is NOT changed' and 'a rendered Progress cell ... still reads exactly [U] not yet known' only)"
    superseded_by: "FIX-10: render_progress() drops the [U] segment for a run in table.proposal_level_pks, and such a run's not-yet-known figure is its proposal's line above the table. The rest -- the unknown_runs field on all four segments, defaulting to 0 for a per-run tally, only the strip template branching on it, event_form.html not reading it -- is unchanged and counted as verified (campaign_tally.py:542-595, campaignrun_table.html strip, event_form.html:262-281)"
    decided_in: ".planning/REQUIREMENTS.md FIX-10; 41.1-CONTEXT.md D-08"
    replacement_proved_by: "41.1-VERIFICATION.md truth 10 (FIX-10); test_unused_segment_reads_not_yet_known_before_any_fetch, test_own_allocation_run_keeps_its_count_beside_an_estimate_run_of_the_same_code"
    counted_against_score: false
deferred: []
advisory:
  - finding: "An unauthenticated GET to CampaignRunTableView may cost about 300 queries at MAX_TABLE_PER_PAGE = 100 (campaign_views.py:136): 100 rows times the 3 queries per added row that test_page_query_count_grows_by_a_bounded_per_row_amount_not_unboundedly pins (test_campaign_views.py:1235), on an endpoint with no throttle"
    category: security
    reason: "Carried from the last pass because it is still true at HEAD: the constant is unchanged, the WR-07 comment above it (campaign_views.py:126-135) still records the tradeoff, and the per-row marginal is still exactly 3. Lowering the constant to 50 halves the ceiling. Outside the phase's must-haves."
    evidence_status: "read at HEAD (file:line above); bounded and test-pinned"
  - finding: "Two classifications in this report go beyond the brief's definition of 'replaced within v2.4' (a later gap-closure plan of the same phase): the OCSState clause of 37-01 truth 6 was replaced by v2.4 Phase 37.1's plan 37.1-07 (block states moved to observation_blocks.BlockState), and the 'never the UTC date' clause of 37-04 truth 2 by v2.4 quick task 261006-nga (F13, developer decision 2026-10-06, .planning/v2.4-INTENT-REVIEW.md F13)"
    category: other
    reason: "Both are deliberate v2.4 changes made before the archive, neither a v2.5 supersession nor a regression, and the remaining part of each truth is verified. Treated as 'replaced within v2.4' (out of the count) rather than as gaps. The developer agreed at the Phase 42 checkpoint 2026-12-17 ('classification: agree'): both clauses stay replaced within v2.4 and out of the count."
    evidence_status: "git log -L on the two code paths; 37.1-07-PLAN.md; 261006-nga-PLAN.md lines 25 and 76-78; developer answer at the Phase 42 checkpoint 2026-12-17"
  - finding: "Prose that still names retired spellings: load_telescope_runs.py:19 (a comment naming RUN_STATUS_CALENDAR_PREFIX) and campaign_views.py:1073 (a docstring saying the run-status action titles events with the [CANCELLED]/[WEATHERED] prefix)"
    category: other
    reason: "Comments only; the code reads status_vocabulary.RUN_STATUS_MARKER and writes [C]/[W] (snapshot 2026-12-17T22:09:44Z: zero bracket-word titles). A wording fix when either file is next touched."
    evidence_status: "file:line above"
  - finding: "The pop-up tally line's segment labels are still not pluralised (event_form.html:277, '{{ segment.count }} {{ segment.label }}', so 15 unused nights read '15 Unused awarded night')"
    category: other
    reason: "Carried from the last pass's Info row (accepted as non-blocking at 37-UAT test 3). Outside the must-haves."
    evidence_status: "file:line above"
phase42_checkpoint:
  date: "2026-12-17"
  superseded_1_to_6: "agree"
  gap_1_G1: "fix-now -- the verifier's reason, and: '1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong.'"
  gap_2_G2: "record -- part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not"
  human_1_unused_look: "fail -- Hard to tell if the [U] NTT EFOSC2 has a border (looking at July 13); the FTS MuSCAT4 definitely does (screenshot attached; it does look faded and the tooltip shows up). Agree with the description for the 8 July one and would say those can be told apart. Not clear what the status is supposed to show; there is no explanation in the legend. Is it for blocks that had issues in some way. Clicking the legend entry '[U] Unused awarded night' does toggle them on and off correctly -- fix-now -- no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks. Becomes gap G3"
  classification: "agree -- 37-01 truth 6's OCSState clause and 37-04 truth 2's UTC-date clause stay replaced within v2.4, out of the count (advisory 2)"
---

# Phase 37: Status Vocabulary, Public Tallies & Provenance-Blind Gaps -- Verification Report

**Phase Goal:** The layered calendar reads correctly to everyone — one status vocabulary instead of three that agree by convention, an ongoing public tally of what each run and campaign actually got, unused awarded nights that look unused, and coverage gaps that count every observation.
**Verified:** 2026-12-17T22:54:23Z (finalised after the Phase 42 checkpoint 2026-12-17; the findings below are from the 2026-12-17T22:14:00Z run) at HEAD 1e37d5b5; packet BASE 1003b8d3 (`git diff --quiet 1003b8d3 HEAD -- . ':(exclude).planning'` exits 0, so HEAD's code is BASE's); last commit outside `.planning/` 9517db00.
**Status:** gaps_found (three gaps: G1, gap-analysis site resolution for LCO 1-metre and COJ 0.4-metre observations, fix-now by the developer; G2, part-observed nights claim nothing, record by the developer; G3, from failed human item 1, the unused night's border on filled bars and no legend entry for the status ring, fix-now by the developer. No human item left open)
**Re-verification:** Phase 42, fresh mode (42-VERIFIER-BRIEF.md section 2). The previous report (passed 5/5, 2026-09-21T18:41:52Z) was used only for its history, its advisories and its UAT citations.
**Suite evidence:** `42-BASELINE.md` (D-11): unit suite `Ran 2649 tests in 16.621s, OK, exit 0`; functional suite `Ran 15 tests in 12.920s, OK, exit 0`; notebook guard `Ran 38 tests in 0.391s, OK, exit 0`, all at suite_head e1956122 whose code equals BASE. My own targeted run of 14 modules: `Ran 1205 tests in 8.507s`, `OK`.

## Goal Achievement

Two of the four goal clauses hold at HEAD. One vocabulary drives every title prefix, ring and legend entry, and that still holds with FIX-15's tenth state `[o]` in it. The public tally is on every run row, the pop-up and the campaign roll-up, and it is live to a projector narrowing. `run_status` is written only by staff and loader paths, never from linked records.

The third clause, unused awarded nights that look unused, holds only in part. Unused nights are decorated at render time from the same rule the table counts. At the Phase 42 checkpoint 2026-12-17 the developer found the unused night distinguishable from an observed night, with its tooltip and a working legend filter. But the dashed border cannot be seen on a filled bar in a proposal colour, and the legend does not explain the status ring around some chips (gap G3, from human item 1).

The fourth clause, coverage gaps that count every observation, does not fully hold on live data. Two gaps:

- **G1.** The gap analysis puts a COJ 1-metre observation at E10 and reports the night as a gap at Q63/Q64; by the same rule a COJ 0.4-metre observation also reaches E10. LSC/CPT/ELP/TFN 1-metre observations of class-wide runs close no gap at the sites that took them. The developer chose fix-now.
- **G2.** A part-observed night (`[o]`, FIX-15) claims nothing. The developer decided at the checkpoint that this is right for now: a part-observed night is not covered, because FOMO cannot tell whether the partial data met the science goals. G2 is recorded, not fixed.

G1 and G2 come from deterministic reads of a snapshot and from a scratch probe. G3 comes from the developer's look at the calendar, with the code lines it rests on cited below.

At the Phase 42 checkpoint 2026-12-17 the developer agreed with superseded entries 1-6 and with the replaced-within-v2.4 classification in advisory 2. Nothing else was re-verified in this finalise.

### Observable Truths

Column "R/C": R = re-derived at HEAD; C = carried forward from a UAT test (section 5 of the brief, with the git-log check named). "Phase 42 checkpoint 2026-12-17" names a developer answer given at that checkpoint. "split" marks a truth whose superseded or replaced part is excluded; the row is about the remaining part.

| # | Truth | Status | Evidence | R/C |
|---|-------|--------|----------|-----|
| SC1 | One status vocabulary drives every calendar title prefix and status ring; the three prefix maps are gone; a placed-but-unobserved night has its own named state; terminal-state detection goes through one facility-aware classifier, not `status == 'COMPLETED'` | VERIFIED | grep over `solsys_code/` and `src/` for `_CLASSICAL_STATUS_PREFIX`, `_FAILURE_PREFIX_BY_STATUS`, `RUN_STATUS_CALENDAR_PREFIX`, `_TERMINAL_PREFIXES`, `_STAGE_MARKER`, `_FAILURE_MARKER_BY_STATUS`, `_OBSERVATION_STATUS_LEGEND`, `RETIRED_TITLE_PREFIXES`: no definition or use, only prose (status_vocabulary.py docstring, two comments; see advisory 3). Producers read `status_vocabulary`: observation_projector.py:49/136/263/268, campaign_reconciler.py:68/260, allocation_projector.py:59/205; ring and legend: calendar_display_extras.py:217-220, :509. `[S]` Scheduled: status_vocabulary.py:70/85/125. With FIX-15's `[o]`: `title_for()` writes `MARKER[PART_OBSERVED]` (observation_projector.py:263), `state_for_title()` resolves it case-sensitively, it is in `RING_TERMINAL_STATES` (:159-168) and `LEGEND` (:103-118), and the snapshot (22:09:44Z) holds 9 `[o] ` titles. Terminal detection for display: `classify_record()`/`stage_for()` through `observed_states_for()`/`failed_states_for()` (status_vocabulary.py:237-315, observation_projector.py:175-181). No `== 'COMPLETED'` left in non-test code; `is_request_finished()` (observation_blocks.py:172) reads the facility's terminal list only to order LCO block selection, never to mark a record observed. `test_status_vocabulary` green. (The legend's lack of a ring explanation is a visibility gap under SC 4, G3, not a second vocabulary) | R |
| SC2 | Any visitor sees on each run a live tally of linked groups and records and nights observed / scheduled / expired-or-failed / unused so far, updating as the projector narrows, and the campaign page rolls it up | VERIFIED | Row: `get_table()` tallies `table.paginated_rows` (campaign_views.py:348-399); pop-up (the run detail, D-09): `run_tally()` (calendar_display_extras.py:637-656), rendered outside the login branch of event_form.html (:228-281), so anonymous visitors get it; roll-up strip and list badge (campaignrun_table.html, campaign_list.html:55). The unused figure for a proposal-estimate run is on the proposal's line above the table (FIX-10) and in the pop-up. Narrowing: cache key carries the newest linked-record change stamp, count and id watermark (campaign_tally.py:105-149, :380-417). Tests green: `test_anonymous_and_staff_requests_render_the_same_segments`, `TestGetOrComputeTallyFreshness`, `TestGetOrComputeRollupFreshness`, `TestProgressColumnCoversEveryRenderedRow` | R |
| SC3 | A run's `run_status` never changes by itself: whatever its linked records did, it stays what a staff member set | VERIFIED | Re-derived from code: every non-test write to `run_status` (grep for assignments, `.update(run_status=`, `'run_status':`) is the staff decision view (campaign_views.py:1091-1093), the operator's schedule file (load_telescope_runs.py:282/295), the bootstrap CSV import (import_campaign_csv.py:323) and the one-time cutover (cutover_classical_allocations.py:480/492); none reads linked records. FIX-05 changed only help text and one runbook line. `TestTallyNeverWritesRunStatus` (incl. the AST check over campaign_tally, status_vocabulary, proposal_allocation, campaign_gap) green | R |
| SC4 | An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a night that was actually observed | **FAILED (partial) -- G3** | Markup verified: `unused_night_decoration()` (calendar_display_extras.py:659-725) reads `campaign_tally.is_unused_allocation_night()`; the chip gets `cal-event-unused` (opacity 0.55, 1px dashed rgba(0, 0, 0, 0.45) border, calendar.html:185-188), the `[U]` token and a tooltip (calendar.html:263-312); `MonthCellUnusedNightRenderTest`, `TestUnusedNightDecoration` green. The developer's look (Phase 42 checkpoint 2026-12-17, July 2026): the unused night can be told apart from the observed night of 8 July, the tooltip shows, the legend filter works; but on the filled bar `[U] NTT EFOSC2` (13 July, salmon-red proposal colour) no dashed border can be made out, while the timed chip `[U] FTS MuSCAT4 07:22` shows one, and the status ring around some chips has no legend entry (calendar.html:356-374 lists marker and label text only). Fails in gap G3, fix-now | R (markup) + Phase 42 checkpoint 2026-12-17 (look) |
| 1 | 37-01 T1: one module defines every marker; projector, reconciler, allocation projector and display extras read from it | VERIFIED | As SC1; `TestOneMarkerOneModule` green | R |
| 2 | 37-01 T2: a placed, unobserved block renders `[S]`, legend names it Scheduled | VERIFIED | `STAGE_MARKER['placed']` = `MARKER[SCHEDULED]` = `[S]`, `LABEL` 'Scheduled' (status_vocabulary.py:70, :85, :125); snapshot 21 `[S] ` titles | R |
| 3 | 37-01 T3 (split): the legend is one fixed order read from `status_vocabulary.LEGEND`, never from a database query | VERIFIED | `observation_status_legend()` returns `[dict(entry) for entry in status_vocabulary.LEGEND]` (calendar_display_extras.py:509); LEGEND is a module tuple. Nine-entry order superseded by FIX-15 (superseded 1, agreed at the Phase 42 checkpoint 2026-12-17) | R |
| 4 | 37-01 T4 (split): a staff-cancelled run night reads `[C]`, a weathered run night `[W]`, a block-holding portal-cancelled record `[C]` | VERIFIED | `RUN_STATUS_MARKER` (status_vocabulary.py:150-153) used by `event_title()`/`allocation_night_title()`; `FAILURE_MARKER_BY_STATUS[CANCELED]` = `[C]`; `TestRunStatusMarker`, `test_canceled_holding_a_block_spans_the_block_and_titles_c` green. Unplaced-cancel clause superseded by FIX-14 (superseded 2) | R |
| 5 | 37-01 T5: no facility's own terminal states alone make a record observed; GEM/ESO classify as submitted | VERIFIED | `OBSERVED_STATES_BY_FACILITY` = {'GEM': frozenset(), 'ESO': frozenset()} (status_vocabulary.py:227-234), read first by `observed_states_for()`; `TestFacilityAwareClassifier` green | R |
| 6 | 37-01 T6 (split): `resolve_placement_block()` selects its block against named state constants, not a bare quoted string | VERIFIED | calendar_utils.py:298-370 delegates to `observation_blocks.select_schedule_block()`, which compares `BlockState.COMPLETED/ABORTED/IN_PROGRESS/FAILED` (observation_blocks.py:84-97, :227-230); no quoted state literal in either. The `status_vocabulary.OCSState` clause: replaced within v2.4 by 37.1-07 (see below; classification agreed at the Phase 42 checkpoint 2026-12-17) | R |
| 7 | 37-02 T1: unused time read from the portal's allocations, stored locally; public pages read only the stored figure | VERIFIED | Only `refresh_all()` (proposal_allocation.py:314) calls `fetch_proposal_allocations()`, and only `unattended.step_proposal_allocation()` (unattended.py:538) calls it; campaign_tally reads `estimated_unused_nights()` (stored rows) at :530, :740. `RefreshAllTests`, `UnusedHoursForTests` green | R |
| 8 | 37-02 T2: unused nights = unused hours / 10, exposed as an estimate | VERIFIED | `HOURS_PER_NIGHT = 10.0`, `math.floor(h / 10 + 0.5)` (proposal_allocation.py:45, :311); `unused_is_estimate` True on that path (campaign_tally.py:530-534); '≈'/'&approx;'/'(estimate)' on every surface | R |
| 9 | 37-02 T3: `CampaignRun.proposal_code` is a structured field filled by the classical loader from the bracketed token, never parsed from free text | VERIFIED | models.py:442; `test_proposal_token_populates_campaignrun_proposal_code`, `test_no_proposal_token_leaves_campaignrun_proposal_code_blank` (test_load_telescope_runs) green | R |
| 10 | 37-02 T4: the fetch is an isolated unattended step with the per-step lock and failure isolation; an outage reaches the failure email and heartbeat | VERIFIED | `STEPS` fifth entry (unattended.py:551-557); `command_lock('proposal_allocation')`, `failed=failed > 0` (:536-546); the fetch passes a timeout (proposal_allocation.py:184). test_unattended green | R |
| 11 | 37-02 T5: no log line, summary or stored row carries the API key or a raw response body | VERIFIED | `PortalUnavailable` carries the exception class name only (proposal_allocation.py:60-72, :187-200); summary built from counters (unattended.py:539-544); `FetchProposalAllocationsTests` green | R |
| 12 | 37-02 T6: `WatchedProposal` gains no new responsibility | VERIFIED | Fields at models.py:805-822 (code, active, list name, owner, last run): no allocation field; read only as a code source (proposal_allocation.py:121) | R |
| 13 | 37-03 T1: gap analysis claims a night for every observed or scheduled block on the campaign calendar | FAILED (gap G1) | COJ 1-metre observations claim E10's night and leave Q63/Q64 gaps; LSC/CPT/ELP/TFN 1-metre observations of class-wide runs claim nothing (snapshot 22:03:52Z, scratch probe); COJ 0.4-metre observations also reach E10 by the same rule (code reading, calendar_utils.py:59, campaign_attribution.py:92-94). Developer: fix-now (Phase 42 checkpoint 2026-12-17) | R |
| 14 | 37-03 T2: on the calendar = attributed to a campaign run OR target in the campaign's list | VERIFIED | `Q(calendar_event_meta__run__campaign=campaign) \| Q(target__in=campaign.targets.all())` (campaign_gap.py:230-232); `TestObservationClaimedDates` green | R |
| 15 | 37-03 T3: a queued window and an expired/cancelled/failed record claim nothing | VERIFIED | `_CLAIMING_DISPLAY_STATES` = {OBSERVED, SCHEDULED} (campaign_gap.py:57); `test_queued_record_with_a_request_window_claims_nothing`, `test_terminal_and_inconsistent_records_claim_nothing` green (see G2 for the part-observed case against SC 5; the developer kept this rule at the Phase 42 checkpoint 2026-12-17) | R |
| 16 | 37-03 T4: a site-unknown observation is a listed count and closes no gap | VERIFIED | `site_unknown_count += 1; continue` (campaign_gap.py:245-255); template shows it (campaignrun_gap_analysis.html:67-71); live: site_unknown 99 on the campaign 8 pages | R |
| 17 | 37-03 T5: approved run windows keep claiming; union, not substitution; `_EXCLUDED_RUN_STATUSES` unchanged | VERIFIED | campaign_gap.py:44-50, :366-368 (`claimed \|= observation_claimed`); `TestClaimedDates` green | R |
| 18 | 37-03 T6: a block and a run window on the same night give one date | VERIFIED | Set union; `test_union_with_approved_run_window_produces_one_claimed_date` green | R |
| 19 | 37-03 T7: empty cases give a well-formed result | VERIFIED | test_campaign_gap empty-case tests green | R |
| 20 | 37-03 T8: `claimed_dates` is a sorted list of unique dates | VERIFIED | `sorted(d for d in claimed if start <= d <= end)` over a set (campaign_gap.py:418) | R |
| 21 | 37-04 T1: one module computes every tally figure | VERIFIED | campaign_tally.py `_combine_tally()`, `tally_for_run()`; `test_carries_the_eight_required_keys` green | R |
| 22 | 37-04 T2 (split): night counters use the site-local observing night via `observing_night()` | VERIFIED | `observing_night(start_time, zone)` with the record's observed-site zone, else the run's (campaign_tally.py:306-313); `test_early_morning_local_start_counts_on_the_previous_date`, `TestNightCountsPerRecordSite` green. 'Never the UTC date': replaced within v2.4 by 261006-nga (see below; classification agreed at the Phase 42 checkpoint 2026-12-17) | R |
| 23 | 37-04 T3: two records on one site-local night count once | VERIFIED | Night sets (campaign_tally.py:286-322); `test_two_observed_records_same_site_local_night_count_once` green | R |
| 24 | 37-04 T4: zero linked records give a full tally of zeros; an unresolved site still reports group and record counts | VERIFIED | `link_counts_for_runs()` always returns counts; tests in `TestTallyForRun`, `TestLinkCountsForRuns` green | R |
| 25 | 37-04 T5: the table's unused count and the calendar's `[U]` share one classifier | VERIFIED | `is_unused_allocation_night()` (campaign_tally.py:468) called by `unused_nights_for_run()` (:491) and by `unused_night_decoration()` (calendar_display_extras.py:720) | R |
| 26 | 37-04 T6: exact count for an allocation run, estimate otherwise, distinguishable | VERIFIED | `_apply_unused_fields()` sets `unused_is_estimate` False/True (campaign_tally.py:513-539); `TestTallyForRunUnusedWiring` green | R |
| 27 | 37-04 T7: a never-fetched figure is unknown, never zero | VERIFIED | `nights_unused` None, `unused_known` False (campaign_tally.py:535-539); every renderer prints 'not yet known' | R |
| 28 | 37-04 T8: updates as the projector narrows; only time-driven transitions may lag, by at most the TTL | VERIFIED | Record-driven: cache key (above). Time-driven: the unused split is live on every call (campaign_tally.py:398-417, :443-453), so the lag is zero, within the stated bound. `TestGetOrComputeTallyFreshness` green | R |
| 29 | 37-04 T9: no function writes `run_status`; it is unchanged by any tally computation | VERIFIED | `test_run_status_unchanged_for_a_fully_observed_run`, `test_run_status_unchanged_for_a_run_with_no_linked_records`, AST check green | R |
| 30 | 37-04 T10: two computations in either order leave `run_status` unchanged | VERIFIED | `TestTallyNeverWritesRunStatus` green | R |
| 31 | 37-05 T1 (split): any visitor sees on each row the group/record counts and observed/scheduled/expired-or-failed nights (and `[U]` where the run has its own allocation events or a blank code) | VERIFIED | `render_progress()` (campaign_tables.py:197-247); `test_anonymous_and_staff_requests_render_the_same_segments`, `test_own_allocation_run_keeps_its_count_beside_an_estimate_run_of_the_same_code` green. Proposal-estimate `[U]` on the row superseded by FIX-10 (superseded 4) | R |
| 32 | 37-05 T2: a roll-up strip above the table and a nights-observed addition to the list badge | VERIFIED | campaignrun_table.html strip; campaign_list.html:55; `test_runs_page_shows_rollup_strip_with_group_record_and_segment_counts` green | R |
| 33 | 37-05 T3: segments render in one fixed order | VERIFIED | `tally_segments()` fixed list (campaign_tally.py:563-595); FIX-10's three-segment rows drop only the last segment, so the order holds | R |
| 34 | 37-05 T4: the whole table's counts in one pass, no query in a row's render | VERIFIED | One `tallies_for_runs()` per page (campaign_views.py:386-388); `render_progress()` reads `self.tallies`; marginal 3 queries per added row pinned (test_campaign_views.py:1235) | R |
| 35 | 37-05 T5: unused labelled an estimate when proposal-derived; not-yet-known before the first fetch | VERIFIED | Row '≈n' / 'not yet known' (campaign_tables.py:233-238); proposal line '[U] ≈14 unused nights' / '[U] unused nights not yet known' (campaign_views.py:444-454) | R |
| 36 | 37-05 T6: both surfaces live to a narrowing, time-driven lag at most the TTL | VERIFIED | As truth 28, plus `build_rollup_cache_key()` keyed by `campaign_records_version()` and the live roll-up split (campaign_tally.py:851-921) | R |
| 37 | 37-05 T7: a pending run contributes nothing; the contact-field PII gate is unchanged | VERIFIED | `_rollup_runs()` queryset exclude (campaign_tally.py:651-654); `get_queryset()` `.values()` + Case/When (campaign_views.py:278-327); FIX-10 reads `proposal_code` only from model rows built for the counts (:389-398); `test_get_queryset_is_unchanged_and_no_field_added_for_the_tally` green | R |
| 38 | 37-06 T1: the pop-up's attributed-run block carries the same tally, read-only, under the visibility gate, no new route | VERIFIED | `run_tally()` gates on `run.is_publicly_visible` and calls `get_or_compute_tally()` (calendar_display_extras.py:643-656); `EventModalRunTallyTest` green | R |
| 39 | 37-06 T3: two channels, muted chip style and visible `[U]` token | VERIFIED | `cal-event-unused` class plus `{{ unused.token }}` and tooltip in both chip branches (calendar.html:282-312); `MonthCellUnusedNightRenderTest` green. The developer saw both channels at the Phase 42 checkpoint 2026-12-17 (faded chip, `[U]` in the title); the border's contrast on filled bars is G3 under SC 4, not this truth, which names a muted style and a token, not a border | R |
| 40 | 37-06 T4: `[U]` added at render time, never stored | VERIFIED | Token comes from the template tag only; `allocation_night_title()` writes no `[U]`; snapshot: no stored title starts with `[U]` (22:09:44Z prefix list) | R |
| 41 | 37-06 T5: a cancelled or weathered run's night reads `[C]`/`[W]`, never unused | VERIFIED | `is_unused_allocation_night()` returns False for any `RUN_STATUS_MARKER` status (campaign_tally.py:486-488); notebook cell 70 output shows the weathered run reading `[W]`, never `[U]` | R |
| 42 | 37-06 T6: `[U]` gets no ring | VERIFIED | UNUSED is in neither ring bucket (status_vocabulary.py:158-168); the CSS adds no box-shadow | R |
| 43 | 37-06 T7: the legend's `[U]` entry is click-to-filter | VERIFIED | Swatch `data-filter="unused"` gated on `entry.filterable` (calendar.html:360-366; status_vocabulary.py:104); 37-UAT test 2 pass carried: `git log --since=2026-09-19 -- calendar.html` shows 8d0eca5b and 9b2df4de only, whose hunks are Bootstrap class renames (`mr-3`->`me-3`, `border-right`->`border-end`) and the login gate on the create links; the filter script and the swatch's data attributes are unchanged. Rechecked by the developer at the Phase 42 checkpoint 2026-12-17: clicking the entry toggles the unused nights on and off correctly | R (markup) + C (37-UAT test 2) + Phase 42 checkpoint 2026-12-17 |
| 44 | 37-06 T8: the calendar's and the table's unused counts use the same classifier | VERIFIED | As truth 25 | R |
| 45 | 37-07 T1 (split): the runbook documents the final vocabulary with meanings, incl. Scheduled and Unused, with no 'provisional' claim | VERIFIED | Marker table telescope_runs_calendar.rst:236-313 ('final as of this phase', :234); `grep -i provisional` finds nothing. Count 'nine' superseded by FIX-15 (superseded 3) | R |
| 46 | 37-07 T2: the runbook has a coverage-gap section saying what GAPB-01 counts | VERIFIED | 'How do I find nights that were observed but never claimed by any approved run?' (rst:3206-3260 and on) | R |
| 47 | 37-07 T3: the unattended section lists five steps incl. proposal allocation and its failure look | VERIFIED | rst:2151-2190, step 5 **proposal_allocation** | R |
| 48 | 37-07 T4: `campaign_lifecycle_demo.ipynb` shows the run tally, the roll-up and an unused night with real output | VERIFIED | Cells 50, 62, 64, 66, 70 outputs (e.g. '[U] at least 3 (4 runs not yet known)', 'Occurrences of the [U] token in the rendered month view: 9'); code cells' execution_count exactly 1..44; 'Resolved database: .../fomo-notebook-db-.../fomo_db.sqlite3 (fresh scratch database ...)' in cell 2; no error outputs; notebook guard green in 42-BASELINE | R |
| 49 | 37-07 T5 (split): a change to a linked record shows on the next page load; the cache lifetime is named | VERIFIED | rst 'How fresh is the tally?' (about :3180-3205) names `TALLY_CACHE_TTL_SECONDS`. The time-driven-lag clause: replaced within v2.4 by 37-08 (see below) | R |
| 50 | 37-07 T6: the whole-suite command carries `--exclude-tag ephemeris_segfault` | VERIFIED | .pre-commit-config.yaml:93; .github/workflows/testing-and-coverage.yml:41; smoke-test.yml:43 | R |
| 51 | 37-07 T7: notebooks whose output changed with `[C]`/`[W]` are regenerated | VERIFIED | No `[CANCELLED] `/`[WEATHERED] `/`[EXPIRED] ` in any pre-executed notebook's outputs; `[C] ` in reconcile_campaign_runs_demo (3) and load_telescope_runs_demo (1) | R |
| 52 | 37-07 T8: no legacy bracket-word title in the developer database; retirement list removed | VERIFIED | Snapshot 2026-12-17T22:09:44Z: 0 titles starting `[CANCELLED] `, `[WEATHERED] `, `[EXPIRED] `, `[FAILED] ` (or `[QUEUED] `) of 798 events; `RETIRED_TITLE_PREFIXES` gone (status_vocabulary.py:170-178) | R |
| 53 | 37-08 T1: the strip's `[U]` total equals the rows' at every instant, for both drivers | VERIFIED | `get_or_compute_rollup()` re-applies `_apply_rollup_unused_fields()` on a hit (campaign_tally.py:914-918); `TestGetOrComputeRollupFreshness` and the strip/row agreement tests green | R |
| 54 | 37-08 T2: the roll-up never serves a cached unused figure | VERIFIED | `_without_unused_fields()` (campaign_tally.py:770-784) before `cache.set()`; `test_cached_value_never_carries_a_computed_unused_figure` green | R |
| 55 | 37-08 T3: exactly one route to the roll-up's unused figure | VERIFIED | Both paths call `_apply_rollup_unused_fields()` (campaign_tally.py:825, :843, :917) | R |
| 56 | 37-08 T4: D-10/D-11 counting unchanged; named expected values pass | VERIFIED | `test_unused_estimate_is_counted_once_per_distinct_proposal_code`, `test_exact_allocation_counts_are_added_alongside_the_estimate`, `test_sums_groups_records_and_nights_across_approved_public_runs` green | R |
| 57 | 37-08 T5: not-yet-known stays None on both paths; empty campaign well-formed | VERIFIED | Empty-runs branch (campaign_tally.py:705-711); tests green | R |
| 58 | 37-08 T6: pending runs contribute nothing on both paths; the source guard follows `_rollup_runs()` | VERIFIED | `test_pending_review_exclusion_is_applied_at_the_queryset_level` green | R |
| 59 | 37-08 T7: WR-03 deferred-field discipline; query counts pinned | VERIFIED | `.only('pk', 'proposal_code', 'run_status', 'site_id', 'site__timezone', 'site__obscode')` (campaign_tally.py:654); `assertNumQueries(6)` (test_campaign_tally.py:985) green | R |
| 60 | 37-08 T8: the campaign-list bound is relaxed, not deleted, constant marginal | VERIFIED | `MARGINAL_QUERIES_PER_CAMPAIGN = 3` and second-campaign equality (test_campaign_views.py:1810-1843) green; runs-page marginal exactly 3 (:1235) | R |
| 61 | 37-08 T9: both docstrings tell the truth about staleness | VERIFIED | `campaign_rollup()` (campaign_tally.py:788-800) and `get_or_compute_rollup()` (:885-893) docstrings | R |
| 62 | 37-08 T10: runbook 'How fresh is the tally?' says the unused figure is recomputed every load and names what the cache holds | VERIFIED | rst 'How fresh is the tally?' paragraph (quoted in full during this pass) | R |
| 63 | 37-08 T11: the comment above `CampaignListView.paginate_by` describes the steady-state cost | VERIFIED | campaign_views.py:500-511 ('not a cache-flush-only cost ... every anonymous GET') | R |
| 64 | 37-08 T12: nothing else moves; suite exits 0; ruff clean | VERIFIED | 37-08's four commits (e8b7219b, 55349cf4, 22718655, 9886c0c3) touch only campaign_tally.py's roll-up functions, two test modules, campaign_views.py comments and the runbook; suite 2649 OK (42-BASELINE); pinned ruff 0.16.9 `check --no-fix` and `format --check` clean on 16 Phase 37 files | R |
| 65 | 37-09 T1: every rendered row carries a real tally under sort/per_page/page combinations | VERIFIED | `TestProgressColumnCoversEveryRenderedRow` (12 cases) green; notebook cell 79: plain/sorted/widened `not_available_count=0` | R |
| 66 | 37-09 T2: rows resolved, never predicted | VERIFIED | `get_table()` reads `table.paginated_rows` after `super().get_table()`; `get_table_kwargs()` returns `{'order_by': ()}` (campaign_views.py:329-399) | R |
| 67 | 37-09 T3: set equality between rendered pks and tally keys | VERIFIED | `_assert_full_coverage()` (test_campaign_views.py:1449-1467) | R |
| 68 | 37-09 T4: boundary and tie rows covered | VERIFIED | `test_sorted_page_two_boundary_covers_every_rendered_row`, `test_tied_window_start_ordering_covers_every_rendered_row` green | R |
| 69 | 37-09 T5: zero- and one-run campaigns, `?page=99`, `?page=banana` render with tallies | VERIFIED | `test_zero_run_campaign_renders_with_empty_tallies`, `test_one_run_campaign_renders_with_a_real_tally`, out-of-range and non-integer page tests green | R |
| 70 | 37-09 T6 (backstop): two identical GETs render the same set of rows, each with a tally | VERIFIED (directly observed) | No repository test asserts this. Scratch probe `test_two_identical_gets_on_a_tied_fixture` (31 runs, 6 tied, Django test database): plain, `?page=2` and `?sort=-telescope_instrument` each GET twice, `same_set=True`, tallies cover the rendered set, 0 not-available cells | R |
| 71 | 37-09 T7: `per_page` capped at 100 before django-tables2 reads it | VERIFIED | `MAX_TABLE_PER_PAGE = 100`, `sanitised_table_query()` (campaign_views.py:136, :145-208, :255-276); cap tests green | R |
| 72 | 37-09 T8: PII gate untouched; the model queryset only feeds the counts dict | VERIFIED | As truth 37 | R |
| 73 | 37-09 T9: TALLY-03 guard holds | VERIFIED | As truth 29 | R |
| 74 | 37-09 T10: no per-row query; marginals 3 and 3 | VERIFIED | As truths 34 and 60 | R |
| 75 | 37-09 T11: docstrings describe all three GET params | VERIFIED | `get_table()` docstring (campaign_views.py:349-384) | R |
| 76 | 37-09 T12: the paired notebook builds a 30-run campaign and shows zero not-available cells | VERIFIED | Cell 79 output (above) | R |
| 77 | 37-09 T13: quality gates clean | VERIFIED | As truth 64 | R |
| 78 | 37-10 T1 (split): the strip reads `[U] at least 2 (1 run not yet known)` above the `[U] 2` row, never `[U] ≈2` | VERIFIED | `test_an_unknown_contributor_is_never_absorbed_as_zero_into_the_strip_total` green. Row '[U] not yet known' clause superseded by FIX-10 (superseded 5) | R |
| 79 | 37-10 T2: the qualifier derives from codes that contributed | VERIFIED | `unused_is_estimate = bool(contributing_codes)` (campaign_tally.py:757-760) | R |
| 80 | 37-10 T3: `unused_unknown_runs` counted per run | VERIFIED | campaign_tally.py:723-731, :751-753; `TestRollupPartiallyKnownUnusedTotal` green | R |
| 81 | 37-10 T4 (split): `unknown_runs` on all four segments, 0 for a per-run tally, only the strip branches on it | VERIFIED | campaign_tally.py:563-595; strip template; event_form.html never reads it. `render_progress()`-unchanged and exact-cell clauses superseded by FIX-10 (superseded 6) | R |
| 82 | 37-10 T5: five exhaustive strip states in order | VERIFIED | campaignrun_table.html strip conditional (four branches plus the plain count) | R |
| 83 | 37-10 T6: D-10/D-11 unchanged; named values pass | VERIFIED | Named tests green, incl. `test_d10_once_per_distinct_proposal_code_survives_the_warm_path` | R |
| 84 | 37-10 T7: never-zero, also for a partial sum; empty campaign shape | VERIFIED | campaign_tally.py:705-711, :762-773 | R |
| 85 | 37-10 T8: G-37-4 contract kept; reset covers the new key | VERIFIED | `_without_unused_fields()` resets `unused_unknown_runs` (and FIX-10's `unused_by_proposal`); `test_cold_and_warm_calls_agree_key_for_key` green | R |
| 86 | 37-10 T9: pending runs add nothing to the unknown count | VERIFIED | Counted over `_rollup_runs()`; tests green | R |
| 87 | 37-10 T10: TALLY-03 guard | VERIFIED | As truth 29 | R |
| 88 | 37-10 T11: no new query cost (6, 3, 3) | VERIFIED | As truths 59, 34, 60 | R |
| 89 | 37-10 T12: both paired docs carry the change | VERIFIED | Runbook public-tally section (rst:3066-3170, 'at least ... (1 run not yet known)', qualifier paragraph); notebook cell 62 `_segment_text()` has four branches and prints '[U] at least 3 (4 runs not yet known)' | R |
| 90 | 37-10 T13: quality gates clean | VERIFIED | As truth 64 | R |

Rows SC1-SC4 and 1-90 above, plus SC5 below, are the 95 counted truths. 37-06 truth 2 is SC 4 word for word and is folded into it.

| # | Truth | Status | Evidence | R/C |
|---|-------|--------|----------|-----|
| SC5 | Coverage-gap analysis counts every observation on the campaign calendar, so classical and queue time is no longer reported as unclaimed | FAILED (gaps G1 and G2) | G1: rung-1 site resolution for LCO 1-metre observations (snapshot 22:03:52Z), and COJ 0.4-metre observations by the same rule; developer: fix-now. G2: part-observed nights claim nothing (snapshot 22:03:21Z); developer: record, a part-observed night is not covered (D-16 kept). Run-window claims, the union, the provenance-blind query and the site-unknown count all hold (truths 14-20) | R + Phase 42 checkpoint 2026-12-17 (dispositions) |

**Score:** 92/95 must-haves verified (6 superseded split parts, listed under superseded: and agreed at the Phase 42 checkpoint 2026-12-17; 1 whole truth and 3 split parts replaced within v2.4, out of the count, classification agreed at the same checkpoint; 3 failed: SC4 in gap G3, SC5 in gaps G1 and G2, row 13 in gap G1; no human item left open).

### Replaced within v2.4 (out of the count)

At the Phase 42 checkpoint 2026-12-17 the developer agreed with this classification, including the two entries that go beyond the brief's same-phase definition (advisory 2): "classification: agree".

- **37-01 truth 7** (whole): the status ring keeps recognising legacy bracket-word titles "until plan 37-07 proves the developer database holds none". Plan 37-07 (truth 8, row 52) removed the retirement list. The truth names its own end.
- **37-07 truth 5, the clause "a purely time-driven change lags by at most the cache lifetime"**: replaced by plan 37-08 (truth 10, row 62). The runbook now says the unused figure is recomputed on every load.
- **37-01 truth 6, the clause "against `status_vocabulary.OCSState`"**: replaced by v2.4 Phase 37.1, plan 37.1-07. That plan moved block selection into `observation_blocks.select_schedule_block()`, which compares named block states (`BlockState`). Block states are a different vocabulary from request states. The point of the truth still holds (row 6): no bare quoted state string. See advisory 2: this goes beyond the brief's same-phase definition; agreed by the developer.
- **37-04 truth 2, the clause "never the UTC date"**: replaced by v2.4 quick task 261006-nga (F13, the developer's decision of 2026-10-06, `.planning/v2.4-INTENT-REVIEW.md` F13). A record's night is keyed at its observed site, then at the run's site, then by its UTC date. Before that change, a class-wide run reported zero nights. The runbook says so (rst, "Each record's night is taken at the site where it was observed"). See advisory 2; agreed by the developer.

### Superseded

The six entries in the `superseded:` frontmatter, repeated briefly here. Each is a split, and the remaining part of each truth is counted above. The developer agreed with all six at the Phase 42 checkpoint 2026-12-17 ("superseded 1-6: agree"); none was contested, so none becomes a gap.

1. **37-01 truth 3**, the nine-entry legend order. Superseded by FIX-15: ten entries, with `[o]` after `[X]`. Decided in REQUIREMENTS.md FIX-15, 41-CONTEXT.md D-09, and the debug approval of 2026-10-13T04:21:50Z. Proved by 41.1-VERIFICATION.md truth 15 and by `test_legend_has_ten_entries_in_fixed_order`, `test_returns_ten_entries_covering_every_marker` and `test_calendar_page_renders_every_legend_marker_and_label`.
2. **37-01 truth 4**, "a portal-cancelled observation record renders `[C]`" for a request with no block. Superseded by FIX-14: no event at all. Decided in REQUIREMENTS.md FIX-14, 41-CONTEXT.md D-07 and D-08, and the debug approval. Proved by 41.1-VERIFICATION.md truth 14, `test_canceled_holding_a_block_spans_the_block_and_titles_c` and `test_saving_a_queued_record_as_cancelled_with_no_block_removes_its_event`.
3. **37-07 truth 1**, "nine markers". Superseded by FIX-15: ten markers. Decided in REQUIREMENTS.md FIX-15 and 41-CONTEXT.md D-09. Proved by 41.1-VERIFICATION.md truth 15.
4. **37-05 truth 1**, `[U]` on every run row. Superseded by FIX-10: the figure is shown once per proposal code above the table, and those rows drop their `[U]`. Decided in REQUIREMENTS.md FIX-10 and 41.1-CONTEXT.md D-08. Proved by 41.1-VERIFICATION.md truth 10 and by the `TestProposalUnusedLines` and `TestRollupUnusedByProposal` tests named in the frontmatter.
5. **37-10 truth 1**, the row reading `[U] not yet known`. Superseded by FIX-10, from the same decisions. Proved by 41.1-VERIFICATION.md truth 10 and by `test_an_unknown_contributor_is_never_absorbed_as_zero_into_the_strip_total` as 41.1-12 updated it.
6. **37-10 truth 4**, "`render_progress()` is NOT changed" and "the cell still reads exactly `[U] not yet known`". Superseded by FIX-10, from the same decisions and with the same proof.

Lead e (FIX-09, FIX-13) produced no supersession. No Phase 37 must-have pinned a gap window that starts today, or an instrument cell without a link: the 37-03 and 37-05 truths do not mention either.

### What changed since the last pass

I started from the packet's 21 moved files and read the history with `git log --since=2026-09-21T18:41:52Z` on the Phase 37 code paths. The changes that bear on this phase:

- **v2.4 Phase 37.1 (2026-10-02 to 10-06):** FOMO's block rule in `observation_blocks.py`, which `resolve_placement_block()` now uses (row 6).
- **v2.4 quick tasks of 2026-10-06:**
  - 261006-lsf put `run.proposal_code` onto `RUN:` and `ALLOC:` events. Allocation chips are now drawn in the proposal colour (human item 1, now gap G3), and the legend's empty-proposal entry reads "No proposal recorded".
  - 261006-nga keyed tally nights at the record's site (row 22, replaced within v2.4), bumped the tally cache key version, and made Progress cells two lines.
- **v2.5 Phases 39 and 40:** Bootstrap 5 class names and a read-only calendar and event card for anonymous visitors. The tally block stays outside the login branch (row 38).
- **v2.5 Phase 41.1:**
  - FIX-09: a gap start date that can be in the past (`clamp_date_range(start, ...)`, "Window analysed:" line).
  - FIX-10: per-proposal unused lines (superseded 4-6).
  - FIX-13: a link on each row's instrument cell.
  - FIX-14: no event for an unplaced cancelled request (superseded 2).
  - FIX-15: `[o]` Part observed (superseded 1 and 3; gap G2).
  - FIX-12 / 41.1-17 and 41.1-18: attribution and proposal allocation moved to `LCO_SITE_CLASS_OBSCODES`, while gap analysis was left on `LCO_SITE_CODE_TO_OBSCODE` (gap G1).
- `.planning/REQUIREMENTS.md`: inert.

The roll-up/tally functions 37-08 and 37-10 built are intact, apart from FIX-10's added `unused_by_proposal` list and the cache-key version.

### Requirements Coverage

Checked against `.planning/milestones/v2.4-REQUIREMENTS.md`, where all seven ids read Complete.

| Requirement | Source plans | Status | Evidence |
|-------------|--------------|--------|----------|
| STATUS-01 | 37-01, 37-07 | SATISFIED | SC1; rows 1-3, 45, 52 |
| STATUS-02 | 37-01 | SATISFIED | SC1; rows 5-6 |
| TALLY-01 | 37-02, 37-04 to 37-09 | SATISFIED | SC2; rows 7-11, 21-28, 31-38, 65-77 |
| TALLY-02 | 37-04, 37-05, 37-07, 37-08, 37-10 | SATISFIED | SC2; rows 32, 36, 53-63, 78-89 |
| TALLY-03 | 37-04 | SATISFIED | SC3; rows 29-30 |
| UNUSED-01 | 37-04, 37-06, 37-07, 37-08, 37-10 | BLOCKED (partial) | SC4 fails: gap G3 (the developer's look at the Phase 42 checkpoint 2026-12-17: no visible dashed border on filled bars, no legend entry for the status ring). Code and markup verified (rows 25, 39-44); the unused night can be told apart from an observed one and the filter works |
| GAPB-01 | 37-03, 37-07 | BLOCKED (partial) | SC5 and row 13 fail: gaps G1 (fix-now) and G2 (recorded); rows 14-20, 46 hold |

No orphaned requirement. The roadmap maps exactly these seven ids to Phase 37, and each appears in at least one plan's `requirements:`.

### Prohibitions

| Prohibition | Disposition | Evidence |
|-------------|-------------|----------|
| 37-01: a facility's own terminal vocabulary never reads as observed without a FOMO-side entry | Holds | GEM/ESO mapped to empty sets (status_vocabulary.py:227-234); LCO/SOAR use the canonical vocabulary by D-05 |
| 37-03: an observation the analysis cannot place is never silently dropped and never closes a gap | Holds as written | site-unknown count shown (campaign_gap.py:245-255, template :67-71). The COJ 1-metre case is placed, but at the wrong telescope: that is gap G1, not this prohibition |
| 37-04: a never-fetched unused figure is never rendered as zero | Holds | rows 27, 35; proposal line reads 'unused nights not yet known' |
| 37-05: a public tally never makes a not-yet-approved run inferable | Holds | `_rollup_runs()` exclude; the FIX-10 lines come from the same run set (`test_a_pending_review_run_never_puts_its_code_on_a_line`); unknown count from that set |
| 37-06: an unused marker is never a measurement or blame | Holds | Tooltip 'This awarded night passed with nothing scheduled or observed.'; estimates carry '≈'/'(estimate)' |
| 37-08 P1-P6 (no value change; `run_status` never written; no new module or allocation_projector helper; record and unused halves separate; plan edits no UAT/VERIFICATION; carried items out of scope) | Hold | 37-08's four commits touch only campaign_tally.py, two test modules, campaign_views.py and the runbook; named values pass; AST guard green; `TALLY_CACHE_TTL_SECONDS = 3600` unchanged; the key's version segment was added later (261006-nga, FIX-15) |
| 37-09 P1-P7 | Hold for the plan; P4 later changed within v2.4 | 37-09's commits (63121c25, 52422066) touch only campaign_views.py and its test. P4 (keep the `tallies=` kwarg) held for 37-09; 37-REVIEW-FIX WR-05 later dropped the kwarg within v2.4 (campaign_tables.py:166-175 docstring) |
| 37-10 P1-P8 | Hold for the plan; P2 later changed by FIX-10 | 37-10's commits (93daff0d, 5a7a64fe, 553213dd) touch campaign_tally.py, campaignrun_table.html and two test modules only. P2 (`render_progress()` unchanged) held for 37-10; FIX-10 later changed it (superseded 6) |

No prohibition is flagged unverified. The 37-08/09/10 prohibitions limit what those plans' own commits could touch, and git shows what each commit touched. Their lasting parts (`run_status`, the cache contract, no new module) were re-checked at HEAD.

### Human Verification

The one item was answered at the Phase 42 checkpoint 2026-12-17; none is left open.

**1. Unused nights look unused (SC 4, UNUSED-01). FAILED (Phase 42 checkpoint 2026-12-17) -- now gap G3**

The item asked the developer to compare an unused night's chip with an observed night's chip on the calendar, then click the legend's "[U] Unused awarded night" entry twice. The developer looked at the July 2026 calendar on this branch and attached a screenshot of the 13 July cell.

Answer: fail. In the developer's words: "Hard to tell if the [U] NTT EFOSC2 has a border (looking at July 13); the FTS MuSCAT4 definitely does (It does look faded and the tooltop shows up). Agree with the description for the 8 July one and would say those can be told apart. Not clear what the status is supposed to show; there is no explanation in the legend. Is it for blocks that had issues in some way. Clicking the legend entry "[U] Unused awarded night" does toggle them on and off correctly -- fix-now -- no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks".

So these hold: the unused night can be told apart from the observed night of 8 July, its tooltip shows, and the legend filter works (row 43). These fail:

- On the filled bar `[U] NTT EFOSC2`, drawn in a salmon-red proposal colour, no dashed border can be made out. The timed chip `[U] FTS MuSCAT4 07:22`, faded on white, shows a clear one.
- The status ring drawn around some chips has no legend entry, so the developer could not tell what it means.

SC 4 is FAILED (partial) under G3.

### Gaps

**G1. Gap analysis places LCO 1-metre (and COJ 0.4-metre) observations at the wrong telescope, or at none** (SC 5, 37-03 truth 1). **Developer decision (Phase 42 checkpoint 2026-12-17): fix-now**, for the verifier's reason below, and: "1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong."

Rung 1 of `observation_site_obscode()` (`campaign_gap.py:183-190`) still reads `LCO_SITE_CODE_TO_OBSCODE = {'coj': 'E10'}` (`campaign_attribution.py:92-94`).
- A COJ 1-metre observation therefore claims E10's night, and the night stays a gap at Q63/Q64 with no site-unknown signal.
- A COJ 0.4-metre observation reaches E10 the same way: its label is `COJ-0m4` (`calendar_utils.py:59`), the site code is `coj`, and the table gives E10. `LCO_SITE_CLASS_OBSCODES` lists no 0m4 pair yet (`campaign_attribution.py:126-127`), so after the fix such an observation should fall through to the run's site, then site-unknown, until the developer confirms a 0m4 list. This point is a code reading added at the finalise, after the developer named 0.4-metre observations; it was not probed on data.
- LSC/CPT/ELP/TFN 1-metre observations of class-wide runs are site-unknown and close no gap at the site that took them.
- On live data, for KEY2026B-004's 10P: 34 COJ 1-metre nights are claimed at E10 and are gaps at Q63 and Q64; 18 LSC nights are gaps at W85, W86 and W87 (snapshot 2026-12-17T22:03:52Z).
- The code comment and the runbook both say Phase 42's GAPB-01 closes this.

**G2. Part-observed nights claim nothing** (SC 5). **Developer decision (Phase 42 checkpoint 2026-12-17): record** -- "part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not".

`_CLAIMING_DISPLAY_STATES` lacks `PART_OBSERVED` (`campaign_gap.py:57`). The three Didymos nights on which the 2-metre took data (records 48, 51 and 54: 2026-07-20, 07-17 and 07-12) are reported as gaps on the July 2026 gap page at E10 (snapshot 2026-12-17T22:03:21Z). The developer keeps Phase 37's D-16 rule that an expired record claims nothing, so the code stays as it is. Recorded for later: a possible "partially covered" class for such nights, pending further data-quality checks, with a way for the user to mark later whether the data was good enough; and runbook wording that names an `[o]` Part observed record under "What does NOT claim a night".

**G3. Unused nights on filled bars show no visible dashed border, and the legend does not explain the status ring** (SC 4, with 37-06 truth 2 folded in; from failed human item 1). **Developer decision (Phase 42 checkpoint 2026-12-17): fix-now** -- "no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks".

- `.cal-event-unused` is `opacity: 0.55; border: 1px dashed rgba(0, 0, 0, 0.45);` (`src/templates/tom_calendar/partials/calendar.html:185-188`). The same rule applies to the filled all-day bars (`:282`, `:285`), whose background is the proposal colour since 261006-lsf, and to the timed chips on the white cell (`:302`, `:309`). A 1-pixel dash at 45% black on a saturated fill, with the whole chip at 55% opacity, cannot be seen. That matches the developer's 13 July view: `[U] NTT EFOSC2` has no visible border, and `[U] FTS MuSCAT4 07:22` has a clear one.
- The rings come from `status_border_css()` (`solsys_code/templatetags/calendar_display_extras.py:188-229`): a grey 2-pixel box-shadow for the queued states and a red 3-pixel box-shadow for the terminal states (`status_vocabulary.RING_QUEUED_STATES` and `RING_TERMINAL_STATES`, `status_vocabulary.py:158-168`).
- The legend (`calendar.html:356-374`, from `status_vocabulary.LEGEND` at `:103-118`) shows marker and label text only, with no ring sample.
- The markup tests (`MonthCellUnusedNightRenderTest`, `TestUnusedNightDecoration`) check the class and the token, not the contrast.

What would close it:
- A dashed border that can be seen on any proposal colour, keeping D-13's rule of no fourth ring colour for the unused state.
- A legend entry for the grey and red rings, read from `status_vocabulary`.
- Tests for both.
- The runbook's marker and legend description updated: the runbook is this calendar's paired doc under CLAUDE.md.

This cannot be deferred: no later v2.4 phase (37.1) delivered it, and v2.5 phases are not successors (brief section 3).

The three gaps have different causes and are independent: fixing one leaves the others.

The `disposition`, `disposition_reason`, `decided_at` and `fix_id` keys for the three gaps are added by the Phase 42 continuation once the fix ids exist, not by this report (as for Phases 34 and 36).

### Commands run

| Command (from the repository root unless stated) | Result |
|---|---|
| `python manage.py test solsys_code.tests.test_status_vocabulary solsys_code.tests.test_campaign_tally solsys_code.tests.test_campaign_views solsys_code.tests.test_campaign_gap solsys_code.tests.test_calendar_display_extras solsys_code.tests.test_calendar_template solsys_code.tests.test_proposal_allocation solsys_code.tests.test_unattended solsys_code.tests.test_load_telescope_runs solsys_code.tests.test_observation_projector solsys_code.tests.test_campaign_approval solsys_code.tests.test_calendar_utils solsys_code.tests.test_allocation_projector solsys_code.tests.test_admin --exclude-tag=ephemeris_segfault --exclude-tag=functional --parallel` (22:05Z) | `Ran 1205 tests in 8.507s`, `OK`, exit 0 |
| `PYTHONPATH=$HOME/tmp/phase42/verifier-37/scratchtests python manage.py test test_verify37` (scratch module outside the repository; Django test database; first try failed on an import path in the scratch file, then fixed) | `Ran 2 tests`, `OK`; probe lines quoted in rows 70 and G1 |
| `ruff check --no-fix` and `ruff format --check` with the pre-commit-pinned ruff 0.16.9 binary, on 16 Phase 37 .py files (read-only) | `All checks passed!`; `16 files already formatted` |
| Snapshot, `setup_scratch_django(<repo>, mode='snapshot')` in `python -I snap_gap.py` | snapshot 2026-12-17T22:02:45Z; records 48/51/54, Didymos campaign runs, gap pages E10/Q63/Q64 July 2026, all-database rung-1 tally; scratch removed |
| Snapshot, `snap_gap2.py` (first run stopped on a script error after its Didymos part; rerun) | snapshots 2026-12-17T22:03:21Z and 22:03:32Z; per-target Didymos gap pages; class-wide runs by campaign; scratch removed both times |
| Snapshot, `snap_gap3.py` | snapshot 2026-12-17T22:03:52Z; campaign 8 target 10P pages at E10, Q63, Q64, W85, W86, W87; scratch removed |
| Snapshot, `snapshot_database(src/fomo_db.sqlite3, <scratch>/snapshot.sqlite3)` in `python3 -I snap_titles.py`, read through a `?mode=ro` connection | snapshot 2026-12-17T22:09:44Z; 0 legacy titles, prefix counts, 798 events, 30 ALLOC events; copy deleted |
| `gsd_run query verification.fingerprint <archived dir> <40 files>` | exit 0, 60 covered files, `v3:sha256:3b9bfc1f...` |
| Notebook JSON reads with `python3 -I` (no execution) | campaign_lifecycle_demo: 90 cells, code execution_count 1..44, no error outputs, fresh-mode Resolved database line; legacy-word scan over all 8 pre-executed notebooks |
| Finalise: `sed -n` / `grep -n` reads at HEAD 1e37d5b5 of `src/templates/tom_calendar/partials/calendar.html` (150-200, 270-320, 330-400), `solsys_code/templatetags/calendar_display_extras.py` (188-235), `solsys_code/status_vocabulary.py` (LEGEND, ring sets), `solsys_code/campaign_gap.py` (175-195), `solsys_code/campaign_attribution.py` (86-130, 353-367), `solsys_code/calendar_utils.py` (`'coj', '0m4'` entry) | Lines cited under G1 and G3; no test run, no database read |
| Finalise: `gsd_run query verification.fingerprint <archived dir> <the same 40 files>` | exit 0, 60 covered files, `v3:sha256:3b9bfc1fa6e8e1c304cf23eeb4a5e737edd500e582563459c25d9c81775400f9` (unchanged) |
| Finalise: `git diff --quiet 1003b8d3 HEAD -- . ':(exclude).planning'` | exit 0 (code still at BASE) |
| Finalise: `bash .planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 37 pre V3 V5 V6` | `OK V4 37 pre`, `OK V3`, `OK V5`, `OK V6`, exit 0; `verification.status --pick status` reads `gaps_found`, exit 0. `V4 37 post` would fail only on the three gaps' missing `disposition`, `disposition_reason`, `decided_at` (and `fix_id` for G1 and G3), which the Phase 42 continuation adds |

No other `manage.py` subcommand was run, the developer database was never opened directly, and no notebook was executed. No `crontab` read was needed. The developer's look at the calendar (human item 1) was the developer's own, on this branch; I opened no browser.

Portal GETs (D-08): none made.

| Path | Filters | HTTP status | Count | Field names |
|---|---|---|---|---|
| (none) | - | - | - | - |

---

_Verified: 2026-12-17T22:54:23Z_
_Verifier: Claude (gsd-verifier)_
