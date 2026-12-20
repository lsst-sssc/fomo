# Phase 42 Re-verification Ledger

One section per re-run. Each re-run plan fills its section when the verifier has reported and the developer has decided.
A value of `pending` means not yet decided. The order below is the fixed re-run order (34, 35, 36, 37, 37.1), set by the
plans' dependencies and never by directory listing order, which puts 37.1 before 37 (D-12).

base: 1003b8d301535f510f8095277fd9b395cc493486
score_rule: "superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately (confirmed at the Phase 34 checkpoint, 2026-12-16)"

## Phase 34

archived_dir: .planning/milestones/v2.4-phases/34-the-observation-projector-trigger
outcome_status: gaps_found
outcome_score: 91/94 must-haves verified
verified: 2026-12-18T23:20:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
phase_42_outcome: gaps_found; 91/94 must-haves verified; 2026-12-16T23:18:54Z; 1003b8d301535f510f8095277fd9b395cc493486; human 1 (SC 4 / SCHED-06 live narrowing [Q] -> [S] -> [O] with the unattended runner as the only actor; record 4472599 first) -- open: forward watch of a queued record on the branch calendar; the keys above are the Phase 42.1 re-run's (see "### Phase 34 (42.1 re-run)"); superseded, gaps and the reply below are the Phase 42 checkpoint's
superseded: FIX-14 (34 SC 1, a CANCELED record with no stored block has no event); FIX-14 (34-01 truth 1, saving such a record removes its event); FIX-14 (34-01 truth 3, the marked-never-dropped rule for that one case); FIX-15 (34-01 truth 3, [o] instead of [X] for an expired record that took data); FIX-12 (34-02 truth 11, request token instead of coarse aperture token); FIX-12 (34-02 truth 13, request token kept under [O]); Phase 40 D-03/D-04 (34-04 truth 2, takeover shown by the notebook); Phase 40 D-03/D-04 (34-04 truth 5, first and second sweep lines differ); Phase 40 D-03/D-04 (34-07 truth 1, takeover cell shows real work); Phase 40 D-03/D-04 (34-07 truth 2, first sweep non-zero, second zero); Phase 40 D-03/D-04 (34-07 truth 3, empty takeover fails loudly); Phase 40 D-03/D-04 (34-07 truth 4, notebook quotes the observed re-titled pair)
gaps: G1: demo notebook calls the committed 2026-09-15 baseline JSON the SCHED-06 closure evidence (34-04 truth 6, 34-07 truth 4) -> recorded (wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it)
human_items_left_open: human 1 (SC 4 / SCHED-06 live narrowing [Q] -> [S] -> [O] with the unattended runner as the only actor) -- open: the forward watch continues (record 4463881 reached [S] in a logged tick on 2026-12-18; its [O] step can be read after 2026-12-24; record 4472599 is still [Q])
finalise_dispatch: yes
inserted_42_1: no
fix_ids: none
decided_at: 2026-12-16T23:16:58Z
reply_collected: the developer typed the score_rule line and the human 1 line; superseded, gap 1 and human 2 were chosen in a selection dialog ("Agree with all 12"; "Record", where the option stated the verifier's reason, repeated in the gap 1 line; "Pass", where the option read "All 15 verdicts confirmed and the D-11 sun_event() extension accepted"); before answering human 1 the developer asked for more evidence and a second verifier run on 2026-12-16 added it to the report
developer_reply: |
  score_rule: confirm
  superseded 1-12: agree
  gap 1: record -- wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it
  human 1: open -- forward watch of a queued record on the branch calendar
  human 2: pass

## Phase 35

archived_dir: .planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover
outcome_status: passed
outcome_score: 247/247 must-haves verified
verified: 2026-12-19T00:51:52Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
phase_42_outcome: passed; 247/247 must-haves verified; 2026-12-17T13:42:52Z; 1003b8d301535f510f8095277fd9b395cc493486; none; the keys above are the Phase 42.1 re-run's (see "### Phase 35 (42.1 re-run)"); superseded, gaps and the reply below are the Phase 42 checkpoint's
superseded: FIX-02 (35-02 truth 4, detach-never-delete asserted for the run's own unconfirmed RUN:{pk} container); FIX-02 (35-06 truth 8, the bare container's detach-never-delete rule); FIX-02 (35-09 truth 6, "a four-element tuple" now three); Phase 40 D-01/D-04 (35-07 truth 5, throwaway copy of the developer database now a fresh scratch database); Phase 40 D-03/D-04 (35-11 truth 4, "runs against the real developer database" now a snapshot); Phase 40 D-03/D-04 (35-11 truth 8, the "un-routed" branch). All six are split parts of truths whose remaining part is counted; 7 whole truths replaced within v2.4 by later Phase 35 gap-closure plans are out of the count and named in the report body
gaps: none
human_items_left_open: none
finalise_dispatch: yes
inserted_42_1: no
fix_ids: none
decided_at: 2026-12-17T13:42:10Z
reply_collected: the developer typed all three lines; the first two (superseded 1-6 and d17) came in one message together with a request to see human item 1 summarised again, and "human 1: pass" came in the next message after that summary was shown
developer_reply: |
  Superseded 1-6: agree
  d17: agree
  human 1: pass
d17_check: snapshot 2026-12-16T15:27:28-0800: 0 trigger rows (30 ALLOC events, 0 human-confirmed, 595 links); none found, todo stays parked; the developer agreed on 2026-12-17

## Phase 36

archived_dir: .planning/milestones/v2.4-phases/36-unattended-operation
outcome_status: passed
outcome_score: 86/86 must-haves verified
verified: 2026-12-19T06:18:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
phase_42_outcome: gaps_found; 82/85 must-haves verified; 2026-12-17T21:47:36Z; 1003b8d301535f510f8095277fd9b395cc493486; none; the keys above are the Phase 42.1 re-run's (see "### Phase 36 (42.1 re-run)"); superseded, gaps and the reply below are the Phase 42 checkpoint's
superseded: FIX-08 (36-03 truth 6, the clause "fails only when at least one row failed" of the discovery step; the rest of the truth is counted). The WR-22 override (36-01 truth 10) is carried with its premise re-cited at HEAD (unattended.py:211, backfill_lco_observations.py:383, root logger INFO at settings.py:176) and agreed by the developer; 3 whole truths replaced within v2.4 are out of the count and named in the report body
gaps: G1: portal requests on the unattended path have no timeout, so a stalled read holds the cron lock and stops the schedule (SC 1) -> fix-now FIX-16; G2: step 1 of "Setting it up on a fresh host" is 94 lines and too long to follow (SC 5, 36-05 truth 1; from failed human item 2) -> fix-now FIX-17
human_items_left_open: none
finalise_dispatch: yes
inserted_42_1: .planning/phases/42.1-re-verification-fixes
fix_ids: FIX-16, FIX-17
decided_at: 2026-12-17T21:45:59Z
reply_collected: the developer typed every line; the lines came over several messages on 2026-12-17; the `human 2` line joins the developer's reading of the two runbook passages with their later answer "fix-now -- 42.1 is editing the runbook anyway"; for human 1 the orchestrating session read the Healthchecks.io emails at the developer's request and showed the times before the developer answered pass; the reboot sentence is the developer's answer to how the 2026-12-16 12:15Z tick ended
developer_reply: |
  superseded 1: agree
  wr22: agree
  gap 1: fix-now -- 3 failures is at least 1 too many
  human 3: pass
  human 1: pass
  I rebooted the machine 1 day and 4 hours ago (security kernel update) so that probably cleared the 16 December 12:15Z stall
  human 2: fail -- For human 2: step 8. (lines 2490-2502) is fine. step 1. is incredibly wordy and verbose, it's taking 100 lines to basically say `mkdir -p <someplace that doesn't get wiped on reboot>`. It's a run*book* not run-war-and-peace... I think it should be rewritten to be much shorter, maybe 10 lines max, otherwise anyone trying to follow it is going to lose the will to live and quit at the first hurdle before trying to install it -- fix-now -- 42.1 is editing the runbook anyway
  decided_at: 2026-12-17T21:45:59Z
  finalise_dispatch: yes
  inserted_42_1: .planning/phases/42.1-re-verification-fixes

## Phase 37

archived_dir: .planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps
outcome_status: gaps_found
outcome_score: 94/95 must-haves verified
verified: 2026-12-19T18:56:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
phase_42_outcome: gaps_found; 92/95 must-haves verified; 2026-12-17T22:54:23Z; 1003b8d301535f510f8095277fd9b395cc493486; none; the keys above are the Phase 42.1 re-run's (see "### Phase 37 (42.1 re-run)"); superseded, gaps and the reply below are the Phase 42 checkpoint's
superseded: FIX-15 (37-01 truth 3, the nine-entry legend order now ten with [o] Part observed); FIX-14 (37-01 truth 4, the portal-cancelled record clause: a CANCELED request that never held a block has no event); FIX-15 (37-07 truth 1, the runbook's "nine markers" now ten); FIX-10 (37-05 truth 1, the unused-so-far clause for a run whose figure is its proposal's estimate); FIX-10 (37-10 truth 1, the row reading "[U] not yet known" now a proposal line above the table); FIX-10 (37-10 truth 4, render_progress() drops the [U] segment for a run with a proposal line). All six are split parts of truths whose remaining part is counted; 1 whole truth and 3 split parts replaced within v2.4 are out of the count and named in the report body, a classification the developer agreed
gaps: G1: the gap analysis resolves LCO sites through the one-entry table {'coj': 'E10'}, so a COJ 1-metre or 0.4-metre observation claims the 2-metre's night at E10 and a 1-metre observation of a class-wide run at another site is left unplaced (SC 5, 37-03 truth 1) -> fix-now FIX-18; G2: a part-observed [o] night claims no night in the gap analysis (SC 5; Didymos July 2026 records 48, 51 and 54) -> recorded (a part-observed night does not count as covered); G3: an unused awarded night drawn as a filled bar shows no dashed border that can be made out, and the legend does not explain the status ring (SC 4, 37-06 truth 2; from failed human item 1) -> fix-now FIX-19
human_items_left_open: none
finalise_dispatch: yes
inserted_42_1: already
fix_ids: FIX-18, FIX-19
decided_at: 2026-12-17T22:52:48Z
reply_collected: the developer typed every line over several messages on 2026-12-17; `gap 1: fix-now` came first without a reason and the next line is the developer's answer when asked for one ("verifier's reason" adopts the report's `proposed_reason` for G1); the human 1 line was given after the developer looked at the July 2026 calendar on this branch and sent a screenshot of the 13 July cell; `classification: agree` answers the orchestrating session's question about the report's advisory 2
developer_reply: |
  superseded 1-6: agree
  gap 1: fix-now
  verifier's reason. 1m0 and 0m4 observations at COJ should not get mapped to a 2m0 site code (E10), that's Just Wrong.
  gap 2:  record -- part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not
  human 1: fail -- Hard to tell if the [U] NTT EFOSC2 has a border (looking at July 13); the FTS MuSCAT4 definitely does [Image #1] (It does look faded and the tooltop shows up). Agree with the description for the 8 July one and would say those can be told apart. Not clear what the status is supposed to show; there is no explanation in the legend. Is it for blocks that had issues in some way. Clicking the  legend entry "[U] Unused awarded night" does toggle them on and off correctly -- fix-now -- no visible dashed border of sufficient contrast for certain filled blocks and no legend entry for ring around blocks
  classification: agree
  decided_at: 2026-12-17T22:52:48Z
  finalise_dispatch: yes
  inserted_42_1: already

## Phase 37.1

archived_dir: .planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int
outcome_status: gaps_found
outcome_score: 176/177 must-haves verified
verified: 2026-12-19T19:18:08Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
phase_42_outcome: gaps_found; 176/177 must-haves verified; 2026-12-17T23:54:15Z; 1003b8d301535f510f8095277fd9b395cc493486; none; the keys above are the Phase 42.1 re-run's (see "### Phase 37.1 (42.1 re-run)"); superseded, gaps and the reply below are the Phase 42 checkpoint's
superseded: 16 split parts, all agreed: FIX-08 x5 (37.1-01's sweep-summary ending, now with 'links failed: N', a raised link write as a failed outcome, the unattended 'step discovery:' line, backfill_lco_observation_records' summary ending, and the runbook's wording of that line); Phase 40 CONTEXT decisions x3 (D-01 with D-04, D-06/D-08/D-10/D-11, D-11/D-13/D-14: the notebook scratch-database setup and the notebook guard); FIX-15 x4 (the [X] legend row, its runbook clause, and the took-data lookup in _resolve_took_data() with its second production caller); and the FIX-12/FIX-08/FIX-15 notebook counts x4 (backfill_lco_observations_demo.ipynb now 59 cells, 32 code cells, 31 PASS lines). All sixteen are split parts of truths whose remaining part is counted; 3 whole truths replaced within v2.4 by later Phase 37.1 plans or UAT decisions are out of the count and named in the report body
gaps: G1 recorded: 37.1-17 truth 10 (IN-38) -- the runbook holds a real LCO request id, 4378036, in an example failing-tick log line (docs/runbooks/telescope_runs_calendar.rst:2724) -> recorded (verifier's record: wording in an example log line, not behaviour; a public portal request number, not a credential; the correction example IN-38 protects is fine)
human_items_left_open: none
finalise_dispatch: yes
inserted_42_1: already
fix_ids: none
decided_at: 2026-12-17T23:53:21Z
reply_collected: the developer typed each line in its own message on 2026-12-17; the orchestrating session read "verifier's record" as adopting the report's own `proposed_reason` for G1, told the developer that reading, and the developer did not correct it; `human 1: pass` came after the developer was shown the ten judgment-tier prohibition verdicts J1-J10 in a table
developer_reply: |
  superseded 1-16: agree
  gap 1: record -- verifier's record
  human 1: pass
  decided_at: 2026-12-17T23:53:21Z
  finalise_dispatch: yes
  inserted_42_1: already

## Phase 42.1 re-runs

One subsection per re-run, filled by plans 42.1-06 to 42.1-10 when the verifier has reported and the developer has decided; the order 34, 35, 36, 37, 37.1 is Phase 42's D-12. A value of `pending` means not yet decided.

### Phase 34 (42.1 re-run)

mode: full
outcome_status: gaps_found
outcome_score: 91/94 must-haves verified
verified: 2026-12-18T23:20:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
gaps_closed: none
gaps: G-34-R1: the demo notebook calls the committed 2026-09-15 baseline JSON the SCHED-06 closure evidence (34-04 truth 6, 34-07 truth 4), carried unchanged from Phase 42 -> recorded (wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it); no new gap
superseded: 12 (ids 1-12 of the Phase 42 list, all re-checked and agreed again; no new supersession from FIX-16 to FIX-19); 1 deferred to Phase 37 (34-03 truth 2), out of the count
human_items_left_open: human 1 (SC 4 / SCHED-06 live narrowing [Q] -> [S] -> [O]) -- open: the forward watch continues (record 4463881 reached [S] in a logged tick on 2026-12-18; its [O] step can be read after 2026-12-24)
finalise_dispatch: no
fix_ids: none
decided_at: 2026-12-19T00:39:23Z
developer_reply: |
  superseded 1: agree
  superseded 2: agree
  superseded 3: agree
  superseded 4: agree
  superseded 5: agree
  superseded 6: agree
  superseded 7: agree
  superseded 8: agree
  superseded 9: agree
  superseded 10: agree
  superseded 11: agree
  superseded 12: agree
  gap 1: record -- wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it
  human 1: open -- the forward watch continues (4463881 reached [S]; read its [O] step after 2026-12-24)
  decided_at: 2026-12-19T00:39:23Z
  finalise_dispatch: no
  inserted_phase: no

### Phase 35 (42.1 re-run)

mode: delta
outcome_status: passed
outcome_score: 247/247 must-haves verified
verified: 2026-12-19T00:51:52Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
delta_split: 42 re-derived, 205 carried with git diff evidence
gaps_closed: none
gaps: none
superseded: 6 (ids 1-6 of the Phase 42 list, all re-checked and agreed again; no new supersession from FIX-16 to FIX-19); 7 whole truths replaced within v2.4 are out of the count
human_items_left_open: none
finalise_dispatch: no
fix_ids: none
decided_at: 2026-12-19T00:59:39Z
developer_reply: |
  delta: agree
  superseded 1: agree
  superseded 2: agree
  superseded 3: agree
  superseded 4: agree
  superseded 5: agree
  superseded 6: agree
  decided_at: 2026-12-19T00:59:39Z
  finalise_dispatch: no
  full_mode_redispatch: no
  inserted_phase: no

### Phase 36 (42.1 re-run)

mode: full
outcome_status: passed
outcome_score: 86/86 must-haves verified
verified: 2026-12-19T06:18:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
gaps_closed: G1 (FIX-16), G2 (FIX-17)
closures: G1 (FIX-16) closed; G2 (FIX-17) closed
gaps: none
superseded: 1 (FIX-08, 36-03 truth 6, the clause "fails only when at least one row failed" of the discovery step; re-checked and agreed again; no new supersession from FIX-16 to FIX-19); 3 whole truths replaced within v2.4 are out of the count. The WR-22 override (36-01 truth 10) is carried with `accepted_by` and `accepted_at` (2026-09-18T09:04:00Z) unchanged and its premise re-cited at HEAD (unattended.py:211, backfill_lco_observations.py:401, root logger INFO at settings.py:176); agreed by the developer
human_items_left_open: none
finalise_dispatch: yes
fix_ids: none
decided_at: 2026-12-19T06:16:18Z
notes: human item 2 (the stuck-tick recipe in the "lock held" entry) was passed with research assumption A1 (killing the Python process releases both the cron lock and the heartbeat lock) still untested on a live stall; advisories 7 (the crontab template's closing comment at deploy/cron/fomo.crontab.example:69-75 still says to create /var/lock/fomo) and 8 (the runbook's "does not end by itself" overstates the full-outage case; the tick ends after about 15 minutes) are open advisories, not gaps
developer_reply: |
  closed G1: agree
  closed G2: agree
  wr22: agree
  superseded 1: agree
  human 1: pass
  human 2: pass
  decided_at: 2026-12-19T06:16:18Z
  finalise_dispatch: yes
  inserted_phase: no

### Phase 37 (42.1 re-run)

mode: full
outcome_status: gaps_found
outcome_score: 94/95 must-haves verified
verified: 2026-12-19T18:56:00Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
gaps_closed: G1 (FIX-18), G3 (FIX-19)
closures: G1 (FIX-18) closed; G3 (FIX-19) closed
gaps: G2: a part-observed [o] night claims no night in the gap analysis (SC 5; Didymos July 2026 records 48, 51 and 54), carried unchanged from Phase 42 -> recorded (part-observed nights should not count as covered; FOMO and the calendar cannot know whether the partial data satisfies the original science goals; a future upgrade could count it as "partially covered", pending additional DQC, with a way for the user to say later whether it was good enough)
superseded: 6 split parts (FIX-15 x2: 37-01 truth 3 and 37-07 truth 1; FIX-14: 37-01 truth 4; FIX-10 x3: 37-05 truth 1 and 37-10 truths 1 and 4); all re-checked and agreed again; no new supersession from FIX-18 or FIX-19); 1 whole truth and 3 split parts replaced within v2.4 are out of the count (classification agreed at the Phase 42 checkpoint)
human_items_left_open: none
finalise_dispatch: yes
fix_ids: none
decided_at: 2026-12-19T18:54:08Z
notes: human items 1 and 2 passed on the developer's look at the July 2026 calendar on this checkout's dev server (13 July: the dashed border of the filled bar [U] NTT EFOSC2 against the timed chip [U] FTS MuSCAT4; the ring entries of the legend), so SC 4 counts as verified; advisories 5 to 8 are new and stay open as advisories, not gaps: 5 campaign 8 (KEY2026B-004_targets) has no run with a site, so it has no gap page and FIX-18's result, with the new "Claimed at another telescope" line, shows on no live page today; 6 the "site unknown" and "elsewhere" counts cover the whole campaign calendar, not the window analysed; 7 on a chip whose is_verified is False the unverified-label inline dash overrides the new dash (no such row today); 8 the runbook says the ring is drawn "around a month cell" where it is drawn around an entry's chip
developer_reply: |
  closed G1: agree
  closed G3: agree
  gap 1: record -- part-observed nights should not count as covered. FOMO and the calendar have no way of knowing whether the partial data taken satisfies the original science goals of the observations. A future upgrade could be to count it as 'partially covered', pending additional DQC, with a way for the user to indicate later if it was good enough and therefore counts as 'covered' or not
  superseded 1: agree
  superseded 2: agree
  superseded 3: agree
  superseded 4: agree
  superseded 5: agree
  superseded 6: agree
  human 1: pass
  human 2: pass
  decided_at: 2026-12-19T18:54:08Z
  finalise_dispatch: yes
  inserted_phase: no

### Phase 37.1 (42.1 re-run)

mode: delta
outcome_status: gaps_found
outcome_score: 176/177 must-haves verified
verified: 2026-12-19T19:18:08Z
trigger_sha: 0d8fa71b2ce3a0cc4959c9762160c06c2fe33014
delta_split: 142 re-derived, 35 carried with git diff evidence
gaps_closed: none
gaps: G1: 37.1-17 truth 10 (IN-38), the runbook holds a real LCO request id in the example failing-tick log line under "Walking through a first tick" (now telescope_runs_calendar.rst:2679, was :2724), untouched by Phase 42.1, carried unchanged from Phase 42 -> recorded (verifier's record: wording in an example log line, not behaviour; the id is a public portal request number, not a credential; the correction example IN-38 protects is fine); no new gap
superseded: 16 split parts (ids 1-16 of the Phase 42 list: FIX-08 x5, Phase 40 decisions x3, FIX-15 x4, and the four backfill-notebook count parts, now recounted at the code head as 61 cells, 33 code cells, 33 PASS lines with FIX-16's two new cells cited beside FIX-12, FIX-08 and FIX-15); all re-checked and agreed again; no truth newly superseded by FIX-16 to FIX-19; 3 whole truths replaced within v2.4 are out of the count
human_items_left_open: none
finalise_dispatch: no
fix_ids: none
decided_at: 2026-12-19T19:34:00Z
notes: no human item this round; the ten judgment-tier prohibitions J1-J10 (human 1 passed at Phase 42) were re-assessed for J1, J2, J3, J5, J6 and J7 at the code head and all still hold, J4, J8, J9 and J10 are carried; three advisories carried (the six v2.5 review-warning closings, the 84-character runbook line, the stale IN-46 and IN-47 bookkeeping in 37.1-REVIEW-DISPOSITION.md); full_mode_redispatch: no; inserted_phase: no
developer_reply: |
  delta: agree
  superseded 1: agree
  superseded 2: agree
  superseded 3: agree
  superseded 4: agree
  superseded 5: agree
  superseded 6: agree
  superseded 7: agree
  superseded 8: agree
  superseded 9: agree
  superseded 10: agree
  superseded 11: agree
  superseded 12: agree
  superseded 13: agree
  superseded 14: agree
  superseded 15: agree
  superseded 16: agree
  gap 1: record -- verifier's record -- the developer adopted the report's proposed reason: wording in an example log line, not behaviour; the id is a public portal request number, not a credential; the correction example IN-38 protects is fine
  decided_at: 2026-12-19T19:34:00Z
  finalise_dispatch: no
  full_mode_redispatch: no
  inserted_phase: no

## Final

final_head: 81009c4c586be07259b95b71c5cd90402817a83b
code_changed_since_base: yes (28 files outside .planning from Phase 42.1; nothing outside .planning differs between its code head 0d8fa71b, where all five reports were re-run, and this HEAD)
final_unit_suite: Ran 2708 tests in 17.475s, OK, exit 0 (python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel; log $HOME/tmp/phase42/logs/final-unit.log)
final_functional_suite: Ran 15 tests in 11.878s, OK, exit 0 (python manage.py test --tag functional; log $HOME/tmp/phase42/logs/final-functional.log)
status_sweep: phase 34: gaps_found; phase 35: passed; phase 36: passed; phase 37: gaps_found; phase 37.1: gaps_found
milestones_written: 2026-12-19; table rows 34, 35, 36, 37, 37.1; postscript added; REVERIFY-01..03 complete
