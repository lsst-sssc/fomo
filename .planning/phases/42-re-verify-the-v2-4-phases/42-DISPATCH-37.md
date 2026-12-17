Verify phase 37 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 375):
**Goal**: The layered calendar reads correctly to everyone — one status vocabulary instead of three that agree by convention, an ongoing public tally of what each run and campaign actually got, unused awarded nights that look unused, and coverage gaps that count every observation.
Phase requirement IDs (verbatim, line 377):
**Requirements**: STATUS-01, STATUS-02, TALLY-01, TALLY-02, TALLY-03, UNUSED-01, GAPB-01
Success criteria -- the roadmap contract, verbatim from lines 382-386. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. One status vocabulary drives every calendar title prefix and status ring — the three parallel prefix maps are gone, a placed-but-unobserved night has its own named state, and terminal-state detection goes through one facility-aware classifier instead of a hardcoded `status == 'COMPLETED'` check
  2. Any visitor — not only staff — sees on each run a live tally of linked observation groups and records and of nights observed / scheduled / expired-or-failed / unused so far, updating as the projector narrows, and the campaign page rolls the same tally up across its runs
  3. A run's `run_status` never changes by itself: whatever its linked records did, it stays what a staff member set
  4. An awarded night that came and went with nothing scheduled or observed is visibly different on the calendar from a night that was actually observed
  5. Coverage-gap analysis counts every observation on the campaign calendar, so classical and queue time is no longer reported as unclaimed
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 5/5 must-haves verified, verified 2026-09-21T18:41:52Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/allocation_projector.py
- solsys_code/calendar_utils.py
- solsys_code/campaign_gap.py
- solsys_code/campaign_reconciler.py
- solsys_code/campaign_tables.py
- solsys_code/campaign_tally.py
- solsys_code/campaign_views.py
- solsys_code/observation_projector.py
- solsys_code/proposal_allocation.py
- solsys_code/status_vocabulary.py
- solsys_code/templatetags/calendar_display_extras.py
- solsys_code/tests/test_campaign_tally.py
- solsys_code/tests/test_campaign_views.py
- solsys_code/unattended.py
- src/templates/campaigns/campaign_list.html
- src/templates/campaigns/campaignrun_table.html
- src/templates/tom_calendar/partials/calendar.html
- src/templates/tom_calendar/partials/event_form.html
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 373-386 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
## Decisions from earlier Phase 42 checkpoints
Score rule, as the ledger's `score_rule:` line now reads (confirmed at the Phase 34 checkpoint, 2026-12-16): "superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately (confirmed at the Phase 34 checkpoint, 2026-12-16)". Apply it here.
Two FIX ids are queued for Phase 42.1 and are NOT yet landed; the ledger's `## Phase 36` records both as the developer's fix-now decisions of 2026-12-17. The verifier judges every Phase 37 truth against HEAD as it stands, where neither fix has landed.
- FIX-16 (a finite timeout on the portal requests the unattended path makes, so a stalled read is a step failure and not a held cron lock). It closes the Phase 36 gap on SC 1. It names `solsys_code/management/commands/backfill_lco_observations.py` and `solsys_code/observation_blocks.py` (neither is in this packet's moved-files list), takes its timeout constant "in the style of" `_API_TIMEOUT_SECONDS` in `solsys_code/calendar_utils.py` and `solsys_code/proposal_allocation.py` (both ARE in the moved-files list, but they are named only as the style to copy, not as files to edit), and owes runbook wording in the "Repeated lock held lines" entry and the "How do I run everything unattended?" section of `docs/runbooks/telescope_runs_calendar.rst` (in the moved-files list). It touches no Phase 37 truth.
- FIX-17 (documentation only: step 1 of "Setting it up on a fresh host" in the same runbook rewritten to about 10 lines). It closes the Phase 36 gap on SC 5. The only packet file it touches is `docs/runbooks/telescope_runs_calendar.rst`, in a section Phase 37 does not own (Phase 37's runbook text is the unused-figure troubleshooting entry and the status vocabulary). It touches no Phase 37 truth.
Earlier checkpoints decided no other FIX id: Phase 34 recorded its one gap (no FIX id) and Phase 35 had no gap. `.planning/phases/42.1-re-verification-fixes` exists as the home of FIX-16 and FIX-17 but holds no landed code.
For the verifier: if you build the docs to re-check a "docs build passes" truth, build into scratch with notebook execution off (`-D nbsphinx_execute=never`). In the Phase 35 re-run a plain Sphinx build executed the three notebooks outside `docs/notebooks/pre_executed/`, and one of them re-downloaded a public file over a gitignored file under `docs/notebooks/data/`. No notebook is to be executed by any route (D-07).
## Phase-specific leads
Leads, not findings. Decide each under the brief's sections 5 and 6 (D-02, D-05, D-14).
a. FIX-15 against STATUS-01 and Phase 37's vocabulary truths. A tenth display state `PART_OBSERVED` (`[o]`, "Part observed") was added in `solsys_code/status_vocabulary.py`, counted in `campaign_tally._NIGHT_CLAIMING_STATES` (`TALLY_CACHE_KEY_VERSION` is now `v3`, `solsys_code/campaign_tally.py:63`), and given by `_failure_marker()` / `title_for()` for a WINDOW_EXPIRED record whose `parameters['took_data']` is true. The developer approved it in `.planning/debug/cancelled-cadence-and-expired-record-events.md` (backlog 999.1, fix now with `[o]`), and it is FIX-15 in `.planning/REQUIREMENTS.md`. A Phase 37 truth that fixes the number of display states (nine, not ten) or the marker set is the supersession candidate under D-02: split it (brief section 6) so the part FIX-15 changed goes under `superseded:` with its id and 41.1's proof and `counted_against_score: false`, and the rest stays counted. One vocabulary driving every title prefix and ring (SC 1) still has to hold with the new state present; test that, do not assume it.
b. FIX-10 against 37-10's truth that a rendered Progress cell for a run with no allocation events and an unfetched code still reads exactly `[U] not yet known`. The unused figure is now one line per proposal code above the campaign table, and a rendered run drops its `[U]` segment when its code has a line and it has no allocation events of its own (`_apply_unused_fields` at `solsys_code/campaign_tally.py:513`; the segment text is built at `solsys_code/campaign_tables.py:226`). That is the second supersession candidate, to be split the same way. SC 4 (an unused awarded night is visibly different from an observed one) and the runbook entry "The unused figure says it is not yet known" must still hold; test both at HEAD.
c. GAPB-01 and SC 5, part-observed nights (question 1 of the two 41.1 handed to Phase 42; source `.planning/phases/41.1-triage-fixes/41.1-10-SUMMARY.md`, section "Note for the Phase 42 planner (Open Question 3, surfaced, not changed)"). `campaign_gap._CLAIMING_DISPLAY_STATES` is still `frozenset({DisplayState.OBSERVED, DisplayState.SCHEDULED})` (`solsys_code/campaign_gap.py:57`; read at line 250 in the analysis loop), so a part-observed night is analysed as a gap. FIX-15 named only `campaign_tally._NIGHT_CLAIMING_STATES`. On Didymos, July 2026, records 48, 51 and 54 are such nights, per 41.1's note. Test SC 5 ("counts every observation on the campaign calendar") against it. Read the three records' current state from a snapshot, never from the live database: `setup_scratch_django(<root>, mode='snapshot')` if the gap code must run, or `snapshot_database` for a plain read; stamp the time of the snapshot in the report and delete the copy afterwards. FIX-09 made a past window analysable (see e), so the July 2026 window can be asked for directly. Nothing in v2.5 decided that a part-observed night should or should not claim a night, so this is no supersession (D-02): if it is a gap, give deterministic evidence and a proposed disposition under D-14; if it is not, say why with the same kind of evidence.
d. GAPB-01, site codes (question 2 of the two). `LCO_SITE_CODE_TO_OBSCODE` is `{'coj': 'E10'}` (`solsys_code/campaign_attribution.py:92`) and `solsys_code/campaign_gap.py` reads it (imported at line 27, used at line 188). 41.1-17 left both unchanged as accepted add-alongside debt (`.planning/phases/41.1-triage-fixes/41.1-17-SUMMARY.md`, key-decisions and "Boundaries kept": SEED-261007-j63, "closed by Phase 42 GAPB-01"; v2.5's deferred SITE-10), while attribution and proposal allocation now key LCO sites on `LCO_SITE_CLASS_OBSCODES`; the comment at `campaign_attribution.py:88-91` calls 'coj' -> 'E10' "a known approximation" for a COJ 1m0 observation and names Phase 42's GAPB-01 as the expected trigger, and 41.1-17 notes an E10 gap-page disagreement. Decide whether this breaks SC 5 for a class-wide LCO run observed at a site other than coj (what would the gap analysis report for it?). An "accepted debt" note is not a supersession: it needs a citable v2.5 CONTEXT D-nn or recorded approval (brief section 6), and none is known. Record your finding and a proposed disposition either way.
e. FIX-09 (the gap form has a start date defaulting to today; `clamp_date_range(start, requested_end)` at `solsys_code/campaign_gap.py:76`; the page shows "Window analysed: YYYY-MM-DD to YYYY-MM-DD", `src/templates/campaigns/campaignrun_gap_analysis.html:29`) and FIX-13 (each campaign table row's instrument cell links to its run) touch the GAPB-01 and table truths. Candidates under D-02 if a Phase 37 truth pinned the old behaviour (a window forced to start today; an instrument cell without a link).
f. TALLY-03 / SC 3: `run_status` never changes by itself. FIX-05 only changed `CampaignRun.run_status` help text and one runbook line to say `planned` covers "awarded, ongoing"; it added no `RunStatus` value and made `run_status` no less a staff decision. Re-derive SC 3 at HEAD from the code, not from the old report.
g. The old REQUIREMENTS.md bookkeeping advisory is closed (`v2.4-REQUIREMENTS.md` reads Complete); do not raise it again. Carry the old `MAX_TABLE_PER_PAGE=100` query-cost advisory (`solsys_code/campaign_views.py:136`) only if it is still true at HEAD, and say what you read.
h. No human-only evidence is carried for Phase 37: every truth is re-derived at HEAD (D-05). Old UAT results may be cited only as history; a truth that only a person can judge goes to `human_verification` as a UAT test (D-13).
Pre-flight 2026-12-17: verification.status stale; fingerprint over 20 HEAD-existing moved files exits 0 (v3).
