Verify phase 34 goal achievement (ARCHIVED v2.4 phase; Phase 42 re-verification against v2.5 HEAD 1003b8d301535f510f8095277fd9b395cc493486).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger
Phase goal (verbatim, .planning/milestones/v2.4-ROADMAP.md line 208):
**Goal**: Every LCO/SOAR observation record draws its own calendar event and keeps it current on every save with no operator command, and the old LCO sync command is retired in its favour — one writer for observation-backed nights.
Phase requirement IDs (verbatim, line 210):
**Requirements**: PROJ-01, PROJ-02, PROJ-03, PROJ-04, PROJ-05, PROJ-06, TRIG-01, TRIG-02, TRIG-03, SCHED-06, ANNOT-03
Success criteria -- the roadmap contract, verbatim from lines 215-219. Do NOT call roadmap.get-phase or roadmap.analyze: this phase is not in the active .planning/ROADMAP.md.
  1. Every LCO/SOAR `ObservationRecord` has exactly one calendar event, keyed by its facility observation URL, spanning the request window while queued, the placed block once scheduled, and the observed block once observed — proven across all 146 real `KEY2026B-004` records; a terminal-negative record (expired / cancelled / failure limit) keeps a visibly marked event on its window night instead of vanishing
  2. Saving a record updates its event with no operator command — including the scheduler's schedule-only placement save that TOM's own hook misses, and the `updatestatus` path — while a save that changes nothing writes nothing and a projector error is logged rather than aborting the record save
  3. An operator can re-project any set of records with one sweep command (`--dry-run` supported, per-record failures isolated) as the backstop for bulk-write paths and backfill; a second sweep reports everything unchanged, and no event outside the projector's own key namespace is created, modified, or deleted
  4. Over real nights, a user watches a `KEY2026B-004` record's event narrow queued → scheduled → observed with nobody running anything (closing spike 004's PARTIAL verdict), and every event title is short enough to read in a month cell
  5. `sync_lco_observation_calendar` no longer exists — the same events come from the projector and sweep in the same key namespace, with its runbook section, demo notebook and tests migrated rather than duplicated, and `sync_gemini_observation_calendar` stays as submission-echo with its no-facility-read-back caveat documented
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md; every v2.4 id there already reads Complete).
Write the report to /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md. Read the existing report with the Read tool before you Write it (in parts if it is long).
Previous report: status passed, score 14/14 must-haves verified, verified 2026-09-15T02:14:56Z, digest v1.
Files changed since the last pass (verification.status moved_files at BASE 1003b8d3) -- the starting point for "what changed", not the full set a truth may rest on:
- .planning/REQUIREMENTS.md
- CLAUDE.md
- docs/notebooks.rst
- docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb
- docs/notebooks/pre_executed/project_observation_calendar_demo.ipynb
- docs/notebooks/pre_executed/sync_gemini_observation_calendar_demo.ipynb
- docs/runbooks/telescope_runs_calendar.rst
- solsys_code/allocation_projector.py
- solsys_code/apps.py
- solsys_code/calendar_utils.py
- solsys_code/campaign_attribution.py
- solsys_code/management/commands/project_observation_calendar.py
- solsys_code/observation_projector.py
- solsys_code/templatetags/calendar_display_extras.py
- solsys_code/tests/test_calendar_display_extras.py
- solsys_code/tests/test_calendar_template.py
- solsys_code/tests/test_calendar_utils.py
- solsys_code/tests/test_campaign_attribution.py
- solsys_code/tests/test_observation_projector.py
- solsys_code/tests/test_observation_projector_signals.py
- solsys_code/tests/test_project_observation_calendar.py
- src/templates/tom_calendar/partials/calendar.html
- src/templates/tom_calendar/partials/event_form.html
Suite evidence: cite /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md (one full-suite run at BASE, D-11). Do not re-run the whole suite.
Rules: read /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md in full before anything else and follow it; where it differs from your stock steps, it wins.
<required_reading>
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-VERIFIER-BRIEF.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/*-PLAN.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/*-SUMMARY.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/*-UAT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/*-CONTEXT.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/*-RESEARCH.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md (the previous report)
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md
- /home/tlister/git/fomo_devel/.planning/milestones/v2.4-ROADMAP.md (lines 206-219 only)
- /home/tlister/git/fomo_devel/.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md
- /home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md (the FIX sections, for citations)
- /home/tlister/git/fomo_devel/.planning/debug/cancelled-cadence-and-expired-record-events.md
- /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-BASELINE.md
</required_reading>
## Phase-specific leads
Leads, not findings. Decide each under the brief's sections 5 and 6 (D-02, D-05).
a. FIX-14 against 34-01's PROJ-03 must-have (in `34-01-PLAN.md`: a record in a facility failure state keeps its full submitted window and a visible marker, never a dropped or unmarked event) and Phase 34 SC 1 (a terminal-negative record keeps a visibly marked event on its window night instead of vanishing). FIX-14 was approved 2026-10-13T04:21:50Z in `.planning/debug/cancelled-cadence-and-expired-record-events.md` as the one narrow exception to that v2.4 rule: a CANCELED record with no stored block is stage `cancelled-unplaced` and gets no event (`solsys_code/observation_projector.py` `stage_for`; sweep counters `cancelled_unplaced` and `cancelled_unplaced_kept`). A CANCELED record that holds a block keeps `[C]`; under 41.1's GC-02 a staff-confirmed cancelled-unplaced event is kept and re-marked `[C]`. Split the truth (brief 6): the cancelled-unplaced case goes under `superseded:` citing FIX-14; the block-holding CANCELED, WINDOW_EXPIRED and FAILURE_LIMIT_REACHED cases stay verified or gapped. Never drop the whole truth.
b. FIX-12 against the Phase 34 title token and PROJ-06's tested width contract (the marker and the telescope token both inside `title[:16]`): `telescope_token` now gives the restricted site (`LSC-1m0`), `LCO-<class>` when the request may run at any site, and the observed site once a block is placed (`.planning/phases/41.1-triage-fixes/41.1-CONTEXT.md` D-11). Re-test the width at HEAD with the new tokens.
c. FIX-06 (a dry-run sweep reports the site lookups as "not attempted (dry run)"; `observation_projector.format_sweep_counters`) and FIX-15 (`[o]` instead of `[X]` for a WINDOW_EXPIRED record whose `parameters['took_data']` is true) touch Phase 34's sweep-summary and failure-marker truths.
d. Notebook truths: `34-UAT.md` test 18 describes notebook output executed against the real developer database, which v2.5 forbade (WARN-05; Phase 40's snapshot-mode decision, `.planning/phases/40-notebook-isolation-attribution-page/40-CONTEXT.md` D-02). Re-derive notebook truths from the committed output and the guard test (D-07); if a truth's wording itself was changed, the citable id is the Phase 40 CONTEXT D-nn, not WARN-05 alone.
e. Carried human evidence: `34-UAT.md` test 3 (SCHED-06 narrowing watch, pass). Carry it only if the narrowing path -- the `post_save` receiver, `project_record`, `record_time_window`, and block selection, which Phase 37.1 changed to follow the block the scheduler placed -- is unchanged in effect at HEAD; otherwise make it a human item (D-05, D-13).
f. The old `deferred:` entry (the two title-prefix vocabularies, addressed in Phase 37): Phase 37 delivered `solsys_code/status_vocabulary.py`; verify it now as a truth citing Phase 37's code at HEAD. The three old `advisory:` entries rested on a byte-identical developer database, which no longer applies (D-06): re-derive each or drop it with a reason.
g. PROJ-04 is mapped to Phase 33 (carrier fields) and Phase 34 (shared title stem) in `v2.4-REQUIREMENTS.md`; it is not orphaned.
h. SC 5: `sync_lco_observation_calendar` must still be absent at HEAD, with the projector and sweep producing the same events in the same key namespace and the runbook describing the replacement.
Pre-flight 2026-10-16: verification.status stale; fingerprint over 21 HEAD-existing moved files exits 0 (v3).
