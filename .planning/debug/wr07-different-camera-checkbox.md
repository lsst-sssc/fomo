---
status: diagnosed
trigger: "UAT gap G-41.1-1 (Phase 41.1 Triage Fixes, test 1, round-4 code review finding WR-07). The developer chose option (b): a sole High attribution candidate whose instrument is a DIFFERENT camera at a MATCHING site must NOT keep the bulk-confirm checkbox. Today it does."
created: 2026-10-15T00:00:00Z
updated: 2026-10-15T01:20:00Z
goal: find_root_cause_only
---

## Current Focus

bug_class: Bohrbug (deterministic; reproduced every run on both orphan kinds)
hypothesis: CONFIRMED -- _sole_high_candidate_pk() (campaign_attribution.py:1046-1073) decides checkbox and server-gate eligibility from band == High, sole-High and not site_mismatch only; no instrument condition exists, and AttributionCandidate keeps no instrument number or flag a gate could read. Because at a site-tier match with full date overlap the band needs only (0.75-0.65)/0.35 = 0.286 instrument similarity, any same-family different-model pair (floored at 0.5) is High 0.825 and passes the gate.
test: done -- scratch TestCase reproduction, in-memory gate patch over 269 real attribution tests, lowered-floor falsification.
expecting: n/a (diagnosis complete)
next_action: Return ROOT CAUSE FOUND to the caller (goal find_root_cause_only); no source edits.
rca:
  candidate_causes:
    - "code: the bulk-confirm gate has no instrument condition (confirmed, sufficient fix point)"
    - "config/constants: INSTRUMENT_FAMILY_ONLY_SIMILARITY 0.5 > 0.286 High threshold (contributing; refuted as a fix point -- at floor 0.0 the pair is still exactly 0.75 High via the sophia/sinistro spelling ratio 2/7)"
    - "docs/spec: the HIGH_BAND_MIN comment's 'real instrument evidence is always required' invariant has been false since 41.1-23 (contributing: it is why the gate was believed to need no instrument condition)"
  and_gate: "yes -- the outcome needs BOTH a band reachable with weak instrument evidence (weights + family floor + difflib spelling overlap) AND a gate that reads only the band and site_mismatch. Removing the second (gate condition) suffices; weakening the first (floor) does not."

## Symptoms

expected: A sole High candidate whose instrument is a different camera model at a matching site does NOT keep the bulk-confirm checkbox on the campaign attribution page, and a confirm_selected POST for that candidate is refused by the gate. Different-model pairs stay out of the checkbox; the pin test at solsys_code/tests/test_campaign_attribution.py:1862, the runbook "The checkbox gate." paragraph in docs/runbooks/telescope_runs_calendar.rst, and docs/notebooks/pre_executed/campaign_lifecycle_demo.ipynb reflect that.
actual: An LSC-1m0 orphan observation whose instrument is 1M0-SCICAM-SOPHIA, matched against a sole W85 run whose instrument is 1M0-SCICAM-SINISTRO, scores High 0.82 (0.40 site + 0.25 class + 0.35 x 0.50 tokenised instrument similarity = 0.825, site_mismatch False). The page renders the checkbox, campaign_views._is_sole_high_candidate() returns True, and a confirm_selected POST writes the link ("1 candidates confirmed."). The HIGH_BAND_MIN comment says "real instrument evidence is always required", which the code does not enforce.
errors: None (gate too permissive; no exception).
reproduction: UAT test 1 (.planning/phases/41.1-triage-fixes/41.1-UAT.md); round-4 reviewer's scratch TestCase. Pin test test_campaign_attribution.py:1862 asserts current behaviour (D-11, plan 41.1-23 must-have truth 10).
started: Introduced by plan 41.1-23 (tokenised instrument similarity, INSTRUMENT_FAMILY_ONLY_SIMILARITY); before it the pair scored 1.0. Developer now decided option (b).

## Eliminated

- hypothesis: Lowering INSTRUMENT_FAMILY_ONLY_SIMILARITY below (0.75-0.65)/0.35 = 0.286 (decision mechanism (ii)) takes the SOPHIA/SINISTRO pair out of High and so out of the checkbox.
  evidence: With the floor patched to 0.25 and to 0.0, instrument_similarity falls back to the model-token ratio sophia/sinistro = 2/7 = 0.2857142857142857 and the score is exactly 0.75 in float (>= HIGH_BAND_MIN); band stays high and _sole_high_candidate_pk still returns the run pk. Other different-model pairs (muscat/sinistro 0.2857, sbig/sinistro 0.333, spectral/sinistro 0.375, sbig/sophia 0.40, muscat/spectral 0.43) also stay High at a matching site.
  timestamp: 2026-10-15T00:42:00Z

## Evidence

- timestamp: 2026-10-15T00:05:00Z
  checked: Knowledge base .planning/debug/knowledge-base.md (keyword grep for attribution/checkbox/sole/instrument)
  found: No matching prior resolution.
  implication: No known-pattern candidate; investigate from the code.

- timestamp: 2026-10-15T00:10:00Z
  checked: solsys_code/campaign_attribution.py:146-148, 172-173, 195-196, 204-282 (weights, bands, instrument_similarity)
  found: WEIGHT_DATE_OVERLAP 0.40, WEIGHT_INSTRUMENT_SIMILARITY 0.35, WEIGHT_TELESCOPE_MATCH 0.25; HIGH_BAND_MIN 0.75, MEDIUM_BAND_MIN 0.50; _INSTRUMENT_FAMILY_TOKENS={'scicam'}, INSTRUMENT_FAMILY_ONLY_SIMILARITY=0.5. instrument_similarity() returns max(model_evidence, family_evidence) where family_evidence = 0.5 when both sides share 'scicam' (line 281-282). It returns a bare float; no family-only flag is exposed.
  implication: A same-family different-model pair is floored at 0.5 instrument similarity.

- timestamp: 2026-10-15T00:12:00Z
  checked: _build_candidate (campaign_attribution.py:681-720) and AttributionCandidate (:628-647)
  found: score = 0.40*date + 0.35*instrument + 0.25*telescope; band computed on full precision; AttributionCandidate carries run, score (rounded), band, four evidence strings and site_mismatch only. The numeric instrument_score is formatted into instrument_evidence ("tokenised similarity 0.50") and then discarded -- no field holds it.
  implication: Any instrument condition in the gate needs a new field on AttributionCandidate (e.g. the instrument score or a model-match flag); site_mismatch is the only boolean a gate can key on today.

- timestamp: 2026-10-15T00:14:00Z
  checked: _sole_high_candidate_pk (campaign_attribution.py:1046-1073)
  found: "high = [c for c in candidates if c.band == BAND_HIGH]; if len(high) == 1 and not high[0].site_mismatch: return high[0].run.pk; return None". No instrument condition.
  implication: A sole High candidate with a matching site passes regardless of instrument evidence.

- timestamp: 2026-10-15T00:16:00Z
  checked: campaign_views.py:1591-1632 (_BULK_CONFIRM_GATE_REFUSAL, _is_sole_high_candidate) and :1759-1823 (_confirm_selected)
  found: _is_sole_high_candidate re-scores the orphan (candidates_for_event / candidates_for_record) and returns campaign_attribution._sole_high_candidate_pk(candidates) == run_pk. _confirm_selected writes only when candidate.band == BAND_HIGH and _is_sole_high_candidate(...); a failure sets any_gate_refused and warns _BULK_CONFIRM_GATE_REFUSAL ("Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time."). Template src/templates/campaigns/attribution_queue.html:86 and :229 render the checkbox only when candidate.run.pk == group.sole_high_candidate_pk.
  implication: Page and server share one rule; changing _sole_high_candidate_pk() changes both with no view change.

- timestamp: 2026-10-15T00:20:00Z
  checked: difflib arithmetic (stdlib, same calls as instrument_similarity) for tokens 'sophia' vs 'sinistro'
  found: SequenceMatcher ratio = 0.2857142857142857 (2/7) both orders; High needs instrument >= (0.75-0.65)/0.35 = 0.28571428571428564. Score with the 0.5 family floor = 0.825 (displayed 0.82). Score WITHOUT the family floor = 0.40 + 0.35*(2/7) + 0.25 = 0.75 exactly in float, >= HIGH_BAND_MIN -> still High. Other different-model LCO pairs without the floor: muscat/sinistro 0.2857 (0.75 High), sbig/sinistro 0.333 (0.767 High), spectral/sinistro 0.375 (0.781 High), sbig/sophia 0.40 (0.79 High), muscat/spectral 0.43 (0.80 High); qhy600 pairs 0.0-0.17 (not High).
  implication: Mechanism (ii) (lowering INSTRUMENT_FAMILY_ONLY_SIMILARITY below 0.286) does NOT exclude the reported SOPHIA/SINISTRO pair: the model tokens alone reach exactly 0.75. It would only change pairs whose model ratio is below 2/7. Mechanism (ii) is insufficient, not just broader.

- timestamp: 2026-10-15T00:22:00Z
  checked: Which telescope tier lets a family-only (0.5) pair reach High
  found: site tier (1.0): needs date >= 0.8125; aperture-only (0.6): needs instrument >= 0.571 (0.5 fails); indeterminate (0.3): needs 0.786 (fails); NONE: needs 1.0.
  implication: "Different camera at a matching site" is the only way a family-only pair is High; the reported case is the whole class for the 0.5 floor.

- timestamp: 2026-10-15T00:40:00Z
  checked: Scratch TestCase (outside the repo, scratchpad/wr07/wr07_scratch_tests.py) run with python manage.py test on the test database; fixture = W85 Observatory, sole run 1M0-SCICAM-SINISTRO class 1m0 at W85, window 2026-09-01..02; orphan event telescope LSC-1m0 and orphan record request_site lsc, both 1M0-SCICAM-SOPHIA
  found: EVENT and RECORD both: band high, score 0.82, site_mismatch False, instrument_evidence "... tokenised similarity 0.50", telescope_evidence "orphan LCO site code 'lsc' (1m0) resolves to obscodes W85, W86, W87, which include the run's site obscode W85"; _sole_high_candidate_pk == run pk; _is_sole_high_candidate True; page contains value="event:<pk>:<run>"; confirm_selected POST -> ['1 candidates confirmed.'] and the link is written. Control (same model SINISTRO): high 1.0, similarity 1.00, checkbox.
  implication: Symptom reproduced exactly on both orphan kinds; the gate is the only thing between a different-camera High and a bulk write.

- timestamp: 2026-10-15T00:42:00Z
  checked: Falsification test for mechanism (ii): mock.patch campaign_attribution.INSTRUMENT_FAMILY_ONLY_SIMILARITY to 0.25 and to 0.0, re-score the same event
  found: Both floors: instrument_similarity = 0.2857142857142857 (model tokens sophia/sinistro), raw score 0.75, band high, score 0.75, _sole_high_candidate_pk == run pk (checkbox kept).
  implication: Lowering the family floor below 0.286 does NOT take the reported pair out of the checkbox. Mechanism (ii) is refuted for the very case WR-07 names.

- timestamp: 2026-10-15T00:44:00Z
  checked: Real instrument_similarity on other pairs
  found: 2M0-SCICAM-MUSCAT vs FTS/MuSCAT4 0.923 (base view fixture, same instrument, different spelling); 2M0-SCICAM-MUSCAT vs 2M0-SCICAM-SPECTRAL 0.5; NTT/EFOSC2 vs NTT/SOFI 1.0; SOAR/Goodman vs SOAR/TripleSpec 1.0; 1M0-SCICAM-SINISTRO vs 'LCO 1m0 / Sinistro' 1.0.
  implication: (1) A gate keyed on "instrument score above the family floor" keeps every same-model fixture (0.923 and 1.0) and drops every family-only pair (exactly 0.5). (2) Separate, wider weakness outside WR-07's SCICAM class: two non-family TEL/INST strings on the same telescope score a full 1.0 because the shared telescope token (ntt, soar) matches; no score-based gate can see those. Flag to planner as out-of-scope / follow-up, not part of this fix.

- timestamp: 2026-10-15T01:00:00Z
  checked: Scratch module scratchpad/wr07/wr07_patched.py patches campaign_attribution._sole_high_candidate_pk IN MEMORY (no repo edit) and loads the real modules test_campaign_attribution, test_campaign_attribution_views and test_attribution_template (269 tests) via load_tests; run with python manage.py test --exclude-tag ephemeris_segfault --exclude-tag functional. Variants: none (baseline), family_only (refuse when both strings carry 'scicam' and the model tokens alone score < INSTRUMENT_FAMILY_ONLY_SIMILARITY), above_floor (refuse unless instrument similarity > INSTRUMENT_FAMILY_ONLY_SIMILARITY).
  found: none: 269 OK. family_only: 269 OK. above_floor: 269 OK. Patch proven live: with family_only, the WR-07 scratch fixture gives sole_high_pk None, _is_sole_high_candidate False, no checkbox value in the page, and confirm_selected -> ['Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time.'], link not written (event and record).
  implication: Mechanism (i) breaks NO existing test in the three modules. Every checkbox-positive fixture uses a same-model pair (2M0-SCICAM-MUSCAT vs FTS/MuSCAT4 0.923; SINISTRO/SINISTRO, MUSCAT/MUSCAT 1.0). The :1862 pin does not assert the checkbox at all (only band High, score 0.82, 'tokenised similarity 0.50'), so it keeps passing and must be EXTENDED (not changed) to assert the new no-checkbox / refused-bulk behaviour.

- timestamp: 2026-10-15T01:05:00Z
  checked: Same harness, variant lower_floor (campaign_attribution.INSTRUMENT_FAMILY_ONLY_SIMILARITY = 0.25 before the test modules import it)
  found: 3 failures, all in TestInstrumentFamilyEvidence: test_a_different_model_at_a_matching_site_stays_high (:1870 'AssertionError: 0.75 != 0.82' -- band assertion at :1869 PASSED, i.e. still High); test_an_lco_0m4_qhy600_orphan_against_a_1m0_sinistro_run_is_medium (:1847 'low' != 'medium' -- the cross-class case falls to Low 0.49); test_different_models_in_one_family_are_partial_evidence (:1776 0.25 != 0.5).
  implication: Mechanism (ii) keeps the reported pair High (checkbox kept) and changes the band of an unrelated cross-class pair, contradicting T-41.1-68's registered evidence ("the cross-class case at Medium 0.57"), the runbook's "0.50" prose and the notebook's gc-scicam cells.

- timestamp: 2026-10-15T01:06:00Z
  checked: campaign_views.py:1744 _confirm and :1705/:1729 _do_confirm_event/_do_confirm_record
  found: The single-pair Confirm path checks only is_offered_candidate(); it never calls _is_sole_high_candidate / _sole_high_candidate_pk.
  implication: Under mechanism (i) the different-camera pair stays listed, keeps its High badge and score 0.82, and stays confirmable one at a time -- the same treatment the WR-02 site mismatch already gets.

## Resolution

root_cause: "The sole-High bulk-confirm gate, campaign_attribution._sole_high_candidate_pk() (:1070-1073), which both the page (attribution_queue.html:86, :229 via group.sole_high_candidate_pk) and the server (campaign_views._is_sole_high_candidate() :1632, called from _confirm_selected :1801) use, admits a candidate when it is High, the only High and not site_mismatch -- it has no instrument condition, and AttributionCandidate (:628-647) stores no instrument score or family-only flag a gate could test (the score is only formatted into instrument_evidence). With weights 0.40/0.35/0.25 and HIGH_BAND_MIN 0.75, a site-tier match with full date overlap needs only 0.286 instrument similarity, which the SCICAM family floor (INSTRUMENT_FAMILY_ONLY_SIMILARITY 0.5, :196, :281-282) always clears: 1M0-SCICAM-SOPHIA vs 1M0-SCICAM-SINISTRO = 0.40 + 0.175 + 0.25 = 0.825 High, site_mismatch False -> checkbox and bulk write. The HIGH_BAND_MIN comment (:163-171) claims the band itself guarantees real instrument evidence, which is false. Lowering the floor (mechanism ii) does not fix it: sophia/sinistro's own model-token ratio is 2/7, which scores exactly 0.75 (High)."
fix: "(not applied -- diagnose-only) Mechanism (i): add an instrument field to AttributionCandidate, set it in _build_candidate, and add the condition to _sole_high_candidate_pk(); keep band and score unchanged."
verification: "Diagnosis evidence: scratch reproduction (event + record) High 0.82, checkbox, '1 candidates confirmed.'; in-memory gate patch (family_only and above_floor variants) -> 269/269 existing tests in test_campaign_attribution, test_campaign_attribution_views, test_attribution_template still pass and the WR-07 pair loses the checkbox and is refused with _BULK_CONFIRM_GATE_REFUSAL; lowered floor (0.25) -> pair still High 0.75 with checkbox, 3 TestInstrumentFamilyEvidence failures incl. cross-class QHY600 Medium->Low."
files_changed: []
