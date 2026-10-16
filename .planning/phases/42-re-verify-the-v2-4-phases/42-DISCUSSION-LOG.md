# Phase 42: Re-verify the v2.4 Phases - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-10-16
**Phase:** 42-re-verify-the-v2-4-phases
**Areas discussed:** Superseded must-haves, Evidence that counts, Re-run weight & sequencing, Gap triage & the record

---

## Todo cross-reference

| Todo | Match | Selected |
|------|-------|----------|
| Revisit "a human-confirmed allocation night is not retired" if a real doubled night appears (CR-05) | area allocation-projector, score 0.6 | ✓ folded |
| Add TTL cache to attribution banner count | keywords "gap, tests", score 0.4 | reviewed, not folded |

---

## Superseded must-haves

| Option | Description | Selected |
|--------|-------------|----------|
| Superseded, not a gap | Listed as "superseded by FIX-14 (approved 2026-10-13)" outside the gaps list; report may still read `passed`; MILESTONES.md names each superseded truth; archived text untouched | ✓ |
| Gap with a reason, status gaps_found | Treated as an unfixed gap per the ROADMAP scope note | |
| Amend the archived must-have first | Add a dated FIX-14 note to 34-01-PLAN.md / v2.4-ROADMAP.md before the re-run | |

**User's choice:** Superseded, not a gap

| Option | Description | Selected |
|--------|-------------|----------|
| A citable decision only | A FIX-NN, a CONTEXT.md D-nn, or a recorded approval; otherwise a real gap | ✓ |
| Any intentional v2.5 change | A SUMMARY or commit message saying it was deliberate is enough | |
| Only the FIX-NN requirements | Only Phase 41.1's fifteen FIX lines count | |

**User's choice:** A citable decision only

| Option | Description | Selected |
|--------|-------------|----------|
| Point at the v2.5 verification | Cite 41.1-VERIFICATION.md's truth and the FIX's regression tests by name | ✓ |
| Re-check it in the v2.4 report too | Re-run the FIX's tests and re-read the code path inside the v2.4 report | |

**User's choice:** Point at the v2.5 verification

| Option | Description | Selected |
|--------|-------------|----------|
| No edits to archived plans or roadmap | Archived files byte-identical; VERIFICATION.md and MILESTONES.md are the only records | ✓ |
| A dated footnote in v2.4-ROADMAP.md only | One line under the affected success criterion | |

**User's choice:** No edits to archived plans or roadmap
**Notes:** Grounding shown during discussion: plan 34-01's must-have "never a dropped or unmarked event (PROJ-03)" and v2.4 Phase 34 SC 1 versus FIX-14's approval at 2026-10-13T04:21:50Z.

---

## Evidence that counts

| Option | Description | Selected |
|--------|-------------|----------|
| Re-derive code+tests; carry human UAT | Code paths, wiring, tests, notebooks, runbook re-derived at HEAD; human-administered UAT results carried forward by test id while the path is unchanged in effect | ✓ |
| Re-derive everything, human items re-raised | Every human-only truth becomes a fresh human_needed item | |
| Code + full test suite only | No notebooks, dev DB or runbook re-read | |

**User's choice:** Re-derive code+tests; carry human UAT

| Option | Description | Selected |
|--------|-------------|----------|
| Read-only snapshot only | `mode=ro` online-backup snapshot (Phase 40 D-02 pattern); never the live file, never a write, never a tick or sweep; counts stamped with snapshot time | ✓ |
| Direct read-only queries on the live file | `mode=ro` URI reads with no snapshot | |
| No dev DB at all | Test database only; real-record counts carried as historical | |

**User's choice:** Read-only snapshot only

| Option | Description | Selected |
|--------|-------------|----------|
| Guard test + committed output, no re-execution | `test_pre_executed_notebooks.py` green plus committed outputs (execution_count 1..N) | ✓ |
| Re-execute each covered notebook | `nbconvert --execute --inplace` and compare | |

**User's choice:** Guard test + committed output, no re-execution

| Option | Description | Selected |
|--------|-------------|----------|
| No live network calls | Portal, MPC, heartbeat never called; such truths carried from UAT | |
| Read-only portal GETs allowed | A bounded number of credentialed read-only GETs (Phase 41 D-08 style) under the D-17 rule | ✓ |

**User's choice:** Read-only portal GETs allowed

---

## Re-run weight & sequencing

| Option | Description | Selected |
|--------|-------------|----------|
| Verifier + digest refresh | One gsd-verifier dispatch per phase against the archived dir with goal/SCs/req IDs from the v2.4 archives; fingerprint recomputed; one full-suite run at HEAD once; no per-phase code review or regression gate | ✓ |
| Verifier + per-phase regression gate | Full suite before each of the five dispatches | |
| Full execute-phase gate chain | Code review, regression gate and verifier per phase | |

**User's choice:** Verifier + digest refresh
**Notes:** Scouting finding presented: `/gsd-execute-phase 34` half-works on an archived phase (`init.execute-phase` resolves the dir; `roadmap.get-phase 34 --pick goal` fails; `phase_req_ids` null), so the plans dispatch the verifier directly.

| Option | Description | Selected |
|--------|-------------|----------|
| Dependency order, checkpoint after each | 34 → 35 → 36 → 37 → 37.1, one plan each, fix/record decided after each report; MILESTONES.md in a final plan | ✓ |
| All five in parallel, one triage at the end | One wave of five dispatches, one checkpoint | |
| Dependency order, one triage at the end | Serial, no stops, one final checkpoint | |

**User's choice:** Dependency order, checkpoint after each

| Option | Description | Selected |
|--------|-------------|----------|
| Work them inside Phase 42 at the checkpoint | Human items presented as a UAT round; report finalised to passed/gaps_found | ✓ |
| Accept human_needed as a final status | Items listed as open human checks in MILESTONES.md | |

**User's choice:** Work them inside Phase 42 at the checkpoint

---

## Gap triage & the record

| Option | Description | Selected |
|--------|-------------|----------|
| Check for a real doubled night in the 35 re-run | Query the snapshot for the todo's trigger; none → todo stays parked with the check date; one → a Phase 42 gap to triage | ✓ |
| Decide the behaviour now: retire on link | Fix-now behaviour change to allocation_projector.py in 42.1 regardless | |
| Cite it only | The 35 report names CR-05 as acknowledged; todo unchanged | |

**User's choice:** Check for a real doubled night in the 35 re-run

| Option | Description | Selected |
|--------|-------------|----------|
| Phase 41's D-01 bar | Fix now = wrong behaviour or text that already misled the operator in live use; else recorded with a reason | ✓ |
| Fix every confirmed gap | Any failed truth goes to 42.1 | |
| Record everything, fix nothing | Phase 42 only reports | |

**User's choice:** Phase 41's D-01 bar

| Option | Description | Selected |
|--------|-------------|----------|
| Insert 42.1 at that phase's checkpoint; 42.1 re-runs the report | Approve the fix list at the checkpoint; `/gsd-phase --insert` 42.1 with FIX-style REQ-IDs; Phase 42 pauses before MILESTONES.md; 42.1 re-runs affected reports | ✓ |
| Insert 42.1 once at the end, after all five runs | One 42.1 for every fix-now gap, created after the fifth checkpoint | |

**User's choice:** Insert 42.1 at that phase's checkpoint; 42.1 re-runs the report

| Option | Description | Selected |
|--------|-------------|----------|
| Re-verification table | Replace the stale-reports bullet with a table: phase \| re-verified (date, sha) \| status \| score \| superseded truths \| gaps; Known Gaps list follows; one-line postscript in v2.4-MILESTONE-AUDIT.md | ✓ |
| One bullet per phase | Five bullets under Known Gaps → Re-verified; no table, no audit postscript | |

**User's choice:** Re-verification table

---

## Claude's Discretion

- Frontmatter shape of the superseded list and the `re_verification.trigger` wording.
- Fingerprint version (whatever `verification.fingerprint` emits).
- How the single full-suite run is recorded for citation.
- Wording of the audit postscript and the table cells.
- When REVERIFY-01..03 rows flip in `.planning/REQUIREMENTS.md`.

## Deferred Ideas

- None beyond the reviewed-but-not-folded banner TTL-cache todo (stays parked from Phase 41).
