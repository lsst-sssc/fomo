# Phase 42: Re-verify the v2.4 Phases - Pattern Map

**Mapped:** 2026-10-16
**Files analyzed:** 10 (planning artifacts only; no application code)
**Analogs found:** 9 / 10 (one scratch script is optional and has a helper analog, not a full match)

All analog paths below were checked with `git ls-files` and are tracked. No gitignored mirror paths are used. The five archived reports are rewritten in place under `.planning/milestones/v2.4-phases/`; the archived plans, `v2.4-ROADMAP.md` and `v2.4-REQUIREMENTS.md` stay byte-identical (D-04).

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md` | verification report (rewrite) | transform (goal-backward check, written once per re-run) | `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` (frontmatter and body) plus the file's own previous version | exact |
| `.../35-allocation-layer-classical-cutover/35-VERIFICATION.md` | verification report (rewrite) | transform | 41.1 report; old 35 report for `user_deferred`, `flagged_prohibition_items`, `human_verification`, `coincidental_reliance_items` keys | exact |
| `.../36-unattended-operation/36-VERIFICATION.md` | verification report (rewrite) | transform | 41.1 report; old 36 report for the `overrides:` block (WR-22, copied forward) | exact |
| `.../37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md` | verification report (rewrite) | transform | 41.1 report; old 37 report | exact |
| `.../37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md` | verification report (rewrite) | transform | 41.1 report (both already use a `v3:` digest) | exact |
| `.planning/MILESTONES.md` (v2.4 entry, lines 3-31) | milestone record | transform (edit one bullet into a table) | v2.4 entry's own current text; v2.3 entry (lines 33-47) for a "what landed and what was dropped" style | role-match |
| `.planning/milestones/v2.4-MILESTONE-AUDIT.md` (one postscript line after line 158 section) | milestone audit | transform | the audit's own `### What "stale" means here` section, lines 158-175 | exact |
| `.planning/REQUIREMENTS.md` (REVERIFY-01..03: lines 47-49 checkboxes, 150-152 table) | requirements tracker | CRUD (flip two markers per id) | the already-flipped `FIX-NN` rows (lines 140-149, `Complete`) | exact |
| `.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md` | todo | CRUD (append one dated line) | the same file's `## Triage (Phase 41)` block (Disposition, Reason, Decided) | exact |
| Optional scratch snapshot script (kept in the scratchpad, never committed) | utility | file-I/O (read-only copy then SQL read) | `snapshot_database()` in `docs/notebooks/fomo_nb_utils.py:90-112` | partial |

## Pattern Assignments

### Each of the five `*-VERIFICATION.md` reports (verification report, transform)

**Primary analog:** `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` (newest house style, 145 truths).

**Frontmatter skeleton to copy** (41.1-VERIFICATION.md lines 1-28; `covered_files` there is one inline JSON array, the old v2.4 reports use a block list; both parse):
```yaml
---
phase: 41.1-triage-fixes
verified: 2026-10-16T03:36:00Z
status: passed
score: 145/145 must-haves verified
covered_files: [".planning/phases/41.1-triage-fixes/41.1-01-PLAN.md", ..., "solsys_code/calendar_utils.py", ...]
covered_digest: "v3:sha256:5568789e...6ad9"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 131/131
  gaps_closed:
    - "..."
  gaps_remaining: []
  regressions: []
  history:
    - "initial (4a410e2b, 2026-10-14): gaps_found 20/23"
    - "round 5 (this report, HEAD 10cc7011): passed 145/145 (...)"
coincidental_reliance_items:
  - truth: "..."
    reason: undeclared-precondition
    harden: "..."
---
```

**Phase 42 additions** (RESEARCH.md "Recommended `superseded:` block"): put `superseded:` directly after `gaps:`. `trigger` wording is "Phase 42 re-verification against v2.5 HEAD <sha>". `superseded` is invisible to GSD (not a known key) but parses and does not change `status`.
```yaml
re_verification:
  previous_status: passed
  previous_score: 14/14
  previous_verified: 2026-09-15T02:14:56Z
  trigger: "Phase 42 re-verification against v2.5 HEAD <sha>"
  history: ["initial ... 2026-09-11", "... 4th re-verification 2026-09-15 passed 14/14"]
gaps: []
superseded:
  - truth: "<verbatim v2.4 must-have or success-criterion wording>"
    source: "34-01-PLAN.md must_haves.truths[<n>] / v2.4-ROADMAP.md Phase 34 SC 1"
    superseded_by: "FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md)"
    decided_in: "REQUIREMENTS.md FIX-14; 41.1-CONTEXT.md D-nn"
    replacement_proved_by: "41.1-VERIFICATION.md <truth>; test_observation_projector.<TestClass>.<test_name>"
    counted_against_score: false
```
Score line form: `score: 13/13 must-haves verified (1 superseded, listed under superseded:)`.

**Body headings to copy** (41.1-VERIFICATION.md lines 30-77): `# Phase N: ... Verification Report`; bold lines `**Phase Goal:**`, `**Verified:**` (include the HEAD sha and the "last commit touching anything outside `.planning/`" fact, as line 33 does), `**Status:**`, `**Re-verification:** Yes ...`; `## Goal Achievement`; `### Observable Truths` as a `| # | Truth | Status | Evidence |` table with `VERIFIED`, `VERIFIED (regression)`, `VERIFIED (coincidental-reliance)` markers; `**Score:**` line; `### Prohibitions`. Add a `### Superseded` heading (D-01: superseded truths get their own heading, outside `gaps:`). State which truths were re-derived and which carried forward from UAT (D-05, cite UAT file and test id).

**Fingerprint rule (never by hand, D-09):**
```
gsd_run query verification.fingerprint "<archived dir>" <existing implementation/test/template/notebook/docs files>
gsd_run query verification.status "<archived dir>"      # must not read stale
```
The command adds the archived `*-PLAN.md` and `*-SUMMARY.md` itself and fails closed on any missing path, so never copy an old `covered_files` list (15 to 51 of its paths no longer exist). Leave `CLAUDE.md` out of `covered_files` unless a truth needs it, since it is hashed and any later edit re-stales every report. Never list `.planning/milestones/v2.4-MILESTONE-AUDIT.md` (it would be hashed).

**Per-report key notes (from each report's own previous version, Read it before Write):**
- 34: keys `behavior_unverified, overrides_applied, decision_coverage{honored,total,not_honored}, re_verification{...traceability_closed, advisories_closed}, gaps, deferred[{truth,addressed_in,evidence}], advisory[{finding,category,reason,evidence_status}]`. Superseded candidate: 34-01 PROJ-03 and Phase 34 SC 1, by FIX-14; also FIX-12 (title token).
- 35: adds `flagged_prohibitions`, `user_deferred`, `flagged_prohibition_items`, `human_verification`, `behavior_unverified_items`, `coincidental_reliance_items`. Superseded candidate: FIX-02 (`RUN:{pk}` container delete versus 35-02 / 35-06 detach rule). Also holds the D-17 CR-05 snapshot check and names CR-05 as the acknowledged narrowing of SC 3.
- 36: `overrides:[{must_have, reason, accepted_by, accepted_at}]` with `overrides_applied: 1` (WR-22). Copy it forward verbatim and re-cite the moved lines: `unattended.py:211` and `backfill_lco_observations.py:383`; `src/fomo/settings.py:176` logger config.
- 37: superseded candidates FIX-15 (`[o]` in vocabulary) and FIX-10 (37-10's `[U] not yet known` Progress cell).
- 37.1: superseded candidate FIX-08 (third link count in 37.1-01's sweep summary ending). Carries `behavior_unverified_items` and `coincidental_reliance_items`.

**Error handling / evidence rules to restate in each dispatch** (CONTEXT D-05 to D-08): portal GETs only, exception class names only; snapshot-only database reads; no `nbconvert --execute`.

---

### `.planning/MILESTONES.md` v2.4 entry (milestone record, transform)

**Analog:** the entry's current text, `.planning/MILESTONES.md` lines 24-27. Replace only the first bullet under `### Known Gaps`; keep the second ("Deferred tech debt") and the `**Archived:**` line.

**Text to replace** (line 26):
```markdown
- **Stale verification reports (phases 34, 35, 36, 37, 37.1).** Each still reads `passed`, but files it covers changed after the verifier last ran. Accepted by the developer at close; compensating evidence is the audit's full-suite run at HEAD (2095 tests, OK) and its static re-check of every cross-phase seam (`milestones/v2.4-MILESTONE-AUDIT.md`).
```
**Replace with** a short table (D-16) followed by the Known Gaps list carrying any recorded gap with its reason:
```markdown
| Phase | Re-verified (date, HEAD sha) | Status | Score | Superseded truths | Gaps (fixed in 42.1 / recorded) |
|-------|------------------------------|--------|-------|-------------------|---------------------------------|
| 34 | 2026-10-NN, <sha> | passed | N/N | FIX-14: PROJ-03 / SC 1 ... | none |
```
Also revisit line 5-ish `**Closeout type:** override_closeout` and the "Known verification overrides" line only if the developer asks; D-16 scopes the edit to the stale bullet. Use plain English, never "upsert" (CLAUDE.md). `MILESTONES.md` is inert to the fingerprint (directly under `.planning/`), so editing it cannot re-stale a report. Write it last (D-12, D-15).

---

### `.planning/milestones/v2.4-MILESTONE-AUDIT.md` (one postscript line)

**Analog:** the section `### What "stale" means here`, lines 158-175 (table at 162-166 then the "GSD's remedy is `/gsd-execute-phase <N>`" paragraph, then `**Compensating evidence gathered in this audit:**`). Insert one dated line after the section (before the next heading), nothing else changed. Suggested form:
```markdown
*Postscript, 2026-10-NN: all five reports above were re-verified in Phase 42; the outcome per phase is in the re-verification table in `.planning/MILESTONES.md` (v2.4 entry).*
```
This file is under `milestones/`, not directly under `.planning/`, so it would be hashed if listed in any `covered_files` (it must not be).

---

### `.planning/REQUIREMENTS.md` (REVERIFY rows)

**Analog:** the `FIX-NN` rows (line 140-149 pattern `| FIX-06 | Phase 41.1 | Complete |`) and their `[x]` checkbox lines.
- Flip lines 47-49 `- [ ] **REVERIFY-0N**` to `- [x] **REVERIFY-0N**`.
- Flip lines 150-152 `| REVERIFY-01 | Phase 42 | Pending |` to `| REVERIFY-01 | Phase 42 | Complete |`.
If 42.1 is inserted, new requirement ids continue the series at FIX-16 (`phase.next-decimal 42` returns `42.1`), each citing the v2.4 report and truth it closes (D-15). The file is inert to the v2 and v3 fingerprint. CONTEXT leaves open whether the flips happen at the end or per requirement.

---

### Folded CR-05 todo (todo, CRUD append)

**Analog:** the same file's `## Triage (Phase 41)` block:
```markdown
## Triage (Phase 41)

Disposition: park
Reason: Trigger-based with no live case: CR-05 is deliberate (...); revisit if a real doubled night appears.
Decided: 2026-10-12 (Phase 41 triage)
```
Append a dated line, for example `Checked: 2026-10-NN (Phase 42 re-verification, snapshot taken <time>): no human-confirmed ALLOC night with a same-run observation event found; stays parked.` Frontmatter and the rest stay unchanged. If the check finds one, it becomes a Phase 42 gap for the developer to triage under D-14 at the Phase 35 checkpoint, not a silent edit.

**Trigger query (read-only snapshot).** Table and column names confirmed in RESEARCH.md: `solsys_code_calendareventmeta(event_id, run_id, confirmed_at, confirmed_by_id, observation_record_id, observation_group_id, ...)`, `tom_calendar_calendarevent(id, title, start_time, end_time, ...)`, `solsys_code_campaignrunobservation(run_id, observation_record_id, confirmed_by_id, ...)`. ALLOC events are identified by the `ALLOC:{run}:{night}` namespace, so confirm where that key lives (look at `solsys_code/allocation_projector.py`) before writing the SQL.

---

### Optional scratch snapshot script (utility, file-I/O)

**Analog:** `docs/notebooks/fomo_nb_utils.py:90-112`:
```python
def snapshot_database(source_path, target_path):
    """Copy a SQLite database with the online backup API, opening the source read-only. ..."""
    source_connection = sqlite3.connect(f'{Path(source_path).resolve().as_uri()}?mode=ro', uri=True)
    try:
        target_connection = sqlite3.connect(target_path)
        try:
            source_connection.backup(target_connection)
        finally:
            target_connection.close()
    finally:
        source_connection.close()
```
Reuse by loading the helper through `importlib.util.spec_from_file_location` and running under `python3 -I` (no Django needed, as RESEARCH.md demonstrated), writing into a scratch directory (not `/tmp` directly, not the repo), stamping the snapshot time into the report. Do not use `setup_scratch_django` (it also migrates the copy and imports Django). Never open `src/fomo_db.sqlite3` directly and never run `run_unattended`, a sweep or a reconcile against it. If the plan only needs a throwaway, do not commit the script.

## Shared Patterns

### Dispatch prompt for an archived phase (applies to all five report plans)
**Source:** `~/.claude/gsd-core/workflows/execute-phase/steps/verify-phase-goal.md` `verifier_dispatch`, adapted per RESEARCH.md "Recommended dispatch template".
- Pass `phase_dir` (the archived directory, which `init.phase-op` resolves correctly).
- Copy `**Goal**`, `**Requirements**` and `**Success Criteria**` verbatim from `.planning/milestones/v2.4-ROADMAP.md` (lines: 34 -> 208/210/213-219; 35 -> 251/253/256-262; 36 -> 327/329/332-338; 37 -> 375/377/380-386; 37.1 -> 429/431/435-442). Generate by script, not retyping.
- Name `.planning/milestones/v2.4-REQUIREMENTS.md` as the requirements file, not the active `.planning/REQUIREMENTS.md`.
- Override the stock verifier's traps: fresh verification, not re-verification mode (old reports carry `gaps: []` and no `must_haves:` block); do not call `roadmap.get-phase` or `roadmap.analyze`; never defer a gap to a v2.5 phase; copy `overrides:` forward by hand (36); `Read` the old report before `Write`; tell it to enumerate truths per plan group (35 has 25 plans, 37.1 has 17).
- `gsd-executor` has no `Agent` tool, so the dispatch, the `verification.status` read and the developer checkpoint must run orchestrator-side.

### Superseded versus gap (D-01 to D-04)
**Source:** `.planning/debug/cancelled-cadence-and-expired-record-events.md` (FIX-14 and FIX-15 approval block, `approved_at: 2026-10-13T04:21:50Z`) and `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` truths 12-15 for the proof of replacement behaviour. A truth is superseded only if a `FIX-NN`, a v2.5 `D-nn` or a recorded approval can be cited by id; otherwise it is a gap. Do not re-prove the replacement behaviour; cite the 41.1 truth and the regression test names.

### Commit and tooling conventions
**Source:** CLAUDE.md and project memory. `.planning`-only commits use `SKIP=django-test git commit` run in the plain shell (not the gsd commit helper, which times out). Check `git branch --show-current` first (this branch is `issue37-telescope-runs-calendar`). Use the absolute v24 node path for `gsd-tools` if the shell default is v14. Always `python manage.py ...`, always `--exclude-tag ephemeris_segfault` on whole-suite runs. Plain English in all `.planning` prose (no "upsert", no "shape").

### Baseline suite run (first plan, D-11)
```
python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel
python manage.py test --tag functional
python manage.py test solsys_code.tests.test_pre_executed_notebooks
```
Research-time baseline at `65d1794c`: 2649 OK, 15 functional OK, 38 notebook-guard OK. Record sha and counts for every report to cite. Also record a sha256 manifest of the archived planning text (all `*-PLAN.md`, `v2.4-ROADMAP.md`, `v2.4-REQUIREMENTS.md`) in the baseline plan and compare at the end to prove D-04.

### Digest fragility and 42.1
Any later edit to a covered code, test, notebook, runbook, template or `CLAUDE.md` file re-stales every report covering it. If 42.1 lands, re-run `verification.status` on all five and re-run every report whose covered files it touched, then write `MILESTONES.md`. 42.1 itself falls under the paired-docs rule (notebook, `docs/runbooks/telescope_runs_calendar.rst`) and the `NonSiderealTargetFactory` fixture rule; this phase does not.

## No Analog Found

| File | Role | Data Flow | Reason |
|------|------|-----------|--------|
| the `superseded:` frontmatter key and `### Superseded` body heading | report section | transform | No earlier report records a superseded truth; use the RESEARCH.md recommended block above. `superseded` is not a key GSD knows, so it is for the human reader and for the `MILESTONES.md` table only. |
| MILESTONES.md re-verification table | milestone record | transform | No existing MILESTONES entry carries a table; the nearest style is prose bullets (v2.4 and v2.3 entries). Use the D-16 column list. |

## Metadata

**Analog search scope:** `.planning/phases/41.1-triage-fixes/`, `.planning/milestones/` (v2.4 reports, audit, ROADMAP, REQUIREMENTS), `.planning/MILESTONES.md`, `.planning/REQUIREMENTS.md`, `.planning/todos/pending/`, `docs/notebooks/fomo_nb_utils.py`
**Files scanned:** about 10 read (41.1 report head, 34 report head, MILESTONES, audit section, REQUIREMENTS rows, the todo, snapshot helper), CONTEXT and RESEARCH (RESEARCH read to line 447 of 822; the remaining text covers suite baseline and later sections not needed for these analogs)
**Pattern extraction date:** 2026-10-16
