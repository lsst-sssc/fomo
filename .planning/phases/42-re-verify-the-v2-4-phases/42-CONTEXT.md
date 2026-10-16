# Phase 42: Re-verify the v2.4 Phases - Context

**Gathered:** 2026-10-16
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 42 re-runs the five v2.4 verification reports that `verification.status` reads as `stale` —
phases 34, 35, 36, 37 and 37.1, archived under `.planning/milestones/v2.4-phases/` — against the
final v2.5 HEAD, writes each refreshed `*-VERIFICATION.md` back into its archived directory with a
status of `passed`, `gaps_found` or `human_needed` and a fresh covered-input digest, and rewrites
`.planning/MILESTONES.md`'s v2.4 entry so it records the re-verification date and outcome per phase
instead of the "stale verification reports" override. REVERIFY-01, REVERIFY-02, REVERIFY-03.

Each re-run is goal-backward against that phase's own must-haves (its plans' `must_haves` and its
success criteria in `.planning/milestones/v2.4-ROADMAP.md`), never against v2.5's requirements.
Phase 33's report is not stale and is not re-run. A gap the developer chooses to fix goes into a
phase inserted after 42 (42.1) by the TRIAGE-02 mechanism, with its report re-run once the fix lands;
`MILESTONES.md` is updated last. Nothing new is built in this phase except what 42.1 may be asked for.

**Finding from scouting (constrains the plans):** GSD's own remedy `/gsd-execute-phase <N>` only
half-works on an archived phase. `init.phase-op 34` / `init.execute-phase 34` resolve the archived
directory correctly (so the verifier and `verification.status` / `verification.fingerprint` can be
pointed at it), but `roadmap.get-phase 34 --pick goal` fails because Phase 34 is no longer in the
active `ROADMAP.md`, and `phase_req_ids` comes back null because its requirement IDs live in
`v2.4-REQUIREMENTS.md`. Phase 42's plans therefore dispatch `gsd-verifier` themselves, supplying the
goal, success criteria and requirement IDs from the archived v2.4 files (D-10).

</domain>

<decisions>
## Implementation Decisions

### Carried forward (locked by the ROADMAP scope note, not re-asked)
- The five target directories are archived: `34-the-observation-projector-trigger`,
  `35-allocation-layer-classical-cutover`, `36-unattended-operation`,
  `37-status-vocabulary-public-tallies-provenance-blind-gaps` and
  `37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int` under
  `.planning/milestones/v2.4-phases/`. The verifier is pointed at each explicitly and writes the
  refreshed report back into the same directory.
- Phase 33 is not re-run.
- Each re-run is against that phase's own must-haves and the v2.4 success criteria, not v2.5's.
- A fix-now gap goes to an inserted 42.1; a gap not fixed is recorded with a reason in the report's
  gaps section and in `MILESTONES.md`'s v2.4 Known Gaps. `MILESTONES.md` is updated last.
- The compensating evidence at the v2.4 close (full suite 2095 OK at `976f5d4`; static seam check in
  `v2.4-MILESTONE-AUDIT.md`) is history, not evidence for this phase: the suite is now 2649 tests.

### Superseded must-haves
- **D-01:** **A v2.4 truth that v2.5 deliberately changed is recorded as *superseded*, not as a gap.**
  The report lists it under its own heading as "superseded by FIX-14 (approved 2026-10-13,
  `.planning/debug/cancelled-cadence-and-expired-record-events.md`)" — outside the `gaps` list, not
  counted against the score as a failure — and the report may still read `passed`. `MILESTONES.md`'s
  v2.4 entry names each superseded truth (D-16). The clear case: plan 34-01's must-have "a record in
  a facility failure state keeps its full submitted window and a visible marker … never a dropped or
  unmarked event (PROJ-03)" and v2.4-ROADMAP Phase 34 SC 1's "a terminal-negative record … keeps a
  visibly marked event … instead of vanishing", both reversed for a cancelled-unplaced record by
  FIX-14. Other candidates the verifier must test against D-02: FIX-15 (`[o]` added to the Phase 37
  vocabulary), FIX-12 (the Phase 34 title token), FIX-10 (the per-run `[U]` segment Phase 37 plan
  37-10 pinned as "a rendered Progress cell … still reads exactly `[U] not yet known`"), FIX-02
  (the reconciler's own `RUN:{pk}` container is now deleted on re-classification, against 35-02's /
  35-06's "detach-never-delete rule for `RUN:{pk}` containers"), FIX-08 (a third link count in the
  sweep summary 37.1-01 pinned as ending with `system links: N, links skipped: M`).
- **D-02:** **The bar for "superseded" is a citable decision only.** The verifier may call a changed
  truth superseded only when it can cite, by id, a v2.5 artifact that decided the change: a `FIX-NN`
  requirement in `.planning/REQUIREMENTS.md`, a `D-nn` in a v2.5 phase's CONTEXT.md, or a recorded
  approval (a `.planning/debug/` session's approval block, a UAT decision). A behaviour change with
  none of those is a real gap, even if a SUMMARY or commit message says it was intentional.
- **D-03:** **The v2.4 report does not re-check the replacement behaviour.** For a superseded truth it
  cites the v2.5 verification that already proved the replacement — the truth in
  `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` and the FIX's regression tests by test
  name — rather than re-deriving v2.5 work inside a v2.4 report.
- **D-04:** **No edits to the archived v2.4 planning text.** `34-01-PLAN.md`, every other archived
  plan, `v2.4-ROADMAP.md` and `v2.4-REQUIREMENTS.md` stay byte-identical. The refreshed
  `*-VERIFICATION.md` files and `MILESTONES.md` are the only places that record a supersession.

### Evidence that counts
- **D-05:** **Code and tests are re-derived at HEAD; human UAT results are carried forward.** Every
  truth about a code path, wiring, a test, a notebook's committed output or runbook text is re-read
  and re-run at HEAD. A truth whose evidence was a human-administered UAT pass (the Phase 36 live
  heartbeat dead-man re-run, UAT round 3 Test 4; the Phase 34 SCHED-06 narrowing watch, 34-UAT test 3;
  the Phase 37.1 Didymos live re-run, 37.1-UAT test 11) is carried forward as evidence, cited by UAT
  file and test id, as long as the code path it exercised is unchanged in effect at HEAD. If that path
  changed, the truth becomes a human item (D-13).
- **D-06:** **The developer database is read only through a `mode=ro` online-backup snapshot.** The
  pattern is `docs/notebooks/fomo_nb_utils.py`'s snapshot (Phase 40 D-02: a `mode=ro` URI connection
  plus `Connection.backup()` into a scratch file). The verifier never opens `src/fomo_db.sqlite3`
  directly, never writes, and never invokes `run_unattended`, any sweep or any reconcile against it.
  The `run_unattended` cron tick runs every 15 minutes against the live file, so every count taken
  from the snapshot is stamped with the snapshot time; the old reports' "database byte-identical"
  arguments do not transfer. — **Reversibility:** reversible — evidence policy only.
- **D-07:** **Pre-executed notebooks are evidence through the guard test and their committed output,
  never by re-execution.** `solsys_code/tests/test_pre_executed_notebooks.py` green plus the committed
  outputs (code-cell `execution_count` exactly `1..N`, Phase 40 D-12; the helper's
  `Resolved database: …fomo-notebook-db-…` line) is the evidence. The verifier never runs
  `jupyter nbconvert --execute`, so the working tree stays clean during verification.
- **D-08:** **Read-only portal GETs are allowed, bounded, under the D-17 rule.** The verifier may make a
  small fixed number of credentialed read-only GETs to the production LCO portal with the existing
  credentials, as Phase 41's D-08 investigation did, when a truth needs a live read. Each GET's path,
  filters and result count may appear in the report; the token, raw response bodies and exception
  messages never do (Phase 36's D-17 convention: exception class names only). No portal write, no
  submit, no cancel. MPC and the heartbeat endpoint are not called.

### Re-run weight and sequencing
- **D-09:** **Each re-run is verifier + digest refresh, nothing heavier.** Per phase: one `gsd-verifier`
  dispatch against the archived directory; the verifier runs the tests it needs, writes the report and
  recomputes the covered-input fingerprint through
  `gsd_run query verification.fingerprint "<archived dir>" <covered files…>` (never by hand), then the
  plan reads `gsd_run query verification.status "<archived dir>"` and stops if it is still `stale`.
  No per-phase code review (Phase 41.1's deep review already covered every changed file) and no
  per-phase regression gate.
- **D-10:** **The verifier prompt carries the archived goal, success criteria and requirement IDs.**
  Because `roadmap.get-phase` and `phase_req_ids` cannot see an archived phase, each plan copies the
  phase's `**Goal**`, `**Success Criteria**` and `**Requirements**` line from
  `.planning/milestones/v2.4-ROADMAP.md` into the dispatch, and names
  `.planning/milestones/v2.4-REQUIREMENTS.md` as the requirements file for traceability (its
  checkboxes and table already read Complete for every v2.4 ID, so the old reports' "stale
  bookkeeping" advisories are moot).
- **D-11:** **One full-suite run at HEAD, once, cited by every report.** The phase's first plan runs
  `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` and
  `python manage.py test --tag functional` at the pinned HEAD and records the counts and sha; each
  report cites that run plus whatever targeted test modules the verifier ran itself. If 42.1 lands,
  the suite is run again at the new HEAD for the re-run reports.
- **D-12:** **Dependency order, one plan per phase, a blocking checkpoint after each report:**
  34 → 35 → 36 → 37 → 37.1. After each report the developer sees the verdict, the superseded list and
  any gaps, and decides fix / record for each gap (D-14) before the next phase's re-run starts, so a
  Phase 34 finding that changes how Phase 35 reads is known first. A final plan writes
  `MILESTONES.md` (D-16) and the audit postscript.
- **D-13:** **Human items are worked inside Phase 42 at that phase's checkpoint.** A report that comes
  out `human_needed` has its items presented at the checkpoint as a UAT round; the developer confirms
  or fails each; the verifier's report is finalised to `passed` or `gaps_found`. `human_needed` goes
  into `MILESTONES.md` only when the developer explicitly leaves an item open.

### Gap triage and the record
- **D-14:** **The fix-now bar is Phase 41's D-01.** Fix now means wrong behaviour (a correctness bug
  or a failure the operator cannot see) or help text, labels, output or runbook wording that already
  misled the operator in live use. Anything else is recorded with a reason in the report's gaps
  section and in `MILESTONES.md`'s v2.4 Known Gaps. The two milestones then judge gaps by one rule.
- **D-15:** **42.1 is inserted at the checkpoint that finds the first fix-now gap, and 42.1 re-runs the
  affected report.** At that checkpoint the developer approves the fix list; the orchestrator inserts
  42.1 with `/gsd-phase --insert` after Phase 42, with FIX-style requirement IDs (continuing the
  `FIX-NN` series in `.planning/REQUIREMENTS.md`, each citing the v2.4 report and truth it closes).
  Later checkpoints add to 42.1's list. Phase 42 continues through the remaining re-runs but pauses
  before `MILESTONES.md`; 42.1 lands the fixes, with their regression tests and paired docs under the
  CLAUDE.md rule, and re-runs the affected v2.4 report(s) under D-09/D-10; then Phase 42's final plan
  writes `MILESTONES.md`. — **Reversibility:** reversible — a planning-flow choice.
- **D-16:** **`MILESTONES.md`'s v2.4 entry gets a re-verification table.** The "Stale verification
  reports (phases 34, 35, 36, 37, 37.1)" bullet under Known Gaps is replaced by a small table:
  `phase | re-verified (date, HEAD sha) | status | score | superseded truths | gaps (fixed in 42.1 /
  recorded)`, followed by the Known Gaps list carrying any recorded gap with its reason. A one-line
  dated postscript in `.planning/milestones/v2.4-MILESTONE-AUDIT.md` (after its "What 'stale' means
  here" section) points at the table; nothing else in the audit changes.
- **D-17:** **The folded CR-05 todo is checked, not decided.** The Phase 35 re-run queries the snapshot
  (D-06) for the todo's trigger — a human-confirmed allocation night (`ALLOC:{run}:{night}` whose
  companion row has `confirmed_by` set) still present on a night where a linked observation's own
  event also sits for the same run. None found → the todo
  (`.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md`)
  stays parked and gains a dated line recording the check and its result. One found → it is a Phase 42
  gap for the developer to triage under D-14 at the Phase 35 checkpoint. The 35 report also names
  CR-05 as the already-acknowledged narrowing of v2.4 SC 3.

### Claude's Discretion
- The exact frontmatter shape for the superseded list (a `superseded:` list beside `gaps:` /
  `deferred:` / `advisory:`, following the existing report's own style) and the `re_verification:`
  block's `trigger` wording ("Phase 42 re-verification against v2.5 HEAD <sha>").
- Which fingerprint version the refreshed digest uses — whatever `verification.fingerprint` emits
  today (37.1's report already carries a `v3:` digest).
- How the one full-suite run (D-11) is recorded for the reports to cite (a log path plus the counts
  in the plan's SUMMARY is enough).
- The wording of the audit postscript and of the re-verification table's cells.
- Whether `.planning/REQUIREMENTS.md`'s REVERIFY-01..03 rows flip at the end of the phase or as each
  requirement's evidence lands.

### Folded Todos
- **Revisit "a human-confirmed allocation night is not retired" if a real doubled night appears**
  (`.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md`,
  parked in Phase 41 with reason "trigger-based, no live case"). Folded as D-17: Phase 42 checks for
  the trigger in the Phase 35 re-run and records the result on the todo; it does not change the
  behaviour unless the check finds a real doubled night and the developer calls it fix-now.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### The phase itself
- `.planning/ROADMAP.md` §Phase 42 — goal, scope note (archived directories, Phase 33 excluded,
  own-must-haves rule, 42.1 mechanism), success criteria 1–3.
- `.planning/REQUIREMENTS.md` — REVERIFY-01, REVERIFY-02, REVERIFY-03; the `FIX-NN` section whose
  ids are the superseding decisions under D-02; the traceability table rows to flip.

### What is re-verified (archived, read-only under D-04)
- `.planning/milestones/v2.4-ROADMAP.md` — the five phases' `**Goal**`, `**Requirements**` and
  `**Success Criteria**`, copied into each verifier dispatch (D-10); Phase 34 SC 1 is the FIX-14 case.
- `.planning/milestones/v2.4-REQUIREMENTS.md` — the v2.4 requirement IDs and their (already Complete)
  traceability rows; the requirements file named in each dispatch.
- `.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-VERIFICATION.md` —
  the stale report to replace (passed 14/14, 2026-09-15); its `re_verification` and `advisory`
  blocks show the house style.
- `.planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover/35-VERIFICATION.md` —
  stale report (passed 253/253, 2026-09-16); CR-05 acknowledged as narrowing SC 3.
- `.planning/milestones/v2.4-phases/36-unattended-operation/36-VERIFICATION.md` — stale report
  (passed 88/88, 2026-09-18); carries the WR-22 override that "must not be re-asked".
- `.planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps/37-VERIFICATION.md`
  — stale report (passed 5/5, 2026-09-21).
- `.planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int/37.1-VERIFICATION.md`
  — stale report (passed 186/186, 2026-10-06, `v3:` digest).
- Each archived directory's `*-PLAN.md` (`must_haves`), `*-SUMMARY.md`, `*-UAT.md` (the human
  evidence carried forward under D-05), `*-CONTEXT.md` and `*-RESEARCH.md`.
- `.planning/milestones/v2.4-MILESTONE-AUDIT.md` — "What 'stale' means here" (the per-phase table of
  changed covered files at the v2.4 close) and the place for the D-16 postscript.

### The record to rewrite
- `.planning/MILESTONES.md` §v2.4 — the Known Gaps bullet replaced by the D-16 table.

### Superseding decisions (D-02 citations)
- `.planning/debug/cancelled-cadence-and-expired-record-events.md` — the FIX-14 / FIX-15 approval
  block (`approved_at: 2026-10-13T04:21:50Z`) and its "one narrow exception to the v2.4 rule" note.
- `.planning/phases/41.1-triage-fixes/41.1-CONTEXT.md` — D-04..D-11 (FIX-08 counts and failed flag,
  FIX-10 per-proposal unused line, FIX-12 token, FIX-13 links, FIX-14 carried-forward note).
- `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` — the v2.5 truths a superseded v2.4
  truth points at (D-03).
- `.planning/phases/41-todo-triage-seed-notes/41-CONTEXT.md` — D-01 (the fix-now bar reused by D-14),
  D-05 (why the CR-05 todo was parked), D-08 (the read-only portal GET precedent for D-08 here).
- `.planning/v2.5-TRIAGE.md` — the triage note each FIX id traces to.

### Evidence mechanics
- `docs/notebooks/fomo_nb_utils.py` — the `mode=ro` online-backup snapshot pattern the verifier
  reuses for the developer database (D-06).
- `solsys_code/tests/test_pre_executed_notebooks.py` — the notebook guard that stands in for
  re-execution (D-07).
- `.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md`
  — the folded todo (D-17).

### GSD mechanics the plans must use
- `~/.claude/gsd-core/workflows/execute-phase/steps/verify-phase-goal.md` — the verifier dispatch
  prompt shape, the `verification.fingerprint` regeneration rule and the `verification.status`
  read; Phase 42's plans reproduce the `verifier_dispatch` step with the archived inputs (D-10).
- `~/.claude/gsd-core/bin/lib/verification.cjs` — what the digest hashes (#4623: repo-wide planning
  docs such as `.planning/REQUIREMENTS.md` and `CLAUDE.md` are in every report's `covered_files`).

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `gsd_run query verification status <archived dir>` already works on the archived directories and
  lists the moved covered files per phase (17–23 each; e.g. Phase 34: `observation_projector.py`,
  `allocation_projector.py`, `calendar_utils.py`, `calendar_display_extras.py`, the projector
  notebook, the runbook, `calendar.html`, `event_form.html`). The same `moved_files` list is the
  verifier's starting point for "what changed since the last pass".
- `gsd_run query verification fingerprint <dir> <files…>` regenerates `covered_files` /
  `covered_digest`; `init.phase-op <N>` / `init.execute-phase <N>` resolve the archived directory and
  its `plan_count` (7, 25, 9, 10, 17) with `incomplete_count: 0`.
- `docs/notebooks/fomo_nb_utils.py` — snapshot helper (D-06).
- `solsys_code/tests/test_pre_executed_notebooks.py` — notebook guard (D-07).
- The existing reports' frontmatter vocabulary (`re_verification`, `gaps`, `deferred`, `advisory`,
  `overrides`, `flagged_prohibitions`, `decision_coverage`) is the house style to extend with a
  superseded list.

### Established Patterns
- Full suite: 2649 tests (`--exclude-tag functional --exclude-tag ephemeris_segfault --parallel`)
  plus 15 functional tests, both OK at the end of Phase 41.1 (41.1-25-SUMMARY.md). Always
  `python manage.py test`, never `./manage.py`; `--exclude-tag ephemeris_segfault` always.
- Phase 41.1's rollout left the live state: cron line restored (`*/15 * * * *` `run_unattended`
  under `flock -n`), dev database at `src/fomo_db.sqlite3` with backups
  `src/fomo_db_20261014_pre_phase41.1*.sqlite3`. The verifier must not disturb either (D-06).
- Phase 36's D-17 convention (exception class names only; never tokens, bodies or `str(exc)`)
  governs anything the verifier writes about a portal call (D-08).
- `.planning`-only commits use `SKIP=django-test git commit` (project memory); the gsd commit helper
  times out against the django-test hook.

### Integration Points
- Source churn the re-runs must absorb: 135 commits touching `solsys_code/`, `src/`, `docs/` since
  2026-10-06 alone; the most-changed covered files since the Phase 34 pass are the runbook (108
  commits), `unattended.py`, `check_unattended.py`, `backfill_lco_observations.py`,
  `campaign_views.py`, `allocation_projector.py` and the four paired notebooks.
- Known collisions with v2.4 truths (D-01 list): FIX-14 ↔ 34-01 / Phase 34 SC 1; FIX-15 ↔ Phase 37
  vocabulary; FIX-12 ↔ Phase 34 title token / PROJ-06 width; FIX-10 ↔ 37-10's Progress-cell
  wording; FIX-02 ↔ 35-02 / 35-06 container detach rule; FIX-08 ↔ 37.1-01's summary-line ending.
- The archived `v2.4-REQUIREMENTS.md` already marks every v2.4 ID Complete, so the "stale
  bookkeeping" advisories in the 36, 37 and 37.1 reports are closed and are not re-raised.

</code_context>

<specifics>
## Specific Ideas

- The re-verification table in `MILESTONES.md` (D-16) should let a reader see at a glance, per
  phase: when it was re-verified and at which sha, the status and score, which truths v2.5 superseded
  and under which FIX id, and whether any gap was fixed in 42.1 or recorded.
- The verifier's "what changed since the last pass" section should start from
  `verification status`'s `moved_files` list, not from memory of the audit's table.
- At each checkpoint the developer wants three things in front of them: the verdict and score, the
  superseded list with its citations, and each gap with a proposed D-14 disposition.

</specifics>

<deferred>
## Deferred Ideas

### Reviewed Todos (not folded)
- **Add TTL cache to attribution banner count**
  (`.planning/todos/pending/2026-09-01-add-ttl-cache-to-attribution-banner-count.md`) — matched on
  the words "gap, tests" only; parked in Phase 41 as performance-only (23 ms / 64 queries). Stays
  parked; no link to re-verification.

None otherwise — discussion stayed within phase scope.

</deferred>

---

*Phase: 42-re-verify-the-v2-4-phases*
*Context gathered: 2026-10-16*
