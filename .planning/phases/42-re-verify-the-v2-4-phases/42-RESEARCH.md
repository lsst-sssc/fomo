# Phase 42: Re-verify the v2.4 Phases - Research

**Researched:** 2026-10-16
**Domain:** GSD verification machinery (verifier dispatch, covered-input fingerprint, `verification.status`) applied to five archived phase directories; planning-record rewrite. No application code changes in this phase.
**Confidence:** HIGH on the GSD mechanics (read from the installed gsd-core 1.17.0 source and exercised read-only against the real archived directories); MEDIUM on how many v2.4 truths v2.5 superseded (candidates are spot-checked, not decided: deciding is the verifier's job under D-02).

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

#### Carried forward (locked by the ROADMAP scope note, not re-asked)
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

#### Superseded must-haves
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

#### Evidence that counts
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

#### Re-run weight and sequencing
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

#### Gap triage and the record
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

#### Folded Todos
- **Revisit "a human-confirmed allocation night is not retired" if a real doubled night appears**
  (`.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md`,
  parked in Phase 41 with reason "trigger-based, no live case"). Folded as D-17: Phase 42 checks for
  the trigger in the Phase 35 re-run and records the result on the todo; it does not change the
  behaviour unless the check finds a real doubled night and the developer calls it fix-now.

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

### Deferred Ideas (OUT OF SCOPE)

#### Reviewed Todos (not folded)
- **Add TTL cache to attribution banner count**
  (`.planning/todos/pending/2026-09-01-add-ttl-cache-to-attribution-banner-count.md`) — matched on
  the words "gap, tests" only; parked in Phase 41 as performance-only (23 ms / 64 queries). Stays
  parked; no link to re-verification.

None otherwise — discussion stayed within phase scope.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| REVERIFY-01 | Each v2.4 report that `verification.status` reads as `stale` (34, 35, 36, 37, 37.1, under `.planning/milestones/v2.4-phases/`) is re-run by the verifier against HEAD, goal-backward against that phase's own must-haves, and the refreshed report is written back into the archived directory with status `passed`, `gaps_found` or `human_needed`, never left `stale`. | "Verifier dispatch mechanics" (what `init.phase-op` / `init.execute-phase` / `roadmap.get-phase` resolve for an archived phase and what the dispatch must supply), "Fingerprint and status mechanics" (verified live), "Report frontmatter house style" (where the `superseded:` list goes), "Per-phase starting points" (moved-file lists, plan counts, carried-forward evidence). |
| REVERIFY-02 | Any gap a re-verification finds is either fixed in this milestone (a REQ-ID in a phase inserted after Phase 42, then the report re-run) or recorded with a reason in the report's gaps section and in `MILESTONES.md`'s v2.4 Known Gaps. | "Inserting 42.1 and continuing the FIX series" (`phase.next-decimal 42` returns `42.1`; next requirement id is FIX-16), "Pitfall: a 42.1 code fix re-stales other reports". |
| REVERIFY-03 | `MILESTONES.md`'s v2.4 entry no longer lists "stale verification reports" as a known gap and records the re-verification date and outcome per phase. | "The record to rewrite" (exact current text, the D-16 table columns, the audit-postscript anchor, the REQUIREMENTS.md rows to flip). |
</phase_requirements>

## Project Constraints (from CLAUDE.md)

Extracted from `/home/tlister/git/fomo_devel/CLAUDE.md` [VERIFIED: file read this session]. Same authority as the locked decisions.

- Always `python manage.py ...`, never `./manage.py`. The Django test runner is the only test runner; do not reintroduce pytest.
- Every whole-suite run passes `--exclude-tag ephemeris_segfault` (`TestEphemeris` segfaults the process). CI unit form: `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel`; browser tests: `python manage.py test --tag functional`; migration tests: `python manage.py test --tag migration`.
- `.planning`-only commits use `SKIP=django-test git commit` (the hook is about 80 s; the gsd `commit` helper has a 30 s cap and times out against it, per project memory). Verify the branch with `git branch --show-current` before any branch-implicit git command.
- Planning-doc terminology: plain English, never "upsert" ("create or update", "find-or-create"). Applies to this RESEARCH.md, PLAN.md, the reports' prose and `MILESTONES.md`.
- Plain language over jargon (project memory): say "model" or "data model", not "shape"; avoid abstraction nouns that replace ordinary words. (This document keeps to it; "data model" is used where the GSD source says "shape".)
- Paired-docs rule: a plan that changes the *behavior* of a mapped module must ship the paired notebook (re-executed with `jupyter nbconvert --to notebook --execute --inplace`, committed with output) and any affected `docs/runbooks/` page in `files_modified` up front. Phase 42 itself changes no mapped module, so the rule bites only on **42.1**, if it is created.
- Fixture rule: any test or demo touching a `Target` uses `tom_targets.tests.factories.NonSiderealTargetFactory`, never `SiderealTargetFactory`. Bites on 42.1 only.
- Pre-executed notebooks are committed with output and never run against `src/fomo_db.sqlite3` (WARN-05); the verifier never executes them (D-07).
- GSD workflow enforcement: file edits happen through a GSD command; use `/gsd-foo` (hyphen) syntax, not `/gsd:foo`.
- Shell default `node` is sometimes v14 (project memory, seen 2026-10-13): call `gsd-tools.cjs` with the absolute v24 node path `/home/tlister/.nvm/versions/node/v24.21.0/bin/node`; never `nvm use 22`. In this session `node --version` printed `v24.21.0`, but `v14.21.3` and `v22.23.2` are also installed under `~/.nvm/versions/node/`.

## Summary

Phase 42 is a planning-artifact phase. Five stale v2.4 reports (34, 35, 36, 37, 37.1) are re-verified in place in `.planning/milestones/v2.4-phases/`, and `.planning/MILESTONES.md` is rewritten last. Everything GSD needs to do this exists and works on an archived directory, with three exceptions that the plans must cover by hand: `roadmap.get-phase` does not know the phase (so the dispatch must carry the goal and success criteria), `phase_req_ids` is `null`, and `requirements_path` resolves to the *active* v2.5 `REQUIREMENTS.md`, which has no v2.4 ids (so the dispatch must name `v2.4-REQUIREMENTS.md`). All three were confirmed by running the read-only queries against the real directories.

Two facts the CONTEXT file does not state change how the plans must be written. **First, `gsd-executor` has no `Agent` tool** (its `tools:` line is `Read, Write, Edit, Bash, Grep, Glob, Skill, mcp__context7__*, mcp__plugin_context7_context7__*`), so a plan executed by an executor subagent cannot itself dispatch `gsd-verifier`. The dispatch, the `verification.status` read and the developer checkpoint must be steps run by the orchestrating session (for example plans run inline with `/gsd-execute-phase 42 --interactive`, or `autonomous: false` plans whose dispatch step is orchestrator-side). **Second, a fingerprint taken now goes stale again if any covered file changes later.** The codebase has been stable since commit `9517db00` (2026-10-15; `git log -3 -- . ':!.planning'` shows it as the last non-`.planning` commit, 13 commits behind HEAD), so a clean pass now stays `passed` unless 42.1 edits code; if 42.1 lands, every report whose covered files it touches must be re-run, not only "the affected one".

HEAD baseline gathered by this research (research-time observations, to be re-taken by the plan that pins HEAD): at HEAD `65d1794c`, `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` printed `Ran 2649 tests in 53.726s` / `OK` (exit 0) and `python manage.py test --tag functional` printed `Ran 15 tests in 31.429s` / `OK` (exit 0); `python manage.py test solsys_code.tests.test_pre_executed_notebooks` printed `Ran 38 tests in 1.399s` / `OK`. The working tree showed only the four pre-existing untracked files afterwards.

**Primary recommendation:** Build the phase as one baseline plan (pin sha, run the suite once, record the byte-identity manifest of the archived planning text, generate the five dispatch-input files from `v2.4-ROADMAP.md` by script, not by retyping), then one plan per phase in order 34, 35, 36, 37, 37.1 whose verifier dispatch and developer checkpoint run orchestrator-side, then a last wave (`MILESTONES.md`, audit postscript, requirement flips, CR-05 todo line) that is executed with `--wave N` only after any 42.1 has landed and every report reads non-stale again.

## Architectural Responsibility Map

Adapted to this phase: the "tiers" are the actors and stores the work touches, not web tiers.

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Dispatching `gsd-verifier`, reading `verification.status`, presenting the checkpoint | Orchestrating session (main Claude session running the phase) | — | Subagents cannot spawn subagents; `gsd-executor` has no `Agent` tool [VERIFIED: .claude/agents/gsd-executor.md:4]. |
| Re-deriving truths from code, running targeted tests, writing the report | `gsd-verifier` subagent (opus, per config `model_overrides`) | — | Its tools are `Read, Write, Bash, Grep, Glob, Skill`; `disallowedTools: Edit, MultiEdit` [VERIFIED: .claude/agents/gsd-verifier.md:4,12]. |
| Fingerprint math (`covered_files`, `covered_digest`) | `gsd_run query verification.fingerprint` | Verifier copies output verbatim | The agent is "not a hashing engine" [VERIFIED: verification.cjs doc comment above `cmdVerificationFingerprint`]. |
| Verdict read (`passed` / `gaps_found` / `human_needed` / `stale`) | `gsd_run query verification.status` | — | Single owner of the status vocabulary; rejects anything outside the three writer values [VERIFIED: ran it, see Code Examples]. |
| Live-data counts (CR-05 trigger, any "how many rows" claim) | Read-only online-backup snapshot of `src/fomo_db.sqlite3` | — | D-06; the cron tick writes the live file every 15 minutes. |
| Notebook evidence | Committed notebook output plus the guard test | — | D-07; never re-executed. |
| Gap fixes (only if the developer says fix-now) | A new phase 42.1 (planner, executor, paired docs) | — | D-15; Phase 41.1 has already run. |
| The v2.4 milestone record | `.planning/MILESTONES.md`, `.planning/milestones/v2.4-MILESTONE-AUDIT.md` (one postscript line) | `.planning/REQUIREMENTS.md` (flip REVERIFY rows) | D-16. |

## Standard Stack

### Core (tooling already installed; nothing to install)

| Tool | Version | Purpose | Why standard |
|------|---------|---------|--------------|
| gsd-core | 1.17.0 [VERIFIED: .claude/gsd-core/VERSION] | `verification.status`, `verification.fingerprint`, `init.phase-op`, `phase.insert`, `phase.next-decimal` | The project's workflow engine; the installed copy under `.claude/gsd-core/` is the one the commands resolve first. |
| `gsd-verifier` agent | project copy `.claude/agents/gsd-verifier.md` | Goal-backward verification, writes `<NN>-VERIFICATION.md` | Required by D-09. |
| Node | v24.21.0 | Runs `gsd-tools.cjs` | Project memory: use the absolute v24 path when unsure. |
| Python | 3.11 (venv `/home/tlister/venv/devel_fomo311_venv`) [VERIFIED: `python --version` this session] | Django test runner, `sqlite3` stdlib for snapshot reads | Project standard. |
| Django test runner + `coverage` + `tblib` | installed (`python -c "import tblib, coverage"` printed `ok`) | Suite runs | CLAUDE.md. |
| Playwright + Chromium | browsers present (`chromium-1234`, `chromium-1243` under `~/.cache/ms-playwright`) | `--tag functional` run | CLAUDE.md. |

### Supporting

| Tool | Purpose | When to use |
|------|---------|-------------|
| `docs/notebooks/fomo_nb_utils.py: snapshot_database(source_path, target_path)` | `mode=ro` online-backup snapshot of the developer database | Any verifier claim that needs a live row count (D-06). |
| `solsys_code/tests/test_pre_executed_notebooks.py` | Guard standing in for notebook re-execution | D-07; run as `python manage.py test solsys_code.tests.test_pre_executed_notebooks`. |
| `git diff --name-only` / `sha256sum` | D-04 byte-identity proof on archived planning text | Baseline plan and final plan. |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| `/gsd-execute-phase 34` per archived phase (GSD's own remedy) | Hand-built dispatch from Phase 42's plans | Rejected by CONTEXT scouting: `roadmap.get-phase 34 --pick goal` fails and `phase_req_ids` is null for an archived phase. |
| One verifier dispatch for all five phases | One per phase (D-09, D-12) | One per phase keeps each context small and lets the developer decide gaps between phases. |

**Installation:** none. No external package is added by this phase.

**Version verification:** not applicable (no registry packages). Tool versions above were read from the installed files and command output this session.

## Package Legitimacy Audit

No external packages are installed or recommended by this phase, so the legitimacy gate has nothing to check.

| Package | Registry | Age | Downloads | Source Repo | Verdict | Disposition |
|---------|----------|-----|-----------|-------------|---------|-------------|
| (none) | — | — | — | — | — | — |

**Packages removed due to [SLOP] verdict:** none
**Packages flagged as suspicious [SUS]:** none

If 42.1 is created and its plan wants a package, that plan runs the gate itself.

## Verifier dispatch mechanics

### What the GSD step does

`verify-phase-goal.md` is the one place the verification sequence is written: `verify:post` hook dispatch and the SECURITY gate, the code-review gate, the gap-closure parent close, the regression gate, the verifier dispatch, the fingerprint, the status read [VERIFIED: .claude/gsd-core/workflows/execute-phase/steps/verify-phase-goal.md, whole file read]. D-09 says Phase 42 runs only "verifier + digest refresh"; the steps to skip and why:

| GSD step | Phase 42 treatment |
|----------|--------------------|
| `verify_post_security_gate` | Skip. It looks for `${PHASE_DIR}/*-SECURITY.md` and `threats_open`; the five archived dirs each carry a `*-SECURITY.md` that is closed history and is not Phase 42's concern. |
| `code_review_gate` | Skip (D-09: Phase 41.1's deep review covered every changed file). |
| `close_parent_artifacts_dispatch` | Not applicable: `init.execute-phase 34` reports `section_manifest.excluded: ["partial-wave", "gap-closure-artifacts"]`. |
| `regression_gate_dispatch` | Skip (D-09). Note `init.execute-phase 34` lists `regression-gate` as *included*, so a naive `/gsd-execute-phase 34` would run it. Phase 42 deliberately does not use that command. |
| `verifier_dispatch` | **The step Phase 42 reproduces**, with archived inputs. |
| `Regeneration` + `verification.status` read | Done by the verifier (fingerprint) and by the plan (status), per D-09. |

### The dispatch prompt fields, and what an archived phase resolves to

The step builds the prompt from `phase_dir`, `PHASE_GOAL`, `phase_req_ids`, `requirements_path`, `response_language`, `CONTEXT_WINDOW`, `VERIFIER_SKILLS` and `verifier_model` [VERIFIED: verify-phase-goal.md lines 18, 30, 134-151]. Measured against the archived Phase 34 [VERIFIED: ran `init.phase-op 34`, `init.execute-phase 34`, `roadmap.get-phase 34 --pick goal` this session]:

| Field | What the stock query returns for archived phase 34 | What the plan must supply |
|-------|----------------------------------------------------|---------------------------|
| `phase_dir` | `/home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger` (correct; same for 35, 36, 37, 37.1 — `init.phase-op` returned the right archived directory and `plan_count` 7, 25, 9, 10, 17) | nothing; pass it |
| `phase_number` | `"34"` | nothing |
| `PHASE_GOAL` | **fails**: `Error: --pick "goal": field not found; available top-level keys: found, phase_number` (`roadmap.get-phase 34` returns `found: false`) | the `**Goal**` text from `v2.4-ROADMAP.md` |
| `phase_req_ids` | `null` | the `**Requirements**` line from `v2.4-ROADMAP.md` |
| `requirements_path` | `/home/tlister/git/fomo_devel/.planning/REQUIREMENTS.md` (the **active v2.5** file, which has no PROJ/ALLOC/SCHED ids) | `/home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md` |
| `verifier_model` | `"opus"` | nothing |
| `CONTEXT_WINDOW` | `200000` | nothing; the CONTEXT and RESEARCH lines in `<required_reading>` are *omitted* by the stock template below 500000, so name them explicitly in the dispatch |
| `VERIFIER_SKILLS` | empty (`agent_skills: {}` in config) | nothing |
| `response_language` | unset in config | omit the line |
| success criteria | not in the stock prompt at all (the verifier fetches them itself in Step 2a with `roadmap.get-phase`) | copy `**Success Criteria**` from `v2.4-ROADMAP.md` into the prompt (D-10) |

Source lines in `v2.4-ROADMAP.md` to extract programmatically (do not retype; the file is archived and byte-stable under D-04) [VERIFIED: read this session]:

| Phase | Heading line | Goal line | Requirements line | `**Success Criteria**` header / numbered items |
|-------|--------------|-----------|-------------------|-----------------------------------------------|
| 34 | 206 | 208 | 210 | 213 / 215-219 (five criteria) |
| 35 | 249 | 251 | 253 | 256 / 258-262 (five) |
| 36 | 325 | 327 | 329 | 332 / 334-338 (five) |
| 37 | 373 | 375 | 377 | 380 / 382-386 (five) |
| 37.1 | 427 | 429 | 431 | 435 / 437-442 (six) |

Requirement ids per phase in `v2.4-REQUIREMENTS.md` (traceability rows all read `Complete`, lines 110-142): 34 = PROJ-01, PROJ-02, PROJ-03, PROJ-04, PROJ-05, PROJ-06, TRIG-01, TRIG-02, TRIG-03, SCHED-06, ANNOT-03 (PROJ-04 is split across Phase 33 carrier fields and Phase 34 shared title stem: its row reads `Phase 33 (carrier fields), Phase 34 (shared title stem)`; the verifier must not flag it ORPHANED or mis-mapped); 35 = ALLOC-01..05; 36 = SCHED-08, SCHED-09, SCHED-10, DISCOVER-01; 37 = STATUS-01, STATUS-02, TALLY-01, TALLY-02, TALLY-03, UNUSED-01, GAPB-01; 37.1 = ALLOC-06.

### Recommended dispatch template (adapt `verifier_dispatch` of verify-phase-goal.md)

```
Agent(
  description="Verify phase 34 goal achievement",
  subagent_type="gsd-verifier",
  model="opus",
  prompt="Verify phase 34 goal achievement (ARCHIVED v2.4 phase, re-verification against v2.5 HEAD <sha>).
Phase directory: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger
Phase goal: <verbatim **Goal** from v2.4-ROADMAP.md>
Phase requirement IDs: PROJ-01, ..., ANNOT-03
Success criteria (the roadmap contract, do NOT call roadmap.get-phase/roadmap.analyze; this phase is not in the active ROADMAP.md): <verbatim block>
Requirements file for traceability: /home/tlister/git/fomo_devel/.planning/milestones/v2.4-REQUIREMENTS.md (NOT .planning/REQUIREMENTS.md).
Write the report to <phase_dir>/34-VERIFICATION.md (Read the existing file with the Read tool first; Write refuses to overwrite an unread file).
<Phase 42 rules D-01..D-08 restated, plus the mode instruction and the traps below>
<required_reading> ... </required_reading>",
)
```

`<required_reading>` for each dispatch: `<phase_dir>/*-PLAN.md`, `*-SUMMARY.md`, `*-UAT.md`, `*-CONTEXT.md`, `*-RESEARCH.md`, the prior `<NN>-VERIFICATION.md`, `v2.4-REQUIREMENTS.md`, `v2.4-ROADMAP.md` (the phase section only), `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md`, `.planning/REQUIREMENTS.md` (FIX section, for D-02 citations), `.planning/debug/cancelled-cadence-and-expired-record-events.md`, and the verifier's `moved_files` list from `verification.status`.

### Traps inside `gsd-verifier.md` the dispatch must override

Each is an instruction the stock verifier would follow and get wrong on an archived phase [all VERIFIED: .claude/agents/gsd-verifier.md read this session].

1. **Step 0 mode choice (lines 98-110).** "If previous verification exists with `gaps:` section → RE-VERIFICATION MODE", which "Extract[s] `must_haves` ... from the previous report" and skips to Step 3 giving passed items only "a quick regression check". The five old reports carry `gaps: []` and **no `must_haves:` block in their frontmatter**, so re-verification mode has nothing to extract, and D-05 requires every code, wiring and test truth to be re-derived at HEAD. The dispatch must say: "Treat this as a fresh verification. Build the must-have list from the archived plans' `must_haves` plus the supplied success criteria (Step 2b/2c); use the previous report only for carried-forward human evidence (D-05), carried `overrides:`, `deferred:` and `user_deferred:` entries, and `re_verification.previous_*`."
2. **Step 1 / Step 2a (lines 117, 130)** call `gsd_run query roadmap.get-phase "$PHASE_NUM"`, which returns `found: false` for an archived phase. The dispatch supplies the success criteria and says not to call it.
3. **Step 9b (line 591)** calls `roadmap.analyze` and moves a gap to `deferred` when a *later phase in the active roadmap* covers it. The active roadmap is v2.5 (phases 38-42): none of those is a successor of a v2.4 phase. The dispatch must forbid deferring to any v2.5 phase. Legitimate deferral targets are later *v2.4* phases that are themselves being re-verified (34's old `deferred` entry points at Phase 37, which delivered the final vocabulary).
4. **Step 6b / 6c (lines 367-383)** grep `.planning/REQUIREMENTS.md` for `Phase $PHASE_NUM`; the dispatch redirects both to `v2.4-REQUIREMENTS.md`.
5. **Overwrite rule.** The verifier reads the old report with `cat` (Step 0), not the Read tool; the Write tool "will fail" when overwriting a file that was not Read in the session [CITED: Write tool description in this session]. Tell it to `Read` the old report before writing.
6. **Overrides do not carry themselves.** `verification-overrides.md` reads overrides from the report's *own* frontmatter [VERIFIED: .claude/gsd-core/references/verification-overrides.md:1-30]; because the new report replaces the old one, the dispatch must tell the verifier to copy forward Phase 36's `overrides:` entry (WR-22) verbatim and to re-confirm its factual premise. That premise holds at HEAD today: `src/fomo/settings.py:176` reads `'loggers': {'': {'handlers': ['console'], 'level': 'INFO'}},` and the two `logger.debug` sites that interpolate an exception have moved to `solsys_code/unattended.py:211` (`logger.debug('reconcile_run() raised for run pk=%s: %s', run.pk, exc)`) and `solsys_code/management/commands/backfill_lco_observations.py:383` (`logger.debug(f'Observed-block lookup failed for observation_id={observation_id!r}: {exc}')`) [VERIFIED: grep this session]. The old override text cites `backfill_lco_observations.py:349` and `unattended.py:201`; the new text should cite the new lines.
7. **Evidence gate.** `verifier-evidence-gate.md` (applies only in re-verification mode) turns a non-self-evidencing Step 7 blocker into an advisory unless it is a carried-forward gap or a regression, defining a regression as "the flagged file was modified since the previous VERIFICATION.md's `verified:` timestamp" [VERIFIED: .claude/gsd-core/references/verifier-evidence-gate.md:50-56]. Every file in `moved_files` was modified since, so under that gate they would all count as in-contract anyway; the point for the plan is that under item 1 (fresh mode) the gate is dormant and the verifier's judgment is unbounded. Ask it to attach deterministic evidence (test name, command, line) to anything it classifies as a blocker, to keep new-scope observations in `advisory:`.
8. **Context load.** Phase 35 has 25 plans and a prior score of 253/253; 37.1 has 17 plans and 186/186. A single verifier will not hold every plan in full. Tell it to enumerate truths per plan group, to treat a truth that a later gap-closure plan in the same phase replaced as superseded *within v2.4* (not a v2.5 supersession), and to say in the report which truths it re-derived and which it carried forward. Its score denominator is whatever it enumerates; do not require 253.

### Fingerprint and status mechanics (verified live)

- `gsd_run query verification.fingerprint "<archived dir>" <files...>` works on an archived directory. Run with `solsys_code/observation_projector.py CLAUDE.md .planning/REQUIREMENTS.md` against Phase 34 it printed exit 0 with 17 `covered_files` and `"covered_digest": "v3:sha256:79c700b072213af3622bb6356296a42d6dd88552d201e426199eda13852dd556"` (a throwaway demonstration; nothing was written). It **adds the phase's own `*-PLAN.md` and `*-SUMMARY.md` automatically** (here 14 files, archived paths) and never counts the report itself [VERIFIED: command output and verification.cjs v3 comment]. `FINGERPRINT_VERSION = 3` [VERIFIED: verification.cjs:619].
- **`.planning/REQUIREMENTS.md` is hashed under v1 (the old reports' version) but inert under v2 and v3** because `isSharedPlanningDoc` treats a file directly under `.planning/` as a repo-wide planning document and skips its bytes [VERIFIED: verification.cjs:677-680 and the loop at 804-820]. That is why `.planning/REQUIREMENTS.md` appears in `moved_files` for 34, 35, 36 and 37 today and will not after the refresh. `CLAUDE.md` is **not** exempt: it is hashed.
- For an archived phase the shared-doc roots are only `.planning` (the archived dir's parent is `v2.4-phases`, not `phases`, so `sharedPlanningRoots` adds nothing) [VERIFIED: verification.cjs:636-658]. `MILESTONES.md`, `ROADMAP.md`, `STATE.md` are therefore inert; `.planning/milestones/v2.4-MILESTONE-AUDIT.md` is not directly under `.planning/` and **would be hashed if listed**: never list it.
- **Do not copy an old `covered_files` list.** Each old list names the phase's own planning files at their pre-archive paths (`.planning/phases/34-.../34-01-PLAN.md`); those paths no longer exist (15 of 42 for Phase 34, 51 of 74 for 35, 18 of 45 for 36, 23 of 44 for 37 are missing; every non-`.planning` path in the four old lists still exists). A missing covered path makes the whole fingerprint command fail closed. Pass only existing implementation, test, template, notebook and docs files; the command adds the archived plans and summaries.
- Old digests are `v1:` for 34, 35, 36, 37 and `v3:` for 37.1. Under a stored `v1` digest, `verification.status` also runs the live-directory rescan for undeclared plans/summaries; under `v3` the digest alone suffices [VERIFIED: verification.cjs:1489-1525]. The refreshed reports will all be `v3`.
- `verification.status "<dir>"` result for every one of the five today: `"status": "stale"`, `"route": "execute-phase"`, `"next_command": "/gsd-execute-phase <N>"`, plus `moved_files` (list below). Phase 33 reads `"status": "passed"` and is untouched. Two precedence rules matter: a report whose `status:` is **`gaps_found` always reads `gaps_found`, never `stale`** (`if (reportStatus === VERIFICATION_STATUS.GAPS_FOUND) return route(GAPS_FOUND)` at verification.cjs:1454), and a `status:` outside `passed | gaps_found | human_needed` is a hard error at read time (verified with a scratch report outside the repo: `has status "stale", which is outside the closed set — accepted values: passed | gaps_found | human_needed`). Success criterion 1 ("reads none of them as `stale`") is therefore met by any valid written status plus a matching digest.
- **Digest fragility to plan around:** the digest covers file *content*. Any later edit to a covered file (code, test, notebook, runbook, template, `CLAUDE.md`) re-stales that report. The only non-`.planning` changes since the last code commit are none (HEAD `65d1794c` is 13 commits past `9517db00`, all under `.planning/`). So: (a) list in `covered_files` only files a truth actually rests on; (b) **leave `CLAUDE.md` out unless a truth needs it** (the old reports listed it for the paired-docs check; a later routine `CLAUDE.md` sync would re-stale all five) — or list it knowingly and run the final status sweep after any `CLAUDE.md` edit; (c) the 42.1 rule below.

`moved_files` per phase at research time [VERIFIED: ran `verification status` on each archived dir]:

| Phase | Count | Files |
|-------|-------|-------|
| 34 | 23 | `.planning/REQUIREMENTS.md`, `CLAUDE.md`, `docs/notebooks.rst`, notebooks `campaign_lifecycle_demo`, `project_observation_calendar_demo`, `sync_gemini_observation_calendar_demo`, `docs/runbooks/telescope_runs_calendar.rst`, `allocation_projector.py`, `apps.py`, `calendar_utils.py`, `campaign_attribution.py`, `management/commands/project_observation_calendar.py`, `observation_projector.py`, `templatetags/calendar_display_extras.py`, seven test modules (`test_calendar_display_extras`, `test_calendar_template`, `test_calendar_utils`, `test_campaign_attribution`, `test_observation_projector`, `test_observation_projector_signals`, `test_project_observation_calendar`), `calendar.html`, `event_form.html` |
| 35 | 18 | `.planning/REQUIREMENTS.md`, `CLAUDE.md`, notebook `reconcile_campaign_runs_demo`, runbook, `admin.py`, `allocation_projector.py`, `campaign_reconciler.py`, `campaign_views.py`, `load_telescope_runs.py`, `reconcile_campaign_runs.py`, `models.py`, `observation_projector.py`, `telescope_runs.py`, five test modules |
| 36 | 19 | `.planning/REQUIREMENTS.md`, `CLAUDE.md`, `docs/conf.py`, `docs/installation.rst`, `docs/notebooks.rst`, notebook `backfill_lco_observations_demo`, runbook, `admin.py`, `campaign_views.py`, `backfill_lco_observations.py`, `check_unattended.py`, `models.py`, `notifications.py`, four test modules, `unattended.py`, `src/fomo/settings.py` |
| 37 | 21 | `.planning/REQUIREMENTS.md`, notebook `campaign_lifecycle_demo`, runbook, `allocation_projector.py`, `calendar_utils.py`, `campaign_gap.py`, `campaign_reconciler.py`, `campaign_tables.py`, `campaign_tally.py`, `campaign_views.py`, `observation_projector.py`, `proposal_allocation.py`, `status_vocabulary.py`, `calendar_display_extras.py`, two test modules, `unattended.py`, `campaign_list.html`, `campaignrun_table.html`, `calendar.html`, `event_form.html` |
| 37.1 | 17 | notebooks `backfill_lco_observations_demo` and `project_observation_calendar_demo`, runbook, `allocation_projector.py`, `calendar_utils.py`, `campaign_gap.py`, `campaign_system_links.py`, `campaign_utils.py`, `backfill_lco_observation_records.py`, `backfill_lco_observations.py`, `project_observation_calendar.py`, `observation_blocks.py`, `observation_projector.py`, three test modules, `unattended.py` |

(`moved_files` is the list the verifier should start from for "what changed since the last pass", per CONTEXT specifics; it is a starting point, not the full set a truth may rest on. Compare it against the 135 `solsys_code/ src/ docs/` commits CONTEXT counts since 2026-10-06.)

## Report frontmatter house style

The five reports use two list styles; all parse. [VERIFIED: frontmatter of all six reports read this session]

| Report | Top-level keys (in order) |
|--------|---------------------------|
| 34 | `phase, verified, status, score, covered_files, covered_digest, behavior_unverified, overrides_applied, decision_coverage {honored,total,not_honored}, re_verification {previous_status, previous_score, trigger, gaps_closed, gaps_remaining, regressions, traceability_closed, advisories_closed}, gaps: [], deferred [{truth, addressed_in, evidence}], advisory [{finding, category, reason, evidence_status}]` |
| 35 | `... flagged_prohibitions: 1, decision_coverage {..., notes}, re_verification {previous_status, previous_score, previous_verified, gap_closure_plans, gaps_closed, gaps_remaining, regressions}, gaps: [], deferred: [], user_deferred [{finding, severity, decision}], advisory, flagged_prohibition_items [{plan, statement, status, verification, evidence, consequence_assessed}], human_verification [{test, expected, why_human}], behavior_unverified_items: [], coincidental_reliance_items [{truth, reason, harden}]` |
| 36 | `... overrides_applied: 1, overrides [{must_have, reason, accepted_by, accepted_at}], re_verification {previous_status, previous_score, previous_verified, round, gaps_closed, gaps_remaining, regressions, scope_note}, gaps: [], deferred: [], advisory, prohibitions_flagged [{plan,count,tier,note}], human_verification` |
| 37 | `... re_verification {previous_status, previous_score, gaps_closed, gaps_remaining, regressions, human_items_resolved, review_fixes_verified}, gaps: [], deferred: [], advisory` |
| 37.1 | `... re_verification {previous_status, previous_score, gaps_closed, gaps_remaining, regressions, human_items_resolved}, gaps: [], behavior_unverified_items: [], coincidental_reliance_items: []` (covered_files as an unquoted block list) |
| 41.1 (v2.5, newest) | `covered_files: [".planning/...", ...]` as one inline array; `re_verification` gains `history: ["initial (4a410e2b, 2026-10-14): gaps_found 20/23", ... ]` |

Verifier-template keys (the closed list the writer knows): `phase, verified, status, score, covered_files, covered_digest, behavior_unverified, overrides_applied, overrides, re_verification {previous_status, previous_score, gaps_closed, gaps_remaining, regressions}, gaps [{truth, status, reason, artifacts, missing}], deferred [{truth, addressed_in, evidence}], advisory [{finding, category, reason, evidence_status}], behavior_unverified_items, coincidental_reliance_items, human_verification [{test, expected, why_human}]` [VERIFIED: gsd-verifier.md:688-745].

**Recommended `superseded:` block (Claude's Discretion in CONTEXT).** `superseded` is not a key GSD knows, so it is invisible to every GSD consumer; it exists for the human reader and for the `MILESTONES.md` table. It parses cleanly (verified with a scratch report outside the repo: `status` read back `passed` with a nested `superseded:` list present). Place it directly after `gaps:`:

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

Score line: `score: 13/13 must-haves verified (1 superseded, listed under `superseded:`)`; keep the numerator honest (a superseded truth is neither verified nor failed), state it in the body "Superseded" heading (D-01 says "under its own heading"), and keep it out of `gaps:`.

## Evidence mechanics

### Read-only database snapshot (D-06)

The pattern in `docs/notebooks/fomo_nb_utils.py:90-112` [VERIFIED: file read this session]:

```python
def snapshot_database(source_path, target_path):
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

A verifier-usable form that needs no Django (the helper module imports `astropy` at the top but not Django; I ran this successfully this session). Stamp the time into the report:

```bash
SNAP_DIR=$(mktemp -d /tmp/fomo-verify-snapshot-XXXXXX)   # a scratch dir the verifier owns; remove at the end
python3 -I - <<EOF
import importlib.util, time
spec = importlib.util.spec_from_file_location('fomo_nb_utils', 'docs/notebooks/fomo_nb_utils.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.snapshot_database('src/fomo_db.sqlite3', '$SNAP_DIR/snapshot.sqlite3')
print('snapshot taken', time.strftime('%Y-%m-%dT%H:%M:%S%z'))
EOF
python3 -I -c "import sqlite3; c=sqlite3.connect('$SNAP_DIR/snapshot.sqlite3'); print(c.execute('select count(*) from tom_calendar_calendarevent').fetchone())"
```

Notes: `setup_scratch_django(repo_root, mode='snapshot')` is the *notebook* entry point; it additionally runs `migrate` on the copy and imports Django, which a verifier does not need. The helper also prints `Resolved database: ... (scratch copy of the developer database, taken read-only with SQLite's online backup and migrated to head)`. Production file `src/fomo_db.sqlite3` was 1,687,552 bytes, mtime Oct 15 23:16 at research time; the cron tick keeps running (`crontab -l` shows `*/15 * * * * ... run_unattended`), so the file can change between any two reads. Use `python3 -I` for scripts that read the snapshot. Never run `run_unattended`, a sweep or a reconcile against `src/fomo_db.sqlite3`.

Snapshot table and column names confirmed at research time (use them verbatim in SQL): `solsys_code_calendareventmeta` columns `event_id, is_verified, run_id, confirmed_at, confirmed_by_id, observation_group_id, observation_record_id, minted_sub_night_window`; `tom_calendar_calendarevent` columns `id, title, description, start_time, end_time, url, created, modified, target_list_id, proposal, telescope, user, instrument`; `solsys_code_campaignrunobservation` columns `id, confirmed_at, confirmed_by_id, observation_record_id, run_id`.

### Notebook guard (D-07)

`python manage.py test solsys_code.tests.test_pre_executed_notebooks` ran 38 tests OK in 1.4 s [VERIFIED: run this session]. It reads notebook JSON only. The three classes: `TestIsolationRulesOnSyntheticNotebooks` (synthetic cases), `TestPreExecutedNotebooksUseTheHelper` (the real notebooks: isolated, "all eight notebooks are present", helper names match, no `arcmin deg`, horizon dip within 1.42-1.46, no credential-shaped text) and `TestReadmeStatesTheIsolationRule`. Notebook evidence a verifier may cite: code-cell `execution_count` exactly 1..N (the guard checks non-contiguous counts and error outputs) and the `Resolved database: ... fomo-notebook-db-...` line. Eight notebooks under `docs/notebooks/pre_executed/`: `backfill_lco_observations_demo`, `campaign_lifecycle_demo`, `import_campaign_csv_demo`, `load_telescope_runs_demo`, `project_observation_calendar_demo`, `reconcile_campaign_runs_demo`, `sync_gemini_observation_calendar_demo`, `telescope_runs_demo`. The verifier must not run `jupyter nbconvert --execute` (D-07), so the working tree stays clean.

### Portal GETs (D-08)

Precedent and format: `.planning/phases/41.1-triage-fixes/41.1-FIX11-PORTAL-FINDINGS.md` (10 read-only GETs; the table records path, filters, HTTP status, count, field names; no token, no body, no exception text). Credentials come from `settings.FACILITIES['LCO']['api_key']` folded from the `LCO_API_KEY` environment value at the end of `settings.py`; the portal URL is `https://observe.lco.global` [VERIFIED: settings.py:228-244 read]. Fix a small ceiling in the dispatch (the precedent used 10), forbid any method other than GET, and require exception *class names only* in anything written.

### Suite baseline (D-11)

Commands and the counts this research obtained at HEAD `65d1794c` are in the Summary. The baseline plan must re-take them at the sha it pins and record: the sha, the two commands, `Ran N tests`, `OK`, exit code, wall time, and a log path (a path under the phase directory or `/tmp` plus the counts in the SUMMARY is enough, per Claude's Discretion). The research run of the full suite wrote nothing outside its own temp output; `git status --short` afterwards showed only `.planning/agent-history.json`, `.planning/phases/39.1-test-suite-speed-up/.gitkeep`, `proposal_KEY2026B-004.json`, `reqgroup_2682493.json` (pre-existing untracked).

## Collision register (D-01 candidates, to be decided by the verifier under D-02)

A superseded call needs a citable id (D-02). Verified-at-HEAD facts below are what the planner can hand the verifier as leads; **none of these is a finding yet**, and the "v2.5 citation" column is where the verifier must look, not a verdict.

| v2.4 truth (verbatim) | Phase / source | v2.5 change and its citable id | Seen at HEAD this session |
|-----------------------|----------------|-------------------------------|--------------------------|
| "A record in a facility failure state keeps its full submitted window and a visible marker — `[X]` WINDOW_EXPIRED, `[C]` CANCELED, `[F]` FAILURE_LIMIT_REACHED and NOT_ATTEMPTED — never a dropped or unmarked event (PROJ-03, D-02, D-11)." | 34, `34-01-PLAN.md` must_haves line 25; also v2.4-ROADMAP Phase 34 SC 1 "a terminal-negative record (expired / cancelled / failure limit) keeps a visibly marked event on its window night instead of vanishing" | FIX-14, approved 2026-10-13T04:21:50Z by Tim Lister (`.planning/debug/cancelled-cadence-and-expired-record-events.md`, `approval: approve`, `approved_at: 2026-10-13T04:21:50Z`, note "this is the one narrow exception to the v2.4 rule that terminal-negative records are marked, never silently dropped") | `solsys_code/observation_projector.py:174` `return 'cancelled-unplaced'`; sweep counters `cancelled_unplaced`, `cancelled_unplaced_kept` (lines 537-538). A CANCELED record that holds a block keeps its `[C]` (FIX-14 text), so only the unplaced case collides. |
| Phase 37 final status vocabulary (nine display states) | 37 / STATUS-01 | FIX-15 adds `[o]` Part observed | `solsys_code/status_vocabulary.py:11` "There are ten display states. The tenth, ``PART_OBSERVED`` (``[o]`` Part observed, FIX-15)"; `:64` `PART_OBSERVED = 'PART_OBSERVED'`; `:78` `DisplayState.PART_OBSERVED: '[o]',` |
| Phase 34 title token / PROJ-06 width | 34 | FIX-12 (`telescope_token` shows the restricted site, `LCO-1m0` class-prefixed when none) | `observation_projector.py:217-225` docstring "In order (FIX-12, D-11) ... 'LSC-1m0', or 'LCO-<class>' when it may run at any site". PROJ-06's tested contract was "marker and telescope token both within `title[:16]`" (34 advisory); the verifier must re-test the width. |
| "a rendered Progress cell for a run with no allocation events and an unfetched code still reads exactly `[U] not yet known`" | 37, `37-10-PLAN.md` line 30 | FIX-10 (proposal-level unused figure once per proposal) | `campaign_tables.py:226` still builds `f'{segment["marker"]} not yet known'`; whether the per-run cell still reads exactly that is for the verifier to test against FIX-10's text and `41.1-VERIFICATION.md`. |
| "The re-classification convergence tests assert D-14's delete for leftover ALLOC:{pk}:* nights and the unchanged detach-never-delete rule for RUN:{pk} containers." (35-02); "the bare RUN:{pk} container keeps the existing detach-never-delete rule" (35-06) | 35, `35-02-PLAN.md` line 29 and `35-06-PLAN.md` lines 32, 109 | FIX-02: the reconciler deletes its own unconfirmed `RUN:{pk}` container (url equal to `run_container_url(run)`) on re-classification, counted in `legacy_deleted`; adopted or hand-entered containers keep the detach rule | not read at HEAD; verifier to read `campaign_reconciler.py` (`_split_stale_owned_events`, `_stale_attributions`, `_detach_stale_family_events`) and the `35-06` truths |
| "The sweep summary ends with 'system links: N, links skipped: M' ('would link: N, links skipped: M' under --dry-run)" | 37.1, `37.1-01-PLAN.md` line 37 | FIX-08 (third count `links failed`) | `backfill_lco_observations.py:1044-1045` `f'{"would link" if dry_run else "system links"}: {system_links}, links skipped: {links_skipped}, '` / `f'links failed: {links_failed}'` |

Also listed in the v2.5 requirements as touching v2.4 surfaces (verifier should read them when a truth cites the surface): FIX-01 (`_dismiss()` offered-candidate guard), FIX-06 (dry-run `site_lookups` reads "not attempted (dry run)"; Phase 34's sweep truths), FIX-07 (schedule-file `#` lines and bare proposal code; Phase 35's classical ingest), FIX-09 (gap-analysis start date; Phase 37 GAPB-01), FIX-13 (instrument cell links), SYNC-06/WARN-05 (notebook byte-copy rule; Phase 34 UAT test 18 described a notebook "executed against the real developer database", which WARN-05 forbade — treat Phase 34's notebook-output truths as re-derived from the committed Phase 40/41.1 output, not carried).

The replacement proofs D-03 points at: `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` (`status: passed`, `score: 145/145 must-haves verified`, `verified: 2026-10-16T03:36:00Z`, covers HEAD `10cc7011`) and each FIX's regression tests by name (named in that report and in `41.1-*-SUMMARY.md`).

## Per-phase starting points

| Phase | Plans | Old score / date | Old digest | Evidence carried forward under D-05 | Items the report must handle |
|-------|-------|------------------|------------|-------------------------------------|------------------------------|
| 34 | 7 | passed 14/14, 2026-09-15 | `v1` | `34-UAT.md` test 3 (SCHED-06 narrowing watch, `result: pass`); tests 1-20 all `result: pass` | Old `deferred:` entry (two title-prefix vocabularies unified; addressed in Phase 37, now delivered) becomes a verified truth citing Phase 37; three carried `advisory:` entries (PROJ-06 width reading, the debug doc's `modified` signature, the "after the 0018 migration" wording) were tied to a byte-identical *database* that no longer applies (D-06): re-derive or drop with a reason; `34-UAT.md` test 18 describes notebook output "against the real developer database" |
| 35 | 25 | passed 253/253, 2026-09-16 | `v1` | `35-UAT.md` | CR-05 acknowledgement (v2.4 SC 3 narrowed: a human-confirmed night survives a link) must be re-stated; the one `flagged_prohibition_items` entry (35-24 prohibition 2, `counterexample_found`, `verification: backstop`); `user_deferred` WR-01/02/03 residue; D-17 check (below) |
| 36 | 9 | passed 88/88, 2026-09-18 | `v1` | `36-UAT.md` round 3 Test 4 (live heartbeat dead-man re-run, `pass`) | **WR-22 override** ("must not be re-asked"): copy forward, re-confirm premise (see trap 6); `prohibitions_flagged` (36-09, six judgment-tier); one pending human item (skim of the step-6 stream-routing passage); `docs/runbooks/telescope_runs_calendar.rst` is the most-changed covered file (108 commits per CONTEXT) |
| 37 | 10 | passed 5/5, 2026-09-21 | `v1` | none human-only; G-37-5, G-37-6 closed in v2.4 | The "stale bookkeeping" advisory about `REQUIREMENTS.md` `Gaps Found` rows is closed (v2.4 table reads `Complete`; CONTEXT says do not re-raise); `MAX_TABLE_PER_PAGE=100` query-cost advisory is carried advisory text |
| 37.1 | 17 | passed 186/186, 2026-10-06 | `v3` | `37.1-UAT.md` test 11 (live Didymos re-run, closes G-37.1-6 and G-37.1-1-alloc); tests 12-16 | the report's own SC 5 (banner counts a record and its projected event once, via the shared helper) and the six roadmap SCs; FIX-08 collision |

Ordering note: GSD sorts `37.1-...` before `37-...` in directory listings (`ls` printed `37.1-...` first); the plan order is 34, 35, 36, 37, 37.1 (D-12) and is set by the plans, not by the listing.

## D-17 trigger check (the folded CR-05 todo)

Query (run on a snapshot, never the live file; tested this session on a snapshot taken at `2026-10-16T07:31:18-0700`):

```sql
SELECT a.id, a.url, o.id, o.url
FROM tom_calendar_calendarevent a
JOIN solsys_code_calendareventmeta am ON am.event_id = a.id AND am.confirmed_by_id IS NOT NULL
JOIN solsys_code_campaignrunobservation cro ON cro.run_id = am.run_id
JOIN solsys_code_calendareventmeta om ON om.observation_record_id = cro.observation_record_id
JOIN tom_calendar_calendarevent o ON o.id = om.event_id
WHERE a.url LIKE 'ALLOC:%' AND o.start_time < a.end_time AND o.end_time > a.start_time
```

Research-time result (observation, not the plan's evidence): `[]`. Supporting counts from the same snapshot: 30 events with `url LIKE 'ALLOC:%'`; 0 `CalendarEventMeta` rows with `confirmed_by_id IS NOT NULL` (so 0 human-confirmed allocation nights at all); 424 `CampaignRunObservation` rows. The todo file `.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md` ends with the `## Triage (Phase 41)` block (`Disposition: park`, `Decided: 2026-10-12 (Phase 41 triage)`); D-17's dated line is appended there. If the plan's own snapshot returns zero rows, record that and the snapshot time; one or more rows is a Phase 42 gap for the Phase 35 checkpoint.

## The record to rewrite (REVERIFY-03)

[VERIFIED: `.planning/MILESTONES.md` lines 1-29 and `.planning/milestones/v2.4-MILESTONE-AUDIT.md` lines 99-185 read this session]

- **Current text to replace** (MILESTONES.md line 26, first bullet under `### Known Gaps`): `- **Stale verification reports (phases 34, 35, 36, 37, 37.1).** Each still reads `passed`, but files it covers changed after the verifier last ran. Accepted by the developer at close; compensating evidence is the audit's full-suite run at HEAD (2095 tests, OK) and its static re-check of every cross-phase seam (`milestones/v2.4-MILESTONE-AUDIT.md`).` The second bullet (**Deferred tech debt (from the audit)** ...) stays, minus anything 41.1 closed (the system-link outcomes line and the 37.1 warning findings are now fixed: FIX-08, WARN-02..07); the planner should reword that bullet to the true remaining items rather than leave closed items listed, or at minimum not contradict the new table.
- **Closeout header to leave alone or amend carefully:** line 20 `**Closeout type:** override_closeout` and line 22 `**Known verification overrides:** 25 newly acknowledged, 8 carried forward ...`. The roadmap calls the v2.4 close "an override"; whether the Closeout type line should gain a dated note is a wording choice for the planner (flagged as an Open Question).
- **D-16 table**, inserted where the bullet was: `phase | re-verified (date, HEAD sha) | status | score | superseded truths | gaps (fixed in 42.1 / recorded)`, followed by the Known Gaps list with each recorded gap and its reason.
- **Audit postscript anchor:** `.planning/milestones/v2.4-MILESTONE-AUDIT.md`, section `### What "stale" means here` (line 158) ends after the paragraph beginning `What this evidence does not do:` (ends line 185 with `...one by one against the current files.`) followed by `---` (line 186) and `## Requirements Coverage`. The one-line dated postscript goes after line 185, before the `---`. The audit's frontmatter and every other line stay byte-identical (D-16). Note the audit sits outside D-04's named list but D-16 limits the edit to that one line.
- **`.planning/REQUIREMENTS.md`:** REVERIFY-01..03 are `- [ ]` at lines 47-49 and `| REVERIFY-0N | Phase 42 | Pending |` at lines 150-152 [VERIFIED: grep this session]; coverage totals say `42 total` and `Phase 42: 3`. Flipping is Claude's Discretion in CONTEXT; recommend flipping each when its evidence lands, with all three flipped in the last wave, and updating the `*Last updated:*` footer.

## Inserting 42.1 and continuing the FIX series

[VERIFIED: `.claude/gsd-core/workflows/insert-phase.md` read; `phase.next-decimal 42` run; `roadmap.get-phase 42.1` run]

- `gsd_run query phase.next-decimal 42` returns `{"found": true, "base_phase": "42", "next": "42.1", "existing": []}`; `roadmap.get-phase 42.1` returns `{"found": false, ...}` so no 42.1 exists yet.
- The command is `/gsd-phase --insert 42 "<description>"` (arguments: integer after-phase, then description). It calls `gsd_run query phase.insert 42 "<description>"`, which verifies the target phase, computes the decimal, makes `.planning/phases/42.1-<slug>/` and writes a placeholder ROADMAP entry with the `(INSERTED)` marker; then the workflow patches STATE.md (`state.patch` next-phase pointer fields, `state.add-roadmap-evolution --phase 42.1 --action inserted --after 42 --note "..." --urgent`). The workflow lists "Don't commit changes" as an anti-pattern: the user commits.
- **Precedent for what Phase 41 had to finish by hand** (`.planning/phases/41-todo-triage-seed-notes/41-05-SUMMARY.md`, read): after `gsd_run phase insert 41 "Triage Fixes"` the placeholder entry needed hand-completion — Goal, Depends on, Requirements (all ids), Source, scope note, Success Criteria, `**Plans**: TBD`, `**UI hint**` — plus the roadmap checklist bullet, the progress row (`0/TBD | Not started`), the Execution Order line (now `38 → 39 → 39.1 (inserted) → 40 → 41 → 41.1 (inserted) → 42`, to become `... → 42 → 42.1 (inserted)`), the coverage line, and `state.add-roadmap-evolution`. `gsd_run roadmap validate` was the check (`{"warnings": []}`). Repeat that list for 42.1, but note ROADMAP Phase 42's own scope note describes the insertion and Phase 42's `Depends on`.
- **Requirement ids:** the series continues from **FIX-16** (FIX-01..FIX-15 are the last, `.planning/REQUIREMENTS.md` section `### Triage fixes (FIX) — Phase 41.1, inserted 2026-10-12`). Each new FIX line should follow the existing line format: backticked module and function names, behavior, `Paired docs: ...`, `(Source: ...)`. Per D-15 each cites the v2.4 report and truth it closes. Add traceability rows after the `FIX-15 | Phase 41.1 | Complete` row and before `REVERIFY-01`, update `**Coverage:**` counts (`v1 requirements: 42 total`, `Mapped to phases: 42 (... Phase 42: 3)`), and the closing sentence about TRIAGE-02 / the footer. Place a short note beside Phase 42 that 42.1 follows it.
- **Sequencing wrinkle:** 42.1 sorts after 42 but its work must land *before* Phase 42's `MILESTONES.md` wave. `/gsd-execute-phase` accepts `--wave N`, and "phase verification/completion still only happens when no incomplete plans remain after the selected wave finishes" [VERIFIED: .claude/commands/gsd-execute-phase.md:29-30]. So: put the `MILESTONES.md` work in its own final wave and run waves 1..N-1 first; run 42.1 (discuss, plan, execute, re-run affected reports); then run the final wave. Expect the roadmap row for Phase 42 to stay incomplete until then.

### Pitfall that follows: a 42.1 code fix re-stales other reports

The digest hashes content. A fix to, say, `observation_projector.py` or `docs/runbooks/telescope_runs_calendar.rst` changes a file that 34, 35, 37 and 37.1 may all cover, so all of them read `stale` again, not only the report that surfaced the gap. D-15's "re-runs the affected report(s)" must be read as "re-runs every report whose covered files the fix touches", and the final wave starts with a status sweep: `verification.status` for all five must be non-`stale` before `MILESTONES.md` is written. A cheap way to lower the blast radius is to keep each report's `covered_files` to the files its truths actually rest on.

## Architecture Patterns

### System Architecture Diagram

```
 developer decisions (checkpoints)            archived v2.4 inputs (read-only, D-04)
        │                                      v2.4-ROADMAP.md  v2.4-REQUIREMENTS.md
        │                                      <phase>/PLAN SUMMARY UAT CONTEXT RESEARCH VERIFICATION
        ▼                                                 │
 ┌──────────────────────────┐  goal + SC + ids + req file │
 │ Orchestrating session     │◄───────────────────────────┘
 │ (runs the plan inline;    │
 │  only place Agent() works)│
 └───────┬──────────────────┘
         │ 1. Agent(gsd-verifier, prompt carries archived goal/SC/ids, rules D-01..D-08)
         ▼
 ┌──────────────────────────┐   reads at HEAD      ┌────────────────────────────┐
 │ gsd-verifier (opus)       │─────────────────────►│ solsys_code/, src/, docs/   │
 │  - truths per plan group  │   runs targeted tests│ (tests via manage.py test)  │
 │  - superseded? needs a    │                      └────────────────────────────┘
 │    FIX-NN / D-nn / approval│   snapshot reads     ┌────────────────────────────┐
 │  - carried human evidence │─────────────────────►│ mode=ro backup of           │
 │  - read-only portal GETs  │   (D-06, stamped)    │ src/fomo_db.sqlite3 (cron   │
 └───────┬──────────────────┘                      │ writes the live file)       │
         │ 2. verification.fingerprint <dir> <files> → copy covered_files/digest verbatim
         │ 3. Write <dir>/<NN>-VERIFICATION.md (status, score, superseded:, gaps:, human_verification:)
         ▼
 ┌──────────────────────────┐ 4. verification.status <dir> ── stale? STOP ── else verdict
 │ Orchestrating session     │
 └───────┬──────────────────┘
         │ 5. checkpoint: verdict+score │ superseded list + citations │ each gap + proposed D-14 disposition
         ▼
   developer: fix-now ──► insert 42.1 (FIX-16..) ──► 42.1 fixes ──► re-run every report it re-staled
              record  ──► gap text + reason in report and (later) MILESTONES.md Known Gaps
              human item ──► UAT round at the checkpoint (D-13)
         │
         ▼ (after 34 → 35 → 36 → 37 → 37.1, and after any 42.1)
   status sweep (none stale) → MILESTONES.md table + Known Gaps → audit postscript → REQUIREMENTS flips
```

### Recommended plan structure

```
.planning/phases/42-re-verify-the-v2-4-phases/
├── 42-01-PLAN.md   wave 1  baseline: pin sha; suite + functional + notebook guard; D-04 manifest; script-extract the five dispatch inputs (goal, SC, ids) into 42-DISPATCH-<N>.md; write the shared verifier brief
├── 42-02-PLAN.md   wave 2  Phase 34 re-run + checkpoint
├── 42-03-PLAN.md   wave 3  Phase 35 re-run + D-17 check + checkpoint
├── 42-04-PLAN.md   wave 4  Phase 36 re-run (WR-22 carried) + checkpoint
├── 42-05-PLAN.md   wave 5  Phase 37 re-run + checkpoint
├── 42-06-PLAN.md   wave 6  Phase 37.1 re-run + checkpoint
└── 42-07-PLAN.md   wave 7  (run only after any 42.1): status sweep, MILESTONES.md table, audit postscript, REQUIREMENTS flips, D-04 diff, STATE
```

One plan per phase and a blocking checkpoint after each (D-12) means every wave is sequential; mark plans 02-06 `autonomous: false` (they include a human decision) and `depends_on` the previous one. Use `--wave N` to pace (D-12 plus the 42.1 pause).

### Pattern 1: dispatch-input file generated by script

**What:** The baseline plan writes `42-DISPATCH-<N>.md` per phase by extracting the Goal/Requirements/Success Criteria lines from `v2.4-ROADMAP.md` with a small script and asserting the line ranges in the table above. **Why:** the verifier prompt is the contract; a retyped success criterion is a silent scope change. **Example:**

```bash
# extract by section heading, not by hard-coded line numbers (the heading is stable; the check is that three fields were found)
python3 -I - <<'EOF'
import re
t = open('.planning/milestones/v2.4-ROADMAP.md', encoding='utf-8').read()
for num in ('34', '35', '36', '37', '37.1'):
    sec = re.search(rf'^### Phase {re.escape(num)}:.*?(?=^### Phase )', t, re.S | re.M).group(0)
    goal = re.search(r'^\*\*Goal\*\*: (.*)$', sec, re.M).group(1)
    reqs = re.search(r'^\*\*Requirements\*\*: (.*)$', sec, re.M).group(1)
    sc = '\n'.join(re.findall(r'^  \d+\. .*$', sec.split('**Success Criteria**', 1)[1], re.M))  # numbered items only
    assert goal and reqs and sc, num
EOF
```
(Anchoring on the numbered items avoids depending on a `**Plans**` line, which Phase 35's section does not have directly after its criteria. Check each extraction against the line ranges above, and check the item counts 5, 5, 5, 5, 6, before use.)

### Anti-Patterns to Avoid

- **Running `/gsd-execute-phase 34` (or any archived number).** It resolves the directory but runs the regression gate, can fail at `PHASE_GOAL`, and would use the wrong requirements file.
- **Dispatching the verifier from inside an executor subagent.** It has no `Agent` tool.
- **Hand-editing `covered_files` / `covered_digest`.** The agent instructions say never; a hand edit also defeats the stale check.
- **Calling a behaviour change "superseded" because a SUMMARY says it was intentional.** D-02: only an id (FIX-NN requirement, a v2.5 CONTEXT `D-nn`, or a recorded approval).
- **Editing any archived plan, `v2.4-ROADMAP.md` or `v2.4-REQUIREMENTS.md`** to make a superseded truth read correctly (D-04). The supersession lives only in the refreshed report and `MILESTONES.md`.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Covered-input digest | A shell `sha256sum` loop | `gsd_run query verification.fingerprint "<dir>" <files>` | The digest includes the phase's own PLAN/SUMMARY, path normalisation, shared-doc exemptions and the `v3:` prefix the status reader recomputes against. |
| Staleness / verdict read | Parsing the report with grep | `gsd_run query verification.status "<dir>"` | Owns the closed status vocabulary and the `gaps_found`-beats-`stale` precedence. |
| Read-only DB copy | `cp src/fomo_db.sqlite3 ...` | `snapshot_database()` (`mode=ro` + `Connection.backup()`) | A byte copy can catch the file mid-write by the cron tick. |
| Notebook currency | Re-executing notebooks | Guard test plus committed output | D-07; re-execution dirties the tree and rewrites committed output. |
| Phase insertion | Editing ROADMAP.md by hand end to end | `/gsd-phase --insert 42 "..."` then hand-finish the entry | Gets the decimal number, directory, `(INSERTED)` marker and STATE evolution entry right. |
| Dispatch inputs | Retyping goal and success criteria | A script that cuts them from `v2.4-ROADMAP.md` | Byte-exactness of the contract. |
| Unchanged-archive proof | Eyeballing | `git diff --name-only <base> HEAD -- <archived paths>` | See Validation Architecture. |

**Key insight:** every number in a report that could drift (digest, counts, date, sha, snapshot time) should come from a command run in the same session, because D-06 already established that "database byte-identical" arguments no longer transfer.

## Common Pitfalls

### Pitfall 1: the stock verifier prompt resolves the wrong files
**What goes wrong:** the verifier checks v2.4 ids against the active v2.5 `REQUIREMENTS.md`, reports every id ORPHANED, or fails fetching a roadmap entry. **Why:** `requirements_path` and `roadmap.get-phase` resolve against the active milestone. **Avoid:** supply the archived goal, criteria, ids and requirements file in the prompt. **Warning sign:** a report mentioning `found: false`, or "no requirements mapped".

### Pitfall 2: the executor cannot dispatch the verifier
**What goes wrong:** a plan written as "task: dispatch gsd-verifier" is run by `gsd-executor`, which has no `Agent` tool; the executor either improvises (does the verification itself, producing an unreviewed report) or stalls. **Avoid:** make dispatch, status read and checkpoint orchestrator-side steps (plans `autonomous: false`, or run inline with `--interactive`); the executor-runnable tasks are the prep and the post-checks. [ASSUMED] that `--interactive` is the cleanest route; the planner may choose another as long as the dispatch happens in the orchestrating session.

### Pitfall 3: carrying the old `covered_files` forward
**What goes wrong:** the fingerprint command fails closed on the first missing path. **Avoid:** pass existing implementation files only (see the mechanics section).

### Pitfall 4: `gaps_found` hides staleness, and `stale` is not a writable status
**What goes wrong:** a report written `gaps_found` reads `gaps_found` regardless of digest; later edits to covered files will not show as stale until the gap closes. **Avoid:** still compute the digest correctly; and never write `status: stale` (rejected at read time).

### Pitfall 5: the report is overwritten and history is lost
**What goes wrong:** the rich old report (rounds, UAT outcomes, overrides) disappears from the working tree. **Avoid:** carry overrides, `user_deferred`, `deferred`, flagged prohibitions and human-UAT citations forward in the new frontmatter; put the prior report's date, status, score and git sha in `re_verification` (`git log -- <old path>` retrieves the prior file), and add a history line.

### Pitfall 6: database claims without a stamp
**What goes wrong:** a count taken from the live file is stale within 15 minutes. **Avoid:** every database-derived number carries the snapshot time (D-06).

### Pitfall 7: portal output leaking
**What goes wrong:** a report quotes an exception message or response body. **Avoid:** D-08 and Phase 36's D-17: paths, filters, counts, field names, exception class names only.

### Pitfall 8: re-staling by later edits
See "Digest fragility" and the 42.1 pitfall. Add a final status sweep gate.

### Pitfall 9: the final `MILESTONES.md` wave runs too early
**What goes wrong:** `/gsd-execute-phase 42` without `--wave` runs the last wave before 42.1 exists. **Avoid:** the plan states the pause explicitly in 42-07's objective and `depends_on`, and the developer runs `--wave N` stepwise.

### Pitfall 10: stale commit pathing
`.planning`-only commits are `SKIP=django-test git commit ...`; do not use `gsd_run query commit` (30 s cap versus the hook). Use `git add` with explicit paths, never `-A`, because four unrelated untracked files exist (`.planning/agent-history.json`, `.planning/phases/39.1-test-suite-speed-up/.gitkeep`, `proposal_KEY2026B-004.json`, `reqgroup_2682493.json`).

## Code Examples

### Verdict read (verified output on the real archived directory today)

```bash
node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs query verification status \
  /home/tlister/git/fomo_devel/.planning/milestones/v2.4-phases/34-the-observation-projector-trigger
# today: { "status": "stale", "route": "execute-phase", "next_command": "/gsd-execute-phase 34", "moved_files": [ ... 23 ... ] }
# after a correct refresh: { "status": "passed" | "gaps_found" | "human_needed", ... }
```

The verifier and the plan must use the resolver block in `.claude/gsd-core/references/gsd-run-resolver.md` (every Bash call starts with it), as the stock step does; the direct `node ... gsd-tools.cjs query ...` form above is what this research used.

### Pinning the sha and the byte-identity manifest (D-04)

```bash
git rev-parse HEAD > /dev/null && BASE=$(git rev-parse HEAD)          # record this sha in the baseline SUMMARY
{ find .planning/milestones/v2.4-phases -type f ! -name '*-VERIFICATION.md' -print0 \
  ; printf '%s\0' .planning/milestones/v2.4-ROADMAP.md .planning/milestones/v2.4-REQUIREMENTS.md ; } \
  | sort -z | xargs -0 sha256sum > "$PHASE_DIR/42-D04-MANIFEST.sha256"
# final check:  sha256sum -c "$PHASE_DIR/42-D04-MANIFEST.sha256"   (all OK)
# and:  git diff --name-only "$BASE" HEAD -- .planning/milestones/v2.4-phases .planning/milestones/v2.4-ROADMAP.md .planning/milestones/v2.4-REQUIREMENTS.md
#       must list only the five *-VERIFICATION.md (plus, in 42.1 reruns, nothing else)
```

### Fingerprint then status, in the verifier's last step

```bash
gsd_run query verification.fingerprint "$PHASE_DIR" \
  solsys_code/observation_projector.py solsys_code/allocation_projector.py ... # existing files only
# copy covered_files and covered_digest into the report verbatim, write the report, then (plan, orchestrator-side):
VERIFICATION=$(gsd_run query verification.status "$PHASE_DIR") || exit 1
STATUS=$(printf '%s' "$VERIFICATION" | jq -r '.status')      # stop if "stale"
```

## State of the Art

| Old approach | Current approach | When changed | Impact |
|--------------|------------------|--------------|--------|
| Fingerprint v1 hashed every covered path including repo-wide planning docs | v2 (#4623) skips docs directly under `.planning/`; v3 (#5095) also excludes the report from its own digest and unions the phase's live PLAN/SUMMARY | gsd-core 1.17.0 in this repo | The refreshed reports cannot be re-staled by `REQUIREMENTS.md` bookkeeping; they can still be re-staled by `CLAUDE.md` or any source edit. |
| Override close for stale reports (v2.4 close) | Re-verify against HEAD, record superseded and gaps honestly | this phase | The record states what holds. |

**Deprecated/outdated:** the old reports' "database byte-identical" arguments (D-06); the pre-archive `covered_files` paths.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | Running Phase 42's plans inline (`--interactive`) or with orchestrator-side dispatch steps is the cleanest way to dispatch `gsd-verifier`; the executor tool-list fact is verified, the best workaround is a recommendation | Pitfall 2 | Planner picks a design where the dispatch stalls; mitigated because the planner is told the constraint. |
| A2 | A single verifier dispatch can cover Phase 35 (25 plans) and 37.1 (17 plans) if told to group by plan | Traps item 8 | Verifier runs out of context and writes no report; fallback is a second dispatch with a narrowed scope that finishes the report (status would read `missing` or `stale` until then). |
| A3 | Omitting `CLAUDE.md` from `covered_files` is acceptable because no truth depends on its text | Fingerprint mechanics | If a truth is the paired-docs rule itself, omitting it hides a later `CLAUDE.md` change; listing it risks a later benign edit re-staling the reports. Needs the developer's or planner's call. |
| A4 | The collision-register entries FIX-02 and FIX-10 collide with 35-02/35-06 and 37-10 as CONTEXT says; this research read the archived wording but did not read the HEAD implementation for those two | Collision register | Verifier may find no collision (then the truth simply verifies) or a different one. |
| A5 | `human_needed` handling at checkpoints can finalise the report by re-dispatching the verifier or by the orchestrator editing the frontmatter `status` by hand; the verifier's own tools cannot `Edit` | D-13 flow | Orchestrator-side hand edit of a verifier report is a deviation from "the verifier is the single emitter of status"; decide which. See Open Questions. |
| A6 | Phase 34 UAT test 18's "executed against the real developer database" notebook text is now only history (the notebooks were re-executed on scratch databases under WARN-05) | Per-phase starting points | If any committed notebook still shows the old output the guard would already fail; it passes (38 tests). Low risk. |

## Open Questions

1. **How is a `human_needed` report finalised at a checkpoint (D-13)?**
   - What we know: the verifier is the single emitter of `status`, and its tools cannot `Edit`; the checkpoint turns confirmed items into pass or fail.
   - What's unclear: whether the finalisation is a second verifier dispatch ("the developer confirmed items 1-2; finalise"), or an orchestrator-side edit of `status`, `human_verification` and `score`.
   - Recommendation: a short second dispatch that carries the developer's answers, then re-read `verification.status`; avoids hand-edited verdicts.
2. **Should `CLAUDE.md` be in any report's `covered_files`?** (A3.) Recommendation: no, with the paired-docs obligation stated in prose and checked at verification time.
3. **Does the v2.4 `Closeout type: override_closeout` line in `MILESTONES.md` change?** The ROADMAP goal says the close "no longer rests on an override". Recommendation: leave the historical header, add the dated re-verification sentence and table directly under Known Gaps, and update the Known Gaps wording only.
4. **Does the "Deferred tech debt (from the audit)" bullet need pruning?** Its items overlap what 41.1 fixed. Recommendation: rewrite it to current truth in the same wave and say so in the SUMMARY (this is within REVERIFY-03's "no longer misleading" intent, but CONTEXT only names the stale bullet).
5. **Score accounting for superseded truths.** Recommendation above (exclude from numerator and denominator, state separately); confirm with the developer at the first checkpoint.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Node | `gsd-tools.cjs` | yes | v24.21.0 on PATH (v14.21.3 and v22.23.2 also installed) | absolute path `/home/tlister/.nvm/versions/node/v24.21.0/bin/node` |
| Python venv | suite, snapshot reads | yes | 3.11 | — |
| `gsd-tools.cjs` | status, fingerprint, insert | yes | gsd-core 1.17.0, `.claude/gsd-core/bin/gsd-tools.cjs` | — |
| Playwright Chromium | `--tag functional` | yes | browsers present | — |
| SPICE kernels | importing `solsys_code.ephem_utils` in tests | yes (suite ran) | cached under `~/.cache/sorcha` | — |
| `flock` | cron line | yes | `/usr/bin/flock` | — |
| cron tick for `run_unattended` | live DB (must not be disturbed) | running (`*/15 * * * *`) | — | n/a |
| Production LCO portal | optional read-only GETs (D-08) | not tested (no call made) | — | skip the live read, make the truth a human item |
| `jupyter` | not used (D-07) | present | — | — |

**Missing dependencies with no fallback:** none.

## Validation Architecture

(`workflow.nyquist_validation` is `true` in `.planning/config.json`.)

### Test Framework
| Property | Value |
|----------|-------|
| Framework | Django test runner (`python manage.py test`), Python 3.11 |
| Config file | `pyproject.toml` (`[tool.coverage.run]`), `src/fomo/settings.py` test block |
| Quick run command | `python manage.py test solsys_code.tests.test_pre_executed_notebooks` (1.4 s) |
| Full suite command | `python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel` (2649 tests, 53.7 s at research time) and `python manage.py test --tag functional` (15 tests, 31.4 s) |

This phase writes no application code, so its validation is mostly command output and file-content checks rather than new tests. Add no test files unless 42.1 does.

### Phase Requirements to Verification Map

| Req ID | Behavior | Check type | Automated command | Exists |
|--------|----------|-----------|-------------------|--------|
| REVERIFY-01 | Each of the five reports exists, has a valid status and a current digest | command | `for d in .planning/milestones/v2.4-phases/{34-*,35-*,36-*,37-status*,37.1-*}; do gsd_run query verification.status "$d" \| jq -r .status; done` prints only `passed`, `gaps_found` or `human_needed` | yes (tool exists) |
| REVERIFY-01 | Re-run date and HEAD sha are in each report | grep | `grep -E '^verified: 2026-10-' <report>` and `grep -c 'Phase 42 re-verification against v2.5 HEAD' <report>` = 1 | per report, after write |
| REVERIFY-01 | Phase 33 untouched | command | `gsd_run query verification.status .planning/milestones/v2.4-phases/33-series-identity-reconciler-inversion` still `passed`; `git diff --quiet <base> HEAD -- .planning/milestones/v2.4-phases/33-series-identity-reconciler-inversion` | yes |
| REVERIFY-01 | Suite green at the pinned sha, once, cited by every report | command | the two suite commands above; compare counts with the baseline SUMMARY | yes |
| REVERIFY-02 | Every gap is fixed under a FIX-NN id or recorded with a reason in both places | grep | for each `gaps:` entry in a report, a matching line in `MILESTONES.md` Known Gaps; for each fix-now gap, a `FIX-NN` line in `.planning/REQUIREMENTS.md` | manual-structural |
| REVERIFY-02 | Every `superseded:` entry cites an id that exists | grep | each cited `FIX-NN` present in `.planning/REQUIREMENTS.md`; each cited `D-nn` present in the named CONTEXT.md; each cited approval present in the named `.planning/debug/` file | manual-structural |
| REVERIFY-03 | The stale bullet is gone and the table is present | grep | `! grep -n 'Stale verification reports' .planning/MILESTONES.md`; `grep -c 're-verified' .planning/MILESTONES.md`; all five phase ids in the table | yes |
| D-04 | Archived planning text unchanged | command | `sha256sum -c 42-D04-MANIFEST.sha256`; `git diff --name-only <base> HEAD -- <archived paths>` lists only the five `*-VERIFICATION.md` | after baseline plan |
| D-06 | No live database writes | command | `stat` size/mtime of `src/fomo_db.sqlite3` is not evidence (cron writes it); instead `git status` shows no new tracked change and no verifier command in the report invokes `run_unattended`, a sweep or a reconcile against `src/fomo_db.sqlite3` (review the report's command log) | manual-structural |
| D-07 | Notebooks not re-executed; tree clean | command | `git status --short -- docs/notebooks` empty; `python manage.py test solsys_code.tests.test_pre_executed_notebooks` OK | yes |
| D-16 | Audit postscript is one line and nothing else in the audit changed | command | `git diff --stat <base> HEAD -- .planning/milestones/v2.4-MILESTONE-AUDIT.md` shows `1 insertion(+)` (or two if a blank line), `0 deletions` | after final wave |

### Sampling Rate
- **Per task commit:** the single check named in the task (a `verification.status` read, a grep, or the notebook-guard module).
- **Per wave merge:** `verification.status` for all five reports plus the D-04 manifest check.
- **Phase gate:** the full unit suite and the functional suite green at the final HEAD (re-run only if 42.1 changed code, per D-11), then `/gsd-verify-work` / the Phase 42 verifier.

### Wave 0 Gaps
- [ ] `42-D04-MANIFEST.sha256` — baseline of the archived planning text (created by 42-01).
- [ ] `42-DISPATCH-<N>.md` x5 — script-extracted dispatch inputs (42-01).
- [ ] A shared verifier brief containing D-01..D-08 restated and the trap overrides (42-01).
- No test framework install needed; none of the above is a test file.

## Security Domain

`security_enforcement` is `true` (ASVS level 1, block on high) [VERIFIED: .planning/config.json]. Phase 42 changes no application code, so most categories are not exercised; the live surfaces are the portal credential, the developer database and what is written into committed reports.

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no (no auth code changes) | — |
| V3 Session Management | no | — |
| V4 Access Control | no | — |
| V5 Input Validation | partial | Read-only GETs use fixed paths and filters; SQL run on the snapshot uses literals, no interpolation of report text |
| V6 Cryptography | no | The digest is sha256 from the GSD command, not hand-rolled |
| V7/V8 Error handling and data protection | yes | Exception class names only, no token, no response body, no raw exception message in any committed report (Phase 36 D-17 / Phase 42 D-08); no credential-shaped text (the guard test `test_no_credential_shaped_text_in_any_notebook` is the pattern for notebooks) |

### Known Threat Patterns

| Pattern | STRIDE | Standard mitigation |
|---------|--------|---------------------|
| Credential leaked into a committed report or log | Information disclosure | D-08 content rules; grep the finished reports for the key value's prefix patterns and for `Authorization`/`Token ` before committing |
| Write to the production database by a verifier command | Tampering | D-06: snapshot only; the dispatch lists forbidden commands (`run_unattended`, `project_observation_calendar` without `--dry-run`, `reconcile_campaign_runs`, `load_telescope_runs`, `cutover_classical_allocations`, `backfill_*`) against `src/fomo_db.sqlite3` |
| Portal write (submit, cancel) | Tampering | D-08: GET only; state the ceiling in the dispatch |
| Verifier edits source "to make a truth pass" | Tampering | Verifier has no `Edit` tool; dispatch also says "report, do not fix"; confirm with `git status` after each dispatch that only the report changed |
| Committing the wrong files | Integrity | Explicit `git add <paths>`; four unrelated untracked files exist |

## Sources

### Primary (HIGH confidence — read or executed this session)
- `/home/tlister/git/fomo_devel/.claude/gsd-core/workflows/execute-phase/steps/verify-phase-goal.md` (whole file): dispatch prompt, fingerprint rule, status read.
- `/home/tlister/git/fomo_devel/.claude/agents/gsd-verifier.md` (lines 1-210, 360-392, 540-640, 660-800): modes, steps, output format, tools line.
- `/home/tlister/git/fomo_devel/.claude/gsd-core/bin/lib/verification.cjs` (lines 575-860, 1420-1545, 1690-1790): fingerprint versions, shared-doc rule, status precedence.
- Commands executed read-only: `verification status` on all six v2.4 phase dirs; `verification.fingerprint` on Phase 34; `init.phase-op` 34/35/36/37/37.1; `init.execute-phase 34`; `roadmap.get-phase 34 --pick goal`; `phase.next-decimal 42`; `roadmap.get-phase 42.1`.
- `/home/tlister/git/fomo_devel/.claude/gsd-core/references/verification-overrides.md`, `verifier-evidence-gate.md`, `workflows/insert-phase.md`, `commands/gsd-phase.md`, `commands/gsd-execute-phase.md`.
- `.planning/milestones/v2.4-ROADMAP.md`, `v2.4-REQUIREMENTS.md`, `v2.4-MILESTONE-AUDIT.md` (99-190), the five archived `*-VERIFICATION.md` frontmatters, the 33 report frontmatter.
- `.planning/MILESTONES.md`, `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md` (Phase 41.1 and 42 sections, Progress), `.planning/STATE.md`, `.planning/phases/41-todo-triage-seed-notes/41-05-SUMMARY.md`, `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md` (head) and `41.1-FIX11-PORTAL-FINDINGS.md`, `.planning/debug/cancelled-cadence-and-expired-record-events.md`.
- `docs/notebooks/fomo_nb_utils.py`, `solsys_code/tests/test_pre_executed_notebooks.py`, `src/fomo/settings.py` (database, logging, facilities), `solsys_code/observation_projector.py`, `solsys_code/status_vocabulary.py`, `solsys_code/management/commands/backfill_lco_observations.py`.
- Suite, functional and notebook-guard runs listed in the Summary; snapshot SQL run on a snapshot in the session scratchpad.

### Secondary / Tertiary
- None. No web sources were needed; the research-plan / Context7 seam is not applicable because no library API question arose (the domain is this repository's own tooling).

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — installed tooling, versions read from files.
- Verifier/fingerprint/status mechanics: HIGH — source read and commands run on the real archived directories.
- Architecture (orchestrator-side dispatch, wave plan): MEDIUM — the executor tool-list fact is verified; the recommended workaround is a design recommendation.
- Collision register: MEDIUM — wording of v2.4 truths and FIX ids verified; the verdict on each belongs to the verifier.
- Pitfalls: HIGH for the mechanical ones (missing covered path, wrong requirements file, overwrite rule), MEDIUM for context-size risk on Phases 35 and 37.1.

**Research date:** 2026-10-16
**Valid until:** until any file listed in a phase's `moved_files` changes (the code has been stable since `9517db00`, 2026-10-15) or gsd-core is upgraded; roughly 7 days.
