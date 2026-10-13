# Phase 41: Todo Triage & Seed Notes - Research

**Researched:** 2026-10-12
**Domain:** Planning-artifact bookkeeping (todo files, a triage note, REQUIREMENTS/ROADMAP/STATE edits, a seed note) plus one read-only data investigation (D-08). No application code changes.
**Confidence:** HIGH for the mechanics and the inventory (each was run or read this session); MEDIUM for the D-08 scope (the queries run, but what they mean is the investigation's job).

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

### The fix-now bar
- **D-01:** **Fix now** means one of two things:
  - wrong behavior, meaning a correctness bug or a failure the operator can't see;
  - help text, labels, output or runbook wording that already misled the operator in live use.
  Performance-only items and items with no live case are parked unless the developer marked them otherwise (see D-05).
- **D-02:** **Medium-sized items are judged on their merits**, not parked by default. The developer chose fix-now for several medium items (bulk block fetch, once-per-proposal unused figure, row links, site-restricted titles).
- **D-03:** **One inserted phase, 41.1, with several plans grouped by module.** The planner of 41.1 does the grouping; grouping by module also groups the re-runs of each paired notebook. There is no 41.2 split, even though 41.1 is larger than the roadmap's "short gap-closure phase" picture. The developer accepted this explicitly.

### Disposition per todo (locked; the triage note records these)

**Closed: already fixed** (D-11 label). Each file moves to `.planning/todos/completed/` in Phase 41 with a dated `## Closed` section naming what fixed it:

| Todo file | Fixed by |
|---|---|
| `2026-10-02-run-pre-executed-demo-notebooks-against-a-scratch-db-copy-ne.md` | WARN-05 (Phase 40), `docs/notebooks/fomo_nb_utils.py` |
| `2026-10-07-isolate-the-campaign-table-query-count-test-from-the-shared.md` | SPEED-03 (Phase 39.1), the test-only per-process `LocMemCache` |
| `2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md` | SPEED-01..04 (Phase 39.1) |
| `2026-09-01-skip-sun-event-computation-for-already-existing-reconciler-n.md` | Obsolete. `_reconcile_classical_nights()` was removed in Phase 35. `allocation_projector.py` calls `sun_event()` only when minting a night (`_mint_fields`); for existing nights `_span_needs_remint` compares stored provenance. The 39.1 cache covers the rest. |

**Fix now → 41.1** (each gets a FIX-NN requirement; size and paired docs come from the 2026-10-12 code check):

| # | Todo file | What 41.1 does (developer's choice) | Paired docs (CLAUDE.md rule) |
|---|---|---|---|
| 1 | `2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md` | `AttributionDecisionView._dismiss()` (`solsys_code/campaign_views.py`) calls `campaign_attribution.is_offered_candidate()` first, the same check `_confirm()` makes. Regression tests for a never-offered pair and for nonexistent pks. | `campaign_lifecycle_demo.ipynb` |
| 2 | `2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md` | The reconciler's own unconfirmed `RUN:{pk}` container (url == `run_container_url(run)`) is deleted on re-classification from container back to per-night, and counted as `legacy_deleted`. Adopted or hand-entered containers keep the detach rule (`_split_stale_owned_events`, `_stale_attributions`, `_detach_stale_family_events` in `solsys_code/campaign_reconciler.py`). Round-trip test. | `reconcile_campaign_runs_demo.ipynb`, runbook `legacy_deleted` wording |
| 3 | `2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md` | `help_text` on `CampaignRun.telescope_class` (a no-op AlterField migration), the same sentence in the runbook beside the run_status edit notes, **and** a non-blocking warning when both `site` and `telescope_class` are set. It must stay a warning, never a validation error (CR-01). | runbook |
| 4 | `2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md` | `help_text` on `WatchedProposal.attributed_to` saying it applies only to newly discovered records, a relabel (e.g. "Owner of discovered records"), and the same sentence in the runbook's "Adding a proposal" step. Needs a migration. | runbook; `backfill_lco_observations_demo.ipynb` if it shows the label |
| 5 | `2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md` | **Documentation only:** `planned` is documented as covering "awarded, ongoing" (help_text on `run_status` plus a runbook line). **No new RunStatus value.** `run_status` stays a staff decision (TALLY-03). | runbook |
| 6 | `2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md` | `project_observation_calendar --dry-run` prints a clear "not attempted (dry run)" for the site-lookup counts instead of `site_lookups: 0`. | `project_observation_calendar_demo.ipynb` |
| 7 | `2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md` | **Both parts:** `#` lines are skipped and counted separately (`comments: N`). A leading bare proposal-code token raises a `ValueError` that says to bracket it, before the status check runs (`telescope_runs.parse_run_line` / `_resolve_status`). | `load_telescope_runs_demo.ipynb`, `telescope_runs_demo.ipynb`, runbook schedule-file section |
| 8 | `2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md` | `step_discovery` (`solsys_code/unattended.py`) carries linked / links skipped / links failed counts into its summary. Whether a link failure sets the step's `failed` flag is decided in 41.1. | runbook "How do I run everything unattended?" |
| 9 | `2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md` | A start-date field, defaulting to today, next to the existing optional end date (`campaign_forms.py`; `clamp_date_range` in `campaign_gap.py` currently forces start = today). This also lets Phase 42 check GAPB-01 against a past window (Didymos, July 2026). | none mapped |
| 10 | `2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md` | **Render once per proposal code** (a grouped row or header), not just a relabelled per-row figure (`_apply_unused_fields` in `solsys_code/campaign_tally.py`, `campaign_tables.py`). | runbook "The unused figure says it is not yet known" entry if wording changes |
| 11 | `2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md` | **Fix now, but check the portal first.** 41.1's first task checks which filters the production portal's `/api/observations/` accepts (proposal, request_id, state, start_after/before, page size). If blocks can be listed per proposal, replace the per-request block lookups in `_resolve_schedule` / `resolve_placement_block` and keep the per-request call as the fallback. **If they cannot, the item is parked in 41.1 with that reason** and the FIX requirement records the outcome. | `backfill_lco_observations_demo.ipynb` |
| 12 | `2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md` | `_build_parameters()` (`backfill_lco_observations.py`) keeps `location.site`. The title token shows the restricted site when there is one, `LCO-1m0` (class-prefixed) when there isn't, and the observed site once a block is placed (`telescope_token` in `observation_projector.py`). | `backfill_lco_observations_demo.ipynb`, `project_observation_calendar_demo.ipynb` |
| 13 | `2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md` | **Link only:** each row's instrument cell links to its run. `telescope_instrument` content and the `unique_campaign_run_resolved_window` constraint are left unchanged, with no target column and no data change. | none mapped |

**Park** (stays pending; the reason is written into the file under a `## Triage (Phase 41)` heading):

| Todo file | Reason |
|---|---|
| `2026-09-01-add-ttl-cache-to-attribution-banner-count.md` | Performance only: 23 ms and 64 queries per load today. Revisit when the production instance shows real traffic or the unattributed-orphan count grows. |
| `2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md` | Trigger-based: no live case, and CR-05 is deliberate (behavior confirmed at `allocation_projector.py`, the "Allocation retire declined ... human-confirmed" branch). Revisit if a real doubled night appears. |

**Decided by the Phase 41 debug session (D-08):**
- `2026-10-07-a-failed-or-aborted-record-keeps-its-last-scheduled-window-i.md`
- backlog Phase 999.1 (the part-observed marker)
- the new cancelled-cadence todo (D-07)

**Drop:** none. If the debug session drops any item, the triage note says why.

- **D-04:** **Dismiss guard and stale container are fix-now bugs.** Both are correctness issues, and the container one was hit live (run 1, event 418).
- **D-05:** **Two items are parked:** the banner TTL cache and "revisit a doubled night". Both reasons are in the table above.

### Bulk block fetch: findings carried into 41.1
- **D-06:** **The request-group listing can't supply placement.** FOMO already pages the listing itself (`GET /api/requestgroups/?proposal=…&limit=100` in `_iter_request_groups`, `backfill_lco_observations.py`), because TOM Toolkit 3.1.0's `OCSFacility` has no public method to list request groups. It uses that endpoint only for submit, validate, cancel and the private `_get_requestgroup_id()`. The developer's saved listing `proposal_KEY2026B-004.json` (repo root, untracked: 38 groups, 446 requests in one page with `limit=500`) contains **no `observations` blocks**. Request keys are: `acceptability_threshold`, `configuration_repeats`, `configurations`, `duration`, `extra_params`, `id`, `location`, `modified`, `observation_note`, `optimization_type`, `state`, `suspend_until`, `windows`. So the listing gives state, windows and the `location` site restriction (enough for fix #12), but never the placed block's times or site. Request states in that file: 194 COMPLETED, 114 PENDING, 74 CANCELED, 63 WINDOW_EXPIRED, 1 FAILURE_LIMIT_REACHED. The 114 PENDING requests mean about 114 block lookups per tick, roughly 2.5 minutes at about 1.3 s per call, for this one proposal. That cost is the case for fix #11.

### Cancelled cadences and the stage-rule cluster
- **D-07:** **A new todo is logged in Phase 41**, under `.planning/todos/pending/` with the usual frontmatter. The developer reported that cadences cancelled before any observation was taken (possibly never scheduled) appear on the calendar as many events per day. Initial code reading: `stage_for()` (`solsys_code/observation_projector.py`) classes a record whose status is in the facility's failed states (CANCELED among them) as `terminal-negative`. The projector still mints an `[X]` event over each request's original window, so a cancelled cadence of N short-window requests leaves N events. Unconfirmed until D-08 runs.
- **D-08:** **A debug investigation runs inside Phase 41**, before the triage note is final and before 41.1 is inserted.
  - **Method:** `/gsd-debug`-style, writing `.planning/debug/<slug>.md`. It reads code and runs read-only queries, with no code changes.
  - **Records it examines together:** cancelled cadences (never placed), FAILED records with no data, WINDOW_EXPIRED records that took some data, and WINDOW_EXPIRED records that were never scheduled.
  - **Evidence:**
    - the dev database, read-only;
    - `proposal_KEY2026B-004.json`, whose 74 CANCELED requests are the main evidence;
    - `reqgroup_2682493.json`.
    Both files are at the repo root, untracked, and are not committed.
  - **Output:** a separate fix-now / park / drop disposition and reason for each of:
    - the cancelled-cadence todo;
    - the failed-or-aborted-window todo, including the A-33 conflict: a WINDOW_EXPIRED request currently keeps a leftover PENDING block's times, the opposite of what the todo wants;
    - backlog 999.1.
  - **Phase 41 plan order:** this investigation goes before writing the triage note, the FIX requirements and the 41.1 insertion.
- **D-09:** **999.1 marker preference: `[o]`** ("part observed", a lower-case, weaker `[O]`) if 999.1 comes out fix-now. If it does, 999.1 moves out of ROADMAP.md's Backlog section into 41.1, as the roadmap already says.

### Triage note and closing mechanics
- **D-10:** **The triage note is `.planning/TRIAGE-v2.5.md`**, at the planning root beside `v2.4-INTENT-REVIEW.md`, not in the phase directory. It lists every item with its disposition and one-line reason, and cites the FIX-NN id for each fix-now item.
- **D-11:** **"Closed: already fixed" is a fourth label** in the note, next to fix now / drop / park. It names the requirement or phase that fixed each item. Those files move to `completed/` in Phase 41 with a `## Closed (2026-10-xx, Phase 41 triage)` section, following the precedent of 7a5589b and the 2026-09-02 completed todo.
- **D-12:** **Fix-now todo files stay in `pending/`** until 41.1 lands each fix. Phase 41 adds a `## Triage (Phase 41)` section to each, of the form `fix now → FIX-NN, Phase 41.1`. 41.1 moves each file to `completed/` with a Closed section when its fix lands.
- **D-13:** **Requirement IDs are `FIX-01`, `FIX-02`, …**, in a new `### Triage fixes (FIX)` section of REQUIREMENTS.md and the traceability table, mapped to Phase 41.1. Each requirement cites its source todo file.
- **D-14:** **41.1 is inserted with `/gsd-phase --insert` after Phase 41**, only once D-08's dispositions are in. Its ROADMAP entry lists the FIX requirements and points to `.planning/TRIAGE-v2.5.md` for scope. The 41.1 phase itself is discussed, planned and verified separately. Phase 41 only creates the entry.

### Proposal seed (TRIAGE-03)
- **D-15:** **There is no newer Slack content.** Phase 41 adds an explicit line to `SEED-261007-5pe`: "Expected release: none announced; per-user proposal selection on `LCOFacility` is under consideration with no date", along with a line saying no one upstream is driving a proposal model. Carrie Holt raised the question and Joey Chatelain answered for TOM Toolkit. The rest of the entry stays as recorded in be11549. No code change.

### Claude's Discretion

- Wording of the one-line reasons and of the triage note's layout. The note must list every item and must state D-03's single-phase decision.
- The new cancelled-cadence todo's filename and title.
- How Phase 41's own plans are split, as long as the D-08 investigation comes before the triage note and the 41.1 insertion.

### Deferred Ideas (OUT OF SCOPE)

- A public "list a proposal's request groups / observation blocks" method on TOM Toolkit's `OCSFacility` would be a `tom_base` issue to raise upstream, not FOMO work. It is not in this milestone.
- A new `RunStatus` value for "awarded, ongoing" is rejected for now in favor of documenting `planned` (fix #5). Revisit with the Proposal-record work (SEED-261007-5pe).
- Removing the target from `telescope_instrument` and adding a target column is rejected in favor of row links only (fix #13). It belongs with the Proposal-record / per-target-run work.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| TRIAGE-01 | Every file under `.planning/todos/pending/` (19 at milestone start) and backlog Phase 999.1 has a written disposition, with a one-line reason, in a single triage note; dropped todos are closed, parked ones stay pending with the reason added | Inventory (section A) shows 20 files on disk, all named in CONTEXT, none missing or renamed. Mechanics B4 give the `## Closed` and `## Triage (Phase 41)` formats and the move command. Validation checks V1-V3 and V9 test it. |
| TRIAGE-02 | Each fix-now item becomes a requirement with its own REQ-ID and is inserted as a gap-closure phase after the triage phase | Mechanics B1 (phase insert), B2 (the 999.1 move), B3 (FIX lines and traceability rows). There is no gsd-tools verb that adds a requirement, so the REQUIREMENTS.md edit is by hand. Checks V4-V5. |
| TRIAGE-03 | `SEED-261007-5pe` records who is driving the upstream multi-proposal work, what model or API is proposed and when it ships; no code change | Mechanics B6: the seed already has who and what; only the release line and the "no one is driving a proposal model" line are missing, and they go after the `**Outcome:**` bullet (line 53). Checks V6-V7. |
</phase_requirements>

## Project Constraints (from CLAUDE.md)

These apply to the plans for this phase.

- **Planning-doc wording:** plain English in CONTEXT/RESEARCH/PLAN/triage artifacts. Write "create or update" or "find-or-create", not the database-jargon word for it. Say "model" or "data model", never "shape". Applies to the triage note, the debug note, the new todo and every `## Triage` / `## Closed` section the plans write.
- **No code change in this phase.** CLAUDE.md's "Paired docs are part of the deliverable" rule applies to Phase 41.1's plans, not to Phase 41 (CONTEXT canonical refs say so). Phase 41 touches no module, so no notebook or runbook is paired with it.
- **Test factories:** if the investigation or 41.1 ever fixtures a `Target`, use `tom_targets.tests.factories.NonSiderealTargetFactory`, never `SiderealTargetFactory`. (Not needed in Phase 41 itself.)
- **Always `python manage.py ...`**, never `./manage.py`. Phase 41 does not need Django at all; see the dev-database warning in section C.
- **Verify the branch before any branch-implicit git command** (`git branch --show-current`; this session it is `issue37-telescope-runs-calendar`). pre-commit's `no-commit-to-branch` hook blocks commits on `main`.
- **Commit mechanics (from project memory, consistent with CLAUDE.md):** never `gsd_run query commit` (30 s cap versus the `django-test` hook). Use plain `git add <explicit paths>` then `SKIP=django-test git commit` for `.planning`-only commits. Never `git add -A` or `git add .` (see Pitfall 4).
- **Node:** the shell's default `node` is v14. Always call gsd-tools through the v24 path (function in Code Examples).
- **Merge, never rebase** (developer preference); not expected to arise here.
- **Do not run the Django test suite for this phase.** Nothing it tests changes, and importing `solsys_code.ephem_utils` downloads about 1.6 GB of SPICE kernels. The no-code-change proof is check V7.

## Summary

Phase 41 is bookkeeping with one investigation. The inventory is clean: 20 todo files are on disk and all 20 appear in CONTEXT's tables (4 closed, 13 fix now, 2 park, 1 left to D-08). STATE.md's Deferred Items lists 19; the 20th, `2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md`, was captured on 2026-10-08 (commit 38d3f94), two days after the v2.4-close list was written. It is Phase 39.1's source todo, and the ROADMAP's 39.1 section already says Phase 41 closes it as fixed in 39.1. Roadmap and requirements say "19" because they count milestone start; the triage note should say "20 on disk, plus the new cancelled-cadence todo".

Every tool the plans need exists, and the one that does not (adding requirements) is a hand edit. `gsd_run phase insert 41 "<description>"` runs without prompting and creates `.planning/phases/41.1-<slug>/` with a `.gitkeep`, a placeholder detail section in ROADMAP.md placed just before `### Phase 42`, and a refreshed `.planning/state.json`. It does not add the checklist bullet, the Progress-table row, the Execution Order wording or the coverage line, and it leaves placeholder text (`Goal: [Urgent work - to be planned]`, `Requirements: TBD`) that must be overwritten by hand, as Phase 39.1's entry was. It is not idempotent: a second run creates 41.2. There is no `requirements add` verb, so the FIX section and traceability rows are hand edits. `todo complete` moves a file but does not write a `## Closed` section and adds `completed:`/`status:` frontmatter that no existing completed todo has; the precedent is `git mv` plus a hand-written section.

For the D-08 investigation, the evidence is richer than CONTEXT assumed and also has a hard limit. The dev database (`src/fomo_db.sqlite3`, gitignored) opens read-only through a `mode=ro` URI and holds all 446 requests of `KEY2026B-004`, with 75 `[C]` events for CANCELED records (CONTEXT D-07 says `[X]`; the code and the database say `[C]`; `[X]` is WINDOW_EXPIRED). The listing JSON is newer than the database (33 requests that read PENDING in the database read COMPLETED or WINDOW_EXPIRED in the listing). Neither source stores block states or `time_completed`, so "took some data" cannot be separated from a leftover PENDING block (A-33) offline; only the stored `scheduled_start`/`scheduled_end` and, optionally, a few read-only portal GETs can tell.

**Primary recommendation:** Run Phase 41 in three waves. Wave 1 in parallel: the D-08 investigation (debug note plus the new D-07 todo) and the independent mechanical work (close 4, park 2, seed lines). Then a developer checkpoint on the D-08 dispositions. Wave 2: the triage note and the `## Triage (Phase 41)` sections. Wave 3: FIX requirements, the 41.1 insertion, the 999.1 move and the STATE.md roadmap-evolution note. Pin the triage note's table layout and the section wording given below so the validation checks can be plain `grep`.

## Architectural Responsibility Map

This phase has no runtime tiers; it edits planning files. The map records who owns each artifact so the plans do not scatter edits.

| Capability | Primary owner | Secondary | Rationale |
|------------|---------------|-----------|-----------|
| Disposition record for every item | `.planning/TRIAGE-v2.5.md` (D-10) | each todo file's `## Triage (Phase 41)` / `## Closed` section | The note is the one place a reader looks; the per-file section keeps the reason with the file. |
| Fix-now requirements | `.planning/REQUIREMENTS.md` (`### Triage fixes (FIX)`) | traceability table | Hand edit; no verb adds a requirement. |
| Inserted phase 41.1 | `.planning/ROADMAP.md` via `gsd_run phase insert` | `.planning/phases/41.1-*/`, `.planning/STATE.md` roadmap-evolution line | The verb owns numbering and the directory; the executor finishes the entry by hand. |
| Stage-rule investigation | `.planning/debug/<slug>.md` | read-only `src/fomo_db.sqlite3`, the two untracked JSON files | Output is a note, never a code change. |
| Proposal seed | `.planning/seeds/SEED-261007-5pe-*.md` | none | Insert-only edit. |

## Standard Stack

No libraries are installed in this phase.

### Core tools (all already present)
| Tool | Version | Purpose | Notes |
|------|---------|---------|-------|
| gsd-tools (`gsd-tools.cjs`) | gsd-core in `.claude/gsd-core` | `phase insert`, `phase next-decimal`, `roadmap get-phase`/`validate`, `state.add-roadmap-evolution`, `list-todos`, `generate-slug`, `query init.todos` | Call through the v24 node path. [VERIFIED: ran each verb this session] |
| Node | v24.21.0 at `/home/tlister/.nvm/versions/node/v24.21.0/bin/node` | runs gsd-tools | The shell default is v14.21.3. [VERIFIED: `node --version` this session] |
| Python | 3.11.13 (`python3`, stdlib only) | read the JSON evidence and the read-only SQLite database; run with `-I` | `sqlite3` module and `json` are stdlib. [VERIFIED: `python3 --version`] |
| `sqlite3` CLI | `/usr/bin/sqlite3` | optional; open with `-readonly` or a `mode=ro` URI only | [VERIFIED: `which sqlite3`] |
| git | system | `git mv`, explicit-path `git add`, `git diff` checks | |

### Alternatives Considered
| Instead of | Could use | Tradeoff |
|------------|-----------|----------|
| `git mv` + hand-written `## Closed` section | `gsd_run todo complete <filename>` | The verb moves the file but adds `completed:`/`status: completed` frontmatter that none of the 5 existing completed todos has, and writes no `## Closed` section, so the hand-written section is still needed. Precedent (7a5589b, D-11) is `git mv`. Recommend `git mv`. |
| Hand edit of the inserted ROADMAP entry | `/gsd-edit-phase 41.1` | The edit-phase workflow shows a diff and asks for confirmation, so it is interactive. A subagent cannot answer it. Hand edit, as 39.1 did. |

**Installation:** none.

## Package Legitimacy Audit

No external packages are installed or recommended in this phase. Audit not applicable. **Packages removed due to [SLOP] verdict:** none. **Packages flagged [SUS]:** none.

## A. Todo Inventory Against Disk

Commands run this session (the scratch files hold sorted file names; `comm` compares them):

```bash
ls .planning/todos/pending | sort                      # 20 names
grep -o '| todos | [^ ]*' .planning/STATE.md | awk '{print $4}' | sort   # 19 names (Deferred Items)
grep -o '`2026-[^`]*\.md`' .planning/phases/41-todo-triage-seed-notes/41-CONTEXT.md | tr -d '`' | sort -u   # 20 names
```

| Comparison | Result |
|------------|--------|
| On disk but not in CONTEXT | none |
| In CONTEXT but not on disk | none |
| Named differently | none (names are byte-identical) |
| On disk but not in STATE.md Deferred Items | `2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md` |
| In STATE.md but not on disk | none |
| CONTEXT table totals | 4 closed + 13 fix now + 2 park + 1 left to D-08 = 20 |

[VERIFIED: the three commands above, this session; `git ls-tree --name-only 3c018d5 .planning/todos/pending/` also returns 20.]

**Why 20 versus 19.** The ROADMAP/REQUIREMENTS "19" is the count at milestone start (v2.5 started 2026-10-06; STATE.md's Deferred Items were written at the v2.4 close the same day). The 20th todo was created 2026-10-08T16:51Z (commit 38d3f94, `docs: capture todo - Cache telescope_runs.sun_event() and speed up the test suite`) by the `fomo_fresh` session; it is the source todo for Phase 39.1, and ROADMAP.md (Phase 39.1 section, `**Source**:` line) already says "Phase 41's triage closes that todo as 'fixed in 39.1'". Its frontmatter has no `audit_acknowledged` block, unlike the other 19. [VERIFIED: `head -16` of the file; `git log` for the file.]

**Count after the phase (baseline, before D-08 outcomes):** 20 now, plus 1 (the D-07 cancelled-cadence todo), minus 4 (closed) = **17 pending**. Each further D-08 "drop" subtracts one. `gsd_run list-todos --raw` prints the pending count and returns `20` today. [VERIFIED: ran it.]

**Housekeeping the plans may want to note (not required):** STATE.md's Deferred Items table and PROJECT.md lines 113 and 513 say "19". They describe the v2.4 close and milestone start, so leave them; the triage note states the 20 + 1 count itself.

## B. Mechanics and File Formats

### B1. Inserting Phase 41.1 non-interactively

**Verb.** `gsd_run phase insert <after-phase> <description...>`. With no arguments it says `Error: after-phase and description required for phase insert`. The `/gsd-phase --insert` workflow (`.claude/gsd-core/workflows/insert-phase.md`) calls the same function through `gsd_run query phase.insert "${after_phase}" "${description}"`. `gsd_run phase` with no argument lists `uat-passed, next-decimal, add, add-batch, insert, remove, complete, list-plans`. [VERIFIED: ran both no-argument forms; `query phase.insert` printed the same error. The function body was read in `.claude/gsd-core/bin/lib/phase.cjs:1528-1708`; I did not read the `query phase.insert` handler itself and assume it calls the same function (A1).]

**Does it prompt?** No. It reads arguments only; `--dry-run` is rejected (`phase insert does not support --dry-run`, `phase-command-router.cjs:129`). It holds a planning lock while it writes. [VERIFIED: read `phase.cjs:1528-1700`, `phase-command-router.cjs:127-137`.]

**Exact command (run once, from the repo root, after the D-08 dispositions are in):**

```bash
gsd_run phase next-decimal 41     # must report "next": "41.1" and "existing": []  -- run this first
gsd_run phase insert 41 "Triage Fixes"
```

`phase next-decimal 41` returned `{"found": true, "base_phase": "41", "next": "41.1", "existing": []}` this session. [VERIFIED: ran it.] The description becomes the heading text, so choose it for the heading (`Triage Fixes` matches the precedent `Test-Suite Speed-Up`; the name is the planner's call, A2). `gsd_run generate-slug "Triage Fixes" --raw` gives `triage-fixes`, so the directory is `.planning/phases/41.1-triage-fixes/`. [VERIFIED: ran `generate-slug`; directory pattern read at `phase.cjs:1592`.]

**What it writes (and does not):**

| Artifact | Written by the verb? | Detail |
|----------|----------------------|--------|
| `.planning/phases/41.1-triage-fixes/` with an empty `.gitkeep` | yes | `platformEnsureDir` + `platformWriteSync(.gitkeep)` just after the name is built at `phase.cjs:1592`. |
| Detail section in ROADMAP.md | yes, placeholders | Spliced immediately before the next `### Phase` heading, which is `### Phase 42:` (the next-heading search is `phase.cjs:1673-1685`). Template (`phase.cjs:1638`) quoted below. |
| `.planning/state.json` | yes | `publishStateContract(cwd)` at `phase.cjs:1700` rewrites it. It is a tracked file under `.planning/`, so it shows as modified. |
| Checklist bullet in the v2.5 list (ROADMAP.md lines 144-150 region) | **no** | Hand edit: add `- [ ] **Phase 41.1: <name> (INSERTED)** - ...` between the Phase 41 and Phase 42 bullets. (The verb only adds a bullet for roadmaps that use bullet style; this one uses headings.) |
| Progress-table row | **no** | Hand edit: add `| 41.1. <name> (INSERTED) | v2.5 | 0/TBD | Not started | - |` between the `41.` and `42.` rows. |
| "Execution Order" line (`ROADMAP.md:430`) | **no** | Reword "(inserted 41.1, if triage marks anything fix-now)" to the plain fact, as 39.1's was. |
| "Coverage" line (`ROADMAP.md:487`) | **no** | Add `FIX-01..NN → 41.1 (inserted 2026-10-xx)` and drop the "if the triage marks any item fix-now" wording. |
| STATE.md | **no** | See the next block. |
| REQUIREMENTS.md | **no** | See B3. |

The inserted placeholder text, verbatim from `phase.cjs:1638` (this is what the executor must overwrite):

```
### Phase 41.1: Triage Fixes (INSERTED)

**Goal:** [Urgent work - to be planned]
**Requirements**: TBD
**Depends on:** Phase 41
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 41.1 to break down)
```

The finished entry should follow 39.1's hand-finished entry (`ROADMAP.md:264-270`) and the Phase 41/42 entries' field style: `**Goal**:`, `**Depends on**: Phase 41 ...`, `**Requirements**: FIX-01, FIX-02, ...`, a `**Source**:` line pointing to `.planning/TRIAGE-v2.5.md` (D-14: "lists the FIX requirements and points to `.planning/TRIAGE-v2.5.md` for scope"), a short `**Scope note**:`, `**Plans**: TBD`. Replace the verb's `**Plans:** 0 plans` / `Plans:` / `- [ ] TBD (run ...)` block with the single `**Plans**: TBD` line used by Phases 41 and 42, so `/gsd-plan-phase 41.1` fills it later. Mention D-03 (one phase, plans grouped by module, no 41.2 split) in the scope note.

**STATE.md.** The workflow's second step runs `gsd_run query state.patch '{"Current Phase":"41.1",...}'`. **Do not run that**: Phase 41 is still the active phase when the executor inserts 41.1 (STATE.md frontmatter reads `current_phase: 41`), and pointing the current phase at 41.1 would mislead `/gsd-next`. Run only the roadmap-evolution step:

```bash
gsd_run query state.add-roadmap-evolution --phase 41.1 --action inserted --after 41 \
  --note "Triage Fixes: <one-line summary naming TRIAGE-v2.5.md and FIX-01..NN> (source: Phase 41 triage)" --urgent
```

It appends under `### Roadmap Evolution` (`STATE.md:180-182` has the 39.1 entry, ending in `(URGENT)`) and reports `{ added: true, ... }` or `{ added: false, reason: "duplicate" }` on a replay. Called with no `--note` it answers `{"error": "note required"}`. [VERIFIED: ran it with no arguments; the workflow text gives the flags.]

**Post-insert checks that need no hand parsing:** `gsd_run roadmap get-phase 41.1` returns `"found": true`; `gsd_run roadmap validate` prints `{"warnings": []}` (it did today, before the insert); `ls -d .planning/phases/41.1-*`. [VERIFIED: ran `get-phase 41` and `validate`; `get-phase 41.1` returns `"found": false` today.]

### B2. Moving backlog Phase 999.1 (if D-08 marks it fix now)

Today's entry, verbatim from `ROADMAP.md:489-496` (the Backlog section is the last thing in the file):

```
## Backlog

### Phase 999.1: Follow-up — Phase 37.1 deferred UAT follow-up: Test 1 (BACKLOG)

**Goal:** Resolve the UAT checkpoint deferred during Phase 37.1 verification
**Source phase:** 37.1
**Deferred at:** 2026-10-06 during /gsd-verify-work 37.1 session completion
**Follow-ups:**
- [ ] Test 1: Some way of designating part-completed observations which have Window Expired but took some data (maybe '[P]' for Partial or a lower case '[o]' for part observed?) from those for which the window expired but were never scheduled. (deferred 2026-10-04)
```

There is no phase directory for it (`ls .planning/phases | grep 999` is empty). Other files that mention "999.1": `REQUIREMENTS.md` and `PROJECT.md` (milestone scope text), the archived `v2.4-ROADMAP.md`/`v2.4-MILESTONE-AUDIT.md`, and the two Phase 41 context files. The original request is in the archived `37.1-UAT.md` (lines 20 and 251). [VERIFIED: `ls`, `grep -rln "999\.1"`.]

No verb moves it. `gsd_run phase remove` is for numbered phases and renumbers the ones after it; do **not** use it here. Hand edit, by disposition:

- **fix now:** delete the `### Phase 999.1` block; leave `## Backlog` in place with no entries; make 41.1's scope note and its FIX requirement cite "backlog Phase 999.1 (moved here from the Backlog section)". D-09 sets the marker preference: lower-case `[o]`.
- **park:** keep the block and add one line under it: `- Triage (Phase 41): parked — <reason>`.
- **drop:** delete the block; the triage note records the drop and the reason.

Marker-vocabulary pointers for whoever plans the `[o]` fix in 41.1 (not for Phase 41): the single home is `solsys_code/status_vocabulary.py` (`DisplayState`, `MARKER`, `LABEL`, `LEGEND`, the ring buckets, and `state_for_title`, which matches `title.startswith(f'{marker} ')`, case-sensitively, so `[o] ` and `[O] ` stay distinct). [VERIFIED: read `status_vocabulary.py:45-70, 164-190`.]

### B3. REQUIREMENTS.md: the FIX section, line format and traceability

There is **no** verb that adds a requirement. `gsd_run requirements` has only `mark-complete`, `ready-ids` and `revert-phase`. (`mark-complete` is what 41.1 will use later to tick FIX-NN.) [VERIFIED: `gsd_run requirements` error text.]

**Where.** The sections run SYNC, ACCESS, WARN, SPEED, REVERIFY, TRIAGE, then `## v2 Requirements`. Put the new section directly **after** `### Todo triage (TRIAGE)` and before `## v2 Requirements`, so it reads in phase order after TRIAGE. [VERIFIED: read the whole file.]

**Section heading and source line,** following the SPEED precedent (`### Test-suite speed (SPEED) — Phase 39.1, inserted 2026-10-09`, then a `Source:` line):

```
### Triage fixes (FIX) — Phase 41.1, inserted 2026-10-xx

Source: `.planning/TRIAGE-v2.5.md` (Phase 41), one requirement per fix-now item; each cites its source todo file.
```

D-13 fixes the heading text `### Triage fixes (FIX)`; the suffix after it is optional and the check below matches on the prefix.

**Requirement line format** (checkbox, bold ID, colon, sentence), from the existing lines:

```
- [ ] **FIX-01**: `AttributionDecisionView._dismiss()` calls `campaign_attribution.is_offered_candidate()` first, as `_confirm()` does, so a never-offered pair or a nonexistent pk is refused, with regression tests for both. (Source todo: `2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md`.)
```

Number the 13 items from CONTEXT's table in table order (`#1` to `FIX-01` ... `#13` to `FIX-13`), so they can be written before D-08 finishes. D-08 outcomes that come out fix now are appended as `FIX-14` onward. Each line must say an observable thing (the verifier checks it), not "do the todo".

**Traceability table.** Columns are `| Requirement | Phase | Status |`. Rows are in phase order (SYNC..WARN, SPEED, TRIAGE, REVERIFY). Add the FIX rows after `| TRIAGE-03 | Phase 41 | Pending |` and before `| REVERIFY-01 |`:

```
| FIX-01 | Phase 41.1 | Pending |
```

**Other places in the same file to update:** the `**Coverage:**` block (`v1 requirements: 27 total`, `Mapped to phases: 27 (Phase 38: 8, ... Phase 42: 3)`: add `Phase 41.1: N` and raise both totals by N); the closing paragraph that says the FIX IDs "are added to this file and mapped to that inserted phase when it is created"; and the `*Last updated:` footer. The `## Out of Scope` table (`| Fixing every pending todo | TRIAGE-01 decides ... |`) stays true. TRIAGE-01..03 are ticked at phase close by the normal flow, not by the plans.

### B4. Todo file formats and the move

**Pending todo frontmatter** (the 19 older files; the 20th omits `audit_acknowledged`):

```yaml
---
created: 2026-10-07T02:59:35.000Z
title: "Link each campaign table row to its run, or give the target its own column"
area: campaign-table
severity: cosmetic
files:
  - solsys_code/campaign_tables.py
audit_acknowledged:
  milestone: v2.4
  at: 2026-10-06
---
```

Body sections are `## Problem` and `## Solution`. [VERIFIED: read four todo files.]

**The new D-07 cancelled-cadence todo.** The add-todo workflow (`.claude/gsd-core/workflows/add-todo.md`) writes `.planning/todos/pending/${date}-${slug}.md` with `created` (an ISO timestamp), `title`, `area`, `severity`, `files`, then `## Problem` and `## Solution`. `gsd_run query init.todos` supplies `date` (`2026-10-12`) and `timestamp` (`2026-10-13T03:12:37.269Z`); `gsd_run query generate-slug "<title>" --raw` caps the slug at about 60 characters (it gave `cancelled-cadences-leave-one-calendar-event-per-request-with` for a 70-character title). Area suggestion: `observation-projector` (the existing todos about `stage_for` use it). The workflow asks the user to confirm severity; here the developer's report (many events per day) and the D-08 note decide it, so record it as stated in the debug note rather than asking. Note the D-07 text calls the minted event `[X]`; the code gives CANCELED the `[C]` marker (see section C). The new todo should say `[C]`.

**`## Closed` section format.** Precedent: `.planning/todos/completed/2026-09-02-retarget-adapt-03-to-soar-and-caveat-phase-33-gemini-outcome.md` ends with a heading `## Closed (2026-09-11, Phase 34 plan 34-04)` followed by a paragraph and a bullet per item naming what fixed it (file names and commit hashes); a second precedent uses `## Closed as overtaken (...)`. No completed todo carries `completed:` or `status:` frontmatter. Commit 7a5589b (`docs(27-06): correct three stale planning-doc claims, close resolved todos`) closed three todos by moving them. [VERIFIED: read the completed file; `grep '^## Closed'` over `completed/`; `grep -l '^status: completed'` returns nothing; `git show 7a5589b --stat`.] For Phase 41 use:

```
## Closed (2026-10-12, Phase 41 triage)

Closed: already fixed. <what fixed it, with the requirement or phase id and the file or commit>.
```

The four "fixed by" sentences are already written in CONTEXT's closed table. I confirmed the factual claims behind them: `_reconcile_classical_nights` appears now only in test comments (no definition in `solsys_code/*.py`); `allocation_projector.py` has `_mint_fields` and `_span_needs_remint`; `fomo_nb_utils.py` exists; `src/fomo/settings.py` sets a per-process `LocMemCache` and `MD5PasswordHasher` under the test command (lines 198-212); `telescope_runs.py:274` has `@lru_cache(maxsize=4096)`. [VERIFIED: grep and `ls` this session.]

**The move.** `git mv .planning/todos/pending/<f> .planning/todos/completed/<f>`, then append the `## Closed` section. (`gsd_run todo complete <f>` is the alternative; see Alternatives. `--dry-run` previews it.) `git mv` of a pending file followed by an edit keeps rename tracking.

**`## Triage (Phase 41)` section (parked and fix-now files; D-12).** CONTEXT fixes the form `fix now → FIX-NN, Phase 41.1`. Pin one layout so a check can grep it:

```
## Triage (Phase 41)

Disposition: fix now → FIX-03, Phase 41.1
Reason: <the one-line reason from .planning/TRIAGE-v2.5.md>
Decided: 2026-10-12 (Phase 41 triage)
```

For a parked file: `Disposition: park`. Append at the end of the file, after `## Solution`. Do not touch the frontmatter.

### B5. Debug note format

The template is `.claude/gsd-core/templates/DEBUG.md`. Frontmatter: `status`, `trigger` (verbatim user input, immutable), `created`, `updated`. Sections: `## Current Focus` (hypothesis, test, expecting, next_action, bug_class, reasoning_checkpoint, tdd_checkpoint), `## Symptoms` (expected, actual, errors, reproduction, started), `## Eliminated`, `## Evidence` (each entry: timestamp, checked, found, implication), `## Resolution` (root_cause, fix, verification, oracle_type, files_changed). The `status` list in the template is `gathering | investigating | fixing | verifying | awaiting_human_verify | resolved`. [VERIFIED: read the template.]

Precedent for a read-only, no-fix session: `.planning/debug/runbook-bare-form-warning.md` uses `status: diagnosed`, `fix: (not applied -- find_root_cause_only)` and `files_changed: []`, and stays at the top of `.planning/debug/` (the other top-level files `blank-new-event-popup.md`, `local-settings-location-undocumented.md`, `non-staff-edit-popup-hint-test-missing.md` are the same kind; `resolved/` holds 19 closed sessions; `knowledge-base.md` is the debugger's lookup file). Use `status: diagnosed`, and add one extra Resolution key per D-08 output so a check can read it:

```
disposition_cancelled_cadence: park | fix now | drop — <one-line reason>
disposition_failed_aborted_window: ...
disposition_backlog_999_1: ...
```

Slug is the planner's choice (for example `cancelled-cadence-and-expired-record-events`). Keep evidence entries to one or two lines (the template's size rule) and put counts, not request bodies, in them (see Security Domain).

### B6. The seed file (D-15)

`.planning/seeds/SEED-261007-5pe-proposal-centric-model-a-fomo-proposal-record-linking-watche.md` (59 lines). Its frontmatter is `id`, `status: dormant`, `planted`, `planted_during`, `trigger_when`, `scope: medium`, `audit_acknowledged`. Leave all frontmatter alone. The "Upstream context" block was added in commit be11549 (19 inserted lines, no deletions): a heading at line 42, an italic-style intro paragraph at 44 ("Recorded 2026-10-06 from a screenshot of Slack's AI summary ..."), seven bullets at lines 46-53 (`Who`, `The question`, `Upstream's position` with four sub-bullets, `Outcome`), then `### What this means for the seed` at line 55 with three bullets. [VERIFIED: read the file and `git show be11549`.]

What is already there that answers TRIAGE-03: **who** (line 46: "Carrie Holt asked; Joey Chatelain (TOM Toolkit maintainer) answered"); **model/API** (line 48: "there is **no proposal model** in `tom_base`, and none was proposed in the thread", and the LCO sub-bullet saying per-user proposal selection is "**not yet supported**; 'under consideration'"). What is missing: any statement of **when** it ships, and an explicit "no one is driving a proposal model" line. (`grep -c 'Expected release\|driving'` on the file returns 0.)

D-15 adds exactly two bullets. Insert them **immediately after the `**Outcome:**` bullet (line 53) and before the blank line and `### What this means for the seed` (line 55)**:

```
- **Expected release:** none announced; per-user proposal selection on `LCOFacility` is under consideration with no date. (Confirmed 2026-10-12, Phase 41: the developer has no newer Slack content.)
- **Who is driving a proposal model:** no one upstream. Carrie Holt raised the question and Joey Chatelain answered for TOM Toolkit; no proposal model, API or issue was proposed.
```

The exact wording is the planner's, but D-15 quotes "Expected release: none announced; per-user proposal selection on `LCOFacility` is under consideration with no date" so keep that sentence byte-for-byte. Insert-only: no existing line changes, no deletion (check V6 diffs for removed lines). Do not change `status: dormant`. TRIAGE-03 is satisfied with no code change.

### B7. Commit hygiene for this phase

`git status --porcelain` at the start of this session showed four untracked entries: `.planning/agent-history.json`, `.planning/phases/39.1-test-suite-speed-up/.gitkeep`, `proposal_KEY2026B-004.json`, `reqgroup_2682493.json`. Neither JSON file is gitignored (`git check-ignore -v` printed nothing), so `git add -A` or `git add .` would stage a 3.2 MB portal listing. Stage explicit paths only. The 41.1 `.gitkeep` that `phase insert` creates can be staged by path (39.1's was never committed, which is harmless but untidy). [VERIFIED: `git status --porcelain`, `git check-ignore -v`, `ls -la`.]

## C. Scope of the D-08 Read-Only Investigation

This section scopes the work. It gives the evidence locations, the code paths and tested queries. The counts shown are only proof that each query runs; they are not findings, and the dispositions are the investigation's to write (and the developer's to approve).

**Tooling note.** Serena's symbolic tools are not available in this research session (no such tools were provided), so the code was read with `grep`/`Read`. The investigation can use Serena's `find_symbol` on the names below if it is available there.

### C1. Terms the investigation must keep apart

- **Request state** is what the record stores in `ObservationRecord.status`: `PENDING`, `COMPLETED`, `WINDOW_EXPIRED`, `CANCELED`, `FAILURE_LIMIT_REACHED`, `NOT_ATTEMPTED`. LCO's failed set is exactly `['WINDOW_EXPIRED', 'CANCELED', 'FAILURE_LIMIT_REACHED', 'NOT_ATTEMPTED']` [VERIFIED: tom_observations `facilities/ocs.py:119` in the dev venv, tomtoolkit 3.1.0].
- **Block state** is a property of one scheduled block on the portal (`/api/requests/{id}/observations/`): `PENDING`, `IN_PROGRESS`, `NOT_ATTEMPTED`, `COMPLETED`, `ABORTED`, `FAILED`, `CANCELED`. FOMO does not store block states or `time_completed`; it stores only the chosen block's start and end in `scheduled_start`/`scheduled_end` [VERIFIED: `observation_blocks.py` docstring and `BlockState`]. "FAILED" in D-08 therefore means two different things: the request states `FAILURE_LIMIT_REACHED`/`NOT_ATTEMPTED` (marker `[F]`) or a block that failed after taking data (which the record stores as a window `[X]` or other state). The note must say which it means each time.
- **Markers** (`status_vocabulary.py:123-128`, verbatim):

```
FAILURE_MARKER_BY_STATUS: dict[str, str] = {
    OCSState.WINDOW_EXPIRED: MARKER[DisplayState.WINDOW_EXPIRED],
    OCSState.CANCELED: MARKER[DisplayState.CANCELLED],
    OCSState.FAILURE_LIMIT_REACHED: MARKER[DisplayState.FAILED],
    OCSState.NOT_ATTEMPTED: MARKER[DisplayState.FAILED],
}
```

with `MARKER` giving `WINDOW_EXPIRED: '[X]'`, `CANCELLED: '[C]'`, `FAILED: '[F]'` (`status_vocabulary.py:60-69`). **CANCELED records get `[C]`, not `[X]`.** CONTEXT D-07 says the projector "mints an `[X]` event over each request's original window" for a cancelled cadence; that is a slip. The dev database agrees: 75 `[C]` titles for 75 CANCELED records (query Q1 below). Tell the investigator and write `[C]` in the new todo. [VERIFIED: read the file; ran the query.]

### C2. Code paths that decide the outcome

| Symbol | File:lines | What it does that matters here |
|--------|------------|--------------------------------|
| `stage_for(record, facility)` | `solsys_code/observation_projector.py:136-166` | Half-set times gives `'inconsistent'`. Then `if record.status in failed:` (line 162) returns `'terminal-negative'` **without looking at `has_block`**. Then `observed` or `completed-no-block`; else `placed`/`queued` by `has_block`. `has_block` is computed (line 159) but unused on the failed branch. |
| `event_fields_for(record, facility)` | `observation_projector.py:275-345` (call at line 318) | For every stage except `'inconsistent'`, `start_time, end_time = record_time_window(record)`. The stage is not passed to it. |
| `record_time_window(record)` | `solsys_code/calendar_utils.py:564-610` | If both `scheduled_start` and `scheduled_end` are None, the span is `parameters['start']`/`['end']` (the original request window). If both are set, it is the stored block. Half-set raises. The record's status plays no part. |
| `telescope_token(record, stage, instrument)` | `observation_projector.py:199-223` | Only stages `observed` and `completed-no-block` read the stored `observed_site`/`observed_telescope`; every other stage, including `terminal-negative`, uses the coarse aperture label (`1m0`, `2m0`). |
| `title_for(...)` | `observation_projector.py:226-245` | A failure marker (`_failure_marker`) wins over a stage marker: CANCELED `[C]`, WINDOW_EXPIRED `[X]`, FAILURE_LIMIT_REACHED and NOT_ATTEMPTED `[F]`. |
| `select_schedule_block(blocks, request_finished=...)` | `solsys_code/observation_blocks.py` (the function and its docstring) | Decides what `scheduled_start`/`scheduled_end` a record gets on FOMO's own paths. COMPLETED first; **CANCELED and NOT_ATTEMPTED blocks never give times**; FAILED counts only if `_block_took_data` (some `configuration_statuses[].summary.time_completed` above 0). While the request can still run: last PENDING block, else the started tier (ABORTED, IN_PROGRESS, FAILED-with-data). Once finished (any of the five terminal states): started tier first, **then a leftover PENDING block (A-33, 37.1-15)**. This is the "A-33 conflict" in D-08: a WINDOW_EXPIRED request whose only timed block is a leftover PENDING one keeps that block's times. |
| `is_request_finished(state, facility)` | `observation_blocks.py` | True for the facility's terminal states (COMPLETED, WINDOW_EXPIRED, CANCELED, FAILURE_LIMIT_REACHED, NOT_ATTEMPTED). |
| `resolve_placement_block(observation_id, facility, *, request_finished, stored_start)` | `calendar_utils.py:293-390` | One portal GET of `/api/requests/{id}/observations/`; returns the block whose start equals the stored start, else the rule's pick. Used by `resolve_observed_site()` for completed records only, so it never runs for cancelled or expired ones. |
| TOM's own routes (Cancel button, REST cancel, `updatestatus`) | docstring of `observation_blocks.py` | These use TOM's rule (first COMPLETED, else last PENDING, else no times), not FOMO's, so a record cancelled through TOM can keep a pending block's times. |

[VERIFIED: read `stage_for`, `event_fields_for`, `telescope_token`, `title_for`, `record_time_window`, `resolve_placement_block`, and all of `observation_blocks.py` this session.]

### C3. Which evidence can and cannot show what

| Source | Can show | Cannot show |
|--------|----------|-------------|
| Dev database `src/fomo_db.sqlite3` (gitignored, last modified Oct 10 00:16, 1,679,360 bytes, `sha256 69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3`) | Per record: `status`, `scheduled_start`/`scheduled_end` (null or set), `parameters` (`start`, `end`, `proposal`, `instrument_type`, plus `observed_*` on completed ones), the linked `CalendarEvent` title/start/end through `solsys_code_calendareventmeta.observation_record_id`, group membership through `tom_observations_observationgroup_observation_records`. | Block states, `time_completed`, whether a stored block time is a leftover PENDING block or a block that took data. It is a snapshot: it lags the portal. |
| `proposal_KEY2026B-004.json` (untracked, 3,183,296 bytes) | The full group/request listing for `KEY2026B-004` as of 2026-10-12: 38 groups, 446 requests, each with `state`, one `window` (`start`/`end`), `location` (`telescope_class`, sometimes `site`), `duration`. It is **newer than the database**. | Any observation block (no `observations` key anywhere); what was actually observed. |
| `reqgroup_2682493.json` (untracked, 185,629 bytes) | A **submission-time snapshot** of group `2682493` (`11P_1M0-cad-20260903-1004_dither`, created 2026-09-03T18:11Z): 28 requests, all `PENDING`, windows 8.5 to 17 h. Its request ids and windows are identical to the same group in the listing, which now reads 14 COMPLETED and 14 WINDOW_EXPIRED. So it is the "before" picture: what the original windows were. | Outcomes, blocks, any state change. |
| Live portal GET `/api/requests/{id}/observations/` | Block states and `time_completed` for a named request. | Not in the repo; needs `LCO_API_KEY` (read in `settings.py` fold at line 455) and network; one call is about 1.3 s. This is the only way to tell "took some data" from "leftover pending block" for a WINDOW_EXPIRED record. Whether it is allowed under D-08's "read-only queries" is Open Question 1. |

[VERIFIED: ran the JSON and SQLite inspections below; sizes and mtime from `ls -la`; hash from `sha256sum`.]

Cross-check of listing against database, run this session: all 446 `KEY2026B-004` request ids are in the database; states agree for 413; 33 differ because the database is older (22 listing-COMPLETED and 11 listing-WINDOW_EXPIRED still read PENDING in the database). The listing's 74 CANCELED are all in the database as CANCELED; the database has a 75th CANCELED record belonging to a different proposal (`LCO2026A-003`, observation id `4229878`). Database proposals: `KEY2026B-004` 446, `LCO2026A-003` 11, `LTP2025A-004` 2. [VERIFIED: ran it.] CONTEXT D-06's counts (38 groups, 446 requests; 194 COMPLETED, 114 PENDING, 74 CANCELED, 63 WINDOW_EXPIRED, 1 FAILURE_LIMIT_REACHED; the listed request keys) all reproduce. [VERIFIED: ran it.]

### C4. How to open the developer database read-only

Never copy it with a byte copy, never run `migrate`, never import Django or `solsys_code` (the import chain runs `fomo_furnish_spiceypy()` and may download about 1.6 GB of kernels, and the Django settings point at this file). Use the standard library with a read-only URI and a second guard:

```python
import sqlite3
con = sqlite3.connect('file:/home/tlister/git/fomo_devel/src/fomo_db.sqlite3?mode=ro', uri=True)
con.execute('PRAGMA query_only = ON')
```

Run it as `python3 -I script.py` from a directory that is not the repo root, with the script kept outside the evidence directory. A write attempt fails with `OperationalError: attempt to write a readonly database` (confirmed this session by trying `create table`). The database is in `journal_mode=delete`, so there is no `-wal`/`-shm` file to create. The file's size and modification time did not change after my runs; `sha256sum` before and after is the proof to record in the debug note (check V7). With the CLI use `sqlite3 -readonly file:...?mode=ro` (not tested here). [VERIFIED: ran the Python form, including the refused write and `ls -la` before and after.]

### C5. Tested read-only queries, by population

Table and column names were read from the database this session: `tom_observations_observationrecord` (`id, facility, parameters, observation_id, status, created, modified, scheduled_end, scheduled_start, user_id, target_id`), `tom_calendar_calendarevent` (`id, title, description, start_time, end_time, url, ..., proposal, telescope, user, instrument`), `solsys_code_calendareventmeta` (`event_id, is_verified, run_id, confirmed_at, confirmed_by_id, observation_group_id, observation_record_id, minted_sub_night_window`), `tom_observations_observationgroup(_observation_records)`. [VERIFIED: `PRAGMA table_info`.]

**Q1: the four populations side by side (record count, event count, with and without a stored block).**

```sql
select r.status, r.scheduled_start is not null as has_block,
       count(distinct r.id) as records, count(m.event_id) as events
from tom_observations_observationrecord r
left join solsys_code_calendareventmeta m on m.observation_record_id = r.id
where r.facility in ('LCO','SOAR') group by 1,2 order by 1,2
```

Output observed (confirms the query works): `CANCELED 0 → 75 records, 75 events`; `FAILURE_LIMIT_REACHED 0 → 1, 1`; `WINDOW_EXPIRED 0 → 56, 56`; `WINDOW_EXPIRED 1 → 4, 4`; `COMPLETED 1 → 176, 176`; `PENDING 0 → 95` and `PENDING 1 → 52`. Every failure-state record has an event (the "no event" count is 0).

**Q2: cancelled cadences never placed — events per day and per group.**

```sql
select substr(e.start_time,1,10) as day, count(*) from tom_observations_observationrecord r
join solsys_code_calendareventmeta m on m.observation_record_id=r.id
join tom_calendar_calendarevent e on e.id=m.event_id
where r.status='CANCELED' and r.scheduled_start is null group by 1 order by 2 desc;

select g.id, g.name, count(*) from tom_observations_observationgroup g
join tom_observations_observationgroup_observation_records gr on gr.observationgroup_id=g.id
join tom_observations_observationrecord r on r.id=gr.observationrecord_id
where r.status='CANCELED' group by 1,2 order by 3 desc;
```

Observed: 11 events on each of 2026-10-08, -09, -10; 8 on -07; 4 on -11. Groups: `10P_1M0-cad-20261007-1011 (2710405)` 39 records, `11P_1M0-cad-20261007-1108 (2710035)` 29, `259P_1M0-cad-20260812-0823 (2645240)` 4 (the other 3 CANCELED records are single-request groups, one of them the other-proposal record).

**Q3: is the event span the original request window?** (compares each event's start to the request's stored `parameters.start`)

```sql
select r.status, r.scheduled_start is null as no_block, count(*) as events,
  sum(substr(e.start_time,1,19) =
      replace(replace(substr(json_extract(r.parameters,'$.start'),1,19),'T',' '),'Z','')) as starts_at_request_start
from tom_observations_observationrecord r
join solsys_code_calendareventmeta m on m.observation_record_id=r.id
join tom_calendar_calendarevent e on e.id=m.event_id
where r.status in ('CANCELED','WINDOW_EXPIRED','FAILURE_LIMIT_REACHED') group by 1,2
```

Observed: CANCELED/no block 75 of 75; FAILURE_LIMIT_REACHED/no block 1 of 1; WINDOW_EXPIRED/no block 56 of 56; WINDOW_EXPIRED/with block 4 events, 0 start at the request start. Event length for CANCELED records runs from 0.25 h to 48 h.

**Q4: WINDOW_EXPIRED records that kept stored times (the "took some data, or a leftover pending block" population).**

```sql
select r.id, r.observation_id, r.scheduled_start, r.scheduled_end,
       json_extract(r.parameters,'$.start'), json_extract(r.parameters,'$.end'), e.title
from tom_observations_observationrecord r
join solsys_code_calendareventmeta m on m.observation_record_id=r.id
join tom_calendar_calendarevent e on e.id=m.event_id
where r.status='WINDOW_EXPIRED' and r.scheduled_start is not null
```

Observed 4 rows: three `[X] 2m0 Didymos COJ 2026 Field #nn` (records 48, 51, 54; stored times about 5 to 6 h long inside a 24 h request window) and record 104 `[X] 1m0 10P` (observation id 4378041, stored 16:31:14 to 16:44:36 inside a 17 h window). The database cannot say whether record 104's times are a block that took data or an A-33 leftover PENDING block; a portal GET could.

**Q5: WINDOW_EXPIRED records never scheduled — events per day.**

```sql
select substr(e.start_time,1,10) d, count(*) from tom_observations_observationrecord r
join solsys_code_calendareventmeta m on m.observation_record_id=r.id
join tom_calendar_calendarevent e on e.id=m.event_id
where r.status='WINDOW_EXPIRED' and r.scheduled_start is null group by 1 order by 2 desc
```

Observed top days: 2026-10-02 (7), 10-09 (5), 10-08 (4), 10-03 (3).

**Q6: the FAILURE_LIMIT_REACHED record.**

```sql
select r.id, r.observation_id, json_extract(r.parameters,'$.proposal'), e.title, e.start_time, e.end_time
from tom_observations_observationrecord r join solsys_code_calendareventmeta m on m.observation_record_id=r.id
join tom_calendar_calendarevent e on e.id=m.event_id where r.status='FAILURE_LIMIT_REACHED'
```

Observed: record 189, observation id 4318989, `[F] 1m0 10P`, 2026-08-02 14:55 to 2026-08-03 07:55 (a 17 h span, no stored block). The listing JSON also shows one FAILURE_LIMIT_REACHED request. Block data for it is only on the portal.

**Listing-file queries (run with `python3 -I`; the file is read-only data, parsed with `json.load`).** Per group: id, state, request-state counts, first and last window start, window length range. Per request state: window length minimum/median/maximum. Run this session, the CANCELED requests have a median window of 0.25 h (15 minutes), 29 distinct UTC days carry exactly one cancelled request and three days carry 11; group `2710405` (`10P_1M0-cad-20261007-1011`, state CANCELED, 39 requests of 15 minutes each over 2026-10-07 to -11) and `2710035` (29 CANCELED requests, windows 8.5 to 17 h, 2026-10-07 to 2026-11-06) are the two big cancelled cadences; `2706487` (`10P_1M0-cad-20261002-1003`, WINDOW_EXPIRED, 9 requests of 15 minutes) is the clearest never-scheduled expired cadence. Per-request `location` is `{"telescope_class": "1m0"}` or `{"site": "lsc", "telescope_class": "1m0"}`.

**Terms the investigation must settle (the actual work, not done here):** how many events a cancelled cadence of N short-window requests should leave; whether the "A failed or aborted record keeps its last scheduled window" todo's premise still holds after Phase 37.1's `select_schedule_block` (Q3/Q4 suggest stored block times already feed the span whenever they exist; the todo's remaining case is a record with no stored times); whether the A-33 leftover-pending rule should stay; what "took some data" can be evidenced by; and what `[o]` would mean against those populations. Dispositions go in the debug note's Resolution block, then through the developer checkpoint, then into the triage note.

## Architecture Patterns

### System flow (what the plans produce, in order)

```
Wave 1 (parallel)                                   Checkpoint              Wave 2                     Wave 3
-----------------                                   ----------              ------                     ------
D-08 investigation ──> debug note (3 dispositions)
        └──> new D-07 todo (pending/)  ───────────> developer approves ──> TRIAGE-v2.5.md  ─────────> REQUIREMENTS FIX-NN + traceability
Close 4 todos (git mv + ## Closed)  ─────────────────────────────────────>   (all 21 rows + 999.1)     phase insert 41 → 41.1 + hand finish
Park 2 todos (## Triage (Phase 41))  ────────────────────────────────────>   fix-now ## Triage         999.1 Backlog move (by disposition)
Seed: two lines (D-15)  ─────────────────────────────────────────────────>   sections (13 + D-08)       STATE.md roadmap-evolution line
                                                                                                       final validation script (V1-V11)
```

D-08 only requires the investigation to precede the triage note, the FIX requirements and the 41.1 insertion; the closes, parks and seed edit do not depend on it, so they may run beside it. The closes and parks can be written before the triage note because their dispositions are locked.

### Pattern 1: one table row per item, fixed layout
**What:** the triage note is a single table (or one table per group) whose rows have the form `| <todo file name or "Phase 999.1"> | <disposition> | <FIX-NN or —> | <one-line reason> |`. The disposition cell is exactly one of `fix now`, `park`, `drop`, `closed: already fixed`. A file name appears in exactly one row.
**When:** always. It is what makes V1 a `grep`. The note must also state D-03's one-phase decision in plain words and list the new D-07 todo and 999.1 as rows.

### Pattern 2: finish an inserted phase by hand, then validate with the roadmap verbs
**What:** run the insert verb once, then overwrite its placeholder block, then add the four non-written places (bullet, progress row, execution order, coverage line), then `roadmap get-phase 41.1` and `roadmap validate`. Precedent: Phase 39.1 (commits `5243172`, `53bf87f`).

### Anti-Patterns to Avoid
- **Writing dispositions for the D-08 items before the debug note exists.** CONTEXT locks the order.
- **Running `phase insert` twice.** The second run allocates 41.2 (it takes the highest existing decimal and adds one, `phase.cjs:1576`). If it happens, `gsd_run phase remove 41.2` is the repair; check `phase next-decimal 41` first so it never does.
- **Putting an approved disposition in the debug note and leaving it out of the todo's own file.** D-12 wants every fix-now and parked file to carry the section.
- **Editing any file outside `.planning/`.** The phase's no-code-change claim is checked by V7.

## Don't Hand-Roll

| Problem | Don't build | Use instead | Why |
|---------|-------------|-------------|-----|
| Allocating the number 41.1, creating its directory, and writing the ROADMAP detail section | Hand-typed directory and heading | `gsd_run phase insert 41 "<name>"` | The verb scans disk, ROADMAP and sibling worktrees for used decimals and puts the section in the right place; then finish by hand. |
| The roadmap-evolution line in STATE.md | Hand edit of STATE.md | `gsd_run query state.add-roadmap-evolution ...` | Creates the subsection if missing and drops duplicate entries. |
| Checking ROADMAP structure after the edit | Own regexes | `gsd_run roadmap get-phase 41.1` and `gsd_run roadmap validate` | Same parser the other workflows use. |
| Counting pending todos | `ls | wc -l` | `gsd_run list-todos --raw` | Same count the workflows read. |
| Reading the JSON evidence | `grep`/`sed` on a 3 MB file | `python3 -I` with `json.load` | Exact counts, no quoting accidents. |
| Reading the dev database | Copying the file, or opening it through Django | stdlib `sqlite3` with `mode=ro` plus `PRAGMA query_only` | A byte copy of a live SQLite file is not a consistent snapshot, and Django would load the heavy modules and could write. |
| Adding requirements | A script that rewrites REQUIREMENTS.md | A reviewed hand edit | No verb exists; the file has hand-maintained totals that a script would not keep honest. |

**Key insight:** every artifact this phase produces already has a precedent file to copy the layout from (39.1's roadmap entry, SPEED's requirements, 7a5589b's closes, `runbook-bare-form-warning.md`'s debug note). Copy the layout, change the content.

## Runtime State Inventory

Not a rename/refactor/migration phase. Omitted, with one note: the only runtime state the phase must leave alone is `src/fomo_db.sqlite3`, which is gitignored; git cannot see it change, so the checksum in V7 is the only guard.

## Common Pitfalls

### Pitfall 1: `phase insert` is not idempotent
**What goes wrong:** a retry after a timeout or a replay creates `41.2-triage-fixes` and a second ROADMAP section.
**Why:** the next decimal is the highest one found in `.planning/phases`, the roadmap headings and sibling worktrees, plus one (`phase.cjs:1576`).
**How to avoid:** run `gsd_run phase next-decimal 41` first and only insert if `existing` is `[]`; after the insert confirm `ls -d .planning/phases/41.*` shows exactly one directory.
**Warning signs:** `ls .planning/phases | grep '^41\.'` shows two entries.

### Pitfall 2: placeholders left in ROADMAP.md
**What goes wrong:** `**Goal:** [Urgent work - to be planned]` and `**Requirements**: TBD` ship, and `/gsd-plan-phase 41.1` plans against nothing.
**How to avoid:** V5 fails if either string is still in the 41.1 section.

### Pitfall 3: `state.patch` moves STATE.md's current phase
**What goes wrong:** following the insert workflow to the letter sets `Current Phase` to 41.1 while Phase 41 is still open.
**How to avoid:** run only `state.add-roadmap-evolution`.

### Pitfall 4: staging the evidence files
**What goes wrong:** `git add -A`/`git add .` stages the two JSON files (portal data with submitter and request details), `.planning/agent-history.json` and the 39.1 `.gitkeep`.
**How to avoid:** `git add` named paths only; V7 checks the evidence files are untracked and absent from every commit since the base.

### Pitfall 5: the commit helper and the default node
**What goes wrong:** `gsd_run query commit` times out at 30 s on the `django-test` hook and leaves pre-commit's stash unapplied; the default `node` (v14) crashes gsd-tools.
**How to avoid:** plain `git commit` with `SKIP=django-test` for `.planning`-only changes; the v24 `gsd_run` function below.

### Pitfall 6: the database is older than the listing
**What goes wrong:** counts taken from the database for "how many are still PENDING / expired" disagree with the portal (33 requests differ today), and the investigation reports stale numbers as current.
**How to avoid:** use the listing JSON for request states and windows and the database for FOMO-computed fields (stored block, event title and span); say in the debug note which source each number came from and the dates (listing 2026-10-12, database file dated 2026-10-10).

### Pitfall 7: mixing request states and block states
**What goes wrong:** "FAILED" or "aborted" is read as a request state, so a query on `status = 'FAILED'` returns nothing. The record has no such status (Q1 shows none).
**How to avoid:** C1 above; the debug note's glossary should repeat it.

### Pitfall 8: `[X]` versus `[C]` in the new todo
**What goes wrong:** the D-07 todo repeats CONTEXT's `[X]` and sends the next planner looking for the wrong marker.
**How to avoid:** write `[C]` and cite `status_vocabulary.py:123-128`.

### Pitfall 9: FIX numbering and D-08 timing
**What goes wrong:** FIX-14 onward are reserved before D-08 is done, or the 13 are renumbered after the fact, breaking citations already written into todo files.
**How to avoid:** FIX-01..13 follow CONTEXT's table order and are fixed; D-08 outcomes append.

### Pitfall 10: `.gitignore` is outside `.planning/`
**What goes wrong:** adding the JSON files to `.gitignore` to protect them breaks V7's no-change-outside-`.planning` claim and is a repo-wide change the developer did not ask for.
**How to avoid:** do not. If the developer wants protection, `.git/info/exclude` is local and not a tracked file (Open Question 3).

## Code Examples

### gsd-tools call (the only form to use)
```bash
gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }
gsd_run list-todos --raw                  # pending count
gsd_run phase next-decimal 41             # {"found": true, "base_phase": "41", "next": "41.1", "existing": []}
gsd_run roadmap get-phase 41.1            # {"found": false} until the insert, then the section
gsd_run roadmap validate                  # {"warnings": []}
```
Source: ran each verb this session. [VERIFIED]

### Roadmap checklist bullet and progress row (finish the insert by hand)
```
- [ ] **Phase 41.1: Triage Fixes (INSERTED)** - <one sentence: what the fix-now items change, FIX-01..NN, scope in .planning/TRIAGE-v2.5.md>

| 41.1. Triage Fixes (INSERTED) | v2.5 | 0/TBD | Not started | - |
```
Same field style as ROADMAP.md lines 148 and 476. [VERIFIED: read both lines]

### Triage note row (pinned layout)
```
| `2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md` | fix now | FIX-03 | `help_text` plus runbook sentence plus a non-blocking warning (CR-01 forbids a validation error). |
| `2026-09-01-add-ttl-cache-to-attribution-banner-count.md` | park | — | Performance only: 23 ms and 64 queries per load today; revisit on real traffic. |
| Phase 999.1 | <set by D-08> | <FIX-NN or —> | ... |
```

### Read the listing JSON (counts per request state and window length)
```python
# python3 -I stats.py /home/tlister/git/fomo_devel/proposal_KEY2026B-004.json   (script kept outside the repo)
import json, sys, collections
from datetime import datetime
def p(s): return datetime.fromisoformat(s.replace('Z', '+00:00'))
d = json.load(open(sys.argv[1]))
states = collections.Counter(r['state'] for g in d['results'] for r in g['requests'])
hours = collections.defaultdict(list)
for g in d['results']:
    for r in g['requests']:
        w = r['windows'][0]
        hours[r['state']].append((p(w['end']) - p(w['start'])).total_seconds() / 3600)
print(dict(states))
```
Output this session: `{'WINDOW_EXPIRED': 63, 'COMPLETED': 194, 'PENDING': 114, 'CANCELED': 74, 'FAILURE_LIMIT_REACHED': 1}`. [VERIFIED]

## State of the Art

Not applicable (no library or framework choice). One relevant standing fact: TOM Toolkit 3.1.0 has no public method to list a proposal's request groups (CONTEXT D-06 and "Integration Points"); that is the upstream issue CONTEXT defers, and the seed's upstream context is unchanged by it.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | `gsd_run query phase.insert` behaves exactly like `gsd_run phase insert` (both reach `cmdPhaseInsert`). I read the CLI path and saw both no-argument forms fail with the same message; I did not read the `query` handler. | B1 | Low. The executor can use the plain `phase insert` form shown, which I did read. |
| A2 | The 41.1 name "Triage Fixes" and its slug are the planner's choice; CONTEXT does not fix them. | B1 | Low. Cosmetic; changes the directory name only. |
| A3 | Read-only portal GETs of `/api/requests/{id}/observations/` for a handful of request ids fall inside D-08's "read-only queries". CONTEXT lists the database and the two JSON files as evidence and does not mention the portal. | C3, Open Question 1 | Medium. If not allowed, "took some data" stays unevidenced offline and the 999.1 disposition rests on stored times alone. |
| A4 | The pinned layouts (triage table row format, `Disposition:` line, `disposition_*` Resolution keys, the two seed bullets' wording) are my recommendation so the checks can be `grep`s; CONTEXT leaves layout to Claude's discretion. | B4, B5, B6, Pattern 1 | Low. If the planner picks other wording, the V-commands change with it. |
| A5 | `sqlite3 -readonly` CLI form works as written; I tested only the Python `mode=ro` form. | C4 | Low. Use the Python form. |
| A6 | The `git mv` route and the `todo complete` route are interchangeable for `list-todos` counting. I ran `list-todos` only before any move. | B4 | Low. Both remove the file from `pending/`. |

## Open Questions (RESOLVED)

All five were settled at planning (2026-10-12), Q1 and Q2 by the developer's decisions of that date; each resolution names the plan and task that implements it.

1. **May the D-08 investigation make a few read-only portal GETs?**
   - Known: block states and `time_completed` exist only on the portal; the database and both JSON files lack them; `FomoLCOFacility` builds the headers from `LCO_API_KEY`, and the cost is about 1.3 s per call.
   - Unclear: whether "read-only queries" covers this, and whether a Django-free way to send the request is wanted (a plain `requests.get` with the token from the environment avoids importing the app).
   - Recommendation: ask in the plan as a developer checkpoint; bound it to the five records Q4/Q6 name (records 48, 51, 54, 104, 189) and record only block states and whether `time_completed` is above zero, never the response body or the token.
   **RESOLVED -- allowed, bounded (developer decision 2026-10-12).** Read-only GETs of `/api/requests/{id}/observations/` and `/api/requests/{id}` only, for the request ids of records 48, 51, 54, 104 and 189, at most 10 in total; the token is never printed, logged, passed in argv or an environment variable, or written to any file. Settled before execution, so no separate checkpoint asks it. Implemented by **41-02 Task 1** (tracer, record 104) and **Task 2** (the other four records) through the Django-free scratch script `portal_blocks.py` (one `urlopen(` call site with `method='GET'`, `ALLOWED_RECORDS = (48, 51, 54, 104, 189)`, token read from `src/fomo/local_settings.py` with `ast`, since it is not in the environment; 41-02's "How the LCO API token is obtained" section); the debug note's `portal_gets:` line plus V7/V8 enforce the bound. This also settles assumption A3.
2. **Does the developer approve the D-08 dispositions before they enter the triage note?**
   - Known: D-01..D-05 are the developer's; D-08 says the debug session produces a disposition and reason per item; it is not stated who confirms.
   - Recommendation: one `checkpoint:human-verify` task between the investigation and the triage note.
   **RESOLVED -- yes, a blocking checkpoint (developer decision 2026-10-12).** **41-02 Task 3** is a `checkpoint:decision` with `gate="blocking-human"` (a decision rather than human-verify, because the developer chooses approve or amend), placed after the debug note and the D-07 todo are committed and before anything cites the dispositions; 41-02 is `autonomous: false`. **41-04** (wave 3, its precondition requires the saved reply) records the approved values; 41-05 inserts 41.1 only after the approval.
3. **Protect the evidence JSON files from accidental staging?**
   - Known: they are not ignored. `.gitignore` is outside `.planning/`.
   - Recommendation: do nothing in the repo; the plans stage named paths, and V7 catches a slip. Mention `.git/info/exclude` as an optional local step.
   **RESOLVED -- recommendation adopted; no repo change.** `.gitignore` stays untouched (41-01's must-not list forbids changing it or anything outside `.planning/`). Every commit in every plan stages named paths only, and V7 (written by **41-01 Task 1** in `41-check.sh`, run after every task) fails if either JSON file is tracked or in any commit (threat T-41-01). `.git/info/exclude` remains an optional local step for the developer; no plan performs it.
4. **Which severity for the D-07 todo?** The workflow normally asks. Recommend the debug note's conclusion decides it, and the todo is written after the investigation (or amended).
   **RESOLVED -- the debug note decides.** **41-02 Task 2** writes the D-07 todo after the investigation, with `severity:` (cosmetic, minor or major) set from the debug note's conclusion; its `<verify>` accepts only those three values.
5. **If D-08 marks 999.1 fix now, which marker?** D-09 prefers `[o]`; the legend, `LABEL`, ring buckets and runbook marker table all change in 41.1. That is 41.1's discuss/plan, not this phase's.
   **RESOLVED -- `[o]`, locked by D-09; the code and doc changes belong to 41.1.** Phase 41 only records the preference: **41-02 Task 3** shows it to the developer when 999.1 is fix now, and **41-05 Task 1** and **Task 2** carry it into the 41.1 scope note and 999.1's FIX line when the Backlog entry moves into 41.1. The legend, `LABEL`, ring buckets and runbook marker table are left to 41.1's own discuss and plan. (The related naming question, assumption A2, is also settled: 41-05 names the inserted phase "Triage Fixes".)

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|-------------|-----------|---------|----------|
| Node v24 (absolute path) | gsd-tools verbs | yes | v24.21.0 | none needed (default `node` is v14.21.3 and must not be used) |
| gsd-tools `phase insert`, `roadmap`, `state.add-roadmap-evolution`, `list-todos` | B1, validation | yes | gsd-core in `.claude/gsd-core` | hand edit (not recommended) |
| Python 3.11 (`python3 -I`, stdlib) | JSON and SQLite reads, validation | yes | 3.11.13 | none needed |
| `sqlite3` CLI | optional | yes | `/usr/bin/sqlite3` | Python `sqlite3` module |
| git, pre-commit | commits | yes | pre-commit in `devel_fomo311_venv` | none |
| Dev database `src/fomo_db.sqlite3` | D-08 queries | yes, 1,679,360 bytes | dated Oct 10 00:16 | the listing JSON (request states only) |
| `proposal_KEY2026B-004.json`, `reqgroup_2682493.json` | D-08 evidence | yes, untracked | dated Oct 12 and Sep 3 | none |
| Portal access and `LCO_API_KEY` | optional block-state GETs | not tested | not checked | skip; record "not evidenced offline" |

**Missing dependencies with no fallback:** none.
**Missing with fallback:** live portal access (untested, optional).

## Validation Architecture

`workflow.nyquist_validation` is `true` in `.planning/config.json`, so this section is required. This phase changes no code, so its checks are deterministic scripts over files and git state. `python manage.py test` is deliberately not part of it.

### Test Framework
| Property | Value |
|----------|-------|
| Framework | bash + `python3 -I` (stdlib) + `gsd_run` verbs; no pytest (CLAUDE.md forbids reintroducing it) |
| Config file | none; one script, `.planning/phases/41-todo-triage-seed-notes/41-check.sh`, written in Wave 0 |
| Quick run command | `bash .planning/phases/41-todo-triage-seed-notes/41-check.sh <V-number>` for one check |
| Full suite command | `bash .planning/phases/41-todo-triage-seed-notes/41-check.sh all` (about 2 s; no Django) |

Common header for the script (all checks assume it):

```bash
cd /home/tlister/git/fomo_devel
BASE=3c018d5            # HEAD when this research ran (docs(state): record phase 41 context session); re-pin to the commit before Phase 41's first plan commit
P=.planning/todos/pending; C=.planning/todos/completed; T=.planning/TRIAGE-v2.5.md
S=.planning/seeds/SEED-261007-5pe-proposal-centric-model-a-fomo-proposal-record-linking-watche.md
gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }
ALL=$( (git ls-tree --name-only $BASE $P/ | xargs -n1 basename; ls $P) | sort -u )   # 20 baseline + any new todo
```

### Phase Requirements → Test Map

| Check | Behavior | Requirement | Command | Failure signal |
|-------|----------|-------------|---------|----------------|
| V1 | Every todo (baseline 20 plus the D-07 file) has exactly one row in the triage note with a valid disposition cell, and Phase 999.1 has one | TRIAGE-01 | `for f in $ALL; do n=$(grep -F "$f" $T \| grep -cE '\\| *(fix now\|park\|drop\|closed: already fixed) *\\|'); [ "$n" = 1 ] \|\| echo "FAIL V1 $f rows=$n"; done; grep -E 'Phase 999\\.1' $T \| grep -cE '\\| *(fix now\|park\|drop) *\\|'` (last number must be 1) | any `FAIL V1 <file> rows=N` line (N = 0 missing or 2 duplicated); `grep: .planning/TRIAGE-v2.5.md: No such file` before Wave 2 |
| V2 | Closed and dropped files are in `completed/`, absent from `pending/`, and carry `## Closed (` | TRIAGE-01 | `for f in $(grep -E '\\| *(drop\|closed: already fixed) *\\|' $T \| grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+\\.md' \| sort -u); do [ -f $C/$f ] && [ ! -e $P/$f ] && grep -q '^## Closed (' $C/$f \|\| echo "FAIL V2 $f"; done` plus expect at least the 4 CONTEXT names | `FAIL V2 <file>` |
| V3 | Every fix-now and parked file is still in `pending/`, has `## Triage (Phase 41)` and a `Disposition:` line; fix-now files name their FIX id | TRIAGE-01, TRIAGE-02 | `grep -E '\\| *(fix now\|park) *\\|' $T \| while read -r row; do f=$(echo "$row" \| grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+\\.md' \| head -1); [ -n "$f" ] \|\| continue; grep -q '^## Triage (Phase 41)$' $P/$f && grep -q '^Disposition: ' $P/$f \|\| echo "FAIL V3 $f"; id=$(echo "$row" \| grep -oE 'FIX-[0-9]+' \| head -1); [ -z "$id" ] \|\| grep -q "$id" $P/$f \|\| echo "FAIL V3 $f missing $id"; done` | `FAIL V3 <file>` or `... missing FIX-NN` |
| V4 | FIX section, one line per fix-now id, matching traceability rows, coverage total raised | TRIAGE-02 | `n=$(grep -oE 'FIX-[0-9]+' $T \| sort -u \| wc -l); a=$(grep -cE '^- \\[[ x]\\] \\*\\*FIX-[0-9]{2}\\*\\*:' .planning/REQUIREMENTS.md); b=$(grep -cE '^\\| FIX-[0-9]{2} \\| Phase 41\\.1 \\| (Pending\|Complete) \\|' .planning/REQUIREMENTS.md); h=$(grep -c '^### Triage fixes (FIX)' .planning/REQUIREMENTS.md); echo "$n $a $b $h"` (expect `N N N 1`); and `grep -E 'v1 requirements: *[0-9]+ total' .planning/REQUIREMENTS.md` equals 27 + N | the four numbers differ, or the last grep still says 27 |
| V5 | Phase 41.1 exists once, finished, and valid | TRIAGE-02 | `gsd_run roadmap get-phase 41.1 \| python3 -I -c 'import sys,json; assert json.load(sys.stdin)["found"]'`; `ls -d .planning/phases/41.1-*/ \| wc -l` (1) and `ls -d .planning/phases/41.2-* 2>/dev/null \| wc -l` (0); `sed -n '/^### Phase 41\\.1:/,/^### Phase 42:/p' .planning/ROADMAP.md > /tmp/s` then every `FIX-NN` from V4 occurs in it, `grep -c 'TRIAGE-v2.5.md'` is at least 1, and `grep -cE 'Urgent work - to be planned\|Requirements\\*\\*: TBD'` is 0; `grep -c '^- \\[ \\] \\*\\*Phase 41\\.1:' .planning/ROADMAP.md` (1); `grep -c '^\| 41\\.1\\. ' .planning/ROADMAP.md` (1); `gsd_run roadmap validate` prints `"warnings": []`; `grep -c 'Phase 41.1' .planning/STATE.md` at least 1 | assertion error / `found: false`; 41.2 present; placeholder text found; a count of 0 or 2 |
| V5b | 999.1 handled to match its disposition | TRIAGE-01 | fix now or drop: `! grep -q '^### Phase 999\\.1' .planning/ROADMAP.md`, and for fix now `sed` section above mentions 999.1; park: the Backlog block still there and `grep -q 'Triage (Phase 41): parked' .planning/ROADMAP.md` | 999.1 block still present after fix now/drop, or missing after park |
| V6 | Seed carries both D-15 lines, insert-only | TRIAGE-03 | `grep -q 'Expected release:' $S && grep -qi 'driving a proposal model' $S`; `git diff -U0 $BASE -- $S \| grep -E '^-[^-]'` must print nothing; `grep -c '^status: dormant' $S` (1) | a grep exits non-zero; any removed line is printed |
| V7 | No file outside `.planning/` changed; evidence files untracked and never committed; dev database untouched | TRIAGE-03, all | `git diff --name-only $BASE \| grep -v '^\\.planning/'`; `git diff --name-only --cached \| grep -v '^\\.planning/'`; `git status --porcelain \| grep '^??' \| grep -vE '\\.planning/\|proposal_KEY2026B-004\\.json\|reqgroup_2682493\\.json'`; `git ls-files proposal_KEY2026B-004.json reqgroup_2682493.json`; `git log --all --oneline -- proposal_KEY2026B-004.json reqgroup_2682493.json`; `git log $BASE..HEAD --name-only --format= \| sort -u \| grep -v '^\\.planning/'`; `sha256sum src/fomo_db.sqlite3` equals `69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3`; `ls src/fomo_db.sqlite3-journal src/fomo_db.sqlite3-wal 2>/dev/null` prints nothing | every command must print nothing (hash line must match); any output is the failure signal |
| V8 | The debug note exists, is a no-fix session, and came before the triage note | TRIAGE-01 (D-08) | `new=$(git status --porcelain .planning/debug \| awk '{print $2}'; git diff --name-only --diff-filter=A $BASE -- .planning/debug)`; for the note: `grep -q '^status: diagnosed' f && grep -q 'files_changed: \\[\\]' f`; `grep -cE '^disposition_(cancelled_cadence\|failed_aborted_window\|backlog_999_1): (fix now\|park\|drop)' f` (3); creation commit time of the note less than or equal to that of `$T` (`git log --diff-filter=A --format=%ct -- <file> \| tail -1`) | missing key, wrong status, count not 3, or the note is newer than the triage note |
| V9 | The three D-08 dispositions in the triage note equal the debug note's | TRIAGE-01 | compare the `disposition_*` values with the three rows (a 6-line python or awk comparison written in Wave 0) | mismatch printed |
| V10 | Pending count is what the triage implies | TRIAGE-01 | `gsd_run list-todos --raw` equals 20 + 1 minus the number of `closed: already fixed` and `drop` rows (17 if D-08 drops nothing) | different number |
| V11 | The triage note states D-03 and the four labels | TRIAGE-01 | `grep -qi 'one phase' $T && grep -q '41\\.1' $T && grep -qi 'closed: already fixed' $T && grep -qE '20 .*(todo\|file)' $T` | any grep fails |

(In the table the pipe character inside commands is written `\|` to survive the markdown table; the script itself uses plain `|`.)

### Sampling Rate
- **Per task commit:** the V-checks for the artifact that task touched (for example the seed task runs V6 and V7).
- **Per wave merge:** all checks that can pass by then. Wave 1: V2 (the 4 closes), V6, V7, V8. Wave 2: V1, V3, V9, V10, V11. Wave 3: V4, V5, V5b.
- **Phase gate:** `41-check.sh all` fully green before `/gsd-verify-work`.

### Wave 0 Gaps
- [ ] `.planning/phases/41-todo-triage-seed-notes/41-check.sh`: V1-V11, started red (most fail until their artifact exists). Records the sha256 baseline for V7.
- [ ] No test framework install; no `conftest`; nothing to add under `solsys_code/tests/`.

*Existing Django test infrastructure is not used: no application behavior changes in this phase.*

## Security Domain

`security_enforcement` is enabled (absent from the "false" case) in config, ASVS level 1. This phase has no network-facing code, so most ASVS categories do not apply.

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|------------------|
| V2 Authentication | no | no code |
| V3 Session Management | no | no code |
| V4 Access Control | no | no code |
| V5 Input Validation | no | the only inputs are repo files and two developer-supplied JSON files, parsed with `json.load`; nothing is executed from them |
| V6 Cryptography | no | none |
| V8 Data Protection | yes | evidence files hold portal data (submitter name, request and configuration details); keep them out of git and out of the notes beyond counts and ids |
| V14 Configuration | yes (light) | do not widen `.gitignore` or any tracked config in this phase |

### Known Threat Patterns for this phase

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Evidence JSON committed by `git add -A` | Information disclosure | Stage named paths; V7 checks `git ls-files` and `git log --all` for both files |
| A write to the dev database (Django ORM, `migrate`, `project_observation_calendar`, the unattended runner, a byte copy) | Tampering | Use only `mode=ro` plus `PRAGMA query_only`; run nothing from `manage.py`; V7 compares the sha256 |
| Portal token or response bodies pasted into the debug note | Information disclosure | Optional portal GETs record only block state and a boolean; never print `LCO_API_KEY` or the body |
| Untrusted JSON read by an interpreter that picks up a planted module | Elevation of privilege | `python3 -I`, script kept in a different directory from the data, paths passed as arguments (the environment rule for downloaded files) |
| Subagent edits a code file while "fixing" what it finds | Tampering | V7's `git diff --name-only | grep -v '^\.planning/'` must print nothing |

## Sources

### Primary (HIGH confidence, read or run this session)
- `.planning/phases/41-todo-triage-seed-notes/41-CONTEXT.md` (decisions D-01..D-15, code check of 2026-10-12)
- `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`, `.planning/config.json`, `CLAUDE.md`
- `.claude/gsd-core/bin/lib/phase.cjs:1528-1708` (`cmdPhaseInsert`), `phase-command-router.cjs:127-137`, `commands.cjs` (`cmdTodoComplete`, `upsertTodoCompletionFields`), `.claude/gsd-core/workflows/insert-phase.md`, `add-todo.md`, `.claude/gsd-core/templates/DEBUG.md`
- gsd-tools verbs run: `phase`, `phase insert` (no args), `phase next-decimal 41`, `query phase.insert` (no args), `query state.add-roadmap-evolution` (no args), `requirements`, `todo`, `roadmap get-phase 41`, `roadmap validate`, `list-todos --raw`, `query init.todos`, `generate-slug`
- `solsys_code/observation_projector.py` (`stage_for`, `event_fields_for`, `telescope_token`, `title_for`), `solsys_code/calendar_utils.py` (`record_time_window`, `resolve_placement_block`), `solsys_code/observation_blocks.py` (whole file), `solsys_code/status_vocabulary.py`, tomtoolkit 3.1.0 `tom_observations/facilities/ocs.py:119`
- `.planning/todos/completed/2026-09-02-retarget-adapt-03-to-soar-and-caveat-phase-33-gemini-outcome.md`; commits 7a5589b, be11549, 38d3f94
- `.planning/debug/runbook-bare-form-warning.md`; the seed file
- `src/fomo_db.sqlite3` (opened read-only), `proposal_KEY2026B-004.json`, `reqgroup_2682493.json` (parsed with `python3 -I`)

### Secondary / Tertiary
- None. No web or library-documentation lookup was needed; the Context7/search seam was not used because no external library is involved.

## Metadata

**Confidence breakdown:**
- Inventory: HIGH. Compared by command against disk, CONTEXT and STATE.
- Mechanics (insert, requirements, todo, debug, seed): HIGH. Function bodies read and verbs run; A1 is the one unread handler.
- D-08 scope: MEDIUM. Code paths read and queries run, but the meaning of what they show is the investigation's work, and the portal-side evidence is untested.
- Validation commands: MEDIUM. V1-V3 and V7-V11 logic was exercised in part (baseline names, no-outside-change, hash, `get-phase`, `list-todos`, FIX count returned the expected "not yet" values); the full script was not run end to end because its artifacts do not exist yet.

**Research date:** 2026-10-12
**Valid until:** until Phase 41 starts changing files; the line numbers cited for `ROADMAP.md`, the seed and the code will shift once edits land, so re-find them by the anchor text given.
