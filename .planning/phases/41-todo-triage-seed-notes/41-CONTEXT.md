# Phase 41: Todo Triage & Seed Notes - Context

**Gathered:** 2026-10-12
**Status:** Ready for planning

<domain>
## Phase Boundary

Phase 41 makes decisions, not code changes. It delivers four things:

1. **One triage note**, `.planning/TRIAGE-v2.5.md`. It gives every file in `.planning/todos/pending/` (20 today), backlog Phase 999.1, and the new cancelled-cadence todo (D-07) a disposition and a one-line reason.
2. **Closes** the todos that are already done.
3. **Writes a FIX-NN requirement** for each fix-now item and inserts one gap-closure Phase 41.1 for them (TRIAGE-02).
4. **Confirms `SEED-261007-5pe`**, adding its missing "expected release" line (TRIAGE-03).

It also runs one investigation, the debug session in D-08. That session decides the dispositions of the stage-rule items. It changes no code.

Fixing anything is Phase 41.1's job, not this phase's.

</domain>

<decisions>
## Implementation Decisions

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

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Phase scope
- `.planning/ROADMAP.md` (Phase 41 section, and the "An inserted phase follows Phase 41" note): goal, success criteria, 41.1 insertion rule, Backlog Phase 999.1
- `.planning/REQUIREMENTS.md`: TRIAGE-01..03 text; where the FIX section and its traceability rows go
- `.planning/STATE.md` (Deferred Items): the todo and seed list carried from the v2.4 close

### Items being triaged
- `.planning/todos/pending/*.md`: all 20 todo files (the table in D-03 names each one)
- `.planning/todos/completed/2026-09-02-retarget-adapt-03-to-soar-and-caveat-phase-33-gemini-outcome.md`: precedent for the `## Closed` section format
- `.planning/v2.4-INTENT-REVIEW.md`: source of most 2026-10-07 todos (F3, F4, F6, F8, F10, F15, Q2, Q6, Q8c, GAPB-01)
- `.planning/seeds/SEED-261007-5pe-proposal-centric-model-a-fomo-proposal-record-linking-watche.md`: the TRIAGE-03 target

### Debug-cluster evidence (D-08)
- `proposal_KEY2026B-004.json` (repo root, untracked, do not commit): the full `/api/requestgroups/?proposal=KEY2026B-004&limit=500` listing, with no observation blocks and 74 CANCELED requests
- `reqgroup_2682493.json` (repo root, untracked, do not commit): a single request-group payload
- `solsys_code/observation_projector.py` (`stage_for`, `telescope_token`), `solsys_code/calendar_utils.py` (`record_time_window`, `resolve_placement_block`), `solsys_code/observation_blocks.py` (`select_schedule_block`, the A-33 expired-request rule)

### Project rules
- `CLAUDE.md` "Paired docs are part of the deliverable": applies to 41.1's plans, not Phase 41's (Phase 41 changes no module behavior)

</canonical_refs>

<code_context>
## Existing Code Insights

Code check of 2026-10-12 against the branch head. Line numbers in the todo files are stale, so find symbols by name.

### Reusable Assets
- `campaign_attribution.is_offered_candidate()`: the guard the dismiss fix (#1) reuses
- `_iter_request_groups()` (`backfill_lco_observations.py`): FOMO's existing paged request-group listing, which #11 sits next to
- `run_container_url(run)` (`campaign_reconciler.py`): identifies the reconciler's own container for #2
- `clamp_date_range()` (`campaign_gap.py`): the function to extend for #9

### Established Patterns
- Todo closure: `git mv` to `.planning/todos/completed/` plus a dated `## Closed` section (7a5589b, Phase 34-04)
- Adding `help_text` or `verbose_name` to a model field needs a no-op AlterField migration (#3, #4, #5)
- `CampaignRun` has no `clean()`; the only form `clean` is in `campaign_forms.py`. CR-01 forbids turning the telescope_class/site combination into a validation error.

### Integration Points
- TOM Toolkit 3.1.0 `tom_observations/facilities/ocs.py`: no public request-group list method; the per-request block endpoints are `/api/requests/{id}` and `/api/requests/{id}/observations/`

</code_context>

<specifics>
## Specific Ideas

- The developer asked whether TOM Toolkit supports `GET https://observe.lco.global/api/requestgroups/` (https://developers.lco.global/#get-all-requestgroups) as a way to cut the call count. The answer is in D-06: FOMO already uses that listing directly, and it has no blocks.
- Marker for "expired but part observed": `[o]`.

</specifics>

<deferred>
## Deferred Ideas

- A public "list a proposal's request groups / observation blocks" method on TOM Toolkit's `OCSFacility` would be a `tom_base` issue to raise upstream, not FOMO work. It is not in this milestone.
- A new `RunStatus` value for "awarded, ongoing" is rejected for now in favor of documenting `planned` (fix #5). Revisit with the Proposal-record work (SEED-261007-5pe).
- Removing the target from `telescope_instrument` and adding a target column is rejected in favor of row links only (fix #13). It belongs with the Proposal-record / per-target-run work.

</deferred>

---

*Phase: 41-todo-triage-seed-notes*
*Context gathered: 2026-10-12*
