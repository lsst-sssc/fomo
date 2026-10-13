# v2.5 Todo Triage — a decision for every pending todo and backlog Phase 999.1

**Purpose:** TRIAGE-01 and TRIAGE-02 of Phase 41 (Todo Triage & Seed Notes). Every file that sat in
`.planning/todos/pending/` when Phase 41 started, the new cancelled-cadence todo, and backlog Phase 999.1 get one
disposition and a one-line reason here, so nothing deferred from v2.4 stays undecided.

**How to use it:** find an item by its file name in the tables below. A fix-now row names the FIX requirement that
Phase 41.1 delivers; each todo file carries the same disposition in its own `## Triage (Phase 41)` section (parked and
fix-now items) or `## Closed` section (items that are already fixed or dropped).

Prepared 2026-10-12 at HEAD `11cf6ad` (branch `issue37-telescope-runs-calendar`).

---

## Summary

**The count.** 20 todo files were in `.planning/todos/pending/` when Phase 41 started. STATE.md's Deferred Items lists
19, the count at milestone start; the 20th,
`2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md`, was captured on 2026-10-08. Add the new
cancelled-cadence todo (written in Phase 41, D-07) and backlog Phase 999.1, and the note decides 22 items.

**The four labels.**

- closed: already fixed: 4
- fix now: 15 (FIX-01 to FIX-15)
- park: 2
- drop: 1

Pending after this phase: 16

(That is the 21 todo files minus the 4 closed and the 1 dropped. The 15 fix-now todo files stay pending until
Phase 41.1 lands each fix, and the 2 parked files stay pending with their reason. Backlog Phase 999.1 is not a todo
file.)

**One phase, no 41.2.** All fix-now items go into one phase, 41.1 (Triage Fixes), inserted after Phase 41, with
several plans grouped by module. There is no 41.2 split, although 41.1 is larger than a short gap-closure phase; the
developer accepted this (41-CONTEXT D-03).

**The stage-rule items.** The three stage-rule items (the cancelled-cadence todo, the failed-or-aborted-window todo
and Phase 999.1) were decided by the read-only investigation in
`.planning/debug/cancelled-cadence-and-expired-record-events.md` and approved by the developer, Tim Lister, at
2026-10-13T04:21:50Z.

## Dispositions

### Closed: already fixed

| Item | Disposition | FIX | Reason |
|---|---|---|---|
| `2026-09-01-skip-sun-event-computation-for-already-existing-reconciler-n.md` | closed: already fixed | — | Obsolete: `_reconcile_classical_nights()` was removed in Phase 35; `allocation_projector.py` calls `sun_event()` only when minting a night, and the Phase 39.1 cache (SPEED-01) covers the rest. |
| `2026-10-02-run-pre-executed-demo-notebooks-against-a-scratch-db-copy-ne.md` | closed: already fixed | — | Fixed by WARN-05 (Phase 40): every pre-executed notebook builds its database through `setup_scratch_django` in `docs/notebooks/fomo_nb_utils.py` and never writes `src/fomo_db.sqlite3`. |
| `2026-10-07-isolate-the-campaign-table-query-count-test-from-the-shared.md` | closed: already fixed | — | Fixed by SPEED-03 (Phase 39.1): under the test command each process gets its own `LocMemCache`, so the query-count test no longer shares a cache. |
| `2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md` | closed: already fixed | — | Fixed by SPEED-01..04 (Phase 39.1): `sun_event()` is memoised per process and the suite runs in parallel with a fast test password hasher. |

### Fix now (Phase 41.1)

| Item | Disposition | FIX | Reason |
|---|---|---|---|
| `2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md` | fix now | FIX-01 | Correctness bug (D-04): `_dismiss()` writes without the `is_offered_candidate()` check every confirm path makes, so a stale or tampered POST can dismiss a never-offered pair or nonexistent pks. |
| `2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md` | fix now | FIX-02 | Correctness bug hit live (D-04: run 1, event 418): re-classifying a run from container to per-night leaves the reconciler's own RUN:{pk} container on the calendar, and the attribution queue re-offers it at HIGH band. |
| `2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md` | fix now | FIX-03 | Misled the operator in live use (run 1, 2026-10-02): setting telescope_class on a site-resolved run moves it to the whole-window container and deletes its per-night events, with nothing at the edit point saying so. |
| `2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md` | fix now | FIX-04 | Misleading field: attributed_to sets the owner only of records the sweep creates and never re-owns existing ones, and its label collides with campaign attribution; neither the field nor the runbook says so. |
| `2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md` | fix now | FIX-05 | No run_status value describes a semester-long queue allocation that is awarded and ongoing; documenting that planned covers it answers the operator's question without a new RunStatus value (TALLY-03 unchanged). |
| `2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md` | fix now | FIX-06 | Misleading output: a dry run prints site_lookups: 0, which reads as none needed rather than not attempted. |
| `2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md` | fix now | FIX-07 | Misled the operator on the first live load (2026-10-02): each # comment line raises a date-range warning, and a bare proposal ID is silently mis-tokenised instead of being refused with a clear message. |
| `2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md` | fix now | FIX-08 | Failure the operator cannot see: a skipped or failed system link shows only as an INFO log line, not in the discovery step's tick summary or its failed flag. |
| `2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md` | fix now | FIX-09 | Medium item chosen fix now (D-02): the gap analysis looks forward from today only, so a past campaign (Didymos, July 2026) cannot be checked and Phase 42 cannot confirm GAPB-01. |
| `2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md` | fix now | FIX-10 | Misleading figure seen live (2026-10-06): every KEY2026B-004 run row shows the whole proposal's unused-nights estimate ([U] 14), so it reads as a per-run figure. |
| `2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md` | fix now | FIX-11 | Medium item chosen fix now (D-02): discovery makes one portal call per request, about 114 per tick for KEY2026B-004 alone (D-06); fixed if the portal can list blocks per proposal, otherwise parked inside 41.1 with that finding. |
| `2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md` | fix now | FIX-12 | Misleading titles: discovery drops a request's location, so a site-restricted request shows the coarse class (1m0 11P) until a block is placed, beside placed CPT-1m0 events. |
| `2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md` | fix now | FIX-13 | Rows cannot be told apart or followed: campaign table rows are not links and show no run id; link only, no data change (D-03 table). |
| `2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md` | fix now | FIX-14 | both live cancelled cadences (68 of the 75 `[C]` events) were cancelled minutes after submission and resubmitted over the same windows, none of the 75 ever had a block, so they mark nothing that happened and crowd the live events (11 a day on 2026-10-08 to 10-10). |
| Phase 999.1 (backlog: part-observed marker) | fix now | FIX-15 | 4 of the 60 expired records in the database took data (portal 2026-10-12: records 48, 51, 54 and 104) yet show the same `[X]` as the 56 never scheduled; the developer asked for the marker at the 37.1 UAT (2026-10-04) and chose `[o]` in D-09. |

### Park

| Item | Disposition | FIX | Reason |
|---|---|---|---|
| `2026-09-01-add-ttl-cache-to-attribution-banner-count.md` | park | — | Performance only: 23 ms and 64 queries per load today; revisit when the production instance shows real traffic or the unattributed-orphan count grows. |
| `2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md` | park | — | Trigger-based with no live case: CR-05 is deliberate (the 'Allocation retire declined ... human-confirmed' branch in allocation_projector.py); revisit if a real doubled night appears. |

### Drop

| Item | Disposition | FIX | Reason |
|---|---|---|---|
| `2026-10-07-a-failed-or-aborted-record-keeps-its-last-scheduled-window-i.md` | drop | — | 37.1's select_schedule_block already stores the block that took data and the event follows it (4 of 4 failure-state records with stored times; portal 2026-10-12: all four are FAILED blocks with data), and the one other case (record 189, three FAILED blocks with no data) keeps the request window by the developer's 2026-10-05 decision. |

Dropped: the failed-or-aborted-window todo only. Its file moves to `.planning/todos/completed/` with a
`## Closed (2026-10-12, Phase 41 triage)` section, and the reason above is the reason it was dropped.

## The D-08 investigation

The investigation is `.planning/debug/cancelled-cadence-and-expired-record-events.md`. It read the code, ran
read-only database queries and read the two saved portal listings plus 8 bounded portal GETs; it changed no code and
wrote nothing to the database. The developer approved all three proposed dispositions as written (`approve`, not
`amend`) at 2026-10-13T04:21:50Z.

- Cancelled-cadence todo: fix now (FIX-14). Both live cancelled cadences (68 of the 75 `[C]` events) were cancelled
  minutes after submission and resubmitted over the same windows, and none of the 75 ever had a stored block. Phase
  41.1 stops minting an event for a CANCELED request that holds no block and removes one already minted; a CANCELED
  request that did hold a block keeps its `[C]`. This is the one narrow exception to the v2.4 rule that terminal
  negative records are marked and never silently dropped.
- Failed-or-aborted-window todo: drop. Phase 37.1's `select_schedule_block` already stores the block that took data
  and the event follows it, so the todo's wish is delivered. Its other half (keep the request window for expired
  records) would reverse the A-33 rule, but no live record is an A-33 case, and the one record it could still change
  (record 189, three FAILED blocks with no data) keeps the request window by the developer's 2026-10-05 decision. So
  A-33 stays as built and the todo's two halves are not adopted.
- Backlog Phase 999.1 (the part-observed marker): fix now (FIX-15). 4 of the 60 expired records took data yet show the
  same `[X]` as the 56 that were never scheduled. Phase 41.1 adds a `[o]` marker (41-CONTEXT D-09) and, with this fix
  now, Phase 999.1 moves out of the ROADMAP Backlog section into 41.1 (plan 41-05 does that edit).

A correction to 41-CONTEXT D-07: a cancelled request's event carries `[C]`, not `[X]`.

## Not covered by this note

Earlier phases routed some review findings "to Phase 41 triage". They are review findings, not todo files, so
TRIAGE-01 and 41-CONTEXT.md do not cover them. This note does not decide them, and they stay open in their ledgers.

- The Phase 39 review ledger: WR-02, WR-03 and IN-01 to IN-08 (STATE.md Operator Next Steps).
- The Phase 39.1 review (`39.1-REVIEW.md`): IN-01 to IN-06 (STATE.md Operator Next Steps).
- STATE.md Decisions 39-05 (the missing guard in `campaign_attribution.candidates_for_event`), 40-11 (the warning text
  in the `_disable_django_databases` helper) and 40-14 (an IN-01 finding kept open).
- `40-REVIEW-DISPOSITION.md` rows marked for Phase 41 triage: IN-07 (first review round), IN-03 (round 2), IN-01
  (round 5), and IN-01 and IN-02 (round 6).

## What happens next

- Plan 41-05 writes the FIX-01 to FIX-15 requirements in REQUIREMENTS.md and the Phase 41.1 entry in ROADMAP.md, and
  moves Phase 999.1 out of the Backlog section.
- Each fix-now todo moves to `.planning/todos/completed/` with a `## Closed` section when its fix lands in Phase 41.1
  (41-CONTEXT D-12).
- The 2 parked todos stay pending with their reason in their `## Triage (Phase 41)` section.
