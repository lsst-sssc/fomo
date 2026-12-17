# Phase 42 Re-verification Ledger

One section per re-run. Each re-run plan fills its section when the verifier has reported and the developer has decided.
A value of `pending` means not yet decided. The order below is the fixed re-run order (34, 35, 36, 37, 37.1), set by the
plans' dependencies and never by directory listing order, which puts 37.1 before 37 (D-12).

base: 1003b8d301535f510f8095277fd9b395cc493486
score_rule: "superseded truths, and truths replaced within v2.4 by a later plan of the same phase, count in neither the numerator nor the denominator; the report states them separately (confirmed at the Phase 34 checkpoint, 2026-12-16)"

## Phase 34

archived_dir: .planning/milestones/v2.4-phases/34-the-observation-projector-trigger
outcome_status: gaps_found
outcome_score: 91/94 must-haves verified
verified: 2026-12-16T23:18:54Z
trigger_sha: 1003b8d301535f510f8095277fd9b395cc493486
superseded: FIX-14 (34 SC 1, a CANCELED record with no stored block has no event); FIX-14 (34-01 truth 1, saving such a record removes its event); FIX-14 (34-01 truth 3, the marked-never-dropped rule for that one case); FIX-15 (34-01 truth 3, [o] instead of [X] for an expired record that took data); FIX-12 (34-02 truth 11, request token instead of coarse aperture token); FIX-12 (34-02 truth 13, request token kept under [O]); Phase 40 D-03/D-04 (34-04 truth 2, takeover shown by the notebook); Phase 40 D-03/D-04 (34-04 truth 5, first and second sweep lines differ); Phase 40 D-03/D-04 (34-07 truth 1, takeover cell shows real work); Phase 40 D-03/D-04 (34-07 truth 2, first sweep non-zero, second zero); Phase 40 D-03/D-04 (34-07 truth 3, empty takeover fails loudly); Phase 40 D-03/D-04 (34-07 truth 4, notebook quotes the observed re-titled pair)
gaps: G1: demo notebook calls the committed 2026-09-15 baseline JSON the SCHED-06 closure evidence (34-04 truth 6, 34-07 truth 4) -> recorded (wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it)
human_items_left_open: human 1 (SC 4 / SCHED-06 live narrowing [Q] -> [S] -> [O] with the unattended runner as the only actor; record 4472599 first) -- open: forward watch of a queued record on the branch calendar
finalise_dispatch: yes
inserted_42_1: no
fix_ids: none
decided_at: 2026-12-16T23:16:58Z
reply_collected: the developer typed the score_rule line and the human 1 line; superseded, gap 1 and human 2 were chosen in a selection dialog ("Agree with all 12"; "Record", where the option stated the verifier's reason, repeated in the gap 1 line; "Pass", where the option read "All 15 verdicts confirmed and the D-11 sun_event() extension accepted"); before answering human 1 the developer asked for more evidence and a second verifier run on 2026-12-16 added it to the report
developer_reply: |
  score_rule: confirm
  superseded 1-12: agree
  gap 1: record -- wording in a demo notebook, not wrong behaviour; no operator decision in live use is known to have rested on it
  human 1: open -- forward watch of a queued record on the branch calendar
  human 2: pass

## Phase 35

archived_dir: .planning/milestones/v2.4-phases/35-allocation-layer-classical-cutover
outcome_status: passed
outcome_score: 247/247 must-haves verified
verified: 2026-12-17T13:42:52Z
trigger_sha: 1003b8d301535f510f8095277fd9b395cc493486
superseded: FIX-02 (35-02 truth 4, detach-never-delete asserted for the run's own unconfirmed RUN:{pk} container); FIX-02 (35-06 truth 8, the bare container's detach-never-delete rule); FIX-02 (35-09 truth 6, "a four-element tuple" now three); Phase 40 D-01/D-04 (35-07 truth 5, throwaway copy of the developer database now a fresh scratch database); Phase 40 D-03/D-04 (35-11 truth 4, "runs against the real developer database" now a snapshot); Phase 40 D-03/D-04 (35-11 truth 8, the "un-routed" branch). All six are split parts of truths whose remaining part is counted; 7 whole truths replaced within v2.4 by later Phase 35 gap-closure plans are out of the count and named in the report body
gaps: none
human_items_left_open: none
finalise_dispatch: yes
inserted_42_1: no
fix_ids: none
decided_at: 2026-12-17T13:42:10Z
reply_collected: the developer typed all three lines; the first two (superseded 1-6 and d17) came in one message together with a request to see human item 1 summarised again, and "human 1: pass" came in the next message after that summary was shown
developer_reply: |
  Superseded 1-6: agree
  d17: agree
  human 1: pass
d17_check: snapshot 2026-12-16T15:27:28-0800: 0 trigger rows (30 ALLOC events, 0 human-confirmed, 595 links); none found, todo stays parked; the developer agreed on 2026-12-17

## Phase 36

archived_dir: .planning/milestones/v2.4-phases/36-unattended-operation
outcome_status: pending
outcome_score: pending
verified: pending
trigger_sha: pending
superseded: pending
gaps: pending
human_items_left_open: pending
finalise_dispatch: pending
inserted_42_1: pending
fix_ids: pending
decided_at: pending
developer_reply: pending

## Phase 37

archived_dir: .planning/milestones/v2.4-phases/37-status-vocabulary-public-tallies-provenance-blind-gaps
outcome_status: pending
outcome_score: pending
verified: pending
trigger_sha: pending
superseded: pending
gaps: pending
human_items_left_open: pending
finalise_dispatch: pending
inserted_42_1: pending
fix_ids: pending
decided_at: pending
developer_reply: pending

## Phase 37.1

archived_dir: .planning/milestones/v2.4-phases/37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int
outcome_status: pending
outcome_score: pending
verified: pending
trigger_sha: pending
superseded: pending
gaps: pending
human_items_left_open: pending
finalise_dispatch: pending
inserted_42_1: pending
fix_ids: pending
decided_at: pending
developer_reply: pending

## Final

final_head: pending
code_changed_since_base: pending
final_unit_suite: pending
final_functional_suite: pending
status_sweep: pending
milestones_written: pending
