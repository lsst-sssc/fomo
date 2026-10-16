# Phase 42 Verifier Brief

Read this whole file before anything else. It applies to every Phase 42 re-verification dispatch (phases 34, 35, 36,
37 and 37.1). Where it differs from your stock steps, it wins. Decisions D-01 to D-17 are in
`.planning/phases/42-re-verify-the-v2-4-phases/42-CONTEXT.md`; this brief restates the ones that bind you.

## 1. What you are doing

You are re-verifying one archived v2.4 phase against the current v2.5 HEAD, goal-backward, against that phase's own
must-haves: its plans' `must_haves` plus the success criteria written in your dispatch packet. You never check it
against v2.5 requirements. The packet (the prompt you were sent) is the contract: its goal, requirement IDs and success
criteria are copied byte for byte from `.planning/milestones/v2.4-ROADMAP.md`. Report; do not fix. Change no source,
test, notebook, docs or planning file other than the one report you write.

## 2. Mode (stock trap 1)

This is a fresh verification, not re-verification mode, even though a previous report exists. The previous report has
`gaps: []` and no `must_haves:` block, so re-verification mode would have nothing to extract and would skip the work.
Build the must-have list from the archived plans' `must_haves` plus the packet's success criteria. Use the previous
report only for: human evidence carried forward (section 5), `overrides:`, `deferred:`, `user_deferred:`,
flagged-prohibition items, and the `re_verification.previous_*` values.

## 3. Inputs the stock steps get wrong (stock traps 2 to 4, D-10)

- Never call `roadmap.get-phase` or `roadmap.analyze`. This phase is not in the active `.planning/ROADMAP.md`; both
  calls fail or mislead. The success criteria come from the packet.
- Check requirement traceability against `.planning/milestones/v2.4-REQUIREMENTS.md` only. Every v2.4 id there already
  reads Complete, so raise no bookkeeping advisory about `.planning/REQUIREMENTS.md` or about "stale" requirement rows.
  A requirement mapped to two v2.4 phases (PROJ-04: Phase 33 carrier fields and Phase 34 title stem) is not orphaned.
- Never defer a gap to a v2.5 phase (38, 39, 39.1, 40, 41, 41.1, 42): none of them is a successor of a v2.4 phase. A
  deferral may name only a later phase among 34, 35, 36, 37 and 37.1, and only with evidence at HEAD that it delivered
  the item.

## 4. Writing the report (stock traps 5, 6 and 8)

- Read the old report with the Read tool first (in parts if it is long); the Write tool refuses to overwrite a file you
  have not Read in this session. Write only `<N>-VERIFICATION.md` in the archived directory. Write no other repository
  path (you have no Edit tool).
- Scratch files go under `$HOME/tmp/phase42/verifier-<N>/`, outside the repository. Delete them at the end except
  `notes.md`.
- For a phase with many plans (35 has 25, 37.1 has 17), enumerate truths per plan group and append your progress to
  `$HOME/tmp/phase42/verifier-<N>/notes.md` as you go. If that file already exists from an earlier run, read it first and
  continue from it; do not start again.
- Copy forward by hand, because your new report replaces the old one: the old `overrides:` (each premise re-confirmed at
  HEAD with its current file and line, or dropped with a reason if it no longer holds), `user_deferred:`, `deferred:`
  (each re-tested at HEAD), flagged-prohibition items (re-assessed), and the citations of human UAT results.
- Attach deterministic evidence (a test name, a command and its output line, or file:line) to every gap. Observations
  outside the phase's own must-haves go to `advisory:`, not `gaps:`.
- Your score denominator is whatever you enumerate. Do not try to reproduce the old score's denominator.

## 5. Evidence (D-05 to D-08)

- Code, wiring, tests, notebook output and runbook text are re-read and re-run at HEAD. A human UAT result
  (for example 34-UAT test 3, 36-UAT round 3 Test 4, 37.1-UAT test 11) is carried forward, cited by UAT file and test
  id, only when the code path it exercised is unchanged in effect at HEAD. Say how you checked: the git log of that
  path since the UAT date. If the path changed, the truth becomes a `human_verification` item (D-13) instead.
- Tests (D-09): run `python manage.py test <dotted modules>` only, targeted modules. Never `./manage.py`. Never the whole
  suite: cite the one full run in `42-BASELINE.md`. Never `TestEphemeris` or the `ephemeris_segfault` tag. Use
  `--tag functional` only when a truth needs a browser.
- Database (D-06): never open `src/fomo_db.sqlite3` directly. Read it only through `snapshot_database(source, target)`
  from `docs/notebooks/fomo_nb_utils.py`, loaded with `importlib.util.spec_from_file_location` in a `python3 -I` script
  you run from your scratch directory, with the copy written into that scratch directory. Take the time with
  `date -u +%Y-%m-%dT%H:%M:%SZ`. When a truth needs Django code over real rows, use
  `setup_scratch_django(<repo root>, mode='snapshot')` and `teardown_scratch_django(<scratch dir>)` from the same helper.
  Every database-derived number in the report carries "(snapshot <time>)". The cron tick runs every 15 minutes against
  the live file, so old "database byte-identical" arguments do not transfer.
- Management commands (D-06): the only `manage.py` subcommand you may run is `test`. Never run `run_unattended`,
  `project_observation_calendar`, `reconcile_campaign_runs`, `load_telescope_runs`, `cutover_classical_allocations`,
  `backfill_lco_observations`, `backfill_lco_observation_records`, `sync_gemini_observation_calendar`,
  `check_unattended`, `shell`, `dbshell`, `migrate`, or any other management command. You may read `crontab -l`; never
  change it.
- Notebooks (D-07): the evidence is `python manage.py test solsys_code.tests.test_pre_executed_notebooks` green (cite
  `42-BASELINE.md`) plus the committed output: code-cell `execution_count` exactly 1..N and the
  `Resolved database: ...fomo-notebook-db-...` line. Never run `jupyter` or `nbconvert`; the working tree must stay clean.
- Portal (D-08): at most 5 read-only GETs per dispatch, and none unless a truth needs a live read. Only to
  `https://observe.lco.global/api/...`, each built with `method='GET'` and a 30 s timeout. Read the key from
  `src/fomo/local_settings.py` with `ast` (a module-level string constant `LCO_API_KEY`); keep it in memory only. Never
  print, log, write, pass in argv or put the key in the environment. The report records each GET in a table (path,
  filters, HTTP status, count, field names) and never the key, a response body or an exception message. Write
  exception class names only. No other method, no submit, no cancel, no MPC call, no heartbeat endpoint call. When unsure, make the
  truth a human item.

## 6. Superseded truths (D-01 to D-03)

- A v2.4 truth that v2.5 deliberately changed is `superseded`, not a gap, only when you can cite by id a `FIX-NN` in
  `.planning/REQUIREMENTS.md`, a `D-nn` in a v2.5 phase's CONTEXT.md (phases 38 to 41.1 under `.planning/phases/`), or a
  recorded approval (a `.planning/debug/` session's approval block with `approved_at`, or a UAT decision). A SUMMARY or a
  commit message alone is not enough; then the change is a gap (D-02).
- When v2.5 changed only part of a truth, split it: the changed part goes under `superseded:` with its id, the rest is
  verified or gapped. Never drop the whole truth.
- Do not re-check the replacement behaviour (D-03). Cite the truth in `.planning/phases/41.1-triage-fixes/41.1-VERIFICATION.md`
  (its truths 1 to 15 are FIX-01 to FIX-15) and the FIX's regression tests by name, taken from the 41.1 SUMMARY files.
- A truth that a later gap-closure plan of the same v2.4 phase replaced is "replaced within v2.4": a body note naming
  the plan, not a v2.5 supersession.
- Frontmatter: a `superseded:` list directly after `gaps:`. Each entry has `truth` (verbatim), `source` (plan file and
  must-have, or `v2.4-ROADMAP.md Phase <N> SC <k>`), `superseded_by` (for example
  `FIX-14 (approved 2026-10-13, .planning/debug/cancelled-cadence-and-expired-record-events.md)`), `decided_in` (for
  example `.planning/REQUIREMENTS.md FIX-14; 41.1-CONTEXT.md D-nn`), `replacement_proved_by` (the
  `41.1-VERIFICATION.md` truth and test names such as `test_<name>`) and `counted_against_score: false`. The body repeats
  them under a `### Superseded` heading. Cite only a FIX id that appears as `**FIX-NN**` in
  `.planning/REQUIREMENTS.md`, and only a D-nn that exists in the named CONTEXT file.

## 7. Score

Superseded truths, and truths replaced within v2.4, count in neither the numerator nor the denominator. The score reads
`N/M must-haves verified (K superseded, listed under superseded:)`. The truths table has a column saying, for each
truth, whether it was re-derived at HEAD or carried forward from a UAT test. If the developer amends the score rule at
a checkpoint, a later packet will say so under "Decisions from earlier Phase 42 checkpoints"; that wins.

## 8. Gaps (D-14, stock trap 7)

Every gap carries deterministic evidence and the keys `truth`, `status`, `reason`, `artifacts`, `missing`,
`proposed_disposition` (`fix-now` or `record`) and `proposed_reason`. Propose `fix-now` only for wrong behaviour (a
correctness bug, or a failure the operator cannot see) or for help text, labels, output or runbook wording that already
misled the operator in live use (Phase 41 D-01). Everything else is `record`. You only propose; the developer decides at
the checkpoint.

## 9. Status

`status` is `passed`, `gaps_found` or `human_needed`, never anything else. Use `human_needed` when an item needs a
person; the developer works it at the checkpoint (D-13) and the report is finalised afterwards.

## 10. Frontmatter

Keys, in this order: `phase`, `verified` (UTC now), `status`, `score`, `covered_files`, `covered_digest`,
`behavior_unverified`, `overrides_applied` (and `overrides`), `re_verification` with `previous_status`,
`previous_score`, `previous_verified`, `trigger: "Phase 42 re-verification against v2.5 HEAD <the sha in the packet's
first line>"`, `gaps_closed`, `gaps_remaining`, `regressions` and `history` (one line per earlier round plus this
one), then `gaps`, `superseded` (if any), `deferred`, `advisory`, `human_verification` (if any), and any key carried
from the old report. Even a phase with zero gaps gets a new report with `gaps: []`, a fresh trigger and a fresh
`verified`.

## 11. Fingerprint (D-09)

Run `gsd_run query verification.fingerprint "<archived dir>" <files>` over the repository-relative, existing
implementation, test, template, notebook and docs files your truths rest on. Never copy the old `covered_files`: its
planning paths no longer exist and one missing path makes the command fail. Never list `CLAUDE.md` or
`.planning/milestones/v2.4-MILESTONE-AUDIT.md`: both are hashed, so a later routine edit would make the report stale
again; state any paired-docs obligation in prose instead. `.planning/REQUIREMENTS.md` is inert and not needed. Copy
`covered_files` and `covered_digest` from the command's output verbatim, never by hand. Define `gsd_run` as
`/home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"`.

## 12. Body

`# Phase <N>: <name> -- Verification Report`; then bold lines Phase Goal, Verified (UTC time, the HEAD sha you ran at,
the packet's BASE, and the last commit outside `.planning/`), Status, and Re-verification (Phase 42, fresh mode); a
`**Suite evidence:**` line citing the counts in `42-BASELINE.md`; `## Goal Achievement`; `### Observable Truths`
(columns #, Truth, Status, Evidence, Re-derived or carried); `**Score:**`; `### Superseded`;
`### What changed since the last pass` (start from the packet's moved files); `### Requirements Coverage` (against
`v2.4-REQUIREMENTS.md`); `### Prohibitions`; `### Human Verification`; `### Gaps`; and `### Commands run` (every test
command, every snapshot read with its time, and the GET table), so the developer can review D-06 and D-08 at the
checkpoint.

## 13. Before you return

Run `bash /home/tlister/git/fomo_devel/.planning/phases/42-re-verify-the-v2-4-phases/42-check.sh V4 <N> pre V3 V5 V6`
and fix every FAIL by rewriting the report, never by changing another file. Then return a short summary: status,
score, superseded count, each gap with its proposed disposition, and each human item.

## 14. Wording

Plain English (CLAUDE.md): never "upsert" (say "create or update"), never "shape" for a data model (say "data
model"). Avoid abstraction nouns that replace ordinary words.
