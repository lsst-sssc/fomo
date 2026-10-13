---
phase: "41"
slug: "todo-triage-seed-notes"
status: verified
# threats_open = count of OPEN threats at or above workflow.security_block_on severity (the blocking gate)
threats_open: 0
asvs_level: 1
created: "2026-10-13"
---

# Phase 41 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.
> Register authored at plan time (41-01..41-07 `<threat_model>` blocks); verified at ASVS L1 (grep-depth evidence plus `41-check.sh all` = ALL OK), short-circuit per secure-phase §3 (`threats_open: 0`, plan-time register, `asvs_level: 1`). The phase changed nothing outside `.planning/`.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| scratch scripts -> LCO observation portal | Bounded read-only GETs for five named records during the D-08 investigation | API token (high), request/block states (low) |
| investigation -> developer database | Read-only queries on `src/fomo_db.sqlite3`, which the cron runner also writes | database integrity (high) |
| untracked evidence files -> git | `proposal_KEY2026B-004.json`, `reqgroup_2682493.json` sit untracked in the repo root | submitter and request details (medium) |
| developer decision -> planning artifacts | D-08 dispositions recorded only after the blocking-human checkpoint | decision provenance (medium) |
| gsd verbs -> ROADMAP/STATE/REQUIREMENTS | `phase insert` and state verbs rewrite shared planning files | planning integrity (medium) |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-41-01 | Information disclosure | `proposal_KEY2026B-004.json`, `reqgroup_2682493.json` (portal data with submitter and request details, not gitignored) committed by a broad `git add` | high | mitigate | Every commit stages named paths only; V7 checks `git ls-files` and `git log --all` for both files after every task; the `check-added-large-files` hook refuses the 3 MB listing as a backstop — **Evidence:** V7 OK (both JSON files untracked; `git log --all -- <files>` empty); every commit staged named paths | closed |
| T-41-02 | Repudiation | the four Closed sections: a todo closed as fixed when the fix is not in the code | medium | mitigate | V2's fact checks (lru_cache in telescope_runs.py, LocMemCache in settings.py, setup_scratch_django in fomo_nb_utils.py, `_mint_fields`/`_span_needs_remint` present and the removed reconciler-nights function absent) run before any move; each section names its requirement or phase and the introducing commit — **Evidence:** V2 OK incl. fact checks; each Closed section names its fixer (41-01-SUMMARY) | closed |
| T-41-03 | Tampering | the seed's be11549 upstream-context block edited or shortened | medium | mitigate | Insert-only edit; V6 requires `git diff --numstat BASE` of 2 added, 0 removed and both bullets in place; the developer reads the two lines at end of phase — **Evidence:** V6 OK (numstat 2 0 vs BASE, status: dormant) | closed |
| T-41-04 | Tampering | `src/fomo_db.sqlite3` changed by this phase | low | mitigate | This plan never opens the database; V7 compares its sha256 with the pinned DB_SHA256 after every task and reports any mismatch with mtime and run_unattended diagnostics instead of repairing it — **Evidence:** V7 OK; sha256 69d56871… equals DB_SHA256 at every check and after the regression run | closed |
| T-41-SC | Tampering | npm/pip/cargo installs | low | accept | No package is installed or upgraded in this plan (all plans: 1-01, 1-02, 1-03, 1-04, 1-05, 1-06, 1-07) | closed |
| T-41-05 | Information disclosure | LCO API token in `portal_blocks.py`'s process: printed, logged, written to the debug note, a scratch file or a commit, or passed on argv or in the environment | high | mitigate | The token is read by `ast` from local_settings.py into a local variable used only for the Authorization header; the script never prints headers or bodies and checks each output line against the token; portal output is never redirected to a file; V7 scans every file under .planning/ and $HOME/tmp/phase41/ and `git log -p BASE..HEAD` for the token and prints only a path on a hit — **Evidence:** V7 token scan OK (.planning/, $HOME/tmp/phase41/, `git log -p BASE..HEAD`); portal_blocks.py reads the token only into the Authorization header | closed |
| T-41-06 | Tampering | `src/fomo_db.sqlite3` written, migrated or copied by the investigation | high | mitigate | `mode=ro` URI plus `PRAGMA query_only = ON`, stdlib only, no Django, no manage.py, no byte copy; sha256 and mtime before and after each task recorded in the note and compared with DB_SHA256 by V8 and V7 — **Evidence:** db_ro.py: `mode=ro` URI + `PRAGMA query_only = ON`; debug note db_sha256_before == db_sha256_after; V7/V8 OK | closed |
| T-41-07 | Elevation of privilege | portal requests beyond the developer's bound (other records, other endpoints, a write method) | high | mitigate | `ALLOWED_RECORDS` constant with exit 2 outside it; digits-only request ids from the database; two fixed URL forms; one urlopen( call site with `method='GET'` asserted; at most 10 GETs, counted in `portal_gets:` and checked by V8 — **Evidence:** portal_blocks.py: `ALLOWED_RECORDS = (48, 51, 54, 104, 189)`, single urlopen site with `method='GET'`; note records `portal_gets: 8 GET` (≤10), V8 OK | closed |
| T-41-08 | Information disclosure | request bodies, observation notes or people's names from the evidence files or portal responses copied into committed notes | medium | mitigate | The scripts print selected fields only (ids, states, windows, sites, took_data); the note and todo carry counts and ids; the evidence files are never staged (V7) — **Evidence:** Debug note/todo carry ids, counts, states only; evidence files never staged (V7) | closed |
| T-41-09 | Elevation of privilege | an interpreter picking up a planted module next to the untrusted JSON | low | mitigate | `python3 -I`, scripts in `$HOME/tmp/phase41/scripts/`, run from `$HOME/tmp/phase41`, evidence paths passed as arguments — **Evidence:** Scripts run with `python3 -I` from $HOME/tmp/phase41/scripts/ (41-02-SUMMARY) | closed |
| T-41-10 | Repudiation | a D-08 disposition recorded without the developer's approval | medium | mitigate | Task 3 is a `gate="blocking-human"` decision no auto mode can answer; the reply and the orchestrator-supplied time are saved verbatim; V9 (41-04) requires `approval:` and `approved_at:` in the note and compares every row with it — **Evidence:** Task 3 gate="blocking-human"; developer replied `approve` via orchestrator; note has `approval: approve`, `approved_at: 2026-10-13T04:21:50Z`; V9 OK | closed |
| T-41-11 | Tampering | FIX ids written into 13 todo files: a wrong or shifted id sends 41.1 to the wrong requirement | medium | mitigate | Ids come from CONTEXT's table order; V3f checks each file's id against its position in the FIXNOW13 array; V1 (41-04) and V4 (41-05) check the same ids in the note and REQUIREMENTS.md — **Evidence:** V3f OK (FIXNOW13 order); V1, V4 OK | closed |
| T-41-12 | Tampering | an existing todo's frontmatter, Problem or Solution changed while appending | low | mitigate | V3f requires the file at BASE to be a byte prefix of the new content — **Evidence:** V3f byte-prefix check OK | closed |
| T-41-13 | Repudiation | D-08 rows in the triage note or the todo files differing from what the developer approved | medium | mitigate | The approval and its orchestrator-supplied time are copied from the saved decision files into the debug note; V9 compares each D-08 row with the approved `disposition_*` line and V3 compares each file's Reason with its row — **Evidence:** V9 and V3 OK | closed |
| T-41-14 | Tampering | a todo silently dropped or lost (no row, or moved without a reason) | medium | mitigate | V1 requires exactly one row for each of the 21 file names plus 999.1; V2 requires a Closed section with `Dropped:` for each drop; V10 ties the pending count to the note — **Evidence:** V1 (22 rows), V2, V10 OK | closed |
| T-41-15 | Information disclosure | evidence details or the token carried from the debug note into the triage note | low | mitigate | The note copies dispositions and one-line reasons only; V7's token scan covers `.planning/` — **Evidence:** V7 token scan covers .planning/ incl. TRIAGE-v2.5.md; OK | closed |
| T-41-16 | Tampering | `gsd_run phase insert` (not idempotent): a retry creates 41.2 and a second roadmap section | medium | mitigate | Insert only when `roadmap get-phase 41.1` is not found and `phase next-decimal 41` reports next 41.1 with existing empty; afterwards exactly one 41.* directory; V5s fails on any 41.2; repair is `phase remove 41.2` — **Evidence:** Exactly one 41.* directory (41.1-triage-fixes); V5/V5s OK | closed |
| T-41-17 | Tampering | STATE.md current phase moved to 41.1 by `state.patch` while Phase 41 is open, misleading `/gsd-next` | medium | mitigate | The plan never runs `state.patch`; V5 fails if `current_phase` is 41.1 while Phase 41's bullet is unticked — **Evidence:** V5 OK (current_phase stays 41) | closed |
| T-41-18 | Tampering | a whole-file Write of ROADMAP.md, REQUIREMENTS.md or STATE.md drops entries outside the edited part | medium | mitigate | Edit-only rule; `roadmap validate` must print no warnings; V4/V5 check the surrounding anchors (TRIAGE section, REVERIFY rows, Phase 41/42 bullets and rows) — **Evidence:** `roadmap validate` clean; V4/V5 anchor checks OK | closed |
| T-41-19 | Repudiation | a FIX line describes a fix the developer did not choose | low | mitigate | FIX-01..13 text comes from CONTEXT's "What 41.1 does" column; D-08 lines from the approved sketches; V4 ties each line to its triage-note row by file name — **Evidence:** V4 OK; FIX-14/15 from the approved fix sketches | closed |
| T-41-20 | Tampering | the triage-note rename breaks the Phase 41 gate or a live reference (V1-V4, V8-V11 read the note by path; V5s greps the 41.1 section for its name) | medium | mitigate | 41-check.sh's two path lines change in the same commit as the git mv; pure R100 rename; the four live files grepped for the old name; `41-check.sh all` — **Evidence:** `git log --follow` shows `R100 .planning/TRIAGE-v2.5.md .planning/v2.5-TRIAGE.md` (493cd55); old name 0 hits in ROADMAP.md, REQUIREMENTS.md, STATE.md, 41-check.sh; `T=.planning/v2.5-TRIAGE.md`; ALL OK | closed |
| T-41-21 | Repudiation | a routed review finding lost again (dropped from the scope list, or an `open` row replaced on id reuse) | medium | mitigate | Task 2 checker requires exactly the 23 findings under their ledgers; every routed row set to `deferred`; the lost second-review IN-03 recorded in a new row — **Evidence:** Task 2 checker `OK: 23 findings in the 41.1 scope list` (re-run on 24c876f); G-41-2 cited 10x in the 39 ledger, 6x in 39.1, 9x in 40; 40 ledger `## Routed at the Phase 41 UAT (2026-10-13, gap G-41-2)` section with the recovered row | closed |
| T-41-22 | Tampering | the disposition gate's row pattern reads the four-column round-2 history table as current rows | medium | mitigate | Severity column added to the round-2 table; checker asserts only the 13 main-table rows match the gate pattern — **Evidence:** 40 ledger round-2 header `\| Round-1 id \| Severity \| Round-1 finding \| Disposition \| Source \|`; Task 3 checker OK | closed |
| T-41-23 | Repudiation | two Phase 40 findings closed as obsolete without evidence | medium | mitigate | HEAD evidence check (cc3a60e and ef0c58a ancestors, no logging in the helper, no magic-name set or automagic rule in any Python file) before and after writing; each closure cites 261012-g4y and both commits — **Evidence:** Task 3 `obsolescence evidence: yes` (re-run on 24c876f); round-5 IN-01 and round-6 IN-02 `skipped`, 261012-g4y cited 4x in the 40 ledger | closed |
| T-41-24 | Tampering | a whole-file Write of ROADMAP.md, REQUIREMENTS.md or STATE.md, or a new REQ-ID/row/todo/inserted-after line breaking V1/V4/V5/V10 | medium | mitigate | Edit-only; `roadmap validate` clean; REQUIREMENTS.md and 41-check.sh pinned to two changed lines; `41-check.sh all` after every task; checker rejects FIX ids above FIX-15 — **Evidence:** `git diff --numstat 54230c9 HEAD` = `2 2` for both files; `roadmap validate` warnings []; 0 hits for FIX-16..19; ALL OK | closed |
| T-41-25 | Information disclosure | a credential or evidence-file content copied into a planning file | low | mitigate | No evidence file read or quoted; V7 token scan over `.planning/` in every `41-check.sh all` — **Evidence:** V7 OK on 24c876f (token scan, evidence JSON files untracked and absent from history) | closed |
| T-41-26 | Repudiation | a Phase 40 UI item is lost again: the group drops one, or 41.1 closes one without recording why | medium | mitigate | Task 1 checker requires exactly bullets (a)-(d) with their key words and 27 scope-list entries; criterion 5 requires each UI item's outcome in the 40-UI-SPEC.md F6 row, which points at Phase 41.1 — **Evidence:** Task 1 checker `OK: Phase 40 UI group (a)-(d), header, criterion 5 and the F6 row pointer` (re-run on 99c4900, task commits); F6 row names G-41-5 and Phase 41.1 | closed |
| T-41-27 | Tampering | the new text breaks the Phase 41 gate or 41-06's checkers | medium | mitigate | group line names no ledger file; STATE.md line has its own prefix; criterion 5 keeps `  5. Each review finding`, `closed`, `ledger`; both task verifies run `41-check.sh all`, `roadmap validate` and both 41-06 checkers — **Evidence:** ALL OK; `roadmap validate` warnings []; both 41-06 checkers OK inside each 41-07 checker on 99c4900 | closed |
| T-41-28 | Repudiation | re-verification reads the 27-entry list as a regression of 41-06 truth 1 / 41-VERIFICATION.md truth 15 | low | mitigate | must_haves truth 4 states the supersession; the SUMMARY repeats it — **Evidence:** 41-07-SUMMARY.md carries the supersession sentence ("supersedes 41-06 must_haves truth 1") | closed |
| T-41-29 | Tampering | a bare F6 citation sends a 41.1 planner to v2.4-INTENT-REVIEW.md F6 (FIX-03) | low | mitigate | both checkers reject any F6 not preceded by `40-UI-SPEC.md ` in the checked texts — **Evidence:** both 41-07 checkers OK; no bare F6 in v2.5-TRIAGE.md | closed |
| T-41-30 | Tampering | the plan changes the template, REQUIREMENTS.md, 41-check.sh, a todo or a ledger, or a whole-file Write drops entries | medium | mitigate | Edit-only; V7 in every gate run; `git diff --quiet 54e512b` over the pinned files; task commits touch only the five plan files; `roadmap validate` — **Evidence:** pinned files unchanged since 54e512b; no change outside `.planning/` since 54e512b; task commits 6b9375b and 2a7c0af touch only plan files; `roadmap validate` clean | closed |
| T-41-31 | Information disclosure | a credential or evidence-file content copied into a planning file | low | mitigate | no evidence file read or quoted; V7 token scan over `.planning/` in every `41-check.sh all` — **Evidence:** `41-check.sh V7` OK on 99c4900 | closed |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

| Risk ID | Threat Ref | Rationale | Accepted By | Date |
|---------|------------|-----------|-------------|------|
| AR-41-01 | T-41-SC | No package is installed or upgraded in any Phase 41 plan; scripts use the Python standard library only | plan-time register (41-01..41-07) | 2026-10-12 |

*Accepted risks do not resurface in future audit runs.*

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-10-13 | 20 | 20 | 0 | orchestrator (secure-phase State B, L1 short-circuit) |
| 2026-10-13 | 26 | 26 | 0 | orchestrator (secure-phase State A after gap-closure plan 41-06, L1 short-circuit; T-41-20..T-41-25 added) |
| 2026-10-13 | 32 | 32 | 0 | orchestrator (secure-phase State A after gap-closure plan 41-07, L1 short-circuit; T-41-26..T-41-31 added) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-10-13
