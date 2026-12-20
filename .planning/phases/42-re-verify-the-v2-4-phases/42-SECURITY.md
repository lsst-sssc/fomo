---
phase: "42"
slug: "re-verify-the-v2-4-phases"
status: verified
# threats_open = count of OPEN threats at or above workflow.security_block_on severity (the blocking gate)
threats_open: 0
asvs_level: 1
created: "2026-12-19"
---

# Phase 42 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

Phase 42 wrote no application code. Its plans re-ran five archived verification reports, recorded the developer's decisions and wrote the v2.4 milestone record, so the threats are about records being changed, leaked into or misstated, and about a verifier touching the live database, the cron job or the portal.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| Phase 42 writers -> the archived v2.4 files | plans may change only the five reports and one audit line | archived plans, summaries, UAT files, roadmap and requirements (history) |
| the verifier subagent -> the repository, the developer database, the cron job and the portal | a verifier reads at HEAD and writes one report | live observation data, the portal API key, operator email |
| the developer -> the recorded decisions | each gap, human item and supersession is decided at a blocking-human checkpoint | the developer's reply, stored verbatim with its time |
| the five reports and the ledger -> the milestone record | the table restates the reports; a reader trusts it without opening them | status, score, superseded truths, gaps per phase |
| Phase 42.1 -> plan 42-07 | a 42.1 code fix makes stale any report whose covered files it touched | the code head the reports were re-run at |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-42-01 | Tampering | archived v2.4 plans, summaries, UAT files, Phase 33's report, `v2.4-ROADMAP.md`, `v2.4-REQUIREMENTS.md` | high | mitigate | `42-D04-MANIFEST.sha256` taken in Task 1 over every tracked archived file except the five reports; `42-check.sh V3` compares hashes, the manifest's file list and `git diff --name-only BASE` on every later plan **Evidence:** `42-D04-MANIFEST.sha256` (222 hashed files) is tracked; `42-check.sh V3` prints `OK V3` at HEAD 66b0f165; the only archived files changed since BASE are the five reports and the audit | closed |
| T-42-02 | Tampering | the five packets (verifier contract) | medium | mitigate | lines cut by a script that asserts each prefix and line number; V2 compares each Goal, Requirements and success-criterion line with `sed -n '<line>p'` of the archived roadmap (`grep -qxF`) **Evidence:** `42-check.sh V2 34`, `V2 35`, `V2 36`, `V2 37` and `V2 37.1` print OK: each packet line still equals the archived roadmap line | closed |
| T-42-03 | Tampering | `src/fomo_db.sqlite3` and the tracked tree during the suite run | medium | mitigate | only `python manage.py test` runs (Django test databases); no other manage.py command, no notebook execution; V6 shows no change outside `.planning/` **Evidence:** `42-check.sh V6` prints `OK V6`; no Phase 42 plan commit touches a file outside `.planning/`; 42-BASELINE.md records the suite run only | closed |
| T-42-SC | Tampering | npm/pip/cargo installs (plans 42-01, 42-02, 42-03, 42-04, 42-05, 42-06, 42-07) | low | accept | Accepted (AR-42-01): no package is installed by any plan; scripts use the Python standard library and the installed PyYAML | closed |
| T-42-04 | Tampering | the verifier writing a file other than `34-VERIFICATION.md` (code, test, notebook, another archived file) | high | mitigate | the verifier has no Edit tool and the brief allows one Write path; after the dispatch the orchestrator runs `42-check.sh V3 V6` and restores any other changed file with `git checkout -- <path>` before the developer sees the report; Task 3 re-runs V3 and V6 **Evidence:** `42-VERIFIER-BRIEF.md:13` allows one written file; `git diff --name-only BASE HEAD -- .planning/milestones` lists only the five reports and the audit; `OK V3` and `OK V6` | closed |
| T-42-05 | Information disclosure | the API key, a portal response body or an exception message in the report, ledger or packet | high | mitigate | brief section 5 (ast read kept in memory, class names only, GET table without bodies); `42-check.sh V5` scans every Phase 42 file and the reports for the key value and header text after the dispatch and again in Task 3 **Evidence:** `42-VERIFIER-BRIEF.md:79-80` (no key, response body or exception message; class names only); `42-check.sh V5` prints `OK V5` over every Phase 42 file and the five reports | closed |
| T-42-06 | Tampering | `src/fomo_db.sqlite3` written, or `run_unattended`, a sweep or a reconcile run by the verifier | high | mitigate | brief section 5 forbids every management command but `test` and names them; database reads only through `snapshot_database` or `setup_scratch_django(mode='snapshot')` into scratch; the report's `### Commands run` lists every command and is shown to the developer at the checkpoint **Evidence:** `42-VERIFIER-BRIEF.md:60-69` (database read only through `snapshot_database` or `setup_scratch_django(mode='snapshot')`; `test` is the only `manage.py` subcommand); each report has one `### Commands run` section and none lists another `manage.py` subcommand | closed |
| T-42-07 | Repudiation | a supersession without a citable decision, or a developer decision recorded that the developer did not make | medium | mitigate | `42-check.sh V4` resolves every FIX-NN, D-nn and approval citation; the checkpoint is `blocking-human`; the reply is stored verbatim with the orchestrator-supplied `decided_at` and V10 checks it **Evidence:** `42-check.sh V4 <N> post` and `V10 <N>` print OK for this phase: every supersession cites a resolvable decision and the developer's reply is stored with `decided_at` in 42-REVERIFY-LEDGER.md | closed |
| T-42-08 | Tampering | `src/fomo_db.sqlite3` during the D-17 read | high | mitigate | only `snapshot_database()` touches the live file (`?mode=ro` URI plus online backup into `$HOME/tmp/phase42/snapshot-35/`); the query runs on the copy with stdlib sqlite3, no Django, no `manage.py`; the copy is deleted and Task 1's verify checks it is gone **Evidence:** `42-VERIFIER-BRIEF.md:60-69` (database read only through `snapshot_database` or `setup_scratch_django(mode='snapshot')`; `test` is the only `manage.py` subcommand); each report has one `### Commands run` section and none lists another `manage.py` subcommand; 42-03-SUMMARY.md records the snapshot copy deleted after the D-17 read | closed |
| T-42-09 | Tampering | the verifier writing a file other than `35-VERIFICATION.md`, or running `reconcile_campaign_runs`, `cutover_classical_allocations` or a sweep against the developer database | high | mitigate | no Edit tool and one allowed Write path; the brief lists the forbidden commands; `42-check.sh V3 V6` after the dispatch, stray files restored before the developer sees the report; `### Commands run` reviewed at the checkpoint **Evidence:** `42-VERIFIER-BRIEF.md:13` allows one written file; `git diff --name-only BASE HEAD -- .planning/milestones` lists only the five reports and the audit; `OK V3` and `OK V6` | closed |
| T-42-10 | Information disclosure | the API key, a response body or an exception message in the report, ledger, packet or todo | high | mitigate | brief section 5; `42-check.sh V5` after the dispatch and in Task 3 (the todo is in V5's scan) **Evidence:** `42-VERIFIER-BRIEF.md:79-80` (no key, response body or exception message; class names only); `42-check.sh V5` prints `OK V5` over every Phase 42 file and the five reports | closed |
| T-42-11 | Repudiation | a supersession (FIX-02) without a citable decision, or a D-17 outcome recorded without the developer | medium | mitigate | `42-check.sh V4` resolves each citation; `blocking-human` checkpoint; the reply and `decided_at` stored verbatim (V10 35); the todo line carries the snapshot time (V8) **Evidence:** `42-check.sh V4 <N> post` and `V10 <N>` print OK for this phase: every supersession cites a resolvable decision and the developer's reply is stored with `decided_at` in 42-REVERIFY-LEDGER.md | closed |
| T-42-12 | Tampering | the live `run_unattended` cron line and the developer database | high | mitigate | the brief and leads allow `crontab -l` only and forbid `run_unattended`, `check_unattended` and every other management command but `test`; `### Commands run` is reviewed at the checkpoint (step 4h) **Evidence:** `42-VERIFIER-BRIEF.md:60-69` (database read only through `snapshot_database` or `setup_scratch_django(mode='snapshot')`; `test` is the only `manage.py` subcommand); each report has one `### Commands run` section and none lists another `manage.py` subcommand; no `crontab` write appears in any report | closed |
| T-42-13 | Spoofing | a heartbeat ping or a staff email sent by the verifier (a false "alive" signal or noise to the operator) | medium | mitigate | the heartbeat endpoint and MPC are never called (D-08); no command that pings or mails runs (only targeted tests, which use Django's test mail backend); checkpoint review of `### Commands run` **Evidence:** `42-VERIFIER-BRIEF.md:80` (no MPC call, no heartbeat endpoint call); the Phase 36 report's `### Commands run` lists no command that pings or mails | closed |
| T-42-14 | Information disclosure | the API key, an email body, a response body or an exception message in the report, ledger or packet | high | mitigate | brief section 5 and Phase 36 D-17 (class names only); `42-check.sh V5` after the dispatch and in Task 3 **Evidence:** `42-VERIFIER-BRIEF.md:79-80` (no key, response body or exception message; class names only); `42-check.sh V5` prints `OK V5` over every Phase 42 file and the five reports | closed |
| T-42-15 | Repudiation | the WR-22 override dropped or re-asked, or a developer decision recorded that was not made | medium | mitigate | the lead says copy forward with `accepted_by`/`accepted_at` unchanged; Task 3's verify checks the override and its time are in the report; `blocking-human` checkpoint; reply and `decided_at` stored verbatim (V10 36) **Evidence:** `36-VERIFICATION.md:13-14` keeps the WR-22 override with `accepted_by` and `accepted_at: 2026-09-18T09:04:00Z` unchanged; `OK V4 36 post`, `OK V10 36` | closed |
| T-42-16 | Tampering | `src/fomo_db.sqlite3` during a GAPB-01 read (Django pointed at the live file, or a migrate or sweep against it) | high | mitigate | the lead names `setup_scratch_django(<root>, mode='snapshot')`, which migrates only a scratch copy taken with a `mode=ro` online backup; the brief forbids every management command but `test`; `### Commands run` reviewed at the checkpoint **Evidence:** `42-VERIFIER-BRIEF.md:60-69` (database read only through `snapshot_database` or `setup_scratch_django(mode='snapshot')`; `test` is the only `manage.py` subcommand); each report has one `### Commands run` section and none lists another `manage.py` subcommand | closed |
| T-42-17 | Tampering | the verifier writing a file other than `37-VERIFICATION.md` | high | mitigate | no Edit tool, one allowed Write path; `42-check.sh V3 V6` after the dispatch, stray files restored before the developer sees the report; Task 3 re-runs V3 and V6 **Evidence:** `42-VERIFIER-BRIEF.md:13` allows one written file; `git diff --name-only BASE HEAD -- .planning/milestones` lists only the five reports and the audit; `OK V3` and `OK V6` | closed |
| T-42-18 | Information disclosure | the API key, a response body or an exception message in the report, ledger or packet | high | mitigate | brief section 5; `42-check.sh V5` after the dispatch and in Task 3 **Evidence:** `42-VERIFIER-BRIEF.md:79-80` (no key, response body or exception message; class names only); `42-check.sh V5` prints `OK V5` over every Phase 42 file and the five reports | closed |
| T-42-19 | Repudiation | an "accepted debt" note treated as a supersession, or a developer decision recorded that was not made | medium | mitigate | `42-check.sh V4` requires a resolvable FIX-NN, CONTEXT D-nn or approved_at citation on every superseded entry; `blocking-human` checkpoint; reply and `decided_at` stored verbatim (V10 37) **Evidence:** `42-check.sh V4 <N> post` and `V10 <N>` print OK for this phase: every supersession cites a resolvable decision and the developer's reply is stored with `decided_at` in 42-REVERIFY-LEDGER.md | closed |
| T-42-20 | Tampering | `src/fomo_db.sqlite3` and live links, through a re-run of the discovery backfill or a sweep | high | mitigate | the lead says the Didymos live re-run is carried, never repeated; the brief forbids `backfill_lco_observations`, `backfill_lco_observation_records` and every management command but `test`; `### Commands run` reviewed at the checkpoint **Evidence:** `42-VERIFIER-BRIEF.md:60-69` (database read only through `snapshot_database` or `setup_scratch_django(mode='snapshot')`; `test` is the only `manage.py` subcommand); each report has one `### Commands run` section and none lists another `manage.py` subcommand | closed |
| T-42-21 | Tampering | the verifier writing a file other than `37.1-VERIFICATION.md` | high | mitigate | no Edit tool, one allowed Write path; `42-check.sh V3 V6` after the dispatch, stray files restored; Task 3 re-runs V3 and V6 **Evidence:** `42-VERIFIER-BRIEF.md:13` allows one written file; `git diff --name-only BASE HEAD -- .planning/milestones` lists only the five reports and the audit; `OK V3` and `OK V6` | closed |
| T-42-22 | Information disclosure | the API key, a response body or an exception message in the report, ledger or packet | high | mitigate | brief section 5; `42-check.sh V5` after the dispatch and in Task 3 **Evidence:** `42-VERIFIER-BRIEF.md:79-80` (no key, response body or exception message; class names only); `42-check.sh V5` prints `OK V5` over every Phase 42 file and the five reports | closed |
| T-42-23 | Repudiation | a supersession (FIX-08) without a citable decision, or a developer decision recorded that was not made | medium | mitigate | `42-check.sh V4` resolves each citation; `blocking-human` checkpoint; reply and `decided_at` stored verbatim (V10 37.1) **Evidence:** `42-check.sh V4 <N> post` and `V10 <N>` print OK for this phase: every supersession cites a resolvable decision and the developer's reply is stored with `decided_at` in 42-REVERIFY-LEDGER.md | closed |
| T-42-24 | Repudiation | `MILESTONES.md` written before 42.1 lands or while a report is stale, so the record states an outcome that no longer holds | high | mitigate | Task 1's precondition (42.1 absent or checked off with its FIX ids Complete) and `42-check.sh V7` (no stale report; every trigger sha's code equals HEAD); the D-11 suite re-run when code moved **Evidence:** Phase 42.1 is checked off and FIX-16..FIX-19 read Complete; `OK V7` (no stale report, each trigger sha's code equals HEAD); the ledger's `## Final` records both suites green at the final HEAD (2708 unit, 15 functional) | closed |
| T-42-25 | Tampering | the audit or another archived file changed beyond the one postscript line | medium | mitigate | `42-check.sh V3` (manifest, name-only diff against BASE, audit numstat 0 deletions and at most 2 additions in the required place) after each task **Evidence:** `OK V3`; `git diff --numstat BASE HEAD` on `v2.4-MILESTONE-AUDIT.md` reads 2 added, 0 deleted | closed |
| T-42-26 | Repudiation | a table cell that misstates a report (status, superseded ids, a recorded gap missing) | medium | mitigate | cells built by script from each report's frontmatter; `42-check.sh V9` compares every status cell with `verification.status`, checks every superseded FIX id and every recorded gap appear, and that nothing outside the bullet changed **Evidence:** `OK V9`: five rows in order, each status equal to `verification.status`, every superseded FIX id and recorded gap present, nothing outside the replaced bullet changed | closed |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

| Risk ID | Threat Ref | Rationale | Accepted By | Date |
|---------|------------|-----------|-------------|------|
| AR-42-01 | T-42-SC | Supply-chain tampering through a package install is accepted at plan time in all seven plans (severity low): no plan installs a package, and no Phase 42 plan commit touches a file outside `.planning/` | plan-time disposition (plans 42-01 to 42-07) | 2026-10-16 |

*Accepted risks do not resurface in future audit runs.*

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-12-19 | 27 | 27 | 0 | execute-phase orchestrator (verify:post, State B; the register was written at plan time and ASVS level is 1, so evidence is at grep depth with no auditor) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-12-19
