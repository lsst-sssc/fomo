# Phase 41: Todo Triage & Seed Notes - Pattern Map

**Mapped:** 2026-10-12
**Files analyzed:** 11 kinds of planning artifact (about 38 individual files: 1 note, 4 closed todos, 15 triaged todos, 1 new todo, 1 debug note, 3 planning docs, 1 seed, 1 check script, plus the 41.1 directory)
**Analogs found:** 10 / 11 (the check script has none)

No application code changes. All analogs are git-tracked (checked with `git ls-files`).

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|---|---|---|---|---|
| `.planning/TRIAGE-v2.5.md` | planning note | batch (one row per item) | `.planning/v2.4-INTENT-REVIEW.md` (layout), 41-RESEARCH.md B4/B1 (pinned table layout) | role-match |
| 4 closed todos moved to `todos/completed/` | todo (closed) | file move + append | `todos/completed/2026-09-02-retarget-adapt-03-to-soar-and-caveat-phase-33-gemini-outcome.md` | exact |
| 15 todos in `pending/` (13 fix-now, 2 park, plus D-08 outcome) | todo (triaged) | append section | same Closed analog (section style); layout pinned in RESEARCH B4 | role-match |
| new cancelled-cadence todo in `todos/pending/` | todo | create | any 2026-10-07 pending todo (frontmatter in RESEARCH B4) | exact |
| `.planning/debug/<slug>.md` | debug note, no fix | read-only investigation | `.planning/debug/runbook-bare-form-warning.md` | exact |
| `.planning/REQUIREMENTS.md` (FIX section, traceability, coverage) | requirements | hand edit | its own SPEED section (lines 36-43) and rows (108-111) | exact |
| `.planning/ROADMAP.md` (41.1 entry, bullet, progress row, execution order, coverage, Backlog 999.1) | roadmap | hand edit after `phase insert` | Phase 39.1 entry (lines 264-270), bullet line 148, progress row line 476 | exact |
| `.planning/STATE.md` (Roadmap Evolution) | state | append | the 39.1 line at STATE.md ~line 180 | exact |
| `.planning/seeds/SEED-261007-5pe-*.md` | seed | insert-only edit | itself (be11549 "Upstream context" block) | exact |
| `.planning/phases/41-todo-triage-seed-notes/41-check.sh` | validation script | grep checks | none (no `.sh` file under `.planning/phases` is tracked) | none |
| `.planning/phases/41.1-triage-fixes/` | phase dir | created by `phase insert` | 39.1 directory (`.gitkeep`) | exact |

## Pattern Assignments

### Closed todos (4 files, closed / already fixed)

**Analog:** `.planning/todos/completed/2026-09-02-retarget-adapt-03-to-soar-and-caveat-phase-33-gemini-outcome.md` (tail)

Mechanics: `git mv .planning/todos/pending/<f> .planning/todos/completed/<f>`, then append. Do not use `gsd_run todo complete` (adds `completed:`/`status:` frontmatter that no completed todo has). Commit precedent: 7a5589b.

Section style to copy (heading, then a paragraph or bullets naming what fixed it with file names):
```
## Closed (2026-09-11, Phase 34 plan 34-04)

All three items landed in Phase 34:

- **One (`SOAR_QUEUE` source value):** shipped earlier, in plan 32-01 Task 1 (`f03553a`), ...
```
Second precedent heading: `## Closed as overtaken (...)` in `todos/completed/2026-06-23-extract-site-telescope-mapping-...md:61`.

Phase 41 form (pinned in RESEARCH B4):
```
## Closed (2026-10-12, Phase 41 triage)

Closed: already fixed. <fixed-by sentence from CONTEXT closed table: WARN-05 / SPEED-03 / SPEED-01..04 / obsolete since Phase 35>.
```
Append at end of file; leave frontmatter alone.

### Triaged todos still in `pending/` (fix-now, park)

**Analog:** the `## Closed` section above for placement (append at end, after `## Solution`); layout pinned by RESEARCH B4 so checks can grep it:
```
## Triage (Phase 41)

Disposition: fix now → FIX-03, Phase 41.1
Reason: <one-line reason from .planning/TRIAGE-v2.5.md>
Decided: 2026-10-12 (Phase 41 triage)
```
Parked files use `Disposition: park`. Frontmatter of existing pending todos (do not edit):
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
Body headings: `## Problem`, `## Solution`. FIX numbering: CONTEXT table order, #1 to FIX-01 through #13 to FIX-13; D-08 fix-now outcomes become FIX-14 onward.

### New cancelled-cadence todo (D-07)

**Analog:** any 2026-10-07 pending todo for frontmatter and the `## Problem` / `## Solution` body. Filename `2026-10-12-<slug>.md` (get date and timestamp from `gsd_run query init.todos`, slug from `gsd_run query generate-slug "<title>" --raw`, capped near 60 chars). Suggested `area: observation-projector`. Use `created` as an ISO timestamp. Say `[C]` not `[X]`: `status_vocabulary.py` maps CANCELED to `[C]`, WINDOW_EXPIRED to `[X]` (RESEARCH C1; CONTEXT D-07 has a slip). Omit `audit_acknowledged` (the 2026-10-08 todo omits it too).

### `.planning/debug/<slug>.md` (no-fix debug note)

**Analog:** `.planning/debug/runbook-bare-form-warning.md` (stays at top of `debug/`, not `resolved/`).

Frontmatter and skeleton to copy:
```
---
status: diagnosed
trigger: "pass, but add the WR-01 sentence"
created: 2026-10-08T00:00:00Z
updated: 2026-10-08T00:10:00Z
---

## Current Focus
hypothesis: CONFIRMED -- ...
bug_class: bohrbug
...
## Symptoms
expected: ...  actual: ...  errors: ...  reproduction: ...  started: ...
## Eliminated
## Evidence
- timestamp: 2026-10-08T00:00:00Z
  checked: <file/lines or query>
  found: <one or two lines, counts not bodies>
  implication: ...
## Resolution
root_cause: ...
fix: (not applied -- find_root_cause_only)
verification:
oracle_type:
files_changed: []
```
Add three extra Resolution keys (RESEARCH B5) so checks can grep: `disposition_cancelled_cadence:`, `disposition_failed_aborted_window:`, `disposition_backlog_999_1:`, each `fix now | park | drop — <reason>`. Read the dev database only via `sqlite3.connect('file:...src/fomo_db.sqlite3?mode=ro', uri=True)` plus `PRAGMA query_only = ON`, run as `python3 -I` from outside the repo; record sha256 of the file before and after. Never import Django or `solsys_code`. Template: `.claude/gsd-core/templates/DEBUG.md`. Evidence entries use the timestamp/checked/found/implication form shown.

### `.planning/TRIAGE-v2.5.md`

**Analog:** `.planning/v2.4-INTENT-REVIEW.md` for the root-level note style: H1 title, a **Purpose:** paragraph, a **How to use it:** paragraph, a "Prepared <date> at HEAD `<sha>` (branch `...`)" line, then `---`-separated sections.
```
# v2.4 Intent Review — design decisions vs what was built

**Purpose:** a human check, before `/gsd-complete-milestone`, ...
**How to use it:** ...
Prepared 2026-09-22 at HEAD `07042b8` (branch `issue37-telescope-runs-calendar`).

---
```
Content rules from CONTEXT: one table row per item (20 on disk plus the new D-07 todo plus backlog 999.1) with disposition (fix now / drop / park / Closed: already fixed), one-line reason, FIX-NN id for fix-now rows; must state D-03 (single Phase 41.1, plans grouped by module, no 41.2); say "20 on disk, plus the new cancelled-cadence todo" (STATE.md Deferred Items lists 19 only). Expected pending count afterwards: 17 baseline (20 + 1 - 4). Plain English per CLAUDE.md (no "upsert", no "shape").

### `.planning/REQUIREMENTS.md`

**Analog:** its SPEED section and rows.
Section heading and source line (SPEED precedent; D-13 fixes the text `### Triage fixes (FIX)`):
```
### Test-suite speed (SPEED) — Phase 39.1, inserted 2026-10-09
...
- [x] **SPEED-01**: `telescope_runs.sun_event()` memoises ...
```
New section goes after `### Todo triage (TRIAGE)` and before `## v2 Requirements`:
```
### Triage fixes (FIX) — Phase 41.1, inserted 2026-10-xx

Source: `.planning/TRIAGE-v2.5.md` (Phase 41), one requirement per fix-now item; each cites its source todo file.

- [ ] **FIX-01**: <observable behavior>. (Source todo: `<filename>`.)
```
Traceability rows (`| Requirement | Phase | Status |`), inserted after `| TRIAGE-03 | Phase 41 | Pending |` and before `| REVERIFY-01 |`:
```
| FIX-01 | Phase 41.1 | Pending |
```
Also update the `**Coverage:**` totals (add `Phase 41.1: N`), the closing paragraph about FIX IDs, and the footer, which currently reads `*Last updated: 2026-10-09 — SPEED-01..04 added for inserted Phase 39.1 (Test-Suite Speed-Up)*`. No gsd-tools verb adds requirements. Each line must state a verifiable behavior.

### `.planning/ROADMAP.md` (41.1 insertion, 999.1 move)

**Analog:** the Phase 39.1 entry, hand-finished after the verb (lines 264-270):
```
### Phase 39.1: Test-Suite Speed-Up (INSERTED)

**Goal**: ...
**Depends on**: Phase 39 (inserted after it by the developer so ...)
**Requirements**: SPEED-01, SPEED-02, SPEED-03, SPEED-04
**Source**: pending todo `.planning/todos/pending/2026-10-08-...md`, ...
**Scope note**:
```
Steps: run `gsd_run phase next-decimal 41` (expect `41.1`, `existing: []`), then `gsd_run phase insert 41 "Triage Fixes"` once only (a second run makes 41.2). The verb writes placeholders (`**Goal:** [Urgent work - to be planned]`, `**Requirements**: TBD`, `**Plans:** 0 plans`, `- [ ] TBD`) just before `### Phase 42:`; overwrite them with `**Goal**`, `**Depends on**: Phase 41`, `**Requirements**: FIX-01..NN`, `**Source**: .planning/TRIAGE-v2.5.md`, `**Scope note**` (cite D-03), `**Plans**: TBD`. Hand edits the verb skips:
- checklist bullet, same form as line 148: `- [ ] **Phase 41.1: Triage Fixes (INSERTED)** - ...`, between the 41 and 42 bullets;
- progress row, same form as line 476: `| 41.1. Triage Fixes (INSERTED) | v2.5 | 0/TBD | Not started | - |`;
- Execution Order (line 430): replace "→ (inserted 41.1, if triage marks anything fix-now) →" with the plain fact;
- Coverage line (487): add `FIX-01..NN → 41.1 (inserted 2026-10-xx)` and drop the "if the triage marks any item fix-now" wording.

Backlog 999.1 (hand edit; do not use `phase remove`). Entry today:
```
### Phase 999.1: Follow-up — Phase 37.1 deferred UAT follow-up: Test 1 (BACKLOG)
**Follow-ups:**
- [ ] Test 1: Some way of designating part-completed observations ... ('[P]' ... or '[o]' for part observed?) ...
```
fix now: delete the block, leave `## Backlog` heading, cite "backlog Phase 999.1 (moved here)" in 41.1; park: add `- Triage (Phase 41): parked — <reason>`; drop: delete it and record in the triage note. Marker home if fixed later: `solsys_code/status_vocabulary.py` (`DisplayState`, `MARKER`, `state_for_title`).

### `.planning/STATE.md`

**Analog:** the 39.1 line under `### Roadmap Evolution`:
```
- Phase 39.1 inserted after Phase 39: Test-Suite Speed-Up: memoise sun_event(), ... (source: todo 2026-10-08) (URGENT)
```
Use `gsd_run query state.add-roadmap-evolution --phase 41.1 --action inserted --after 41 --note "..." --urgent`. Do not run `state.patch` (it would move the current phase to 41.1 while Phase 41 is still active).

### Seed `SEED-261007-5pe-*.md`

**Analog:** itself. Insert two bullets immediately after the `**Outcome:**` bullet (about line 53) and before `### What this means for the seed` (line 55). Insert-only, leave frontmatter (`status: dormant`) alone. Keep the D-15 sentence byte-for-byte:
```
- **Expected release:** none announced; per-user proposal selection on `LCOFacility` is under consideration with no date. (Confirmed 2026-10-12, Phase 41: the developer has no newer Slack content.)
- **Who is driving a proposal model:** no one upstream. Carrie Holt raised the question and Joey Chatelain answered for TOM Toolkit; no proposal model, API or issue was proposed.
```
Existing bullet style in the block: `- **Who:** ...`, `- **The question:** ...`, `- **Upstream's position:** ...`, `- **Outcome:** ...`.

## Shared Patterns

### Commit hygiene
Source: CLAUDE.md, project memory, RESEARCH B7. Stage explicit paths only (`git add <path> ...`). `proposal_KEY2026B-004.json` and `reqgroup_2682493.json` are untracked and not gitignored, so `git add -A` or `git add .` would stage them. Planning-only commits: `SKIP=django-test git commit`. The orchestrator commits, not the plans. Verify `git branch --show-current` first (`issue37-telescope-runs-calendar`).

### gsd-tools call
```bash
gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }
```
Post-insert checks: `gsd_run roadmap get-phase 41.1` (found true), `gsd_run roadmap validate` (`{"warnings": []}`), `ls -d .planning/phases/41.1-*`.

### Plain wording
All new text avoids "upsert" and "shape" (CLAUDE.md planning-doc terminology).

## No Analog Found

| File | Role | Data Flow | Reason |
|---|---|---|---|
| `.planning/phases/41-todo-triage-seed-notes/41-check.sh` | validation script | grep checks | No tracked `.sh` under `.planning/phases` and no earlier phase check script. Build from RESEARCH.md's validation checks V1-V9 (RESEARCH.md lines 473-836 were not read here; planner should read its Validation section). Use plain `grep -c` / `git diff` assertions on the pinned layouts above (`## Closed (`, `## Triage (Phase 41)`, `Disposition:`, `### Triage fixes (FIX)`, `| FIX-NN | Phase 41.1 |`, `disposition_*` keys, no removed lines in the seed diff, empty `git diff --stat` for `*.py`, sha256 of `src/fomo_db.sqlite3` unchanged). |

## Metadata

**Analog search scope:** `.planning/` (todos, debug, seeds, ROADMAP, REQUIREMENTS, STATE, v2.4-INTENT-REVIEW), 41-CONTEXT.md, first 472 lines of 41-RESEARCH.md
**Pattern extraction date:** 2026-10-12
