# Phase 43: Second sync with main - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-20
**Phase:** 43-Second sync with main
**Areas discussed:** Re-verification after merge; Which main, and when to stop; PR #43 and the CI proof;
main's deploy guide + runbook; A dependency fails on Python 3.14; Database move to tomtoolkit 3.2.2

---

## Re-verification after merge

### Where the re-runs live

| Option | Description | Selected |
|--------|-------------|----------|
| Separate phase after 43 (Recommended) | Phase 43 is the merge, floors, ruff and CI only and ends with its own verification; a new phase re-runs the stale reports against the frozen tree | ✓ |
| Closing plans of Phase 43 | One phase: sync, freeze, then the re-runs as its last plans (the Phase 42.1 layout) | |
| No re-runs, override close | Close v2.5 on an override and record the staleness in MILESTONES.md | |

**User's choice:** Separate phase after 43

### How a report whose files changed only through ruff's rewrite is treated

| Option | Description | Selected |
|--------|-------------|----------|
| Delta re-runs on tool-only commits (Recommended) | Phase 43 keeps the rewrite in commits holding only the tool's output; truths resting on files changed only there are carried forward with git-diff evidence | ✓ |
| Full re-derivation for every report | Every stale report re-verified from scratch at the frozen head | |
| Pure commits now, depth decided later | Tool-only commits kept, delta or full left to the later phase's discussion | |

**User's choice:** Delta re-runs on tool-only commits

### The five archived v2.4 reports

| Option | Description | Selected |
|--------|-------------|----------|
| Re-run them too, as deltas (Recommended) | Same delta rule, reusing Phase 42's packets, brief and 42-check.sh | ✓ |
| Record, do not re-run | MILESTONES.md says they were current at the Phase 42.1 head and went stale through the sync | |
| Re-run only if non-tool changes hit | A report is re-run only when a covered file changed outside the tool-only commits | |

**User's choice:** Re-run them too, as deltas

### When the roadmap is put right

| Option | Description | Selected |
|--------|-------------|----------|
| Now, before planning 43 (Recommended) | Add the re-verification phase with /gsd-phase and reword the two untrue locked constraints after this discussion | ✓ |
| As a task inside Phase 43 | Phase 43's plans carry the roadmap edits as their last task | |
| When Phase 43 closes | Leave the roadmap until the sync's real effect on the reports is known | |

**User's choice:** Now, before planning 43
**Notes:** Scouting before this area: `uvx ruff@0.17.6` under py311 reports 921 `timezone.utc` findings on
the branch (47 Python files), so most reports go stale whichever way the sync is done.

---

## Which main, and when to stop

### Which commit is merged

| Option | Description | Selected |
|--------|-------------|----------|
| main's head at merge time (Recommended) | The merge task fetches and records the hash; conflicts re-derived if main moved past e232274e | ✓ |
| Pin to e232274e | Merge exactly the commit scouted at discuss time | |
| Head at planning time | The planner pins whatever main is when /gsd-plan-phase 43 runs | |

**User's choice:** main's head at merge time

### Open PRs #81 and #68 on main

| Option | Description | Selected |
|--------|-------------|----------|
| Do not wait | Merge whatever main is; include either PR if it has landed | ✓ |
| Wait for both | Hold the merge until #81 and #68 are on main | |
| Keep them off main until v2.5 closes | The developer holds both unmerged until the milestone is done | |

**User's choice:** Do not wait

### A main commit that lands after Phase 43's merge

| Option | Description | Selected |
|--------|-------------|----------|
| Phase 43's merge is the last (Recommended) | v2.5 closes on main as merged; later commits are the next milestone's | |
| One catch-up before re-verification | Fetch once more before the freeze and merge again if main moved | |
| Decide at the time | No rule; requirements still worded against the merge-time hash | ✓ |

**User's choice:** Decide at the time

### When the developer is told main has moved

| Option | Description | Selected |
|--------|-------------|----------|
| Before the re-verification freeze (Recommended) | One check at the start of the re-verification phase, with the commit list, then the developer's choice | ✓ |
| At every phase boundary | At Phase 43's verification, the re-verification start, and before /gsd-complete-milestone | |
| No built-in check | The developer watches main | |

**User's choice:** Before the re-verification freeze

---

## PR #43 and the CI proof

### When the snapshot is pushed

| Option | Description | Selected |
|--------|-------------|----------|
| In Phase 43, once green locally (Recommended) | Last plan re-snapshots issue37-code-only and requires green CI; failures fixed before the freeze | |
| Once, after re-verification | One push of the final tree | |
| Both | Push in Phase 43 for the CI proof, and again at the close only if non-planning files changed | ✓ |
| No push in v2.5 | PR #43 stays at the 2026-10-09 snapshot | |

**User's choice:** Both

### Where Python 3.14 is first tried

| Option | Description | Selected |
|--------|-------------|----------|
| Local 3.14 venv before the push (Recommended) | A throwaway 3.14 environment runs the unit suite before the snapshot is pushed | ✓ |
| CI on the PR push | The push is the first trial of 3.12 and 3.14 | |
| Local 3.12 and 3.14 venvs | Both matrix versions the developer machine does not use are tried locally | |

**User's choice:** Local 3.14 venv before the push

### PR #43's description

| Option | Description | Selected |
|--------|-------------|----------|
| Short v2.5 update (Recommended) | Keep the v2.4 sections, add a short v2.5 section, replace the draft line; developer approves | ✓ |
| Only fix the draft line | Change the one sentence naming Phases 39-42 | |
| Leave it until the milestone closes | Phase 43 pushes code only | |

**User's choice:** Short v2.5 update

### The working branch (398 commits ahead of origin)

| Option | Description | Selected |
|--------|-------------|----------|
| Push at the snapshot checkpoint | Plain push at the same approval checkpoint as the snapshot | ✓ |
| Leave it to me | Phase 43 does not push the working branch | |
| Push before the merge too | A push before the merge as a restore point, and again at the checkpoint | |

**User's choice:** Push at the snapshot checkpoint

---

## main's deploy guide + runbook

Not selected in the first round; chosen when more gray areas were offered.

### How the two are left

| Option | Description | Selected |
|--------|-------------|----------|
| Short cross-references only (Recommended) | A sentence each way, no restructuring | |
| Leave them separate | Pure sync, runbook not edited | |
| Reconcile them | One procedure: one crontab example with both lines, shared wording stated once | ✓ |

**User's choice:** Reconcile them

### Which page owns what

| Option | Description | Selected |
|--------|-------------|----------|
| Deploy guide = host, runbook = calendar (Recommended) | The guide owns host setup and gains a short unattended section; the runbook keeps its tested steps and links back | ✓ |
| Runbook owns unattended setup fully | The runbook stays self-contained; main's guide gets one link | |
| Move host setup into the deploy guide | The runbook's fresh-host steps move; its gate tests are rewritten | |

**User's choice:** Deploy guide = host, runbook = calendar

### The crontab example and its lock-directory wording

| Option | Description | Selected |
|--------|-------------|----------|
| Yes, fix it in the same edit (Recommended) | Add the refresh_obscodes line and bring the /var/lock/fomo wording in step with runbook step 1 | ✓ |
| Add the line only | The lock-directory wording stays as recorded tech debt | |
| Keep two separate examples | The crontab example is not touched | |

**User's choice:** Yes, fix it in the same edit

### Proof under gunicorn

| Option | Description | Selected |
|--------|-------------|----------|
| Hand-run on another port (Recommended) | gunicorn started by hand from this checkout, DEBUG=False, collected static files; the developer looks | ✓ |
| Automated checks only | Tests on the middleware order and collectstatic | |
| No proof in Phase 43 | The pages are reconciled as text | |

**User's choice:** Hand-run on another port
**Notes:** Scouting found `fomo.service` already running on this machine from `~/git/fomo_fresh` on port
6729, so `deploy/install_service.sh` is never run from this checkout.

---

## A dependency fails on Python 3.14

| Option | Description | Selected |
|--------|-------------|----------|
| Stop and ask (Recommended) | The executor stops at a checkpoint with the failure and the choices | ✓ |
| Bound the version, then go on | The executor may add the narrowest version bound and continue | |
| 3.14 stays out of the matrix | The branch's matrix drops 3.14 as a recorded divergence | |

**User's choice:** Stop and ask
**Notes:** `main`'s CI is already green on 3.14, so the risk is the branch's own code and the three
branch-only packages.

---

## Database move to tomtoolkit 3.2.2

### How the database is migrated

| Option | Description | Selected |
|--------|-------------|----------|
| Trial on a copy, then the real one (Recommended) | Migrate a scratch copy first, check it, then back up and migrate the real database | ✓ |
| Phase 38's recipe as it was | Back up, migrate the real database, check | |
| Trial on a copy only | The real database is left for the developer | |

**User's choice:** Trial on a copy, then the real one

### An existing user left on SIDEREAL

| Option | Description | Selected |
|--------|-------------|----------|
| Stop and show me (Recommended) | The executor stops with the rows | |
| Set them and record it | Set to NON_SIDEREAL, record which rows changed, go on | ✓ |
| Leave each user's value | Only the AnonymousUser row must be NON_SIDEREAL | |

**User's choice:** Set them and record it

### The cron pause

| Option | Description | Selected |
|--------|-------------|----------|
| One short window (Recommended) | Trial in a separate environment while cron ticks; one task pauses, upgrades, migrates, restores | ✓ |
| Phase 38's way | Paused at the merge, restored after the migrate a plan or two later | |
| Short window, and I pause the check | As the first, with a checkpoint so the developer pauses the healthcheck | |

**User's choice:** One short window

---

## Raised by the developer during the discussion

### Healthcheck failure emails

The developer asked whether several healthcheck failure emails came from the verifier's work. They did
not: 18 of 87 unattended ticks on 2026-12-20 exited 1 at `status_refresh`, each a slow LCO read that
succeeded on re-check, starting on 2026-12-18 after Phase 42.1's 10-second portal timeouts landed.

| Option | Description | Selected |
|--------|-------------|----------|
| Record a todo, carry on (Recommended) | A todo with the evidence; the discussion continues | ✓ |
| Pause here and debug it now | Stop the discussion and run /gsd-debug | |
| Carry on, no record | Nothing written | |

**User's choice:** Record a todo, carry on

### Phase 34's open human item

The developer reported watching https://observe.lco.global/requests/4483480 do the full `[Q]` → `[S]` →
`[O]`. The open item names record 4463881. A question offering three ways to record it was answered
"Wait for 4463881" by mistake while the developer was trying to type; the developer then said in a
message: "I don't think there was anything specific about 4463881 it was just a handy example at the time
of a real Observing Request that might get observed. The watched transition 4483480 can be treated as
equivalent."

**User's choice:** 4483480 is equivalent. Evidence saved in
`.planning/milestones/v2.4-phases/34-the-observation-projector-trigger/34-HUMAN-ITEM-1-EVIDENCE-4483480.md`;
the archived report, its UAT file and MILESTONES.md were not edited.

---

## Claude's Discretion

- Requirement IDs (SYNC-09 onward, minted at planning).
- Order of the follow-up commits after the merge.
- How the gunicorn hand-run gets `DEBUG=False`, its port and its database.
- How long backups, the scratch copy and throwaway environments are kept.
- Codebase maps and `docs/installation.rst` wording.
- Which CI jobs count as "green" (all of the PR's checks).
- "What you look at by eye" was offered as an area and not selected; folded into the hand-run.

## Deferred Ideas

- Re-running the stale reports (the next phase).
- A third sync with `main` (no rule; decided at the check before the re-verification freeze).
- The healthcheck alert noise (todo of 2026-12-21).
- Closing Phase 34's human item in its report (the re-verification phase).
- The rest of the v2.5 audit's tech-debt list.
