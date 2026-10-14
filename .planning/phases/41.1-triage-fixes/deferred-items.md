# Phase 41.1 deferred items

Out-of-scope findings logged by executors (not fixed in the plan that found them).

## From 41.1-04 (FIX-02)

- **Staff-action warning wording (`solsys_code/campaign_views.py` `_message_reconcile_side_effects`, about line 621).**
  The `legacy_deleted` warning reads "N leftover per-night calendar entr(y/ies) deleted -- this run now keeps a single
  whole-window entry." Since FIX-02 the same counter also covers a run's own whole-window `RUN:{pk}` container deleted
  after the run went back to per-night entries, so for that case both halves of the sentence are false. It only shows
  when a staff action (approve, resolve site, mark cancelled, mark weather failure) is the first reconcile after an admin
  re-classification, which is rare because the unattended tick reconciles every 15 minutes. Not changed in 41.1-04:
  `campaign_views.py` is outside the plan's files and the UI-SPEC lists FIX-02 as "no screen changes". Suggested fix:
  reuse the command's direction-neutral wording ("leftover calendar entr(y/ies) deleted -- left over from a calendar
  form this run no longer uses") and update `test_campaign_approval.py`'s `'leftover per-night calendar entry'`
  assertion.
- **Runbook skip-the-night paragraph (`docs/runbooks/telescope_runs_calendar.rst`, "The rule applies whether or not the
  reconciler had already made its own entry for that night", about line 1895).** It still says a superseded reconciler
  entry "is released (never deleted) back into the attribution queue". That describes the Phase 33 skip rule, which has
  had no caller since Phase 35 (`_attributed_nights()`; `skipped_nights` is permanently 0), so the paragraph was already
  stale before FIX-02; after FIX-02 it also contradicts "`detached` is always 0". Needs a rewrite against the current
  `ALLOC:` handoff behavior rather than a one-word fix.
- **Attribution worklist reason input is narrow (found in 41.1-07 Task 2, pre-existing).** At Playwright's default
  1280px viewport the per-candidate reason input (`input[name="reason"]`, `attribution_queue.html`) renders about 31px
  wide: the 7-column worklist table leaves the action cell little room and the `form-control` shrinks inside its
  `d-flex` form. Measured before this plan's markup (scratch run with the D-13 CSS and the badge removed): about 36px, so
  the narrowness predates 41.1-07; the High badge beside the sole-High checkbox costs about 4px more. The page has no
  horizontal scroll (scrollWidth 1280 = clientWidth). The placeholder "Why doesn't this candidate match? (required)" is
  not readable at that width. Not changed here: outside the UI-SPEC Surface 4 contract (heights only, "the 7-column
  layout" kept). Suggested fix: give the reason input a `min-width` (for example 12rem) in the page-scoped CSS, or move
  the action form to its own row under the evidence cells.

## From 41.1-09 (FIX-08, FIX-12, FIX-15)

- **`backfill_lco_observation_records` still prints exception text (pre-existing).** Its post-create status refresh
  writes `Failed to refresh status for observation_id=...: {exc}` to stderr
  (`solsys_code/management/commands/backfill_lco_observation_records.py`, about line 405), so a caught exception's
  message reaches the operator's terminal, against the D-17 class-name-only rule the link-failure lines follow. It dates
  from 2026-07-22 and was declared out of scope in 37.1 (T-37.1-17, 37.1-SECURITY.md). Not changed in 41.1-09: the plan
  touches this command only for its link counts and `request_site`. The command is manual (the unattended runner never
  calls it). Suggested fix: write `type(exc).__name__` instead and add a test that the message never appears.

## From 41.1-11 (FIX-12)

- **An `LSC-1m0` event gets no site-tier attribution score (plan truth not met as written; developer decision).**
  41.1-11's must-have truth and RESEARCH P5 expected the attribution matcher's site tier to fire for an `LSC-1m0`
  event (a run at LSC matches, a run at another site does not). It does not: `telescope_match_score()` reaches the site
  tier only through `LCO_SITE_CODE_TO_OBSCODE`, which holds `coj` alone and whose comment forbids adding a site with
  more than one telescope (`lsc`, `cpt`, `elp`, `tfn`, `ogg` each host a 1m0 and a 0m4, with several MPC obscodes per
  site). So `LSC-1m0`, `CPT-1m0` and the other multi-telescope request tokens fall through to the aperture-class
  comparison, scoring `TELESCOPE_MATCH_APERTURE_ONLY` against a matching class whatever the run's site, and their
  evidence never names an obscode. `COJ-1m0` does reach the site tier. This is not a wrong evidence string, so the
  matcher was left unchanged (41.1-11 Task 2 pins the actual behavior in
  `TestRequestTokenTelescopeEvidence`). Adding a site tier for these tokens needs a verified set of obscodes per LCO site
  (for example a site-code -> obscodes table, read off the live `Observatory` rows) -- a data decision for the
  developer, suggested for 41.1-14's checkpoint or a follow-up.

## From 41.1-13 (FIX-09, lifecycle notebook re-run)

- **The scratch-database notebooks share Django's file cache with a development server (pre-existing).**
  `src/fomo/settings.py` sets `CACHES` to a `FileBasedCache` in `tempfile.gettempdir()` (`/tmp`), and
  `setup_scratch_django` routes only the database, not the cache. So a notebook page read (tally, roll-up, gap
  analysis) can read an entry a development server wrote for the same key, and leaves its own entries behind for
  up to the entry's timeout; the keys are built from pks that the scratch database reuses (campaign 1, run 1, ...).
  41.1-13 kept its own new cells out of it with a private in-memory cache (`demo_cache` in
  `campaign_lifecycle_demo.ipynb`), but the older cells of that notebook and the other scratch notebooks still use
  the file cache. Not changed here: a fix belongs in `docs/notebooks/fomo_nb_utils.py` (for example pointing
  `CACHES` at a `LocMemCache` before `django.setup()`), and a behavior change to the helper re-executes all eight
  pre-executed notebooks (CLAUDE.md paired-docs map). Suggested for a follow-up quick task.
