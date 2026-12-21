# PR #68 code review findings

Hand-off for a fresh session. These are the findings of a `/code-review max` run on
[PR #68](https://github.com/lsst-sssc/fomo/pull/68) ("Multi-site visibility windows and cadence
midpoint for non-sidereal targets"), branch `feature/visibility-windows` at `b937bd34`, compared
with `origin/main` at `fc9ced0b`. The review ran on 2026-11-12.

**Status: all 15 findings are fixed; the smaller items listed after them are not.** Nothing was changed in the repo
by the review itself. Line numbers refer to `b937bd34` and will drift as fixes land; tick items off
here as they are done.

A separate session re-checked every finding on 2026-11-17 and found that all 15 hold. See
[Independent verification](#independent-verification-2026-11-17) at the end for what was and was
not confirmed.

The companion document is `docs/plans/visibility_windows.md` (the design and hand-off for the
branch itself).

## How to use this

- Work on `feature/visibility-windows` (run `git branch --show-current` first). Do not work in
  `../fomo_fresh`.
- Each finding has a reproduction. Turn it into a failing test before fixing, in
  `solsys_code/tests/test_visibility.py`, `test_views.py` (`TestNonsiderealTargetPlan`) or
  `test_ephem_utils.py`.
- The standard test target is (33933); its elements are in
  `solsys_code/tests/test_plan_panel_functional.py`.
- Run `python manage.py test --exclude-tag functional` and `ruff check . && ruff format --check .`
  before committing.

## Suggested order

1. Findings 2, 4, 5, 6 and 7: small, and on or near the default path.
2. Findings 8 and 3: correctness of the reported window.
3. Finding 1: needs Tim's decision (process-wide lock or single-threaded gunicorn workers).
4. Findings 9 to 12, then 13 to 15.

This order is a suggestion from the session that ran the review, not something Tim has agreed.

## Findings, most severe first

### 1. Unsynchronised SPICE calls from threaded workers — `solsys_code/ephem_utils.py:566`

- [x] Fixed with a process-wide lock (Tim's choice): `compute_ephemeris` holds `_EPHEMERIS_LOCK`
  for the whole calculation, which covers the Plan panel and the Ephemeris view. Each gunicorn
  worker process has its own SPICE state and its own lock, so `workers` sets how many ephemerides
  run at once. Checked with threads in one process, not under gunicorn itself.

`compute_ephemeris` makes thousands of unsynchronised CSPICE calls (sorcha's
`barycentricObservatoryRates`, `convert_target_to_layup`), and the Plan panel runs it for up to six
sites inside the target-detail request. Two overlapping computations in one multi-threaded gunicorn
worker corrupt SPICE's global state.

- `deploy/gunicorn.conf.py` sets `worker_class = 'gthread'`, `threads = 4`; `runserver` is threaded
  too.
- Two Plan requests, or a Plan and an `/ephem/` request, overlapping in one worker (two users, two
  tabs, a double-click) give one of:
  - spurious `SpiceUNPARSEDTIME` / `SpiceBADTIMESTRING` 500s;
  - a plan with silently wrong samples (one sample off by 15° of margin);
  - CSPICE aborting the whole worker with `SPICE(BADSUBSCRIPT)` (exit 134, every in-flight request
    lost).
- Reproduced by calling `get_nonsidereal_visibility` from 2 and 4 threads; serial runs are
  repeatable.
- The race pre-dates the PR in the old Ephemeris view (about 20 rows per request). The PR raises
  exposure to 600–1800 rows (0.3–2 s) per GET on the target page, reachable anonymously for `OPEN`
  targets.
- Fix: a process-wide lock around the SPICE/ASSIST section, or single-threaded workers.

### 2. Same start and end date gives a 500 — `solsys_code/templatetags/visibility_extras.py:193`

- [x] Fixed. The form takes the same start and end to mean the one day from then, and the tag no
  longer counts zero-width intervals (a range shorter than the sampling step still gives one
  sample, and now shows the "not observable" message instead of a 500).

Entering the same Start and End date yields one sample. If it is observable, `visibility_windows`
returns a zero-width interval that passes `if intervals:` in the tag, but `cadence_window` filters
it out and raises `ValueError`.

- Reproduce: `GET /targets/<pk>/?start_time=2025-05-10&end_time=2025-05-10&airmass=3` for (33933)
  gives `ValueError: No intervals to build a cadence window from` (`visibility.py:216`).
- The form only rejects end < start. `_run_interval` does not extend a run that is both the first
  and last sample. The tag's guard tests list non-emptiness while the callee tests `end > start`.
- Picking the same date in both boxes is the natural way to ask for one night.
- When that single 00:00 UTC sample is not observable (e.g. `&sites=cpt`, where the window opens at
  17:14 UT) the page instead says "Target is not observable from the selected sites in this date
  range", which is also misleading.

### 3. Long ranges invent windows — `solsys_code/templatetags/visibility_extras.py:126`

- [x] Fixed with a cap (Tim's choice): the form rejects a date range longer than 7 days
  (`MAX_PLAN_RANGE` in `forms.py`), and the step never exceeds 30 minutes. For 7 days at 30 minutes
  the sample limit went from 300 to 337 per site (`MAX_SAMPLES_PER_SITE`); six sites over 7 days
  took 0.55 s against 0.47 s at the old 35 minutes. Seven days is about LCO's scheduling horizon;
  longer-term visibility belongs to `feature/season-observability`. `sampling_interval` now counts
  the sample at both ends of the range, so it keeps to the limit exactly (it used to give one more,
  the "301 samples" item below). Direct callers of `get_nonsidereal_visibility` still choose their
  own step.

`sampling_interval` coarsens the step without limit and nothing caps the date range. For
multi-month ranges the step exceeds the nightly window (then a whole day), and `visibility_windows`
joins valid samples from different nights into multi-day "windows". The cadence window is bogus and
there is no warning.

Reproduce with (33933), `sites=lsc`, airmass 2.5, start 2025-05-10:

| Range | Step | Reported window |
|---|---|---|
| 1, 7, 30 days | up to 145 min | 1.7 h |
| 120 days | 580 min | 2.2 h |
| 180 days | | 2.8 h |
| 300 days | 1440 min (every sample at 00:00 UTC) | 24.0 h, "00:00–00:00 UTC, midpoint 12:00 ± 12.0 h" |
| 365 days | | 13.0 h |

`docs/visibility.rst` only says longer ranges "work but are sampled more coarsely" and that short
windows can be missed, not that false ones appear.

### 4. Blank airmass means 10, not 2.5 — `solsys_code/templatetags/visibility_extras.py:168`

- [x] Fixed. A blank box means 2.5 and the box starts at 2.5. At Tim's request the limit can also be
  switched off: 99 or more (`NO_AIRMASS_LIMIT`, the value astroquery's Horizons queries use for no
  cutoff) keeps every sample above the horizon. Because sec z runs to several hundred near the
  horizon, the airmass plot's axis is cut off at 3.86 (15° altitude, `MAX_PLOTTED_AIRMASS`); the
  cadence window still uses the limit asked for. Tim wants the reviewers' opinion on that cut-off.

The 2.5 default applies only when the `airmass` key is absent from the URL. The form renders the
box empty and submits `airmass=`, which cleans to `None` and falls through to the helpers' default
of 10. This contradicts `docs/visibility.rst` ("Defaults to 2.5").

- Reproduce: press Plan with Maximum Airmass left blank (its initial state).
  `?start_time=2025-05-10&end_time=2025-05-11&airmass=&sites=cpt` plots samples up to airmass 9.9
  (about 5.7° altitude) and reports "17:14–20:30 UTC (3.3 h)".
- The same URL with `airmass=2.5`, or without the key, reports "17:14–18:45 UTC (1.5 h)".
- No test sends `airmass=`.

### 5. No error handling around the pipeline — `solsys_code/templatetags/visibility_extras.py:179`

- [x] Fixed for the two cases below. The tag checks the orbital elements before computing and
  catches `SpiceyError` from the pipeline (logged as a warning); both show a message in the panel.
  Other exceptions still propagate, deliberately, so that bugs are not hidden.

The tag calls the ephemeris pipeline with no error handling and no validation beyond date order, so
any failure inside it turns the whole target detail page into a 500. Before the PR the page showed a
static "not supported" note.

- A `NON_SIDEREAL` target without `perihdist` / `epoch_of_perihelion`: pressing Plan raises
  `ValueError: Input values did not match the format class mjd` from `convert_target_to_layup`
  (`ephem_utils.py:102`). TOM requires only `mean_anomaly` and `semimajor_axis` for
  `MPC_MINOR_PLANET`, so manually created, CSV-imported or API-created targets qualify.
- A mistyped year, e.g. `start_time=2205-05-10`, or any date outside roughly 1850 to August 2099:
  `SpiceFRAMEDATANOTFOUND` / `SpiceSPKINSUFFDATA` from `ephem_utils.py:566`.
- The failing parameters stay in the bookmarkable query string.

### 6. Docs give the wrong cadence start — `docs/visibility.rst:71`

- [x] Fixed. The docs give the midpoint as the start and say that the first night gets only the
  second half of its window.

The docs tell users to set the LCO cadence request's start to `midpoint - jitter/2`. The LCO portal
centres every cadence window on `start + n*period` (± `jitter/2`, clipped at start), so that recipe
shifts each window half its width early. It also contradicts the `CadenceWindow` docstring ("first
window anchored at midpoint").

- Example: single-site window 23:45–08:00 (8.25 h, midpoint 03:52). Following the docs (start 23:45,
  period 24, jitter 8.25) LCO generates windows 19:37–03:52 each night. The second half of every
  real window is never requested and the first half of each requested window is unobservable.
- The start should be the midpoint itself.
- Checked against observation-portal's `expand_cadence_request`
  (`window_start = max(request_window_start - half_jitter, cadence['start'])`, then
  `request_window_start += period`).

### 7. Airmass 0 or negative gives a 500 — `solsys_code/visibility.py:103`

- [x] Fixed. The form field has `min_value=1`, and both helpers take the limit through one function
  (`_sec_z_limit`) that raises `ValueError` below 1. The two helpers were not merged.

`observability_margins` evaluates `asin(min(1.0, 1.0 / airmass_limit))` on an unvalidated user
value; the inherited `DecimalField` has no `min_value`.

- `?start_time=2025-05-10&end_time=2025-05-11&airmass=0` gives `ZeroDivisionError` via
  `ephem_utils.py:686`. A user might type 0 for "no limit".
- `airmass=-0.5` gives `ValueError: math domain error`.
- The same rule is encoded a second time in `airmass_samples`, which accepts these values (all
  `None`). For limits ≤ −1 the two disagree silently (samples `None`, margins positive).
- Fix: one function deriving both outputs, the limit validated once, and `min_value` on the form
  field.

### 8. Edge interpolation is wrong when the binding limit changes — `solsys_code/visibility.py:105`

- [x] Fixed. `observability_margins` now returns a `(target clearance, Sun clearance)` pair per sample
  and `visibility_windows` interpolates each one separately, taking the crossing nearest the valid
  sample. The pure case below is now exact, and the LSC 1.85 / 35-minute starts are within 4 s (the
  worst was 1746 s late). The accuracy claims in the docstring and `docs/visibility.rst` were
  corrected from a wider measurement: (33933) from LSC, CPT and COJ, seven nights from 2025-05-10,
  nine airmass limits from 1.3 to none, each edge compared with 1-minute sampling.

  | Step | Method | Median | 95% | Worst | Over 60 s |
  |---|---|---|---|---|---|
  | 15 min | before | 0.7 s | 79 s | 278 s | 5.6% |
  | 15 min | now | 0.6 s | 11 s | 15 s | 0% |
  | 30 min | before | 5.4 s | 215 s | 1198 s | 11.9% |
  | 30 min | now | 2.7 s | 38 s | 51 s | 0% |
  | 35 min | before | 7.4 s | 529 s | 1746 s | 13.1% |
  | 35 min | now | 3.6 s | 45 s | 72 s | 1.2% |

  The Plan panel's coarsest step is now 30 minutes (finding 3), so the 35-minute rows only matter to
  direct callers. What is left comes from interpolating each altitude linearly. Windows shorter than the step are
  still missed altogether (at 15 minutes, 2 of CPT's 6 windows at limit 1.8), which the docs
  already say.

Window edges are found by linearly interpolating `min(target clearance, Sun clearance)` between two
samples. That is wrong whenever the binding limit differs between the two samples: the edge lands
next to the valid sample. Short twilight-limited windows are shortened by up to nearly a whole
sampling interval, not the "few seconds" / "about 20 s" the docstring and docs claim.

- Pure-function case at 35-minute sampling with exactly linear altitudes (target 31.0° → 30.1°
  against a 30° limit, Sun −17.5° → −24.5°): the true window is 36.4 min long; `visibility_windows`
  reports 9.7 min (start 26.7 min late).
- With real ephemerides for (33933):
  - LSC, airmass limit 1.85, 35-minute step: start 29 min late.
  - CPT, limit 1.8, 15-minute step: end 278 s early.
  - 2.3% of edges are off by more than 60 s at 35 minutes.
- The error always shortens the window and hits the short evening/morning windows of
  low-elongation targets.
- Fix: interpolate each clearance separately and take the later (earlier) crossing. Then correct
  the accuracy claims in the docstring and `docs/visibility.rst` if they still do not hold.

### 9. Database writes while rendering a GET — `solsys_code/templatetags/visibility_extras.py:38`

- [x] Fixed by seeding (Tim's choice). The rows are now made once by a management command and the
  panel only reads them.
  - `python manage.py seed_lco_observatories` queries the MPC Observatory Codes API for the six
    codes in `LCO_SITES` through `MPCObscodeFetcher`. A row that already exists is updated in place
    (`to_observatory` takes an optional existing `Observatory`), which corrects the invented rows
    on any database where Plan had been pressed. A site that fails (no MPC data, a network error,
    or its MPC name already used under another code) is reported, the others are still done, and
    the command exits with an error.
  - `lco_observatories` no longer writes or asks the LCO facility for its site list, so removing
    LCO from `TOM_FACILITY_CLASSES` no longer breaks the page. If a selected site has no row, or a
    row without a position, the panel names the site and the command in place of the plots.
  - Run against the live MPC API on Tim's dev database on 2026-12-09: all six rows were updated in
    place (five invented ones and a genuine Z31 row) and the table stayed at 19 rows. The tests
    mock the query. A deployed database needs the same one-off run.
  - `docs/installation.rst`, `docs/deploy/gunicorn_systemd.rst`, `docs/visibility.rst` and
    `CLAUDE.md` name the new setup step. Tests make the rows from the bundled `ObsCodes.json.gz`
    (`solsys_code/tests/lco_observatories.py`).

`lco_observatories` runs `get_or_create` while rendering a GET. The first Plan request by anyone
(anonymous visitors included, for `OPEN` targets) inserts `Observatory` rows under real MPC codes
with invented names, a blank `short_name` and the LCO facility's rounded coordinates. Those rows
then block the MPC-sourced record.

- After one Plan GET the table holds e.g. `('W85', 'Cerro Tololo-LCO', short_name '', -30.167,
  -70.805, 2198 m)`.
- Observatories → Create for W85 then fails with "already exists" before MPC is queried. The row is
  offered in the Ephemeris site list and titles ephemerides "at  (W85)".
- `name` is unique but only in `defaults`, so an existing row called "Sutherland-LCO" under another
  code makes the request fail with `IntegrityError`.
- An existing row with NULL coordinates raises `TypeError` at `ephem_utils.py:678`.
- `get_service_class('LCO')()` at line 32 runs even when all six rows exist, so removing LCO from
  `TOM_FACILITY_CLASSES` is an `ImportError` 500.
- Unsaved `Observatory` instances work with both functions, so no write is needed.

### 10. One-day plans draw "All sites" and the midpoint a day late — `solsys_code/templatetags/visibility_extras.py:85`

- [x] Fixed (Tim's choice, from mock-ups of both drawings). The cadence window recurs every 24
  hours, so `cadence_figure` now draws its coverage and midpoint line in each day of the sampled
  range, cut off at the first and last sample (`repeat_cadence_window` in `visibility.py`). Only the
  first midpoint line is labelled, and the time axis spans the sampled range. `cadence_window` and
  the summary text are unchanged. Re-running the checks below against it: in the year of
  fortnightly one-day plans for each of the six sites, and in the one- and two-day cases listed,
  every real bar has the row under it and nothing is drawn outside the sampled range.

  The defect was re-checked on 2026-12-09, before the fix, for TFN and CPT, whose nights always straddle 00:00 UTC
  (the review tried only LSC and all six sites). (33933), airmass 2.5, 15-minute step:
  - One-day plans, one site: whenever the target is up across 00:00 UTC the site has two bars
    (00:00 to the end of one night, and the start of the next night to 24:00). The "All sites" row
    is drawn from the evening bar into the next day, past the last sample, and the morning bar has
    nothing under it. TFN on 2025-01-10: bars 00:00–06:36 and 21:26–24:00, row 10 Jan 21:26 →
    11 Jan 06:36, midpoint 11 Jan 02:01. CPT the same day: row 10 Jan 21:01 → 11 Jan 02:02.
  - Over a year of fortnightly one-day plans this happened in 8 of 19 for TFN, 9 of 16 for CPT, 1 of
    17 for LSC and none for ELP, OGG or COJ. It needs the target to be up at 00:00 UTC, not only the
    site to be dark, so TFN and CPT are not affected on every date (on 2025-05-10 the target sets
    before 00:00 UTC at both and the row lines up).
  - One-day plans, all six sites: worse than described above. On 2025-01-10 the row runs from
    10 Jan 21:01 to 11 Jan 17:34, so nearly all of it lies in the day after the sampled one. Six of
    the eight real bars have none of the row under them; only the CPT and TFN evening bars do.
    2026-08-10 is the same (row 10 Aug 21:03 → 11 Aug 19:21).
  - Two-day plans: the row sits under one real bar, but which night it lands on varies (from
    2025-05-10, TFN's first night and CPT's second). Bars of the other night, and part-nights cut
    off by the ends of the range, have nothing under them.
  - The window's times of day, length and midpoint are right in every case; only where the row and
    the midpoint line are drawn is wrong.
  - Shifting the row by whole days cannot fix a one-day plan that straddles 00:00 UTC: moved a day
    earlier it starts before the first sample. Hence the repeated row.

For a one-day plan the cadence chart draws the "All sites" row and the dashed midpoint line up to a
day later than the per-site bars they summarise, beyond the end of the sampled range.
`cadence_window` anchors the folded window at `t0 + start_phase` and `cadence_figure` plots it on
the same absolute time axis as the raw per-site windows.

- (33933), 2025-05-10 → 2025-05-11, airmass 3, LSC only: the LSC bars are 10 May 00:00–01:28 and
  10 May 23:22–24:00, but "All sites" is drawn 10 May 23:22 → 11 May 01:28 and the midpoint at
  11 May 00:25, past the last sample. The real 00:00–01:28 bar has nothing under it.
- With all six sites every site bar lies inside 10 May, but "All sites" runs to 11 May 10:43 with
  the midpoint at 11 May 01:59.
- The summary and annotation print HH:MM only, so the day shift is invisible in text.
- Two-day ranges line up. One night is the documented usual choice.

### 11. Sample grid drops the last sample and fails across leap seconds — `solsys_code/ephem_utils.py:671`

- [x] Fixed. The grid is built from datetimes with integer arithmetic. Timezone-aware datetimes are
  still converted to UTC and the times returned are still naive UTC.

The sample grid is built with astropy `Time` arithmetic.
`int(((Time(end_time) - start) / (interval * u.min)).decompose()) + 1` truncates a ratio that is
often a hair under the exact integer and drops the last sample. Stepping in SI seconds makes
`times.datetime` (line 684) raise for any range that crosses a leap second.

- `get_nonsidereal_visibility(target, sites, datetime(2025,5,10,12), datetime(2025,5,11,2), 15)`
  returns 56 samples ending 01:45 instead of 57 ending 02:00 (ratio 55.99999999999999).
  18:00 → 19:00 gives 4, not 5.
- Whole-day ranges are unaffected, so the form only hits this with a time of day in the URL, but
  the function is documented for direct use.
- `?start_time=2016-12-31&end_time=2017-01-01` gives `ValueError: Time 2017-01-01 00:00:00 is
  within a leap second but datetime does not support leap seconds` (500).
- Fix: build the grid from datetimes with integer arithmetic.

### 12. Empty airmass plot on coarse plans — `solsys_code/templatetags/visibility_extras.py:63`

- [x] Fixed with `mode='lines+markers'` and 4-pixel markers, on every plan. Rendered in headless
  Chromium: the 30-day LSC plan's 18 line paths all have zero length, so nothing was drawn before,
  and 18 markers are drawn now. The dots on that plot follow a slanted pattern that is an artefact
  of the 145-minute step, which is finding 3.

`airmass_figure` uses `mode='lines'`, which draws nothing for a valid sample with `None` on both
sides. Once the step is coarsened every nightly run can be a single sample, so the airmass plot is
empty although the trace is `visible=True` and a cadence window is reported under it.

- 30-day plan (145-minute step, the case `docs/visibility.rst` describes) for (33933) from LSC at
  airmass 2.5: 18 valid samples in 18 single-sample runs; rendered in headless Chromium the trace
  has zero drawn length and no markers.
- 1- and 7-day plans (runs of 2–5 samples) draw normally.
- `mode='lines+markers'` would show them.

### 13. Defects carried into the public `compute_ephemeris` — `solsys_code/ephem_utils.py:632`

- [x] Fixed, one item at a time. The first item below is done: `compute_ephemeris` uses the defaults (H = 22.0,
  G = 0.15) only when the value is `None`, so H = 0.0 and G = 0.0 are used as given. Tim notes that
  it was not a major problem in practice: no asteroid has H = 0.0 and one, (1580) Betulia, has
  G = 0.0. The second item is done too: `add_sky_motion` stores `sky_motion` as plain floats in the
  requested units (arcsec/min by default), so `to_csv()`, `copy().iterrows()` and `tolist()` work
  on the frame `compute_ephemeris` returns. The Ephemeris page is unchanged, since it already read
  plain floats out of `iterrows()`. The fourth item is done: a scalar `Time` gives a one-row
  ephemeris, identical to the one for a one-element array (it used to produce no rows, on which
  `add_sky_motion` then raised). The third item is done: `column_types` now names a type for every column (`str` for `ObjID` and
  `epoch_UTC`, `float` for the rest), so the object's name comes back as text. This matters beyond
  "33933": packed MPC designations are zero-padded ("00001" for Ceres in MPCORB.dat) and came back
  as the integer 1. An empty `Time` array now gives an empty, typed frame. A `defaultdict` with a
  float default was not enough for that, because pandas 3.1.1 ignores the default for a table with
  no rows. For three target names at a site and at the geocentre, the only change in the output is
  the `ObjID` type; every number and epoch is identical. The line was copied from sorcha
  (`simulation_driver.py:160`, still the same on its `main` and in 1.2.1), which hides the effect by
  casting `ObjID` to a string straight afterwards; no upstream issue was found.

These pre-date the PR but are now part of a public function.

- `abs_mag or 22.0` / `slope or 0.15` replace legitimate zeros. A target with G = 0.0 (which
  ingestion deliberately preserves) is computed with G = 0.15, and H = 0.0 becomes 22.0.
- The returned DataFrame holds `sky_motion` as an astropy `Quantity` column: `df.to_csv()` raises
  `TypeError`, `df.copy().iterrows()` raises `UnitConversionError`, and `df['sky_motion'].tolist()`
  raises `NotImplementedError`. The view only works because it iterates the untouched frame.
- `column_types = defaultdict(...).setdefault(float)` (line 548) is `None`, so dtypes are
  re-inferred from the CSV round trip; a target named "33933" comes back with `ObjID` as int64.
- A scalar `Time` raises `IndexError` from `add_sky_motion`.

### 14. Template override can drift from upstream — `src/templates/tom_targets/target_detail.html:1`

- [x] Fixed by keeping the copy and testing it (Tim's choice).
  `solsys_code/tests/test_template_overrides.py` compares the copy with the installed tomtoolkit
  template and fails if they differ in anything but the copy's leading comment, the
  `load visibility_extras` line and the two Plan-tab lines. A second test changes one upstream line
  and checks that the comparison notices. The upstream template is the same in tomtoolkit 3.1.1 and
  3.2.0 (the version installed here), so the test passes on both. It will fail in CI as soon as a
  tomtoolkit release changes that template, which is the intended warning. The project's two other
  overrides of TOM templates (`tom_common/index.html` and
  `tom_targets/partials/module_buttons.html`) pre-date this PR and are not covered.

A 156-line verbatim copy of tomtoolkit 3.1.1's `target_detail.html` is added to change three lines,
while `pyproject.toml` allows any `tomtoolkit>=3.1.0` and nothing detects drift.

- Templates in `DIRS` win over app templates. After any tomtoolkit upgrade the copy silently
  shadows upstream's page for every target, sidereal included. Upstream fixes and new tabs never
  appear, and a renamed tag becomes a `TemplateSyntaxError` on every target page.
- The copy already had to be re-synced once inside this PR (`ff7dd835`).
- Alternatives: mount the panel through TOM's `target_detail_tabs` app hook (works with the
  existing partial and tag function, but TOM calls the context function twice per page so it needs
  memoising), or keep the copy and add a test that diffs it against the installed template.

### 15. Each Plan response inlines two more copies of plotly.js — `solsys_code/templatetags/visibility_extras.py:196`

- [x] Fixed. The cadence figure is rendered with `include_plotlyjs=False`, so a plan adds one bundle
  to the page, not two (three on the page, not four). The Playwright test still finds the cadence
  bars. The page size was not measured again.

Both `offline.plot(..., output_type='div')` calls use the default `include_plotlyjs=True`.

- The non-sidereal target page is 9.17 MB without a plan (two bundles from upstream tags) and
  18.3 MB with one (four bundles).
- Passing `include_plotlyjs=False` for the cadence figure (the airmass div directly above it has
  already loaded Plotly) saves 4.57 MB. Both figures were checked to still draw.

## Smaller items, cut for the 15-finding cap

- **Geocentre keyed on a string.** `obscode == '500'` in `ephem_utils.py:507` and `forms.py:33`.
  MPC codes 244 and 248 have the same zero parallax constants and get a bogus Az/El by URL.
- **Per-site recomputation.** `get_nonsidereal_visibility` (`ephem_utils.py:680`) redoes
  site-independent work for each site. A reviewer's prototype that shares it ran 5.8× faster with
  identical output (494 ms → 85 ms for seven nights, six sites).
- **Rotation figure in the `compute_ephemeris` docstring.** It quotes 11.7′ and points to the
  test's recipe. That recipe pushes the pole through TETE to ICRS and so includes annual
  aberration. The pure precession-nutation rotation is 12.1′ and the docstring's own formula gives
  12.05′. The roughly 4% seasonal bias is hidden by the test's 0.002″/h tolerance. This bears on
  the ICRF versus of-date rate question the PR raises for reviewers.
- **Docs wording in `docs/visibility.rst`.**
  - "Short holes" understates the gaps: the six-site example has 4.5 h of holes, and its midpoint
    01:59 falls inside a 01:28–03:10 gap.
  - The `:class:` reference cannot resolve.
  - The code example raises `DoesNotExist` on a fresh database.
- **Test weaknesses.**
  - `assertAnglesWithin(..., scale=cos_alt)` skips NaN rows because the scale is a pandas Series.
  - `test_visibility_switches_on_after_close_approach` does not assert what its name says; LSC
    already has a window on 18 Sep 07:11–09:17, starting before closest approach.
  - The Playwright legend count passes with no line drawn.
  - The (33933) Target fixture is pasted four times.
- **`docs/plans/visibility_windows.md`.** It is a session hand-off containing an internal hostname
  and stale statements (175 tests; "not checked in a browser").
- **`CLAUDE.md`.** Its Layout note that the `src/templatetags/` libraries are "registered via
  INSTALLED_APPS" is false. That pre-dates this PR, which works around it without updating the
  note.
- **Minor.**
  - `visibility_windows` does not length-check `margins`.
  - `sampling_interval` can give 301 samples. (Fixed with finding 3.)
  - `cadence_figure` hard-codes the `qualitative.Plotly` colours.
  - Unticking every site selects all six.
  - `PlaywrightTestCase.setUpClass` leaks the env var if the browser launch fails.

## Checked and found fine

- The `compute_ephemeris` extraction is output-identical to the old view body.
- The vectorised `build_apco_context` matches the per-row path.
- The template override differs from tomtoolkit 3.1.1 only in the intended lines.
- Nothing still imports names removed from `solsys_code.views`.
- The `docs/conf.py` guard is correct in a real build.
- `ruff check` and `ruff format --check` pass.
- Both browser test classes are tagged `functional`.
- The six LCO MPC codes are right. (They are real codes at the right sites, which is all the position
  needs. On 2026-12-10 ELP's was changed from V38, a 0.35m, to V37, a 1m dome, so that every site with
  a 1m uses a 1m code; Haleakala has no 1m and keeps T04, a 0.35m. LCO's list is at
  <https://lco.global/observatory/sites/mpccodes/>.)

## How far to trust these

- Ten finder agents and a final gap sweep ran. The reviewer did **not** run the separate
  per-finding verifier pass the recipe calls for, after a rate-limit interruption.
- Findings 2, 3, 4, 5, 7, 8, 10, 11, 12, 13 and 15 were reproduced by the coordinating reviewer's
  own experiments (Django test client on an in-memory database, or the pure functions).
- Finding 1 was reproduced by three finder agents but not rerun by the coordinator.
- Finding 6 was checked against the public LCO observation-portal source, not against a live
  cadence request.
- Finding 9 was reproduced by finder agents; the coordinator confirmed the code path by reading.
- Finding 14 is a maintenance cost, confirmed by diffing the copy against the installed template.
- The experiment scripts were written to a session scratch directory under `/tmp`
  (`/tmp/claude-10007/-home-tlister-git-fomo/f503f9cb-c7db-4391-b132-57eb48c6ab6a/scratchpad/`,
  subdirectories `exp1`–`exp5`, `angle_*`, `sweep`). They are not in the repo and may be gone;
  rebuild reproductions from the descriptions above.

### Independent verification, 2026-11-17

A fresh session, with no access to the review's scratch files, re-checked each finding on
`feature/visibility-windows` at `2eac4b5c` (the merge of `main` at `b4f64aad`). The merge did not
touch the affected code, and the line numbers cited above still match. Nothing in the repo was
changed. Reproductions used the Django test client on an in-memory database, the pure functions, and
unsaved `Target` / `Observatory` instances.

**Result: all 15 findings hold.**

| # | Result | What was checked |
|---|---|---|
| 1 | Reproduced | `get_nonsidereal_visibility` (two sites, two days, 15-minute step) from threads. Two threads, six rounds: 4 of 12 runs raised (`SpiceDAFBEGGTEND`, `SpiceHANDLENOTFOUND`, `SpiceBADTIMESTRING` twice), the other 8 matched the serial result. Four threads: `SPICE(BADSUBSCRIPT)` abort, exit 134, in the first round. Serial runs were repeatable. |
| 2 | Reproduced | Same `ValueError` at `visibility.py:216`; with `&sites=cpt` the "not observable" message. |
| 3 | Reproduced | The table above, exactly. The two blank steps are 865 min (180 days) and 1755 min (365 days). |
| 4 | Reproduced | `airmass=` gives "17:14–20:30 UTC (3.3 h)"; `airmass=2.5` or no key gives "17:14–18:45 UTC (1.5 h)". |
| 5 | Reproduced | A target without `perihdist` / `epoch_of_perihelion` raises at `ephem_utils.py:102`. Start dates 1800-05-10 and 2205-05-10 raise `SpiceSPKINSUFFDATA`; 2099-12-01 raises `SpiceFRAMEDATANOTFOUND`. |
| 6 | Confirmed | `expand_cadence_request` in `observation_portal/requestgroups/cadence.py` on observation-portal `main` matches the logic quoted above. Still not tried against a live cadence request. |
| 7 | Reproduced | `airmass=0` and `airmass=-0.5` raise at `visibility.py:103`. `airmass=-2` and `airmass=0.5` return 200 with the "not observable" message. |
| 8 | Reproduced | Pure case: 9.7 min reported against 36.4 min true, start 26.7 min late. Real ephemerides compared with 1-minute sampling: see below. |
| 9 | Reproduced | The six invented rows after one GET, and the `IntegrityError` when another row is already called "Sutherland-LCO". Unsaved `Observatory` instances work with both functions. |
| 10 | Reproduced | LSC only: coverage 10 May 23:22 → 11 May 01:28, midpoint 11 May 00:25, last sample 11 May 00:00. All six sites: coverage to 11 May 10:43, midpoint 11 May 01:59. |
| 11 | Reproduced | 56 samples instead of 57, and 4 instead of 5; the leap-second `ValueError` for 2016-12-31 → 2017-01-01. Whole-day ranges give the right count. |
| 12 | Partly | The 30-day plan has 18 valid samples in 18 single-sample runs and the trace is `mode='lines'`. The plot was not rendered in a browser. The 120-, 180- and 365-day plans are also all single-sample runs. |
| 13 | Reproduced | `slope=0.0` gives the same `APmag` as 0.15; `ObjID` comes back int64; `to_csv()`, `copy().iterrows()`, `['sky_motion'].tolist()` and a scalar `Time` raise the errors listed. |
| 14 | Confirmed | The copy differs from the installed tomtoolkit 3.1.1 template only in the comment, the `load` line and the two Plan-tab lines. The `target_detail_tabs` hook exists in 3.1.1. |
| 15 | Reproduced | 9.16 MB and two bundles without a plan; 18.32 MB and four bundles with one. The `include_plotlyjs=False` fix was not tried. |

Finding 8 with real ephemerides for (33933), from 2025-05-10, each edge compared with the same
window found at 1-minute sampling:

| Site, limit, step | Night | Reported | True | Edge error |
|---|---|---|---|---|
| LSC, 1.85, 35 min | 10 May | 3 min | 33 min | start 1746 s late |
| | 11 May | 11 min | 31 min | start 1209 s late |
| | 12 May | 15 min | 30 min | start 886 s late |
| | 13 May | 18 min | 29 min | start 594 s late |
| | 14 May | 21 min | 27 min | start 311 s late |
| | 15 May | 25 min | 26 min | start 32 s late, end 57 s early |
| | 16 May | 18 min | 25 min | end 430 s early |
| CPT, 1.8, 15 min | 10 May | 1 min | 6 min | end 278 s early |
| | 11 May | 3 min | 5 min | end 101 s early |
| | 12 May | 3 min | 4 min | start 25 s late |
| LSC, 2.5, 15 min | 10–11 May | | | every edge within 4 s |

Every error shortens the window, so the effect is to under-report observable time, not to request
unobservable time. No window was missed altogether in these three runs.

**Claims not confirmed** (neither confirmed nor contradicted):

- Finding 1: the "silently wrong samples" outcome. Only exceptions and the abort were seen, in 12
  two-thread runs and the one four-thread round.
- Finding 5: the "roughly 1850 to August 2099" bounds were not bracketed.
- Finding 8: the "2.3% of edges are off by more than 60 s" figure.
- Finding 9: the Observatories → Create failure, the `TypeError` on NULL coordinates and the
  `ImportError` when LCO is removed from `TOM_FACILITY_CLASSES`.
- Finding 12: the headless-Chromium rendering.
- Finding 14: that TOM calls the tab context function twice per page.
- Most of the smaller items. Those checked hold:
  - `'500'` is still compared as a string at `ephem_utils.py:507` and `forms.py:33` (codes 244 and
    248 were not tried).
  - `docs/plans/visibility_windows.md` contains the internal hostname (line 19) and "175 tests"
    (line 142). The same hostname is already in `deploy/gunicorn.conf.py` on `main`.
  - A 300-day plan computes 301 samples.
  - Unticking every site selects all six, and `visibility_windows` does not length-check `margins`
    (both by reading).

**Notes on priority.** These are the verifying session's judgement, not something Tim has agreed.

- Finding 1 should move up to the first batch. It is the only finding that kills a worker and it
  took seconds to trigger. A process-wide lock inside `compute_ephemeris` is recommended over
  single-threaded workers: it also covers `runserver`, the Ephemeris view and any change to
  `FOMO_THREADS`. The cost is that plans in one worker queue behind each other.
- Finding 4 is the most visible bug: it is the default path for every first press of Plan.
- Finding 7 needs only a `min_value` on the form field to close both 500s. Merging the two helper
  functions is optional and fits better with finding 8, which reshapes the margins anyway.
- Finding 9 was a deliberate design: `test_plots_and_cadence_window` asserts that the rows are
  created and `docs/visibility.rst` documents it, so the fix changes both.
- Findings 12 and 15 are one-line fixes that can go with the first batch.
- Findings 13 and 14 could be separate issues: 13 pre-dates the PR and 14 is a maintenance cost.
- Finding 11 is low priority: it needs a time of day in the URL or a range crossing a past leap
  second.

**Open decisions for Tim.**

1. Finding 1: a lock or single-threaded workers.
2. Finding 3: what cap to put on the date range or the step. Even at 30 days every nightly run is a
   single sample.
3. Finding 2: whether the same date in both boxes should mean that whole UTC day or be a form error.
4. Finding 10: whether to draw "All sites" on a folded axis or shift it into the sampled range.

The verification scripts are in that session's scratch directory. They are not in the repo and may
be gone:

```
/tmp/claude-10007/-home-tlister-git-fomo/c4c9baa0-2dce-4419-bd92-920b9a20b775/scratchpad/exp_b.py
/tmp/claude-10007/-home-tlister-git-fomo/c4c9baa0-2dce-4419-bd92-920b9a20b775/scratchpad/exp_edges.py
/tmp/claude-10007/-home-tlister-git-fomo/c4c9baa0-2dce-4419-bd92-920b9a20b775/scratchpad/exp_threads.py
```

`exp_b.py` covers findings 2 to 5, 7, 9 to 13 and 15; `exp_edges.py` covers finding 8;
`exp_threads.py` (arguments: thread count, rounds) covers finding 1.
