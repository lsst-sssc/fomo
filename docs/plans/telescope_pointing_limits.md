# Telescope pointing limits in the visibility windows

Planning and research notes for a future feature: making the non-sidereal Plan panel respect what a
telescope can actually point at (hour-angle limits, minimum altitude). Written on 2026-12-10, while
PR #68 (`feature/visibility-windows`) was being prepared for review.

**Status: not started. Deferred until after PR #68 and the v0.9 / v1.0 release.** Nothing here is
implemented. This branch (`feature/telescope-pointing-limits`) is based on `feature/visibility-windows`
at `2f7d6341`, because the work builds on the visibility code that PR #68 adds.

## The problem

The Plan panel can report a window that runs past where the telescope can point. A sample counts as
observable on three conditions only:

- the target is above the horizon,
- its airmass is below the limit asked for (default 2.5),
- the Sun is below -18 degrees.

Nothing looks at the hour angle or at a telescope's own minimum altitude.

The LCO 1m is an equatorial design with hour-angle limits of +/- 4.6 hours (confirmed by Tim on
2026-12-10). For a large part of the sky that limit is reached while the target is still inside the
default airmass limit of 2.5, so the panel's window is too long at both ends. From the plane-parallel
airmass at an hour angle of 4.6 h:

| Site (latitude) | Declinations where the hour-angle limit comes first | Airmass at the limit, by declination |
|---|---|---|
| LSC (-30.2) | south of about -11 | -60: 1.69, -45: 1.74, -30: 1.92, -15: 2.33 |
| CPT (-32.4) | south of about -12 | -60: 1.63, -45: 1.69, -30: 1.89, -15: 2.32 |
| COJ (-31.3) | south of about -12 | -60: 1.66, -45: 1.71, -30: 1.91, -15: 2.32 |
| TFN (+28.3) | north of about +11 | +15: 2.34, +30: 1.96, +45: 1.79, +60: 1.76 |

On the other side of those declinations the airmass limit of 2.5 is reached first and the hour-angle
limit changes nothing. With a looser airmass limit, or none (99 or more), the hour-angle limit comes
first over more of the sky and the over-estimate is larger.

## What was checked (2026-12-10)

**FOMO** at `42c500eb`:

- `compute_ephemeris` already calculates the hour angle for every row: `Obs_HA_deg`, from
  `erfa.atioq` (`solsys_code/ephem_utils.py:654`). Nothing reads it.
- `get_nonsidereal_visibility` takes only `Obs_Alt_deg` from that result
  (`solsys_code/ephem_utils.py:719`).
- `airmass_samples` rejects a sample on altitude, airmass and Sun altitude
  (`solsys_code/visibility.py:91` and `:95`).
- The Ephemeris page does not show the hour angle (`src/templates/ephem.html`).

**tomtoolkit 3.2.0** (the sidereal path):

- `tom_observations.utils.get_sidereal_visibility` masks on airmass at or above the limit, airmass of 1
  or less, and Sun above -18 degrees. No hour angle.
- The only mention of hour angle anywhere in `tom_observations` is an option on the Gemini form.

So neither the non-sidereal panel nor TOM's own sidereal plot applies pointing limits.

## Where site and telescope information lives today

| Place | Holds | Why limits do not fit there |
|---|---|---|
| tomtoolkit's `Facility` model (`tom_observations/models.py`) | site code, MPC code, names, latitude, longitude, elevation, diameter, seeing | No pointing-limit fields, and it is upstream's model. The dev database has no rows in it. |
| The facility classes' `get_observing_sites()` | site code, latitude, longitude, elevation, hard-coded per class | The LCO, SOAR, Gemini and ESO classes belong to tomtoolkit or `tom_eso`, so FOMO cannot add to them. They also lack MPC codes. |
| FOMO's `Observatory` model, plus `LCO_SITES` in `solsys_code/visibility.py` | MPC code, name, geodetic position; `LCO_SITES` maps each LCO site to the MPC code of one telescope there | This is the candidate (see below). |

Facility classes configured in `settings.py`: LCO, LCO redirect, Gemini, SOAR and ESO. Rubin and LDT
classes exist in an untracked `src/fomo/facilities/` directory and are commented out of the setting.

### The six MPC codes are not all 1m telescopes

`LCO_SITES` picks one MPC code per site for its position. That is fine for where the site is, but the
code does not tell you the telescope class. The codes as they stood when this was first written, with
the names the MPC returned when the rows were seeded on 2026-12-10:

| Site | Code | MPC name |
|---|---|---|
| LSC | W85 | Cerro Tololo-LCO A |
| CPT | K91 | Sutherland-LCO A |
| COJ | Q63 | Siding Spring-LCO A |
| TFN | Z31 | Tenerife Observatory-LCO A, Tenerife |
| ELP | V38 | McDonald Observatory-LCO ELP Aqawan A #1 |
| OGG | T04 | Haleakala-LCO OGG B #2 |

Tim confirmed on 2026-12-10 that the first four (W85, K91, Q63 and Z31) are LCO 1m telescopes, as are
K92 and K93, which also have `Observatory` rows in the development database. V38 and T04 are LCO 0.35m
telescopes on equatorial mounts, the class the observation portal calls `0m4`. So the panel's "ELP" and
"OGG" rows were positioned on a different class of telescope from the others, and a limit looked up
from the code would silently have been the wrong class's.

PR #68 has since changed ELP to V37, a 1m dome (`2f7d6341`). OGG keeps T04, because Haleakala has no
1m (see the next table), so it is still the odd one out.

Tim also confirmed that the LCO 2m class is alt-azimuth, with MPC codes F65 and E10.

### LCO telescopes by site and class

From LCO's own list at <https://lco.global/observatory/sites/mpccodes/>, read on 2026-12-10. The class
is the first three characters of the page's `TELID` column (`1m0a` is a 1m, `0m4b` a 0.35m).

| Site | 1m | 0.35m (`0m4`) | 2m |
|---|---|---|---|
| OGG (Haleakala) | none | T04, T03 | F65 |
| ELP (McDonald) | V37, V39 | V38, V45, V47 | none |
| LSC (Cerro Tololo) | W85, W86, W87 | W89, W79 | none |
| CPT (Sutherland) | K91, K92, K93 | L09 | none |
| COJ (Siding Spring) | Q63, Q64 | Q58, Q59 | E10 |
| TFN (Tenerife) | Z31, Z24 | Z21, Z17 | none |
| TLV (Wise) | 097 | none | none |

The page also lists SOAR (`4m0a`, Cerro Pachon) as I33.

What follows from it:

- **Haleakala has no 1m.** A 1m-only panel has five LCO sites, not six, plus Wise if wanted.
- **ELP's 1m codes are V37 and V39.** The panel used V38, a 0.35m, until PR #68 switched it to V37.
- **Every site but Wise has a 0.35m**, and only OGG and COJ have a 2m.
- The page's names for the Haleakala 0.35m telescopes (T04 "Clamshell #1", T03 "Clamshell #2") differ
  from the MPC's (T04 "OGG B #2", T03 "Clamshell #3"). The codes agree, and the code is what FOMO keys on.

## Decisions so far

Agreed with Tim on 2026-12-10:

1. **One set of limits per telescope class** is enough; telescopes of a class do not need their own.
2. **Not in PR #68.** It adds a model, a migration and a change to the reported windows, and would delay
   the review.

Proposed, not yet agreed in detail:

3. **The limits live in FOMO's database**: a small telescope-class table that each `Observatory` row
   points to. The `Observatory` table is keyed by MPC code, which the ephemeris needs anyway, and an
   MPC code is one telescope or enclosure, so a row can carry its class. The Plan panel's site list
   then has to become (site, class) pairs, each with the MPC code of a telescope of that class, in
   place of today's one code per site (see the table above).
4. **Values come from a checked-in table**, applied by the `seed_lco_observatories` command (or a
   sibling of it), not typed into the admin by hand.

The lighter alternative, if the migration is unwelcome: a checked-in table keyed by class plus an
MPC-code-to-class mapping, with no database change. It gets the limits applied sooner, but site
information would then sit in three places (that table, the `Observatory` rows and the facility
classes), which is the kind of drift that PR #68 review finding 9 came from.

## Sketch of the design

- **`TelescopeClass`** in `solsys_code/solsys_code_observatory/`: a name (for example "LCO 1m"),
  hour-angle limits east and west, a minimum altitude and a zenith-avoidance radius. An alt-azimuth
  class (the LCO 2m) leaves the hour-angle limits empty; an equatorial class (the LCO 1m and 0.35m)
  leaves the zenith radius empty.
- **`Observatory.telescope_class`**: a nullable link. An observatory nobody has classified keeps today's
  behaviour (horizon, airmass and twilight only).
- **Sampling**: `get_nonsidereal_visibility` reads `Obs_HA_deg` as well as `Obs_Alt_deg` and passes the
  class's limits down. A sample outside the hour-angle limits, or below the minimum altitude, is not
  observable.
- **Window edges**: `observability_margins` already returns one clearance per limit and
  `_crossing_fraction` interpolates each on its own, whatever their number. An hour-angle limit and a
  minimum altitude become a third and fourth clearance beside airmass and twilight; nothing in
  `visibility_windows` needs to change.
- **Plan form**: the site list could come from the observatories that have a class, in place of the
  fixed `LCO_SITES` list, which is what lets SOAR, Gemini, VLT and LDT appear later.
- **Docs and messages**: `docs/visibility.rst` should say which limits are applied, and the panel should
  say which telescope class a window is for.

## Open questions

1. **The values.** From Tim on 2026-12-10:

   | Class | Mount | Hour-angle limits | Minimum altitude | Zenith blind spot |
   |---|---|---|---|---|
   | LCO 1m | equatorial | +/- 4.6 h | 15 degrees | not applicable |
   | LCO 0.35m | equatorial | **needed** | 15 degrees | not applicable |
   | LCO 2m | alt-azimuth | not applicable | 20 degrees | **needed** |

   A minimum altitude of 15 degrees is an airmass of 3.86 and 20 degrees is 2.92, so at the default
   airmass limit of 2.5 neither changes anything; they matter once the user loosens the airmass limit
   or switches it off. (15 degrees is also where the airmass plot's axis is already cut off.)

   The two missing values could not be fetched while writing this:
   - `https://configdb.lco.global/telescopes/` and `/sites/` could not be reached from the development
     machine (the connection failed; no HTTP response).
   - `https://observe.lco.global/api/instruments/` is reachable and lists the classes `0m4`, `1m0`,
     `2m0` and `4m0`, but carries no pointing limits.
2. **Mount type.** Hour-angle limits belong to equatorial mounts. An alt-azimuth telescope has a zenith
   blind spot and an elevation limit instead. Confirmed by Tim on 2026-12-10: the LCO 1m and
   0.35m are equatorial and the LCO 2m is alt-azimuth, so the class table needs both kinds of limit.
   Still to confirm: SOAR, Gemini, the VLT and LDT.
3. **Which class the panel assumes.** Today it is a mixture: whichever telescope each site's code
   happens to belong to. Options: 1m only (which drops OGG), or let the form choose the class and
   offer the sites that have it. The site, class and code list is in the table above.
4. **Are the east and west limits ever different** within a class, or is one number enough? The 1m's
   are the same on both sides.
5. **The sidereal plot.** TOM's `target_plan` will go on ignoring the limits. Leave it, or propose the
   change upstream?
6. **Showing the hour angle on the Ephemeris page.** It is already computed; adding a column is cheap
   and would make the limit visible to users.
7. **Other telescopes.** SOAR, Gemini, the VLT and LDT each need an MPC code, a position and their
   limits. The `Observatory` rows for them can come from the MPC as the LCO ones do. SOAR's code is
   I33; Wise (097) is on LCO's list as a 1m and could be offered with the others.
8. **Which telescope of a class stands for a site.** Sites have two or three 1m domes. One code per
   site and class is enough for the position, as today; the seed table should say which.

## Tests to write first

- Pure functions: a sample inside the airmass limit but outside the hour-angle limit is rejected, and
  the window edge lands on the interpolated hour-angle crossing.
- A real case where the hour-angle limit binds before the airmass limit: a target near declination -30
  degrees from LSC, compared with the same plan without the limit.
- An observatory without a class behaves exactly as it does today.
- The seed command sets the right class on each LCO row and is still safe to re-run.

## Related

- PR #68 and issue #52 (target visibilities and cadence window plots): the code this builds on.
- `docs/plans/visibility_windows.md`: design of the Plan panel.
- `docs/plans/pr68_review_findings.md`: finding 9 is the history behind seeding observatories.
- Tim's planned work on longer-term (season) observability, which will want the same limits.
