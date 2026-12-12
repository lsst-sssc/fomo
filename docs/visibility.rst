.. _visibility:

Visibility and cadence planning for non-sidereal targets
========================================================

The TOM Toolkit's *Plan* panel on the target page (airmass against time for each
observing site) only works for sidereal targets. FOMO replaces it for
``NON_SIDEREAL`` targets with a panel that computes the target's position from
its orbital elements with the same REBOUND + ASSIST pipeline as the ephemeris
view, plots the airmass from each LCO site, and reports the observing window and
midpoint to use for a daily LCO cadence request.

Where to find it
----------------

Open a non-sidereal target, stay on the **Observe** tab and scroll to **Plan**.
Fill in the form and press **Plan**:

Start Time, End Time
   UTC dates (times are taken as 00:00 UTC). One or two nights is the usual
   choice. The range can be up to 7 days; ranges over three and a half days are
   sampled more coarsely (see below). The same date in both boxes means that
   one UTC day.

Maximum Airmass
   Samples above this airmass are treated as not observable. Defaults to 2.5,
   also when the box is left blank, and must be at least 1. Enter 99 (or more)
   for no airmass limit, which keeps every sample with the target above the
   horizon. This is the value astroquery's JPL Horizons queries use for "no
   limit". The airmass is the plane-parallel sec z, which has no finite value
   at the horizon, so a limit just below 99 still stops about 0.6° above it.

Sites
   The LCO sites to sample: Cerro Tololo (LSC), Sutherland (CPT), Siding Spring
   (COJ), Tenerife (TFN), McDonald (ELP) and Haleakala (OGG). All six are
   selected by default; deselect the northern (or southern) sites if the
   programme can only use part of the network.

The parameters are carried in the URL (``?start_time=…&end_time=…&airmass=…&sites=…``)
so a plan can be bookmarked or shared.

What is shown
-------------

**Airmass plot.** One line per site, airmass increasing downwards as in the TOM
Toolkit's own plot. A sample is dropped (the line is broken) when the target is
below the horizon, above the airmass limit, or the Sun is above -18° (i.e.
outside astronomical night). Dots mark the samples, which are 15 to 30 minutes
apart. Each line is carried on past its first and last sample to the start and
end of the visibility window, which are interpolated between samples, so the
line begins and ends at the same times as the site's bar in the cadence chart
below. Where the airmass limit ends the window, the line ends on the limit.
The airmass axis stops at 3.86 (15° altitude),
because sec z grows without limit towards the horizon and would squash the
rest of the plot. With a higher limit, or none, the lines run off the bottom
of the plot; the samples are still there, so drag the axis to see them, and
the cadence window still uses the limit that was asked for. A site from which
the target is never observable
in the range is left greyed out in the legend; click it to show the (empty)
trace anyway.

**Cadence window.** Below the airmass plot, FOMO merges the visibility windows
of all selected sites and reports, for example::

   09:00–08:00 UTC (23.0 h): midpoint 20:30 UTC ± 11.5 h; gaps within the window: 17:15–17:30 UTC

This is the longest stretch of the 24-hour day during which at least one site
can observe the target, together with its centre and half-width. It is computed
by folding all windows onto one 24-hour period and taking the complement of the
largest gap, so windows that straddle 00:00 UTC are handled naturally. Short
holes inside the window (here a 15-minute gap between COJ setting and CPT
starting) are listed but do not break it.

The bar chart underneath shows the same information graphically: one row per
site with a bar for each visibility window, an **All sites** row with the merged
coverage inside the cadence window, and a dashed line at the midpoint. The
cadence window recurs every 24 hours, so the **All sites** row and the midpoint
line are drawn in each day of the range, cut off at its first and last sample;
only the first midpoint line is labelled. A site whose night runs across 00:00
UTC therefore shows two part-nights in a one-day plan, each with the **All
sites** row under it. Hover over a bar for its exact start and end times.

Using the result for an LCO cadence request
-------------------------------------------

The summary maps directly onto the fields of an LCO cadence (``period`` /
``jitter``) request:

- ``period``: 24 hours (the folding period);
- ``jitter``: the window duration (23.0 h in the example);
- ``start``: the midpoint itself (20:30 UTC) on the first night. LCO centres
  each cadence window on ``start`` plus a whole number of periods and extends
  it by ``jitter/2`` either side, so this puts every window on the reported
  one. No window can begin before ``start``, so the first night gets only the
  second half of its window.

The scheduler is then free to place each night's observation at whichever site
is up at the time, and the window excludes only the part of the day when no
selected site can see the target.

Notes and limitations
---------------------

- The sampling interval is 15 minutes for ranges up to three and a half days
  and is coarsened for longer ranges so that no more than 337 samples per site
  are computed, reaching 30 minutes for a week. Ranges longer than 7 days are
  rejected: the interval would approach the length of a night's window, and
  samples from different nights would then join into windows that do not
  exist. Window edges
  are interpolated between the last observable sample and the first
  unobservable one, separately for the airmass limit and for twilight. That
  places most edges to within a few seconds; the worst cases measured were 15
  seconds at 15 minutes and 51 seconds at 30 minutes. Windows
  shorter than the interval can still
  be missed altogether, so use a shorter range for objects that are only
  briefly observable.
- Each sample is a full light-time-corrected integration, so a plan takes about
  a second for one or two nights and around two seconds for a week over all six
  sites.
- The panel needs an :class:`~solsys_code.solsys_code_observatory.models.Observatory`
  row for each selected site (MPC codes W85, K91, Q63, Z31, V37 and T04). They
  are made once, from the MPC Observatory Codes API, with
  ``python manage.py seed_lco_observatories`` (see :doc:`installation`). The
  panel itself never creates them: if a selected site has no row, or its row
  has no position, the panel names the site and the command in place of the
  plots.
- Positions are topocentric and airless; magnitude is not considered.
- The panel shows a message in place of the plots when the target lacks an
  orbital element the calculation needs (for example the perihelion distance
  or epoch of perihelion) or when the dates are outside the time span covered
  by the SPICE kernels.

Using it from code
------------------

The pieces are available separately for scripts and notebooks (the example
needs the observatory rows that ``seed_lco_observatories`` makes):

.. code-block:: python

   from datetime import datetime

   from solsys_code.ephem_utils import get_nonsidereal_visibility
   from solsys_code.solsys_code_observatory.models import Observatory
   from solsys_code.visibility import cadence_window, visibility_windows

   sites = {code: Observatory.objects.get(obscode=obscode) for code, obscode in [('LSC', 'W85'), ('CPT', 'K91'), ('COJ', 'Q63')]}
   visibility = get_nonsidereal_visibility(target, sites, datetime(2026, 9, 16), datetime(2026, 9, 18), 15, airmass_limit=2.5)
   windows = visibility_windows(visibility)
   window = cadence_window([interval for intervals in windows.values() for interval in intervals])
   print(window.midpoint, window.duration)

``get_nonsidereal_visibility`` returns ``{site: (times, airmasses, margins)}``:
the first two elements are in the same shape as
``tom_observations.utils.get_sidereal_visibility`` and ``margins`` holds, for each
sample, how far in degrees the target is inside or outside the airmass limit and
the Sun inside or outside the twilight limit, which
``visibility_windows`` uses to interpolate the window edges (it also accepts the
two-element form and then falls back to the midpoint between samples).
``visibility_windows`` and ``cadence_window`` (in ``solsys_code.visibility``) are pure functions with no
Django or SPICE dependencies. ``cadence_window`` accepts a ``period`` other than
24 hours for non-daily cadences.
