"""
Pure helpers for turning per-site visibility samples into windows and a cadence midpoint.

This module deliberately does not import ``solsys_code.ephem_utils`` (which furnishes SPICE
kernels at import time) so it stays cheap to import and test.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import NamedTuple

from astropy import units as u

Interval = tuple[datetime, datetime]

# LCO site code -> (site name, MPC code of one telescope at that site); the code only supplies the site's
# position, and differences between telescopes at a site are negligible. Each is a 1m dome except Haleakala's,
# which has no 1m: T04 is a 0.35m. See https://lco.global/observatory/sites/mpccodes/
LCO_SITES = {
    'lsc': ('Cerro Tololo', 'W85'),
    'cpt': ('Sutherland', 'K91'),
    'coj': ('Siding Spring', 'Q63'),
    'tfn': ('Tenerife', 'Z31'),
    'elp': ('McDonald', 'V37'),
    'ogg': ('Haleakala', 'T04'),
}

# An airmass limit of this or more means no limit, as for astroquery's Horizons queries (``airmass_lessthan=99``).
# sec z has no finite value at the horizon, so a number has to stand for it.
NO_AIRMASS_LIMIT = 99


class CadenceWindow(NamedTuple):
    """
    The observing window to use for a periodic cadence, folded onto one period.

    ``start``/``end`` bracket the longest stretch of the period during which at least one site can
    observe; ``midpoint`` is its centre and ``duration`` its length (``end - start``). These map onto
    an LCO cadence request as ``period``, ``jitter = duration`` and a first window anchored at
    ``midpoint``. ``coverage`` lists the merged intervals inside the window and ``gaps`` the holes
    between them (the largest gap of the period is by construction outside the window).
    """

    start: datetime
    end: datetime
    midpoint: datetime
    duration: timedelta
    coverage: list[Interval]
    gaps: list[Interval]


def _is_valid(airmass) -> bool:
    if airmass is None:
        return False
    try:
        return not math.isnan(airmass)
    except TypeError:
        return True


def _sec_z_limit(airmass_limit) -> float:
    """The sec z that ``airmass_limit`` stands for: 10 for ``None``, infinity for ``NO_AIRMASS_LIMIT`` or more."""
    if airmass_limit is None:
        return 10.0
    if airmass_limit < 1:
        raise ValueError(f'airmass_limit must be at least 1, not {airmass_limit}')
    return math.inf if airmass_limit >= NO_AIRMASS_LIMIT else float(airmass_limit)


def _altitude_limit_deg(airmass_limit) -> float:
    """The altitude at which the plane-parallel airmass equals ``airmass_limit``; the horizon for no limit."""
    return math.degrees(math.asin(1.0 / _sec_z_limit(airmass_limit)))


def airmass_samples(altitudes_deg, sun_altitudes_deg, airmass_limit=None, sun_alt_limit_deg=-18.0) -> list:
    """
    Converts sampled target and Sun altitudes into the ``[airmass | None]`` list used by ``visibility_windows``.

    Mirrors the masking in ``tom_observations.utils.get_sidereal_visibility``: a sample is ``None`` when the
    target is below the horizon, its plane-parallel (sec z) airmass is at or above ``airmass_limit`` (default 10)
    or the Sun is above ``sun_alt_limit_deg`` (default: astronomical twilight).

    :param altitudes_deg: Target altitude at each sample (degrees)
    :param sun_altitudes_deg: Sun altitude at each sample (degrees)
    :param airmass_limit: Maximum acceptable airmass, at least 1; ``None`` means 10 and ``NO_AIRMASS_LIMIT`` (99)
        or more means no limit, i.e. anything above the horizon
    :param sun_alt_limit_deg: Samples with the Sun above this altitude are rejected
    :return: Airmass per sample, or ``None`` where the sample is not observable
    :rtype: list
    :raises ValueError: if ``airmass_limit`` is below 1
    """
    airmass_limit = _sec_z_limit(airmass_limit)
    airmasses = []
    for alt, sun_alt in zip(altitudes_deg, sun_altitudes_deg, strict=True):
        # `not alt > 0` rather than `alt <= 0` so that a NaN altitude (e.g. the geocentre) is also rejected
        if not alt > 0 or sun_alt > sun_alt_limit_deg:
            airmasses.append(None)
            continue
        airmass = 1.0 / math.sin(math.radians(alt))
        airmasses.append(None if airmass >= airmass_limit else float(airmass))
    return airmasses


def observability_margins(altitudes_deg, sun_altitudes_deg, airmass_limit=None, sun_alt_limit_deg=-18.0) -> list:
    """
    How far, in degrees, each sample is inside (positive) or outside (negative) each of its limits.

    The limits are those of ``airmass_samples``: the target above the altitude at which its plane-parallel
    airmass equals ``airmass_limit``, and the Sun below ``sun_alt_limit_deg``. Each sample gets the pair
    ``(target clearance, Sun clearance)``; it is observable where both are positive. The two are kept apart
    because ``visibility_windows`` interpolates each one's zero crossing separately to place the window edges.

    :param altitudes_deg: Target altitude at each sample (degrees)
    :param sun_altitudes_deg: Sun altitude at each sample (degrees)
    :param airmass_limit: Maximum acceptable airmass, at least 1; ``None`` means 10 and ``NO_AIRMASS_LIMIT`` (99)
        or more means no limit, i.e. the clearance is measured from the horizon
    :param sun_alt_limit_deg: Samples with the Sun above this altitude are not observable
    :return: ``(target clearance, Sun clearance)`` per sample in degrees; the target clearance is NaN where
        the target altitude is NaN (e.g. the geocentre)
    :rtype: list
    :raises ValueError: if ``airmass_limit`` is below 1
    """
    altitude_limit_deg = _altitude_limit_deg(airmass_limit)
    return [
        (float(alt - altitude_limit_deg), float(sun_alt_limit_deg - sun_alt))
        for alt, sun_alt in zip(altitudes_deg, sun_altitudes_deg, strict=True)
    ]


def _crossing_fraction(margins, valid: int, invalid: int) -> float:
    """
    Fraction of the way from the valid sample to the invalid one at which the first limit is reached.

    Each clearance is interpolated on its own and the crossing nearest the valid sample wins. Interpolating
    the smaller of the clearances instead puts the edge next to the valid sample whenever the tighter limit
    differs between the two samples. Falls back to the midpoint (0.5) without margins, or where no clearance
    brackets zero.
    """
    if margins is None:
        return 0.5
    fractions = [
        inside / (inside - outside)
        for inside, outside in zip(margins[valid], margins[invalid], strict=True)
        if inside >= 0 and outside <= 0 and inside > outside
    ]
    return min(fractions, default=0.5)


def _run_interval(times: list, first: int, last: int, margins=None) -> Interval:
    """
    The interval covered by the run of valid samples ``times[first:last + 1]``.

    Extended towards the invalid sample on either side, except where the run reaches the end of the
    sampled range. See ``visibility_windows``.
    """
    start, end = times[first], times[last]
    if first > 0:
        start = times[first] - (times[first] - times[first - 1]) * _crossing_fraction(margins, first, first - 1)
    if last < len(times) - 1:
        end = times[last] + (times[last + 1] - times[last]) * _crossing_fraction(margins, last, last + 1)
    return start, end


def visibility_windows(samples: dict[str, tuple]) -> dict[str, list[Interval]]:
    """
    Turns sampled visibility into per-site intervals of contiguous valid samples.

    The edge of each run lies somewhere between its first (last) valid sample and the invalid sample
    before (after) it. Where a site's samples carry margins (see ``observability_margins``) each clearance
    is interpolated linearly between that pair and the edge is placed at the zero crossing nearest the valid
    sample. Most edges are then good to a few seconds; the worst found against 1-minute sampling were 15 s
    at a 15-minute interval, 51 s at 30 minutes and 72 s at 35 minutes. Without margins the midpoint of the pair
    is used, which can be wrong by half a sampling interval. Either way a single-sample run keeps a
    non-zero width (``cadence_window`` discards zero-width intervals). A run reaching the first or last
    sample is not extended, as nothing is known beyond the sampled range.

    :param samples: ``{site: (times, airmasses)}`` in the shape returned by
        ``tom_observations.utils.get_sidereal_visibility``, or ``{site: (times, airmasses, margins)}`` as
        returned by ``solsys_code.ephem_utils.get_nonsidereal_visibility``, where ``margins`` holds one
        sequence of clearances per sample (one clearance per limit); a sample is valid when its
        airmass is neither ``None`` nor NaN
    :type samples: dict
    :return: ``{site: [(start, end), ...]}``, one interval per run of valid samples
    :rtype: dict
    """
    windows = {}
    for site, (times, airmasses, *rest) in samples.items():
        times = list(times)
        margins = rest[0] if rest else None
        valid = [_is_valid(airmass) for _, airmass in zip(times, airmasses, strict=True)]
        intervals = []
        first = None
        for index, is_valid in enumerate(valid):
            if is_valid:
                if first is None:
                    first = index
            elif first is not None:
                intervals.append(_run_interval(times, first, index - 1, margins))
                first = None
        if first is not None:
            intervals.append(_run_interval(times, first, len(valid) - 1, margins))
        windows[site] = intervals
    return windows


def _edge_point(times: list, margins, valid: int, invalid: int, altitude_limit_deg: float) -> list:
    """
    The point to plot at the window edge between a valid sample and the invalid one next to it, as a
    one-element list of ``(time, airmass, False)``; empty where the airmass there cannot be worked out.
    """
    fraction = _crossing_fraction(margins, valid, invalid)
    inside, outside = margins[valid][0], margins[invalid][0]
    altitude_deg = altitude_limit_deg + inside + (outside - inside) * fraction
    # Not `altitude_deg <= ...`, so that a NaN altitude is rejected too. The small margin is for an edge at
    # the horizon (no airmass limit), where rounding leaves the altitude a hair either side of zero.
    if not altitude_deg > 1e-6:
        return []
    time = times[valid] + (times[invalid] - times[valid]) * fraction
    return [(time, 1.0 / math.sin(math.radians(altitude_deg)), False)]


def airmass_curve(times, airmasses, margins, airmass_limit=None) -> tuple[list, list, list]:
    """
    One site's airmass samples with a point added at each interpolated window edge, for plotting.

    A line through the samples alone stops on the last observable sample, up to one sampling interval short
    of the window edge that ``visibility_windows`` reports. This adds the edge itself to both ends of each
    run of observable samples: at the time of the window edge, with the airmass the target has there (the
    airmass limit itself where that limit ends the window, otherwise from the target's altitude interpolated
    between the two samples).

    No point is added where a run reaches the first or last sample, as the window is not extended there
    either, or where the airmass at the edge cannot be worked out: with margins that hold no target altitude,
    or at the horizon when there is no airmass limit.

    :param times: Time of each sample
    :param airmasses: Airmass of each sample, ``None`` where it is not observable (see ``airmass_samples``)
    :param margins: ``(target clearance, Sun clearance)`` of each sample, from ``observability_margins`` with
        the same ``airmass_limit``
    :param airmass_limit: The airmass limit the samples were made with
    :return: ``(times, airmasses, on_sample)`` with the edge points in place; ``on_sample`` is ``False`` for
        the added points and ``True`` for the samples
    :rtype: tuple[list, list, list]
    :raises ValueError: if ``airmass_limit`` is below 1
    """
    times = list(times)
    altitude_limit_deg = _altitude_limit_deg(airmass_limit)
    valid = [_is_valid(airmass) for _, airmass in zip(times, airmasses, strict=True)]
    curve = []
    for index, airmass in enumerate(airmasses):
        if valid[index] and index > 0 and not valid[index - 1]:
            curve += _edge_point(times, margins, index, index - 1, altitude_limit_deg)
        curve.append((times[index], airmass, True))
        if valid[index] and index < len(times) - 1 and not valid[index + 1]:
            curve += _edge_point(times, margins, index, index + 1, altitude_limit_deg)
    curve_times, curve_airmasses, on_sample = ([point[i] for point in curve] for i in range(3))
    return curve_times, curve_airmasses, on_sample


def _as_timedelta(period) -> timedelta:
    if isinstance(period, u.Quantity):
        return timedelta(seconds=period.to_value(u.s))
    return period


def _merge(intervals: list[tuple[timedelta, timedelta]]) -> list[tuple[timedelta, timedelta]]:
    """Merges overlapping or touching intervals; returns them sorted."""
    merged: list[tuple[timedelta, timedelta]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def cadence_window(intervals, period=24 * u.h) -> CadenceWindow:
    """
    Finds the window and midpoint to use for a periodic cadence from a set of visibility intervals.

    All intervals (from any number of sites, over any horizon of at least one period) are folded
    modulo ``period`` and merged; the largest gap on the resulting circle is taken as the break in
    the cadence and the window is its complement. Working on absolute times and folding means a
    window that straddles 00:00 UTC needs no special handling, and the same code serves non-daily
    cadences.

    :param intervals: iterable of ``(start, end)`` datetimes; empty or reversed intervals are ignored
    :param period: cadence period
    :type period: astropy.units.Quantity or datetime.timedelta
    :return: the window, anchored on the first occurrence at or after the earliest interval start
    :rtype: CadenceWindow
    :raises ValueError: if there are no usable intervals
    """
    period = _as_timedelta(period)
    intervals = [(start, end) for start, end in intervals if end > start]
    if not intervals:
        raise ValueError('No intervals to build a cadence window from')
    t0 = min(start for start, _ in intervals)

    folded: list[tuple[timedelta, timedelta]] = []
    for start, end in intervals:
        if end - start >= period:
            folded = [(timedelta(0), period)]
            break
        phase_start = (start - t0) % period
        phase_end = phase_start + (end - start)
        if phase_end > period:
            folded.append((phase_start, period))
            folded.append((timedelta(0), phase_end - period))
        else:
            folded.append((phase_start, phase_end))
    merged = _merge(folded)

    gaps = [(prev[1], nxt[0]) for prev, nxt in zip(merged, merged[1:], strict=False)]
    wrap_gap = (merged[-1][1], merged[0][0] + period)
    if wrap_gap[1] > wrap_gap[0]:
        gaps.append(wrap_gap)

    if not gaps:
        start = t0
        duration = period
        coverage = [(start, start + period)]
        sub_gaps: list[Interval] = []
    else:
        largest = max(gaps, key=lambda gap: gap[1] - gap[0])
        start_phase = largest[1] % period
        duration = period - (largest[1] - largest[0])
        start = t0 + start_phase
        # Rotate the merged intervals so they sit inside [start, start + duration)
        rotated = [((s - start_phase) % period, (s - start_phase) % period + (e - s)) for s, e in merged]
        coverage = [(start + s, start + e) for s, e in _merge(rotated)]
        sub_gaps = [(prev[1], nxt[0]) for prev, nxt in zip(coverage, coverage[1:], strict=False)]

    end = start + duration
    return CadenceWindow(
        start=start,
        end=end,
        midpoint=start + duration / 2,
        duration=duration,
        coverage=coverage,
        gaps=sub_gaps,
    )


def repeat_cadence_window(
    window: CadenceWindow, start: datetime, end: datetime, period=24 * u.h
) -> tuple[list[Interval], list[datetime]]:
    """
    Lays a cadence window over the whole of a sampled range, for drawing it against the visibility windows.

    ``cadence_window`` returns one occurrence of a window that recurs every ``period``. That occurrence starts
    at or after the earliest visibility window, so it can run up to a period beyond the last sample: a one-day
    range starting at 00:00 UTC for a site whose night straddles 00:00 UTC gives a window from that evening into
    the following day. Here every occurrence that falls inside ``start`` to ``end`` is kept and cut off at
    those two times.

    :param window: The window to repeat
    :param start: Start of the sampled range
    :param end: End of the sampled range
    :param period: The cadence period ``window`` was built with
    :type period: astropy.units.Quantity or datetime.timedelta
    :return: The window's coverage in each period of the range, merged, and the midpoints inside the range
    :rtype: tuple[list[Interval], list[datetime]]
    """
    period = _as_timedelta(period)
    coverage = []
    midpoints = []
    for repeat in range(math.floor((start - window.end) / period), math.ceil((end - window.start) / period) + 1):
        shift = repeat * period
        for cover_start, cover_end in window.coverage:
            clipped = (max(cover_start + shift, start), min(cover_end + shift, end))
            if clipped[1] > clipped[0]:
                coverage.append(clipped)
        if start <= window.midpoint + shift <= end:
            midpoints.append(window.midpoint + shift)
    return _merge(coverage), midpoints
