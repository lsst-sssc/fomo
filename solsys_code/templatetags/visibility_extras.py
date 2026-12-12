"""
Template tags for non-sidereal visibility: TOM's airmass "Plan" panel plus the multi-site cadence window.
"""

import logging
import math

from django import template
from plotly import graph_objs as go
from plotly import offline
from plotly.colors import qualitative
from spiceypy.utils.exceptions import SpiceyError

from solsys_code.ephem_utils import get_nonsidereal_visibility
from solsys_code.forms import DEFAULT_MAX_AIRMASS, NonSiderealVisibilityForm
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.visibility import (
    LCO_SITES,
    airmass_curve,
    cadence_window,
    repeat_cadence_window,
    visibility_windows,
)

logger = logging.getLogger(__name__)

register = template.Library()

# Enough for the longest range the Plan form accepts (7 days) to be sampled every 30 minutes
MAX_SAMPLES_PER_SITE = 337

# The airmass plot's axis stops at sec z for 15 degrees altitude (3.86): sec z grows without limit towards the
# horizon and would otherwise squash the useful part of the plot when the airmass limit is high or off
MAX_PLOTTED_AIRMASS = 1 / math.sin(math.radians(15))

# Target fields that ``convert_target_to_layup`` cannot do without
ORBITAL_ELEMENTS = (
    'epoch_of_elements',
    'epoch_of_perihelion',
    'perihdist',
    'eccentricity',
    'inclination',
    'lng_asc_node',
    'arg_of_perihelion',
)


def lco_observatories(sitecodes):
    """
    Maps LCO site codes to the ``Observatory`` rows of their MPC codes, keyed by upper-case site code.

    Nothing is created here: a site whose row is missing, or has no position, is left out. The rows are made
    by the ``seed_lco_observatories`` management command.

    :param sitecodes: LCO site codes, e.g. ``['lsc', 'cpt', 'coj']`` (keys of ``LCO_SITES``)
    :type sitecodes: list[str]
    :rtype: dict[str, Observatory]
    """
    obscodes = {sitecode: LCO_SITES[sitecode][1] for sitecode in sitecodes}
    rows = Observatory.objects.filter(
        obscode__in=obscodes.values(), lat__isnull=False, lon__isnull=False, altitude__isnull=False
    )
    by_obscode = {observatory.obscode: observatory for observatory in rows}
    return {sitecode.upper(): by_obscode[obscode] for sitecode, obscode in obscodes.items() if obscode in by_obscode}


def airmass_figure(visibility, width=600, height=400, airmass_limit=None):
    """
    Airmass against time, one line per site, in the same style as TOM's ``target_plan`` tag. Sites with no
    visible samples are left greyed out in the legend (``visible='legendonly'``). The airmass axis is cut off
    at ``MAX_PLOTTED_AIRMASS``; samples beyond it stay in the traces and can be reached by zooming out.

    Where a site's samples carry margins, each line is carried on from its first and last sample to the
    interpolated window edge (see ``airmass_curve``), so that it starts and ends where the window does.
    Dots mark the samples only.

    :param visibility: ``{site: (times, airmasses, ...)}`` as returned by ``get_nonsidereal_visibility``
    :param airmass_limit: The airmass limit ``visibility`` was sampled with; needed to place the edge points
    :rtype: plotly.graph_objs.Figure
    """
    data = []
    plotted_airmasses = []
    for site, (times, airmasses, *rest) in visibility.items():
        if rest:
            x, y, on_sample = airmass_curve(times, airmasses, rest[0], airmass_limit)
        else:
            x, y, on_sample = list(times), list(airmasses), [True] * len(airmasses)
        plotted_airmasses += y
        data.append(
            go.Scatter(
                x=x,
                y=y,
                # Markers as well, because a line draws nothing for a sample with None on both sides
                mode='lines+markers',
                marker={'size': [4 if sample else 0 for sample in on_sample]},
                name=site,
                visible=True if any(airmass is not None for airmass in y) else 'legendonly',
            )
        )
    yaxis = {'title': 'Airmass', 'autorange': 'reversed'}
    if any(airmass is not None and airmass > MAX_PLOTTED_AIRMASS for airmass in plotted_airmasses):
        # sec z is never below 1; 0.9 leaves the same room above the best airmass as autorange would
        yaxis = {'title': 'Airmass', 'range': [MAX_PLOTTED_AIRMASS, 0.9]}
    layout = go.Layout(xaxis={'title': 'UTC'}, yaxis=yaxis, width=width, height=height)
    return go.Figure(data=data, layout=layout)


def cadence_figure(windows, window, start_time, end_time, width=600, height=300):
    """
    Horizontal bars of the visibility windows per site, an "All sites" row of the merged coverage inside
    the cadence window and a dashed line at its midpoint. The cadence window recurs every 24 hours, so its
    coverage and midpoint are drawn in each day of the sampled range (see ``repeat_cadence_window``).

    :param windows: ``{site: [(start, end), ...]}`` as returned by ``visibility_windows``
    :param window: The ``CadenceWindow`` computed from those intervals
    :param start_time: Time of the first sample, in the same form as the times in ``windows``
    :param end_time: Time of the last sample
    :rtype: plotly.graph_objs.Figure
    """
    coverage, midpoints = repeat_cadence_window(window, start_time, end_time)
    fig = go.Figure()
    rows = list(windows.items()) + [('All sites', coverage)]
    for i, (row, intervals) in enumerate(rows):
        color = qualitative.Plotly[i % len(qualitative.Plotly)]
        for start, end in intervals:
            fig.add_trace(
                go.Bar(
                    y=[row],
                    base=[start],
                    x=[(end - start).total_seconds() * 1000],
                    orientation='h',
                    marker_color=color,
                    showlegend=False,
                    hovertemplate=f'{row}: {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC<extra></extra>',
                )
            )
    for midpoint in midpoints:
        fig.add_shape(type='line', x0=midpoint, x1=midpoint, y0=0, y1=1, yref='paper', line={'dash': 'dash'})
    # Only the first line is labelled: the time of day is the same on each, and the labels of a week would overlap
    for midpoint in midpoints[:1]:
        fig.add_annotation(
            x=midpoint,
            y=1,
            yref='paper',
            yanchor='bottom',
            showarrow=False,
            text=f'midpoint {midpoint:%H:%M} UTC',
        )
    # A little room either side keeps a bar at the start of the range clear of the site names
    padding = (end_time - start_time) / 50
    fig.update_layout(
        barmode='overlay',
        xaxis={'type': 'date', 'title': 'UTC', 'range': [start_time - padding, end_time + padding]},
        yaxis={'autorange': 'reversed'},
        width=width,
        height=height,
        margin={'t': 40},
    )
    return fig


def sampling_interval(start_time, end_time, minimum=15, max_samples=MAX_SAMPLES_PER_SITE):
    """
    Sampling interval in whole minutes (a multiple of 5, at least ``minimum``) that keeps the number of
    ephemeris samples per site at or below ``max_samples`` however long the date range is.
    """
    minutes = (end_time - start_time).total_seconds() / 60
    # A range sampled at both ends has one more sample than it has intervals
    needed = math.ceil(minutes / (max_samples - 1) / 5) * 5
    return max(minimum, needed)


def window_summary(window):
    """One-line description of a ``CadenceWindow`` in the terms of an LCO cadence request."""
    hours = window.duration.total_seconds() / 3600
    summary = (
        f'{window.start:%H:%M}–{window.end:%H:%M} UTC ({hours:.1f} h): '
        f'midpoint {window.midpoint:%H:%M} UTC ± {hours / 2:.1f} h'
    )
    if window.gaps:
        gaps = ', '.join(f'{start:%H:%M}–{end:%H:%M}' for start, end in window.gaps)
        summary += f'; gaps within the window: {gaps} UTC'
    return summary


@register.inclusion_tag('solsys_code/partials/nonsidereal_target_plan.html', takes_context=True)
def nonsidereal_target_plan(context, interval=15, width=600, height=400):
    """
    Non-sidereal counterpart of TOM's ``target_plan`` tag: a form for the date range, airmass limit and
    LCO sites, airmass against time for each site and the merged cadence window (see
    ``solsys_code.visibility``).

    :param interval: Minimum sampling interval in minutes; coarsened for long ranges (see ``sampling_interval``)
    """
    request = context['request']
    target = context['object']
    result = {
        'form': NonSiderealVisibilityForm(),
        'target': target,
        'airmass_graph': '',
        'window_graph': '',
        'window_summary': '',
        'message': '',
    }
    if not all(request.GET.get(x) for x in ['start_time', 'end_time']):
        return result
    form = NonSiderealVisibilityForm(
        {
            'start_time': request.GET['start_time'],
            'end_time': request.GET['end_time'],
            'airmass': request.GET.get('airmass') or DEFAULT_MAX_AIRMASS,
            'sites': request.GET.getlist('sites') or list(LCO_SITES),
        }
    )
    result['form'] = form
    if not form.is_valid():
        return result

    missing = [target._meta.get_field(name).verbose_name for name in ORBITAL_ELEMENTS if getattr(target, name) is None]
    if missing:
        result['message'] = f'This target cannot be planned because it has no {", ".join(missing)}.'
        return result

    sites = form.cleaned_data['sites']
    observatories = lco_observatories(sites)
    missing = [f'{site.upper()} ({LCO_SITES[site][1]})' for site in sites if site.upper() not in observatories]
    if missing:
        result['message'] = (
            f'There is no observatory entry with a position for {", ".join(missing)}. An administrator can add '
            'the LCO sites with: python manage.py seed_lco_observatories'
        )
        return result

    start_time = form.cleaned_data['start_time']
    end_time = form.cleaned_data['end_time']
    try:
        visibility = get_nonsidereal_visibility(
            target,
            observatories,
            start_time,
            end_time,
            sampling_interval(start_time, end_time, interval),
            float(form.cleaned_data['airmass']),
        )
    except SpiceyError:
        logger.warning('No visibility for %s from %s to %s', target, start_time, end_time, exc_info=True)
        result['message'] = (
            'The ephemeris could not be computed for these dates. They may be outside the time span covered by '
            'the SPICE kernels.'
        )
        return result
    result['airmass_graph'] = offline.plot(
        airmass_figure(visibility, width, height, float(form.cleaned_data['airmass'])),
        output_type='div',
        show_link=False,
    )

    windows = visibility_windows(visibility)
    # cadence_window ignores zero-width intervals (a range of one sample), so they must not count here either
    intervals = [(start, end) for site_intervals in windows.values() for start, end in site_intervals if end > start]
    if intervals:
        window = cadence_window(intervals)
        result['window_summary'] = window_summary(window)
        # The airmass figure above it in the panel has already loaded plotly.js
        times = next(iter(visibility.values()))[0]
        result['window_graph'] = offline.plot(
            cadence_figure(windows, window, times[0], times[-1], width, height * 3 // 4),
            output_type='div',
            show_link=False,
            include_plotlyjs=False,
        )
    else:
        result['message'] = 'Target is not observable from the selected sites in this date range.'
    return result
