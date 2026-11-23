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
from tom_observations.facility import get_service_class

from solsys_code.ephem_utils import get_nonsidereal_visibility
from solsys_code.forms import DEFAULT_MAX_AIRMASS, NonSiderealVisibilityForm
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.visibility import LCO_SITES, cadence_window, visibility_windows

logger = logging.getLogger(__name__)

register = template.Library()

MAX_SAMPLES_PER_SITE = 300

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
    Maps LCO site codes to ``Observatory`` rows keyed by upper-case site code, creating any that are missing
    from the LCO facility's site list.

    :param sitecodes: LCO site codes, e.g. ``['lsc', 'cpt', 'coj']`` (keys of ``LCO_SITES``)
    :type sitecodes: list[str]
    :rtype: dict[str, Observatory]
    """
    lco_sites = get_service_class('LCO')().get_observing_sites()
    by_sitecode = {details['sitecode']: details for details in lco_sites.values()}
    observatories = {}
    for sitecode in sitecodes:
        name, obscode = LCO_SITES[sitecode]
        details = by_sitecode[sitecode]
        observatory, _ = Observatory.objects.get_or_create(
            obscode=obscode,
            defaults={
                'name': f'{name}-LCO',
                'lat': details['latitude'],
                'lon': details['longitude'],
                'altitude': details['elevation'],
            },
        )
        observatories[sitecode.upper()] = observatory
    return observatories


def airmass_figure(visibility, width=600, height=400):
    """
    Airmass against time, one line per site, in the same style as TOM's ``target_plan`` tag. Sites with no
    visible samples are left greyed out in the legend (``visible='legendonly'``). The airmass axis is cut off
    at ``MAX_PLOTTED_AIRMASS``; samples beyond it stay in the traces and can be reached by zooming out.

    :param visibility: ``{site: (times, airmasses, ...)}`` as returned by ``get_nonsidereal_visibility``
    :rtype: plotly.graph_objs.Figure
    """
    data = [
        go.Scatter(
            x=list(times),
            y=airmasses,
            mode='lines',
            name=site,
            visible=True if any(airmass is not None for airmass in airmasses) else 'legendonly',
        )
        for site, (times, airmasses, *_) in visibility.items()
    ]
    yaxis = {'title': 'Airmass', 'autorange': 'reversed'}
    if any(
        airmass is not None and airmass > MAX_PLOTTED_AIRMASS
        for _, airmasses, *_ in visibility.values()
        for airmass in airmasses
    ):
        # sec z is never below 1; 0.9 leaves the same room above the best airmass as autorange would
        yaxis = {'title': 'Airmass', 'range': [MAX_PLOTTED_AIRMASS, 0.9]}
    layout = go.Layout(xaxis={'title': 'UTC'}, yaxis=yaxis, width=width, height=height)
    return go.Figure(data=data, layout=layout)


def cadence_figure(windows, window, width=600, height=300):
    """
    Horizontal bars of the visibility windows per site, an "All sites" row of the merged coverage inside
    the cadence window and a dashed line at its midpoint.

    :param windows: ``{site: [(start, end), ...]}`` as returned by ``visibility_windows``
    :param window: The ``CadenceWindow`` computed from those intervals
    :rtype: plotly.graph_objs.Figure
    """
    fig = go.Figure()
    rows = list(windows.items()) + [('All sites', window.coverage)]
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
    fig.add_shape(type='line', x0=window.midpoint, x1=window.midpoint, y0=0, y1=1, yref='paper', line={'dash': 'dash'})
    fig.add_annotation(
        x=window.midpoint,
        y=1,
        yref='paper',
        yanchor='bottom',
        showarrow=False,
        text=f'midpoint {window.midpoint:%H:%M} UTC',
    )
    fig.update_layout(
        barmode='overlay',
        xaxis={'type': 'date', 'title': 'UTC'},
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
    needed = math.ceil(minutes / max_samples / 5) * 5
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

    start_time = form.cleaned_data['start_time']
    end_time = form.cleaned_data['end_time']
    try:
        visibility = get_nonsidereal_visibility(
            target,
            lco_observatories(form.cleaned_data['sites']),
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
        airmass_figure(visibility, width, height), output_type='div', show_link=False
    )

    windows = visibility_windows(visibility)
    # cadence_window ignores zero-width intervals (a range of one sample), so they must not count here either
    intervals = [(start, end) for site_intervals in windows.values() for start, end in site_intervals if end > start]
    if intervals:
        window = cadence_window(intervals)
        result['window_summary'] = window_summary(window)
        result['window_graph'] = offline.plot(
            cadence_figure(windows, window, width, height * 3 // 4), output_type='div', show_link=False
        )
    else:
        result['message'] = 'Target is not observable from the selected sites in this date range.'
    return result
