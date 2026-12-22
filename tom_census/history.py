"""Turns stored counts into what the census page shows."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import plotly.graph_objects as go
from plotly import offline

from tom_census.models import CensusCount

# Chosen, in this order, so that neighbours stay distinguishable to colour-blind readers.
SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
OTHER_COLOR = '#666666'
OTHER_LABEL = 'All others'
BLANK_LABEL = '(blank)'
CHANGE_DAYS = (1, 7, 30)


@dataclass
class Series:
    """The counts of one group, or of several added together, on each of a metric's dates."""

    label: str
    counts: list
    color: str
    changes: list

    @property
    def current(self):
        """Return the latest count."""
        return self.counts[-1]


@dataclass
class MetricHistory:
    """Everything the census page shows for one metric."""

    metric: object
    dates: list
    total: Series | None
    groups: list
    first_counted: object

    @property
    def last_date(self):
        """Return the date of the latest count, or None if there is none."""
        return self.dates[-1] if self.dates else None

    @property
    def has_backfill(self):
        """Return whether the earliest counts were worked out from creation dates."""
        return bool(self.dates) and self.dates[0] != self.first_counted

    def plot(self):
        """Return the metric's graph as an HTML fragment, or nothing if there is only one date to plot."""
        if len(self.dates) < 2:
            return ''
        figure = go.Figure()
        for series in self.groups or [self.total]:
            figure.add_trace(
                go.Scatter(
                    x=self.dates,
                    y=series.counts,
                    name=series.label,
                    mode='lines+markers' if len(self.dates) <= 31 else 'lines',
                    # Counts hold until the next one, so step between them rather than sloping.
                    line={'color': series.color, 'width': 2, 'shape': 'hv'},
                    marker={'size': 8},
                    hovertemplate='%{y:,}',
                )
            )
        figure.update_layout(
            height=300,
            margin={'l': 10, 'r': 10, 't': 10, 'b': 10},
            hovermode='x unified',
            showlegend=len(self.groups) > 1,
            xaxis={'type': 'date', 'hoverformat': '%Y-%m-%d'},
            yaxis={'tickformat': ',', 'automargin': True},
        )
        plotted = [count for series in self.groups or [self.total] for count in series.counts if count is not None]
        if max(plotted) - min(plotted) < 5:
            figure.update_yaxes(dtick=1)
        return offline.plot(
            figure,
            output_type='div',
            show_link=False,
            include_plotlyjs=False,
            config={'displaylogo': False, 'responsive': True},
        )


def _changes(dates, counts):
    """Return the change over each of CHANGE_DAYS, or None where the history is too short."""
    changes = []
    for days in CHANGE_DAYS:
        then = dates[-1] - timedelta(days=days)
        earlier = [count for date, count in zip(dates, counts, strict=True) if date <= then]
        changes.append(counts[-1] - (earlier[-1] or 0) if earlier else None)
    return changes


def _add(columns):
    """Add several groups' counts date by date, leaving None where no group had a count yet."""
    return [
        sum(count for count in row if count is not None) if any(count is not None for count in row) else None
        for row in zip(*columns, strict=True)
    ]


def get_history(metric):
    """Build a metric's history from its stored counts."""
    by_date = defaultdict(dict)
    first_counted = None
    for row in CensusCount.objects.filter(metric=metric.name).order_by('date', 'group'):
        by_date[row.date][row.group] = row.count
        if first_counted is None and not row.backfilled:
            first_counted = row.date
    if not by_date:
        return MetricHistory(metric, [], None, [], None)

    dates = list(by_date)
    names = list(dict.fromkeys(name for counts in by_date.values() for name in counts))
    columns = {name: [] for name in names}
    latest = dict.fromkeys(names)
    for counts in by_date.values():
        latest.update(counts)
        for name in names:
            columns[name].append(latest[name])

    totals = _add(columns.values())
    total = Series(metric.label, totals, SERIES_COLORS[0], _changes(dates, totals))
    groups = []
    if metric.group_by:
        names = [name for name in names if any(columns[name])]
        largest = sorted(names, key=lambda name: latest[name], reverse=True)[: len(SERIES_COLORS)]
        # Coloured in order of first appearance, so that a group overtaking another swaps no colours.
        shown = [name for name in names if name in largest]
        groups = [
            Series(name or BLANK_LABEL, columns[name], color, _changes(dates, columns[name]))
            for name, color in zip(shown, SERIES_COLORS, strict=False)
        ]
        rest = [columns[name] for name in names if name not in largest]
        if rest:
            others = _add(rest)
            groups.append(Series(OTHER_LABEL, others, OTHER_COLOR, _changes(dates, others)))
    return MetricHistory(metric, dates, total, groups, first_counted)
