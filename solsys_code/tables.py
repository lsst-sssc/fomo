"""django-tables2 tables extending the TOM Toolkit defaults."""

import django_tables2 as tables
from tom_targets.tables import TargetTable


class ScoutTargetTable(TargetTable):
    """``TargetTable`` with an 'Origin' column.

    The column sorts on the ``origin`` annotation added by :class:`solsys_code.scout_views.ScoutTargetListView`: the
    origin that created the target. It shows that origin followed by any later ones, in the order they happened, from
    the target's ``TargetIngestion`` rows, which the view prefetches.
    """

    origin = tables.Column(verbose_name='Origin')

    def render_origin(self, value, record):
        """The creating origin, then each later origin, e.g. 'MPC, Rubin/Fink'."""
        labels = [value] if value else []
        for ingestion in record.ingestions.all():
            if not ingestion.created_target and ingestion.origin not in labels:
                labels.append(ingestion.origin)
        return ', '.join(labels)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TargetTable hides every column outside the user's column list, which can only name Target fields.
        self.columns.show('origin')

    class Meta(TargetTable.Meta):
        """Inherit model/fields/HTMX attrs; only fix where the new column sits."""

        sequence = ('selection', 'name', 'origin', '...')
