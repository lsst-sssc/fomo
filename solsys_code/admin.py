from django.contrib import admin
from tom_targets.admin import TargetAdmin
from tom_targets.models import Target, TargetName

from solsys_code.fink_sso_filters import CONSTRAINT_FIELDS
from solsys_code.models import AlertFilter, TargetIngestion


class TargetNameInline(admin.TabularInline):
    """Edit a Target's aliases alongside the Target itself."""

    model = TargetName
    extra = 0


class SolsysTargetAdmin(TargetAdmin):
    """TOM Toolkit's TargetAdmin with the search, filters and columns it omits.

    The default columns suit the non-sidereal catalogue, where H and the orbit
    scheme carry what coordinates carry for a sidereal target; see
    get_list_display for the sidereal case.
    """

    search_fields = ('name', 'aliases__name')
    list_display = ('name', 'type', 'scheme', 'abs_mag', 'created')
    list_filter = ('type', 'scheme', 'created')
    ordering = ('-created',)
    inlines = TargetAdmin.inlines + [TargetNameInline]

    def get_list_display(self, request):
        """Swap in coordinates while the changelist is filtered to sidereal targets.

        The two target types have disjoint useful fields -- ra/dec are null on every
        non-sidereal row, scheme/abs_mag on every sidereal one -- so any single fixed
        column set is half empty. Columns cannot vary per row (list_display is one
        header row for the table), but they can follow the `type` filter, which is
        already in list_filter.
        """
        if request.GET.get('type__exact') == Target.SIDEREAL:
            return ('name', 'type', 'ra', 'dec', 'created')
        return self.list_display


class AlertFilterAdmin(admin.ModelAdmin):
    """The alert filters, which staff define and adjust here."""

    list_display = ('name', 'enabled', 'object_type', 'watch_list', 'observation_reason', 'constraints', 'modified')
    list_filter = ('enabled', 'object_type')
    search_fields = ('name', 'description')
    readonly_fields = ('target_list', 'created', 'modified')
    fieldsets = (
        (None, {'fields': ('name', 'description', 'enabled')}),
        (
            'Conditions',
            {
                'description': 'An alert matches when it meets every condition set here. A watch list limits the '
                'filter to the targets in that list, for as long as they stay in it. An observation reason limits it '
                'to alerts from visits Rubin\'s scheduler made for that reason, matched from the start, so "ddf_" '
                'means any deep drilling field. Constraints may use the '
                f'fields {", ".join(CONSTRAINT_FIELDS)}: a, q and moid (Earth MOID) are in au, i in degrees, and '
                'per and data_arc in days. They take the forms "q<1.3", "21.25<=H<=24.26" and "H is defined".',
                'fields': ('object_type', 'watch_list', 'observation_reason', 'constraints'),
            },
        ),
        ('Matches', {'fields': ('target_list',)}),
        ('History', {'fields': ('created', 'modified')}),
    )


class TargetIngestionAdmin(admin.ModelAdmin):
    """Where each target came from."""

    list_display = ('target', 'source', 'survey', 'alert_filter', 'created_target', 'ingested_at')
    list_filter = ('source', 'survey', 'created_target', 'alert_filter')
    search_fields = ('target__name', 'target__aliases__name')
    raw_id_fields = ('target',)
    readonly_fields = ('ingested_at',)


admin.site.unregister(Target)
admin.site.register(Target, SolsysTargetAdmin)
admin.site.register(AlertFilter, AlertFilterAdmin)
admin.site.register(TargetIngestion, TargetIngestionAdmin)
