"""django-tables2 Table definition for the per-campaign CampaignRun read path (VIEW-01).

Renders identically whether ``record`` is a plain ``dict`` (the restricted ``.values()``
queryset used for non-staff requests, D-13/VIEW-03) or a full ``CampaignRun`` model instance
(staff requests). django-tables2's automatic ``get_FOO_display()`` choice-label lookup is
skipped for dict rows (15-RESEARCH.md Pitfall 2), so ``run_status``/``approval_status`` labels
are resolved manually here via the model's ``TextChoices`` rather than relied on automatically.
"""

import django_tables2 as tables
from django.middleware.csrf import get_token
from django.urls import reverse
from django.utils.html import format_html, format_html_join
from django.utils.http import urlencode
from django_tables2.utils import Accessor

from . import campaign_tally
from .campaign_utils import is_placeholder_observatory
from .models import CampaignRun, CampaignRunObservation, ObservationRecordDismissal

# D-08 / UI-SPEC Approval-Status Badge Contract: fixed 3-entry dict, badge class never derived
# from the raw DB string (mirrors calendar_display_extras.py's constant-lookup pattern shape).
# The values are Bootstrap 5 ``text-bg-*`` classes: the Bootstrap 4 ``badge-*`` colour names
# render white-on-white under the Bootstrap 5.3 this site loads (F14, quick task 261006-nga).
APPROVAL_BADGE_CLASSES = {
    CampaignRun.ApprovalStatus.PENDING_REVIEW: 'text-bg-warning',
    CampaignRun.ApprovalStatus.APPROVED: 'text-bg-success',
    CampaignRun.ApprovalStatus.REJECTED: 'text-bg-danger',
}

# UI-SPEC Run-Status Badge Contract: deliberately muted so it never competes with the
# mandatory approval_status badge. Dead-end outcomes use text-bg-light (+ grey border added in
# render_run_status), NOT text-bg-danger -- danger-red is reserved exclusively for
# approval_status=rejected (see UI-SPEC rationale). Bootstrap 5 ``text-bg-*`` classes, for the
# same reason as APPROVAL_BADGE_CLASSES above (F14, quick task 261006-nga).
RUN_STATUS_BADGE_CLASSES = {
    CampaignRun.RunStatus.REQUESTED: 'text-bg-secondary',
    CampaignRun.RunStatus.PLANNED: 'text-bg-secondary',
    CampaignRun.RunStatus.OBSERVED: 'text-bg-info',
    CampaignRun.RunStatus.REDUCED: 'text-bg-info',
    CampaignRun.RunStatus.PUBLISHED: 'text-bg-primary',
    CampaignRun.RunStatus.CANCELLED: 'text-bg-light',
    CampaignRun.RunStatus.NOT_AWARDED: 'text-bg-light',
    CampaignRun.RunStatus.WEATHER_TECH_FAILURE: 'text-bg-light',
}

# WR-02/CANON-02/D-18: stored code -> human label for the telescope-class column. Derived
# from the model's own TextChoices (not hand-typed) so it can never drift, and used as a
# .get() lookup so an unexpected stored value degrades to showing itself rather than raising
# in a template -- the same constant-lookup discipline as the two badge dicts above.
TELESCOPE_CLASS_LABELS = {choice.value: choice.label for choice in CampaignRun.TelescopeClass}

# Fields whose staff-vs-anonymous underlying key genuinely differs (dict path selects
# 'site__short_name' explicitly, never 'site' -- see campaign_views.ALLOWED_FIELDS_FOR_NON_STAFF),
# so the column needs an Accessor that resolves both a literal dict key and a model-instance
# attribute chain (confirmed against installed django_tables2.utils.Accessor.resolve source).
_FREE_TEXT_ATTRS = {'td': {'class': 'text-truncate', 'style': 'max-width: 200px;'}}


def _campaign_run_row_id(record):
    """Anchor id for a CampaignRunTable row: ``run-{pk}`` (D-13, Phase 33 Plan 02).

    Consumed by the calendar decoration's campaign-table link
    (``calendar_display_extras.campaign_decoration()``'s ``table_url``, built as
    ``.../campaigns/<pk>/#run-{run.pk}``) -- do not delete this even though nothing in
    this module reads it back; the far end of the link is a row id in rendered HTML,
    not a Python reference.

    Resolved via ``Accessor('pk').resolve(record, quiet=True)`` rather than
    ``record.pk``: staff rows are ``CampaignRun`` model instances but non-staff rows are
    dicts from ``CampaignRunTableView.get_queryset()``'s ``.values()`` projection, and
    only the Accessor form works for both -- the same reason ``render_run_status``/
    ``render_approval_status``/``render_telescope_class`` below use it.

    Returns ``None`` (never the string ``'run-None'``) when the pk cannot be resolved.
    django-tables2's ``AttributeDict._iteritems()`` drops any key whose value is
    ``None``, so this deliberately omits the ``id`` attribute entirely rather than
    emitting a literal ``id="run-None"`` that could collide with a genuine anchor target
    (33-REVIEWS.md Agreed Concern 6).
    """
    pk = Accessor('pk').resolve(record, quiet=True)
    if pk is None:
        return None
    return f'run-{pk}'


class CampaignRunTable(tables.Table):
    """Spreadsheet-parity CampaignRun table (D-09), PII-gated via the view's ``exclude=`` kwarg."""

    site = tables.Column(accessor='site__short_name', verbose_name='Site', empty_values=())
    # WR-02/D-18: 'telescope_class' was added to ALLOWED_FIELDS_FOR_NON_STAFF so readers can
    # "distinguish a legitimately class-wide run from a site that failed to resolve", but it
    # was rendered by no column, so it was fetched into the .values() queryset and then
    # discarded for staff and non-staff alike -- D-18's stated outcome was not delivered.
    # Sits immediately after `site` because that is the distinction it exists to draw.
    telescope_class = tables.Column(verbose_name='Telescope class')
    # TALLY-01/D-08: computed value, not a selected model field -- orderable=False because
    # there is nothing for django-tables2 to sort against in SQL, and empty_values=() so a
    # run whose counts are all zero still renders (django-tables2's default empty_values
    # would otherwise short-circuit a falsy value to the table's empty placeholder).
    progress = tables.Column(verbose_name='Progress', orderable=False, empty_values=())
    # FIX-13 (D-07): empty_values=() so a blank instrument text still reaches
    # render_telescope_instrument() and gets its `Run <pk>` link label instead of the table's
    # empty placeholder. Same accessor, so sorting still orders by the stored text.
    telescope_instrument = tables.Column(empty_values=())

    class Meta:  # noqa: D106
        model = CampaignRun
        fields = (
            'telescope_instrument',
            'site',
            'telescope_class',
            'window_start',
            'filters_bandpass',
            'run_status',
            'approval_status',
            'open_to_collaboration',
            'observation_details',
            'weather',
            'observation_outcome',
            'publication_plans',
            'comments',
            'contact_person',
            'contact_email',
        )
        # TALLY-01/D-08: 'progress' isn't a model field (it can't be in `fields` above), so
        # its position is pinned here explicitly -- immediately after run_status, matching
        # the plan's placement -- rather than left to declaration order.
        sequence = (
            'telescope_instrument',
            'site',
            'telescope_class',
            'window_start',
            'filters_bandpass',
            'run_status',
            'progress',
            'approval_status',
            'open_to_collaboration',
            'observation_details',
            'weather',
            'observation_outcome',
            'publication_plans',
            'comments',
            'contact_person',
            'contact_email',
        )
        template_name = 'django_tables2/bootstrap4-responsive.html'
        attrs = {'class': 'table table-bordered table-sm'}
        empty_text = 'No runs match these filters. Clear filters to see all runs for this campaign.'
        # D-13: gives the calendar decoration's campaign-table link a real landing spot --
        # see _campaign_run_row_id's docstring for why this must never be deleted as
        # "unused". ApprovalQueueTable (a subclass below) inherits this unchanged.
        row_attrs = {'id': _campaign_run_row_id}
        # _campaign_run_row_id returns None (never the literal 'run-None') when the pk
        # cannot be resolved, so django-tables2's AttributeDict drops the id attribute.

    observation_details = tables.Column(attrs=_FREE_TEXT_ATTRS)
    weather = tables.Column(attrs=_FREE_TEXT_ATTRS)
    observation_outcome = tables.Column(attrs=_FREE_TEXT_ATTRS)
    publication_plans = tables.Column(attrs=_FREE_TEXT_ATTRS)
    comments = tables.Column(attrs=_FREE_TEXT_ATTRS)

    def __init__(self, *args, **kwargs):
        """``self.tallies`` (TALLY-01/D-08) starts as an empty ``{run_pk: tally_dict}``
        mapping and is consumed only by ``render_progress()``'s dict lookup -- never
        recomputed per row (D-08).

        WR-05 (37-REVIEW.md): this used to be populated via a ``tallies=`` constructor
        kwarg, pre-computed for the WHOLE table in one pass by the view before
        ``__init__()`` ran. ``CampaignRunTableView.get_table()`` (G-37-5/CR-01) replaced
        that with post-construction attribute assignment
        (``table.tallies = campaign_tally.tallies_for_runs(runs)``, set only AFTER
        ``RequestConfig.configure()`` has resolved which rows will actually render) --
        a ``tallies=`` kwarg is no longer read by any caller in this codebase. Keeping
        both mechanisms would let a future ``tallies=`` caller be silently overwritten by
        ``get_table()`` two lines later, so the kwarg is dropped outright rather than kept
        as a second, non-functional way to set the same attribute.

        ``self.proposal_level_pks`` (FIX-10, D-08) is set the same way, after construction,
        by ``CampaignRunTableView.get_table()``: the pks of rendered runs whose unused figure
        is a proposal-level estimate shown once above the table. ``render_progress()`` drops
        the ``[U]`` segment for those rows. Empty by default, so every other table keeps all
        four segments.
        """
        self.tallies = {}
        self.proposal_level_pks = set()
        super().__init__(*args, **kwargs)

    def render_progress(self, record):
        """Render the TALLY-01/D-08 public Progress cell: group/record counts plus the four
        ordered tally segments (observed, scheduled, expired-or-failed, unused), reusing the
        shared marker vocabulary so this cell and the calendar speak the same language.

        Resolves the row's pk via Accessor (works for both dict and model-instance rows,
        see ``render_run_status``'s docstring for why) and looks the tally up in
        ``self.tallies`` -- it must NEVER issue a query (D-08 forbids a per-row loop): the
        counts arrive pre-computed from the view's one-pass ``tallies_for_runs()`` call. A
        pk that cannot be resolved, or one with no entry in ``self.tallies`` (e.g. no view
        ever attached one after construction, WR-05), renders a muted not-available
        token instead of raising or falling back to a live query.

        The group/record counts and the four segments sit on two lines that never wrap
        internally, so the column is never narrower than its longer line and the cell is
        always exactly two lines (F14, quick task 261006-nga).

        FIX-10 (D-08, UI-SPEC Surface 2): a row whose pk is in ``self.proposal_level_pks``
        drops the unused segment and its label in the title (three segments), because its
        figure is the proposal-level estimate already shown once above the table. A run with
        its own allocation events, or with a blank proposal code, is never in that set and
        keeps its ``[U]`` segment (UI-SPEC F1).
        """
        pk = Accessor('pk').resolve(record, quiet=True)
        tally = self.tallies.get(pk) if pk is not None else None
        if tally is None:
            return format_html(
                '<span class="text-muted font-italic" title="Progress not available">Progress not available</span>'
            )
        segments = campaign_tally.tally_segments(tally)
        if pk in self.proposal_level_pks:
            segments = segments[:-1]  # the unused segment is always last (tally_segments' fixed order)
        segment_bits = []
        words = []
        for segment in segments:
            words.append(segment['label'])
            if not segment['known']:
                segment_bits.append(f'{segment["marker"]} not yet known')
            elif segment['is_estimate']:
                segment_bits.append(f'{segment["marker"]} ≈{segment["count"]}')
            else:
                segment_bits.append(f'{segment["marker"]} {segment["count"]}')
        segments_text = ' '.join(segment_bits)
        title = ', '.join(words)
        groups = tally['groups']
        records = tally['records']
        return format_html(
            '<span title="{}"><span class="d-block text-nowrap">{} group{} · {} record{}</span>'
            '<span class="d-block text-nowrap">{}</span></span>',
            title,
            groups,
            '' if groups == 1 else 's',
            records,
            '' if records == 1 else 's',
            segments_text,
        )

    def render_telescope_instrument(self, record):
        """Render the instrument text as a link to this row's own run (FIX-13, D-07).

        The link kind follows the row type, never ``request.user``: a staff row is a
        ``CampaignRun`` model instance and links to the run's admin change page; any other row
        is a ``.values()`` dict (the public table) and links to its own ``#run-<pk>`` anchor
        (the ``id`` ``_campaign_run_row_id`` gives the row), so the public HTML never carries an
        admin URL. The anchor is relative, so the browser keeps the current page, sort and
        filter query string. ``pk`` and the text are resolved via Accessor for both row types
        (see ``render_run_status``'s docstring). A blank text gets the label ``Run <pk>``, so
        the cell never holds an empty link; a row with no resolvable pk renders its text only.
        The text is community-edited, so it only ever reaches the HTML as a ``format_html``
        positional argument (autoescaped, T-41.1-35).
        """
        pk = Accessor('pk').resolve(record, quiet=True)
        text = Accessor('telescope_instrument').resolve(record, quiet=True) or ''
        if pk is None:
            return format_html('{}', text)
        label = text or f'Run {pk}'
        if isinstance(record, CampaignRun):
            return format_html(
                '<a href="{}" title="Open this run in the admin">{}</a>',
                reverse('admin:solsys_code_campaignrun_change', args=[pk]),
                label,
            )
        return format_html('<a href="#run-{}" title="Link to this run">{}</a>', pk, label)

    def render_run_status(self, record):
        """Render run_status as a muted Bootstrap badge (UI-SPEC Run-Status Badge Contract).

        Reads the raw stored value from ``record`` via Accessor rather than accepting
        django-tables2's pre-resolved ``value`` kwarg: for model-instance rows (staff),
        django-tables2's row machinery auto-calls ``get_run_status_display()`` *before*
        this method runs (since the field has ``choices``), silently handing us the
        already-humanized label instead of the raw code -- would break the
        ``CampaignRun.RunStatus(value)`` lookup below. Resolving from ``record`` directly
        sidesteps that pre-processing and gives the raw code for both dict and model rows.
        """
        value = Accessor('run_status').resolve(record, quiet=True)
        css = RUN_STATUS_BADGE_CLASSES.get(value, 'text-bg-secondary')
        label = CampaignRun.RunStatus(value).label
        style = 'border: 1px solid #6c757d;' if css == 'text-bg-light' else ''
        return format_html('<span class="badge {}" style="{}">{}</span>', css, style, label)

    def render_approval_status(self, record):
        """Render approval_status as a colored Bootstrap badge (D-08).

        See render_run_status docstring -- same raw-value-via-Accessor rationale applies.
        """
        value = Accessor('approval_status').resolve(record, quiet=True)
        css = APPROVAL_BADGE_CLASSES.get(value, 'text-bg-secondary')
        label = CampaignRun.ApprovalStatus(value).label
        return format_html('<span class="badge {}">{}</span>', css, label)

    def render_telescope_class(self, record):
        """Render telescope_class as a muted allocation token (CANON-02/D-18).

        See render_run_status docstring -- the same raw-value-via-Accessor rationale
        applies, and it matters more here: for model-instance rows (staff) django-tables2
        auto-calls ``get_telescope_class_display()`` and would render the verbose choice
        label ('1m0 class allocation'), while dict rows (non-staff) carry the raw stored
        code ('1m0'), so the two reader classes would see different text for the same run.
        Resolving from ``record`` gives the raw code for both, with the verbose label
        carried in the tooltip.

        A blank value never reaches here (django-tables2's default ``empty_values``
        short-circuits to the table's placeholder), which is the intended appearance: blank
        means "not a class-wide allocation", while an unresolved site is carried by the site
        column's own warning styling, not by this one (D-13).

        The badge is dark text on a light background with a grey border (the muted
        CANON-02/D-18 token), so it is readable without hovering (F14, quick task 261006-nga).
        """
        value = Accessor('telescope_class').resolve(record, quiet=True)
        if not value:
            return ''
        return format_html(
            '<span class="badge text-bg-light" style="border: 1px solid #6c757d;" title="{}">{}</span>',
            TELESCOPE_CLASS_LABELS.get(value, value),
            value,
        )

    def render_site(self, record):
        """Show Observatory.short_name when resolved, else the submitted site_raw text.

        Falls back to ``site_raw`` whenever the site is unresolved (``site__short_name``
        empty) and ``site_raw`` is non-empty, regardless of ``site_needs_review`` --
        pending runs (D-07) leave ``site_needs_review`` False until approval, so relying
        on that flag alone hid every pending submission's site text from staff. When
        resolution genuinely ran and failed (``site_needs_review`` True), keep the
        failure styling (warning triangle); otherwise (not yet attempted) show a plain
        muted-italic "pending review" presentation with no failure icon.
        """
        site_short_name = Accessor('site__short_name').resolve(record, quiet=True)
        if site_short_name:
            return site_short_name
        site_raw = Accessor('site_raw').resolve(record, quiet=True) or ''
        if not site_raw:
            return ''
        if Accessor('site_needs_review').resolve(record, quiet=True):
            return format_html(
                '<span class="text-muted font-italic" title="Site could not be automatically resolved">'
                '<i class="fa fa-exclamation-triangle" aria-hidden="true"></i> {}</span>',
                site_raw,
            )
        return format_html(
            '<span class="text-muted font-italic" title="Site not yet resolved -- pending review">{}</span>',
            site_raw,
        )

    def render_window_start(self, record):
        """Render the observing window as a TBD badge, single date, or 'start -> end' range.

        Resolves both window_start/window_end via Accessor (D-03/D-05) so this works
        identically whether record is a dict (non-staff) or a CampaignRun instance
        (staff) -- mirrors render_site()'s dict-vs-model dual-accessor precedent.

        The TBD badge additionally carries a ``title`` tooltip with
        ``original_obs_date_raw`` (D-08) when that field is non-empty, so staff can see
        exactly what the sheet said without new display machinery -- reuses render_site()'s
        format_html tooltip convention. The raw text is interpolated as a positional
        format_html argument so Django auto-escapes it (mitigates stored-XSS from
        community-editable sheet text, T-20-03); never mark_safe or string concatenation.
        """
        start = Accessor('window_start').resolve(record, quiet=True)
        end = Accessor('window_end').resolve(record, quiet=True)
        if start is None:  # both null by the model's own invariant
            original_obs_date_raw = Accessor('original_obs_date_raw').resolve(record, quiet=True) or ''
            if original_obs_date_raw:
                return format_html('<span class="badge text-bg-secondary" title="{}">TBD</span>', original_obs_date_raw)
            return format_html('<span class="badge text-bg-secondary">TBD</span>')
        if start == end:
            return start  # single-night row (D-05)
        return format_html('{} -&gt; {}', start, end)  # D-05: literal "->", not an en-dash

    def render_open_to_collaboration(self, value):
        """Render open_to_collaboration as a Yes/No icon (UI-SPEC column set)."""
        if value:
            return format_html('<i class="fa fa-check text-success" aria-hidden="true" title="Yes"></i>')
        return format_html('<i class="fa fa-times text-muted" aria-hidden="true" title="No"></i>')


class ApprovalQueueTable(CampaignRunTable):
    """CampaignRunTable plus an Actions column for the staff approval queue (D-01/D-02).

    The pending-review table (``show_actions=True``, the default) renders an Approve/Reject
    button pair per row that POST directly to ``campaigns:decide``; the recently-decided table
    (``show_actions=False``) renders the same columns with an empty Actions cell -- read-only
    per 16-RESEARCH.md Open Question 2. CSRF protection is handled inside ``render_actions``
    itself (via ``django.middleware.csrf.get_token``) rather than in the template's row loop,
    since ``{% render_table %}`` doesn't hand row-rendering control back to the template (see
    16-03-PLAN.md Task 1 planner note) -- the request object must be passed in explicitly at
    construction time so a CSRF token can be minted for each row's mini-forms.
    """

    actions = tables.Column(empty_values=(), orderable=False, verbose_name='Actions')

    # Triage-focused queue view (UAT Test 14 gap closure, 16-05): drop the three
    # post-observation columns (weather, observation_outcome, publication_plans) that have
    # no CampaignRunSubmissionForm field and are therefore structurally always blank on a
    # PENDING_REVIEW row, and front-load `actions` so Approve/Reject is reachable without
    # horizontal scrolling. CampaignRunTable itself is untouched -- it stays spreadsheet-parity
    # for Phase 15's D-09 read path.
    class Meta(CampaignRunTable.Meta):  # noqa: D106
        # 'progress' is excluded too (WR-01, 37-REVIEW.md): the three approval-queue
        # construction sites in ApprovalQueueView never attach a `tallies` dict to the table
        # they build (WR-05, 37-REVIEW.md: no view attaches tallies to an ApprovalQueueTable
        # at all -- only CampaignRunTableView.get_table() does, for the plain
        # CampaignRunTable it renders), so render_progress() would fall into its "not
        # available" branch for every row, adding a permanently-dead wide column to three
        # staff pages.
        exclude = ('weather', 'observation_outcome', 'publication_plans', 'progress')
        sequence = (
            'actions',
            'approval_status',
            'telescope_instrument',
            'site',
            'window_start',
            '...',
        )

    def __init__(
        self,
        *args,
        show_actions=True,
        request=None,
        candidate_pool=None,
        mode='pending',
        status_actions=False,
        **kwargs,
    ):
        self.show_actions = show_actions
        self.request = request
        self.candidate_pool = candidate_pool
        # D-07/D-10: extends the show_actions convention rather than replacing it.
        # 'pending' (default) is the existing pending-review row; 'resolve' is the new
        # Sites Needing Review row (Task 2). show_actions=False (decided table) still wins
        # over either mode in render_site()'s early-return below.
        self.mode = mode
        # D-04 (Plan 02): independent of show_actions -- gates the Decided table's new
        # Mark Cancelled/Mark Weathered action, which must render WITHOUT flipping
        # show_actions to True (RESEARCH Pitfall 3: that would also leak the live-search
        # site widget into the read-only Decided table's unresolved-site rows).
        self.status_actions = status_actions
        super().__init__(*args, **kwargs)

    def _render_site_search_widget(self, *, site_raw, input_id, form_id):
        """Shared live-search widget markup (hx-get to campaigns:site_search, D-10) used by
        both the pending row and the resolve-mode row -- differs only in which form the
        input's HTML5 ``form=`` attribute targets.

        NOTE (htmx hx-trigger grammar): the ``[...]`` event filter goes IMMEDIATELY AFTER
        the event name, with modifiers (``changed``, ``delay:300ms``) following --
        22-REVIEWS.md finding 1, same corrected string as the public form's widget. Do NOT
        reorder this to ``input changed delay:300ms[...]``; htmx does not parse a filter
        placed after the modifiers. Because this trigger string lives in the LITERAL part of
        the format_html template (not a substituted argument), it is NOT entity-escaped in
        the rendered table.
        """
        container_id = f'site-suggestions-{input_id}'
        site_search_url = reverse('campaigns:site_search')
        create_url = '{}?{}'.format(
            reverse('solsys_code_observatory:create'),
            urlencode({'obscode': site_raw, 'next': reverse('campaigns:approval_queue')}),
        )
        return format_html(
            '<input type="text" name="site_selection" value="{0}" id="{1}" form="{2}" '
            'class="form-control form-control-sm" placeholder="MPC code or site name…" '
            'autocomplete="off" hx-get="{3}" '
            'hx-trigger="input[this.value.length >= 2] changed delay:300ms" '
            'hx-target="#{4}" hx-swap="innerHTML" hx-vals=\'{{"input_id": "{1}"}}\' '
            'data-site-resolved="false" oninput="this.dataset.siteResolved = \'false\';">'
            '<div id="{4}" class="mt-2"></div>'
            '<a href="{5}" class="small ms-1">Create new Observatory</a>',
            site_raw,
            input_id,
            form_id,
            site_search_url,
            container_id,
            create_url,
        )

    def render_site(self, record):
        """Unresolved actionable row: inline live-search site input (backed by
        campaigns:site_search, D-10) + an always-visible "Create new Observatory" link
        (SITE-01/D-04), submitted into the row's single decide-form via the HTML5 ``form=``
        attribute. Resolved rows and the read-only decided table (``show_actions=False``)
        keep CampaignRunTable's existing plain-text ``render_site`` rendering unchanged.

        A resolve-mode row (``self.mode == 'resolve'``) whose site IS already set to a
        REAL (non-placeholder) Observatory is the projection-failed retry state --
        22-REVIEWS.md finding 8c -- and also keeps the plain-text fallback: such a row's
        Resolve button alone re-attempts the projection, no site input is needed. But a
        resolve-mode row whose site is a tier-3 PLACEHOLDER Observatory (22-06 gap
        closure, UAT gap 2B) falls through to the same live-search widget an unresolved
        row gets, since a placeholder is not a genuine resolution and still needs staff
        correction. ``not self.show_actions`` suppresses the widget in every case (WR-01,
        22-REVIEW.md): a read-only table must never render live action widgets regardless
        of ``self.mode`` or placeholder state.

        Only overridden here (not on ``CampaignRunTable``): only ``ApprovalQueueTable``
        instances carry ``self.show_actions``/``self.candidate_pool``/``self.mode``, so
        overriding on the parent would raise ``AttributeError`` for the per-campaign
        ``CampaignRunTable``.
        """
        site_short_name = Accessor('site__short_name').resolve(record, quiet=True)
        if site_short_name:
            # 22-06: a set site only falls through to the widget when it's a tier-3
            # placeholder in an actionable resolve-mode row -- everything else (a genuine
            # Observatory, any pending-mode row, or a read-only show_actions=False row,
            # WR-01) keeps the plain-text render.
            site_obj = Accessor('site').resolve(record, quiet=True)
            is_correctable_placeholder = (
                self.show_actions and self.mode == 'resolve' and is_placeholder_observatory(site_obj)
            )
            if not is_correctable_placeholder:
                return super().render_site(record)
        elif not self.show_actions:
            # WR-01: show_actions must gate resolve-mode rendering too -- a hypothetical
            # ApprovalQueueTable(..., mode='resolve', show_actions=False) (e.g. a future
            # read-only "resolved sites" audit view) must fall back to the plain-text
            # render, not the live search widget, the same way a pending-mode
            # show_actions=False table already does.
            return super().render_site(record)
        pk = Accessor('pk').resolve(record, quiet=True)
        site_raw = Accessor('site_raw').resolve(record, quiet=True) or ''
        input_id = f'site-input-{pk}'
        # Resolve-mode rows submit into their own resolve-form (distinct from the pending
        # row's decide-form), matching render_actions()'s resolve-mode form id below.
        form_id = f'resolve-form-{pk}' if self.mode == 'resolve' else f'decide-form-{pk}'
        return self._render_site_search_widget(site_raw=site_raw, input_id=input_id, form_id=form_id)

    def render_actions(self, record):
        """Render one form: Approve/Reject named submit buttons (pending mode), a single
        Resolve button (resolve mode, D-08), or nothing (decided-runs table). Single form
        (not two) so the Site column's ``form=`` input can target it via the HTML5 ``form=``
        attribute (D-04)."""
        if not self.show_actions:
            # D-04 (Plan 02): the Decided table's Mark Cancelled/Mark Weathered action is
            # gated by the independent status_actions flag, never by flipping show_actions
            # -- render_site()'s existing plain-text fallback (the `elif not self.show_actions`
            # branch above) stays completely untouched (RESEARCH Pitfall 3).
            if (
                self.status_actions
                and Accessor('approval_status').resolve(record, quiet=True) == CampaignRun.ApprovalStatus.APPROVED
            ):
                decide_url = reverse('campaigns:decide', kwargs={'pk': record.pk})
                csrf_token = get_token(self.request) if self.request is not None else ''
                # Buttons render for ANY APPROVED row regardless of current run_status (RESEARCH
                # Open Question 1) -- a mis-click is correctable via the same UI and re-clicking
                # is a harmless idempotent no-op; no revert button.
                return format_html(
                    '<form method="post" action="{0}">'
                    '<input type="hidden" name="csrfmiddlewaretoken" value="{1}">'
                    '<div class="d-flex" style="gap: 0.5rem;">'
                    '<button type="submit" name="action" value="mark_cancelled" '
                    'class="btn btn-sm btn-outline-secondary">Mark Cancelled</button>'
                    '<button type="submit" name="action" value="mark_weather_failure" '
                    'class="btn btn-sm btn-outline-secondary">Mark Weathered</button>'
                    '</div></form>',
                    decide_url,
                    csrf_token,
                )
            return ''
        decide_url = reverse('campaigns:decide', kwargs={'pk': record.pk})
        csrf_token = get_token(self.request) if self.request is not None else ''
        if self.mode == 'resolve':
            form_id = f'resolve-form-{record.pk}'
            return format_html(
                '<form id="{0}" method="post" action="{1}">'
                '<input type="hidden" name="csrfmiddlewaretoken" value="{2}">'
                '<button type="submit" name="action" value="resolve_site" '
                'class="btn btn-sm btn-primary">Resolve</button>'
                '</form>',
                form_id,
                decide_url,
                csrf_token,
            )
        form_id = f'decide-form-{record.pk}'
        return format_html(
            '<form id="{0}" method="post" action="{1}">'
            '<input type="hidden" name="csrfmiddlewaretoken" value="{2}">'
            '<div class="d-flex" style="gap: 0.5rem;">'
            '<button type="submit" name="action" value="approve" class="btn btn-sm btn-success" '
            "onclick=\"var el = document.getElementById('site-input-{3}'); "
            "if (!el || el.value.trim() === '' || el.dataset.siteResolved === 'true') {{ return true; }} "
            "return confirm('This observing site does not look resolved yet. Approve anyway? "
            'It will land in Sites Needing Review.\');">Approve</button>'
            '<button type="submit" name="action" value="reject" class="btn btn-sm btn-danger" '
            'onclick="return confirm(\'Reject this submission? '
            'The submitter will not be automatically notified.\')">Reject</button>'
            '</div></form>',
            form_id,
            decide_url,
            csrf_token,
            record.pk,
        )


# 37.1 D-06 addendum: the Undo-dismissal confirm() text. Both constants sit inside a
# single-quoted JavaScript string in an onclick attribute, so they must never contain an
# apostrophe or a double quote.
_UNDO_DISMISSAL_PROMPT_EVENT = 'Undo this dismissal? It will return to the worklist above.'
_UNDO_DISMISSAL_PROMPT_RECORD = (
    'Undo this dismissal? It will return to the worklist above, or, if it exactly matches one approved run, '
    'the next discovery sweep or backfill run will link it to that run automatically.'
)


# The django-tables2 prefixes the attribution view gives the two tables. The tables name their own
# return-state page key from these (rather than from ``prefixed_page_field``) so an unconfigured table,
# built without a prefix, still posts ``dismissed-page`` / ``confirmed-page``; ``campaign_views`` imports
# them to construct the tables, so the two sides cannot drift.
DISMISSED_TABLE_PREFIX = 'dismissed-'
CONFIRMED_TABLE_PREFIX = 'confirmed-'


def _return_state_inputs(table):
    """WARN-07 (D-22, D-24): the hidden inputs an Undo form posts so the redirect can bring the staff
    member back to the same place -- the view's validated band/page/sort state plus this table's own
    current page.

    The page is always sent, under the table's own ``return_state_prefix``: its page number once
    django-tables2 has paginated it, ``1`` for a table that was never configured (``request=None``).
    So a section opened by a click on page 1, which has no page key in the URL, still reopens after
    the Undo.

    Args:
        table: an ``AttributionDismissedTable`` or ``AttributionConfirmedTable``.

    Returns:
        SafeString: one ``<input type="hidden">`` per state pair, values autoescaped.
    """
    state = dict(table.return_state)
    page = getattr(table, 'page', None)
    state[f'{table.return_state_prefix}page'] = str(page.number) if page is not None else '1'
    return format_html_join('', '<input type="hidden" name="{}" value="{}">', state.items())


class AttributionDismissedTable(tables.Table):
    """D-07/D-14 Dismissed section: rows are a plain Python list mixing
    ``CalendarEventDismissal``/``ObservationRecordDismissal`` instances (see
    ``campaign_views._dismissed_attribution_rows()``), never a queryset -- ``render_orphan()``/
    ``render_run()`` read whichever orphan-side attribute the row's concrete model carries.

    CSRF is minted per row inside ``render_actions()`` (via ``django.middleware.csrf.get_token``),
    never in the template's row loop, because ``{% render_table %}`` doesn't hand row-rendering
    control back to the template -- the same discipline ``ApprovalQueueTable``'s class docstring
    documents. The ``reason`` column is a plain ``tables.Column``: its value reaches the rendered
    page only through django-tables2's own ``{{ cell }}`` template output, which Django's template
    engine auto-escapes -- it is never passed through ``format_html`` as part of a format string
    and never bypasses Django's own auto-escaping via any "trust this string" helper
    (``CampaignRunTable.render_window_start()``'s existing stored-XSS note applies here too).
    """

    return_state_prefix = DISMISSED_TABLE_PREFIX

    orphan = tables.Column(empty_values=(), orderable=False, verbose_name='Orphan')
    run = tables.Column(empty_values=(), orderable=False, verbose_name='Run')
    dismissed_by = tables.Column(verbose_name='Dismissed by')
    dismissed_at = tables.Column(verbose_name='Dismissed at')
    reason = tables.Column(verbose_name='Reason')
    actions = tables.Column(empty_values=(), orderable=False, verbose_name='Actions')

    class Meta:  # noqa: D106
        sequence = ('orphan', 'run', 'dismissed_by', 'dismissed_at', 'reason', 'actions')
        attrs = {'class': 'table table-sm'}
        empty_text = 'No dismissals recorded yet.'
        # The base page is Bootstrap 5 (TOM Toolkit 3.0.1); with no template django-tables2 falls back to
        # its unstyled default pager (UAT G-37.1-1-pager).
        template_name = 'django_tables2/bootstrap5-responsive.html'

    def __init__(self, *args, request=None, return_state=None, **kwargs):
        self.request = request
        # WARN-07: the view's validated band/page/sort state, posted back by the Undo form (D-22).
        self.return_state = dict(return_state or {})
        super().__init__(*args, **kwargs)

    @staticmethod
    def _kind_and_orphan(record):
        """``('event', CalendarEvent)`` or ``('record', ObservationRecord)`` for one dismissal row."""
        if isinstance(record, ObservationRecordDismissal):
            return 'record', record.observation_record
        return 'event', record.event

    def render_orphan(self, record):
        """The dismissed pair's orphan identity: an event's title and window, or a record's
        facility and observation id."""
        kind, orphan = self._kind_and_orphan(record)
        if kind == 'event':
            return f'{orphan.title} ({orphan.start_time:%Y-%m-%d}..{orphan.end_time:%Y-%m-%d})'
        return f'{orphan.facility} observation {orphan.observation_id}'

    def render_run(self, record):
        """The dismissed pair's candidate run, identified by telescope/instrument + campaign.

        Phase 32: the campaign parenthetical is omitted (no placeholder) for a run with no
        campaign -- an empty parenthetical would be visual noise in a table cell.
        """
        if record.run.campaign_id is None:
            return record.run.telescope_instrument
        return f'{record.run.telescope_instrument} ({record.run.campaign.name})'

    def render_actions(self, record):
        """A single Undo button posting ``action=undo_dismissal`` with the pair's identifiers
        as hidden fields (D-07), styled ``.btn-sm .btn-outline-secondary`` to match the existing
        "Mark Cancelled"/"Mark Weathered" precedent above -- UI-SPEC reserves ``.btn-primary``/
        ``.btn-success`` for confirm and ``.btn-danger`` for dismiss, neither of which applies to
        a state-reversal action that writes a row rather than destroying data.

        The confirm() prompt is kind-aware (37.1 D-06 addendum): an observation-record
        dismissal warns that an exactly matching record is linked automatically by the next
        discovery sweep or backfill run; an event dismissal's prompt is unchanged.
        """
        kind, orphan = self._kind_and_orphan(record)
        prompt = _UNDO_DISMISSAL_PROMPT_RECORD if kind == 'record' else _UNDO_DISMISSAL_PROMPT_EVENT
        decide_url = reverse('campaigns:attribution_decide')
        csrf_token = get_token(self.request) if self.request is not None else ''
        return format_html(
            '<form method="post" action="{0}">'
            '<input type="hidden" name="csrfmiddlewaretoken" value="{1}">'
            '<input type="hidden" name="action" value="undo_dismissal">'
            '<input type="hidden" name="kind" value="{2}">'
            '<input type="hidden" name="orphan_pk" value="{3}">'
            '<input type="hidden" name="run_pk" value="{4}">'
            '{5}'
            '<button type="submit" class="btn btn-sm btn-outline-secondary" '
            'onclick="return confirm(\'{6}\')">Undo</button>'
            '</form>',
            decide_url,
            csrf_token,
            kind,
            orphan.pk,
            record.run.pk,
            _return_state_inputs(self),
            prompt,
        )


class AttributionConfirmedTable(tables.Table):
    """D-14 Confirmed section: rows are a plain Python list mixing ``CalendarEventMeta``
    (``run__isnull=False``)/``CampaignRunObservation`` instances (see
    ``campaign_views._confirmed_attribution_rows()``). Same shape as
    ``AttributionDismissedTable`` above -- see its docstring for the CSRF-per-row and
    auto-escaping discipline this class follows identically.

    A ``CampaignRunObservation`` written by an ingest command's exact-identity match has
    ``confirmed_by`` None; its "Confirmed by" cell reads "System (exact match)" (37.1 D-05).
    """

    return_state_prefix = CONFIRMED_TABLE_PREFIX

    orphan = tables.Column(empty_values=(), orderable=False, verbose_name='Orphan')
    run = tables.Column(empty_values=(), orderable=False, verbose_name='Run')
    # empty_values=() is required: django-tables2 never calls a render_<col> method for a value
    # in the column's empty_values (None by default), so a system link's confirmed_by=None
    # would reach the cell as the blank dash and never get its label (37.1 RESEARCH Pitfall 4).
    confirmed_by = tables.Column(empty_values=(), verbose_name='Confirmed by')
    confirmed_at = tables.Column(verbose_name='Confirmed at')
    actions = tables.Column(empty_values=(), orderable=False, verbose_name='Actions')

    class Meta:  # noqa: D106
        sequence = ('orphan', 'run', 'confirmed_by', 'confirmed_at', 'actions')
        attrs = {'class': 'table table-sm'}
        empty_text = 'No confirmed attributions yet.'
        # The base page is Bootstrap 5 (TOM Toolkit 3.0.1); with no template django-tables2 falls back to
        # its unstyled default pager (UAT G-37.1-1-pager).
        template_name = 'django_tables2/bootstrap5-responsive.html'

    def __init__(self, *args, request=None, return_state=None, **kwargs):
        self.request = request
        # WARN-07: the view's validated band/page/sort state, posted back by the Undo form (D-22).
        self.return_state = dict(return_state or {})
        super().__init__(*args, **kwargs)

    @staticmethod
    def _kind_and_orphan(record):
        """``('event', CalendarEvent)`` or ``('record', ObservationRecord)`` for one confirmed row."""
        if isinstance(record, CampaignRunObservation):
            return 'record', record.observation_record
        return 'event', record.event

    def render_orphan(self, record):
        """The confirmed pair's orphan identity: an event's title and window, or a record's
        facility and observation id."""
        kind, orphan = self._kind_and_orphan(record)
        if kind == 'event':
            return f'{orphan.title} ({orphan.start_time:%Y-%m-%d}..{orphan.end_time:%Y-%m-%d})'
        return f'{orphan.facility} observation {orphan.observation_id}'

    def render_confirmed_by(self, record, value):
        """The confirmer: the staff user, "System (exact match)" for a system link (D-05).

        A ``CalendarEventMeta`` row with no ``confirmed_by`` (a self-attributed ``ALLOC:``/
        ``RUN:`` event or an adopted record event) is not a system link and keeps the table's
        empty-cell dash.
        """
        if isinstance(record, CampaignRunObservation):
            return record.confirmed_by_label()
        return value if value is not None else self.default

    def render_run(self, record):
        """The confirmed pair's run, identified by telescope/instrument + campaign.

        Phase 32: the campaign parenthetical is omitted (no placeholder) for a run with no
        campaign -- an empty parenthetical would be visual noise in a table cell.
        """
        if record.run.campaign_id is None:
            return record.run.telescope_instrument
        return f'{record.run.telescope_instrument} ({record.run.campaign.name})'

    def render_actions(self, record):
        """A single Undo button posting ``action=undo_confirmation`` (D-13) -- undoing a
        confirmation writes a dismissal row for the same pair (see
        ``AttributionDecisionView._undo_confirmation()``), so the row leaves this section for
        the Dismissed one above, not back into an open worklist.
        """
        kind, orphan = self._kind_and_orphan(record)
        decide_url = reverse('campaigns:attribution_decide')
        csrf_token = get_token(self.request) if self.request is not None else ''
        return format_html(
            '<form method="post" action="{0}">'
            '<input type="hidden" name="csrfmiddlewaretoken" value="{1}">'
            '<input type="hidden" name="action" value="undo_confirmation">'
            '<input type="hidden" name="kind" value="{2}">'
            '<input type="hidden" name="orphan_pk" value="{3}">'
            '<input type="hidden" name="run_pk" value="{4}">'
            '{5}'
            '<button type="submit" class="btn btn-sm btn-outline-secondary" '
            'onclick="return confirm(\'Undo this confirmation? '
            'It will move this pair to the Dismissed section above.\')">Undo</button>'
            '</form>',
            decide_url,
            csrf_token,
            kind,
            orphan.pk,
            record.run.pk,
            _return_state_inputs(self),
        )
