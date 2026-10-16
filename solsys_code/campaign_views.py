"""Views for the per-campaign table read path (VIEW-01/02/03/04), the public submission write
path (SUBMIT-01/04/05), the coverage-gap analysis view (GAP-02), and the staff attribution
worklist (ATTRIB-01..06, 28-CONTEXT.md D-01..D-15).

Views: ``CampaignRunTableView`` (the sortable/paginated/filterable per-campaign table,
PII-gated at the queryset layer per D-13/VIEW-03), ``CampaignListView`` (D-03's campaigns
list page), ``CampaignRunSubmissionView`` (the public intake form),
``CampaignGapAnalysisView`` (GET-triggered, cached, server-side-validated coverage-gap
analysis), ``AttributionQueueView`` (the two orphan worklists plus the Dismissed/Confirmed
sections, D-01/D-04/D-14) and ``AttributionDecisionView`` (the confirm/dismiss/undo POST
actions, D-09/D-13). Deliberately does not import ``solsys_code.views`` -- that module imports
``.ephem_utils`` at module load time, which triggers a ~1.6 GB SPICE kernel download (CLAUDE.md
"Heavy import side effect"). ``campaign_gap`` and ``campaign_attribution`` are both safe to
import at module scope here: neither reaches ``solsys_code.views`` or the heavy SPICE-loading
ephemeris module -- ``campaign_gap`` only depends on ``telescope_runs.sun_event``, and
``campaign_attribution`` only depends on ``calendar_utils``/``telescope_runs``/the ORM.
"""

import logging
import re
from datetime import datetime
from datetime import timezone as dt_timezone

from django.contrib import messages
from django.core.paginator import Paginator
from django.db import IntegrityError, transaction
from django.db.models import Case, CharField, Count, EmailField, F, Value, When
from django.http import HttpResponse, HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse, reverse_lazy
from django.utils import timezone
from django.utils.http import urlencode
from django.views.generic import FormView, ListView, TemplateView, View
from django_filters.views import FilterView
from django_tables2 import RequestConfig
from django_tables2.utils import Accessor
from django_tables2.views import SingleTableMixin
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord
from tom_targets.models import TargetList

from solsys_code import notifications
from solsys_code.solsys_code_observatory.models import Observatory

from . import campaign_attribution, campaign_forms, campaign_tally
from .campaign_filters import CampaignRunFilterSet
from .campaign_forms import CampaignGapAnalysisForm, CampaignRunSubmissionForm
from .campaign_gap import clamp_date_range, get_or_compute_gap
from .campaign_reconciler import reconcile_run
from .campaign_tables import (
    CONFIRMED_TABLE_PREFIX,
    DISMISSED_TABLE_PREFIX,
    ApprovalQueueTable,
    AttributionConfirmedTable,
    AttributionDismissedTable,
    CampaignRunTable,
)
from .campaign_utils import (
    _check_and_increment_throttle,
    build_site_candidates,
    is_placeholder_observatory,
    resolve_site,
    selection_to_obscode,
    substring_or_fuzzy_match_candidates,
    unlink_event_from_run,
)
from .mixins import StaffRequiredMixin
from .models import (
    CalendarEventDismissal,
    CalendarEventMeta,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
)
from .status_vocabulary import LABEL, MARKER, DisplayState

logger = logging.getLogger(__name__)

# 22-REVIEWS.md finding 2: a conservative DOM-id allowlist for the `input_id` GET param
# echoed back into SiteSearchView's rendered fragment. HTML auto-escaping alone is NOT
# sufficient for a value embedded in the inline `onclick=` JS-string context -- browsers
# decode HTML entities before the JS parser runs, so an HTML-escaped quote still
# terminates the JS string. A non-matching value is replaced server-side with the
# default 'id_site_raw' before it ever reaches the template context (belt-and-suspenders
# on top of the template's own `|escapejs` filter).
_INPUT_ID_RE = re.compile(r'^[-A-Za-z0-9_:.]+$')

# D-13/VIEW-03/T-15-01: the exact D-09 column list for non-staff requests. Deliberately
# enumerated explicitly (not introspected from CampaignRun._meta) so contact_person/
# contact_email can never accidentally be included -- the SQL SELECT itself never fetches
# them for non-staff, per 15-RESEARCH.md Pitfall 1's "restrict the queryset, not just the
# rendered table" recommendation. D-18 (Phase 27 CANON-01/02): the same hand-enumeration
# discipline is why 'source' is deliberately NOT on this list below -- it is internal
# provenance about which FOMO ingest path created the row, and its 'legacy' value in
# particular would read as meaningless to an outside reader. A field is invisible to
# non-staff unless explicitly added here, so the omission of 'source' is a decision.
ALLOWED_FIELDS_FOR_NON_STAFF = [
    'pk',
    'telescope_instrument',
    'site__short_name',
    'site_raw',
    'site_needs_review',
    # D-18: telescope_class is observing information of the same kind as site_raw/
    # filters_bandpass above, which are already public -- it distinguishes a legitimately
    # class-wide run from a site that failed to resolve.
    'telescope_class',
    'window_start',
    'window_end',
    'filters_bandpass',
    'run_status',
    'approval_status',
    'open_to_collaboration',
    'observation_details',
    'weather',
    'observation_outcome',
    'publication_plans',
    'comments',
]

# T-37-09-02: CampaignRunTableView is public and unauthenticated, and RequestConfig.configure()
# reads `per_page` straight from the query string, OVERRIDING table_pagination -- so following
# the rendered rows (get_table() below) removes an accidental bound the old hardcoded-25 tally
# slice used to provide for free. An uncapped `per_page` would let one GET fan the per-row tally
# pass out across an entire campaign, so this bounds the rendered page size.
#
# WR-07 (37-REVIEW.md): 100 is a deliberate tradeoff, stated in the actual query cost it
# authorises, not by analogy to CampaignListView.paginate_by below (that page's 100 rows are
# fully cached campaign summaries costing nothing marginal per row -- a different page with a
# different cost shape). This view's own test
# (test_page_query_count_grows_by_a_bounded_per_row_amount_not_unboundedly) pins the per-rendered-
# row cost of campaign_tally.tallies_for_runs() at exactly 3 queries (two live unused-rule
# queries per row plus one for the roll-up strip above the table, none of them cacheable by
# D-15 design). 100 rows x 3 queries/row ~= 300 queries is therefore the accepted anonymous
# ceiling for one unauthenticated GET to this view -- there is no throttle on this endpoint.
# Lower this constant (e.g. to 50) to halve that ceiling if 300 turns out to be too much.
MAX_TABLE_PER_PAGE = 100
# CR-01 (37-REVIEW.md): the low-end fallback for an out-of-range `per_page` (0, negative,
# unparseable-as-positive). MUST be a valid, small page size -- never MAX_TABLE_PER_PAGE, which
# would clamp a *too-small* request UP to the *most expensive* one this cap exists to bound.
# Shares the same value get() and table_pagination below already use as the default page size,
# so a degenerate per_page produces exactly what an absent per_page would.
DEFAULT_TABLE_PER_PAGE = 25  # D-11


def sanitised_table_query(query, key_sets):
    """GC-03 (WR-01): return a copy of ``query`` whose table page, size and sort values are usable.

    ``RequestConfig.configure()`` reads each table's page, size and sort straight from the query
    string, and a non-positive ``per_page`` makes django-tables2's paginator raise, so a hand-edited
    or stale link crashed the page. This is the one place those values are made safe, for every
    table view (``CampaignRunTableView``, ``ApprovalQueueView``, ``AttributionQueueView``):

    - a ``per_page`` that is a whole number above ``MAX_TABLE_PER_PAGE`` becomes
      ``MAX_TABLE_PER_PAGE`` (the ceiling T-37-09-02 exists for);
    - a ``per_page`` that is a whole number below 1 becomes ``DEFAULT_TABLE_PER_PAGE`` (CR-01 of
      37-REVIEW.md: never the maximum, which would make the cheapest-looking request the most
      expensive page);
    - a ``per_page`` that is not a whole number is dropped;
    - a page value that does not fully match ``_RETURN_PAGE_RE`` is dropped, and so is a sort value
      that does not fully match ``_RETURN_SORT_RE`` (the attribution page's return-state rules);
    - every other key, including the other tables' keys and the filter fields, is left alone.

    A page size of 1 to ``MAX_TABLE_PER_PAGE`` is honoured exactly, but written back as plain ASCII
    digits (``'010'``, ``'+10'``, ``'1_0'``, ``' 10'`` and full-width digits all become ``'10'``), and
    after the helper each table's page, page-size and sort key holds at most one value -- the last one,
    which is the value ``attribution_return_state()`` reads and the value ``RequestConfig`` uses. So a
    table and its hidden return state always read the same value (41.1-19, IN-08 / GC-03), where
    ``int('010')`` read 10 for the table but the return state's pattern dropped it. The sort keeps its
    last value rather than every usable one because the return state carries one. The key names must be
    the ones ``RequestConfig.configure()`` reads (WR-06 of 37-REVIEW.md): ``table.prefixed_page_field``,
    ``table.prefixed_per_page_field`` and ``table.prefixed_order_by_field``.

    Args:
        query: a ``QueryDict`` (normally ``request.GET``); it is not modified.
        key_sets: an iterable of ``(page_key, per_page_key, sort_key)`` tuples, one per table.

    Returns:
        QueryDict: a mutable copy of ``query`` with the unusable values clamped or removed.
    """
    sanitised = query.copy()
    for page_key, per_page_key, sort_key in key_sets:
        raw_per_page = sanitised.get(per_page_key)
        if raw_per_page is not None:
            try:
                per_page = int(raw_per_page)
            except (TypeError, ValueError):
                del sanitised[per_page_key]
            else:
                if per_page > MAX_TABLE_PER_PAGE:
                    sanitised[per_page_key] = str(MAX_TABLE_PER_PAGE)
                elif per_page < 1:
                    sanitised[per_page_key] = str(DEFAULT_TABLE_PER_PAGE)
                else:
                    # IN-08: the plain-digit text, one value, so the return state's pattern reads it too.
                    sanitised[per_page_key] = str(per_page)
        page = sanitised.get(page_key)
        if page is not None:
            if _RETURN_PAGE_RE.fullmatch(page):
                sanitised[page_key] = page
            else:
                del sanitised[page_key]
        sort = sanitised.get(sort_key)
        if sort is not None:
            if _RETURN_SORT_RE.fullmatch(sort):
                sanitised[sort_key] = sort
            else:
                del sanitised[sort_key]
    return sanitised


class CampaignRunTableView(SingleTableMixin, FilterView):
    """Sortable/paginated/filterable table of every CampaignRun for one campaign (VIEW-01/04).

    ``SingleTableMixin`` MUST be declared before ``FilterView`` in the class bases -- this MRO
    order is load-bearing (15-RESEARCH.md Pitfall 4): it ensures ``FilterView.get()`` has
    already set ``self.object_list = self.filterset.qs`` before ``SingleTableMixin`` builds the
    table from it. Reversing the order can silently unfilter the table.
    """

    model = CampaignRun
    table_class = CampaignRunTable
    filterset_class = CampaignRunFilterSet
    template_name = 'campaigns/campaignrun_table.html'
    table_pagination = {'per_page': DEFAULT_TABLE_PER_PAGE}  # D-11

    def get(self, request, *args, **kwargs):
        """T-37-09-02/CR-01: cap an attacker-controlled ``per_page`` at ``MAX_TABLE_PER_PAGE``
        (and, for a too-small value, fall back to ``DEFAULT_TABLE_PER_PAGE`` rather than
        the maximum) before anything downstream reads it.

        ``RequestConfig.configure()`` reads ``per_page`` straight from
        ``self.request.GET`` and uses it to OVERRIDE ``table_pagination`` -- so the cap
        cannot live in ``get_table_pagination()``, which ``configure()`` bypasses
        entirely for this parameter. Instead, when the incoming ``per_page`` parses as an
        integer outside ``[1, MAX_TABLE_PER_PAGE]``, it is replaced on a mutable copy of
        ``request.GET`` before ``super().get()`` runs -- every other query parameter on
        the copy (``sort``, ``page``, and every ``CampaignRunFilterSet`` field) is left
        untouched. A ``per_page`` that does not parse as an integer is dropped from the copy
        (``RequestConfig.configure()`` ignored it via its own ``except (ValueError, KeyError)``
        either way).

        CR-01 (37-REVIEW.md): the two out-of-range directions are NOT clamped to the same
        value. A too-LARGE ``per_page`` (``> MAX_TABLE_PER_PAGE``) is clamped DOWN to
        ``MAX_TABLE_PER_PAGE`` -- that is the ceiling this cap exists for. A too-SMALL
        ``per_page`` (``< 1``, i.e. ``0`` or negative) is clamped to
        ``DEFAULT_TABLE_PER_PAGE`` instead -- clamping it UP to ``MAX_TABLE_PER_PAGE``
        would make the cheapest-looking query string (``?per_page=0``) render the MOST
        expensive page this view will serve, the opposite of what a cost cap should do.

        A legitimate ``per_page`` at or below the cap (e.g. ``?per_page=50``, needed for
        the G-37-5 fix this cap ships alongside) is honoured exactly -- this is a ceiling,
        not a re-hardcoding of the old 25-row default.

        GC-03 (WR-01): the clamp now lives in ``sanitised_table_query()``, shared with the
        staff approval and attribution tables, which also drops a page or sort value that does
        not fully match ``_RETURN_PAGE_RE`` / ``_RETURN_SORT_RE`` (so ``?page=0`` opens page 1).

        WR-06 (37-REVIEW.md): the query-string field names are resolved from
        ``self.table_class._meta`` (``prefix + page_field`` / ``per_page_field`` /
        ``order_by_field``) rather than the bare literals -- that is the exact same
        ``table.prefixed_*_field`` expression ``RequestConfig.configure()`` itself
        reads (django-tables2 ``config.py``). Today the two agree only because
        ``CampaignRunTable.Meta`` sets neither ``prefix`` nor ``per_page_field``; resolving
        it dynamically means the cap keeps matching whichever parameter django-tables2
        actually reads even if that ever changes (e.g. a ``prefix`` added so a second table
        can render on the same page, as ``ApprovalQueueView`` already does).
        """
        table_meta = self.table_class._meta
        request.GET = sanitised_table_query(
            request.GET,
            [
                (
                    table_meta.prefix + table_meta.page_field,
                    table_meta.prefix + table_meta.per_page_field,
                    table_meta.prefix + table_meta.order_by_field,
                )
            ],
        )
        return super().get(request, *args, **kwargs)

    def get_queryset(self):
        """Restrict to this campaign; non-staff get a PII-safe .values() queryset (D-13).

        D-04: default-sorts resolved rows first (most recent window_start first), TBD
        (window_start is NULL) rows last -- portably across SQLite/PostgreSQL, which
        default to opposite implicit NULL-ordering directions for DESC (RESEARCH.md
        Pattern 4/Anti-Patterns). Applied here (not django-tables2's Meta.order_by,
        which only compiles bare accessor strings) for both the staff and non-staff
        branches.
        """
        campaign_pk = self.kwargs['pk']
        qs = CampaignRun.objects.filter(campaign_id=campaign_pk)
        if self.request.user.is_staff:
            return qs.select_related('site').order_by(F('window_start').desc(nulls_last=True))
        # D-09/SUBMIT-02: non-staff see approved AND rejected runs; only pending_review is
        # hidden. Queryset-level exclude (not a template conditional) so pending rows never
        # enter the non-staff SELECT -- mirrors D-13's existing discipline (T-16-07).
        qs = qs.exclude(approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
        qs = qs.order_by(F('window_start').desc(nulls_last=True))
        # VIEW-05/T-21-02: gate contact_person/contact_email at the SQL SELECT via a per-row
        # Case/When annotation keyed on the submitter's own opt-in flag -- an opted-out row's
        # real contact values are never fetched, only an empty string. ALLOWED_FIELDS_FOR_NON_STAFF
        # itself deliberately does NOT list contact_person/contact_email (RESEARCH.md
        # Anti-Pattern); they arrive only via this annotation.
        #
        # .values() MUST be called before .annotate() here (not after, despite that reading
        # more naturally): Django's annotate() rejects an alias that collides with a real model
        # field name ("The annotation 'contact_person' conflicts with a field on the model"),
        # and that check is against the model's full field list unless .values() has already
        # narrowed QuerySet._fields -- calling .values() first (without contact_person/
        # contact_email in the field list) makes the alias check pass. contact_public_opt_in
        # itself doesn't need to be in the .values() field list for the When() condition below
        # to reference it -- Django resolves F()/condition expressions against the underlying
        # column regardless of the projected .values() field list.
        qs = qs.values(*[f for f in ALLOWED_FIELDS_FOR_NON_STAFF if f not in ('contact_person', 'contact_email')])
        return qs.annotate(
            contact_person=Case(
                When(contact_public_opt_in=True, then=F('contact_person')),
                default=Value(''),
                output_field=CharField(),
            ),
            contact_email=Case(
                When(contact_public_opt_in=True, then=F('contact_email')),
                default=Value(''),
                output_field=EmailField(),
            ),
        )

    def get_table_kwargs(self):
        """D-04: 'order_by': () suppresses django-tables2's own default sort so it doesn't
        clobber get_queryset()'s nulls-last ordering (mirrors the existing
        decided_table = ApprovalQueueTable(..., order_by=()) precedent in
        ApprovalQueueView below). Interactive column-header sorting (RequestConfig)
        still works normally on top of this.

        VIEW-05: contact_person/contact_email are no longer excluded for non-staff -- they're
        always safe to render now (blank string for opted-out rows, populated for opted-in
        ones), gated at the SQL SELECT by get_queryset()'s Case/When annotation, not here.

        TALLY-01/D-08/G-37-5: the tally is no longer attached here. This method runs BEFORE
        django-tables2 has resolved ``sort``/``page``/``per_page`` (that happens inside
        ``get_table()``'s own ``RequestConfig(...).configure(table)`` call, overridden
        below), so any attempt here to predict which rows will render is one GET param
        behind by construction -- see ``get_table()``'s docstring for the fix.
        """
        return {'order_by': ()}

    def get_table(self, **kwargs):
        """G-37-5/CR-01: attach the TALLY-01/D-08 Progress tally to the table AFTER
        django-tables2 has resolved which rows it is actually going to render.

        ``SingleTableMixin.get_table()`` (called via ``super()`` first, below) builds the
        table and then runs ``RequestConfig(self.request, ...).configure(table)``, which
        reads THREE query-string parameters -- ``sort`` (``table.order_by``), ``page`` and
        ``per_page`` (both consumed by ``table.paginate()``) -- and only after that call
        returns is it known which rows ``table.paginated_rows`` will iterate. The former
        ``get_table_kwargs()`` computed a page of pks BEFORE this call, mirroring only
        ``page`` and hardcoding ``per_page`` from ``table_pagination`` -- it never saw
        ``sort`` at all, so a sorted request rendered a different 25 rows than the ones the
        tally was computed for (G-37-5, reproduced as CR-01: 5 of 25 rendered rows lost
        their tally under ``?sort=-telescope_instrument``, 5 of 30 under ``?per_page=50``).

        Reading ``table.paginated_rows`` here instead is definitionally correct for every
        combination of ``sort``, ``page`` and ``per_page``: it is the exact same ``BoundRows``
        the django-tables2 table templates (``table.html``/``bootstrap4.html``/
        ``bootstrap5.html``, none of them overridden in ``src/templates/``) iterate to
        render rows, so the tallies dict covers exactly the rendered rows with no
        reimplementation left to fall behind. Iterating it costs no extra query: it wraps
        the ONE already-evaluated, already-sliced page queryset, whose result cache is
        shared between this iteration and the template's own.

        Each row's pk is resolved via ``Accessor('pk')`` (never ``row.record.pk`` or a dict
        subscript) because a staff row is a ``CampaignRun`` model instance and a non-staff
        row is a plain dict from ``get_queryset()``'s ``.values()`` projection -- the same
        resolution ``CampaignRunTable.render_progress()`` itself uses. The resulting
        ``CampaignRun`` MODEL queryset (``site`` pre-selected so
        ``campaign_tally.night_counts_for_run()``'s per-run site-timezone read costs no
        extra query on a cache miss) is built from those pks and handed to
        ``campaign_tally.tallies_for_runs()`` for the WHOLE rendered page in one pass --
        still never one ``tally_for_run()`` call per row (D-08) -- and used only to feed
        that counts dict, never merged into ``table.data`` or rendered as a row field
        (T-37-09-01). ``get_queryset()`` and ``ALLOWED_FIELDS_FOR_NON_STAFF`` are untouched.
        """
        table = super().get_table(**kwargs)
        pks = {Accessor('pk').resolve(row.record, quiet=True) for row in table.paginated_rows}
        pks.discard(None)
        runs = list(CampaignRun.objects.filter(pk__in=pks).select_related('site'))
        table.tallies = campaign_tally.tallies_for_runs(runs)
        # FIX-10 (D-08): a rendered run drops its own [U] segment when its figure is the
        # proposal-level estimate (no allocation events of its own) and its code has a line
        # above the table. Read from the model rows built just above, so the public table's
        # .values() rows never gain a proposal_code field (T-41.1-34). A staff-only
        # pending-review run is not in the roll-up, so it drops its segment only when an
        # approved run's code put a line there; otherwise it keeps its own [U].
        line_codes = {entry['code'] for entry in self._campaign_rollup()['unused_by_proposal']}
        table.proposal_level_pks = {
            run.pk for run in runs if run.proposal_code in line_codes and table.tallies[run.pk]['unused_is_estimate']
        }
        return table

    def _campaign(self):
        """The campaign TargetList, fetched once per request (404 when it does not exist)."""
        if not hasattr(self, '_campaign_obj'):
            self._campaign_obj = get_object_or_404(TargetList, pk=self.kwargs['pk'])
        return self._campaign_obj

    def _campaign_rollup(self):
        """The TALLY-02/D-10 campaign roll-up, computed once per request: ``get_table()``
        reads its per-proposal entries and ``get_context_data()`` renders it."""
        if not hasattr(self, '_rollup'):
            self._rollup = campaign_tally.get_or_compute_rollup(self._campaign())
        return self._rollup

    def get_context_data(self, **kwargs):
        """Add the campaign (TargetList), D-14 gap-analysis-button availability, the
        TALLY-02/D-10 campaign roll-up (summary strip above the table) and the FIX-10
        per-proposal unused lines to context."""
        context = super().get_context_data(**kwargs)
        context['campaign'] = self._campaign()
        # D-14: reuse gap_analysis_available() (defined below) rather than duplicating its
        # target-count / resolved-site logic here -- gates the "Show Coverage Gaps" button.
        context['gap_analysis_available'] = gap_analysis_available(context['campaign'])
        context['rollup'] = self._campaign_rollup()
        context['rollup_segments'] = campaign_tally.tally_segments(context['rollup'])
        context['proposal_unused_lines'] = proposal_unused_lines(context['rollup'])
        return context


def proposal_unused_lines(rollup):
    """FIX-10 (D-08, UI-SPEC Surface 2): one display line per entry of the roll-up's
    ``unused_by_proposal`` list, in its order.

    Each line is ``{'code', 'text', 'title'}``: ``text`` follows the code in the template
    (``[U] ≈14 unused nights``, ``night`` when the count is 1, or ``[U] unused nights not yet
    known`` -- never zero for a code with no stored allocation), and ``title`` is the
    ``[U]`` marker's label. Marker and label come from ``status_vocabulary``, never retyped.
    The template autoescapes all three.

    Args:
        rollup: a campaign roll-up from ``campaign_tally.get_or_compute_rollup()``.

    Returns:
        list[dict[str, str]]: the lines, empty when no code has a proposal-level estimate.
    """
    marker = MARKER[DisplayState.UNUSED]
    lines = []
    for entry in rollup.get('unused_by_proposal', []):
        if entry['known']:
            count = entry['count']
            text = f'{marker} ≈{count} unused night{"" if count == 1 else "s"}'
        else:
            text = f'{marker} unused nights not yet known'
        lines.append({'code': entry['code'], 'text': text, 'title': LABEL[DisplayState.UNUSED]})
    return lines


def runs_needing_site_review():
    """D-07/27.1-03 Task 1: the live staff work queue of approved runs whose site never
    resolved and for which no ``telescope_class`` explains the absence (see the D-06 note on
    ``CampaignRun.site_needs_review`` in ``models.py``).

    Filter only -- no ``select_related``, no ``order_by``, no slice -- so each caller adds
    what it needs. This is the single definition of "needs site review"; both
    ``CampaignListView`` (a bare ``.count()`` for the staff banner) and ``ApprovalQueueView``
    (the full "Sites Needing Review" table) call this instead of each inlining their own copy
    of the filter, closing a silent-drift hazard: a future change to what counts as "needs
    review" would otherwise have to be made in two places, and a banner/page mismatch is either
    a banner that promises rows the page doesn't show, or one that hides a queue that has rows.

    Deliberately uncapped, unlike the 20-row ``decided_qs`` audit-log cap in
    ``ApprovalQueueView`` -- this is a live work queue of items genuinely needing staff action,
    and capping it would hide actionable rows. Naturally includes the projection-failed retry
    state (site set, flag still True) because the filter is on ``site_needs_review`` alone.
    """
    return CampaignRun.objects.filter(approval_status=CampaignRun.ApprovalStatus.APPROVED, site_needs_review=True)


class CampaignListView(ListView):
    """Lists every TargetList that has >= 1 CampaignRun, each linking to its table (D-03).

    ``TargetList`` has no "is this a campaign" flag -- "campaign" is purely operational: a
    TargetList with campaign_runs__isnull=False (15-RESEARCH.md Pitfall 3). Never uses
    TargetList.objects.all(), which would include unrelated saved searches/groupings.
    """

    queryset = (
        TargetList.objects.filter(campaign_runs__isnull=False)
        .distinct()
        .annotate(run_count=Count('campaign_runs'))
        # WR-05 (37-REVIEW.md): pagination needs a deterministic ordering -- an unordered
        # queryset can show/hide/duplicate rows across page loads (Django's own
        # UnorderedObjectListWarning). 'name' matches the page's own alphabetising-free,
        # simplest deterministic tiebreak; nothing about which campaigns list first was a
        # documented contract before this fix.
        .order_by('name')
    )
    template_name = 'campaigns/campaign_list.html'
    context_object_name = 'campaigns'
    # WR-05 (37-REVIEW.md), revised for G-37-4 (37-08-PLAN.md, Task 3): this page is
    # reachable anonymously, and get_context_data() below computes a get_or_compute_rollup()
    # for every listed campaign. Since G-37-4's fix, that cost is not a cache-flush-only
    # spike: each listed campaign's three unused_* keys are recomputed LIVE on EVERY
    # anonymous GET (never served from the cache, D-15), costing a campaign_records_version()
    # change-stamp probe, a run-fetch and one allocation-event lookup per run within that
    # campaign -- on top of the five record-derived keys, which stay fully cached and cost
    # nothing marginal once warm. A cache flush additionally re-derives that record-driven
    # half for every campaign too, so the O(campaigns x runs) worst case still exists there.
    # Bounding the page to 100 campaigns bounds both costs per request, while keeping every
    # campaign's tally genuinely visible to any visitor (TALLY-01) -- never hidden behind a
    # cache-hit gate -- just reachable a page at a time once the list is long enough to
    # matter.
    paginate_by = 100

    def get_context_data(self, **kwargs):
        """Add the three staff-only banner counts: pending_count, its 27.1-03 sibling, and
        the Phase 28 attribution-backlog count (D-02).

        All three are computed unconditionally -- the template gates their display on
        request.user.is_staff, so it's harmless to compute for anonymous/non-staff visitors
        too (D-10: list membership itself is unchanged), and a bare integer discloses nothing
        on its own. The second and third counts each reuse their own single shared queryset
        helper (``runs_needing_site_review()`` / ``campaign_attribution``'s one shared
        attribution-backlog-count function) rather than an inline ``.count()``, so the banner
        and the page each of them drives can never drift apart from the other.
        """
        context = super().get_context_data(**kwargs)
        context['pending_count'] = CampaignRun.objects.filter(
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW
        ).count()
        context['site_review_count'] = runs_needing_site_review().count()
        context['attribution_count'] = campaign_attribution.orphans_needing_attribution_count()
        # TALLY-02/D-10: one cached roll-up per listed campaign, attached directly to each
        # campaign object so the template reads campaign.rollup.nights_observed -- iterating
        # context['campaigns'] here (rather than a second queryset) caches the same queryset
        # result the template itself iterates, so this costs no extra campaign-list query.
        for campaign in context['campaigns']:
            campaign.rollup = campaign_tally.get_or_compute_rollup(campaign)
        return context


class CampaignRunSubmissionView(FormView):
    """Public intake form for a single observing run, pending staff review (SUBMIT-01/04/05).

    A honeypot trip (``alt_contact_info`` populated) short-circuits to the exact same
    thanks-page redirect as a genuine submission -- no ``CampaignRun`` created, no email sent,
    no error signal (SUBMIT-04, 16-RESEARCH.md Pattern 3). A natural-key collision on
    ``.objects.create()`` (Pitfall 4) degrades to a friendly non-field form error, never a 500.
    """

    form_class = CampaignRunSubmissionForm
    template_name = 'campaigns/campaignrun_submit_form.html'
    success_url = reverse_lazy('campaigns:submission_thanks')

    def form_valid(self, form):
        """Create the CampaignRun (or silently drop a honeypot trip) and notify staff."""
        if form.cleaned_data.get('alt_contact_info'):
            # SUBMIT-04: bot tripped the honeypot -- fall straight through to the same success
            # redirect as a genuine submission. No create, no email, no error signal.
            return redirect('campaigns:submission_thanks')
        try:
            # Wrapped in its own atomic block (savepoint): without it, the IntegrityError
            # caught below poisons the outer request/test transaction, and any subsequent
            # query (e.g. re-rendering the form's ModelChoiceField) raises
            # TransactionManagementError instead of the intended friendly form error.
            with transaction.atomic():
                run = CampaignRun.objects.create(
                    campaign=form.cleaned_data['campaign'],
                    telescope_instrument=form.cleaned_data['telescope_instrument'],
                    site_raw=form.cleaned_data['site_raw'],
                    # SCHED-02: window_start/window_end come from the form's clean(), which
                    # runs the free-text obs_date through parse_obs_window() -- single-night
                    # collapse (start == end) for one date or an equal-endpoint range, a real
                    # start..end span for a multi-night range, and both None for a blank
                    # (TBD) submission.
                    window_start=form.cleaned_data['window_start'],
                    window_end=form.cleaned_data['window_end'],
                    filters_bandpass=form.cleaned_data['filters_bandpass'],
                    observation_details=form.cleaned_data['observation_details'],
                    open_to_collaboration=form.cleaned_data['open_to_collaboration'],
                    contact_person=form.cleaned_data['contact_person'],
                    contact_email=form.cleaned_data['contact_email'],
                    contact_public_opt_in=form.cleaned_data['contact_public_opt_in'],
                    comments=form.cleaned_data['comments'],
                    # CANON-01: WEB is the one source value for which approval genuinely is
                    # required (26-DECISION.md Criterion 1's derivation rule).
                    source=CampaignRun.Source.WEB,
                    # approval_status intentionally not set -- model default is PENDING_REVIEW.
                    # site/site_needs_review intentionally not set -- resolved at approval
                    # time (D-07).
                )
        except IntegrityError:
            # Pitfall 4: two submitters proposing the same campaign+telescope_instrument+
            # resolved window (a single night OR an identical range) -- or the same
            # campaign+telescope_instrument+contact_person when the date is left blank
            # (TBD) -- collide on one of CampaignRun's two partial natural-key
            # UniqueConstraints. Friendly form error, never a 500. Requirement 7 (see
            # 260714-ilz-SUMMARY.md): this handler already covers the range case unchanged;
            # only the wording below was broadened to read correctly for a window as well
            # as a single date.
            form.add_error(
                None,
                'A run for this telescope for this observing window already exists for this campaign. '
                'Check the campaign table, or contact a coordinator if you believe this is a mistake.',
            )
            return self.form_invalid(form)
        self._notify_staff(run)
        return redirect('campaigns:submission_thanks')

    def _notify_staff(self, run):
        """Email every staff user with an email on file that a submission is pending (SUBMIT-05).

        Body/subject intentionally carry no PII (D-04) -- a bare ping plus the approval-queue
        link, nothing about the submitter, telescope, or campaign. Delegates to the shared,
        request-free ``notifications.notify_staff()`` helper (Phase 36, D-11) so this call
        site and the unattended runner's own failure-notification call site can never drift
        apart on the recipient rule or the no-PII body -- only the base URL and the
        outage-tolerance differ between the two.
        """
        # WR-03: campaigns:approval_queue is wired up by campaign_urls.py/src/fomo/urls.py in
        # this same shipped changeset, so reverse() always succeeds here -- no NoReverseMatch
        # fallback needed.
        queue_url = notifications.absolute_url(reverse('campaigns:approval_queue'))
        notifications.notify_staff(
            subject='FOMO: new campaign run submission pending review',
            message=f'A new run submission is pending review: {queue_url}',
            fail_silently=True,  # Pitfall 6: a mail outage must never break the submission
        )


class ApprovalQueueView(StaffRequiredMixin, TemplateView):
    """Staff-only two-section approval queue: pending review + recently decided (D-01/D-02).

    Two independent ``ApprovalQueueTable`` instances are built by hand from two separate
    querysets (16-RESEARCH.md Pattern 5) rather than routed through ``MultiTableMixin``, since
    the pending/decided querysets have genuinely asymmetric filtering (not a list of symmetric
    tables). ``StaffRequiredMixin`` gates the whole view -- this page must NOT follow Phase 15's
    soft-filter (``.values()``) pattern; anonymous/non-staff requests are redirected before any
    pending-submission content (which includes contact PII) is ever rendered (T-16-03).
    """

    template_name = 'campaigns/approval_queue.html'

    def get_context_data(self, **kwargs):
        """Build the pending (actionable) and recently-decided (read-only) tables."""
        context = super().get_context_data(**kwargs)
        pending_qs = CampaignRun.objects.filter(
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW
        ).select_related('campaign', 'site')
        # Pitfall 1: CampaignRun has no modified/timestamp field -- order by -pk (a reasonable
        # recency proxy) and cap at 20 rows. Materialized to a list before handing it to the
        # table: django-tables2's table construction would otherwise re-sort the data, and
        # Django refuses to call .order_by() again on an already-sliced queryset (`Cannot
        # reorder a query once a slice has been taken`). A plain list sidesteps that entirely
        # (django-tables2 sorts lists in Python via TableListData.order_by), and order_by=()
        # below suppresses any default sort so the -pk selection order is preserved on first
        # render (D-04's nulls-last window sort is a CampaignRunTableView-only concern; this
        # queue view intentionally orders by recency, not window_start).
        decided_qs = (
            CampaignRun.objects.exclude(approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
            .select_related('campaign', 'site')
            .order_by('-pk')[:20]
        )
        # SITE-01/Pitfall 5: build the merged local+MPC candidate pool exactly once per
        # request (never per row) -- build_site_candidates() is itself 24h-cached, but
        # calling it once here still avoids a per-row cache.get() round-trip. Never
        # raises (Plan 21-01's local-only fallback), so no try/except is needed here.
        candidate_pool = build_site_candidates()
        pending_table = ApprovalQueueTable(
            pending_qs,
            prefix='pending-',
            request=self.request,
            candidate_pool=candidate_pool,
            empty_text='No submissions waiting for review.',
        )
        decided_table = ApprovalQueueTable(
            list(decided_qs),
            prefix='decided-',
            show_actions=False,
            status_actions=True,
            request=self.request,
            empty_text='No decisions recorded yet.',
            order_by=(),
        )
        # D-07/27.1-03: approved runs whose site never resolved -- the "dead end" this phase
        # closes. See the shared helper's docstring above for the uncapped-queue and
        # single-definition rationale; this call site adds only select_related/order_by.
        review_qs = runs_needing_site_review().select_related('campaign', 'site').order_by('-pk')
        review_table = ApprovalQueueTable(
            list(review_qs),
            prefix='review-',
            request=self.request,
            # Pitfall 5: reuse the SAME candidate_pool already computed above for
            # pending_table -- never call build_site_candidates() a second time per request.
            candidate_pool=candidate_pool,
            mode='resolve',
            empty_text='No sites currently need review.',
            order_by=(),
        )
        # GC-03 (WR-01): make each table's page, size and sort usable before RequestConfig reads them.
        self.request.GET = sanitised_table_query(
            self.request.GET,
            [
                (table.prefixed_page_field, table.prefixed_per_page_field, table.prefixed_order_by_field)
                for table in (pending_table, decided_table, review_table)
            ],
        )
        RequestConfig(self.request).configure(pending_table)
        RequestConfig(self.request).configure(decided_table)
        RequestConfig(self.request).configure(review_table)
        context['pending_table'] = pending_table
        context['decided_table'] = decided_table
        context['review_table'] = review_table
        return context


# T-23-05: fixed whitelist mapping a POST action value to the RunStatus it sets -- the
# run_status value written is always looked up here, never taken from raw request text.
_ACTION_TO_RUN_STATUS = {
    'mark_cancelled': CampaignRun.RunStatus.CANCELLED,
    'mark_weather_failure': CampaignRun.RunStatus.WEATHER_TECH_FAILURE,
}


def _message_reconcile_side_effects(request, result) -> None:
    """WR-12 (33-REVIEW.md): the single wording for what a ``reconcile_run()`` call actually
    did, shared by all three call sites inside ``CampaignRunDecisionView`` -- approve,
    ``_resolve_site()`` and ``_set_run_status()`` -- which together cover the four staff
    actions (approve, resolve site, mark cancelled, mark weather failure). Defining this
    once is the point: three call sites each growing their own wording is exactly how a
    staff-facing message drifts out of sync with what the reconciler actually reports.

    Emits a warning naming ``result.detached`` when it is non-zero (entries were released
    back into the attribution queue), a second warning naming ``result.legacy_deleted``
    when it is non-zero (Task 1, Phase 35: leftover per-night events from the retired
    ``RUN:{pk}:{date}`` family, belonging to a run that now dispatches to the whole-window
    container, deleted as one-time churn -- never a detach, since there is no attribution
    left to release once the row is gone), an info message naming ``result.detach_declined``
    when it is non-zero (entries were left attributed because a person had already confirmed
    them -- 33-10 Task 1, UAT option B, 2026-09-09), and an info message naming
    ``result.remint_declined`` when it is non-zero (an allocation night's boundaries were
    left unchanged because a person's confirmation, an observation link, or an unverified
    companion row outranks the automated correction -- 35-23, CR-04/WR-06). No message names
    a contact field, an email, a ``source`` value or another run's identity -- only counts
    and this run's own calendar state.
    """
    if result.detached:
        messages.warning(
            request,
            f'{result.detached} calendar entr{"y" if result.detached == 1 else "ies"} '
            'released back into the attribution queue.',
        )
    if result.legacy_deleted:
        messages.warning(
            request,
            f'{result.legacy_deleted} leftover per-night calendar entr'
            f'{"y" if result.legacy_deleted == 1 else "ies"} deleted -- this run now keeps a single '
            'whole-window entry.',
        )
    if result.detach_declined:
        messages.info(
            request,
            f'{result.detach_declined} superseded entr{"y" if result.detach_declined == 1 else "ies"} '
            'left attributed -- someone had already confirmed them.',
        )
    if result.remint_declined:
        messages.info(
            request,
            f'{result.remint_declined} allocation night{"" if result.remint_declined == 1 else "s"} kept '
            f"{'its' if result.remint_declined == 1 else 'their'} existing boundaries -- a person's "
            'confirmation, an observation link, or an unverified companion row outranks this automated '
            'correction.',
        )


class CampaignRunDecisionView(StaffRequiredMixin, View):
    """POST-only atomic approve/reject decision endpoint (SUBMIT-03) + calendar projection,
    plus the resolve_site action (D-08) that resolves an approved run's still-unmatched site
    and retroactively projects the calendar event approval skipped.

    A single conditional ``.filter(pk=pk, approval_status=PENDING_REVIEW).update(...)`` proves
    the double-approve no-op (T-16-02): a second decision POST on an already-decided row
    matches zero rows, so the calendar projection below is never re-triggered (CAL-03).
    ``http_method_names = ['post']`` ensures a GET (crawler prefetch, bare ``<a href>``) can
    never trigger a state change (T-16-06).
    """

    http_method_names = ['post']

    def post(self, request, pk):
        """Atomically transition a CampaignRun and, on approve, project a CalendarEvent."""
        action = request.POST.get('action')
        if action not in ('approve', 'reject', 'resolve_site', 'mark_cancelled', 'mark_weather_failure'):
            return HttpResponseBadRequest()
        if action == 'resolve_site':
            return self._resolve_site(request, pk)
        if action in ('mark_cancelled', 'mark_weather_failure'):
            return self._set_run_status(request, pk, action)
        new_status = CampaignRun.ApprovalStatus.APPROVED if action == 'approve' else CampaignRun.ApprovalStatus.REJECTED
        updated_count = CampaignRun.objects.filter(
            pk=pk, approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW
        ).update(approval_status=new_status)

        if updated_count == 1 and action == 'approve':
            try:
                run = CampaignRun.objects.get(pk=pk)
                # D-06: only resolve the site once. An already-resolved run.site (from CSV
                # import, tier 1/2 auto-resolution, or a prior staff-UI resolution) must never
                # be re-resolved on a later approve -- e.g. after the except Exception revert
                # below reverts approval_status back to PENDING_REVIEW while leaving run.site
                # set, a second approve POST would otherwise re-hit resolve_site()
                # unconditionally (RESEARCH.md Pitfall 3, the live clobbering bug this closes).
                # A satellite-type site_selection (250/274/289) now resolves through Tier 2
                # to a real SATELLITE_OBSTYPE Observatory (quick task 260725-kn4 removed the
                # to_observatory() TypeError that used to make this fall through to a Tier-3
                # placeholder). campaign_reconciler._reconcile_container()'s satellite branch
                # handles it with a whole-day-span event, not the ground sun_event() path.
                # WR-01 (22-REVIEW.md re-review): mirrors _resolve_site()'s placeholder-aware
                # guard below -- a run whose site is already a tier-3 placeholder (e.g. from
                # CSV import) is not a genuine resolution either, so it must still re-enter
                # resolution here, not only when site is None.
                if run.site is None or is_placeholder_observatory(run.site):
                    # D-07: reuse the existing 3-tier site resolver rather than
                    # re-implementing it. SITE-02: prefer the staff-submitted site_selection
                    # (Plan 21-03's inline input) over the originally-submitted site_raw,
                    # falling back to site_raw when blank. On approve we resolve the site but
                    # never auto-create a placeholder Observatory for unresolvable public free
                    # text (unlike the already-vetted CSV import path) -- the run is still
                    # approved with site=None + site_needs_review=True (site failure never
                    # blocks approval; the calendar projection below needs a resolved site, so
                    # an unresolved site simply means no CalendarEvent yet, not a blocked
                    # approval).
                    selection = request.POST.get('site_selection', '').strip() or run.site_raw
                    # CR-01: the live-search widget offered on the row
                    # (ApprovalQueueTable.render_site -> _render_site_search_widget) surfaces
                    # MPC-sourced display strings (name_utf8/short_name/old_names), not
                    # obscodes -- resolve the submitted text back to its obscode before calling
                    # resolve_site(), which otherwise treats its argument as a literal obscode.
                    # selection_to_obscode() maps an exact pool hit (a display string or
                    # obscode picked/typed verbatim) AND the suggestion widget's COMBINED
                    # 'display (obscode)' click value (debug/site-resolve-list-old-names) back
                    # to the obscode; anything else passes through unchanged.
                    obscode_selection = selection_to_obscode(selection)
                    site, needs_review = resolve_site(obscode_selection, create_placeholder=False)
                    # D-06 (26-CONTEXT.md:94): telescope_class is a permanent "why is there no
                    # site" fact, not cleared once a site is known -- a resolved run does not
                    # stop needing review just because it now has a site if it never carried a
                    # class, but a classed run was never a resolution failure in the first
                    # place. Phase 27 code-review finding CR-01 proposed clearing
                    # run.telescope_class here on resolution; the user REJECTED CR-01 because
                    # its mutual-exclusivity premise is invalid (27-REVIEW-FIX.md). Do NOT add
                    # 'telescope_class' to update_fields below.
                    run.site, run.site_needs_review = site, needs_review and not run.telescope_class
                    run.save(update_fields=['site', 'site_needs_review'])

                # Projection now runs through the shared reconciler (D-01/D-03/RECON-08).
                # WR-12: the approve branch now captures the ReconcileResult so it can warn
                # about a release/decline via the shared side-effect messenger below -- it
                # previously discarded it entirely. reconcile_run() still raises ValueError
                # when sun_event() fails (e.g. a Tier-2-resolved site with a blank timezone)
                # so resolve_site() can treat it as a real failure. approve() has no retry
                # surface to protect (unlike resolve_site()'s "Sites Needing Review" row), so
                # it swallows specifically this expected-failure-mode ValueError here to
                # preserve its original behavior: the approval still succeeds without a
                # calendar entry (D-04). Anything else reconcile_run() raises (e.g.
                # insert_or_create_calendar_event() itself failing) is a genuine unexpected
                # failure and still falls through to the broader except Exception below,
                # which reverts the approval.
                try:
                    result = reconcile_run(run)
                except ValueError:
                    logger.debug(
                        'Calendar projection skipped for CampaignRun %s on approve '
                        '(sun_event ValueError, e.g. blank site timezone).',
                        pk,
                    )
                else:
                    _message_reconcile_side_effects(request, result)
            except Exception:
                # CR-01: the conditional .update() above is its own auto-committed statement,
                # so the APPROVED transition has already landed. If site resolution (a network
                # call to the MPC Obscodes API) or calendar projection then fails, revert
                # approval_status back to PENDING_REVIEW so the run is never left permanently
                # "approved" with no CalendarEvent and no way to re-decide it -- without this,
                # the double-approve guard above makes that half-approved state unrecoverable
                # through the UI.
                logger.exception('Approve side-effects failed for CampaignRun %s; reverted to pending review.', pk)
                CampaignRun.objects.filter(pk=pk).update(approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
                messages.error(
                    request,
                    'Approval failed while resolving the site or projecting the calendar event. '
                    'This run has been reset to pending review -- please try again.',
                )
                return redirect('campaigns:approval_queue')
            messages.success(request, 'Run approved.')
        elif updated_count == 1:
            messages.success(request, 'Run rejected.')
        elif CampaignRun.objects.filter(pk=pk).exists():
            # WR-01: the conditional .update() above returns 0 both when the row exists but
            # was already decided, and when pk never existed at all -- distinguish the two so a
            # deleted/stale/tampered pk gets an honest "no longer exists" message instead of the
            # factually-wrong "already decided by someone else".
            messages.warning(request, 'This run was already decided by someone else.')
        else:
            messages.error(request, 'This run no longer exists.')
        return redirect('campaigns:approval_queue')

    def _resolve_site(self, request, pk):
        """D-07/D-08: resolve an approved run's still-unmatched site, then retroactively
        reconcile the calendar event(s) approval skipped.

        Ordering is deliberately load-bearing (22-REVIEWS.md findings 3/5/6/8c):
        ``site_needs_review`` is cleared ONLY after ``reconcile_run()`` returns without
        raising -- never before, and never on a reconcile failure -- so a failed reconcile
        leaves the run visible in the Sites Needing Review table (its retry surface) instead
        of vanishing into a dead end. The site write itself is a single conditional queryset
        update (not a plain re-fetch + in-Python check) so two racing staff POSTs cannot both
        claim the write.

        22-06 gap closure (UAT gap 2B): a tier-3 PLACEHOLDER site (``resolve_site()``'s
        ``create_placeholder`` fallback -- name prefixed ``NEEDS REVIEW: ``) is not a
        genuine resolution, so it's also eligible for replacement here, alongside the
        site=None case -- see ``is_placeholder_observatory()`` below. A genuinely-resolved
        (non-placeholder) site is still never re-resolved (D-06).
        """
        # Pitfall 2: re-fetch fresh from the DB -- never trust a stale in-memory instance.
        run = get_object_or_404(CampaignRun, pk=pk)

        # Business-logic bypass guard (Security "business-logic bypass" domain): validate
        # state server-side, never just trust the button was only offered on eligible rows.
        # D-06 (26-CONTEXT.md:94): a classed run can no longer carry site_needs_review=True
        # at all (every writer now honours telescope_class), so it is already ineligible
        # here via this same guard -- no separate telescope_class check is needed. The
        # conditional claim further below (the site-write .update()) must NOT gain a
        # 'telescope_class': '' write; Phase 27 finding CR-01 proposed exactly that and the
        # user REJECTED it (27-REVIEW-FIX.md) because telescope_class is never cleared.
        if run.approval_status != CampaignRun.ApprovalStatus.APPROVED or not run.site_needs_review:
            messages.warning(request, 'This run is not awaiting site resolution.')
            return redirect('campaigns:approval_queue')

        # 22-06: capture the pre-read site pk (None when unresolved, the placeholder
        # Observatory's own pk when a placeholder) BEFORE any write -- the conditional
        # claim below keys on this exact value so two racing staff POSTs can never
        # double-write (D-06).
        previous_site_id = run.site_id

        # D-06 never-re-resolve guard, extended for 22-06: only resolve when the site
        # isn't set yet, OR is a tier-3 placeholder (not a genuine resolution). A run with
        # a REAL Observatory already set + site_needs_review still True is the
        # projection-failed retry state (finding 8c) -- resolve_site is never called again
        # for it; it falls straight through to the projection retry below.
        if run.site is None or is_placeholder_observatory(run.site):
            # SITE-02: prefer the staff-submitted site_selection over the originally-
            # submitted site_raw, falling back to site_raw when blank.
            selection = request.POST.get('site_selection', '').strip() or run.site_raw
            # Map the widget selection back to its obscode before calling resolve_site(),
            # which otherwise treats its argument as a literal obscode. selection_to_obscode()
            # handles the suggestion widget's COMBINED 'display (obscode)' input value (the
            # exact 'Could not resolve that site' bug in debug/site-resolve-list-old-names) as
            # well as a bare obscode / bare display string typed or picked verbatim.
            obscode_selection = selection_to_obscode(selection)
            site, needs_review = resolve_site(obscode_selection, create_placeholder=False)
            if site is None:
                # Nothing was written -- D-09: never fabricate a second placeholder from
                # unresolvable input. The flag is already True, the row (still pointing at
                # its existing placeholder, if any) stays in the review table for another
                # attempt.
                messages.error(
                    request,
                    'Could not resolve that site. Try a different search term or an exact '
                    'MPC code, or use Create new Observatory.',
                )
                return redirect('campaigns:approval_queue')

            # 22-REVIEWS.md finding 5: claim the site write with a single conditional
            # queryset update mirroring the approve/reject staleness guard
            # (`updated_count == 1` discipline) -- deliberately writing `site` ONLY, never
            # `site_needs_review` (finding 3: the flag must never clear before a successful
            # projection). Not using transaction.atomic()+select_for_update() here -- the
            # conditional-update claim is this codebase's established guard and behaves
            # uniformly on SQLite.
            #
            # 22-06: keyed on `site_id=previous_site_id` (not the old hard-coded
            # `site__isnull=True`) so the same conditional-claim guard covers both the
            # unresolved case (Django treats `site_id=None` as IS NULL -- byte-equivalent
            # to the old filter) and the placeholder-replacement case: a competing POST
            # that already changed the site away from `previous_site_id` matches zero rows.
            claimed = CampaignRun.objects.filter(
                pk=pk,
                approval_status=CampaignRun.ApprovalStatus.APPROVED,
                site_needs_review=True,
                site_id=previous_site_id,
            ).update(site=site)
            if claimed == 0:
                # A racing staff POST resolved (or is resolving) this run first -- the
                # loser's site value is never written, and no projection fires for it.
                messages.warning(request, "This run's site was already resolved by someone else.")
                return redirect('campaigns:approval_queue')
            run.refresh_from_db()

            # WR-03 (22-REVIEW.md re-review): the just-replaced placeholder Observatory (if
            # any) is now orphaned by this run -- delete it so it stops satisfying
            # is_placeholder_observatory() and no longer pollutes the search-suggestion pool
            # (CR-02) for the next, unrelated resolution attempt. Guarded on no other
            # CampaignRun still referencing it: the same placeholder obscode can be shared by
            # more than one still-unresolved row (e.g. several CSV-imported runs at one
            # still-unconfigured site), so it's only safe to delete once nothing points to it
            # anymore.
            if previous_site_id is not None:
                try:
                    previous_site = Observatory.objects.get(pk=previous_site_id)
                except Observatory.DoesNotExist:
                    pass
                else:
                    if (
                        is_placeholder_observatory(previous_site)
                        and not CampaignRun.objects.filter(site_id=previous_site_id).exists()
                    ):
                        previous_site.delete()

        # Reconcile, inside its own NON-reverting try/except (never reuse the approve
        # branch's revert-to-PENDING_REVIEW except block -- reverting an already-APPROVED
        # run would resurrect it into the pending queue, reintroducing the dead end this
        # phase closes).
        try:
            result = reconcile_run(run)
        except Exception:
            logger.exception('Calendar reconcile failed for CampaignRun %s during resolve_site.', pk)
            messages.warning(
                request,
                "Site resolved, but the calendar entry couldn't be created automatically -- "
                'the run stays in Sites Needing Review; use Resolve to retry.',
            )
            return redirect('campaigns:approval_queue')

        # Only after the reconcile call returned without raising: clear the flag.
        run.site_needs_review = False
        run.save(update_fields=['site_needs_review'])
        _message_reconcile_side_effects(request, result)
        # WR-12 (33-REVIEW.md): keyed on what actually happened, not on
        # `skipped_reason is None` alone -- a run whose every night was already covered by
        # an attributed entry elsewhere (D-01/ANNOT-01) has `skipped_reason is None` too, and
        # must not claim 'run added to the calendar' when nothing was added.
        if result.skipped_reason is not None:
            messages.success(request, 'Site resolved.')
        elif result.created or result.updated:
            messages.success(request, 'Site resolved — run added to the calendar.')
        else:
            messages.success(
                request,
                f'Site resolved — {result.skipped_nights} night(s) are already covered by entries '
                'attributed to this run, so no new calendar entries were created.',
            )
        return redirect('campaigns:approval_queue')

    def _set_run_status(self, request, pk, action):
        """D-03/D-04/D-05: mark an already-APPROVED run cancelled or weathered, and reconcile
        EVERY CalendarEvent belonging to this run through the shared reconciler (RECON-08/09).

        Mirrors ``_resolve_site()``'s shape: a server-side business-logic guard (never trust
        the Decided-table button was only rendered for an APPROVED row -- T-23-01), then a
        staleness-safe conditional queryset ``.update()`` (T-23-04/REVIEW finding #1) whose
        returned row count is checked BEFORE ``run.refresh_from_db()`` or the reconcile call
        below -- a concurrent approval_status change or row delete between the guard read
        and the write must never reach ``refresh_from_db()`` (which would raise
        ``CampaignRun.DoesNotExist`` on a deleted row) or silently report false success.

        Whether this action creates or only updates events is no longer decided here --
        ``reconcile_run()``'s stage-0 guard (``_skip_reason()``) is the single source of truth
        (D-01): a TBD-window run or a run with an unresolved, unclassed site still ends with
        zero events after this call, but an APPROVED, site-resolved run that never had an
        event (e.g. its original approve/resolve reconcile failed, or it arrived via a path
        that never reconciled) now gets its per-night events created here, titled with the
        ``[CANCELLED]``/``[WEATHERED]`` prefix from the very first write. This is a deliberate
        behavior change from the retired always-update-only era, which never fabricated an
        event for a run that had none.

        The reconcile call below is wrapped in a non-reverting try/except (PR-REVIEW-F1):
        ``run_status`` is already committed by the conditional ``.update()`` above by the time
        it runs, so a reconcile failure (DB/network/runtime) never reverts it and never
        surfaces as an uncaught 500 -- it logs the exception and warns the user that the status
        change was saved but the calendar entry needs a retry of the same action.
        """
        run = get_object_or_404(CampaignRun, pk=pk)

        # T-23-01: business-logic bypass guard -- only an already-APPROVED run may have its
        # run_status changed via this endpoint.
        if run.approval_status != CampaignRun.ApprovalStatus.APPROVED:
            messages.warning(request, 'This run has not been approved yet.')
            return redirect('campaigns:approval_queue')

        new_run_status = _ACTION_TO_RUN_STATUS[action]
        updated_count = CampaignRun.objects.filter(pk=pk, approval_status=CampaignRun.ApprovalStatus.APPROVED).update(
            run_status=new_run_status
        )
        if updated_count == 0:
            # REVIEW finding #1/T-23-04: the row was concurrently changed or deleted between
            # the guard read above and this conditional update -- never reach
            # refresh_from_db() (CampaignRun.DoesNotExist on a deleted row) or the
            # reconcile call below.
            messages.warning(request, "This run's status could not be updated (it may have been modified or deleted).")
            return redirect('campaigns:approval_queue')

        run.refresh_from_db()

        # PR-REVIEW-F1: run_status is already committed above -- this call is wrapped in a
        # non-reverting try/except (mirrors _resolve_site()'s reconcile guard) so a reconcile
        # failure never reverts the status change and never bubbles up as an uncaught 500.
        # reconcile_run() builds the [CANCELLED]/[WEATHERED] title and the "Run status:"
        # description line itself (event_title()/event_description()), so no title-helper
        # call or prefix lookup is needed here.
        try:
            result = reconcile_run(run)
        except Exception:
            logger.exception('Calendar sync failed for CampaignRun %s during _set_run_status.', pk)
            messages.warning(
                request,
                'Run status was updated, but the calendar entry could not be synced -- '
                'retry the same action to sync the calendar.',
            )
            return redirect('campaigns:approval_queue')

        _message_reconcile_side_effects(request, result)
        messages.success(request, 'Run status updated.')
        return redirect('campaigns:approval_queue')


def gap_analysis_available(campaign) -> bool:
    """D-14: whether coverage-gap analysis makes sense for this campaign.

    False when the campaign has zero ``Target``s, or none of its ``CampaignRun``s have a
    resolved ``site`` at all -- there is nothing to compute observability against either way.
    Reused by Plan 03's ``CampaignRunTableView`` to gate the "Show Coverage Gaps" button
    (disabled + explanatory helper text when unavailable, never a dead clickable button).
    """
    if campaign.targets.count() == 0:
        return False
    return CampaignRun.objects.filter(campaign=campaign, site__isnull=False).exists()


def _as_pk_or_none(raw: str | None) -> int | None:
    """Parse a raw GET-param string as a pk, or None if it isn't a valid integer (CR-01).

    Guards every `target`/`site` pk lookup in `CampaignGapAnalysisView` before it reaches
    `.filter(pk=...)` -- Django's `IntegerField.get_prep_value()` raises a bare `ValueError`
    for a non-integer string, which would otherwise crash the view with an unhandled 500
    instead of the documented `HttpResponseBadRequest` (T-17-01/Pitfall 3).
    """
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


class CampaignGapAnalysisView(TemplateView):
    """Coverage-gap analysis page (GAP-02): observable-but-unclaimed dates for a campaign
    target + site, computed on request or served from the 1-hour result cache (D-09/D-10).

    Public/read-only, same posture as ``CampaignRunTableView`` -- no ``StaffRequiredMixin``.
    A plain GET (not htmx) triggers computation, per D-09; the fast per-campaign table view
    never imports this module's computation path inline. Re-derives the campaign's allowed
    target/site sets server-side and validates any submitted ``target``/``site`` pk against
    them before either reaches a query or the cache key -- the campaign-scoped dropdown only
    constrains what's *offered*, never what a raw request can submit
    (``HttpResponseBadRequest`` on mismatch, T-17-01/Pitfall 3).
    """

    template_name = 'campaigns/campaignrun_gap_analysis.html'

    def get(self, request, *args, **kwargs):
        """Resolve campaign/target/site/range server-side, then render the form and any result."""
        campaign = get_object_or_404(TargetList, pk=self.kwargs['pk'])
        available = gap_analysis_available(campaign)
        form = CampaignGapAnalysisForm(request.GET or None, campaign=campaign)
        context = self.get_context_data(campaign=campaign, form=form, gap_analysis_available=available)

        if not available:
            # D-14: nothing to compute -- render the disabled-state page, no computation.
            return self.render_to_response(context)

        # D-12: a single-target campaign auto-uses its sole Target, ignoring any submitted
        # target pk; a multi-target campaign requires one and re-validates it server-side
        # against the campaign's own targets (never trusting the dropdown alone).
        if campaign.targets.count() == 1:
            target = campaign.targets.first()
        else:
            target_pk_raw = request.GET.get('target')
            if not target_pk_raw:
                # No selection submitted yet -- render just the form, no computation.
                return self.render_to_response(context)
            # CR-01: a non-numeric pk (e.g. ?target=abc) must never reach `.filter(pk=...)`
            # un-guarded -- Django's IntegerField.get_prep_value() raises a bare ValueError
            # for a non-integer string, which would otherwise crash this view with an
            # unhandled 500 instead of the documented HttpResponseBadRequest.
            target_pk = _as_pk_or_none(target_pk_raw)
            target = target_pk is not None and campaign.targets.filter(pk=target_pk).first()
            if not target:
                # T-17-01/Pitfall 3 (IDOR): never a raw 400 page -- re-render the selection
                # form with the UI-SPEC's alert-danger copy (17-03-PLAN.md Task 1).
                context['idor_error'] = True
                return self.render_to_response(context, status=400)

        # D-13: re-derive the campaign's allowed site set server-side (same query the form
        # uses) and validate the submitted site pk is a member before using it anywhere.
        site_pk_raw = request.GET.get('site')
        if not site_pk_raw:
            return self.render_to_response(context)
        allowed_sites = Observatory.objects.filter(campaign_runs__campaign=campaign).distinct()
        # CR-01/WR-04: guard the non-numeric-pk case the same way as `target` above, and
        # collapse the `.exists()` + `.get()` pair into a single `.filter(...).first()`
        # query to close the TOCTOU window between the existence check and the fetch.
        site_pk = _as_pk_or_none(site_pk_raw)
        site = site_pk is not None and allowed_sites.filter(pk=site_pk).first()
        if not site:
            # T-17-01/Pitfall 3 (IDOR): same treatment as the out-of-scope target case above.
            context['idor_error'] = True
            return self.render_to_response(context, status=400)

        # D-11/WR-03: use the already-bound, already-validated form's cleaned_data instead
        # of re-parsing raw request.GET by hand -- a form validation failure now renders the
        # form's own errors instead of silently substituting the 90-day default window.
        if not form.is_valid():
            return self.render_to_response(context, status=400)
        # FIX-09 (D-09): the window starts at the chosen start date (any date, past or future);
        # a bound GET without one (an old bookmark) starts today. The 90/180-day rules are
        # anchored on that start inside `clamp_date_range`, so no start widens the window.
        # IN-01: `campaign_forms._today()` is looked up through the module at call time so the one seam the
        # form's initial and its 5-year bound read also moves this default (a name imported into this module
        # would not see a test's patch).
        requested_start = form.cleaned_data.get('start_date') or campaign_forms._today()
        requested_end = form.cleaned_data.get('end_date')
        start, end = clamp_date_range(requested_start, requested_end)

        result = get_or_compute_gap(campaign, target, site, start, end)
        context.update({'target': target, 'site': site, 'start': start, 'end': end, 'result': result})
        return self.render_to_response(context)


class SiteSearchView(View):
    """Shared, anonymous, throttled HTMX live-search endpoint (D-01/D-02/D-03, Phase 22 P01).

    Public/read-only, same posture as ``CampaignGapAnalysisView``/``CampaignRunTableView``
    -- deliberately no ``StaffRequiredMixin``. The candidate pool is public MPC data
    (``build_site_candidates()``), and this endpoint backs the public submission form
    (Plan 02) as well as the approval-queue widgets (Plan 02/03) -- neither caller is
    staff-only. Returns a rendered HTML fragment (never JSON), per D-03.
    """

    http_method_names = ['get']

    def get(self, request):
        """Throttle, validate, min-length-gate, then render the suggestion fragment."""
        # D-02/Pitfall 5: staff triaging the approval queue must never trip the
        # anonymous-abuse throttle meant for the public form (Assumption A3) -- exempt
        # authenticated staff from the per-IP counter entirely.
        client_ip = request.META.get('REMOTE_ADDR')
        if not request.user.is_staff:
            if client_ip:
                if not _check_and_increment_throttle(client_ip):
                    return HttpResponse(status=429)
            else:
                # WR-02 (22-REVIEW.md): a missing REMOTE_ADDR must never fall back to an
                # empty-string cache key -- that would silently collapse every such
                # anonymous client into one shared throttle bucket (cross-client
                # interference). Treat "no client IP available" as "no throttle key
                # available" instead: skip throttling for this request and log it, so the
                # failure mode is "no rate limit" rather than one client's usage 429-ing
                # unrelated clients.
                logger.warning(
                    'SiteSearchView: REMOTE_ADDR missing from request.META; skipping the '
                    'per-IP throttle for this anonymous request rather than sharing a '
                    'single empty-string bucket across all such clients.'
                )

        # 22-REVIEWS.md finding 2: validate input_id server-side against a conservative
        # DOM-id allowlist before it ever reaches the template context -- HTML
        # auto-escaping alone is not sufficient inside the fragment's inline `onclick=`
        # JS-string context (see _INPUT_ID_RE comment above).
        input_id = request.GET.get('input_id', 'id_site_raw')
        if not _INPUT_ID_RE.fullmatch(input_id):
            input_id = 'id_site_raw'

        # 22-REVIEWS.md finding 4/T-22-02: a blank/1-char query must never reach
        # build_site_candidates() -- on a cache miss that would trigger
        # MPCObscodeFetcher().query_all(), and the widgets' client-side 2-char
        # hx-trigger filter only gates browser-originated requests, not a direct
        # anonymous GET. Gate here, AFTER the throttle check but BEFORE any pool access.
        #
        # gap_closure (22-04, debug/site-search-widget-query-param-mismatch.md): htmx's
        # hx-get serializes only the triggering element's own name-keyed value plus
        # hx-vals -- never an enclosing form's other fields, unlike POST. Neither widget
        # sends `q`: the public submission form's field is `name="site_raw"`
        # (campaign_forms.py) and the approval-queue/Sites-Needing-Review widgets are
        # `name="site_selection"` (campaign_tables.py). Resolve the term from `q` first
        # (so every existing `?q=` caller/test is unaffected), then `site_raw`, then
        # `site_selection`, preferring the first non-empty value.
        query = request.GET.get('q', '') or request.GET.get('site_raw', '') or request.GET.get('site_selection', '')
        if len(query.strip()) < 2:
            return render(
                request,
                'campaigns/partials/site_search_results.html',
                {'candidates': [], 'input_id': input_id, 'query': '', 'no_matches_copy': ''},
            )

        candidates = substring_or_fuzzy_match_candidates(query, build_site_candidates())
        # Copywriting Contract: distinguish the public form (free text is fine, staff
        # will resolve it) from the queue widgets (a different site is expected to
        # actually resolve) by input_id.
        no_matches_copy = (
            'No matches — free text is fine, a staff member will resolve it.'
            if input_id == 'id_site_raw'
            else 'No matches for this search.'
        )
        return render(
            request,
            'campaigns/partials/site_search_results.html',
            {'candidates': candidates, 'input_id': input_id, 'query': query, 'no_matches_copy': no_matches_copy},
        )


_ATTRIBUTION_BANDS = (campaign_attribution.BAND_HIGH, campaign_attribution.BAND_MEDIUM, campaign_attribution.BAND_LOW)

# django-tables2's default field names ('page', 'per_page', 'sort') behind each table's prefix
# (``DISMISSED_TABLE_PREFIX`` / ``CONFIRMED_TABLE_PREFIX``, imported from ``campaign_tables``, which both
# builds the tables below and names these keys, so a rename cannot desynchronise them). A test pins these
# to the constructed tables' own ``prefixed_page_field`` / ``prefixed_per_page_field`` /
# ``prefixed_order_by_field``.
_RETURN_STATE_PAGE_KEYS = (f'{DISMISSED_TABLE_PREFIX}page', f'{CONFIRMED_TABLE_PREFIX}page')
_RETURN_STATE_PER_PAGE_KEYS = (f'{DISMISSED_TABLE_PREFIX}per_page', f'{CONFIRMED_TABLE_PREFIX}per_page')
_RETURN_STATE_SORT_KEYS = (f'{DISMISSED_TABLE_PREFIX}sort', f'{CONFIRMED_TABLE_PREFIX}sort')

# D-15 / 40 round-1 IN-03: each worklist's own page key (25 groups a page), never shared with the tables.
_EVENT_PAGE_KEY = 'event_page'
_RECORD_PAGE_KEY = 'record_page'
_WORKLIST_GROUPS_PER_PAGE = 25

# ASVS V5: a page is 1-6 ASCII digits with no leading zero (no unbounded ``int()`` on input); a table size
# (``per_page``, 40 round-1 IN-04) is 1-3 digits with no leading zero; a sort is an optional minus and a
# lower-case column name (django-tables2 ignores an unknown column name itself).
_RETURN_PAGE_RE = re.compile(r'[1-9][0-9]{0,5}')
_RETURN_PER_PAGE_RE = re.compile(r'[1-9][0-9]{0,2}')
_RETURN_SORT_RE = re.compile(r'-?[a-z_]{1,40}')

# D-25: the section an Undo lands on, keyed by the validated action -- never taken from input. The
# worklist actions (confirm, dismiss, confirm_selected) add no fragment.
_ATTRIBUTION_RETURN_FRAGMENTS = {
    'undo_dismissal': 'attribution-dismissed-section',
    'undo_confirmation': 'attribution-confirmed-section',
}


def attribution_return_state(data) -> dict[str, str]:
    """D-22, D-15: the attribution page's return state -- the band filter, each worklist's page and
    each table's page, size and sort -- reduced to its validated values.

    The one whitelist shared by the GET render (which writes the state into hidden form inputs and
    the worklist pager links) and the POST redirect (which re-reads it, so a tampered form cannot
    reach the redirect). Only the nine named keys survive, in a fixed order, each only when its value
    fully matches its pattern; every other key and every other value is dropped silently.

    Args:
        data: a ``QueryDict`` (``request.GET`` or ``request.POST``) or any mapping with ``.get``.

    Returns:
        dict[str, str]: a subset of ``band``, ``event_page``, ``record_page``, ``dismissed-page``,
            ``dismissed-per_page``, ``dismissed-sort``, ``confirmed-page``, ``confirmed-per_page``
            and ``confirmed-sort``, in that order.
    """
    state: dict[str, str] = {}
    band = data.get('band')
    if band in _ATTRIBUTION_BANDS:
        state['band'] = band
    for page_key in (_EVENT_PAGE_KEY, _RECORD_PAGE_KEY):
        page = data.get(page_key)
        if page is not None and _RETURN_PAGE_RE.fullmatch(page):
            state[page_key] = page
    for page_key, per_page_key, sort_key in zip(
        _RETURN_STATE_PAGE_KEYS, _RETURN_STATE_PER_PAGE_KEYS, _RETURN_STATE_SORT_KEYS, strict=True
    ):
        for key, pattern in (
            (page_key, _RETURN_PAGE_RE),
            (per_page_key, _RETURN_PER_PAGE_RE),
            (sort_key, _RETURN_SORT_RE),
        ):
            value = data.get(key)
            if value is not None and pattern.fullmatch(value):
                state[key] = value
    return state


def _worklist_pager(page_obj, page_key: str, return_state: dict[str, str]) -> dict | None:
    """D-15 / 40 round-1 IN-03: the Previous / Next links of one worklist's pager.

    Each link is the attribution URL plus the validated return state with this worklist's page key
    set to the target page, re-read through ``attribution_return_state()`` so it keeps the fixed key
    order, and URL-encoded by Django. It keeps the band, the other worklist's page and the tables'
    state, carries nothing unvalidated and no fragment (paging lands at the top of the page).

    Args:
        page_obj: the worklist's ``Page`` from ``Paginator.get_page()``.
        page_key: ``'event_page'`` or ``'record_page'``.
        return_state: the validated state from ``attribution_return_state(request.GET)``.

    Returns:
        dict | None: ``number``, ``num_pages``, ``prev_href`` and ``next_href`` (``None`` at either
            end), or ``None`` when the worklist fits on one page (no pager is rendered).
    """
    if page_obj.paginator.num_pages <= 1:
        return None
    url = reverse('campaigns:attribution')

    def href(number: int) -> str:
        state = attribution_return_state({**return_state, page_key: str(number)})
        return f'{url}?{urlencode(state)}'

    return {
        'number': page_obj.number,
        'num_pages': page_obj.paginator.num_pages,
        'prev_href': href(page_obj.previous_page_number()) if page_obj.has_previous() else None,
        'next_href': href(page_obj.next_page_number()) if page_obj.has_next() else None,
    }


def _dismissed_attribution_rows(limit: int = 50) -> list:
    """D-07/D-14: the Dismissed section's rows -- the union of both dismissal models, newest
    first, capped and materialized to a plain list.

    Two structurally different models are merged in Python (never a queryset ``.union()``,
    which requires column-compatible querysets and would still need Python-side re-sorting
    once combined) -- mirrors ``ApprovalQueueView``'s ``decided_qs`` comment: once two
    querysets are read into a list and re-sorted, django-tables2 (Plan 28-04) must never be
    handed anything it might try to re-slice as a queryset.

    Args:
        limit: maximum rows to return (D-07's collapsed-section cap, matching
            ``ApprovalQueueView``'s 20-row precedent scaled up for two merged sources).

    Returns:
        list: dismissal rows (mixed ``CalendarEventDismissal``/``ObservationRecordDismissal``
            instances) ordered by ``-dismissed_at``, capped at ``limit``.
    """
    rows = list(CalendarEventDismissal.objects.select_related('event', 'run__campaign', 'dismissed_by')) + list(
        ObservationRecordDismissal.objects.select_related('observation_record', 'run__campaign', 'dismissed_by')
    )
    rows.sort(key=lambda r: r.dismissed_at or datetime.min.replace(tzinfo=dt_timezone.utc), reverse=True)
    return rows[:limit]


def _confirmed_attribution_rows(limit: int = 50) -> list:
    """D-14: the Confirmed section's rows -- every owned ``CalendarEventMeta`` row plus every
    ``CampaignRunObservation`` row, newest first, capped and materialized to a plain list. An
    event that follows its record's link to the same run is not listed separately (WR-02). See
    ``_dismissed_attribution_rows()``'s docstring for why the merge happens in Python.

    Args:
        limit: maximum rows to return.

    Returns:
        list: confirmed rows (mixed ``CalendarEventMeta``/``CampaignRunObservation``
            instances) ordered by ``-confirmed_at``, capped at ``limit``.
    """
    # WR-02 (37.1-REVIEW.md): a record's own event adopted into the run follows its record's
    # link, so it is listed once, as the record row. A second row for the event would carry an
    # Undo that unlinks only the event -- the surviving link re-adopts it on the next reconcile.
    event_rows = (
        CalendarEventMeta.objects.filter(run__isnull=False)
        .exclude(observation_record__campaign_run_links__run=F('run'))
        .select_related('event', 'run__campaign', 'confirmed_by')
    )
    rows = list(event_rows) + list(
        CampaignRunObservation.objects.select_related('observation_record', 'run__campaign', 'confirmed_by')
    )
    rows.sort(key=lambda r: r.confirmed_at or datetime.min.replace(tzinfo=dt_timezone.utc), reverse=True)
    return rows[:limit]


class AttributionQueueView(StaffRequiredMixin, TemplateView):
    """Staff-only attribution worklist: two orphan worklists plus Dismissed/Confirmed
    sections (D-01/D-02/D-04/D-07/D-10/D-14/D-15). Its template (``attribution_queue.html``)
    is created by Plan 28-04 -- this plan's own tests exercise this view's context assembly
    and its ``StaffRequiredMixin`` gate only (see ``test_campaign_attribution_views.py``),
    never a GET render expecting 200.
    """

    template_name = 'campaigns/attribution_queue.html'

    def get_context_data(self, **kwargs):
        """Assemble every context key the 28-04 template needs (D-01/D-04/D-10/D-14/D-15)."""
        context = super().get_context_data(**kwargs)

        # D-10: the requested confidence band, validated server-side against the literal
        # band tuple. RESEARCH.md Assumption A2: these rows are computed candidate pairs, not
        # a plain CampaignRun queryset, so a django_filter FilterSet/FilterView doesn't fit --
        # follow CampaignGapAnalysisView's manual GET-parameter validation precedent instead.
        # An unrecognised value silently falls back to "all bands", never an error.
        band = self.request.GET.get('band')
        if band not in _ATTRIBUTION_BANDS:
            band = None
        context['band'] = band

        # D-22/D-24: the validated page/size/sort/band state, read once. The tables' Undo forms, the
        # worklist forms and the worklist pager links all carry it; none of them validates it again.
        # GC-03 (WR-01): sanitise the tables' page, size and sort first and keep the result on the request,
        # so RequestConfig below and the hidden return-state fields read the same values.
        self.request.GET = sanitised_table_query(
            self.request.GET,
            zip(_RETURN_STATE_PAGE_KEYS, _RETURN_STATE_PER_PAGE_KEYS, _RETURN_STATE_SORT_KEYS, strict=True),
        )
        return_state = attribution_return_state(self.request.GET)

        # D-01/D-04: two independent worklists, each paginated on its OWN GET parameter
        # (event_page / record_page) so paging one worklist never resets the other. The page is
        # read from the validated state: a tampered value is dropped and renders page 1, and
        # ``get_page`` turns an out-of-range page into the last page that has rows (UI E7).
        event_backlog = campaign_attribution.event_attribution_backlog(band=band)
        record_backlog = campaign_attribution.record_attribution_backlog(band=band)
        event_groups = Paginator(event_backlog, _WORKLIST_GROUPS_PER_PAGE).get_page(return_state.get(_EVENT_PAGE_KEY))
        record_groups = Paginator(record_backlog, _WORKLIST_GROUPS_PER_PAGE).get_page(
            return_state.get(_RECORD_PAGE_KEY)
        )
        context['event_groups'] = event_groups
        context['record_groups'] = record_groups
        # D-15 / 40 round-1 IN-03: one pager per worklist, None when it fits on one page.
        context['event_pager'] = _worklist_pager(event_groups, _EVENT_PAGE_KEY, return_state)
        context['record_pager'] = _worklist_pager(record_groups, _RECORD_PAGE_KEY, return_state)

        # D-07/D-14: assembled here as plain, capped, materialized lists -- 28-04 hands these
        # to django_tables2 table classes, which cannot re-sort a query once it's been sliced
        # (the same trap ApprovalQueueView's decided_qs comment documents).
        context['dismissed_rows'] = _dismissed_attribution_rows()
        context['confirmed_rows'] = _confirmed_attribution_rows()

        # D-07/D-14: two independent table instances (distinct prefixes so their pagination
        # never collides with each other or with event_page/record_page above), mirroring
        # ApprovalQueueView's own pending_table/decided_table construction.
        # D-22/D-24: the validated state is handed to the tables so their Undo forms post it back
        # (including each table's ``per_page``, 40 round-1 IN-04); the tables never validate it.
        dismissed_table = AttributionDismissedTable(
            context['dismissed_rows'],
            prefix=DISMISSED_TABLE_PREFIX,
            request=self.request,
            order_by=(),
            return_state=return_state,
        )
        confirmed_table = AttributionConfirmedTable(
            context['confirmed_rows'],
            prefix=CONFIRMED_TABLE_PREFIX,
            request=self.request,
            order_by=(),
            return_state=return_state,
        )
        RequestConfig(self.request).configure(dismissed_table)
        RequestConfig(self.request).configure(confirmed_table)
        context['dismissed_table'] = dismissed_table
        context['confirmed_table'] = confirmed_table
        # D-23: the worklist and bulk forms carry the same state through one template include.
        context['return_state_fields'] = list(return_state.items())
        # IN-15: one boolean for the Dismissed section's open/closed state, used for its section
        # class, its heading's ``collapsed`` class and ``aria-expanded``. It is open while its own
        # page or sort is in the validated state; the Confirmed table's state alone leaves it folded.
        context['dismissed_section_open'] = (
            dismissed_table.prefixed_page_field in return_state
            or dismissed_table.prefixed_order_by_field in return_state
        )

        # D-02: one shared definition for both this page's own header count and the
        # campaign-list banner -- never a second inline .count(). Computed unfiltered
        # (ignoring the band GET param above) since D-15's "done" signal is about the whole
        # backlog draining, not just the currently-viewed band.
        context['attribution_count'] = campaign_attribution.orphans_needing_attribution_count()
        # D-15: the "N orphans still have no matching run" number the done-state copy needs.
        context['unattributable_count'] = campaign_attribution.unattributable_orphan_count()
        # D-15: "Done" is both worklists (unfiltered) empty -- reuses attribution_count above
        # rather than a third pair of backlog calls.
        context['is_drained'] = context['attribution_count'] == 0
        return context


_ATTRIBUTION_ACTIONS = ('confirm', 'confirm_selected', 'dismiss', 'undo_confirmation', 'undo_dismissal')
_ATTRIBUTION_KINDS = ('event', 'record')

# T-28-16: the literal undo reason recorded when the staff member submitting undo_confirmation
# doesn't supply one -- named here so both the docstring and the write site below agree on the
# exact string, never re-typed.
_UNDO_CONFIRMATION_DEFAULT_REASON = 'Undone by staff.'

# IN-03 (round-3 review): the warning for a bulk-confirm pair that is still offered but fails the bulk gate
# (not High, not the orphan's only High-band candidate, a site mismatch, or instrument evidence no stronger
# than the shared family word, WR-07) -- named once so the view, the tests and the UI contract
# (41.1-UI-SPEC.md, F9) quote the same string.
_BULK_CONFIRM_GATE_REFUSAL = (
    'Some selected candidates are no longer eligible for bulk confirm; confirm them one at a time.'
)


def _is_sole_high_candidate(kind: str, orphan_pk: int, run_pk: int) -> bool:
    """D-09's checkbox gate, re-derived server-side (ASVS V5): True only when ``run_pk`` is
    the orphan's SOLE High-band candidate across its FULL candidate list, that candidate is
    not a site mismatch and its instrument similarity is above ``INSTRUMENT_FAMILY_ONLY_SIMILARITY``
    (through ``AttributionCandidate.checkbox_eligible``) -- never trusted from the fact that the
    template only rendered a checkbox for a High-band row. Distinct from (and additional to) ``is_offered_candidate()``,
    which only confirms the pair is currently offered at all, not that it is the sole High-band
    one.

    The orphan is re-scored from the database at call time and the page's own rule,
    ``campaign_attribution._sole_high_candidate_pk()``, is applied to that list (IN-02), so the page
    gate and this server gate cannot drift: there is no second copy of the High count or of the
    site-mismatch and instrument checks here. WR-02: a candidate whose Telescope fact is a definite site
    mismatch is refused even when it is the only High-band candidate; it stays confirmable one at a time.
    WR-07: a different camera at a matching site (instrument similarity no higher than the family-only
    score) is refused too and stays confirmable one at a time.

    Args:
        kind: ``'event'`` or ``'record'``.
        orphan_pk: the CalendarEvent or ObservationRecord pk.
        run_pk: the candidate CampaignRun pk being checked for sole-High status.

    Returns:
        bool: True only when ``_sole_high_candidate_pk()`` names ``run_pk`` for the orphan's freshly
            scored candidates. Never raises.
    """
    if kind == 'event':
        try:
            orphan = CalendarEvent.objects.get(pk=orphan_pk)
        except CalendarEvent.DoesNotExist:
            return False
        candidates = campaign_attribution.candidates_for_event(orphan)
    else:
        try:
            orphan = ObservationRecord.objects.get(pk=orphan_pk)
        except ObservationRecord.DoesNotExist:
            return False
        candidates = campaign_attribution.candidates_for_record(orphan)

    return campaign_attribution._sole_high_candidate_pk(candidates) == run_pk


class AttributionDecisionView(StaffRequiredMixin, View):
    """POST-only dispatching endpoint for the five attribution actions -- confirm,
    confirm_selected, dismiss, undo_confirmation, undo_dismissal -- for both orphan kinds
    (D-09/D-13). Declared POST-only below so a GET (crawler prefetch, bare ``<a href>``) can
    never trigger a state change, mirroring ``CampaignRunDecisionView``'s own declaration.

    Server-side re-validation, on every action that creates an association (T-28-12): before
    writing, every confirm path -- and, since FIX-01 (Phase 41.1), the dismiss path -- calls
    ``campaign_attribution.is_offered_candidate()`` and aborts with a warning when it returns
    None -- never trusting that a button or checkbox was only rendered for an eligible row.
    This is the guard that stops a tampered POST creating an association across a
    campaign/target boundary, which ROADMAP criterion 3 forbids absolutely, mirroring
    ``CampaignRunDecisionView._resolve_site()``'s existing business-logic bypass guard
    discipline.
    """

    http_method_names = ['post']

    def post(self, request):
        """Validate action/kind/pks against literal allow-lists, then dispatch (V5)."""
        action = request.POST.get('action')
        if action not in _ATTRIBUTION_ACTIONS:
            return HttpResponseBadRequest()

        if action == 'confirm_selected':
            return self._confirm_selected(request)

        kind = request.POST.get('kind')
        if kind not in _ATTRIBUTION_KINDS:
            return HttpResponseBadRequest()

        orphan_pk = _as_pk_or_none(request.POST.get('orphan_pk'))
        run_pk = _as_pk_or_none(request.POST.get('run_pk'))
        if orphan_pk is None or run_pk is None:
            return HttpResponseBadRequest()

        if action == 'confirm':
            return self._confirm(request, kind, orphan_pk, run_pk)
        if action == 'dismiss':
            return self._dismiss(request, kind, orphan_pk, run_pk)
        if action == 'undo_confirmation':
            return self._undo_confirmation(request, kind, orphan_pk, run_pk)
        return self._undo_dismissal(request, kind, orphan_pk, run_pk)

    def _redirect(self, request):
        """Redirect back to the attribution page for every action (D-22 to D-27), keeping the
        staff member's place: the band filter (D-10), each worklist's page (D-15) and each table's
        page, size and sort.

        The path is always ``reverse('campaigns:attribution')``; the query string is only the
        values ``attribution_return_state()`` validates from the POST (T-40-11: no open redirect,
        no header injection); the fragment is one of two constants chosen by the validated action
        -- an Undo lands on the section it was pressed in (D-25), a worklist action on the top of
        the page. A page past the end is kept as posted: django-tables2 renders the last page that
        still has rows, so acting on the only row of the last page needs no clamping here (D-27).
        """
        url = reverse('campaigns:attribution')
        state = attribution_return_state(request.POST)
        if state:
            url = f'{url}?{urlencode(state)}'
        fragment = _ATTRIBUTION_RETURN_FRAGMENTS.get(request.POST.get('action'))
        if fragment:
            url = f'{url}#{fragment}'
        return redirect(url)

    def _do_confirm_event(self, request, orphan_pk: int, run_pk: int) -> str:
        """Event-side confirm write (Pattern 3): a field SET on an existing row, not a row
        CREATE. Returns ``'confirmed'``, ``'claimed'`` (already attributed/dismissed by
        someone else), or ``'gone'`` (orphan no longer exists).
        """
        if campaign_attribution.is_offered_candidate('event', orphan_pk, run_pk) is None:
            return 'claimed'

        # A classical event has no companion row at all -- get_or_create with the documented
        # is_verified default changes nothing observable for a row that already exists.
        CalendarEventMeta.objects.get_or_create(event_id=orphan_pk, defaults={'is_verified': True})

        # Atomic conditional update keyed on the "unclaimed" precondition (run__isnull=True),
        # generalising CampaignRunDecisionView's status-enum idiom (Pattern 3).
        updated_count = CalendarEventMeta.objects.filter(event_id=orphan_pk, run__isnull=True).update(
            run_id=run_pk, confirmed_by=request.user, confirmed_at=timezone.now()
        )
        if updated_count == 1:
            return 'confirmed'
        if CalendarEventMeta.objects.filter(event_id=orphan_pk).exists():
            return 'claimed'
        return 'gone'

    def _do_confirm_record(self, request, orphan_pk: int, run_pk: int) -> str:
        """Record-side confirm write (Pattern 3): a row is CREATED, not a field set. Returns
        ``'confirmed'`` or ``'claimed'`` (the ``unique_campaign_run_observation_record``
        constraint -- RESEARCH.md Pitfall 3: one run per record GLOBALLY -- already fired, or
        ``is_offered_candidate()`` rejected the pair up front).
        """
        if campaign_attribution.is_offered_candidate('record', orphan_pk, run_pk) is None:
            return 'claimed'
        try:
            # Own atomic savepoint, mirroring CampaignRunSubmissionView.form_valid()'s
            # natural-key-collision handling -- without it, an IntegrityError caught here
            # would poison the outer request/test transaction.
            with transaction.atomic():
                _, created = CampaignRunObservation.objects.get_or_create(
                    observation_record_id=orphan_pk,
                    defaults={'run_id': run_pk, 'confirmed_by': request.user, 'confirmed_at': timezone.now()},
                )
        except IntegrityError:
            created = False
        return 'confirmed' if created else 'claimed'

    def _confirm(self, request, kind: str, orphan_pk: int, run_pk: int):
        """Single-candidate confirm, either orphan kind."""
        outcome = (
            self._do_confirm_event(request, orphan_pk, run_pk)
            if kind == 'event'
            else self._do_confirm_record(request, orphan_pk, run_pk)
        )
        if outcome == 'confirmed':
            messages.success(request, 'Attribution confirmed.')
        elif outcome == 'claimed':
            messages.warning(request, 'This candidate was already confirmed or dismissed by someone else.')
        else:
            messages.error(request, 'This candidate no longer exists.')
        return self._redirect(request)

    def _confirm_selected(self, request):
        """D-09: bulk multi-select confirm, gated to the High band AND to being each
        orphan's sole High-band candidate. Loops the per-pair single-confirm write inside
        ONE ``transaction.atomic()`` block -- deliberately never a single combined queryset
        update naming every checked pk at once, which can only set one run for every matched
        row while each checked pair may name a DIFFERENT run (RESEARCH.md Anti-Pattern).

        A pair is written only when all four conditions hold, each re-derived from the database
        at POST time: it is in the High band, it is the orphan's only High-band candidate, its
        Telescope fact is not a site mismatch, and its instrument similarity is above
        ``INSTRUMENT_FAMILY_ONLY_SIMILARITY`` (the last three through ``_is_sole_high_candidate()``).
        Two kinds of refusal write nothing and are reported apart (IN-03): a pair that is no longer
        offered, or whose write is claimed by someone else first, gives "This candidate was already
        confirmed or dismissed by someone else."; a pair that is still offered but fails the bulk
        gate gives ``_BULK_CONFIRM_GATE_REFUSAL``, which points to the one-at-a-time confirm.
        """
        parsed = []
        for raw in request.POST.getlist('candidate_ids'):
            parts = raw.split(':')
            if len(parts) != 3:
                continue
            kind, orphan_raw, run_raw = parts
            if kind not in _ATTRIBUTION_KINDS:
                continue
            orphan_pk = _as_pk_or_none(orphan_raw)
            run_pk = _as_pk_or_none(run_raw)
            if orphan_pk is None or run_pk is None:
                continue
            parsed.append((kind, orphan_pk, run_pk))

        confirmed_count = 0
        any_claimed = False
        any_gate_refused = False
        with transaction.atomic():
            for kind, orphan_pk, run_pk in parsed:
                # D-09/ASVS V5: re-derive the offer itself and all four bulk conditions here,
                # server-side -- the High band, being the orphan's only High-band candidate, no
                # site mismatch on the Telescope fact, and instrument similarity above the
                # family-only score (the gate is enforced here, not by the fact that the template
                # only rendered checkboxes on eligible rows).
                candidate = campaign_attribution.is_offered_candidate(kind, orphan_pk, run_pk)
                if candidate is None:
                    any_claimed = True
                    continue
                if candidate.band != campaign_attribution.BAND_HIGH or not _is_sole_high_candidate(
                    kind, orphan_pk, run_pk
                ):
                    any_gate_refused = True
                    continue
                outcome = (
                    self._do_confirm_event(request, orphan_pk, run_pk)
                    if kind == 'event'
                    else self._do_confirm_record(request, orphan_pk, run_pk)
                )
                if outcome == 'confirmed':
                    confirmed_count += 1
                else:
                    any_claimed = True

        if confirmed_count:
            messages.success(request, f'{confirmed_count} candidates confirmed.')
        if any_gate_refused:
            messages.warning(request, _BULK_CONFIRM_GATE_REFUSAL)
        if any_claimed:
            messages.warning(request, 'This candidate was already confirmed or dismissed by someone else.')
        return self._redirect(request)

    def _dismiss(self, request, kind: str, orphan_pk: int, run_pk: int):
        """D-05/D-06: persist a per-pair dismissal, requiring a non-empty stripped reason
        enforced server-side (the browser's HTML ``required`` attribute is a convenience,
        not the control). Stores the reason raw -- never bypasses Django's template
        auto-escaping, never string-concatenated into markup (Security Domain, Information
        Disclosure row).

        FIX-01 (Phase 41.1): before writing, the same server-side offer check every confirm
        path makes -- ``campaign_attribution.is_offered_candidate()``. A pair the queue does not
        currently offer (a run in another campaign, a nonexistent event, record or run, or a
        pair already dismissed) gets the confirm path's warning and writes no dismissal row, so
        a stale or tampered POST can never dismiss a pair it was never shown.
        """
        reason = request.POST.get('reason', '').strip()
        if not reason:
            messages.error(request, 'A reason is required to dismiss a candidate.')
            return self._redirect(request)

        if campaign_attribution.is_offered_candidate(kind, orphan_pk, run_pk) is None:
            messages.warning(request, 'This candidate was already confirmed or dismissed by someone else.')
            return self._redirect(request)

        defaults = {'dismissed_by': request.user, 'dismissed_at': timezone.now(), 'reason': reason}
        try:
            # Own atomic savepoint catching IntegrityError from the named per-pair
            # UniqueConstraint (D-08) -- mirrors _do_confirm_record()'s savepoint discipline.
            with transaction.atomic():
                if kind == 'event':
                    CalendarEventDismissal.objects.get_or_create(event_id=orphan_pk, run_id=run_pk, defaults=defaults)
                else:
                    ObservationRecordDismissal.objects.get_or_create(
                        observation_record_id=orphan_pk, run_id=run_pk, defaults=defaults
                    )
        except IntegrityError:
            pass  # already dismissed by someone else -- the pair is dismissed either way.
        messages.success(request, 'Candidate dismissed.')
        return self._redirect(request)

    def _undo_confirmation(self, request, kind: str, orphan_pk: int, run_pk: int):
        """D-13: the link-clearing write runs FIRST, and the D-13 dismissal row is written
        only when it actually matched a row -- both inside the SAME atomic block. Clearing
        the link erases the very fields recording who confirmed it, so the trace has to live
        elsewhere; a soft-undo flag would break Phase 27 D-01's invariant that a link row's
        existence means "confirmed"; writing the dismissal row also stops the matcher
        immediately re-suggesting the pair just undone.

        28-REVIEW.md WR-01: ``post()`` validates ``orphan_pk``/``run_pk`` only as integers, so
        a stale resubmit after a re-point, or a tampered POST, can name a pair that was never
        actually confirmed to ``run_pk``. The conditional link-clearing write below is itself
        the proof the pair was really confirmed -- so the dismissal is gated on its
        ``changed_count`` rather than written unconditionally. An ungated write would
        permanently remove that pair from the queue, since ``candidates_for_event``/
        ``candidates_for_record`` exclude every dismissed run regardless of whether the pair
        was ever actually associated.
        """
        reason = request.POST.get('reason', '').strip() or _UNDO_CONFIRMATION_DEFAULT_REASON
        defaults = {'dismissed_by': request.user, 'dismissed_at': timezone.now(), 'reason': reason}
        with transaction.atomic():
            if kind == 'event':
                # Event side: routed through the shared unlink_event_from_run() helper
                # (D-16, plan 33-04), which preserves this call's own conditional-on-both-
                # event-and-run property -- still gated on the currently-owning run so a
                # concurrent re-point cannot be silently clobbered -- and returns the
                # changed count this view's dismissal-write gate below depends on.
                changed_count = unlink_event_from_run(orphan_pk, run_pk)
            else:
                # Record side: the link row itself is deleted (Phase 27 D-01: its existence
                # IS the confirmation).
                changed_count, _ = CampaignRunObservation.objects.filter(
                    observation_record_id=orphan_pk, run_id=run_pk
                ).delete()

            if changed_count:
                try:
                    # Nested savepoint (own atomic()), mirroring _dismiss()/_do_confirm_record():
                    # a caught IntegrityError here must not poison the outer atomic block, which
                    # has already made the link-clearing write above.
                    with transaction.atomic():
                        if kind == 'event':
                            CalendarEventDismissal.objects.get_or_create(
                                event_id=orphan_pk, run_id=run_pk, defaults=defaults
                            )
                        else:
                            ObservationRecordDismissal.objects.get_or_create(
                                observation_record_id=orphan_pk, run_id=run_pk, defaults=defaults
                            )
                except IntegrityError:
                    pass  # already dismissed (e.g. a prior undo) -- the link is cleared either way.

        if changed_count:
            messages.success(request, 'Confirmation undone — the pair is now in Dismissed.')
        else:
            messages.error(request, 'This candidate no longer exists.')
        return self._redirect(request)

    def _undo_dismissal(self, request, kind: str, orphan_pk: int, run_pk: int):
        """D-07: deletes the matching dismissal row, returning the pair to the queue."""
        if kind == 'event':
            deleted_count, _ = CalendarEventDismissal.objects.filter(event_id=orphan_pk, run_id=run_pk).delete()
        else:
            deleted_count, _ = ObservationRecordDismissal.objects.filter(
                observation_record_id=orphan_pk, run_id=run_pk
            ).delete()

        if deleted_count:
            messages.success(request, 'Dismissal undone — back in the queue.')
        else:
            messages.error(request, 'This candidate no longer exists.')
        return self._redirect(request)
