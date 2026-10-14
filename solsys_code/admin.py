from django.contrib import admin, messages
from django.db import transaction
from django.forms.models import BaseInlineFormSet
from django.utils import timezone
from tom_targets.admin import TargetAdmin
from tom_targets.models import Target, TargetName

from solsys_code.models import (
    CalendarEventMeta,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
    ProposalTimeAllocation,
    WatchedProposal,
)


class CalendarEventMetaInlineFormSet(BaseInlineFormSet):
    """WR-08: freeze `event` on rows that already exist, so it can never be re-pointed.

    `CalendarEventMeta.event` is an explicitly declared ``OneToOneField(primary_key=True)``.
    Django's ``BaseModelFormSet.add_fields()`` only injects a hidden ``id`` field when
    ``pk_is_not_editable(pk)``; such a field IS editable and IS present in ``form.fields``,
    so no hidden pk is added and `event` renders as a live ``<select>`` on every existing
    inline row. Changing it would make ``instance.pk`` a value absent from the table, so
    ``instance.save()`` would issue an UPDATE matching 0 rows and fall back to an INSERT --
    leaving the original row behind as a duplicate with an orphaned is_verified/run history,
    which is exactly what migration 0008's header comment was written to protect.

    ``disabled=True`` (not ``readonly_fields``) is used deliberately: readonly_fields on the
    inline would be keyed on the PARENT ``CampaignRun`` object and would therefore also strip
    the widget from the blank "Add another" row, making it impossible to link a new event from
    an existing run's change page. Per-form ``disabled`` leaves add and delete working.

    Disabling the widget is necessary but not sufficient, because
    ``BaseModelFormSet._construct_form()`` resolves each initial form's instance from the
    *submitted* pk (``_existing_object(pk)``) before any field ever sees it -- a submitted pk
    outside the queryset yields ``instance=None`` and therefore a brand-new object. So the
    submitted pk is first normalised back to the pk of the row this form slot actually
    belongs to; after that the widget's disabled state is what stops a staff user reaching
    the tampering path by accident in the first place.
    """

    def __init__(self, *args, **kwargs):
        """Normalise every initial form's submitted `event` pk back to its own row's pk."""
        super().__init__(*args, **kwargs)
        if self.is_bound:
            self._freeze_submitted_event_pks()

    def _freeze_submitted_event_pks(self):
        """Rewrite the POSTed pk of each existing-row slot to that row's real pk.

        Mirrors the data-rewriting precedent in Django's own
        ``BaseInlineFormSet._construct_form()`` ``save_as_new`` branch. Runs before any form
        is constructed, so ``_construct_form()`` resolves the intended instance rather than
        falling through to a fresh, unsaved one.
        """
        pk_name = self.model._meta.pk.name
        queryset = self.get_queryset()
        for index in range(self.initial_form_count()):
            try:
                frozen_pk = str(queryset[index].pk)
            except IndexError:
                # More initial forms declared in the management form than rows exist --
                # tampered or stale POST. Leave it alone; Django's own validation reports it.
                break
            pk_key = f'{self.add_prefix(index)}-{pk_name}'
            if self.data.get(pk_key) != frozen_pk:
                # QueryDict is immutable; .copy() yields a mutable one (and works for the
                # plain-dict form data used in tests too).
                self.data = self.data.copy()
                self.data[pk_key] = frozen_pk
        # No return statement -- this is an in-place normalisation

    def add_fields(self, form, index):
        """Disable the identity field on any form bound to an already-saved row."""
        super().add_fields(form, index)
        if form.instance.pk is not None and 'event' in form.fields:
            form.fields['event'].disabled = True
        # No return statement -- BaseInlineFormSet.add_fields() returns None


class CalendarEventMetaInline(admin.TabularInline):
    """D-06/D-17: a row appearing here means the calendar event is attributed to this run.

    33-REVIEW.md WR-06: this inline declares `fk_name = 'run'`, so Django's
    `BaseInlineFormSet.add_fields()` binds `run` back onto the child form only as a hidden
    `InlineForeignKeyField` -- the internal parent-linkage Django needs to validate the row
    belongs to this run on POST -- never as a visible, editable widget. There is no `run`
    value a staff member can see or clear here. The two operations that actually exist on
    this surface are:

    - Deleting the row un-attributes the event without deleting the row's own
      identity/history: CalendarEventMeta.run is SET_NULL, not CASCADE, so the companion
      row -- and its is_verified history and audit fields -- survive and are simply
      re-populated by any later attribution.
    - Clearing the value (which also nulls confirmed_by/confirmed_at) lives on the
      standalone *Calendar event metas* change page, handled by
      `CalendarEventMetaAdmin.save_model()` -- not on this inline.

    See `docs/runbooks/telescope_runs_calendar.rst` for the operator-facing wording of this
    same distinction (corrected by plan 33-08).

    WR-08: `event` is this model's primary key, so it is frozen on existing rows via
    CalendarEventMetaInlineFormSet -- add and delete are the only operations on the link
    itself; re-pointing it would duplicate the row rather than move it.

    T-28-02 (28-CONTEXT.md threat model): confirmed_by/confirmed_at (D-12) are read-only
    here for the same reason CampaignRunObservationInline's are -- CampaignRunAdmin.
    save_formset is the only place that sets them, so a staff member can never hand-type
    either value through this form; a submitted value is simply not bound.

    PROJ-04/D-09 (33-CONTEXT.md): observation_record/observation_group are also read-only
    here -- only the observation projector (Phase 34) writes them, never a staff form.

    CR-01 (35-REVIEW.md iteration 7, plan 35-19): minted_sub_night_window is also read-only
    here -- only the allocation projector writes it, and the re-mint decision it feeds must
    not be typeable by a staff member the way observation_details can be.
    """

    model = CalendarEventMeta
    formset = CalendarEventMetaInlineFormSet
    fk_name = 'run'
    extra = 0
    # D-09/CR-01 (35-19): only the observation/allocation projectors write
    # observation_record/observation_group/minted_sub_night_window, so no staff surface may
    # bind them -- the same mechanism already protecting confirmed_by/confirmed_at.
    readonly_fields = [
        'confirmed_by',
        'confirmed_at',
        'observation_record',
        'observation_group',
        'minted_sub_night_window',
    ]


class CampaignRunObservationInlineFormSet(BaseInlineFormSet):
    """WR-04 (37.1-REVIEW.md): freeze `observation_record` on links that already exist.

    ``confirmed_by`` is stamped only when a row is created, and ``confirmed_by IS NULL`` is the
    system-link provenance (37.1 D-05). Re-pointing an existing link at another record would
    therefore keep the old confirmer -- for a system link, fabricating machine provenance for
    a pair a person chose. With the field disabled on saved rows, re-pointing takes a delete
    plus an add, and the add stamps the acting staff user. ``disabled`` (not ``readonly_fields``)
    is used so the blank "Add another" row keeps its editable record picker.
    """

    def add_fields(self, form, index):
        """Disable the record field on any form bound to an already-saved link."""
        super().add_fields(form, index)
        if form.instance.pk is not None and 'observation_record' in form.fields:
            form.fields['observation_record'].disabled = True


class CampaignRunObservationInline(admin.TabularInline):
    """D-06/CANON-05: confirmed observation-record attributions for this run.

    confirmed_by/confirmed_at are never editable here -- CampaignRunAdmin.save_formset is the
    only admin place that sets them (D-07), so they can never be hand-typed, which is what
    keeps D-03's audit trail trustworthy. ``confirmed_by`` is excluded from the form and
    shown through ``confirmed_by_display``, which reads "System (exact match)" for a link an
    ingest command wrote (confirmed_by None, 37.1 D-05) and the staff user otherwise -- the
    same label the attribution page's Confirmed table shows.
    """

    model = CampaignRunObservation
    formset = CampaignRunObservationInlineFormSet
    fk_name = 'run'
    extra = 0
    # confirmed_by was kept out of the form by being read-only; it is replaced in
    # readonly_fields by confirmed_by_display, so it must be excluded explicitly or it would
    # become an editable field (37.1 T-37.1-10).
    exclude = ['confirmed_by']
    readonly_fields = ['confirmed_by_display', 'confirmed_at']

    @admin.display(description='Confirmed by')
    def confirmed_by_display(self, obj):
        """The link's confirmer as staff should read it: the user, or the system-link label."""
        if obj is None or obj.pk is None:
            # An unsaved extra row is neither a staff link nor a system link.
            return self.get_empty_value_display()
        return obj.confirmed_by_label()


# FIX-03 (41-CONTEXT D-10, UI-SPEC Surface 7): shown after a CampaignRunAdmin save that leaves a run
# with both a site and a telescope class, because the next reconcile turns such a run into one
# whole-window container and removes its per-night events.
TELESCOPE_CLASS_CONTAINER_WARNING = (
    'This run now has both a site and a telescope class. At the next reconcile it becomes one whole-window '
    'container and its per-night events are removed. Clear the telescope class to keep per-night events.'
)


class CampaignRunAdmin(admin.ModelAdmin):  # noqa: D101
    """D-06: `inlines` below satisfies CANON-05 (staff see/edit a run's linked events and
    observation records) without a new view/URL/template -- no run-detail view exists today
    (campaign_urls.py: list/table/submit/approval-queue/decide/gaps/site-search). The real
    staff-facing run-detail page is deferred to Phase 28.
    """

    list_display = [
        'pk',
        'campaign',
        'telescope_instrument',
        'approval_status',
        'run_status',
        'site',
        'window_start',
        'window_end',
        'source',
        'telescope_class',
        'proposal_code',
    ]
    # D-19: filtering by source is how staff audit "which runs came from the CSV import";
    # by telescope_class, how they find class-wide runs.
    list_filter = ['approval_status', 'run_status', 'campaign', 'source', 'telescope_class']
    search_fields = ['telescope_instrument', 'site_raw', 'contact_person']
    inlines = [CalendarEventMetaInline, CampaignRunObservationInline]
    # approval_status must stay read-only here: its transition triggers the calendar-
    # projection side effect and the D-06 clobber guard that live in
    # CampaignRunDecisionView.post(), not on the model. source stays editable by default
    # here (D-19) -- it has no such side-effecting transition, so the class-level omission
    # is a decision, not an oversight. get_readonly_fields below narrows this further:
    # source is withheld on every web-sourced row, at any approval status (27.1-05, closing
    # criterion 6) -- see that method's docstring for the cost and the residual left open.
    # Django excludes readonly fields from the generated ModelForm entirely, so a POSTed
    # source value on such a row cannot bind -- it is not merely ignored on render.
    readonly_fields = ['approval_status']
    ordering = ['-pk']

    def get_readonly_fields(self, request, obj=None):
        """Withhold `source` on every web-sourced run, at any approval status (27.1-05).

        **The rule.** `source` is withheld whenever the run's source is web, regardless of
        approval status. The add-form gate is unchanged -- a run can still be created with
        any source. This closes `27.1-REVIEW.md` WR-03 and Phase 27.1 success criterion 6.

        **What it closes.** The narrower lock this replaced only withheld `source` once a
        WEB run was already APPROVED, so a legal two-step sequence reached the identical
        outcome without ever touching a protected row: edit `source` while the run is still
        PENDING_REVIEW (editable by design, D-19), then approve it through
        `CampaignRunDecisionView`, which only requires `approval_status ==
        PENDING_REVIEW` and does not itself inspect `source`. The row would land on APPROVED
        + non-web, which under `CampaignRun.Source`'s own derivation rule reads as "no
        approval was required" -- the same provenance loss the narrower lock existed to
        prevent, reached by a longer route.

        **Why widening costs nothing real.** `source = web` is written by exactly one code
        path in the repository, the public submission view (`campaign_views.py`), so a web
        label can never be a mislabel -- D-19's correction use case, which is about
        correcting a mislabelled *ingest* source, never applied to a web row in the first
        place. Every non-web row of every approval status keeps `source` editable, so D-19
        survives for `legacy` (a pre-v2.2 bulk backfill guess), `csv_import`, and the queue
        sources.

        **Parity.** `import_campaign_csv.py` already refuses to rewrite `source` on a row
        whose existing `source` is web, with no approval-status condition at all. This
        change makes the admin write path enforce that same single rule instead of a
        weaker variant of it.

        **The accepted cost.** A genuinely mis-recorded `source` on a web row can no longer
        be corrected through the admin change form at all -- it needs a shell or a data migration.
        That is the intended friction, and it matches the friction the CSV path already
        imposes.

        **The residual, left open deliberately.** The check keys on the row's *current*
        `source`, so it is a one-way ratchet: a non-web row can still be relabelled *to*
        web, after which it locks. That direction fabricates provenance rather than
        destroying it, requires a deliberate staff act, and is recorded by Django's admin
        `LogEntry` with actor and timestamp -- the destructive direction left nothing
        behind. Locking it too would re-open D-19 for the sources D-19 legitimately covers,
        so it is accepted rather than mitigated.

        **WR-10: what "accepted" actually costs, stated plainly.** Two consequences follow
        from that ratchet and are neither hypothetical nor recoverable in the UI:

        1. It is a trapdoor with no admin-side exit. The instant the relabel saves,
           `obj.source == WEB` makes `source` readonly, so the staff user cannot undo their
           own mis-click here at all -- and the most likely way to land on a wrongly-web row
           is exactly that: an accidental selection in a `legacy`/`csv_import` row's `source`
           dropdown, not a genuinely-web row that was mis-recorded.
        2. The CSV path cannot repair it either. `import_campaign_csv` pops both `source`
           and `approval_status` for any row whose *existing* source is web, so re-importing
           the sheet that originally produced the row will not restore `csv_import`. The
           parity noted above therefore also removes the second repair route.

        A mis-clicked APPROVED row consequently reads permanently as "a human approved this
        public submission" -- a fact that never happened -- and `LogEntry.change_message`
        records only that `source` changed, not what it changed *from*. Both directions of
        the ratchet are pinned by
        `test_relabel_to_web_locks_the_row_and_cannot_be_undone` so a refactor cannot move
        them silently. If this edge ever proves too sharp in practice, the alternative is to
        withhold `source` whenever `approval_status == APPROVED` regardless of source, which
        costs D-19 only the ability to relabel already-approved backfill.
        """
        readonly = list(super().get_readonly_fields(request, obj))
        if obj is not None and obj.source == CampaignRun.Source.WEB:
            readonly.append('source')
        return readonly

    def get_queryset(self, request):
        """select_related the FKs `CampaignRun.__str__` now dereferences (Task 1).

        Not cosmetic: Django's `AutocompleteJsonView` calls the target ModelAdmin's
        `get_queryset()` and then `str()` on each result, so without this every
        autocomplete keystroke costs two extra queries per result row. `list_select_related`
        would not cover this -- the autocomplete endpoint does not read it.
        """
        return super().get_queryset(request).select_related('campaign', 'site')

    def save_model(self, request, obj, form, change):
        """FIX-03 (D-10): save the run, then warn if this save left it with both a site and a class.

        The warning is advice only. The run is always saved first and nothing here refuses the
        save, raises a validation error or touches `telescope_class`: the class is a permanent
        campaign fact that a resolved site never clears (Phase 27 CR-01 was rejected). It shows
        only when this save changed `telescope_class` or `site`, so an unrelated edit to a run
        that already has both stays quiet. The approval queue's site-resolution path saves in
        code, not through this form, so it never shows the warning; that is intended.
        """
        super().save_model(request, obj, form, change)
        if {'telescope_class', 'site'} & set(form.changed_data) and obj.telescope_class and obj.site_id:
            self.message_user(request, TELESCOPE_CLASS_CONTAINER_WARNING, level=messages.WARNING)

    def save_formset(self, request, form, formset, change):
        """D-07/D-12: stamp attribution audit fields for both inline formsets this admin
        renders -- newly created CampaignRunObservation rows, and a CalendarEventMeta row's
        genuine run-link transition.

        A CampaignRunObservation row's existence is the confirmation and ``confirmed_by``
        records who made it -- a staff user, or None for an exact-identity system link written
        by an ingest command (Phase 37.1). A row created HERE without confirmed_by would
        therefore read as a system link although a person made it, which is the hole D-07
        closes (and Phase 28's ATTRIB-03 depends on it being closed). Follows Django's own
        save_formset idiom (formset.save(commit=False) + manual instance.save() +
        formset.deleted_objects cleanup + formset.save_m2m()) rather than the base
        implementation's bare formset.save(), since request.user is only available here.
        """
        instances = formset.save(commit=False)
        for instance in instances:
            # isinstance gate: save_formset is called once per inline formset -- both
            # CalendarEventMetaInline's and CampaignRunObservationInline's formsets flow
            # through this same method. The two branches below use DIFFERENT conditions on
            # purpose (28-RESEARCH.md Pattern 4/Pitfall 4): a CampaignRunObservation row's
            # existence IS the confirmation (Phase 27 D-01), so "just created" is the right
            # test. A CalendarEventMeta row exists long before any attribution (it is
            # created at telescope-label-resolution time, with `event` as its primary key,
            # so a freshly-created-row check is never true for it) -- only its `run` field
            # becoming non-null marks the confirmation (D-12).
            if isinstance(instance, CampaignRunObservation) and instance.pk is None:
                # The pk-is-unset check above is the gate: a NEWLY CREATED row gets
                # stamped; an EXISTING row edited through the admin keeps its original
                # confirmed_by/confirmed_at, so editing a link never silently
                # re-attributes someone else's confirmation.
                instance.confirmed_by = request.user
                instance.confirmed_at = timezone.now()
            elif isinstance(instance, CalendarEventMeta):
                # Read the prior database value before formset.save(commit=False)'s mutated
                # in-memory instance hides it -- instance.run_id above is already the
                # POSTed value by this point.
                prior_run_id = CalendarEventMeta.objects.filter(pk=instance.pk).values_list('run_id', flat=True).first()
                if prior_run_id is None and instance.run_id is not None:
                    # A genuine None-to-not-None transition: this is a confirmation. A row
                    # whose run is being cleared, re-pointed from one run to another, or
                    # left unchanged must NOT be re-stamped -- mirrors the
                    # CampaignRunObservation branch's "never silently re-attribute someone
                    # else's confirmation" rule above.
                    instance.confirmed_by = request.user
                    instance.confirmed_at = timezone.now()
            instance.save()
        # Stock idiom: formset.save(commit=False) does not itself delete rows marked for
        # deletion -- it only populates formset.deleted_objects. Deleting them here
        # preserves the base ModelAdmin.save_formset() behaviour this override replaces.
        for obj in formset.deleted_objects:
            if isinstance(obj, CampaignRunObservation):
                # WR-01/WR-08 (37.1-REVIEW.md): removing ANY link here -- a system link or a
                # staff confirmation -- is a human decision, and the next discovery tick would
                # otherwise re-create it (as a "System (exact match)" link, overriding the
                # staff member's "this pair is wrong"). The exact-identity matcher's only veto
                # once the link is gone is a dismissal row. Write the same dismissal the
                # attribution page's Undo writes for both kinds of link, in the same atomic
                # block as the delete.
                with transaction.atomic():
                    ObservationRecordDismissal.objects.get_or_create(
                        observation_record_id=obj.observation_record_id,
                        run_id=obj.run_id,
                        defaults={
                            'dismissed_by': request.user,
                            'dismissed_at': timezone.now(),
                            'reason': 'Removed in admin.',
                        },
                    )
                    obj.delete()
            else:
                obj.delete()
        formset.save_m2m()


class CalendarEventMetaAdmin(admin.ModelAdmin):  # noqa: D101
    list_display = ['event', 'event_start', 'is_verified', 'run']
    list_filter = ['is_verified']
    search_fields = ['event__title']
    # 27.1-02 criterion 4: a search box instead of a 44-option flat <select> for the run
    # picker -- safe because CampaignRunAdmin.search_fields already exists, which is what
    # Django's admin.E040 check requires.
    autocomplete_fields = ['run']
    # Covers the new event_start column and CampaignRun.__str__'s campaign/site
    # dereferences (Task 1), so an 11-row changelist does not turn into 30+ queries.
    list_select_related = ['event', 'run', 'run__campaign', 'run__site']
    # CR-02/D-12: mirrors CalendarEventMetaInline's identical line. Django's ModelAdmin
    # renders every non-readonly, non-excluded model field as an editable widget, so without
    # this a staff user could submit an arbitrary confirmed_by (any User through the FK
    # widget) and an arbitrary confirmed_at, fabricating attribution to someone who never
    # made the decision. Applies on add as well as change -- save_model() below is the only
    # writer of either field on this surface.
    # PROJ-04/D-09 (33-CONTEXT.md): observation_record/observation_group join the same list
    # for the same reason -- only the observation projector (Phase 34) writes these links,
    # so no staff surface may bind them. CR-01 (35-REVIEW.md iteration 7, plan 35-19) adds
    # minted_sub_night_window for the identical reason: only the allocation projector writes
    # it, and it feeds an automated re-mint decision a staff member must not be able to
    # forge -- the same trust hole the cutover's admin-writable observation_details marker
    # named.
    readonly_fields = [
        'confirmed_by',
        'confirmed_at',
        'observation_record',
        'observation_group',
        'minted_sub_night_window',
    ]

    def get_readonly_fields(self, request, obj=None):
        """CR-02: extend the WR-08 primary-key freeze to the standalone change form.

        ``CalendarEventMetaInlineFormSet`` froze `event` only on the inline. This ModelAdmin
        is a second, independent write path onto the same row, and 27.1-02 made it the
        primary staff surface for hand-linking a run to an event. Because
        ``CalendarEventMeta.event`` is an explicitly declared
        ``OneToOneField(primary_key=True)``, Django treats it as editable and renders it as a
        live ``<select>`` here too -- so re-pointing it made ``instance.pk`` a value absent
        from the table, turning ``save()``'s 0-row UPDATE into an INSERT and leaving the
        original row behind as a duplicate with orphaned is_verified/run history (the exact
        failure migration 0008's header comment exists to prevent).

        Returning it as readonly on change (``obj is not None``) drops the field from the
        form entirely, so a submitted `event` value is never bound; the instance keeps
        resolving from the URL pk. Add stays editable so a new link can still be created,
        which keeps re-pointing available as delete + re-add -- matching the inline's
        add-and-delete-only contract rather than being stricter than it.

        The audit fields (``confirmed_by``/``confirmed_at``) are frozen separately, at class
        level via ``readonly_fields`` above, for the CR-02 reason documented there -- this
        method's own job remains solely the `event` primary-key freeze; it composes with the
        class attribute automatically because it starts from
        ``list(super().get_readonly_fields(request, obj))``, which already returns
        ``readonly_fields``.
        """
        readonly = list(super().get_readonly_fields(request, obj))
        if obj is not None and 'event' not in readonly:
            readonly.append('event')
        return readonly

    def save_model(self, request, obj, form, change):
        """CR-02/D-12: stamp confirmed_by/confirmed_at on a genuine run-link transition,
        mirroring ``CampaignRunAdmin.save_formset``'s ``CalendarEventMeta`` branch -- but for
        the STANDALONE admin page, which is a second, independent write path onto the same
        row (27.1-02's own docstring calls it "the primary staff surface for hand-linking a
        run to an event").

        Reads the prior database value before delegating to ``super()``, exactly as
        ``save_formset`` does, because by the time ``obj`` reaches this method
        ``obj.run_id`` already holds the POSTed value -- the in-memory instance has already
        been mutated by form binding. Guarded on ``obj.pk is not None`` because `event` is
        this model's primary key: on the add form the pk is populated from the submitted
        `event`, and a row with that pk cannot exist yet, so ``prior_run_id`` is correctly
        ``None`` either way. `save_formset`'s own comment already records that "no row exists
        yet" and "row exists with run=None" both mean "not attributed to any run", so the
        transition condition fires identically here.

        Three branches, in order, before delegating to ``super().save_model()``:

        1. A genuine re-point (``run`` A -> ``run`` B) re-stamps to the acting user. This is
           a DELIBERATE, REASONED DIVERGENCE from the inline mirror, not drift: inside
           ``CampaignRunAdmin`` every inline row belongs to the parent run, so a re-point is
           mechanically unreachable there, and `save_formset`'s comment about not re-stamping
           a re-pointed row describes a case that surface cannot produce. On THIS page a
           re-point IS reachable through the `run` autocomplete, and leaving the prior stamp
           would attribute run B's confirmation to whoever confirmed run A -- precisely the
           fabricated-attribution failure CR-02 names. Do not "correct" this back to match
           the inline's silence on re-pointing; the inline is silent because it cannot reach
           this case, not because re-stamping would be wrong.
        2. Clearing the run (not None -> None) nulls both audit fields. This ALSO diverges
           deliberately from the inline, which has no clear-and-keep-editing path at all
           (WR-08 permits only add/delete on the inline). Because 2a above makes the audit
           fields unwritable by hand, without this branch a cleared link would leave a row
           permanently displaying "confirmed by X at T" for an association that no longer
           exists, with no way for staff to correct it -- matches
           ``campaign_views._undo_confirmation()``'s established
           ``run=None, confirmed_by=None, confirmed_at=None`` semantics on the event side.
        3. Otherwise (`run` unchanged, including staying None) touches neither field, so an
           unrelated edit such as toggling `is_verified` never re-attributes someone else's
           confirmation -- identical discipline to `save_formset`'s two branches.
        """
        prior_run_id = (
            CalendarEventMeta.objects.filter(pk=obj.pk).values_list('run_id', flat=True).first()
            if obj.pk is not None
            else None
        )
        if obj.run_id is not None and obj.run_id != prior_run_id:
            # Branch 1: a new confirmation of this pair, including a re-point -- re-stamp to
            # the acting user. See the docstring above for why a re-point must re-stamp here
            # even though the inline mirror cannot reach this case at all.
            obj.confirmed_by = request.user
            obj.confirmed_at = timezone.now()
        elif obj.run_id is None and prior_run_id is not None:
            # Branch 2: the link was cleared -- null every field the helper declares so no
            # row can display a confirmation for an association that no longer exists. This
            # loop IS the in-memory half of the same clear
            # solsys_code.campaign_utils.unlink_event_from_run() (D-16, plan 33-04) performs
            # in the database -- that helper's UNLINK_CLEARED_FIELDS is the shared, single
            # definition of what clearing an attribution means (WR-02), and this branch now
            # derives its field set from it instead of keeping its own hand-written copy, so
            # a fourth key added to the helper reaches this branch with no edit here. Kept as
            # a plain in-memory mutation here rather than also calling the helper:
            # super().save_model() below delegates to obj.save(), which writes every field of
            # this instance back to the row -- calling the helper first (a separate bulk
            # .update()) would not touch this in-memory obj, so obj.save() would immediately
            # re-persist whatever confirmed_by/confirmed_at obj still held over the row the
            # helper just cleared, making the clear appear to silently fail (33-REVIEWS.md
            # Agreed Concern 3). DO NOT remove this loop -- removing it re-persists stale
            # audit values through obj.save() even though the run link itself still clears
            # correctly.
            #
            # Imported here, not at module level: campaign_utils imports campaign_reconciler
            # at its own top level, which in turn pulls telescope_runs and its astropy
            # dependency into every Django admin autodiscover.
            from solsys_code.campaign_utils import UNLINK_CLEARED_FIELDS

            for field, value in UNLINK_CLEARED_FIELDS.items():
                setattr(obj, field, value)
        # Branch 3 (implicit): run unchanged -- touch neither field.
        super().save_model(request, obj, form, change)

    @admin.display(description='Event start', ordering='event__start_time')
    def event_start(self, obj):
        """Return the owning CalendarEvent's start time for the changelist column."""
        return obj.event.start_time


class WatchedProposalAdmin(admin.ModelAdmin):  # noqa: D101
    """D-06: `is_active` is both listed and editable directly from the changelist -- an
    operator toggling discovery on/off for a proposal is the whole point of this model, and
    should not require opening the change form. `last_run_at`/`last_run_summary` are
    read-only here because they are sweep-written bookkeeping (D-09), never hand-typed.
    """

    list_display = ['proposal_code', 'is_active', 'last_run_at', 'last_run_summary']
    list_filter = ['is_active']
    list_editable = ['is_active']
    readonly_fields = ['last_run_at', 'last_run_summary']
    search_fields = ['proposal_code']
    ordering = ['proposal_code']


class ProposalTimeAllocationAdmin(admin.ModelAdmin):  # noqa: D101
    """Phase 37 D-07: every field is read-only -- this row is written only by the
    unattended runner's proposal-allocation fetch step; a staff user cannot hand-edit a
    figure the public tallies present as portal-sourced (T-37-07).

    WR-10 (37-REVIEW.md): per-field read-only alone left add and delete unguarded -- a
    staff user could still delete a row (silently changing the public unused-nights
    estimate, or flipping it from a number to "not yet known"), and the "Add" button
    rendered a form that could never satisfy the non-null fetched_at since every field is
    read-only. has_add_permission()/has_delete_permission() close both.
    """

    list_display = [
        'proposal_code',
        'semester',
        'instrument_type',
        'allocation_type',
        'allocated_hours',
        'used_hours',
        'fetched_at',
    ]
    list_filter = ['allocation_type', 'semester']
    search_fields = ['proposal_code']
    readonly_fields = [
        'proposal_code',
        'semester',
        'instrument_type',
        'allocation_type',
        'allocated_hours',
        'used_hours',
        'fetched_at',
    ]
    ordering = ['proposal_code', 'semester']

    def has_add_permission(self, request):  # noqa: D102
        return False

    def has_delete_permission(self, request, obj=None):  # noqa: D102
        return False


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


admin.site.register(CampaignRun, CampaignRunAdmin)
admin.site.register(CalendarEventMeta, CalendarEventMetaAdmin)
admin.site.register(WatchedProposal, WatchedProposalAdmin)
admin.site.register(ProposalTimeAllocation, ProposalTimeAllocationAdmin)
admin.site.unregister(Target)
admin.site.register(Target, SolsysTargetAdmin)
