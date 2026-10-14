"""Pure-logic reconciler core (D-01/D-03, 29-CONTEXT.md).

Projects and refreshes a ``CampaignRun``'s calendar events as a function of the run's own
state, computed by one idempotent per-run function (``reconcile_run()``) shared by the batch
command (plan 29-03) and the four staff-action call sites (plan 29-04) -- this is the only
way RECON-01's "running it a second time changes nothing" and RECON-08's "a staff decision
reconciles immediately" can be guaranteed to agree with each other.

Two coexisting key families (26-DECISION.md "Criterion 3 / SPIKE-03"): a bare
``RUN:{run_pk}`` whole-window container for class-wide and satellite/space runs
(RECON-02 queue half, RECON-03), and a date-bearing ``RUN:{run_pk}:{date}`` key per
observing night for every other approved, windowed run with a resolved ground site --
queue-scheduled or classically-scheduled alike (RECON-02 classical half) -- always
date-bearing, including for a single-night run, so the key form alone says which family
an event belongs to. What decides "no fixed observing site" is a non-blank
``telescope_class`` or a satellite ``site`` -- never the run's ``source`` field, which is
provenance only and does not change an event's window shape (corrected by quick task
``260805-tad``, 2026-08-05, after the field it originally read only ever fired for a
run that already had a resolved, non-satellite site -- see 29-CONTEXT.md D-07's dated
forward-pointer). ``reconcile_run()`` re-derives which family a run belongs to from its
*current* state on every call, so a re-classification (an admin correction to
``telescope_class``/``site`` on an already-reconciled run) is detected and converged on:
``_detach_stale_family_events()`` deletes this run's own events left over from the family the
run no longer belongs to (29-REVIEW.md CR-01) -- since FIX-02 (Phase 41.1) that includes the
run's own unconfirmed ``RUN:{pk}`` container, which used to be detached back into Phase 28's
attribution queue -- and leaves a staff-confirmed or other-run-attributed one alone.

Like ``campaign_gap.py``/``campaign_utils.py``, this module must NEVER import the views
module or the heavy SPICE-loading ephemeris module -- the latter triggers a ~1.6 GB SPICE
kernel download at module load (CLAUDE.md "Heavy import side effect", v2.2 milestone-locked
module-home constraint).

D-17 (Phase 33): a set ``CalendarEventMeta.run`` means the event is ATTRIBUTED to that run,
never that the run OWNS it -- what this module owns is the ``RUN:`` key namespace, and
namespace identity is exactly what ``owned_events()``/``writable_events()`` express. An
attributed event outside that namespace is read-only from this module's point of view: it
informs the skip-the-night rule in ``_attributed_nights()`` (D-01) but is never created,
modified, re-keyed or deleted here.

Field authority differs deliberately between this module's own container branch and the
per-night allocation branch it now dispatches to (D-09, Phase 35): the container branch is
the sole writer of its key and is authoritative for every field on both create and update,
while ``allocation_projector.project_allocation()`` only refreshes
``title``/``description``/``target_list``/``proposal`` on update -- ``start_time``/``end_time``/
``telescope``/``instrument`` are never rewritten after creation. The container branch also runs
the D-08 attribution bridge after writing its container, so a container run's linked records
gain the same event attribution a per-night run's do (F5, quick task 261001-smo).
"""

import logging
import re
from datetime import datetime
from datetime import time as dt_time
from datetime import timezone as dt_timezone
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

from django.db.models import Q
from tom_calendar.models import CalendarEvent

from solsys_code.calendar_utils import (
    insert_or_create_calendar_event,
    preview_calendar_event_action,
    update_calendar_event_key_and_fields,
)
from solsys_code.models import CalendarEventMeta, CampaignRun
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.status_vocabulary import RUN_STATUS_MARKER
from solsys_code.telescope_runs import observing_night

logger = logging.getLogger(__name__)

RUN_URL_NAMESPACE = 'RUN:'

# The separator the per-target queue runs were created with (``'LCO 1m0 / Sinistro — {target}'``)
# and the one the container title writes between the target and the rest (F12, quick task 261006-lsf).
TARGET_TITLE_SEPARATOR = ' — '


class ReconcileResult(NamedTuple):
    """Outcome of one ``reconcile_run()`` call.

    ``skipped_reason is None`` is this module's success signal: ``_resolve_site()``
    (plan 29-04) uses it to pick between its two success messages (D-04).
    """

    created: int = 0
    updated: int = 0
    unchanged: int = 0
    blocked: int = 0
    skipped_nights: int = 0
    """Classical nights left untouched because a non-``RUN:`` event is already attributed
    to this run for that night (D-01, ANNOT-01) -- the reconciler wrote nothing for them."""
    detached: int = 0
    """Companion rows the sweep released back into Phase 28's attribution queue. Always 0
    since FIX-02 (Phase 41.1): the last detach -- a re-classified run's own stale ``RUN:{pk}``
    container -- is now deleted and counted under ``legacy_deleted``, because detaching it only
    moved an entry that marks nothing into the staff worklist, where the same run was offered it
    again at HIGH band (run 1, event 418, live). Kept in this result and in the reconcile
    command's summary line so anything that reads the field keeps working."""
    detach_declined: int = 0
    """Stale companion rows -- a re-classified run's own ``RUN:{pk}`` container (FIX-02, Phase
    41.1), a leftover ``RUN:{pk}:{date}`` or ``ALLOC:`` night, and, since Phase 35 plan 35-23,
    an allocation night's own retirement -- the sweep deliberately did NOT delete because
    ``confirmed_by`` is set (UAT decision, 2026-09-09 ``## Decisions``: option B -- a human
    decision outranks an automated sweep). Exists so an operator is told a delete was
    declined rather than left to infer it from an unchanged ``legacy_deleted`` -- silence and
    'nothing to delete' are otherwise indistinguishable. A re-mint the sweep declined to
    perform is a SEPARATE cause and is counted under ``remint_declined`` instead (35-23,
    WR-06/CR-04) -- one counter carrying both meanings made both printed messages false for
    one of them, so the two are kept apart."""
    remint_declined: int = 0
    """Allocation nights whose boundaries would have changed but which the sweep declined to
    destroy and re-create, because the night carries a human confirmation, a real
    ``ObservationRecord``/``ObservationGroup`` link, or an unverified companion row (35-23,
    CR-04/WR-06) -- three causes. The night keeps its stored boundaries while still
    receiving its ordinary title/description/campaign refresh (CR-04's fall-through), so a
    declined night reports this counter alongside an ``updated`` or ``unchanged``, never
    instead of one."""
    retired: int = 0
    """Allocation nights deleted because a linked record's placed or observed block now
    occupies them (D-05/D-07, Phase 35), or because a re-classification left them out of
    this reconcile's active set (D-14)."""
    rekeyed: int = 0
    """Legacy ``RUN:{pk}:{night}`` events re-keyed in place into the ``ALLOC:`` namespace,
    keeping their primary key, start_time and end_time (D-16, Phase 35)."""
    legacy_deleted: int = 0
    """``CalendarEvent`` rows of this run's own namespace deleted because the run no longer uses
    the calendar form they belong to -- one per deleted event, from three origins:

    - a run's own ``RUN:{pk}`` whole-window container after the run went back to one entry per
      night (FIX-02, Phase 41.1);
    - a ``RUN:{pk}:{date}`` night of the retired per-night key family, left on a run that now
      dispatches to the whole-window container (D-16, Phase 35 Task 1);
    - an ``ALLOC:{pk}:{night}`` night left on a run re-classified into the whole-window
      container (CR-02, 35-REVIEW.md).

    Deliberately a DELETE, not a DETACH: none of these entries marks anything that will happen,
    and detaching only moves it into the attribution queue. A staff-confirmed entry is kept
    (``detach_declined``) and one a staff member attributed to a different run is left alone
    (counted in ``blocked`` for the two ``RUN:`` origins), so each stale ``RUN:`` entry lands in
    exactly one of the three counters."""
    skipped_reason: str | None = None


def run_container_url(run: CampaignRun) -> str:
    """The bare whole-window container key (class-wide/satellite branches only, RECON-02/03)."""
    return f'{RUN_URL_NAMESPACE}{run.pk}'


def owned_events(run: CampaignRun):
    """Every ``CalendarEvent`` keyed in this run's ``RUN:`` namespace (identity check).

    The trailing colon on the ``startswith`` prefix is required: without it, run pk=3 also
    matches run pk=34's per-night events.
    """
    container_url = run_container_url(run)
    return CalendarEvent.objects.filter(Q(url=container_url) | Q(url__startswith=f'{container_url}:'))


def writable_events(run: CampaignRun):
    """The queryset-level twin of ``_may_write()`` -- T-29-19: namespace identity alone is
    NOT ownership.

    A companion row that points at a DIFFERENT run means a staff member attributed that
    event elsewhere via Phase 28's queue, and that attribution outranks a ``url`` string left
    over from an earlier keying -- so a write path must never touch it. Narrows
    ``owned_events(run)`` to the rows this run may actually write: no companion row at all,
    a companion row whose ``run`` is unset, or a companion row that already points at this
    run.

    ``owned_events()`` (namespace identity) remains the right query for read-only inspection
    and counting -- it stays unchanged for its existing consumers (``test_campaign_approval.py``
    and the demo notebook). Every write path (reconcile's detach step, the run-deletion
    cascade) must go through ``writable_events()`` instead.
    """
    return owned_events(run).filter(
        Q(telescope_label_meta__isnull=True)
        | Q(telescope_label_meta__run__isnull=True)
        | Q(telescope_label_meta__run=run)
    )


def split_telescope_instrument(text: str) -> tuple[str, str]:
    """Splits a ``CampaignRun.telescope_instrument`` free-text value into its telescope and
    instrument halves.

    Submitters write this field as ``<telescope>/<instrument>`` or
    ``<telescope>+<instrument>``. Splits on the FIRST ``/`` or ``+`` delimiter (``maxsplit=1``,
    so ``'A/B/C'`` returns ``('A', 'B/C')``, never splitting a second time), and strips
    whitespace from both halves.

    When no delimiter is present, the whole string is returned as the telescope half with a
    blank instrument -- the safe fallback, since guessing which part of an un-delimited
    value like ``'NTT EFOSC2'`` is the telescope and which is the instrument would be
    inventing structure that isn't there. A leading delimiter (``'/MuSCAT3'``) therefore
    yields a blank telescope half by the same logic -- deliberately not special-cased,
    because ``_skip_reason()`` already rejects a wholly blank ``telescope_instrument`` and a
    second fallback rule here would be un-asked-for behaviour.

    Args:
        text: the run's ``telescope_instrument`` value.

    Returns:
        tuple[str, str]: ``(telescope, instrument)``.
    """
    parts = re.split(r'[/+]', text, maxsplit=1)
    if len(parts) == 1:
        return text.strip(), ''
    telescope, instrument = parts
    return telescope.strip(), instrument.strip()


def _container_label(run: CampaignRun) -> str:
    """The base label of a whole-window container: the run's target first, then the instrument.

    When the run has a target with a non-blank name, the label is
    ``{name}{TARGET_TITLE_SEPARATOR}{rest}``, where ``rest`` is ``run.telescope_instrument``,
    trimmed, with exactly one trailing ``' — {name}'`` removed if present (an exact,
    case-sensitive match; if removing it would leave nothing, ``rest`` stays as it was). The
    live per-target queue runs carry their target in ``telescope_instrument`` (to keep
    ``unique_campaign_run_resolved_window`` distinct), so without that strip the target would
    appear twice. Matching the separator plus the whole name means target ``11P`` never strips
    ``— 112P``. A run with no target, or a blank target name, keeps ``telescope_instrument``
    unchanged (F12, quick task 261006-lsf).

    Args:
        run: The run whose container is being titled.

    Returns:
        str: The label that ``event_title()`` appends the window suffix to.
    """
    if run.target_id is None:
        return run.telescope_instrument
    name = (run.target.name or '').strip()
    if not name:
        return run.telescope_instrument
    trimmed = run.telescope_instrument.rstrip()
    suffix = f'{TARGET_TITLE_SEPARATOR}{name}'
    strip_suffix = trimmed.endswith(suffix) and len(trimmed) > len(suffix)
    rest = trimmed[: -len(suffix)] if strip_suffix else run.telescope_instrument
    return f'{name}{TARGET_TITLE_SEPARATOR}{rest}'


def event_title(run: CampaignRun) -> str:
    """The container title: the run's target first when it has one, so a month cell shows the
    target before the instrument (F12, quick task 261006-lsf), then the window.

    No longer embeds a campaign label, with or without a campaign (D-12, Phase 33): the
    campaign an event is attributed to is rendered from ``CalendarEventMeta.run`` at display
    time by ``calendar_display_extras.campaign_decoration()`` instead -- this is the single
    campaign label now, for every attributed event, ``RUN:`` or not. Must keep the terminal
    cancelled/weathered marker (``status_vocabulary.RUN_STATUS_MARKER``, Phase 37 STATUS-01)
    FIRST, because the status ring matches on the title's prefix, so a cancelled/weathered
    run's event still gets it.
    """
    base = _container_label(run)
    if run.window_start != run.window_end:
        base = f'{base} (window {run.window_start}..{run.window_end})'
    marker = RUN_STATUS_MARKER.get(run.run_status)
    if marker:
        return f'{marker} {base}'
    return base


def event_description(run: CampaignRun) -> str:
    """Appends the run-status line ``campaign_views._set_run_status()`` already writes,
    only when a status marker applies to this run's current ``run_status``."""
    if run.run_status in RUN_STATUS_MARKER:
        return f'{run.observation_details}\nRun status: {run.get_run_status_display()}'
    return run.observation_details


def _skip_reason(run: CampaignRun) -> str | None:
    """Stage-0 guard (D-05's itemized skip vocabulary), evaluated in this order.

    Preserves today's exact "no event yet" cases from the retired pre-reconciler
    projection helper in ``campaign_views``, plus
    the new approval gate (an unapproved web submission must never reach the calendar), plus
    a ``window_end < window_start`` data-integrity guard (29-REVIEW.md WR-02): without it, a
    per-night branch's ``n_nights = (window_end - window_start).days + 1`` goes non-positive
    and a range-based per-night loop silently iterates zero times -- no event, no skip
    reason, indistinguishable from an already-``unchanged`` run in the summary.
    """
    if run.approval_status != CampaignRun.ApprovalStatus.APPROVED:
        return 'not approved'
    if not run.telescope_instrument:
        return 'missing telescope/instrument'
    if run.window_start is None or run.window_end is None:
        return 'TBD window'
    if run.window_end < run.window_start:
        return 'window_end before window_start'
    if run.site is None and not run.telescope_class:
        return 'unresolved site'
    return None


def _may_write(event: CalendarEvent | None, run: CampaignRun) -> bool:
    """RECON-05's ownership rule -- the first condition checked in every write path.

    Returns True when ``event`` is None. Otherwise looks up this event's
    ``CalendarEventMeta`` companion row: when it exists and its ``run`` is set, ownership is
    exact-match only; when there is no companion row or its ``run`` is unset, this run may
    still write it if the event's ``url`` already lives in one of this run's OWN key
    namespaces -- the ``RUN:`` container/per-night form, or the ``ALLOC:`` per-night
    allocation form. Everything else returns False -- a hand-created entry, a conference, a
    proposal deadline or an un-attributed sync-command event is never created, modified or
    deleted.

    The fallback covers BOTH of this run's own key namespaces (35-REVIEW.md NF-06): before
    this widening, an unattributed ``ALLOC:{pk}:{night}`` event (shape (a)/(b)) could never
    match the ``RUN:``-only fallback, so this predicate diverged from
    ``writable_allocation_events()``'s queryset twin, which admits exactly those shapes. The
    divergence's cost: a night with no attribution at all was permanently ``blocked``, never
    refreshed again, and the operator was told it was "owned by someone else" when nobody
    owned it -- while the ``pre_delete`` cascade (``models.py``) would have happily deleted
    the very same event. ``_may_write()`` and both queryset twins (``writable_events()`` for
    ``RUN:``, ``writable_allocation_events()`` for ``ALLOC:``) now state the same rule.
    """
    if event is None:
        return True
    meta = CalendarEventMeta.objects.filter(event=event).first()
    if meta is not None and meta.run_id is not None:
        return meta.run_id == run.pk
    # Local import: allocation_projector imports this module at its own top level (to reuse
    # split_telescope_instrument()/_may_write()/_link_event_to_run()), so a top-level import
    # here would deadlock on whichever module Python loads first -- the same idiom
    # _stale_allocation_events() and models.py's pre_delete cascade already use.
    from solsys_code.allocation_projector import ALLOC_URL_NAMESPACE

    container_url = run_container_url(run)
    return (
        event.url == container_url
        or event.url.startswith(f'{container_url}:')
        or event.url.startswith(f'{ALLOC_URL_NAMESPACE}{run.pk}:')
    )


def _link_event_to_run(event: CalendarEvent, run: CampaignRun) -> None:
    """Writer WR-03 (27-REVIEW.md): set/keep ``CalendarEventMeta.run``, nothing else.

    Setting ``run`` here records ATTRIBUTION (D-17), not ownership -- this module's own
    ``RUN:``-keyed events happen to be self-attributed this way so the display-time
    decoration path (``calendar_display_extras.campaign_decoration()``) covers them too.
    Never writes ``is_verified``, ``confirmed_by`` or ``confirmed_at`` -- an already-linked
    row's telescope-label verification history and Phase 28 attribution audit must survive
    untouched.
    """
    meta, _created = CalendarEventMeta.objects.get_or_create(event=event)
    if meta.run_id != run.pk:
        meta.run = run
        meta.save(update_fields=['run'])


def dispatches_per_night(run: CampaignRun) -> bool:
    """True when this run's calendar form is the per-night ``ALLOC:`` family, as opposed to
    the whole-window ``RUN:`` container (class-wide, satellite, or queue-sourced) --
    extracted so ``reconcile_run()``'s dispatch decision has exactly one owner, reused by
    ``allocation_projector.reproject_allocation_if_dispatched()`` (35-REVIEW.md CR-01) and
    by this module's own convergence step (CR-02) so a signal-triggered re-project and a
    sweep can never disagree about which branch a run belongs to.

    Mirrors ``reconcile_run()``'s own dispatch chain exactly: a run with a
    ``telescope_class``, a satellite site, or a queue ``source`` all take the whole-window
    container instead. A ``None`` site is defensive only -- ``_skip_reason()`` already
    refuses a run with no ``telescope_class`` and no resolved ``site`` before dispatch ever
    runs, so this function is never called with that combination in production, but callers
    outside that guard (a convergence read, a future trigger) must not crash on it.

    Args:
        run: the ``CampaignRun`` being dispatched.

    Returns:
        bool: True when ``run`` belongs to the per-night ``ALLOC:`` family.
    """
    if run.telescope_class:
        return False
    if run.site is None:
        return False
    if run.site.observations_type == Observatory.SATELLITE_OBSTYPE:
        return False
    return run.source not in {
        CampaignRun.Source.LCO_QUEUE,
        CampaignRun.Source.SOAR_QUEUE,
        CampaignRun.Source.GEMINI_QUEUE,
        CampaignRun.Source.ESO_QUEUE,
    }


def _write_container_event(run: CampaignRun, *, dry_run: bool) -> ReconcileResult:
    """Write (or preview) the whole-window ``RUN:{pk}`` container event
    (RECON-02 queue half, RECON-03) -- a run's ``source`` field never selects this branch.

    The container is the ONLY writer of the bare ``RUN:{pk}`` key, so it is authoritative
    for every field on both create and update -- its span must track window edits. It also
    carries its run's proposal code, so it takes that proposal's colour and legend entry
    (F12, quick task 261006-lsf); a blank code stays blank.
    """
    url = run_container_url(run)
    telescope, instrument = split_telescope_instrument(run.telescope_instrument)
    fields: dict[str, Any] = {
        'title': event_title(run),
        'description': event_description(run),
        'target_list': run.campaign,
        'proposal': run.proposal_code,
        'telescope': telescope,
        'instrument': instrument,
        'start_time': datetime.combine(run.window_start, dt_time(0, 0), tzinfo=dt_timezone.utc),
        'end_time': datetime.combine(run.window_end, dt_time(23, 59), tzinfo=dt_timezone.utc),
    }
    existing = CalendarEvent.objects.filter(url=url).first()
    if not _may_write(existing, run):
        logger.warning('Reconcile blocked: event pk=%s is not owned by run pk=%s.', existing.pk, run.pk)
        return ReconcileResult(blocked=1)

    if dry_run:
        action = preview_calendar_event_action(existing, fields)
        return ReconcileResult(**{action: 1})

    if existing is None:
        event, action = insert_or_create_calendar_event({'url': url}, fields=fields)
    else:
        event, action = update_calendar_event_key_and_fields(existing, url, fields)
    _link_event_to_run(event, run)
    return ReconcileResult(**{action: 1})


def _reconcile_container(run: CampaignRun, *, dry_run: bool) -> ReconcileResult:
    """The whole-window branch shared by class-wide and satellite runs, then the D-08
    attribution bridge for the run's linked observation records.

    The container itself is written by ``_write_container_event()``. Afterwards this runs
    ``allocation_projector._sync_observation_attribution()`` -- the same bridge a per-night run
    gets -- so each linked LCO/SOAR record's OWN event gains (or loses) its
    ``CalendarEventMeta.run`` link, the link the calendar's campaign chip is drawn from. It
    writes none of that event's own fields (F5, quick task 261001-smo). A refusal (an event
    already attributed to a different run) is folded into ``blocked``.

    The bridge runs even when the run's own ``RUN:{pk}`` key is blocked: a run's record
    links are its own whatever happened to its container key, which mirrors
    ``project_allocation()``. Under ``dry_run`` the bridge returns 0 and writes nothing, so
    one code path serves both modes.
    """
    result = _write_container_event(run, dry_run=dry_run)
    # Function-local on purpose, for two reasons: ``allocation_projector`` imports this module at
    # its own top level, so a module-level import here would deadlock at load (the same idiom
    # ``_may_write()`` uses); and the private name is deliberate -- one attribution rule with one
    # owner, per ``allocation_projector``'s "Import discipline".
    from solsys_code.allocation_projector import _sync_observation_attribution

    return result._replace(blocked=result.blocked + _sync_observation_attribution(run, dry_run=dry_run))


def _attributed_nights(run: CampaignRun, site_zone: ZoneInfo) -> set:
    """The set of site-local observing nights already covered by an attributed non-``RUN:``
    event (D-01, ANNOT-01): a night with an attributed non-``RUN:`` event has no reconciler
    event -- the same rule Phase 35's allocation handoff uses.

    Runs ONE query, called once per caller (33-REVIEWS.md Agreed Concern 5): a predicate
    called inside a per-night loop would issue one ORM round-trip per night, and a
    multi-week allocation would pay that cost for every night of the window.

    Carries NO blank-url restriction, unlike the retired per-night adopt helper this
    supersedes: a facility-URL-keyed attributed event (a Phase 34 observation event) must
    match too -- any url outside the ``RUN:`` namespace counts, blank or not. That relaxed
    restriction is what made a plain ``.date()``'s post-local-midnight defect (CR-02)
    reachable: the retired helper's blank-url-only scope meant every matching event started
    at beginning-of-night (before local midnight), so the derivation error never fired.
    ``observing_night()`` closes that gap.

    Args:
        run: the ``CampaignRun`` being reconciled.
        site_zone: the run's site timezone, built once by the caller.

    Returns:
        set: the site-local observing ``date``s already covered by an attributed
        non-``RUN:`` event.
    """
    metas = (
        CalendarEventMeta.objects.filter(run_id=run.pk)
        .exclude(event__url__startswith=RUN_URL_NAMESPACE)
        .select_related('event')
    )
    return {observing_night(meta.event.start_time, site_zone) for meta in metas}


def _split_stale_owned_events(run: CampaignRun, active_urls: set[str]) -> tuple[Any, Any]:
    """Splits this run's stale owned events (``owned_events(run)`` minus ``active_urls``)
    into the bare ``RUN:{pk}`` container form and the date-bearing ``RUN:{pk}:{date}``
    per-night form (Task 1, Phase 35). ``owned_events()`` never returns a third shape, so
    the two querysets this returns are mutually exclusive and exhaustive over the stale set.

    Args:
        run: the ``CampaignRun`` just reconciled.
        active_urls: the exact set of ``CalendarEvent.url`` values the branch just run
            considers current for this run (one container url, or one url per night).

    Returns:
        tuple: ``(stale_bare, stale_dated)`` querysets.
    """
    container_url = run_container_url(run)
    stale = owned_events(run).exclude(url__in=active_urls)
    stale_bare = stale.filter(url=container_url)
    stale_dated = stale.exclude(url=container_url)
    return stale_bare, stale_dated


def _clearable_and_declined(run: CampaignRun, candidates) -> tuple[list[int], int]:
    """Shared confirmed_by split (33-UAT.md ``## Decisions``, 2026-09-09, Option B -- human
    outranks machine) over an explicit candidate ``CalendarEvent`` queryset.

    Scoped to companion rows whose ``run`` is EXACTLY this run (``run_id=run.pk``): an event
    within ``candidates`` whose ``CalendarEventMeta.run`` points at a DIFFERENT run, or that
    carries no companion row at all, is excluded from both halves -- neither released nor
    counted as declined, since it was never this run's attribution to clear (T-29-19).

    Performs reads only -- no ``.save()``, ``.update()``, ``.create()`` or ``.delete()`` runs
    here, so a dry-run preview can call this directly without any write occurring (WR-11).

    Args:
        run: the ``CampaignRun`` just reconciled.
        candidates: a ``CalendarEvent`` queryset of stale events to split.

    Returns:
        tuple[list[int], int]: ``(clearable_event_ids, declined)`` -- the primary keys of
        events an automated sweep may release/delete (their companion row's ``confirmed_by``
        is unset), and the count of companion rows left alone because ``confirmed_by`` is
        set.
    """
    metas = CalendarEventMeta.objects.filter(run_id=run.pk, event__in=candidates)
    clearable_event_ids = list(metas.filter(confirmed_by__isnull=True).values_list('event_id', flat=True))
    declined = metas.filter(confirmed_by__isnull=False).count()
    return clearable_event_ids, declined


def _clearable_declined_and_unattributed(run: CampaignRun, candidates) -> tuple[list[int], int]:
    """Total-partition twin of :func:`_clearable_and_declined` (35-REVIEW.md NF-01, NF-06):
    the shape-(c)-this-run split ALONE is not the whole story, because shapes (a) (no
    ``CalendarEventMeta`` companion row at all) and (b) (a companion row whose ``run`` is
    unset) are candidates too -- every one of this module's four delete/detach call sites
    used to route through :func:`_clearable_and_declined` alone, which starts from
    ``CalendarEventMeta.objects.filter(run_id=run.pk, ...)`` and therefore sees only
    shape-(c)-this-run. Shapes (a) and (b) fell between that filter and
    ``foreign_stale_count``'s namespace-identity check: not deleted, not declined, and not
    counted foreign either -- silently permanent, with no log line. This is D-16's forbidden
    "third outcome" (NF-01): every candidate must land in exactly one of deletable, declined,
    or left-alone-because-attributed-elsewhere, and a candidate in none of the three is the
    bug this helper closes.

    Deletable means: an unconfirmed companion row attributed to THIS run (shape (c)-this-run,
    via :func:`_clearable_and_declined`), OR no attribution at all (shape (a) or (b)) --
    shape (a)/(b) has nothing to preserve, so it is exactly as safe to delete as a
    shape-(c)-this-run row with no ``confirmed_by``.

    The concatenation of the two halves cannot double-count: ``CalendarEventMeta.event`` is a
    ``OneToOneField`` (``models.py:39-43``), so a row in the ``run_id=run.pk`` half (shape
    (c)-this-run) can never also match "no companion row or ``run IS NULL``" (shape (a)/(b))
    -- the two halves are disjoint by construction.

    The unattributed half is ALSO split on ``confirmed_by``, even though
    :func:`~solsys_code.campaign_utils.unlink_event_from_run`'s ``UNLINK_CLEARED_FIELDS``
    clears ``run``, ``confirmed_by`` and ``confirmed_at`` together (D-16) -- so an unattributed
    row carrying ``confirmed_by`` should not normally arise through that single writer. A
    direct admin edit can still produce it, though, and a human stamp outranks an automated
    sweep whatever the row's shape: routing that stray combination to ``declined`` keeps the
    partition TOTAL rather than re-opening a narrower version of the very hole this helper
    closes.

    Performs reads only -- no ``.save()``, ``.update()``, ``.create()`` or ``.delete()`` runs
    here, so a dry-run preview may call this directly, same contract as
    :func:`_clearable_and_declined`.

    Args:
        run: the ``CampaignRun`` just reconciled.
        candidates: a ``CalendarEvent`` queryset of stale events to split.

    Returns:
        tuple[list[int], int]: ``(deletable_event_ids, declined)`` -- the primary keys of
        events an automated sweep may release/delete (shape (c)-this-run with no
        ``confirmed_by``, plus shape (a)/(b) with no ``confirmed_by``), and the count of
        companion rows left alone because ``confirmed_by`` is set (across both halves).
    """
    clearable, declined = _clearable_and_declined(run, candidates)
    unattributed = candidates.filter(Q(telescope_label_meta__isnull=True) | Q(telescope_label_meta__run__isnull=True))
    unattributed_deletable_ids = list(
        unattributed.exclude(telescope_label_meta__confirmed_by__isnull=False).values_list('pk', flat=True)
    )
    stray_confirmed = unattributed.filter(telescope_label_meta__confirmed_by__isnull=False).count()
    return clearable + unattributed_deletable_ids, declined + stray_confirmed


def _narrow_to_writable(run: CampaignRun, candidates):
    """Narrows a stale ``RUN:``-namespaced candidate queryset to the rows this run may write.

    The same three companion-row shapes as :func:`writable_events`: no companion row, a
    companion row whose ``run`` is unset, or one that points at this run. A row attributed to a
    DIFFERENT run is excluded -- a staff attribution outranks a ``url`` string left over from an
    earlier keying (T-29-19).

    Args:
        run: the ``CampaignRun`` just reconciled.
        candidates: a ``CalendarEvent`` queryset of stale events in this run's namespace.

    Returns:
        QuerySet[CalendarEvent]: the writable subset of ``candidates``.
    """
    return candidates.filter(
        Q(telescope_label_meta__isnull=True)
        | Q(telescope_label_meta__run__isnull=True)
        | Q(telescope_label_meta__run=run)
    )


def _stale_container_events(run: CampaignRun, active_urls: set[str]) -> tuple[list[int], int, int]:
    """Read-only split of this run's own stale bare ``RUN:{pk}`` container (FIX-02, Phase 41.1).

    A container goes stale when a run is re-classified from the whole-window container back to
    per-night nights (``telescope_class`` cleared, for example): ``active_urls`` then holds the
    run's ``ALLOC:`` night urls, so the bare ``RUN:{pk}`` event falls out of it. Its url is by
    construction ``run_container_url(run)`` -- the reconciler's own key -- so it marks nothing
    that will happen. Until FIX-02 the sweep detached it, which left it on the calendar and put
    it in Phase 28's attribution queue, where the same run was offered it again at HIGH band
    (run 1, event 418, live). It is now deleted instead, by the same rule
    :func:`_stale_dated_events` applies to a leftover per-night event:

    - a companion row attributed to a DIFFERENT run is left alone and counted as ``foreign``
      (a staff attribution outranks the automated sweep, T-29-19);
    - a companion row with ``confirmed_by`` set is kept and counted as ``declined`` (33-UAT.md
      ``## Decisions``, 2026-09-09, Option B: a human decision outranks an automated sweep);
    - everything else -- no companion row, a companion row whose ``run`` is unset, or this run's
      own unconfirmed self-attribution -- is deletable.

    Each stale container lands in exactly one of the three outcomes. Read-only except for the
    one ``logger.warning()`` call below, matching :func:`_stale_dated_events`, so the dry-run
    preview and the real sweep both build on it and report the same numbers.

    Args:
        run: the ``CampaignRun`` just reconciled.
        active_urls: the exact set of ``CalendarEvent.url`` values the branch just run
            considers current for this run (one container url, or one url per night).

    Returns:
        tuple[list[int], int, int]: ``(deletable_event_ids, declined, foreign)`` --
        ``deletable_event_ids``/``declined`` as :func:`_clearable_declined_and_unattributed`
        returns them, and ``foreign`` the count of stale containers attributed to a different
        run (folded into the caller's ``blocked``).
    """
    stale_bare, _stale_dated = _split_stale_owned_events(run, active_urls)
    writable_bare = _narrow_to_writable(run, stale_bare)
    foreign = stale_bare.count() - writable_bare.count()
    if foreign:
        logger.warning(
            'Reconcile found %s leftover whole-window container(s) for run pk=%s attributed to a '
            'different run: left alone, not deleted.',
            foreign,
            run.pk,
        )
    deletable_event_ids, declined = _clearable_declined_and_unattributed(run, writable_bare)
    return deletable_event_ids, declined, foreign


def _stale_dated_events(
    run: CampaignRun, active_urls: set[str], claimed_legacy_urls: frozenset[str] = frozenset()
) -> tuple[list[int], int, int]:
    """The date-bearing counterpart of :func:`_stale_container_events` (Task 1, Phase 35, D-16):
    leftover ``RUN:{pk}:{date}`` events from the retired per-night key family, DELETED rather
    than detached -- see ``ReconcileResult.legacy_deleted``'s docstring for why. Same guards as
    :func:`_stale_container_events`: an event attributed to a different run is left alone, and
    a human-confirmed attribution is reported under ``declined``, never cleared.

    NF-01 item 2 (35-REVIEW.md): before the shared total-partition helper existed, this
    function unioned in ONLY the no-companion-row half of the unattributed candidates
    (``stale_dated.filter(telescope_label_meta__isnull=True)``) -- shape (a). Shape (b), a
    ``RUN:{pk}:{date}`` event with a companion row whose ``run IS NULL``, was in NEITHER
    ``_clearable_and_declined()``'s own scope (which starts from
    ``CalendarEventMeta.objects.filter(run_id=run.pk, ...)`` and therefore sees only
    shape-(c)-this-run) NOR that partial union, so it survived every sweep forever with no
    counter moved and no log line. D-16's stated contract is that every ``RUN:{pk}:{date}``
    event is *"either re-keyed (elsewhere, by the projector) or removed (here) -- no third
    outcome"* -- a meta-less (shape (a)) or unset-``run`` (shape (b)) legacy event is exactly
    that third outcome. :func:`_clearable_declined_and_unattributed` now covers both shapes in
    one pass, so no separate union is needed here.

    NF-15 (35-REVIEW.md): ``_clearable_declined_and_unattributed()`` is a total partition
    over shapes (a)/(b)/(c)-this-run, but ``stale_dated`` -- derived from ``owned_events()``,
    i.e. namespace identity ALONE -- also contains shape (d): a ``RUN:{pk}:{date}`` event in
    THIS run's own namespace whose companion row attributes it to a DIFFERENT run. Shape (d)
    matches neither half of the partition (excluded from the clearable half by
    ``run_id=run.pk`` scoping, and from the unattributed half by its companion row's ``run``
    being set), so it used to land in NEITHER deletable NOR declined -- and NEITHER this
    function nor its caller (:func:`_detach_stale_family_events`) counted it at all: a
    silent, permanently-orphaned third outcome, in a key family this phase retires entirely,
    that no code path will ever revisit again. This now computes and logs that shape as
    ``foreign`` -- the same read-only, no-side-effect-except-logging contract
    ``project_allocation()``'s own ``foreign_stale_count`` already uses for the mirror
    ``ALLOC:`` case.

    Read-only except for the one ``logger.warning()`` call below (matching
    ``project_allocation()``'s own convergence step) -- callers (the real detach/delete step
    and the dry-run preview) both build on this without any database write occurring here.

    Args:
        run: the ``CampaignRun`` just reconciled.
        active_urls: the exact set of ``CalendarEvent.url`` values the branch just run
            considers current for this run (one container url, or one url per night).
        claimed_legacy_urls: legacy ``RUN:{pk}:{date}`` urls the allocation projector's own
            per-night loop already decided the fate of THIS call AT ALL -- a takeover
            re-key, a retirement delete, a block (either branch), or a human-confirmed
            decline. Excluded here so the SAME single decision is never reported twice: a
            no-op in real mode for a re-keyed or deleted url (it has already left the
            ``RUN:`` namespace), but LOAD-BEARING in real mode for a blocked or declined
            one, which is by definition not written and is still sitting in this namespace
            right now (NF-09/NF-17/NF-22, WR-03, 35-REVIEW.md). Empty for a
            container-dispatched run, which never takes over a legacy night at all.

    Returns:
        tuple[list[int], int, int]: ``(deletable_event_ids, declined, foreign)`` --
        ``deletable_event_ids``/``declined`` as :func:`_clearable_declined_and_unattributed`
        returns them; ``foreign`` is the count of shape-(d) events (NF-15) -- left alone
        entirely (a human attribution outranks a sweep, T-29-19), but reported rather than
        silently dropped.
    """
    _stale_bare, stale_dated = _split_stale_owned_events(run, active_urls)
    if claimed_legacy_urls:
        stale_dated = stale_dated.exclude(url__in=claimed_legacy_urls)
    writable_dated = _narrow_to_writable(run, stale_dated)
    foreign = stale_dated.count() - writable_dated.count()
    if foreign:
        logger.warning(
            'Reconcile found %s leftover per-night event(s) for run pk=%s attributed to a '
            'different run: left alone, not deleted.',
            foreign,
            run.pk,
        )
    deletable_event_ids, declined = _clearable_declined_and_unattributed(run, writable_dated)
    return deletable_event_ids, declined, foreign


def _stale_allocation_events(run: CampaignRun) -> tuple[list[int], int]:
    """Read-only split of this run's leftover ``ALLOC:`` nights when the run no longer
    dispatches to the per-night branch AT ALL (35-REVIEW.md CR-02): a re-classification
    into the whole-window container leaves the old per-night ``ALLOC:`` family behind with
    no other code path left to reach it -- ``project_allocation()``'s own convergence step
    (D-14) only runs for a per-night-dispatched run, so a run that moves OUT of that branch
    never revisits its own old nights again without this.

    Deliberately unscoped by ``active_urls``: a container-dispatched run's active set is
    always exactly ``{run_container_url(run)}``, a ``RUN:`` url that can never collide with
    an ``ALLOC:`` one, so every ``ALLOC:`` event this run still owns is stale by
    construction the moment this function is even reached.

    Same two guards as :func:`_stale_container_events`/:func:`_stale_dated_events`, PLUS the
    unattributed shapes NF-01 item 1 (35-REVIEW.md) names: an event attributed to a
    DIFFERENT run is left alone entirely (neither deleted nor counted), a human-confirmed
    attribution is reported under ``declined``, never cleared (UAT decision, 2026-09-09,
    Option B), and an ``ALLOC:`` night with NO companion row at all, or one whose ``run`` is
    unset, is now DELETED here too (shape (a)/(b)) -- before
    :func:`_clearable_declined_and_unattributed` existed, ``_clearable_and_declined()`` alone
    left those two shapes unreachable forever, the exact gap NF-01 item 1 reports for a run
    re-classified INTO container dispatch.

    Args:
        run: the ``CampaignRun`` just reconciled.

    Returns:
        tuple[list[int], int]: ``(deletable_event_ids, declined)`` -- empty/zero for a
        per-night-dispatched run, whose own ``ALLOC:`` convergence stays entirely inside
        :func:`~solsys_code.allocation_projector.project_allocation`.
    """
    if dispatches_per_night(run):
        return [], 0
    # Local import: allocation_projector imports this module at its own top level (to reuse
    # split_telescope_instrument()/_may_write()/_link_event_to_run()), so a top-level import
    # here would deadlock on whichever module Python loads first -- the same idiom this
    # module already uses for campaign_utils.
    from solsys_code.allocation_projector import writable_allocation_events

    return _clearable_declined_and_unattributed(run, writable_allocation_events(run))


def _detach_stale_family_events(
    run: CampaignRun, active_urls: set[str], claimed_legacy_urls: frozenset[str] = frozenset()
) -> tuple[int, int, int]:
    """Convergence step (29-REVIEW.md CR-01): removes this run's own events left over from a
    calendar form the run no longer uses. The name is historical -- since FIX-02 (Phase 41.1)
    nothing on this path detaches; every group below is DELETED or left alone.

    ``reconcile_run()`` dispatches a run to exactly one of two branches (whole-window
    container vs. the peer allocation projector's per-night loop) based on the run's
    *current* state (never its ``source`` field alone for the container-by-``telescope_class``
    case, corrected by quick task ``260805-tad`` -- see 29-CONTEXT.md D-07's dated
    forward-pointer; ``source`` alone DOES decide the D-10 queue case). Nothing else detects
    a re-classification (an admin correction to a run's dispatch-deciding fields after it was
    already reconciled): without this, the OLD form's events would either be silently
    orphaned forever -- no code path ever revisits them again -- or, worse, silently
    miscounted as belonging to a form they no longer match.

    **Bare-container group (FIX-02, Phase 41.1):** a run re-classified from the whole-window
    container back to per-night nights leaves its own ``RUN:{pk}`` container stale. That
    container marks nothing that will happen, so it is deleted (see
    :func:`_stale_container_events` for the partition). Until FIX-02 it was detached through
    :func:`~solsys_code.campaign_utils.unlink_event_from_run`, which only moved it into Phase
    28's attribution queue, where the same run was offered it again at HIGH band (run 1,
    event 418, live). A container a staff member confirmed is kept (``declined``); one a
    staff member attributed to a different run is left alone (``foreign_blocked``).

    **Date-bearing group (Task 1, Phase 35):** this is the retired ``RUN:{pk}:{date}``
    per-night key family's last remaining half -- the half the allocation projector cannot
    reach, because a container-dispatched run never enters the projector at all (a
    per-night-dispatched run's OWN leftover ``RUN:{pk}:{date}`` event is instead re-keyed in
    place by the projector's legacy-night takeover, counted under ``rekeyed``, and never
    reaches this convergence step at all). What DOES reach here -- surviving as a
    ``RUN:{pk}:{date}``-shaped event in this run's namespace after dispatch -- is, by
    construction, no longer a night the projector's takeover claimed: it belongs to a run
    that now dispatches to the whole-window container (D-10's 8 single-night queue runs
    being the primary case), so it is one-time churn deleted rather than detached. This is a
    real ``.delete()``: the whole per-night form of this module's own namespace retires, and
    every one of its events is either re-keyed (elsewhere, by the projector) or removed
    (here) -- no third outcome.

    **``ALLOC:`` family (CR-02, 35-REVIEW.md):** the mirror image of the bare-container
    group, for a run that went the OTHER way -- one that used to dispatch to the per-night
    allocation branch and has now been re-classified into the whole-window container. Its
    old ``ALLOC:{pk}:{night}`` nights are unreachable afterwards: ``project_allocation()`` is
    never called again for this run, so nothing else ever revisits them. Also a real
    ``.delete()``.

    All three groups count into the one ``legacy_deleted`` return value: each is an event in
    this run's own namespace left behind by a dispatch change, so the operator sees a single
    "leftover entries deleted" number rather than three parallel counters.

    **Two guards, every group:** an event attributed to a DIFFERENT run is never deleted
    (T-29-19; counted in ``foreign_blocked`` for the two ``RUN:`` groups), and a companion
    row carrying ``confirmed_by`` is left completely alone and counted under ``declined``,
    never deleted by an automated sweep -- a human confirmation always outranks it.

    Each group's delete is one ``QuerySet.delete()``, whose ``CalendarEventMeta`` cascade
    Django runs in a single transaction, so an interrupted reconcile leaves an event and its
    companion row both present or both gone.

    Args:
        run: the ``CampaignRun`` just reconciled.
        active_urls: the exact set of ``CalendarEvent.url`` values the branch just run
            considers current for this run (one container url, or one url per night).
        claimed_legacy_urls: forwarded to :func:`_stale_dated_events` -- empty for a
            container-dispatched run (the only branch this delete path is normally reached
            for). NF-17 (35-REVIEW.md): NOT a no-op in real mode for every url the set can
            hold -- true for a re-keyed or deleted url (it has already left the ``RUN:``
            namespace by the time this function runs), but load-bearing for a blocked or
            declined one (NF-09, 35-REVIEW.md widened the set to claim those too, and a
            blocked/declined event is, by definition, NOT written -- it is still sitting in the
            ``RUN:`` namespace right now). Dropping this exclusion would restore NF-09's double
            count for exactly that shape.

    Returns:
        tuple[int, int, int]: ``(declined, legacy_deleted, foreign_blocked)`` -- the number of
        rows across every group left in place because a human had confirmed them, the number
        of ``CalendarEvent`` rows actually deleted, and the number of ``RUN:``-namespaced
        events attributed to a DIFFERENT run, left alone and folded into the caller's own
        ``blocked`` total rather than silently dropped (NF-15, 35-REVIEW.md; FIX-02).
    """
    container_deleted_ids, container_declined, container_foreign = _stale_container_events(run, active_urls)
    legacy_deleted = 0
    if container_deleted_ids:
        CalendarEvent.objects.filter(pk__in=container_deleted_ids).delete()
        legacy_deleted += len(container_deleted_ids)
        logger.warning(
            'Reconcile deleted %s leftover whole-window container(s) of run pk=%s: this run now '
            'keeps per-night entries, so its own unconfirmed RUN:%s container marks nothing.',
            len(container_deleted_ids),
            run.pk,
            run.pk,
        )

    legacy_deleted_ids, legacy_declined, foreign_blocked = _stale_dated_events(run, active_urls, claimed_legacy_urls)
    if legacy_deleted_ids:
        CalendarEvent.objects.filter(pk__in=legacy_deleted_ids).delete()
        legacy_deleted += len(legacy_deleted_ids)
        logger.warning(
            'Reconcile deleted %s leftover per-night event(s) from run pk=%s: this run now '
            'dispatches to the whole-window container, and its retired RUN:-namespaced '
            'per-night family is one-time churn.',
            len(legacy_deleted_ids),
            run.pk,
        )

    alloc_deleted_ids, alloc_declined = _stale_allocation_events(run)
    if alloc_deleted_ids:
        CalendarEvent.objects.filter(pk__in=alloc_deleted_ids).delete()
        legacy_deleted += len(alloc_deleted_ids)
        logger.warning(
            'Reconcile deleted %s leftover allocation night(s) from run pk=%s: this run now '
            'dispatches to the whole-window container, and its per-night ALLOC: family is '
            'one-time churn.',
            len(alloc_deleted_ids),
            run.pk,
        )

    declined = container_declined + legacy_declined + alloc_declined
    if declined:
        logger.warning(
            'Reconcile declined to delete %s stale/superseded event(s) from run pk=%s: '
            'a human confirmation outranks the automated sweep.',
            declined,
            run.pk,
        )
    return declined, legacy_deleted, foreign_blocked + container_foreign


def reconcile_run(run: CampaignRun, *, dry_run: bool = False) -> ReconcileResult:
    """The public D-03 entry point: implements all of this run's calendar projection.

    Safe to call redundantly (idempotent), as defence-in-depth for the staff-action call
    sites (plan 29-04) -- calling it twice against unchanged run state must report
    ``unchanged`` the second time and write nothing (RECON-01).

    Args:
        run: the ``CampaignRun`` to reconcile.
        dry_run: when True, report what would change without writing anything.

    Returns:
        ReconcileResult: ``skipped_reason`` set (all counts 0) when the stage-0 guard
            fires; otherwise the outcome of whichever branch this run dispatches to.
    """
    reason = _skip_reason(run)
    if reason is not None:
        return ReconcileResult(skipped_reason=reason)

    # `claimed_legacy_urls`: legacy RUN:{pk}:{date} urls the allocation projector's own
    # per-night loop already decided the fate of THIS call (Task 1, Phase 35) -- always
    # empty for a container-dispatched run, which never takes over a legacy night.
    claimed_legacy_urls: frozenset[str] = frozenset()

    if dispatches_per_night(run):
        # D-09 (Phase 35): every approved, windowed run with a resolved, non-satellite
        # ground site and a non-queue source (WEB/CSV_IMPORT/CLASSICAL_FILE/LEGACY) is a
        # per-night allocation, owned entirely by the peer allocation_projector module.
        # Local import: that module imports this one at its own top level (to reuse
        # split_telescope_instrument() and _may_write()/_link_event_to_run()), so a
        # top-level import here would deadlock on whichever module Python loads first --
        # the same idiom `_detach_stale_family_events()` already uses for campaign_utils.
        from solsys_code.allocation_projector import project_allocation

        result, active_urls, claimed_legacy_urls = project_allocation(run, dry_run=dry_run)
    else:
        # RECON-03/RECON-02 queue half/D-09-D-10: a class-wide allocation
        # (2m0/1m0/0m4/SPACE), a satellite-sited run, or a queue-scheduled run all share
        # this single whole-window branch -- `dispatches_per_night()` is the one place
        # that decides which of the two forms a run belongs to (CR-01, 35-REVIEW.md).
        result = _reconcile_container(run, dry_run=dry_run)
        active_urls = {run_container_url(run)}

    # CR-01 convergence step: delete this run's own events left over from a calendar form it
    # no longer uses -- its own unconfirmed RUN:{pk} container after a move back to per-night
    # nights (FIX-02, Phase 41.1), a retired RUN:{pk}:{date} night, or an ALLOC: night after a
    # move into the container. A no-op whenever the run has not been re-classified since its
    # last reconcile (RECON-01 idempotency: every url this branch just wrote/confirmed/
    # skipped-for is already in active_urls, so exclude() finds nothing stale). WR-11: the
    # counts are a pure read either way -- the three `_stale_*` helpers only build querysets
    # and count, so a dry run previews exactly what a real sweep would delete, keep or leave
    # alone without writing anything.
    if dry_run:
        container_deleted_ids, container_declined, container_foreign = _stale_container_events(run, active_urls)
        legacy_deleted_ids, legacy_declined, foreign_blocked = _stale_dated_events(
            run, active_urls, claimed_legacy_urls
        )
        alloc_deleted_ids, alloc_declined = _stale_allocation_events(run)
        detach_declined = container_declined + legacy_declined + alloc_declined
        legacy_deleted = len(container_deleted_ids) + len(legacy_deleted_ids) + len(alloc_deleted_ids)
        foreign_blocked += container_foreign
    else:
        detach_declined, legacy_deleted, foreign_blocked = _detach_stale_family_events(
            run, active_urls, claimed_legacy_urls
        )

    # NF-15 (35-REVIEW.md): fold the date-bearing shape-(d) foreign count into `blocked` --
    # the SAME total `project_allocation()`'s own convergence step already folds its
    # mirror-image ALLOC: shape into (allocation_projector.py's `foreign_stale_count` +
    # `declined_stale`) -- rather than leaving it uncounted anywhere on this branch.
    #
    # NF-16 (35-REVIEW.md): `detach_declined` is ADDED to `result.detach_declined`, never
    # overwritten -- `project_allocation()` can now itself set `detach_declined` (the
    # confirmed_declined legacy-retire branch), and overwriting it here would silently drop
    # that count the moment ANY per-night-dispatched branch populates the field, which is
    # exactly the latent bug this addition-not-overwrite form avoids.
    #
    # `detached` is left as the dispatch branch reported it (always 0 since FIX-02): no step
    # of this convergence detaches anything any more.
    return result._replace(
        blocked=result.blocked + foreign_blocked,
        detach_declined=result.detach_declined + detach_declined,
        legacy_deleted=legacy_deleted,
    )
