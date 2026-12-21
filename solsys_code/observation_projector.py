"""FOMO's observation projector: draws and keeps current one CalendarEvent per LCO/SOAR
ObservationRecord, with no operator command.

Implements PROJ-01 (one CalendarEvent per record, keyed by the facility's own observation
URL), PROJ-02 (the event's span narrows from request window to placed block to observed
block as the record's own fields change), TRIG-01 (a post_save signal trigger, not TOM's
observation_change_state hook, which is silent for a schedule-only placement save) and
TRIG-02 (the receiver runs inline in the caller's transaction, makes no network call, and
never raises out of a save).

Three ownership rules hold across every function in this module:

1. It owns only ``CalendarEvent`` rows whose ``url`` is a facility observation URL
   (``facility.get_observation_url(record.observation_id)``) -- never a ``RUN:`` reconciler
   event, a ``GEM:`` Gemini echo event, or a blank-url classical event.
2. It writes exactly ``CalendarEventMeta.observation_record``, ``.observation_group`` and
   ``.is_verified`` on its own event's companion row -- the campaign attribution link and
   its two human-confirmation stamp fields are written only by the Phase 28 attribution
   queue and must survive a projection untouched.
3. It never raises out of a signal receiver -- a calendar-layer fault must never cost an
   operator their observation record.

As of Phase 37 (STATUS-01/02), the per-facility observed/failed-state mapping this module
consumes lives in ``solsys_code.status_vocabulary`` -- see ``observed_states_for()``/
``failed_states_for()`` there for where a future facility's vocabulary quirk is mapped.
"""

import logging
from collections.abc import Callable
from typing import Any

from django.core.exceptions import ObjectDoesNotExist
from django.db import transaction
from tom_calendar.models import CalendarEvent
from tom_observations.facility import get_service_class
from tom_observations.models import ObservationGroup, ObservationRecord

from solsys_code.calendar_utils import (
    InstrumentExtractionError,
    coerce_schedule_datetime,
    derive_telescope,
    extract_instrument,
    insert_or_create_calendar_event,
    preview_calendar_event_action,
    record_time_window,
    request_telescope_label,
)
from solsys_code.models import CalendarEventMeta
from solsys_code.status_vocabulary import (
    FAILURE_MARKER_BY_STATUS,
    MARKER,
    STAGE_MARKER,
    DisplayState,
    OCSState,
    failed_states_for,
    is_part_observed,
    observed_states_for,
    state_for_title,
)

logger = logging.getLogger(__name__)

# PROJ-01/D-16: the only facilities this module owns. Gemini has no queue read-back
# (GEMFacility's status/URL methods are stubs) and stays with the submission-echo command.
PROJECTED_FACILITIES = ('LCO', 'SOAR')

# One facility instance per record.facility value -- never a single shared instance across
# LCO and SOAR (the promote-decision invariant this plan's assumption_delta_decision names).
_facilities: dict[str, Any] = {}


def facility_for(record: ObservationRecord) -> Any:
    """Return the cached facility instance for a record's facility, creating one if absent.

    Args:
        record: the ObservationRecord whose ``facility`` selects the instance.

    Returns:
        Any: the facility service instance for this record's facility (e.g. the LCO or SOAR
            service class), one per distinct ``record.facility`` value, never shared across
            two different facility names.
    """
    name = record.facility
    if name not in _facilities:
        _facilities[name] = get_service_class(name)()
    return _facilities[name]


def facility_for_or_none(record: ObservationRecord) -> Any | None:
    """``facility_for()``, returning ``None`` instead of raising for an unconfigured facility.

    ``facility_for()`` calls ``tom_observations.facility.get_service_class(name)``, which
    raises ``ImportError`` for any facility name absent from ``settings.TOM_FACILITY_CLASSES``
    -- a stale ``record.facility`` value (e.g. left behind by removing ``tom_eso``/
    ``tom_gemini`` from that list) otherwise takes down a caller with no guard of its own
    (CR-03, 37-REVIEW.md). Every public-facing display path that reads a facility instance
    off of a possibly-stale stored record must go through this function, never
    ``facility_for()`` directly.

    Args:
        record: the ObservationRecord whose ``facility`` selects the instance.

    Returns:
        Any | None: ``facility_for(record)``'s result, or ``None`` when ``record.facility``
            names no configured facility. Never raises.
    """
    try:
        return facility_for(record)
    except ImportError:
        logger.debug('facility_for: no configured facility named %r (record pk=%s)', record.facility, record.pk)
        return None


def reset_facility_cache() -> None:
    """Clear the cached facility instances (test-only helper).

    Used between test cases so a facility class patched in one test (e.g. a monkeypatched
    ``get_observation_status``) cannot leak a stale cached instance into the next.
    """
    _facilities.clear()


def _failure_marker(status: str, facility: Any) -> str | None:
    """Return the D-02 failure marker for a status, or None if it is not a failure state.

    Reads ``status_vocabulary.FAILURE_MARKER_BY_STATUS`` -- the single home for this table
    since Phase 37 (STATUS-01) -- rather than a local copy. Sources the failed-state set
    from ``status_vocabulary.failed_states_for()`` (STATUS-02) rather than calling
    ``facility.get_failed_observing_states()`` directly.
    """
    if status not in failed_states_for(facility):
        return None
    # WR-09 (37-REVIEW.md): the fallback marker is sourced from status_vocabulary.MARKER,
    # not re-typed as a bare literal -- the exact "one module still carries its own bare
    # quoted marker" pattern the STATUS-01 consolidation set out to eliminate.
    return FAILURE_MARKER_BY_STATUS.get(status, MARKER[DisplayState.FAILED])


def stage_for(record: ObservationRecord, facility: Any) -> str:
    """Classify a record's lifecycle stage from its own fields alone -- no network call.

    Args:
        record: the ObservationRecord being classified.
        facility: the record's facility instance (``facility_for(record)``), used to read
            the failed/terminal observing-state vocabularies.

    Returns:
        str: one of 'inconsistent' (half-set scheduled_start/scheduled_end, D-13),
            'cancelled-unplaced' (status CANCELED with neither scheduled_start nor
            scheduled_end stored: a request cancelled before any block was placed, which
            gets no calendar event -- Phase 41.1 FIX-14), 'terminal-negative' (any other
            status in the facility's failed states, including a CANCELED record that holds a
            block, D-11), 'observed' or 'completed-no-block' (status in terminal-minus-failed,
            with or without a placed block, D-12), or 'placed'/'queued' (with or without a
            placed block).

    FIX-14 is the one narrow exception (developer approval 2026-10-13T04:21:50Z) to the v2.4
    rule that a terminal-negative record is always marked: only CANCELED, and only with no
    stored block. WINDOW_EXPIRED, FAILURE_LIMIT_REACHED, NOT_ATTEMPTED and a block-holding
    CANCELED record keep their markers. The half-set test runs first, so a CANCELED record
    holding exactly one of the two times still reads 'inconsistent'.

    As of Phase 37 (STATUS-02) the two state sets are sourced from
    ``status_vocabulary.observed_states_for()``/``.failed_states_for()`` instead of calling
    the facility's own two methods directly -- a GEM/ESO record can no longer read as
    observed on the strength of its own facility's terminal-state list (D-05).
    """
    has_start = record.scheduled_start is not None
    has_end = record.scheduled_end is not None
    if has_start != has_end:
        return 'inconsistent'
    has_block = has_start and has_end
    if record.status == OCSState.CANCELED and not has_block:
        return 'cancelled-unplaced'
    failed = failed_states_for(facility)
    successful = observed_states_for(facility)
    if record.status in failed:
        return 'terminal-negative'
    if record.status in successful:
        return 'observed' if has_block else 'completed-no-block'
    return 'placed' if has_block else 'queued'


def observed_token(record: ObservationRecord) -> str | None:
    """Return the D-07 observed-telescope token stored on this record, or None.

    Reads the site/telescope the sweep's one-time lookup stored on
    ``record.parameters`` (plan 34-02 Task 3's ``resolve_observed_site()``) and maps them
    through ``calendar_utils.derive_telescope()`` -- the same function ``telescope_token()``
    would otherwise use for any other stage. Makes no network call: this is a pure read of
    already-stored data, never a live lookup.

    Args:
        record: the ObservationRecord being projected.

    Returns:
        str | None: the observed-telescope label (e.g. 'FTN', or a SITE-aperture label for a
            1m0/0m4 site) if both keys are stored and map to a known site, else None --
            ``derive_telescope()`` is already None-safe on both a missing key and an
            unmapped pair.
    """
    site = record.parameters.get('observed_site')
    telescope = record.parameters.get('observed_telescope')
    return derive_telescope(site, telescope)


# D-07: only these two stages ever read the stored observed-telescope token -- a record
# still queued or placed has nothing to read yet (the lookup only ever fires at a
# successful-terminal stage, plan 34-02 Task 3), so it always falls through to the request
# token below.
_OBSERVED_TOKEN_STAGES = ('observed', 'completed-no-block')


def telescope_token(record: ObservationRecord, stage: str, instrument: str) -> str:
    """Return the telescope token used in both the title and CalendarEvent.telescope.

    In order (FIX-12, D-11): for an 'observed'/'completed-no-block' record whose observed site
    has already been resolved (D-07), that observed-telescope token -- e.g. 'FTN'; otherwise
    the request token from ``calendar_utils.request_telescope_label()``: the site the request
    is restricted to (``parameters['request_site']``, written by discovery), e.g. 'LSC-1m0', or
    'LCO-<class>' when it may run at any site ('SOAR' for a SOAR record; a raw instrument type
    that names no aperture class is kept unchanged). A successful-terminal record whose lookup
    has not (yet) succeeded keeps the request token it carried up to that point, so the token
    never regresses to something coarser once observed. The marker, not the token, says
    whether a block was placed.

    Args:
        record: the ObservationRecord being projected.
        stage: the record's classified stage (``stage_for(record, facility)``).
        instrument: the record's extracted instrument string (``extract_instrument()``).

    Returns:
        str: the observed-telescope label when available for 'observed'/'completed-no-block'
            (D-07), else the request token (``calendar_utils.request_telescope_label()``).
    """
    if stage in _OBSERVED_TOKEN_STAGES:
        token = observed_token(record)
        if token is not None:
            return token
    request_site = record.parameters.get('request_site') if isinstance(record.parameters, dict) else None
    return request_telescope_label(request_site, instrument, record.facility)


def title_for(record: ObservationRecord, stage: str, token: str, target_name: str, facility: Any) -> str:
    """Build the D-01 event title: exactly one marker, always present (D-03).

    Args:
        record: the ObservationRecord being titled.
        stage: the record's classified stage.
        token: the telescope token (``telescope_token()``).
        target_name: ``record.target.name``.
        facility: the record's facility instance, used to resolve a failure marker.

    Returns:
        str: ``f'{marker} {token} {target_name}'`` truncated to 200 characters. A
            window-expired record whose stored ``parameters['took_data']`` is True (FIX-15,
            ``status_vocabulary.is_part_observed()``) reads ``[o]`` Part observed; otherwise a
            failure marker wins over a stage marker; an unrecognised stage falls back to '[?]'.
    """
    # FIX-15: the projector reads only the stored took_data value; the one-time portal lookup that stores it
    # lives on the command side (project_observation_calendar.resolve_observed_site()), never here.
    marker = (
        MARKER[DisplayState.PART_OBSERVED] if is_part_observed(record) else _failure_marker(record.status, facility)
    )
    if marker is None:
        # WR-09 (37-REVIEW.md): same fix as _failure_marker() above -- MARKER[INCONSISTENT],
        # not a bare '[?]' literal.
        marker = STAGE_MARKER.get(stage, MARKER[DisplayState.INCONSISTENT])
    return f'{marker} {token} {target_name}'[:200]


def event_url(record: ObservationRecord, facility: Any) -> str:
    """Return this record's facility observation URL -- the projector's only identity key.

    Args:
        record: the ObservationRecord being projected.
        facility: the record's facility instance.

    Returns:
        str: ``facility.get_observation_url(record.observation_id)``.
    """
    return facility.get_observation_url(record.observation_id)


def series_group_for(record: ObservationRecord) -> ObservationGroup | None:
    """Return the lowest-pk ObservationGroup this record belongs to, or None.

    Args:
        record: the ObservationRecord being projected.

    Returns:
        ObservationGroup | None: the group with the lowest pk among every group containing
            this record, or None if it belongs to no group. Lowest pk wins deterministically
            when a record is in more than one group.
    """
    return ObservationGroup.objects.filter(observation_records=record).order_by('pk').first()


def event_fields_for(record: ObservationRecord, facility: Any) -> tuple[dict[str, Any], str]:
    """Build the CalendarEvent field values for a record; raises if it cannot be projected.

    Args:
        record: the ObservationRecord being projected.
        facility: the record's facility instance.

    Returns:
        tuple[dict[str, Any], str]: the field dict (title, description, start_time,
            end_time, telescope, instrument, proposal, target_list) and the classified
            stage string.

    Raises:
        ValueError: if ``record.observation_id`` is blank or whitespace-only (CR-01) --
            ``event_url()`` keys the event on ``facility.get_observation_url(observation_id)``,
            and every LCO/SOAR facility maps a blank id to the same bare listing URL, so an
            unusable id must be rejected before it can collide with another blank-id record's
            event. Also raised if ``parameters['start']``/``['end']`` cannot be parsed as
            datetimes, or (for a stage other than 'inconsistent') if the record's schedule
            fields are otherwise unusable per ``record_time_window()``'s own raising contract.
        InstrumentExtractionError: if ``extract_instrument()`` finds no usable config.
        KeyError: if the record has no usable request window (missing
            ``parameters['start']``/``['end']``).
    """
    if not (record.observation_id or '').strip():
        raise ValueError(f'record pk={record.pk} has no observation_id; cannot key an event')
    instrument = extract_instrument(record.parameters)
    if instrument is None:
        raise InstrumentExtractionError(
            f'No recognized configuration_type or exposure signal found in observation_id='
            f'{record.observation_id!r} parameters'
        )
    stage = stage_for(record, facility)
    token = telescope_token(record, stage, instrument)
    target_name = record.target.name
    if stage == 'inconsistent':
        # D-13: an inconsistent record is still projectable -- span the request window
        # directly rather than through record_time_window(), which raises for a half-set
        # schedule. A missing/unparsable key here raises through to project_record's catch,
        # correctly marking the record unprojectable.
        start_time = coerce_schedule_datetime(record.parameters['start'])
        end_time = coerce_schedule_datetime(record.parameters['end'])
    else:
        start_time, end_time = record_time_window(record)
    proposal = record.parameters.get('proposal', '')
    target_list = record.target.targetlist_set.order_by('name').first()
    description = (
        f'Proposal: {proposal}\n'
        f'Status: {record.status}\n'
        f'Stage: {stage}\n'
        f'Window (UTC): {start_time.strftime("%Y-%m-%dT%H:%M:%S")} to {end_time.strftime("%Y-%m-%dT%H:%M:%S")}'
    )
    fields = {
        'title': title_for(record, stage, token, target_name, facility),
        'description': description,
        'start_time': start_time,
        'end_time': end_time,
        # WR-01: telescope/instrument/proposal are externally sourced (the last two come
        # straight from record.parameters) and write into CharField(max_length=200)
        # columns; title is already truncated above (title_for()'s own [:200]). SQLite
        # accepts an over-length value silently, but PostgreSQL (CLAUDE.md's documented
        # production target) raises DataError, which would otherwise escape as an
        # unhandled database error inside the caller's transaction (see WR-01's
        # transaction.atomic() fix at the post_save receiver).
        'telescope': token[:200],
        'instrument': instrument[:200],
        'proposal': proposal[:200],
        'target_list': target_list,
    }
    return fields, stage


def write_event_meta(event: Any, record: ObservationRecord) -> None:
    """Create or update ``event``'s CalendarEventMeta row with this record's own links.

    First clears any stale one-to-one claim on ``observation_record`` from a companion row
    that still points at a different event (the takeover sweep meets rows exactly like
    this), then writes exactly ``is_verified``/``observation_record``/``observation_group``
    -- never the campaign attribution link or its confirmation stamps.

    Args:
        event: the CalendarEvent this record was just projected onto.
        record: the ObservationRecord being projected.
    """
    CalendarEventMeta.objects.filter(observation_record=record).exclude(event_id=event.pk).update(
        observation_record=None
    )
    CalendarEventMeta.objects.update_or_create(
        event=event,
        defaults={
            'is_verified': True,
            'observation_record': record,
            'observation_group': series_group_for(record),
        },
    )


def _remarked_title(title: str, marker: str) -> str:
    """Return ``title`` with its leading status marker replaced by ``marker`` (GC-02).

    Only the leading ``'<marker> '`` is swapped; the token and target after it are kept, because
    a staff member may have edited them. Every marker is three characters, so the title keeps
    its length. A title with no recognised leading marker (``state_for_title()`` is None -- a
    staff rewrite) is returned unchanged.

    Args:
        title: a ``CalendarEvent.title``.
        marker: the replacement marker, for example ``status_vocabulary.MARKER[DisplayState.CANCELLED]``.

    Returns:
        str: the re-marked title, or ``title`` itself when it has no leading marker.
    """
    if state_for_title(title) is None:
        return title
    return marker + title[title.index(' ') :]


def _remove_cancelled_unplaced_events(record: ObservationRecord, facility: Any, *, write: bool) -> tuple[str, int, int]:
    """Remove (or, with ``write=False``, count) a cancelled-unplaced record's event (FIX-14).

    Looks only at ``CalendarEvent`` rows whose ``url`` is this record's own facility
    observation URL (``event_url()``), so an ``ALLOC:``/``RUN:`` event or another record's
    event on the same night is never touched. An event whose companion row has
    ``confirmed_by`` set -- a staff member confirmed it -- is kept, never deleted: a human
    confirmation always outranks this automated removal. When ``write`` is True its title's
    leading marker is re-written to the record's failure marker (``[C]`` for CANCELED; GC-02,
    which supersedes 41.1-08's "kept untouched" rule), so its status ring reads Cancelled
    instead of a stale ``[Q]``/``[S]``; the rest of the title, the times, the companion row's
    ``confirmed_by``/``confirmed_at``/``run`` and every other field stay as staff left them.
    Deleting an event cascades to its ``CalendarEventMeta`` companion row
    (``on_delete=CASCADE``), as in ``receiver_on_record_delete()``.

    Args:
        record: a record ``stage_for()`` classified as 'cancelled-unplaced'.
        facility: the record's facility instance.
        write: delete the removable events and re-mark the kept ones when True; only count
            them when False (the dry run, and the sweep's pre-write snapshot).

    Returns:
        tuple[str, int, int]: ``(action, removed, kept)``. ``action`` is 'removed' when at
            least one event was (or would be) deleted, 'kept' when only staff-confirmed
            events are at the url, and 'unchanged' when there is no event at all.
            ``removed``/``kept`` are the event counts behind it.

    Raises:
        ValueError: if ``record.observation_id`` is blank or whitespace-only -- the same
            CR-01 guard ``event_fields_for()`` applies, because every blank id maps to the
            same bare listing URL, and deleting at that URL would reach other records' events.
    """
    if not (record.observation_id or '').strip():
        raise ValueError(f'record pk={record.pk} has no observation_id; cannot key an event')
    events = CalendarEvent.objects.filter(url=event_url(record, facility))
    confirmed = events.filter(telescope_label_meta__confirmed_by__isnull=False)
    removable = events.exclude(pk__in=confirmed.values('pk'))
    kept = confirmed.count()
    removed = removable.count()
    if removed and write:
        # QuerySet.delete() cascades to each event's CalendarEventMeta row.
        removable.delete()
    if kept and write:
        # GC-02: only the leading marker is projector-owned; save just the title (and
        # ``modified``, which auto_now sets only on a real change) so staff fields stay untouched.
        marker = _failure_marker(record.status, facility)
        for event in confirmed:
            new_title = _remarked_title(event.title, marker) if marker else event.title
            if new_title != event.title:
                event.title = new_title
                event.save(update_fields=['title', 'modified'])
    if removed:
        return 'removed', removed, kept
    if kept:
        return 'kept', 0, kept
    return 'unchanged', 0, 0


def project_record(record: ObservationRecord) -> tuple[str, str]:
    """Create/update/leave-unchanged the record's event. Never raises (TRIG-02).

    Every write this function makes -- resolving the facility, building the field dict,
    the create-or-update itself, and the companion-row write -- runs inside its own
    ``transaction.atomic()`` savepoint, and the ``except`` below sits OUTSIDE that ``with``
    block rather than inside it. That ordering is what makes the savepoint real: a
    database error (e.g. ``CalendarEvent.objects.get_or_create()`` raising
    ``MultipleObjectsReturned`` from a duplicate-url row, reachable through the
    unauthenticated event form) has to propagate all the way out of the ``with`` block
    before this function's own ``try`` catches it, so ``Atomic.__exit__`` sees the
    exception still in flight and rolls back to the savepoint rather than committing it.
    Catching the same exception *inside* the ``with`` (as an earlier version of this
    function did) would leave the block's own ``__exit__`` with nothing to see -- a clean
    exit that commits the savepoint instead of rolling it back. Every caller (the
    ``post_save`` receiver, the ``m2m_changed`` receiver, and the sweep) gets this recovery
    for free just by calling this function, so none of them needs its own
    ``transaction.atomic()`` wrapper.

    Args:
        record: the ObservationRecord being projected.

    A 'cancelled-unplaced' record (FIX-14: CANCELED, no stored block) mints no event: its
    own event, if any, is deleted with its companion row inside the same savepoint, unless a
    staff member confirmed it: that event is kept with its staff fields and attribution
    unchanged and its title's marker re-written to ``[C]`` (GC-02,
    ``_remove_cancelled_unplaced_events()``).

    Returns:
        tuple[str, str]: (action, stage) where action is one of
            ``insert_or_create_calendar_event()``'s 'created'/'updated'/'unchanged', or
            'unprojectable' (stage then carries the caught exception's class name). For a
            'cancelled-unplaced' record the action is 'removed', 'kept' or 'unchanged'.
    """
    try:
        with transaction.atomic():
            facility = facility_for(record)
            if stage_for(record, facility) == 'cancelled-unplaced':
                action, _removed, _kept = _remove_cancelled_unplaced_events(record, facility, write=True)
                return action, 'cancelled-unplaced'
            fields, stage = event_fields_for(record, facility)
            event, action = insert_or_create_calendar_event({'url': event_url(record, facility)}, fields)
            write_event_meta(event, record)
    except Exception as exc:  # noqa: BLE001 -- a projector must never break the triggering save
        logger.warning('unprojectable observation_id=%r: %s: %s', record.observation_id, type(exc).__name__, exc)
        return 'unprojectable', type(exc).__name__
    return action, stage


# TRIG-03/D-17: the eight sweep counters project_queryset() accumulates per facility, in the
# order every summary line prints them (format_sweep_counters()). Public (IN-04) so the command
# module (project_observation_calendar.py) can import this exact tuple for seeding a facility
# that is in scope but contributed no records, since project_queryset() only ever returns keys
# for facilities it actually saw -- a single source of truth instead of two hand-maintained
# copies. FIX-14 (Phase 41.1) added the two cancelled-unplaced counters after 'unprojectable':
# 'cancelled_unplaced' counts the events of cancelled requests that never held a block that the
# sweep removed (or a dry run would remove), 'cancelled_unplaced_kept' the staff-confirmed ones
# it kept (GC-02: kept with their staff fields unchanged, the title marker re-written to [C] by a real run).
SWEEP_COUNTER_KEYS = (
    'created',
    'updated',
    'unchanged',
    'unprojectable',
    'cancelled_unplaced',
    'cancelled_unplaced_kept',
    'site_lookups',
    'site_lookup_failed',
)

# FIX-06 (Phase 41.1): a dry run makes no portal lookup, so these two counters are reported as
# not attempted rather than as a 0 that reads as "none needed".
_SITE_LOOKUP_COUNTER_KEYS = ('site_lookups', 'site_lookup_failed')
_NOT_ATTEMPTED_DRY_RUN = 'not attempted (dry run)'


def format_sweep_counters(counters: dict[str, dict[str, int]], *, dry_run: bool) -> str:
    """Build the per-facility sweep summary shared by the command and the unattended step.

    One ``'{facility}: key: value, ...'`` segment per facility, joined with ``' | '``, keys in
    ``SWEEP_COUNTER_KEYS`` order -- so ``project_observation_calendar`` and
    ``unattended.step_project_sweep`` print the same counters in the same order and words.

    Args:
        counters: ``{facility_name: {counter_key: int, ...}, ...}`` as ``project_queryset()``
            returns it (every key of ``SWEEP_COUNTER_KEYS`` present).
        dry_run: when True the two site-lookup counters read ``not attempted (dry run)``
            (FIX-06), because a dry run never makes the lookup.

    Returns:
        str: the joined segments, or an empty string when ``counters`` is empty.
    """
    segments = []
    for facility, facility_counters in counters.items():
        parts = []
        for key in SWEEP_COUNTER_KEYS:
            value = _NOT_ATTEMPTED_DRY_RUN if dry_run and key in _SITE_LOOKUP_COUNTER_KEYS else facility_counters[key]
            parts.append(f'{key}: {value}')
        segments.append(f'{facility}: ' + ', '.join(parts))
    return ' | '.join(segments)


def _new_sweep_counters() -> dict[str, int]:
    """Return a fresh zeroed counter dict for one facility (a NEW dict every call)."""
    return dict.fromkeys(SWEEP_COUNTER_KEYS, 0)


def _count_cancelled_unplaced(
    record: ObservationRecord,
    facility: Any,
    facility_counters: dict[str, int],
    rows: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> None:
    """Sweep one 'cancelled-unplaced' record (FIX-14): count from the snapshot, then remove.

    Reads the removal from the pre-write snapshot (``write=False``) in both modes, so the
    dry-run and real counts agree; a real run then removes through ``project_record()``. A
    write failure there is counted ``unprojectable`` instead of the snapshot's prediction,
    matching ``project_queryset()``'s counting rule for every other stage.
    """
    action, removed, kept = _remove_cancelled_unplaced_events(record, facility, write=False)
    if not dry_run:
        real_action, real_stage = project_record(record)
        if real_action == 'unprojectable':
            logger.warning('sweep write failed for observation_id=%r: %s', record.observation_id, real_stage)
            facility_counters['unprojectable'] += 1
            rows.append(
                {
                    'observation_id': record.observation_id,
                    'status': record.status,
                    'stage': real_stage,
                    'action': 'unprojectable',
                }
            )
            return
    facility_counters['cancelled_unplaced'] += removed
    facility_counters['cancelled_unplaced_kept'] += kept
    if action == 'unchanged':
        facility_counters['unchanged'] += 1
    rows.append(
        {
            'observation_id': record.observation_id,
            'status': record.status,
            'stage': 'cancelled-unplaced',
            'action': action,
        }
    )


def project_queryset(
    records: Any,
    *,
    dry_run: bool = False,
    pre_fields_hook: Callable[[ObservationRecord, Any], dict[str, int] | None] | None = None,
) -> dict[str, Any]:
    """Sweep every record in ``records`` through the projector -- the TRIG-03 backstop for
    ``QuerySet.update()``/``bulk_create()`` paths the ``post_save`` receiver never sees.

    One counting rule for both run modes (real and ``dry_run``): per record, read the
    pre-sweep event snapshot (``before``) BEFORE anything in this iteration writes, build the
    intended field values, and take the counted action from
    ``calendar_utils.preview_calendar_event_action(before, fields)`` -- never from
    ``project_record()``'s own return value, which can report 'unchanged' even when this
    iteration's own write already changed the event (e.g. Task 3's observed-site save firing
    the ``post_save`` receiver mid-iteration). This is what keeps a dry-run count in agreement
    with what a real run would do for every field ``event_fields_for()`` derives from the
    record's own already-stored state: both modes read the same ``before`` and apply the same
    comparison helper.

    This preview-based rule has one override in each mode, both for the same underlying
    failure -- a duplicate-url ``CalendarEvent`` that makes ``get_or_create()`` raise
    ``MultipleObjectsReturned``:

    - Real run: ``project_record()`` reports ``'unprojectable'`` (the write itself failed),
      and that failure is counted and reported instead of the preview's prediction, with a
      warning logged.
    - Dry run: the same condition is visible without writing (more than one existing
      ``CalendarEvent`` already shares the url), so it is detected and counted
      ``'unprojectable'`` directly, ahead of the preview's prediction.

    Counting the preview's action here regardless of what the write actually did (or would
    do) would report ``created``/``updated`` for a record whose event was never touched, and
    silently drop the sweep's own per-record failure isolation (the command's ``failed``
    tally and stderr line both key off a row's ``action`` being ``'unprojectable'``).

    This agreement is not total, though: a dry run cannot predict a write failure that only
    manifests at write time and has no cheap pre-write signal (for example, a database-level
    ``DataError`` from an over-length column). ``--dry-run``'s ``unprojectable`` count is
    therefore a lower bound on what the real run will report as ``unprojectable`` -- it
    catches every failure this function knows how to detect without writing, not every
    failure that exists.

    This agreement has one more documented exception, orthogonal to the above.
    ``pre_fields_hook`` -- the one-time observed-site lookup -- is never called when
    ``dry_run`` is True, so the observed-telescope token (D-07) is never resolved in a dry
    run. A record whose only pending change is the coarse-to-observed token (e.g. ``'2m0'``
    -> ``'FTN'``) is therefore reported ``unchanged`` by ``--dry-run`` and ``updated`` by the
    real run that follows it, and ``site_lookups``/``site_lookup_failed`` are always 0 in a
    dry run (``format_sweep_counters()`` prints them as ``not attempted (dry run)``, FIX-06).

    A 'cancelled-unplaced' record (FIX-14: CANCELED with no stored block) builds no field
    values and is never compared through the preview helper. Both modes read the same
    pre-sweep snapshot through ``_remove_cancelled_unplaced_events(..., write=False)``: the
    events it would remove are added to ``cancelled_unplaced``, the staff-confirmed events it
    keeps to ``cancelled_unplaced_kept``, and a record with no event to ``unchanged``. The
    real run then removes them, and re-marks each kept confirmed event's title ``[C]`` (GC-02;
    a dry run leaves the title alone), through ``project_record()`` (its savepoint), so for the same
    database state the dry-run and real counts agree, and a second sweep reports
    ``cancelled_unplaced: 0``. The row's action is 'removed', 'kept' or 'unchanged'.

    ``pre_fields_hook``, when given, is called once per record with ``(record, facility)``
    AFTER ``before`` is captured and BEFORE ``fields``/``stage`` are built -- the extension
    point plan 34-02 Task 3 uses for the one-time observed-site lookup, whose stored token
    must already be on the record by the time ``event_fields_for()`` runs, while ``before``
    still holds the event as it stood before this sweep touched it. The hook may return a
    counter-increment dict (e.g. ``{'site_lookups': 1}``) to add to this record's facility
    counters, or None to add nothing. Never called when ``dry_run`` is True or the hook is
    None -- the caller decides whether a hook applies at all.

    This function itself never raises: each record's whole processing (the hook call,
    ``event_fields_for()``, and the real write) is wrapped so one bad row can never end the
    sweep, matching ``project_record()``'s own never-raise contract.

    Args:
        records: an ``ObservationRecord`` queryset to sweep (unfiltered ordering -- this
            function imposes its own ``order_by('pk')``).
        dry_run: if True, no ``CalendarEvent``/``CalendarEventMeta``/``ObservationRecord`` row
            is written and ``pre_fields_hook`` is never called, regardless of whether the
            caller passed one.
        pre_fields_hook: optional per-record hook called between capturing ``before`` and
            building ``fields`` (see above).

    Returns:
        dict[str, Any]: ``{'counters': {facility_name: {counter_key: int, ...}, ...},
            'rows': [{'observation_id': str, 'status': str, 'stage': str, 'action': str}, ...]}``.
            ``rows`` is in the same primary-key order the sweep iterated. The counter keys
            are ``SWEEP_COUNTER_KEYS``.
    """
    counters: dict[str, dict[str, int]] = {}
    rows: list[dict[str, Any]] = []
    for record in records.select_related('target').order_by('pk'):
        facility_name = record.facility
        facility_counters = counters.setdefault(facility_name, _new_sweep_counters())
        try:
            facility = facility_for(record)
            url = event_url(record, facility)
            # Deliberately stale on purpose: this is the pre-sweep instance, held in memory
            # so a receiver's write later in this same iteration cannot silently refresh it
            # out from under the comparison -- see the docstring above.
            before = CalendarEvent.objects.filter(url=url).first()

            if not dry_run and pre_fields_hook is not None:
                increment = pre_fields_hook(record, facility)
                if increment:
                    for key, value in increment.items():
                        facility_counters[key] += value

            if stage_for(record, facility) == 'cancelled-unplaced':
                _count_cancelled_unplaced(record, facility, facility_counters, rows, dry_run=dry_run)
                continue

            try:
                fields, stage = event_fields_for(record, facility)
            except Exception as exc:  # noqa: BLE001 -- a bad row must never end the sweep
                logger.warning(
                    'unprojectable observation_id=%r: %s: %s', record.observation_id, type(exc).__name__, exc
                )
                facility_counters['unprojectable'] += 1
                rows.append(
                    {
                        'observation_id': record.observation_id,
                        'status': record.status,
                        'stage': type(exc).__name__,
                        'action': 'unprojectable',
                    }
                )
                continue

            action = preview_calendar_event_action(before, fields)
            if dry_run:
                # The one write failure a dry run CAN see without writing: if more than one
                # existing CalendarEvent already shares this url, the real run's
                # get_or_create() is guaranteed to raise MultipleObjectsReturned. Detecting
                # this here keeps the preview from reporting a successful action for a
                # record the real sweep is certain to refuse.
                if CalendarEvent.objects.filter(url=url).count() > 1:
                    facility_counters['unprojectable'] += 1
                    rows.append(
                        {
                            'observation_id': record.observation_id,
                            'status': record.status,
                            'stage': 'MultipleObjectsReturned',
                            'action': 'unprojectable',
                        }
                    )
                    continue
                facility_counters[action] += 1
                rows.append(
                    {
                        'observation_id': record.observation_id,
                        'status': record.status,
                        'stage': stage,
                        'action': action,
                    }
                )
                continue

            # A no-op write when pre_fields_hook's own save already triggered the
            # post_save receiver's own project_record() call for this record; the
            # guarantee that this call provides is for a record whose receiver path
            # was skipped (raw=True saves, receiver disconnected around a fixture, etc).
            real_action, real_stage = project_record(record)
            if real_action == 'unprojectable':
                # The write itself failed -- count and report what actually happened,
                # not what the preview predicted. See the docstring's counting rule.
                logger.warning('sweep write failed for observation_id=%r: %s', record.observation_id, real_stage)
                facility_counters['unprojectable'] += 1
                rows.append(
                    {
                        'observation_id': record.observation_id,
                        'status': record.status,
                        'stage': real_stage,
                        'action': 'unprojectable',
                    }
                )
                continue
            facility_counters[action] += 1
            rows.append(
                {'observation_id': record.observation_id, 'status': record.status, 'stage': stage, 'action': action}
            )
        except Exception as exc:  # noqa: BLE001 -- one bad row must never end the whole sweep
            logger.warning(
                'project_queryset failed for observation_id=%r: %s', record.observation_id, type(exc).__name__
            )
            facility_counters['unprojectable'] += 1
            rows.append(
                {
                    'observation_id': record.observation_id,
                    'status': record.status,
                    'stage': type(exc).__name__,
                    'action': 'unprojectable',
                }
            )
    return {'counters': counters, 'rows': rows}


def receiver_on_record_save(sender: Any, instance: ObservationRecord, created: bool, raw: bool, **kwargs: Any) -> None:
    """post_save receiver (TRIG-01): projects a record's event with no operator command.

    Returns immediately for a fixture load (``raw=True``). TRIG-02 says this receiver runs
    inline in the caller's own transaction, so a database error from ``project_record()``
    must never leave that transaction unusable for every later query. ``project_record()``
    protects against exactly that itself (its own ``transaction.atomic()`` savepoint,
    documented on that function) -- this receiver's ``try`` below is a second, outer layer
    of defence in case a future change to ``project_record()`` ever lets something
    non-database (e.g. a signal-handler bug) escape it. Logged at debug level, not warning,
    since this fires on every ObservationRecord save in production.

    Base projection (facility-scoped: LCO/SOAR only, D-16 -- Gemini records stay with the
    submission-echo command) runs FIRST, so the record's own facility-url-keyed event
    exists (or is re-keyed) before the linked-run step below ever looks for it.

    NF-04 (35-REVIEW.md): WR-01's original fix ran the linked-run step BEFORE base
    projection so it stayed facility-independent even when the base guard would have
    returned early -- but on the save that FIRST CREATES a record's own event,
    ``project_allocation()``'s attribution bridge
    (``_sync_observation_attribution()``) looks that event up by url and adopts it into
    the run; running the bridge before the event exists made the lookup return ``None``
    and silently skip the adoption, leaving the event that took over a retired night with
    no campaign attribution until a LATER save or sweep repaired it. Running base
    projection first closes that gap while preserving WR-01's actual point: the early
    ``return`` below only ever short-circuits the D-11 step for a raw fixture load, never
    for a facility the base projection itself does not (yet) handle -- because the D-11
    step below only depends on ``instance.campaign_run_links``, never on ``action``/
    ``stage``, its own facility-independence (WR-01) is unchanged by this reordering.

    D-11's linked-run re-project step is facility-independent: iterate the record's
    ``campaign_run_links`` and re-project every linked ``CampaignRun``
    (``allocation_projector.reproject_allocation_if_dispatched()``) -- so a record moving
    from queued to placed retires its allocation night on its own save, with no sweep, for
    ANY facility a run can be linked to (not only LCO/SOAR, the base projection's own
    ``PROJECTED_FACILITIES`` scope -- ``retired_nights()`` applies no facility filter at
    all, so the trigger must not disagree with the projector about which records matter).
    This step issues no network call of its own (the allocation projector never contacts a
    facility), and reaches ``sun_event()`` only when a night is actually being minted or
    re-minted -- the uncommon case, since the common transition here retires a night, which
    is a delete. Each linked run gets its OWN ``try``/``except`` (WR-02, 35-REVIEW.md: one
    bad run must never skip every later one), naming the run in the log -- deliberately
    separate from the base-projection block above: a failure to re-project a linked
    allocation must never mask or discard the base projection's own result, and neither
    failure may abort the caller's save.

    F-34-1 (34-VERIFICATION.md, 2026-09-15): the ``campaign_run_links`` lookup itself --
    evaluated as the ``for`` loop's own iterable, before any per-link ``try`` -- had no
    guard of its own. A DB error there (reproduced live: a schema mismatch from an
    unapplied migration) escaped this receiver and propagated out of the caller's
    ``ObservationRecord.save()``, breaking TRIG-02's guarantee. The lookup is now resolved
    into a plain list inside its own ``try`` first, matching the same never-abort-the-save
    contract every other step in this receiver already honors.

    Args:
        sender: the model class Django's signal framework passes (ObservationRecord).
        instance: the ObservationRecord that was just saved.
        created: True if this save created a new row.
        raw: True if this save came from a fixture load (``loaddata``).
        **kwargs: the remaining signal kwargs (``using``, ``update_fields``), unused.
    """
    if raw:
        return

    action = stage = None
    if instance.facility in PROJECTED_FACILITIES:
        try:
            action, stage = project_record(instance)
        except Exception as exc:  # noqa: BLE001 -- TRIG-02: never abort the caller's save
            logger.warning(
                'receiver_on_record_save failed for observation_id=%r: %s',
                instance.observation_id,
                type(exc).__name__,
            )

    from solsys_code.allocation_projector import reproject_allocation_if_dispatched

    try:
        links = list(instance.campaign_run_links.select_related('run'))
    except Exception as exc:  # noqa: BLE001 -- F-34-1/TRIG-02: a query fault here must
        # never abort the caller's save, same guarantee project_record() gets above.
        # Nothing to iterate if the lookup itself failed -- a later save or sweep
        # re-attempts it.
        logger.warning(
            'linked-run lookup failed for observation_id=%r: %s',
            instance.observation_id,
            type(exc).__name__,
        )
        links = []

    for link in links:
        if link.run is None:
            continue
        try:
            # WR-09 (37.1-REVIEW.md): the re-projection gets its own savepoint, as in the two
            # allocation_projector receivers (CR-01). A failed ORM write inside it would
            # otherwise mark the CALLER's atomic block for rollback (``needs_rollback``) --
            # silently discarding the record's own save, and making every later link's
            # re-projection raise ``TransactionManagementError`` -- even though the
            # ``except`` below swallows the exception.
            with transaction.atomic():
                reproject_allocation_if_dispatched(link.run)
        except Exception as exc:  # noqa: BLE001 -- a linked-run re-project fault must never
            # mask the base projection above, or abort the caller's save (D-11).
            logger.warning(
                'linked-run re-project failed for run pk=%s (observation_id=%r): %s',
                link.run_id,
                instance.observation_id,
                type(exc).__name__,
            )

    if action is not None:
        logger.debug(
            'post_save projected observation_id=%r created=%s -> %s (%s)',
            instance.observation_id,
            created,
            action,
            stage,
        )


def receiver_on_group_membership_changed(
    sender: Any, instance: Any, action: str, reverse: bool, pk_set: set[int] | None, **kwargs: Any
) -> None:
    """m2m_changed receiver (D-15): re-projects only the records named in the signal.

    Closes the gap a plain ``post_save`` receiver never sees: ``backfill_lco_observations``
    (and any other caller) adds group membership via ``group.observation_records.add(...)``
    *after* each record's own save, so a record's group link would otherwise never reach its
    event until the next sweep.

    ``project_record()`` protects against a database error escaping into the caller's own
    transaction itself (its own ``transaction.atomic()`` savepoint, documented on that
    function); the ``try`` around each call below is the same second, outer layer of
    defence ``receiver_on_record_save()`` carries, in case a future change to
    ``project_record()`` ever lets something non-database escape it. When
    ``project_record()`` instead reports its own failure through its return value (the
    ``'unprojectable'`` action -- its normal, never-raises way of reporting a write
    failure), that is logged here with its own message naming the membership change as the
    trigger, on top of ``project_record()``'s own generic warning -- unlike
    ``receiver_on_record_save()``, which only logs this outcome at debug level, since a
    failed re-projection triggered by someone else's membership edit is the one context
    here where an operator reading warning-level logs has something concrete to act on.

    Args:
        sender: the through model for ``ObservationGroup.observation_records``.
        instance: the ``ObservationGroup`` (forward direction, ``reverse=False``) or the
            ``ObservationRecord`` (reverse direction, ``reverse=True``) whose membership
            changed.
        action: one of Django's m2m_changed actions; only 'post_add'/'post_remove'/
            'post_clear' are handled, everything else returns immediately.
        reverse: True when the change was made from the ``ObservationRecord`` side (e.g.
            ``record.observationgroup_set.add(group)``).
        pk_set: the set of pks added/removed (forward direction), or the set of group pks
            (reverse direction); None for a 'post_clear'.
        **kwargs: the remaining signal kwargs (``using``, ``model``), unused.
    """
    if action not in ('post_add', 'post_remove', 'post_clear'):
        return
    if reverse:
        # instance is the ObservationRecord itself -- re-project it alone, regardless of
        # which action fired (post_add/post_remove/post_clear all mean "this record's own
        # group membership changed").
        record_pks: list[int] = [instance.pk]
    elif action == 'post_clear':
        # WR-08: re-derive the cleared members from the companion rows' own (now-stale)
        # observation_group FK, rather than capturing them on 'pre_clear' into a module
        # global keyed by (sender, group pk). CalendarEventMeta.observation_group is
        # written only by write_event_meta() at projection time, so any row still pointing
        # at this just-cleared group is exactly a record whose membership changed and needs
        # re-projecting. This reads current DB state instead of an in-memory snapshot, so
        # there is nothing to leak if a failure occurs between two separate signals, and no
        # shared mutable state for two concurrent .clear() calls on different groups (or
        # the same group, from different threads) to stomp on.
        record_pks = list(
            CalendarEventMeta.objects.filter(observation_group_id=instance.pk)
            .exclude(observation_record_id=None)
            .values_list('observation_record_id', flat=True)
        )
    else:
        record_pks = list(pk_set or [])

    for record in ObservationRecord.objects.filter(pk__in=record_pks):
        if record.facility not in PROJECTED_FACILITIES:
            continue
        # project_record() already protects itself (its own transaction.atomic() savepoint,
        # documented on that function); this try is the same second, outer layer of defence
        # receiver_on_record_save() carries, in case a future change to project_record() ever
        # lets something non-database escape it -- not live error handling on its own.
        try:
            # Named record_action, not action, so it can never be mistaken for (or shadow)
            # this function's own `action` parameter -- Django's m2m signal action string
            # ('post_add'/'post_remove'/'post_clear') -- which is a completely different
            # value already consumed above.
            record_action, stage = project_record(record)
        except Exception as exc:  # noqa: BLE001 -- never break the caller's membership change
            logger.warning(
                'receiver_on_group_membership_changed failed for observation_id=%r: %s',
                record.observation_id,
                type(exc).__name__,
            )
            continue
        if record_action == 'unprojectable':
            # project_record() never raises for this outcome -- it reports failure through
            # its return value instead (see that function's own docstring), so this is the
            # normal path for a write failure here, not the except above. Logged with its
            # own message (rather than relying on project_record()'s own generic warning)
            # so the log makes clear the failure surfaced during a group membership change,
            # the one context in which re-projection is triggered by something other than
            # the record's own save.
            logger.warning(
                'group membership change left observation_id=%r unprojectable: %s',
                record.observation_id,
                stage,
            )


def receiver_on_record_delete(sender: Any, instance: ObservationRecord, **kwargs: Any) -> None:
    """pre_delete receiver (D-14): deletes the record's own projector-owned event.

    ``pre_delete``, not ``post_delete``, because ``CalendarEventMeta.observation_record``'s
    ``on_delete=SET_NULL`` clears the reverse one-to-one link before ``post_delete`` fires --
    by then the companion row could no longer be found through the record at all. Deletes
    ``meta.event`` only when its ``url`` is this record's own facility observation URL, so an
    event a staff member has since re-attributed elsewhere (or any event outside this
    module's namespace) is never destroyed. Deleting the event cascades to its
    ``CalendarEventMeta`` companion row via that row's own ``on_delete=CASCADE``.

    The whole body is wrapped in one try/except so a projector problem here can never block
    an operator deleting an observation record (TRIG-02).

    Args:
        sender: the model class Django's signal framework passes (ObservationRecord).
        instance: the ObservationRecord about to be deleted.
        **kwargs: the remaining signal kwargs (``using``), unused.
    """
    if instance.facility not in PROJECTED_FACILITIES:
        return
    try:
        meta = instance.calendar_event_meta
        facility = facility_for(instance)
        if meta.event.url == event_url(instance, facility):
            meta.event.delete()
    except ObjectDoesNotExist:
        return
    except Exception as exc:  # noqa: BLE001 -- TRIG-02: never block an operator's delete
        logger.warning(
            'receiver_on_record_delete failed for observation_id=%r: %s', instance.observation_id, type(exc).__name__
        )
