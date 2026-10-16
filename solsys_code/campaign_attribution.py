"""Matcher for Phase 28's operator-assisted attribution worklist (28-CONTEXT.md D-01..D-15).

D-11 contract: the campaign/target boundary is the ONLY hard gate on whether a (orphan, run)
pair is even scored -- telescope match, date overlap and instrument-string similarity are all
weighted contributors to a single pure sum, and none of them can disqualify a pair on its own.

A peer of ``campaign_gap.py``/``campaign_utils.py``, never a private helper inside
``campaign_views.py``, and deliberately not the reconciliation module name the milestone
reserves for Phase 29. This module must never import the request-handling view layer or the
heavy ephemeris-computation module (a ~1.6 GB SPICE kernel download at module load).
"""

import difflib
import logging
import re
from dataclasses import dataclass
from datetime import date as date_cls
from datetime import datetime

from django.core.exceptions import ObjectDoesNotExist
from django.db.models import Q
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord

from solsys_code.calendar_utils import (
    SITE_TELESCOPE_MAP,
    aperture_class_from_telescope_code,
    derive_telescope_class,
    extract_instrument,
    record_time_window,
)
from solsys_code.models import (
    CalendarEventDismissal,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
)
from solsys_code.observation_projector import (
    PROJECTED_FACILITIES,
    facility_for_or_none,
    stage_for,
    telescope_token,
)
from solsys_code.telescope_runs import SITES as CLASSICAL_TELESCOPE_SITES

logger = logging.getLogger(__name__)

# --- Alias table: Observatory.obscode (MPC vocabulary) <-> LCO 3-letter site code ---------
#
# D-11's telescope-match signal needs a bridge between Observatory.obscode (e.g. 'E10') and
# the LCO 3-letter site codes calendar_utils.SITE_TELESCOPE_MAP uses (e.g. 'coj'). No
# existing code bridges these two vocabularies (RESEARCH.md Pattern 2) -- this table IS that
# bridge, seeded only from entries verified against a real source, mirroring
# observer_codes.HORIZONS_OBSERVER_TO_OBSCODE's extension-rule discipline: verify against the
# live Observatory table or the MPC Obscodes API before adding a row, never infer a mapping
# from the site name alone. A missing entry degrades the telescope signal to
# TELESCOPE_MATCH_INDETERMINATE, never to TELESCOPE_MATCH_NONE (see telescope_match_score) --
# an unverified site costs score precision, not correctness.
#
# Verified 2026-08-01 against RESEARCH.md's live-DB query (CampaignRun pk=1's resolved
# site): Observatory(obscode='E10', short_name='Siding Spring-Faulkes Telescope South') is
# the real, already-resolved site for the 'coj' (Siding Spring) LCO site code.
#
# This table is keyed on a SITE code, which only gives a correct answer for a site that
# hosts exactly one telescope. 'coj' is kept here on that basis, matching the RESEARCH.md
# verification above. It must never be extended to a site that hosts more than one aperture
# (SITE_TELESCOPE_MAP records that directly -- a site with more than one entry there is
# multi-telescope) -- 'ogg' (FTN 2m0 + OGG-0m4) and the four still-unseeded codes below are
# exactly that case, which is why they are not here.
#
# The other five LCO/SOAR site codes ('ogg', 'elp', 'lsc', 'cpt', 'tfn') stay deliberately
# NOT added here: this worktree's local dev database is empty (a fresh checkout -- no
# Observatory rows exist to verify against), and the public MPC bulk Obscodes API returns
# MULTIPLE obscodes per LCO site (e.g. Cerro Tololo/'lsc' alone has W85/W86/W87/W89/I02/807
# -- one per physical dome/instrument, not one per site), so there is no way to pick "the"
# canonical obscode for a whole LCO site from that bulk list alone -- it must be read off
# whichever specific Observatory row this codebase's CampaignRun.site actually resolves to
# for that site, which requires the live application database. Leaving these five unseeded
# is this table's own extension rule working as designed, not an oversight -- see
# 28-02-SUMMARY.md for the original verification record on the first four; 'ogg' joined this
# list rather than being seeded here specifically because a site-keyed entry cannot
# distinguish its two telescopes (see OBSERVED_TELESCOPE_OBSCODES below for how 'ogg's one
# unambiguous telescope, FTN, is still scored).
#
# 41.1-17 (FIX-12): attribution no longer reads this table -- telescope_match_score() step 2 keys
# on LCO_SITE_CLASS_OBSCODES below. It is kept, unchanged, only for gap-analysis rung 1
# (campaign_gap.observation_site_obscode()), its only reader (proposal allocation reads
# LCO_SITE_CLASS_OBSCODES since 41.1-18). 'coj' -> 'E10'
# names the FTS 2m0, so a COJ 1m0 observation still resolves to E10 there: a known approximation,
# the gap-analysis half of SEED-261007-j63, left for the next change to gap-analysis site
# resolution (Phase 42's GAPB-01 is the expected trigger). Do not add a site here.
LCO_SITE_CODE_TO_OBSCODE: dict[str, str] = {
    'coj': 'E10',
}

# 34-02 Task 3's D-07 telescope-label rename retired the SITECODE-CLASS form for the three
# telescopes each the sole 2m0/4m0 aperture at its site (SITE_TELESCOPE_MAP's ('ogg','2m0'),
# ('sor','4m0') and the equivalent 'coj' 2m0 entry are now 'FTN'/'SOAR'/'FTS'), so those
# labels carry no 3-letter site-code prefix a plain string-split can recover. This table
# bridges them straight to an obscode -- LABEL-keyed, not site-keyed, which is what makes it
# safe for 'ogg' and 'sor' even though LCO_SITE_CODE_TO_OBSCODE above cannot host 'ogg': a
# label like 'FTN' names exactly one physical telescope, so it can never be confused with
# 'OGG-0m4', the site's other aperture, the way a bare site code 'ogg' would be. Verified
# against this codebase's own already-committed, independently-sourced Observatory fixtures:
# 'F65' for FTN (Faulkes Telescope North, Haleakala) appears across
# test_import_campaign_csv.py/test_canonical_record_migration.py/test_campaign_approval.py/
# test_reconcile_campaign_runs.py; 'I33' for SOAR (Cerro Pachon) appears in
# test_campaign_gap.py; 'E10' for FTS matches the 'coj' entry above (RESEARCH.md) -- none
# inferred from the telescope name alone. 41.1-17: FTN's and FTS's obscodes also sit in
# LCO_SITE_CLASS_OBSCODES below at their pairs ('ogg','2m0') and ('coj','2m0'); TestLcoTelescopeTable
# pins that, so the two tables cannot drift apart.
OBSERVED_TELESCOPE_OBSCODES: dict[str, str] = {'FTN': 'F65', 'FTS': 'E10', 'SOAR': 'I33'}

# 41.1-17 (FIX-12): the (site, aperture class) telescope sets the attribution site tier keys on.
# One entry per LCO (site, class) pair: the set of that pair's MPC obscodes. LCO_SITE_CODE_TO_OBSCODE
# above keys one obscode per SITE and so cannot hold a site with more than one telescope, which is
# every LCO site; this table is the seed's own form (SEED-261007-j63).
#
# What is verified, and by whom: MPC confirms each obscode exists, with the name and longitude
# recorded in .planning/phases/41.1-triage-fixes/41.1-LCO-TELESCOPES.md. Which site and aperture
# class each obscode belongs to is the developer's own confirmation (the 2026-10-14 review, re-confirmed
# at 41.1-17's blocking checkpoint, `decided_at:` in that note). Nothing is inferred from an MPC name.
#
# An obscode not listed costs precision, not correctness: a run at an unlisted obscode falls back to
# the aperture comparison (telescope_match_score step 2), never to a mismatch. A pair enters only with
# the developer's complete list for it. No 0m4 pair is listed: a 0m4 pair is added when a watched
# proposal holds 0m4 time or the first '*-0m4' token appears, with the developer confirming its list.
LCO_SITE_CLASS_OBSCODES: dict[tuple[str, str], frozenset[str]] = {
    ('coj', '1m0'): frozenset({'Q63', 'Q64'}),  # Siding Spring-LCO A, B
    ('lsc', '1m0'): frozenset({'W85', 'W86', 'W87'}),  # Cerro Tololo-LCO A, B, C
    ('cpt', '1m0'): frozenset({'K91', 'K92', 'K93'}),  # Sutherland-LCO A, B, C
    ('tfn', '1m0'): frozenset({'Z31', 'Z24'}),  # Tenerife Observatory-LCO A, B
    ('elp', '1m0'): frozenset({'V37', 'V39'}),  # McDonald Observatory-LCO ELP, ELP B
    ('coj', '2m0'): frozenset({'E10'}),  # Siding Spring-Faulkes Telescope South (FTS)
    ('ogg', '2m0'): frozenset({'F65'}),  # Haleakala-Faulkes Telescope North (FTN)
}

# Derived from LCO_SITE_CLASS_OBSCODES when the module loads, never hand-listed: obscode -> the (site,
# class) pair it is listed under. An obscode belongs to exactly one set (TestLcoTelescopeTable pins it).
LCO_OBSCODE_SITE_CLASS: dict[str, tuple[str, str]] = {
    obscode: pair for pair, obscodes in LCO_SITE_CLASS_OBSCODES.items() for obscode in obscodes
}

# --- Weights, band cut-points, evidence-tier constants (Claude's Discretion, 28-CONTEXT.md) -

WEIGHT_DATE_OVERLAP = 0.40
WEIGHT_INSTRUMENT_SIMILARITY = 0.35
WEIGHT_TELESCOPE_MATCH = 0.25

TELESCOPE_MATCH_SITE = 1.0
# Expressed as a fraction, not the literal decimal, purely so this constant's value is never
# mistaken by a text search for a reuse of campaign_utils.py's unrelated difflib fuzzy-match
# cutoff (Pitfall 1's own concern, applied to this file) -- the two values coincide by
# accident, not by design; TELESCOPE_MATCH_APERTURE_ONLY has nothing to do with difflib.
TELESCOPE_MATCH_APERTURE_ONLY = 3 / 5
TELESCOPE_MATCH_INDETERMINATE = 0.3
TELESCOPE_MATCH_NONE = 0.0

BAND_HIGH = 'high'
BAND_MEDIUM = 'medium'
BAND_LOW = 'low'

# D-09: the High band is what gates checkbox-eligible multi-select confirmation, so this
# cut-point is a correctness decision, not a display preference (CONTEXT.md). At these
# weights, a perfect date overlap plus a perfect telescope match alone is only
# 0.40 + 0.25 = 0.65 -- BELOW this cut-point -- so High needs instrument similarity of at least
# (0.75 - 0.65) / 0.35 = 0.286. That bar is low: the SCICAM family word alone
# (``INSTRUMENT_FAMILY_ONLY_SIMILARITY``, 0.5) gives 0.825, and even the spelling overlap of two different
# model names (SOPHIA against SINISTRO, 2/7) gives exactly 0.75. WR-07 option (b) (developer decision
# 2026-10-15): the gate (``AttributionCandidate.checkbox_eligible``, read by ``_sole_high_candidate_pk()``),
# not the band, keeps a different camera out of the bulk-confirm checkbox. These worked numbers are
# recorded here so a future retune has to confront them, not silently drift past them.
# WR-02: a full date overlap (0.40) plus a matching instrument (0.35) reach exactly this 0.75 even when the
# telescope fact is a site mismatch; that case is kept out of the bulk-confirm checkbox by the same gate
# (``_sole_high_candidate_pk()``), not by moving the band.
HIGH_BAND_MIN = 0.75
MEDIUM_BAND_MIN = 0.50

MAX_CANDIDATES_PER_ORPHAN = 5

# 27-REVIEW IN-02 / D-01: the one approval state that disqualifies a CampaignRun from
# attribution eligibility entirely. D-01's boundary is deliberate and narrow -- only
# REJECTED is ineligible; APPROVED and PENDING_REVIEW both stay eligible, because an orphan
# matching a still-pending web submission is useful evidence that the submission is genuine.
# Referenced through the enum class (never a bare string) per this module's enum-reference
# convention; one constant, two call sites (_eligible_runs_for_event/_eligible_runs_for_record)
# per D-03's anti-drift rationale -- do not inline the status at each gate.
_ATTRIBUTION_INELIGIBLE_APPROVAL_STATUSES = frozenset({CampaignRun.ApprovalStatus.REJECTED})

# Aperture-class tokens belong to the telescope signal, not the instrument signal -- dropped
# before instrument_similarity()'s token comparison so e.g. '2m0' never inflates a match.
_APERTURE_TOKEN_MARKERS = frozenset({'2m0', '1m0', '0m4', '4m0'})
_TOKEN_SPLIT_RE = re.compile(r'[/\-_\s]+')

# LCO names every imager "<class>-SCICAM-<model>" (1M0-SCICAM-SINISTRO, 0M4-SCICAM-QHY600, 2M0-SCICAM-MUSCAT), so
# the shared family word says little: it is partial evidence, and the model name after it is what tells two
# instruments apart (developer statement, 2026-10-15; round-3 review WR-02). Only 'scicam' is a family word --
# 'nres', 'floyds', 'muscat' and 'spectral' are model names here.
_INSTRUMENT_FAMILY_TOKENS = frozenset({'scicam'})
INSTRUMENT_FAMILY_ONLY_SIMILARITY = 0.5

# The set of LCO 3-letter site codes this codebase actually knows about, derived from
# SITE_TELESCOPE_MAP's own keys rather than duplicated as a literal -- so a future new site
# added there is automatically recognised here too.
_LCO_SITE_CODES: frozenset[str] = frozenset(site for site, _aperture in SITE_TELESCOPE_MAP)


def instrument_similarity(left: str, right: str) -> float:
    """Tokenised instrument-string similarity, 0.0..1.0 (D-11, RESEARCH.md Pitfall 1).

    Never raises; returns 0.0 if either side is blank. Deliberately does NOT use difflib's
    best-N-picks-over-a-cutoff API and does NOT reuse the fuzzy-match cutoff
    ``campaign_utils.fuzzy_match_candidates()`` uses -- that API is tuned for site-name
    search, and RESEARCH.md measured the whole-string ratio for the real strings
    ``'FTS/MuSCAT4'`` vs ``'2M0-SCICAM-MUSCAT'`` at 0.500, BELOW that cutoff.

    Instead: case-fold both strings, split each on ``/``, ``-``, ``_`` and whitespace into
    tokens, drop tokens that are pure aperture-class markers (belong to the telescope signal,
    not this one), then return the maximum of (a) ``difflib.SequenceMatcher`` ratio on the
    case-folded whole strings and (b) the best ``SequenceMatcher`` ratio over every remaining
    token pair. On the measured real strings this recovers ~0.923 from the
    ``'muscat4'``/``'muscat'`` token pair (Pitfall 1's second measured number) -- comfortably
    above this function's own 0.85 minimum for the criterion-5 case.

    LCO's instrument-family word (``_INSTRUMENT_FAMILY_TOKENS``: ``SCICAM``) is only partial
    evidence, because every LCO imager carries it (``1M0-SCICAM-SINISTRO``, ``0M4-SCICAM-QHY600``)
    and the model name after it is what tells two instruments apart (developer statement,
    2026-10-15). When either string holds a family word, the family words are set aside and
    the result is the larger of (a) the model evidence -- the best model-token-pair ratio, or the
    ratio of the two space-joined model-token strings in either argument order, 0.0 when a side
    has no model token -- and (b) ``INSTRUMENT_FAMILY_ONLY_SIMILARITY`` (0.5) when both sides carry
    the same family word. So the same model is 1.0 (``1M0-SCICAM-SINISTRO`` vs ``SINISTRO``); a model
    name with no close spelling to the other side's scores the family-only 0.5 (``0M4-SCICAM-QHY600`` vs
    ``0M4-SCICAM-SBIG``, ``1M0-SCICAM-SINISTRO`` vs ``1M0-SCICAM-SOPHIA``, or against
    ``1M0-SCICAM-SINISTRO`` across classes); similar model names are still compared by spelling
    (``2M0-SCICAM-MUSCAT3`` vs ``2M0-SCICAM-MUSCAT4`` is 0.857); and a family word on one side only adds
    nothing. Strings with no family word take the path above unchanged.

    Args:
        left: one instrument/telescope-instrument string (e.g. a CalendarEvent's
            ``instrument`` field, or an ObservationRecord's extracted ``instrument_type``).
        right: the other instrument/telescope-instrument string (typically
            ``CampaignRun.telescope_instrument``).

    Returns:
        float: 0.0..1.0. Never raises.
    """
    left = (left or '').strip()
    right = (right or '').strip()
    if not left or not right:
        return 0.0

    left_normalised = left.casefold()
    right_normalised = right.casefold()

    left_tokens = [t for t in _TOKEN_SPLIT_RE.split(left_normalised) if t and t not in _APERTURE_TOKEN_MARKERS]
    right_tokens = [t for t in _TOKEN_SPLIT_RE.split(right_normalised) if t and t not in _APERTURE_TOKEN_MARKERS]

    left_family = {t for t in left_tokens if t in _INSTRUMENT_FAMILY_TOKENS}
    right_family = {t for t in right_tokens if t in _INSTRUMENT_FAMILY_TOKENS}

    if not left_family and not right_family:
        whole_ratio = difflib.SequenceMatcher(None, left_normalised, right_normalised).ratio()
        best_token_ratio = 0.0
        for lt in left_tokens:
            for rt in right_tokens:
                ratio = difflib.SequenceMatcher(None, lt, rt).ratio()
                if ratio > best_token_ratio:
                    best_token_ratio = ratio
        return max(whole_ratio, best_token_ratio)

    left_models = [t for t in left_tokens if t not in _INSTRUMENT_FAMILY_TOKENS]
    right_models = [t for t in right_tokens if t not in _INSTRUMENT_FAMILY_TOKENS]
    model_evidence = 0.0
    if left_models and right_models:
        for lt in left_models:
            for rt in right_models:
                model_evidence = max(model_evidence, difflib.SequenceMatcher(None, lt, rt).ratio())
        left_joined = ' '.join(left_models)
        right_joined = ' '.join(right_models)
        # SequenceMatcher is not symmetric on joined strings, so both orders are taken.
        model_evidence = max(
            model_evidence,
            difflib.SequenceMatcher(None, left_joined, right_joined).ratio(),
            difflib.SequenceMatcher(None, right_joined, left_joined).ratio(),
        )
    family_evidence = INSTRUMENT_FAMILY_ONLY_SIMILARITY if left_family & right_family else 0.0
    return max(model_evidence, family_evidence)


def _as_date(value: date_cls | datetime | None) -> date_cls | None:
    """Coerce a date-or-datetime-or-None value to a plain date. Never raises.

    Args:
        value: a ``date``, a ``datetime`` (converted via ``.date()``), or ``None``.

    Returns:
        date | None: the coerced date, or None.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def date_overlap_score(
    orphan_start: date_cls | datetime | None,
    orphan_end: date_cls | datetime | None,
    run_start: date_cls | datetime | None,
    run_end: date_cls | datetime | None,
) -> float:
    """Fraction of the orphan's inclusive day span that falls inside the run's window (D-11).

    Accepts dates or datetimes (datetimes are converted via ``.date()``). Returns 1.0 when the
    orphan is entirely inside the run window, 0.0 when there is no overlap at all. Returns 0.0
    -- with an evidence string explaining why, produced by the caller -- when the run's window
    is unresolved (``window_start``/``window_end`` both NULL, the TBD case) or when the orphan
    has no derivable window. This resolves CONTEXT.md's open discretion point on TBD windows:
    an unresolved window is an ABSENCE of evidence scored as zero contribution, never a
    disqualification (D-11) -- a TBD run can still be offered and confirmed on its other two
    signals.

    Args:
        orphan_start: the orphan's window start (date or datetime), or None if unresolved.
        orphan_end: the orphan's window end, or None.
        run_start: the candidate run's ``window_start``, or None if TBD.
        run_end: the candidate run's ``window_end``, or None if TBD.

    Returns:
        float: 0.0..1.0. Never raises.
    """
    orphan_start = _as_date(orphan_start)
    orphan_end = _as_date(orphan_end)
    run_start = _as_date(run_start)
    run_end = _as_date(run_end)

    if orphan_start is None or orphan_end is None or orphan_end < orphan_start:
        return 0.0
    if run_start is None or run_end is None or run_end < run_start:
        return 0.0

    overlap_start = max(orphan_start, run_start)
    overlap_end = min(orphan_end, run_end)
    if overlap_end < overlap_start:
        return 0.0

    total_days = (orphan_end - orphan_start).days + 1
    overlap_days = (overlap_end - overlap_start).days + 1
    return overlap_days / total_days


def _extract_lco_site_code(telescope_code: str | None) -> str | None:
    """Leading 3-letter LCO site-code token from a resolved telescope label (e.g. 'COJ-2m0').

    Only recognises the SITECODE-CLASS form (a 3-letter site code, '-', then an aperture
    class, e.g. 'COJ-1m0'). The three renamed observed-telescope labels ('FTN'/'FTS'/'SOAR')
    carry no such prefix, so this function returns None for them -- ``telescope_match_score()``
    resolves those three labels itself, directly and before this function is ever called for
    them, via the LABEL-keyed ``OBSERVED_TELESCOPE_OBSCODES`` table (a site-keyed lookup
    through this function would be wrong for a multi-telescope site like 'ogg'; see that
    table's own comment). A caller genuinely needing one of those three labels' classical
    3-letter site code should read it directly off
    ``calendar_utils.OBSERVED_TELESCOPE_SITE_CODES`` instead of calling this function.

    Args:
        telescope_code: the orphan's telescope string (e.g. ``CalendarEvent.telescope``).

    Returns:
        str | None: the lowercased leading site-code token if it's a recognised LCO site (a
            key of ``SITE_TELESCOPE_MAP``), else None. Never raises.
    """
    if not telescope_code:
        return None
    stripped = telescope_code.strip()
    candidate = stripped.split('-', 1)[0].lower()
    return candidate if candidate in _LCO_SITE_CODES else None


def _lco_site_and_class(telescope_code: str | None) -> tuple[str, str] | None:
    """Lower-cased ``(site, aperture class)`` of a ``<SITE>-<class>`` LCO telescope token, else None.

    ``'LSC-1m0'`` gives ``('lsc', '1m0')`` (case-insensitive). The site must be a recognised LCO site
    code (``_extract_lco_site_code``) and the class one of ``0m4``/``1m0``/``2m0``/``4m0``, so
    ``'LCO-1m0'`` (not a site), ``'FTN'`` (no class) and ``'COJ-1m0-x'`` all return None. Never raises.

    Args:
        telescope_code: the orphan's telescope string (e.g. ``CalendarEvent.telescope``).

    Returns:
        tuple[str, str] | None: the (site, class) pair, or None when the token is not of that form.
    """
    site = _extract_lco_site_code(telescope_code)
    if site is None:
        return None
    _site_part, dash, aperture = (telescope_code or '').strip().partition('-')
    aperture = aperture.strip().lower()
    return (site, aperture) if dash and aperture in _APERTURE_TOKEN_MARKERS else None


def _aperture_class(code: str | None) -> str | None:
    """The aperture class a telescope or instrument code names, in any of three forms (IN-03).

    In order:

    1. a class-first code, through ``calendar_utils.aperture_class_from_telescope_code()``: ``'1m0a'``
       gives ``'1m0'``, and the uppercase instrument ``'2M0-SCICAM-MUSCAT'`` gives ``'2m0'``;
    2. an LCO ``<SITE>-<class>`` token, through ``_lco_site_and_class()``: ``'LSC-1m0'`` and ``'COJ-1m0'``
       give ``'1m0'``;
    3. an ``LCO-<class>`` token (the request token of an unrestricted queued request), split on its first
       hyphen: ``'LCO-1m0'`` gives ``'1m0'``.

    The codes this signal reads are uppercase in the real LCO data, so the first form lower-cases first.
    These name no class: ``'XYZ-1m0'`` (not an LCO site), ``'FTN'``, ``'FTS'``, ``'SOAR'`` and
    ``'COJ-1m0-x'``.

    Args:
        code: a telescope or instrument code string, or None.

    Returns:
        str | None: the aperture-class token, or None. Never raises.
    """
    if not code:
        return None
    class_first = aperture_class_from_telescope_code(code.lower())
    if class_first is not None:
        return class_first
    lco_pair = _lco_site_and_class(code)
    if lco_pair is not None:
        return lco_pair[1]
    prefix, dash, aperture = code.strip().partition('-')
    aperture = aperture.strip().lower()
    if dash and prefix.strip().lower() == 'lco' and aperture in _APERTURE_TOKEN_MARKERS:
        return aperture
    return None


def telescope_match_score(
    run: CampaignRun, telescope_code: str | None, instrument_code: str | None
) -> tuple[float, str]:
    """Telescope/site-match signal for one (orphan, run) pair, plus its evidence (D-11).

    Resolution order:

    1. The orphan's telescope string is one of the three D-07 (34-02 Task 3) observed-telescope
       labels (``'FTN'``, ``'FTS'``, ``'SOAR'``) and has a verified entry in
       ``OBSERVED_TELESCOPE_OBSCODES``, and ``run.site`` is set: ``TELESCOPE_MATCH_SITE`` on an
       obscode match, ``TELESCOPE_MATCH_NONE`` on a mismatch. This lookup is deliberately
       LABEL-keyed rather than site-keyed: each of these three labels names exactly one
       physical telescope, whereas the site it lives at (e.g. Haleakala, 'ogg') can host more
       than one -- see the table's own comment for why a site-keyed lookup cannot be used here.
    2. Otherwise, the orphan's telescope string is a ``<SITE>-<class>`` token (``'LSC-1m0'``,
       ``'COJ-2m0'``, case-insensitive) whose (site, class) pair is a key of
       ``LCO_SITE_CLASS_OBSCODES`` -- the developer-confirmed set of MPC obscodes of LCO's
       telescopes of that class at that site -- and ``run.site`` is set. A run whose obscode is in
       the pair's set gives ``TELESCOPE_MATCH_SITE``; a run whose obscode is listed under another
       pair (``LCO_OBSCODE_SITE_CLASS``) gives ``TELESCOPE_MATCH_NONE``; a run whose obscode the
       table does not list at all (a new LCO dome, a non-LCO site) continues to steps 3-5 with the
       step-2 clause prefixed to their evidence, so an unlisted telescope costs precision, never a
       wrong mismatch. A pair not in the table (``'COJ-0m4'``, ``'XYZ-1m0'``), ``'LCO-<class>'``
       and a run with no site continue to steps 3-5 with no prefix. A label already resolved at
       step 1 never reaches this step.
    3. Otherwise, the orphan's telescope string is itself a classical-run-file nickname (a key
       of ``telescope_runs.SITES``, e.g. ``'NTT'`` -- what a classically-scheduled
       ``CalendarEvent``'s ``telescope`` field literally carries, per
       ``load_telescope_runs.py``) and ``run.site`` is set: same two outcomes, comparing the
       classical-vocabulary-derived obscode against ``run.site.obscode``. Only telescope tokens
       with no observed-site entry (``'Magellan-Clay'``, ``'Magellan-Baade'``, ``'NTT'``) can
       still reach this step; the evidence string a classical-alias match produces also reads
       "orphan telescope '...' is a classical site alias for ..." rather than step 2's wording
       ("orphan LCO site code '...' (class) resolves to obscodes ...") -- same score, different
       operator-facing text.
    4. Otherwise compare aperture classes: the orphan's class is read from its telescope code -- a
       class-first code (``'1m0a'``), an LCO ``<SITE>-<class>`` token (``'LSC-1m0'``) or
       ``'LCO-<class>'`` -- and from its instrument code (which carries a leading aperture token in
       the real LCO data, ``'2M0-SCICAM-MUSCAT'``) only when the telescope code names no class
       (IN-03). It is compared against ``run.telescope_class`` or
       ``calendar_utils.derive_telescope_class(run.site_raw, run.telescope_instrument)``. Both
       derivable and equal gives ``TELESCOPE_MATCH_APERTURE_ONLY``; both derivable and
       different gives ``TELESCOPE_MATCH_NONE``.
    5. If an aperture class can't be resolved on both sides, ``TELESCOPE_MATCH_INDETERMINATE``
       -- explicitly NOT zero. A run whose site resolved (so ``telescope_class`` is blank by
       the D-06 rule in ``models.py``) and whose ``telescope_instrument`` carries no aperture
       token is exactly the real ``CampaignRun`` pk=1 case -- scoring "we cannot tell" the
       same as "these disagree" would penalise the phase's own reference case for missing
       data, not for genuine disagreement.

    Args:
        run: the candidate CampaignRun.
        telescope_code: the orphan's telescope string, or None.
        instrument_code: the orphan's instrument string, or None (the step-4 fallback).

    Returns:
        tuple[float, str]: (score, human-readable evidence string naming the actual
            comparison made). Never raises.

    ``_telescope_match()`` returns the same two values plus whether the result is a step-2 site
    mismatch, which the attribution queue's bulk-confirm gate reads (WR-02).
    """
    return _telescope_match(run, telescope_code, instrument_code)[:2]


def _telescope_match(
    run: CampaignRun, telescope_code: str | None, instrument_code: str | None
) -> tuple[float, str, bool]:
    """``telescope_match_score()``'s work, plus whether the result is a definite site-tier mismatch (WR-02).

    The third value is True only where step 2 returns ``TELESCOPE_MATCH_NONE``: the orphan's
    ``<SITE>-<class>`` token is in ``LCO_SITE_CLASS_OBSCODES`` and the run's site obscode is listed
    under another pair of ``LCO_OBSCODE_SITE_CLASS``. It is False for a step-2 SITE, the step-2
    fall-through for an unlisted obscode, a step-1 observed-label mismatch, a step-3 classical-alias
    mismatch, a step-4 aperture mismatch and an indeterminate result.

    Args:
        run: the candidate CampaignRun.
        telescope_code: the orphan's telescope string, or None.
        instrument_code: the orphan's instrument string, or None.

    Returns:
        tuple[float, str, bool]: (score, evidence string, site_mismatch). Never raises.
    """
    telescope_label = (telescope_code or '').strip().upper()
    observed_obscode = OBSERVED_TELESCOPE_OBSCODES.get(telescope_label)
    if observed_obscode is not None and run.site_id is not None:
        run_obscode = run.site.obscode
        if observed_obscode == run_obscode:
            return (
                TELESCOPE_MATCH_SITE,
                f"orphan observed telescope '{telescope_label}' resolves to obscode {observed_obscode}, "
                f"matching the run's site obscode {run_obscode}",
                False,
            )
        return (
            TELESCOPE_MATCH_NONE,
            f"orphan observed telescope '{telescope_label}' resolves to obscode {observed_obscode}, "
            f"which differs from the run's site obscode {run_obscode}",
            False,
        )

    site_clause = ''
    lco_pair = _lco_site_and_class(telescope_code)
    if lco_pair is not None and lco_pair in LCO_SITE_CLASS_OBSCODES and run.site_id is not None:
        listed = sorted(LCO_SITE_CLASS_OBSCODES[lco_pair])
        listed_text = ', '.join(listed)
        run_obscode = run.site.obscode
        site_clause = f"orphan LCO site code '{lco_pair[0]}' ({lco_pair[1]}) resolves to obscodes {listed_text}"
        if run_obscode in LCO_SITE_CLASS_OBSCODES[lco_pair]:
            return TELESCOPE_MATCH_SITE, f"{site_clause}, which include the run's site obscode {run_obscode}", False
        other_pair = LCO_OBSCODE_SITE_CLASS.get(run_obscode)
        if other_pair is not None:
            return (
                TELESCOPE_MATCH_NONE,
                f"{site_clause}, none of which is the run's site obscode {run_obscode} "
                f"(listed for '{other_pair[0]}' {other_pair[1]})",
                True,
            )
        # An obscode the table does not list (a new LCO dome, or a non-LCO site): costs precision, never a
        # wrong mismatch -- continue to the aperture comparison, saying why the site tier did not decide.
        site_clause = (
            f"{site_clause}; the run's site obscode {run_obscode} is not a listed LCO telescope, "
            'so the aperture classes are compared: '
        )

    score, evidence = _classical_or_aperture_score(run, telescope_code, instrument_code)
    if site_clause and score == TELESCOPE_MATCH_INDETERMINATE:
        # IN-10: after the step-2 clause the bare wording ("neither the orphan's telescope/site ... could be
        # resolved") would contradict the clause just before it, which resolved the orphan's site.
        evidence = "the orphan's and the run's aperture classes could not both be resolved"
    return score, f'{site_clause}{evidence}', False


def _classical_or_aperture_score(
    run: CampaignRun, telescope_code: str | None, instrument_code: str | None
) -> tuple[float, str]:
    """Steps 3-5 of ``telescope_match_score()``: classical alias, aperture class, indeterminate.

    Args:
        run: the candidate CampaignRun.
        telescope_code: the orphan's telescope string, or None.
        instrument_code: the orphan's instrument string, or None.

    Returns:
        tuple[float, str]: (score, evidence string). Never raises.
    """
    telescope_code_stripped = (telescope_code or '').strip()
    if telescope_code_stripped in CLASSICAL_TELESCOPE_SITES and run.site_id is not None:
        derived_obscode = CLASSICAL_TELESCOPE_SITES[telescope_code_stripped]
        run_obscode = run.site.obscode
        if derived_obscode == run_obscode:
            return TELESCOPE_MATCH_SITE, (
                f"orphan telescope '{telescope_code_stripped}' is a classical site alias for "
                f"obscode {derived_obscode}, matching the run's site obscode {run_obscode}"
            )
        return TELESCOPE_MATCH_NONE, (
            f"orphan telescope '{telescope_code_stripped}' is a classical site alias for "
            f"obscode {derived_obscode}, which differs from the run's site obscode {run_obscode}"
        )

    # IN-03: the telescope code's own class first (class-first, <SITE>-<class> or LCO-<class>); the instrument
    # only when the code names no class.
    orphan_aperture = _aperture_class(telescope_code) or _aperture_class(instrument_code)
    run_aperture = run.telescope_class or derive_telescope_class(run.site_raw, run.telescope_instrument)
    if orphan_aperture and run_aperture:
        if orphan_aperture == run_aperture:
            return TELESCOPE_MATCH_APERTURE_ONLY, (
                f"orphan aperture class '{orphan_aperture}' matches the run's aperture class '{run_aperture}'"
            )
        return TELESCOPE_MATCH_NONE, (
            f"orphan aperture class '{orphan_aperture}' differs from the run's aperture class '{run_aperture}'"
        )

    return TELESCOPE_MATCH_INDETERMINATE, (
        "neither the orphan's telescope/site nor the run's telescope class could be resolved for comparison"
    )


def band_for_score(score: float) -> str:
    """Named band (D-10) for a numeric score.

    Args:
        score: a weighted-sum score, typically in 0.0..1.0.

    Returns:
        str: ``BAND_HIGH`` at or above ``HIGH_BAND_MIN``, ``BAND_MEDIUM`` at or above
            ``MEDIUM_BAND_MIN``, else ``BAND_LOW``. Never raises.
    """
    if score >= HIGH_BAND_MIN:
        return BAND_HIGH
    if score >= MEDIUM_BAND_MIN:
        return BAND_MEDIUM
    return BAND_LOW


@dataclass(frozen=True)
class AttributionCandidate:
    """One scored (orphan, CampaignRun) pair with its evidence as separate readable facts.

    ROADMAP criterion 1 requires evidence visible side by side, never a bare score -- the four
    evidence strings are produced in the matcher (here), not the template, so a rendering bug
    can never accidentally reduce a candidate to its number.
    """

    run: CampaignRun
    score: float  # rounded to 2 decimals for display; band is computed on full precision
    band: str
    telescope_evidence: str
    date_evidence: str
    campaign_evidence: str
    instrument_evidence: str
    # WR-02: True when the Telescope fact is a definite site-tier mismatch (step 2's NONE). Such a pair can
    # still be High (0.40 date + 0.35 instrument = 0.75), so the score does not keep it out of the band; this
    # flag keeps it out of the sole-High bulk-confirm checkbox through ``checkbox_eligible``.
    site_mismatch: bool = False
    # The full-precision ``instrument_similarity()`` value (the evidence string shows it to two places). The
    # sole-High gate needs it strictly above ``INSTRUMENT_FAMILY_ONLY_SIMILARITY`` (WR-07 option (b),
    # developer decision 2026-10-15). The 0.0 default fails closed: a candidate built without it is never
    # checkbox-eligible.
    instrument_score: float = 0.0

    @property
    def checkbox_eligible(self) -> bool:
        """Whether this candidate passes the candidate-level conditions of the bulk-confirm checkbox gate.

        This is the candidate-level part of attribution design D-09's gate: the Telescope fact is not a
        site mismatch (WR-02) and the instrument similarity is above the family-only score, so a different
        camera of the same family is not enough (WR-07). The High band and being the orphan's only High
        candidate stay in ``_sole_high_candidate_pk()``. The band and the score are unaffected
        (attribution design D-11: no single signal rules a pair out).

        Returns:
            bool: True when the candidate may be the sole-High checkbox candidate.
        """
        return not self.site_mismatch and self.instrument_score > INSTRUMENT_FAMILY_ONLY_SIMILARITY


@dataclass
class AttributionOrphanGroup:
    """One orphan (event or record) expanded to its scored, capped candidate list (D-01)."""

    kind: str  # 'event' or 'record'
    orphan: CalendarEvent | ObservationRecord
    identity_label: str
    window_label: str
    candidates: list[AttributionCandidate]  # capped at MAX_CANDIDATES_PER_ORPHAN
    total_candidate_count: int  # uncapped count
    sole_high_candidate_pk: int | None


def _campaign_evidence(run: CampaignRun) -> str:
    """Evidence string naming which campaign the pair's boundary-gate match is on.

    Phase 32: a null-campaign run reaches this function only through the
    ``ObservationRecord`` orphan path (``_eligible_runs_for_record``), since
    ``_eligible_runs_for_candidate`` already returns ``CampaignRun.objects.none()`` for an
    event with no ``target_list`` -- this guard is defence in depth, not a new scored-
    attribution behaviour.
    """
    if run.campaign_id is None:
        return f'run belongs to no campaign (run pk={run.pk}); no campaign gate applied'
    return f"run belongs to campaign '{run.campaign.name}' (pk={run.campaign_id}), matching the orphan's campaign"


def _build_candidate(
    run: CampaignRun,
    orphan_start: date_cls | None,
    orphan_end: date_cls | None,
    telescope_code: str | None,
    instrument_code: str | None,
) -> AttributionCandidate:
    """Score one (orphan, run) pair across the three D-11 signals and build its evidence."""
    date_score = date_overlap_score(orphan_start, orphan_end, run.window_start, run.window_end)
    if run.window_start is None or run.window_end is None:
        date_evidence = "the run's observing window is not yet resolved (TBD) -- no date-overlap evidence"
    elif orphan_start is None or orphan_end is None:
        date_evidence = 'the orphan has no derivable date window -- no date-overlap evidence'
    else:
        date_evidence = (
            f'orphan window {orphan_start}..{orphan_end} overlaps {date_score:.0%} of the '
            f'run window {run.window_start}..{run.window_end}'
        )

    instrument_code = instrument_code or ''
    instrument_score = instrument_similarity(instrument_code, run.telescope_instrument or '')
    instrument_evidence = (
        f"orphan instrument '{instrument_code}' vs run telescope/instrument "
        f"'{run.telescope_instrument}' -- tokenised similarity {instrument_score:.2f}"
    )

    telescope_score, telescope_evidence, site_mismatch = _telescope_match(run, telescope_code, instrument_code)

    score = (
        WEIGHT_DATE_OVERLAP * date_score
        + WEIGHT_INSTRUMENT_SIMILARITY * instrument_score
        + WEIGHT_TELESCOPE_MATCH * telescope_score
    )

    return AttributionCandidate(
        run=run,
        score=round(score, 2),
        band=band_for_score(score),
        telescope_evidence=telescope_evidence,
        date_evidence=date_evidence,
        campaign_evidence=_campaign_evidence(run),
        instrument_evidence=instrument_evidence,
        site_mismatch=site_mismatch,
        instrument_score=instrument_score,
    )


def orphan_calendar_events():
    """Every CalendarEvent not yet attributed to a CampaignRun (D-01, RESEARCH.md Pitfall 2).

    Two branches are required: an event with NO ``CalendarEventMeta`` companion row at all (a
    classically-scheduled event from ``load_telescope_runs``, which never goes through
    telescope-label resolution) is just as much an orphan as one whose companion row exists
    but has ``run`` unset -- a single ``.filter(telescope_label_meta__run__isnull=True)``
    would silently drop the first kind, since that lookup requires the related row to exist at
    all.

    D-03's "must have at least one candidate" filter, applied downstream by
    ``event_attribution_backlog()``, is what actually keeps a genuine no-candidate orphan
    (e.g. a conference/proposal-deadline event with no ``target_list``) out of the queue --
    NOT this queryset, which is deliberately permissive.

    Per 37.1 D-09 an event drawn from an observation record (its ``CalendarEventMeta`` carries
    ``observation_record``) is never an event-side orphan: it is attributed only through its
    record, so this worklist lists hand-entered, legacy and reconciler events only, and the two
    counts built on this queryset count a record and its own event once. An event with no
    companion row, or a row carrying neither ``run`` nor ``observation_record``, is still an
    orphan.

    Filter-only: no ``select_related``, no ``order_by``, no slice, so each caller adds what it
    needs.

    Returns:
        QuerySet[CalendarEvent]: every un-attributed CalendarEvent that is not a record's own event.
    """
    return CalendarEvent.objects.filter(
        Q(telescope_label_meta__isnull=True) | Q(telescope_label_meta__run__isnull=True)
    ).exclude(telescope_label_meta__observation_record__isnull=False)


def orphan_observation_records():
    """Every ObservationRecord not yet linked to a CampaignRun via CampaignRunObservation.

    Filter-only: no ``select_related``, no ``order_by``, no slice, so each caller adds what it
    needs.

    Returns:
        QuerySet[ObservationRecord]: every un-attributed ObservationRecord.
    """
    return ObservationRecord.objects.filter(campaign_run_links__isnull=True)


def _eligible_runs_for_event(event: CalendarEvent):
    """D-11/ROADMAP criterion 3's hard gate for a CalendarEvent orphan: only runs in the SAME
    campaign (TargetList) as the event. An event with no ``target_list`` at all (e.g. a
    conference or proposal-deadline entry -- D-03's noise filter) is eligible for nothing.

    27-REVIEW IN-02 / D-01/D-02/D-03: also excludes any run currently REJECTED (a run's
    disqualifying approval states live in one module-level constant, referenced through the
    enum class, not a bare string). This is a HARD gate applied here, at eligibility, rather
    than at the display surfaces -- a deliberate departure from the "eligibility gates are
    deliberately permissive, downstream filters do the narrowing" convention this docstring
    otherwise follows (see ``candidates_for_event``'s own docstring for how that
    permissiveness is normally phrased). D-03's reason: an orphan whose only candidate was a
    rejected run genuinely has no valid candidate, and one filter in one place cannot drift
    out of sync the way four call-site filters could.

    Args:
        event: the orphan CalendarEvent.

    Returns:
        QuerySet[CampaignRun]: runs eligible to be scored at all for this event.
    """
    if event.target_list_id is None:
        return CampaignRun.objects.none()
    return CampaignRun.objects.filter(campaign_id=event.target_list_id).exclude(
        approval_status__in=_ATTRIBUTION_INELIGIBLE_APPROVAL_STATUSES
    )


def _eligible_runs_for_record(record: ObservationRecord):
    """D-11/ROADMAP criterion 3's hard gate for an ObservationRecord orphan: only runs whose
    campaign (TargetList) the record's target belongs to.

    Deliberately compares the CAMPAIGN only -- this must NOT additionally require the run's
    target FK to equal the record's target FK. The real data is the reason: a campaign's
    ``CampaignRun.target`` is the moving non-sidereal target, while its
    ``ObservationRecord``s point at per-pointing SIDEREAL field targets created by
    ``backfill_lco_observation_records --create-missing-targets``; requiring target equality
    would reject every real pair and fail criterion 5.

    27-REVIEW IN-02 / D-01/D-02/D-03: also excludes any run currently REJECTED (a run's
    disqualifying approval states live in one module-level constant, referenced through the
    enum class, not a bare string). This is a HARD gate applied here, at eligibility, rather
    than at the display surfaces -- a deliberate departure from the "eligibility gates are
    deliberately permissive, downstream filters do the narrowing" convention this docstring
    otherwise follows (see ``candidates_for_event``'s own docstring for how that
    permissiveness is normally phrased). D-03's reason: an orphan whose only candidate was a
    rejected run genuinely has no valid candidate, and one filter in one place cannot drift
    out of sync the way four call-site filters could. D-02: the 27-REVIEW audit named only
    the event gate; this gate had the identical missing filter.

    Args:
        record: the orphan ObservationRecord.

    Returns:
        QuerySet[CampaignRun]: runs eligible to be scored at all for this record.
    """
    if record.target_id is None:
        return CampaignRun.objects.none()
    return CampaignRun.objects.filter(campaign__in=record.target.targetlist_set.all()).exclude(
        approval_status__in=_ATTRIBUTION_INELIGIBLE_APPROVAL_STATUSES
    )


def candidates_for_event(event: CalendarEvent, dismissed_run_ids: set[int] | None = None) -> list[AttributionCandidate]:
    """Scored, dismissal-aware, boundary-gated candidate list for one CalendarEvent orphan.

    Drops runs whose (event, run) pair has a dismissal row, and drops candidates whose
    *rounded display* score (``round(score, 2)``, per ``_build_candidate()``) is 0.0 (no
    evidence on any signal at all -- this is NOT a per-signal gate; D-11 forbids any
    individual signal disqualifying a pair). 28-REVIEW.md IN-01: this is deliberately the
    rounded score, not the raw weighted sum -- see the inline comment at the drop below.

    Args:
        event: the un-attributed CalendarEvent.
        dismissed_run_ids: run pks already dismissed for this exact event, pre-fetched by a
            batch caller (e.g. ``event_attribution_backlog()``) to avoid one dismissal query
            per orphan; when None, this function derives it itself via a single query.

    Returns:
        list[AttributionCandidate]: survivors sorted by descending score then ascending run
            pk; ``[]`` for any value that is not a CalendarEvent. Never raises.
    """
    # STATE decision 39-05 (Phase 41.1): a template passes the empty-string invalid-variable
    # placeholder for a missing ``event`` (the create form has none), and the dismissal lookup
    # below raised ValueError for it -- the same guard high_band_attribution_candidates() has.
    if not isinstance(event, CalendarEvent):
        return []
    if dismissed_run_ids is None:
        dismissed_run_ids = set(CalendarEventDismissal.objects.filter(event=event).values_list('run_id', flat=True))

    orphan_start = event.start_time.date() if event.start_time else None
    orphan_end = event.end_time.date() if event.end_time else None

    candidates = []
    for run in _eligible_runs_for_event(event).select_related('campaign', 'site'):
        if run.pk in dismissed_run_ids:
            continue
        candidate = _build_candidate(run, orphan_start, orphan_end, event.telescope, event.instrument)
        # 28-REVIEW.md IN-01: this compares the ROUNDED display score (_build_candidate()
        # rounds to 2dp), not the raw weighted sum, so a genuine nonzero total below 0.005
        # would be dropped as if it carried no evidence at all. Deliberately deferred, not
        # fixed: at the current weights (0.25/0.35/0.40) no real signal combination produces
        # a nonzero raw total below 0.005, so this is inert today, and reaching the raw score
        # would require widening _build_candidate()'s return or AttributionCandidate itself,
        # touching the scoring path TestCriterion5RealCase depends on for a currently-no-op
        # change. Re-tuning trigger: if _build_candidate()'s weights are ever changed such
        # that a meaningful signal can produce a raw total below 0.005, filter on the raw
        # score here instead of the rounded one.
        if candidate.score <= 0.0:
            continue
        candidates.append(candidate)
    candidates.sort(key=lambda c: (-c.score, c.run.pk))
    return candidates


def _record_window(record: ObservationRecord) -> tuple[date_cls | None, date_cls | None]:
    """Best-effort ``(start_date, end_date)`` for a record's active window.

    ``record_time_window()`` raises ``KeyError``/``ValueError`` for malformed parameters (including a
    start or end that ``coerce_schedule_datetime()`` cannot read) and ``TypeError``/``AttributeError``
    for a ``parameters`` value that is not a dict -- all four are caught here. A stored start or end of
    None is not an error there, because ``coerce_schedule_datetime(None)`` returns None by contract, so
    it is checked here. Every case degrades to ``(None, None)`` rather than propagating (T-28-08: a
    single orphan's bad data must never crash the whole worklist render).

    Args:
        record: the ObservationRecord to derive a window for.

    Returns:
        tuple[date | None, date | None]: the record's window as plain dates, or (None, None)
            if it can't be derived. Never raises.
    """
    try:
        start, end = record_time_window(record)
    except (KeyError, ValueError, TypeError, AttributeError):
        return None, None
    if start is None or end is None:
        return None, None
    return start.date(), end.date()


def record_telescope_token(record: ObservationRecord, instrument_code: str | None) -> str | None:
    """The record's own telescope token, for scoring it on the record worklist (WR-06; FIX-12, D-11).

    The token is the string the observation projector writes to ``CalendarEvent.telescope`` --
    ``'LSC-1m0'`` for a request restricted to Cerro Tololo, ``'CPT-1m0'`` once it was observed at
    Sutherland, ``'LCO-1m0'`` for an unrestricted queued request. It is read, in order, from:

    1. the non-blank ``telescope`` of the record's own calendar event (the one
       ``CalendarEventMeta.observation_record`` links to it), which is the token the projector wrote
       (and any staff edit of it);
    2. for a record of a facility the projector draws (``PROJECTED_FACILITIES``) that has no event
       (such as a request cancelled before any block was placed, FIX-14), a dict ``parameters`` and
       an extracted instrument: the projector's own ``telescope_token()``, so there is one
       derivation and not a second copy of its rules here.

    Makes no network call and writes nothing. ``None`` keeps the token-less aperture comparison.

    Never raises (T-28-08, T-41.1-62): stored record data is not trusted to be well formed, so the
    derivation runs only for a dict ``parameters`` and a non-blank string ``instrument_code`` (the
    projector's own functions read both as such), and a stored value the projector still cannot read
    -- for example an observed site that is a list -- costs the token, not the page. The one DEBUG
    line the caught case logs names the record's pk and the exception class only, never the
    parameters, the instrument or the exception message (T-41.1-63).

    Args:
        record: the un-attributed ObservationRecord.
        instrument_code: the record's extracted instrument (``extract_instrument()``), or None.

    Returns:
        str | None: the record's telescope token, or None when it has no derivable one (a facility
            the projector does not draw, no extractable string instrument, non-dict parameters, or
            stored data the projector cannot read). Never raises.
    """
    try:
        event_token = (record.calendar_event_meta.event.telescope or '').strip()
    except ObjectDoesNotExist:
        event_token = ''
    if event_token:
        return event_token
    if record.facility not in PROJECTED_FACILITIES or not isinstance(record.parameters, dict):
        return None
    if not isinstance(instrument_code, str) or not instrument_code.strip():
        return None
    try:
        facility = facility_for_or_none(record)
        if facility is None:
            return None
        return telescope_token(record, stage_for(record, facility), instrument_code)
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        logger.debug('record_telescope_token: no token for record pk=%s: %s', record.pk, type(exc).__name__)
        return None


def candidates_for_record(
    record: ObservationRecord, dismissed_run_ids: set[int] | None = None
) -> list[AttributionCandidate]:
    """Scored, dismissal-aware, boundary-gated candidate list for one ObservationRecord orphan.

    The record is scored with its own telescope token (WR-06): its own calendar event's
    ``telescope``, or, when it has no event, the token ``observation_projector.telescope_token()``
    derives from its stored request/observed site (``record_telescope_token()``), so a real
    ``LSC-1m0`` record can reach the FIX-12 site tier. A record with no derivable token passes
    None and ``telescope_match_score()`` falls to its aperture-class or indeterminate tiers. The
    telescope-match signal never attempts a live API resolution here (that is the sync command's
    job, not the matcher's): the token is read from stored data only.

    Drops candidates whose *rounded display* score (``round(score, 2)``, per
    ``_build_candidate()``) is 0.0 -- see ``candidates_for_event()``'s docstring and the
    inline IN-01 comment at the drop below for the rounded-vs-raw rationale.

    A record with no eligible, undismissed run returns ``[]`` before its window, instrument or token
    is read (no token work without a run). Stored data is not trusted (T-28-08), so each read that
    can meet a malformed value is guarded: the window through ``_record_window()`` (a missing or
    unreadable start or end reads as no window), the configuration types and the instrument (an
    unreadable ``c_N_configuration_type`` or a non-text instrument is read as none), and the token
    through ``record_telescope_token()``. A database error is outside that contract and propagates.

    Args:
        record: the un-attributed ObservationRecord.
        dismissed_run_ids: run pks already dismissed for this exact record, pre-fetched by a
            batch caller to avoid one dismissal query per orphan; when None, derived here.

    Returns:
        list[AttributionCandidate]: survivors sorted by descending score then ascending run
            pk. Never raises.
    """
    if dismissed_run_ids is None:
        dismissed_run_ids = set(
            ObservationRecordDismissal.objects.filter(observation_record=record).values_list('run_id', flat=True)
        )

    runs = [
        run
        for run in _eligible_runs_for_record(record).select_related('campaign', 'site')
        if run.pk not in dismissed_run_ids
    ]
    if not runs:
        return []

    orphan_start, orphan_end = _record_window(record)
    try:
        instrument_code = extract_instrument(record.parameters if isinstance(record.parameters, dict) else {})
    except (TypeError, AttributeError):
        # A list or dict in a c_N_configuration_type is unhashable in _find_science_config()'s set test (T-28-08).
        instrument_code = None
    if not isinstance(instrument_code, str):
        instrument_code = None
    telescope_code = record_telescope_token(record, instrument_code)

    candidates = []
    for run in runs:
        candidate = _build_candidate(run, orphan_start, orphan_end, telescope_code, instrument_code)
        # 28-REVIEW.md IN-01: see the matching comment in candidates_for_event() -- this
        # compares the ROUNDED display score, deliberately deferred rather than fixed
        # (inert at the current 0.25/0.35/0.40 weights; re-tune trigger recorded there).
        if candidate.score <= 0.0:
            continue
        candidates.append(candidate)
    candidates.sort(key=lambda c: (-c.score, c.run.pk))
    return candidates


def _event_window_label(event: CalendarEvent) -> str:
    """Human-readable window label for a CalendarEvent (both times are non-nullable)."""
    return f'{event.start_time:%Y-%m-%d %H:%M} - {event.end_time:%Y-%m-%d %H:%M}'


def _record_window_label(record: ObservationRecord) -> str:
    """Human-readable window label for an ObservationRecord, or a TBD marker."""
    start, end = _record_window(record)
    if start is None or end is None:
        return 'window not resolved'
    if start == end:
        return str(start)
    return f'{start}..{end}'


def _sole_high_candidate_pk(candidates: list[AttributionCandidate]) -> int | None:
    """D-09's checkbox gate: the run pk when exactly one candidate across the WHOLE candidate
    list (not just the displayed ``MAX_CANDIDATES_PER_ORPHAN`` cap) is in the High band, else
    None. This is a deliberate adoption of one of the three multi-select guardrails
    CONTEXT.md's D-09 offered and the owner declined by default: if two candidates for the
    same orphan are both High, neither is checkboxable and the staff member must choose one
    explicitly.

    WR-02 (developer decision (a), 2026-10-15): a candidate whose Telescope fact is a definite site
    mismatch (``site_mismatch``, step 2's ``TELESCOPE_MATCH_NONE``) is never the returned pk. A full date
    overlap (0.40) plus a matching instrument (0.35) reach ``HIGH_BAND_MIN`` with a contradicted
    telescope, so the score cannot keep such a pair out of High; this gate does. The mismatched
    candidate still counts as a High candidate, so a group holding a matching High and a mismatched High
    still gives no checkbox to either, and it can still be confirmed one at a time. The server gate,
    ``campaign_views._is_sole_high_candidate()``, calls this function on candidates it re-scores at POST
    time, so the page and the server apply one rule.

    WR-07 (developer decision option (b), 2026-10-15, UAT G-41.1-1): at a matching site and a full date
    overlap a pair needs only 0.286 instrument similarity to be High, so a different camera of the same
    family (``1M0-SCICAM-SOPHIA`` against ``1M0-SCICAM-SINISTRO``, 0.5) is High 0.82. This gate, not the
    band, keeps it out of the checkbox: the sole High candidate must have instrument similarity strictly
    above ``INSTRUMENT_FAMILY_ONLY_SIMILARITY`` (``AttributionCandidate.checkbox_eligible``). Like a site
    mismatch it still counts as a High candidate, stays listed and can be confirmed one at a time;
    attribution design D-11 still holds for the band.

    Args:
        candidates: the orphan's FULL candidate list (uncapped), already sorted.

    Returns:
        int | None: the sole High-band run's pk, or None if zero or 2+ candidates are High or the sole
            High candidate is a site mismatch or has instrument similarity no higher than the family-only score.
    """
    high = [c for c in candidates if c.band == BAND_HIGH]
    if len(high) == 1 and high[0].checkbox_eligible:
        return high[0].run.pk
    return None


def event_attribution_backlog(band: str | None = None) -> list[AttributionOrphanGroup]:
    """Ordered list of ``AttributionOrphanGroup``s for un-attributed CalendarEvents (D-01/D-03).

    Orphans with zero surviving candidates are excluded (D-03's noise filter). When ``band``
    is given, only candidates in that band are kept, and a group left with none is dropped.

    Args:
        band: optional ``BAND_HIGH``/``BAND_MEDIUM``/``BAND_LOW`` filter.

    Returns:
        list[AttributionOrphanGroup]: sorted by descending top-candidate score then ascending
            orphan pk. Never raises.
    """
    groups = []
    for event in orphan_calendar_events().select_related('telescope_label_meta', 'target_list'):
        full_candidates = candidates_for_event(event)
        candidates = [c for c in full_candidates if c.band == band] if band is not None else full_candidates
        if not candidates:
            continue
        groups.append(
            AttributionOrphanGroup(
                kind='event',
                orphan=event,
                identity_label=event.title,
                window_label=_event_window_label(event),
                candidates=candidates[:MAX_CANDIDATES_PER_ORPHAN],
                total_candidate_count=len(candidates),
                # 28-REVIEW.md WR-02: _sole_high_candidate_pk() documents a full-uncapped-list
                # contract, and campaign_views._is_sole_high_candidate() -- the server-side
                # gate that actually authorises a bulk-confirm write -- re-derives from the
                # unfiltered candidate list, so the display helper must agree with it or the
                # two silently diverge. Behavior-neutral at the rendered surface today: the
                # checkbox only renders for a *displayed* candidate whose run pk equals
                # sole_high_candidate_pk, and a run appears at most once per orphan, so under
                # a medium/low filter no displayed candidate can match the sole-High run
                # anyway (attribution_queue.html's `{% if candidate.run.pk ==
                # group.sole_high_candidate_pk %}` checkbox gate).
                sole_high_candidate_pk=_sole_high_candidate_pk(full_candidates),
            )
        )
    groups.sort(key=lambda g: (-g.candidates[0].score, g.orphan.pk))
    return groups


def record_attribution_backlog(band: str | None = None) -> list[AttributionOrphanGroup]:
    """Ordered list of ``AttributionOrphanGroup``s for un-attributed ObservationRecords
    (D-01/D-03). See ``event_attribution_backlog()``'s docstring -- identical contract, record
    side.

    Args:
        band: optional ``BAND_HIGH``/``BAND_MEDIUM``/``BAND_LOW`` filter.

    Returns:
        list[AttributionOrphanGroup]: sorted by descending top-candidate score then ascending
            orphan pk. Never raises.
    """
    groups = []
    # WR-06: the record's own event is prefetched with it, so reading its telescope token costs no query.
    for record in orphan_observation_records().select_related('target', 'calendar_event_meta__event'):
        full_candidates = candidates_for_record(record)
        candidates = [c for c in full_candidates if c.band == band] if band is not None else full_candidates
        if not candidates:
            continue
        groups.append(
            AttributionOrphanGroup(
                kind='record',
                orphan=record,
                identity_label=f'{record.facility} observation {record.observation_id}',
                window_label=_record_window_label(record),
                candidates=candidates[:MAX_CANDIDATES_PER_ORPHAN],
                total_candidate_count=len(candidates),
                # 28-REVIEW.md WR-02: see the matching comment in event_attribution_backlog()
                # -- same full-uncapped-list contract, same behavior-neutral reasoning.
                sole_high_candidate_pk=_sole_high_candidate_pk(full_candidates),
            )
        )
    groups.sort(key=lambda g: (-g.candidates[0].score, g.orphan.pk))
    return groups


def orphans_needing_attribution_count() -> int:
    """The ONE definition of the D-02 backlog count -- both the campaign-list banner and the
    attribution page's own section counts must call this, never a second inline ``.count()``,
    per the exact silent-drift hazard ``campaign_views.runs_needing_site_review()``'s
    docstring names.

    Returns:
        int: total orphan groups (both kinds) with at least one surviving candidate.
    """
    return len(event_attribution_backlog()) + len(record_attribution_backlog())


def unattributable_orphan_count() -> int:
    """The number of orphans (both kinds) with no surviving candidate at all -- the "N orphans
    still have no matching run and won't appear here" number UI-SPEC's D-15 done-state copy
    requires.

    Returns:
        int: total orphans (both kinds) with zero candidates.
    """
    event_count = sum(1 for event in orphan_calendar_events() if not candidates_for_event(event))
    records = orphan_observation_records().select_related('target', 'calendar_event_meta__event')
    record_count = sum(1 for record in records if not candidates_for_record(record))
    return event_count + record_count


def is_offered_candidate(kind: str, orphan_pk: int, run_pk: int) -> AttributionCandidate | None:
    """Re-derive from the database whether ``(kind, orphan_pk)`` currently offers ``run_pk``
    as a candidate -- orphan still unattributed, boundary gate passes, pair not dismissed,
    score above zero. Exists so a POST is never trusted to have come from a rendered row
    (T-28-07): 28-03's write actions call this rather than trusting that a button or checkbox
    was only rendered for an eligible row.

    Args:
        kind: ``'event'`` or ``'record'``.
        orphan_pk: the CalendarEvent or ObservationRecord pk.
        run_pk: the candidate CampaignRun pk.

    Returns:
        AttributionCandidate | None: the scored candidate if currently offered, else None.
            Never raises.
    """
    if kind == 'event':
        try:
            event = CalendarEvent.objects.get(pk=orphan_pk)
        except CalendarEvent.DoesNotExist:
            return None
        # WR-05 (37.1-REVIEW.md): the same rules the queue lists by. An attributed event, and
        # (37.1 D-09) a record's own event -- attributed only through its record -- is not offered,
        # so a stale page or a hand-crafted POST cannot confirm one onto a run directly.
        if not orphan_calendar_events().filter(pk=orphan_pk).exists():
            return None
        candidates = candidates_for_event(event)
    elif kind == 'record':
        try:
            record = ObservationRecord.objects.get(pk=orphan_pk)
        except ObservationRecord.DoesNotExist:
            return None
        if CampaignRunObservation.objects.filter(observation_record=record).exists():
            return None
        candidates = candidates_for_record(record)
    else:
        return None

    for candidate in candidates:
        if candidate.run.pk == run_pk:
            return candidate
    return None
