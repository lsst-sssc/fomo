"""Matcher unit tests for Phase 28's operator-assisted attribution (28-VALIDATION.md Wave 0).

Class names match 28-VALIDATION.md's requirement-to-test map exactly so it resolves without
editing. TestCriterion5RealCase is the acceptance test (ATTRIB-05): the phase has not shipped
if it does not pass.
"""

import difflib
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from unittest import mock

from django.contrib.auth.models import User
from django.db import connection
from django.db.models.signals import post_save
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code.calendar_utils import SITE_TELESCOPE_MAP, extract_instrument
from solsys_code.campaign_attribution import (
    BAND_HIGH,
    BAND_LOW,
    BAND_MEDIUM,
    HIGH_BAND_MIN,
    INSTRUMENT_FAMILY_ONLY_SIMILARITY,
    LCO_OBSCODE_SITE_CLASS,
    LCO_SITE_CLASS_OBSCODES,
    MEDIUM_BAND_MIN,
    OBSERVED_TELESCOPE_OBSCODES,
    TELESCOPE_MATCH_APERTURE_ONLY,
    TELESCOPE_MATCH_INDETERMINATE,
    TELESCOPE_MATCH_NONE,
    TELESCOPE_MATCH_SITE,
    WEIGHT_DATE_OVERLAP,
    WEIGHT_INSTRUMENT_SIMILARITY,
    WEIGHT_TELESCOPE_MATCH,
    AttributionCandidate,
    _aperture_class,
    _record_window,
    _record_window_label,
    _sole_high_candidate_pk,
    _telescope_match,
    band_for_score,
    candidates_for_event,
    candidates_for_record,
    date_overlap_score,
    event_attribution_backlog,
    instrument_similarity,
    is_offered_candidate,
    orphan_calendar_events,
    orphan_observation_records,
    orphans_needing_attribution_count,
    record_attribution_backlog,
    record_telescope_token,
    telescope_match_score,
    unattributable_orphan_count,
)
from solsys_code.campaign_views import _is_sole_high_candidate
from solsys_code.models import (
    CalendarEventDismissal,
    CalendarEventMeta,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
)
from solsys_code.observation_projector import facility_for, receiver_on_record_save, stage_for, telescope_token
from solsys_code.solsys_code_observatory.models import Observatory


class TestScoringAndBanding(TestCase):
    """ATTRIB-02: the weighted-sum scoring formula, band cut-points, and each of the three
    signals' behaviour in isolation, including every outcome of telescope_match_score()."""

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='Scoring Campaign')
        cls.observatory = Observatory.objects.create(obscode='E10', name='Scoring Site', short_name='SS')
        cls.other_observatory = Observatory.objects.create(obscode='K91', name='Scoring Other Site', short_name='OS')

    def test_instrument_similarity_real_measured_strings(self):
        """RESEARCH.md Pitfall 1's pinned fact, made executable: the naive whole-string ratio
        for the real 'FTS/MuSCAT4' vs '2M0-SCICAM-MUSCAT' pair is BELOW this codebase's own
        0.6 fuzzy cutoff, but the tokenised similarity this matcher actually computes clears
        0.85 -- this is what makes "instrument similarity must never disqualify" a pinned
        fact rather than only a comment."""
        left, right = 'FTS/MuSCAT4', '2M0-SCICAM-MUSCAT'

        whole_string_ratio = difflib.SequenceMatcher(None, left.casefold(), right.casefold()).ratio()
        self.assertLess(whole_string_ratio, 0.6)

        self.assertGreater(instrument_similarity(left, right), 0.85)

    def test_instrument_similarity_blank_input_returns_zero_never_raises(self):
        self.assertEqual(instrument_similarity('', 'anything'), 0.0)
        self.assertEqual(instrument_similarity('anything', ''), 0.0)
        self.assertEqual(instrument_similarity('', ''), 0.0)

    def test_date_overlap_fully_inside(self):
        score = date_overlap_score(date(2026, 7, 10), date(2026, 7, 10), date(2026, 7, 7), date(2026, 7, 21))
        self.assertEqual(score, 1.0)

    def test_date_overlap_partial(self):
        score = date_overlap_score(date(2026, 7, 5), date(2026, 7, 9), date(2026, 7, 7), date(2026, 7, 21))
        # Orphan spans 5 inclusive days (Jul 5-9); 3 of those (Jul 7-9) fall inside the run.
        self.assertAlmostEqual(score, 3 / 5)

    def test_date_overlap_disjoint(self):
        score = date_overlap_score(date(2026, 1, 1), date(2026, 1, 2), date(2026, 7, 7), date(2026, 7, 21))
        self.assertEqual(score, 0.0)

    def test_date_overlap_unresolved_run_window_scores_zero_not_disqualifying(self):
        """D-11: a TBD run window is an ABSENCE of evidence, scored zero, never a
        disqualification -- the pair can still be offered on its other two signals."""
        score = date_overlap_score(date(2026, 7, 10), date(2026, 7, 10), None, None)
        self.assertEqual(score, 0.0)

    def test_date_overlap_orphan_with_no_derivable_window_scores_zero(self):
        score = date_overlap_score(None, None, date(2026, 7, 7), date(2026, 7, 21))
        self.assertEqual(score, 0.0)

    def test_telescope_match_site_tier_match(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='Scoring run A',
            window_start=None,
            window_end=None,
            site=self.observatory,
        )
        score, evidence = telescope_match_score(run, 'COJ-2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_SITE)
        self.assertIn('E10', evidence)

    def test_telescope_match_site_tier_mismatch(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='Scoring run B',
            window_start=None,
            window_end=None,
            site=self.other_observatory,
        )
        score, evidence = telescope_match_score(run, 'COJ-2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)
        self.assertIn('E10', evidence)

    def test_telescope_match_d07_renamed_observed_labels_still_resolve_site_level(self):
        """D-07 (34-02 Task 3): an orphan event whose telescope is 'FTN', 'FTS' or 'SOAR' --
        the renamed observed-telescope labels, which no longer carry a 3-letter site-code
        prefix -- still scores a site-level match against a run at the matching obscode,
        rather than silently degrading to aperture-only. 'FTS' already worked through the
        classical-site-alias branch (telescope_runs.SITES); 'FTN' and 'SOAR' did not, which
        is exactly the asymmetric regression the fix closes. The mechanism under test is
        telescope_match_score()'s own LABEL-keyed OBSERVED_TELESCOPE_OBSCODES lookup (its
        resolution-order step 1, checked before _extract_lco_site_code() is ever called for
        these three labels) -- not _extract_lco_site_code() itself, which returns None for
        all three and plays no part in this outcome."""
        ogg_site = Observatory.objects.create(obscode='F65', name='Haleakala', short_name='FTN')
        sor_site = Observatory.objects.create(obscode='I33', name='SOAR Cerro Pachon', short_name='SOAR')

        ftn_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='D-07 FTN run',
            window_start=None,
            window_end=None,
            site=ogg_site,
        )
        fts_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='D-07 FTS run',
            window_start=None,
            window_end=None,
            site=self.observatory,
        )
        soar_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='D-07 SOAR run',
            window_start=None,
            window_end=None,
            site=sor_site,
        )

        ftn_score, ftn_evidence = telescope_match_score(ftn_run, 'FTN', '2M0-SCICAM-MUSCAT')
        self.assertEqual(ftn_score, TELESCOPE_MATCH_SITE)
        self.assertIn('F65', ftn_evidence)

        fts_score, fts_evidence = telescope_match_score(fts_run, 'FTS', '2M0-SCICAM-MUSCAT')
        self.assertEqual(fts_score, TELESCOPE_MATCH_SITE)
        self.assertIn('E10', fts_evidence)

        soar_score, soar_evidence = telescope_match_score(soar_run, 'SOAR', 'SOAR_GHTS_REDCAM')
        self.assertEqual(soar_score, TELESCOPE_MATCH_SITE)
        self.assertIn('I33', soar_evidence)

    def test_telescope_match_aperture_only_tier_match(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='LCO 2m0 network',
            window_start=None,
            window_end=None,
        )
        score, _evidence = telescope_match_score(run, '2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)

    def test_telescope_match_aperture_only_tier_mismatch(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='LCO 1m0 network',
            window_start=None,
            window_end=None,
        )
        score, _evidence = telescope_match_score(run, '2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)

    def test_telescope_match_ogg_0m4_orphan_degrades_to_aperture_only_not_none(self):
        """'ogg' hosts two telescopes (FTN 2m0 and the OGG-0m4), so only the label-keyed
        OBSERVED_TELESCOPE_OBSCODES table may bridge one of its telescopes to an obscode, and
        only for FTN, the one label that names a single telescope. An 'OGG-0m4' orphan scored
        against a run at an obscode LCO_SITE_CLASS_OBSCODES does not list (here 'XX1') must
        fall through to the aperture-only signal -- never score TELESCOPE_MATCH_NONE, which would
        read as a positive disconfirmation the evidence does not support."""
        ogg_0m4_site = Observatory.objects.create(obscode='XX1', name='Haleakala 0.4m', short_name='OGG-0m4')
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='OGG 0.4m network',
            window_start=None,
            window_end=None,
            site=ogg_0m4_site,
        )
        score, evidence = telescope_match_score(run, 'OGG-0m4', '0M4-SCICAM-SBIG')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertNotEqual(score, TELESCOPE_MATCH_NONE)
        self.assertNotIn('F65', evidence)  # never claims a resolved obscode for this label

    def test_telescope_match_indeterminate_tier(self):
        """The real CampaignRun pk=1 shape: a site-resolved run (blank telescope_class per
        the D-06 rule) whose telescope_instrument carries no aperture token. Must NOT score
        the same as a genuine mismatch."""
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=None,
            window_end=None,
            site=self.observatory,
        )
        score, _evidence = telescope_match_score(run, '2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_INDETERMINATE)
        self.assertNotEqual(score, TELESCOPE_MATCH_NONE)

    def test_weighted_sum_arithmetic(self):
        total = WEIGHT_DATE_OVERLAP * 1.0 + WEIGHT_INSTRUMENT_SIMILARITY * 0.0 + WEIGHT_TELESCOPE_MATCH * 1.0
        self.assertAlmostEqual(total, 0.65)

    def test_band_cut_point_boundaries(self):
        self.assertEqual(band_for_score(HIGH_BAND_MIN), BAND_HIGH)
        self.assertEqual(band_for_score(HIGH_BAND_MIN - 0.01), BAND_MEDIUM)
        self.assertEqual(band_for_score(MEDIUM_BAND_MIN), BAND_MEDIUM)
        self.assertEqual(band_for_score(MEDIUM_BAND_MIN - 0.01), BAND_LOW)


class TestCampaignBoundaryGate(TestCase):
    """ATTRIB-03: the campaign/target boundary is the single hard gate -- a cross-campaign
    run is never a candidate at any score, and a same-campaign run with a different target
    IS still a candidate (the failure mode that would break criterion 5 while looking like a
    correct tightening)."""

    @classmethod
    def setUpTestData(cls):
        cls.campaign_a = TargetList.objects.create(name='Boundary Campaign A')
        cls.campaign_b = TargetList.objects.create(name='Boundary Campaign B')
        cls.target_a = NonSiderealTargetFactory.create()
        cls.target_b = NonSiderealTargetFactory.create()
        cls.campaign_a.targets.add(cls.target_a)
        cls.campaign_b.targets.add(cls.target_b)
        cls.record_owner = User.objects.create(username='boundary-record-owner')
        cls.observatory = Observatory.objects.create(obscode='E10', name='Boundary Site', short_name='BS')

        # A run in campaign B, scored perfectly against campaign A's orphans on every signal
        # except the boundary itself.
        cls.run_b = CampaignRun.objects.create(
            campaign=cls.campaign_b,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
            site=cls.observatory,
        )
        # A run in campaign A whose OWN target differs from the record's target -- must still
        # be offered, since the gate compares campaigns only.
        cls.run_a = CampaignRun.objects.create(
            campaign=cls.campaign_a,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
            site=cls.observatory,
            target=cls.target_b,
        )

        cls.event_a = CalendarEvent.objects.create(
            title='Boundary event A',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=cls.campaign_a,
        )
        CalendarEventMeta.objects.create(event=cls.event_a, run=None)

        cls.event_no_campaign = CalendarEvent.objects.create(
            title='Conference (no campaign)',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=cls.event_no_campaign, run=None)

        cls.record_a = ObservationRecord.objects.create(
            target=cls.target_a,
            user=cls.record_owner,
            facility='LCO',
            observation_id='BOUND-A',
            status='PENDING',
            parameters={
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': '2026-07-07T22:00:00',
                'end': '2026-07-08T06:00:00',
            },
        )

        cls.target_no_campaign = NonSiderealTargetFactory.create()
        cls.record_no_campaign = ObservationRecord.objects.create(
            target=cls.target_no_campaign,
            user=cls.record_owner,
            facility='LCO',
            observation_id='BOUND-NC',
            status='PENDING',
            parameters={
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': '2026-07-07T22:00:00',
                'end': '2026-07-08T06:00:00',
            },
        )

    def test_cross_campaign_run_never_offered_for_event_even_at_perfect_score(self):
        candidate_run_pks = {c.run.pk for c in candidates_for_event(self.event_a)}
        self.assertNotIn(self.run_b.pk, candidate_run_pks)

    def test_cross_campaign_run_never_offered_for_record_even_at_perfect_score(self):
        candidate_run_pks = {c.run.pk for c in candidates_for_record(self.record_a)}
        self.assertNotIn(self.run_b.pk, candidate_run_pks)

    def test_event_with_no_target_list_has_zero_candidates(self):
        self.assertEqual(candidates_for_event(self.event_no_campaign), [])

    def test_record_whose_target_belongs_to_no_target_list_has_zero_candidates(self):
        self.assertEqual(candidates_for_record(self.record_no_campaign), [])

    def test_same_campaign_run_with_different_target_is_still_a_candidate(self):
        candidate_run_pks = {c.run.pk for c in candidates_for_record(self.record_a)}
        self.assertIn(self.run_a.pk, candidate_run_pks)


class TestApprovalStatusGate(TestCase):
    """27-REVIEW IN-02 / D-01/D-02/D-03: a REJECTED CampaignRun is never offered as an
    attribution candidate for an orphan CalendarEvent or an orphan ObservationRecord, at
    either eligibility gate or through ``is_offered_candidate()``'s server-side
    re-derivation, while an APPROVED run and a PENDING_REVIEW run in the identical position
    both stay offered (D-01's narrow boundary), and an association confirmed before its run
    was rejected survives the rejection intact."""

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='Approval Status Gate Campaign')
        cls.run_target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.run_target)
        cls.record_owner = User.objects.create(username='approval-status-gate-record-owner')
        cls.observatory = Observatory.objects.create(obscode='E10', name='Approval Status Gate Site', short_name='ASGS')

        cls.event = CalendarEvent.objects.create(
            title='Approval status gate orphan event',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=cls.campaign,
        )
        CalendarEventMeta.objects.create(event=cls.event, run=None)

        # rejected_run/approved_run/pending_review_run share campaign + telescope_instrument
        # but differ on window_end so all three satisfy the (campaign, telescope_instrument,
        # window_start, window_end) natural-key UniqueConstraint (models.py) -- every window
        # still overlaps the orphan event's/record's night, so all three would otherwise
        # score identically well. ``target`` is set to run_target (the campaign's own moving
        # object) deliberately DIFFERENT from the record's field_target below -- per
        # _eligible_runs_for_record's standing prohibition, the record-path tests below must
        # never depend on the two targets matching.
        cls.rejected_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            target=cls.run_target,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
            site=cls.observatory,
            approval_status=CampaignRun.ApprovalStatus.REJECTED,
        )
        cls.approved_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            target=cls.run_target,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 8),
            site=cls.observatory,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        cls.pending_review_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            target=cls.run_target,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 9),
            site=cls.observatory,
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )

        # A separate field target (per-pointing, not the campaign's moving object) belonging
        # to the same campaign TargetList -- the ObservationRecord orphan the record-path
        # tests below score against, mirroring TestCriterion5RealCase's real-data shape.
        cls.field_target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.field_target)
        cls.record = ObservationRecord.objects.create(
            target=cls.field_target,
            user=cls.record_owner,
            facility='LCO',
            observation_id='APPROVAL-STATUS-GATE-1',
            status='PENDING',
            parameters={
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': '2026-07-07T22:00:00',
                'end': '2026-07-08T06:00:00',
            },
        )

    def test_rejected_run_never_offered_for_event(self):
        """D-01/27-REVIEW IN-02: a REJECTED run in a perfect-scoring position (same campaign,
        overlapping window, matching telescope/instrument) is absent from
        ``candidates_for_event()``."""
        candidate_run_pks = {c.run.pk for c in candidates_for_event(self.event)}
        self.assertNotIn(self.rejected_run.pk, candidate_run_pks)

    def test_approved_run_still_offered_for_event(self):
        """D-01: the identical run at APPROVED IS offered -- the non-vacuous control proving
        the exclusion above is targeted, not a blanket emptying of the candidate list."""
        candidate_run_pks = {c.run.pk for c in candidates_for_event(self.event)}
        self.assertIn(self.approved_run.pk, candidate_run_pks)

    def test_rejected_run_never_offered_for_record(self):
        """D-02/27-REVIEW IN-02: the record half of the same exclusion -- a REJECTED run in a
        perfect-scoring position is absent from ``candidates_for_record()``."""
        candidate_run_pks = {c.run.pk for c in candidates_for_record(self.record)}
        self.assertNotIn(self.rejected_run.pk, candidate_run_pks)

    def test_approved_run_still_offered_for_record(self):
        """D-01: the identical run at APPROVED IS offered for the record orphan too --
        the non-vacuous control for the record path."""
        candidate_run_pks = {c.run.pk for c in candidates_for_record(self.record)}
        self.assertIn(self.approved_run.pk, candidate_run_pks)

    def test_pending_review_run_still_offered_for_event(self):
        """D-01: a run still awaiting staff review IS offered for an event orphan -- an
        orphan matching a still-pending web submission is useful evidence that the
        submission is genuine, so hiding it would cost staff a two-step at review time."""
        candidate_run_pks = {c.run.pk for c in candidates_for_event(self.event)}
        self.assertIn(self.pending_review_run.pk, candidate_run_pks)

    def test_pending_review_run_still_offered_for_record(self):
        """D-01: the identical PENDING_REVIEW control for the record path."""
        candidate_run_pks = {c.run.pk for c in candidates_for_record(self.record)}
        self.assertIn(self.pending_review_run.pk, candidate_run_pks)

    def test_is_offered_candidate_refuses_a_rejected_run(self):
        """D-03/T-30-02: ``is_offered_candidate()`` re-derives eligibility from the database
        rather than trusting a submitted pk, so the attribution-decide view can never be
        tricked into confirming a rejected run via a crafted POST naming its pk. The
        identical run at APPROVED returns a real candidate -- the non-vacuous control."""
        self.assertIsNone(is_offered_candidate('event', self.event.pk, self.rejected_run.pk))
        approved_candidate = is_offered_candidate('event', self.event.pk, self.approved_run.pk)
        self.assertIsNotNone(approved_candidate)
        self.assertEqual(approved_candidate.run.pk, self.approved_run.pk)

    def test_confirmed_attribution_survives_its_run_being_rejected(self):
        """D-01/27-REVIEW IN-02: ``orphan_calendar_events()`` returns only un-attributed
        events, so the eligibility gates never see an already-linked event and cannot unlink
        one -- an attribution a staff member already confirmed stays confirmed if the run is
        rejected afterwards."""
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            target=self.run_target,
            telescope_instrument='2m0 2M0-SCICAM-MUSCAT',
            window_start=date(2026, 7, 20),
            window_end=date(2026, 7, 20),
            site=self.observatory,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        event = CalendarEvent.objects.create(
            title='Approval status gate confirmed-link event',
            start_time=datetime(2026, 7, 20, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 21, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=self.campaign,
        )
        meta = CalendarEventMeta.objects.create(event=event, run=run)

        run.approval_status = CampaignRun.ApprovalStatus.REJECTED
        run.save()

        self.assertNotIn(event.pk, {e.pk for e in orphan_calendar_events()})
        meta.refresh_from_db()
        self.assertEqual(meta.run_id, run.pk)


class TestCriterion5RealCase(TestCase):
    """ATTRIB-05, the acceptance test. An EQUIVALENT fixture, never live primary keys --
    RESEARCH.md's live-DB pass found one of the 11 real LCO queue events and one of the 11
    matching observation records already correctly/incorrectly linked, leaving 10 genuine
    orphans per side, not 11; this fixture does not assume 11 and does not "correct"
    CONTEXT.md's/ROADMAP's wording to match.

    A CampaignRun equivalent to the real pk=1 (FTS/MuSCAT4, 7-21 July, Siding Spring E10)
    must be offered -- in the High band, as the sole High candidate -- against ten LCO queue
    calendar events and ten LCO queue observation records, despite the mismatched instrument
    strings ('FTS/MuSCAT4' vs '2M0-SCICAM-MUSCAT') and a coarse aperture-only telescope
    label. If a candidate lands below High, the fix is to retune Task 1's weights/cut-points,
    never to loosen this test's assertions.
    """

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='Didymos 2026 (equivalent fixture)')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.record_owner = User.objects.create(username='criterion5-record-owner')

        cls.observatory = Observatory.objects.create(
            obscode='E10',
            name='Siding Spring-Faulkes Telescope South (equivalent fixture)',
            short_name='FTS (equivalent fixture)',
        )

        cls.campaign_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=cls.observatory,
            telescope_class='',  # D-06: a site-resolved run carries no class -- the real row's value
        )

        cls.events = []
        for i in range(10):
            start = datetime(2026, 7, 7 + i, 22, 0, tzinfo=dt_timezone.utc)
            end = datetime(2026, 7, 8 + i, 6, 0, tzinfo=dt_timezone.utc)
            event = CalendarEvent.objects.create(
                title=f'[QUEUED] 2m0 2M0-SCICAM-MUSCAT (night {i})',
                start_time=start,
                end_time=end,
                telescope='2m0',
                instrument='2M0-SCICAM-MUSCAT',
                target_list=cls.campaign,
            )
            CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)
            cls.events.append(event)

        # The one site-resolved-label variant among the real 11 (COJ-2m0) -- still an orphan.
        cls.site_resolved_event = CalendarEvent.objects.create(
            title='2m0 2M0-SCICAM-MUSCAT (site-resolved label)',
            start_time=datetime(2026, 7, 17, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 18, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=cls.campaign,
        )
        CalendarEventMeta.objects.create(event=cls.site_resolved_event, is_verified=True, run=None)

        cls.records = []
        for i in range(10):
            start = datetime(2026, 7, 7 + i, 22, 0)  # naive -- matches the real records' shape
            end = datetime(2026, 7, 8 + i, 6, 0)
            record = ObservationRecord.objects.create(
                target=cls.target,
                user=cls.record_owner,
                facility='LCO',
                observation_id=f'CRIT5-{i}',
                status='PENDING',
                parameters={
                    'instrument_type': '2M0-SCICAM-MUSCAT',
                    'start': start.isoformat(),
                    'end': end.isoformat(),
                },
                # scheduled_start left unset (None) -- the real records' common case.
            )
            cls.records.append(record)

    def test_every_orphan_calendar_event_offers_the_run_in_the_high_band_and_is_checkboxable(self):
        groups_by_pk = {g.orphan.pk: g for g in event_attribution_backlog()}
        for event in [*self.events, self.site_resolved_event]:
            group = groups_by_pk[event.pk]
            candidates_by_run = {c.run.pk: c for c in group.candidates}

            self.assertIn(self.campaign_run.pk, candidates_by_run)
            self.assertEqual(candidates_by_run[self.campaign_run.pk].band, BAND_HIGH)
            self.assertEqual(group.sole_high_candidate_pk, self.campaign_run.pk)

    def test_every_orphan_observation_record_offers_the_run_in_the_high_band_and_is_checkboxable(self):
        groups_by_pk = {g.orphan.pk: g for g in record_attribution_backlog()}
        for record in self.records:
            group = groups_by_pk[record.pk]
            candidates_by_run = {c.run.pk: c for c in group.candidates}

            self.assertIn(self.campaign_run.pk, candidates_by_run)
            self.assertEqual(candidates_by_run[self.campaign_run.pk].band, BAND_HIGH)
            self.assertEqual(group.sole_high_candidate_pk, self.campaign_run.pk)


class TestDismissalExclusion(TestCase):
    """A dismissed (orphan, run) pair disappears from that orphan's candidate list; the
    orphan's OTHER candidates survive; and an orphan whose every candidate is dismissed drops
    out of the backlog entirely while being counted by unattributable_orphan_count() (D-05,
    ATTRIB-06 -- this is what makes the queue drainable)."""

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='Dismissal Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.record_owner = User.objects.create(username='dismissal-record-owner')
        cls.observatory = Observatory.objects.create(obscode='E10', name='Dismissal Site', short_name='DS')

        cls.run_keep = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=cls.observatory,
        )
        cls.run_dismiss = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=cls.observatory,
        )

        cls.event = CalendarEvent.objects.create(
            title='Dismissal test event',
            start_time=datetime(2026, 7, 10, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 11, 6, 0, tzinfo=dt_timezone.utc),
            telescope='2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=cls.campaign,
        )
        CalendarEventMeta.objects.create(event=cls.event, run=None)

    def test_dismissed_pair_disappears_but_other_candidates_survive(self):
        CalendarEventDismissal.objects.create(event=self.event, run=self.run_dismiss)

        run_pks = {c.run.pk for c in candidates_for_event(self.event)}

        self.assertNotIn(self.run_dismiss.pk, run_pks)
        self.assertIn(self.run_keep.pk, run_pks)

    def test_orphan_with_every_candidate_dismissed_drops_from_backlog_and_is_counted_unattributable(self):
        CalendarEventDismissal.objects.create(event=self.event, run=self.run_keep)
        CalendarEventDismissal.objects.create(event=self.event, run=self.run_dismiss)

        self.assertEqual(candidates_for_event(self.event), [])

        backlog_pks = {g.orphan.pk for g in event_attribution_backlog()}
        self.assertNotIn(self.event.pk, backlog_pks)
        self.assertGreaterEqual(unattributable_orphan_count(), 1)

    def test_dismissed_pair_disappears_for_record_side_too(self):
        record = ObservationRecord.objects.create(
            target=self.target,
            user=self.record_owner,
            facility='LCO',
            observation_id='DISMISS-REC-1',
            status='PENDING',
            parameters={
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': '2026-07-10T22:00:00',
                'end': '2026-07-11T06:00:00',
            },
        )
        ObservationRecordDismissal.objects.create(observation_record=record, run=self.run_dismiss)

        run_pks = {c.run.pk for c in candidates_for_record(record)}

        self.assertNotIn(self.run_dismiss.pk, run_pks)
        self.assertIn(self.run_keep.pk, run_pks)


class TestCandidatesForEventNeverRaises(TestCase):
    """STATE decision 39-05 (Phase 41.1): ``candidates_for_event()`` says it never raises, so a
    value that is not a CalendarEvent -- the empty-string placeholder a template passes for a
    missing ``event``, or None -- gets ``[]`` instead of the ``ValueError`` the dismissal lookup
    used to raise."""

    def test_empty_string_placeholder_returns_empty_list(self):
        self.assertEqual(candidates_for_event(''), [])

    def test_none_returns_empty_list(self):
        self.assertEqual(candidates_for_event(None), [])


class TestOrphanQuerysets(TestCase):
    """RESEARCH.md Pitfall 2: an event with no CalendarEventMeta companion row at all is just
    as much an orphan as one whose companion row exists with run unset."""

    def test_event_with_no_calendar_event_meta_row_at_all_is_included(self):
        event = CalendarEvent.objects.create(
            title='Classical event, no companion row',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )

        self.assertIn(event.pk, {e.pk for e in orphan_calendar_events()})

    def test_event_whose_companion_row_has_a_run_is_excluded(self):
        campaign = TargetList.objects.create(name='Orphan Queryset Meta Campaign')
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
        )
        event = CalendarEvent.objects.create(
            title='Already attributed event',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=event, run=run)

        self.assertNotIn(event.pk, {e.pk for e in orphan_calendar_events()})

    def test_record_with_a_campaign_run_observation_row_is_excluded(self):
        campaign = TargetList.objects.create(name='Orphan Queryset Record Campaign')
        target = NonSiderealTargetFactory.create()
        user = User.objects.create(username='orphan-queryset-record-owner')
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
        )
        record = ObservationRecord.objects.create(
            target=target,
            user=user,
            facility='LCO',
            observation_id='ORPHANQ-1',
            status='PENDING',
            parameters={'proposal': 'TEST'},
        )
        CampaignRunObservation.objects.create(run=run, observation_record=record)

        self.assertNotIn(record.pk, {r.pk for r in orphan_observation_records()})

    def test_event_with_observation_record_but_no_run_is_excluded(self):
        """37.1 D-09 supersedes 33-CONTEXT D-15 for the event worklist: an event whose
        companion row has `observation_record` set (and `run` unset) is that record's own
        projected event, so it is never an event-side orphan -- it is attributed only through
        its record, which 35 D-08's `_sync_observation_attribution()` then carries to the
        event. Counting it here as well made the banner count each record+event pair twice."""
        target = NonSiderealTargetFactory.create()
        user = User.objects.create(username='orphan-queryset-observation-owner')
        record = ObservationRecord.objects.create(
            target=target,
            user=user,
            facility='LCO',
            observation_id='ORPHANQ-D15',
            status='PENDING',
            parameters={'proposal': 'TEST'},
        )
        event = CalendarEvent.objects.create(
            title='Observation-backed, unattributed event',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=event, run=None, observation_record=record)

        self.assertNotIn(event.pk, {e.pk for e in orphan_calendar_events()})

    def test_event_row_with_neither_run_nor_observation_record_is_still_included(self):
        event = CalendarEvent.objects.create(
            title='Hand-entered event with an empty companion row',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=event, run=None, observation_record=None)

        self.assertIn(event.pk, {e.pk for e in orphan_calendar_events()})


class TestRecordAndItsEventCountOnce(TestCase):
    """37.1 D-09/D-10: a record and the event the observation projector drew from it are ONE
    orphan in both shared counts, never two."""

    def _record_with_own_event(self, campaign=None):
        target = NonSiderealTargetFactory.create()
        if campaign is not None:
            campaign.targets.add(target)
        user = User.objects.create(username=f'count-once-owner-{target.pk}')
        record = ObservationRecord.objects.create(
            target=target,
            user=user,
            facility='LCO',
            observation_id=f'COUNTONCE-{target.pk}',
            status='PENDING',
            parameters={
                'proposal': 'TEST',
                'instrument_type': '2M0-SCICAM-MUSCAT',
                'start': datetime(2026, 7, 7, 22, 0).isoformat(),
                'end': datetime(2026, 7, 8, 6, 0).isoformat(),
            },
        )
        # The pair: the projector's post_save receiver drew exactly one event for this record.
        self.assertEqual(CalendarEventMeta.objects.filter(observation_record=record).count(), 1)
        return record

    def test_pair_with_a_candidate_run_counts_once(self):
        campaign = TargetList.objects.create(name='Count Once Campaign')
        CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
        )
        record = self._record_with_own_event(campaign)

        self.assertEqual(orphans_needing_attribution_count(), 1)
        self.assertIn(record.pk, {g.orphan.pk for g in record_attribution_backlog()})
        own_event_pk = CalendarEventMeta.objects.get(observation_record=record).event_id
        self.assertNotIn(own_event_pk, {g.orphan.pk for g in event_attribution_backlog()})

    def test_pair_with_no_candidate_run_counts_once(self):
        self._record_with_own_event()

        self.assertEqual(unattributable_orphan_count(), 1)


class TestSoleHighCandidateUnderBandFilter(TestCase):
    """28-REVIEW.md WR-02 regression: pins ``_sole_high_candidate_pk()``'s documented
    full-uncapped-candidate-list contract under a band filter, and keeps the backlog
    builders' display helper in agreement with
    ``campaign_views._is_sole_high_candidate()`` -- the server-side gate that actually
    authorises a bulk-confirm write, and which already re-derives from the unfiltered list.
    """

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='WR-02 Sole-High-Under-Band-Filter')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.observatory = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')
        cls.record_owner = User.objects.create(username='wr02-record-owner')

        # high_run: mirrors AttributionViewTestBase's/TestCriterion5RealCase's own High-band
        # fixture shape (matching site, fully-overlapping window).
        cls.high_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=cls.observatory,
            telescope_class='',  # D-06: a site-resolved run carries no class.
        )
        # medium_run: partial date overlap (missing the orphans' first day) plus an
        # unresolvable telescope string (no site, no aperture-derivable
        # telescope_instrument token) -- _medium_band_event()'s recipe
        # (test_campaign_attribution_views.py), applied to the RUN rather than the orphan,
        # per 28-06-PLAN.md Task 2c.
        cls.medium_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='SCICAM-MUSCAT (site unresolved)',
            window_start=date(2026, 7, 8),
            window_end=date(2026, 7, 21),
            site=None,
            telescope_class='',
        )

        cls.event = CalendarEvent.objects.create(
            title='[QUEUED] 2m0 2M0-SCICAM-MUSCAT (WR-02 fixture)',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=cls.campaign,
        )
        CalendarEventMeta.objects.create(event=cls.event, is_verified=False, run=None)

        # 34-01: the observation projector's post_save receiver now fires for every
        # ObservationRecord save, and would auto-create a second orphan CalendarEvent for
        # this fixture record (same window/instrument as cls.event above), silently doubling
        # event_attribution_backlog()'s group count for tests that never asked for a second
        # event. Disconnect it around this one fixture-creation call -- this class predates
        # the projector and tests attribution scoring in isolation, not the projector itself.
        post_save.disconnect(
            receiver_on_record_save,
            sender=ObservationRecord,
            dispatch_uid='solsys_code.observation_projector.post_save',
        )
        try:
            cls.record = ObservationRecord.objects.create(
                target=cls.target,
                user=cls.record_owner,
                facility='LCO',
                observation_id='WR02-1',
                status='PENDING',
                parameters={
                    'instrument_type': '2M0-SCICAM-MUSCAT',
                    'start': datetime(2026, 7, 7, 22, 0).isoformat(),
                    'end': datetime(2026, 7, 8, 6, 0).isoformat(),
                },
            )
        finally:
            post_save.connect(
                receiver_on_record_save,
                sender=ObservationRecord,
                weak=False,
                dispatch_uid='solsys_code.observation_projector.post_save',
            )

    def test_precondition_the_fixture_really_produces_one_high_and_one_medium_candidate(self):
        candidates = candidates_for_event(self.event)
        self.assertEqual(len(candidates), 2)
        bands_by_run = {c.run.pk: c.band for c in candidates}
        self.assertEqual(bands_by_run[self.high_run.pk], BAND_HIGH)
        self.assertEqual(bands_by_run[self.medium_run.pk], BAND_MEDIUM)

    def test_sole_high_candidate_pk_survives_a_medium_band_filter_for_events(self):
        groups = event_attribution_backlog(band=BAND_MEDIUM)
        self.assertEqual(len(groups), 1)
        group = groups[0]
        # Pre-fix, this was None -- _sole_high_candidate_pk() received only the band-filtered
        # (Medium-only) list, which contains no High-band candidate at all.
        self.assertEqual(group.sole_high_candidate_pk, self.high_run.pk)
        # The filter itself must still work: only the Medium candidate is displayed.
        self.assertEqual({c.run.pk for c in group.candidates}, {self.medium_run.pk})

    def test_sole_high_candidate_pk_survives_a_medium_band_filter_for_records(self):
        groups = record_attribution_backlog(band=BAND_MEDIUM)
        self.assertEqual(len(groups), 1)
        group = groups[0]
        self.assertEqual(group.sole_high_candidate_pk, self.high_run.pk)
        self.assertEqual({c.run.pk for c in group.candidates}, {self.medium_run.pk})

    def test_unfiltered_and_high_filtered_backlogs_are_unchanged(self):
        # Proves the fix does not alter the two views that already behaved correctly.
        unfiltered_groups = {g.orphan.pk: g for g in event_attribution_backlog()}
        high_groups = {g.orphan.pk: g for g in event_attribution_backlog(band=BAND_HIGH)}
        self.assertEqual(unfiltered_groups[self.event.pk].sole_high_candidate_pk, self.high_run.pk)
        self.assertEqual(high_groups[self.event.pk].sole_high_candidate_pk, self.high_run.pk)


class TestRequestTokenTelescopeEvidence(TestCase):
    """FIX-12 (UI-SPEC F4, RESEARCH P5): the projector writes request tokens such as 'LCO-1m0' and
    'LSC-1m0' to ``CalendarEvent.telescope``, which feeds the attribution queue's ``Telescope:``
    evidence. 'LCO' is not a site code, so an 'LCO-<class>' event makes no site claim and reads its own
    aperture class from the token (IN-03). A ``<SITE>-<class>`` token whose (site, class) pair is in
    ``LCO_SITE_CLASS_OBSCODES`` reaches the site tier (41.1-17): a run at one of the pair's listed
    telescopes scores SITE, a run at a telescope listed under another pair scores NONE, and a run at
    an obscode the table does not list falls back to the aperture comparison with the site clause
    prefixed. Fixture obscodes are read from the table, never typed as literals."""

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='FIX-12 Evidence Campaign')
        cls.coj_obscode = sorted(LCO_SITE_CLASS_OBSCODES[('coj', '2m0')])[0]
        cls.lsc_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])
        cls.cpt_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('cpt', '1m0')])
        cls.coj = Observatory.objects.create(obscode=cls.coj_obscode, name='Siding Spring 2m', short_name='FTS')
        cls.lsc = Observatory.objects.create(
            obscode=cls.lsc_obscodes[0], name='Cerro Tololo 1m first listed', short_name='LSC-1m0'
        )
        cls.cpt = Observatory.objects.create(
            obscode=cls.cpt_obscodes[0], name='Sutherland 1m first listed', short_name='CPT-1m0'
        )
        cls.unlisted_obscode = '809'
        assert cls.unlisted_obscode not in LCO_OBSCODE_SITE_CLASS
        cls.unlisted = Observatory.objects.create(
            obscode=cls.unlisted_obscode, name='La Silla (not an LCO telescope)', short_name='LS'
        )

    def _run(self, telescope_instrument, site=None, telescope_class=''):
        return CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument=telescope_instrument,
            telescope_class=telescope_class,
            window_start=None,
            window_end=None,
            site=site,
        )

    @staticmethod
    def _listing(site, aperture):
        return ', '.join(sorted(LCO_SITE_CLASS_OBSCODES[(site, aperture)]))

    def test_lco_token_reads_its_own_class_with_no_site_claim(self):
        run = self._run('LCO 1m0 network')
        score, evidence = telescope_match_score(run, 'LCO-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertEqual(evidence, "orphan aperture class '1m0' matches the run's aperture class '1m0'")

    def test_lco_token_is_never_read_as_a_site_code_even_against_a_sited_run(self):
        run = self._run('LCO 1m0 network', site=self.coj, telescope_class='1m0')
        score, evidence = telescope_match_score(run, 'LCO-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertNotIn('site code', evidence)
        self.assertNotIn('obscode', evidence)

    def test_lco_token_against_a_different_class_is_an_aperture_mismatch(self):
        run = self._run('LCO 2m0 network')
        score, evidence = telescope_match_score(run, 'LCO-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)
        self.assertEqual(evidence, "orphan aperture class '1m0' differs from the run's aperture class '2m0'")

    def test_lsc_token_matches_a_run_at_a_listed_lsc_1m0_telescope(self):
        """FIX-12 (41.1-VERIFICATION gap 1): 'LSC-1m0' against a run at an LSC 1m0 obscode is a
        site-level match, and the evidence names the pair's sorted obscodes and the run's own."""
        run = self._run('LSC 1m0', site=self.lsc, telescope_class='1m0')
        score, evidence = telescope_match_score(run, 'LSC-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_SITE)
        self.assertEqual(
            evidence,
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}, "
            f"which include the run's site obscode {self.lsc_obscodes[0]}",
        )

    def test_lsc_token_against_a_run_at_another_listed_telescope_is_a_mismatch(self):
        """A run at a CPT 1m0 telescope is listed under another pair, so it is a positive mismatch."""
        run = self._run('CPT 1m0', site=self.cpt, telescope_class='1m0')
        score, evidence = telescope_match_score(run, 'LSC-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)
        self.assertEqual(
            evidence,
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}, "
            f"none of which is the run's site obscode {self.cpt_obscodes[0]} (listed for 'cpt' 1m0)",
        )

    def test_lsc_token_against_an_unlisted_obscode_falls_back_to_the_aperture_comparison(self):
        """Softened rule: an obscode the table does not list (a new LCO dome, or a non-LCO site) costs
        precision, never a wrong mismatch -- aperture comparison, with the site clause prefixed."""
        run = self._run('LS 1m0', site=self.unlisted, telescope_class='1m0')
        score, evidence = telescope_match_score(run, 'LSC-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertEqual(
            evidence,
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}; "
            f"the run's site obscode {self.unlisted_obscode} is not a listed LCO telescope, so the aperture "
            "classes are compared: orphan aperture class '1m0' matches the run's aperture class '1m0'",
        )

    def test_a_run_with_no_site_falls_through_with_no_site_prefix(self):
        run = self._run('LSC 1m0 network', telescope_class='1m0')
        score, evidence = telescope_match_score(run, 'LSC-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertEqual(evidence, "orphan aperture class '1m0' matches the run's aperture class '1m0'")

    def test_a_pair_not_in_the_table_falls_through_with_no_site_prefix(self):
        """'XYZ-1m0' is not an LCO site and ('sor', '4m0') is not a listed pair (SOAR is not an LCO
        telescope): both skip the site tier and carry no step-2 clause. They differ in the class step 4
        reads (IN-03): 'SOR-4m0' names a recognised site, so its own class ('4m0') is read and differs
        from the run's '1m0', whereas 'XYZ-1m0' names no LCO site and keeps the instrument fallback
        ('1m0'). (Before Phase 42.1 this case used 'OGG-0m4'; that pair is now listed, see the test
        below.)"""
        run = self._run('Some 1m0 run', site=self.cpt, telescope_class='1m0')
        expected = {
            'XYZ-1m0': (
                TELESCOPE_MATCH_APERTURE_ONLY,
                "orphan aperture class '1m0' matches the run's aperture class '1m0'",
            ),
            'SOR-4m0': (
                TELESCOPE_MATCH_NONE,
                "orphan aperture class '4m0' differs from the run's aperture class '1m0'",
            ),
        }
        for token, (expected_score, expected_evidence) in expected.items():
            with self.subTest(token=token):
                score, evidence = telescope_match_score(run, token, '1M0-SCICAM-SINISTRO')
                self.assertEqual(score, expected_score)
                self.assertEqual(evidence, expected_evidence)
                self.assertNotIn('LCO site code', evidence)
                self.assertNotIn('not a listed LCO telescope', evidence)

    def test_a_0m4_token_reaches_the_site_tier_now_that_its_pair_is_listed(self):
        """42.1 D-18: ('ogg', '0m4') is listed (T03, T04), so an 'OGG-0m4' token matches a run at one of
        its telescopes and is a positive mismatch against a run at a telescope listed under another pair."""
        t03 = Observatory.objects.create(obscode='T03', name='Haleakala-LCO Clamshell #3', short_name='OGG-0m4')
        match, match_evidence = telescope_match_score(
            self._run('OGG 0m4 clamshell', site=t03, telescope_class='0m4'), 'OGG-0m4', '0M4-SCICAM-QHY'
        )
        self.assertEqual(match, TELESCOPE_MATCH_SITE)
        self.assertIn("orphan LCO site code 'ogg' (0m4) resolves to obscodes T03, T04", match_evidence)
        mismatch, mismatch_evidence = telescope_match_score(
            self._run('CPT 1m0', site=self.cpt, telescope_class='1m0'), 'OGG-0m4', '0M4-SCICAM-QHY'
        )
        self.assertEqual(mismatch, TELESCOPE_MATCH_NONE)
        self.assertEqual(
            mismatch_evidence,
            "orphan LCO site code 'ogg' (0m4) resolves to obscodes T03, T04, "
            f"none of which is the run's site obscode {self.cpt_obscodes[0]} (listed for 'cpt' 1m0)",
        )

    def test_coj_2m0_token_keeps_its_site_level_outcomes(self):
        """'COJ-2m0' names the FTS 2m0: SITE at its own obscode, NONE at a telescope listed under another pair."""
        match, _ = telescope_match_score(self._run('FTS 2m0', site=self.coj), 'COJ-2m0', '2M0-SCICAM-MUSCAT')
        mismatch, _ = telescope_match_score(self._run('CPT 1m0', site=self.cpt), 'COJ-2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(match, TELESCOPE_MATCH_SITE)
        self.assertEqual(mismatch, TELESCOPE_MATCH_NONE)

    def test_the_queue_candidate_carries_the_lco_token_evidence(self):
        """End to end: an 'LCO-1m0' event's queue candidate shows the aperture evidence."""
        run = self._run('LCO 1m0 network')
        event = CalendarEvent.objects.create(
            title='[Q] LCO-1m0 FIX-12 evidence target',
            start_time=datetime(2026, 9, 1, 0, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 0, 0, tzinfo=dt_timezone.utc),
            telescope='LCO-1m0',
            instrument='1M0-SCICAM-SINISTRO',
            target_list=self.campaign,
        )
        candidates = candidates_for_event(event)
        self.assertEqual([c.run.pk for c in candidates], [run.pk])
        self.assertEqual(
            candidates[0].telescope_evidence, "orphan aperture class '1m0' matches the run's aperture class '1m0'"
        )

    def test_the_queue_candidate_for_an_lsc_event_carries_the_site_tier_evidence(self):
        """UI-SPEC F4 (resolved): an 'LSC-1m0' event's queue candidate names the LSC 1m0 obscodes."""
        run = self._run('LSC 1m0', site=self.lsc, telescope_class='1m0')
        event = CalendarEvent.objects.create(
            title='[Q] LSC-1m0 FIX-12 site tier target',
            start_time=datetime(2026, 9, 1, 0, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 0, 0, tzinfo=dt_timezone.utc),
            telescope='LSC-1m0',
            instrument='1M0-SCICAM-SINISTRO',
            target_list=self.campaign,
        )
        candidates = candidates_for_event(event)
        self.assertEqual([c.run.pk for c in candidates], [run.pk])
        self.assertEqual(
            candidates[0].telescope_evidence,
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}, "
            f"which include the run's site obscode {self.lsc_obscodes[0]}",
        )

    def test_coj_1m0_no_longer_matches_the_fts_2m0(self):
        """41.1-VERIFICATION gap 1 re-check: E10 is the FTS 2m0, listed under ('coj', '2m0'), so a
        'COJ-1m0' event against a run at E10 is a mismatch, and against each COJ 1m0 telescope a
        site-level match. 'COJ-2m0' against E10 stays a site-level match."""
        coj_1m0 = sorted(LCO_SITE_CLASS_OBSCODES[('coj', '1m0')])
        fts_run = self._run('FTS 2m0', site=self.coj)
        score, evidence = telescope_match_score(fts_run, 'COJ-1m0', '1M0-SCICAM-SINISTRO')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)
        self.assertEqual(
            evidence,
            f"orphan LCO site code 'coj' (1m0) resolves to obscodes {self._listing('coj', '1m0')}, "
            f"none of which is the run's site obscode {self.coj_obscode} (listed for 'coj' 2m0)",
        )
        for obscode in coj_1m0:
            with self.subTest(obscode=obscode):
                site = Observatory.objects.create(obscode=obscode, name=f'COJ 1m0 {obscode}', short_name=obscode)
                run = self._run(f'COJ 1m0 {obscode}', site=site, telescope_class='1m0')
                score, evidence = telescope_match_score(run, 'COJ-1m0', '1M0-SCICAM-SINISTRO')
                self.assertEqual(score, TELESCOPE_MATCH_SITE)
                self.assertEqual(
                    evidence,
                    f"orphan LCO site code 'coj' (1m0) resolves to obscodes {self._listing('coj', '1m0')}, "
                    f"which include the run's site obscode {obscode}",
                )
        score, _ = telescope_match_score(fts_run, 'COJ-2m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_SITE)

    def test_every_listed_pair_scores_site_none_and_falls_through_for_its_obscodes(self):
        """Per approved pair: each member obscode -> SITE; an obscode listed under another pair -> NONE;
        an obscode the table does not list -> the aperture comparison with the step-2 prefix."""
        for (site_code, aperture), members in LCO_SITE_CLASS_OBSCODES.items():
            token = f'{site_code.upper()}-{aperture}'
            other = sorted(o for o, pair in LCO_OBSCODE_SITE_CLASS.items() if pair != (site_code, aperture))[0]
            for obscode in sorted(members):
                with self.subTest(token=token, obscode=obscode, outcome='site'):
                    observatory, _ = Observatory.objects.get_or_create(
                        obscode=obscode, defaults={'name': f'{obscode} fixture', 'short_name': obscode}
                    )
                    run = self._run(f'{token} run at {obscode}', site=observatory, telescope_class=aperture)
                    score, _evidence = telescope_match_score(run, token, '1M0-SCICAM-SINISTRO')
                    self.assertEqual(score, TELESCOPE_MATCH_SITE)
            with self.subTest(token=token, obscode=other, outcome='none'):
                observatory, _ = Observatory.objects.get_or_create(
                    obscode=other, defaults={'name': f'{other} fixture', 'short_name': other}
                )
                run = self._run(f'{token} run at {other}', site=observatory, telescope_class=aperture)
                score, evidence = telescope_match_score(run, token, '1M0-SCICAM-SINISTRO')
                self.assertEqual(score, TELESCOPE_MATCH_NONE)
                self.assertIn(f'(listed for {LCO_OBSCODE_SITE_CLASS[other][0]!r}', evidence)
            with self.subTest(token=token, outcome='unlisted'):
                run = self._run(f'{token} run at {self.unlisted_obscode}', site=self.unlisted, telescope_class=aperture)
                score, evidence = telescope_match_score(run, token, f'{aperture.upper()}-SCICAM')
                self.assertIn('is not a listed LCO telescope, so the aperture classes are compared: ', evidence)
                self.assertNotEqual(score, TELESCOPE_MATCH_SITE)


class TestLcoTelescopeTable(TestCase):
    """41.1-17 (FIX-12) invariants on the (site, class) LCO telescope sets, so a later singular
    shortcut (one obscode per site) cannot slip back in unnoticed."""

    # The pairs the developer approved at 41.1-17's blocking checkpoint (decided_at 2026-10-15T01:40:42Z).
    APPROVED_PAIRS = {
        ('coj', '1m0'),
        ('lsc', '1m0'),
        ('cpt', '1m0'),
        ('tfn', '1m0'),
        ('elp', '1m0'),
        ('coj', '2m0'),
        ('ogg', '2m0'),
        # The six 0.4-metre pairs: the developer confirmed each list on 2026-12-17 (42.1 D-18).
        ('coj', '0m4'),
        ('ogg', '0m4'),
        ('elp', '0m4'),
        ('lsc', '0m4'),
        ('cpt', '0m4'),
        ('tfn', '0m4'),
    }

    # The 0.4-metre sets exactly as the developer confirmed them on 2026-12-17 (42.1 D-18).
    CONFIRMED_0M4_SETS = {
        ('coj', '0m4'): {'Q58', 'Q59'},
        ('ogg', '0m4'): {'T03', 'T04'},
        ('elp', '0m4'): {'V38', 'V45', 'V47'},
        ('lsc', '0m4'): {'W79', 'W89'},
        ('cpt', '0m4'): {'L09'},
        ('tfn', '0m4'): {'Z17', 'Z21'},
    }

    def test_the_covered_pairs_are_exactly_the_developer_approved_set(self):
        self.assertEqual(set(LCO_SITE_CLASS_OBSCODES), self.APPROVED_PAIRS)

    def test_the_0m4_sets_are_the_developer_confirmed_lists(self):
        for pair, expected in self.CONFIRMED_0M4_SETS.items():
            with self.subTest(pair=pair):
                self.assertEqual(set(LCO_SITE_CLASS_OBSCODES[pair]), expected)
        self.assertEqual(len(LCO_SITE_CLASS_OBSCODES), 13)
        self.assertEqual(len(LCO_OBSCODE_SITE_CLASS), 26)

    def test_every_lco_site_telescope_map_pair_is_listed(self):
        # Every LCO telescope pair has its set; SOAR (('sor', '4m0')) is the one non-LCO key.
        self.assertEqual(set(LCO_SITE_CLASS_OBSCODES), set(SITE_TELESCOPE_MAP) - {('sor', '4m0')})

    def test_every_pair_is_a_site_telescope_map_key(self):
        for pair in LCO_SITE_CLASS_OBSCODES:
            with self.subTest(pair=pair):
                self.assertIn(pair, SITE_TELESCOPE_MAP)

    def test_the_sets_are_non_empty_and_disjoint(self):
        all_obscodes = [obscode for obscodes in LCO_SITE_CLASS_OBSCODES.values() for obscode in obscodes]
        self.assertTrue(all(LCO_SITE_CLASS_OBSCODES.values()))
        self.assertEqual(len(all_obscodes), len(set(all_obscodes)))

    def test_the_obscode_view_is_the_exact_inverse_of_the_sets(self):
        self.assertEqual(
            {pair: {o for o, p in LCO_OBSCODE_SITE_CLASS.items() if p == pair} for pair in LCO_SITE_CLASS_OBSCODES},
            {pair: set(obscodes) for pair, obscodes in LCO_SITE_CLASS_OBSCODES.items()},
        )
        self.assertEqual(
            len(LCO_OBSCODE_SITE_CLASS), sum(len(obscodes) for obscodes in LCO_SITE_CLASS_OBSCODES.values())
        )

    def test_the_ftn_and_fts_obscodes_sit_at_the_pairs_whose_labels_they_are(self):
        for label, pair in (('FTN', ('ogg', '2m0')), ('FTS', ('coj', '2m0'))):
            with self.subTest(label=label):
                self.assertEqual(SITE_TELESCOPE_MAP[pair], label)
                self.assertEqual(LCO_OBSCODE_SITE_CLASS[OBSERVED_TELESCOPE_OBSCODES[label]], pair)

    def test_soar_is_not_an_lco_site_and_is_not_listed(self):
        self.assertNotIn(OBSERVED_TELESCOPE_OBSCODES['SOAR'], LCO_OBSCODE_SITE_CLASS)


class TestRecordTelescopeToken(TestCase):
    """41.1-19 (WR-06; FIX-12): the record worklist scores a record with its own telescope token --
    its own calendar event's ``telescope``, or the one ``observation_projector.telescope_token()``
    derives when it has no event -- so a real ``LSC-1m0`` record reaches the site tier. Fixture
    obscodes are read from ``LCO_SITE_CLASS_OBSCODES``, never typed as literals."""

    INSTRUMENT = '1M0-SCICAM-SINISTRO'

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='WR-06 Record Token Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.owner = User.objects.create(username='wr06-record-owner')
        cls.lsc_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])
        cls.cpt_obscodes = sorted(LCO_SITE_CLASS_OBSCODES[('cpt', '1m0')])
        cls.lsc_site = Observatory.objects.create(
            obscode=cls.lsc_obscodes[0], name='Cerro Tololo 1m first listed', short_name='LSC-1m0'
        )
        cls.cpt_site = Observatory.objects.create(
            obscode=cls.cpt_obscodes[0], name='Sutherland 1m first listed', short_name='CPT-1m0'
        )
        # Windows overlap the records' 2026-09-01..2026-09-02 window so a NONE run still scores above zero.
        cls.lsc_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='LSC 1m0 SINISTRO',
            telescope_class='1m0',
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 2),
            site=cls.lsc_site,
        )
        cls.cpt_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='CPT 1m0 SINISTRO',
            telescope_class='1m0',
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 2),
            site=cls.cpt_site,
        )

    @staticmethod
    def _listing(site, aperture):
        return ', '.join(sorted(LCO_SITE_CLASS_OBSCODES[(site, aperture)]))

    @property
    def lsc_site_evidence(self):
        return (
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}, "
            f"which include the run's site obscode {self.lsc_obscodes[0]}"
        )

    @property
    def cpt_none_evidence(self):
        return (
            f"orphan LCO site code 'lsc' (1m0) resolves to obscodes {self._listing('lsc', '1m0')}, "
            f"none of which is the run's site obscode {self.cpt_obscodes[0]} (listed for 'cpt' 1m0)"
        )

    def _parameters(self, **extra):
        parameters = {
            'proposal': 'TEST',
            'instrument_type': self.INSTRUMENT,
            'start': datetime(2026, 9, 1, 22, 0).isoformat(),
            'end': datetime(2026, 9, 2, 6, 0).isoformat(),
        }
        parameters.update(extra)
        return parameters

    def _record(self, observation_id, *, facility='LCO', status='PENDING', parameters=None, **fields):
        return ObservationRecord.objects.create(
            target=self.target,
            user=self.owner,
            facility=facility,
            observation_id=observation_id,
            status=status,
            parameters=self._parameters() if parameters is None else parameters,
            **fields,
        )

    def _record_without_event(
        self, observation_id, *, facility='LCO', status='PENDING', parameters=None, target=None, **fields
    ):
        """bulk_create sends no post_save, so the projector draws no event for the record."""
        record = ObservationRecord(
            target=self.target if target is None else target,
            user=self.owner,
            facility=facility,
            observation_id=observation_id,
            status=status,
            parameters=self._parameters() if parameters is None else parameters,
            **fields,
        )
        ObservationRecord.objects.bulk_create([record])
        return ObservationRecord.objects.get(observation_id=observation_id)

    def _by_run(self, candidates):
        return {c.run.pk: c for c in candidates}

    def test_a_record_restricted_to_lsc_reaches_the_site_tier_end_to_end(self):
        record = self._record('WR06-LSC', parameters=self._parameters(request_site='lsc'))
        self.assertEqual(CalendarEventMeta.objects.get(observation_record=record).event.telescope, 'LSC-1m0')

        self.assertEqual(record_telescope_token(record, self.INSTRUMENT), 'LSC-1m0')
        by_run = self._by_run(candidates_for_record(record))

        self.assertEqual(by_run[self.lsc_run.pk].telescope_evidence, self.lsc_site_evidence)
        self.assertEqual(by_run[self.cpt_run.pk].telescope_evidence, self.cpt_none_evidence)
        self.assertEqual(telescope_match_score(self.lsc_run, 'LSC-1m0', self.INSTRUMENT)[0], TELESCOPE_MATCH_SITE)
        self.assertEqual(telescope_match_score(self.cpt_run, 'LSC-1m0', self.INSTRUMENT)[0], TELESCOPE_MATCH_NONE)

    def test_the_backlog_and_is_offered_candidate_carry_the_same_evidence(self):
        record = self._record('WR06-BACKLOG', parameters=self._parameters(request_site='lsc'))

        groups = {g.orphan.pk: g for g in record_attribution_backlog()}
        by_run = self._by_run(groups[record.pk].candidates)
        self.assertEqual(by_run[self.lsc_run.pk].telescope_evidence, self.lsc_site_evidence)
        self.assertEqual(by_run[self.cpt_run.pk].telescope_evidence, self.cpt_none_evidence)

        offered = is_offered_candidate('record', record.pk, self.lsc_run.pk)
        self.assertEqual(offered.telescope_evidence, self.lsc_site_evidence)

    def test_a_token_changed_after_the_page_render_is_re_read_when_the_post_is_checked(self):
        """Edge FIX-12 concurrency: nothing is cached across the render and the POST."""
        record = self._record('WR06-POST', parameters=self._parameters(request_site='lsc'))
        before = is_offered_candidate('record', record.pk, self.lsc_run.pk)
        self.assertEqual(before.telescope_evidence, self.lsc_site_evidence)

        event_pk = CalendarEventMeta.objects.get(observation_record=record).event_id
        CalendarEvent.objects.filter(pk=event_pk).update(telescope='LCO-1m0')

        after = is_offered_candidate('record', record.pk, self.lsc_run.pk)
        self.assertEqual(after.telescope_evidence, "orphan aperture class '1m0' matches the run's aperture class '1m0'")

    def test_the_records_own_event_token_wins(self):
        record = self._record('WR06-EVENT-WINS')
        event_pk = CalendarEventMeta.objects.get(observation_record=record).event_id
        self.assertEqual(CalendarEvent.objects.get(pk=event_pk).telescope, 'LCO-1m0')
        CalendarEvent.objects.filter(pk=event_pk).update(telescope='LSC-1m0')

        record = ObservationRecord.objects.get(pk=record.pk)
        self.assertEqual(record_telescope_token(record, self.INSTRUMENT), 'LSC-1m0')
        by_run = self._by_run(candidates_for_record(record))
        self.assertEqual(by_run[self.lsc_run.pk].telescope_evidence, self.lsc_site_evidence)

    def test_a_blank_event_telescope_falls_through_to_the_derived_token(self):
        record = self._record('WR06-BLANK', parameters=self._parameters(request_site='lsc'))
        event_pk = CalendarEventMeta.objects.get(observation_record=record).event_id
        CalendarEvent.objects.filter(pk=event_pk).update(telescope='  ')

        record = ObservationRecord.objects.get(pk=record.pk)
        self.assertEqual(record_telescope_token(record, self.INSTRUMENT), 'LSC-1m0')

    def test_a_cancelled_record_with_no_event_is_scored_with_the_derived_token(self):
        record = self._record('WR06-CANCELLED', status='CANCELED', parameters=self._parameters(request_site='lsc'))
        self.assertFalse(CalendarEventMeta.objects.filter(observation_record=record).exists())

        self.assertEqual(record_telescope_token(record, self.INSTRUMENT), 'LSC-1m0')
        by_run = self._by_run(candidates_for_record(record))
        self.assertEqual(by_run[self.lsc_run.pk].telescope_evidence, self.lsc_site_evidence)

    def test_an_unrestricted_queued_record_reads_the_aperture_comparison(self):
        record = self._record('WR06-QUEUED')

        self.assertEqual(record_telescope_token(record, self.INSTRUMENT), 'LCO-1m0')
        for candidate in candidates_for_record(record):
            with self.subTest(run=candidate.run.pk):
                self.assertEqual(
                    candidate.telescope_evidence,
                    telescope_match_score(candidate.run, None, self.INSTRUMENT)[1],
                )

    def test_a_record_with_no_derivable_token_keeps_the_token_less_comparison(self):
        gem = self._record('WR06-GEM', facility='GEM')
        no_instrument = self._record_without_event(
            'WR06-NO-INSTRUMENT',
            parameters={'start': datetime(2026, 9, 1, 22, 0).isoformat(), 'request_site': 'lsc'},
        )
        for record, instrument in ((gem, self.INSTRUMENT), (no_instrument, None)):
            with self.subTest(observation_id=record.observation_id):
                self.assertIsNone(record_telescope_token(record, instrument))
                candidates = candidates_for_record(record)
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertEqual(
                        candidate.telescope_evidence,
                        telescope_match_score(candidate.run, None, instrument)[1],
                    )

    def test_the_derived_token_is_the_projectors_own(self):
        """Parity: for a record with no event, the record path's token IS the projector's telescope_token().

        Each record maps to a literal token, so no expected value is recomputed through the implementation's
        own call chain (IN-04)."""
        records = {
            'restricted': (
                self._record_without_event('WR06-P-RESTRICTED', parameters=self._parameters(request_site='lsc')),
                'LSC-1m0',
            ),
            'unrestricted': (self._record_without_event('WR06-P-UNRESTRICTED'), 'LCO-1m0'),
            'observed': (
                self._record_without_event(
                    'WR06-P-OBSERVED',
                    status='COMPLETED',
                    parameters=self._parameters(request_site='lsc', observed_site='cpt', observed_telescope='1m0a'),
                ),
                'CPT-1m0',
            ),
            'soar': (
                self._record_without_event(
                    'WR06-P-SOAR', facility='SOAR', parameters=self._parameters(instrument_type='SOAR_GHTS_REDCAM')
                ),
                'SOAR',
            ),
        }
        for name, (record, literal) in records.items():
            with self.subTest(record=name):
                self.assertFalse(CalendarEventMeta.objects.filter(observation_record=record).exists())
                instrument = extract_instrument(record.parameters)
                self.assertEqual(record_telescope_token(record, instrument), literal)
                self.assertEqual(telescope_token(record, stage_for(record, facility_for(record)), instrument), literal)

    def test_a_prefetched_record_reads_its_token_without_a_calendar_query(self):
        record = self._record('WR06-QUERIES', parameters=self._parameters(request_site='lsc'))
        prefetched = (
            orphan_observation_records().select_related('target', 'calendar_event_meta__event').get(pk=record.pk)
        )

        with CaptureQueriesContext(connection) as queries:
            candidates = candidates_for_record(prefetched)

        self.assertTrue(candidates)
        sql = ' '.join(q['sql'] for q in queries.captured_queries)
        self.assertNotIn('tom_calendar_calendarevent', sql)
        self.assertNotIn('solsys_code_calendareventmeta', sql)

    def test_the_prefixed_indeterminate_wording_no_longer_contradicts_itself(self):
        """IN-10: a site clause followed by an unresolved comparison names what is unresolved."""
        unlisted = Observatory.objects.create(obscode='809', name='La Silla (not an LCO telescope)', short_name='LS')
        self.assertNotIn('809', LCO_OBSCODE_SITE_CLASS)
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='no aperture token here',
            telescope_class='',
            site_raw='',
            window_start=None,
            window_end=None,
            site=unlisted,
        )
        score, evidence = telescope_match_score(run, 'COJ-1m0', self.INSTRUMENT)
        self.assertEqual(score, TELESCOPE_MATCH_INDETERMINATE)
        self.assertTrue(
            evidence.endswith(
                "so the aperture classes are compared: the orphan's and the run's aperture classes "
                'could not both be resolved'
            ),
            evidence,
        )
        # The unprefixed wording is unchanged.
        bare_score, bare_evidence = telescope_match_score(run, None, None)
        self.assertEqual(bare_score, TELESCOPE_MATCH_INDETERMINATE)
        self.assertEqual(
            bare_evidence,
            "neither the orphan's telescope/site nor the run's telescope class could be resolved for comparison",
        )

    def _malformed_records(self, target):
        """Two records with no event, as the projector leaves them: a numeric and a list instrument."""
        return [
            self._record_without_event(
                'WR01-INT',
                parameters=self._parameters(instrument_type=123),
                target=target,
            ),
            self._record_without_event(
                'WR01-LIST',
                parameters=self._parameters(instrument_type=['x']),
                target=target,
            ),
        ]

    def test_a_non_string_instrument_gets_no_token_and_never_raises(self):
        """WR-01 (41.1-VERIFICATION.md): ``record_telescope_token()`` says it never raises."""
        for record in self._malformed_records(self.target):
            with self.subTest(observation_id=record.observation_id):
                self.assertIsNone(record_telescope_token(record, extract_instrument(record.parameters)))
        list_parameters = self._record_without_event('WR01-PARAMS-LIST', parameters=['x'])
        self.assertIsNone(record_telescope_token(list_parameters, self.INSTRUMENT))

    def test_a_failing_derivation_returns_none_and_logs_only_the_exception_class(self):
        """T-41.1-63: an unreadable stored observed site costs the token, and the log line carries no data."""
        record = self._record_without_event(
            'WR01-OBSERVED-LIST',
            status='COMPLETED',
            parameters=self._parameters(observed_site=['cpt'], observed_telescope='1m0a'),
        )
        with self.assertLogs('solsys_code.campaign_attribution', level='DEBUG') as captured:
            token = record_telescope_token(record, self.INSTRUMENT)
        self.assertIsNone(token)
        self.assertEqual(
            captured.output,
            [
                'DEBUG:solsys_code.campaign_attribution:'
                f'record_telescope_token: no token for record pk={record.pk}: TypeError'
            ],
        )

    def test_malformed_records_with_no_eligible_run_break_no_page(self):
        """T-41.1-62: two malformed orphans on a target in no campaign leave every page and count working."""
        uncampaigned = NonSiderealTargetFactory.create()
        records = self._malformed_records(uncampaigned)

        grouped = {group.orphan.pk for group in record_attribution_backlog()}
        self.assertFalse(grouped & {record.pk for record in records})
        self.assertGreaterEqual(unattributable_orphan_count(), 2)
        self.assertIsInstance(orphans_needing_attribution_count(), int)

        self.assertEqual(self.client.get(reverse('campaigns:list')).status_code, 200)
        staff = User.objects.create_user(username='wr01-staff', password='pw', is_staff=True)
        self.client.force_login(staff)
        self.assertEqual(self.client.get(reverse('campaigns:attribution')).status_code, 200)

    def test_a_record_with_no_eligible_run_does_no_token_work(self):
        """WR-01: no eligible run, no window, instrument or token work."""
        uncampaigned = NonSiderealTargetFactory.create()
        no_run = self._record_without_event('WR01-NO-RUN', target=uncampaigned)
        with_run = self._record_without_event('WR01-WITH-RUN')
        with mock.patch(
            'solsys_code.campaign_attribution.record_telescope_token', wraps=record_telescope_token
        ) as wrapped:
            self.assertEqual(candidates_for_record(no_run), [])
            wrapped.assert_not_called()
            self.assertTrue(candidates_for_record(with_run))
            wrapped.assert_called_once()

    def test_a_malformed_record_with_an_eligible_run_is_still_scored(self):
        """WR-01 (planner addition): the same data that raised before 41.1-19 is scored as missing."""
        numeric, _listed_instrument = self._malformed_records(self.target)
        list_parameters = self._record_without_event('WR01-LIST-PARAMS', parameters=['x'])

        numeric_candidates = candidates_for_record(numeric)
        self.assertTrue(numeric_candidates)
        for candidate in numeric_candidates:
            self.assertTrue(candidate.instrument_evidence.startswith("orphan instrument ''"), candidate)
        list_candidates = candidates_for_record(list_parameters)
        self.assertTrue(list_candidates)
        for candidate in list_candidates:
            self.assertEqual(
                candidate.date_evidence,
                'the orphan has no derivable date window -- no date-overlap evidence',
            )

        listed = {group.orphan.pk for group in record_attribution_backlog()}
        self.assertTrue({numeric.pk, list_parameters.pk} <= listed)
        staff = User.objects.create_user(username='wr01-staff-run', password='pw', is_staff=True)
        self.client.force_login(staff)
        self.assertEqual(self.client.get(reverse('campaigns:attribution')).status_code, 200)

    def test_a_record_edited_into_a_malformed_state_after_a_render_breaks_nothing(self):
        """Edge FIX-12 concurrency (WR-01): nothing is cached between a render and a POST."""
        record = self._record('WR01-EDITED', parameters=self._parameters(request_site='lsc'))
        self.assertIn(record.pk, {group.orphan.pk for group in record_attribution_backlog()})

        ObservationRecord.objects.filter(pk=record.pk).update(parameters=self._parameters(instrument_type=123))
        record_attribution_backlog()  # must not raise

        staff = User.objects.create_user(username='wr01-staff-edit', password='pw', is_staff=True)
        self.client.force_login(staff)
        response = self.client.post(
            reverse('campaigns:attribution_decide'),
            {'action': 'confirm_selected', 'candidate_ids': [f'record:{record.pk}:{self.lsc_run.pk}']},
        )
        self.assertEqual(response.status_code, 302)

    def _review_shape_records(self):
        """The four stored values of the round-3 review (WR-01), each on a record with no event and
        restricted to ``lsc``: a None window, a start with no end, and a list or dict configuration type."""
        window_none = self._record_without_event(
            'WR01-NONE-WINDOW', parameters=self._parameters(request_site='lsc', start=None, end=None)
        )
        end_none = self._record_without_event(
            'WR01-NONE-END', parameters=self._parameters(request_site='lsc', end=None)
        )
        config_list = self._record_without_event(
            'WR01-CONFIG-LIST',
            parameters=self._parameters(
                request_site='lsc', c_1_configuration_type=['EXPOSE'], c_1_instrument_type=self.INSTRUMENT
            ),
        )
        config_dict = self._record_without_event(
            'WR01-CONFIG-DICT',
            parameters=self._parameters(
                request_site='lsc', c_1_configuration_type={'t': 'EXPOSE'}, c_1_instrument_type=self.INSTRUMENT
            ),
        )
        return window_none, end_none, config_list, config_dict

    def test_a_none_start_or_end_gives_no_window_and_never_raises(self):
        """WR-01 (T-28-08): ``coerce_schedule_datetime(None)`` is None, so ``.date()`` must not be called on it."""
        window_none, end_none, _config_list, _config_dict = self._review_shape_records()
        for record in (window_none, end_none):
            with self.subTest(observation_id=record.observation_id):
                self.assertEqual(_record_window(record), (None, None))
                self.assertEqual(_record_window_label(record), 'window not resolved')

    def test_an_unreadable_configuration_type_reads_as_no_instrument(self):
        """WR-01 (T-28-08): a list or dict in ``c_N_configuration_type`` is unhashable in the science-type test."""
        _window_none, _end_none, config_list, config_dict = self._review_shape_records()
        for record in (config_list, config_dict):
            with self.subTest(observation_id=record.observation_id):
                candidates = candidates_for_record(record)
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertTrue(candidate.instrument_evidence.startswith("orphan instrument ''"), candidate)

    def test_the_review_shapes_with_an_eligible_run_break_no_page(self):
        """WR-01 end to end (41.1-VERIFICATION.md gap): the stored record to the anonymous list and staff page."""
        window_none, end_none, config_list, config_dict = self._review_shape_records()
        no_window = 'the orphan has no derivable date window -- no date-overlap evidence'

        for record in (window_none, end_none):
            with self.subTest(observation_id=record.observation_id):
                lsc_candidate = self._by_run(candidates_for_record(record))[self.lsc_run.pk]
                self.assertEqual(lsc_candidate.score, 0.6)
                self.assertEqual(lsc_candidate.band, BAND_MEDIUM)
                self.assertEqual(lsc_candidate.date_evidence, no_window)
        for record in (config_list, config_dict):
            with self.subTest(observation_id=record.observation_id):
                candidates = candidates_for_record(record)
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertTrue(candidate.instrument_evidence.startswith("orphan instrument ''"), candidate)
                    self.assertEqual(candidate.score, 0.48)
                    self.assertEqual(candidate.band, BAND_LOW)

        records = (window_none, end_none, config_list, config_dict)
        listed = {group.orphan.pk for group in record_attribution_backlog()}
        self.assertTrue({record.pk for record in records} <= listed)
        self.assertIsInstance(orphans_needing_attribution_count(), int)
        self.assertIsInstance(unattributable_orphan_count(), int)
        for record in records:
            with self.subTest(gate=record.observation_id):
                self.assertIsNotNone(is_offered_candidate('record', record.pk, self.lsc_run.pk))
                self.assertFalse(_is_sole_high_candidate('record', record.pk, self.lsc_run.pk))

        self.assertEqual(self.client.get(reverse('campaigns:list')).status_code, 200)
        staff = User.objects.create_user(username='wr01-staff-shapes', password='pw', is_staff=True)
        self.client.force_login(staff)
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        for record in records:
            self.assertContains(response, record.observation_id)

    def test_a_record_edited_into_a_review_shape_after_a_render_breaks_nothing(self):
        """Edge FIX-12 concurrency (WR-01): nothing is cached between a render and a POST."""
        record = self._record('WR01-EDITED-SHAPES', parameters=self._parameters(request_site='lsc'))
        self.assertIn(record.pk, {group.orphan.pk for group in record_attribution_backlog()})
        staff = User.objects.create_user(username='wr01-staff-shapes-edit', password='pw', is_staff=True)
        self.client.force_login(staff)

        edits = {
            'a None window': self._parameters(request_site='lsc', start=None, end=None),
            'a list configuration type': self._parameters(request_site='lsc', c_1_configuration_type=['EXPOSE']),
        }
        for name, parameters in edits.items():
            with self.subTest(edit=name):
                ObservationRecord.objects.filter(pk=record.pk).update(parameters=parameters)
                record_attribution_backlog()  # must not raise
                response = self.client.post(
                    reverse('campaigns:attribution_decide'),
                    {'action': 'confirm_selected', 'candidate_ids': [f'record:{record.pk}:{self.lsc_run.pk}']},
                )
                self.assertEqual(response.status_code, 302)
                self.assertFalse(CampaignRunObservation.objects.filter(observation_record=record).exists())

    def test_no_stored_parameters_value_raises_on_the_record_path(self):
        """T-28-08 contract sweep: 'Never raises' is pinned for every stored value in one table."""
        cases = {
            'instrument int': self._parameters(instrument_type=123),
            'instrument list': self._parameters(instrument_type=['x']),
            'instrument dict': self._parameters(instrument_type={'a': 1}),
            'parameters a list': ['x'],
            'start and end None': self._parameters(start=None, end=None),
            'start set, end None': self._parameters(end=None),
            'start an integer': self._parameters(start=12345),
            'start unparseable': self._parameters(start='not a date'),
            'configuration type a list': self._parameters(c_1_configuration_type=['EXPOSE']),
            'configuration type a dict': self._parameters(c_1_configuration_type={'t': 'EXPOSE'}),
            'science configuration with a list instrument': self._parameters(
                c_1_configuration_type='EXPOSE', c_1_instrument_type=['x']
            ),
        }
        records = []
        for index, (name, parameters) in enumerate(cases.items()):
            record = self._record_without_event(f'WR01-SWEEP-{index}', parameters=parameters)
            records.append(record)
            with self.subTest(case=name):
                self.assertIsInstance(candidates_for_record(record), list)
                self.assertIsInstance(_record_window_label(record), str)
                is_offered_candidate('record', record.pk, self.lsc_run.pk)

        listed = {group.orphan.pk for group in record_attribution_backlog()}
        self.assertTrue({record.pk for record in records} <= listed)
        self.assertIsInstance(orphans_needing_attribution_count(), int)
        self.assertIsInstance(unattributable_orphan_count(), int)
        self.assertEqual(self.client.get(reverse('campaigns:list')).status_code, 200)
        staff = User.objects.create_user(username='wr01-staff-sweep', password='pw', is_staff=True)
        self.client.force_login(staff)
        self.assertEqual(self.client.get(reverse('campaigns:attribution')).status_code, 200)


class TestInstrumentFamilyEvidence(TestCase):
    """41.1-23 (developer statement, 2026-10-15; round-3 review WR-02): LCO names every imager
    ``<class>-SCICAM-<model>``, so the shared family word ``SCICAM`` is partial evidence only and the model
    name after it decides a full instrument match (``1M0-SCICAM-SINISTRO`` is not ``1M0-SCICAM-SOPHIA``,
    ``0M4-SCICAM-QHY600`` is not ``0M4-SCICAM-SBIG`` or ``0M4-SCICAM-FLI``). The weights and band cut points
    are unchanged (attribution design D-11: no single signal rules a pair out)."""

    INSTRUMENT = '1M0-SCICAM-SINISTRO'

    def test_the_same_model_stays_a_full_match(self):
        for left, right in (
            ('1M0-SCICAM-SINISTRO', '1M0-SCICAM-SINISTRO'),
            ('1M0-SCICAM-SINISTRO', 'SINISTRO'),
            ('1M0-SCICAM-SINISTRO', 'LCO 1m0 / Sinistro'),
            ('1M0-SCICAM-SINISTRO', 'Y22 1m0-SciCam-Sinistro'),
            ('0M4-SCICAM-QHY600', '0M4-SCICAM-QHY600'),
        ):
            for first, second in ((left, right), (right, left)):
                with self.subTest(left=first, right=second):
                    self.assertEqual(instrument_similarity(first, second), 1.0)

    def test_different_models_in_one_family_are_partial_evidence(self):
        self.assertEqual(INSTRUMENT_FAMILY_ONLY_SIMILARITY, 0.5)
        for left, right in (
            ('1M0-SCICAM-SINISTRO', '1M0-SCICAM-SOPHIA'),
            ('0M4-SCICAM-QHY600', '0M4-SCICAM-SBIG'),
            ('0M4-SCICAM-QHY600', '0M4-SCICAM-FLI'),
            ('0M4-SCICAM-SBIG', '0M4-SCICAM-FLI'),
            ('2M0-SCICAM-MUSCAT', '2M0-SCICAM-SPECTRAL'),
        ):
            for first, second in ((left, right), (right, left)):
                with self.subTest(left=first, right=second):
                    self.assertEqual(instrument_similarity(first, second), INSTRUMENT_FAMILY_ONLY_SIMILARITY)

    def test_the_cross_class_pair_is_no_longer_a_full_match(self):
        for first, second in (
            ('0M4-SCICAM-QHY600', '1M0-SCICAM-SINISTRO'),
            ('1M0-SCICAM-SINISTRO', '0M4-SCICAM-QHY600'),
        ):
            with self.subTest(left=first, right=second):
                self.assertEqual(instrument_similarity(first, second), INSTRUMENT_FAMILY_ONLY_SIMILARITY)

    def test_strings_with_no_family_word_score_as_before(self):
        for left, right, expected in (
            ('FTN/MuSCAT3', 'FTS/MuSCAT4', 0.857),
            ('NTT/EFOSC2', 'NTT/EFOSC2', 1.0),
            ('UT1/FORS2', 'VLT/X-shooter', 0.364),
            ('FTS/MuSCAT4', '2M0-SCICAM-MUSCAT', 0.923),
            ('2M0-SCICAM-MUSCAT', 'FTS/MuSCAT4', 0.923),
        ):
            with self.subTest(left=left, right=right):
                self.assertAlmostEqual(instrument_similarity(left, right), expected, places=3)
        # A family word alone names no model, so it is only the partial evidence.
        self.assertEqual(instrument_similarity('SCICAM', 'SCICAM'), INSTRUMENT_FAMILY_ONLY_SIMILARITY)

    def test_a_family_word_on_one_side_only_adds_nothing(self):
        for first, second in (
            ('1M0-SCICAM-SINISTRO', 'FTS/MuSCAT4'),
            ('FTS/MuSCAT4', '1M0-SCICAM-SINISTRO'),
        ):
            with self.subTest(left=first, right=second):
                self.assertAlmostEqual(instrument_similarity(first, second), 0.316, places=3)

    def _event(self, campaign, telescope, instrument):
        event = CalendarEvent.objects.create(
            title=f'Hand-entered {telescope}',
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope=telescope,
            instrument=instrument,
            target_list=campaign,
        )
        CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)
        return event

    def _campaign_with_run(self, name, telescope_instrument, telescope_class, site=None):
        campaign = TargetList.objects.create(name=name)
        campaign.targets.add(NonSiderealTargetFactory.create())
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument=telescope_instrument,
            telescope_class=telescope_class,
            window_start=date(2026, 9, 1),
            window_end=date(2026, 9, 2),
            site=site,
        )
        return campaign, run

    def test_an_lco_0m4_qhy600_orphan_against_a_1m0_sinistro_run_is_medium(self):
        """The verifier's reproduced case: before this plan it was band high, score 0.75, similarity 1.00."""
        campaign, run = self._campaign_with_run('FAM 1m0 Campaign', self.INSTRUMENT, '1m0')
        event = self._event(campaign, 'LCO-0m4', '0M4-SCICAM-QHY600')
        candidate = {c.run.pk: c for c in candidates_for_event(event)}[run.pk]
        self.assertEqual(candidate.band, BAND_MEDIUM)
        self.assertEqual(candidate.score, 0.57)
        self.assertTrue(candidate.instrument_evidence.endswith('tokenised similarity 0.50'), candidate)
        self.assertEqual(
            candidate.telescope_evidence,
            "orphan aperture class '0m4' differs from the run's aperture class '1m0'",
        )

        # The same orphan against a site-less 0.4-metre run with the same model is still a High match.
        campaign_0m4, run_0m4 = self._campaign_with_run('FAM 0m4 Campaign', '0M4-SCICAM-QHY600', '0m4')
        event_0m4 = self._event(campaign_0m4, 'LCO-0m4', '0M4-SCICAM-QHY600')
        same_model = {c.run.pk: c for c in candidates_for_event(event_0m4)}[run_0m4.pk]
        self.assertEqual(same_model.band, BAND_HIGH)
        self.assertEqual(same_model.score, 0.9)

    def _lsc_site_and_run(self, name):
        obscode = sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])[0]
        site = Observatory.objects.create(obscode=obscode, name='Cerro Tololo 1m', short_name='LSC-1m0')
        return self._campaign_with_run(name, self.INSTRUMENT, '1m0', site=site)

    def test_a_different_model_at_a_matching_site_stays_high_but_gets_no_bulk_checkbox(self):
        """Attribution design D-11: the band and score stay High 0.82, because the instrument is one of three
        signals and no single signal rules a pair out. The bulk-confirm checkbox now needs instrument
        evidence above the family-only 0.5 (WR-07 option (b), developer decision 2026-10-15, UAT G-41.1-1),
        so this pair stays listed with its own Confirm but is never the sole-High checkbox candidate."""
        campaign, run = self._lsc_site_and_run('FAM Site Campaign')
        event = self._event(campaign, 'LSC-1m0', '1M0-SCICAM-SOPHIA')
        candidates = candidates_for_event(event)
        candidate = {c.run.pk: c for c in candidates}[run.pk]
        self.assertEqual(candidate.band, BAND_HIGH)
        self.assertEqual(candidate.score, 0.82)
        self.assertTrue(candidate.instrument_evidence.endswith('tokenised similarity 0.50'), candidate)
        self.assertFalse(candidate.site_mismatch)
        self.assertEqual(candidate.instrument_score, INSTRUMENT_FAMILY_ONLY_SIMILARITY)
        self.assertFalse(candidate.checkbox_eligible)
        self.assertIsNone(_sole_high_candidate_pk(candidates))
        self.assertFalse(_is_sole_high_candidate('event', event.pk, run.pk))
        groups = {g.orphan.pk: g for g in event_attribution_backlog()}
        group = groups[event.pk]
        self.assertEqual([(c.run.pk, c.band) for c in group.candidates], [(run.pk, BAND_HIGH)])
        self.assertIsNone(group.sole_high_candidate_pk)

    def test_the_same_model_at_a_matching_site_keeps_the_bulk_checkbox(self):
        """The control: the same fixture with the run's own model scores 1.0 and keeps the checkbox."""
        campaign, run = self._lsc_site_and_run('FAM Same Model Campaign')
        event = self._event(campaign, 'LSC-1m0', self.INSTRUMENT)
        candidates = candidates_for_event(event)
        candidate = {c.run.pk: c for c in candidates}[run.pk]
        self.assertEqual(candidate.band, BAND_HIGH)
        self.assertEqual(candidate.score, 1.0)
        self.assertEqual(candidate.instrument_score, 1.0)
        self.assertTrue(candidate.checkbox_eligible)
        self.assertEqual(_sole_high_candidate_pk(candidates), run.pk)
        self.assertTrue(_is_sole_high_candidate('event', event.pk, run.pk))

    def test_the_gate_needs_instrument_evidence_above_the_family_only_score(self):
        """WR-07 option (b): ``instrument_score`` must be strictly above ``INSTRUMENT_FAMILY_ONLY_SIMILARITY``;
        the 0.0 default fails closed; two High candidates never give a checkbox whatever their scores."""
        _campaign, run = self._campaign_with_run('FAM Gate Campaign', self.INSTRUMENT, '1m0')
        second = CampaignRun.objects.create(
            campaign=run.campaign,
            telescope_instrument=self.INSTRUMENT,
            telescope_class='1m0',
            window_start=date(2026, 8, 31),
            window_end=date(2026, 9, 3),
        )

        def candidate(for_run, **kwargs):
            return AttributionCandidate(
                run=for_run,
                score=0.82,
                band=BAND_HIGH,
                telescope_evidence='',
                date_evidence='',
                campaign_evidence='',
                instrument_evidence='',
                **kwargs,
            )

        for label, kwargs, expected in (
            ('family-only 0.5', {'instrument_score': 0.5}, None),
            ('spelling overlap 2/7', {'instrument_score': 2 / 7}, None),
            ('omitted, the 0.0 default', {}, None),
            ('just above 0.5', {'instrument_score': 0.5000001}, run.pk),
            ('0.857', {'instrument_score': 0.857}, run.pk),
            ('1.0', {'instrument_score': 1.0}, run.pk),
            ('1.0 but a site mismatch', {'instrument_score': 1.0, 'site_mismatch': True}, None),
        ):
            with self.subTest(case=label):
                built = candidate(run, **kwargs)
                self.assertEqual(built.checkbox_eligible, expected is not None)
                self.assertEqual(_sole_high_candidate_pk([built]), expected)
        with self.subTest(case='two High candidates at 1.0'):
            both = [candidate(run, instrument_score=1.0), candidate(second, instrument_score=1.0)]
            self.assertIsNone(_sole_high_candidate_pk(both))


class TestSiteMismatchCheckboxGate(TestCase):
    """41.1-21 (WR-02 decision (a); FIX-12): a candidate whose Telescope fact is a step-2 site mismatch
    stays High and listed but is never the sole-High checkbox candidate.

    A full date overlap (0.40) plus a matching instrument (0.35) reach ``HIGH_BAND_MIN`` (0.75) with a
    contradicted telescope, so the score cannot keep such a pair out of High; the gate does. Fixture
    obscodes are read from ``LCO_SITE_CLASS_OBSCODES`` except ``E10`` and ``809``.
    """

    INSTRUMENT = '1M0-SCICAM-SINISTRO'

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='WR-02 Site Mismatch Campaign')
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.target)
        cls.owner = User.objects.create(username='wr02-mismatch-owner')
        cls.lsc_obscode = sorted(LCO_SITE_CLASS_OBSCODES[('lsc', '1m0')])[0]
        cls.cpt_obscode = sorted(LCO_SITE_CLASS_OBSCODES[('cpt', '1m0')])[0]
        cls.lsc_site = Observatory.objects.create(obscode=cls.lsc_obscode, name='Cerro Tololo 1m', short_name='LSC')
        cls.cpt_site = Observatory.objects.create(obscode=cls.cpt_obscode, name='Sutherland 1m', short_name='CPT')
        cls.coj_site = Observatory.objects.create(obscode='E10', name='Siding Spring 2m', short_name='FTS')
        assert '809' not in LCO_OBSCODE_SITE_CLASS
        cls.unlisted_site = Observatory.objects.create(obscode='809', name='La Silla', short_name='LS')

    def _run(self, site=None, telescope_class='1m0', instrument=None):
        """A run fully overlapping the orphans' 2026-09-01..02 window; the window is widened by one day per
        existing run so the (campaign, instrument, window) uniqueness constraint never collides."""
        widen = CampaignRun.objects.filter(campaign=self.campaign).count()
        return CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument=self.INSTRUMENT if instrument is None else instrument,
            telescope_class=telescope_class,
            window_start=date(2026, 9, 1) - timedelta(days=widen),
            window_end=date(2026, 9, 2) + timedelta(days=widen),
            site=site,
        )

    def _record(self, observation_id='WR02-REC', **parameters):
        """A queued LCO record restricted to lsc; bulk_create draws no event for it."""
        record = ObservationRecord(
            target=self.target,
            user=self.owner,
            facility='LCO',
            observation_id=observation_id,
            status='PENDING',
            parameters={
                'proposal': 'TEST',
                'instrument_type': self.INSTRUMENT,
                'start': datetime(2026, 9, 1, 22, 0).isoformat(),
                'end': datetime(2026, 9, 2, 6, 0).isoformat(),
                'request_site': 'lsc',
                **parameters,
            },
        )
        ObservationRecord.objects.bulk_create([record])
        return ObservationRecord.objects.get(observation_id=observation_id)

    def _group(self, record, band=None):
        groups = {g.orphan.pk: g for g in record_attribution_backlog(band=band)}
        return groups[record.pk]

    def test_telescope_match_third_value_is_true_only_for_a_step_2_none(self):
        cpt_run = self._run(site=self.cpt_site)
        lsc_run = self._run(site=self.lsc_site)
        unlisted_run = self._run(site=self.unlisted_site)
        siteless_2m0 = self._run(telescope_class='2m0')
        cases = {
            'step 2 NONE': (cpt_run, 'LSC-1m0', True),
            'step 2 SITE': (lsc_run, 'LSC-1m0', False),
            'step 2 fall-through for an unlisted obscode': (unlisted_run, 'COJ-1m0', False),
            'aperture NONE': (siteless_2m0, 'LCO-1m0', False),
            'step 1 NONE': (cpt_run, 'FTN', False),
            'step 3 NONE': (cpt_run, 'NTT', False),
        }
        for name, (run, token, expected) in cases.items():
            with self.subTest(case=name):
                result = _telescope_match(run, token, self.INSTRUMENT)
                self.assertIs(result[2], expected)
                self.assertEqual(telescope_match_score(run, token, self.INSTRUMENT), result[:2])
        self.assertEqual(_telescope_match(cpt_run, 'FTN', self.INSTRUMENT)[0], TELESCOPE_MATCH_NONE)
        self.assertEqual(_telescope_match(cpt_run, 'NTT', self.INSTRUMENT)[0], TELESCOPE_MATCH_NONE)

    def test_a_sole_high_at_a_mismatched_site_gets_no_checkbox_but_stays_high_and_listed(self):
        cpt_run = self._run(site=self.cpt_site)
        record = self._record()

        candidate = candidates_for_record(record)[0]
        self.assertEqual(candidate.run.pk, cpt_run.pk)
        self.assertEqual(candidate.band, BAND_HIGH)
        self.assertEqual(candidate.score, 0.75)
        self.assertTrue(candidate.site_mismatch)

        for band in (None, BAND_HIGH):
            with self.subTest(band=band):
                group = self._group(record, band=band)
                self.assertEqual([c.run.pk for c in group.candidates], [cpt_run.pk])
                self.assertIsNone(group.sole_high_candidate_pk)

    def test_a_sole_high_at_a_matching_site_keeps_its_checkbox_candidate(self):
        lsc_run = self._run(site=self.lsc_site)
        record = self._record()

        candidate = candidates_for_record(record)[0]
        self.assertEqual(candidate.band, BAND_HIGH)
        self.assertFalse(candidate.site_mismatch)
        self.assertEqual(self._group(record).sole_high_candidate_pk, lsc_run.pk)

    def test_a_matching_high_and_a_mismatched_high_still_give_no_checkbox_to_either(self):
        lsc_run = self._run(site=self.lsc_site)
        cpt_run = self._run(site=self.cpt_site)
        record = self._record()

        bands = {c.run.pk: c.band for c in candidates_for_record(record)}
        self.assertEqual(bands, {lsc_run.pk: BAND_HIGH, cpt_run.pk: BAND_HIGH})
        self.assertIsNone(self._group(record).sole_high_candidate_pk)

    def test_an_event_sole_high_at_a_mismatched_site_gets_no_checkbox(self):
        e10_run = self._run(site=self.coj_site)
        event = CalendarEvent.objects.create(
            title='[QUEUED] 1m0 (WR-02 event)',
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-1m0',
            instrument=self.INSTRUMENT,
            target_list=self.campaign,
        )
        CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)

        self.assertEqual(LCO_OBSCODE_SITE_CLASS['E10'], ('coj', '2m0'))
        candidate = candidates_for_event(event)[0]
        self.assertEqual(candidate.band, BAND_HIGH)
        self.assertEqual(candidate.score, 0.75)
        self.assertTrue(candidate.site_mismatch)
        group = {g.orphan.pk: g for g in event_attribution_backlog()}[event.pk]
        self.assertEqual([c.run.pk for c in group.candidates], [e10_run.pk])
        self.assertIsNone(group.sole_high_candidate_pk)

    def test_the_high_band_cut_point_is_unchanged(self):
        self.assertEqual(HIGH_BAND_MIN, 0.75)
        self.assertEqual(band_for_score(0.75), BAND_HIGH)
        self.assertEqual(band_for_score(0.7499), BAND_MEDIUM)


class TestTokenApertureClass(TestCase):
    """41.1-21 (IN-03 decision, 2026-10-15): step 4 reads the orphan's aperture class from its own telescope
    token -- a class-first code (``1m0a``), an LCO ``<SITE>-<class>`` token (``LSC-1m0``) or ``LCO-<class>`` --
    and from its instrument only when the token names no class. Before this, a blank-instrument token such as
    ``COJ-1m0`` read no class at all."""

    BLANK_INSTRUMENT_EVIDENCE = "orphan aperture class '1m0' matches the run's aperture class '1m0'"

    @classmethod
    def setUpTestData(cls):
        cls.campaign = TargetList.objects.create(name='IN-03 Token Class Campaign')
        assert '809' not in LCO_OBSCODE_SITE_CLASS
        cls.unlisted = Observatory.objects.create(
            obscode='809', name='La Silla (not an LCO telescope)', short_name='LS'
        )

    def _run(self, telescope_instrument, telescope_class='1m0', site=None):
        return CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument=telescope_instrument,
            telescope_class=telescope_class,
            window_start=None,
            window_end=None,
            site=site,
        )

    def test_an_lco_token_with_a_blank_instrument_reads_its_own_class(self):
        run = self._run('1m0 queue run')
        for token in ('LSC-1m0', 'COJ-1m0', 'LCO-1m0', 'lco-1m0'):
            with self.subTest(token=token):
                score, evidence = telescope_match_score(run, token, '')
                self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
                self.assertEqual(evidence, self.BLANK_INSTRUMENT_EVIDENCE)

    def test_a_class_first_code_with_a_blank_instrument_is_unchanged(self):
        score, evidence = telescope_match_score(self._run('1m0 queue run'), '1m0a', '')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertEqual(evidence, self.BLANK_INSTRUMENT_EVIDENCE)

    def test_a_token_naming_no_class_stays_indeterminate_with_a_blank_instrument(self):
        run = self._run('1m0 queue run')
        for token in ('XYZ-1m0', 'FTN', 'FTS', 'SOAR', 'COJ-1m0-x'):
            with self.subTest(token=token):
                self.assertEqual(telescope_match_score(run, token, '')[0], TELESCOPE_MATCH_INDETERMINATE)

    def test_the_step_2_clause_is_followed_by_the_token_class_for_an_unlisted_obscode(self):
        run = self._run('809 1m0 run', site=self.unlisted)
        score, evidence = telescope_match_score(run, 'COJ-1m0', '')
        self.assertEqual(score, TELESCOPE_MATCH_APERTURE_ONLY)
        self.assertTrue(
            evidence.endswith(
                'so the aperture classes are compared: ' + self.BLANK_INSTRUMENT_EVIDENCE,
            ),
            evidence,
        )

    def test_the_token_class_wins_over_a_disagreeing_instrument(self):
        run = self._run('2m0 queue run', telescope_class='2m0')
        score, evidence = telescope_match_score(run, 'LSC-1m0', '2M0-SCICAM-MUSCAT')
        self.assertEqual(score, TELESCOPE_MATCH_NONE)
        self.assertEqual(evidence, "orphan aperture class '1m0' differs from the run's aperture class '2m0'")

    def test_a_hand_entered_event_with_no_instrument_is_compared_as_a_1_metre(self):
        run = self._run('1m0 queue run')
        self.campaign.targets.add(NonSiderealTargetFactory.create())
        event = CalendarEvent.objects.create(
            title='Hand-entered COJ 1m0',
            start_time=datetime(2026, 9, 1, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 9, 2, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-1m0',
            instrument='',
            target_list=self.campaign,
        )
        CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)

        by_run = {c.run.pk: c for c in candidates_for_event(event)}
        self.assertEqual(by_run[run.pk].telescope_evidence, self.BLANK_INSTRUMENT_EVIDENCE)

    def test_aperture_class_reads_the_three_token_forms_and_nothing_else(self):
        for code, expected in (
            ('1m0a', '1m0'),
            ('LSC-1m0', '1m0'),
            ('COJ-1m0', '1m0'),
            ('LCO-1m0', '1m0'),
            ('lco-2m0', '2m0'),
            ('XYZ-1m0', None),
            ('FTN', None),
            ('FTS', None),
            ('SOAR', None),
            ('COJ-1m0-x', None),
            ('LCO-9m9', None),
            ('', None),
            (None, None),
        ):
            with self.subTest(code=code):
                self.assertEqual(_aperture_class(code), expected)

    def test_a_token_the_projector_writes_names_the_same_class_as_its_instrument(self):
        """Assumption-delta invariant: every score of a projector-written token is unchanged by IN-03."""
        owner = User.objects.create(username='in03-owner')
        target = NonSiderealTargetFactory.create()

        def build(facility, status, **parameters):
            return ObservationRecord(
                target=target,
                user=owner,
                facility=facility,
                observation_id=f'IN03-{facility}-{status}-{len(parameters)}',
                status=status,
                parameters={'instrument_type': '1M0-SCICAM-SINISTRO', **parameters},
            )

        shapes = {
            'restricted': (build('LCO', 'PENDING', request_site='lsc'), '1m0'),
            'unrestricted': (build('LCO', 'PENDING'), '1m0'),
            'observed': (
                build('LCO', 'COMPLETED', request_site='lsc', observed_site='cpt', observed_telescope='1m0a'),
                '1m0',
            ),
            'soar': (build('SOAR', 'PENDING', instrument_type='SOAR_GHTS_REDCAM'), None),
        }
        for name, (record, expected_class) in shapes.items():
            with self.subTest(record=name):
                instrument = extract_instrument(record.parameters)
                token = telescope_token(record, stage_for(record, facility_for(record)), instrument)
                self.assertEqual(_aperture_class(token), _aperture_class(instrument))
                self.assertEqual(_aperture_class(instrument), expected_class)
