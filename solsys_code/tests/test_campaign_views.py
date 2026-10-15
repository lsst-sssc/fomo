"""Tests for the per-campaign table read path (VIEW-01/03/04).

RED state: `campaign_views.py`/`campaign_urls.py` do not exist yet when this module is first
written (Task 1 of 15-01-PLAN.md) -- every test here MUST fail (URL reverse errors) until
Task 2/3 build the table/filter/view/URL wiring. A passing run at Task 1 is a red flag that
these tests are not actually exercising the new views.

Uses `TargetList.objects.create(...)` (never `SiderealTargetFactory` -- CLAUDE.md mandates
non-sidereal-only fixtures for this project) and a plain `is_staff=True` `User` fixture (no
prior `is_staff` test precedent exists in this codebase per 15-RESEARCH.md Wave 0 Gaps).
"""

import re
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from unittest import mock
from uuid import uuid4

from django.contrib.auth.models import User
from django.core.cache import cache
from django.db import connection
from django.db.models.signals import post_save
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone
from django_tables2.utils import Accessor
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationGroup, ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code import campaign_tally, campaign_views
from solsys_code.allocation_projector import allocation_night_url
from solsys_code.campaign_tables import (
    APPROVAL_BADGE_CLASSES,
    RUN_STATUS_BADGE_CLASSES,
    CampaignRunTable,
    _campaign_run_row_id,
)
from solsys_code.campaign_views import CampaignListView
from solsys_code.models import CampaignRun, CampaignRunObservation, ProposalTimeAllocation
from solsys_code.observation_projector import receiver_on_record_save
from solsys_code.solsys_code_observatory.models import Observatory

# A locmem cache for the tests that must not touch (or clear) the real shared FileBasedCache.
# 39.1 IN-04: a LOCATION of its own, so this module's locmem cache is never the same store as
# another test module's (locmem caches with the same LOCATION share one dict in a process).
TEST_CACHES = {
    'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache', 'LOCATION': 'campaign-views-tests'}
}

# Cycle of run_status values for the "filler" rows -- deliberately excludes PLANNED/OBSERVED/
# CANCELLED, which are pinned to specific rows below so the multi-select filter test (VIEW-04)
# has a small, exactly-known expected result set.
_CYCLE_RUN_STATUSES = [
    CampaignRun.RunStatus.REQUESTED,
    CampaignRun.RunStatus.REDUCED,
    CampaignRun.RunStatus.PUBLISHED,
    CampaignRun.RunStatus.NOT_AWARDED,
    CampaignRun.RunStatus.WEATHER_TECH_FAILURE,
]
_CYCLE_APPROVAL_STATUSES = [
    CampaignRun.ApprovalStatus.PENDING_REVIEW,
    CampaignRun.ApprovalStatus.APPROVED,
    CampaignRun.ApprovalStatus.REJECTED,
]

_TOTAL_RUNS = 30  # > 25 so pagination (D-11) is genuinely exercised
_BASE_DATE = date(2026, 6, 1)

CONTACT_PERSON = 'Jane Coordinator'
CONTACT_EMAIL = 'jane@example.org'


class CampaignViewTestBase(TestCase):
    """Shared fixture: one campaign with 30 CampaignRun rows, one empty campaign, one staff user."""

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='3I/ATLAS')
        cls.empty_campaign = TargetList.objects.create(name='Empty Campaign')
        cls.staff_user = User.objects.create_user(username='staffcoordinator', password='pw', is_staff=True)

        cls.runs = []
        for i in range(_TOTAL_RUNS):
            window_date = _BASE_DATE + timedelta(days=i)
            kwargs = {
                'campaign': cls.campaign,
                'telescope_instrument': f'FTN/MuSCAT3-{i}',
                'window_start': window_date,
                'window_end': window_date,
            }
            if i == _TOTAL_RUNS - 1:
                # Most-recent row (highest window_start -- always page 1, first row per D-10).
                # Carries the seeded contact PII and open_to_collaboration=True so VIEW-03/
                # VIEW-04 assertions never depend on which pagination page a row lands on.
                kwargs.update(
                    run_status=CampaignRun.RunStatus.PLANNED,
                    approval_status=CampaignRun.ApprovalStatus.APPROVED,
                    contact_person=CONTACT_PERSON,
                    contact_email=CONTACT_EMAIL,
                    open_to_collaboration=True,
                )
            elif i == _TOTAL_RUNS - 2:
                kwargs.update(
                    run_status=CampaignRun.RunStatus.OBSERVED,
                    approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
                )
            elif i == _TOTAL_RUNS - 3:
                kwargs.update(
                    run_status=CampaignRun.RunStatus.CANCELLED,
                    approval_status=CampaignRun.ApprovalStatus.REJECTED,
                )
            else:
                kwargs.update(
                    run_status=_CYCLE_RUN_STATUSES[i % len(_CYCLE_RUN_STATUSES)],
                    approval_status=_CYCLE_APPROVAL_STATUSES[i % len(_CYCLE_APPROVAL_STATUSES)],
                )
            cls.runs.append(CampaignRun.objects.create(**kwargs))

        cls.most_recent_run = cls.runs[-1]

    def table_url(self, campaign=None):
        return reverse('campaigns:table', kwargs={'pk': (campaign or self.campaign).pk})

    def list_url(self):
        return reverse('campaigns:list')

    @staticmethod
    def _row_value(record, field):
        """Read a field from a table row's record -- a dict for non-staff (.values()) rows,
        a model instance for staff rows (RESEARCH.md Pitfall 2 dict-vs-model-instance)."""
        if isinstance(record, dict):
            return record[field]
        return getattr(record, field)


class TestCampaignRunTableView(CampaignViewTestBase):
    """VIEW-01: table lists all runs for a campaign, 25/page, default-sorted window_start desc.

    These assertions are about generic table mechanics (pagination, sort, full row-status
    coverage), not approval-status visibility gating -- exercised via the staff client so
    D-09's non-staff `.exclude(approval_status=PENDING_REVIEW)` (added in Plan 04) doesn't
    change the expected row counts here. D-09 visibility itself is covered separately by
    `TestNonStaffPendingReviewHidden`.
    """

    def test_anonymous_get_returns_200(self):
        response = self.client.get(self.table_url())
        self.assertEqual(response.status_code, 200)

    def test_first_page_shows_25_rows_and_second_page_exists(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        table = response.context['table']
        self.assertEqual(len(table.page.object_list), 25)
        self.assertGreaterEqual(table.paginator.num_pages, 2)

    def test_default_load_shows_every_seeded_run_status_value(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        table = response.context['table']
        seen_statuses = {self._row_value(row.record, 'run_status') for row in table.page.object_list}
        self.assertEqual(seen_statuses, set(CampaignRun.RunStatus.values))

    def test_default_sort_is_window_start_desc_tbd_last(self):
        """D-04: resolved rows lead (most recent window_start first); a TBD row (both
        window fields null) sorts last -- portably across backends via
        F('window_start').desc(nulls_last=True), never relying on the DB's own implicit
        NULL-ordering default (SQLite/PostgreSQL disagree on that direction)."""
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='TBD-Telescope',
            contact_person='TBD Coordinator',
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        response = self.client.get(self.table_url())
        table = response.context['table']
        first_record = table.page.object_list[0].record
        self.assertEqual(self._row_value(first_record, 'window_start'), self.most_recent_run.window_start)

        last_page_rows = list(table.paginator.page(table.paginator.num_pages).object_list)
        last_record = last_page_rows[-1].record
        self.assertIsNone(self._row_value(last_record, 'window_start'))


class TestWindowColumnRendering(TestCase):
    """D-03/D-05: TBD badge, single-date, and range-arrow rendering for the window column.

    Exercises CampaignRunTable.render_window_start() directly (no HTTP round trip needed --
    this is purely about the render method's output, mirroring test_campaign_approval.py's
    TestApprovalQueueSiteVisibility precedent for render_site()).
    """

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='Render Campaign')

    def test_tbd_row_renders_tbd_indicator(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign, telescope_instrument='TBD Scope', contact_person='Render Contact'
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertIn('TBD', cell)

    def test_tbd_row_with_raw_text_renders_tooltip(self):
        """D-08: a TBD row with original_obs_date_raw set carries a title tooltip."""
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='TBD Scope',
            contact_person='Render Contact Raw',
            original_obs_date_raw='TBD pending Cycle 2',
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertIn('title="TBD pending Cycle 2"', cell)

    def test_tbd_row_with_blank_raw_text_renders_no_title(self):
        """D-08: a blank original_obs_date_raw renders the plain TBD badge, no title attribute."""
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='TBD Scope',
            contact_person='Render Contact Blank',
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertNotIn('title=', cell)

    def test_tbd_row_with_markup_raw_text_is_escaped(self):
        """T-20-03: angle-bracket markup in original_obs_date_raw is HTML-escaped, not rendered live."""
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='TBD Scope',
            contact_person='Render Contact Markup',
            original_obs_date_raw='<script>alert(1)</script>',
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertNotIn('<script>', cell)
        self.assertIn('&lt;script&gt;', cell)

    def test_range_row_renders_arrow(self):
        run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='Range Scope',
            window_start=date(2026, 8, 1),
            window_end=date(2026, 8, 15),
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertIn('-&gt;', cell)

    def test_single_night_row_renders_one_date(self):
        d = date(2026, 8, 1)
        run = CampaignRun.objects.create(
            campaign=self.campaign, telescope_instrument='Single Night Scope', window_start=d, window_end=d
        )
        cell = CampaignRunTable([run]).rows[0].get_cell('window_start')
        self.assertEqual(cell, d)


class TestContactFieldGating(CampaignViewTestBase):
    """VIEW-03: contact_person/contact_email visible only to staff -- proven via context AND content."""

    def test_anonymous_context_rows_have_no_contact_fields(self):
        """VIEW-05: contact_person/contact_email keys are now always present in the non-staff
        .values() dict (queryset-level Case/When annotation, T-21-02), but blank unless the
        row opted in -- none of this base fixture's rows have contact_public_opt_in=True, so
        every anonymous row's value is the empty string, never the raw PII.
        """
        response = self.client.get(self.table_url())
        table = response.context['table']
        for row in table.page.object_list:
            record = row.record
            self.assertIsInstance(record, dict, 'Anonymous rows must be dicts from a .values() queryset')
            self.assertEqual(record['contact_person'], '')
            self.assertEqual(record['contact_email'], '')

    def test_anonymous_content_has_no_contact_strings(self):
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertNotIn(CONTACT_PERSON, content)
        self.assertNotIn(CONTACT_EMAIL, content)

    def test_staff_content_includes_contact_strings(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertIn(CONTACT_PERSON, content)
        self.assertIn(CONTACT_EMAIL, content)

    def test_staff_context_rows_have_contact_fields(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        table = response.context['table']
        contact_persons = {self._row_value(row.record, 'contact_person') for row in table.page.object_list}
        self.assertIn(CONTACT_PERSON, contact_persons)


class TestContactPublicOptIn(CampaignViewTestBase):
    """VIEW-05/T-21-02: opted-in runs expose contact PII to anonymous visitors; opted-out
    runs never emit it from the non-staff SQL SELECT (queryset-level gate, not template-only).
    """

    @classmethod
    def setUpTestData(cls) -> None:
        super().setUpTestData()
        cls.opted_in_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='Opted-In Scope',
            window_start=_BASE_DATE + timedelta(days=100),
            window_end=_BASE_DATE + timedelta(days=100),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            contact_person='Opted In Person',
            contact_email='optedin@example.org',
            contact_public_opt_in=True,
        )
        cls.opted_out_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='Opted-Out Scope',
            window_start=_BASE_DATE + timedelta(days=101),
            window_end=_BASE_DATE + timedelta(days=101),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            contact_person='Opted Out Person',
            contact_email='optedout@example.org',
            contact_public_opt_in=False,
        )

    def _non_staff_values_row(self, pk):
        """Reach into the raw non-staff .values() queryset directly (not via the table/HTTP
        response) to prove the SQL SELECT itself, not just rendered HTML (T-21-02).
        """
        from solsys_code.campaign_views import CampaignRunTableView

        view = CampaignRunTableView()
        view.kwargs = {'pk': self.campaign.pk}
        view.request = type('Req', (), {'user': type('U', (), {'is_staff': False})()})()
        return view.get_queryset().get(pk=pk)

    def test_opted_in_row_exposes_contact_in_non_staff_values(self):
        row = self._non_staff_values_row(self.opted_in_run.pk)
        self.assertEqual(row['contact_person'], 'Opted In Person')
        self.assertEqual(row['contact_email'], 'optedin@example.org')

    def test_opted_out_row_blanks_contact_in_non_staff_values(self):
        row = self._non_staff_values_row(self.opted_out_run.pk)
        self.assertEqual(row['contact_person'], '')
        self.assertEqual(row['contact_email'], '')

    def test_opted_in_content_visible_to_anonymous_visitor(self):
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertIn('Opted In Person', content)
        self.assertIn('optedin@example.org', content)

    def test_opted_out_content_not_visible_to_anonymous_visitor(self):
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertNotIn('Opted Out Person', content)
        self.assertNotIn('optedout@example.org', content)

    def test_staff_sees_both_regardless_of_opt_in(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertIn('Opted In Person', content)
        self.assertIn('Opted Out Person', content)

    def test_allowed_fields_for_non_staff_does_not_list_contact_fields(self):
        """RESEARCH.md Anti-Pattern: contact_person/contact_email must arrive via the
        Case/When F() kwargs in .values(), never be added directly to the allow-list.
        """
        from solsys_code.campaign_views import ALLOWED_FIELDS_FOR_NON_STAFF

        self.assertNotIn('contact_person', ALLOWED_FIELDS_FOR_NON_STAFF)
        self.assertNotIn('contact_email', ALLOWED_FIELDS_FOR_NON_STAFF)


class TestTelescopeClassVisibleSourceStaffOnly(CampaignViewTestBase):
    """D-18/Phase 27 CANON-01/02: telescope_class is visible to non-staff; source stays
    staff-only, and the existing non-staff approval-gating behaviour is unchanged
    (success criterion 1).
    """

    @classmethod
    def setUpTestData(cls) -> None:
        super().setUpTestData()
        cls.class_wide_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='LCO 1m',
            window_start=_BASE_DATE + timedelta(days=200),
            window_end=_BASE_DATE + timedelta(days=200),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            telescope_class=CampaignRun.TelescopeClass.ONE_M0,
            source=CampaignRun.Source.CSV_IMPORT,
        )
        cls.pending_run = CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='Should Stay Hidden Scope',
            window_start=_BASE_DATE + timedelta(days=201),
            window_end=_BASE_DATE + timedelta(days=201),
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )

    def test_allowed_fields_includes_telescope_class_excludes_source(self):
        from solsys_code.campaign_views import ALLOWED_FIELDS_FOR_NON_STAFF

        self.assertIn('telescope_class', ALLOWED_FIELDS_FOR_NON_STAFF)
        self.assertNotIn('source', ALLOWED_FIELDS_FOR_NON_STAFF)

    def test_non_staff_queryset_selects_telescope_class(self):
        """D-18: telescope_class is present in the non-staff .values() queryset -- the SQL
        SELECT itself fetches it -- proven directly against the queryset the same way
        TestContactPublicOptIn._non_staff_values_row() proves contact-field gating.
        """
        from solsys_code.campaign_views import CampaignRunTableView

        view = CampaignRunTableView()
        view.kwargs = {'pk': self.campaign.pk}
        view.request = type('Req', (), {'user': type('U', (), {'is_staff': False})()})()
        row = view.get_queryset().get(pk=self.class_wide_run.pk)
        self.assertEqual(row['telescope_class'], CampaignRun.TelescopeClass.ONE_M0)

    def test_non_staff_response_body_renders_telescope_class(self):
        """WR-02: fetching telescope_class into the queryset is not what D-18 promised --
        a non-staff READER has to be able to see it. Asserted against the rendered response
        body, not the queryset, because the previous version of this test passed while the
        field was fetched and then silently discarded by every table column.
        """
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertIn('Telescope class', content)  # column header
        self.assertIn('>1m0<', content)  # the run's own stored value, rendered

    def test_staff_and_non_staff_render_telescope_class_identically(self):
        """WR-02: model-instance rows (staff) would otherwise get django-tables2's automatic
        get_telescope_class_display() label while dict rows (non-staff) get the raw code --
        two reader classes seeing different text for the same run. render_telescope_class
        resolves the raw code for both.
        """
        anonymous = self.client.get(self.table_url()).content.decode()
        self.client.force_login(self.staff_user)
        staff = self.client.get(self.table_url()).content.decode()
        for content in (anonymous, staff):
            self.assertIn('>1m0<', content)
            self.assertNotIn('>1m0 class allocation<', content)

    def test_non_staff_response_body_never_exposes_source(self):
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertNotIn('csv_import', content)
        self.assertNotIn('CSV import', content)

    def test_non_staff_response_still_excludes_pending_review_run(self):
        """Regression guard for success criterion 1: this plan's ALLOWED_FIELDS_FOR_NON_STAFF
        edit leaves the existing non-staff approval-gating queryset behaviour unchanged.
        """
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertNotIn('Should Stay Hidden Scope', content)


class TestCampaignRunFilterSet(CampaignViewTestBase):
    """VIEW-04: run_status multi-select (OR) + open_to_collaboration boolean; unfiltered default.

    Uses the staff client throughout -- these assertions are about filter semantics over the
    full 30-row fixture, not D-09 approval-status visibility gating (covered separately by
    `TestNonStaffPendingReviewHidden`).
    """

    def test_default_unfiltered_shows_all_rows(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        table = response.context['table']
        self.assertEqual(table.paginator.count, _TOTAL_RUNS)

    def test_run_status_multiselect_or_semantics(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(
            self.table_url(),
            {'run_status': [CampaignRun.RunStatus.PLANNED, CampaignRun.RunStatus.OBSERVED]},
        )
        table = response.context['table']
        self.assertEqual(table.paginator.count, 2)
        for row in table.page.object_list:
            value = self._row_value(row.record, 'run_status')
            self.assertIn(value, [CampaignRun.RunStatus.PLANNED, CampaignRun.RunStatus.OBSERVED])

    def test_open_to_collaboration_filter(self):
        response = self.client.get(self.table_url(), {'open_to_collaboration': 'true'})
        table = response.context['table']
        self.assertEqual(table.paginator.count, 1)
        only_row_record = table.page.object_list[0].record
        self.assertEqual(self._row_value(only_row_record, 'pk'), self.most_recent_run.pk)


class TestCampaignListView(CampaignViewTestBase):
    """D-03: campaigns list page lists only TargetLists with >= 1 CampaignRun."""

    def test_lists_campaign_with_runs(self):
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.campaign.name)

    def test_does_not_list_campaign_with_zero_runs(self):
        response = self.client.get(self.list_url())
        self.assertNotContains(response, self.empty_campaign.name)

    def test_pending_count_in_context(self):
        response = self.client.get(self.list_url())
        expected_pending = sum(
            1 for run in self.runs if run.approval_status == CampaignRun.ApprovalStatus.PENDING_REVIEW
        )
        self.assertEqual(response.context['pending_count'], expected_pending)


class TestCampaignListPagination(CampaignViewTestBase):
    """WR-05 (37-REVIEW.md): the anonymous campaign list must bound its per-campaign
    get_or_compute_rollup() fan-out to one page's worth of campaigns, rather than looping
    every campaign with >= 1 run unconditionally on every request."""

    def test_paginate_by_is_set(self):
        self.assertEqual(CampaignListView.paginate_by, 100)

    def test_list_paginates_once_campaign_count_exceeds_page_size(self):
        second_campaign = TargetList.objects.create(name='Second Campaign')
        CampaignRun.objects.create(campaign=second_campaign, telescope_instrument='FTN/Extra')
        with mock.patch.object(CampaignListView, 'paginate_by', 1):
            response = self.client.get(self.list_url())
        self.assertTrue(response.context['is_paginated'])
        self.assertEqual(response.context['paginator'].num_pages, 2)
        self.assertEqual(len(response.context['campaigns']), 1)

    def test_second_page_is_reachable(self):
        """The tally is never hidden from a visitor (TALLY-01) -- only paginated -- so every
        campaign (and its roll-up) must still be reachable via ?page=2."""
        second_campaign = TargetList.objects.create(name='Second Campaign')
        CampaignRun.objects.create(campaign=second_campaign, telescope_instrument='FTN/Extra')
        with mock.patch.object(CampaignListView, 'paginate_by', 1):
            first_page = self.client.get(self.list_url())
            second_page = self.client.get(self.list_url() + '?page=2')
        first_page_names = {c.name for c in first_page.context['campaigns']}
        second_page_names = {c.name for c in second_page.context['campaigns']}
        self.assertEqual(first_page_names | second_page_names, {self.campaign.name, second_campaign.name})
        self.assertNotContains(first_page, second_page_names.pop())


class TestCampaignListSiteReviewEntryPoint(CampaignViewTestBase):
    """27.1-03: the campaign-list staff banner is driven by either queue -- pending_count or
    site_review_count -- not pending_count alone (T-27.1-08 mitigation for the widened,
    NESTED {% if %} gate in campaign_list.html)."""

    def _clear_pending(self):
        """Approve every PENDING_REVIEW run in the base fixture, so pending_count is 0."""
        CampaignRun.objects.filter(approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW).update(
            approval_status=CampaignRun.ApprovalStatus.APPROVED
        )

    def _flag_one_for_site_review(self):
        """Set site_needs_review=True on one already-APPROVED run, so site_review_count is 1."""
        run = CampaignRun.objects.filter(approval_status=CampaignRun.ApprovalStatus.APPROVED).first()
        run.site_needs_review = True
        run.save(update_fields=['site_needs_review'])
        return run

    def test_staff_zero_pending_one_site_review_row(self):
        self._clear_pending()
        self._flag_one_for_site_review()
        self.client.force_login(self.staff_user)
        response = self.client.get(self.list_url())
        # Precondition assertion (plan-mandated): the test must not pass for the wrong reason.
        self.assertEqual(response.context['pending_count'], 0)
        self.assertEqual(response.context['site_review_count'], 1)
        self.assertContains(response, reverse('campaigns:approval_queue'))
        self.assertContains(response, 'needing site review')
        self.assertNotContains(response, 'pending review')

    def test_staff_some_pending_zero_site_review_rows(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.list_url())
        self.assertGreater(response.context['pending_count'], 0)
        self.assertEqual(response.context['site_review_count'], 0)
        self.assertContains(response, reverse('campaigns:approval_queue'))
        self.assertContains(response, 'pending review')
        self.assertNotContains(response, 'needing site review')

    def test_staff_both_queues_non_empty(self):
        self._flag_one_for_site_review()
        self.client.force_login(self.staff_user)
        response = self.client.get(self.list_url())
        self.assertGreater(response.context['pending_count'], 0)
        self.assertEqual(response.context['site_review_count'], 1)
        self.assertContains(response, 'pending review')
        self.assertContains(response, 'needing site review')
        self.assertContains(response, reverse('campaigns:approval_queue'), count=1)

    def test_staff_both_queues_empty(self):
        self._clear_pending()
        self.client.force_login(self.staff_user)
        response = self.client.get(self.list_url())
        self.assertEqual(response.context['pending_count'], 0)
        self.assertEqual(response.context['site_review_count'], 0)
        self.assertNotContains(response, reverse('campaigns:approval_queue'))

    def test_anonymous_both_queues_non_empty(self):
        self._flag_one_for_site_review()
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse('campaigns:approval_queue'))
        self.assertNotContains(response, 'needing site review')
        self.assertNotContains(response, 'pending review')

    def test_non_staff_authenticated_both_queues_non_empty(self):
        self._flag_one_for_site_review()
        non_staff_user = User.objects.create_user(username='regularvisitor', password='pw', is_staff=False)
        self.client.force_login(non_staff_user)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse('campaigns:approval_queue'))
        self.assertNotContains(response, 'needing site review')
        self.assertNotContains(response, 'pending review')

    def test_site_review_count_agrees_with_approval_queue_page(self):
        """The count shown on the campaign list and the rows the approval queue itself lists
        come from one definition (runs_needing_site_review()), so they cannot drift apart."""
        self._flag_one_for_site_review()
        self.client.force_login(self.staff_user)
        list_response = self.client.get(self.list_url())
        queue_response = self.client.get(reverse('campaigns:approval_queue'))
        self.assertEqual(
            list_response.context['site_review_count'],
            len(queue_response.context['review_table'].rows),
        )


class TestNonStaffPendingReviewHidden(CampaignViewTestBase):
    """D-09/SUBMIT-02: non-staff see approved AND rejected rows; only pending_review is hidden."""

    def test_anonymous_queryset_excludes_pending_review(self):
        response = self.client.get(self.table_url())
        table = response.context['table']
        seen_statuses = {self._row_value(row.record, 'approval_status') for row in table.page.object_list}
        self.assertNotIn(CampaignRun.ApprovalStatus.PENDING_REVIEW, seen_statuses)

    def test_anonymous_queryset_still_shows_approved_and_rejected(self):
        response = self.client.get(self.table_url())
        table = response.context['table']
        seen_statuses = {self._row_value(row.record, 'approval_status') for row in table.page.object_list}
        self.assertIn(CampaignRun.ApprovalStatus.APPROVED, seen_statuses)
        self.assertIn(CampaignRun.ApprovalStatus.REJECTED, seen_statuses)

    def test_anonymous_total_row_count_excludes_pending(self):
        response = self.client.get(self.table_url())
        table = response.context['table']
        expected_count = sum(1 for run in self.runs if run.approval_status != CampaignRun.ApprovalStatus.PENDING_REVIEW)
        self.assertEqual(table.paginator.count, expected_count)

    def test_staff_sees_all_approval_statuses_including_pending(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        table = response.context['table']
        seen_statuses = {self._row_value(row.record, 'approval_status') for row in table.page.object_list}
        self.assertEqual(seen_statuses, set(CampaignRun.ApprovalStatus.values))


class TestCampaignDetailIntegration(CampaignViewTestBase):
    """VIEW-02: target-detail page shows one campaign link per matching campaign (D-01/D-02),
    discovered via TargetList membership; the navbar exposes a "Campaigns" entry (D-03)."""

    @classmethod
    def setUpTestData(cls) -> None:
        super().setUpTestData()
        # cls.campaign (base fixture) already carries 30 CampaignRun rows, so it qualifies as
        # a campaign. Add a member Target via TargetList membership (D-01 -- never via
        # CampaignRun's optional target FK) and a second, unrelated Target in no campaign.
        cls.member_target = NonSiderealTargetFactory.create()
        cls.campaign.targets.add(cls.member_target)
        cls.other_target = NonSiderealTargetFactory.create()

    def test_target_detail_shows_campaign_link(self):
        response = self.client.get(reverse('tom_targets:detail', kwargs={'pk': self.member_target.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.table_url())
        self.assertContains(response, f'View {self.campaign.name} Runs')

    def test_target_detail_no_campaign_for_unrelated_target(self):
        response = self.client.get(reverse('tom_targets:detail', kwargs={'pk': self.other_target.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, self.table_url())

    def test_navbar_shows_campaigns_entry(self):
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'<a class="nav-link" href="{self.list_url()}">Campaigns</a>')


class TestCampaignRunRowAnchor(CampaignViewTestBase):
    """D-13 (Phase 33 Plan 02): every CampaignRunTable row carries an id="run-{pk}"
    anchor -- the landing spot for the calendar decoration's campaign-table link -- for
    staff (model-instance rows) and anonymous (dict rows from .values()) readers alike,
    and a row whose pk cannot be resolved carries no id attribute at all.
    """

    def test_staff_get_contains_run_row_id(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn(f'id="run-{self.most_recent_run.pk}"', content)
        self.assertNotIn('id="run-None"', content)

    def test_anonymous_get_contains_run_row_id(self):
        """The dict-row branch -- the case _campaign_run_row_id's Accessor form exists
        for and the one most likely to regress."""
        response = self.client.get(self.table_url())
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn(f'id="run-{self.most_recent_run.pk}"', content)
        self.assertNotIn('id="run-None"', content)

    def test_row_attrs_callable_returns_none_for_unresolvable_pk(self):
        """Direct unit assertion on the callable itself: an empty dict is the cheapest
        record with no resolvable pk -- must return None, never the string 'run-None'."""
        self.assertIsNone(_campaign_run_row_id({}))

    def test_staff_get_contains_tr_target_highlight_rule(self):
        """CR-01 (Phase 33 Plan 06): the D-13 highlight rule must actually be served in the
        rendered page, not just sit in the template source outside any rendered block."""
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'tr:target > *')
        self.assertContains(response, '--bs-table-bg: #fff3cd')

    def test_anonymous_get_contains_tr_target_highlight_rule(self):
        """CR-01, anonymous/dict-row branch -- the highlight rule is page-level CSS, not
        per-row markup, so it must be served identically regardless of viewer."""
        response = self.client.get(self.table_url())
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'tr:target > *')
        self.assertContains(response, '--bs-table-bg: #fff3cd')

    def test_empty_campaign_still_serves_tr_target_highlight_rule(self):
        """ANNOT-02 empty edge: the highlight rule ships with the page, not with a row --
        a campaign with zero run rows must still serve it."""
        response = self.client.get(self.table_url(campaign=self.empty_campaign))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'tr:target > *')
        self.assertContains(response, '--bs-table-bg: #fff3cd')


class TestCampaignRunAnchorPagination(CampaignViewTestBase):
    """WR-08 (Phase 33 Plan 06): pins a known, documented limitation as a tested constraint
    rather than a silent dead link. The calendar decoration's #run-{pk} campaign-table link
    carries no page parameter, so it always lands on page 1 -- a run that sorts past page 1
    under CampaignRunTableView's default window_start-descending order has no id="run-{pk}"
    anchor in the unpaginated page-1 document at all. See docs/runbooks/telescope_runs_calendar.rst
    (added by plan 33-08) for the operator-facing wording.
    """

    @classmethod
    def setUpTestData(cls) -> None:
        cls.pagination_campaign = TargetList.objects.create(name='Pagination Campaign')
        cls.pagination_runs = []
        for i in range(26):
            # Descending-distinct window_start values so run i=0 (earliest date, therefore
            # LAST under window_start-descending sort) is the one run that falls onto page 2
            # under per_page: 25.
            window_date = _BASE_DATE + timedelta(days=i)
            cls.pagination_runs.append(
                CampaignRun.objects.create(
                    campaign=cls.pagination_campaign,
                    telescope_instrument=f'FTN/MuSCAT3-page-{i}',
                    window_start=window_date,
                    window_end=window_date,
                    run_status=CampaignRun.RunStatus.PLANNED,
                    approval_status=CampaignRun.ApprovalStatus.APPROVED,
                )
            )
        # Oldest window_start -- sorts last (descending), so it's the sole page-2 row.
        cls.oldest_run = cls.pagination_runs[0]

    def _pagination_table_url(self):
        return reverse('campaigns:table', kwargs={'pk': self.pagination_campaign.pk})

    def test_oldest_run_has_no_anchor_on_page_1(self):
        response = self.client.get(self._pagination_table_url())
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(f'id="run-{self.oldest_run.pk}"', response.content.decode())

    def test_oldest_run_anchor_present_on_page_2(self):
        response = self.client.get(self._pagination_table_url(), {'page': 2})
        self.assertEqual(response.status_code, 200)
        self.assertIn(f'id="run-{self.oldest_run.pk}"', response.content.decode())


# Each rendered row's opening tag and the first link inside it (the instrument cell is the first
# column), so a test can check that a row's link points at that same row and no other.
_ROW_AND_FIRST_LINK_RE = re.compile(r'<tr[^>]*\bid="run-(\d+)"[^>]*>.*?<a href="([^"]*)" title="([^"]*)">', re.DOTALL)


class TestCampaignRunRowLink(CampaignViewTestBase):
    """FIX-13 (D-07, UI-SPEC Surface 1): the instrument cell links to its own run -- the admin
    change page for staff (model rows), the row's own ``#run-<pk>`` anchor for everyone else
    (dict rows) -- and the public page never carries an admin URL."""

    def _admin_url(self, run):
        return reverse('admin:solsys_code_campaignrun_change', args=[run.pk])

    def test_staff_rows_link_to_the_admin_change_page(self):
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url())
        self.assertContains(
            response,
            f'<a href="{self._admin_url(self.most_recent_run)}" title="Open this run in the admin">'
            f'{self.most_recent_run.telescope_instrument}</a>',
            html=True,
        )

    def test_anonymous_rows_link_to_their_own_anchor_and_no_admin_url(self):
        response = self.client.get(self.table_url())
        content = response.content.decode()
        self.assertContains(
            response,
            f'<a href="#run-{self.most_recent_run.pk}" title="Link to this run">'
            f'{self.most_recent_run.telescope_instrument}</a>',
            html=True,
        )
        self.assertNotIn('/admin/', content)
        self.assertNotIn('Open this run in the admin', content)

    def test_each_anonymous_row_links_only_to_itself(self):
        """Edge FIX-13 adjacency: the pk in every row's href is that row's own id."""
        content = self.client.get(self.table_url()).content.decode()
        pairs = _ROW_AND_FIRST_LINK_RE.findall(content)
        self.assertEqual(len(pairs), 20)  # 30 runs, 10 pending-review hidden from the public
        for row_pk, href, title in pairs:
            self.assertEqual(href, f'#run-{row_pk}')
            self.assertEqual(title, 'Link to this run')

    def test_each_staff_row_links_only_to_its_own_admin_page(self):
        self.client.force_login(self.staff_user)
        content = self.client.get(self.table_url()).content.decode()
        pairs = _ROW_AND_FIRST_LINK_RE.findall(content)
        self.assertEqual(len(pairs), 25)
        for row_pk, href, title in pairs:
            self.assertEqual(href, reverse('admin:solsys_code_campaignrun_change', args=[int(row_pk)]))
            self.assertEqual(title, 'Open this run in the admin')

    def test_blank_instrument_text_renders_run_pk_label_never_an_empty_link(self):
        blank = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='',
            window_start=date(2027, 1, 1),
            window_end=date(2027, 1, 1),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        anon = self.client.get(self.table_url())
        self.assertContains(anon, f'<a href="#run-{blank.pk}" title="Link to this run">Run {blank.pk}</a>', html=True)
        self.assertNotIn('"></a>', anon.content.decode())

        self.client.force_login(self.staff_user)
        staff = self.client.get(self.table_url())
        self.assertContains(
            staff,
            f'<a href="{self._admin_url(blank)}" title="Open this run in the admin">Run {blank.pk}</a>',
            html=True,
        )
        self.assertNotIn('"></a>', staff.content.decode())

    def test_instrument_text_is_escaped_inside_the_link(self):
        """T-41.1-35: community-edited instrument text is autoescaped by format_html."""
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='<b>"x"</b>',
            window_start=date(2027, 1, 2),
            window_end=date(2027, 1, 2),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        for login in (False, True):
            if login:
                self.client.force_login(self.staff_user)
            content = self.client.get(self.table_url()).content.decode()
            self.assertIn('&lt;b&gt;&quot;x&quot;&lt;/b&gt;</a>', content)
            self.assertNotIn('<b>"x"</b>', content)

    def test_sorting_by_the_instrument_column_still_orders_by_its_text(self):
        """Edge FIX-13 ordering: the link changes the cell, not the sort key or paging."""
        self.client.force_login(self.staff_user)
        response = self.client.get(self.table_url(), {'sort': 'telescope_instrument'})
        table = response.context['table']
        texts = [row.record.telescope_instrument for row in table.page.object_list]
        self.assertEqual(len(texts), 25)
        self.assertEqual(texts, sorted(r.telescope_instrument for r in self.runs)[:25])

    def test_header_text_is_unchanged(self):
        response = self.client.get(self.table_url())
        self.assertContains(response, 'Telescope / instrument')

    def test_render_method_handles_dict_and_model_rows_without_the_request(self):
        """UI E1 partial: the link kind follows the row type, never request.user."""
        table = CampaignRunTable([])
        run = self.most_recent_run
        model_cell = table.render_telescope_instrument(run)
        dict_cell = table.render_telescope_instrument({'pk': run.pk, 'telescope_instrument': run.telescope_instrument})
        self.assertIn(self._admin_url(run), model_cell)
        self.assertIn(f'href="#run-{run.pk}"', dict_cell)
        self.assertNotIn('/admin/', dict_cell)
        # A record with no resolvable pk renders its text only, never a link.
        self.assertEqual(str(table.render_telescope_instrument({'telescope_instrument': 'A<b>'})), 'A&lt;b&gt;')

    def test_approval_queue_instrument_cells_link_to_the_admin(self):
        pending = self.runs[_TOTAL_RUNS - 2]  # PENDING_REVIEW in the shared fixture
        self.client.force_login(self.staff_user)
        response = self.client.get(reverse('campaigns:approval_queue'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            f'<a href="{self._admin_url(pending)}" title="Open this run in the admin">'
            f'{pending.telescope_instrument}</a>',
            html=True,
        )


# todo 2026-10-07 / Phase 39.1 SPEED-03: a private cache even if a host's local_settings.py overrides
# the test-only CACHES; subclasses inherit the override.
@override_settings(CACHES=TEST_CACHES)
class TestGapAnalysisSiteUnknownCount(TestCase):
    """GAPB-01/D-17: the gap page's site-unknown count line renders only when there's
    something to report, and states the count plainly rather than silently dropping an
    observation the analysis could not place on a site."""

    @classmethod
    def setUpTestData(cls) -> None:
        cls.site = Observatory.objects.create(
            obscode='F65',
            name='Haleakala (FTN)',
            short_name='FTN',
            lon=-156.2570,
            lat=20.7075,
            altitude=3055.0,
            timezone='Pacific/Honolulu',
        )
        cls.target = NonSiderealTargetFactory.create()
        cls.campaign = TargetList.objects.create(name='Site Unknown Campaign')
        cls.campaign.targets.add(cls.target)
        # A resolved-site approved run is required for gap_analysis_available() to be True
        # (D-14) -- this run's own window plays no other part in either test below.
        CampaignRun.objects.create(
            campaign=cls.campaign,
            telescope_instrument='FTN/MuSCAT3',
            site=cls.site,
            window_start=date(2026, 6, 1),
            window_end=date(2026, 6, 1),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            run_status=CampaignRun.RunStatus.OBSERVED,
        )

    def setUp(self):
        # get_or_compute_gap() caches its result for an hour, keyed by campaign/target/site/
        # date-range -- both tests below hit the same key, so a cache hit from whichever test
        # runs first (alphabetical order, not declaration order) would silently make the
        # second test see a stale result. Never share cache state across test methods here.
        cache.clear()

    def _gap_url(self):
        return reverse('campaigns:gap_analysis', kwargs={'pk': self.campaign.pk})

    def test_site_unknown_count_line_renders_when_nonzero(self):
        # 34-01/WR-02 precedent: disconnect the observation projector's post_save receiver
        # around this fixture -- its deliberately site-less `parameters` would otherwise
        # either log as 'unprojectable' or auto-create a CalendarEventMeta this test never
        # asked for.
        post_save.disconnect(
            receiver_on_record_save,
            sender=ObservationRecord,
            dispatch_uid='solsys_code.observation_projector.post_save',
        )
        try:
            ObservationRecord.objects.create(
                target=self.target,
                facility='LCO',
                observation_id='SITEUNKNOWN-1',
                status='COMPLETED',
                scheduled_start=datetime(2026, 6, 5, 22, 0, tzinfo=dt_timezone.utc),
                scheduled_end=datetime(2026, 6, 6, 4, 0, tzinfo=dt_timezone.utc),
                parameters={},
            )
        finally:
            post_save.connect(
                receiver_on_record_save,
                sender=ObservationRecord,
                weak=False,
                dispatch_uid='solsys_code.observation_projector.post_save',
            )

        response = self.client.get(self._gap_url(), {'site': self.site.pk})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '1 observation(s)')
        self.assertContains(response, 'could not')
        self.assertContains(response, 'not ignored')

    def test_site_unknown_count_line_absent_when_zero(self):
        response = self.client.get(self._gap_url(), {'site': self.site.pk})

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, 'not ignored')


# todo 2026-10-07 / Phase 39.1 SPEED-03: a private cache even if a host's local_settings.py overrides
# the test-only CACHES; subclasses inherit the override.
@override_settings(CACHES=TEST_CACHES)
class CampaignTallyViewTestBase(TestCase):
    """Shared fixture for the TALLY-01/02 Progress-column and roll-up tests: one
    resolvable ground Observatory (fixed UTC-10, no DST -- mirrors
    ``test_campaign_tally.CampaignTallyTestBase``) and a campaign, plus run/link factory
    helpers matching that module's own fixture shape so the two test suites agree on what a
    linked record's state means.
    """

    @classmethod
    def setUpTestData(cls) -> None:
        cls.site = Observatory.objects.create(
            obscode='F65',
            name='Haleakala Observatory',
            short_name='FTN',
            lat=20.7069,
            lon=-156.2570,
            altitude=3055,
            timezone='Pacific/Honolulu',
            observations_type=Observatory.OPTICAL_OBSTYPE,
        )
        cls.campaign = TargetList.objects.create(name='Tally View Campaign')

    def _make_run(self, **overrides) -> CampaignRun:
        kwargs = {
            'campaign': self.campaign,
            'approval_status': CampaignRun.ApprovalStatus.APPROVED,
            'telescope_instrument': f'FTN/FLOYDS-{uuid4().hex[:8]}',
            'site': self.site,
            'site_raw': 'F65',
            'window_start': date(2026, 7, 9),
            'window_end': date(2026, 7, 11),
        }
        kwargs.update(overrides)
        return CampaignRun.objects.create(**kwargs)

    def _link_record(self, run: CampaignRun, group: ObservationGroup | None = None, **overrides) -> ObservationRecord:
        """Create one linked ObservationRecord (COMPLETED/OBSERVED by default), matching
        ``test_campaign_tally.CampaignTallyTestBase._link_record()``'s fixture shape."""
        target = NonSiderealTargetFactory.create()
        owner = User.objects.create(username=f'obs-owner-{uuid4().hex[:8]}')
        kwargs = {
            'target': target,
            'user': owner,
            'facility': 'LCO',
            'observation_id': f'obs-{uuid4().hex[:8]}',
            'status': 'COMPLETED',
            'scheduled_start': None,
            'scheduled_end': None,
            'parameters': {},
        }
        kwargs.update(overrides)
        record = ObservationRecord.objects.create(**kwargs)
        CampaignRunObservation.objects.create(run=run, observation_record=record)
        if group is not None:
            group.observation_records.add(record)
        return record

    def _make_alloc_event(self, run: CampaignRun, night: date, *, end_time: datetime) -> CalendarEvent:
        """One ``ALLOC:``-namespaced CalendarEvent for ``run``/``night`` -- mirrors
        ``test_campaign_tally.CampaignTallyTestBase._make_alloc_event()``."""
        return CalendarEvent.objects.create(
            title=f'{run.telescope_instrument} allocation',
            start_time=end_time - timedelta(hours=8),
            end_time=end_time,
            url=allocation_night_url(run, night),
        )


class TestCampaignRunTableProgressColumn(CampaignTallyViewTestBase):
    """TALLY-01/D-08: a public Progress cell on every run row, computed for the whole table
    in one pass and never a per-row query."""

    def setUp(self):
        # Each test's fresh CampaignRun can land on the same pk a prior test's rolled-back
        # transaction used (sqlite reuses rowids after rollback) -- without clearing the
        # cache, a stale campaign_tally cache entry keyed on that reused pk (with the same
        # "no linked records" records_version) would be returned instead of a fresh
        # computation, exactly as TestCampaignRollup.setUp() already guards against.
        cache.clear()

    def test_progress_cell_shows_groups_records_and_ordered_segments(self):
        run = self._make_run()
        group1 = ObservationGroup.objects.create(name='Group A')
        group2 = ObservationGroup.objects.create(name='Group B')
        self._link_record(
            run,
            group=group1,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        self._link_record(
            run,
            group=group2,
            status='PENDING',
            scheduled_start=datetime(2026, 7, 11, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 11, 3, 30, tzinfo=dt_timezone.utc),
        )
        self._link_record(
            run,
            status='WINDOW_EXPIRED',
            scheduled_start=datetime(2026, 7, 12, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 12, 3, 30, tzinfo=dt_timezone.utc),
        )

        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn('2 groups', content)
        self.assertIn('3 records', content)
        # Fixed order: observed, scheduled, expired-or-failed, unused -- and never split
        # across lines in a way that reorders the segments.
        marker_positions = [content.find(marker) for marker in ('[O]', '[S]', '[X/F]', '[U]')]
        self.assertGreater(min(marker_positions), -1)
        self.assertEqual(marker_positions, sorted(marker_positions))
        self.assertIn('[O] 1', content)
        self.assertIn('[S] 1', content)
        self.assertIn('[X/F] 1', content)

    def test_run_with_nothing_linked_renders_zeros_not_an_empty_cell(self):
        self._make_run()
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn('0 groups', content)
        self.assertIn('0 records', content)
        self.assertIn('[O] 0', content)
        self.assertIn('[S] 0', content)
        self.assertIn('[X/F] 0', content)
        self.assertNotIn('[U] 0', content)  # never zero for an unknown/not-yet-fetched figure

    def test_unused_segment_reads_exact_when_an_allocation_run_has_still_standing_nights(self):
        run = self._make_run(telescope_instrument='FTN/Exact')
        self._make_alloc_event(run, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertContains(response, '[U] 1')

    def test_unused_segment_reads_as_an_estimate_for_a_container_run_with_a_fetched_proposal(self):
        self._make_run(telescope_instrument='FTN/Estimate', proposal_code='EST-2026A-001')
        ProposalTimeAllocation.objects.create(
            proposal_code='EST-2026A-001',
            allocation_type='std',
            allocated_hours=30.0,
            used_hours=0.0,
            fetched_at=timezone.now(),
        )
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertContains(response, '[U] ≈3')

    def test_unused_segment_reads_not_yet_known_before_any_fetch(self):
        # FIX-10 (41.1-12): a coded run's not-yet-known figure moved to its proposal line above
        # the table; a run with a blank code still reads it in its own cell (UI-SPEC F1).
        self._make_run(telescope_instrument='FTN/Unknown', proposal_code='NEVER-FETCHED-001')
        self._make_run(telescope_instrument='FTN/UnknownBlank')
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertContains(response, 'NEVER-FETCHED-001:</span> [U] unused nights not yet known')
        self.assertContains(response, '[U] not yet known', count=1)

    def test_anonymous_and_staff_requests_render_the_same_segments(self):
        staff_user = User.objects.create_user(username='progress-staff', password='pw', is_staff=True)
        run = self._make_run()
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})

        anon_content = self.client.get(url).content.decode()

        staff_client = self.client
        staff_client.force_login(staff_user)
        staff_content = staff_client.get(url).content.decode()

        for marker in ('[O] 1', '[S] 0', '[X/F] 0'):
            self.assertIn(marker, anon_content)
            self.assertIn(marker, staff_content)

    def test_get_queryset_is_unchanged_and_no_field_added_for_the_tally(self):
        """T-37-17: the tally must never widen ALLOWED_FIELDS_FOR_NON_STAFF."""
        from solsys_code.campaign_views import ALLOWED_FIELDS_FOR_NON_STAFF

        self.assertNotIn('progress', ALLOWED_FIELDS_FOR_NON_STAFF)
        self.assertNotIn('tally', ALLOWED_FIELDS_FOR_NON_STAFF)

    def test_page_query_count_grows_by_a_bounded_per_row_amount_not_unboundedly(self):
        """D-08/T-37-19, revised for CR-02 (37-REVIEW.md) and again for G-37-4 (37-08-PLAN.md,
        Task 3): the five link/night-count tally fields (groups/records/nights_observed/
        nights_scheduled/nights_failed) are still fully cached and batched -- an
        already-cached row costs zero marginal queries for those. CR-02 requires the three
        unused_* fields to be recomputed LIVE on every call, even a cache hit (never served
        from the cached value), so the calendar's live [U] marker and the table's unused
        count can never visibly disagree for up to TALLY_CACHE_TTL_SECONDS the way they
        could before that fix -- that live recomputation costs two queries per row (one
        allocation-event lookup, one proposal-allocation existence check). G-37-4's fix adds
        a THIRD query for the added row: the roll-up strip above this same table is also
        computed on this page, and its own live unused pass (_apply_rollup_unused_fields())
        issues one more allocation-event lookup for the run just added, on top of the two the
        row's own per-run split already costs -- the price of the strip agreeing with the row
        beneath it. Pinned here at exactly 3 extra queries for the one added row, so a future
        regression that makes it grow per LINKED RECORD instead of per RENDERED ROW is still
        caught."""
        run1 = self._make_run(telescope_instrument='FTN/Q1')
        run2 = self._make_run(telescope_instrument='FTN/Q2')
        campaign_tally.tallies_for_runs([run1, run2])
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})

        # Prime any process-level framework caches (e.g. ContentType) with one throwaway
        # request first -- the very first request in a test process costs extra queries for
        # reasons unrelated to this feature, which would bias the two-vs-three comparison.
        self.client.get(url)

        with CaptureQueriesContext(connection) as ctx_two:
            self.client.get(url)
        two_row_count = len(ctx_two.captured_queries)

        run3 = self._make_run(telescope_instrument='FTN/Q3')
        campaign_tally.tallies_for_runs([run3])

        with CaptureQueriesContext(connection) as ctx_three:
            self.client.get(url)
        three_row_count = len(ctx_three.captured_queries)

        self.assertEqual(three_row_count - two_row_count, 3)


class TestProposalUnusedLines(CampaignTallyViewTestBase):
    """FIX-10 (D-08, UI-SPEC Surface 2 and F1): one unused-nights line per proposal code above
    the table, inside the roll-up card; a run row whose figure is that proposal-level estimate
    drops its ``[U]`` segment, a run with its own allocation events keeps ``[U] n``, and a run
    with a blank code keeps ``[U] not yet known``."""

    def setUp(self):
        cache.clear()

    def _url(self):
        return reverse('campaigns:table', kwargs={'pk': self.campaign.pk})

    @staticmethod
    def _allocation(code: str, unused_hours: float, used_hours: float = 0.0) -> ProposalTimeAllocation:
        return ProposalTimeAllocation.objects.create(
            proposal_code=code,
            semester='2026B',
            instrument_type='1M0-SCICAM-SINISTRO',
            allocation_type='std',
            allocated_hours=unused_hours + used_hours,
            used_hours=used_hours,
            fetched_at=timezone.now(),
        )

    @staticmethod
    def _progress_cells(response) -> dict[int, str]:
        table = response.context['table']
        return {
            Accessor('pk').resolve(row.record, quiet=True): str(row.get_cell('progress'))
            for row in table.paginated_rows
        }

    def test_two_runs_sharing_a_code_give_one_line_and_three_segment_rows(self):
        run_a = self._make_run(telescope_instrument='FTN/KeyA', proposal_code='KEY2026B-004')
        run_b = self._make_run(telescope_instrument='FTN/KeyB', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)

        response = self.client.get(self._url())
        content = response.content.decode()
        self.assertEqual(content.count('KEY2026B-004:</span>'), 1)
        self.assertContains(
            response,
            '<div class="mt-1" title="Unused awarded night"><span class="fw-bold">KEY2026B-004:</span> '
            '[U] ≈14 unused nights</div>',
            html=True,
        )
        self.assertEqual(
            response.context['proposal_unused_lines'],
            [{'code': 'KEY2026B-004', 'text': '[U] ≈14 unused nights', 'title': 'Unused awarded night'}],
        )
        cells = self._progress_cells(response)
        for run in (run_a, run_b):
            self.assertIn('[O] 0 [S] 0 [X/F] 0</span>', cells[run.pk])
            self.assertNotIn('[U]', cells[run.pk])
            self.assertNotIn('Unused awarded night', cells[run.pk])
            self.assertIn('title="Observed, Scheduled, Expired/failed"', cells[run.pk])
            # The cell stays exactly two lines.
            self.assertEqual(cells[run.pk].count('d-block text-nowrap'), 2)

    def test_one_night_is_singular_and_zero_is_plural(self):
        self._make_run(telescope_instrument='FTN/One', proposal_code='ONE-001')
        self._make_run(telescope_instrument='FTN/Zero', proposal_code='ZERO-001')
        self._allocation('ONE-001', 10.0)
        self._allocation('ZERO-001', 0.0, used_hours=10.0)

        lines = self.client.get(self._url()).context['proposal_unused_lines']
        self.assertEqual(
            [(line['code'], line['text']) for line in lines],
            [('ONE-001', '[U] ≈1 unused night'), ('ZERO-001', '[U] ≈0 unused nights')],
        )

    def test_an_unfetched_code_reads_not_yet_known_never_zero(self):
        run = self._make_run(telescope_instrument='FTN/Unfetched', proposal_code='NEVER-41-12')
        response = self.client.get(self._url())
        self.assertContains(
            response,
            '<div class="mt-1" title="Unused awarded night"><span class="fw-bold">NEVER-41-12:</span> '
            '[U] unused nights not yet known</div>',
            html=True,
        )
        self.assertNotIn('≈0', response.content.decode())
        self.assertNotIn('[U]', self._progress_cells(response)[run.pk])

    def test_no_line_and_no_heading_when_no_code_has_an_estimate(self):
        """Edge FIX-10 empty / UI E2 empty."""
        run_exact = self._make_run(telescope_instrument='FTN/Exact')
        self._make_alloc_event(run_exact, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_run(telescope_instrument='FTN/Blank')
        response = self.client.get(self._url())
        self.assertEqual(response.context['proposal_unused_lines'], [])
        self.assertNotIn('unused night', response.content.decode())

    def test_own_allocation_run_keeps_its_count_beside_an_estimate_run_of_the_same_code(self):
        """Edge FIX-10 adjacency: one line for the code; the own-allocation run keeps [U] n."""
        run_own = self._make_run(telescope_instrument='FTN/Own', proposal_code='MIX-41-12')
        self._make_alloc_event(run_own, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        run_est = self._make_run(telescope_instrument='FTN/Est', proposal_code='MIX-41-12')
        self._allocation('MIX-41-12', 30.0)

        response = self.client.get(self._url())
        self.assertEqual(response.content.decode().count('MIX-41-12:</span>'), 1)
        cells = self._progress_cells(response)
        self.assertIn('[U] 1', cells[run_own.pk])
        self.assertNotIn('[U]', cells[run_est.pk])

    def test_a_blank_code_run_keeps_its_not_yet_known_segment(self):
        """UI-SPEC F1: no line can carry a blank code's figure, so its row keeps it."""
        run_blank = self._make_run(telescope_instrument='FTN/BlankCode')
        self._make_run(telescope_instrument='FTN/Coded', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)

        cells = self._progress_cells(self.client.get(self._url()))
        self.assertIn('[U] not yet known', cells[run_blank.pk])

    def test_lines_sort_case_insensitively(self):
        for code in ('b-41-12', 'KEY2026B-004', 'A-41-12'):
            self._make_run(telescope_instrument=f'FTN/{code}', proposal_code=code)
        codes = [line['code'] for line in self.client.get(self._url()).context['proposal_unused_lines']]
        self.assertEqual(codes, ['A-41-12', 'b-41-12', 'KEY2026B-004'])

    def test_paging_and_the_status_filter_do_not_change_the_lines(self):
        """UI E2 zero-one-many: the set is campaign-wide."""
        for i in range(3):
            self._make_run(telescope_instrument=f'FTN/Page{i}', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)
        expected = [{'code': 'KEY2026B-004', 'text': '[U] ≈14 unused nights', 'title': 'Unused awarded night'}]

        for params in ({'per_page': 1, 'page': 3}, {'run_status': CampaignRun.RunStatus.CANCELLED}):
            response = self.client.get(self._url(), params)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.context['proposal_unused_lines'], expected)

    def test_a_staff_only_pending_run_drops_its_segment_only_when_its_code_has_a_line(self):
        """Plan decision: a pending-review run is not in the roll-up, so it keeps its own [U]
        unless an approved run's code put a line above the table."""
        staff = User.objects.create_user(username='lines-staff', password='pw', is_staff=True)
        pending_alone = self._make_run(
            telescope_instrument='FTN/PendingAlone',
            proposal_code='PENDING-41-12',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )
        pending_shared = self._make_run(
            telescope_instrument='FTN/PendingShared',
            proposal_code='KEY2026B-004',
            approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW,
        )
        self._make_run(telescope_instrument='FTN/Approved', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)

        self.client.force_login(staff)
        response = self.client.get(self._url())
        self.assertEqual([line['code'] for line in response.context['proposal_unused_lines']], ['KEY2026B-004'])
        cells = self._progress_cells(response)
        self.assertIn('[U] not yet known', cells[pending_alone.pk])
        self.assertNotIn('[U]', cells[pending_shared.pk])

    def test_a_code_is_escaped_in_its_line(self):
        self._make_run(telescope_instrument='FTN/Xss', proposal_code='<i>x</i>')
        content = self.client.get(self._url()).content.decode()
        self.assertIn('&lt;i&gt;x&lt;/i&gt;:</span>', content)
        self.assertNotIn('<i>x</i>', content)

    def test_the_public_table_data_never_carries_the_proposal_code(self):
        """T-41.1-34: the run set reaches the table as pks, never as a row field."""
        self._make_run(telescope_instrument='FTN/Public', proposal_code='KEY2026B-004')
        self._allocation('KEY2026B-004', 140.0)
        response = self.client.get(self._url())
        self.assertNotIn('proposal_code', campaign_views.ALLOWED_FIELDS_FOR_NON_STAFF)
        for row in response.context['table'].paginated_rows:
            self.assertIsInstance(row.record, dict)
            self.assertNotIn('proposal_code', row.record)
        self.assertEqual(len(response.context['table'].proposal_level_pks), 1)


class TestProgressColumnCoversEveryRenderedRow(CampaignTallyViewTestBase):
    """G-37-5/CR-01: every row django-tables2 actually renders carries a real Progress
    tally -- under ``?sort=``, ``?per_page=``, ``?page=``, and any combination of the
    three -- not only the page a pre-``RequestConfig`` slice predicted.

    Named and asserted for the coverage PROPERTY (every rendered row has a tally), never
    for the mechanism or for row order: the set of pks resolved from
    ``table.paginated_rows`` must equal the set of keys in ``table.tallies``, with no
    assertion anywhere in this class on which order those rows render in.
    """

    def setUp(self):
        # Same pk-reuse rationale as TestCampaignRunTableProgressColumn.setUp().
        cache.clear()

    def test_per_page_field_name_used_by_the_cap_matches_the_table(self):
        """WR-06 (37-REVIEW.md): CampaignRunTableView.get() resolves the query-string field
        name it caps from ``CampaignRunTable``'s own Meta rather than restating the literal
        ``'per_page'`` -- this pins that they agree with what django-tables2's own
        ``RequestConfig.configure()`` reads (``table.prefixed_per_page_field``), so a future
        ``prefix`` or ``per_page_field`` override on ``CampaignRunTable.Meta`` would break
        this test loudly instead of silently disabling the cap."""
        self.assertEqual(CampaignRunTable(data=[]).prefixed_per_page_field, 'per_page')

    def _make_thirty_runs(self) -> list[CampaignRun]:
        """30 runs on ``self.campaign``, each with a distinct ``window_start`` so
        ``get_queryset()``'s default nulls-last descending order is well defined. Each
        run's ``telescope_instrument`` carries a ``uuid4`` suffix (via the inherited
        ``_make_run()``), so sorting by that column produces an order genuinely different
        from the ``window_start``-descending default -- exactly the mismatch G-37-5 is
        about."""
        runs = []
        for i in range(30):
            window_date = _BASE_DATE + timedelta(days=i)
            runs.append(self._make_run(window_start=window_date, window_end=window_date))
        return runs

    def _assert_full_coverage(self, response):
        """The two invariants every case in this class checks: zero muted not-available
        Progress cells in the rendered body, and the rendered-pk set equals the tallies
        key set -- SET equality, never a list or an order comparison (the ordering
        must_have; this probe is literally the ``?sort=`` bug)."""
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        not_available_count = content.count('Progress not available')
        table = response.context['table']
        rendered_pks = {Accessor('pk').resolve(row.record, quiet=True) for row in table.paginated_rows}
        rendered_pks.discard(None)
        self.assertEqual(
            not_available_count,
            0,
            f'{not_available_count} occurrences of the not-available token in the rendered body '
            f'({len(rendered_pks)} rows rendered)',
        )
        self.assertEqual(rendered_pks, set(table.tallies))
        return rendered_pks

    def test_sorted_request_covers_every_rendered_row(self):
        """RED today: sorting by telescope_instrument re-orders the table AFTER
        get_table_kwargs() already sliced the first 25 pks in window_start order, so 5 of
        the 25 rendered rows have no entry in table.tallies (10 occurrences of the token,
        two per cell -- the title attribute and the body text)."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'sort': '-telescope_instrument'})
        rendered_pks = self._assert_full_coverage(response)
        self.assertEqual(len(rendered_pks), 25)

    def test_unsorted_request_still_covers_every_rendered_row(self):
        """The un-sorted control: same 30-run campaign, no query string, zero occurrences
        of the token too -- distinguishes "the sort broke it" from "the fixture never had
        tallies at all"."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url)
        rendered_pks = self._assert_full_coverage(response)
        self.assertEqual(len(rendered_pks), 25)

    def test_per_page_widened_covers_every_rendered_row(self):
        """RED before the Task 1 fix and the T-37-09-02 cap: 10 occurrences of the token
        (5 of 30 rows) when ``per_page`` widens the page past the old hardcoded 25-row
        tally slice. ``?per_page=50`` is at/below MAX_TABLE_PER_PAGE, so it must be
        honoured exactly -- all 30 rows render."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'per_page': '50'})
        rendered_pks = self._assert_full_coverage(response)
        self.assertEqual(len(rendered_pks), 30)

    def test_sort_and_per_page_combined_cover_every_rendered_row(self):
        """Both G-37-5 GET params applied at once -- still zero."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'sort': 'telescope_instrument', 'per_page': '50'})
        rendered_pks = self._assert_full_coverage(response)
        self.assertEqual(len(rendered_pks), 30)

    def test_sorted_page_two_boundary_covers_every_rendered_row(self):
        """Adjacency: the short final page of a sorted 30-run campaign -- rows 25/26
        change identity when the sort changes, and this is the short 5-row tail."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'sort': '-telescope_instrument', 'page': '2'})
        rendered_pks = self._assert_full_coverage(response)
        self.assertEqual(len(rendered_pks), 5)

    def test_tied_window_start_ordering_covers_every_rendered_row(self):
        """SQLite gives no tie-break guarantee for rows whose ``window_start`` compares
        equal, so the default ``get_queryset()`` ordering has real ties here. Coverage is
        asserted, never which of the tied rows lands on which page -- the tie-break order
        itself is deliberately not a contract of this plan (TALLY-01's ordering must_have)."""
        tied_date = _BASE_DATE + timedelta(days=100)
        for _ in range(6):
            self._make_run(window_start=tied_date, window_end=tied_date)
        for i in range(25):
            window_date = _BASE_DATE + timedelta(days=i)
            self._make_run(window_start=window_date, window_end=window_date)
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url)
        self._assert_full_coverage(response)

    def test_out_of_range_page_number_covers_every_rendered_row(self):
        """RequestConfig falls back to the last page via its own EmptyPage handling; the
        tallies follow whatever it settled on, because they are read afterwards."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'sort': '-telescope_instrument', 'page': '99'})
        self._assert_full_coverage(response)

    def test_non_integer_page_number_covers_every_rendered_row(self):
        """RequestConfig falls back to page 1 via its own PageNotAnInteger handling."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'sort': '-telescope_instrument', 'page': 'banana'})
        self._assert_full_coverage(response)

    def _make_n_runs(self, n: int) -> list[CampaignRun]:
        """Like ``_make_thirty_runs()`` but for an arbitrary count -- used by the cap tests
        below (WR-01, 37-REVIEW.md), which need more runs than ``MAX_TABLE_PER_PAGE`` to make
        the cap's effect on ``per_page`` observable at all (30 runs can never expose a 100-row
        cap: every value from 30 upward renders the same 30 rows whether or not the cap
        exists)."""
        runs = []
        for i in range(n):
            window_date = _BASE_DATE + timedelta(days=i)
            runs.append(self._make_run(window_start=window_date, window_end=window_date))
        return runs

    def test_huge_per_page_is_capped_at_the_maximum(self):
        """WR-01 (37-REVIEW.md): with MORE runs than ``MAX_TABLE_PER_PAGE`` in the campaign,
        ``?per_page=100000`` must render EXACTLY ``MAX_TABLE_PER_PAGE`` rows, not merely "at
        most" -- the previous version of this test fixtured only 30 runs, so
        ``assertLessEqual(30, 100)`` held whether or not the cap existed at all (deleting the
        whole ``get()`` override left it passing)."""
        self._make_n_runs(120)
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'per_page': '100000'})
        self.assertEqual(response.status_code, 200)
        table = response.context['table']
        rendered_count = len(list(table.paginated_rows))
        self.assertEqual(rendered_count, campaign_views.MAX_TABLE_PER_PAGE)
        self.assertEqual(len(table.tallies), rendered_count)
        self._assert_full_coverage(response)

    def test_per_page_exactly_at_the_cap_is_honoured(self):
        """The boundary itself: ``?per_page=100`` (== MAX_TABLE_PER_PAGE) must render exactly
        100 rows, not be treated as one-past-the-cap."""
        self._make_n_runs(120)
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'per_page': str(campaign_views.MAX_TABLE_PER_PAGE)})
        self.assertEqual(response.status_code, 200)
        rendered_count = len(list(response.context['table'].paginated_rows))
        self.assertEqual(rendered_count, campaign_views.MAX_TABLE_PER_PAGE)
        self._assert_full_coverage(response)

    def test_first_value_above_the_cap_is_clamped_down(self):
        """The first integer actually above the cap (``MAX_TABLE_PER_PAGE + 1``) must still be
        clamped DOWN to the cap, not merely "some value <= 100 renders"."""
        self._make_n_runs(120)
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        response = self.client.get(url, {'per_page': str(campaign_views.MAX_TABLE_PER_PAGE + 1)})
        self.assertEqual(response.status_code, 200)
        rendered_count = len(list(response.context['table'].paginated_rows))
        self.assertEqual(rendered_count, campaign_views.MAX_TABLE_PER_PAGE)
        self._assert_full_coverage(response)

    def test_degenerate_per_page_falls_back_to_the_default_not_the_maximum(self):
        """CR-01 (37-REVIEW.md): a below-range ``per_page`` (``0``, ``-1``, a large negative
        value) must fall back to ``DEFAULT_TABLE_PER_PAGE`` (the view's normal page size),
        never to ``MAX_TABLE_PER_PAGE`` -- clamping the cheapest-looking query string to the
        most expensive page is the exact regression CR-01 fixed."""
        self._make_thirty_runs()
        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        for value in ('0', '-1', '-9999'):
            with self.subTest(per_page=value):
                response = self.client.get(url, {'per_page': value})
                self.assertEqual(response.status_code, 200)
                rendered_count = len(list(response.context['table'].paginated_rows))
                self.assertEqual(rendered_count, campaign_views.DEFAULT_TABLE_PER_PAGE)


class TestProgressColumnOnDegenerateCampaigns(CampaignTallyViewTestBase):
    """G-37-5 edge coverage: a campaign with zero or exactly one run must still render
    cleanly -- no exception from an empty pk list, and a single row still gets a real
    tally."""

    def setUp(self):
        cache.clear()

    def test_zero_run_campaign_renders_with_empty_tallies(self):
        empty_campaign = TargetList.objects.create(name='Zero-Run Tally Campaign')
        url = reverse('campaigns:table', kwargs={'pk': empty_campaign.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        table = response.context['table']
        self.assertEqual(table.tallies, {})
        self.assertEqual(response.content.decode().count('Progress not available'), 0)

    def test_one_run_campaign_renders_with_a_real_tally(self):
        one_run_campaign = TargetList.objects.create(name='One-Run Tally Campaign')
        CampaignRun.objects.create(
            campaign=one_run_campaign,
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
            telescope_instrument=f'FTN/Solo-{uuid4().hex[:8]}',
            site=self.site,
            site_raw='F65',
            window_start=_BASE_DATE,
            window_end=_BASE_DATE,
        )
        url = reverse('campaigns:table', kwargs={'pk': one_run_campaign.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        table = response.context['table']
        self.assertEqual(len(table.tallies), 1)
        self.assertEqual(response.content.decode().count('Progress not available'), 0)


class TestCampaignRollup(CampaignTallyViewTestBase):
    """TALLY-02/D-10: a header strip above the runs table and a nights-observed badge on
    the campaign list, rolled up only across publicly visible runs."""

    def setUp(self):
        cache.clear()

    def test_runs_page_shows_rollup_strip_with_group_record_and_segment_counts(self):
        run = self._make_run()
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        self.assertIn('1 record', content)
        self.assertIn('Observed', content)
        self.assertIn('[O]', content)

    def test_pending_review_run_excluded_from_rollup_and_not_inferable(self):
        pending_run = self._make_run(approval_status=CampaignRun.ApprovalStatus.PENDING_REVIEW)
        self._link_record(
            pending_run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        rollup = response.context['rollup']
        self.assertEqual(rollup['runs'], 0)
        self.assertEqual(rollup['records'], 0)

    def test_anonymous_get_of_runs_page_returns_200_with_rollup_content(self):
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'group')

    def test_campaign_list_badge_reads_runs_and_nights_observed(self):
        run = self._make_run()
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )
        response = self.client.get(reverse('campaigns:list'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '1 run')
        self.assertContains(response, '1 night')
        self.assertContains(response, 'observed')

    def test_campaign_list_badge_omits_nights_clause_when_zero(self):
        self._make_run()
        response = self.client.get(reverse('campaigns:list'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '1 run')
        self.assertNotContains(response, 'nights observed')

    def test_saving_a_linked_record_moves_the_rollup_on_next_load_no_clock_advance_no_cache_clear(self):
        run = self._make_run()
        table_url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})
        list_url = reverse('campaigns:list')

        first_table = self.client.get(table_url)
        self.assertEqual(first_table.context['rollup']['records'], 0)
        first_list = self.client.get(list_url)
        self.assertNotContains(first_list, 'nights observed')

        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 3, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 3, 30, tzinfo=dt_timezone.utc),
        )

        second_table = self.client.get(table_url)
        self.assertEqual(second_table.context['rollup']['records'], 1)
        second_list = self.client.get(list_url)
        self.assertContains(second_list, '1 night')

    def test_build_rollup_cache_key_moves_with_the_change_stamp(self):
        a = campaign_tally.build_rollup_cache_key(1, datetime(2026, 1, 1, tzinfo=dt_timezone.utc))
        b = campaign_tally.build_rollup_cache_key(1, datetime(2026, 1, 2, tzinfo=dt_timezone.utc))
        c = campaign_tally.build_rollup_cache_key(1, datetime(2026, 1, 1, tzinfo=dt_timezone.utc))
        self.assertNotEqual(a, b)
        self.assertEqual(a, c)

    def test_rollup_strip_agrees_with_progress_cells_after_a_staff_status_edit_not_a_records_change(self):
        """G-37-4/D-15: the roll-up strip's [U] total must equal the sum of the Progress
        cells' [U] values on the SAME rendered page response, across a driver that moves the
        unused figure without moving campaign_records_version() -- a staff run_status edit.
        Before this fix, get_or_compute_rollup() served the cached whole dict unchanged on a
        hit, so the strip kept reading the pre-edit total while the row beneath it (computed
        live via tallies_for_runs()) already read the post-edit one -- one page response
        contradicting itself.

        Body assertions run against a WHITESPACE-COLLAPSED copy of the response body. The
        strip renders its marker and its count on two separate template lines
        (campaignrun_table.html's rollup_segments loop), while the row cell emits them
        contiguously (campaign_tables.py render_progress()'s f-string) -- a raw-body
        contiguous-token check on the strip would distinguish nothing, passing or failing
        identically before and after the fix.
        """
        run_a = self._make_run(telescope_instrument='FTN/RunA')
        run_b = self._make_run(telescope_instrument='FTN/RunB')
        self._make_alloc_event(run_a, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_alloc_event(run_a, date(2026, 7, 10), end_time=timezone.now() - timedelta(days=1))
        self._make_alloc_event(run_b, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))

        url = reverse('campaigns:table', kwargs={'pk': self.campaign.pk})

        first = self.client.get(url)
        self.assertEqual(first.context['rollup']['nights_unused'], 3)
        self.assertTrue(first.context['rollup']['unused_known'])
        self.assertFalse(first.context['rollup']['unused_is_estimate'])
        first_body = ' '.join(first.content.decode().split())
        self.assertIn('[U] 3', first_body)
        self.assertIn('[U] 2', first_body)
        self.assertIn('[U] 1', first_body)

        # A staff edit, exactly like the approval-queue decision view makes. Touches no
        # ObservationRecord, so campaign_records_version() -- and the roll-up cache key --
        # does not move.
        run_b.run_status = CampaignRun.RunStatus.CANCELLED
        run_b.save(update_fields=['run_status'])

        second = self.client.get(url)
        self.assertEqual(second.context['rollup']['nights_unused'], 2)
        second_body = ' '.join(second.content.decode().split())
        self.assertNotIn('[U] 3', second_body)
        self.assertIn('[U] 2', second_body)
        self.assertIn('[U] 0', second_body)

        # The roll-up-equals-its-rows property in its computed form, independent of how the
        # HTML wraps.
        per_run = campaign_tally.tallies_for_runs([run_a, run_b])
        self.assertEqual(
            second.context['rollup']['nights_unused'],
            per_run[run_a.pk]['nights_unused'] + per_run[run_b.pk]['nights_unused'],
        )

    def test_campaign_list_query_count_bound_with_three_campaigns(self):
        """D-10/T-37-19, revised for G-37-4 (37-08-PLAN.md, Task 3): each listed campaign's
        five record-derived keys are still fully cached and cost nothing marginal once warm
        -- that half of the roll-up is unchanged by this plan. The three unused_* keys are
        now recomputed live on every call (G-37-4/D-15), so the campaign-list badge can
        never disagree with the runs page's own strip and rows the way it could before this
        fix; that live recomputation costs the campaign_records_version() probe, the shared
        run-fetch (_rollup_runs()) and one allocation-event lookup per run within the
        campaign -- per LISTED campaign, on every load. For this fixture's one-run,
        no-proposal-code, no-allocation-event-yet campaigns that marginal cost is measured
        at MARGINAL_QUERIES_PER_CAMPAIGN queries.

        Pinned as an equality against that named constant, and a SECOND added campaign
        proves the cost stays CONSTANT per campaign rather than growing with how many are
        already on the page -- the real invariant that catches a regression making the
        roll-up re-scan every campaign's runs, or making one campaign's marginal cost
        depend on the page's existing campaign count."""
        MARGINAL_QUERIES_PER_CAMPAIGN = 3  # measured: records_version probe, run-fetch, 1 allocation-event lookup

        campaigns = [TargetList.objects.create(name=f'Bound Campaign {i}') for i in range(3)]
        for c in campaigns:
            self._make_run(campaign=c, telescope_instrument=f'FTN/{c.pk}')
        # Warm the rollup cache for every campaign (including the fixture's own) first.
        for c in list(campaigns) + [self.campaign]:
            campaign_tally.get_or_compute_rollup(c)

        with CaptureQueriesContext(connection) as ctx:
            self.client.get(reverse('campaigns:list'))
        base_count = len(ctx.captured_queries)

        extra_campaign_1 = TargetList.objects.create(name='Bound Campaign Extra 1')
        self._make_run(campaign=extra_campaign_1, telescope_instrument='FTN/extra1')
        campaign_tally.get_or_compute_rollup(extra_campaign_1)

        with CaptureQueriesContext(connection) as ctx:
            self.client.get(reverse('campaigns:list'))
        first_marginal_count = len(ctx.captured_queries) - base_count
        self.assertEqual(first_marginal_count, MARGINAL_QUERIES_PER_CAMPAIGN)

        # A second added campaign, warmed the same way -- proves the marginal cost per
        # campaign is CONSTANT rather than growing with the number of campaigns already
        # listed.
        base_count_after_first_extra = base_count + first_marginal_count
        extra_campaign_2 = TargetList.objects.create(name='Bound Campaign Extra 2')
        self._make_run(campaign=extra_campaign_2, telescope_instrument='FTN/extra2')
        campaign_tally.get_or_compute_rollup(extra_campaign_2)

        with CaptureQueriesContext(connection) as ctx:
            self.client.get(reverse('campaigns:list'))
        second_marginal_count = len(ctx.captured_queries) - base_count_after_first_extra
        self.assertEqual(second_marginal_count, first_marginal_count)

    def test_an_unknown_contributor_is_never_absorbed_as_zero_into_the_strip_total(self):
        """G-37-6/D-20: a run whose own unused figure is not yet known must not be silently
        counted as zero in the roll-up strip's total, and the total must say how many runs
        it could not account for. Developer's own reproduction: one allocation run with two
        already-elapsed still-standing ``ALLOC:`` nights (exact 2), plus one container run
        with a non-blank, never-fetched ``proposal_code`` (own figure: not yet known).

        RED today: ``unused_is_estimate`` is True (derived from the code ATTEMPTED, not
        contributed) and the ``unused_unknown_runs`` key does not exist at all.
        """
        run_a = self._make_run(telescope_instrument='FTN/G376-A')
        self._make_run(telescope_instrument='FTN/G376-B', proposal_code='NEVER-FETCHED-37-6')
        self._make_alloc_event(run_a, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_alloc_event(run_a, date(2026, 7, 10), end_time=timezone.now() - timedelta(days=1))

        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        rollup = response.context['rollup']
        self.assertEqual(rollup['nights_unused'], 2)
        self.assertTrue(rollup['unused_known'])
        self.assertFalse(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 1)

        # Collapse first, then assert (37-08's Task 1 idiom): the strip renders its marker
        # and value on two separate template lines, while the row cell emits them
        # contiguously, so the raw body carries a newline between them.
        body = ' '.join(response.content.decode().split())
        self.assertIn('[U] at least 2 (1 run not yet known)', body)
        self.assertIn('[U] 2', body)
        # FIX-10 (41.1-12): the coded run's not-yet-known figure is its proposal's line above
        # the table, and its own row drops the [U] segment.
        self.assertIn('NEVER-FETCHED-37-6:</span> [U] unused nights not yet known', body)
        self.assertNotIn('[U] not yet known', body)
        self.assertNotIn('[U] ≈2', body)

    def test_the_approximation_qualifier_and_the_unknown_run_count_can_co_occur(self):
        """G-37-6/D-20: the two signals must not cancel each other. Same reproduction as
        above, plus a third run carrying a DIFFERENT proposal code that DOES have a stored
        ``ProposalTimeAllocation`` (20 allocated, 10 used -> 1 estimated night), so an
        estimate contributes AND a run is still unknown at the same time.
        """
        run_a = self._make_run(telescope_instrument='FTN/G376-CoA')
        self._make_run(telescope_instrument='FTN/G376-CoB', proposal_code='NEVER-FETCHED-37-6-CO')
        self._make_run(telescope_instrument='FTN/G376-CoC', proposal_code='FETCHED-37-6-CO')
        self._make_alloc_event(run_a, date(2026, 7, 9), end_time=timezone.now() - timedelta(days=1))
        self._make_alloc_event(run_a, date(2026, 7, 10), end_time=timezone.now() - timedelta(days=1))
        ProposalTimeAllocation.objects.create(
            proposal_code='FETCHED-37-6-CO',
            allocation_type='std',
            allocated_hours=20.0,
            used_hours=10.0,
            fetched_at=timezone.now(),
        )

        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        rollup = response.context['rollup']
        self.assertEqual(rollup['nights_unused'], 3)
        self.assertTrue(rollup['unused_is_estimate'])
        self.assertEqual(rollup['unused_unknown_runs'], 1)

        # The strip emits the approximation sign as the `&approx;` HTML entity (the row cell
        # emits the literal `≈` character through format_html), so this assertion is
        # entity-spelled on purpose -- a literal-character assertion would never match the
        # strip in either state.
        body = ' '.join(response.content.decode().split())
        self.assertIn('[U] at least &approx;3 (1 run not yet known)', body)


@override_settings(CACHES=TEST_CACHES)
class TestProgressColumnOnClassWideRun(CampaignTallyViewTestBase):
    """F13 (quick task 261006-nga), the end-to-end leg: a class-wide run (no site) shows its
    nights on the public row and in the roll-up instead of ``[O] 0 [S] 0 [X/F] 0``."""

    def setUp(self):
        cache.clear()

    def test_class_wide_run_row_and_rollup_show_its_nights(self):
        run = self._make_run(
            site=None,
            site_raw='',
            source=CampaignRun.Source.LCO_QUEUE,
            telescope_class=CampaignRun.TelescopeClass.ONE_M0,
        )
        coj = {'observed_site': 'coj', 'observed_telescope': '1m0a', 'observed_enclosure': 'doma'}
        ogg = {'observed_site': 'ogg', 'observed_telescope': '2m0a', 'observed_enclosure': 'clma'}
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 10, 30, tzinfo=dt_timezone.utc),
            parameters=coj,
        )
        self._link_record(
            run,
            status='COMPLETED',
            scheduled_start=datetime(2026, 7, 10, 12, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 10, 12, 30, tzinfo=dt_timezone.utc),
            parameters=ogg,
        )
        self._link_record(
            run,
            status='PENDING',
            scheduled_start=datetime(2026, 7, 20, 10, 0, tzinfo=dt_timezone.utc),
            scheduled_end=datetime(2026, 7, 20, 10, 30, tzinfo=dt_timezone.utc),
            parameters={},
        )
        self._link_record(
            run,
            status='WINDOW_EXPIRED',
            scheduled_start=None,
            scheduled_end=None,
            parameters={'start': '2026-07-21T00:00:00', 'end': '2026-07-23T00:00:00'},
        )

        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        start = content.index(f'id="run-{run.pk}"')
        row = ' '.join(content[start : content.index('</tr>', start)].split())
        self.assertIn('[O] 2', row)
        self.assertIn('[S] 1', row)
        self.assertIn('[X/F] 1', row)

        rollup = response.context['rollup']
        self.assertEqual(rollup['nights_observed'], 2)
        self.assertEqual(rollup['nights_scheduled'], 1)
        self.assertEqual(rollup['nights_failed'], 1)


@override_settings(CACHES=TEST_CACHES)
class TestCampaignTableBadgesAndProgressLayout(CampaignTallyViewTestBase):
    """F14 (quick task 261006-nga): every badge on the campaign table uses a Bootstrap 5
    colour class (the Bootstrap 4 names render white-on-white under the 5.3 this site loads),
    and the Progress cell is two lines that never wrap internally."""

    def setUp(self):
        cache.clear()

    def test_telescope_class_badge_is_dark_text_on_a_light_background(self):
        run = self._make_run(telescope_class=CampaignRun.TelescopeClass.ONE_M0)
        cell = str(CampaignRunTable([run]).rows[0].get_cell('telescope_class'))
        for token in (
            'class="badge text-bg-light"',
            '>1m0<',
            'title="1m0 class allocation"',
            'border: 1px solid #6c757d;',
        ):
            self.assertIn(token, cell)
        dict_cell = str(CampaignRunTable([]).render_telescope_class({'telescope_class': '1m0'}))
        self.assertEqual(dict_cell, cell)

    def test_every_badge_uses_a_bootstrap5_colour_class(self):
        table = CampaignRunTable([])
        for value in list(APPROVAL_BADGE_CLASSES.values()) + list(RUN_STATUS_BADGE_CLASSES.values()):
            self.assertTrue(value.startswith('text-bg-'), value)
        rendered = []
        for status in CampaignRun.RunStatus.values:
            html = str(table.render_run_status({'run_status': status}))
            self.assertIn(f'class="badge {RUN_STATUS_BADGE_CLASSES[status]}"', html)
            rendered.append(html)
        for status in (
            CampaignRun.RunStatus.CANCELLED,
            CampaignRun.RunStatus.NOT_AWARDED,
            CampaignRun.RunStatus.WEATHER_TECH_FAILURE,
        ):
            self.assertIn('border: 1px solid #6c757d;', str(table.render_run_status({'run_status': status})))
        for status in CampaignRun.ApprovalStatus.values:
            html = str(table.render_approval_status({'approval_status': status}))
            self.assertIn(f'class="badge {APPROVAL_BADGE_CLASSES[status]}"', html)
            rendered.append(html)
        tbd_run = CampaignRun.objects.create(
            campaign=self.campaign, telescope_instrument='TBD Badge Scope', contact_person='Badge Contact'
        )
        tbd_cell = str(CampaignRunTable([tbd_run]).rows[0].get_cell('window_start'))
        self.assertIn('class="badge text-bg-secondary"', tbd_cell)
        rendered.append(tbd_cell)
        for html in rendered:
            self.assertIsNone(re.search(r'\bbadge-[a-z]', html), html)

    def test_progress_cell_puts_counts_and_segments_on_two_unbreakable_lines(self):
        run = self._make_run()
        tally = {
            'groups': 2,
            'records': 3,
            'nights_observed': 1,
            'nights_scheduled': 1,
            'nights_failed': 1,
            'nights_unused': None,
            'unused_is_estimate': True,
            'unused_known': False,
        }
        table = CampaignRunTable([run])
        table.tallies = {run.pk: tally}
        cell = str(table.rows[0].get_cell('progress'))
        self.assertEqual(cell.count('class="d-block text-nowrap"'), 2)
        first, second = re.findall(r'<span class="d-block text-nowrap">(.*?)</span>', cell)
        self.assertEqual(first, '2 groups · 3 records')
        self.assertEqual(second, '[O] 1 [S] 1 [X/F] 1 [U] not yet known')
        title = ', '.join(segment['label'] for segment in campaign_tally.tally_segments(tally))
        self.assertIn(f'title="{title}"', cell)

    def test_public_table_row_carries_the_readable_badge_and_two_line_progress_cell(self):
        run = self._make_run(
            site=None,
            site_raw='',
            source=CampaignRun.Source.LCO_QUEUE,
            telescope_class=CampaignRun.TelescopeClass.ONE_M0,
        )
        response = self.client.get(reverse('campaigns:table', kwargs={'pk': self.campaign.pk}))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        start = content.index(f'id="run-{run.pk}"')
        raw_row = content[start : content.index('</tr>', start)]
        self.assertIn('class="badge text-bg-light"', raw_row)
        self.assertIn('>1m0<', raw_row)
        self.assertEqual(raw_row.count('d-block text-nowrap'), 2)
        self.assertIn('[O] 0', ' '.join(raw_row.split()))
