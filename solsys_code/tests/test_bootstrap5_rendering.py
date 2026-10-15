"""Browser-driven functional tests proving Bootstrap 5 rendering actually works.

Unit-level template-tag checks cannot prove that the BS5 JavaScript actually runs (e.g.
navbar dropdown toggling) or that django-crispy-forms emits BS5-flavoured layout markup
(no `.form-row`, BS4's class) rather than the pre-upgrade BS4 markup. This module drives a
real headless Chromium browser against a live Django test server with Playwright's
synchronous API to close that gap, as a follow-up to the tomtoolkit 3.0 / Bootstrap 5
upgrade (GitHub issue #45).

Also covers the calendar's Bootstrap 5 modal open path (UAT G-33-2): FOMO's override of
tom_calendar's month partial used to open `#cal-modal` with a jQuery call the tomtoolkit
3.x base page never loads, so every click on the calendar threw silently. The tests below
click a real rendered calendar page and assert the Bootstrap 5 modal actually opens, with
no page error.

Phase 39 (ACCESS-02): an anonymous visitor's modal is a read-only card and the create click
targets (the '+ New Event' button and the day-cell create handler) exist only for a logged-in
user, so the tests that open the modal from those targets log a plain user in first.
"""

import os
import re
import tempfile
import time
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.staticfiles.testing import StaticLiveServerTestCase
from django.template.utils import get_app_template_dirs
from django.test import SimpleTestCase, override_settings, tag
from django.urls import reverse
from django.utils import timezone
from playwright.sync_api import sync_playwright
from tom_calendar.models import CalendarEvent
from tom_observations.models import ObservationRecord
from tom_targets.models import TargetList
from tom_targets.tests.factories import NonSiderealTargetFactory

from solsys_code.campaign_attribution import BAND_HIGH, candidates_for_event
from solsys_code.models import (
    CalendarEventMeta,
    CampaignRun,
    CampaignRunObservation,
    ObservationRecordDismissal,
)
from solsys_code.solsys_code_observatory.models import Observatory

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_template_dirs():
    """Every template directory this repository owns, in a stable order without duplicates.

    That is each ``TEMPLATES[0]['DIRS']`` entry (read when called, so ``override_settings`` is honoured),
    then each installed app's ``templates`` directory that lies inside the repository and outside any
    ``site-packages``/``dist-packages`` path. Third-party apps' templates (tom_targets, rest_framework, ...)
    are never returned: this repository cannot fix them, and a guard that scanned them would only fail.
    No FOMO app has a ``templates`` directory of its own today (all templates sit in ``src/templates``), so
    the app-directory branch is future-proofing.
    """
    candidates = [Path(d) for d in settings.TEMPLATES[0]['DIRS']]
    for app_dir in get_app_template_dirs('templates'):
        resolved = Path(app_dir).resolve()
        if resolved.is_relative_to(REPO_ROOT) and not {'site-packages', 'dist-packages'} & set(resolved.parts):
            candidates.append(Path(app_dir))
    directories = []
    seen = set()
    for candidate in candidates:
        key = candidate.resolve()
        if key not in seen:
            seen.add(key)
            directories.append(candidate)
    return directories


def repo_template_files():
    """Sorted ``(template directory, template path)`` pairs for every ``*.html`` file in a repo template directory."""
    return [(base, path) for base in repo_template_dirs() for path in sorted(base.rglob('*.html'))]


def bootstrap4_hits(pattern):
    """Lines of repo-owned templates matching ``pattern``, each as ``'<path relative to its own template
    directory>:<line number>: <line>'``. Relative to the file's own directory, so a hit in a second
    ``DIRS`` entry is reported rather than raising ``ValueError``. Templates are read as UTF-8."""
    hits = []
    for base, path in repo_template_files():
        for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            if pattern.search(line):
                hits.append(f'{path.relative_to(base)}:{lineno}: {line.strip()}')
    return hits


@tag('functional')
class TestBootstrap5Rendering(StaticLiveServerTestCase):
    """Functional suite proving BS5 JS behavior and crispy BS5 layout markup render correctly."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Playwright's synchronous API keeps an asyncio event loop "running" (via greenlet-based
        # dispatch) in whichever thread calls sync_playwright().start(). Django's async-safety
        # guard (django.utils.asyncio.async_unsafe) sees that running loop and raises
        # SynchronousOnlyOperation on every subsequent DB access in this thread -- a false
        # positive, since nothing here is actually concurrent. This is a documented
        # Playwright/Django interaction; the standard fix is to opt this thread out of the
        # async-safety check, scoped to this class's lifetime so it doesn't mask real
        # async-safety bugs in other tests that share this process.
        cls._prev_async_unsafe = os.environ.get('DJANGO_ALLOW_ASYNC_UNSAFE')
        os.environ['DJANGO_ALLOW_ASYNC_UNSAFE'] = 'true'
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(headless=True)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        if cls._prev_async_unsafe is None:
            os.environ.pop('DJANGO_ALLOW_ASYNC_UNSAFE', None)
        else:
            os.environ['DJANGO_ALLOW_ASYNC_UNSAFE'] = cls._prev_async_unsafe
        super().tearDownClass()

    CAL_YEAR = 2026
    CAL_MONTH = 8

    def setUp(self):
        super().setUp()
        self.page = self.browser.new_page()

        # Fixture for the calendar modal-open tests below, built in the shape of
        # MonthCellCampaignMarkerTest (test_calendar_template.py). Built here in setUp(),
        # not setUpTestData -- StaticLiveServerTestCase is a TransactionTestCase subclass,
        # which does not support setUpTestData's class-scoped fixture semantics (only
        # django.test.TestCase wraps setUpTestData in a rolled-back transaction); each
        # TransactionTestCase test flushes the database in its own teardown, so per-class
        # data would only survive for whichever test happened to run first.
        self.campaign = TargetList.objects.create(name='BS5 Modal Fixture Campaign')
        self.approved_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(self.CAL_YEAR, self.CAL_MONTH, 4),
            window_end=date(self.CAL_YEAR, self.CAL_MONTH, 4),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        self.attributed_event = CalendarEvent.objects.create(
            title='BS5 Modal Attributed Event',
            start_time=datetime(self.CAL_YEAR, self.CAL_MONTH, 4, 20, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(self.CAL_YEAR, self.CAL_MONTH, 4, 21, 0, tzinfo=dt_timezone.utc),
        )
        CalendarEventMeta.objects.create(event=self.attributed_event, run=self.approved_run)

        # An event with no CalendarEventMeta row at all -- a click target campaign_decoration()
        # never attributes -- so the fix is proven on an unattributed entry too (ANNOT-02
        # empty-input edge, must_haves Truth 3), not just the attributed one above.
        # Title kept at or under the timed-event loop's truncatechars:16 budget so the
        # locator below can match on the full rendered title text without truncation.
        self.unattributed_event = CalendarEvent.objects.create(
            title='UnattrEvent',
            start_time=datetime(self.CAL_YEAR, self.CAL_MONTH, 12, 20, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(self.CAL_YEAR, self.CAL_MONTH, 12, 21, 0, tzinfo=dt_timezone.utc),
        )

    def tearDown(self):
        self.page.close()
        super().tearDown()

    def _calendar_url(self):
        return f'{self.live_server_url}{reverse("calendar:calendar")}?year={self.CAL_YEAR}&month={self.CAL_MONTH}'

    def _calendar_editor(self):
        """A plain, non-staff user: any logged-in user may write to the calendar (D-01)."""
        return get_user_model().objects.create_user(username='bs5-calendar-editor', password='pw')

    def _log_in_browser(self, user):
        """Log the browser in by handing it the test client's session cookie."""
        self.client.force_login(user)
        self.page.context.add_cookies(
            [
                {
                    'name': settings.SESSION_COOKIE_NAME,
                    'value': self.client.cookies[settings.SESSION_COOKIE_NAME].value,
                    'url': self.live_server_url,
                }
            ]
        )

    def _wait_for_db(self, predicate, message, timeout=5.0):
        """Poll until predicate() is true; fail with message after timeout seconds.

        The live server answers in its own thread, so a row it writes may land a moment after the
        browser sees the modal close.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.1)
        self.fail(message)

    def test_calendar_modal_opens_for_campaign_attributed_event_with_no_page_errors(self):
        """UAT G-33-2: clicking a campaign-attributed calendar entry opens `#cal-modal` via
        the Bootstrap 5 API, with the 'Attributed campaign run' block and its 'View
        campaign' link, and raises no page error. Against the pre-fix jQuery handler this
        assertion fails with a ReferenceError naming the undefined `$` global (see SUMMARY
        for the exact message observed during the revert-and-restore sensitivity check)."""
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        self.page.goto(self._calendar_url())
        self.page.locator('.cal-event').first.click()

        modal = self.page.locator('#cal-modal.show')
        modal.wait_for(state='visible')
        assert modal.is_visible()

        modal_body_text = self.page.locator('#cal-modal-body').inner_text()
        assert 'Attributed campaign run' in modal_body_text
        assert self.page.locator('#cal-modal-body a', has_text='View campaign').count() >= 1

        assert page_errors == []

    def test_calendar_modal_opens_for_new_event_button_with_no_page_errors(self):
        """The '+ New Event' button -- a click target with no CalendarEvent behind it at
        all -- opens the same modal through the same Bootstrap 5 handler. The button exists
        only for a logged-in user (Phase 39 D-07); the visitor case is covered by the two
        anonymous tests below."""
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        self._log_in_browser(self._calendar_editor())
        self.page.goto(self._calendar_url())
        self.page.get_by_role('button', name='+ New Event').click()

        modal = self.page.locator('#cal-modal.show')
        modal.wait_for(state='visible')
        assert modal.is_visible()
        self.page.locator('#cal-modal-body form').wait_for(state='attached')
        assert self.page.locator('#cal-modal-body form').count() == 1

        assert page_errors == []

    def test_calendar_modal_opens_for_unattributed_event_with_no_page_errors(self):
        """must_haves Truth 3: an entry with no attributed run must open the pop-up too --
        the defect affected every click target, not just campaign-attributed ones."""
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        self.page.goto(self._calendar_url())
        self.page.locator('.cal-event', has_text='UnattrEvent').first.click()

        modal = self.page.locator('#cal-modal.show')
        modal.wait_for(state='visible')
        assert modal.is_visible()

        assert page_errors == []

    def test_calendar_modal_opens_for_empty_day_cell_with_no_page_errors(self):
        """must_haves Truth 3: clicking the empty area of a day cell with no events at all
        must also open the pop-up. Click the day-num span specifically -- it sits outside
        the inner event-container div's `event.stopPropagation()` guard, so the click
        bubbles to the day cell's own handler. The day cell's create handler exists only for a
        logged-in user (Phase 39 D-07); the visitor case is covered by the two anonymous
        tests below."""
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        self._log_in_browser(self._calendar_editor())
        self.page.goto(self._calendar_url())
        empty_day_cell = self.page.locator(f'[hx-get*="date={self.CAL_YEAR}-{self.CAL_MONTH:02d}-01"]')
        empty_day_cell.locator('.day-num').click()

        modal = self.page.locator('#cal-modal.show')
        modal.wait_for(state='visible')
        assert modal.is_visible()
        self.page.locator('#cal-modal-body form').wait_for(state='attached')
        assert self.page.locator('#cal-modal-body form').count() == 1

        assert page_errors == []

    def test_anonymous_visitor_opens_read_only_event_card_with_no_page_errors(self):
        """D-09 (ACCESS-02): a visitor with no session cookie sees no create click target, can
        still open an event's pop-up through the Bootstrap 5 API, and reads a plain-text card
        (with the attributed-run block and its campaign link) containing no form control."""
        page_errors = []
        requests = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        self.page.on('request', lambda request: requests.append(request.url))

        self.page.goto(self._calendar_url())
        assert self.page.get_by_role('button', name='+ New Event').count() == 0
        assert self.page.locator('[hx-get*="/calendar/create/"]').count() == 0

        self.page.locator('.cal-event').first.click()

        modal = self.page.locator('#cal-modal.show')
        modal.wait_for(state='visible')
        assert modal.is_visible()
        card = self.page.locator('#cal-modal-body #cal-event-card')
        card.wait_for(state='visible')
        assert card.is_visible()
        assert self.page.locator('#cal-modal-body').locator('form, button, input, select, textarea').count() == 0

        modal_body_text = self.page.locator('#cal-modal-body').inner_text()
        assert 'BS5 Modal Attributed Event' in modal_body_text
        assert 'Attributed campaign run' in modal_body_text
        assert self.page.locator('#cal-modal-body a', has_text='View campaign').count() >= 1

        assert not any('/calendar/create/' in url for url in requests)
        assert page_errors == []

    def test_anonymous_click_on_empty_day_cell_opens_nothing(self):
        """D-07: for a visitor the day cell is inert -- clicking an empty one opens no modal and
        sends no request to the create route."""
        page_errors = []
        requests = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        self.page.on('request', lambda request: requests.append(request.url))

        self.page.goto(self._calendar_url())
        self.page.locator('.cal-day.is-current-month').first.locator('.day-num').click()
        self.page.wait_for_timeout(500)

        assert self.page.locator('#cal-modal.show').count() == 0
        assert not any('/calendar/create/' in url for url in requests)
        assert page_errors == []

    def test_signed_in_editor_creates_edits_and_deletes_from_month_view(self):
        """Phase 39 success criterion 2 (D-01, D-03): a plain, non-staff logged-in user still
        creates, edits and deletes a calendar event from the month view, through the guarded
        routes, exactly as before the login guards existed."""
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        # Delete's hx-confirm raises a native confirm dialog; accept it.
        self.page.on('dialog', lambda dialog: dialog.accept())

        self._log_in_browser(self._calendar_editor())
        modal = self.page.locator('#cal-modal.show')
        modal_body = self.page.locator('#cal-modal-body')

        # Create: click the empty 2026-08-20 day cell, fill the title, save.
        self.page.goto(self._calendar_url())
        day_cell = self.page.locator(f'[hx-get*="date={self.CAL_YEAR}-{self.CAL_MONTH:02d}-20"]')
        day_cell.locator('.day-num').click()
        modal.wait_for(state='visible')
        self.page.locator('#cal-modal-body form').wait_for(state='attached')
        # Upstream pre-fills the start time from the clicked day.
        assert self.page.locator('#id_start_time').input_value() == '2026-08-20T00:00'
        self.page.locator('#id_title').fill('EditorTrip')
        modal_body.get_by_role('button', name='Save', exact=True).click()
        modal.wait_for(state='hidden')
        self._wait_for_db(
            lambda: CalendarEvent.objects.filter(title='EditorTrip').count() == 1,
            'the created event never reached the database',
        )
        event = CalendarEvent.objects.get(title='EditorTrip')
        assert event.start_time.date() == date(2026, 8, 20)

        # Edit: reload the month (a save re-renders the current year's month, not 2026-08),
        # reopen the event, change the title, save.
        self.page.goto(self._calendar_url())
        self.page.locator('.cal-event', has_text='EditorTrip').first.click()
        modal.wait_for(state='visible')
        # The editor gets the update form, not the read-only card. (The pop-up of a saved event
        # also holds upstream's separate add-a-todo form, so count the update form specifically.)
        update_form = self.page.locator('#cal-modal-body form[hx-post*="/calendar/update/"]')
        update_form.wait_for(state='attached')
        assert update_form.count() == 1
        assert self.page.locator('#cal-event-card').count() == 0
        self.page.locator('#id_title').fill('EditorTrip2')
        modal_body.get_by_role('button', name='Save', exact=True).click()
        modal.wait_for(state='hidden')
        self._wait_for_db(
            lambda: CalendarEvent.objects.filter(pk=event.pk, title='EditorTrip2').exists(),
            'the edited title never reached the database',
        )

        # Delete: reopen, press Delete, accept the confirm dialog.
        self.page.goto(self._calendar_url())
        self.page.locator('.cal-event', has_text='EditorTrip2').first.click()
        modal.wait_for(state='visible')
        modal_body.get_by_role('button', name='Delete').wait_for(state='visible')
        modal_body.get_by_role('button', name='Delete').click()
        modal.wait_for(state='hidden')
        self._wait_for_db(
            lambda: not CalendarEvent.objects.filter(pk=event.pk).exists(),
            'the deleted event is still in the database',
        )

        assert page_errors == []

    def test_navbar_dropdown_toggle_shows_menu(self):
        """Clicking the Observatories navbar toggle reveals a `.dropdown-menu.show` (BS5 JS runs)."""
        self.page.goto(f'{self.live_server_url}/')

        # The TOM base navbar has multiple [data-bs-toggle="dropdown"] toggles (user menu etc.);
        # use .first to avoid a Playwright strict-mode "multiple elements matched" error.
        self.page.locator('[data-bs-toggle="dropdown"]').first.click()

        dropdown_menu = self.page.locator('.dropdown-menu.show').first
        dropdown_menu.wait_for(state='visible')
        assert dropdown_menu.is_visible()

    def test_ephemeris_form_uses_bs5_crispy_layout(self):
        """The makeephem page has zero `.form-row` (BS4) and at least one `form .row` (BS5 crispy)."""
        target = NonSiderealTargetFactory.create()

        self.page.goto(f'{self.live_server_url}{reverse("makeephem", kwargs={"pk": target.pk})}')

        assert self.page.locator('.form-row').count() == 0
        assert self.page.locator('form .row').count() >= 1

    def test_observatory_create_form_submits_to_observatory_url(self):
        """Submitting the obscode create form creates the Observatory and lands on its detail page.

        '/observatory/' alone is not a sufficient check: the create page itself lives at
        '/observatory/create/', so a failed submission that just re-renders the form would also
        satisfy that substring check. Assert the redirect left the create page, and that an
        Observatory row actually exists, so a broken submit button/form is caught.
        """
        self.page.goto(f'{self.live_server_url}{reverse("solsys_code_observatory:create")}')

        self.page.locator('input[name="obscode"]').fill('704')
        self.page.locator('button[type="submit"], input[type="submit"]').first.click()
        self.page.wait_for_load_state('networkidle')

        assert '/observatory/create/' not in self.page.url
        assert Observatory.objects.filter(obscode='704').exists()

    def test_attribution_page_sections_open_and_close_with_bootstrap5(self):
        """UAT G-37.1-1: the attribution page's Confirmed and Dismissed headings must open and
        close their sections under the Bootstrap 5 that ``tom_common/base.html`` loads. The page
        used the Bootstrap 4 ``data-toggle``/``data-target`` attributes, which Bootstrap 5
        ignores, so neither heading did anything and the system-linked rows (and their Undo
        buttons) were unreachable. Also pins the default state: Confirmed open on load,
        Dismissed folded away."""
        staff = get_user_model().objects.create_user(username='bs5-attribution-staff', password='pw', is_staff=True)
        campaign = TargetList.objects.create(name='BS5 Attribution Campaign')
        target = NonSiderealTargetFactory.create()
        campaign.targets.add(target)
        observatory = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')
        # Same shape as AttributionViewTestBase.campaign_run, whose system links
        # TestSystemLinkInConfirmedTable already saves without error.
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=observatory,
            telescope_class='',
        )

        def make_record(night_offset, observation_id):
            return ObservationRecord.objects.create(
                target=target,
                user=staff,
                facility='LCO',
                observation_id=observation_id,
                status='PENDING',
                parameters={
                    'instrument_type': '2M0-SCICAM-MUSCAT',
                    'start': datetime(2026, 7, 7 + night_offset, 22, 0).isoformat(),
                    'end': datetime(2026, 7, 8 + night_offset, 6, 0).isoformat(),
                },
            )

        CampaignRunObservation.objects.create(
            run=run, observation_record=make_record(0, 'BS5-ATTR-1'), confirmed_at=timezone.now()
        )
        ObservationRecordDismissal.objects.create(
            observation_record=make_record(1, 'BS5-ATTR-2'),
            run=run,
            dismissed_by=staff,
            dismissed_at=timezone.now(),
            reason='BS5 browser dismissal',
        )

        self._log_in_browser(staff)
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        self.page.goto(f'{self.live_server_url}{reverse("campaigns:attribution")}')

        confirmed = self.page.locator('#attribution-confirmed-section')
        dismissed = self.page.locator('#attribution-dismissed-section')

        # On load: Confirmed is open and shows the system link; Dismissed is folded away.
        confirmed.wait_for(state='visible')
        assert 'System (exact match)' in confirmed.inner_text()
        dismissed.wait_for(state='hidden')

        # Clicking the Dismissed heading opens it, with the dismissal reason showing.
        self.page.locator('button[data-bs-target="#attribution-dismissed-section"]').click()
        dismissed.wait_for(state='visible')
        assert 'BS5 browser dismissal' in dismissed.inner_text()

        # Clicking the Confirmed heading folds it away.
        self.page.locator('button[data-bs-target="#attribution-confirmed-section"]').click()
        confirmed.wait_for(state='hidden')

        assert page_errors == []

    def test_high_band_row_draws_a_green_left_bar_only(self):
        """WARN-04 / D-21: under the Bootstrap 5.3.3 that ``tom_common/base.html`` loads, a High-band
        candidate row on the attribution page draws a 4px solid green bar on its left edge and no
        border on its other three sides. Bootstrap 4's ``border-left`` is inert there, so the marker
        once rendered nothing. Bootstrap's reboot gives table rows ``border-style: solid``, which is
        why the marker starts with ``border-0``. A non-High candidate row of the same orphan has no
        4px left border; 40 round-1 WR-03 requires that second run to be a candidate and finds each
        row by its ``data-candidate-run`` attribute, so the check cannot fall through to another table."""
        staff = get_user_model().objects.create_user(username='bs5-marker-staff', password='pw', is_staff=True)
        campaign = TargetList.objects.create(name='BS5 Marker Campaign')
        target = NonSiderealTargetFactory.create()
        campaign.targets.add(target)
        high_site = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')
        other_site = Observatory.objects.create(obscode='F65', name='Haleakala-Faulkes Telescope North')
        high_run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=high_site,
            telescope_class='',
        )
        other_run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=other_site,
            telescope_class='',
        )
        event = CalendarEvent.objects.create(
            title='[QUEUED] 2m0 2M0-SCICAM-MUSCAT (marker)',
            start_time=datetime(2026, 7, 7, 22, 0, tzinfo=dt_timezone.utc),
            end_time=datetime(2026, 7, 8, 6, 0, tzinfo=dt_timezone.utc),
            telescope='COJ-2m0',
            instrument='2M0-SCICAM-MUSCAT',
            target_list=campaign,
        )
        CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)
        bands = {c.run.pk: c.band for c in candidates_for_event(event)}
        self.assertEqual(bands.get(high_run.pk), BAND_HIGH, f'fixture bands {bands}')
        # 40 round-1 WR-03: the second run must BE a candidate, scoring below High, or no unmarked
        # candidate row is rendered and the "no bar" check below would test some other row.
        self.assertIn(other_run.pk, bands, f'fixture bands {bands}')
        self.assertNotEqual(bands[other_run.pk], BAND_HIGH, f'fixture bands {bands}')

        self._log_in_browser(staff)
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        self.page.goto(f'{self.live_server_url}{reverse("campaigns:attribution")}')

        marked = self.page.locator(f'tr[data-candidate-run="{high_run.pk}"]')
        marked.wait_for(state='attached')
        self.assertEqual(marked.count(), 1)
        self.assertEqual(marked.get_attribute('class'), 'border-0 border-start border-4 border-success')
        computed = marked.evaluate(
            """el => {
                const s = getComputedStyle(el);
                return [s.borderTopWidth, s.borderRightWidth, s.borderBottomWidth, s.borderLeftWidth,
                        s.borderLeftStyle, s.borderLeftColor];
            }"""
        )
        self.assertEqual(computed, ['0px', '0px', '0px', '4px', 'solid', 'rgb(25, 135, 84)'])

        # The other candidate row of the same orphan, located by its own run, has no 4px left bar.
        unmarked = self.page.locator(f'tr[data-candidate-run="{other_run.pk}"]')
        unmarked.wait_for(state='attached')
        self.assertEqual(unmarked.count(), 1)
        self.assertNotIn('border-start', (unmarked.get_attribute('class') or '').split())
        self.assertNotEqual(unmarked.evaluate('el => getComputedStyle(el).borderLeftWidth'), '4px')

        assert page_errors == []

    def test_attribution_controls_are_44px_tall_on_that_page_only(self):
        """D-13 (d): on the attribution page, Confirm, Dismiss, the reason input, the band select, Apply
        filter, Confirm selected, a worklist pager link and the checkbox target are at least 44px tall
        (the target also 44px wide). The campaign list's ``btn-sm`` stays below 44px: the rule is
        scoped to ``.attribution-page``. The measured heights are printed for the plan summary."""
        staff = get_user_model().objects.create_user(username='bs5-44px-staff', password='pw', is_staff=True)
        campaign = TargetList.objects.create(name='BS5 44px Campaign')
        target = NonSiderealTargetFactory.create()
        campaign.targets.add(target)
        observatory = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=observatory,
            telescope_class='',
        )
        # 26 orphan events, one group each, so the events worklist has two pages and a pager.
        for index in range(26):
            event = CalendarEvent.objects.create(
                title=f'[QUEUED] 2m0 2M0-SCICAM-MUSCAT (44px {index})',
                start_time=datetime(2026, 7, 7 + index % 14, 22, 0, tzinfo=dt_timezone.utc),
                end_time=datetime(2026, 7, 8 + index % 14, 6, 0, tzinfo=dt_timezone.utc),
                telescope='COJ-2m0',
                instrument='2M0-SCICAM-MUSCAT',
                target_list=campaign,
            )
            CalendarEventMeta.objects.create(event=event, is_verified=False, run=None)
        self.assertEqual(candidates_for_event(event)[0].run.pk, run.pk)

        self._log_in_browser(staff)
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        self.page.goto(f'{self.live_server_url}{reverse("campaigns:attribution")}')

        def box(locator):
            locator.wait_for(state='visible')
            return locator.evaluate('el => { const r = el.getBoundingClientRect(); return [r.width, r.height]; }')

        worklist = self.page.locator('#bulk-confirm-events')
        measured = {
            'Confirm': box(self.page.get_by_role('button', name='Confirm', exact=True).first),
            'Dismiss': box(self.page.get_by_role('button', name='Dismiss', exact=True).first),
            'reason input': box(self.page.locator('input[name="reason"]').first),
            'band select': box(self.page.locator('#band-filter')),
            'Apply filter': box(self.page.get_by_role('button', name='Apply filter')),
            'Confirm selected': box(worklist.get_by_role('button', name='Confirm selected')),
            'pager link': box(self.page.locator('nav[aria-label="Calendar events pages"] a.page-link')),
            'checkbox target': box(self.page.locator('label.attribution-check-target').first),
        }
        print(f'\n41.1-07 measured attribution-page boxes (width, height in px): {measured}')
        for name, (_width, height) in measured.items():
            with self.subTest(control=name):
                self.assertGreaterEqual(height, 44, f'{name} is {height}px tall')
        self.assertGreaterEqual(measured['checkbox target'][0], 44)
        # UI E4/E6 overflow backstop: the taller controls add no horizontal page scroll.
        scroll = self.page.evaluate('[document.documentElement.scrollWidth, document.documentElement.clientWidth]')
        print(f'41.1-07 attribution page scrollWidth, clientWidth: {scroll}')
        self.assertLessEqual(scroll[0], scroll[1])

        # Another page: the campaign list's staff banner button is a plain btn-sm, untouched.
        self.page.goto(f'{self.live_server_url}{reverse("campaigns:list")}')
        _, other_height = box(self.page.locator('a.btn-sm', has_text='Attribution queue'))
        print(f'41.1-07 campaign list btn-sm height: {other_height}px')
        self.assertLess(other_height, 44)

        assert page_errors == []

    def test_undo_on_a_dismissed_row_keeps_the_section_open_on_the_same_page(self):
        """WARN-07 / ROADMAP success criterion 5, in a real browser: with 27 dismissals, on page 2 of
        the open Dismissed section, accepting the Undo confirmation on a row lands on page 2 of the
        same section, still open, with the other page-2 row still listed. The server tests cannot see
        the Undo button's ``confirm()`` dialog, so this test accepts it the way a person does."""
        staff = get_user_model().objects.create_user(username='bs5-undo-staff', password='pw', is_staff=True)
        campaign = TargetList.objects.create(name='BS5 Undo Campaign')
        target = NonSiderealTargetFactory.create()
        campaign.targets.add(target)
        observatory = Observatory.objects.create(obscode='E10', name='Siding Spring', short_name='SSO')
        run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=observatory,
            telescope_class='',
        )
        base = timezone.now()
        for index in range(27):
            record = ObservationRecord.objects.create(
                target=target,
                user=staff,
                facility='LCO',
                observation_id=f'BS5-UNDO-{index}',
                status='PENDING',
                parameters={
                    'instrument_type': '2M0-SCICAM-MUSCAT',
                    'start': datetime(2026, 7, 7, 22, 0).isoformat(),
                    'end': datetime(2026, 7, 8, 6, 0).isoformat(),
                },
            )
            ObservationRecordDismissal.objects.create(
                observation_record=record,
                run=run,
                dismissed_by=staff,
                dismissed_at=base - timedelta(minutes=index),
                reason=f'Browser undo row {index}',
            )

        self._log_in_browser(staff)
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))
        # The Undo button asks "Undo this dismissal? ..." through window.confirm(); accept it.
        self.page.on('dialog', lambda dialog: dialog.accept())

        self.page.goto(f'{self.live_server_url}{reverse("campaigns:attribution")}?dismissed-page=2')
        dismissed = self.page.locator('#attribution-dismissed-section')
        dismissed.wait_for(state='visible')
        rows = dismissed.locator('tbody tr')
        self.assertEqual(rows.count(), 2)
        self.assertIn('Browser undo row 25', rows.nth(0).inner_text())

        with self.page.expect_navigation():
            rows.nth(0).get_by_role('button', name='Undo').click()

        self.assertIn('dismissed-page=2', self.page.url)
        self.assertTrue(self.page.url.endswith('#attribution-dismissed-section'), self.page.url)
        dismissed.wait_for(state='visible')
        rows = dismissed.locator('tbody tr')
        self.assertEqual(rows.count(), 1)
        self.assertIn('Browser undo row 26', rows.nth(0).inner_text())
        self.assertNotIn('Browser undo row 25', dismissed.inner_text())
        self.assertEqual(ObservationRecordDismissal.objects.count(), 26)

        assert page_errors == []

    def test_shared_run_link_highlights_its_row_cells(self):
        """WR-04 / FIX-13 (D-07; UI E1 public link): under the Bootstrap 5.3.3 stylesheet, opening the public
        campaign table at ``#run-<pk>`` paints every cell of that row ``#fff3cd``, draws the 4px ``#ffc107``
        bar on its first cell, and darkens the row's link to ``#0a58ca`` (about 5.8:1 on the highlight).
        Bootstrap 5.3 paints each cell over the row with ``var(--bs-table-bg)``, so a row-level background
        used to show nothing. The neighbouring row keeps the white cell and the page's default blue link, and an empty
        or unmatched fragment highlights no cell."""
        campaign = TargetList.objects.create(name='BS5 Row Highlight Campaign')
        target_run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 7),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        neighbour_run = CampaignRun.objects.create(
            campaign=campaign,
            telescope_instrument='FTS/MuSCAT4',
            window_start=date(2026, 7, 8),
            window_end=date(2026, 7, 8),
            approval_status=CampaignRun.ApprovalStatus.APPROVED,
        )
        table_url = f'{self.live_server_url}{reverse("campaigns:table", args=[campaign.pk])}'
        highlight = 'rgb(255, 243, 205)'
        page_errors = []
        self.page.on('pageerror', lambda exc: page_errors.append(str(exc)))

        cell_script = """cells => cells.map(el => getComputedStyle(el).backgroundColor)"""

        self.page.goto(f'{table_url}#run-{target_run.pk}')
        target_row = self.page.locator(f'tr#run-{target_run.pk}')
        target_row.wait_for(state='attached')
        target_cells = target_row.locator('td')
        self.assertGreater(target_cells.count(), 1)
        self.assertEqual(set(target_cells.evaluate_all(cell_script)), {highlight})
        first_shadow = target_cells.first.evaluate('el => getComputedStyle(el).boxShadow')
        self.assertIn('rgb(255, 193, 7)', first_shadow)
        self.assertIn('4px', first_shadow)
        self.assertEqual(target_row.locator('a').first.evaluate('el => getComputedStyle(el).color'), 'rgb(10, 88, 202)')

        neighbour_row = self.page.locator(f'tr#run-{neighbour_run.pk}')
        neighbour_row.wait_for(state='attached')
        self.assertEqual(set(neighbour_row.locator('td').evaluate_all(cell_script)), {'rgb(255, 255, 255)'})
        # The page's default link colour is custom.css's #007bff, not Bootstrap 5.3's #0d6efd.
        self.assertEqual(
            neighbour_row.locator('a').first.evaluate('el => getComputedStyle(el).color'), 'rgb(0, 123, 255)'
        )

        for fragment in ('', '#run-999999'):
            with self.subTest(fragment=fragment):
                self.page.goto(f'{table_url}{fragment}')
                self.page.locator(f'tr#run-{target_run.pk}').wait_for(state='attached')
                colours = self.page.locator('tbody td').evaluate_all(cell_script)
                self.assertGreater(len(colours), 0)
                self.assertNotIn(highlight, colours)

        assert page_errors == []


class TestTemplatesUseBootstrap5DataAttributes(SimpleTestCase):
    """UAT G-37.1-1 guard: ``tom_common/base.html`` loads Bootstrap 5, whose plugins bind only the
    ``data-bs-*`` attribute spellings. A Bootstrap 4 spelling (``data-toggle``, ``data-target``,
    ...) in a template is inert there and fails silently in a browser -- the attribution page's
    collapse headings did exactly that. This scan needs no browser and no database. It covers every
    repo-owned template directory (``repo_template_dirs()``); the in-repo app-directory branch is
    future-proofing, since no FOMO app has a ``templates/`` directory today (D-20)."""

    # Bootstrap 4's plugin data attributes. Bootstrap 5's carry a `bs-` segment (data-bs-toggle) and so
    # never match: after `data-` the next characters must be one of these names and then `=`.
    BOOTSTRAP4_ATTRIBUTE = re.compile(
        r'\bdata-(?:toggle|target|dismiss|parent|ride|slide-to|slide|spy|backdrop|keyboard|placement)\s*='
    )

    def test_no_template_uses_bootstrap4_data_attributes(self):
        hits = bootstrap4_hits(self.BOOTSTRAP4_ATTRIBUTE)
        self.assertEqual(hits, [], 'Bootstrap 4 plugin data attributes found:\n' + '\n'.join(hits))

    def test_the_scan_is_not_vacuous(self):
        """Guard against the scan silently covering nothing (wrong directory, empty glob)."""
        files = [path for _, path in repo_template_files()]
        self.assertGreaterEqual(len(files), 20, f'expected at least 20 templates, scanned {len(files)}')
        names = {path.as_posix() for path in files}
        for expected in ('campaigns/attribution_queue.html', 'campaigns/campaign_list.html'):
            self.assertTrue(any(name.endswith(expected) for name in names), f'{expected} was not covered by the scan')

    def test_the_pattern_matches_bootstrap4_and_not_bootstrap5_spellings(self):
        for bad in ('data-toggle="collapse"', 'data-target="#x"', '<a data-dismiss="modal">', 'data-slide-to="1"'):
            self.assertIsNotNone(self.BOOTSTRAP4_ATTRIBUTE.search(bad), bad)
        for good in (
            'data-bs-toggle="collapse"',
            'data-bs-target="#x"',
            'data-bs-dismiss="modal"',
            'data-bs-slide-to="1"',
        ):
            self.assertIsNone(self.BOOTSTRAP4_ATTRIBUTE.search(good), good)


class TestTemplatesUseBootstrap5ClassNames(SimpleTestCase):
    """WARN-04 / D-19 guard: ``tom_common/base.html`` loads Bootstrap 5.3, which removed or renamed many
    Bootstrap 4 class names (``font-weight-bold``, ``mr-2``, ``border-left``, ``form-inline``, ...). A removed
    name in a template is inert and fails silently: the attribution page's High-band left bar and its band
    filter layout rendered nothing for exactly that reason. This scan needs no browser and no database and
    covers every repo-owned template directory (``repo_template_dirs()``)."""

    # Whole class tokens inside a ``class="..."`` value only. The lookarounds treat ``-`` and word characters
    # as part of a token (``\b`` would treat ``-`` as a boundary), so ``me-2``, ``ms-auto``, ``text-muted`` and
    # ``border-left-width`` in a ``style`` attribute never match while ``mr-2``, ``border-left`` and
    # ``font-weight-bold`` do. Bootstrap 5 names (``fw-bold``, ``me-2``, ``border-start``, ``text-bg-info``)
    # are not in the list.
    BOOTSTRAP4_CLASS = re.compile(
        r'class="[^"]*(?<![\w-])(?:'
        r'font-weight-(?:bold|bolder|normal|light|lighter)|font-italic|border-(?:left|right)|'
        r'[mp][lr]-(?:[0-5]|auto)|form-inline|form-group|form-row|text-(?:left|right)|float-(?:left|right)|'
        r'custom-(?:select|control|checkbox|radio|switch|file|range)[\w-]*|btn-block|'
        r'badge-(?:primary|secondary|success|danger|warning|info|light|dark|pill)|sr-only(?:-focusable)?|'
        r'no-gutters|input-group-(?:append|prepend)|form-control-file|jumbotron|card-deck|embed-responsive[\w-]*'
        r')(?![\w-])'
    )

    # A ``select`` styled as a text input (Bootstrap 5 wants ``form-select``). DOTALL because a select's
    # opening tag often spans several lines.
    SELECT_STYLED_AS_INPUT = re.compile(r'<select\b[^>]*\bclass="[^"]*(?<![\w-])form-control(?![\w-])', re.DOTALL)

    def test_no_template_uses_removed_bootstrap4_class_names(self):
        hits = bootstrap4_hits(self.BOOTSTRAP4_CLASS)
        self.assertEqual(hits, [], 'Removed Bootstrap 4 class names found:\n' + '\n'.join(hits))

    def test_no_select_is_styled_as_a_text_input(self):
        offenders = [
            str(path.relative_to(base))
            for base, path in repo_template_files()
            if self.SELECT_STYLED_AS_INPUT.search(path.read_text(encoding='utf-8'))
        ]
        self.assertEqual(
            offenders, [], 'select elements styled form-control (use form-select):\n' + '\n'.join(offenders)
        )

    def test_the_scan_is_not_vacuous(self):
        files = [path for _, path in repo_template_files()]
        self.assertGreaterEqual(len(files), 20, f'expected at least 20 templates, scanned {len(files)}')
        names = {path.as_posix() for path in files}
        for expected in (
            'campaigns/attribution_queue.html',
            'campaigns/campaign_list.html',
            'solsys_code/partials/campaign_links.html',
        ):
            self.assertTrue(any(name.endswith(expected) for name in names), f'{expected} was not covered by the scan')

    def test_the_pattern_matches_bootstrap4_and_not_bootstrap5_class_names(self):
        for bad in (
            'class="font-weight-bold"',
            'class="small mr-2"',
            'class="border-left border-success"',
            'class="form-inline mb-4"',
            'class="badge badge-info"',
            'class="btn btn-block"',
            'class="custom-select"',
            'class="form-group"',
        ):
            self.assertIsNotNone(self.BOOTSTRAP4_CLASS.search(bad), bad)
        for good in (
            'class="fw-bold"',
            'class="me-2"',
            'class="border-0 border-start border-4 border-success"',
            'class="badge text-bg-info"',
            'class="d-flex align-items-center gap-2"',
            'style="border-left-width: 4px"',
            'class="text-muted"',
            'class="ms-auto"',
        ):
            self.assertIsNone(self.BOOTSTRAP4_CLASS.search(good), good)

    def test_a_hit_in_a_second_template_directory_is_reported_not_raised(self):
        """IN-12: the scan once computed every hit's path against ``DIRS[0]``, which raised ``ValueError`` for a
        hit in any later ``DIRS`` entry. Such a hit is now reported relative to its own directory."""
        with tempfile.TemporaryDirectory() as extra_dir:
            nested = Path(extra_dir) / 'second'
            nested.mkdir()
            (nested / 'bad.html').write_text(
                '<div class="font-weight-bold" data-toggle="collapse">caf\u00e9</div>\n', encoding='utf-8'
            )
            templates = [dict(settings.TEMPLATES[0], DIRS=[*settings.TEMPLATES[0]['DIRS'], extra_dir])]
            with override_settings(TEMPLATES=templates):
                class_hits = bootstrap4_hits(self.BOOTSTRAP4_CLASS)
                attribute_hits = bootstrap4_hits(TestTemplatesUseBootstrap5DataAttributes.BOOTSTRAP4_ATTRIBUTE)
        expected = str(Path('second') / 'bad.html')
        self.assertEqual(
            [hit for hit in class_hits if hit.startswith(expected)],
            [f'{expected}:1: ' + '<div class="font-weight-bold" data-toggle="collapse">caf\u00e9</div>'],
        )
        self.assertEqual(len([hit for hit in attribute_hits if hit.startswith(expected)]), 1)

    def test_third_party_app_template_directories_are_not_scanned(self):
        directories = [d.resolve() for d in repo_template_dirs()]
        for directory in directories:
            self.assertTrue(directory.is_relative_to(REPO_ROOT), f'{directory} is outside the repository')
            self.assertFalse(
                {'site-packages', 'dist-packages'} & set(directory.parts), f'{directory} is a third-party directory'
            )
        third_party = [Path(d).resolve() for d in get_app_template_dirs('templates')]
        for name in ('rest_framework', 'tom_targets'):
            installed = [d for d in third_party if name in d.parts]
            self.assertTrue(installed, f'expected an installed {name} template directory to compare against')
            for directory in installed:
                self.assertNotIn(directory, directories)
