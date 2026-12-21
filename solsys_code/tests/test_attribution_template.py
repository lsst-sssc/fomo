"""CR-01 regression tests (28-VERIFICATION.md / 28-REVIEW.md).

Why this module exists separately from ``test_campaign_attribution_views.py``: every check
here asserts **HTML structure**, never request behavior. The Django test client's POST
helper bypasses browser-side constraint validation entirely, so it cannot detect CR-01's
whole class of defect -- a rendered Confirm button that a real browser refuses to submit
because it shares a ``<form>`` with a ``required`` field meant only for Dismiss. Every one of
the 124 tests that existed before this plan submitted decisions through that same POST
helper and gave zero signal on this bug. Adding a test here that submits a decision through
the test client would defeat this module's purpose -- do not add one.
"""

import html.parser
import inspect
import re
from collections import defaultdict
from datetime import date

import django_tables2 as tables
from django.template.loader import get_template
from django.test import SimpleTestCase
from django.urls import reverse
from django.utils import timezone

from solsys_code import campaign_attribution, campaign_tables
from solsys_code.models import CampaignRun, CampaignRunObservation, ObservationRecordDismissal
from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.tests.test_campaign_attribution_views import AttributionViewTestBase

TEMPLATE_NAME = 'campaigns/attribution_queue.html'
CONFIRMED_SECTION_ID = 'attribution-confirmed-section'
DISMISSED_SECTION_ID = 'attribution-dismissed-section'
SECTION_IDS = (CONFIRMED_SECTION_ID, DISMISSED_SECTION_ID)


class _FormStructureParser(html.parser.HTMLParser):
    """Resolves HTML5 form ownership for ``input``/``button``/``select``/``textarea``
    elements against the rendered attribution-queue page.

    This page deliberately uses out-of-line forms: the High-band bulk-confirm checkboxes
    carry an explicit ``form="bulk-confirm-events"``/``form="bulk-confirm-records"``
    attribute and are rendered inside a table cell, not nested inside the ``<form>`` they
    submit into. A browser resolves a control's owning form as the value of its own ``form=``
    attribute when present, otherwise the innermost currently-open ``<form>`` -- this parser
    matches that resolution order exactly. Getting it wrong (e.g. naive nearest-enclosing-tag
    parsing) would attribute the High-band checkboxes to the wrong form and make the
    invariant below assert against the wrong controls.
    """

    OWNED_TAGS = {'input', 'button', 'select', 'textarea'}

    def __init__(self):
        super().__init__()
        self._form_stack: list[str] = []
        self._anon_counter = 0
        # form key -> {'required': [(tag, name), ...], 'submitters': [(name, value, has_formnovalidate), ...]}
        self.forms: dict[str, dict] = defaultdict(lambda: {'required': [], 'submitters': []})

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == 'form':
            form_id = attrs_dict.get('id')
            if form_id is None:
                self._anon_counter += 1
                form_id = f'_anon_{self._anon_counter}'
            self._form_stack.append(form_id)
            self.forms[form_id]  # noqa: B018 -- touch to ensure the key exists even if it owns nothing
            return

        if tag not in self.OWNED_TAGS:
            return

        owner = attrs_dict.get('form')
        if owner is None:
            if not self._form_stack:
                return  # An orphan control outside any form -- nothing to attribute it to.
            owner = self._form_stack[-1]

        if 'required' in attrs_dict:
            self.forms[owner]['required'].append((tag, attrs_dict.get('name')))

        is_submit_button = tag == 'button' and attrs_dict.get('type', 'submit') == 'submit'
        if is_submit_button:
            self.forms[owner]['submitters'].append(
                (attrs_dict.get('name'), attrs_dict.get('value'), 'formnovalidate' in attrs_dict)
            )

    def handle_endtag(self, tag):
        if tag == 'form' and self._form_stack:
            self._form_stack.pop()


class _CollapseSectionParser(html.parser.HTMLParser):
    """Records the attributes of the two collapsible section ``div``s (matched by id) and of
    every ``button`` carrying a ``data-bs-target``, so a test can assert each section's
    open/closed state and its trigger's matching ``aria-expanded`` and ``collapsed`` class."""

    def __init__(self):
        super().__init__()
        self.sections: dict[str, dict] = {}
        self.triggers: dict[str, dict] = {}

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if attrs_dict.get('id') in SECTION_IDS:
            self.sections[attrs_dict['id']] = attrs_dict
        if tag == 'button' and 'data-bs-target' in attrs_dict:
            self.triggers[attrs_dict['data-bs-target']] = attrs_dict

    @staticmethod
    def classes(attrs: dict) -> set[str]:
        return set((attrs.get('class') or '').split())


class _CandidateRowParser(html.parser.HTMLParser):
    """Collects the ``class``, ``style`` and ``data-candidate-run`` attributes of every candidate ``tr`` start tag, in
    document order, on the page's two worklist tables. A candidate row is any ``tr`` that is not a
    ``bg-light`` group header. Feed it only the part of the page before the Dismissed section, so
    the Dismissed and Confirmed tables' own rows are never counted."""

    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []

    def handle_starttag(self, tag, attrs):
        if tag != 'tr':
            return
        attrs_dict = dict(attrs)
        if 'bg-light' in (attrs_dict.get('class') or '').split():
            return
        self.rows.append(
            {
                'class': attrs_dict.get('class'),
                'style': attrs_dict.get('style'),
                'run': attrs_dict.get('data-candidate-run'),
            }
        )


class AttributionTemplateSourceTests(SimpleTestCase):
    """No database, no test client, no HTTP at all -- the evidence is the on-disk template
    source, resolved through Django's own template loader rather than a hardcoded path."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        template_path = get_template(TEMPLATE_NAME).origin.name
        with open(template_path, encoding='utf-8') as fh:
            cls.source = fh.read()

    def test_every_confirm_submitter_carries_formnovalidate(self):
        """Exactly 2 Confirm buttons (one per worklist), each with the validation opt-out --
        so a future third Confirm button that skips it cannot silently leave this test green."""
        button_tags = re.findall(r'<button[^>]*>', self.source)
        confirm_buttons = [b for b in button_tags if 'name="action"' in b and 'value="confirm"' in b]
        self.assertEqual(len(confirm_buttons), 2, f'expected exactly 2 Confirm buttons, found {len(confirm_buttons)}')
        for button in confirm_buttons:
            self.assertIn(
                'formnovalidate',
                button,
                f'Confirm button missing the validation opt-out attribute: {button!r}',
            )

    def test_dismiss_reason_input_is_still_required(self):
        """UI-SPEC's Copywriting Contract mandates `required` on the Dismiss reason input --
        a future "fix" that deletes this instead of exempting Confirm must fail here."""
        reason_inputs = re.findall(r'<input[^>]*name="reason"[^>]*>', self.source)
        self.assertEqual(len(reason_inputs), 2, f'expected exactly 2 reason inputs, found {len(reason_inputs)}')
        for reason_input in reason_inputs:
            self.assertIn(' required', reason_input, f'reason input lost its required attribute: {reason_input!r}')

    def test_no_form_level_novalidate_opt_out(self):
        """The literal `novalidate` attribute must never appear on a `<form>` tag itself --
        that would silently delete the Dismiss gate for every submitter in the form, not just
        Confirm. Searching only `<form` tags (not the whole file) matters: `formnovalidate` on
        a button contains the substring `novalidate`, so a naive whole-file search is wrong."""
        form_tags = re.findall(r'<form\b[^>]*>', self.source)
        self.assertTrue(form_tags, 'no <form> tags found in the template source')
        for form_tag in form_tags:
            self.assertNotIn(
                'novalidate', form_tag, f'a <form> tag carries a standalone novalidate opt-out: {form_tag!r}'
            )

    def test_collapse_triggers_use_bootstrap5_attributes(self):
        """G-37.1-1: ``tom_common/base.html`` loads Bootstrap 5, whose collapse plugin binds only
        ``data-bs-toggle``/``data-bs-target``. The Bootstrap 4 spelling (``data-toggle``,
        ``data-target``) is inert there, so the Confirmed and Dismissed headings opened nothing.
        Exactly two triggers, one per section, none using a Bootstrap 4 plugin attribute."""
        collapse_buttons = [b for b in re.findall(r'<button\b[^>]*>', self.source) if 'data-bs-toggle' in b]
        self.assertEqual(len(collapse_buttons), 2, f'expected exactly 2 collapse triggers, found {collapse_buttons}')
        targets = []
        for button in collapse_buttons:
            self.assertIn('data-bs-toggle="collapse"', button)
            match = re.search(r'data-bs-target="#([^"]+)"', button)
            self.assertIsNotNone(match, f'collapse trigger has no data-bs-target: {button!r}')
            targets.append(match.group(1))
        self.assertCountEqual(targets, SECTION_IDS)
        self.assertIsNone(
            re.search(r'\bdata-(toggle|target|dismiss)=', self.source),
            'the template still carries a Bootstrap 4 plugin data attribute',
        )

    def test_band_filter_applies_only_from_its_button(self):
        """D-13 (c): the band select no longer submits on change; an Apply filter button sits right
        after it and the select is ``w-auto`` so the two share the row."""
        self.assertNotIn('onchange', self.source)
        band_form = re.search(r'<form method="get"[^>]*>(.*?)</form>', self.source, re.DOTALL)
        self.assertIsNotNone(band_form, 'no band filter form found')
        body = band_form.group(1)
        select_tag = re.search(r'<select\b[^>]*id="band-filter"[^>]*>', body).group(0)
        self.assertIn('w-auto', select_tag.split('class="', 1)[1].split('"', 1)[0].split())
        self.assertRegex(
            body,
            r'</select>\s*<button type="submit" class="btn btn-sm btn-outline-secondary">Apply filter</button>\s*$',
        )

    def test_the_page_adds_no_javascript(self):
        """Prohibition (41.1-07): the band filter loses its handler and nothing replaces it."""
        self.assertNotIn('<script', self.source)
        self.assertIsNone(re.search(r'\son[a-z]+=', self.source), 'an inline event handler attribute is present')

    def test_the_44px_rules_are_scoped_to_the_attribution_page(self):
        """D-13 (d): ``additional_css`` holds exactly the four UI-SPEC rules, every selector inside
        ``.attribution-page``; there is no bare ``.btn-sm`` rule, and the wrapper div opens the content
        block and closes at its end."""
        block = re.search(r'{% block additional_css %}(.*?){% endblock %}', self.source, re.DOTALL)
        self.assertIsNotNone(block, 'no additional_css block')
        css = re.sub(r'/\*.*?\*/', '', block.group(1), flags=re.DOTALL)
        css = re.sub(r'</?style>', '', css)
        rules = [
            (
                tuple(sel.strip() for sel in selectors.split(',')),
                tuple(decl.strip() for decl in body.split(';') if decl.strip()),
            )
            for selectors, body in re.findall(r'([^{}]+)\{([^{}]*)\}', css)
        ]
        self.assertEqual(
            rules,
            [
                (
                    ('.attribution-page .btn-sm',),
                    ('display: inline-flex', 'align-items: center', 'justify-content: center', 'min-height: 44px'),
                ),
                (('.attribution-page .form-control-sm', '.attribution-page .form-select-sm'), ('min-height: 44px',)),
                (('.attribution-page .page-link',), ('display: flex', 'align-items: center', 'min-height: 44px')),
                (
                    ('.attribution-page .attribution-check-target',),
                    (
                        'display: inline-flex',
                        'align-items: center',
                        'justify-content: center',
                        'min-width: 44px',
                        'min-height: 44px',
                        'margin: 0',
                    ),
                ),
            ],
        )
        self.assertIsNone(re.search(r'^\s*\.btn-sm\s*\{', self.source, re.MULTILINE))
        content = re.search(r'{% block content %}(.*){% endblock %}', self.source, re.DOTALL).group(1).strip()
        self.assertTrue(content.startswith('<div class="attribution-page">'), content[:80])
        self.assertTrue(content.endswith('</div>'), content[-80:])

    def test_every_campaign_table_names_a_bootstrap_template(self):
        """G-37.1-1-pager: a django-tables2 table with no template_name falls back to the
        unstyled default pager ("12next"); every table in campaign_tables must name a Bootstrap one."""
        table_classes = [
            cls
            for _, cls in inspect.getmembers(campaign_tables, inspect.isclass)
            if issubclass(cls, tables.Table) and cls.__module__ == campaign_tables.__name__
        ]
        self.assertGreaterEqual(len(table_classes), 4)
        offenders = [
            f'{cls.__name__}: {cls._meta.template_name}'
            for cls in table_classes
            if not cls._meta.template_name.startswith('django_tables2/bootstrap')
        ]
        self.assertEqual(offenders, [], 'campaign tables without a Bootstrap template')


class AttributionPagerRenderTests(AttributionViewTestBase):
    """G-37.1-1-pager: the Confirmed and Dismissed tables paginate with Bootstrap 5 controls,
    not the unstyled default list. GET only -- see the module docstring."""

    def setUp(self):
        for offset in (0, 1):
            record = self._make_record(night_offset=offset)
            CampaignRunObservation.objects.create(
                run=self.campaign_run, observation_record=record, confirmed_at=timezone.now()
            )
        for offset in (2, 3):
            record = self._make_record(night_offset=offset)
            ObservationRecordDismissal.objects.create(
                observation_record=record,
                run=self.campaign_run,
                dismissed_by=self.staff_user,
                dismissed_at=timezone.now(),
                reason='Wrong night',
            )
        self.client.force_login(self.staff_user)

    def _get_html(self, data):
        response = self.client.get(reverse('campaigns:attribution'), data)
        self.assertEqual(response.status_code, 200)
        return response.content.decode()

    def test_confirmed_pager_uses_bootstrap5_markup(self):
        content = self._get_html({'confirmed-per_page': '1'})
        section = content[content.index(f'id="{CONFIRMED_SECTION_ID}"') :]
        self.assertIn('class="page-link"', section)
        self.assertIn('page-item', section)
        self.assertIn('confirmed-page=2', section)
        self.assertIn('table-responsive', section)

    def test_dismissed_pager_uses_bootstrap5_markup(self):
        content = self._get_html({'dismissed-per_page': '1'})
        start = content.index(f'id="{DISMISSED_SECTION_ID}"')
        section = content[start : content.index(f'id="{CONFIRMED_SECTION_ID}"')]
        self.assertIn('class="page-link"', section)
        self.assertIn('page-item', section)
        self.assertIn('dismissed-page=2', section)
        self.assertIn('table-responsive', section)


class _WorklistPagerParser(html.parser.HTMLParser):
    """Per ``<nav>`` with an ``aria-label``: the nav's own attributes, its ``ul`` class and each
    ``li`` as ``(li class, tag of the page-link, href or None, text)``."""

    def __init__(self):
        super().__init__()
        self.navs: dict[str, dict] = {}
        self._nav = None
        self._item = None

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == 'nav' and 'aria-label' in attrs_dict:
            self._nav = {'attrs': attrs_dict, 'ul': None, 'items': []}
            self.navs[attrs_dict['aria-label']] = self._nav
        elif self._nav is None:
            return
        elif tag == 'ul':
            self._nav['ul'] = attrs_dict.get('class')
        elif tag == 'li':
            self._item = [attrs_dict.get('class'), None, None, '']
            self._nav['items'].append(self._item)
        elif tag in ('a', 'span') and self._item is not None and 'page-link' in (attrs_dict.get('class') or ''):
            self._item[1] = tag
            self._item[2] = attrs_dict.get('href')

    def handle_data(self, data):
        if self._item is not None:
            self._item[3] += data.strip()

    def handle_endtag(self, tag):
        if tag == 'li':
            self._item = None
        elif tag == 'nav':
            self._nav = None


class AttributionWorklistPagerRenderTests(AttributionViewTestBase):
    """D-15 / 40 round-1 IN-03 (UI-SPEC Surface 5): each worklist with more than one page renders a
    Previous / Page n of m / Next pager directly after its bulk form, centred, ``mb-4``, its hrefs
    autoescaped in the page and built from the validated return state. GET only -- see the module
    docstring."""

    LABELS = ('Calendar events pages', 'Observation records pages')

    def setUp(self):
        for index in range(26):
            self._make_event(night_offset=index % 14, title=f'[QUEUED] pager render event {index}')
            self._make_record(night_offset=index % 14, observation_id=f'PAGER-RENDER-{index}')
        self.client.force_login(self.staff_user)

    def _render(self, data):
        response = self.client.get(reverse('campaigns:attribution'), data)
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        parser = _WorklistPagerParser()
        parser.feed(content)
        return content, parser.navs

    def test_both_pagers_render_the_surface_5_markup(self):
        url = reverse('campaigns:attribution')
        _, navs = self._render({'event_page': '2', 'band': 'high', 'bogus': 'x'})
        events = navs['Calendar events pages']
        self.assertEqual(events['attrs'].get('class'), 'mb-4')
        self.assertEqual(events['ul'], 'pagination justify-content-center')
        self.assertEqual(
            events['items'],
            [
                ['page-item', 'a', f'{url}?band=high&event_page=1', 'Previous'],
                ['page-item disabled', 'span', None, 'Page 2 of 2'],
                ['page-item disabled', 'span', None, 'Next'],
            ],
        )
        records = navs['Observation records pages']
        self.assertEqual(
            records['items'],
            [
                ['page-item disabled', 'span', None, 'Previous'],
                ['page-item disabled', 'span', None, 'Page 1 of 2'],
                ['page-item', 'a', f'{url}?band=high&event_page=2&record_page=2', 'Next'],
            ],
        )

    def test_each_pager_sits_after_its_bulk_form_and_escapes_its_ampersands(self):
        content, _ = self._render({'band': 'high'})
        events_form = content.index('id="bulk-confirm-events"')
        events_nav = content.index('aria-label="Calendar events pages"')
        records_heading = content.index('Observation records awaiting attribution')
        records_form = content.index('id="bulk-confirm-records"')
        records_nav = content.index('aria-label="Observation records pages"')
        dismissed = content.index(f'id="{DISMISSED_SECTION_ID}"')
        self.assertLess(events_form, events_nav)
        self.assertLess(events_nav, records_heading)
        self.assertLess(records_form, records_nav)
        self.assertLess(records_nav, dismissed)
        self.assertIn('?band=high&amp;event_page=2', content)
        self.assertNotIn('?band=high&event_page=2', content)


class AttributionCollapseSectionRenderTests(AttributionViewTestBase):
    """G-37.1-1: renders the real page through a GET and parses the section markup a browser
    would receive. GET only -- see the module docstring."""

    def setUp(self):
        self.system_record = self._make_record()
        CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=self.system_record, confirmed_at=timezone.now()
        )
        self.dismissed_record = self._make_record(night_offset=1)
        ObservationRecordDismissal.objects.create(
            observation_record=self.dismissed_record,
            run=self.campaign_run,
            dismissed_by=self.staff_user,
            dismissed_at=timezone.now(),
            reason='Wrong night',
        )
        self.client.force_login(self.staff_user)

    def _parse(self, data=None):
        response = self.client.get(reverse('campaigns:attribution'), data or {})
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        parser = _CollapseSectionParser()
        parser.feed(content)
        return content, parser

    def test_confirmed_section_renders_open_with_the_system_link_inside(self):
        content, parser = self._parse()
        section = parser.sections[CONFIRMED_SECTION_ID]
        self.assertEqual(parser.classes(section), {'collapse', 'show'})
        trigger = parser.triggers[f'#{CONFIRMED_SECTION_ID}']
        self.assertEqual(trigger.get('data-bs-toggle'), 'collapse')
        self.assertEqual(trigger.get('aria-expanded'), 'true')
        self.assertNotIn('collapsed', parser.classes(trigger))
        confirmed_start = content.index(f'id="{CONFIRMED_SECTION_ID}"')
        self.assertIn('System (exact match)', content[confirmed_start:])

    def test_dismissed_section_renders_folded_by_default(self):
        _, parser = self._parse()
        section = parser.sections[DISMISSED_SECTION_ID]
        self.assertIn('collapse', parser.classes(section))
        self.assertNotIn('show', parser.classes(section))
        trigger = parser.triggers[f'#{DISMISSED_SECTION_ID}']
        self.assertEqual(trigger.get('aria-expanded'), 'false')
        self.assertIn('collapsed', parser.classes(trigger))

    def test_dismissed_section_renders_open_while_paging_its_own_table(self):
        _, parser = self._parse({'dismissed-page': '1'})
        section = parser.sections[DISMISSED_SECTION_ID]
        self.assertEqual(parser.classes(section), {'collapse', 'show'})
        trigger = parser.triggers[f'#{DISMISSED_SECTION_ID}']
        self.assertEqual(trigger.get('aria-expanded'), 'true')
        self.assertNotIn('collapsed', parser.classes(trigger))

    def test_dismissed_section_renders_open_while_sorting_its_own_table(self):
        """IN-15: a sort key alone opens Dismissed, and the section, its heading class and its
        aria-expanded all come from the one boolean, so they agree."""
        _, parser = self._parse({'dismissed-sort': 'dismissed_at'})
        section = parser.sections[DISMISSED_SECTION_ID]
        self.assertEqual(parser.classes(section), {'collapse', 'show'})
        trigger = parser.triggers[f'#{DISMISSED_SECTION_ID}']
        self.assertEqual(trigger.get('aria-expanded'), 'true')
        self.assertNotIn('collapsed', parser.classes(trigger))

    def test_paging_only_the_confirmed_table_leaves_dismissed_folded(self):
        """IN-15: the Confirmed table's page key does not open the Dismissed section."""
        _, parser = self._parse({'confirmed-page': '1'})
        section = parser.sections[DISMISSED_SECTION_ID]
        self.assertNotIn('show', parser.classes(section))
        trigger = parser.triggers[f'#{DISMISSED_SECTION_ID}']
        self.assertEqual(trigger.get('aria-expanded'), 'false')
        self.assertIn('collapsed', parser.classes(trigger))

    def test_a_malformed_dismissed_page_does_not_open_the_section(self):
        """IN-15: only validated state counts, so a junk page value leaves the section folded."""
        _, parser = self._parse({'dismissed-page': 'abc'})
        self.assertNotIn('show', parser.classes(parser.sections[DISMISSED_SECTION_ID]))


class _HiddenFieldParser(html.parser.HTMLParser):
    """Per ``<form>``: its ``action``, ``id`` and ordered hidden input name/value pairs. Hidden inputs
    belong to the innermost open form; the page's checkboxes use ``form=`` but are not hidden inputs."""

    def __init__(self):
        super().__init__()
        self.forms: list[dict] = []
        self._open: list[dict] = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == 'form':
            form = {'id': attrs_dict.get('id'), 'action': attrs_dict.get('action'), 'hidden': []}
            self.forms.append(form)
            self._open.append(form)
        elif tag == 'input' and attrs_dict.get('type') == 'hidden' and self._open:
            self._open[-1]['hidden'].append((attrs_dict['name'], attrs_dict.get('value', '')))

    def handle_endtag(self, tag):
        if tag == 'form' and self._open:
            self._open.pop()


class AttributionReturnStateFormTests(AttributionViewTestBase):
    """WARN-07 (40-04, D-22/D-23): the worklist and bulk forms carry the page's validated return state
    through one include, and every form posting to the decide URL keeps its CSRF token. GET only --
    see the module docstring."""

    STATE_KEYS = (
        'band',
        'event_page',
        'record_page',
        'dismissed-page',
        'dismissed-per_page',
        'dismissed-sort',
        'confirmed-page',
        'confirmed-per_page',
        'confirmed-sort',
    )

    def setUp(self):
        self._make_event()
        self._make_record()
        ObservationRecordDismissal.objects.create(
            observation_record=self._make_record(night_offset=1),
            run=self.campaign_run,
            dismissed_by=self.staff_user,
            dismissed_at=timezone.now(),
            reason='Wrong night',
        )
        CampaignRunObservation.objects.create(
            run=self.campaign_run, observation_record=self._make_record(night_offset=2), confirmed_at=timezone.now()
        )
        self.client.force_login(self.staff_user)

    def _decide_forms(self, data=None):
        response = self.client.get(reverse('campaigns:attribution'), data or {})
        self.assertEqual(response.status_code, 200)
        parser = _HiddenFieldParser()
        parser.feed(response.content.decode())
        decide_url = reverse('campaigns:attribution_decide')
        return [f for f in parser.forms if f['action'] == decide_url]

    @staticmethod
    def _worklist_forms(forms):
        """The two per-candidate forms (hidden ``orphan_pk`` but no hidden ``action``) and the two
        bulk forms (``confirm_selected``)."""
        return [
            f
            for f in forms
            if f['id'] in ('bulk-confirm-events', 'bulk-confirm-records')
            or (any(n == 'orphan_pk' for n, _ in f['hidden']) and not any(n == 'action' for n, _ in f['hidden']))
        ]

    def test_worklist_and_bulk_forms_carry_the_current_state(self):
        wanted = {'band': 'high', 'dismissed-page': '1', 'confirmed-sort': 'confirmed_at'}
        worklist_forms = self._worklist_forms(self._decide_forms(wanted))
        self.assertEqual(len(worklist_forms), 4, worklist_forms)
        for form in worklist_forms:
            with self.subTest(form=form['id'] or 'per-candidate'):
                names = [n for n, _ in form['hidden']]
                self.assertIn('csrfmiddlewaretoken', names)
                for key, value in wanted.items():
                    self.assertEqual(names.count(key), 1, (key, names))
                    self.assertIn((key, value), form['hidden'])
                for key in set(self.STATE_KEYS) - set(wanted):
                    self.assertNotIn(key, names)

    def test_a_plain_load_adds_no_state_input_to_the_worklist_forms(self):
        worklist_forms = self._worklist_forms(self._decide_forms())
        self.assertEqual(len(worklist_forms), 4, worklist_forms)
        for form in worklist_forms:
            with self.subTest(form=form['id'] or 'per-candidate'):
                names = {n for n, _ in form['hidden']}
                self.assertFalse(names & set(self.STATE_KEYS), names)

    def test_every_attribution_form_keeps_its_csrf_token(self):
        forms = self._decide_forms({'dismissed-page': '1'})
        # four worklist forms plus one Undo form in each of Dismissed and Confirmed
        self.assertEqual(len(forms), 6, forms)
        for form in forms:
            with self.subTest(form=form['id'] or [n for n, _ in form['hidden']]):
                self.assertIn('csrfmiddlewaretoken', [n for n, _ in form['hidden']])


class AttributionRenderedFormStructureTests(AttributionViewTestBase):
    """Renders the real page through a GET (never a POST simulating a submit) and parses the
    actual HTML the browser would receive, asserting the same invariant CR-01 broke: no
    Confirm submitter may share a form with a required control unless it opts out."""

    def setUp(self):
        self._make_event()
        self._make_record()
        self.client.force_login(self.staff_user)
        response = self.client.get(reverse('campaigns:attribution'))
        self.assertEqual(response.status_code, 200)
        parser = _FormStructureParser()
        parser.feed(response.content.decode())
        self.forms = parser.forms

    def test_no_confirm_submitter_is_gated_by_a_required_control(self):
        for form_id, data in self.forms.items():
            if not data['required']:
                continue
            for name, value, has_formnovalidate in data['submitters']:
                if value == 'dismiss':
                    continue
                self.assertTrue(
                    has_formnovalidate,
                    f'form {form_id!r} owns a required control and a non-dismiss submitter '
                    f'(name={name!r}, value={value!r}) that does not opt out of validation',
                )

    def test_the_invariant_was_actually_exercised(self):
        """Without this non-vacuity guard, the invariant test above would pass trivially if
        the fixture rendered no candidate rows -- the exact false-confidence failure mode
        CR-01 already demonstrated once. At least one form per worklist (events, records)
        must own both a required control and a Confirm submitter."""
        qualifying = [
            form_id
            for form_id, data in self.forms.items()
            if data['required'] and any(value == 'confirm' for _, value, _ in data['submitters'])
        ]
        self.assertGreaterEqual(
            len(qualifying), 2, f'expected at least 2 qualifying forms (one per worklist), found {qualifying}'
        )

    def test_dismiss_submitter_is_still_gated_client_side(self):
        found_dismiss = False
        for form_id, data in self.forms.items():
            for name, value, has_formnovalidate in data['submitters']:
                if value != 'dismiss':
                    continue
                found_dismiss = True
                self.assertFalse(
                    has_formnovalidate,
                    f'form {form_id!r} Dismiss submitter (name={name!r}) carries the validation opt-out, '
                    'which would defeat the UI-SPEC Dismiss gate',
                )
        self.assertTrue(found_dismiss, 'no Dismiss submitter was found -- fixture rendered no candidate rows')


class AttributionHighBandMarkerRenderTests(AttributionViewTestBase):
    """WARN-04 / D-18, D-21: a High-band candidate row carries the Bootstrap 5.3 left-bar marker
    ``border-0 border-start border-4 border-success`` and no other candidate row carries any of those
    four classes. Bootstrap 4's ``border-left`` is inert under Bootstrap 5.3, so the old marker
    rendered nothing. GET only -- see the module docstring."""

    MARKER = 'border-0 border-start border-4 border-success'
    MARKER_CLASSES = ('border-0', 'border-start', 'border-4', 'border-success')

    def setUp(self):
        # A second run in the same campaign at another site, observing later in July: both orphans
        # also match it, but on a different site and without date overlap, so it scores below the
        # High band. (A record carries no telescope, so an overlapping window would leave it High.)
        second_site = Observatory.objects.create(obscode='F65', name='Haleakala-Faulkes Telescope North')
        self.second_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 12),
            window_end=date(2026, 7, 21),
            site=second_site,
            telescope_class='',
        )
        self.event = self._make_event()
        self.record = self._make_record()
        for label, candidates in (
            ('event', campaign_attribution.candidates_for_event(self.event)),
            ('record', campaign_attribution.candidates_for_record(self.record)),
        ):
            bands = [c.band for c in candidates]
            self.assertEqual(bands.count(campaign_attribution.BAND_HIGH), 1, f'{label} bands {bands}')
            self.assertGreaterEqual(
                len([b for b in bands if b != campaign_attribution.BAND_HIGH]), 1, f'{label} bands {bands}'
            )
        self.client.force_login(self.staff_user)

    def _get(self, data=None):
        response = self.client.get(reverse('campaigns:attribution'), data or {})
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        before_dismissed = content[: content.index(f'id="{DISMISSED_SECTION_ID}"')]
        parser = _CandidateRowParser()
        parser.feed(before_dismissed)
        return response, content, parser.rows

    def test_high_band_rows_carry_the_left_bar_marker_and_others_do_not(self):
        response, _, rows = self._get()
        bands = [
            candidate.band
            for key in ('event_groups', 'record_groups')
            for group in response.context[key]
            for candidate in group.candidates
        ]
        self.assertGreaterEqual(len(bands), 4, f'expected the fixture to list four candidates, got {bands}')
        self.assertEqual(len(rows), len(bands), 'candidate rows and candidates differ in number')
        run_pks = [
            str(candidate.run.pk)
            for key in ('event_groups', 'record_groups')
            for group in response.context[key]
            for candidate in group.candidates
        ]
        self.assertEqual([row['run'] for row in rows], run_pks, 'each candidate row names its run')
        for position, (band, row) in enumerate(zip(bands, rows, strict=True)):
            with self.subTest(position=position, band=band):
                self.assertIsNone(row['style'], 'a candidate row must not carry an inline style')
                classes = (row['class'] or '').split()
                if band == campaign_attribution.BAND_HIGH:
                    self.assertEqual(row['class'], self.MARKER)
                else:
                    for marker_class in self.MARKER_CLASSES:
                        self.assertNotIn(marker_class, classes)

    def test_no_marker_when_no_candidate_is_high_band(self):
        for band in ('medium', 'low'):
            with self.subTest(f'?band={band} lists no High-band row'):
                _, content, rows = self._get({'band': band})
                self.assertNotIn('border-start border-4 border-success', content)
                for row in rows:
                    self.assertIsNone(row['style'])
                    for marker_class in self.MARKER_CLASSES:
                        self.assertNotIn(marker_class, (row['class'] or '').split())
        with self.subTest('the low-band view still lists the non-High rows'):
            _, _, rows = self._get({'band': 'low'})
            self.assertEqual(len(rows), 2, 'expected the event and the record to list one low candidate each')
        with self.subTest('no orphans at all'):
            self.event.delete()
            self.record.delete()
            _, content, rows = self._get()
            self.assertEqual(rows, [])
            self.assertNotIn('border-start border-4 border-success', content)


class _FirstCellParser(html.parser.HTMLParser):
    """Per candidate ``tr`` (any ``tr`` with ``data-candidate-run``): the start tags inside its first
    ``td`` as ``(tag, attrs)`` pairs, that cell's text, and every ``input`` carrying an ``aria-label``
    anywhere in the row."""

    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []
        self._row = None
        self._cell_index = -1

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == 'tr':
            self._row = None
            if 'data-candidate-run' in attrs_dict:
                self._row = {'run': attrs_dict['data-candidate-run'], 'first_cell': [], 'text': '', 'labelled': []}
                self.rows.append(self._row)
                self._cell_index = -1
            return
        if self._row is None:
            return
        if tag == 'td':
            self._cell_index += 1
            return
        if self._cell_index == 0:
            self._row['first_cell'].append((tag, attrs_dict))
        if tag == 'input' and 'aria-label' in attrs_dict:
            self._row['labelled'].append(attrs_dict)

    def handle_data(self, data):
        if self._row is not None and self._cell_index == 0:
            self._row['text'] += data.strip()

    def handle_endtag(self, tag):
        if tag == 'tr':
            self._row = None


class AttributionAccessibilityRenderTests(AttributionViewTestBase):
    """D-13 (a), (b) (41.1-UI-SPEC Surface 4): every High row names its band in text, the sole High
    candidate's checkbox sits beside that badge inside a 44px target label, and the checkbox and the
    reason input carry an accessible name built from the run's instrument, its pk and the orphan.
    GET only -- see the module docstring."""

    def setUp(self):
        # Same fixture as AttributionHighBandMarkerRenderTests: one sole-High run and one lower-band run.
        second_site = Observatory.objects.create(obscode='F65', name='Haleakala-Faulkes Telescope North')
        self.second_run = CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 12),
            window_end=date(2026, 7, 21),
            site=second_site,
            telescope_class='',
        )
        self.event = self._make_event()
        self.record = self._make_record()
        self.client.force_login(self.staff_user)

    def _rows(self, data=None):
        response = self.client.get(reverse('campaigns:attribution'), data or {})
        self.assertEqual(response.status_code, 200)
        content = response.content.decode()
        parser = _FirstCellParser()
        parser.feed(content[: content.index(f'id="{DISMISSED_SECTION_ID}"')])
        candidates = [
            (group, candidate)
            for key in ('event_groups', 'record_groups')
            for group in response.context[key]
            for candidate in group.candidates
        ]
        self.assertEqual(len(parser.rows), len(candidates))
        return content, list(zip(candidates, parser.rows, strict=True))

    def test_the_sole_high_checkbox_sits_beside_its_high_badge(self):
        _, rows = self._rows()
        sole_high = [(g, c, r) for (g, c), r in rows if c.run.pk == g.sole_high_candidate_pk]
        self.assertEqual(len(sole_high), 2, 'expected one sole-High row per worklist')
        for group, candidate, row in sole_high:
            with self.subTest(kind=group.kind):
                tags = [tag for tag, _ in row['first_cell']]
                self.assertEqual(tags, ['div', 'label', 'input', 'span'])
                self.assertEqual(row['first_cell'][0][1].get('class'), 'd-flex align-items-center gap-2')
                self.assertEqual(row['first_cell'][1][1].get('class'), 'attribution-check-target')
                checkbox = row['first_cell'][2][1]
                self.assertEqual((checkbox.get('type'), checkbox.get('name')), ('checkbox', 'candidate_ids'))
                self.assertEqual(row['first_cell'][3][1].get('class'), 'badge text-bg-success')
                self.assertEqual(row['text'], 'High')
                instrument = candidate.run.telescope_instrument
                self.assertEqual(
                    checkbox.get('aria-label'),
                    f'Select for bulk confirm: {instrument} (run {candidate.run.pk}) for {group.identity_label}',
                )

    def test_other_rows_show_their_band_badge_and_no_checkbox(self):
        _, rows = self._rows()
        others = [(g, c, r) for (g, c), r in rows if c.run.pk != g.sole_high_candidate_pk]
        self.assertGreaterEqual(len(others), 2)
        expected_badge = {
            campaign_attribution.BAND_HIGH: ('badge text-bg-success', 'High'),
            campaign_attribution.BAND_MEDIUM: ('badge text-bg-warning', 'Medium'),
            campaign_attribution.BAND_LOW: ('badge text-bg-secondary', 'Low'),
        }
        for group, candidate, row in others:
            with self.subTest(kind=group.kind, band=candidate.band):
                self.assertEqual(row['first_cell'], [('span', {'class': expected_badge[candidate.band][0]})])
                self.assertEqual(row['text'], expected_badge[candidate.band][1])

    def test_two_high_candidates_both_show_the_badge_and_neither_a_checkbox(self):
        """UI E4 zero-one-many: a group with two High candidates shows two High badges and no checkbox."""
        CampaignRun.objects.create(
            campaign=self.campaign,
            telescope_instrument='FTN/MuSCAT3',
            window_start=date(2026, 7, 7),
            window_end=date(2026, 7, 21),
            site=self.observatory,
        )
        _, rows = self._rows()
        event_rows = [(c, r) for (g, c), r in rows if g.kind == 'event']
        high_rows = [r for c, r in event_rows if c.band == campaign_attribution.BAND_HIGH]
        self.assertEqual(len(high_rows), 2, [c.band for c, _ in event_rows])
        for row in high_rows:
            self.assertEqual(row['first_cell'], [('span', {'class': 'badge text-bg-success'})])
            self.assertEqual(row['text'], 'High')

    def test_the_reason_input_is_named_for_its_candidate(self):
        """D-13 (b), adopted optional item: each reason input's aria-label names the same run and orphan."""
        _, rows = self._rows()
        for (group, candidate), row in rows:
            with self.subTest(kind=group.kind, run=candidate.run.pk):
                reasons = [attrs for attrs in row['labelled'] if attrs.get('name') == 'reason']
                self.assertEqual(len(reasons), 1)
                self.assertEqual(
                    reasons[0]['aria-label'],
                    f'Reason for dismissing: {candidate.run.telescope_instrument} (run {candidate.run.pk}) '
                    f'for {group.identity_label}',
                )

    def test_community_text_in_the_labels_is_escaped(self):
        """T-41.1-20: an instrument or title carrying a quote and a tag is autoescaped in both labels."""
        CampaignRun.objects.filter(pk=self.campaign_run.pk).update(telescope_instrument='FTS/MuSCAT4 "x" <b>')
        self.event.title = '[QUEUED] 2m0 <i>"quoted"</i>'
        self.event.save()
        content, rows = self._rows()
        sole = [r for (g, c), r in rows if g.kind == 'event' and c.run.pk == g.sole_high_candidate_pk]
        self.assertEqual(len(sole), 1, 'the escaped fixture must still list a sole-High event candidate')
        self.assertIn(
            f'aria-label="Select for bulk confirm: FTS/MuSCAT4 &quot;x&quot; &lt;b&gt; (run {self.campaign_run.pk})'
            ' for [QUEUED] 2m0 &lt;i&gt;&quot;quoted&quot;&lt;/i&gt;"',
            content,
        )
        self.assertNotIn('MuSCAT4 "x" <b>', content)
        self.assertIn('aria-label="Reason for dismissing: FTS/MuSCAT4 &quot;x&quot; &lt;b&gt;', content)
