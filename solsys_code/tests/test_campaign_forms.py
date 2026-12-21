"""Tests for `CampaignRunSubmissionForm` (SUBMIT-01/SUBMIT-04, D-05/D-06).

Uses `TargetList.objects.create(...)` for the campaign fixture (never
`SiderealTargetFactory`/`Target` -- CLAUDE.md mandates non-sidereal-only fixtures for this
project; campaigns are `TargetList` objects, not `Target`, so no Target factory is needed here
at all).
"""

from datetime import date
from unittest import mock

from crispy_forms.utils import render_crispy_form
from django import forms
from django.test import TestCase
from tom_targets.models import TargetList

from solsys_code.campaign_forms import CampaignGapAnalysisForm, CampaignRunSubmissionForm, _shift_years

CONTACT_PERSON = 'Jane Coordinator'
CONTACT_EMAIL = 'jane@example.org'


class CampaignRunSubmissionFormTest(TestCase):
    """Behaviors from 16-01-PLAN.md Task 2 <behavior>."""

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='3I/ATLAS')

    def _minimal_data(self, **overrides):
        data = {
            'campaign': self.campaign.pk,
            'contact_person': CONTACT_PERSON,
            'contact_email': CONTACT_EMAIL,
        }
        data.update(overrides)
        return data

    def test_minimal_valid_submission(self):
        """A form bound to only campaign/contact_person/contact_email (valid campaign pk) is valid."""
        form = CampaignRunSubmissionForm(data=self._minimal_data())
        self.assertTrue(form.is_valid(), form.errors)

    def test_missing_campaign_invalid(self):
        """campaign is the only required model-backed field."""
        data = self._minimal_data()
        del data['campaign']
        form = CampaignRunSubmissionForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn('campaign', form.errors)

    def test_missing_contact_person_invalid(self):
        """contact_person is required at the form level (D-06), even though blank=True on the model."""
        data = self._minimal_data()
        del data['contact_person']
        form = CampaignRunSubmissionForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn('contact_person', form.errors)

    def test_missing_contact_email_invalid(self):
        """contact_email is required at the form level (D-06), even though blank=True on the model."""
        data = self._minimal_data()
        del data['contact_email']
        form = CampaignRunSubmissionForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn('contact_email', form.errors)

    def test_honeypot_filled_still_valid(self):
        """alt_contact_info is required=False; a filled honeypot does not fail validation (SUBMIT-04)."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(alt_contact_info='I am a bot'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['alt_contact_info'], 'I am a bot')

    def test_honeypot_widget_is_hidden_input(self):
        """alt_contact_info renders as a HiddenInput, never a normally-typed field (Pitfall 5)."""
        form = CampaignRunSubmissionForm()
        self.assertIsInstance(form.fields['alt_contact_info'].widget, forms.HiddenInput)
        self.assertFalse(form.fields['alt_contact_info'].required)

    def test_telescope_instrument_not_required(self):
        """Every field except campaign/contact_person/contact_email is optional (D-05)."""
        form = CampaignRunSubmissionForm()
        self.assertFalse(form.fields['telescope_instrument'].required)

    def test_contact_fields_required(self):
        form = CampaignRunSubmissionForm()
        self.assertTrue(form.fields['contact_person'].required)
        self.assertTrue(form.fields['contact_email'].required)

    def test_site_raw_label_is_observing_site(self):
        """site_raw's form label is 'Observing site', not the model verbose_name."""
        form = CampaignRunSubmissionForm()
        self.assertEqual(form.fields['site_raw'].label, 'Observing site')

    def test_contact_public_opt_in_present_and_not_required(self):
        """VIEW-05/D-07: the opt-in checkbox is not required, so an unchecked box validates."""
        form = CampaignRunSubmissionForm()
        self.assertIn('contact_public_opt_in', form.fields)
        self.assertFalse(form.fields['contact_public_opt_in'].required)

    def test_contact_public_opt_in_unchecked_defaults_false(self):
        """VIEW-05: omitting the checkbox from POST data (unchecked box) cleans to False."""
        form = CampaignRunSubmissionForm(data=self._minimal_data())
        self.assertTrue(form.is_valid(), form.errors)
        self.assertFalse(form.cleaned_data['contact_public_opt_in'])

    def test_contact_public_opt_in_checked_cleans_true(self):
        """VIEW-05: submitting the checkbox as checked cleans to True."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(contact_public_opt_in='on'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertTrue(form.cleaned_data['contact_public_opt_in'])

    def test_contact_public_opt_in_label(self):
        form = CampaignRunSubmissionForm()
        self.assertEqual(form.fields['contact_public_opt_in'].label, 'Show contact info publicly?')

    def test_is_plain_form_not_model_form(self):
        """CampaignRunSubmissionForm must be a plain forms.Form, never a ModelForm (Pitfall 3)."""
        self.assertTrue(issubclass(CampaignRunSubmissionForm, forms.Form))
        self.assertFalse(issubclass(CampaignRunSubmissionForm, forms.ModelForm))


class CampaignRunSubmissionFormObsDateWindowTest(TestCase):
    """260714-ilz: obs_date accepts flexible date/range text, parsed via parse_obs_window()
    into cleaned_data['window_start']/['window_end'] (requirements 1/2/4/5/6).
    """

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='3I/ATLAS')

    def _minimal_data(self, **overrides):
        data = {
            'campaign': self.campaign.pk,
            'contact_person': CONTACT_PERSON,
            'contact_email': CONTACT_EMAIL,
        }
        data.update(overrides)
        return data

    def test_single_date_collapses_to_start_equals_end(self):
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='2027-04-20'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['window_start'], date(2027, 4, 20))
        self.assertEqual(form.cleaned_data['window_end'], date(2027, 4, 20))

    def test_identical_double_hyphen_range_collapses_to_single_night(self):
        """Requirement 4: an explicit start==end range still collapses to a single night."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='2027-04-20 -- 2027-04-20'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['window_start'], date(2027, 4, 20))
        self.assertEqual(form.cleaned_data['window_end'], date(2027, 4, 20))

    def test_identical_to_separated_range_collapses_to_single_night(self):
        """The 'to'-separated equal-endpoint range exercises the second separator path."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='2027-04-20 to 2027-04-20'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['window_start'], date(2027, 4, 20))
        self.assertEqual(form.cleaned_data['window_end'], date(2027, 4, 20))

    def test_genuine_multi_night_range_is_valid(self):
        """Requirement 1: a real multi-night range no longer hard-fails Django date validation."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='2027-04-20 -- 2027-05-11'))
        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data['window_start'], date(2027, 4, 20))
        self.assertEqual(form.cleaned_data['window_end'], date(2027, 5, 11))

    def test_blank_obs_date_is_valid_and_yields_tbd_window(self):
        """Requirement 5: blank obs_date still produces a TBD run, both window fields None."""
        form = CampaignRunSubmissionForm(data=self._minimal_data())
        self.assertTrue(form.is_valid(), form.errors)
        self.assertIsNone(form.cleaned_data['window_start'])
        self.assertIsNone(form.cleaned_data['window_end'])

    def test_unparseable_obs_date_text_is_invalid_with_friendly_error(self):
        """Requirement 2: genuinely unparseable non-blank text errors, never a silent TBD."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='sometime next spring'))
        self.assertFalse(form.is_valid())
        self.assertIn('obs_date', form.errors)
        self.assertTrue(form.errors['obs_date'][0])

    def test_reversed_range_is_invalid_with_friendly_error(self):
        """A reversed range (end < start) falls through to the unparseable-non-blank branch."""
        form = CampaignRunSubmissionForm(data=self._minimal_data(obs_date='2027-05-11 -- 2027-04-20'))
        self.assertFalse(form.is_valid())
        self.assertIn('obs_date', form.errors)


class CampaignGapAnalysisFormStartDateTest(TestCase):
    """FIX-09 (D-09, 41.1-UI-SPEC.md Surface 3): the gap analysis start-date field."""

    START_HELP = 'YYYY-MM-DD. Defaults to today. A past date analyses a window that has already happened.'
    END_HELP = 'YYYY-MM-DD. Defaults to 90 days after the start date; at most 180 days after it.'

    @classmethod
    def setUpTestData(cls) -> None:
        cls.campaign = TargetList.objects.create(name='Didymos')

    def test_unbound_form_prefills_start_with_today_per_request(self):
        """The initial is the module's `_today` seam, looked up each time a form is built (IN-07).

        The initial and the 5-year bound read today through the one function, so patching it moves
        both; the field holds the callable (not a date), so each request shows its own today.
        """
        with mock.patch('solsys_code.campaign_forms._today', return_value=date(2026, 10, 14)):
            form = CampaignGapAnalysisForm(campaign=self.campaign)
            field = form.fields['start_date']
            self.assertTrue(callable(field.initial))
            self.assertEqual(form.get_initial_for_field(field, 'start_date'), date(2026, 10, 14))

    def test_start_date_is_optional_and_accepts_past_and_future_dates(self):
        for value in ('', '2026-07-01', '2030-01-01'):
            with self.subTest(value=value):
                form = CampaignGapAnalysisForm(data={'start_date': value}, campaign=None)
                form.is_valid()
                self.assertNotIn('start_date', form.errors)

    def test_invalid_start_date_gives_the_standard_error(self):
        form = CampaignGapAnalysisForm(data={'start_date': 'not-a-date'}, campaign=None)
        self.assertFalse(form.is_valid())
        self.assertEqual(form.errors['start_date'], ['Enter a valid date.'])

    def test_labels_and_help_texts(self):
        form = CampaignGapAnalysisForm(campaign=self.campaign)
        self.assertEqual(form.fields['start_date'].label, 'Start date (optional)')
        self.assertEqual(form.fields['start_date'].help_text, self.START_HELP)
        self.assertEqual(form.fields['end_date'].label, 'End date (optional)')
        self.assertEqual(form.fields['end_date'].help_text, self.END_HELP)
        self.assertFalse(form.fields['start_date'].required)

    def test_rendered_form_lists_target_site_start_end_in_order_with_help_texts(self):
        with mock.patch('solsys_code.campaign_forms._today', return_value=date(2026, 10, 14)):
            html = render_crispy_form(CampaignGapAnalysisForm(campaign=self.campaign))
        positions = [html.index(f'id="id_{name}"') for name in ('target', 'site', 'start_date', 'end_date')]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[-1], html.index('Update Results'))
        self.assertIn(self.START_HELP, html)
        self.assertIn(self.END_HELP, html)
        self.assertIn('value="2026-10-14"', html)


class CampaignGapAnalysisFormStartDateBoundTest(TestCase):
    """GC-01 (CR-01, WR-02; FIX-09): the start date lies within 5 years of today, both ends included."""

    TODAY = date(2026, 10, 14)
    BOUND_ERROR = 'Choose a start date between 2021-10-14 and 2031-10-14 (within 5 years of today).'

    def _form(self, start_date):
        with mock.patch('solsys_code.campaign_forms._today', return_value=self.TODAY):
            form = CampaignGapAnalysisForm(data={'start_date': start_date}, campaign=None)
            form.is_valid()
        return form

    def test_both_bounds_are_accepted(self):
        for value in ('2021-10-14', '2031-10-14', '2026-10-14'):
            with self.subTest(value=value):
                self.assertNotIn('start_date', self._form(value).errors)

    def test_one_day_outside_either_bound_is_rejected_with_the_range(self):
        for value in ('2021-10-13', '2031-10-15'):
            with self.subTest(value=value):
                self.assertEqual(self._form(value).errors['start_date'], [self.BOUND_ERROR])

    def test_year_9999_is_rejected_before_any_date_arithmetic(self):
        self.assertEqual(self._form('9999-12-01').errors['start_date'], [self.BOUND_ERROR])

    def test_blank_start_is_still_valid(self):
        self.assertNotIn('start_date', self._form('').errors)

    def test_unreadable_start_keeps_the_standard_error(self):
        self.assertEqual(self._form('not-a-date').errors['start_date'], ['Enter a valid date.'])

    def test_shift_years_turns_an_impossible_leap_day_into_28_february(self):
        self.assertEqual(_shift_years(date(2028, 2, 29), 5), date(2033, 2, 28))
        self.assertEqual(_shift_years(date(2028, 2, 29), -5), date(2023, 2, 28))
        self.assertEqual(_shift_years(date(2028, 2, 29), 4), date(2032, 2, 29))
