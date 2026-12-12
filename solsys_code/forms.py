from datetime import UTC, datetime, timedelta

from crispy_forms.bootstrap import FormActions
from crispy_forms.helper import FormHelper
from crispy_forms.layout import HTML, Div, Fieldset, Layout, Submit
from django import forms
from django.db.models import Q
from django.urls import reverse
from tom_targets.forms import TargetVisibilityForm

from solsys_code.solsys_code_observatory.models import Observatory
from solsys_code.visibility import LCO_SITES, NO_AIRMASS_LIMIT

# Airmass limit of the non-sidereal Plan panel when the box is left blank
DEFAULT_MAX_AIRMASS = 2.5

# Longest date range the non-sidereal Plan panel accepts, which it samples every 30 minutes. A longer range
# is sampled at an interval that approaches the length of a night's window, and samples from different nights
# then join into windows that do not exist.
MAX_PLAN_RANGE = timedelta(days=7)


class EphemerisForm(forms.Form):
    """
    This form is for requesting an ephemeris of a Target object
    """

    time_text = 'date (and optionally time, all parts are optional) in the format YYYY-MM-DD[THH:MM:SS] or YYYY-MM-DD [HH:MM:SS]'  # noqa: E501

    target_id = forms.IntegerField(required=True, widget=forms.HiddenInput())
    start_date = forms.DateTimeField(required=True, help_text=f'Start {time_text}')
    end_date = forms.DateTimeField(required=True, help_text=f'End {time_text}')
    step = forms.CharField(
        required=False,
        initial='1d',
        help_text="Step size; any combination of number and parseable unit e.g. '1d', '0.5hour', '5m'",
    )
    # Sites with a positive altitude (excludes roving/space observatories) plus the geocentre, whose zero
    # parallax constants convert to a large negative altitude
    site_code = forms.ModelChoiceField(
        Observatory.objects.filter(Q(altitude__gt=0) | Q(obscode='500')).order_by('name'),
        blank=False,
        required=True,
    )
    full_precision = forms.BooleanField(
        required=False, initial=True, help_text='Whether to show the full results precision'
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        dt = datetime.now(UTC)
        start_date = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=20)
        self.fields['start_date'].initial = start_date
        self.fields['end_date'].initial = end_date
        target_id = self.initial.get('target_id')
        self.helper.form_action = reverse('makeephem', kwargs={'pk': target_id})
        cancel_url = reverse('home')
        if target_id:
            cancel_url = reverse('tom_targets:detail', kwargs={'pk': target_id})  # + '?tab=ephemeris'
        self.helper.layout = Layout(
            HTML(
                """
                <p>
                Fill in the form to generate an ephemeris for the object from the selected site.
                </p>
            """
            ),
            'target_id',
            Fieldset(
                'Ephemeris Parameters',
                Div(
                    Div(
                        'start_date',
                        'end_date',
                        css_class='col',
                    ),
                    Div(
                        'site_code',
                        'step',
                        'full_precision',
                        css_class='col',
                    ),
                    css_class='row',
                ),
            ),
            FormActions(
                Submit('confirm', 'Create Ephemeris'),
                HTML(f'<a class="btn btn-outline-primary" href={cancel_url}>Cancel</a>'),
            ),
        )


class NonSiderealVisibilityForm(TargetVisibilityForm):
    """
    TOM's target visibility form (start/end dates and airmass limit) without its sidereal-only check,
    plus a choice of LCO sites to sample.
    """

    airmass = forms.DecimalField(
        required=False,
        min_value=1,
        initial=DEFAULT_MAX_AIRMASS,
        label='Maximum Airmass',
        help_text=f'{NO_AIRMASS_LIMIT} or more means no limit: anything above the horizon.',
    )
    sites = forms.MultipleChoiceField(
        choices=[(sitecode, f'{name} ({sitecode.upper()})') for sitecode, (name, _) in LCO_SITES.items()],
        initial=list(LCO_SITES),
        widget=forms.CheckboxSelectMultiple,
        label='Sites',
    )

    def clean(self):
        """
        Checks the date range only; skips ``TargetVisibilityForm``'s rejection of non-sidereal targets.
        The range can be at most ``MAX_PLAN_RANGE`` long. The same start and end is taken to mean the one day
        from then.
        """
        cleaned_data = forms.Form.clean(self)
        start_time = cleaned_data.get('start_time')
        end_time = cleaned_data.get('end_time')
        if start_time and end_time:
            if end_time < start_time:
                raise forms.ValidationError('Start time must be before end time')
            if end_time - start_time > MAX_PLAN_RANGE:
                raise forms.ValidationError(f'The date range cannot be longer than {MAX_PLAN_RANGE.days} days')
            if end_time == start_time:
                cleaned_data['end_time'] = start_time + timedelta(days=1)
        return cleaned_data
