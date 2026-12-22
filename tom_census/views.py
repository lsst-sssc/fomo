from datetime import timedelta

from django.contrib.auth.mixins import UserPassesTestMixin
from django.utils import timezone
from django.views.generic import TemplateView

from tom_census.config import get_metrics, is_staff_only
from tom_census.history import CHANGE_DAYS, get_history


class CensusView(UserPassesTestMixin, TemplateView):
    """Show how many rows each metric has now, how that has changed, and a graph of its growth."""

    template_name = 'tom_census/census.html'

    def test_func(self):
        """Allow staff only, unless the TOM has opened the page to everyone."""
        return self.request.user.is_staff or not is_staff_only()

    def get_context_data(self, **kwargs):
        """Add each metric's history."""
        context = super().get_context_data(**kwargs)
        histories = [get_history(metric) for metric in get_metrics()]
        last_date = max((history.last_date for history in histories if history.dates), default=None)
        context['histories'] = histories
        context['change_days'] = CHANGE_DAYS
        context['last_date'] = last_date
        context['is_stale'] = last_date is not None and last_date < timezone.localdate() - timedelta(days=1)
        return context
