"""Reads and validates the TOM_CENSUS setting."""

from dataclasses import dataclass, field

from django.apps import apps
from django.conf import settings
from django.core.checks import Error
from django.core.exceptions import FieldDoesNotExist, FieldError, ImproperlyConfigured
from django.db.models import DateField, Model

from tom_census.defaults import DEFAULT_METRICS

METRIC_KEYS = {'model', 'name', 'label', 'filter', 'group_by', 'date_field'}
MAX_NAME_LENGTH = 200


@dataclass(frozen=True)
class Metric:
    """One thing to count: the rows of a model, optionally filtered and split into groups."""

    name: str
    label: str
    model: type[Model]
    filter: dict = field(default_factory=dict)
    group_by: str = ''
    date_field: str = ''

    def queryset(self):
        """Return the rows to count, bypassing any custom manager that hides some of them."""
        return self.model._base_manager.filter(**self.filter).order_by()


def _build_metric(entry):
    unknown = set(entry) - METRIC_KEYS
    if unknown:
        raise ImproperlyConfigured(f'TOM_CENSUS metric {entry} has unknown keys: {", ".join(sorted(unknown))}.')
    try:
        model = apps.get_model(entry['model'])
    except KeyError:
        raise ImproperlyConfigured(f'TOM_CENSUS metric {entry} needs a "model".') from None
    except (LookupError, ValueError) as error:
        raise ImproperlyConfigured(f'TOM_CENSUS metric {entry} names a model that is not installed: {error}') from error

    row_filter = entry.get('filter', {})
    group_by = entry.get('group_by', '')
    date_field = entry.get('date_field', '')
    if row_filter and not entry.get('name'):
        raise ImproperlyConfigured(f'TOM_CENSUS metric {entry} has a "filter", so it also needs a unique "name".')
    name = entry.get('name') or (f'{model._meta.label}:{group_by}' if group_by else model._meta.label)
    if len(name) > MAX_NAME_LENGTH:
        raise ImproperlyConfigured(f'TOM_CENSUS metric name "{name}" is longer than {MAX_NAME_LENGTH} characters.')

    metric = Metric(
        name=name,
        label=entry.get('label') or str(model._meta.verbose_name_plural).capitalize(),
        model=model,
        filter=row_filter,
        group_by=group_by,
        date_field=date_field,
    )
    try:
        rows = metric.queryset()
        if group_by:
            rows.values(group_by)
        if date_field and not isinstance(model._meta.get_field(date_field), DateField):
            raise ImproperlyConfigured(f'TOM_CENSUS metric "{name}": "{date_field}" is not a date field.')
    except (FieldError, FieldDoesNotExist) as error:
        raise ImproperlyConfigured(f'TOM_CENSUS metric "{name}": {error}') from error
    return metric


def get_metrics():
    """Return the configured metrics in order, raising ImproperlyConfigured if any is invalid."""
    entries = getattr(settings, 'TOM_CENSUS', {}).get('METRICS', DEFAULT_METRICS)
    metrics = [_build_metric(entry) for entry in entries]
    names = [metric.name for metric in metrics]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ImproperlyConfigured(f'TOM_CENSUS has more than one metric named: {", ".join(duplicates)}.')
    return metrics


def is_staff_only():
    """Return whether only staff may see the census page."""
    return getattr(settings, 'TOM_CENSUS', {}).get('STAFF_ONLY', True)


def navbar_context(context):
    """Return the context for the navbar link."""
    return {'census_staff_only': is_staff_only()}


def check_settings(app_configs, **kwargs):
    """System check: report an invalid TOM_CENSUS setting."""
    try:
        get_metrics()
    except ImproperlyConfigured as error:
        return [Error(str(error), id='tom_census.E001')]
    return []
