from django.core.exceptions import ValidationError
from django.db import models
from tom_targets.base_models import BaseTarget
from tom_targets.models import TargetList

from solsys_code import fink_sso_filters

TARGET_LIST_PREFIX = 'Rubin/Fink: '


class AlertFilter(models.Model):
    """A selection of Rubin solar system alerts, defined by staff in the admin.

    An alert matches when it meets every condition the row sets: the object type, whether FOMO already holds the
    object as a target, and the orbital constraints. `solsys_code.fink_sso_filters.filter_matches` does the
    evaluation. The conditions are deliberately limited to a fixed list of fields joined by AND, so that a
    filter is data and never code.
    """

    class ObjectType(models.TextChoices):  # noqa: D106
        ANY = fink_sso_filters.ANY_OBJECT, 'Any object'
        ASTEROID = fink_sso_filters.ASTEROID, 'Asteroids only'
        COMET = fink_sso_filters.COMET, 'Comets only'

    name = models.CharField(max_length=100, unique=True)
    description = models.TextField(blank=True)
    enabled = models.BooleanField(default=True, help_text='Only enabled filters are applied to incoming alerts.')
    object_type = models.CharField(max_length=10, choices=ObjectType.choices, default=ObjectType.ANY)
    known_targets_only = models.BooleanField(
        default=False, help_text='Match only objects that are already targets in FOMO.'
    )
    constraints = models.CharField(
        max_length=500,
        blank=True,
        help_text='Comma-separated orbital constraints, all of which must hold, '
        'e.g. "q<1.3, 21.25<=H<=24.26, moid<0.005". Leave blank for none.',
    )
    target_list = models.OneToOneField(
        TargetList,
        null=True,
        blank=True,
        editable=False,
        on_delete=models.SET_NULL,
        related_name='alert_filter',
        help_text='The target list holding the targets this filter has matched.',
    )
    created = models.DateTimeField(auto_now_add=True)
    modified = models.DateTimeField(auto_now=True)

    class Meta:  # noqa: D106
        ordering = ('name',)

    def __str__(self):
        return self.name

    @property
    def target_list_name(self):
        """The name of this filter's target list, prefixed so that users can see where its targets came from."""
        return f'{TARGET_LIST_PREFIX}{self.name}'

    def get_target_list(self):
        """Return the target list holding this filter's matches, creating it on first use.

        The filter holds a link to its list because TOM does not require list names to be unique, so a list
        cannot be found reliably by name.
        """
        if self.target_list is None:
            self.target_list = TargetList.objects.create(name=self.target_list_name)
            self.save(update_fields=['target_list'])
        return self.target_list

    def save(self, *args, **kwargs):
        """Save the filter and carry a change of its name over to its target list."""
        super().save(*args, **kwargs)
        if self.target_list is not None and self.target_list.name != self.target_list_name:
            self.target_list.name = self.target_list_name
            self.target_list.save()

    def clean(self):
        """Reject constraints that cannot be evaluated, and a filter with no condition at all."""
        try:
            constraints = fink_sso_filters.parse_constraints(self.constraints)
        except ValueError as e:
            raise ValidationError({'constraints': str(e)}) from e
        if not constraints and self.object_type == self.ObjectType.ANY and not self.known_targets_only:
            raise ValidationError('Set at least one condition: a filter with none would match every alert.')


class TargetIngestion(models.Model):
    """One route by which a target reached FOMO.

    A target can have several: an object first added from the MPC may later be matched by a Rubin alert filter.
    There is at most one row per target for each source and survey, and ``created_target`` marks the one that
    brought the target into FOMO, as opposed to finding it already there. Membership of a programme, such as a
    follow-up campaign, is not an origin and belongs in a target list. See
    ``docs/design/target_origin_tracking.rst``.
    """

    class Source(models.TextChoices):  # noqa: D106
        SCOUT = 'Scout', 'JPL Scout'
        MPC = 'MPC', 'Minor Planet Center'
        FINK = 'Fink', 'Fink broker'

    class Survey(models.TextChoices):  # noqa: D106
        RUBIN = 'Rubin', 'Vera C. Rubin Observatory'

    target = models.ForeignKey(BaseTarget, on_delete=models.CASCADE, related_name='ingestions')
    source = models.CharField(max_length=20, choices=Source.choices, help_text='The service the target came through.')
    survey = models.CharField(
        max_length=20, choices=Survey.choices, blank=True, help_text='The survey whose data it was, if any.'
    )
    alert_filter = models.ForeignKey(
        AlertFilter,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name='ingestions',
        help_text='The alert filter that first matched the target through this source.',
    )
    created_target = models.BooleanField(
        default=False, help_text='Whether this ingestion created the target, as opposed to finding it in FOMO.'
    )
    ingested_at = models.DateTimeField(auto_now_add=True)

    class Meta:  # noqa: D106
        ordering = ('ingested_at', 'pk')
        constraints = [
            models.UniqueConstraint(fields=['target', 'source', 'survey'], name='unique_target_source_survey'),
        ]

    def __str__(self):
        return f'{self.target} from {self.origin}'

    @property
    def origin(self):
        """The survey and source as one label, e.g. ``Rubin/Fink``, or the source alone where there is no survey."""
        return f'{self.survey}/{self.source}' if self.survey else self.source
