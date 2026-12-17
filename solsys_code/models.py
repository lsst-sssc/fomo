from django.core.exceptions import ValidationError
from django.db import models

from solsys_code import fink_sso_filters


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
    created = models.DateTimeField(auto_now_add=True)
    modified = models.DateTimeField(auto_now=True)

    class Meta:  # noqa: D106
        ordering = ('name',)

    def __str__(self):
        return self.name

    def clean(self):
        """Reject constraints that cannot be evaluated, and a filter with no condition at all."""
        try:
            constraints = fink_sso_filters.parse_constraints(self.constraints)
        except ValueError as e:
            raise ValidationError({'constraints': str(e)}) from e
        if not constraints and self.object_type == self.ObjectType.ANY and not self.known_targets_only:
            raise ValidationError('Set at least one condition: a filter with none would match every alert.')
