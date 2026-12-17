from django.db import migrations

# The starting set of filters. Staff adjust them in the admin afterwards, so a filter that already exists under
# the same name is left alone.
SEED_FILTERS = [
    {
        'name': 'Existing FOMO targets',
        'description': 'Rubin detections of objects that are already targets in FOMO.',
        'known_targets_only': True,
    },
    {
        'name': 'NEOs 50-200 m with small Earth MOID',
        'description': 'Near-Earth objects (q < 1.3 au) 50 to 200 m across, which is H from 21.25 to 24.26 at an '
        'assumed albedo of 0.14, with an Earth MOID below 0.005 au.',
        'constraints': 'q<1.3, 21.25<=H<=24.26, moid<0.005',
    },
    {
        'name': 'Trans-Neptunian objects',
        'description': 'Objects with a semimajor axis beyond Neptune (30.07 au). Limited to asteroids because '
        'long-period comets also have large semimajor axes.',
        'object_type': 'asteroid',
        'constraints': 'a>30.1',
    },
    {
        'name': 'Known comets',
        'description': 'Detections Rubin associated with a known comet. Expect few: alerts associate a detection '
        'only within 1 arcsec of the predicted position, which most comet detections miss.',
        'object_type': 'comet',
    },
]


def seed_filters(apps, schema_editor):
    AlertFilter = apps.get_model('solsys_code', 'AlertFilter')
    for seed in SEED_FILTERS:
        defaults = {key: value for key, value in seed.items() if key != 'name'}
        AlertFilter.objects.get_or_create(name=seed['name'], defaults=defaults)


class Migration(migrations.Migration):
    dependencies = [
        ('solsys_code', '0001_alert_filter'),
    ]

    operations = [
        migrations.RunPython(seed_filters, migrations.RunPython.noop),
    ]
