from django.db import migrations

BLANKET_FILTER = 'Existing FOMO targets'


def drop_blanket_filter(apps, schema_editor):
    """Retire the filters that matched any object FOMO holds, ahead of the field they relied on being removed.

    That an object is in FOMO is no longer a reason to collect its detections; a filter now names a list of
    targets to watch. The seeded filter is deleted. Any other filter that used the condition is switched off, not
    left to run without it, since without it the filter would match far more than it was written for.
    """
    AlertFilter = apps.get_model('solsys_code', 'AlertFilter')
    AlertFilter.objects.filter(name=BLANKET_FILTER, known_targets_only=True).delete()
    for alert_filter in AlertFilter.objects.filter(known_targets_only=True):
        alert_filter.enabled = False
        alert_filter.description = (
            'Switched off: this filter matched only objects already in FOMO, a condition that no longer exists. '
            'Give it a watch list before switching it back on. ' + alert_filter.description
        ).strip()
        alert_filter.save()


class Migration(migrations.Migration):
    dependencies = [
        ('solsys_code', '0003_target_ingestion'),
    ]

    operations = [
        migrations.RunPython(drop_blanket_filter, migrations.RunPython.noop),
    ]
