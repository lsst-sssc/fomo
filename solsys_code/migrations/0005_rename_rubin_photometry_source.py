from django.db import migrations

OLD, NEW = 'Fink', 'Fink/LSST'


def rename(apps, old, new):
    # Only the Rubin points: a ZTF point that tom_fink's data service stored under 'Fink' keeps its name
    PhotometryReducedDatum = apps.get_model('tom_dataproducts', 'PhotometryReducedDatum')
    PhotometryReducedDatum.objects.filter(source_name=old, telescope='Rubin').update(source_name=new)


class Migration(migrations.Migration):
    dependencies = [
        ('solsys_code', '0004_alert_filter_observation_reason'),
        ('tom_dataproducts', '0021_remove_spectroscopyreduceddatum_unique_spectroscopy_and_more'),
    ]

    operations = [
        migrations.RunPython(
            lambda apps, schema_editor: rename(apps, OLD, NEW),
            lambda apps, schema_editor: rename(apps, NEW, OLD),
        ),
    ]
