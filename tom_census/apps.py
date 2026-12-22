from django.apps import AppConfig
from django.core.checks import register
from django.urls import include, path


class TomCensusConfig(AppConfig):
    """Records how many rows a TOM's tables hold and charts their growth."""

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'tom_census'

    def ready(self):
        """Report mistakes in the TOM_CENSUS setting through Django's system checks."""
        from tom_census.config import check_settings

        register(check_settings)

    def include_url_paths(self):
        """TOM Toolkit integration point: add this app's pages to the TOM's URLs."""
        return [path('census/', include('tom_census.urls', namespace='tom_census'))]

    def nav_items(self):
        """TOM Toolkit integration point: add a link to the navbar."""
        return [{'partial': 'tom_census/partials/navbar_link.html', 'context': 'tom_census.config.navbar_context'}]
