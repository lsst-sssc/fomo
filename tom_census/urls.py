from django.urls import path

from tom_census.views import CensusView

app_name = 'tom_census'

urlpatterns = [
    path('', CensusView.as_view(), name='census'),
]
