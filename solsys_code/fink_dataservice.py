import markdown as md
import requests
from crispy_forms.layout import HTML, Layout
from django import forms
from tom_dataproducts.models import PhotometryReducedDatum
from tom_dataservices.dataservices import DataService
from tom_dataservices.forms import BaseQueryForm
from tom_targets.models import TargetName

from solsys_code.fink_ingest import SOURCE_NAME, store_photometry

FINK_URL = 'https://fink-broker.org/'
FINK_API_URL = 'https://api.lsst.fink-portal.org'
SSO_COLUMNS = ','.join(
    [
        'r:diaSourceId',
        'r:midpointMjdTai',
        'r:psfFlux',
        'r:psfFluxErr',
        'r:band',
        'r:exposureTime',
        'r:snr',
        'r:reliability',
        'r:extendedness',
        'r:trailLength',
        'r:phaseAngle',
        'r:topoRange',
        'r:helioRange',
        'r:ephOffset',
        'r:observation_reason',
    ]
)


class FinkLSSTServiceForm(BaseQueryForm):
    """Class to organise the Query Form for Fink.

    It currently contains forms for
        * ObjectId search

    """

    help_ssosearch = f"""
    The list of arguments for retrieving SSO data can be found at {FINK_API_URL}/api/v1/sso.
    The numbers or designations are taken from the MPC archive.
    When searching for a particular asteroid or comet, it is best to use the IAU number,
    as in 4209 for asteroid "4209 Briggs". You can also try for numbered comet (e.g. 10P),
    or interstellar object (none so far...). If the number does not yet exist, you can search for designation.
    Here are some examples of valid queries:

    * Asteroids by number (default)
      * Asteroids (Main Belt): 4209, 1922
      * Asteroids (Hungarians): 18582, 77799
      * Asteroids (Jupiter Trojans): 4501, 1583
      * Asteroids (Mars Crossers): 302530
    * Asteroids by designation (if number does not exist yet)
      * 2010JO69, 2017AD19, 2012XK111
    * Comets by number (default)
      * 10P, 249P, 124P
    * Comets by designation (if number does no exist yet)
      * C/2020V2, C/2020R2

    Note for designation, you can also use space (2010 JO69 or C/2020 V2).
    """
    objectId = forms.CharField(
        required=False,
        label='Solar System Object designation or number',
        widget=forms.TextInput(attrs={'placeholder': 'enter a valid object designation or number'}),
        help_text=md.markdown(help_ssosearch, extensions=['extra', 'smarty']),
    )

    def get_layout(self):  # noqa: D102
        layout = Layout(
            HTML(f"""
                <p>
                    Please see the <a href="{FINK_API_URL}" target="_blank">Fink API homepage</a>
                    for a detailed description of this broker.
                </p>
            """),
            super().get_layout(),
        )
        return layout

    def simple_fields(self):
        """Return List of fields to be included in the simple form."""
        return ['objectId']


class FinkLSSTDataService(DataService):
    """A service for querying the Fink archive for Rubin photometry."""

    name = SOURCE_NAME
    app_version = '0.0.1'
    info_url = FINK_URL
    base_url = FINK_API_URL + '/api/v1/sso'

    @classmethod
    def get_form_class(cls):
        """
        Points to the form class.
        """
        return FinkLSSTServiceForm

    def build_query_parameters_from_target(self, target):
        """Build query parameters for a given target.

        Args:
            target (Target): The target to build query parameters for.
        """

        if target.name.isdigit() is False:
            # Fink can resolve a provisional designation, but not a bare number
            object_desig = target.name
        else:
            # If the target is a numbered asteroid, we need to find its provisional designation
            # because Fink's name resolver refuses a bare number such as 8567.
            object_desig = next((name for name in target.names if not name.isdigit()), None)
            if object_desig is None:
                return {}

        query_parameters = {'n_or_d': object_desig}
        return query_parameters

    def query_service(self, parameters, **kwargs):
        """Query the Fink archive for Rubin photometry.

        Args:
            parameters (dict): The query parameters to use.
            **kwargs: Additional keyword arguments for the query.
        """

        if not parameters:
            return []

        payload = {**parameters, 'output-format': 'json', 'columns': SSO_COLUMNS}
        try:
            response = requests.post(self.base_url, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f'Error querying Fink service: {e}')
            return []

    def create_reduced_datums_from_query(self, target, data, data_type='photometry', **kwargs):
        """
        Create PhotometryReducedDatums from each row of the `data` for `target`

        Parameters
        ----------
        target : BaseTarget
            Target to create the reduced datums for
        data : list of dict's
            data returned from the query_service method, each dict is a row of data
        data_type : str | None, optional
            type of datum to create, by default "photometry"
        **kwargs: dict
            Additional keyword arguments for the query.

        Returns
        -------
        List
            A list of PhotometryReducedDatum objects created for the target from the data
            returned by the query_service method.
        """
        reduced_datums = []
        for row in data:
            # Repack the row into an alert-like structure so that store_photometry can be used to
            # create the reduced datum
            alert = {'diaSource': {}, 'diaSourceId': None, 'ssSource': {}}
            for k, v in row.items():
                new_key = k[2:]
                if new_key == 'diaSourceId':
                    alert[new_key] = v
                elif new_key in ['phaseAngle', 'topoRange', 'helioRange', 'ephOffset']:
                    alert['ssSource'][new_key] = v
                else:
                    alert['diaSource'][new_key] = v
            # Test if we already have a reduced datum with the same diaSourceId for this target
            if not PhotometryReducedDatum.objects.filter(
                target=target, source_name=SOURCE_NAME, source_location=str(alert['diaSourceId'])
            ).exists():
                reduced_datum = store_photometry(target, alert)
                if reduced_datum is not None:
                    reduced_datums.append(reduced_datum)
        return reduced_datums

    def query_photometry(self, query_parameters, **kwargs):
        """
        Query photometry data from the Fink service.

        Parameters
        ----------
        query_parameters : dict
            The query parameters to use for the query.
        **kwargs: dict
            Additional keyword arguments for the query.
        """
        created_datums = []
        data = self.query_service(query_parameters, **kwargs)
        if data:
            target = TargetName.objects.get(name=query_parameters['n_or_d']).target
            created_datums = self.create_reduced_datums_from_query(target, data, **kwargs)
        return created_datums
