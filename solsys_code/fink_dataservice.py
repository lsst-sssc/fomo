import requests
from tom_dataservices.dataservices import DataService

from solsys_code.fink_ingest import SOURCE_NAME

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


class FinkLSSTDataService(DataService):
    """A service for querying the Fink archive for Rubin photometry."""

    name = SOURCE_NAME
    app_version = '0.0.1'
    info_url = FINK_URL
    base_url = FINK_API_URL + '/api/v1/sso'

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

        parameters['output-format'] = 'json'
        parameters['columns'] = SSO_COLUMNS

        response = requests.post(self.base_url, json=parameters, timeout=10, **kwargs)
        response.raise_for_status()
        return response.json()
