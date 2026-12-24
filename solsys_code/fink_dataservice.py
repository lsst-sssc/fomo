import requests
from tom_dataproducts.models import PhotometryReducedDatum
from tom_dataservices.dataservices import DataService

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

        payload = {**parameters, 'output-format': 'json', 'columns': SSO_COLUMNS}
        response = requests.post(self.base_url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()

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
                reduced_datums.append(store_photometry(target, alert))
        return reduced_datums
