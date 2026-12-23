from tom_dataservices.dataservices import DataService

FINK_URL = 'https://fink-broker.org/'
FINK_API_URL = 'https://api.lsst.fink-portal.org'


class FinkLSSTDataService(DataService):
    """A service for querying the Fink archive for Rubin photometry."""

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

        return []
