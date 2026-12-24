import datetime
import logging
import re
import textwrap

import markdown as md
import requests
from astropy.time import Time
from crispy_forms.layout import HTML, Layout
from django import forms
from django.utils.html import escape
from tom_dataproducts.models import PhotometryReducedDatum
from tom_dataservices.dataservices import DataService, QueryServiceError
from tom_dataservices.forms import BaseQueryForm

from solsys_code.fink_ingest import SOURCE_NAME, store_photometry

logger = logging.getLogger(__name__)

FINK_URL = 'https://fink-broker.org/'
FINK_API_URL = 'https://api.lsst.fink-portal.org'
MPC_IDENTIFIER_URL = 'https://data.minorplanetcenter.net/api/query-identifier'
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

    It asks for one solar system object, by number, name or designation.
    """

    help_ssosearch = """
    Enter an asteroid or comet by number, name or designation. The Minor Planet Center is asked for its
    provisional designation, which is what Fink's archive is searched by. For example:

    * By number: 8567 or (8567)
    * By name: Didymos
    * By designation: 1996 HW1

    A name shared by several objects is refused, with a list to choose from. Fink cannot look up many comets yet.
    """
    objectId = forms.CharField(
        required=False,
        label='Solar System Object number, name or designation',
        widget=forms.TextInput(attrs={'placeholder': 'e.g. 8567, Didymos or 1996 HW1'}),
        help_text=md.markdown(textwrap.dedent(help_ssosearch), extensions=['extra', 'smarty']),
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


def fink_name(entered):
    """Return a name Fink's archive can be searched by, for an object entered by number, name or designation.

    Fink does not take numbers, so the Minor Planet Center is asked for the provisional designation.

    Raises
    ------
    QueryServiceError
        If the MPC does not know the object or knows several by that name, or if it does not answer and what was
        entered is a number. The results page shows the message as HTML, so everything put into it is escaped.
    """
    try:
        response = requests.get(MPC_IDENTIFIER_URL, json={'ids': [entered]}, timeout=30)
        response.raise_for_status()
        found = response.json()[entered]
    except (requests.RequestException, KeyError) as e:
        logger.warning('The MPC could not be asked for the designation of %s: %s', entered, e)
        if entered.strip('()').isdigit():
            raise QueryServiceError(
                f'The Minor Planet Center could not be asked for the designation of {escape(entered)}. '
                'Enter its provisional designation instead, or try again later.'
            ) from e
        return entered

    if not found['found']:
        raise QueryServiceError(f'The Minor Planet Center does not know of "{escape(entered)}".')
    if found['disambiguation_list']:
        choices = [
            f'{number} ({designation})' if number and designation else number or designation
            for number, designation in (
                (choice['permid'], choice['unpacked_primary_provisional_designation'])
                for choice in found['disambiguation_list'][:10]
            )
        ]
        more = ' and others' if len(found['disambiguation_list']) > len(choices) else ''
        raise QueryServiceError(
            f'"{escape(entered)}" is the name of several objects. Enter the number or designation of one of them: '
            f'{escape(", ".join(choices))}{more}.'
        )
    designation = found['unpacked_primary_provisional_designation']
    # Fink refuses the designations given to objects found before 1925, such as A898 PA for Eros
    if not designation or re.match(r'A\d', designation):
        return found['name'] or designation or entered
    return designation


def _utc_minute(mjd_tai):
    """Format an MJD on the TAI scale as a UTC date and time, to the minute."""
    return Time(mjd_tai, format='mjd', scale='tai').utc.to_datetime(timezone=datetime.UTC).strftime('%Y-%m-%d %H:%M')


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

    def build_query_parameters(self, parameters, **kwargs):
        """Build query parameters from what was entered in the form.

        Args:
            parameters (dict): The form's cleaned data.
            **kwargs: Additional keyword arguments, which are not used.
        """
        entered = parameters['objectId'].strip()
        if not entered:
            raise QueryServiceError('Enter the number, name or designation of an object.')
        return {'n_or_d': fink_name(entered)}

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
            raise requests.HTTPError(f'Error connecting to Fink service: {e}') from e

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

        return self.query_service(query_parameters, **kwargs)

    def query_targets(self, query_parameters, **kwargs):
        """
        Summarise an object's detections for the results page, where each key is a column.

        Parameters
        ----------
        query_parameters : dict
            The query parameters to use for the query.
        **kwargs: dict
            Additional keyword arguments for the query.

        Returns
        -------
        List
            One dict for the object, or none if the archive has no detections of it.
        """
        rows = self.query_service(query_parameters, **kwargs)
        if not rows:
            return []
        times = [row['r:midpointMjdTai'] for row in rows]
        return [
            {
                'name': rows[0]['f:sso_name'],
                'detections': len(rows),
                'bands': ', '.join(sorted({row['r:band'] for row in rows}, key='ugrizy'.index)),
                'first_detection': _utc_minute(min(times)),
                'last_detection': _utc_minute(max(times)),
            }
        ]
