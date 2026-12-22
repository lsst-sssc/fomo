"""Metrics counted when a TOM does not choose its own.

Kept free of Django imports so that a settings module can import and extend the list.
"""

DEFAULT_METRICS = [
    {'model': 'tom_targets.BaseTarget', 'label': 'Targets', 'date_field': 'created'},
    {'model': 'tom_targets.TargetList', 'label': 'Target lists', 'date_field': 'created'},
    {'model': 'tom_observations.ObservationRecord', 'label': 'Observation records', 'date_field': 'created'},
    {'model': 'tom_dataproducts.DataProduct', 'label': 'Data products', 'date_field': 'created'},
    {'model': 'tom_dataproducts.PhotometryReducedDatum', 'label': 'Photometry points', 'group_by': 'source_name'},
    {'model': 'tom_dataproducts.SpectroscopyReducedDatum', 'label': 'Spectra', 'group_by': 'source_name'},
    {'model': 'auth.User', 'label': 'Users', 'date_field': 'date_joined'},
]
