Tracking the growth of a TOM's tables
=====================================

``tom_census`` records how many rows chosen tables hold each day, and shows the totals, recent changes and
graphs on a **Census** page linked from the navbar. It works with any TOM Toolkit site and does not depend on
the rest of FOMO.

Setting it up
-------------

#. Add ``'tom_census'`` to ``INSTALLED_APPS``. FOMO already has this.
#. Create its table and take the first census:

   .. code-block:: bash

      python manage.py migrate tom_census
      python manage.py take_census --backfill

#. Take a census every day from cron, using the full paths of the virtual environment and checkout:

   .. code-block:: text

      CRON_TZ=UTC
      52 23 * * * /path/to/venv/bin/python /path/to/fomo/manage.py take_census

   A day's count is whatever the tables held when the command last ran that day, so run it shortly before
   midnight in the site's ``TIME_ZONE`` (UTC for FOMO). cron otherwise uses the host's time zone, in which 23:52
   may be many hours from the end of the site's day. ``CRON_TZ`` applies to every line below it, so put these
   lines at the end of the crontab. Not every cron supports it: check ``man 5 crontab``, and if yours does not,
   convert the time to the host's time zone.

   Running the command again on the same day updates that day's counts. The page shows a warning if there was no
   census today or yesterday.

``--backfill`` also works out counts for days before the first census, for metrics that have a ``date_field``.
Rows that have since been deleted, or that have no date, cannot be included, and the page says which counts were
worked out this way. Other tables have history only from their first census.

Choosing what to count
----------------------

Without a ``TOM_CENSUS`` setting, the metrics in ``tom_census/defaults.py`` are counted. To choose others:

.. code-block:: python

   from tom_census.defaults import DEFAULT_METRICS

   TOM_CENSUS = {
       'METRICS': [
           *DEFAULT_METRICS,
           {'model': 'tom_jpl.ScoutDetail', 'label': 'Scout candidates'},
           {
               'name': 'rubin_bands',
               'label': 'Rubin photometry',
               'model': 'tom_dataproducts.PhotometryReducedDatum',
               'filter': {'source_name': 'Fink/LSST'},
               'group_by': 'bandpass',
           },
           {
               'name': 'comets',
               'label': 'Comets',
               'model': 'tom_targets.BaseTarget',
               'filter': {'scheme': 'MPC_COMET'},
               'date_field': 'created',
           },
       ],
       'STAFF_ONLY': True,
   }

The defaults already count photometry by ``source_name``. The ``rubin_bands`` entry adds a count of the Rubin points
from Fink by ``bandpass``. Its ``filter`` matters: surveys share band names, so grouping all photometry by ``bandpass``
would add, for example, ZTF's *g* points from ALeRCE to Rubin's. The same model can be counted in several ways like
this, as long as each has a different ``group_by`` or its own ``name``.

``model``
   The model to count, as ``app_label.ModelName``. Required.
``label``
   The name shown on the page. Defaults to the model's plural name.
``filter``
   Conditions the rows must meet, as Django ``filter()`` arguments. Needs a ``name``.
``group_by``
   A field whose values are counted separately, e.g. ``source_name``. The page shows the seven largest groups and
   adds the others together.
``date_field``
   The date each row was created, used only by ``--backfill``. Do not use a date with another meaning, such as the
   time of an observation.
``name``
   Identifies the stored counts. Defaults to the model, with ``group_by`` if there is one. Changing it starts a
   new history.

``STAFF_ONLY`` is ``True`` unless set otherwise, because even total counts can reveal that proprietary data exists.
Mistakes in the setting are reported by ``python manage.py check``.
