Fink Solar System Object Support
================================

This document records research into what solar system object (SSO) support is
available to FOMO from the Fink broker's Rubin/LSST alert processing, how it
compares to the JPL SBDB and MPC Explorer ingestion FOMO already has, and what
FOMO needs to do to use Fink as a Rubin alert broker source.

Findings reflect the Fink repositories' ``main`` branches, the Fink/LSST
documentation and the live Fink/LSST REST API as of 2026-12-16.  An earlier
version of this document recorded the state as of 2026-07-25; the differences
are listed under `Changes since July 2026`_.

Summary
-------

Fink now provides Rubin SSO data through three routes: a real-time Kafka topic
of every alert Rubin associated with a known object
(``fink_is_solar_system_lsst``), a REST API giving per-object Rubin detections
by name, number or designation, and a monthly table of phase curve fits (the
SSOFT).  Rubin alerts are flowing, with tens of thousands of SSO alerts on a
full night.

Two limits remain.  Fink applies no SSO-specific selection, so the Kafka topic
is the whole known-object stream and any filtering on orbit or object list is
the consumer's job.  And the ``tom_fink`` package has not followed: its data
service is ZTF-only and its alert stream class cannot run against the
``fink-client`` version it requires.

The recommendation is to keep JPL SBDB and MPC Explorer as the target selection
layer and add Fink as an *enrichment* source for targets FOMO already has,
starting with the REST API, which needs no credentials and no Kafka consumer.
The Kafka topic is the follow-up step once real-time latency matters.

Changes since July 2026
-----------------------

* A Rubin SSO livestream filter shipped (``filter_is_solar_system``, fink-filters
  PR #413, 2026-09-10).  The July version reported none existed.
* A filter for *unknown* moving object candidates shipped
  (``filter_fink_fat_sso_candidate``, PR #424, 2026-11-16), feeding the Fink
  Asteroid Tracker, which had its 1.0.0 release on 2026-11-24.
* A ``filter_faint_trails`` filter was added (2026-08-07) and tightened with a
  continuity check (2026-11-30).
* The SSOFT was ported to Rubin (fink-science PR #720, fink-broker PR #1226),
  with ``/api/v1/ssoft`` and ``/api/v1/ssobulk`` endpoints on the Fink/LSST API.
* The upgrade blocker is gone: FOMO moved off the ``tomtoolkit==3.0.0a9`` pin
  and now runs ``tom_fink`` 2.0.1.
* ``tom_fink`` itself has had no release and no functional commit since
  2026-07-16.
* The July claim that a Rubin SSO stream would need "configuration changes
  only" in ``ALERT_STREAMS`` was wrong; see `Alert stream`_.

Package Landscape
-----------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 20 30

   * - Package
     - FOMO pin
     - Installed
     - Latest
   * - ``tomtoolkit``
     - ``>=3.2.2``
     - 3.2.2
     - 3.2.2 (2026-12-15)
   * - ``tom_alertstreams``
     - ``>=1.3.0``
     - 1.3.0
     - 1.3.0 (2026-07-16)
   * - ``tom_fink``
     - ``>=2.0.1``
     - 2.0.1
     - 2.0.1 (2026-07-16)
   * - ``fink-client``
     - none (``>=11,<12`` via ``tom_fink``)
     - 11.0
     - 12.3.0 (2026-10)

Fink has **not** moved into ``tom_alertstreams``; it remains its own
``tom_fink`` package.

.. warning::

   The ``tom_alertstreams[fink]`` extra still pins ``fink-client>=8.8,<9`` while
   ``tom_fink`` 2.x requires ``>=11,<12``.  These are unresolvable together.
   Take the Fink client from ``tom_fink`` only; never install the ``fink``
   extra.

``fink-client`` 12 redesigned the command line around ``finkctl`` and the
Fink/LSST livestream documentation is now written for it, with the version 11
commands shown alongside.  ``tom_fink`` caps the client below 12, so FOMO stays
on 11 until that cap moves.

State of tom_fink
-----------------

Data service
^^^^^^^^^^^^

``tom_fink.fink.FinkDataService``, which FOMO registers through
``SolsysCodeConfig.data_services()``, is ZTF-only:

* ``FINK_API_URL`` is hardcoded to ``https://api.ztf.fink-portal.org``.
* The SSO search form field and query branch are commented out ("Disabled until
  future updates").
* Target matching looks for a name or alias starting with ``ZTF``.

The open upstream issues are `tom_fink #113`_ (handle SSO queries) and #103
(update for multi-survey).  #113 was moved to the backlog in favour of ALeRCE
support; its last activity was 2026-10-14.

Alert stream
^^^^^^^^^^^^

``tom_fink.alertstream.FinkAlertStream``, which FOMO configures in
``ALERT_STREAMS``, does not work for Rubin and cannot currently start at all:

* ``listen()`` calls ``AlertConsumer([self.topic], myconfig, schema_path=None)``.
  Since ``fink-client`` 10 the constructor requires a positional ``survey``
  argument (``'ztf'`` or ``'lsst'``), so with the installed 11.0 the call raises
  ``TypeError`` before any polling.  This was checked by binding the call
  against the installed signature, not by running ``readstreams``.  The same
  line is on ``tom_fink`` ``main``.
* The default handler ``alert_logger`` reads ``alert['objectId']`` and
  ``alert['candidate']``, which are ZTF fields, and saves a ``SIDEREAL`` target.

FOMO therefore needs its own stream class and handler for Rubin SSO alerts, or
an upstream fix to ``tom_fink``.

SSO Support in Fink's Rubin Processing
--------------------------------------

Rubin changed the alert data model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Under ZTF, all alerts shared one schema and moving objects were separated by
post-hoc cuts.  LSST performs MPC association (1 arcsec matching radius)
*before* the alert is sent, so packet contents differ by type:

* Non-SSO alerts carry ``diaObject``.
* SSO alerts carry ``mpc_orbit`` and ``ssSource``.
* ``ssSource`` includes ``diaDistanceRank``, ranking each source by closeness to
  the predicted SSO position, for crowded matches.

The identifier of interest is ``ssObjectId``, not ``diaObject``.

Science modules
^^^^^^^^^^^^^^^

``fink_science/rubin/`` now contains ``ssoft`` alongside ad_features, cats,
hostless_detection, orphans, random_forest_snia, slsn, snn and xmatch.  The
``asteroids`` module (the ZTF ``roid`` classifier) still exists only under
``ztf/``; Rubin's own MPC association takes its place.

Livestream filters
^^^^^^^^^^^^^^^^^^

``fink_filters/rubin/livestream/`` has grown from nine filters to seventeen.
Three are relevant to solar system work:

.. list-table::
   :header-rows: 1
   :widths: 28 47 25

   * - Filter
     - Selects
     - Access
   * - ``filter_is_solar_system``
     - Alerts with a known MPC counterpart at the time of emission by Rubin.
       A bare passthrough of ``is_sso``; no cuts on orbit, brightness or
       morphology.
     - Kafka only
   * - ``filter_fink_fat_sso_candidate``
     - New single detections with no history that are *not* ``is_sso``, not a
       Gaia or VSX star, and unknown to SIMBAD.  Input to Fink-FAT linking.
     - Kafka only
   * - ``filter_faint_trails``
     - Trails longer than 2 arcsec at magnitude 18--21 with an elongated and
       continuous shape, good quality flags, and no cosmic ray flag.
     - Kafka and REST (``/api/v1/tags``)

"Kafka only" means the filter is declared with ``HBASE_SUPPORT = False`` and is
reported with ``API support: False`` by ``/api/v1/tags``.  For
``filter_is_solar_system`` this is deliberate: the SSO share of the stream is
too large for a per-filter table, and SSO data has its own tables behind
``/api/v1/sso``.

The Kafka topic for ``filter_is_solar_system`` is ``fink_is_solar_system_lsst``
(confirmed by Julien Peloton in `tom_fink #113`_).  Other topics follow the
``fink_<tag>_lsst`` pattern; confirm exact names against the
`Fink/LSST schema page <https://lsst.fink-portal.org/schemas>`_ before wiring
them into settings.

Seven of the other fourteen filters take ``is_sso`` as an input.  In July those
that did used it as a veto, to exclude solar system objects as contamination.

What ``is_sso`` means
^^^^^^^^^^^^^^^^^^^^^

In ``fink_broker/rubin/science.py``:

.. code-block:: python

    df = df.withColumn("is_sso", df["ssSource"].isNotNull())

``is_sso`` is **not** a classifier or a Fink prediction.  It is simply "Rubin
attached an ``ssSource`` block", i.e. Rubin's own MPC pre-association succeeded.

Consequently every object in ``fink_is_solar_system_lsst`` and behind
``/api/v1/sso`` is already in the MPC catalog.  The only Fink route towards
objects MPC and JPL do not know is ``filter_fink_fat_sso_candidate``, and that
emits unlinked single detections, not tracklets or orbits.

Alert volume
^^^^^^^^^^^^

From ``/api/v1/statistics``:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Night
     - Alerts
     - Of which ``is_sso``
   * - 2026-11-12
     - 235,039
     - 68,919
   * - 2026-12-08
     - 247,454
     - 49,163
   * - 2026-12-15
     - 196,522
     - 55,942

Many nights are far smaller, and there are gaps of several nights.  A consumer
of ``fink_is_solar_system_lsst`` should expect tens of thousands of alerts on a
full night and must discard nearly all of them to follow a short target list.

Whether the Kafka topic itself is populated was not verified: this needs Fink
credentials, which were not available when this was written.  In October the
topic was reported empty pending Rubin's restart.

Access Routes
-------------

REST API
^^^^^^^^

``https://api.lsst.fink-portal.org`` needs no account.  The SSO endpoints are:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Endpoint
     - Provides
   * - ``/api/v1/sso``
     - All Rubin detections of one or more objects, by name, IAU number, or
       provisional designation (packed form allowed).  Names are resolved with
       SsODNet quaero.  ``withEphem`` attaches Miriade ephemerides.  Output as
       json, csv, parquet or votable.
   * - ``/api/v1/ssobulk``
     - Every SSO lightcurve in one parquet file, or one object's with
       ``sso_name``.  Rebuilt monthly; data from 2026-04-01.
   * - ``/api/v1/ssoft``
     - The Solar System Object Fink Table: per-object statistics and phase
       curve fits.  ``flavor`` selects ``HG`` (default) or ``HG1G2``.  Rebuilt
       monthly and versioned as ``YYYY.MM`` from 2026.08; data from 2026-04-04.
   * - ``/api/v1/cutouts``
     - Image stamps by ``diaSourceId``.

Points that matter for ingestion into FOMO:

* ``/api/v1/sso`` returns LSST fields prefixed ``r:``, including ``psfFlux``
  and ``psfFluxErr`` in nJy, ``midpointMjdTai`` in TAI, ``band``, ``ra``,
  ``dec``, ``designation``, ``extendedness``, the predicted position and
  magnitude (``ephRa``, ``ephDec``, ``ephVmag``) and offsets from it, plus
  Fink's resolved ``f:sso_name``.  Storing photometry needs an nJy to magnitude
  conversion and a TAI to UTC conversion.
* ``/api/v1/sso`` is updated more often than the monthly tables: objects whose
  SSOFT entry stops at 2026-11-30 returned detections up to 2026-12-02.
  Whether last night's detections are available the next day was not
  established.
* The API is not meant for mass download.  Request only the columns needed, and
  use ``/api/v1/ssobulk`` or Data Transfer for large object lists.
* The SSOFT is still thin.  The 2026.12 version has 79,027 objects with a
  median of 8 observations, and only 2,411 have 20 or more.  Fink's own
  documentation warns that even HG fits are poor while phase coverage is small.

Kafka livestream
^^^^^^^^^^^^^^^^

One filter is one topic.  Alerts stay in the queue for a limited number of days
(the livestream documentation quotes both four and seven), so a consumer that
is down for longer loses data.  Registration with Fink is required.

Data Transfer
^^^^^^^^^^^^^

The batch service described in July is still available: select nights, apply a
block such as ``b_is_solar_system``, choose fields, and stream the result out.
It remains the right tool for bulk historical pulls.

Comparison with Existing JPL SBDB and MPC Explorer Ingestion
------------------------------------------------------------

The sources answer different questions and are complementary rather than
competing.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * -
     - JPL SBDB / MPC Explorer
     - Fink (Rubin)
   * - Nature
     - Orbit catalog
     - Per-epoch Rubin measurements
   * - Answers
     - "Which objects satisfy ``e>=1.2, q<1.3``?"
     - "What did Rubin detect, when, and how bright?"
   * - Provides
     - Elements, H/G, orbit class
     - ``diaSource`` photometry, ``ssSource`` geometry, ``mpc_orbit``, HG fits
   * - Discovery
     - Yes, authoritative
     - Known objects only, apart from unlinked Fink-FAT candidates
   * - Latency
     - On demand
     - Real time over Kafka; on demand over REST; monthly for SSOFT
   * - Role in FOMO
     - Target selection (``fetch_jplsbdb_objects``)
     - Enrichment of existing targets

Arguments for adding Fink
^^^^^^^^^^^^^^^^^^^^^^^^^

* **Rubin photometry.**  Neither SBDB nor MPC Explorer provides a Rubin
  lightcurve.  This would allow validating ``add_magnitude`` in
  ``ephem_utils.py`` against measured magnitudes rather than assumed H/G values.
* **Observed rather than predicted brightness.**  Knowing an object was actually
  detected at a given magnitude is a far stronger follow-up trigger than a
  predicted magnitude.
* **Activity indicators.**  ``extendedness`` and the offset from the predicted
  position come with every detection, although Fink cautions that
  ``extendedness`` is not yet reliable while templates are still being built.
* **Low cost of entry.**  The REST route needs no credentials and no new
  dependency.

Arguments against
^^^^^^^^^^^^^^^^^

* ``mpc_orbit`` is MPC's orbit, so there is no independent orbital information;
  JPL's own fits are arguably better and FOMO already retrieves them.
* No server-side SSO selection.  Per Julien Peloton (October 2026), reliable SSO
  filters on the alert stream are difficult in early operations: data is noisier
  than expected, lightcurves and arcs are short, and only HG phase fits are
  usable.
* ``tom_fink`` provides none of this, so the integration code is FOMO's to
  write and maintain.

Recommended Path
----------------

Roughly in order of increasing effort:

#. **REST enrichment of existing targets.**  A FOMO data service or management
   command, in the style of ``fetch_jplsbdb_objects``, that queries
   ``/api/v1/sso`` by designation for targets FOMO already holds and stores the
   detections as ``PhotometryReducedDatum``.  This is the shortest route to one
   working Rubin broker source.
#. **A FOMO alert stream for** ``fink_is_solar_system_lsst``.  A stream class
   that passes ``survey='lsst'`` to ``AlertConsumer`` and a handler that matches
   the alert's designation against existing targets and discards the rest.
   Needs Fink registration and credentials in the environment.
#. **Upstream the fixes.**  The ``survey`` argument, a multi-survey API URL, and
   the SSO query are all general ``tom_fink`` problems (#103, #113) and are
   better fixed there than carried in FOMO.
#. **Evaluate the candidate topics.**  ``filter_faint_trails`` and
   ``filter_fink_fat_sso_candidate`` are the only Fink products that could
   surface something not already in FOMO.  Both need a look at real alerts
   before deciding whether they are useful or mostly artefacts.
#. **Ask for, or contribute, a refined SSO filter.**  For example known objects
   above an ``extendedness`` threshold, or restricted by orbit class.  Fink has
   said it welcomes feedback but considers this premature.

ALeRCE is the parallel Rubin broker route, through the TAP-based LSST and solar
system support proposed for ``tom_base``.  The two are not exclusive.

References
----------

* `Fink/LSST: search by Solar System object name <https://doc.lsst.fink-broker.org/services/api/solar_system/>`_
  — ``/api/v1/sso``, ``/api/v1/ssobulk`` and ``/api/v1/ssoft``.
* `Fink/LSST REST API <https://api.lsst.fink-portal.org>`_
* `Fink/LSST livestream service <https://doc.lsst.fink-broker.org/services/livestream/>`_
* `Migration from ZTF to LSST <https://doc.lsst.fink-broker.org/data/ztf_to_lsst/>`_
* `Fink/LSST science roadmap <https://doc.lsst.fink-broker.org/broker/roadmap/>`_
* `tom_fink #113`_ — Fink: handle SSO queries.
* `fink-filters PR #413 <https://github.com/astrolabsoftware/fink-filters/pull/413>`_
  — Rubin SSO filter.
* `fink-filters PR #424 <https://github.com/astrolabsoftware/fink-filters/pull/424>`_
  — Fink-FAT SSO candidate filter.
* `Fink-FAT <https://github.com/FusRoman/fink-fat>`_
* `astrolabsoftware/fink-filters <https://github.com/astrolabsoftware/fink-filters>`_
* `astrolabsoftware/fink-science <https://github.com/astrolabsoftware/fink-science>`_
* `astrolabsoftware/fink-broker <https://github.com/astrolabsoftware/fink-broker>`_
* `Using brokers to get solar system object alerts <https://community.lsst.org/t/using-brokers-to-get-solar-system-object-alerts/11628>`_
  — Rubin community forum, February 2026.
* `Are comets in the alert stream? <https://community.lsst.org/t/are-comets-in-the-alert-stream/11791>`_
* `How can I reliably check Rubin moving candidates against MPC via API? <https://community.lsst.org/t/how-can-i-reliably-check-rubin-moving-candidates-against-mpc-via-api/11943>`_
* `Enabling discoveries of Solar System objects in large alert data streams <https://arxiv.org/html/2305.01123>`_

.. _tom_fink #113: https://github.com/TOMToolkit/tom_fink/issues/113
