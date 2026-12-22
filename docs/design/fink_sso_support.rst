Fink Solar System Object Support
================================

This document records research into what solar system object (SSO) support is
available to FOMO from the Fink broker's Rubin/LSST alert processing, how it
compares to the JPL SBDB and MPC Explorer ingestion FOMO already has, and what
FOMO needs to do to use Fink as a Rubin alert broker source.

Findings reflect the Fink repositories' ``main`` branches, the Fink/LSST
documentation, and the live Fink/LSST REST API and Kafka cluster as of
2026-12-16.  An earlier
version of this document recorded the state as of 2026-07-25; the differences
are listed under `Changes since July 2026`_.

Summary
-------

Fink now provides Rubin SSO data through three routes: a real-time Kafka topic
of every alert Rubin associated with a known object
(``fink_is_solar_system_lsst``), a REST API giving per-object Rubin detections
by name, number or designation, and a monthly table of phase curve fits (the
SSOFT).  Rubin alerts are flowing, with tens of thousands of SSO alerts on a
full night, and the Kafka topic was confirmed populated, with an alert
published about seven minutes after it was observed.

Two limits remain.  Fink has no user-defined filters of the Lasair or ANTARES
kind and applies no SSO-specific selection, so the Kafka topic is the whole
known-object stream and any filtering on orbit, brightness or object list is
the consumer's job.  And the ``tom_fink`` package has not followed: its data
service is ZTF-only and its alert stream class cannot run against the
``fink-client`` version it requires.

Each SSO alert carries the object's full MPC orbit, absolute magnitude and
Earth MOID alongside the detection, so orbit-based filters can be evaluated on
the alert alone.  The recommendation is for FOMO to consume
``fink_is_solar_system_lsst`` itself and apply its own filters, starting with a
small set of pre-canned ones, and to use the REST API to backfill earlier
detections of whatever matches.  See `Filtering Model`_ and
`Recommended Path`_.

Comets are the exception.  Alerts associate a detection with a known object
only within 1 arcsec, which most comet detections miss, so comets are largely
absent from the SSO topic.  Rubin's Prompt Products Database uses 15 arcsec for
comets and is the better source for them.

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

FOMO therefore has its own stream class for Rubin SSO alerts,
``solsys_code.fink_alertstream.FinkRubinSSOAlertStream``, which reads Kafka
directly and does not go through ``fink-client``.  See `Running the Stream`_.

SSO Support in Fink's Rubin Processing
--------------------------------------

Rubin changed the alert data model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Under ZTF, all alerts shared one schema and moving objects were separated by
post-hoc cuts.  LSST performs MPC association (1 arcsec matching radius)
*before* the alert is sent, so packet contents differ by type:

* Non-SSO alerts carry ``diaObject``.
* SSO alerts carry ``mpc_orbits`` and ``ssSource``.
* ``ssSource`` includes ``diaDistanceRank``, ranking each source by closeness to
  the predicted SSO position, for crowded matches.

The identifier of interest is ``ssObjectId``, not ``diaObject``.

What an SSO alert contains
^^^^^^^^^^^^^^^^^^^^^^^^^^

One alert was read from ``fink_is_solar_system_lsst`` and decoded (schema
``lsst.v11_2``, a detection of 2003 SY144 in the COSMOS deep field).  The blocks
that matter to FOMO:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Block
     - Contents
   * - ``diaSource``
     - 109 fields.  ``psfFlux`` and ``psfFluxErr`` in nJy, ``band``,
       ``midpointMjdTai``, ``ra``, ``dec``, ``snr``, ``reliability``,
       ``extendedness``, and the trail fit (``trailLength``, ``trailFlux``).
       ``diaObjectId`` is 0.
   * - ``ssSource``
     - 39 fields.  ``designation``, ``ssObjectId``, ``phaseAngle``,
       ``topoRange``, ``helioRange``, the predicted position (``ephRa``,
       ``ephDec``) and the offset from it, and heliocentric and topocentric
       state vectors.
   * - ``mpc_orbits``
     - 53 fields.  Designation in packed and unpacked forms; ``a``, ``q``,
       ``e``, ``i``, ``node``, ``argperi``, ``peri_time``, ``mean_anomaly`` and
       ``epoch_mjd`` with uncertainties; ``h`` and ``g``; ``earth_moid``;
       ``nopp``, ``nobs_total`` and ``arc_length_total``; and
       ``mpc_orb_jsonb``, the complete MPC orbit record as a JSON string.
   * - ``pred``, ``xm``, ``clf``
     - Fink's additions: ``pred.is_sso`` and catalogue cross-matches.  The
       classifier scores are for transients and are not meaningful here.
   * - Cutouts
     - Difference, science and template stamps, about 60 kB each.

Details that affect how the alert can be used:

* Some fields were unpopulated in the sample.  ``ssSource.ephVmag`` was null and
  the ``ephRate`` fields were zero.  In ``mpc_orbits`` the top-level
  ``created_at``, ``updated_at`` and ``fitting_datetime`` were 0 and
  ``orbit_type_int`` was -1.
* The orbit class is available inside ``mpc_orb_jsonb``, under
  ``categorization`` (``orbit_type_str`` was ``Main Belt``), together with MOIDs
  for other planets and the numbered designation.
* ``diaObject`` is present as a block but every field in it was null.
* The message was 194 kB, almost all of it cutouts.

A sample of 500 alerts
^^^^^^^^^^^^^^^^^^^^^^

On 2026-12-17 the 500 oldest alerts retained in the topic were read and
checked.  They are a narrow sample: 18 minutes of one night, almost all from the
COSMOS deep field in the u band, covering 197 distinct objects.  A wide-survey
night may differ.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Field
     - Result
   * - ``ssSource`` and ``mpc_orbits`` blocks
     - Present in all 500
   * - ``a``, ``q``, ``e``, ``i``, ``h``, ``g``, ``arc_length_total``, ``nopp``
     - Always populated
   * - ``earth_moid``
     - Missing for 65 of the 197 objects
   * - ``period``
     - Missing for 70 of the 197 objects
   * - ``ephVmag``, along- and cross-track offsets, the ``mpc_orbits``
       timestamps
     - Never populated
   * - ``ephRate``
     - Always zero
   * - IAU name in ``mpc_orb_jsonb``
     - Empty for all, including numbered objects
   * - ``extendedness``, ``trailLength``
     - Missing in 17 and 14 alerts

What follows from it:

* **The Earth MOID cannot be relied on.**  The objects without one include a
  near-Earth object, the Amor (259802) 2004 BJ86.  A filter that constrains
  the MOID therefore looks it up in JPL's Small-Body Database when the alert
  has none, but only for an object that has passed every other condition, so
  that the lookup is made for a few objects a night and not for a third of the
  stream.
* **Targets match by number or provisional designation, never by name.**  477
  of the 500 alerts were for numbered objects, and the number was present for
  each.  ``ssSource.designation`` is the provisional designation even then.
* **The orbit class is usable.**  It was Main Belt, Amor, Mars Crosser, Centaur
  or Other; every object was typed ``Minor Planet``.  No comet appeared, so how
  a comet is typed is still unknown.
* **Alerts arrive within minutes.**  Publication trailed observation by a
  median of 8.0 minutes, between 5.8 and 13.1.
* **Reading is limited by the network.**  The median alert was 116 kB.  One
  consumer with the client's default settings read about 14 alerts a second
  across the ten partitions; decoding an alert takes 0.1 ms.  Raising the fetch
  sizes stalled the client and should be avoided.  The stream itself, storing
  what it matched, later averaged 11.7 a second over 60,047 alerts; see `The
  first full run`_ for the run-time estimate that follows from it.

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

Topic names follow the ``fink_<tag>_lsst`` pattern, where the tag is the filter
name without ``filter_``.  The three topics, as listed by the Rubin Kafka
cluster on 2026-12-16, with the number of alerts retained at the time:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Topic
     - Alerts retained
   * - ``fink_is_solar_system_lsst``
     - 60,047
   * - ``fink_fink_fat_sso_candidate_lsst``
     - 20,735
   * - ``fink_faint_trails_lsst``
     - 40

The doubled ``fink_`` in the second name is correct: the tag itself is
``fink_fat_sso_candidate``.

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
   :widths: 20 20 30 30

   * - Fink night
     - Rubin ``dayObs``
     - Alerts
     - Of which ``is_sso``
   * - 20261112
     - 2026-11-11
     - 235,039
     - 68,919
   * - 20261208
     - 2026-12-07
     - 247,454
     - 49,163
   * - 20261215
     - 2026-12-14
     - 196,522
     - 55,942

**Fink and Rubin date a night a day apart.**  Fink labels a night with the UTC
date on which its processing run starts, at 00:01 UTC; the run stops at 20:00
UTC.  In Chile that is the morning the night ends.  Rubin's ``dayObs``, which
the scheduler reports and other Rubin tools use, is the date in UTC-12 and so
the evening the night starts.  Rubin's ``dayObs`` is therefore Fink's night
less one day: the night that began in Chile on the evening of 2026-12-16 is
``dayObs`` 2026-12-16 and Fink's night 20261217.  FOMO gives both, each in the
form its own system writes it.  The one place the rule can slip is the first
minutes of a southern-winter night, when observing can start before 00:01 UTC;
Fink recovers those alerts in a separate catch-up run.  The schedule is in
``chart/values.yaml`` in ``fink-broker``.

Many nights are far smaller, and there are gaps of several nights.  A consumer
of ``fink_is_solar_system_lsst`` should expect tens of thousands of alerts on a
full night and must discard nearly all of them to follow a short target list.

The Kafka topic agrees with these figures.  The 60,047 alerts retained in
``fink_is_solar_system_lsst`` equal the ``is_sso`` counts for Fink's nights
20261214 to 20261216 (``dayObs`` 2026-12-13 to 2026-12-15) added together.  At 194 kB an alert, a 56,000-alert
night is about 11 GB to read in full.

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

One filter is one topic.  The Rubin cluster is
``kafka-lsst.fink-broker.org:24499``; the ZTF cluster is a separate one at
``kafka-ztf.fink-broker.org:24499``.

* **Latency.**  The decoded alert was observed at 07:53:47 UTC and published to
  the topic at 08:01:02 UTC, about seven minutes later.  This is one sample.
* **Retention.**  The livestream documentation quotes both four and seven days.
  When checked, the oldest alert retained was 2.7 days old and a night seven
  days back was gone.  A consumer that is down for more than a couple of days
  should expect to lose data.
* **Access.**  The topic listing and the alert were read over a plain
  connection with no password, as of 2026-12-16.  Fink's instructions are to
  register for the streams wanted, and the client enables SASL authentication
  whenever a password is configured, so unauthenticated access should not be
  relied on.  Registering for the Rubin streams in December 2026 returned a
  username and a group id but no password, and confirmed the two clusters as
  ``kafka-ztf.fink-broker.org:24499`` and ``kafka-lsst.fink-broker.org:24499``.
  So there is nothing to authenticate with at present, and the group id only
  names the consumer group.  FOMO goes on using the group id it already had,
  from October 2025, with the Rubin address in place of the retired ZTF one
  that came with it.
* **Client.**  ``fink-client`` 10 and later require the survey to be named when
  a consumer is created.  The alert schema travels with each message, in the
  message key.

Data Transfer
^^^^^^^^^^^^^

The batch service described in July is still available: select nights, apply a
block such as ``b_is_solar_system``, choose fields, and stream the result out.
It remains the right tool for bulk historical pulls.

Filtering Model
---------------

Lasair and ANTARES let a user define a filter inside the broker and receive
only what matches.  Fink does not work that way.  A Fink filter is a Python
function in the ``fink-filters`` repository, added by pull request and reviewed
by the Fink team, and each one becomes a Kafka topic.  There is no interface for
a user to register a filter of their own, as far as the documentation and
repositories show.

For solar system work the only upstream filters are the three listed above, and
none selects on orbit or brightness.  Fink's position (October 2026) is that
finer SSO filters are premature while the data is this young.

Filtering for FOMO therefore has to happen in FOMO, over the whole
``fink_is_solar_system_lsst`` topic.  A filter that proves useful can later be
proposed to ``fink-filters``, which would move the cut upstream and remove most
of the volume.

How three plausible filters map onto what an alert carries:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Filter
     - Feasibility from the alert
   * - New NEO with ``H < 21.25`` and Earth MOID ``< 0.005`` au
     - Direct for ``H`` and ``q``, which are in every alert.
       ``mpc_orbits.earth_moid`` is missing for about a third of objects and
       is then looked up at JPL.
   * - New TNO discovered
     - Direct for "TNO": ``mpc_orbits.a``, or the orbit class in
       ``mpc_orb_jsonb``.
   * - Known comets observed by Rubin
     - Mostly not from this topic.  Alerts associate only within 1 arcsec,
       which most comet detections miss.  See `Comets`_.
   * - Comet outburst of more than 0.5 mag
     - Blocked on the row above for comets.  For any object the comparison is
       indirect: ``ephVmag`` was null, so FOMO must predict the magnitude
       itself, from ``h``, ``g``, ``phaseAngle``, ``topoRange`` and
       ``helioRange`` or from its own ephemeris, and compare with ``psfFlux``.
       Band-to-V colour terms are comparable in size to the threshold, so a
       comparison against the same object's earlier detections in the same
       band is safer.

"New" has no ready-made field.  The timestamps in ``mpc_orbits`` were
unpopulated, so the options are "the first time FOMO has seen this
designation", or a short-arc proxy such as ``nopp == 1`` with a small
``arc_length_total``.  How long a newly designated object takes to enter the
catalogue Rubin associates against, and so to start arriving as an SSO alert,
is not known.

Every object in this topic is already known to MPC.  The first two filters
could also be run as scheduled JPL SBDB or MPC queries, which FOMO already
supports, with no broker involved.  What the alert stream adds is the trigger
"Rubin has just detected it", the measured brightness, and a latency of minutes.

Comets
^^^^^^

Rubin associates comets by the same rule as every other known object, and that
rule is what keeps most of them out of ``fink_is_solar_system_lsst``.

**Alerts use a 1 arcsec radius.**  A detection is associated in the alert only
if a known object is predicted within 1 arcsec of it.  Comet positions are
often worse than that, so most comet detections miss the cut and go out as
ordinary alerts with ``ssObjectId`` 0 and null ``ssSource`` and ``mpc_orbits``
blocks.  Examples reported on the community forum in June and July 2026
include C/2025 M2 at 1.58 arcsec, unassociated as expected, and 70P/Kojima at
0.52 arcsec, also unassociated, which Rubin staff said they would look into.

**Alerts are not updated.**  The packet records the association at the moment
the alert was generated.  If Rubin later links the detections, submits them to
the MPC, and the MPC attributes them to the comet, the alert does not change.

**The Prompt Products Database is more generous.**  There, Solar System
Processing treats any detection within 5 arcsec of a predicted asteroid, or 15
arcsec of a comet or interstellar object, as a preliminary association and
stores it in the ``NearbySSO`` table.  Once the observations are accepted by the
MPC they move to ``SSObservation``.  ``NearbySSO`` also lists predicted
apparitions that matched no detection.

Checks on 2026-12-16 fit this picture: the 2026.12 SSOFT has no comet
designation among its 79,027 objects, and ``/api/v1/sso`` returned no
detections for 29P or 12P.  Neither check is conclusive.

For a "known comets observed by Rubin" filter this means:

* **A predicate on the SSO topic is cheap but incomplete.**  Checking the
  designation or the object type in ``mpc_orb_jsonb`` catches only comets that
  fell within 1 arcsec, which on present evidence is few or none.
* **The PPDB is the natural source.**  ``NearbySSO`` and ``SSObservation`` hold
  the comet associations the alerts lack.  The PPDB is a Rubin product, not a
  broker one, and how FOMO would query it has not been investigated.
* **FOMO-side positional matching is the fallback.**  Predict each known
  comet's position with FOMO's own ephemeris code and search for unassociated
  alerts near it, through ``/api/v1/conesearch`` or
  ``fink_fink_fat_sso_candidate_lsst``.  Rubin's 15 arcsec is a guide to the
  radius needed, and a radius that wide raises the false-match rate.
* **Template source may matter.**  Alerts from the DECam templates deployed in
  December 2026 need a Real/Bogus score of 0.8, against 0.5 for LSSTCam
  templates.  The Solar System collaboration raised a concern that comets could
  be lost to the higher threshold; Rubin's reply was that Real/Bogus has so far
  looked quite complete for comets.

If the alert association radius is widened for comets, the predicate on the SSO
topic becomes sufficient and the other routes are no longer needed.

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
     - ``diaSource`` photometry, ``ssSource`` geometry, ``mpc_orbits``, HG fits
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

* ``mpc_orbits`` is MPC's orbit, so there is no independent orbital information;
  JPL's own fits are arguably better and FOMO already retrieves them.
* No server-side SSO selection.  Per Julien Peloton (October 2026), reliable SSO
  filters on the alert stream are difficult in early operations: data is noisier
  than expected, lightcurves and arcs are short, and only HG phase fits are
  usable.
* ``tom_fink`` provides none of this, so the integration code is FOMO's to
  write and maintain.

Running the Stream
------------------

Steps 2 to 4 of the `Recommended Path`_ are built.  After ``python manage.py
migrate``, which creates the four starting filters:

.. code-block:: bash

    export FINK_CREDENTIAL_GROUP_ID=...   # required; a consumer group of this FOMO's own
    python manage.py readstreams

``FINK_CREDENTIAL_URL`` and ``FINK_TOPIC`` default to the Rubin cluster and
``fink_is_solar_system_lsst``.  ``FINK_CREDENTIAL_USERNAME`` and
``FINK_CREDENTIAL_PASSWORD`` turn on authentication when both are set.
``FINK_MAX_ALERTS`` stops the stream after that many alerts, which is useful
for a first trial.

``readstreams`` is meant to run all the time, beside the web server, but
neither TOM Toolkit's documentation nor ``tom_alertstreams``'s says how.
``deploy/install_readstreams_service.sh`` installs it as a systemd user
service, ``fomo-readstreams``, from the checkout and virtualenv it is run in.
The settings above go in ``~/.config/fomo/readstreams.env``, one
``KEY=value`` per line without ``export``:

.. code-block:: bash

    deploy/install_readstreams_service.sh      # with the virtualenv active
    systemctl --user start fomo-readstreams
    journalctl --user -u fomo-readstreams -f

* **It keeps running.**  With lingering on for the user, it starts at boot and
  runs whether or not anyone is logged in.  It restarts a minute after it
  stops for any reason: ``readstreams`` reads each stream in a thread of its
  own, so a stream that gives up still leaves the process to exit with status
  0, and restarting only on failure would leave it stopped.
* **Restart it after a code change.**  It runs whatever is checked out where
  it was installed, so pull, switch branches or migrate, then
  ``systemctl --user restart fomo-readstreams``.  Stopping loses nothing,
  since offsets are stored after each alert.
* **It is separate from the web server.**  ``deploy/install_service.sh``
  writes ``fomo.service``, so the two can run from different checkouts, for
  example the web server from ``main`` and the stream from a branch.
* **One reader per consumer group.**  Two readers in the same group divide
  the topic's partitions between them, each storing what it reads in its own
  database, so neither has every alert.

What the stream does with each alert:

* **Filters.**  It tries the enabled ``AlertFilter`` rows, and reloads them
  and their watch lists every minute, so a change to either takes effect
  without a restart.
* **Targets FOMO already holds.**  Being in FOMO is not by itself a reason to
  collect an object's detections: FOMO follows up objects of current interest
  and is not a copy of the MPC.  An existing target gains data only while its
  object passes a filter's other conditions, or while the target is in a
  target list that a filter watches.  Taking it out of the list ends the
  collection and leaves what was collected.
* **Targets.**  An object that matches and is not in FOMO becomes a
  ``NON_SIDEREAL`` target built from the alert's MPC orbit.  It is named by its
  number where it has one and otherwise by its provisional designation, as
  ``fetch_jplsbdb_objects`` names targets, with its other designations as
  aliases.  A target FOMO already holds keeps its orbit.
* **Origin and lists.**  The target gains a ``TargetIngestion`` row labelled
  ``Rubin/Fink`` and joins the target list of each filter it matched, named
  ``Rubin/Fink: <filter name>``.  See ``target_origin_tracking``.
* **Photometry.**  The detection is stored once as a photometry point, in AB
  magnitudes and UTC, with the flux, signal-to-noise, extendedness, trail
  length and observing geometry kept alongside, under the source name
  ``Fink/LSST``.  The name is not plain ``Fink`` because TOM's "Check for new
  data" button sends a target to the data service named after its
  photometry's source, and tom_fink's ZTF data service is called ``Fink``.  A
  detection with no positive flux is not stored.
* **Earth MOID.**  Stored on the target as the ``earth_moid`` extra, from the
  alert or failing that from JPL.  JPL is asked before the database
  transaction opens, so a slow answer does not hold the write lock.
* **Offsets.**  An alert's offset is stored only after the alert has been
  handled, so a restart repeats the alerts in hand instead of losing them.  The
  first run of a new consumer group starts from the oldest alert retained.
* **Failures.**  An alert that cannot be decoded or stored is logged and
  skipped.  If the database refuses an alert, because it is locked or its
  connection has dropped, the stream tries the alert again: five attempts in
  all, ten seconds apart.  Only if every attempt fails does it stop, without
  storing the offset, so that nothing is skipped.  Run as the service above,
  it is restarted a minute later.
* **Upstream failures.**  The topic carries only alerts that Rubin associated
  with a known object.  When that association fails, as it did on Fink's night
  20261217 (``dayObs`` 2026-12-16), Rubin still issues alerts but few or none
  are associated, and the stream is as silent as on a cloudy night.  So once
  nothing has arrived for ten minutes, the stream asks Fink's
  ``/api/v1/statistics``, at most once an hour, about the current Fink night
  and the one before.  It logs a warning, once for each night, where Fink
  received at least 1,000 alerts and less than 1% of them were for a solar
  system object.  On a normal night in December 2026 the share was 10 to 30%:

  .. code-block:: text

      fink_is_solar_system_lsst: Fink received 37780 alerts on its night 20261220 (Rubin dayObs 2026-12-19) and only 11 (0.03%) were for a known solar system object, against 10 to 30% on a normal night. Either Rubin's association with known objects failed, and its detections of them will not come through this stream, or few of the night's alerts were real detections, as through cloud.

  The warning names both causes because the statistics cannot tell them
  apart: that night was mostly clouded out in Chile, and its 49 visits may
  have given mainly spurious alerts.  Older nights are left out so that a
  restart does not repeat a warning that is no longer news.  Failing to reach
  Fink's API is logged and does not stop the stream; in a first night of
  running, 7 of 13 checks timed out after 20 seconds.
* **Log.**  Every minute the stream logs one line with the alerts read, the
  alerts stored, the targets they were stored against and how many of those
  it created, and the alerts stored for each filter.  When it stops, however
  it stops, it logs the same in full with a line for each filter:

  .. code-block:: text

      fink_is_solar_system_lsst: stopped. 60047 alerts read, 248 alerts stored, 6 targets (6 new)
        Known comets: 0 alerts stored, 0 targets (0 new)
        NEOs 50-200 m with small Earth MOID: 1 alerts stored, 1 targets (1 new)
        Trans-Neptunian objects: 247 alerts stored, 5 targets (5 new)

  An alert that matches two filters counts once in the total and once for
  each of them, so the filters' counts can add up to more than the total.  The
  counts are since the stream started and are not kept across a restart.

A trial of the stream on 400 live alerts into a throwaway database read 13.7
alerts a second.  With two filters added for the trial it created two
near-Earth objects as targets, one of them after fetching its MOID from JPL,
and added photometry to a target that was already there.

The first full run
^^^^^^^^^^^^^^^^^^

On 2026-12-17 the stream was run into a development database with the three
starting filters, from the oldest alert the topic retained to the newest:
60,047 alerts from Fink's nights 20261214 to 20261216 (``dayObs`` 2026-12-13
to 2026-12-15).  It took 86 minutes, 11.7
alerts a second, and no alert failed to decode or store.  248 alerts matched a
filter, for six objects, none of which FOMO held.  The run predates the
per-filter lines in the log, so the counts by filter below, and in the example
above, are taken from the database.

.. list-table::
   :header-rows: 1
   :widths: 22 12 10 10 10 12 24

   * - Target
     - Filter
     - a (au)
     - q (au)
     - H
     - Detections
     - Bands and magnitudes
   * - 2019 FE
     - NEO
     - 1.92
     - 0.91
     - 24.2
     - 1
     - i, 21.5
   * - 2025 YC23
     - TNO
     - 40.1
     - 35.9
     - 6.9
     - 21
     - g r i z, 22.2 to 23.6
   * - (535021) 2014 WL509
     - TNO
     - 41.7
     - 36.3
     - 6.0
     - 126
     - g r i z, 21.3 to 23.2
   * - 2026 AB27
     - TNO
     - 42.0
     - 37.4
     - 7.5
     - 4
     - g r i, 23.4 to 23.9
   * - 2026 DS78
     - TNO
     - 66.9
     - 24.1
     - 7.8
     - 94
     - g r i z, 22.2 to 23.8
   * - 2015 TP362
     - TNO
     - 72.3
     - 37.2
     - 7.0
     - 2
     - i, 22.7 to 22.9

What it showed:

* **How long a run takes.**  About 700 alerts a minute, or 42,000 an hour.
  From that, as a guide:

  .. list-table::
     :header-rows: 1
     :widths: 60 40

     * - To read
       - Takes about
     * - A full night of 56,000 alerts
       - 80 minutes
     * - The largest night seen, 73,115 alerts (Fink night 20261219,
         ``dayObs`` 2026-12-18): measured
       - 98 minutes
     * - Three full nights, as after starting a new consumer group or being
         down for the retention period
       - 4 hours

  A full night's alerts arrive over eight hours or so, about two a second, so
  a stream left running reads several times faster than they arrive and stays
  within minutes of the newest.  This is one run, with three filters that
  matched rarely and a SQLite database.  A filter that stores far more, or
  that needs many MOID lookups at JPL, would slow it.

* **The filters are selective.**  One alert in 240 was stored, and six targets
  came from three nights.  At that rate the filters, not the alert volume, set
  how fast FOMO grows.
* **The NEO filter works on real data.**  2019 FE has an Earth MOID of 0.00095
  au and an H that puts it near 50 m.  It was detected once.
* **The comet filter matched nothing**, as expected while alerts associate at
  1 arcsec; see `Comets`_.
* **Deep-field objects dominate the photometry.**  Three objects in the COSMOS
  deep field, where an object is observed many times a night in several bands,
  account for 241 of the 248 detections.  The magnitudes are as measured in
  each band, with no colour correction, so a multi-band lightcurve shows the
  object's colours as offsets between the bands.
* **The target page shows the result without further work.**  The photometry
  plot and table display the points by band, and the target carries its other
  designation as an alias.

What the stream covers
^^^^^^^^^^^^^^^^^^^^^^

Rubin issues an alert only where it has a template to subtract.  On
2026-12-19 a sample of 3,000 of the 81,888 alerts then retained in
``fink_is_solar_system_lsst``, read as 50 consecutive alerts at each of 60
points spread through the ten partitions, found every one from a visit with
``observation_reason`` ``ddf_cosmos`` (``target_name`` ``ddf_cosmos,
lowdust``), across 139 visits.  The alert carries both fields at its top
level.  Fink's statistics counted 253 visits for its night 20261219, so most
of the night's other visits gave no solar system alerts.

`Template coverage maps <https://s3df.slac.stanford.edu/people/ebellm/template_coverage/>`_
for Alert Production show LSSTCam templates over about 5,500 deg² in i,
3,100 in z, 1,000 in r and under 310 in each of g, u and y, as of 2026-12-18,
after a deployment of incremental templates that month.  DECam templates
cover 1,800 to 2,800 deg² in each of g, r, i and z.  The figures are per
source and band, and the areas overlap.

What follows from it:

* **COSMOS dominates the alerts.**  The 81,888 alerts came from only 813
  objects, because a deep field is visited back to back: the 202 detections
  of (8567) in the same alerts have a median gap of 0.7 minutes.  Such an
  object gets a dense, multi-band lightcurve in one night.
* **NEOs are rare, and the NEO filter's cuts are tight.**  A read of all
  81,888 alerts, applying ``q<1.3`` only, found 294 alerts from 12 NEOs.  Eight
  are larger than 200 m (H below 21.25) and eleven have an Earth MOID above
  0.005 au; the one inside it, 2010 FQ at 0.0037 au, is about 360 m across.  So
  none passed the NEO filter.  With a limit of 0.05 au, the threshold for a
  potentially hazardous asteroid, two would have: 2026 GV1 and 2024 XH2, each
  seen once.
* **Where Rubin looked is a usable condition.**  A filter can require the
  visit's ``observation_reason`` to start with a given text, so ``ddf_``
  selects every deep field.  While nearly every alert is from COSMOS such a
  condition changes little; as the templates extend over the wide survey it is
  what separates objects with dense lightcurves from those seen once or twice
  a night.  The deep-field names other than ``ddf_cosmos`` have not yet been
  seen in alerts.
* **Volumes will grow.**  The rates, filter matches and run times measured on
  these nights are for a stream dominated by one deep field, and need
  measuring again as the template coverage grows.

Recommended Path
----------------

The first four steps make up a minimum viable product.  All four are done.

#. **Register with Fink for the Rubin streams.**  Done in December 2026; see
   Access under `Kafka livestream`_.  The two candidate topics are on the same
   cluster if they are to be evaluated.
#. **A FOMO consumer for** ``fink_is_solar_system_lsst``.  A stream class or
   management command that names the survey as ``lsst``, drops the cutouts, and
   passes each alert to the filters.  It has to keep up with tens of thousands
   of alerts a night and tolerate being restarted within the retention period.
#. **Filters as admin-managed rows.**  Each filter is an ``AlertFilter`` row
   that staff edit in the Django admin, so a threshold can change without a
   code change or a redeploy.  A row sets up to four conditions, all of which
   must hold: the object type (any, asteroid or comet), a watch list that the
   object must be a target in, the start of the visit's observation reason
   (``ddf_`` for any deep field), and orbital constraints in the syntax FOMO
   already accepts for JPL SBDB queries
   (``"q<1.3, 21.25<=H<=24.26, moid<0.005"``).  The constraints may name only a
   fixed list of fields and are joined by AND, so a filter is data and never
   code.  There is no user-facing filter builder, which is what keeps FOMO
   from becoming a broker.

   The starting rows: NEOs 50 to 200 m across with an Earth MOID below 0.005
   au; NEOs of any size in a deep field, for their lightcurves; TNOs; and
   known comets.  The comet filter is the cheap version described
   under `Comets`_, and will catch little while alerts associate at 1 arcsec.

   A watch list is an ordinary TOM target list, such as a campaign's, that
   users fill and prune from the target table.  A filter watching it collects
   Rubin detections for the targets in it, for as long as they stay.  There is
   deliberately no filter for "anything FOMO holds": an object that was once
   interesting should not go on being updated for the life of the survey.
   Lists have no expiry, so pruning is by hand.

   The filters take one alert at a time as a dictionary.  ``fink-filters``
   works on pandas columns, so offering one upstream would mean porting it.
#. **Ingest what matches.**  Create or update a ``NON_SIDEREAL`` target from
   the ``mpc_orbits`` elements, add it to a target list named for the filter,
   and store the detection as ``PhotometryReducedDatum`` after the nJy to
   magnitude and TAI to UTC conversions.
#. **Complete comet coverage.**  Deferred.  The cheap comet filter in the
   pre-canned set is the choice for now.  If it proves too incomplete,
   investigate querying ``NearbySSO`` and ``SSObservation`` in the Prompt
   Products Database, with FOMO-side positional matching as the fallback; see
   `Comets`_.
#. **Backfill with the REST API.**  On a target's first match, query
   ``/api/v1/sso`` for its earlier Rubin detections.
#. **A brightness-anomaly filter.**  Needs per-object history, so it follows
   the ingestion and backfill steps.
#. **An orbit type for each target.**  A target shows its elements but not what
   kind of object it is.  Store a type based on JPL's orbit classes, so that
   targets can be listed and narrowed by it.  JPL's Small-Body Database returns
   the class in the same answer as the Earth MOID, and the alert carries MPC's
   own under ``categorization`` in ``mpc_orb_jsonb``.
#. **Upstream.**  Offer filters that prove useful to ``fink-filters``.  The
   ``survey`` argument, a multi-survey API URL and the SSO query are general
   ``tom_fink`` problems (#103, #113) and are better fixed there than carried
   in FOMO.
#. **Evaluate the candidate topics.**  ``filter_faint_trails`` and
   ``filter_fink_fat_sso_candidate`` are the only Fink products that could
   surface something MPC does not already know.  Both need a look at real
   alerts before deciding whether they are useful or mostly artefacts.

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
* `Known comets missing Solar System association fields <https://community.lsst.org/t/known-comets-missing-solar-system-association-fields/12204>`_
  — Rubin community forum, June--July 2026.
* `Deploying Initial DECam Templates in Alert Production <https://www.rubin.community/t/deploying-initial-decam-templates-in-alert-production/13047>`_
  — Rubin community forum, December 2026.
* `Rubin prompt products: source association <https://prompt-products.lsst.io/processing/association/index.html>`_
  — the 1 arcsec alert radius and the wider PPDB radii.
* `PPDB schema <https://sdm-schemas.lsst.io/ppdb.html>`_ — ``NearbySSO`` and
  ``SSObservation``.
* `How can I reliably check Rubin moving candidates against MPC via API? <https://community.lsst.org/t/how-can-i-reliably-check-rubin-moving-candidates-against-mpc-via-api/11943>`_
* `Enabling discoveries of Solar System objects in large alert data streams <https://arxiv.org/html/2305.01123>`_

.. _tom_fink #113: https://github.com/TOMToolkit/tom_fink/issues/113
