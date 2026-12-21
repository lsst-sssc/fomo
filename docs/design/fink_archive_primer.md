# Primer: backfilling Rubin photometry from Fink's archive

A plan for a FOMO data service that fetches a target's earlier Rubin detections from Fink's archive
(`/api/v1/sso`). It is the "Backfill with the REST API" step in the Recommended Path of
`fink_sso_support.rst`. Line numbers are as of commit `e754f3c4` on `feature/fink-rubin-sso`.

## Why a data service

A TOM `DataService` subclass, named after the source name FOMO stores Rubin photometry under, gets three things
without extra code:

- **The button:** "Check for new data" on a target's Photometry tab. It runs `updatereduceddata`, which sends
  each target to the data service whose `name` matches the `source_name` of the target's photometry.
- **Bulk updates:** `python manage.py updatereduceddata` updates every target with Rubin data, and can run
  from cron.
- **Upstream:** the class is shaped to offer to tom_fink under
  [tom_fink #113](https://github.com/TOMToolkit/tom_fink/issues/113) ("Fink: handle SSO queries").

## What exists already

- **No earlier Rubin support to reuse.** tom_fink 0.4.0 to 0.7.x had a ZTF-only SSO search in the old
  `FinkBroker`. It made a sidereal target at one alert's position and stored no photometry. tom_fink 1.0.0
  onward has it commented out, and still hard-codes the ZTF API address in 2.0.1. tom_alertstreams has
  nothing for the REST archive.
- **The source name is fixed (done, `e754f3c4`).** Rubin photometry is stored as `Fink/LSST`
  (`SOURCE_NAME`, `solsys_code/fink_ingest.py:37`). Before, it was `Fink`, the name of tom_fink's ZTF data
  service, so the button sent targets there and raised `QueryServiceError`. Migration `0005` renamed the
  existing rows. A data service with `name = SOURCE_NAME` is now reached by the button with no further wiring.
- **The conversions exist.** `store_photometry(target, alert)` (`fink_ingest.py:119`) already does the
  nJy-to-AB-magnitude and TAI-to-UTC conversions, keeps one point per detection, and stores the extra values.
  Reuse it.

## What the archive returns

Measured on (8567) 1996 HW1, 2026-12-21:

- **Volume:** 566 detections, Rubin `dayObs` 2026-12-05 to 2026-12-20, in all six bands. The previous night's
  detections were already there the next morning. FOMO held 105 of them, all from the stream, and all 105
  matched an archive record by `diaSourceId`.
- **Name resolution:** Fink resolves names through SsODNet quaero, which does not take bare numbers. `"8567"`
  and `"(8567)"` return HTTP 400, with `{'status': 'error', 'text': ...}`. `"1996 HW1"` and the packed
  `"J96H01W"` each return all 566 rows.
- **Fields:** each row has 151 fields, the Rubin ones prefixed `r:`, plus Fink's `f:sso_name`.
- **Size:** asking for only the columns needed cuts the response for (8567) from 2.2 MB to 118 kB. Fink asks
  for light use of its API.

To fetch a sample again:

```bash
curl -s -H "Content-Type: application/json" -X POST \
  -d '{"n_or_d":"1996 HW1","output-format":"json"}' \
  https://api.lsst.fink-portal.org/api/v1/sso > fink_sso_1996HW1.json
```

## Steps

### 1. New module `solsys_code/fink_dataservice.py`

```python
class FinkLSSTDataService(DataService):
    name = SOURCE_NAME                     # import from fink_ingest so the two cannot drift
    base_url = 'https://api.lsst.fink-portal.org'
    info_url = 'https://doc.lsst.fink-broker.org/services/api/solar_system/'

    def build_query_parameters_from_target(self, target): ...   # pick a name Fink can resolve
    def query_service(self, parameters, **kwargs): ...          # POST /api/v1/sso; required (abstract)
    def query_photometry(self, query_parameters, **kwargs): ... # return self.query_service(...)
    def create_reduced_datums_from_query(self, target, data, data_type='photometry', **kwargs): ...
```

- **`build_query_parameters_from_target`:** use the first of the target's name and aliases that is not all
  digits. A numbered target with no provisional alias has nothing usable: return something that leads to no
  data rather than raising. `updatereduceddata` catches only `HTTPError`, so any other exception breaks the
  button again.
- **`query_service`:** post `{'n_or_d': name, 'columns': COLUMNS, 'output-format': 'json'}` to
  `/api/v1/sso` and call `raise_for_status()`. Decide whether a 400 for an unresolvable name means "no data" or
  a reported failure.
- **`COLUMNS`:** `r:diaSourceId, r:midpointMjdTai, r:psfFlux, r:psfFluxErr, r:band, r:exposureTime, r:snr,
  r:reliability, r:extendedness, r:trailLength, r:phaseAngle, r:topoRange, r:helioRange, r:ephOffset`. Add
  `r:observation_reason` to keep the deep-field flag.
- **`create_reduced_datums_from_query`:** for each row, call `store_photometry(target, _as_alert(row))`.
  `_as_alert` reshapes an archive row into the stream's form, using the same keys without the `r:` prefix:

  ```python
  {
      'diaSourceId': row['r:diaSourceId'],
      'diaSource': {...},  # psfFlux, psfFluxErr, midpointMjdTai, band, exposureTime,
                           # snr, reliability, extendedness, trailLength
      'ssSource': {...},   # phaseAngle, topoRange, helioRange, ephOffset
  }
  ```

  The method should return a list of datums. The PR #81 review removed `store_photometry`'s return value
  because nothing used it; now something does, so put it back.

### 2. Register it

In `solsys_code/apps.py:28` (`data_services`), alongside tom_fink's ZTF service and Scout:

```python
{'class': 'solsys_code.fink_dataservice.FinkLSSTDataService'}
```

- **Form check:** not yet verified is whether TOM's data-service query page copes with a service that has no
  form; `get_form_class` raises `NotImplementedError`. Open that page once after registering. If it breaks, a
  minimal form (a designation box, `query_targets`, `create_target_from_query`) is the next step. That would
  also give a "search Fink's archive by name" page, the other half of tom_fink #113.

### 3. Tests: new `solsys_code/tests/test_fink_dataservice.py`

- **Fixture:** a few rows trimmed from the real response, as `solsys_code/tests/data/fink_sso_1996HW1.json`.
- **Mock:** patch `requests.post`, as `test_fink_upstream.py` does (line 32).
- **Cases:**
  - Name choice: a numbered target with a provisional alias queries the alias; one with only a number queries
    nothing.
  - Conversion parity: an archive row and the equivalent stream alert produce the same magnitude, error, UTC
    time and band. This guards the adapter.
  - Deduplication: a detection already stored by the stream isn't stored twice, and a second backfill adds
    nothing.
  - Errors: a 500 from Fink surfaces as `HTTPError`; test whatever was decided for a 400.
  - Routing: `call_command('updatereduceddata', target_id=...)` reaches this service and not tom_fink's.
    `test_check_for_new_data_leaves_rubin_photometry_alone` in `test_fink_ingest.py` is the current regression
    test; with a service registered it should then expect the service to be called.

### 4. Optional: fill new targets automatically from the stream

- **Button limit:** `updatereduceddata` only visits targets that already have data under that source, so a
  target's first fill has to come from elsewhere.
- **Where:** in `ingest_alert` (`fink_ingest.py:161`), once a target is created, call the service after the
  `transaction.atomic()` block (line 183), never inside it. A network call inside the transaction holds the
  SQLite write lock; that was the first fault the PR #81 review found.
- **Cost:** about one second per new target, and new targets are rare.
- **Alternative:** skip this and let a nightly `updatereduceddata` do it.

### 5. Design doc

In `fink_sso_support.rst`:

- Mark Recommended Path step "Backfill with the REST API" (line 936) as built.
- Note the name-resolver quirk.
- Replace "Whether last night's detections are available the next day was not established" (line 431) with
  the finding that they are.

## Branch and end-to-end check

- **Branch:** a new branch from `feature/fink-rubin-sso`, e.g. `feature/fink-archive`, or from `main` once
  PR #81 has merged.
- **End-to-end check:** once the service is registered, clicking "Check for new data" on (8567) should take it
  from 105 Fink/LSST points (more if the stream has added some since) to the archive's full count: 566 as of
  2026-12-21. Running it a second time should add none.
