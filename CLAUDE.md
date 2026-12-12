# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

FOMO (Follow-up Observations of Moving Objects) is a Django web app built on the
[TOM Toolkit](https://tom-toolkit.readthedocs.io/) for coordinating follow-up observations of
interesting Solar System targets, primarily from the Vera C. Rubin Observatory. It computes
ephemerides for non-sidereal targets and ingests minor-body orbits from JPL.

## Commands

```bash
# One-time dev setup (editable install + dev deps + pre-commit). Use a fresh conda/venv first.
./.setup_dev.sh

# Run the Django dev server / any admin task. Settings module is src.fomo.settings (set by manage.py).
# Always invoke as `python manage.py ...` — `./manage.py` is not a supported entry point.
python manage.py runserver
python manage.py migrate
python manage.py createsuperuser

# Custom management command: query JPL SBDB and create Targets from new matches
python manage.py fetch_jplsbdb_objects --orbital_constraints "e>=1.2,q<1.3" --group_name NEOs
python manage.py fetch_jplsbdb_objects --orbit_class IEO

# Custom management command: create/update the Observatory rows of the six LCO sites from the MPC API.
# One-time setup for the non-sidereal Plan panel, which only reads them; safe to re-run.
python manage.py seed_lco_observatories

# Tests — the Django test runner is the only test runner (see "Testing" below):
python manage.py test                          # everything, incl. Playwright browser tests (needs `playwright install chromium`)
python manage.py test --exclude-tag functional # what pre-commit and the CI unit-test matrix run
python manage.py test --tag functional         # Playwright browser tests only (CI functional-tests job)
python manage.py test solsys_code.tests.test_views.TestSplitNumberUnitRegex   # single Django test
coverage run manage.py test --exclude-tag functional && coverage report       # with coverage

# Lint / format (also enforced by pre-commit). Single quotes, 120-col line length.
ruff check . --fix
ruff format .
```

## Layout (non-obvious)

- `src/fomo/` is **only** the Django project config (`settings.py`, `urls.py`, `wsgi.py`). There is no
  app code here. `manage.py` sets `DJANGO_SETTINGS_MODULE=src.fomo.settings`, but `settings.py` itself
  refers to `fomo.urls` / `fomo.wsgi`, so `src/` must be importable as a path root.
- `solsys_code/` (at the repo **root**, not under `src/`) is the main custom Django app and holds nearly
  all the real logic. `solsys_code/solsys_code_observatory/` is a nested sub-app for MPC observatories.
- `src/templates/` and `src/templatetags/` hold the project-level templates and template tags
  (the `solsys_code_extras` / `fomo_extras` tag libraries, registered via `INSTALLED_APPS`).

## Architecture

Two largely separate feature areas, both living in `solsys_code/`:

**1. Ephemeris generation** (`solsys_code/views.py` `Ephemeris`/`MakeEphemerisView`, backed by
`solsys_code/ephem_utils.py`). A `Target`'s orbital elements are converted to a barycentric cartesian
state vector (`convert_target_to_layup`), integrated forward with **REBOUND + ASSIST** under full GR
(`generate_assist_simulations`), and turned into RA/Dec/rates via **sorcha** light-time integration.
Positions are then transformed to observed Alt/Az/HA with **erfa/SOFA** (`build_apco_context`,
`calculate_rates_and_geometry`), and apparent magnitude + sky motion are appended
(`add_magnitude`, `add_sky_motion`). Output is rendered as an ephemeris table.

> **Heavy import side effect:** importing `solsys_code.ephem_utils` (transitively, `solsys_code.views`)
> runs `fomo_furnish_spiceypy()` at module load, which downloads **~1.6 GB of SPICE kernels** to
> `~/.cache/sorcha/` on first use and builds the ASSIST ephemeris. Anything that imports these modules
> (including `manage.py test` collecting `solsys_code/tests/`) pays this cost.

**2. Target ingestion from JPL** (`solsys_code/views.py` `JPLSBDBQuery`, exposed via the
`fetch_jplsbdb_objects` management command). Builds Small-Body Database Query API URLs from
human-readable constraint strings (e.g. `"e>=1.2"`, `"1.0<a<2.0"`, `"H is defined"`; translated to the
API's `field|OP|value` form in `_translate_constraints`), parses results into an astropy `QTable`, and
creates `tom_targets.Target` rows (asteroids vs. comets handled differently for naming and H/G vs M1/K1).

**Observatories** (`solsys_code/solsys_code_observatory/`): the `Observatory` model stores MPC site
codes and geodetic position, with conversions between MPC parallax constants and lat/lon/alt (erfa).
`utils.MPCObscodeFetcher` populates it from the MPC Observatory Codes API.

**TOM plugins & data services** are wired in `settings.py` (`INSTALLED_APPS`, `TOM_FACILITY_CLASSES`,
`ALERT_STREAMS`, `DATA_SERVICES`). Notably JPL Scout and Fink are registered as
data services via `SolsysCodeConfig.data_services()` in `solsys_code/apps.py`; the navbar and
target-detail buttons are injected via the app-config integration hooks (`nav_items`,
`target_detail_buttons`).

## Testing

**The Django test runner (`python manage.py test`) is the only test runner.** All tests live under
`solsys_code/` and use `django.test.TestCase`. Add new tests there, in the relevant app's `tests/`
package. There is no pytest configuration and no `tests/` directory at the repo root — the LINCC
template's pytest tooling was removed in the v2.2.0 update (issue #54); do not reintroduce it.

Tests that need a real browser (`StaticLiveServerTestCase` + Playwright) are tagged
`@tag('functional')` so pre-commit and the CI unit-test matrix can skip them with
`--exclude-tag functional`; the CI `functional-tests` job runs them with `--tag functional`.
Coverage is measured with `coverage run manage.py test` (`[tool.coverage.run]` in `pyproject.toml`).

## Conventions

- Database is local SQLite (`src/fomo_db.sqlite3`); `DEBUG=True` and the secret key in `settings.py` are
  dev defaults — production overrides belong in `src/fomo/local_settings.py` (gitignored; relative-imported at the
  end of `settings.py`, so it must sit next to it — a copy anywhere else is silently ignored).
- Targets are `NON_SIDEREAL`; default target permission is `OPEN` and `AUTH_STRATEGY='READ_ONLY'`.
- ruff config (`pyproject.toml`) follows Rubin DM style: many `N8xx` naming rules are intentionally
  ignored so astronomical variable names (e.g. `H`, `G`, `RA_deg`) are allowed. Format with single quotes.
- pre-commit blocks direct commits to `main`, clears Jupyter notebook output, runs ruff, and runs the
  Django tests minus the `functional` tag (`django-test` hook). Sphinx docs are built only in CI. CI
  (`.github/workflows/`) tests Python 3.11–3.14.
- The repo is generated from the LINCC python-project-template (`.copier-answers.yml`). The template's
  CI/pre-commit files assume pytest; after each `copier update` the test steps in
  `testing-and-coverage.yml`, `smoke-test.yml` and `.pre-commit-config.yaml` must be re-pointed at
  `manage.py test`, and the `ruff-pre-commit` rev (stale upstream) re-bumped — these are deliberate local
  divergences. So are the CI hardening changes, which must also survive a `copier update`: job and
  install-step `timeout-minutes`, no `sudo apt-get update` outside the docs build's pandoc step, and the
  `~/.cache/sorcha` cache plus "Seed MPC observatory codes" step (from `solsys_code/tests/data/ObsCodes.json.gz`)
  in every job that imports `solsys_code.ephem_utils` (including `build-documentation.yml`, whose scout notebook imports it via `fomo.urls`), plus a `timeout-minutes` on its `Build docs` step. Answer `custom_install: custom`, never `retrofit` (which strips the ruff config).
- **Verify the checked-out branch before any branch-implicit git command** (`rebase`, `reset`,
  `merge`, `cherry-pick`, `commit --amend`, etc.) — these operate on whatever `HEAD` currently
  points to, not the branch name mentioned in a prior command. `git push origin <branch>` in
  particular does **not** require `<branch>` to be checked out, so a push followed by a rebase
  targeting a *different* branch can silently rebase whatever is actually checked out. Run `git
  branch --show-current` (or `git status`) immediately before any such command whenever a session
  has touched more than one local branch, especially right after a `git push origin <branch>` that
  didn't require a checkout.
