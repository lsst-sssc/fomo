.. _installation:

Installation and Getting Started
====================================

.. note::
   ``fomo`` is both pip both and conda/mamba installable (but the latter is
   less used/tested by the developers). We strongly recommend installing into a virtual environment in either case.

Requirements
-----------------------------

``fomo`` has the following requirements that will be automatically installed  using pip or conda when you install the requirements from the ``pyproject.toml`` file in the fomo package:

* python 3.11 or later
* astropy
* tomtoolkit>=3.1.0
* tom_alertstreams>=1.3.0
* tom_fink>=2.0.1
* tom_eso>=0.3.1
* tom_jpl>=0.3.0
* timezonefinder>=6.0
* numpy>1.24 (tomtoolkit currently caps this below 2.2)
* sorcha (which has several other dependencies of which the ones below are likely to be the largest or most troublesome):

  * assist
  * numba
  * pandas
  * rebound
  * sbpy (>=0.6.0 needed for Astropy 7.2+)
  * scipy
  * spiceypy

* whitenoise>=6.6 (serves static files when ``DEBUG=False``)

The optional ``deploy`` extra (``pip install -e '.[deploy]'``) adds gunicorn>=23 for running FOMO as a
long-lived service; see :doc:`deploy/deploy`.


Setting Up Your Virtual Environment
---------------------------------------

Before installing any dependencies or writing code, it's a great idea to create a virtual environment. The FOMO and TOM Toolkit developers primarily use the `venv` module and `pip` to create and manage virtual environments respectively.

.. note::
   Windows users will need to do this setup in a WSL2 Linux instance. Although the TOM Toolkit and FOMO works fine in Python under native Windows, the `assist` and `healpy` libraries needed by `sorcha` won't build under Windows.

.. code-block:: console

   >> python3 -m venv ~/path-to-new-venv
   >> source ~/path-to-new-venv/bin/activate


Alternatively, the LINCC-Frameworks engineers primarily use `conda` to manage virtual environments. If you have conda installed locally, you can run the following create and activate a new environment.

.. code-block:: console

   >> conda create env -n <env_name> python=3.11
   >> conda activate <env_name>


Once you have created a new environment, you can install this project for local
development using the following commands:

.. code-block:: console

   >> pip install -e .'[dev]'
   >> pre-commit install
   >> pip (or conda) install pandoc


Notes:

1) The single quotes around ``'[dev]'`` may not be required on your operating system.
2) ``pre-commit install`` will initialize pre-commit for this local repository, so
   that a set of tests will be run prior to completing a local commit. For more
   information, see the Python Project Template documentation on
   `pre-commit <https://lincc-ppt.readthedocs.io/en/latest/practices/precommit.html>`_.
3) Installing ``pandoc`` allows you to verify that automatic rendering of Jupyter notebooks
   into documentation for ReadTheDocs works as expected. For more information, see
   the Python Project Template documentation on
   `Sphinx and Python Notebooks <https://lincc-ppt.readthedocs.io/en/latest/practices/sphinx.html#python-notebooks>`_.

.. _local-settings:

Host-specific settings (``local_settings.py``)
----------------------------------------------

A development checkout needs no settings file of its own: without one, FOMO runs on the development defaults in
``src/fomo/settings.py``. A real deployment puts everything specific to the host -- a real ``SECRET_KEY``,
``DEBUG = False``, ``ALLOWED_HOSTS``, a database other than the default SQLite file, an ``EMAIL_BACKEND`` and the
facility API keys -- in ``src/fomo/local_settings.py``, next to ``settings.py``. The file is gitignored, so it is never
committed. ``settings.py`` imports it as ``fomo.local_settings`` at the end of the file, so anything set there replaces
the default. Create it before running ``migrate`` below, so that the database it names is the one ``migrate`` sets up.

.. warning::
   Earlier versions of FOMO imported a top-level ``local_settings`` module, so a host set up for one of them keeps the
   file at the repository root (when FOMO is run with ``manage.py``) or in ``src/`` (when it is served through gunicorn
   or WSGI). A ``local_settings.py`` in either place is no longer read, and nothing reports it: FOMO starts on every
   development default, including the committed ``SECRET_KEY``, ``DEBUG = True``, the console email backend and empty
   facility API keys. When upgrading such a host, move the file to ``src/fomo/``, using the command that matches where
   it is now, from the repository root:

   .. code-block:: console

      >> mv local_settings.py src/fomo/local_settings.py
      >> mv src/local_settings.py src/fomo/local_settings.py

   To confirm FOMO reads it, print the path of the module it imports. A ``ModuleNotFoundError`` instead means the file
   is not where FOMO looks:

   .. code-block:: console

      >> python3 manage.py shell -c "import fomo.local_settings as m; print(m.__file__)"

   ``main`` makes the same change through pull request #58 (``from .local_settings import *``), so
   ``src/fomo/local_settings.py`` is the location on every current FOMO branch.

Initializing FOMO and the database
-------------------------------------

Once the software and dependencies are installed, there are two setup commands that are needed the first time to create the database and an admin user

.. code-block:: console

   >> python3 manage.py migrate
   >> python3 manage.py createsuperuser

The first command will create the database (by default `src/fomo_db.sqlite3` using the sqlite3 backend, which is perfectly fine for local development. Any of the databases `supported by Django <https://docs.djangoproject.com/en/4.2/topics/install/#database-installation>`_ can also be used).
The second command creates an admin user for FOMO; this can be anything for local development (and the email address is not used). You can ignore any warnings that look like::

   User <foo> is not logged in. Cannot re-encrypt sensitive data. Clearing all encrypted fields instead.

Starting up the webserver
--------------------------------

With that done, you can fire up the lightweight web server built into Django:

.. code-block:: console

   >> python3 manage.py runserver

Several lines of debugging output should appear. You should then be able to point a web browser at http://127.0.0.1:8000/ and see the FOMO front page:

.. image:: images/fomo_startup.png
  :width: 800
  :alt: Screenshot of the FOMO frontpage after first running the webserver
  :align: center

``runserver`` is intended for development only. To run FOMO as a long-lived service that survives reboots, see :doc:`deploy/deploy`.

Log in as the admin user you created earlier using the `Login` button in the top right corner of the menu bar.

.. note::
   For a real deployment (not just ``runserver`` on localhost), set ``FOMO_BASE_URL``
   to this host's real externally-reachable URL -- ideally once, in this host's
   ``src/fomo/local_settings.py`` (see :ref:`local-settings`), so both the web server process and any cron-scheduled
   management commands (see :ref:`unattended-operation`) pick up the same value.
   ``FOMO_BASE_URL`` is what FOMO uses to build absolute admin/calendar/approval-queue
   links in emailed notices; left at its ``http://localhost:8000`` default, every such
   link is unusable off this host (WR-13, 36-REVIEW.md).

You can import new Targets into FOMO by clicking on Targets->Targets in the menu bar. This will bring you to the Target overview page (which is blank at the minute). Click Create Targets->Catalog Search and select the desired service from the options. Solar System targets can be imported from:

* JPL
* MPC (using the old `db_search` functionality)
* MPC Explorer (new API; doesn't support comets at present)

In addition sidereal targets can be imported from Simbad and TNS.
FOMO will then fetch the details from the selected service and display the details for review and user modification (if desired). Otherwise you can hit the `Submit` button to create the Target. You will then be redirected to the Target detail page.

.. _running-management-commands:

Running FOMO Management Commands
--------------------------------------

Beyond the ``migrate`` and ``createsuperuser`` commands above, FOMO ships a
number of custom management commands (for example, syncing telescope
schedules onto the shared calendar, or importing a campaign coordination
CSV). All of them are invoked the same way: with the project's virtual
environment (or conda/mamba environment) activated, run
``python3 manage.py <command>`` from the repository root.

.. code-block:: console

   >> source ~/path-to-new-venv/bin/activate
   >> python3 manage.py <command> [options]

Every management command supports ``--help``, which prints its usage, its
positional arguments, and any optional flags:

.. code-block:: console

   >> python3 manage.py <command> --help

If a command's underlying data model has changed (for example, after
upgrading FOMO to a newer release), you may need to re-apply
``python3 manage.py migrate`` -- see "Initializing FOMO and the database"
above -- before running the command again.

For a task-oriented walkthrough of the specific commands and staff actions
that keep the telescope runs calendar and campaign coordination up to date,
see the Telescope Runs Calendar Operator Runbook.

Most of these commands can also be run on a schedule with no operator
action at all -- see :ref:`unattended-operation` for how to set that up.
