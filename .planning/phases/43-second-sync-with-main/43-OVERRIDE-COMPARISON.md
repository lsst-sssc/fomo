# Phase 43: override comparison against tomtoolkit 3.2.2 (D-11)

Written by plan 43-05, Task 2, on 2026-12-21. It repeats Phase 38's comparison (`38-OVERRIDE-COMPARISON.md`, 3.0.1 against 3.1.0) for the second upgrade, 3.1.0 to 3.2.2, and covers the same five files FOMO shadows.

## Method

- The 3.2.2 side is the package installed in the working environment (`/home/tlister/venv/devel_fomo311_venv`, `tomtoolkit-3.2.2.dist-info`); these are the files that actually run. The 3.1.0 side is the Phase 38 fresh environment (`/home/tlister/venv/fomo_phase38_fresh`, `tomtoolkit-3.1.0.dist-info`), read only.
- Nothing was imported from the 3.1.0 environment, installed, or modified; the two trees were compared with `diff` and `cmp` only. Main's deployed environment was not used.
- `diff -rq -x __pycache__` of `tom_calendar/` (3.1.0 against 3.2.2): one line, `tom_calendar/tests.py` differs. No view, URL, template, tag, model or migration differs.
- `cmp` of the five upstream counterparts between 3.1.0 and 3.2.2: all five are byte-identical (`tom_calendar/urls.py`, `tom_calendar/templates/tom_calendar/partials/calendar.html`, `tom_calendar/templates/tom_calendar/partials/event_form.html`, `tom_common/templates/tom_common/index.html`, `tom_targets/templates/tom_targets/partials/module_buttons.html`).
- Each FOMO file was compared with its 3.2.2 upstream counterpart using `diff -u`.

## The three tom_calendar overrides

| FOMO file | Upstream 3.2.2 path | Upstream changed 3.1.0 to 3.2.2? | How FOMO's copy differs from 3.2.2 |
|-----------|---------------------|----------------------------------|------------------------------------|
| `solsys_code/calendar_urls.py` | `tom_calendar/urls.py` | no (byte-identical) | The same six routes with the same names and arguments. The root route is served by `solsys_code.views.fomo_render_calendar` instead of `render_calendar`; the five write routes call the upstream `tom_calendar.views` functions, wrapped in the Phase 39 login guards from `solsys_code/calendar_access.py` (`write_requires_login`, `read_open_write_requires_login`) and, for delete and the two todo routes, `require_POST`; `app_name = 'calendar'` (upstream `'tom_calendar'`); FOMO adds a module docstring. The wrapped upstream view bodies are unchanged. |
| `src/templates/tom_calendar/partials/calendar.html` | `tom_calendar/templates/tom_calendar/partials/calendar.html` | no (byte-identical) | Large additions on top of the upstream month grid: the campaign chip, the unused-night marker, the classical-night stripe, proposal colours, status borders and the legend, `active_todo_count` in place of `active_todos.count`, and the `utc_offset` query parameter carried through the navigation links and `data-url`. About 296 changed lines in the `diff -u`. Click targets are still upstream's: a day cell opens `calendar:create-event` and an event opens `calendar:update-event`. |
| `src/templates/tom_calendar/partials/event_form.html` | `tom_calendar/templates/tom_calendar/partials/event_form.html` | no (byte-identical) | Six listed differences, set out in the numbered list at the top of the file's own header comment and pinned by `solsys_code/tests/data/event_form_vs_tomtoolkit_3_2_2.diff` (not repeated here). The header now names tomtoolkit 3.2.2; the snapshot body is unchanged from the 3.1.0 one, only its header-hash line moved. |

What later work needs from this:

- Because every upstream counterpart is byte-identical across 3.1.0 and 3.2.2, the Phase 38 comparison carries over unchanged, and the Phase 39 header list for `event_form.html` still describes exactly what differs from upstream. The pin test `EventFormHeaderMatchesUpstreamTest` is the only code that reads the upstream version, and it now pins 3.2.2.
- `src/fomo/urls.py` still mounts `solsys_code.calendar_urls` under the namespace `calendar` ahead of `tom_common.urls`. tomtoolkit 3.2.2's `tom_common/urls.py` line 65 still mounts `tom_calendar.urls` under the same namespace (the source of the `urls.W005` warning); FOMO's entry comes first and wins. Unchanged from 3.1.0.
- The next upgrade should repeat the `cmp` of these five files first; the pin test fails with its own message when the installed version differs from the pin, and a byte-identical upstream needs only the version bump, the snapshot rename and the regenerated header-hash line.

## Other FOMO overrides of tomtoolkit templates

`find src/templates -type f` lists 27 files (26 at Phase 38; the extra one is `tom_calendar/partials/campaign_chip.html`, which has no upstream counterpart). Four paths shadow an upstream file: the two calendar partials above and the two below. The other 23 have no upstream counterpart.

| FOMO file | Upstream 3.2.2 path | Upstream changed 3.1.0 to 3.2.2? | How FOMO's copy differs |
|-----------|---------------------|----------------------------------|-------------------------|
| `src/templates/tom_common/index.html` | `tom_common/templates/tom_common/index.html` | no (byte-identical) | Home page rewritten for FOMO: welcome heading and FOMO logo, Rubin and TOM logos, links to targets and observations; the upstream "Congratulations" text and the TOM Toolkit tips are gone. |
| `src/templates/tom_targets/partials/module_buttons.html` | `tom_targets/templates/tom_targets/partials/module_buttons.html` | no (byte-identical) | Adds a branch so the "Make Ephemeris" button renders only for non-sidereal targets; every other button still goes through `show_individual_app_partial`. |

`solsys_code/calendar_urls.py` is the only non-template override in the table above. FOMO shadows no `tom_common/base.html`, target-list or target-table template, so the new tab and column machinery in `tom_targets` 3.2.2 reaches FOMO only through its own table and list-view subclasses.

## Conclusion

No upstream file that FOMO shadows changed between tomtoolkit 3.1.0 and 3.2.2: `tom_calendar` as a whole differs only in `tests.py`, and `tom_common/index.html` and `tom_targets/partials/module_buttons.html` are byte-identical too. No override hides an upstream change, so there is nothing to fix and no FOMO file was changed for this comparison; the pin commit of this plan changed only the pin test, the header comment and the snapshot's name and header-hash line.

Of the two observations Phase 38 carried:

1. Bootstrap 4 class names in `calendar.html`: no longer holds. Phase 39 (`9b2df4de`, WARN-01) moved the file to the Bootstrap 5 names; the 3.2.2 `grep` for `border-left`, `border-right`, `mr-2`, `font-weight-bold` and `var(--white)` finds none.
2. Upstream's `partials/calendar.html` writes `data-bs-url=` (line 104) while `calendar_page.html` reads `cal.dataset.url` (line 26), which only matches `data-url`. Still holds in 3.2.2: FOMO's copy writes `data-url` (line 207), which is what upstream's page reads and what `test_calendar_template.py` asserts. If the override were ever deleted in favour of upstream's, that attribute would need checking.
