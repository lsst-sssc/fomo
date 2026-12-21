"""Tests that keep the "Setting it up on a fresh host" section of the runbook short and intact.

FIX-17 (Phase 42.1): step 1 of that section used to run to 95 lines -- the developer asked for "maybe 10 lines
max". The first test here caps it. The rest are the plan 36-07, 36-08 and 36-09 runbook gates, which had only ever
been shell commands, committed as tests so that a later edit cannot break them silently (the Phase 36 report
carried an advisory that no test slices this section).

The 36-09 alert-arithmetic check is inverted here on purpose: the "35 min" figure must be absent from the
fresh-host slice and present on the page, because it lives only under "The two failure signals".
"""

import re
from pathlib import Path

from django.test import SimpleTestCase

RUNBOOK = Path(__file__).resolve().parents[2] / 'docs' / 'runbooks' / 'telescope_runs_calendar.rst'

SECTION_START = 'Setting it up on a fresh host'
SECTION_END = 'Adding a proposal to watch'


def _page_lines() -> list[str]:
    lines = RUNBOOK.read_text().splitlines()
    # Guard against a path typo silently making every test vacuously green.
    assert lines, f'The runbook is empty or missing: {RUNBOOK}'
    return lines


def _fresh_host_slice() -> list[str]:
    """Return the lines from the section heading to the next section heading (the heading line included)."""
    lines = _page_lines()
    start = next((i for i, line in enumerate(lines) if line == SECTION_START), None)
    assert start is not None, f'Heading {SECTION_START!r} not found in {RUNBOOK}'
    end = next((i for i, line in enumerate(lines) if i > start and line == SECTION_END), None)
    assert end is not None, f'Heading {SECTION_END!r} not found after {SECTION_START!r} in {RUNBOOK}'
    return lines[start:end]


def _step_lines(slice_lines: list[str], number: int) -> list[str]:
    """Return the lines of numbered step ``number``: from its ``N. `` line up to the line before the next step."""
    start = next((i for i, line in enumerate(slice_lines) if line.startswith(f'{number}. ')), None)
    assert start is not None, f'Step {number} not found in the fresh-host section'
    end = next(
        (i for i, line in enumerate(slice_lines) if i > start and line.startswith(f'{number + 1}. ')),
        None,
    )
    if end is None:
        # The last step runs to the end of the slice.
        end = len(slice_lines)
    return slice_lines[start:end]


def _first_line_index(slice_lines: list[str], token: str) -> int:
    index = next((i for i, line in enumerate(slice_lines) if token in line), None)
    assert index is not None, f'{token!r} not found in the fresh-host section'
    return index


def _collapse(lines: list[str]) -> str:
    return ' '.join(' '.join(lines).split())


class RunbookFreshHostTest(SimpleTestCase):
    def test_step_one_is_about_ten_lines(self):
        step = _step_lines(_fresh_host_slice(), 1)
        while step and not step[-1].strip():
            step = step[:-1]
        self.assertLessEqual(len(step), 12, f'Step 1 spans {len(step)} lines; the developer asked for about 10')

    def test_step_one_keeps_the_sudo_note_for_the_log_directory(self):
        step = '\n'.join(_step_lines(_fresh_host_slice(), 1))
        self.assertIn('sudo', step)
        self.assertIn('/var/log/fomo', step)

    def test_step_one_sets_both_directories_by_absolute_path(self):
        step = '\n'.join(_step_lines(_fresh_host_slice(), 1))
        for token in ('FOMO_LOCK_DIR', 'FOMO_STATE_DIR', 'local_settings.py', '/var/lock/fomo', 'reboot', 'mkdir -p'):
            self.assertIn(token, step)
        # unattended.py builds Path(settings.FOMO_LOCK_DIR) with no expanduser, so a "~/" value would make a
        # literal "~" directory and every tick would fail its lock.
        self.assertNotIn('~/', step)

    def test_step_eight_still_refers_back_to_step_one(self):
        step = _collapse(_step_lines(_fresh_host_slice(), 8))
        self.assertIn('followed step 1 above', step)

    def test_the_36_08_placeholder_gate_holds(self):
        slice_lines = _fresh_host_slice()
        text = '\n'.join(slice_lines)
        for token in ("LCO_API_KEY = '<", 'NameError', 'same LCO Observation Portal'):
            self.assertIn(token, text)
        for line in slice_lines:
            self.assertIsNone(re.search(r"LCO_API_KEY = '[^<]", line), f'A real-looking key value: {line!r}')
        self.assertNotIn("FACILITIES['", text)
        for line in _page_lines():
            self.assertIsNone(
                re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-', line, re.IGNORECASE),
                f'A UUID-like string on the page: {line!r}',
            )

    def test_the_36_09_tokens_and_order_hold(self):
        slice_lines = _fresh_host_slice()
        text = '\n'.join(slice_lines)
        for token in (
            'standard output',
            'standard error',
            '2>&1',
            'check_unattended',
            'Period',
            'Grace',
            '*/15 * * * *',
            'hc-ping.com/<uuid>',
            'healthchecks.io',
            'The two failure signals',
            'sudo',
        ):
            self.assertIn(token, text)
        # The alert arithmetic lives only under "The two failure signals", never in the fresh-host section.
        self.assertNotIn('35 min', text)
        self.assertIn('35 min', RUNBOOK.read_text())
        positions = []
        for number in range(1, 10):
            start = next((i for i, line in enumerate(slice_lines) if line.startswith(f'{number}. ')), None)
            self.assertIsNotNone(start, f'Numbered step {number} is missing')
            positions.append(start)
        self.assertEqual(positions, sorted(positions))
        export_step = _first_line_index(slice_lines, 'the environment the cron daemon sees')
        self.assertLess(_first_line_index(slice_lines, 'Period'), export_step)
        self.assertLess(_first_line_index(slice_lines, 'hc-ping.com/<uuid>'), export_step)

    def test_nothing_points_to_reasoning_step_one_no_longer_holds(self):
        # FIX-17 cut the state-file fallback and the second-order-trap story out of step 1, so no passage of the
        # runbook may still send the reader there for them; step 6 states the fallback itself.
        page = _collapse(_page_lines())
        self.assertNotIn('the fallback described in step 1', page)
        self.assertNotIn('and the reasoning behind it', page)
        step_six = _collapse(_step_lines(_fresh_host_slice(), 6))
        self.assertIn('fallback', step_six)
        self.assertIn('temp directory', step_six)
