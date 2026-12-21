"""
Guards the project's copy of TOM Toolkit's target detail template against drifting from the original.

``src/templates/tom_targets/target_detail.html`` is a whole copy of the TOM Toolkit template with a few lines
changed. Templates in ``DIRS`` win over app templates, so after a tomtoolkit upgrade the copy would go on
shadowing the new template, and upstream fixes or new tabs would never appear. The test here fails when the
installed template differs from the copy in anything but the lines the copy is meant to change.
"""

import difflib
import re
from importlib.metadata import version
from pathlib import Path

import tom_targets
from django.conf import settings
from django.test import SimpleTestCase

UPSTREAM = Path(tom_targets.__file__).parent / 'templates' / 'tom_targets' / 'target_detail.html'
OVERRIDE = Path(settings.TEMPLATES[0]['DIRS'][0]) / 'tom_targets' / 'target_detail.html'

# The lines in which the override is meant to differ from the installed template, besides its leading comment
ADDED = [
    '{% load visibility_extras %}',
    "{% elif object.type == 'NON_SIDEREAL' %}",
    '{% nonsidereal_target_plan %}',
]
REMOVED = [
    "{% elif target.type == 'NON_SIDEREAL' %}",
    '<p>Airmass plotting for non-sidereal targets is not currently supported. If you would like to add this '
    'functionality, please check out the <a href="https://github.com/TOMToolkit/tom_nonsidereal_airmass" '
    'target="_blank">non-sidereal airmass plugin.</a></p>',
]


def template_changes(upstream, override):
    """
    The lines added to and removed from the text ``upstream`` to give the text ``override``, without their
    indentation. The override's leading ``{% comment %}`` block is not counted.
    """
    override = re.sub(r'{% comment %}.*?{% endcomment %}\n', '', override, count=1, flags=re.DOTALL)
    upstream_lines, override_lines = upstream.splitlines(), override.splitlines()
    added, removed = [], []
    matcher = difflib.SequenceMatcher(None, upstream_lines, override_lines, autojunk=False)
    for tag, upstream_start, upstream_end, override_start, override_end in matcher.get_opcodes():
        if tag != 'equal':
            removed += [line.strip() for line in upstream_lines[upstream_start:upstream_end]]
            added += [line.strip() for line in override_lines[override_start:override_end]]
    return added, removed


class TestTargetDetailOverride(SimpleTestCase):
    def test_override_differs_from_the_installed_template_only_in_the_plan_tab(self):
        added, removed = template_changes(UPSTREAM.read_text(), OVERRIDE.read_text())

        message = (
            f'{OVERRIDE} is out of step with the template of tomtoolkit {version("tomtoolkit")} ({UPSTREAM}). '
            'Copy the upstream changes into the override, keeping the lines listed in ADDED, and update ADDED '
            'and REMOVED in this test if the Plan tab itself changed upstream.'
        )
        self.assertEqual(added, ADDED, message)
        self.assertEqual(removed, REMOVED, message)

    def test_a_change_upstream_is_noticed(self):
        upstream = UPSTREAM.read_text()
        changed = upstream.replace('{% block title %}', '{% block title %}New: ', 1)
        self.assertNotEqual(changed, upstream)

        added, removed = template_changes(changed, OVERRIDE.read_text())

        self.assertNotEqual((added, removed), (ADDED, REMOVED))
