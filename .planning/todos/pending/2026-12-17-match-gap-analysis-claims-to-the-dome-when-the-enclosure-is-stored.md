---
created: 2026-12-18T15:55:48.000Z
title: Match gap-analysis claims to the dome when the enclosure is stored
area: campaign-gap
severity: minor
files:
  - solsys_code/campaign_gap.py
  - solsys_code/campaign_attribution.py
  - solsys_code/tests/test_campaign_gap.py
---

## Problem

Phase 42.1 (FIX-18) made the coverage-gap analysis match an observation to the telescopes of its own site and
aperture class, through `campaign_attribution.LCO_SITE_CLASS_OBSCODES`. The match is on the (site, aperture
class) pair, not the dome (Phase 42.1 decision D-19). A COJ 1-metre observation therefore closes the gap at
both Q63 and Q64, and an LSC 1-metre observation at W85, W86 and W87, even though it was taken on one dome
only. An observation on one dome can close a gap at its sibling dome's obscode.

Every observed record on the developer database had an enclosure stored in `parameters['observed_enclosure']`
on 2026-12-17, so the information to do better is already there.

## Solution

Add a table from (site, enclosure, telescope) to one obscode, used when a record stores
`parameters['observed_enclosure']`, and fall back to the pair-level set when it does not (or when the triple is
not in the table). The match in `campaign_gap.observation_site_obscodes()` would then return a one-element set
for a record with a known enclosure.

Each list needs the developer's confirmation before it is added; nothing is inferred from an MPC name (the rule
in `campaign_attribution.py` above `LCO_SITE_CLASS_OBSCODES`). The 1-metre enclosure mapping from LCO's published
site table (research for Phase 42.1, fetched 2026-12-17) is the starting point:

| Site | Enclosure | Obscode |
|------|-----------|---------|
| coj  | doma      | Q63     |
| coj  | domb      | Q64     |
| lsc  | doma      | W85     |
| lsc  | domb      | W86     |
| lsc  | domc      | W87     |
| cpt  | doma      | K91     |
| cpt  | domb      | K92     |
| cpt  | domc      | K93     |
| elp  | doma      | V37     |
| elp  | domb      | V39     |
| tfn  | doma      | Z31     |
| tfn  | domb      | Z24     |

The 0.4-metre telescopes are keyed by (site, enclosure, telescope) in the same LCO table (for example
`coj / clma / 0m4a` is Q58 and `coj / clma / 0m4b` is Q59); see `42.1-RESEARCH.md`, section "Candidate obscodes
for the 0.4-metre telescopes (evidence)", for all twelve.

Deferred by Phase 42.1 decision D-19 on 2026-12-17: that phase built the pair-level match and its tests only.
Changing the rule also changes the runbook's gap section ("Site assignment for an observation") and its
troubleshooting entry "The gap page counts one observation at every telescope of its site".
