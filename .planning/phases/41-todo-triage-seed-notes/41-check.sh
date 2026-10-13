#!/usr/bin/env bash
# Phase 41 (Todo Triage & Seed Notes) validation checks.
#
# This phase changes no code, so the checks are plain shell and `python3 -I` over planning files and git
# state. They never import Django or solsys_code and never open src/fomo_db.sqlite3 (it is only hashed).
#
# Usage: bash 41-check.sh <id>... | all
#   ids: V1 V2 V3 V3p V3f V4 V5 V5s V5b V6 V7 V8 V9 V10 V11
# Output: `OK <id>` when a check passes, else one `FAIL <id> <item> <why>` line per problem. `all` runs
# V1 V2 V3 V4 V5 V5b V6 V7 V8 V9 V10 V11 and prints `ALL OK` last when nothing failed.
# Exit status: 0 all passed, 1 at least one FAIL line, 2 setup failure or unknown id.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2

# Pins, written once and never edited afterwards.
BASE=bc957ab8dfcb4b33bd31f4f8041ba461036b963c
DB_SHA256=69d56871f11086965bd43b2a0580298ed57e0cc9a09655ab44d0c30d9269e7a3

gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }

P=.planning/todos/pending
C=.planning/todos/completed
T=.planning/v2.5-TRIAGE.md
S=.planning/seeds/SEED-261007-5pe-proposal-centric-model-a-fomo-proposal-record-linking-watche.md
D=.planning/debug/cancelled-cadence-and-expired-record-events.md
R=.planning/REQUIREMENTS.md
M=.planning/ROADMAP.md
ST=.planning/STATE.md
NEW=2026-10-12-cancelled-cadences-leave-one-calendar-event-per-request-wind.md
D08=2026-10-07-a-failed-or-aborted-record-keeps-its-last-scheduled-window-i.md

# The four already-fixed todos, in the order of the Closed table, with the token each Closed section must name.
CLOSED4=(
  2026-10-08-cache-telescope-runs-sun-event-and-speed-up-the-test-suite.md
  2026-10-02-run-pre-executed-demo-notebooks-against-a-scratch-db-copy-ne.md
  2026-10-07-isolate-the-campaign-table-query-count-test-from-the-shared.md
  2026-09-01-skip-sun-event-computation-for-already-existing-reconciler-n.md
)
CLOSED4_TOK=(SPEED-01 WARN-05 SPEED-03 _reconcile_classical_nights)

PARK2=(
  2026-09-01-add-ttl-cache-to-attribution-banner-count.md
  2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md
)

# The 13 fix-now files in 41-CONTEXT.md order: index k (1-based) is FIX-k.
FIXNOW13=(
  2026-09-01-guard-attribution-dismiss-action-with-is-offered-candidate.md
  2026-10-07-delete-the-reconciler-s-own-stale-run-pk-container-on-a-cont.md
  2026-10-07-explain-campaignrun-telescope-class-setting-it-on-a-site-res.md
  2026-10-07-say-in-watchedproposal-attributed-to-help-text-and-the-runbo.md
  2026-10-07-decide-whether-campaignrun-run-status-needs-an-awarded-and-i.md
  2026-10-07-mark-site-lookups-as-not-attempted-in-project-observation-ca.md
  2026-10-02-load-telescope-runs-skip-comment-lines-and-warn-on-a-bare-pr.md
  2026-10-07-report-system-link-outcomes-in-the-discovery-step-s-tick-sum.md
  2026-10-07-give-the-campaign-gap-analysis-a-start-end-date-control.md
  2026-10-07-show-a-proposal-level-unused-nights-figure-once-per-proposal.md
  2026-09-30-fetch-lco-observation-blocks-in-bulk-per-proposal.md
  2026-10-07-keep-a-request-s-site-restriction-and-show-it-in-the-event-t.md
  2026-10-07-link-each-campaign-table-row-to-its-run-or-give-the-target-i.md
)

# ---------------------------------------------------------------------------------------------------------
# Setup guard and shared helpers
# ---------------------------------------------------------------------------------------------------------
BASELINE=()
ALL=()

setup_guard() {
  if ! git merge-base --is-ancestor "$BASE" HEAD 2>/dev/null; then
    echo "FAIL setup BASE $BASE is not an ancestor of HEAD"
    exit 2
  fi
  mapfile -t BASELINE < <(git ls-tree --name-only "$BASE" "$P/" | grep '\.md$' | sed 's|.*/||' | sort)
  if [ "${#BASELINE[@]}" -ne 20 ]; then
    echo "FAIL setup expected 20 todo files in $P/ at $BASE, found ${#BASELINE[@]}"
    exit 2
  fi
  ALL=("${BASELINE[@]}" "$NEW")
  ALLN=$(printf '%s\n' "${ALL[@]}")
  CLOSED4N=$(printf '%s\n' "${CLOSED4[@]}")
  PARK2N=$(printf '%s\n' "${PARK2[@]}")
  FIXNOW13N=$(printf '%s\n' "${FIXNOW13[@]}")
  export ALLN CLOSED4N PARK2N FIXNOW13N
}

FAILS=0
_F0=0
fail() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
ck_begin() { _F0=$FAILS; }
ck_end() { if [ "$FAILS" -eq "$_F0" ]; then echo "OK $1"; fi; return 0; }

# Exact-line and line-prefix counters (always print a number).
count_exact() { grep -cxF -- "$2" "$1" 2>/dev/null || true; }
count_prefix() { awk -v p="$2" 'index($0, p) == 1 { n++ } END { print n + 0 }' "$1" 2>/dev/null; }

# The frontmatter block (lines between the first two `---` lines), read from stdin.
fm() { awk 'NR == 1 { if ($0 != "---") exit; next } $0 == "---" { exit } { print }'; }

in_baseline() { local f; for f in "${BASELINE[@]}"; do [ "$f" = "$1" ] && return 0; done; return 1; }

# The commit a todo's baseline text is read from: BASE, or for the new todo the commit that added it to pending/.
base_for() {
  if in_baseline "$1"; then echo "$BASE"; else git log --diff-filter=A --format=%H -- "$P/$1" | tail -1; fi
}

# is_prefix <commit> <path at that commit> <current file>: the old content is a byte prefix of the current one.
is_prefix() {
  local bsz csz
  bsz=$(git cat-file -s "$1:$2" 2>/dev/null) || return 1
  csz=$(wc -c < "$3") || return 1
  [ "$csz" -ge "$bsz" ] && git show "$1:$2" | cmp -s -n "$bsz" - "$3"
}

# Commit time of the first commit whose file contains the needle (empty when there is none).
first_ct() { git log --format=%ct -S"$1" -- "$2" 2>/dev/null | tail -1; }

# The disposition rows of the triage note as tab-separated fields: file-or-"Phase 999.1"-or-"-", disposition,
# FIX id or an em dash, reason, item cell.
t_rows() {
  python3 -I - "$T" <<'PY'
import re
import sys

pat = re.compile(r'^\| ([^|]+) \| (closed: already fixed|fix now|park|drop) \| (FIX-[0-9]{2}|—) \| ([^|]+) \|$')
with open(sys.argv[1], encoding='utf-8') as fh:
    for line in fh:
        m = pat.match(line.rstrip('\n'))
        if not m:
            continue
        item, disp, fix, reason = (g.strip() for g in m.groups())
        f = re.search(r'`(\d{4}-\d{2}-\d{2}-[a-z0-9-]+\.md)`', item)
        kind = f.group(1) if f else ('Phase 999.1' if item.startswith('Phase 999.1') else '-')
        print('\t'.join([kind, disp, fix, reason, item]))
PY
}

# FIX ids of the triage note, one per line, sorted.
t_fix_ids() { t_rows | awk -F'\t' '$3 != "—" { print $3 }' | sort -u; }

# ---------------------------------------------------------------------------------------------------------
# V1 (TRIAGE-01): the triage note has one valid row per item
# ---------------------------------------------------------------------------------------------------------
V1() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V1 $T does not exist"; ck_end V1; return; fi
  local out l
  out=$(python3 -I - "$T" <<'PY'
import os
import re
import sys

pat = re.compile(r'^\| ([^|]+) \| (closed: already fixed|fix now|park|drop) \| (FIX-[0-9]{2}|—) \| ([^|]+) \|$')
rows = []
with open(sys.argv[1], encoding='utf-8') as fh:
    for line in fh:
        m = pat.match(line.rstrip('\n'))
        if m:
            item, disp, fix, reason = (g.strip() for g in m.groups())
            rows.append({'item': item, 'disp': disp, 'fix': fix})


def lst(name):
    return [x for x in os.environ[name].split('\n') if x]


errs = []
if len(rows) != 22:
    errs.append(f'the note has {len(rows)} disposition rows, expected 22')
for name in lst('ALLN'):
    n = sum(1 for r in rows if f'`{name}`' in r['item'])
    if n != 1:
        errs.append(f'{name} appears in {n} disposition rows, expected exactly 1')
n999 = sum(1 for r in rows if r['item'].startswith('Phase 999.1'))
if n999 != 1:
    errs.append(f'Phase 999.1 has {n999} disposition rows, expected exactly 1')


def row_for(name):
    for r in rows:
        if f'`{name}`' in r['item']:
            return r
    return None


for name in lst('CLOSED4N'):
    r = row_for(name)
    if r and not (r['disp'] == 'closed: already fixed' and r['fix'] == '—'):
        errs.append(f"{name} must be 'closed: already fixed' with an em dash, found {r['disp']} / {r['fix']}")
for k, name in enumerate(lst('FIXNOW13N'), start=1):
    r = row_for(name)
    if r and not (r['disp'] == 'fix now' and r['fix'] == f'FIX-{k:02d}'):
        errs.append(f"{name} must be 'fix now' with FIX-{k:02d}, found {r['disp']} / {r['fix']}")
for name in lst('PARK2N'):
    r = row_for(name)
    if r and not (r['disp'] == 'park' and r['fix'] == '—'):
        errs.append(f"{name} must be 'park' with an em dash, found {r['disp']} / {r['fix']}")
for r in rows:
    if r['disp'] == 'fix now' and r['fix'] == '—':
        errs.append(f"{r['item']} is 'fix now' with no FIX id")
    if r['disp'] != 'fix now' and r['fix'] != '—':
        errs.append(f"{r['item']} is '{r['disp']}' but carries {r['fix']}")
ids = [r['fix'] for r in rows if r['fix'] != '—']
if len(set(ids)) != len(ids):
    errs.append('FIX ids are not unique')
if sorted(set(ids)) != [f'FIX-{i:02d}' for i in range(1, len(set(ids)) + 1)]:
    errs.append('FIX ids do not run contiguously FIX-01..FIX-N')
for e in errs:
    print(e)
PY
)
  if [ -n "$out" ]; then
    while IFS= read -r l; do fail "V1 $l"; done <<< "$out"
  fi
  ck_end V1
}

# ---------------------------------------------------------------------------------------------------------
# V2 (TRIAGE-01): closed and dropped todos are in completed/ with one Closed section
# ---------------------------------------------------------------------------------------------------------
# closed_file_check <file> <token> <disposition>: reports at most one problem per file.
closed_file_check() {
  local f=$1 tok=$2 disp=$3 cf bc fmb fmc sec
  cf="$C/$f"
  if [ ! -f "$cf" ]; then fail "V2 $f is not in completed/"; return; fi
  if [ -e "$P/$f" ]; then fail "V2 $f is still in pending/"; return; fi
  if [ "$(count_prefix "$cf" '## Closed (')" != 1 ]; then fail "V2 $f needs exactly one '## Closed (' line"; return; fi
  bc=$(base_for "$f")
  if [ -z "$bc" ]; then fail "V2 $f has no baseline commit to compare its frontmatter with"; return; fi
  fmb=$(git show "$bc:$P/$f" 2>/dev/null | fm)
  fmc=$(fm < "$cf")
  if [ -z "$fmb" ] || [ "$fmb" != "$fmc" ]; then fail "V2 $f frontmatter differs from the one at $bc"; return; fi
  sec=$(awk 'index($0, "## Closed (") == 1 { p = 1 } p { print }' "$cf")
  if [ -n "$tok" ]; then
    if ! grep -qF -- "$tok" <<< "$sec"; then fail "V2 $f Closed section does not name '$tok'"; fi
  elif [ "$disp" = drop ]; then
    if ! grep -q '^Dropped:' <<< "$sec"; then fail "V2 $f Closed section has no line starting 'Dropped:'"; fi
  else
    if ! grep -q '^Closed: ' <<< "$sec"; then fail "V2 $f Closed section has no line starting 'Closed: '"; fi
  fi
}

V2() {
  ck_begin
  grep -qF 'lru_cache(maxsize=4096)' solsys_code/telescope_runs.py 2>/dev/null \
    || fail "V2 fact: solsys_code/telescope_runs.py lacks lru_cache(maxsize=4096)"
  grep -qF 'LocMemCache' src/fomo/settings.py 2>/dev/null \
    || fail "V2 fact: src/fomo/settings.py lacks LocMemCache"
  grep -qF 'def setup_scratch_django' docs/notebooks/fomo_nb_utils.py 2>/dev/null \
    || fail "V2 fact: docs/notebooks/fomo_nb_utils.py lacks def setup_scratch_django"
  grep -qF '_mint_fields' solsys_code/allocation_projector.py 2>/dev/null \
    || fail "V2 fact: solsys_code/allocation_projector.py lacks _mint_fields"
  grep -qF '_span_needs_remint' solsys_code/allocation_projector.py 2>/dev/null \
    || fail "V2 fact: solsys_code/allocation_projector.py lacks _span_needs_remint"
  local hits
  hits=$(grep -rn --include='*.py' 'def _reconcile_classical_nights' solsys_code 2>/dev/null | grep -v '/tests/' || true)
  [ -z "$hits" ] || fail "V2 fact: the removed _reconcile_classical_nights is defined again: $hits"

  local -A seen=()
  local i f disp kind fix reason item
  for i in "${!CLOSED4[@]}"; do
    seen[${CLOSED4[$i]}]=1
    closed_file_check "${CLOSED4[$i]}" "${CLOSED4_TOK[$i]}" "closed: already fixed"
  done
  if [ -f "$T" ]; then
    while IFS=$'\t' read -r kind disp fix reason item; do
      case "$kind" in *.md) ;; *) continue ;; esac
      [ "$disp" = "closed: already fixed" ] || [ "$disp" = drop ] || continue
      [ -z "${seen[$kind]:-}" ] || continue
      seen[$kind]=1
      closed_file_check "$kind" "" "$disp"
    done < <(t_rows)
  fi
  ck_end V2
}

# ---------------------------------------------------------------------------------------------------------
# V3p / V3f / V3 (TRIAGE-01, TRIAGE-02): parked and fix-now todos carry one Triage section
# ---------------------------------------------------------------------------------------------------------
# triage_pred <label> <file> <expected Disposition line> <base commit> [expected reason]
triage_pred() {
  local label=$1 f=$2 want=$3 bc=$4 reason=${5-} p="$P/$2" dn actual
  if [ ! -f "$p" ]; then fail "$label $f is not in pending/"; return; fi
  [ "$(count_exact "$p" '## Triage (Phase 41)')" = 1 ] || fail "$label $f needs exactly one '## Triage (Phase 41)' line"
  dn=$(count_prefix "$p" 'Disposition:')
  if [ "$dn" != 1 ]; then
    fail "$label $f needs exactly one Disposition: line, found $dn"
  elif [ "$(count_exact "$p" "$want")" != 1 ]; then
    fail "$label $f Disposition line is not exactly '$want'"
  fi
  [ "$(count_prefix "$p" 'Reason: ')" = 1 ] || fail "$label $f needs exactly one 'Reason: ' line"
  [ "$(count_prefix "$p" 'Decided: ')" = 1 ] || fail "$label $f needs exactly one 'Decided: ' line"
  if [ -n "$reason" ]; then
    actual=$(grep -m1 '^Reason: ' "$p" | sed 's/^Reason: //; s/^[[:space:]]*//; s/[[:space:]]*$//')
    [ "$actual" = "$reason" ] || fail "$label $f Reason text differs from the triage note row"
  fi
  if [ -z "$bc" ] || ! is_prefix "$bc" "$P/$f" "$p"; then
    fail "$label $f content at ${bc:-<no baseline commit>} is not a byte prefix of the current file"
  fi
}

V3p() {
  ck_begin
  local f
  for f in "${PARK2[@]}"; do triage_pred V3p "$f" 'Disposition: park' "$BASE"; done
  ck_end V3p
}

V3f() {
  ck_begin
  local k nn
  for k in $(seq 1 13); do
    nn=$(printf '%02d' "$k")
    triage_pred "V3f FIX-$nn" "${FIXNOW13[k-1]}" "Disposition: fix now → FIX-$nn, Phase 41.1" "$BASE"
  done
  ck_end V3f
}

V3() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V3 $T does not exist"; ck_end V3; return; fi
  local kind disp fix reason item want label
  while IFS=$'\t' read -r kind disp fix reason item; do
    case "$kind" in *.md) ;; *) continue ;; esac
    case "$disp" in
      "fix now") want="Disposition: fix now → $fix, Phase 41.1"; label="V3 $fix" ;;
      park) want="Disposition: park"; label="V3" ;;
      *) continue ;;
    esac
    triage_pred "$label" "$kind" "$want" "$(base_for "$kind")" "$reason"
  done < <(t_rows)
  ck_end V3
}

# ---------------------------------------------------------------------------------------------------------
# V4 (TRIAGE-02): the FIX requirements and their traceability rows
# ---------------------------------------------------------------------------------------------------------
V4() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V4 $T does not exist"; ck_end V4; return; fi
  local out l
  out=$(python3 -I - "$T" "$R" "$D" <<'PY'
import re
import subprocess
import sys

t_path, r_path, d_path = sys.argv[1:4]
pat = re.compile(r'^\| ([^|]+) \| (closed: already fixed|fix now|park|drop) \| (FIX-[0-9]{2}|—) \| ([^|]+) \|$')
rows = []
with open(t_path, encoding='utf-8') as fh:
    for line in fh:
        m = pat.match(line.rstrip('\n'))
        if m:
            item, disp, fix, reason = (g.strip() for g in m.groups())
            f = re.search(r'`(\d{4}-\d{2}-\d{2}-[a-z0-9-]+\.md)`', item)
            kind = f.group(1) if f else ('999.1' if item.startswith('Phase 999.1') else '')
            rows.append({'fix': fix, 'key': kind})
t_ids = sorted({r['fix'] for r in rows if r['fix'] != '—'})
n = len(t_ids)
errs = []
if n < 13:
    errs.append(f'the triage note has {n} FIX ids, expected at least 13')
with open(r_path, encoding='utf-8') as fh:
    text = fh.read()
lines = text.split('\n')

heads = [i for i, ln in enumerate(lines) if ln.startswith('### Triage fixes (FIX)')]
if len(heads) != 1:
    errs.append(f'{r_path} has {len(heads)} lines starting "### Triage fixes (FIX)", expected 1')
else:
    tri = [i for i, ln in enumerate(lines) if ln.startswith('### Todo triage (TRIAGE)')]
    v2 = [i for i, ln in enumerate(lines) if ln.startswith('## v2 Requirements')]
    if not tri or heads[0] < tri[0]:
        errs.append('the FIX section is not after "### Todo triage (TRIAGE)"')
    if not v2 or heads[0] > v2[0]:
        errs.append('the FIX section is not before "## v2 Requirements"')

req_re = re.compile(r'^- \[[ x]\] \*\*(FIX-[0-9]{2})\*\*: ')
reqs = {}
req_count = 0
for ln in lines:
    m = req_re.match(ln)
    if m:
        req_count += 1
        reqs[m.group(1)] = ln
if req_count != n:
    errs.append(f'{req_count} FIX requirement lines, expected {n}')
if sorted(reqs) != t_ids:
    errs.append('the FIX requirement ids differ from the triage note ids')

tr_re = re.compile(r'^\| (FIX-[0-9]{2}) \| Phase 41\.1 \| (Pending|Complete) \|$')
tr_ids = []
tr_idx = []
for i, ln in enumerate(lines):
    m = tr_re.match(ln)
    if m:
        tr_ids.append(m.group(1))
        tr_idx.append(i)
if len(tr_ids) != n:
    errs.append(f'{len(tr_ids)} FIX traceability rows, expected {n}')
if sorted(tr_ids) != t_ids:
    errs.append('the FIX traceability ids differ from the triage note ids')
t3 = [i for i, ln in enumerate(lines) if ln.startswith('| TRIAGE-03 |')]
rv = [i for i, ln in enumerate(lines) if ln.startswith('| REVERIFY-01 |')]
if not t3 or not rv:
    errs.append('the TRIAGE-03 or REVERIFY-01 traceability row is missing')
else:
    for i in tr_idx:
        if not (t3[0] < i < rv[0]):
            errs.append('a FIX traceability row is outside the TRIAGE-03..REVERIFY-01 span')
            break

for r in rows:
    if r['fix'] != '—' and r['key'] and r['fix'] in reqs and r['key'] not in reqs[r['fix']]:
        errs.append(f"{r['fix']} requirement line does not name {r['key']}")

for needle in (f'v1 requirements: {27 + n} total', f'Mapped to phases: {27 + n} (', f'Phase 41.1: {n}'):
    if needle not in text:
        errs.append(f'{r_path} does not contain "{needle}"')


def first_ct(needle, path):
    out = subprocess.run(['git', 'log', '--format=%ct', '-S' + needle, '--', path], capture_output=True, text=True)
    vals = out.stdout.split()
    return int(vals[-1]) if vals else None


r_ct = first_ct('### Triage fixes (FIX)', r_path)
d_ct = first_ct('approval:', d_path)
if r_ct is None:
    errs.append('no commit adds the FIX section to REQUIREMENTS.md yet')
if d_ct is None:
    errs.append('no commit adds "approval:" to the debug note yet')
if r_ct is not None and d_ct is not None and r_ct < d_ct:
    errs.append('the FIX section was committed before the debug note was approved')
for e in errs:
    print(e)
PY
)
  if [ -n "$out" ]; then
    while IFS= read -r l; do fail "V4 $l"; done <<< "$out"
  fi
  ck_end V4
}

# ---------------------------------------------------------------------------------------------------------
# V5s / V5 (TRIAGE-02): Phase 41.1 exists once and is finished
# ---------------------------------------------------------------------------------------------------------
_v5s_body() {
  gsd_run roadmap get-phase 41.1 2>/dev/null | grep -q '"found": true' \
    || fail "V5s roadmap get-phase 41.1 does not report found: true"
  local dirs d
  dirs=$(ls -d .planning/phases/41.1-*/ 2>/dev/null | wc -l)
  if [ "$dirs" != 1 ]; then
    fail "V5s expected exactly one .planning/phases/41.1-*/ directory, found $dirs"
  else
    d=$(ls -d .planning/phases/41.1-*/)
    git ls-files --error-unmatch "${d}.gitkeep" > /dev/null 2>&1 || fail "V5s ${d}.gitkeep is not tracked"
  fi
  if ls -d .planning/phases/41.2-* > /dev/null 2>&1; then fail "V5s a 41.2 phase directory exists"; fi
  [ "$(count_prefix "$M" '### Phase 41.1:')" = 1 ] || fail "V5s $M needs exactly one line starting '### Phase 41.1:'"
  [ "$(count_prefix "$M" '### Phase 41.2')" = 0 ] || fail "V5s $M has a '### Phase 41.2' line"
  local sect id
  sect=$(awk 'index($0, "### Phase 41.1:") == 1 { p = 1 } index($0, "### Phase 42:") == 1 { p = 0 } p' "$M")
  if [ -f "$T" ]; then
    while IFS= read -r id; do
      grep -Eq "(^|[^A-Za-z0-9-])${id}([^A-Za-z0-9-]|\$)" <<< "$sect" || fail "V5s the 41.1 section does not name $id"
    done < <(t_fix_ids)
  else
    fail "V5s $T does not exist, so the FIX ids cannot be compared"
  fi
  grep -qF 'v2.5-TRIAGE.md' <<< "$sect" || fail "V5s the 41.1 section does not mention v2.5-TRIAGE.md"
  grep -q '^\*\*Requirements\*\*:' <<< "$sect" || fail "V5s the 41.1 section has no **Requirements**: line"
  grep -q '^\*\*Plans\*\*: TBD' <<< "$sect" || fail "V5s the 41.1 section has no **Plans**: TBD line"
  grep -qF 'Urgent work - to be planned' <<< "$sect" && fail "V5s the 41.1 section still has the Goal placeholder"
  grep -qF '**Requirements**: TBD' <<< "$sect" && fail "V5s the 41.1 section still has the TBD Requirements placeholder"
  grep -qF 'TBD (run /gsd-plan-phase' <<< "$sect" && fail "V5s the 41.1 section still has the TBD plan bullet"
  local m_ct d_ct
  m_ct=$(first_ct '### Phase 41.1:' "$M")
  d_ct=$(first_ct 'approval:' "$D")
  if [ -z "$m_ct" ]; then
    fail "V5s no commit adds '### Phase 41.1:' to $M yet"
  elif [ -z "$d_ct" ]; then
    fail "V5s no commit adds 'approval:' to $D yet"
  elif [ "$m_ct" -lt "$d_ct" ]; then
    fail "V5s the 41.1 roadmap entry was committed before the debug note was approved"
  fi
  return 0
}

V5s() { ck_begin; _v5s_body; ck_end V5s; }

_line_of() { grep -nE -m1 -- "$2" "$1" | cut -d: -f1; }

V5() {
  ck_begin
  _v5s_body
  local nb b41 b42 b411 nr r41 r42 r411 ex cov cp st_cnt n_md n_bul f
  nb=$(grep -cE '^- \[ \] \*\*Phase 41\.1: ' "$M" || true)
  if [ "$nb" != 1 ]; then
    fail "V5 expected exactly one '- [ ] **Phase 41.1: ' checklist bullet, found $nb"
  else
    b41=$(_line_of "$M" '^- \[[ x]\] \*\*Phase 41: ')
    b42=$(_line_of "$M" '^- \[[ x]\] \*\*Phase 42: ')
    b411=$(_line_of "$M" '^- \[ \] \*\*Phase 41\.1: ')
    if [ -z "$b41" ] || [ -z "$b42" ] || [ "$b411" -le "$b41" ] || [ "$b411" -ge "$b42" ]; then
      fail "V5 the Phase 41.1 checklist bullet is not between the Phase 41 and Phase 42 bullets"
    fi
  fi
  nr=$(grep -c '^| 41\.1\. ' "$M" || true)
  if [ "$nr" != 1 ]; then
    fail "V5 expected exactly one progress row starting '| 41.1. ', found $nr"
  else
    r41=$(_line_of "$M" '^\| 41\. ')
    r42=$(_line_of "$M" '^\| 42\. ')
    r411=$(_line_of "$M" '^\| 41\.1\. ')
    if [ -z "$r41" ] || [ -z "$r42" ] || [ "$r411" -le "$r41" ] || [ "$r411" -ge "$r42" ]; then
      fail "V5 the 41.1 progress row is not between the 41. and 42. rows"
    fi
  fi
  ex=$(grep -F '**Execution Order:**' "$M" | head -1)
  grep -qF '41 → 41.1 (inserted) → 42' <<< "$ex" || fail "V5 the Execution Order line lacks '41 → 41.1 (inserted) → 42'"
  cov=$(awk 'index($0, "## Current Milestone") == 1 { p = 1; next } /^## / { p = 0 } p && index($0, "Coverage:") == 1 { print }' "$M")
  grep -qF '→ 41.1' <<< "$cov" || fail "V5 the coverage line under '## Current Milestone' lacks '→ 41.1'"
  gsd_run roadmap validate 2> /dev/null | grep -q '"warnings": \[\]' || fail "V5 gsd_run roadmap validate reports warnings"
  st_cnt=$(count_prefix "$ST" '- Phase 41.1 inserted after Phase 41')
  [ "$st_cnt" = 1 ] || fail "V5 $ST needs exactly one line starting '- Phase 41.1 inserted after Phase 41', found $st_cnt"
  cp=$(sed -n 's/^current_phase: *//p' "$ST" | head -1)
  if [ "$cp" = "41.1" ] && grep -qE '^- \[ \] \*\*Phase 41: ' "$M"; then
    fail "V5 $ST current_phase is 41.1 while the Phase 41 roadmap bullet is still unchecked"
  fi
  n_md=$(ls "$P"/*.md 2> /dev/null | wc -l)
  n_bul=$(awk 'index($0, "### Pending Todos") == 1 { p = 1; next } /^#/ { p = 0 } p && index($0, "- [") == 1 { n++ } END { print n + 0 }' "$ST")
  [ "$n_bul" = "$n_md" ] || fail "V5 $ST Pending Todos has $n_bul bullets for $n_md files in pending/"
  for f in "$P"/*.md; do
    [ -e "$f" ] || continue
    awk 'index($0, "### Pending Todos") == 1 { p = 1; next } /^#/ { p = 0 } p' "$ST" | grep -qF -- "${f##*/}" \
      || fail "V5 $ST Pending Todos does not name ${f##*/}"
  done
  ck_end V5
}

# ---------------------------------------------------------------------------------------------------------
# V5b (TRIAGE-01): backlog Phase 999.1 handled to match its disposition
# ---------------------------------------------------------------------------------------------------------
V5b() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V5b $T does not exist"; ck_end V5b; return; fi
  local disp blk
  disp=$(t_rows | awk -F'\t' '$1 == "Phase 999.1" { print $2 }' | head -1)
  case "$disp" in
    "fix now" | drop)
      [ "$(count_prefix "$M" '### Phase 999.1')" = 0 ] || fail "V5b $M still has a '### Phase 999.1' block although 999.1 is '$disp'"
      grep -qx '## Backlog' "$M" || fail "V5b $M lost its '## Backlog' heading"
      if [ "$disp" = "fix now" ]; then
        awk 'index($0, "### Phase 41.1:") == 1 { p = 1 } index($0, "### Phase 42:") == 1 { p = 0 } p' "$M" | grep -qF '999.1' \
          || fail "V5b the 41.1 section does not mention 999.1"
      fi
      ;;
    park)
      blk=$(awk 'index($0, "### Phase 999.1") == 1 { p = 1; print; next } p && /^##/ { p = 0 } p' "$M")
      if [ -z "$blk" ]; then
        fail "V5b the '### Phase 999.1' block is missing although 999.1 is parked"
      else
        grep -q '^- Triage (Phase 41): parked — ' <<< "$blk" || fail "V5b the 999.1 block has no '- Triage (Phase 41): parked — ' line"
      fi
      ;;
    *) fail "V5b the triage note has no usable Phase 999.1 row (found '$disp')" ;;
  esac
  ck_end V5b
}

# ---------------------------------------------------------------------------------------------------------
# V6 (TRIAGE-03): the two seed lines
# ---------------------------------------------------------------------------------------------------------
V6() {
  ck_begin
  local rel='**Expected release:** none announced; per-user proposal selection on `LCOFacility` is under consideration with no date'
  local who='**Who is driving a proposal model:** no one upstream'
  local n_rel n_who o w r h a d
  if [ ! -f "$S" ]; then fail "V6 $S does not exist"; ck_end V6; return; fi
  n_rel=$(grep -cF -- "$rel" "$S" || true)
  n_who=$(grep -cF -- "$who" "$S" || true)
  [ "$n_rel" = 1 ] || fail "V6 the seed has $n_rel lines with the Expected release sentence, expected 1"
  [ "$n_who" = 1 ] || fail "V6 the seed has $n_who lines with the Who-is-driving sentence, expected 1"
  o=$(grep -nF '**Outcome:**' "$S" | head -1 | cut -d: -f1)
  w=$(grep -nF '### What this means for the seed' "$S" | head -1 | cut -d: -f1)
  if [ -z "$o" ] || [ -z "$w" ]; then
    fail "V6 the seed lost its **Outcome:** bullet or its '### What this means for the seed' heading"
  else
    r=$(grep -nF -- "$rel" "$S" | head -1 | cut -d: -f1)
    h=$(grep -nF -- "$who" "$S" | head -1 | cut -d: -f1)
    if [ -n "$r" ] && { [ "$r" -le "$o" ] || [ "$r" -ge "$w" ]; }; then
      fail "V6 the Expected release bullet is not between **Outcome:** and '### What this means for the seed'"
    fi
    if [ -n "$h" ] && { [ "$h" -le "$o" ] || [ "$h" -ge "$w" ]; }; then
      fail "V6 the Who-is-driving bullet is not between **Outcome:** and '### What this means for the seed'"
    fi
  fi
  read -r a d _ < <(git diff --numstat "$BASE" -- "$S")
  if [ "${a:-}" != 2 ] || [ "${d:-}" != 0 ]; then
    fail "V6 git diff --numstat $BASE on the seed reads '${a:-none} added, ${d:-none} removed', expected 2 added, 0 removed"
  fi
  [ "$(count_exact "$S" 'status: dormant')" = 1 ] || fail "V6 the seed needs exactly one 'status: dormant' line"
  ck_end V6
}

# ---------------------------------------------------------------------------------------------------------
# V7 (all): nothing outside .planning/ changed, evidence files untracked, database untouched, no token leaked
# ---------------------------------------------------------------------------------------------------------
V7() {
  ck_begin
  local l out got s
  while IFS= read -r l; do
    [ -n "$l" ] && fail "V7 changed outside .planning since $BASE: $l"
  done < <(git diff --name-only "$BASE" -- . ':(exclude).planning')
  while IFS= read -r l; do
    [ -n "$l" ] && fail "V7 staged outside .planning: $l"
  done < <(git diff --cached --name-only -- . ':(exclude).planning')
  while IFS= read -r l; do
    [ -n "$l" ] || continue
    case "$l" in .planning/*) ;; *) fail "V7 committed outside .planning since $BASE: $l" ;; esac
  done < <(git log "$BASE"..HEAD --format= --name-only)
  while IFS= read -r l; do
    [ -n "$l" ] || continue
    case "$l" in
      proposal_KEY2026B-004.json | reqgroup_2682493.json) ;;
      *) fail "V7 untracked path outside .planning: $l" ;;
    esac
  done < <(git ls-files --others --exclude-standard -- . ':(exclude).planning')
  out=$(git ls-files -- proposal_KEY2026B-004.json reqgroup_2682493.json)
  [ -z "$out" ] || fail "V7 an evidence JSON file is tracked: $out"
  out=$(git log --all --format=%H -- proposal_KEY2026B-004.json reqgroup_2682493.json)
  [ -z "$out" ] || fail "V7 an evidence JSON file appears in git history"
  got=$(sha256sum src/fomo_db.sqlite3 2> /dev/null | cut -d' ' -f1)
  if [ "$got" != "$DB_SHA256" ]; then
    fail "V7 src/fomo_db.sqlite3 sha256 ${got:-<unreadable>} differs from the pinned $DB_SHA256 (mtime $(stat -c %y src/fomo_db.sqlite3 2> /dev/null); run_unattended pids: $(pgrep -f 'manage\.py run_unattended' | tr '\n' ' '))"
  fi
  for s in -journal -wal -shm; do
    [ ! -e "src/fomo_db.sqlite3$s" ] || fail "V7 src/fomo_db.sqlite3$s exists"
  done
  out=$(python3 -I - "$BASE" "${HOME:-/nonexistent}/tmp/phase41" <<'PY'
import ast
import os
import subprocess
import sys

base, scratch = sys.argv[1], sys.argv[2]
tok = None
try:
    with open('src/fomo/local_settings.py', encoding='utf-8') as fh:
        tree = ast.parse(fh.read())
except (OSError, SyntaxError, ValueError):
    tree = None
if tree is not None:
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Name)
                and target.id == 'LCO_API_KEY'
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and len(node.value.value) >= 16
            ):
                tok = node.value.value.encode()
if tok is None:
    print('NOTE V7 token-scan skipped: no literal LCO_API_KEY')
    sys.exit(0)
for root in ('.planning', scratch):
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                if os.path.getsize(path) > 64 * 1024 * 1024:
                    continue
                with open(path, 'rb') as fh:
                    if tok in fh.read():
                        print(f'FAIL V7 token found in {path}')
            except OSError:
                continue
log = subprocess.run(['git', 'log', '-p', f'{base}..HEAD'], capture_output=True)
if tok in log.stdout:
    print('FAIL V7 token found in git history since BASE')
PY
)
  if [ -n "$out" ]; then
    while IFS= read -r l; do
      case "$l" in
        FAIL*) echo "$l"; FAILS=$((FAILS + 1)) ;;
        *) echo "$l" ;;
      esac
    done <<< "$out"
  fi
  ck_end V7
}

# ---------------------------------------------------------------------------------------------------------
# V8 (TRIAGE-01, D-08): the debug note
# ---------------------------------------------------------------------------------------------------------
V8() {
  ck_begin
  if [ ! -f "$D" ] || ! git ls-files --error-unmatch "$D" > /dev/null 2>&1; then
    fail "V8 $D does not exist or is not tracked"
    ck_end V8
    return
  fi
  local key line re b a pg first n id ok dct tct
  [ "$(count_exact "$D" 'status: diagnosed')" = 1 ] || fail "V8 the debug note needs exactly one 'status: diagnosed' line"
  [ "$(count_exact "$D" 'files_changed: []')" = 1 ] || fail "V8 the debug note needs exactly one 'files_changed: []' line"
  for key in disposition_cancelled_cadence disposition_failed_aborted_window disposition_backlog_999_1; do
    if [ "$(count_prefix "$D" "$key: ")" != 1 ]; then
      fail "V8 the debug note needs exactly one line starting '$key: '"
      continue
    fi
    line=$(grep -m1 "^$key: " "$D")
    re="^$key: (fix now|park|drop) — .+\$"
    [[ $line =~ $re ]] || fail "V8 '$key' is not '(fix now|park|drop) — <reason>'"
  done
  b=$(sed -n 's/^db_sha256_before: *//p' "$D" | head -1 | sed 's/[[:space:]]*$//')
  a=$(sed -n 's/^db_sha256_after: *//p' "$D" | head -1 | sed 's/[[:space:]]*$//')
  if ! [[ $b =~ ^[0-9a-f]{64}$ ]] || ! [[ $a =~ ^[0-9a-f]{64}$ ]]; then
    fail "V8 db_sha256_before / db_sha256_after are missing or not 64 hex characters"
  elif [ "$b" != "$a" ] || [ "$b" != "$DB_SHA256" ]; then
    fail "V8 db_sha256_before / db_sha256_after differ from each other or from the pinned DB_SHA256"
  fi
  pg=$(sed -n 's/^portal_gets: *//p' "$D" | head -1)
  if [ -z "$pg" ]; then
    fail "V8 the debug note has no portal_gets: line"
  else
    mapfile -t ints < <(grep -oE '[0-9]+' <<< "$pg")
    first=${ints[0]:-}
    if [ -z "$first" ]; then
      fail "V8 portal_gets: has no integer"
    elif [ "$first" -ne 0 ]; then
      [ "$first" -le 10 ] || fail "V8 portal_gets: $first is more than 10"
      for id in "${ints[@]:1}"; do
        case "$id" in 48 | 51 | 54 | 104 | 189) ;; *) fail "V8 portal_gets: names record $id, outside {48, 51, 54, 104, 189}" ;; esac
      done
    fi
  fi
  grep -qF '[C]' "$D" || fail "V8 the debug note never mentions the [C] marker"
  if ! git ls-files --error-unmatch "$P/$NEW" > /dev/null 2>&1 && ! git ls-files --error-unmatch "$C/$NEW" > /dev/null 2>&1; then
    fail "V8 the new cancelled-cadence todo $NEW is not tracked in pending/ or completed/"
  fi
  if git ls-files --error-unmatch "$T" > /dev/null 2>&1; then
    dct=$(git log --diff-filter=A --format=%ct -- "$D" | tail -1)
    tct=$(git log --diff-filter=A --format=%ct -- "$T" | tail -1)
    if [ -z "$dct" ] || [ -z "$tct" ] || [ "$dct" -gt "$tct" ]; then
      fail "V8 the debug note was committed after the triage note"
    fi
  fi
  ck_end V8
}

# ---------------------------------------------------------------------------------------------------------
# V9 (TRIAGE-01): the developer approved the debug note and the triage note agrees with it
# ---------------------------------------------------------------------------------------------------------
V9() {
  ck_begin
  if [ ! -f "$D" ]; then fail "V9 $D does not exist"; ck_end V9; return; fi
  grep -qxE 'approval: (approve|amend)' "$D" || fail "V9 the debug note has no 'approval: approve' or 'approval: amend' line"
  grep -qE '^approved_at: [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$' "$D" \
    || fail "V9 the debug note has no 'approved_at: YYYY-MM-DDTHH:MM:SSZ' line"
  grep -q '^approved_by: ' "$D" || fail "V9 the debug note has no 'approved_by: ' line"
  if [ ! -f "$T" ]; then fail "V9 $T does not exist"; ck_end V9; return; fi
  local out l
  out=$(NEWF="$NEW" D08F="$D08" python3 -I - "$T" "$D" <<'PY'
import os
import re
import sys

t_path, d_path = sys.argv[1:3]
pat = re.compile(r'^\| ([^|]+) \| (closed: already fixed|fix now|park|drop) \| (FIX-[0-9]{2}|—) \| ([^|]+) \|$')
rows = {}
with open(t_path, encoding='utf-8') as fh:
    for line in fh:
        m = pat.match(line.rstrip('\n'))
        if not m:
            continue
        item, disp, fix, _reason = (g.strip() for g in m.groups())
        if f"`{os.environ['NEWF']}`" in item:
            rows['disposition_cancelled_cadence'] = (disp, fix)
        elif f"`{os.environ['D08F']}`" in item:
            rows['disposition_failed_aborted_window'] = (disp, fix)
        elif item.startswith('Phase 999.1'):
            rows['disposition_backlog_999_1'] = (disp, fix)
with open(d_path, encoding='utf-8') as fh:
    lines = fh.read().split('\n')
errs = []
order = ['disposition_cancelled_cadence', 'disposition_failed_aborted_window', 'disposition_backlog_999_1']
fix_numbers = []
for key in order:
    if key not in rows:
        errs.append(f'the triage note has no row for {key}')
        continue
    word = None
    for ln in lines:
        m = re.match(r'^' + key + r': (fix now|park|drop) — ', ln)
        if m:
            word = m.group(1)
            break
    if word is None:
        errs.append(f'the debug note has no usable {key} line')
        continue
    disp, fix = rows[key]
    if word != disp:
        errs.append(f'{key}: debug note says {word}, triage note says {disp}')
    if disp == 'fix now':
        fix_numbers.append(int(fix.split('-')[1]) if fix != '—' else -1)
if fix_numbers != list(range(14, 14 + len(fix_numbers))):
    errs.append(f'the fix-now D-08 items must carry FIX-14 upward in order, found {fix_numbers}')
for e in errs:
    print(e)
PY
)
  if [ -n "$out" ]; then
    while IFS= read -r l; do fail "V9 $l"; done <<< "$out"
  fi
  ck_end V9
}

# ---------------------------------------------------------------------------------------------------------
# V10 (TRIAGE-01): the pending count the note promises
# ---------------------------------------------------------------------------------------------------------
V10() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V10 $T does not exist"; ck_end V10; return; fi
  local lt closed want files noted
  lt=$(gsd_run list-todos --raw 2> /dev/null | tr -d '[:space:]')
  closed=$(t_rows | awk -F'\t' '($2 == "closed: already fixed" || $2 == "drop") && $1 ~ /\.md$/' | wc -l)
  want=$((${#ALL[@]} - closed))
  files=$(ls "$P"/*.md 2> /dev/null | wc -l)
  noted=$(sed -n 's/^Pending after this phase: *//p' "$T" | head -1 | grep -oE '[0-9]+' | head -1)
  [ "$lt" = "$want" ] || fail "V10 gsd_run list-todos reads '${lt:-nothing}', expected ${#ALL[@]} - $closed = $want"
  [ "$files" = "$want" ] || fail "V10 $P has $files .md files, expected $want"
  [ "$noted" = "$want" ] || fail "V10 the 'Pending after this phase:' line says '${noted:-nothing}', expected $want"
  ck_end V10
}

# ---------------------------------------------------------------------------------------------------------
# V11 (TRIAGE-01): the note states its decisions
# ---------------------------------------------------------------------------------------------------------
V11() {
  ck_begin
  if [ ! -f "$T" ]; then fail "V11 $T does not exist"; ck_end V11; return; fi
  local s
  grep -qi 'one phase' "$T" || fail "V11 the note does not say 'one phase'"
  grep -qF '41.1' "$T" || fail "V11 the note does not mention 41.1"
  grep -qi 'no 41.2' "$T" || fail "V11 the note does not say 'no 41.2'"
  for s in 'closed: already fixed' 'fix now' 'park' 'drop'; do
    grep -qF -- "$s" "$T" || fail "V11 the note does not use the label '$s'"
  done
  grep -qF '20 todo files' "$T" || fail "V11 the note does not say '20 todo files'"
  grep -qF 'cancelled-cadence todo' "$T" || fail "V11 the note does not say 'cancelled-cadence todo'"
  [ "$(count_prefix "$T" 'Pending after this phase: ')" -ge 1 ] || fail "V11 the note has no 'Pending after this phase: ' line"
  if [ -z "$(t_rows | awk -F'\t' '$2 == "drop"')" ] && [ "$(count_exact "$T" 'Drop: none.')" -lt 1 ]; then
    fail "V11 the note has neither a drop row nor the line 'Drop: none.'"
  fi
  grep -qxF '## Not covered by this note' "$T" || fail "V11 the note has no '## Not covered by this note' heading"
  grep -qF '.planning/debug/cancelled-cadence-and-expired-record-events.md' "$T" \
    || fail "V11 the note does not cite .planning/debug/cancelled-cadence-and-expired-record-events.md"
  ck_end V11
}

# ---------------------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------------------
main() {
  local ids=() a all_seen=0 id
  if [ "$#" -eq 0 ]; then
    echo "FAIL setup usage: bash 41-check.sh <V1|V2|V3|V3p|V3f|V4|V5|V5s|V5b|V6|V7|V8|V9|V10|V11|all>..."
    exit 2
  fi
  for a in "$@"; do
    case "$a" in
      V1 | V2 | V3 | V3p | V3f | V4 | V5 | V5s | V5b | V6 | V7 | V8 | V9 | V10 | V11 | all) ids+=("$a") ;;
      *) echo "FAIL setup unknown check id '$a'"; exit 2 ;;
    esac
  done
  setup_guard
  for a in "${ids[@]}"; do
    if [ "$a" = all ]; then
      all_seen=1
      for id in V1 V2 V3 V4 V5 V5b V6 V7 V8 V9 V10 V11; do "$id"; done
    else
      "$a"
    fi
  done
  if [ "$FAILS" -ne 0 ]; then exit 1; fi
  if [ "$all_seen" -eq 1 ]; then echo "ALL OK"; fi
  exit 0
}

main "$@"
