#!/usr/bin/env bash
# Phase 42 (Re-verify the v2.4 Phases) validation checks.
#
# This phase changes no code, so the checks are plain shell and `python3 -I` over planning files and git state.
# They never import Django or solsys_code, never open src/fomo_db.sqlite3 and never print, log or write the API key.
#
# Usage: bash 42-check.sh <check> [args] [<check> [args]]...     (or `all`)
#   V0 [N]          before any dispatch: the five archived reports read `stale` (or just N), Phase 33 reads `passed`
#   V1              baseline recorded (BASE, suite_head, three suite lines), manifest tracked, ledger headings in order
#   V2 N            the packet 42-DISPATCH-N.md matches the archived roadmap line by line
#   V3              archived v2.4 text unchanged against BASE (D-04), audit postscript only
#   V4 N pre|post   the refreshed report of phase N (frontmatter, gaps, superseded, fingerprint, leak scan)
#   V5              leak scan over the Phase 42 files and the reports (D-08)
#   V6              tree: nothing changed outside .planning/ (two allowed untracked files)
#   V7              status sweep over the five archived reports and Phase 33 (REVERIFY-01)
#   V8              the CR-05 todo carries its dated Checked line (D-17)
#   V9              the MILESTONES.md v2.4 entry (D-16, REVERIFY-03)
#   V10 N           ledger section N is decided
#   V11             REQUIREMENTS.md rows closed and the audit postscript present
#   all             V1 V3 V5 V6, then `ALL OK` when nothing failed
# N is one of 34 35 36 37 37.1.
# Output: `OK <label>` for each passing check (the label is the id plus its arguments, e.g. `OK V4 34 post`),
# else one `FAIL <label> <item> <why>` line per problem.
# Exit status: 0 every check passed, 1 at least one FAIL line, 2 setup failure (BASE not an ancestor of HEAD),
# unknown id or bad argument, or a check not implemented yet (`FAIL setup <why>`).
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2

# Pins, written once and never edited afterwards.
BASE=1003b8d301535f510f8095277fd9b395cc493486
M=.planning/milestones/v2.4-phases
P=.planning/phases/42-re-verify-the-v2-4-phases
ABS=/home/tlister/git/fomo_devel
ALLOWED_UNTRACKED=(proposal_KEY2026B-004.json reqgroup_2682493.json)
CR05=.planning/todos/pending/2026-10-07-revisit-a-human-confirmed-allocation-night-is-not-retired-if.md
AUDIT=.planning/milestones/v2.4-MILESTONE-AUDIT.md
ROADMAP_ARCH=.planning/milestones/v2.4-ROADMAP.md
REQS_ARCH=.planning/milestones/v2.4-REQUIREMENTS.md
PHASES=(34 35 36 37 37.1)
P33=33-series-identity-reconciler-inversion

# Phase map. Line numbers are of .planning/milestones/v2.4-ROADMAP.md (byte-stable under D-04).
declare -A DIR=(
  [34]=34-the-observation-projector-trigger
  [35]=35-allocation-layer-classical-cutover
  [36]=36-unattended-operation
  [37]=37-status-vocabulary-public-tallies-provenance-blind-gaps
  [37.1]=37.1-close-gap-alloc-06-exact-identity-system-links-on-ingest-int
)
declare -A GOAL_LN=([34]=208 [35]=251 [36]=327 [37]=375 [37.1]=429)
declare -A REQ_LN=([34]=210 [35]=253 [36]=329 [37]=377 [37.1]=431)
declare -A CRIT_FIRST=([34]=215 [35]=258 [36]=334 [37]=382 [37.1]=437)
declare -A CRIT_LAST=([34]=219 [35]=262 [36]=338 [37]=386 [37.1]=442)

gsd_run() { /home/tlister/.nvm/versions/node/v24.21.0/bin/node /home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs "$@"; }

FAILS=0
_F0=0
LABEL=''
fail() { echo "FAIL $LABEL $*"; FAILS=$((FAILS + 1)); }
ck_begin() { _F0=$FAILS; }
ck_end() { if [ "$FAILS" -eq "$_F0" ]; then echo "OK $LABEL"; fi; return 0; }

report_path() { echo "$M/${DIR[$1]}/$1-VERIFICATION.md"; }
is_phase() { local x; for x in "${PHASES[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }

# verification.status of an archived directory: the status word, or ERROR.
vstatus() {
  local out rc
  out=$(gsd_run query verification.status "$1" 2>/dev/null); rc=$?
  if [ "$rc" -ne 0 ]; then echo ERROR; return; fi
  printf '%s' "$out" | python3 -I -c '
import json, sys
try:
    print(json.load(sys.stdin).get("status", "ERROR"))
except Exception:
    print("ERROR")'
}

setup_guard() {
  if ! git merge-base --is-ancestor "$BASE" HEAD 2>/dev/null; then
    echo "FAIL setup BASE $BASE is not an ancestor of HEAD"
    exit 2
  fi
}

# ---------------------------------------------------------------------------------------------------------
# V0 [N] -- pre-dispatch state
# ---------------------------------------------------------------------------------------------------------
check_V0() {
  local n st
  ck_begin
  if [ $# -ge 1 ]; then
    st=$(vstatus "$M/${DIR[$1]}")
    [ "$st" = stale ] || fail "$1" "verification.status reads $st, expected stale"
  else
    for n in "${PHASES[@]}"; do
      st=$(vstatus "$M/${DIR[$n]}")
      [ "$st" = stale ] || fail "$n" "verification.status reads $st, expected stale"
    done
    st=$(vstatus "$M/$P33")
    [ "$st" = passed ] || fail 33 "verification.status reads $st, expected passed"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# V2 N -- the packet
# ---------------------------------------------------------------------------------------------------------
check_V2() {
  local n=$1 f="$P/42-DISPATCH-$1.md" k ln
  ck_begin
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1; then
    fail "$f" "packet is not tracked"
    ck_end
    return
  fi
  for k in "${GOAL_LN[$n]}" "${REQ_LN[$n]}" $(seq "${CRIT_FIRST[$n]}" "${CRIT_LAST[$n]}"); do
    ln=$(sed -n "${k}p" "$ROADMAP_ARCH")
    if [ -z "$ln" ]; then
      fail "roadmap-line-$k" "archived roadmap line is empty"
    elif ! grep -qxF -- "$ln" "$f"; then
      fail "roadmap-line-$k" "line is not in the packet as a whole line"
    fi
  done
  grep -qF -- "Phase directory: $ABS/$M/${DIR[$n]}" "$f" || fail directory "missing Phase directory line"
  grep -qF -- "$ABS/$REQS_ARCH" "$f" || fail requirements-file "missing the v2.4 requirements path"
  grep -qF -- "$ABS/$P/42-VERIFIER-BRIEF.md" "$f" || fail brief "missing the brief path"
  grep -qF -- "Read the existing report with the Read tool" "$f" || fail read-before-write "missing the Read-before-Write sentence"
  grep -qF -- "Phase 42 re-verification against v2.5 HEAD ${BASE:0:8}" "$f" || fail trigger "missing the trigger text with BASE"
  grep -qx -- '<required_reading>' "$f" || fail required-reading "missing <required_reading> line"
  grep -qx -- '</required_reading>' "$f" || fail required-reading "missing </required_reading> line"
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# V3 -- archived text unchanged (D-04)
# ---------------------------------------------------------------------------------------------------------
check_V3() {
  local mf="$P/42-D04-MANIFEST.sha256" rep n want have x
  local reports=()
  ck_begin
  for n in "${PHASES[@]}"; do reports+=("$(report_path "$n")"); done
  if [ ! -s "$mf" ]; then
    fail "$mf" "manifest missing or empty"
    ck_end
    return
  fi
  sha256sum -c --quiet "$mf" > /dev/null 2>&1 || fail "$mf" "sha256sum -c reports a mismatch or a missing file"
  want=$({
    git ls-tree -r --name-only "$BASE" -- "$M" | grep -vxF -f <(printf '%s\n' "${reports[@]}")
    echo "$ROADMAP_ARCH"
    echo "$REQS_ARCH"
  } | LC_ALL=C sort)
  have=$(sed 's/^[0-9a-f]\{64\}  //' "$mf" | LC_ALL=C sort)
  [ "$want" = "$have" ] || fail "$mf" "manifest path list differs from the tracked archived files at BASE"
  for x in $(git diff --name-only "$BASE" -- "$M" "$ROADMAP_ARCH" "$REQS_ARCH"); do
    rep=0
    for n in "${reports[@]}"; do [ "$x" = "$n" ] && rep=1; done
    [ "$rep" -eq 1 ] || fail "$x" "archived file changed against BASE (only the five reports may change)"
  done
  x=$(git ls-files --others --exclude-standard -- .planning/milestones)
  [ -z "$x" ] || fail ".planning/milestones" "untracked file(s) present: $(echo "$x" | tr '\n' ' ')"
  BASE="$BASE" AUDIT="$AUDIT" python3 -I - <<'PY' || fail "$AUDIT" "audit check failed"
import os, re, subprocess, sys

base, audit = os.environ['BASE'], os.environ['AUDIT']
diff = subprocess.run(['git', 'diff', '-U0', base, '--', audit], capture_output=True, text=True, check=True).stdout
dl = diff.split('\n')
body = dl[next((i for i, ln in enumerate(dl) if ln.startswith('@@')), len(dl)):]
added = [ln[1:] for ln in body if ln.startswith('+')]
removed = [ln for ln in body if ln.startswith('-')]
problems = []
if removed:
    problems.append(f'{len(removed)} line(s) deleted')
if len(added) > 2:
    problems.append(f'{len(added)} lines added (at most 2 allowed)')
pat = re.compile(r'^\*Postscript \(20[0-9]{2}-[0-9]{2}-[0-9]{2}, Phase 42\): .*\*$')
post = [ln for ln in added if ln.strip()]
for ln in post:
    if not pat.match(ln):
        problems.append('added line is not the Phase 42 postscript form')
if post:
    lines = open(audit, encoding='utf-8').read().split('\n')
    idx = [i for i, ln in enumerate(lines) if pat.match(ln)]
    if not idx:
        problems.append('postscript not found in the working file')
    else:
        i = idx[0]
        # the paragraph ending "one by one against the current files." (it wraps across two lines)
        end = None
        for j, ln in enumerate(lines):
            if ln.endswith('one against the current files.') and j > 0 and lines[j - 1].endswith('one by'):
                end = j
        nxt = next((j for j in range(end + 1, len(lines)) if lines[j] == '---'), None) if end is not None else None
        if end is None:
            problems.append('paragraph ending "one by one against the current files." not found')
        elif not (end < i and nxt is not None and i < nxt):
            problems.append('postscript is not after that paragraph and before the next --- line')
if problems:
    print('; '.join(problems), file=sys.stderr)
    sys.exit(1)
PY
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# V6 -- tree
# ---------------------------------------------------------------------------------------------------------
check_V6() {
  local line st path a ok
  ck_begin
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    st=${line:0:2}
    path=${line:3}
    # a rename shows `old -> new`: both sides must be inside .planning/
    for path in ${path// -> / }; do
      path=${path//\"/}
      case "$path" in
        .planning/*) ;;
        *)
          ok=0
          if [ "$st" = '??' ]; then
            for a in "${ALLOWED_UNTRACKED[@]}"; do [ "$path" = "$a" ] && ok=1; done
          fi
          [ "$ok" -eq 1 ] || fail "$path" "changed or created outside .planning/ (status '$st')"
          ;;
      esac
    done
  done < <(git status --porcelain --untracked-files=all)
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# V1 -- baseline recorded
# ---------------------------------------------------------------------------------------------------------
check_V1() {
  local bl="$P/42-BASELINE.md" mf="$P/42-D04-MANIFEST.sha256" lg="$P/42-REVERIFY-LEDGER.md" sh x
  ck_begin
  if ! git ls-files --error-unmatch "$bl" > /dev/null 2>&1; then
    fail "$bl" "baseline is not tracked"
  else
    grep -qx -- "base: $BASE" "$bl" || fail "$bl" "missing line 'base: $BASE'"
    sh=$(sed -n 's/^suite_head: \([0-9a-f]\{40\}\)$/\1/p' "$bl" | head -1)
    if [ -z "$sh" ]; then
      fail "$bl" "missing line 'suite_head: <40-hex sha>'"
    elif ! git merge-base --is-ancestor "$sh" HEAD 2> /dev/null; then
      fail "$bl" "suite_head is not an ancestor of HEAD"
    elif ! git diff --quiet "$BASE" "$sh" -- . ':(exclude).planning'; then
      fail "$bl" "code changed between BASE and suite_head, so the suite runs do not describe BASE"
    fi
    for x in unit_suite functional_suite notebook_guard; do
      grep -qE "^$x: Ran [0-9]+ tests in [0-9.]+s, OK[^,]*, exit 0" "$bl" || fail "$bl" "missing or red '$x:' line"
    done
  fi
  if ! git ls-files --error-unmatch "$mf" > /dev/null 2>&1 || [ ! -s "$mf" ]; then
    fail "$mf" "manifest is not tracked or is empty"
  fi
  if ! git ls-files --error-unmatch "$lg" > /dev/null 2>&1; then
    fail "$lg" "ledger is not tracked"
  else
    x=$(grep -E '^## (Phase 34|Phase 35|Phase 36|Phase 37|Phase 37\.1|Final)$' "$lg" | tr '\n' '|')
    [ "$x" = '## Phase 34|## Phase 35|## Phase 36|## Phase 37|## Phase 37.1|## Final|' ] \
      || fail "$lg" "headings missing or out of order (34, 35, 36, 37, 37.1, Final)"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# One Python program for the checks that parse reports, the ledger and MILESTONES.md.
# It prints `FAIL|<item>|<why>` lines and `INFO|<text>` lines; the bash wrappers turn them into output.
# ---------------------------------------------------------------------------------------------------------
read -r -d '' PYCHECKS <<'PYEOF'
import ast, datetime, glob, json, os, re, subprocess, sys
import yaml

NODE = '/home/tlister/.nvm/versions/node/v24.21.0/bin/node'
GSD = '/home/tlister/git/fomo_devel/.claude/gsd-core/bin/gsd-tools.cjs'
BASE = os.environ['BASE']
M = os.environ['M']
P = os.environ['P']
CR05 = os.environ['CR05']
DIRS = dict(item.split('=', 1) for item in os.environ['PHASE_DIRS'].split(';'))
PHASES = ['34', '35', '36', '37', '37.1']
STATUSES = ('passed', 'gaps_found', 'human_needed')
ISO_Z = re.compile(r'^20[0-9-]{8}T[0-9:]{8}Z$')
OUT = []


def fail(item, why):
    OUT.append(f'FAIL|{item}|{why}')


def info(text):
    OUT.append(f'INFO|{text}')


def git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True)


def vstatus_full(n):
    r = subprocess.run([NODE, GSD, 'query', 'verification.status', f'{M}/{DIRS[n]}'], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def vstatus(n):
    d = vstatus_full(n)
    return d.get('status') if d else None


def report_path(n):
    return f'{M}/{DIRS[n]}/{n}-VERIFICATION.md'


def split_report(path):
    text = open(path, encoding='utf-8').read()
    m = re.match(r'^---\n(.*?)\n---\n', text, re.S)
    if not m:
        return None, text
    return yaml.safe_load(m.group(1)), text[m.end():]


def as_dt(v):
    if isinstance(v, datetime.datetime):
        return v if v.tzinfo else v.replace(tzinfo=datetime.timezone.utc)
    s = str(v).strip().strip('"\'')
    d = datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))
    return d if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc)


def as_iso_z(v):
    if isinstance(v, datetime.datetime):
        d = as_dt(v).astimezone(datetime.timezone.utc)
        return d.strftime('%Y-%m-%dT%H:%M:%SZ')
    return str(v)


def fix_ids_in_requirements():
    t = open('.planning/REQUIREMENTS.md', encoding='utf-8').read()
    return set(re.findall(r'\*\*(FIX-\d+)\*\*', t))


def blank(v):
    return v is None or (isinstance(v, str) and not v.strip()) or v == []


def ledger_section(n):
    lines = open(f'{P}/42-REVERIFY-LEDGER.md', encoding='utf-8').read().split('\n')
    start = None
    for i, ln in enumerate(lines):
        if ln == f'## Phase {n}':
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith('## '):
            end = j
            break
    sec = lines[start + 1:end]
    keys = {}
    reply_lines = []
    cur = None
    for ln in sec:
        m = re.match(r'^([a-z0-9_]+):[ ]?(.*)$', ln)
        if m and not ln.startswith(' '):
            cur = m.group(1)
            keys[cur] = m.group(2).strip()
        elif cur == 'developer_reply' and ln.startswith(' ') and ln.strip():
            reply_lines.append(ln)
    return keys, reply_lines


# ---- leak scan (D-08) -------------------------------------------------------------------------------------
def api_key_value():
    p = 'src/fomo/local_settings.py'
    if not os.path.exists(p):
        return None
    try:
        tree = ast.parse(open(p, encoding='utf-8').read())
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'LCO_API_KEY' for t in node.targets):
            v = node.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value:
                return v.value
    return None


def leak_scan(files, announce):
    pats = [re.compile(r'Authorization:\s*Token\s+\S'), re.compile(r'Token [0-9a-f]{32,}')]
    key = api_key_value()
    for f in files:
        if not os.path.exists(f):
            continue
        text = open(f, encoding='utf-8', errors='replace').read()
        for i, ln in enumerate(text.split('\n'), start=1):
            for p in pats:
                if p.search(ln):
                    fail(f'{f}:{i}', 'looks like a credential (token pattern)')
        if key and key in text:
            fail(f, 'contains the literal LCO_API_KEY value')
    if announce:
        info('token check: done' if key else 'token check: no literal LCO_API_KEY, value scan skipped')


def v5_files():
    files = [report_path(n) for n in PHASES]
    files += sorted(glob.glob(f'{P}/42-*.md'))
    files += [CR05, '.planning/MILESTONES.md', '.planning/REQUIREMENTS.md']
    return files


# ---- V4 ---------------------------------------------------------------------------------------------------
def v4(n, mode):
    path = report_path(n)
    st = vstatus(n)
    if st not in STATUSES:
        fail(path, f'verification.status reads {st}, expected one of {"/".join(STATUSES)}')
    try:
        fm, body = split_report(path)
    except Exception as exc:
        fail(path, f'cannot read the report ({type(exc).__name__})')
        return
    if not isinstance(fm, dict):
        fail(path, 'frontmatter missing or does not parse to a mapping')
        return
    bc = git('show', '-s', '--format=%cI', BASE).stdout.strip()
    try:
        if as_dt(fm.get('verified')) < as_dt(bc):
            fail(path, 'verified is before the BASE commit date')
    except Exception:
        fail(path, 'verified is missing or not a time stamp')
    rv = fm.get('re_verification')
    if not isinstance(rv, dict):
        fail(path, 're_verification block missing')
        rv = {}
    trig = str(rv.get('trigger', ''))
    m = re.search(r'Phase 42 re-verification against v2\.5 HEAD ([0-9a-f]{7,40})', trig)
    if not m:
        fail(path, 're_verification.trigger lacks "Phase 42 re-verification against v2.5 HEAD <sha>"')
    else:
        sha = m.group(1)
        if git('cat-file', '-e', f'{sha}^{{commit}}').returncode != 0:
            fail(path, f'trigger sha {sha} is not a commit')
        elif git('merge-base', '--is-ancestor', sha, 'HEAD').returncode != 0:
            fail(path, f'trigger sha {sha} is not an ancestor of HEAD')
        elif git('diff', '--quiet', sha, 'HEAD', '--', '.', ':(exclude).planning').returncode != 0:
            fail(path, f'code changed outside .planning/ between trigger sha {sha} and HEAD')
    for k in ('previous_status', 'previous_score'):
        if blank(rv.get(k)):
            fail(path, f're_verification.{k} missing')
    if not str(fm.get('covered_digest', '')).startswith('v3:'):
        fail(path, 'covered_digest does not start with v3:')
    cf = fm.get('covered_files')
    if not isinstance(cf, list) or not cf:
        fail(path, 'covered_files is missing or empty')
    else:
        for f in cf:
            if f in ('CLAUDE.md', '.planning/milestones/v2.4-MILESTONE-AUDIT.md'):
                fail(path, f'covered_files names {f} (it would re-stale the report on a routine edit)')
            elif not os.path.exists(str(f)):
                fail(path, f'covered_files names a path that does not exist: {f}')
    if blank(fm.get('score')):
        fail(path, 'score missing')
    gaps = fm.get('gaps')
    if not isinstance(gaps, list):
        fail(path, 'gaps is not a list')
        gaps = []
    fixes = fix_ids_in_requirements()
    for k, g in enumerate(gaps, start=1):
        item = f'{path} gap {k}'
        if not isinstance(g, dict):
            fail(item, 'gap entry is not a mapping')
            continue
        if g.get('proposed_disposition') not in ('fix-now', 'record'):
            fail(item, 'proposed_disposition must be fix-now or record')
        if blank(g.get('proposed_reason')):
            fail(item, 'proposed_reason missing')
        if mode == 'post':
            if g.get('disposition') not in ('fix-now', 'recorded'):
                fail(item, 'disposition must be fix-now or recorded')
            if blank(g.get('disposition_reason')):
                fail(item, 'disposition_reason missing')
            if not ISO_Z.match(as_iso_z(g.get('decided_at', ''))):
                fail(item, 'decided_at missing or not YYYY-MM-DDTHH:MM:SSZ')
            if g.get('disposition') == 'fix-now':
                fid = str(g.get('fix_id', ''))
                if not re.fullmatch(r'FIX-\d+', fid):
                    fail(item, 'fix-now gap lacks a fix_id of the form FIX-NN')
                elif fid not in fixes:
                    fail(item, f'{fid} is not a **FIX-NN** line in .planning/REQUIREMENTS.md')
    sup = fm.get('superseded')
    if sup is not None and not isinstance(sup, list):
        fail(path, 'superseded is not a list')
        sup = []
    for k, e in enumerate(sup or [], start=1):
        item = f'{path} superseded {k}'
        if not isinstance(e, dict):
            fail(item, 'entry is not a mapping')
            continue
        for key in ('truth', 'source', 'superseded_by', 'decided_in', 'replacement_proved_by'):
            if blank(e.get(key)):
                fail(item, f'{key} missing or empty')
        if e.get('counted_against_score') is not False:
            fail(item, 'counted_against_score must be exactly false')
        cite = f'{e.get("superseded_by", "")} {e.get("decided_in", "")}'
        fids = sorted(set(re.findall(r'FIX-\d+', cite)))
        dids = sorted(set(re.findall(r'\bD-\d+\b', cite)))
        dbg = sorted(set(re.findall(r'\.planning/debug/[A-Za-z0-9_.\-/]+\.md', cite)))
        if not (fids or dids or dbg):
            fail(item, 'cites no FIX-NN, no D-nn and no .planning/debug approval (D-02)')
        for f in fids:
            if f not in fixes:
                fail(item, f'{f} is not a **FIX-NN** line in .planning/REQUIREMENTS.md')
        ctx_names = sorted(set(re.findall(r'[A-Za-z0-9_.\-]*CONTEXT\.md', cite)))
        ctx_files = []
        for nm in ctx_names:
            ctx_files += glob.glob(f'.planning/phases/**/{nm}', recursive=True)
        for d in dids:
            if not any(re.search(rf'\b{re.escape(d)}\b', open(c, encoding='utf-8').read()) for c in ctx_files):
                fail(item, f'{d} is not found in a named *-CONTEXT.md under .planning/phases/')
        for d in dbg:
            if not os.path.exists(d):
                fail(item, f'{d} does not exist')
            elif 'approved_at:' not in open(d, encoding='utf-8').read():
                fail(item, f'{d} has no approved_at: line')
        prove = str(e.get('replacement_proved_by', ''))
        if '41.1-VERIFICATION.md' not in prove and not re.search(r'\btest_\w+', prove):
            fail(item, 'replacement_proved_by names neither 41.1-VERIFICATION.md nor a test_ name (D-03)')
    if sup and '### Superseded' not in body:
        fail(path, 'body lacks a ### Superseded heading')
    if '### Commands run' not in body:
        fail(path, 'body lacks a ### Commands run heading')
    if mode == 'post' and st == 'human_needed':
        sec = ledger_section(n)
        left = sec[0].get('human_items_left_open', 'pending') if sec else 'pending'
        if left in ('none', 'pending', ''):
            fail(f'ledger Phase {n}', 'status is human_needed but human_items_left_open is none or pending (D-13)')
    leak_scan([path], False)


# ---- V5 ---------------------------------------------------------------------------------------------------
def v5():
    leak_scan(v5_files(), True)


# ---- V7 ---------------------------------------------------------------------------------------------------
def v7():
    for n in PHASES:
        st = vstatus(n)
        if st not in STATUSES:
            fail(f'phase {n}', f'verification.status reads {st}')
            continue
        info(f'phase {n}: {st}')
        try:
            fm, _ = split_report(report_path(n))
        except Exception:
            fail(f'phase {n}', 'report unreadable')
            continue
        trig = str(((fm or {}).get('re_verification') or {}).get('trigger', ''))
        m = re.search(r'against v2\.5 HEAD ([0-9a-f]{7,40})', trig)
        if not m:
            fail(f'phase {n}', 'report has no Phase 42 trigger sha')
        elif git('diff', '--quiet', m.group(1), 'HEAD', '--', '.', ':(exclude).planning').returncode != 0:
            fail(f'phase {n}', f'code changed outside .planning/ after trigger sha {m.group(1)}')
    r = subprocess.run([NODE, GSD, 'query', 'verification.status', f'{M}/33-series-identity-reconciler-inversion'],
                       capture_output=True, text=True)
    try:
        s33 = json.loads(r.stdout).get('status')
    except ValueError:
        s33 = None
    if s33 != 'passed':
        fail('phase 33', f'verification.status reads {s33}, expected passed')


# ---- V8 ---------------------------------------------------------------------------------------------------
def v8():
    if not os.path.exists(CR05):
        fail(CR05, 'todo is no longer under .planning/todos/pending/')
        return
    ns = git('diff', '--numstat', BASE, '--', CR05).stdout.split()
    if ns and ns[1] != '0':
        fail(CR05, f'{ns[1]} line(s) deleted against BASE')
    lines = [ln for ln in open(CR05, encoding='utf-8').read().split('\n') if ln.strip()]
    pat = r'^Checked: 20[0-9-]{8} \(Phase 42 re-verification, snapshot taken 20[0-9-]{8}T[0-9:]{8}[+-][0-9]{4}\): .+'
    if not lines or not re.match(pat, lines[-1]):
        fail(CR05, 'last non-blank line is not the dated "Checked:" line')


# ---- V9 ---------------------------------------------------------------------------------------------------
def entry_bounds(lines):
    start = next((i for i, ln in enumerate(lines) if ln.startswith('## v2.4 Observation-First Calendar')), None)
    if start is None:
        return None, None
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith('## ')), len(lines))
    return start, end


def v9():
    cur = open('.planning/MILESTONES.md', encoding='utf-8').read().split('\n')
    base = git('show', f'{BASE}:.planning/MILESTONES.md').stdout.split('\n')
    cs, ce = entry_bounds(cur)
    bs, be = entry_bounds(base)
    if cs is None or bs is None:
        fail('.planning/MILESTONES.md', 'v2.4 entry heading not found')
        return
    if cur[:cs] != base[:bs] or cur[ce:] != base[be:]:
        fail('.planning/MILESTONES.md', 'a line outside the v2.4 entry differs from BASE')
    entry = cur[cs:ce]
    bentry = base[bs:be]
    stale = '- **Stale verification reports (phases 34, 35, 36, 37, 37.1).**'
    if not any(ln.startswith(stale) for ln in bentry):
        fail('.planning/MILESTONES.md', 'BASE lacks the stale-reports bullet (pin is wrong)')
    if any(ln.startswith(stale) for ln in entry):
        fail('.planning/MILESTONES.md', 'the stale verification reports bullet is still there')
    if '**Closeout type:** override_closeout' not in entry:
        fail('.planning/MILESTONES.md', 'Closeout type line changed')
    deb = '- **Deferred tech debt (from the audit):**'
    btext = [ln for ln in bentry if ln.startswith(deb)]
    if not btext or btext[0] not in entry:
        fail('.planning/MILESTONES.md', 'the Deferred tech debt bullet is missing or changed')
    hdr = '| Phase | Re-verified (date, HEAD sha) | Status | Score | Superseded truths | Gaps (fixed in 42.1 / recorded) |'
    hdr_idx = [i for i, ln in enumerate(entry) if ln.strip() == hdr]
    kg = next((i for i, ln in enumerate(entry) if ln.strip() == '### Known Gaps'), None)
    ar = next((i for i, ln in enumerate(entry) if ln.startswith('**Archived:**')), None)
    if len(hdr_idx) != 1:
        fail('.planning/MILESTONES.md', f'table header occurs {len(hdr_idx)} times, expected once')
        return
    h = hdr_idx[0]
    if kg is None or ar is None or not (kg < h < ar):
        fail('.planning/MILESTONES.md', 'table is not between ### Known Gaps and **Archived:**')
        return
    if h + 1 >= len(entry) or not re.match(r'^\|[\s:|-]+\|$', entry[h + 1].strip()):
        fail('.planning/MILESTONES.md', 'no separator row after the table header')
        return
    rows = []
    j = h + 2
    while j < len(entry) and entry[j].strip().startswith('|'):
        rows.append([c.strip() for c in entry[j].strip().strip('|').split('|')])
        j += 1
    table_end = j
    if len(rows) != 5:
        fail('.planning/MILESTONES.md', f'{len(rows)} data rows, expected 5')
        return
    if [r[0] for r in rows] != PHASES:
        fail('.planning/MILESTONES.md', 'first cells are not 34, 35, 36, 37, 37.1 in that order')
        return
    below = '\n'.join(entry[table_end:])
    for n, r in zip(PHASES, rows):
        if len(r) != 6 or any(not c for c in r):
            fail(f'.planning/MILESTONES.md row {n}', 'a cell is blank or the row does not have 6 cells')
            continue
        st = vstatus(n)
        if r[2] != st:
            fail(f'.planning/MILESTONES.md row {n}', f'status cell "{r[2]}" differs from verification.status "{st}"')
        try:
            fm, _ = split_report(report_path(n))
        except Exception:
            fail(f'phase {n}', 'report unreadable')
            continue
        for e in (fm or {}).get('superseded') or []:
            for f in sorted(set(re.findall(r'FIX-\d+', f'{e.get("superseded_by", "")} {e.get("decided_in", "")}'))):
                if f not in r[4]:
                    fail(f'.planning/MILESTONES.md row {n}', f'Superseded cell lacks {f} from the report')
        for g in (fm or {}).get('gaps') or []:
            if isinstance(g, dict) and g.get('disposition') == 'recorded' and f'- **Recorded gap, Phase {n}:**' not in below:
                fail(f'.planning/MILESTONES.md', f'no "- **Recorded gap, Phase {n}:**" bullet below the table')


# ---- V10 --------------------------------------------------------------------------------------------------
def v10(n):
    sec = ledger_section(n)
    if sec is None:
        fail(f'ledger Phase {n}', 'section missing')
        return
    keys, reply = sec
    required = ['outcome_status', 'outcome_score', 'verified', 'trigger_sha', 'superseded', 'gaps',
                'human_items_left_open', 'finalise_dispatch', 'inserted_42_1', 'fix_ids', 'decided_at', 'developer_reply']
    if n == '35':
        required.append('d17_check')
    for k in required:
        if k not in keys:
            fail(f'ledger Phase {n}', f'key {k} missing')
        elif keys[k] == 'pending':
            fail(f'ledger Phase {n}', f'{k} still reads pending')
    if 'pending' in (keys.get('outcome_status'),):
        return
    st = vstatus(n)
    if keys.get('outcome_status') not in STATUSES or keys.get('outcome_status') != st:
        fail(f'ledger Phase {n}', f'outcome_status "{keys.get("outcome_status")}" differs from verification.status "{st}"')
    if keys.get('decided_at') != 'pending' and not ISO_Z.match(keys.get('decided_at', '')):
        fail(f'ledger Phase {n}', 'decided_at is not YYYY-MM-DDTHH:MM:SSZ')
    if keys.get('developer_reply') != 'pending' and (keys.get('developer_reply') != '|' or not reply):
        fail(f'ledger Phase {n}', 'developer_reply must be "|" followed by at least one indented line')
    if keys.get('finalise_dispatch') not in ('yes', 'no', 'pending'):
        fail(f'ledger Phase {n}', 'finalise_dispatch must be yes or no')
    i42 = keys.get('inserted_42_1', '')
    if i42 not in ('no', 'already', 'pending') and not i42.startswith('.planning/phases/42.1-'):
        fail(f'ledger Phase {n}', 'inserted_42_1 must be no, already or a .planning/phases/42.1- path')
    fx = keys.get('fix_ids', '')
    if fx not in ('none', 'pending'):
        have = fix_ids_in_requirements()
        for f in [x.strip() for x in fx.split(',')]:
            if not re.fullmatch(r'FIX-\d+', f) or f not in have:
                fail(f'ledger Phase {n}', f'fix_ids names {f}, which is not a **FIX-NN** line in REQUIREMENTS.md')
    if n == '35' and keys.get('d17_check', 'pending') != 'pending' and not keys['d17_check'].startswith('snapshot '):
        fail('ledger Phase 35', 'd17_check must start with "snapshot "')


# ---- V11 --------------------------------------------------------------------------------------------------
def v11():
    t = open('.planning/REQUIREMENTS.md', encoding='utf-8').read()
    for i in ('01', '02', '03'):
        if f'- [x] **REVERIFY-{i}**' not in t:
            fail('.planning/REQUIREMENTS.md', f'REVERIFY-{i} checkbox is not ticked')
        if f'| REVERIFY-{i} | Phase 42 | Complete |' not in t:
            fail('.planning/REQUIREMENTS.md', f'REVERIFY-{i} traceability row does not read Complete')
    audit = open('.planning/milestones/v2.4-MILESTONE-AUDIT.md', encoding='utf-8').read().split('\n')
    pat = re.compile(r'^\*Postscript \(20[0-9]{2}-[0-9]{2}-[0-9]{2}, Phase 42\): .*\*$')
    k = sum(1 for ln in audit if pat.match(ln))
    if k != 1:
        fail('v2.4-MILESTONE-AUDIT.md', f'{k} postscript lines, expected exactly 1')


def main():
    which = sys.argv[1]
    args = sys.argv[2:]
    if which == 'v4':
        v4(args[0], args[1])
    elif which == 'v5':
        v5()
    elif which == 'v7':
        v7()
    elif which == 'v8':
        v8()
    elif which == 'v9':
        v9()
    elif which == 'v10':
        v10(args[0])
    elif which == 'v11':
        v11()
    for ln in OUT:
        print(ln)


main()
PYEOF

# Run one Python check and turn its lines into output.
run_py() {
  local out line kind item why
  out=$(PHASE_DIRS="34=${DIR[34]};35=${DIR[35]};36=${DIR[36]};37=${DIR[37]};37.1=${DIR[37.1]}" \
    BASE="$BASE" M="$M" P="$P" CR05="$CR05" python3 -I -c "$PYCHECKS" "$@" 2>&1)
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    kind=${line%%|*}
    case "$kind" in
      FAIL)
        item=${line#FAIL|}
        why=${item#*|}
        item=${item%%|*}
        fail "$item" "$why"
        ;;
      INFO) echo "${line#INFO|}" ;;
      *) fail python "the check program printed: ${line:0:120}" ;;
    esac
  done <<< "$out"
}

check_V4() { ck_begin; run_py v4 "$1" "$2"; ck_end; }
check_V5() { ck_begin; run_py v5; ck_end; }
check_V7() { ck_begin; run_py v7; ck_end; }
check_V8() { ck_begin; run_py v8; ck_end; }
check_V9() { ck_begin; run_py v9; ck_end; }
check_V10() { ck_begin; run_py v10 "$1"; ck_end; }
check_V11() { ck_begin; run_py v11; ck_end; }

# ---------------------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------------------
VALID_IDS=(V0 V1 V2 V3 V4 V5 V6 V7 V8 V9 V10 V11)
is_valid_id() { local x; for x in "${VALID_IDS[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }

run_one() {
  local id=$1
  shift
  LABEL="$id${*:+ $*}"
  if declare -F "check_$id" > /dev/null; then
    "check_$id" "$@"
  else
    echo "FAIL setup $id not implemented yet"
    exit 2
  fi
}

main() {
  setup_guard
  local want_all=0
  [ $# -ge 1 ] || { echo "FAIL setup no check given (V0..V11 or all)"; exit 2; }
  while [ $# -gt 0 ]; do
    local id=$1
    shift
    case "$id" in
      all)
        want_all=1
        run_one V1
        run_one V3
        run_one V5
        run_one V6
        ;;
      V0)
        if [ $# -ge 1 ] && is_phase "$1"; then
          run_one V0 "$1"
          shift
        else
          run_one V0
        fi
        ;;
      V2 | V10)
        if [ $# -ge 1 ] && is_phase "$1"; then
          run_one "$id" "$1"
          shift
        else
          echo "FAIL setup $id needs a phase argument (34 35 36 37 37.1)"
          exit 2
        fi
        ;;
      V4)
        if [ $# -ge 2 ] && is_phase "$1" && { [ "$2" = pre ] || [ "$2" = post ]; }; then
          run_one V4 "$1" "$2"
          shift 2
        else
          echo "FAIL setup V4 needs <N> pre|post"
          exit 2
        fi
        ;;
      V1 | V3 | V5 | V6 | V7 | V8 | V9 | V11)
        run_one "$id"
        ;;
      *)
        echo "FAIL setup unknown id $id"
        exit 2
        ;;
    esac
  done
  if [ "$want_all" -eq 1 ] && [ "$FAILS" -eq 0 ]; then echo "ALL OK"; fi
  [ "$FAILS" -eq 0 ]
}

main "$@"
