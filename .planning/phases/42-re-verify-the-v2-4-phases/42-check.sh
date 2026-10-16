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
added = [ln[1:] for ln in diff.split('\n') if ln.startswith('+') and not ln.startswith('+++')]
removed = [ln for ln in diff.split('\n') if ln.startswith('-') and not ln.startswith('---')]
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
        nxt = next((j for j in range(i + 1, len(lines)) if lines[j] == '---'), None)
        if end is None:
            problems.append('paragraph ending "one by one against the current files." not found')
        elif not (end < i and (nxt is not None)):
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
