#!/usr/bin/env bash
# Phase 43 (Second Sync with main) validation checks.
#
# These checks are git and planning-file evidence only. They never import Django or solsys_code, never open
# src/fomo_db.sqlite3, and never read, print or store anything from src/fomo/local_settings.py (that path appears in
# this file only as text the checks search for). Every check is read-only over git objects and planning files; S13's
# re-run happens in a throwaway worktree under $HOME/tmp that is removed on every exit path.
#
# Every hash is read from the commit ledger (43-COMMIT-LEDGER.md header keys merged_main, pre_merge_head,
# merge_commit, conflicted, proof_head, snapshot_commit and the commit table); nothing is pinned here (D-05, D-30).
#
# Usage: bash 43-check.sh <check> [args] [<check> [args]]...     (or `all`)
#   S09           merge purity: two parents, merged_main is the second, tree equals git's prediction outside the
#                 conflicted paths, no .planning change, no conflict markers left (SYNC-09)
#   S11 [REF|index]  pyproject.toml carries main's floors plus only the branch's additions (SYNC-11, D-06)
#   S13 [COMMIT]  every tool-only ledger row (or just COMMIT) is pure: file kinds, count, message, re-run (SYNC-13, D-07)
#   S15 [REF|index]  the workflow and pre-commit files keep what the branch and main each added (SYNC-15, D-09)
#   S16           no skip or tag line the branch added is missing from main's own additions (SYNC-16, D-10)
#   S23           the code-only snapshot is clean and matches the proof head (SYNC-23, D-18)
#   S24           CLAUDE.md and .planning/codebase/*.md carry no stale version or wording (SYNC-24, D-04, D-08)
#   S25           the ledger holds a row for every first-parent commit that changed a file outside .planning/ (SYNC-25)
#   all           S09 S11 S15 S16 S24 S25, then S13 unless SKIP_RERUN=1, then S23 once snapshot_commit is recorded;
#                 prints `ALL OK` when nothing failed
# Environment: LEDGER (ledger path, self-tests only), HEAD_REF (commit the checks read instead of HEAD),
#              SKIP_RERUN=1 (S13 skips its worktree re-run).
# Output: `OK <label>` for each passing check (the label is the id plus its argument, e.g. `OK S15 <tree>`),
# else one `FAIL <label> <item> <why>` line per problem.
# Exit status: 0 every check passed, 1 at least one FAIL line, 2 setup failure (ledger missing, a needed header key
# missing or still `pending`, a bad hash, an unknown id; printed as `FAIL setup ...`).
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2

# Pins.
P=.planning/phases/43-second-sync-with-main
LEDGER=${LEDGER:-$P/43-COMMIT-LEDGER.md}
HEAD_REF=${HEAD_REF:-HEAD}
PY=/usr/bin/python3.11 # always run with -I; nothing from the checkout is imported
BRANCH=issue37-telescope-runs-calendar
CODE_ONLY=issue37-code-only
export PY BRANCH

FAILS=0
_F0=0
LABEL=''
fail() { echo "FAIL $LABEL $*"; FAILS=$((FAILS + 1)); }
ck_begin() { _F0=$FAILS; }
ck_end() { if [ "$FAILS" -eq "$_F0" ]; then echo "OK $LABEL"; fi; return 0; }

setup_fail() { echo "FAIL setup $*"; exit 2; }

setup_guard() {
  [ -f "$LEDGER" ] || setup_fail "ledger $LEDGER does not exist"
  git rev-parse --verify -q "${HEAD_REF}^{commit}" > /dev/null 2>&1 || setup_fail "HEAD_REF $HEAD_REF is not a commit"
}

# Value of the `KEY:` header line of the ledger (empty when the key is missing).
ledger_get() {
  sed -n "s/^$1:[[:space:]]*//p" "$LEDGER" | head -1 | sed 's/[[:space:]]*$//'
}

# need_key VAR KEY: set VAR to the header value; a missing or pending key is a setup failure (exit 2).
need_key() {
  local v
  v=$(ledger_get "$2")
  [ -n "$v" ] || setup_fail "$LABEL: key $2 is missing from $LEDGER"
  [ "$v" != pending ] || setup_fail "$LABEL: key $2 is still pending in $LEDGER"
  printf -v "$1" '%s' "$v"
}

# need_hash VAR KEY: as need_key, and the value must be a 40-hex commit that resolves.
need_hash() {
  need_key "$1" "$2"
  local v=${!1}
  [[ $v =~ ^[0-9a-f]{40}$ ]] || setup_fail "$LABEL: key $2 is not a 40-hex hash ($v)"
  git cat-file -e "${v}^{commit}" 2> /dev/null || setup_fail "$LABEL: key $2 ($v) does not resolve to a commit"
}

# Data rows of the `## Commits` table: seven tab-separated fields (empty cells become <empty>), spaces trimmed.
ledger_rows() {
  awk -F'|' '
    /^## Commits/ { on = 1; next }
    on && /^## / { on = 0 }
    on && /^\|/ {
      if ($0 ~ /^\|[ :|-]*$/) next
      if ($2 ~ /^ *seq *$/) next
      out = ""
      for (i = 2; i < NF; i++) {
        f = $i
        gsub(/^ +| +$/, "", f)
        if (f == "") f = "<empty>"
        out = out (i > 2 ? "\t" : "") f
      }
      print out
    }' "$LEDGER"
}

# Paths a commit changed outside .planning/, against its first parent.
nonplan_files() { git diff --name-only "$1^1" "$1" -- . ':(exclude).planning' 2> /dev/null; }

# ---------------------------------------------------------------------------------------------------------
# S09 -- the merge is a pure merge (SYNC-09, D-03)
# ---------------------------------------------------------------------------------------------------------
check_S09() {
  local pre merged mc conflicted p1 p2 p3 T p c
  local -a excl=() paths=()
  ck_begin
  need_hash pre pre_merge_head
  need_hash merged merged_main
  need_hash mc merge_commit
  need_key conflicted conflicted
  read -r _ p1 p2 p3 <<< "$(git rev-list --parents -n 1 "$mc")"
  if [ -z "${p2:-}" ] || [ -n "${p3:-}" ]; then
    fail merge_commit "$mc does not have exactly two parents"
    ck_end
    return
  fi
  [ "$p1" = "$pre" ] || fail merge_commit "first parent $p1 is not pre_merge_head $pre"
  [ "$p2" = "$merged" ] || fail merge_commit "second parent $p2 is not merged_main $merged"
  git merge-base --is-ancestor "$merged" "$HEAD_REF" 2> /dev/null || fail merged_main "$merged is not an ancestor of $HEAD_REF"

  if [ "$conflicted" != none ]; then
    # shellcheck disable=SC2206
    paths=($conflicted)
  fi
  for p in "${paths[@]+"${paths[@]}"}"; do excl+=(":(exclude,literal)$p"); done
  # git merge-tree exits 1 when there are conflicts, so its status is not the gate; the tree id is its first line.
  T=$(git merge-tree --write-tree --no-messages "$p1" "$p2" 2> /dev/null | head -1)
  if ! [[ $T =~ ^[0-9a-f]{40}$ ]]; then
    fail merge-tree "git merge-tree printed no tree id for $p1 and $p2"
  elif ! git diff --quiet "$T" "$mc" -- . "${excl[@]+"${excl[@]}"}"; then
    while IFS= read -r c; do
      fail "$c" "merge commit differs from the predicted merge tree outside the conflicted paths"
    done < <(git diff --name-only "$T" "$mc" -- . "${excl[@]+"${excl[@]}"}")
  fi
  while IFS= read -r c; do
    fail "$c" "the merge changed a .planning path"
  done < <(git diff --name-only "$p1" "$mc" -- .planning)
  for p in "${paths[@]+"${paths[@]}"}"; do
    git cat-file -e "$mc:$p" 2> /dev/null || continue
    if git show "$mc:$p" | grep -Eq '^(<<<<<<<|=======|>>>>>>>)( |$)'; then
      fail "$p" "conflict marker line left in the resolved file"
    fi
  done
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S25 -- the ledger is complete and well formed (SYNC-25, D-30)
# ---------------------------------------------------------------------------------------------------------
hook_exts() {
  case $1 in
    ruff) echo "py pyi" ;;
    ruff-format) echo "py pyi ipynb" ;;
    *) return 1 ;;
  esac
}

check_S25() {
  local pre mc proof snap c tag i n line seq commit kind files command skip suite extra np want hook ext f re s
  local -a E=() R=() rowlines=() HANDS=() exts=()
  local -A INR=() INE=() TOOLSEQ=()
  ck_begin
  need_hash pre pre_merge_head
  need_hash mc merge_commit
  proof=$(ledger_get proof_head)
  snap=$(ledger_get snapshot_commit)
  for s in "proof_head:$proof" "snapshot_commit:$snap"; do
    if [ -n "${s#*:}" ] && [ "${s#*:}" != pending ]; then
      git cat-file -e "${s#*:}^{commit}" 2> /dev/null || fail "${s%%:*}" "${s#*:} does not resolve to a commit"
    fi
  done

  while IFS= read -r c; do
    [ -n "$c" ] || continue
    [ -n "$(nonplan_files "$c")" ] && E+=("$c")
  done < <(git rev-list --first-parent --reverse "$pre..$HEAD_REF")

  mapfile -t rowlines < <(ledger_rows)
  re='^pre-commit run ([A-Za-z0-9_-]+) --all-files$'
  i=0
  for line in "${rowlines[@]+"${rowlines[@]}"}"; do
    i=$((i + 1))
    IFS=$'\t' read -r seq commit kind files command skip suite extra <<< "$line"
    [ "$seq" = "$i" ] || fail "row-$i" "seq is '$seq', expected $i"
    [ -z "${extra:-}" ] || fail "row-$i" "more than seven cells"
    if ! [[ $commit =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "${commit}^{commit}" 2> /dev/null; then
      fail "row-$i" "commit '$commit' is not a 40-hex hash that resolves to a commit"
      continue
    fi
    tag=${commit:0:8}
    if [ -n "${INR[$commit]+x}" ]; then fail "$tag" "listed in the ledger more than once"; fi
    INR[$commit]=1
    case "$kind" in
      merge | tool-only | hand | docs) R+=("$commit") ;;
      snapshot) ;;
      *)
        R+=("$commit")
        fail "$tag" "kind '$kind' is not one of merge, tool-only, hand, docs, snapshot"
        continue
        ;;
    esac
    np=$(($(git rev-list --parents -n 1 "$commit" | wc -w) - 1))
    if [ "$kind" = snapshot ]; then
      want=$(git diff --name-only "$commit^1" "$commit" 2> /dev/null | wc -l)
    else
      want=$(nonplan_files "$commit" | wc -l)
    fi
    [ "$files" = "$want" ] || fail "$tag" "files column is '$files', recomputed $want"
    { [ -n "$skip" ] && [ "$skip" != '<empty>' ]; } || fail "$tag" "skip column is empty"
    { [ -n "$suite" ] && [ "$suite" != '<empty>' ]; } || fail "$tag" "suite_after column is empty"

    case "$kind" in
      merge)
        [ "$np" -eq 2 ] || fail "$tag" "merge row has $np parents, expected 2"
        [ "$commit" = "$mc" ] || fail "$tag" "merge row differs from merge_commit $mc"
        ;;
      tool-only)
        [ "$np" -eq 1 ] || fail "$tag" "tool-only row has $np parents, expected 1"
        if ! [[ $command =~ $re ]]; then
          fail "$tag" "tool-only command '$command' is not of the form 'pre-commit run <hook-id> --all-files'"
        else
          hook=${BASH_REMATCH[1]}
          if ! read -ra exts <<< "$(hook_exts "$hook")" || [ "${#exts[@]}" -eq 0 ]; then
            fail "$tag" "no file-type rule for hook $hook"
          else
            while IFS= read -r f; do
              [ -n "$f" ] || continue
              ext=${f##*.}
              case " ${exts[*]} " in
                *" $ext "*) ;;
                *) fail "$tag" "tool-only commit changed $f, outside the file types of hook $hook" ;;
              esac
              TOOLSEQ[$f]=$i
            done < <(nonplan_files "$commit")
          fi
        fi
        while IFS= read -r f; do
          [ -n "$f" ] && fail "$tag" "tool-only commit changed the .planning path $f"
        done < <(git diff --name-only "$commit^1" "$commit" -- .planning)
        ;;
      hand)
        [ "$np" -eq 1 ] || fail "$tag" "hand row has $np parents, expected 1"
        HANDS+=("$i:$commit")
        ;;
      docs)
        [ "$np" -eq 1 ] || fail "$tag" "docs row has $np parents, expected 1"
        while IFS= read -r f; do
          [ -n "$f" ] && case "$f" in *.py) fail "$tag" "docs commit changed the Python file $f" ;; esac
        done < <(nonplan_files "$commit")
        ;;
      snapshot)
        if ! git rev-parse --verify -q "${CODE_ONLY}^{commit}" > /dev/null 2>&1; then
          fail "$tag" "branch $CODE_ONLY does not exist"
        elif ! git merge-base --is-ancestor "$commit" "$CODE_ONLY" 2> /dev/null; then
          fail "$tag" "snapshot commit is not an ancestor of $CODE_ONLY"
        fi
        if git rev-list --first-parent "$HEAD_REF" | grep -qxF "$commit"; then
          fail "$tag" "snapshot commit is on the first-parent line of $HEAD_REF"
        fi
        ;;
    esac
  done

  # A hand row that touches a file an earlier-or-later tool-only row rewrote must come after that row.
  for s in "${HANDS[@]+"${HANDS[@]}"}"; do
    i=${s%%:*}
    commit=${s#*:}
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      if [ -n "${TOOLSEQ[$f]+x}" ] && [ "${TOOLSEQ[$f]}" -gt "$i" ]; then
        fail "${commit:0:8}" "hand row $i touches $f before the tool-only row ${TOOLSEQ[$f]} that rewrote it"
      fi
    done < <(nonplan_files "$commit")
  done

  # Completeness and order against the first-parent history.
  for c in "${E[@]+"${E[@]}"}"; do INE[$c]=1; done
  for c in "${E[@]+"${E[@]}"}"; do
    if [ -z "${INR[$c]+x}" ]; then
      if [ "$c" = "$mc" ]; then
        fail "${c:0:8}" "the merge row for merge_commit is missing from the ledger"
      else
        fail "${c:0:8}" "changed a file outside .planning/ but has no ledger row"
      fi
    fi
  done
  if [ -z "${INR[$mc]+x}" ] && [ -z "${INE[$mc]+x}" ]; then
    fail "${mc:0:8}" "the merge row for merge_commit is missing from the ledger"
  fi
  n=0
  for c in "${R[@]+"${R[@]}"}"; do
    if [ -z "${INE[$c]+x}" ]; then
      fail "${c:0:8}" "ledger row for a commit that is not a first-parent commit changing a file outside .planning/ in $pre..$HEAD_REF"
    else
      n=$((n + 1))
    fi
  done
  if [ "$n" -eq "${#E[@]}" ] && [ "${#R[@]}" -eq "${#E[@]}" ] && [ "${R[*]-}" != "${E[*]-}" ]; then
    fail ledger "rows are not in first-parent order (git rev-list --first-parent --reverse $pre..$HEAD_REF)"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S11 [REF|index] -- pyproject.toml is main's plus the branch's additions only (SYNC-11, SYNC-12, D-06)
# ---------------------------------------------------------------------------------------------------------
# Text of a path at REF (a commit or tree id; HEAD_REF by default) or, for `index`, as staged.
show_at() { # show_at REF PATH
  if [ "$1" = index ]; then git show ":$2" 2> /dev/null; else git show "$1:$2" 2> /dev/null; fi
}

S11_PY=$(
  cat << 'PYEOF'
import difflib
import re
import sys
import tomllib

main_txt = open(sys.argv[1], encoding='utf-8').read()
ref_txt = open(sys.argv[2], encoding='utf-8').read()
check_values = sys.argv[3] == '1'
out = []


def bad(item, why):
    out.append(f'{item}\t{why}')


def norm(txt):
    res = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith('#'):
            continue
        res.append(re.sub(r'\s+#.*$', '', s).strip())
    return res


ALLOWED_ADD = {
    '"timezonefinder>=6.0",',
    '"tblib",',
    '"graphifyy",',
    'exclude = [',
    '".planning",',
    '".planning/**",',
    '"solsys_code/**/migrations/*.py",',
    '"docs/notebooks/ESO_How_to_download_data.ipynb",',
    ']',
    'concurrency = ["multiprocessing", "thread"]',
    'parallel = true',
}
ALLOWED_REMOVE = {'exclude = ["solsys_code/**/migrations/*.py", ]'}

a, b = norm(main_txt), norm(ref_txt)
for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
    if tag in ('replace', 'delete'):
        for ln in a[i1:i2]:
            if ln not in ALLOWED_REMOVE:
                bad('line-removed', ln)
    if tag in ('replace', 'insert'):
        for ln in b[j1:j2]:
            if ln not in ALLOWED_ADD:
                bad('line-added', ln)

try:
    m = tomllib.loads(main_txt)
    r = tomllib.loads(ref_txt)
except Exception as exc:  # noqa: BLE001
    bad('toml', f'could not parse: {exc}')
    m = r = None


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


if m is not None:
    for path in [
        ('project', 'requires-python'),
        ('project', 'optional-dependencies', 'deploy'),
        ('build-system', 'requires'),
        ('tool', 'ruff', 'target-version'),
        ('tool', 'ruff', 'lint', 'ignore'),
        ('tool', 'ruff', 'lint', 'per-file-ignores'),
    ]:
        if get(m, path) != get(r, path):
            bad('.'.join(path), f'differs from merged_main: {get(r, path)!r} against {get(m, path)!r}')
    for path, extra in [
        (('project', 'dependencies'), ['timezonefinder>=6.0']),
        (('project', 'optional-dependencies', 'dev'), ['tblib', 'graphifyy']),
    ]:
        want = sorted((get(m, path) or []) + extra)
        have = sorted(get(r, path) or [])
        if want != have:
            bad('.'.join(path), f'is not merged_main plus {extra}: missing {sorted(set(want) - set(have))}, '
                f'unexpected {sorted(set(have) - set(want))}')
    cov = get(r, ('tool', 'coverage', 'run')) or {}
    if cov.get('concurrency') != ['multiprocessing', 'thread']:
        bad('tool.coverage.run.concurrency', f'is {cov.get("concurrency")!r}, expected ["multiprocessing", "thread"]')
    if cov.get('parallel') is not True:
        bad('tool.coverage.run.parallel', f'is {cov.get("parallel")!r}, expected true')
    if check_values:
        def need(path, value, label):
            have = get(r, path)
            if isinstance(value, str) and isinstance(have, list):
                ok = value in have
            else:
                ok = have == value
            if not ok:
                bad(label, f'D-06 value {value!r} not found in {have!r}')

        need(('project', 'requires-python'), '>=3.11', 'requires-python')
        need(('project', 'dependencies'), 'tomtoolkit>=3.2.2', 'tomtoolkit')
        need(('project', 'dependencies'), 'whitenoise>=6.12.0', 'whitenoise')
        need(('project', 'optional-dependencies', 'deploy'), 'gunicorn>=27.0.1', 'gunicorn')
        need(('project', 'optional-dependencies', 'dev'), 'factory_boy >=3.3.3,<3.4', 'factory_boy')
        need(('project', 'optional-dependencies', 'dev'), 'ruff>=0.17.6', 'ruff')
        need(('build-system', 'requires'), 'setuptools>=84.2.1', 'setuptools')
        need(('build-system', 'requires'), 'setuptools_scm>=10.3.4', 'setuptools_scm')
        need(('tool', 'ruff', 'target-version'), 'py311', 'target-version')

print('\n'.join(out))
PYEOF
)

check_S11() {
  local ref=${1:-$HEAD_REF} merged flag=0 item why
  ck_begin
  need_hash merged merged_main
  [ "$merged" = e232274e9e93f259f78622093af337ffeaca15de ] && flag=1
  if ! git cat-file -e "$merged:pyproject.toml" 2> /dev/null; then
    fail pyproject.toml "merged_main has no pyproject.toml"
    ck_end
    return
  fi
  if [ -z "$(show_at "$ref" pyproject.toml)" ]; then
    fail pyproject.toml "not readable at $ref"
    ck_end
    return
  fi
  while IFS=$'\t' read -r item why; do
    [ -n "$item" ] && fail "$item" "$why"
  done < <("$PY" -I -c "$S11_PY" <(git show "$merged:pyproject.toml") <(show_at "$ref" pyproject.toml) "$flag" 2>&1)
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S13 [COMMIT] -- tool-only ledger rows are pure (SYNC-13, D-07)
# ---------------------------------------------------------------------------------------------------------
S13_DIR=''
s13_cleanup() {
  if [ -n "$S13_DIR" ] && [[ $S13_DIR == "$HOME"/tmp/phase43-s13-* ]]; then
    git worktree remove --force "$S13_DIR/tree" > /dev/null 2>&1
    rm -rf "$S13_DIR"
    git worktree prune > /dev/null 2>&1
  fi
  S13_DIR=''
}

check_S13() {
  local only=${1:-} onlyfull='' line seq commit kind files command skip suite extra np want tag hook ext f re rc n found=0
  local -a rowlines=() exts=()
  ck_begin
  if [ -n "$only" ]; then
    onlyfull=$(git rev-parse --verify -q "${only}^{commit}") || setup_fail "S13: $only is not a commit"
  fi
  re='^pre-commit run ([A-Za-z0-9_-]+) --all-files$'
  mapfile -t rowlines < <(ledger_rows)
  for line in "${rowlines[@]+"${rowlines[@]}"}"; do
    IFS=$'\t' read -r seq commit kind files command skip suite extra <<< "$line"
    [ "$kind" = tool-only ] || continue
    if [ -n "$onlyfull" ] && [ "$commit" != "$onlyfull" ]; then continue; fi
    found=$((found + 1))
    tag=${commit:0:8}
    if ! [[ $commit =~ ^[0-9a-f]{40}$ ]] || ! git cat-file -e "${commit}^{commit}" 2> /dev/null; then
      fail "row-$seq" "commit '$commit' does not resolve"
      continue
    fi
    np=$(($(git rev-list --parents -n 1 "$commit" | wc -w) - 1))
    [ "$np" -eq 1 ] || fail "$tag" "tool-only commit has $np parents, expected 1"
    if ! [[ $command =~ $re ]]; then
      fail "$tag" "command '$command' is not of the form 'pre-commit run <hook-id> --all-files'"
      continue
    fi
    hook=${BASH_REMATCH[1]}
    if ! read -ra exts <<< "$(hook_exts "$hook")" || [ "${#exts[@]}" -eq 0 ]; then
      fail "$tag" "no file-type rule for hook $hook"
      continue
    fi
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      ext=${f##*.}
      case " ${exts[*]} " in
        *" $ext "*) ;;
        *) fail "$tag" "changed $f, outside the file types of hook $hook" ;;
      esac
    done < <(nonplan_files "$commit")
    while IFS= read -r f; do
      [ -n "$f" ] && fail "$tag" "changed the .planning path $f"
    done < <(git diff --name-only "$commit^1" "$commit" -- .planning)
    want=$(nonplan_files "$commit" | wc -l)
    [ "$files" = "$want" ] || fail "$tag" "files column is '$files', recomputed $want"
    git log -1 --format=%B "$commit" | grep -qF -- "$command" || fail "$tag" "commit message does not name the command $command"

    if [ "${SKIP_RERUN:-0}" != 1 ]; then
      mkdir -p "$HOME/tmp"
      S13_DIR=$(mktemp -d "$HOME/tmp/phase43-s13-XXXXXX")
      trap s13_cleanup EXIT INT TERM
      if ! git worktree add --detach -q "$S13_DIR/tree" "$commit^" > /dev/null 2>&1; then
        fail "$tag" "could not create the throwaway worktree on the parent"
      else
        rc=1
        for n in 1 2 3; do
          (cd "$S13_DIR/tree" && TMPDIR="$HOME/tmp" pre-commit run "$hook" --all-files > "$S13_DIR/run-$n.log" 2>&1)
          rc=$?
          [ "$rc" -eq 0 ] && break
        done
        if [ "$rc" -ne 0 ]; then
          fail "$tag" "re-run of '$command' still exits non-zero on the third run (log removed with the worktree)"
        else
          git -C "$S13_DIR/tree" add -u
          local got want_tree
          got=$(git -C "$S13_DIR/tree" write-tree)
          want_tree=$(git rev-parse "$commit^{tree}")
          if [ "$got" != "$want_tree" ]; then
            fail "$tag" "re-run tree differs from the commit's tree"
            while IFS= read -r f; do
              fail "$tag" "re-run differs at $f"
            done < <(git diff --name-only "$commit" "$got" 2> /dev/null)
          fi
        fi
      fi
      s13_cleanup
      trap - EXIT INT TERM
    fi
  done
  if [ -n "$onlyfull" ] && [ "$found" -eq 0 ]; then
    fail "$only" "no tool-only ledger row for this commit"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S15 [REF|index] -- the workflow and hook files keep what the branch and main each added (SYNC-15, D-09)
# ---------------------------------------------------------------------------------------------------------
# Whitespace-trimmed text of a file at REF, or the empty string.
trimmed_at() { show_at "$1" "$2" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }

s15_has() { grep -qxF -- "$2" <<< "$1"; }
s15_count() { grep -cxF -- "$2" <<< "$1"; }

check_S15() {
  local ref=${1:-$HEAD_REF} tc sm bd pc pcc next
  local MATRIX="python-version: ['3.11', '3.12', '3.14']"
  local UNIT='coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --parallel'
  ck_begin
  tc=$(trimmed_at "$ref" .github/workflows/testing-and-coverage.yml)
  sm=$(trimmed_at "$ref" .github/workflows/smoke-test.yml)
  bd=$(trimmed_at "$ref" .github/workflows/build-documentation.yml)
  pc=$(trimmed_at "$ref" .github/workflows/pre-commit-ci.yml)
  pcc=$(trimmed_at "$ref" .pre-commit-config.yaml)
  [ -n "$tc" ] || fail testing-and-coverage.yml "not readable at $ref"
  [ -n "$sm" ] || fail smoke-test.yml "not readable at $ref"
  [ -n "$bd" ] || fail build-documentation.yml "not readable at $ref"
  [ -n "$pc" ] || fail pre-commit-ci.yml "not readable at $ref"
  [ -n "$pcc" ] || fail .pre-commit-config.yaml "not readable at $ref"

  if [ -n "$tc" ]; then
    s15_has "$tc" "$MATRIX" || fail testing-and-coverage.yml "missing the line $MATRIX"
    s15_has "$tc" 'timeout-minutes: 30' || fail testing-and-coverage.yml "missing timeout-minutes: 30"
    s15_has "$tc" 'timeout-minutes: 20' || fail testing-and-coverage.yml "missing timeout-minutes: 20"
    [ "$(s15_count "$tc" 'timeout-minutes: 10')" -ge 2 ] || fail testing-and-coverage.yml "fewer than two timeout-minutes: 10"
    [ "$(s15_count "$tc" '- name: Seed MPC observatory codes')" -eq 2 ] || fail testing-and-coverage.yml "not exactly two Seed MPC observatory codes steps"
    ! grep -qF 'sudo apt-get update' <<< "$tc" || fail testing-and-coverage.yml "has a sudo apt-get update line"
    s15_has "$tc" "$UNIT" || fail testing-and-coverage.yml "missing the unit step line $UNIT"
    s15_has "$tc" 'coverage combine' || fail testing-and-coverage.yml "missing the coverage combine line"
    ! grep -qF 'coverage erase' <<< "$tc" || fail testing-and-coverage.yml "has a coverage erase line (D-09 keeps the CI step as the branch has it)"
    s15_has "$tc" 'python manage.py test --tag functional' || fail testing-and-coverage.yml "missing the functional test line"
  fi
  if [ -n "$sm" ]; then
    s15_has "$sm" "$MATRIX" || fail smoke-test.yml "missing the line $MATRIX"
    grep -qxF -- '- name: Seed MPC observatory codes' <<< "$sm" || fail smoke-test.yml "missing a Seed MPC observatory codes step"
    ! grep -qF 'sudo apt-get update' <<< "$sm" || fail smoke-test.yml "has a sudo apt-get update line"
    s15_has "$sm" 'python manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault' || fail smoke-test.yml "missing the serial unit test line"
    ! grep -E 'manage\.py test' <<< "$sm" | grep -qF -- '--parallel' || fail smoke-test.yml "a manage.py test line carries --parallel (the smoke test stays serial)"
  fi
  if [ -n "$bd" ]; then
    s15_has "$bd" 'timeout-minutes: 15' || fail build-documentation.yml "missing timeout-minutes: 15"
    grep -qxF -- '- name: Seed MPC observatory codes' <<< "$bd" || fail build-documentation.yml "missing a Seed MPC observatory codes step"
    if [ "$(s15_count "$bd" 'sudo apt-get update')" -ne 1 ]; then
      fail build-documentation.yml "not exactly one sudo apt-get update line"
    else
      next=$(grep -xF -A 3 -- 'sudo apt-get update' <<< "$bd" | sed 1d | grep -v '^$' | head -1)
      [ "$next" = 'sudo apt-get install pandoc' ] || fail build-documentation.yml "the line after sudo apt-get update is '$next', expected sudo apt-get install pandoc"
    fi
  fi
  if [ -n "$pc" ]; then
    s15_has "$pc" 'timeout-minutes: 15' || fail pre-commit-ci.yml "missing timeout-minutes: 15"
    ! grep -qF 'sudo apt-get update' <<< "$pc" || fail pre-commit-ci.yml "has a sudo apt-get update line"
  fi
  if [ -n "$pcc" ]; then
    [ "$(s15_count "$pcc" 'rev: v0.17.6')" -eq 2 ] || fail .pre-commit-config.yaml "not exactly two rev: v0.17.6 lines"
    grep -qF 'coverage erase && coverage run manage.py test --exclude-tag functional --exclude-tag ephemeris_segfault --exclude-tag migration --parallel && coverage combine' <<< "$pcc" \
      || fail .pre-commit-config.yaml "the django-test entry lacks the erase, run, combine command"
    grep -qF 'exclude: ^docs/notebooks/pre_executed' <<< "$pcc" || fail .pre-commit-config.yaml "missing exclude: ^docs/notebooks/pre_executed"
    s15_has "$pcc" '- id: pre-executed-nb-never-execute' || fail .pre-commit-config.yaml "missing the pre-executed-nb-never-execute hook"
    grep -qF '["docs/notebooks/pre_executed/"]' <<< "$pcc" || fail .pre-commit-config.yaml "the pre-executed hook lacks docs/notebooks/pre_executed/"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S16 -- no skip or tag line is new on the branch unless main brought it (SYNC-16, D-10)
# ---------------------------------------------------------------------------------------------------------
check_S16() {
  local pre merged mb pat='@skip|skipTest\(|skipIf|skipUnless|expectedFailure|@tag\(' l
  ck_begin
  need_hash pre pre_merge_head
  need_hash merged merged_main
  mb=$(git merge-base "$pre" "$merged") || setup_fail "S16: no merge base for $pre and $merged"
  added() { git diff "$1" "$2" -- solsys_code | grep -E '^\+' | grep -vE '^\+\+\+ ' | sed 's/^+//; s/^[[:space:]]*//; s/[[:space:]]*$//' | grep -E "$pat" | sort -u; }
  while IFS= read -r l; do
    [ -n "$l" ] && fail "solsys_code" "new skip or tag line not from main: $l"
  done < <(comm -23 <(added "$pre" "$HEAD_REF") <(added "$mb" "$merged"))
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S23 -- the code-only snapshot is clean and equal to the proof head's code (SYNC-23, D-18)
# ---------------------------------------------------------------------------------------------------------
check_S23() {
  local merged snap proof p
  ck_begin
  need_hash merged merged_main
  need_hash snap snapshot_commit
  proof=$(ledger_get proof_head)
  if ! git rev-parse --verify -q "${CODE_ONLY}^{commit}" > /dev/null 2>&1; then
    fail "$CODE_ONLY" "branch does not exist"
  elif ! git merge-base --is-ancestor "$snap" "$CODE_ONLY" 2> /dev/null; then
    fail snapshot_commit "$snap is not an ancestor of $CODE_ONLY"
  fi
  git merge-base --is-ancestor "$merged" "$snap" 2> /dev/null || fail merged_main "$merged is not an ancestor of the snapshot $snap"
  while IFS= read -r p; do
    fail "$p" "the snapshot tree holds a path that must not be pushed"
  done < <(git ls-tree -r --name-only "$snap" | grep -E '^\.planning/|\.sqlite3$|(^|/)local_settings\.py$|(^|/)reqgroup_[^/]*\.json$|(^|/)proposal_[^/]*\.json$')
  git diff --quiet "$snap" "$HEAD_REF" -- . ':(exclude).planning' || fail snapshot_commit "code differs from $HEAD_REF outside .planning"
  if [ -n "$proof" ] && [ "$proof" != pending ]; then
    git cat-file -e "${proof}^{commit}" 2> /dev/null || fail proof_head "$proof does not resolve"
    git diff --quiet "$proof" "$snap" -- . ':(exclude).planning' || fail proof_head "code differs between proof_head and the snapshot outside .planning"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# S24 -- no stale version or wording in CLAUDE.md and .planning/codebase/*.md (SYNC-24, D-04, D-08)
# ---------------------------------------------------------------------------------------------------------
check_S24() {
  local STALE='(^|[^0-9.])3\.10([^0-9]|$)|v0\.16|ruff 0\.16|ruff>=0\.16|py310|tomtoolkit>=3\.1\.0|TOM Toolkit 3\.1\.0'
  local f l n txt bullet whole idx
  ck_begin
  for f in CLAUDE.md .planning/codebase/*.md; do
    [ -f "$f" ] || continue
    while IFS= read -r l; do
      n=${l%%:*}
      txt=${l#*:}
      txt=$(sed 's/^[[:space:]]*//' <<< "$txt")
      fail "$f:$n" "stale match: ${txt:0:100}"
    done < <(grep -nE -- "$STALE" "$f")
  done
  if [ ! -f CLAUDE.md ]; then
    fail CLAUDE.md "missing"
    ck_end
    return
  fi
  bullet=$(awk '/^- Database is local SQLite/ { on = 1; printf "%s", $0; next } on && (/^- / || /^## /) { exit } on { printf " %s", $0 } END { print "" }' CLAUDE.md | tr -s ' ')
  if [ -z "$bullet" ]; then
    fail CLAUDE.md "the '- Database is local SQLite' bullet was not found"
  else
    grep -qF 'src/fomo/local_settings.py' <<< "$bullet" || fail CLAUDE.md "Conventions bullet does not name src/fomo/local_settings.py"
    grep -qF 'fomo.local_settings' <<< "$bullet" || fail CLAUDE.md "Conventions bullet does not say it is imported as fomo.local_settings"
    ! grep -qF 'relative-imported' <<< "$bullet" || fail CLAUDE.md "Conventions bullet still says relative-imported"
  fi
  whole=$(tr '\n' ' ' < CLAUDE.md | tr -s ' ')
  ! grep -qF '`coverage erase`/`coverage combine` on the CI unit-test step' <<< "$whole" \
    || fail CLAUDE.md 'still says `coverage erase`/`coverage combine` on the CI unit-test step'
  grep -qF 'v0.17.6' <<< "$whole" || fail CLAUDE.md "does not mention v0.17.6"
  grep -qF '3.11–3.14' <<< "$whole" || fail CLAUDE.md "does not mention 3.11–3.14"
  idx=$(grep -nF 'Runbooks <runbooks/telescope_runs_calendar>' docs/index.rst | head -1 | cut -d: -f1)
  if [ -z "$idx" ]; then
    fail docs/index.rst "no Runbooks <runbooks/telescope_runs_calendar> line"
  else
    grep -qE "docs/index\.rst:$idx([^0-9]|\$)" <<< "$whole" || fail CLAUDE.md "does not cite docs/index.rst:$idx"
  fi
  ck_end
}

# ---------------------------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------------------------
is_check_id() {
  case "$1" in S09 | S11 | S13 | S15 | S16 | S23 | S24 | S25 | all) return 0 ;; *) return 1 ;; esac
}

run_one() {
  local id=$1
  shift
  LABEL="$id${1:+ $1}"
  "check_$id" "$@"
}

main() {
  setup_guard
  local want_all=0 id
  [ $# -ge 1 ] || setup_fail "no check given (S09 S11 S13 S15 S16 S23 S24 S25 or all)"
  while [ $# -gt 0 ]; do
    id=$1
    shift
    case "$id" in
      all)
        want_all=1
        run_one S09
        run_one S11
        run_one S15
        run_one S16
        run_one S24
        run_one S25
        if [ "${SKIP_RERUN:-0}" != 1 ]; then run_one S13; fi
        local snap
        snap=$(ledger_get snapshot_commit)
        if [ -n "$snap" ] && [ "$snap" != pending ]; then run_one S23; fi
        ;;
      S11 | S13 | S15)
        if [ $# -ge 1 ] && ! is_check_id "$1"; then
          run_one "$id" "$1"
          shift
        else
          run_one "$id"
        fi
        ;;
      S09 | S16 | S23 | S24 | S25)
        run_one "$id"
        ;;
      *)
        setup_fail "unknown id $id"
        ;;
    esac
  done
  if [ "$want_all" -eq 1 ] && [ "$FAILS" -eq 0 ]; then echo "ALL OK"; fi
  [ "$FAILS" -eq 0 ]
}

main "$@"
