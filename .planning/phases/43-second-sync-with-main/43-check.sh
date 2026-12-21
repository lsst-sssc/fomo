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
# Checks added by Task 2 of plan 43-01.
# ---------------------------------------------------------------------------------------------------------
check_S11() { echo "FAIL setup S11 not implemented yet"; exit 2; }
check_S13() { echo "FAIL setup S13 not implemented yet"; exit 2; }
check_S15() { echo "FAIL setup S15 not implemented yet"; exit 2; }
check_S16() { echo "FAIL setup S16 not implemented yet"; exit 2; }
check_S23() { echo "FAIL setup S23 not implemented yet"; exit 2; }
check_S24() { echo "FAIL setup S24 not implemented yet"; exit 2; }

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
