#!/usr/bin/env bash
# Reapply our H3 work onto today's upstream in a THROWAWAY worktree: a new branch
# `local/ornith-h3-on-<upstream-sha>` built from `origin/main`, never a rewrite of
# `local/ornith-h3`, never a push, and no write to the checkout you run it from.
#
# WHY ONE SQUASHED MERGE, NOT A REBASE (measured on upstream 774be410, 2026-12-12):
# 84 of our 112 non-merge commits touch a file upstream also changed, and upstream
# replaced the files our oldest commits edit (`src/gen.zig`, `src/server.zig` were
# split into `src/host/`), so `git rebase --onto` opens with spurious modify/delete
# conflicts and expects one resolution per commit. Replaying our delta as ONE
# 3-way merge lets git's rename detection map the old paths once and lands the
# whole thing in ~15 conflicted files; `--squash` records that as one commit whose
# diff against origin/main IS our delta. Our per-commit history stays on
# local/ornith-h3; only the reapplication is squashed.
#
# Usage:
#   scripts/h3-reapply-upstream.sh              # fetch, worktree, squash-merge
#   scripts/h3-reapply-upstream.sh --continue   # after you resolved: commit, then verify
#   scripts/h3-reapply-upstream.sh --verify     # closure check + build + tests, no git
#
# Exit: 0 done, 2 refused (disk/branch/worktree), 3 conflicts left for a human,
#       4 built nothing because the MLX pin moved (needs ./scripts/build-mlx.sh),
#       5 a build or test failed.
set -euo pipefail

REPO_ARG=""
OURS=local/ornith-h3
UPSTREAM=origin/main
MODE=start
WORKTREE=""
SKIP_BUILD=0
MIN_FREE_GIB="${MIN_FREE_GIB:-20}"
# Non-GPU H3 suites. The end-to-end `tests/test_*.sh` scripts load a real pack and
# render, so they are NOT here: this stage is type-check + unit tests only.
H3_TEST_FILTER="${H3_TEST_FILTER:-h3}"

die() { echo "h3-reapply: $*" >&2; exit 2; }
say() { echo "[h3-reapply] $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --ours) OURS="${2:?--ours needs a ref}"; shift 2 ;;
    --upstream) UPSTREAM="${2:?--upstream needs a ref}"; shift 2 ;;
    --worktree) WORKTREE="${2:?--worktree needs a path}"; shift 2 ;;
    --min-free-gib) MIN_FREE_GIB="${2:?--min-free-gib needs a number}"; shift 2 ;;
    --repo) REPO_ARG="${2:?--repo needs a path}"; shift 2 ;;
    --test-filter) H3_TEST_FILTER="${2:?--test-filter needs a substring}"; shift 2 ;;
    --continue) MODE=continue; shift ;;
    --verify) MODE=verify; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | grep '^#' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1 (--help)" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# --repo, else the repo this script sits in, else the one you are standing in.
REPO="${REPO_ARG:-$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || git -C "$PWD" rev-parse --show-toplevel)}"
[ -n "$REPO" ] || die "not in a git checkout; pass --repo /path/to/mlx-serve"
GIT="git -C $REPO"

# The worktree's parent is the REPO's parent, never inside the repo, so the checkout
# you ran this from sees nothing new and `git status` there stays clean.
DEFAULT_ROOT="$(cd "$REPO/.." && pwd)"

free_gib() { # of the volume that holds $1's nearest existing ancestor
  local p="$1"
  while [ ! -d "$p" ]; do p="$(dirname "$p")"; done
  df -k "$p" | awk 'NR==2 { printf "%d", $4/1048576 }'
}

# ---------------------------------------------------------------- verify only --
verify() {
  local wt="$1"
  [ -d "$wt" ] || die "no worktree at $wt (run without --verify first)"
  local fail=0

  # The closure check reads three files the branch cannot carry (they are untracked
  # in the owner's checkout by design); a fresh worktree does not have them.
  local rel
  for rel in .cursor/rules/00-repo-topology.mdc docs/gotchas/repo-topology.md .githooks/pre-push; do
    if [ ! -e "$wt/$rel" ] && [ -e "$REPO/$rel" ]; then
      mkdir -p "$wt/$(dirname "$rel")" && cp "$REPO/$rel" "$wt/$rel"
    fi
  done

  say "closure check"
  if ( cd "$wt" && ./scripts/h3-closure-check.sh ); then :; else fail=1; fi

  # lib/mlx is a build artifact (gitignored): a fresh worktree has none, and the caller's copy is
  # only usable when it was built from the SAME mlx / mlx-c this branch pins — build-mlx.sh writes
  # that into lib/mlx/.version. lib/llama is the other artifact the link step needs.
  local pin_mlx pin_mlxc stamp="" staged=0
  pin_mlx="$(cd "$wt" && git rev-parse --short=12 "HEAD:lib/mlx-src" 2>/dev/null || true)"
  pin_mlxc="$(cd "$wt" && git rev-parse --short=12 "HEAD:lib/mlxc-src" 2>/dev/null || true)"
  [ -f "$wt/lib/mlx/.version" ] && stamp="$(cat "$wt/lib/mlx/.version")"
  case "$stamp" in
    *"mlx=$pin_mlx"*"mlxc=$pin_mlxc"*) staged=1 ;;
  esac
  if [ "$staged" = 1 ]; then
    say "lib/mlx staged at the branch's pins ($stamp)"
  elif [ -d "$wt/lib/mlx" ]; then
    say "lib/mlx is stale ('$stamp'), this branch pins mlx=$pin_mlx mlxc=$pin_mlxc"
  elif [ -f "$REPO/lib/mlx/.version" ]; then
    case "$(cat "$REPO/lib/mlx/.version")" in
      *"mlx=$pin_mlx"*"mlxc=$pin_mlxc"*)
        say "staging lib/mlx from $REPO (same pins)"
        cp -R "$REPO/lib/mlx" "$wt/lib/MLX_TMP" && mv "$wt/lib/MLX_TMP" "$wt/lib/mlx"
        staged=1
        ;;
    esac
  fi
  if [ ! -f "$wt/lib/llama/lib/libllama.dylib" ]; then
    say "fetching lib/llama (scripts/fetch-llama.sh)"
    ( cd "$wt" && ./scripts/fetch-llama.sh >/dev/null ) || say "  fetch-llama failed: the link step will"
  fi
  if [ "$staged" = 0 ]; then
    cat >&2 <<EOF
[h3-reapply] NOT BUILDING: this branch needs lib/mlx built at its own pins:
  cd $wt && git submodule update --init lib/mlx-src lib/mlxc-src && ./scripts/build-mlx.sh
  scripts/h3-reapply-upstream.sh --verify --worktree $wt
Nothing else here is trustworthy until that runs: the FFI in src/mlx/ffi.zig is
generated against the pinned mlx-c.
EOF
    return 4
  fi

  # Zig: the branch pins a version in build.zig + scripts/fetch-zig.sh. Use $ZIG, else
  # a `zig` on PATH that already satisfies the pin, else stage it in the worktree
  # (never upgrade the caller's .zig-toolchain).
  local need zig_bin
  need="$(sed -n 's/.*requires Zig \([0-9][0-9.]*[0-9]\).*/\1/p' "$wt/build.zig" 2>/dev/null | head -1)"
  if [ -n "${ZIG:-}" ]; then
    zig_bin="$ZIG"
  elif command -v zig >/dev/null 2>&1 && { [ -z "$need" ] || [ "$(zig version)" = "$need" ]; }; then
    zig_bin="$(command -v zig)"
  else
    say "staging Zig ${need:-pinned} in the worktree"
    ( cd "$wt" && ./scripts/fetch-zig.sh >/dev/null )
    zig_bin="$wt/.zig-toolchain/zig"
  fi
  say "zig $("$zig_bin" version) (want ${need:-any})"

  # ReleaseFast: Debug is 2-4x slower and reads like a regression. `check` first —
  # 35 s of Sema finds the merged-tree type errors that a test build buries.
  say "zig build check"
  if ( cd "$wt" && "$zig_bin" build check ); then :; else fail=1; fi
  say "zig build lint"
  if ( cd "$wt" && "$zig_bin" build lint ); then :; else fail=1; fi
  if [ "$fail" = 0 ]; then
    say "zig build test -Dtest-filter=$H3_TEST_FILTER"
    if ( cd "$wt" && "$zig_bin" build test -Dtest-filter="$H3_TEST_FILTER" ); then :; else fail=1; fi
  else
    say "skipping tests: the build did not pass"
  fi

  echo
  echo "------------------------------------------------------------"
  if [ "$fail" = 0 ]; then
    say "summary: closure check, check, lint and the $H3_TEST_FILTER tests pass in $wt"
    say "still unproven: a real render. Tests here never load a pack or touch the GPU,"
    say "so one H3 still (or a short clip) on the new branch is the owner's call."
    return 0
  fi
  say "summary: FAILED in $wt (see above)"
  return 5
}

if [ "$MODE" = verify ]; then
  if [ -z "$WORKTREE" ]; then
    short="$($GIT rev-parse --short "$UPSTREAM")"
    WORKTREE="$DEFAULT_ROOT/mlx-serve-on-$short"
  fi
  verify "$WORKTREE"
  exit $?
fi

# --------------------------------------------------------------------- start ---
if [ "$MODE" = start ]; then
  # `remote.origin.fetch` names `feature/minmax-h3`, which upstream deleted: a plain
  # `git fetch origin` aborts on the missing ref and updates NOTHING. Name main's
  # refspec explicitly so a stale entry in someone's config cannot block the run.
  say "fetching $UPSTREAM"
  $GIT fetch origin "+refs/heads/main:refs/remotes/origin/main" || die "fetch failed"

  short="$($GIT rev-parse --short "$UPSTREAM")"
  branch="local/ornith-h3-on-$short"
  [ -n "$WORKTREE" ] || WORKTREE="$DEFAULT_ROOT/mlx-serve-on-$short"

  if $GIT rev-parse --verify --quiet "refs/heads/$branch" >/dev/null; then
    die "$branch already exists; --verify --worktree $WORKTREE re-checks it, or delete the branch and worktree first"
  fi
  [ -e "$WORKTREE" ] && die "$WORKTREE exists; pass --worktree to use another path"

  avail="$(free_gib "$(dirname "$WORKTREE")")"
  [ "$avail" -ge "$MIN_FREE_GIB" ] || die "only ${avail} GiB free (need $MIN_FREE_GIB): free space, then re-run"

  ours_n="$($GIT rev-list --count "$UPSTREAM..$OURS")"
  say "reapplying $ours_n commits of $OURS onto $UPSTREAM ($short)"

  $GIT worktree add -b "$branch" "$WORKTREE" "$UPSTREAM" >/dev/null
  say "worktree $WORKTREE on $branch"

  if git -C "$WORKTREE" -c core.hooksPath=/dev/null merge --squash "$OURS" >/tmp/h3-reapply-merge.$$ 2>&1; then
    rm -f /tmp/h3-reapply-merge.$$
    say "clean merge"
  else
    status=$?
    echo
    echo "------------------------------------------------------------"
    echo "CONFLICTS: the merge stopped. Worktree left for a human or a worker:"
    echo "  cd $WORKTREE"
    echo
    echo "Conflicted files:"
    git -C "$WORKTREE" diff --name-only --diff-filter=U | sed 's/^/  /'
    echo
    echo "Merge output:"
    sed 's/^/  /' /tmp/h3-reapply-merge.$$ | grep -E 'CONFLICT|error:' || true
    rm -f /tmp/h3-reapply-merge.$$
    echo
    echo "Nothing is committed and $OURS is untouched. Resolve, then:"
    echo "  scripts/h3-reapply-upstream.sh --continue --worktree $WORKTREE"
    exit 3
  fi
  MODE=continue
fi

# ------------------------------------------------------------------ continue ---
if [ -n "$WORKTREE" ] && [ ! -d "$WORKTREE" ]; then
  short="$($GIT rev-parse --short "$UPSTREAM")"
  WORKTREE="$DEFAULT_ROOT/mlx-serve-on-$short"
fi
[ -d "$WORKTREE" ] || die "no worktree to continue in (pass --worktree)"

if [ -n "$(git -C "$WORKTREE" diff --name-only --diff-filter=U)" ]; then
  echo "still conflicted:" >&2
  git -C "$WORKTREE" diff --name-only --diff-filter=U | sed 's/^/  /' >&2
  exit 3
fi

# `merge --squash` records SQUASH_MSG, not MERGE_HEAD: that is what says a merge
# is waiting to become one commit.
gitdir="$(git -C "$WORKTREE" rev-parse --git-dir)"
if git -C "$WORKTREE" rev-parse --verify --quiet MERGE_HEAD >/dev/null || [ -f "$gitdir/SQUASH_MSG" ]; then
  if git -C "$WORKTREE" diff --cached --quiet; then
    say "nothing staged to commit"
  else
    short="$($GIT rev-parse --short "$UPSTREAM")"
    ours_n="$($GIT rev-list --count "$UPSTREAM..$OURS")"
    git -C "$WORKTREE" -c core.hooksPath=/dev/null commit --quiet -F - <<EOF
h3: reapply our $ours_n commits onto upstream $short

One squashed merge of $OURS onto $UPSTREAM, not a rebase: upstream split the
files our oldest commits edit (src/gen.zig, src/server.zig) into src/host/ and
touched 44 of the files we changed, so a per-commit replay conflicts per commit
on renames a single 3-way merge resolves once.

The per-commit history stays on $OURS. This branch's diff against $UPSTREAM is
the same delta.
EOF
    rm -f "$gitdir/SQUASH_MSG" "$gitdir/MERGE_MSG" "$gitdir/AUTO_MERGE"
    say "committed $(git -C "$WORKTREE" rev-parse --short HEAD) on $(git -C "$WORKTREE" rev-parse --abbrev-ref HEAD)"
  fi
fi

verify "$WORKTREE"
