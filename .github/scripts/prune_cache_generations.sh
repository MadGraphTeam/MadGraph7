#!/usr/bin/env bash
# usage: prune_cache_generations.sh <key> [<key> ...]
#
# For each content-addressed cache key "<prefix>-<hash>" just saved, delete
# every other entry whose key starts with "<prefix>-": the older generations.
# Without this every pyamplicol source change left a new install (~0.25 GB),
# Cargo build tree (~2.7 GB) and pip generation behind, and the repository
# went over its 10 GB cache quota (13.3 GB on 2026-12-15, 7.9 GB of it three
# Cargo trees). Over the quota GitHub evicts the least recently used entries,
# and the heptools caches, which only a full warm_cache run can rebuild, are
# among them. Run it only after the save succeeded, so a failed save never
# leaves a prefix with no entry at all.
#
# Needs GH_TOKEN with actions: write and GITHUB_REPOSITORY.
set -uo pipefail

for keep in "$@"; do
  if [ -z "$keep" ] || [[ "$keep" != *-* ]]; then
    echo "::warning::prune_cache_generations: '$keep' is not a <prefix>-<hash> key, skipped"
    continue
  fi
  prefix="${keep%-*}-"
  entries=$(gh cache list --repo "$GITHUB_REPOSITORY" --key "$prefix" --limit 100 \
              --json id,key,sizeInBytes \
              --jq '.[] | "\(.id) \(.sizeInBytes) \(.key)"') || {
    echo "::warning::could not list the caches with prefix '$prefix'"
    continue
  }
  found=false
  while read -r id size key; do
    [ -n "${id:-}" ] || continue
    if [ "$key" = "$keep" ]; then
      found=true
      continue
    fi
    # A longer prefix of another cache family would also match: only delete
    # "<prefix><hash>" keys, never "<prefix><more>-<hash>".
    rest="${key#"$prefix"}"
    if [[ "$rest" == *-* ]]; then
      continue
    fi
    echo "deleting $key ($((size / 1048576)) MiB, id $id)"
    gh cache delete "$id" --repo "$GITHUB_REPOSITORY" || true
  done <<< "$entries"
  $found || echo "::notice::$keep is not listed (yet); its older generations were pruned anyway"
done

usage=$(gh api "repos/$GITHUB_REPOSITORY/actions/cache/usage" --jq .active_caches_size_in_bytes 2>/dev/null || echo "")
if [ -n "$usage" ]; then
  echo "repository cache usage: $((usage / 1048576)) MiB"
  # 9 GiB: leave room under the 10 GB quota before GitHub starts evicting.
  if [ "$usage" -gt 9663676416 ]; then
    echo "::warning::Actions caches use $((usage / 1048576)) MiB, close to the 10 GB quota: least recently used entries (heptools included) are evicted beyond it."
  fi
fi
