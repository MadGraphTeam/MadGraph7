#!/usr/bin/env bash
# usage: trim_cargo_cache.sh <cache-root> <crate> [<crate> ...]
#
# Shrink pyamplicol's Cargo build tree (<cache-root>/cargo-home and
# <cache-root>/cargo-target, as build_backend/_pyamplicol_build.py lays them
# out) before warm_cache.yml saves it. The entry is keyed on Cargo.lock and the
# toolchain only, so what it is worth restoring is the compiled dependencies.
# Removed, because the next build recreates it anyway:
#  - cargo-home/registry/src and cargo-home/git/checkouts: unpacked sources,
#    re-extracted from registry/cache and git/db (kept) without a download;
#  - in every profile directory (release, sdk, <triple>/sdk, ...): the
#    incremental/ state and everything built from the workspace's own crates
#    (deps, .fingerprint, build script outputs, the final libraries). Their
#    sources change with almost every commit, so a restored copy was stale.
# Cargo treats a crate whose output files are missing as dirty and rebuilds
# it, so trimming can only cost time, never correctness.
#
# On 2026-12-15 the untrimmed tree was 8.2 GB on disk, 2.7 GB in the cache.
set -euo pipefail

root=${1:?usage: trim_cargo_cache.sh <cache-root> <crate> [<crate> ...]}
shift
[ -d "$root" ] || { echo "no Cargo build tree at $root, nothing to trim"; exit 0; }

echo "before: $(du -sh "$root" | cut -f1)"

rm -rf "$root/cargo-home/registry/src" "$root/cargo-home/git/checkouts"

# Profile directories are the ones holding a .fingerprint/ directory:
# cargo-target/<profile> and cargo-target/<triple>/<profile>.
while IFS= read -r fingerprint; do
  profile=$(dirname "$fingerprint")
  rm -rf "$profile/incremental"
  # The final artifacts (lib*.so, lib*.a, *.d) sit directly in the profile directory.
  find "$profile" -maxdepth 1 -type f -delete
  # Only "<crate>-<hash>" entries: a dependency named "<crate>-macros" stays.
  for crate in "$@"; do
    dashed=${crate//_/-}
    under=${crate//-/_}
    for entry in "$profile/.fingerprint/$dashed"-* "$profile/build/$dashed"-*; do
      [[ "$(basename "$entry")" =~ ^${dashed}-[0-9a-f]+$ ]] && rm -rf "$entry"
    done
    for entry in "$profile/deps/lib$under"-* "$profile/deps/$under"-*; do
      [[ "$(basename "$entry")" =~ ^(lib)?${under}-[0-9a-f]+(\..*)?$ ]] && rm -f "$entry"
    done
  done
done < <(find "$root/cargo-target" -maxdepth 3 -type d -name .fingerprint 2>/dev/null)

echo "after:  $(du -sh "$root" | cut -f1)"
du -h -d 3 "$root" | sort -h | tail -n 15
