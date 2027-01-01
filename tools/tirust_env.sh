#!/usr/bin/env bash
# Source from the MadGraph checkout. Prefer the pinned dev shell; this offline
# fallback discovers already-installed tools without modifying reference trees.
# Cargo needs network access unless its crates are already cached: see the
# CARGO_HOME note below and tools/tirust_capture/README.md.
TIRUST_MG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export TIRUST_MG_ROOT
# The Python discovery probe imports NumPy before the rest of the environment
# is populated. Keep that probe single-threaded too on shared build hosts.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$TIRUST_MG_ROOT/.tirust-build/matplotlib}"
mkdir -p "$MPLCONFIGDIR"
_tirust_find_tool() {
    local name="$1" pattern candidate
    shift
    command -v "$name" >/dev/null 2>&1 && return 0
    for pattern in "$@"; do
        for candidate in /nix/store/$pattern/bin/"$name"; do
            if [[ -x "$candidate" ]]; then
                PATH="$PATH:${candidate%/*}"
                export PATH
                return 0
            fi
        done
    done
    printf 'Missing %s; activate the project Nix development shell.\n' "$name" >&2
    return 1
}
_tirust_find_tool rustc '*-rustc-1.97.1' '*-rustc-1.*' || return 1
_tirust_find_tool cargo '*-cargo-1.97.1' '*-cargo-1.*' || return 1
_tirust_find_tool cc '*-gcc-wrapper-15.2.0' '*-gcc-wrapper-*' || return 1
_tirust_find_tool gcc '*-gcc-wrapper-15.2.0' '*-gcc-wrapper-*' || return 1
_tirust_find_tool c++ '*-gcc-wrapper-15.2.0' '*-gcc-wrapper-*' || return 1
_tirust_find_tool gfortran '*-gfortran-wrapper-15.2.0' '*-gfortran-wrapper-*' || return 1
_tirust_find_tool ar '*-binutils-wrapper-*' || return 1
_tirust_find_tool make '*-gnumake-4.4.1' '*-gnumake-*' || return 1
_tirust_find_tool patch '*-patch-*' || return 1
_tirust_find_tool m4 '*-gnum4-*' '*-m4-*' || return 1
_tirust_find_tool cmake '*-cmake-*' || return 1
_tirust_find_tool pkg-config '*-pkg-config-wrapper-*' || return 1
if ! command -v python3 >/dev/null 2>&1; then
    for _tirust_python in /nix/store/*-python3-3.13.*-env/bin/python3; do
        if [[ -x "$_tirust_python" ]] && "$_tirust_python" -c 'import numpy,scipy,matplotlib,pytest,six' >/dev/null 2>&1; then
            PATH="$PATH:${_tirust_python%/*}"
            export PATH
            break
        fi
    done
fi
_tirust_find_tool python3 '*-python3-3.13.*-env' '*-python3-3.*' || return 1
_tirust_find_tool typst '*-typst-0.15.1' '*-typst-*' || return 1
_tirust_find_tool pdftoppm '*-poppler-utils-*' '*-poppler-*' || return 1
_tirust_find_tool curl '*-curl-*' || return 1
_tirust_find_tool wget '*-wget-*' || return 1
# Cargo's build-dir (CARGO_BUILD_BUILD_DIR, or build.build-dir in a Cargo
# configuration) is left to the user's environment: shared build hosts may
# require Cargo intermediates in a site cache. Without one, Cargo keeps them in
# the target directory.
# Cargo's directories as it resolves them from this checkout with CARGO_HOME
# set to $1 (empty: Cargo's default home): target, build-dir, workspace root.
_tirust_cargo_dirs() {
    local home=(env -u CARGO_HOME)
    [[ -n "$1" ]] && home=(env "CARGO_HOME=$1")
    (cd "$TIRUST_MG_ROOT" && "${home[@]}" cargo metadata --no-deps --offline --format-version=1 \
        --manifest-path vendor/tirust/Cargo.toml 2>/dev/null) | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d["target_directory"], d.get("build_directory") or "", d["workspace_root"], sep="\n")' 2>/dev/null
}
# CARGO_HOME defaults to .tirust-build/cargo-home: once filled, it builds
# offline and keeps registry and Git checkouts out of $HOME. Another CARGO_HOME
# can change Cargo's settings: ~/.cargo/config.toml is then read only for builds
# below $HOME, and a {cargo-cache-home} build-dir follows CARGO_HOME. So the
# local default applies only if Cargo resolves the same directories with it;
# otherwise CARGO_HOME stays ~/.cargo, and builds need the crates cached there
# or network access.
_tirust_dirs=
if [[ -z "${CARGO_HOME:-}" ]]; then
    _tirust_dirs=$(_tirust_cargo_dirs "")
    if [[ -n "$_tirust_dirs" &&
          "$_tirust_dirs" == "$(_tirust_cargo_dirs "$TIRUST_MG_ROOT/.tirust-build/cargo-home")" ]]; then
        export CARGO_HOME="$TIRUST_MG_ROOT/.tirust-build/cargo-home"
    fi
fi
# CARGO_TARGET_DIR holds the final outputs. Its default .tirust-build/target
# applies unless CARGO_BUILD_TARGET_DIR or build.target-dir sets another one.
if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    # A probe above already used the CARGO_HOME now in effect.
    [[ -n "$_tirust_dirs" ]] || _tirust_dirs=$(_tirust_cargo_dirs "${CARGO_HOME:-}")
    { read -r _tirust_target; read -r _tirust_build; read -r _tirust_root; } <<<"$_tirust_dirs" || :
    if [[ -n "$_tirust_dirs" && "$_tirust_target" != "$_tirust_root/target" ]]; then
        export CARGO_TARGET_DIR="$_tirust_target"
    else
        export CARGO_TARGET_DIR="$TIRUST_MG_ROOT/.tirust-build/target"
    fi
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$TIRUST_MG_ROOT/.tirust-build/cache}"
export SYMBOLICA_LOCK_DIR="${SYMBOLICA_LOCK_DIR:-$TIRUST_MG_ROOT/.tirust-build/symbolica-locks}"
export SYMBOLICA_HIDE_BANNER=1
export RUST_MIN_STACK=134217728
export RUST_TEST_THREADS=1
export CC="${CC:-$(command -v cc)}"
export CXX="${CXX:-$(command -v c++)}"
export FC="${FC:-$(command -v gfortran)}"
mkdir -p "$SYMBOLICA_LOCK_DIR"
for _tirust_font in /nix/store/*-libertinus-*/share/fonts /nix/store/*-dejavu-fonts-*/share/fonts; do
    if [[ -d "$_tirust_font" ]]; then
        TYPST_FONT_PATHS="${TYPST_FONT_PATHS:+$TYPST_FONT_PATHS:}$_tirust_font"
    fi
done
export TYPST_FONT_PATHS
unset _tirust_font _tirust_python _tirust_dirs _tirust_target _tirust_build _tirust_root
unset -f _tirust_find_tool _tirust_cargo_dirs
