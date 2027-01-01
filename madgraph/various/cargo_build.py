"""Cargo directories for the TIRust and NinjaRS installers.

Cargo's build-dir (``CARGO_BUILD_BUILD_DIR``, or ``build.build-dir`` in a
Cargo configuration) is left to the user's environment: shared build hosts may
require Cargo intermediates in a site cache. Such a build-dir may be keyed on
the workspace path (``{workspace-path-hash}``), so the installers build from a
fixed workspace under the prefix. Later installations into that prefix then
reuse the compiled pinned dependencies. Cargo keeps one such build-dir per
prefix; it stays in the cache when the prefix is deleted, and the installer
logs where it is.
"""

import collections
import contextlib
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import urllib.request

from madgraph import MadGraph5Error

logger = logging.getLogger('madgraph.cargo_build')

RUSTUP_INIT_URL = 'https://sh.rustup.rs'
# The toolchain of a private Rust, and its directory under the prefix.
RUST_TOOLCHAIN = '1.99.1'
RUST_DIRECTORY = '.rust'

CargoDirectories = collections.namedtuple('CargoDirectories', 'target build workspace_root')


def copy_tree(source, destination, ignore=None):
    """Copy a source tree with fresh modification times, writable by the user.

    Cargo detects changed path dependencies from modification times. At a
    fixed workspace path, every copied file must be newer than earlier build
    outputs, or an edited file with an older timestamp would not be rebuilt.
    Read-only sources (for example in a Nix store) must not make the copy
    impossible to patch or delete.
    """
    shutil.copytree(source, destination, ignore=ignore, copy_function=shutil.copy)
    for directory, _, files in os.walk(destination):
        for path in [directory] + [os.path.join(directory, name) for name in files]:
            mode = os.lstat(path).st_mode
            if not stat.S_ISLNK(mode) and not mode & stat.S_IWUSR:
                os.chmod(path, mode | stat.S_IWUSR)


def _remove_tree(path):
    """Remove a directory tree, making read-only directories writable first."""
    def retry(function, name, _):
        parent = os.path.dirname(name)
        os.chmod(parent, os.stat(parent).st_mode | stat.S_IWUSR | stat.S_IXUSR)
        function(name)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


@contextlib.contextmanager
def build_workspace(prefix, name, sources=()):
    """Provide ``prefix/name`` as an empty Cargo workspace for one installation.

    A lock excludes a concurrent installation into the same prefix where the
    filesystem supports file locks. The directory is removed after success;
    after a failure it is kept for inspection until the next installation.
    ``sources`` (local source checkouts) must lie outside it.
    """
    import fcntl

    directory = Path(prefix) / name
    for source in sources:
        if source:
            source = Path(source).expanduser().resolve()
            if source == directory.resolve() or directory.resolve() in source.parents:
                raise MadGraph5Error('Local source %s is inside the build workspace %s, '
                                     'which each installation empties; copy it elsewhere.'
                                     % (source, directory))
    lock_path = Path(prefix) / (name + '.lock')
    with open(lock_path, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise MadGraph5Error('Another installation is building in %s; run this one '
                                 'after it finishes.' % directory) from error
        except OSError as error:
            # Some cluster filesystems refuse locks.
            logger.warning('Cannot lock %s (%s); do not run two installations into '
                           'this prefix at the same time.', lock_path, error)
        try:
            if directory.is_symlink() or directory.is_file():
                directory.unlink()
            elif directory.exists():
                _remove_tree(directory)
        except OSError as error:
            raise MadGraph5Error('Cannot empty the build workspace %s: %s'
                                 % (directory, error)) from error
        directory.mkdir()
        yield directory
        try:
            _remove_tree(directory)
        except OSError as error:
            logger.warning('Installation succeeded, but removing %s failed: %s',
                           directory, error)


def cargo_version(directory, environment):
    """Return the (major, minor) version of the Cargo that a build would use, or None."""
    try:
        output = subprocess.run(['cargo', '--version'], cwd=str(directory), env=environment,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.match(r'cargo (\d+)\.(\d+)', output)
    return (int(match.group(1)), int(match.group(2))) if match else None


def provide_rust(workspace, prefix, environment, log):
    """Make a Cargo that can build ``workspace`` the one of ``environment``.

    The Cargo on PATH is used if it is recent enough for the ``rust-version``
    of the workspace. Otherwise a private Rust is used, which is downloaded to
    ``<prefix>/.rust`` the first time. The Rust of the user (~/.rustup and
    ~/.cargo) is not modified.
    """
    match = re.search(r'^rust-version\s*=\s*"(\d+)\.(\d+)',
                      (Path(workspace) / 'Cargo.toml').read_text(), re.MULTILINE)
    required = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
    found = cargo_version(workspace, environment)
    if found and found >= required:
        return
    rust = Path(prefix).resolve() / RUST_DIRECTORY
    private = {'RUSTUP_HOME': str(rust / 'rustup'), 'RUSTUP_TOOLCHAIN': RUST_TOOLCHAIN,
               'PATH': os.pathsep.join([str(rust / 'cargo' / 'bin'),
                                        environment.get('PATH', os.defpath)])}
    version = cargo_version(workspace, dict(environment, **private))
    if not (rust / 'cargo' / 'bin' / 'cargo').exists() or not version or version < required:
        logger.info('%s; installing Rust %s in %s', 'Cargo is not available' if not found else
                    'Cargo %d.%d is too old (%d.%d is needed)' % (found + required),
                    RUST_TOOLCHAIN, rust)
        rust.mkdir(parents=True, exist_ok=True)
        script = rust / 'rustup-init.sh'
        command = ['sh', str(script), '-y', '--no-modify-path', '--profile', 'minimal',
                   '--default-toolchain', RUST_TOOLCHAIN]
        try:
            with urllib.request.urlopen(RUSTUP_INIT_URL, timeout=120) as response:
                script.write_bytes(response.read())
            with open(log, 'a') as stream:
                stream.write('\n$ %s\n' % shlex.join(command))
                stream.flush()
                # CARGO_HOME is where rustup puts the programs. The build keeps
                # that of the user, with its configuration and downloads.
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
                               env=dict(environment, RUSTUP_HOME=private['RUSTUP_HOME'],
                                        CARGO_HOME=str(rust / 'cargo'),
                                        RUSTUP_INIT_SKIP_PATH_CHECK='yes'))
        except (OSError, subprocess.SubprocessError) as error:
            raise MadGraph5Error(
                'Rust >= %d.%d is needed and its installation failed: %s (see %s). Install it '
                'from https://rustup.rs and try again.' % (required + (error, log))) from error
        version = cargo_version(workspace, dict(environment, **private))
        if not version or version < required:
            raise MadGraph5Error('The Rust installed in %s does not work (see %s). Install '
                                 'Rust >= %d.%d from https://rustup.rs and try again.'
                                 % ((rust, log) + required))
    environment.update(private)


def cargo_directories(workspace, environment):
    """Return Cargo's directories for workspace as CargoDirectories, or None.

    ``cargo metadata`` applies the environment and every Cargo configuration
    exactly as the build will (``cargo config get`` is still unstable).
    """
    command = ['cargo', 'metadata', '--no-deps', '--offline', '--format-version=1']
    try:
        metadata = json.loads(subprocess.run(
            command, cwd=str(workspace), env=environment, check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout)
        build = metadata.get('build_directory')
        return CargoDirectories(Path(metadata['target_directory']),
                                Path(build) if build else None,
                                Path(metadata['workspace_root']))
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError,
            TypeError, AttributeError) as error:
        logger.debug('%s failed in %s: %s', ' '.join(command), workspace, error)
        return None


def select_target_dir(workspace, environment, default):
    """Export the target directory as CARGO_TARGET_DIR and return it.

    In order: CARGO_TARGET_DIR, CARGO_BUILD_TARGET_DIR, ``build.target-dir``
    from a Cargo configuration, and otherwise ``default``. The bridge Makefiles
    pass CARGO_TARGET_DIR to Cargo, so the choice is always exported. Cargo's
    build-dir is not changed; it is logged. Once the installer's default target
    directory is in use, its ``build`` subdirectory left by earlier installers
    is removed.
    """
    default = Path(default).expanduser().resolve()
    directories = cargo_directories(workspace, environment)
    configured = None
    for name in ('CARGO_TARGET_DIR', 'CARGO_BUILD_TARGET_DIR'):
        if environment.get(name):
            configured = Path(environment[name]).expanduser().resolve()
            break
    else:
        # Without a configured target-dir, Cargo reports <workspace root>/target.
        if directories and directories.target != directories.workspace_root / 'target':
            configured = directories.target
    target = configured or default
    environment['CARGO_TARGET_DIR'] = str(target)
    build = None
    if directories and directories.build:
        # Without a configured build-dir, intermediates follow the target directory.
        build = target if directories.build == directories.target else directories.build
        logger.info('Cargo target directory: %s; Cargo build directory: %s', target, build)
    if target == default:
        _remove_legacy_build_dir(default, build)
    return target


def _remove_legacy_build_dir(default, build):
    """Remove ``<default>/build``, the build-dir of earlier installers.

    Earlier installers set CARGO_BUILD_BUILD_DIR to it, leaving their release
    intermediates in ``<default>/build/release``. It is kept if Cargo's current
    build-dir is still there, or unknown.
    """
    legacy = default / 'build'
    if build is None or legacy.is_symlink() or not (legacy / 'release').is_dir():
        return
    build, legacy = Path(os.path.realpath(build)), Path(os.path.realpath(legacy))
    if build == legacy or legacy in build.parents:
        return
    logger.info('Removing %s: earlier installers kept Cargo intermediates there; '
                'they are no longer used.', legacy)
    try:
        _remove_tree(legacy)
    except OSError as error:
        logger.warning('Could not remove %s: %s', legacy, error)
