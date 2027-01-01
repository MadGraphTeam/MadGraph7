"""Cargo directories shared by the TIRust and NinjaRS installers."""

import errno
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from madgraph import MadGraph5Error
from madgraph.various import cargo_build
from madgraph.various.cargo_build import CargoDirectories


class TestCargoBuild(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.default = self.root / 'HEPTools' / '.tirust-build-cache'
        # What Cargo reports without a configured target-dir or build-dir.
        self.unconfigured = CargoDirectories(self.workspace / 'target', self.workspace / 'target',
                                             self.workspace)

    def select(self, environment, directories):
        with mock.patch.object(cargo_build, 'cargo_directories',
                               return_value=directories) as query:
            target = cargo_build.select_target_dir(self.workspace, environment, self.default)
        self.assertEqual(environment['CARGO_TARGET_DIR'], str(target))
        query.assert_called_once()
        return target

    def cargo(self, directory, version):
        """A program that only knows its version."""
        directory.mkdir(parents=True, exist_ok=True)
        program = directory / 'cargo'
        program.write_text('#!/bin/sh\necho "cargo %s (0123abc 2026-01-01)"\n' % version)
        program.chmod(0o755)
        return program

    def rust(self, path_version, download=None):
        """Run provide_rust for a workspace that needs Rust 1.96."""
        (self.workspace / 'Cargo.toml').write_text('[package]\nrust-version = "1.96"\n')
        programs = self.root / 'bin'
        if path_version:
            self.cargo(programs, path_version)
        environment = {'PATH': os.pathsep.join([str(programs), '/usr/bin', '/bin']),
                       'CARGO_HOME': '/home/me/.cargo'}
        before = dict(environment)
        with mock.patch.object(cargo_build.urllib.request, 'urlopen') as urlopen:
            if isinstance(download, str):
                urlopen.return_value.__enter__.return_value.read.return_value = download.encode()
            else:
                urlopen.side_effect = download
            try:
                cargo_build.provide_rust(self.workspace, self.root / 'HEPTools', environment,
                                         self.root / 'install.log')
            except MadGraph5Error:
                self.assertEqual(environment, before)
                raise
        return environment, before, urlopen

    INSTALL = ('mkdir -p "$CARGO_HOME/bin"; [ "$RUSTUP_HOME" ] || exit 1\n'
               "printf '#!/bin/sh\\necho cargo %s' > $CARGO_HOME/bin/cargo\n"
               'chmod +x "$CARGO_HOME/bin/cargo"; echo installed "$@"\n')

    def test_recent_rust_of_the_user_is_used_unchanged(self):
        for version in ('1.96.0', '1.100.1', '2.0.0'):
            with self.subTest(version=version):
                environment, before, urlopen = self.rust(version)
                self.assertEqual(environment, before)
                urlopen.assert_not_called()

    def test_missing_or_old_rust_gets_a_private_one_once(self):
        private = self.root / 'HEPTools' / cargo_build.RUST_DIRECTORY
        for version in (None, '1.81.0'):
            with self.subTest(version=version):
                if private.exists():
                    shutil.rmtree(private)
                environment, before, urlopen = self.rust(version, self.INSTALL % '1.99.1')
                urlopen.assert_called_once()
                self.assertEqual(environment['PATH'].split(os.pathsep)[0],
                                 str(private / 'cargo' / 'bin'))
                self.assertEqual(environment['RUSTUP_HOME'], str(private / 'rustup'))
                self.assertEqual(environment['CARGO_HOME'], before['CARGO_HOME'])
                self.assertEqual(cargo_build.cargo_version(self.workspace, environment), (1, 99))
                self.assertIn('--no-modify-path', (self.root / 'install.log').read_text())
                # The next installation finds it.
                again, _, urlopen = self.rust(version)
                urlopen.assert_not_called()
                self.assertEqual(again, environment)

    def test_failed_rust_installation_is_reported(self):
        for download in (OSError('no network'), 'exit 3\n', self.INSTALL % '1.50.0'):
            with self.subTest(download=download), self.assertRaisesRegex(
                    MadGraph5Error, r'Rust >= 1\.96.*rustup\.rs'):
                self.rust(None, download)

    def test_target_dir_follows_environment_then_cargo_configuration(self):
        site = CargoDirectories(self.root / 'site-target', self.root / 'site-build', self.workspace)
        for environment, directories, expected in (
                ({'CARGO_TARGET_DIR': str(self.root / 'a')}, site, self.root / 'a'),
                ({'CARGO_BUILD_TARGET_DIR': str(self.root / 'b')}, site, self.root / 'b'),
                ({'CARGO_TARGET_DIR': str(self.root / 'a'),
                  'CARGO_BUILD_TARGET_DIR': str(self.root / 'b')}, site, self.root / 'a'),
                ({}, site, self.root / 'site-target'),      # build.target-dir
                ({}, self.unconfigured, self.default),
                ({}, None, self.default)):                   # cargo metadata failed
            with self.subTest(environment=environment, directories=directories):
                environment = dict(environment, CARGO_BUILD_BUILD_DIR='{workspace-path-hash}')
                self.assertEqual(self.select(environment, directories), expected)
                # The build-dir stays exactly as the user set it.
                self.assertEqual(environment['CARGO_BUILD_BUILD_DIR'], '{workspace-path-hash}')
        environment = {}
        self.select(environment, None)
        self.assertNotIn('CARGO_BUILD_BUILD_DIR', environment)

    def test_unconfigured_target_dir_is_judged_against_cargos_workspace_root(self):
        # Cargo may spell the workspace differently (case, symlinks) from Python.
        root = self.root / 'Workspace-As-Cargo-Sees-It'
        reported = CargoDirectories(root / 'target', root / 'target', root)
        self.assertEqual(self.select({}, reported), self.default)

    def test_build_dir_is_reported(self):
        site = self.root / 'site-build' / 'ab' / 'cd'
        for directories, build in (
                (self.unconfigured, self.default),           # follows the target dir
                (self.unconfigured._replace(build=site), site)):
            with self.subTest(build=build), \
                    self.assertLogs('madgraph.cargo_build', 'INFO') as logs:
                self.select({}, directories)
            self.assertIn('Cargo build directory: %s' % build, '\n'.join(logs.output))

    def legacy_cache(self):
        (self.default / 'release').mkdir(parents=True, exist_ok=True)
        (self.default / 'release' / 'libmadloop_tirust.so').write_text('current output')
        legacy = self.default / 'build'
        (legacy / 'release' / 'deps').mkdir(parents=True)
        (legacy / 'release' / 'deps' / 'libsymbolica.rlib').write_text('old intermediate')
        return legacy

    def test_legacy_build_dir_is_removed_only_from_the_default_target_dir(self):
        legacy = self.default / 'build'
        link = self.root / 'HEPTools-link'
        link.symlink_to(self.default.parent)
        for environment, directories, removed in (
                ({}, self.unconfigured, True),
                ({}, self.unconfigured._replace(build=self.root / 'site-build' / 'ab'), True),
                ({}, self.unconfigured._replace(build=legacy), False),   # still the build-dir
                ({}, self.unconfigured._replace(build=legacy / 'x'), False),
                # The same build-dir, spelled through a symlink.
                ({}, self.unconfigured._replace(build=link / '.tirust-build-cache' / 'build'), False),
                ({}, self.unconfigured._replace(build=None), False),     # unknown build-dir
                ({}, None, False),
                ({}, CargoDirectories(self.root / 'site-target', self.root / 'site-build',
                                      self.workspace), False),
                ({'CARGO_TARGET_DIR': str(self.root / 'a')}, self.unconfigured, False)):
            with self.subTest(environment=environment, directories=directories):
                self.legacy_cache()
                self.select(environment, directories)
                self.assertEqual(legacy.exists(), not removed)
                self.assertTrue((self.default / 'release' / 'libmadloop_tirust.so').is_file())
                # Running again changes nothing.
                self.select(dict(environment), directories)
                self.assertEqual(legacy.exists(), not removed)
                shutil.rmtree(legacy, ignore_errors=True)

    def test_legacy_removal_requires_the_old_layout(self):
        # A build subdirectory without release/ was not made by earlier installers.
        other = self.default / 'build' / 'ninjars-0123'
        other.mkdir(parents=True)
        self.select({}, self.unconfigured)
        self.assertTrue(other.is_dir())

    def test_cargo_directories_reads_metadata_with_the_given_environment(self):
        environment = {'PATH': '/bin', 'CARGO_BUILD_BUILD_DIR': '/site/{workspace-path-hash}'}
        metadata = {'target_directory': '/t', 'build_directory': '/site/ab/cd',
                    'workspace_root': '/w', 'packages': []}
        result = subprocess.CompletedProcess([], 0, stdout=json.dumps(metadata))
        with mock.patch.object(cargo_build.subprocess, 'run', return_value=result) as run:
            self.assertEqual(cargo_build.cargo_directories(self.workspace, environment),
                             (Path('/t'), Path('/site/ab/cd'), Path('/w')))
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ['cargo', 'metadata'])
        self.assertIn('--no-deps', command)
        self.assertIn('--offline', command)
        self.assertEqual(run.call_args.kwargs['cwd'], str(self.workspace))
        self.assertIs(run.call_args.kwargs['env'], environment)
        del metadata['build_directory']
        result.stdout = json.dumps(metadata)
        with mock.patch.object(cargo_build.subprocess, 'run', return_value=result):
            self.assertEqual(cargo_build.cargo_directories(self.workspace, environment),
                             (Path('/t'), None, Path('/w')))
        for failure in (FileNotFoundError('cargo'),
                        subprocess.CalledProcessError(101, ['cargo'])):
            with mock.patch.object(cargo_build.subprocess, 'run', side_effect=failure):
                self.assertIsNone(cargo_build.cargo_directories(self.workspace, environment))
        for stdout in ('not json', '{}', '[]', '{"target_directory": "/t"}'):
            result.stdout = stdout
            with mock.patch.object(cargo_build.subprocess, 'run', return_value=result):
                self.assertIsNone(cargo_build.cargo_directories(self.workspace, environment))

    def test_build_workspace_is_fixed_exclusive_and_kept_only_after_failure(self):
        prefix = self.root / 'HEPTools'
        prefix.mkdir()
        stale = prefix / '.tirust-workspace' / 'bridge' / 'stale.rs'
        stale.parent.mkdir(parents=True)
        stale.write_text('previous failed build')
        with cargo_build.build_workspace(prefix, '.tirust-workspace') as workspace:
            self.assertEqual(workspace, prefix / '.tirust-workspace')
            self.assertEqual(list(workspace.iterdir()), [])
            (workspace / 'bridge').mkdir()
            with self.assertRaisesRegex(MadGraph5Error, 'Another installation'):
                with cargo_build.build_workspace(prefix, '.tirust-workspace'):
                    pass
            self.assertTrue((workspace / 'bridge').is_dir())
        self.assertFalse(workspace.exists())
        with self.assertRaisesRegex(RuntimeError, 'build failed'):
            with cargo_build.build_workspace(prefix, '.tirust-workspace') as workspace:
                (workspace / 'install.log').write_text('kept for inspection')
                raise RuntimeError('build failed')
        self.assertTrue((workspace / 'install.log').is_file())
        # The lock was released with the failure.
        with cargo_build.build_workspace(prefix, '.tirust-workspace') as workspace:
            self.assertEqual(list(workspace.iterdir()), [])

    def test_build_workspace_refuses_local_sources_inside_it(self):
        prefix = self.root / 'HEPTools'
        kept = prefix / '.ninjars-workspace' / 'sources' / 'ninjars'
        kept.mkdir(parents=True)
        (kept / 'Cargo.toml').write_text('edited after a failed build')
        for sources in ((str(kept), None), (None, prefix / '.ninjars-workspace')):
            with self.subTest(sources=sources), \
                    self.assertRaisesRegex(MadGraph5Error, 'inside the build workspace'):
                with cargo_build.build_workspace(prefix, '.ninjars-workspace', sources):
                    pass
            self.assertTrue((kept / 'Cargo.toml').is_file())
        with cargo_build.build_workspace(prefix, '.ninjars-workspace',
                                         (str(self.root / 'elsewhere'), None)) as workspace:
            self.assertEqual(list(workspace.iterdir()), [])

    def test_build_workspace_without_lock_support_warns_and_builds(self):
        prefix = self.root / 'HEPTools'
        prefix.mkdir()
        import fcntl
        with mock.patch.object(fcntl, 'flock', side_effect=OSError(errno.ENOLCK, 'No locks')), \
                self.assertLogs('madgraph.cargo_build', 'WARNING') as logs:
            with cargo_build.build_workspace(prefix, '.ninjars-workspace') as workspace:
                self.assertTrue(workspace.is_dir())
        self.assertIn('Cannot lock', logs.output[0])

    def read_only_tree(self, top):
        (top / 'src').mkdir(parents=True)
        (top / 'src' / 'lib.rs').write_text('pub fn f() {}\n')
        for path in (top / 'src' / 'lib.rs', top / 'src', top):
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
        self.addCleanup(lambda: [p.chmod(0o755) for p in (top, top / 'src') if p.exists()])

    def test_copied_sources_are_newer_than_earlier_build_outputs_and_writable(self):
        source = self.root / 'source'
        (source / 'src').mkdir(parents=True)
        (source / 'src' / 'lib.rs').write_text('pub fn f() {}\n')
        (source / 'target').mkdir()
        os.utime(source / 'src' / 'lib.rs', (1e9, 1e9))   # older than any build output
        self.read_only_tree(self.root / 'store-source')   # e.g. a Nix store path
        cargo_build.copy_tree(source, self.root / 'copy', ignore=shutil.ignore_patterns('target'))
        copied = self.root / 'copy' / 'src' / 'lib.rs'
        self.assertEqual(copied.read_text(), 'pub fn f() {}\n')
        self.assertGreater(copied.stat().st_mtime, 1e9 + 1)
        self.assertFalse((self.root / 'copy' / 'target').exists())
        cargo_build.copy_tree(self.root / 'store-source', self.root / 'store-copy')
        for path in (self.root / 'store-copy', self.root / 'store-copy' / 'src',
                     self.root / 'store-copy' / 'src' / 'lib.rs'):
            self.assertTrue(path.stat().st_mode & stat.S_IWUSR, path)

    def test_read_only_workspace_left_behind_is_emptied(self):
        # Earlier copies kept a read-only source's modes; removal must still work.
        prefix = self.root / 'HEPTools'
        self.read_only_tree(prefix / '.tirust-workspace' / 'sources' / 'tirust')
        with cargo_build.build_workspace(prefix, '.tirust-workspace') as workspace:
            self.assertEqual(list(workspace.iterdir()), [])
            self.read_only_tree(workspace / 'sources' / 'tirust')
        self.assertFalse(workspace.exists())


if __name__ == '__main__':
    unittest.main()
