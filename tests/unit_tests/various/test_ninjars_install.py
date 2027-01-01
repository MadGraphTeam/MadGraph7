"""Installer lifecycle, source isolation, CLI dispatch and exported ABI checks."""

import io
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from madgraph import MadGraph5Error, MG5DIR
from madgraph.interface.madgraph_interface import MadGraphCmd
from madgraph.iolibs.export_fks import ProcessOptimizedExporterFortranFKS
from madgraph.loop.loop_exporters import LoopProcessOptimizedExporterFortranSA
from madgraph.various import banner, cargo_build, ninjars_install, rust_dependency_notices


class TestNinjaRSInstaller(unittest.TestCase):
    def setUp(self):
        notice_patch = mock.patch.object(rust_dependency_notices, 'package', side_effect=self.fake_notices)
        notice_patch.start()
        self.addCleanup(notice_patch.stop)
        # No Cargo configuration is visible unless a test provides one.
        directories_patch = mock.patch.object(cargo_build, 'cargo_directories', return_value=None)
        self.cargo_directories = directories_patch.start()
        self.addCleanup(directories_patch.stop)
        # Neither look for the Rust of this machine nor download one.
        rust_patch = mock.patch.object(ninjars_install, '_provide_rust')
        rust_patch.start()
        self.addCleanup(rust_patch.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prefix = self.root / 'HEPTools'
        self.bridge = self.root / 'vendor' / 'ninjars'
        self.bridge.mkdir(parents=True)
        (self.bridge / 'Cargo.lock').write_text('''version = 4
[[package]]
name = "ninjars"
version = "0.1.0"
source = "git+https://github.com/alphal00p/ninjars?rev=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa#aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
[[package]]
name = "oneloop"
version = "0.1.0"
source = "git+https://github.com/alphal00p/oneloopmaster.git?rev=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb#bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
''')
        (self.bridge / 'Cargo.toml').write_text('[package]\nname = "bridge"\n')
        (self.bridge / 'smoke.f90').write_text('end\n')
        self.runtime = self.root / 'compiler runtime' / 'libgcc.a'
        self.runtime.parent.mkdir()
        self.runtime.write_text('!<arch>\n')

    @staticmethod
    def fake_notices(bridge, libdir, backend, environment):
        names = [backend + suffix for suffix in (
            '-dependency-notices.tar.gz', '-dependency-provenance.json', '-NOTICES.txt')]
        for name in names:
            (Path(libdir) / name).write_text('fixture dependency notice\n')
        return {'files': names, 'sha256': {name: hashlib.sha256(
            (Path(libdir) / name).read_bytes()).hexdigest() for name in names}, 'package_count': 1}

    def fake_build(self, command, cwd, log, environment):
        """Emulate compiler output while exercising staging/publish for real."""
        log.write_text('build and smoke log\n')
        if command[0] == 'make':
            prefix = Path(next(item[7:] for item in command
                               if item.startswith('PREFIX=')))
            lib = prefix / 'lib'
            lib.mkdir(parents=True)
            (lib / 'libninjars.a').write_text('new working archive')
            (lib / 'mninjars.mod').write_text('Fortran module')
            (lib / 'ninjars-native-libs.txt').write_text('-lgmp -lmpfr -lpthread\n')
            (lib / 'ninjars-link-before.txt').write_text(
                shlex.join([str(self.runtime), '-lgcc_s']) + '\n')

    @staticmethod
    def snapshot(directory):
        """Compare symlink text and regular bytes without following links."""
        result = {}
        for path in directory.rglob('*'):
            name = str(path.relative_to(directory))
            if path.is_symlink():
                result[name] = ('symlink', os.readlink(path))
            elif path.is_file():
                result[name] = ('file', path.read_bytes())
            elif path.is_dir():
                result[name] = ('directory', None)
        return result

    def previous_install(self):
        previous = self.prefix / 'ninjars'
        (previous / 'lib').mkdir(parents=True)
        (previous / 'lib/libninjars.a').write_text('previous working archive')
        (previous / 'lib/mninjars.mod').write_text('previous module')
        (previous / 'install.log').write_text('previous validated smoke')
        (previous / 'lib' / ninjars_install.CONFIG_NAME).write_text(json.dumps({
            'abi_version':ninjars_install.ABI_VERSION, 'quad_precision':True,
            'native_libs':['-lgmp'], 'link_before':['-lgcc_s'], 'link_order_version':1}))
        return previous

    def test_optional_backend_import_does_not_require_cargo_lock_parser(self):
        import_module = __import__
        parser_imports = []

        def without_tomllib(name, *args, **kwargs):
            if name == 'tomllib':
                parser_imports.append(name)
                raise ModuleNotFoundError("No module named 'tomllib'", name=name)
            return import_module(name, *args, **kwargs)

        module = types.ModuleType('ninjars_without_tomllib')
        filename = ninjars_install.__file__
        with mock.patch('builtins.__import__', side_effect=without_tomllib):
            exec(compile(Path(filename).read_text(), filename, 'exec'), module.__dict__)
            self.assertFalse(module.is_available(None))
            self.assertIsNone(module.build_parser().parse_args([]).source)
            self.assertEqual(parser_imports, [])
            with self.assertRaisesRegex(ModuleNotFoundError, 'tomllib'):
                module._dependency_provenance(self.bridge)
        self.assertEqual(parser_imports, ['tomllib'])

    def test_publish_and_idempotent_install(self):
        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build) as run:
            libdir = ninjars_install.install(self.root, self.prefix, jobs=2)
            config = ninjars_install.read_config(libdir)
            self.assertTrue(config['quad_precision'])
            self.assertEqual(config['native_libs'], ['-lgmp', '-lmpfr', '-lpthread'])
            self.assertEqual(config['link_before'], [str(self.runtime), '-lgcc_s'])
            self.assertEqual(config['compiler_runtime'], 'gnu-linux-static-libgcc-before-rust')
            provenance = config['build_provenance']
            self.assertEqual(provenance['lock_sha256'], hashlib.sha256(
                (self.bridge/'Cargo.lock').read_bytes()).hexdigest())
            self.assertEqual(provenance['manifest_sha256'], hashlib.sha256(
                (self.bridge/'Cargo.toml').read_bytes()).hexdigest())
            self.assertEqual([item['name'] for item in provenance['git_dependencies']],
                             ['ninjars', 'oneloop'])
            self.assertIn('#' + 'b'*40,
                          provenance['git_dependencies'][1]['source'])
            smoke_link = run.call_args_list[1].args[0]
            self.assertLess(smoke_link.index(str(self.runtime)),
                            smoke_link.index('-lgcc_s'))
            self.assertLess(smoke_link.index('-lgcc_s'), next(
                i for i, arg in enumerate(smoke_link) if arg.endswith('/libninjars.a')))
            self.assertTrue((self.prefix / 'lib' / 'libninjars.a').is_file())
            self.assertTrue((self.prefix / 'ninjars' / 'Cargo.lock').is_file())
            self.assertTrue((self.prefix / 'ninjars' / 'install.log').is_file())
            self.assertEqual(len(run.call_args_list), 3)
            self.assertEqual(run.call_args_list[0].args[3]['CARGO_BUILD_JOBS'], '2')
            self.assertIn('PYTHON=' + shlex.quote(sys.executable), run.call_args_list[0].args[0])
            self.assertEqual(ninjars_install.install(self.root, self.prefix), libdir)
            self.assertEqual(len(run.call_args_list), 3)
            # A removed compiler runtime makes the install unavailable, not a link error.
            self.assertEqual(ninjars_install.pre_link_flags(libdir)[0], str(self.runtime))
            # Linking with another compiler would put its libgcc.a after a foreign one.
            with mock.patch.object(ninjars_install.subprocess, 'run', return_value=mock.Mock(
                    stdout=str(self.runtime) + '\n')), self.assertNoLogs(
                    'madgraph.ninjars_install', 'WARNING'):
                ninjars_install.pre_link_flags(libdir, 'gfortran')
            with mock.patch.object(ninjars_install.subprocess, 'run', return_value=mock.Mock(
                    stdout='/other gcc/libgcc.a\n')), self.assertLogs(
                    'madgraph.ninjars_install', 'WARNING') as logs:
                ninjars_install.pre_link_flags(libdir, 'gfortran-14')
            self.assertIn('/other gcc/libgcc.a', logs.output[0])
            self.runtime.unlink()
            with self.assertRaisesRegex(MadGraph5Error, 'no longer exists'):
                ninjars_install.pre_link_flags(libdir)

    def test_cargo_build_dir_is_left_to_the_environment(self):
        # Shared build hosts may require Cargo intermediates in a site cache.
        for build_dir in (None, str(self.root / 'site-build-cache')):
            prefix = self.root / ('HEPTools-site' if build_dir else 'HEPTools-unset')
            with self.subTest(build_dir=build_dir), mock.patch.dict(os.environ), \
                    mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                    mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build) as run:
                os.environ.pop('CARGO_BUILD_BUILD_DIR', None)
                if build_dir:
                    os.environ['CARGO_BUILD_BUILD_DIR'] = build_dir
                ninjars_install.install(self.root, prefix, jobs=2)
                self.assertTrue(run.call_args_list)
                for call in run.call_args_list:
                    self.assertEqual(call.args[3].get('CARGO_BUILD_BUILD_DIR'), build_dir)

    def test_fixed_workspace_and_target_dir_from_cargo_configuration(self):
        # A Cargo build-dir keyed on the workspace path is reused by later installs.
        prefix = self.prefix.resolve()
        workspace = prefix / ninjars_install.WORKSPACE_NAME
        oneloop = self.root / 'reference-oneloop'
        oneloop.mkdir()
        (oneloop / 'Cargo.toml').write_text('[package]\nname = "oneloop"\n')
        legacy = prefix / '.ninjars-build-cache/build/release/deps'
        legacy.mkdir(parents=True)
        builds = []
        def run(command, cwd, log, environment):
            if command[0] == 'make':
                builds.append((Path(cwd), environment['CARGO_TARGET_DIR'],
                               (Path(cwd) / '.cargo/config.toml').read_text()))
                copies = [p for p in workspace.rglob('*') if p.is_file()]
                self.assertIn(workspace / 'sources/oneloopmaster/Cargo.toml', copies)
                for path in copies:
                    self.assertGreater(path.stat().st_mtime, 1e9 + 1, path)
            self.fake_build(command, cwd, log, environment)
        site = cargo_build.CargoDirectories(self.root / 'site-target', self.root / 'site-build',
                                            workspace / 'bridge')
        unconfigured = cargo_build.CargoDirectories(workspace / 'bridge/target',
                                                    workspace / 'bridge/target', workspace / 'bridge')
        # Old timestamps: at a fixed path, Cargo must still see every copy as new.
        for path in list(self.bridge.rglob('*')) + list(oneloop.rglob('*')):
            os.utime(path, (1e9, 1e9))
        with mock.patch.dict(os.environ), \
                mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=run):
            os.environ.pop('CARGO_TARGET_DIR', None)
            os.environ.pop('CARGO_BUILD_TARGET_DIR', None)
            for directories in (site, unconfigured):
                self.cargo_directories.return_value = directories
                ninjars_install.install(self.root, self.prefix,
                                        ['--update', '--oneloop-source', str(oneloop)])
                self.assertEqual(self.cargo_directories.call_args.args[0], workspace / 'bridge')
                # Removed only once the default target directory is in use.
                self.assertEqual(legacy.exists(), directories is site)
        self.assertEqual([(cwd, target) for cwd, target, _ in builds],
                         [(workspace / 'bridge', str(site.target)),
                          (workspace / 'bridge', str(prefix / '.ninjars-build-cache'))])
        for _, _, patches in builds:
            self.assertIn(json.dumps(str(workspace / 'sources/oneloopmaster')), patches)
        self.assertFalse(workspace.exists())

    def test_installation_from_other_sources_is_outdated(self):
        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build):
            libdir = ninjars_install.install(self.root, self.prefix, jobs=2)
            self.assertFalse(ninjars_install.is_outdated(libdir, self.root))
            # What a build or a run of the tests leaves there is not a source.
            (self.bridge / 'mninjars.o').write_text('object')
            (self.bridge / 'target').mkdir()
            (self.bridge / 'target' / 'lib.rs').write_text('generated')
            self.assertFalse(ninjars_install.is_outdated(libdir, self.root))
            (self.bridge / 'src' / 'lanes').mkdir(parents=True)
            (self.bridge / 'src' / 'lanes' / 'engine.rs').write_text('fn new() {}')
            self.assertTrue(ninjars_install.is_outdated(libdir, self.root))
            with self.assertLogs('madgraph.ninjars_install', 'INFO') as logs:
                ninjars_install.install(self.root, self.prefix)
            self.assertIn('another version of MadGraph7', logs.output[0])
            ninjars_install.install(self.root, self.prefix, ['--update'])
            self.assertFalse(ninjars_install.is_outdated(libdir, self.root))
        # An installation made before the hash existed, and one of local sources.
        config_path = Path(libdir) / ninjars_install.CONFIG_NAME
        config = json.loads(config_path.read_text())
        del config['bridge_sha256']
        config_path.write_text(json.dumps(config))
        self.assertTrue(ninjars_install.is_outdated(libdir, self.root))
        config['local_sources'] = {'ninjars': {'source': '/my/ninjars'}}
        config_path.write_text(json.dumps(config))
        self.assertFalse(ninjars_install.is_outdated(libdir, self.root))

    def test_missing_requirement_names_the_platform_or_the_program(self):
        with mock.patch.object(ninjars_install.sys, 'platform', 'darwin'):
            self.assertIn('Linux', ninjars_install.missing_requirement())
        with mock.patch.object(ninjars_install.sys, 'platform', 'linux'):
            for missing in (None, 'm4', 'my-gfortran', 'cargo'):
                with mock.patch.object(ninjars_install.shutil, 'which',
                                       side_effect=lambda name: name != missing):
                    reason = ninjars_install.missing_requirement('my-gfortran')
                if missing in (None, 'cargo'):
                    self.assertIsNone(reason)
                else:
                    self.assertIn(missing, reason)

    def test_update_rebuilds_installed_backend_with_current_checkout_pins(self):
        previous = self.previous_install()
        # Simulate a git pull selecting a newer immutable dependency revision.
        lock = self.bridge/'Cargo.lock'
        lock.write_text(lock.read_text().replace('a'*40, 'c'*40))
        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, 'read_config',
                                  side_effect=AssertionError('already-installed fast path')), \
                mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build) as run:
            libdir = Path(ninjars_install.install(self.root, self.prefix, ['--update']))
        self.assertEqual(libdir/'libninjars.a', previous/'lib/libninjars.a')
        self.assertEqual((libdir/'libninjars.a').read_text(), 'new working archive')
        self.assertEqual((previous/'Cargo.lock').read_bytes(), lock.read_bytes())
        provenance = ninjars_install.read_config(libdir)['build_provenance']
        self.assertEqual(provenance['lock_sha256'], hashlib.sha256(lock.read_bytes()).hexdigest())
        self.assertIn('#'+'c'*40, provenance['git_dependencies'][0]['source'])
        self.assertEqual(len(run.call_args_list), 3)

    def test_previous_abi_requires_update_and_is_replaced_after_validation(self):
        previous = self.previous_install()
        metadata = previous / 'lib' / ninjars_install.CONFIG_NAME
        config = json.loads(metadata.read_text())
        config['abi_version'] = 5
        metadata.write_text(json.dumps(config))
        before = self.snapshot(previous)
        with mock.patch.object(ninjars_install, '_run') as run:
            with self.assertRaisesRegex(MadGraph5Error, 'ABI.*install ninjars --update'):
                ninjars_install.install(self.root, self.prefix)
        run.assert_not_called()
        self.assertEqual(self.snapshot(previous), before)
        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build) as run:
            libdir = ninjars_install.install(self.root, self.prefix, ['--update'])
        self.assertEqual(ninjars_install.read_config(libdir)['abi_version'], ninjars_install.ABI_VERSION)
        self.assertEqual(len(run.call_args_list), 3)
        self.assertTrue(run.call_args_list[-1].args[0][0].endswith('/smoke'))
        parser = ninjars_install.build_parser()
        self.assertTrue(parser.parse_args(['--update']).force)
        self.assertTrue(parser.parse_args(['--force']).force)

    def test_failed_update_build_or_smoke_preserves_previous_installation(self):
        previous = self.previous_install()
        common = self.prefix/'lib'
        common.mkdir()
        (common/'libninjars.a').symlink_to('../ninjars/lib/libninjars.a')
        before_tree, before_aliases = self.snapshot(previous), self.snapshot(common)
        for failing_step in ('make', 'smoke'):
            def fail_update(command, cwd, log, environment):
                if (command[0] == 'make' and failing_step == 'make') or (
                        command[0].endswith('/smoke') and failing_step == 'smoke'):
                    raise MadGraph5Error('failed update '+failing_step)
                self.fake_build(command, cwd, log, environment)
            with self.subTest(failing_step=failing_step), \
                    mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                    mock.patch.object(ninjars_install, '_run', side_effect=fail_update):
                with self.assertRaisesRegex(MadGraph5Error, 'failed update '+failing_step):
                    ninjars_install.install(self.root, self.prefix, ['--update'])
            self.assertEqual(before_tree, self.snapshot(previous))
            self.assertEqual(before_aliases, self.snapshot(common))

    def test_failed_rebuild_preserves_previous_installation(self):
        lib = self.prefix / 'ninjars' / 'lib'
        lib.mkdir(parents=True)
        (lib / 'libninjars.a').write_text('previous working archive')

        def fail_smoke(command, cwd, log, environment):
            self.fake_build(command, cwd, log, environment)
            if command[0].endswith('/smoke'):
                raise MadGraph5Error('quad-precision smoke failed')

        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=fail_smoke):
            with self.assertRaisesRegex(MadGraph5Error, 'quad-precision'):
                ninjars_install.install(self.root, self.prefix, ['--force'])
        self.assertEqual((lib / 'libninjars.a').read_text(), 'previous working archive')

    def test_alias_publication_failure_rolls_back_previous_install_and_retry(self):
        previous = self.previous_install()
        common = self.prefix / 'lib'
        common.mkdir()
        (common / 'libninjars.a').symlink_to('../ninjars/lib/libninjars.a')
        (common / 'mninjars.mod').symlink_to('../custom/old-module.mod')
        (common / ninjars_install.CONFIG_NAME).symlink_to('../missing/old-metadata.json')
        (common / 'ninjars-native-libs.txt').write_text('user-owned regular flags')
        (common / 'ninjars-link-before.txt').symlink_to('../custom/old-runtime.txt')
        sentinel = common / '.ninjars-link-before.txt.ninjars'
        sentinel.write_text('user-owned hidden temporary sentinel')
        before_tree, before_aliases = self.snapshot(previous), self.snapshot(common)
        replace = ninjars_install.os.replace
        injected = []
        def fail_alias(source, target):
            if Path(target) == common / ninjars_install.CONFIG_NAME and not injected:
                injected.append(True)
                raise OSError('simulated alias publication failure')
            return replace(source, target)
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build):
            with mock.patch.object(ninjars_install.os,'replace',side_effect=fail_alias):
                with self.assertRaisesRegex(OSError,'alias publication failure'):
                    ninjars_install.install(self.root,self.prefix,['--force'])
            self.assertEqual(before_tree,self.snapshot(previous))
            self.assertEqual(before_aliases,self.snapshot(common))
            libdir = ninjars_install.install(self.root,self.prefix,['--force'])
        self.assertEqual(injected,[True])
        self.assertEqual((Path(libdir)/'libninjars.a').read_text(),'new working archive')
        self.assertEqual((common/'ninjars-native-libs.txt').read_text(),'user-owned regular flags')
        self.assertEqual(sentinel.read_text(),'user-owned hidden temporary sentinel')

    def test_first_install_alias_failure_removes_publication_and_retry_succeeds(self):
        common = self.prefix/'lib'
        replace = ninjars_install.os.replace
        injected = []
        def fail_alias(source,target):
            if Path(target) == common/'mninjars.mod' and not injected:
                injected.append(True)
                raise OSError('first install alias publication failure')
            return replace(source,target)
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build):
            with mock.patch.object(ninjars_install.os,'replace',side_effect=fail_alias):
                with self.assertRaisesRegex(OSError,'alias publication failure'):
                    ninjars_install.install(self.root,self.prefix)
            self.assertFalse((self.prefix/'ninjars').exists())
            self.assertFalse(common.exists())
            self.assertTrue(list(self.prefix.glob('.ninjars-build-*/install.log')))
            libdir = ninjars_install.install(self.root,self.prefix)
        self.assertTrue(ninjars_install.supports_quad_precision(libdir))
        self.assertEqual((common/'libninjars.a').read_text(),'new working archive')

    def test_common_lib_mkdir_failure_restores_previous_install_and_retry(self):
        previous = self.previous_install()
        before = self.snapshot(previous)
        common = self.prefix/'lib'
        mkdir = Path.mkdir
        def fail_common(path,*args,**kwargs):
            if path == common:
                raise OSError('simulated common library mkdir failure')
            return mkdir(path,*args,**kwargs)
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build):
            with mock.patch.object(Path,'mkdir',autospec=True,side_effect=fail_common):
                with self.assertRaisesRegex(OSError,'common library mkdir failure'):
                    ninjars_install.install(self.root,self.prefix,['--force'])
            self.assertEqual(before,self.snapshot(previous))
            self.assertFalse(common.exists())
            libdir = ninjars_install.install(self.root,self.prefix,['--force'])
        self.assertEqual((Path(libdir)/'libninjars.a').read_text(),'new working archive')

    def test_post_commit_cleanup_failure_keeps_success_and_recovery_diagnostic(self):
        self.previous_install()
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build), \
                mock.patch.object(ninjars_install.shutil,'rmtree',side_effect=OSError('cleanup denied')):
            with self.assertLogs('madgraph.ninjars_install',level='WARNING') as messages:
                libdir = ninjars_install.install(self.root,self.prefix,['--force'])
        self.assertTrue(ninjars_install.supports_quad_precision(libdir))
        self.assertEqual((self.prefix/'lib/libninjars.a').read_text(),'new working archive')
        self.assertTrue(list(self.prefix.glob('.ninjars-build-*/previous/lib/libninjars.a')))
        self.assertIn('installed successfully','\n'.join(messages.output))
        self.assertIn('cleanup denied','\n'.join(messages.output))

    def test_rollback_failure_retains_recovery_files_and_raises_clear_error(self):
        previous = self.previous_install()
        common = self.prefix/'lib'
        common.mkdir()
        (common/'libninjars.a').symlink_to('../ninjars/lib/libninjars.a')
        (common/'mninjars.mod').symlink_to('../custom/previous.mod')
        replace = ninjars_install.os.replace
        def fail_publication_and_module_restore(source,target):
            if Path(target) == common/ninjars_install.CONFIG_NAME:
                raise OSError('simulated alias publication failure')
            if Path(target) == common/'mninjars.mod' and Path(source).parent.name == 'previous-links':
                raise OSError('simulated module restore failure')
            return replace(source,target)
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build), \
                mock.patch.object(ninjars_install.os,'replace',side_effect=fail_publication_and_module_restore):
            with self.assertRaisesRegex(MadGraph5Error,'rollback.*retained'):
                ninjars_install.install(self.root,self.prefix,['--force'])
        self.assertEqual((previous/'lib/libninjars.a').read_text(),'previous working archive')
        recovery = list(common.glob('.ninjars-links-*/previous-links/mninjars.mod'))
        self.assertEqual(len(recovery),1)
        self.assertEqual(os.readlink(recovery[0]),'../custom/previous.mod')

    def test_symlinked_common_directory_keeps_user_files_and_working_aliases(self):
        shared = self.root/'shared-libraries'
        shared.mkdir()
        self.prefix.mkdir()
        common = self.prefix/'lib'
        common.symlink_to('../shared-libraries')
        (shared/'ninjars-native-libs.txt').write_text('user-owned link flags')
        sentinel = shared/'.libninjars.a.ninjars'
        sentinel.write_text('user-owned hidden file')
        with mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build):
            libdir = Path(ninjars_install.install(self.root,self.prefix))
        self.assertEqual(os.readlink(common),'../shared-libraries')
        self.assertEqual((common/'libninjars.a').resolve(),libdir/'libninjars.a')
        self.assertEqual((common/'libninjars.a').read_text(),'new working archive')
        self.assertEqual((shared/'ninjars-native-libs.txt').read_text(),'user-owned link flags')
        self.assertEqual(sentinel.read_text(),'user-owned hidden file')
        self.assertFalse(list(shared.glob('.ninjars-links-*')))

    def test_interrupted_alias_publication_restores_previous_state(self):
        previous = self.previous_install()
        common = self.prefix/'lib'
        common.mkdir()
        (common/'libninjars.a').symlink_to('../ninjars/lib/libninjars.a')
        (common/'mninjars.mod').symlink_to('../custom/old-module.mod')
        before_tree, before_aliases = self.snapshot(previous), self.snapshot(common)
        replace = ninjars_install.os.replace
        for interrupt_at in (previous,common/ninjars_install.CONFIG_NAME):
            interrupted = []
            def interrupt_after_replace(source,target):
                result = replace(source,target)
                if Path(target) == interrupt_at and not interrupted:
                    interrupted.append(True)
                    raise KeyboardInterrupt('interrupted after atomic publication')
                return result
            with self.subTest(interrupt_at=interrupt_at), \
                    mock.patch.object(ninjars_install.shutil,'which',return_value='/bin/tool'), \
                    mock.patch.object(ninjars_install,'_run',side_effect=self.fake_build), \
                    mock.patch.object(ninjars_install.os,'replace',side_effect=interrupt_after_replace):
                with self.assertRaises(KeyboardInterrupt):
                    ninjars_install.install(self.root,self.prefix,['--force'])
            self.assertEqual(interrupted,[True])
            self.assertEqual(before_tree,self.snapshot(previous))
            self.assertEqual(before_aliases,self.snapshot(common))

    def test_local_sources_are_copied_and_original_is_unchanged(self):
        source = self.root / 'reference'
        for relative in ('Cargo.toml', 'crates/ninjars/Cargo.toml',
                         'crates/ninjars-symbolica/Cargo.toml'):
            target = source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('# original\n')
        (source / 'target').mkdir()
        (source / 'target' / 'cached.bin').write_text('do not copy')
        (source / '.git').mkdir()
        stage = self.root / 'stage'
        stage.mkdir()
        bridge = stage / 'bridge'
        bridge.mkdir()
        options = ninjars_install.build_parser().parse_args(['--source', str(source)])
        with mock.patch.object(ninjars_install.subprocess, 'check_output',
                               return_value='1234abcd\n'):
            provenance = ninjars_install._prepare_overrides(bridge, stage, options)
        config = (bridge / '.cargo' / 'config.toml').read_text()
        self.assertIn(str(stage / 'sources' / 'ninjars'), config)
        self.assertNotIn(str(source), config)
        copied = stage / 'sources' / 'ninjars'
        self.assertFalse((copied / 'target').exists())
        (copied / 'Cargo.toml').write_text('# changed in build\n')
        self.assertEqual((source / 'Cargo.toml').read_text(), '# original\n')
        self.assertEqual(provenance['ninjars']['revision'], '1234abcd')
        self.assertEqual(provenance['ninjars']['source_files'], 3)
        original_hash = provenance['ninjars']['source_tree_sha256']
        other = self.root/'other-copy'
        with mock.patch.object(ninjars_install.subprocess, 'check_output',
                               return_value='1234abcd\n'):
            copied_provenance = ninjars_install._copy_source(source, other, ['Cargo.toml'])
        self.assertEqual(copied_provenance['source_tree_sha256'], original_hash)
        (source/'Cargo.toml').write_text('# same revision, modified source\n')
        with mock.patch.object(ninjars_install.subprocess, 'check_output',
                               return_value='1234abcd\n'):
            modified = ninjars_install._copy_source(source, self.root/'modified', ['Cargo.toml'])
        self.assertNotEqual(modified['source_tree_sha256'], original_hash)

    def test_source_tarball_never_inherits_enclosing_repository_revision(self):
        source = self.root/'unpacked-dependency'
        source.mkdir()
        (source/'Cargo.toml').write_text('[package]\nname = "oneloop"\n')
        with mock.patch.object(ninjars_install.subprocess, 'check_output',
                               return_value='a'*40+'\n') as git:
            provenance = ninjars_install._copy_source(
                source, self.root/'copied-tarball', ['Cargo.toml'])
        git.assert_not_called()
        self.assertIsNone(provenance['revision'])
        self.assertEqual(provenance['source_files'], 1)
        self.assertEqual(len(provenance['source_tree_sha256']), 64)

    def test_invalid_resolved_lock_never_replaces_previous_install(self):
        previous = self.previous_install()
        before = self.snapshot(previous)
        (self.bridge/'Cargo.lock').write_text('invalid resolved lock\n')
        with mock.patch.object(ninjars_install.shutil, 'which', return_value='/bin/tool'), \
                mock.patch.object(ninjars_install, '_run', side_effect=self.fake_build):
            with self.assertRaisesRegex(MadGraph5Error, 'Invalid resolved NinjaRS Cargo.lock'):
                ninjars_install.install(self.root, self.prefix, ['--force'])
        self.assertEqual(self.snapshot(previous), before)

    def test_missing_tool_and_bad_job_count_fail_before_build(self):
        with mock.patch.object(ninjars_install.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(MadGraph5Error, 'requires make'):
                ninjars_install.install(self.root, self.prefix)
        for jobs in (0, -2):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(
                    MadGraph5Error, 'positive'):
                ninjars_install.install(self.root, self.prefix,
                                        ['--jobs=%s' % jobs])
        self.assertFalse(self.prefix.exists())

    def test_metadata_requires_compatible_abi(self):
        lib = self.root / 'lib'
        lib.mkdir()
        config = lib / ninjars_install.CONFIG_NAME
        for version in (1, 2, 3, 4, 5, 99):
            config.write_text(json.dumps({'abi_version': version, 'native_libs': []}))
            with self.subTest(version=version), self.assertRaisesRegex(
                    MadGraph5Error, 'ABI.*install ninjars --update'):
                ninjars_install.read_config(lib)
        config.write_text(json.dumps({'abi_version': ninjars_install.ABI_VERSION,
                                     'native_libs': 'bad'}))
        with self.assertRaisesRegex(MadGraph5Error, 'link metadata'):
            ninjars_install.read_config(lib)
        config.write_text(json.dumps({'abi_version': ninjars_install.ABI_VERSION,
                                     'native_libs': []}))
        with self.assertRaisesRegex(MadGraph5Error, 'compiler-runtime.*metadata'):
            ninjars_install.read_config(lib)
        self.assertFalse(ninjars_install.supports_quad_precision(lib))

    def test_cli_dispatch_is_local_and_saves_only_after_success(self):
        cmd = types.SimpleNamespace(
            options={'heptools_install_dir': str(self.prefix),
                     'fortran_compiler': 'gfortran', 'nb_core': 2},
            split_arg=shlex.split,
            check_install=lambda args: {'options_for_HEPToolsInstaller': args[1:]},
            heptools_install_target=lambda prefix: (prefix, 'config.txt'),
            exec_cmd=mock.Mock())
        with mock.patch.object(ninjars_install, 'install',
                               return_value='/installed/lib') as install:
            MadGraphCmd.do_install(cmd, 'ninjars --update --jobs=3')
        self.assertEqual(cmd.options['ninjars'], '/installed/lib')
        self.assertEqual(install.call_args.kwargs['arguments'], ['--update', '--jobs=3'])
        cmd.exec_cmd.assert_called_once_with('save options config.txt ninjars',
                                            printcmd=False, log=False)
        cmd.exec_cmd.reset_mock()
        with mock.patch.object(ninjars_install, 'install',
                               side_effect=MadGraph5Error('failed')):
            with self.assertRaises(MadGraph5Error):
                MadGraphCmd.do_install(cmd, 'ninjars --update')
        cmd.exec_cmd.assert_not_called()

    def test_exporter_skips_incomplete_optional_library_and_copies_valid_install(self):
        lib = self.root / 'lib'
        lib.mkdir()
        (lib / 'libninjars.a').write_bytes(b'!<arch>\nsynthetic archive metadata')
        (lib / ninjars_install.CONFIG_NAME).write_text(json.dumps(
            {'abi_version': ninjars_install.ABI_VERSION, 'native_libs': ['-lgmp'],
             'link_before': ['-lgcc_s'], 'link_order_version': 1,
             'quad_precision': True}))
        exporter = object.__new__(LoopProcessOptimizedExporterFortranSA)
        exporter.tir_available_dict = {'ninjars': True}
        exporter.dependencies = 'external'
        (lib / 'ninjars-native-libs.txt').write_text('-lgmp\n')
        (lib / 'ninjars-link-before.txt').write_text('-lgcc_s\n')
        with self.assertLogs('madgraph.loop_exporter', level='WARNING') as logged:
            self.assertEqual(exporter.link_TIR(str(self.root), str(lib), 'libninjars.a', 'ninjars'), '')
        self.assertFalse(exporter.tir_available_dict['ninjars'])
        self.assertIn('install ninjars --update', '\n'.join(logged.output))
        (lib / 'mninjars.mod').write_text('module')
        exporter.tir_available_dict['ninjars'] = True
        self.assertEqual(exporter.link_TIR(
            str(self.root), str(lib), 'libninjars.a', 'ninjars'), str(lib))
        exporter.dependencies = 'internal'
        (lib / 'ninjars-native-libs.txt').write_text('-lgmp\n')
        (lib / 'ninjars-link-before.txt').write_text('-lgcc_s\n')
        include = self.root / 'include'
        include.mkdir()
        (include / 'ninjars.h').write_text('/* header */\n')
        (include / 'mninjars.f90').write_text('module mninjars\nend module\n')
        copied = self.root / 'export' / 'lib'
        self.assertEqual(exporter.link_TIR(
            str(copied), str(lib), 'libninjars.a', 'ninjars'), str(copied))
        fks = object.__new__(ProcessOptimizedExporterFortranFKS)
        fks.tir_available_dict = {'ninjars': True}
        fks.dependencies = 'internal'
        fks_copied = self.root / 'export-fks' / 'lib'
        self.assertEqual(fks.link_TIR(
            str(fks_copied), str(lib), 'libninjars.a', 'ninjars'), str(fks_copied))
        shutil.rmtree(lib)
        shutil.rmtree(include)
        for exported in (copied, fks_copied):
            with self.subTest(exported=exported):
                self.assertTrue(ninjars_install.is_available(exported))
                self.assertTrue(ninjars_install.supports_quad_precision(exported))
                self.assertEqual(ninjars_install.read_config(exported)['abi_version'], ninjars_install.ABI_VERSION)
                for name in ('libninjars.a', 'mninjars.mod', 'ninjars-config.json',
                             'ninjars-native-libs.txt', 'ninjars-link-before.txt',
                             'ninjars.h', 'mninjars.f90'):
                    self.assertTrue((exported / name).is_file(), name)
                    self.assertFalse((exported / name).is_symlink(), name)

    def test_standalone_and_fks_exports_reject_previous_abi_before_copy_or_link(self):
        lib = self.root / 'previous-abi'
        lib.mkdir()
        (lib / 'libninjars.a').write_bytes(b'!<arch>\nprevious archive metadata')
        (lib / 'mninjars.mod').write_bytes(b'previous Fortran module')
        (lib / ninjars_install.CONFIG_NAME).write_text(json.dumps({
            'abi_version': 5, 'native_libs': ['-lgmp'],
            'link_before': ['-lgcc_s'], 'link_order_version': 1,
            'quad_precision': True}))
        (lib / 'ninjars-native-libs.txt').write_text('-lgmp\n')
        (lib / 'ninjars-link-before.txt').write_text('-lgcc_s\n')
        self.assertFalse(ninjars_install.is_available(lib))
        for exporter_type in (LoopProcessOptimizedExporterFortranSA,
                              ProcessOptimizedExporterFortranFKS):
            for dependencies in ('external', 'internal'):
                with self.subTest(exporter=exporter_type.__name__, dependencies=dependencies):
                    exporter = object.__new__(exporter_type)
                    exporter.tir_available_dict = {'ninjars': True}
                    exporter.dependencies = dependencies
                    target = self.root / exporter_type.__name__ / dependencies
                    with self.assertLogs('madgraph.loop_exporter', level='WARNING') as logged:
                        self.assertEqual(exporter.link_TIR(
                            str(target), str(lib), 'libninjars.a', 'ninjars'), '')
                    self.assertFalse(exporter.tir_available_dict['ninjars'])
                    self.assertFalse(target.exists())
                    self.assertIn('install ninjars --update', '\n'.join(logged.output))

    def test_madloop_card_round_trip_keeps_id8_and_qp_option(self):
        card = banner.MadLoopParam()
        card['MLReductionLib'] = '8|6|1'
        card['UseQPIntegrandForNinjaRS'] = False
        stream = io.StringIO()
        card.write(stream)
        reread = banner.MadLoopParam(stream.getvalue())
        self.assertEqual(reread['MLReductionLib'], '8|6|1')
        self.assertFalse(reread['UseQPIntegrandForNinjaRS'])
        self.assertEqual(card._ID_reduction_tool_map[8], 'NinjaRS')


class TestNinjaRSVendoredLock(unittest.TestCase):
    def test_locked_psm_assembly_does_not_request_an_executable_stack(self):
        # psm < 0.1.29 assembles its stack-switching routines without a
        # .note.GNU-stack section, so every shared library that links
        # libninjars.a requests an executable stack, and glibc >= 2.41 refuses
        # to dlopen it (MadLoop's f2py modules). pest 2.9.3-2.9.4 pin psm 0.1.24.
        lock = (Path(MG5DIR) / 'vendor' / 'ninjars' / 'Cargo.lock').read_text()
        versions = re.findall(r'^name = "psm"\nversion = "([^"]+)"$', lock, re.M)
        self.assertTrue(versions, 'psm is no longer locked; remove this check')
        for version in versions:
            self.assertGreaterEqual(tuple(map(int, version.split('.'))), (0, 1, 29),
                                    'psm %s has no .note.GNU-stack section' % version)


if __name__ == '__main__':
    unittest.main()
