################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Test pyamplicol/install.py, its version sync and its source hash.

Nothing here builds anything: main() runs with pip, rustup and the build
stubbed out. TestReleaseWheelInstall runs pip, on a dummy wheel and a file://
URL.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

MG_ROOT = Path(__file__).resolve().parents[3]
PYAMPLICOL = MG_ROOT / 'pyamplicol'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


install = load('pyamplicol_install', PYAMPLICOL / 'install.py')
source_hash = load('pyamplicol_source_hash', PYAMPLICOL / 'source_hash.py')


class TestReleaseWheel(unittest.TestCase):
    """--bin is only offered for a pyamplicol wheel built for this platform."""

    def wheel(self, wheels, system, machine, hashed=None):
        info = {'version': '0.2.1', 'wheels': ','.join(wheels)}
        info.update((name, 'abc123') for name in (wheels if hashed is None else hashed))
        with mock.patch.object(install, '_release_info', return_value=info), \
                mock.patch('platform.system', return_value=system), \
                mock.patch('platform.machine', return_value=machine):
            return install._release_wheel()

    WHEELS = [
        'madspace-0.2.1-cp312-cp312-manylinux_2_28_x86_64.whl',
        'pyamplicol-0.2.1-cp311-abi3-macosx_11_0_arm64.whl',
        'pyamplicol-0.2.1-cp311-abi3-macosx_11_0_x86_64.whl',
        'pyamplicol-0.2.1-cp311-abi3-manylinux_2_28_x86_64.whl',
    ]

    def test_url_and_hash_of_the_platform_wheel(self):
        """The asset of the v<version> release, with the recorded sha256."""
        for system, machine, wheel in (('Linux', 'x86_64', self.WHEELS[3]),
                                       ('Darwin', 'arm64', self.WHEELS[1]),
                                       ('Darwin', 'x86_64', self.WHEELS[2])):
            self.assertEqual(
                self.wheel(self.WHEELS, system, machine),
                'pyamplicol @ https://github.com/MadGraphTeam/MadGraph7/releases/'
                f'download/v0.2.1/{wheel}#sha256=abc123')

    def test_no_wheel_for_linux_aarch64(self):
        self.assertIsNone(self.wheel(self.WHEELS, 'Linux', 'aarch64'))

    def test_madspace_wheels_do_not_count(self):
        self.assertIsNone(self.wheel(self.WHEELS[:1], 'Linux', 'x86_64'))

    def test_a_wheel_without_hash_is_not_offered(self):
        self.assertIsNone(self.wheel(self.WHEELS, 'Linux', 'x86_64', hashed=[]))


def write_dummy_wheel(directory):
    """A pyamplicol wheel installable anywhere, named as the Linux one."""
    version = install._pyamplicol_version()
    path = directory / f'pyamplicol-{version}-py3-none-any.manylinux_2_28_x86_64.whl'
    info = f'pyamplicol-{version}.dist-info'
    files = {
        'pyamplicol/__init__.py': '',
        f'{info}/METADATA': 'Metadata-Version: 2.1\nName: pyamplicol\n'
                            f'Version: {version}\n',
        f'{info}/WHEEL': 'Wheel-Version: 1.0\nGenerator: test\n'
                         'Root-Is-Purelib: true\nTag: py3-none-any\n',
    }
    files[f'{info}/RECORD'] = ''.join(
        f'{name},,\n' for name in [*files, f'{info}/RECORD'])
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as wheel:
        for name, content in files.items():
            wheel.writestr(name, content)
    return path


CREATE_RELEASE = MG_ROOT / 'bin' / 'create_release.py'


@unittest.skipUnless(CREATE_RELEASE.is_file(), 'not part of release tarballs')
class TestReleaseMarker(unittest.TestCase):
    """create_release.py records the sha256 of the pyamplicol wheels."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / 'input').mkdir()
        self.wheel = write_dummy_wheel(self.tmp / 'wheels')
        self.madspace = 'madspace-0.2.1-cp312-cp312-manylinux_2_28_x86_64.whl'
        (self.tmp / 'wheels' / self.madspace).write_bytes(b'wheel')
        load('create_release', CREATE_RELEASE).write_release_marker(
            str(self.tmp), '0.2.1', wheels_dir=str(self.tmp / 'wheels'))

    def info(self, module, name):
        with mock.patch.object(module, 'SCRIPT_DIR', self.tmp / name):
            return module._release_info()

    def test_hash_lines(self):
        info = self.info(install, 'pyamplicol')
        self.assertEqual(info['version'], '0.2.1')
        self.assertEqual(info['wheels'], f'{self.madspace},{self.wheel.name}')
        self.assertEqual(info[self.wheel.name],
                         hashlib.sha256(self.wheel.read_bytes()).hexdigest())
        self.assertNotIn(self.madspace, info)

    def test_madspace_ignores_the_hash_lines(self):
        madspace = load('madspace_install', MG_ROOT / 'madspace' / 'install.py')
        with mock.patch.object(madspace, 'SCRIPT_DIR', self.tmp / 'madspace'), \
                mock.patch('platform.system', return_value='Linux'), \
                mock.patch('platform.machine', return_value='x86_64'), \
                mock.patch.object(sys, 'version_info', mock.Mock(major=3, minor=12)):
            self.assertEqual(madspace._release_version(), '0.2.1')
            self.assertTrue(madspace._release_wheel_available())


class TestMain(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        patches = {
            'INSTALL_DIR': self.tmp / 'install',
            'BUILD_DIR': self.tmp / 'build',
            'SETTINGS_FILE': self.tmp / 'install_settings.json',
        }
        for name, value in patches.items():
            patcher = mock.patch.object(install, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.commands = []
        for name, side_effect in (
            ('run', lambda cmd, **kw: self.commands.append([str(c) for c in cmd])),
            ('setup_rust', lambda env: env),
            ('install_build_deps', lambda env, system: env),
            ('fetch_prepared_models', lambda env: True),
            # Packs in the developer's tree must not decide the test.
            ('local_prepared_models_current', lambda env: False),
            ('regenerate_prepared_models', lambda env: self.commands.append(['regenerate'])),
            ('check_license', lambda target: None),
        ):
            patcher = mock.patch.object(install, name, side_effect=side_effect)
            patcher.start()
            self.addCleanup(patcher.stop)

    def main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            install.main(list(argv))

    def test_source_build_targets_the_local_install_dir(self):
        self.main('--source', '-y', '-j', '3')
        build = self.commands[-1]
        self.assertIn('--no-build-isolation', build)
        # Linux hosts are newer than manylinux_2_28; the wheel is for this host only.
        self.assertIn('--config-settings=pyamplicol.host-wheel=true', build)
        self.assertIn(f'--target={self.tmp / "install"}', build)
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'source'})

    def test_build_environment_is_local_and_incremental(self):
        env = install.build_environment(4)
        self.assertEqual(env['PYAMPLICOL_LOCAL_BUILD'], '1')
        self.assertEqual(env['PYAMPLICOL_BUILD_JOBS'], '4')
        self.assertEqual(env['PYAMPLICOL_BUILD_CACHE_ROOT'], str(install.CACHE_DIR))

    def test_build_models_regenerates_instead_of_downloading(self):
        self.main('--source', '-y', '--build-models')
        self.assertIn(['regenerate'], self.commands)
        install.fetch_prepared_models.assert_not_called()

    def test_stale_release_models_are_regenerated(self):
        install.fetch_prepared_models.side_effect = lambda env: False
        self.main('--source', '-y')
        self.assertIn(['regenerate'], self.commands)

    def release(self, wheel='pyamplicol @ file:///wheel#sha256=abc123'):
        """Pretend to run in the tarball of the release of this version."""
        version = install._pyamplicol_version().rpartition('.')[0]
        for name, value in (('_release_info', {'version': version}),
                            ('_release_wheel', wheel),
                            ('_pyamplicol_version', f'{version}.1')):
            patcher = mock.patch.object(install, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_bin_installs_the_wheel_of_the_release(self):
        self.release()
        self.main('--bin')
        self.assertIn('pyamplicol @ file:///wheel#sha256=abc123', self.commands[-1])
        self.assertIn(f'--target={self.tmp / "install"}', self.commands[-1])
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'bin'})

    def test_bin_is_the_default_of_a_release(self):
        self.release()
        self.main('-y')
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'bin'})

    def test_a_release_without_wheel_builds_from_source(self):
        self.release(wheel=None)
        self.main('-y')
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'source'})

    def test_saved_bin_without_wheel_builds_from_source(self):
        """--yes (what a scripted first launch passes) must not try a wheel
        that is not there just because an earlier install saved "bin"."""
        install.save_settings({'mode': 'bin'})
        with mock.patch.object(install, '_release_info', return_value={}):
            self.main('-y')
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'source'})

    def test_saved_source_is_kept_in_a_release(self):
        self.release()
        install.save_settings({'mode': 'source'})
        self.main('-y')
        self.assertEqual(json.loads(install.SETTINGS_FILE.read_text()), {'mode': 'source'})

    def test_bin_is_refused_outside_a_release(self):
        with mock.patch.object(install, '_release_info', return_value={}), \
                self.assertRaisesRegex(SystemExit, 'no pre-compiled pyamplicol'):
            self.main('--bin')
        self.assertEqual(self.commands, [])
        self.assertFalse(install.SETTINGS_FILE.exists())

    def test_license_is_checked_on_the_installed_package(self):
        self.main('--source', '-y')
        install.check_license.assert_called_once_with(self.tmp / 'install')

    def test_system_install_has_no_target(self):
        self.main('--source', '-y', '--system')
        self.assertFalse(any(a.startswith('--target') for a in self.commands[-1]))
        install.check_license.assert_called_once_with(None)

    def test_clean_wipes_build_and_install_but_keeps_the_settings(self):
        for directory in ('build', 'install'):
            (self.tmp / directory).mkdir()
        install.SETTINGS_FILE.write_text('{"mode": "source"}')
        self.main('--source', '-y', '--clean')
        self.assertFalse((self.tmp / 'build').exists())
        self.assertTrue(install.SETTINGS_FILE.exists())


@unittest.skipIf(importlib.util.find_spec('pip') is None, 'needs pip')
class TestReleaseWheelInstall(unittest.TestCase):
    """pip installs the wheel from its URL only if the sha256 matches."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.path = write_dummy_wheel(self.tmp / 'v0.2.1')
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def install(self, digest):
        """The output of the installer, and its exit code."""
        info = {'version': '0.2.1', 'wheels': self.path.name, self.path.name: digest}
        env = {'PIP_NO_INDEX': '1', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}

        def run(cmd):
            result = subprocess.run(cmd, cwd=self.tmp, env={**os.environ, **env},
                                    capture_output=True, text=True)
            print(result.stdout + result.stderr)
            if result.returncode:
                sys.exit(result.returncode)

        out = io.StringIO()
        with mock.patch.object(install, '_release_info', return_value=info), \
                mock.patch.object(install, 'RELEASES_URL', self.tmp.as_uri()), \
                mock.patch.object(install, 'run', side_effect=run), \
                mock.patch('platform.system', return_value='Linux'), \
                mock.patch('platform.machine', return_value='x86_64'), \
                contextlib.redirect_stdout(out):
            try:
                install.install_release_wheel(
                    install._release_wheel(), self.tmp / 'install')
            except SystemExit as error:
                return out.getvalue(), error.code
        return out.getvalue(), 0

    def installed(self):
        return (self.tmp / 'install' / 'pyamplicol').is_dir()

    def test_matching_hash_installs(self):
        out, code = self.install(self.digest)
        self.assertEqual(code, 0, out)
        self.assertTrue(self.installed())

    def test_wrong_hash_is_refused(self):
        out, code = self.install('0' * 64)
        self.assertNotEqual(code, 0)
        self.assertFalse(self.installed())
        self.assertIn(self.digest, out)  # pip's report
        self.assertIn('could not be installed', out)

    def test_missing_asset_is_an_error(self):
        self.path.unlink()
        out, code = self.install(self.digest)
        self.assertNotEqual(code, 0)
        self.assertFalse(self.installed())
        self.assertIn('could not be installed', out)


class TestVersionSync(unittest.TestCase):

    def test_pyamplicol_version_follows_madgraph(self):
        result = subprocess.run(
            [sys.executable, str(PYAMPLICOL / 'tools' / 'release' / 'sync_version.py'), '--check'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestSourceHash(unittest.TestCase):

    def copy_sources(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        for name in ('src', 'rust'):
            (root / name / 'pyamplicol').mkdir(parents=True)
        (root / 'src' / 'pyamplicol' / '__init__.py').write_text('x = 1\n')
        for name in source_hash._SOURCE_FILES:
            (root / name).write_text(name)
        return root

    def test_source_change_changes_the_hash(self):
        root = self.copy_sources()
        before = source_hash.compute_source_hash(root)
        (root / 'src' / 'pyamplicol' / '__init__.py').write_text('x = 2\n')
        self.assertNotEqual(source_hash.compute_source_hash(root), before)

    def test_generated_files_are_ignored(self):
        root = self.copy_sources()
        before = source_hash.compute_source_hash(root)
        package = root / 'src' / 'pyamplicol'
        (package / '_rusticol.abi3.so').write_bytes(b'binary')
        (package / '_build_info.json').write_text('{}')
        (package / '_source_hash.py').write_text('SOURCE_HASH = ""\n')
        models = package / 'assets' / 'prepared_models'
        models.mkdir(parents=True)
        (models / 'built-in-sm-jit-o2-x86_64.pyamplicol-model').write_bytes(b'pack')
        (models / 'built-in-sm-jit-o2-x86_64.metadata.json').write_text('{}')
        self.assertEqual(source_hash.compute_source_hash(root), before)


class TestInstalledPyamplicol(unittest.TestCase):
    """bootstrap finds the installed pyamplicol without importing it."""

    def setUp(self):
        from madgraph.mg7 import bootstrap
        self.bootstrap = bootstrap
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        patcher = mock.patch.object(bootstrap, 'PYAMPLICOL_INSTALL_DIR', self.tmp / 'none')
        patcher.start()
        self.addCleanup(patcher.stop)

    def system_package(self, version='7.0.0', source_hash='abc123'):
        site = self.tmp / 'site'
        (site / 'pyamplicol').mkdir(parents=True)
        (site / 'pyamplicol' / '__init__.py').write_text('raise ImportError\n')
        (site / 'pyamplicol' / '_source_hash.py').write_text(
            f'SOURCE_HASH = "{source_hash}"\n')
        info = site / f'pyamplicol-{version}.dist-info'
        info.mkdir()
        (info / 'METADATA').write_text(f'Name: pyamplicol\nVersion: {version}\n')
        patcher = mock.patch.object(sys, 'path', [str(site)] + sys.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_system_install_counts_as_installed(self):
        self.system_package()
        with mock.patch.object(self.bootstrap, '_pyamplicol_source_hash',
                               return_value='abc123'):
            self.assertTrue(self.bootstrap.pyamplicol_is_installed())
        self.assertEqual(self.bootstrap.installed_pyamplicol(),
                         {'version': '7.0.0', 'source_hash': 'abc123'})

    def test_other_system_install_is_replaced_by_a_local_one(self):
        """A system-wide pyamplicol of other sources does not suppress the
        installation, and the one installed is then found in the same session."""
        self.system_package()
        local = self.bootstrap.PYAMPLICOL_INSTALL_DIR
        sys.path.insert(0, str(local))  # removed with the patched sys.path
        self.assertEqual(self.bootstrap.installed_pyamplicol()['source_hash'], 'abc123')

        def install(*args):
            (local / 'pyamplicol').mkdir(parents=True)
            (local / 'pyamplicol' / '__init__.py').write_text('')
            (local / 'pyamplicol' / '_source_hash.py').write_text(
                'SOURCE_HASH = "def456"\n')
        with mock.patch.object(self.bootstrap, '_pyamplicol_source_hash',
                               return_value='def456'), \
                mock.patch.object(self.bootstrap, '_run_installer',
                                  side_effect=install) as installer:
            self.bootstrap.ensure_pyamplicol(interactive=False)
            installer.assert_called_once()
            self.assertEqual(
                self.bootstrap.check_pyamplicol_source_hash()['source_hash'], 'def456')

    def test_source_directory_is_not_an_install(self):
        with mock.patch.object(sys, 'path', [str(MG_ROOT)]):
            self.assertFalse(self.bootstrap.pyamplicol_is_installed())

    def hash_check(self, stdout, returncode=0):
        result = subprocess.CompletedProcess([], returncode, stdout, 'boom')
        with mock.patch('subprocess.run', return_value=result):
            return self.bootstrap.check_pyamplicol_source_hash()

    def test_matching_source_hash(self):
        self.system_package()
        self.assertEqual(self.hash_check('abc123\n')['version'], '7.0.0')

    def test_source_hash_mismatch_is_an_error(self):
        self.system_package()
        with self.assertRaisesRegex(RuntimeError, 'install pyamplicol'):
            self.hash_check('def456\n')

    def test_source_hash_failure_is_an_error(self):
        self.system_package()
        with self.assertRaisesRegex(RuntimeError, 'boom'):
            self.hash_check('', returncode=1)

    def test_build_check(self):
        record = self.tmp / 'record.json'
        record.write_text(json.dumps({'version': '7.0.0', 'source_hash': 'abc123'}))
        self.system_package()
        self.bootstrap.check_pyamplicol_build(record)
        record.write_text(json.dumps({'version': '6.0.0', 'source_hash': 'old'}))
        with self.assertRaisesRegex(SystemExit, 'pyamplicol 6.0.0'):
            self.bootstrap.check_pyamplicol_build(record)


class TestEnsurePip(unittest.TestCase):
    """pyamplicol/install.py and madtrex/install.py drive `python -m pip` too:
    without pip they stop with an explanation, before doing anything, rather
    than with a bare `No module named pip` (issue #198)."""

    @classmethod
    def setUpClass(cls):
        cls.installers = {
            'pyAmpliCol': install,
            'MadtRex': load('madtrex_install', MG_ROOT / 'madtrex' / 'install.py'),
        }

    def test_missing_pip_stops_with_an_explanation(self):
        for name, module in self.installers.items():
            with self.subTest(name):
                out = io.StringIO()
                with mock.patch('importlib.util.find_spec', return_value=None), \
                        contextlib.redirect_stdout(out):
                    with self.assertRaises(SystemExit) as stopped:
                        module.ensure_pip()
                self.assertEqual(stopped.exception.code, 1)
                self.assertIn('pip is not available', out.getvalue())
                self.assertIn('%s is installed with pip' % name, out.getvalue())
                self.assertIn('ensurepip', out.getvalue())

    def test_present_pip_is_silent(self):
        for name, module in self.installers.items():
            with self.subTest(name):
                out = io.StringIO()
                with mock.patch('importlib.util.find_spec',
                                return_value=object()), \
                        contextlib.redirect_stdout(out):
                    module.ensure_pip()
                self.assertEqual(out.getvalue(), '')

    def test_main_checks_before_anything_else(self):
        """Not after a --clean has removed the previous installation."""

        for name, module in self.installers.items():
            with self.subTest(name):
                with mock.patch.object(module, 'ensure_pip',
                                       side_effect=SystemExit(1)), \
                        mock.patch.object(module, 'clean_install_dirs',
                                          side_effect=AssertionError('cleaned')), \
                        mock.patch.object(module, 'ask_yes_no',
                                          side_effect=AssertionError('prompted')), \
                        mock.patch.object(module, 'run',
                                          side_effect=AssertionError('ran pip')):
                    with self.assertRaises(SystemExit):
                        module.main(['--clean'])


if __name__ == '__main__':
    unittest.main()
