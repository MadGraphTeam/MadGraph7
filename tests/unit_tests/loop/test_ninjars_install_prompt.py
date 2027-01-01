"""First-use prompts respect process defaults and supported host platforms."""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from madgraph.interface import loop_interface


class NinjaRSInstallPrompt(unittest.TestCase):
    def owner(self, born=True, *, processes=True):
        return SimpleNamespace(
            options={'ninja': '/not/installed/ninja', 'collier': None,
                     'ninjars': '/installed/ninjars/lib',
                     'heptools_install_dir': None},
            heptools_install_target=lambda prefix: (prefix or '/not/there', ''),
            _curr_amps=[{'process': {'has_born': born}}] if processes else [],
            ask=mock.Mock(return_value={}))

    def run_prompt(self, owner, available=True, force=False):
        with mock.patch.object(loop_interface.ninjars_install, 'is_available',
                               return_value=available), \
                mock.patch.object(loop_interface.sys, 'argv', ['madgraph']), \
                mock.patch.object(loop_interface.logger, 'info'):
            # (the question is never asked under test_manager.py)
            loop_interface.LoopInterface.install_reduction_library(owner, force=force)

    def test_usable_ninjars_satisfies_born_processes_only(self):
        born = self.owner()
        self.run_prompt(born)
        born.ask.assert_not_called()
        induced = self.owner(born=False)
        self.run_prompt(induced)
        induced.ask.assert_called_once()

    def test_unknown_and_mixed_processes_keep_legacy_install_offer(self):
        for owner in (self.owner(processes=False), self.owner()):
            if owner._curr_amps:
                owner._curr_amps.append({'process': {'has_born': False}})
            self.run_prompt(owner)
            owner.ask.assert_called_once()

    def test_nlo_process_definitions_can_use_installed_ninjars(self):
        owner = self.owner(processes=False)
        owner._fks_multi_proc = {'process_definitions': [{'has_born': True}]}
        self.run_prompt(owner)
        owner.ask.assert_not_called()

    def test_unusable_ninjars_does_not_suppress_born_offer(self):
        owner = self.owner()
        self.run_prompt(owner, available=False)
        owner.ask.assert_called_once()

    def test_relative_installed_path_is_resolved_from_mg5dir_not_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'mg7'
            outside = Path(directory) / 'outside'
            outside.mkdir()
            lib = root / 'HEPTools' / 'ninjars' / 'lib'
            lib.mkdir(parents=True)
            (lib / 'libninjars.a').write_bytes(b'!<arch>\nnonempty archive')
            (lib / 'mninjars.mod').write_bytes(b'nonempty module')
            (lib / 'ninjars-config.json').write_text(json.dumps({
                'abi_version': loop_interface.ninjars_install.ABI_VERSION,
                'native_libs': ['-lm'], 'link_order_version': 1,
                'link_before': ['-lgcc_s']}))
            (lib / 'ninjars-native-libs.txt').write_text('-lm\n')
            (lib / 'ninjars-link-before.txt').write_text('-lgcc_s\n')
            owner = self.owner()
            owner.options['ninjars'] = 'HEPTools/ninjars/lib'
            previous = os.getcwd()
            try:
                os.chdir(outside)
                with mock.patch.object(loop_interface.ninjars_install, 'MG5DIR', str(root)):
                    loop_interface.LoopInterface.install_reduction_library(owner)
            finally:
                os.chdir(previous)
            owner.ask.assert_not_called()

    def test_existing_legacy_backend_or_explicit_opt_out_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            lib = Path(directory)
            for backend, archive in (('ninja', 'libninja.a'), ('collier', 'libcollier.a')):
                with self.subTest(backend=backend):
                    (lib / archive).write_bytes(b'present')
                    owner = self.owner(born=False)
                    owner.options[backend] = str(lib)
                    self.run_prompt(owner)
                    owner.ask.assert_not_called()
        owner = self.owner(born=False)
        owner.options['ninja'] = None
        self.run_prompt(owner)
        owner.ask.assert_not_called()

    def test_force_still_opens_the_installer_for_born_processes(self):
        owner = self.owner()
        self.run_prompt(owner, force=True)
        owner.ask.assert_called_once()

    def menu(self, platform='linux', online=True, missing=None, **options):
        owner = {}
        if options:
            owner['mother_interface'] = SimpleNamespace(options=options)
        error = None if online else urllib.error.URLError('offline')
        with mock.patch.object(loop_interface.sys, 'platform', platform), \
                mock.patch('urllib.request.urlopen', side_effect=error), \
                mock.patch.object(loop_interface.misc, 'which', return_value='/bin/tool'), \
                mock.patch.object(loop_interface.ninjars_install.shutil, 'which',
                                  side_effect=lambda name: name != missing), \
                mock.patch.object(loop_interface.cmd.OneLinePathCompletion, '__init__',
                                  return_value=None):
            return loop_interface.AskLoopInstaller('install', **owner)

    def line(self, menu):
        """What the question says about NinjaRS."""
        return next(line for line in menu.create_question()[0].splitlines()
                    if 'ninjars' in line.split(' : ')[0])

    def test_ninjars_is_installed_by_default_on_linux(self):
        menu = self.menu()
        self.assertEqual([menu.code[key] for key in ('ninja', 'collier', 'ninjars')],
                         ['install'] * 3)
        self.assertIn('will be installed', self.line(menu))
        self.assertIn('recommended', self.line(menu))
        # A number or the name switches it off and on again.
        for expected in ('off', 'install'):
            menu.default(str(menu.order.index('ninjars') + 1))
            self.assertEqual(menu.code['ninjars'], expected)

    def test_ninjars_is_off_when_it_cannot_be_built(self):
        menu = self.menu(missing='m4')
        self.assertEqual(menu.code['ninjars'], 'off')
        self.assertIn('requires m4', self.line(menu))
        # The user can still ask for it.
        menu.default('ninjars install')
        self.assertEqual(menu.code['ninjars'], 'install')
        self.assertEqual(self.menu(online=False).code['ninjars'], 'off')
        # Rust is not a reason: the installer gets it.
        self.assertEqual(self.menu(missing='cargo').code['ninjars'], 'install')

    def test_installed_ninjars_is_kept_or_updated(self):
        with tempfile.TemporaryDirectory() as prefix:
            default = os.path.join(prefix, 'ninjars', 'lib')
            other = os.path.join(prefix, 'mine', 'lib')
            tools = loop_interface.ninjars_install
            for usable, outdated, configured, online, expected in (
                    ([default], False, default, True, default),
                    ([default], True, default, True, 'update'),
                    ([default], True, default, False, default),
                    ([default], True, None, True, 'update'),
                    ([], True, default, True, 'install'),       # an older ABI
                    ([default, other], True, other, True, other),
                    ([default], False, other, True, default)):
                with self.subTest(usable=usable, outdated=outdated, configured=configured), \
                        mock.patch.object(tools, 'is_available', side_effect=usable.__contains__), \
                        mock.patch.object(tools, 'is_outdated', return_value=outdated):
                    menu = self.menu(online=online, heptools_install_dir=prefix, ninjars=configured,
                                     fortran_compiler=None)
                    self.assertEqual(menu.code['ninjars'], expected)
                    if expected == 'update':
                        self.assertIn('will be updated', self.line(menu))

    def test_failed_ninjars_installation_does_not_stop_the_others(self):
        for error in (None, loop_interface.MadGraph5Error('no compiler'), OSError('disk full')):
            with self.subTest(error=error):
                owner = self.owner()
                owner.ask.return_value = {'ninja': 'install', 'ninjars': 'install', 'golem': 'off'}
                owner.exec_cmd = mock.Mock()
                owner.do_install = mock.Mock(side_effect=error)
                with mock.patch.object(loop_interface.logger, 'warning') as warning:
                    self.run_prompt(owner, force=True)
                owner.do_install.assert_called_once_with('ninjars --update')
                self.assertEqual(warning.called, error is not None)
                commands = [call.args[0] for call in owner.exec_cmd.call_args_list]
                self.assertEqual(commands, ['install ninja', "set golem ''", 'save options golem'])

    def test_build_files_are_removed(self):
        """Those of this installation, also when it fails; not those of an
        'install ninjars', which keeps them for the next one"""
        for before, error in ((False, None), (False, OSError('disk full')), (True, None)):
            with self.subTest(before=before, error=error), \
                    tempfile.TemporaryDirectory() as prefix:
                made = [os.path.join(prefix, name) for name in ('.ninjars-build-cache', '.rust')]
                def install(command):
                    for path in made + [os.path.join(prefix, 'ninjars')]:
                        os.makedirs(os.path.join(path, 'lib'), exist_ok=True)
                    if error:
                        raise error
                if before:
                    install('')
                owner = self.owner()
                owner.options['heptools_install_dir'] = prefix
                owner.ask.return_value = {'ninjars': 'install'}
                owner.do_install = install
                with mock.patch.object(loop_interface.logger, 'warning'):
                    self.run_prompt(owner, force=True)
                self.assertEqual([os.path.exists(path) for path in made], [before] * 2)
                self.assertTrue(os.path.isdir(os.path.join(prefix, 'ninjars')))

    def test_menu_offers_ninjars_only_on_linux(self):
        for platform in ('darwin', 'win32', 'freebsd14'):
            with self.subTest(platform=platform):
                menu = self.menu(platform)
                question, allowed = menu.create_question()
                self.assertNotIn('ninjars', menu.code)
                self.assertNotIn('ninjars', menu.order)
                self.assertNotIn('ninjars', question.lower())
                self.assertNotIn('ninjars', allowed)
                with mock.patch.object(loop_interface.logger, 'warning'):
                    menu.default('ninjars install')
                self.assertNotIn('ninjars', menu.code)
        menu = self.menu('linux')
        self.assertIn('ninjars', menu.code)
        self.assertIn('ninjars', menu.create_question()[1])
