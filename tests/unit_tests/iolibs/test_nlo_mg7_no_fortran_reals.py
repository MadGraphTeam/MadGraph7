################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""An NLO output of ``--me_exporter=mg7`` has no Fortran real matrix element
(Phase 3e item 2b, dev/notes/nlo_mg7_fortran_free_phase3e.md): no
``matrix_N.f``, a real chooser that only calls the MadMatrix bridge, no EW
Sudakov wrapper when the process has no Sudakov terms, no OpenMP rule or
benchmark for the Fortran reals, and an archive without them. What the
removed files used to provide still is: the FxFx ``max_n_matched_jets``, the
diagram weights of the multi-channel, the model-state layout and the helicity
signature, the rows of ``info.html``. ``--me_exporter=fortran`` outputs keep
everything.

Generation only, apart from compiling a few generated files alone.
"""

from __future__ import absolute_import

import glob
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as amcatnlo_run_interface
import madgraph.interface.common_run_interface as common_run_interface
import madgraph.interface.master_interface as master_cmd
import madgraph.iolibs.export_fks as export_fks
import madgraph.models.check_param_card as check_param_card
import madgraph.models.import_ufo as import_ufo
from madgraph import InvalidCmd, MG5DIR

pjoin = os.path.join

#: name -> (flavour grouping, model, process, output command, low memory)
OUTPUTS = {
    'dy_mg7': (True, 'sm', 'p p > e+ e- [QCD]', 'output %s --me_exporter=mg7 -nojpeg', False),
    'dy_ref': (True, 'sm', 'p p > e+ e- [QCD]', 'output %s --me_exporter=fortran -nojpeg', False),
    'tt_mg7': (False, 'sm', 'p p > t t~ [QCD]', 'output %s --me_exporter=mg7 -nojpeg', False),
    'tt_ref': (False, 'sm', 'p p > t t~ [QCD]', 'output %s --me_exporter=fortran -nojpeg', False),
    'tt_mg7_lowmem': (False, 'sm', 'p p > t t~ [QCD]', 'output %s --me_exporter=mg7 -nojpeg', True),
    'lo_mg7': (False, 'loop_sm', 'u u~ > e+ e- [LOonly=QCD]',
               'output %s --me_exporter=mg7 -nojpeg', False),
    # P directories with the same Born: EW Sudakov outputs do not merge them
    'lo_shared_mg7': (False, 'sm', 'd d~ > t t~ QED^2=0 QCD^2=4 [LOonly=QCD] --ewsudakov; '
                      'add process s s~ > t t~ QED^2=0 QCD^2=4 [LOonly=QCD] --ewsudakov',
                      'output %s --me_exporter=mg7 -nojpeg', False),
    'ewsudsa_lo_mg7': (False, 'sm', 'u u~ > t t~ QED^2=0 QCD^2=4 [LOonly=QCD] --ewsudakov',
                       'output ewsudakovsa %s -f -nojpeg --me_exporter=mg7', False),
    'ewsud_mg7': (True, 'sm', 'u u~ > t t~ QED^2=0 QCD^2=4 [LOonly=QCD] --ewsudakov',
                  'output %s --me_exporter=mg7 -nojpeg', False),
    # heft's Higgs-gluon couplings are G**2 with order HIG, not QCD
    'heft_mg7': (False, 'heft', 'd d~ > h g QCD^2<=2 HIG^2<=2 QED^2<=0 HIW^2<=0 [real=QCD]',
                 'output %s --me_exporter=mg7 -nojpeg', False),
}


def local_model(name):
    """Is the model name importable without a download?"""
    try:
        import_ufo.find_ufo_path(name, web_search=False)
    except Exception:
        return False
    return True

_TMP = []
_OUTPUTS = {}


def output(name):
    """The path of the output name of OUTPUTS, generated once per module."""
    if name not in _OUTPUTS:
        if not _TMP:
            _TMP.append(tempfile.mkdtemp(prefix='nlo_mg7_no_fortran_reals_'))
        grouping, model, process, command, low_mem = OUTPUTS[name]
        path = pjoin(_TMP[0], name)
        interface = master_cmd.MasterCmd()
        interface.no_notification()
        interface.options['nlo_flavor_grouping'] = grouping
        for line in ['set low_mem_multicore_nlo_generation %s --no_save' % low_mem,
                     'set automatic_html_opening False --no_save',
                     'import model %s' % model,
                     *('generate %s' % process).split('; '),
                     command % path]:
            interface.exec_cmd(line, errorhandling=False, printcmd=False,
                               precmd=True, postcmd=True)
        _OUTPUTS[name] = path
    return _OUTPUTS[name]


def tearDownModule():
    for path in _TMP:
        shutil.rmtree(path, True)


def pdirs(path):
    """The P directories of the FKS driver, not the PMM_* libraries."""
    return sorted(glob.glob(pjoin(path, 'SubProcesses', 'P[0-9]*')))


def read(path):
    with open(path) as stream:
        return stream.read()


def characteristic(path, key):
    for line in read(pjoin(path, 'SubProcesses', 'proc_characteristics')).split('\n'):
        if line.split('=')[0].strip() == key:
            return line.split('=', 1)[1].strip()
    raise KeyError(key)


class TestZeroReals(unittest.TestCase):
    """An output whose processes have no real emission ([LOonly]) has no
    MadMatrix real library, manifest or bridge. Its NLO output has the
    MadMatrix Born libraries, which its P directories build without bridge
    (dev/notes/nlo_mg7_fortran_free_phase3e.md, "The Born part")."""

    def check_no_bridge(self, path):
        self.assertTrue(pdirs(path))
        for pdir in pdirs(path):
            for name in ('nlo_real_manifest.json', 'nlo_real_offload.f90',
                         'nlo_real_bridge.cc'):
                self.assertFalse(os.path.exists(pjoin(pdir, name)), (pdir, name))
            self.assertEqual(glob.glob(pjoin(pdir, 'matrix_[0-9]*.f')), [])
        self.assertEqual(glob.glob(pjoin(path, 'SubProcesses', 'PMM_*_R*')), [])

    def test_loonly(self):
        path = output('lo_mg7')
        self.check_no_bridge(path)
        libraries = []
        for pdir in pdirs(path):
            self.assertFalse(os.path.exists(pjoin(pdir, 'born.f')), pdir)
            self.assertTrue(os.path.exists(pjoin(pdir, 'born_facades.f')), pdir)
            manifest = pjoin(pdir, 'nlo_born_manifest.json')
            if not os.path.exists(manifest):
                continue
            library = json.loads(read(manifest))['library_process_id']
            libraries.append(library)
            dispatcher = read(pjoin(pdir, 'nlo_real.mk'))
            self.assertIn('NLO_REAL_DIRS := %s\n' % library, dispatcher)
            self.assertIn('all: libraries\n', dispatcher)
            self.assertNotIn('NLO_REAL_LINKLIBS', read(pjoin(pdir, 'nlo_real_offload.mk')))
        self.assertTrue(libraries)
        self.assertEqual(sorted(libraries), sorted(
            os.path.basename(p) for p in glob.glob(pjoin(path, 'SubProcesses', 'PMM_*'))))

    def test_loonly_shared_born(self):
        """A P directory that uses the Born library of another one has no
        nlo_real_offload.mk, and links the batches of the fixed-order runs."""
        path = output('lo_shared_mg7')
        fragments = [os.path.exists(pjoin(pdir, 'nlo_real_offload.mk'))
                     for pdir in pdirs(path)]
        self.assertEqual(sorted(fragments), [False, True])
        for pdir in pdirs(path):
            self.assertTrue(os.path.exists(pjoin(pdir, 'nlo_born_prefetch.f')), pdir)
            database = subprocess.run(['make', '-pnq', 'nlo_born_prefetch.o'],
                                      cwd=pdir, capture_output=True, text=True).stdout
            for target in ('madevent_mintFO', 'madevent_mintMC', 'test_soft_col_limits'):
                rule = re.search(r'^%s: .*$' % target, database, re.M)
                self.assertIn(' nlo_born_prefetch.o', rule.group(0), (pdir, target))
            files_ = re.search(r'^FILES \S?= .*$', database, re.M).group(0)
            self.assertEqual(files_.split().count('nlo_born_prefetch.o'), 1, pdir)

    def test_ewsudakovsa_loonly(self):
        """The EW Sudakov standalone keeps its Fortran Born."""
        path = output('ewsudsa_lo_mg7')
        self.check_no_bridge(path)
        self.assertEqual(glob.glob(pjoin(path, 'SubProcesses', 'PMM_*')), [])
        for pdir in pdirs(path):
            self.assertFalse(os.path.exists(pjoin(pdir, 'nlo_real_offload.mk')), pdir)
        for pdir in pdirs(path):
            result = subprocess.run(['make', 'born.o', 'ewsudakov_functions.o',
                                     'ewsudakov_wrapper.o'], cwd=pdir,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestRealFiles(unittest.TestCase):
    """The files of the reals in mg7 outputs with reals."""

    MG7 = ('dy_mg7', 'tt_mg7', 'tt_mg7_lowmem')
    FORBIDDEN = (r'SMATRIX[0-9]+_AMP', r'_FORTRAN', r'TRACE_FORTRAN',
                 r'SMATRIX_REAL_VEC\(', r'_DEFAULT')

    def test_no_fortran_real_matrix_element(self):
        for name in self.MG7:
            path = output(name)
            for pdir in pdirs(path):
                with self.subTest(output=name, pdir=os.path.basename(pdir)):
                    self.assertEqual(glob.glob(pjoin(pdir, 'matrix_[0-9]*.f')), [])
                    chooser = read(pjoin(pdir, 'real_me_chooser.f')).upper()
                    for pattern in self.FORBIDDEN:
                        self.assertIsNone(re.search(pattern, chooser), pattern)
                    self.assertIn('MG7_NLO_REAL_TRY', chooser)
                    blocks = [f for f in glob.glob(pjoin(pdir, '*.f'))
                              if re.search(r'BLOCK\s+DATA\s+INITIALIZE_REAL_DIAGRAM_WEIGHTS',
                                           read(f), re.I)]
                    self.assertEqual([os.path.basename(f) for f in blocks],
                                     ['real_me_chooser.f'])
                    manifest = json.loads(read(pjoin(pdir, 'nlo_real_manifest.json')))
                    self.assertEqual(manifest['version'], 4)
                    size = re.search(r'real_amp2\((\d+)\)',
                                     read(pjoin(pdir, 'real_matrix_weights.inc')), re.I)
                    self.assertEqual(int(size.group(1)), max(
                        real['diagram_count'] for real in manifest['real_matrix_elements']))
            with tarfile.open(pjoin(path, 'amcatnlo.tar.gz')) as archive:
                self.assertEqual([member for member in archive.getnames()
                                  if re.search(r'/matrix_[0-9]+\.f$', member)], [])

    def test_fortran_outputs_keep_their_reals(self):
        for name in ('dy_ref', 'tt_ref'):
            for pdir in pdirs(output(name)):
                with self.subTest(output=name, pdir=os.path.basename(pdir)):
                    self.assertTrue(glob.glob(pjoin(pdir, 'matrix_[0-9]*.f')))
                    self.assertFalse(os.path.exists(pjoin(pdir, 'nlo_real_manifest.json')))

    def test_max_n_matched_jets(self):
        """FxFx and the shower read it; for t t~ only the reals give 1."""
        for mg7, ref, value in (('dy_mg7', 'dy_ref', '1'), ('tt_mg7', 'tt_ref', '1'),
                                ('tt_mg7_lowmem', 'tt_ref', '1')):
            with self.subTest(output=mg7):
                self.assertEqual(characteristic(output(ref), 'max_n_matched_jets'), value)
                self.assertEqual(characteristic(output(mg7), 'max_n_matched_jets'), value)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_chooser_compiles_alone(self):
        for name in ('dy_mg7', 'tt_mg7'):
            for pdir in pdirs(output(name)):
                with self.subTest(output=name, pdir=os.path.basename(pdir)):
                    with tempfile.TemporaryDirectory() as tmp:
                        result = subprocess.run(
                            ['gfortran', '-c', '-ffixed-line-length-132',
                             'real_me_chooser.f', '-o', pjoin(tmp, 'chooser.o')],
                            cwd=pdir, capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_model_state_and_signature(self):
        """The model state of an mg7 output is G and GAL: the MadMatrix
        Born libraries and the reals read the other parameters from the
        param card (born_support.worker_record). G changes from point to
        point, GAL does not. There is no Fortran helicity matrix to certify,
        so no helicity signature (its readers, the amplitude cache of a
        Fortran provider and the helicity filter of a Fortran real, are not
        in the output)."""
        for mg7 in ('dy_mg7', 'tt_mg7'):
            with self.subTest(output=mg7):
                layout = glob.glob(pjoin(output(mg7), 'Source', '*',
                                         'model_state_layout.json'))
                self.assertEqual(len(layout), 1, layout)
                manifest = json.loads(read(layout[0]))['manifest']
                self.assertEqual(manifest['used'], ['g', 'gal'])
                self.assertEqual(manifest['fixed'], ['gal'])
                self.assertEqual(manifest['dynamic'], ['g'])
                for readset in manifest['consumer_readsets'].values():
                    for category in ('born', 'correlation', 'extra', 'real'):
                        self.assertEqual(readset[category], ['g', 'gal'], category)
                signature = glob.glob(pjoin(output(mg7), 'Source', '*',
                                            'helicity_signature.json'))
                self.assertEqual(len(signature), 1, signature)
                self.assertEqual(json.loads(read(signature[0])),
                                 dict(mode='exact_compact_state', signature=None))
                for path in glob.glob(pjoin(output(mg7), 'SubProcesses', 'P*',
                                            'born_facades.f')):
                    self.assertNotIn('born_helicity_state_equal', read(path))

    def test_borns_are_read_from_the_cache_directly(self):
        """In an mg7 output sborn and the colour links of sborn_sf read the
        cache entry of their point through the provider's direct routines;
        charge links, helicities and extra counterterms remain requests. A
        Fortran output has requests only."""
        for pdir in pdirs(output('dy_mg7')):
            facades = re.sub(r'\s*\n     [$&]\s*', '',
                             read(pjoin(pdir, 'born_facades.f')).lower())

            def body(name):
                text = facades[facades.index('subroutine %s(' % name):]
                return text[:text.index('\n      end\n')]
            self.assertRegex(body('sborn'), r'call mcb_direct_born_\d+\(p,nfksprocess,state,')
            self.assertNotIn('mc_born_local', body('sborn'))
            links = body('sborn_sf')
            self.assertRegex(links, r'call mcb_direct_link_\d+\(p,nfksprocess,state,m,n,')
            self.assertLess(links.index('if(need_color_links.and..not.need_charge_links)then'),
                            links.index('call mc_born_local(p,request,result)'))
            for name in ('sborn_hel', 'extra_cnt'):
                self.assertIn('call mc_born_local(p,request,result)', body(name))
        for pdir in pdirs(output('dy_ref')):
            for name in ('born.f', 'sborn_sf.f', 'born_support.f'):
                self.assertNotIn('mcb_direct', read(pjoin(pdir, name)).lower())


class TestEWSudakovWrapper(unittest.TestCase):
    """A process without EW Sudakov terms has no Sudakov wrapper (and no
    call of the Fortran Born through it) in an mg7 output."""

    STUB = 'ewsudakov_wrapper_absent.f'

    def test_mg7_has_the_stub(self):
        for pdir in pdirs(output('dy_mg7')):
            self.assertFalse(os.path.exists(pjoin(pdir, 'ewsudakov_wrapper.f')))
            self.assertTrue(os.path.exists(pjoin(pdir, self.STUB)))

    def test_fortran_keeps_the_wrapper(self):
        for pdir in pdirs(output('dy_ref')):
            self.assertTrue(os.path.exists(pjoin(pdir, 'ewsudakov_wrapper.f')))
            self.assertFalse(os.path.exists(pjoin(pdir, self.STUB)))

    def test_mg7_ewsudakov_on_madmatrix(self):
        """With --ewsudakov, the MadMatrix library of the Born has the EW
        Sudakov amplitudes (dev/notes/nlo_madmatrix_ewsudakov_phase3f.md):
        no Fortran one is written, and the wrapper describes them to
        ewsudakov_madmatrix.f."""
        path = output('ewsud_mg7')
        # the merged flavours it was asked with are not supported
        self.assertEqual(characteristic(path, 'nlo_flavor_grouping'), 'False')
        self.assertTrue(pdirs(path))
        for pdir in pdirs(path):
            for pattern in ('ewsudakov_me_*', 'ewsudakov_goldstone_me_*', 'numder_*', 'born.f',
                            self.STUB):
                self.assertEqual(glob.glob(pjoin(pdir, pattern)), [], pattern)
            for name in ('ewsudakov_madmatrix.f', 'ewsudakov_functions.f', 'nlo_born_prefetch.f'):
                self.assertTrue(os.path.exists(pjoin(pdir, name)), name)
            manifest = json.loads(read(pjoin(pdir, 'nlo_born_manifest.json')))
            library, sudakov = manifest['library_process_id'], manifest['ewsudakov']
            # u u~ > t t~: a transverse Born, with the partners d d~ > t t~ and
            # u u~ > b b~ of two charged SU(2) exchanges
            self.assertEqual([base['legs'] for base in sudakov['bases']], [[]])
            self.assertEqual([(entry['type'], entry['base'], entry['legs'], entry['new_pdgs'])
                              for entry in sudakov['interferences']],
                             [('ipm2', 0, [1, 2], [1, -1]), ('ipm2', 0, [3, 4], [5, -5])])
            wrapper = ' '.join(read(pjoin(pdir, 'ewsudakov_wrapper.f')).split()).upper()
            self.assertIn('CALL EWSUDAKOV_MADMATRIX(P,%d,IFLIST,1,BASE_IDS' % manifest['provider'],
                          wrapper.replace(' $ ', ''))
            units = pjoin(path, 'SubProcesses', library, 'EWSudakov')
            self.assertEqual(sorted(os.listdir(units)), ['partner1', 'partner2'])
            # the derivatives come from the dual-number build of the library
            rules = read(pjoin(pdir, 'nlo_real.mk'))
            self.assertIn('NLO_SUDAKOV_DIRS := %s\n' % library, rules)
            self.assertIn('include ../madmatrix_nlo.mk\n', rules)
        self.assertRegex(read(pjoin(path, 'SubProcesses', 'madmatrix_nlo.mk')),
                         r'\$\(NLO_DUAL_TARGETS\): .*\n.*DUAL=1')
        table = read(pjoin(path, 'Source', 'BornSupport', 'mc_born_madmatrix_table.inc'))
        self.assertIn('call describe_sudakov(', table)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_mg7_ewsudakov_wrapper_compiles(self):
        for pdir in pdirs(output('ewsud_mg7')):
            with tempfile.TemporaryDirectory() as tmp:
                result = subprocess.run(['gfortran', '-c', '-Wall', 'ewsudakov_wrapper.f', '-o',
                                         pjoin(tmp, 'wrapper.o')], cwd=pdir,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_stub_compiles_alone(self):
        template = pjoin(os.path.dirname(export_fks.__file__), os.pardir, os.pardir,
                         'Template', 'NLO', 'SubProcesses', self.STUB)
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(['gfortran', '-c', os.path.abspath(template),
                                     '-o', pjoin(tmp, 'stub.o')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            symbols = subprocess.run(['nm', pjoin(tmp, 'stub.o')],
                                     capture_output=True, text=True).stdout.lower()
            for name in ('sudakov_wrapper_', 'sudakov_wrapper_amp_', 'sdk_get_ncomb_',
                         'sdk_get_hels_', 'compensate_identical_factor_'):
                self.assertIn(name, symbols)


class TestOpenMPRules(unittest.TestCase):
    """The rules that compile the Fortran reals, marked in makefile_fks_dir,
    and the benchmark script that rebuilds them with OpenMP. The OpenMP rule of
    the driver objects stays."""

    def make(self, path, openmp):
        """make -n of the chooser, whose rule depends on openmp."""
        subprocesses = pjoin(path, 'SubProcesses')
        # included by the makefile, written by launch; and the modules of
        # Source (not built here), which make -n only needs to exist
        for name in (pjoin(subprocesses, 'analyse_opts'),
                     pjoin(path, 'lib', 'mc_born_types.mod'),
                     pjoin(path, 'lib', 'mc_born_support.mod')):
            if not os.path.exists(name):
                open(name, 'w').close()
        result = subprocess.run(['make', '-n', 'openmp=%s' % openmp, 'real_me_chooser.o'],
                                cwd=pdirs(path)[0], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_mg7_has_neither(self):
        path = output('dy_mg7')
        makefile = read(pjoin(path, 'SubProcesses', 'makefile_fks_dir'))
        self.assertIn('OPENMP_RECURSIVE_OBJS = driver_vec.o real_me_chooser.o '
                      '$(filter born.o,$(BORN_OBJECTS))\n', makefile)
        self.assertNotIn('matrix_', makefile.split('ifeq ($(openmp),true)')[1].split('endif')[0])
        self.assertNotIn('REAL_ME_OBJS', makefile)
        self.assertNotIn('Fortran real matrix elements', makefile)
        self.assertFalse(os.path.exists(pjoin(path, 'Utilities', 'build_openmp_benchmark.sh')))
        self.assertIn('-frecursive', self.make(path, 'true'))
        self.assertNotIn('-frecursive', self.make(path, 'false'))

    def test_fortran_keeps_both(self):
        path = output('dy_ref')
        makefile = read(pjoin(path, 'SubProcesses', 'makefile_fks_dir'))
        for marker in export_fks.FORTRAN_REAL_MARKERS:
            self.assertEqual(makefile.count(marker), 2)
        self.assertIn('REAL_ME_OBJS', makefile)
        self.assertTrue(os.path.exists(pjoin(path, 'Utilities', 'build_openmp_benchmark.sh')))
        self.assertIn('-frecursive', self.make(path, 'true'))

    def test_unmarked_makefile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(pjoin(tmp, 'SubProcesses'))
            begin, end = export_fks.FORTRAN_REAL_MARKERS
            for text in ('all:\n', '%s\nX = 1\n' % begin,
                         '%s\n%s\nX = 1\n%s\n' % (begin, begin, end)):
                with open(pjoin(tmp, 'SubProcesses', 'makefile_fks_dir'), 'w') as stream:
                    stream.write(text)
                self.assertRaises(export_fks.MadGraph5Error,
                                  export_fks.remove_fortran_real_rules, tmp)


class TestChannelNumbering(unittest.TestCase):
    """The diagram weights of the multi-channel come from MadMatrix in an
    mg7 output: generation stops when its numbering cannot serve the
    Fortran channels (export_fks.check_real_channel_numbering)."""

    def setUp(self):
        pdir = pdirs(output('dy_mg7'))[0]
        self.manifest = json.loads(read(pjoin(pdir, 'nlo_real_manifest.json')))

    def test_manifest_keys(self):
        for real in self.manifest['real_matrix_elements']:
            self.assertGreater(real['diagram_count'], 0)
            self.assertTrue(real['channel_diagrams'])
            self.assertTrue(set(real['channel_diagrams']) <=
                            set(range(1, real['diagram_count'] + 1)))

    def check(self, manifest, reals, message):
        with self.assertRaisesRegex(InvalidCmd, message) as context:
            export_fks.check_real_channel_numbering('P0_test', manifest, reals)
        self.assertIn('--me_exporter=fortran', str(context.exception))
        self.assertIn('P0_test', str(context.exception))

    def test_crafted_manifests(self):
        manifest = {'real_matrix_elements': [
            {'id': 1, 'library_process_id': 'PMM_B1_R1', 'diagram_count': 3,
             'channel_diagrams': [1, 2, 3]}]}
        good = [{'process': 'u u~ > e+ e- g', 'numbers': [1, 2, 3], 'channels': [1, 3],
                 'amplitudes': {1: 1, 2: 1, 3: 1}}]
        export_fks.check_real_channel_numbering('P0_test', manifest, good)
        wrong = json.loads(json.dumps(manifest))
        wrong['real_matrix_elements'][0]['diagram_count'] = 4
        self.check(wrong, good, 'diagram')
        self.check(manifest, [dict(good[0], numbers=[1, 3, 2])], 'number')
        missing = json.loads(json.dumps(manifest))
        missing['real_matrix_elements'][0]['channel_diagrams'] = [1, 2]
        self.check(missing, good, 'channel')
        self.check(manifest, [dict(good[0], amplitudes={1: 1, 2: 1, 3: 2})], 'amplitude')
        # a diagram with two amplitudes that is no channel does not matter
        export_fks.check_real_channel_numbering(
            'P0_test', manifest, [dict(good[0], amplitudes={1: 1, 2: 2, 3: 1})])


class TestPhysicalG(unittest.TestCase):
    """The MadMatrix NLO libraries are evaluated at unit G and rescaled by
    g**QCD, unless that is not their value: a matrix element with a coupling
    whose power of G is not its QCD order (born_support.scales_as_qcd) takes
    the physical G, its Born in mc_born_madmatrix, its reals in
    nlo_real_bridge.cc (review of the Born part,
    dev/notes/nlo_mg7_fortran_free_phase3e.md)."""

    @staticmethod
    def libraries(path):
        borns, reals, configs = [], [], []
        for pdir in pdirs(path):
            born = pjoin(pdir, 'nlo_born_manifest.json')
            if os.path.exists(born):
                manifest = json.loads(read(born))
                borns.append(manifest['physical_g'])
                borns += [x['physical_g'] for x in manifest['extra_counterterms']]
            real = pjoin(pdir, 'nlo_real_manifest.json')
            if os.path.exists(real):
                reals += [r['physical_g'] for r in
                          json.loads(read(real))['real_matrix_elements']]
                configs += re.findall(r'\{"PMM_B\d+_R\d+", "\w+", \d+, \d+, "[^"]*", (\d), 0x\w+\},',
                                      read(pjoin(pdir, 'nlo_real_bridge_config.h')))
        return borns, reals, configs

    def test_sm_at_unit_g(self):
        borns, reals, configs = self.libraries(output('dy_mg7'))
        self.assertTrue(borns and reals)
        self.assertFalse(any(borns) or any(reals))
        self.assertEqual(set(configs), {'0'})
        self.assertNotIn('.true.)', read(pjoin(output('dy_mg7'), 'Source', 'BornSupport',
                                                'mc_born_madmatrix_table.inc')))

    @unittest.skipUnless(local_model('heft'), 'requires the heft model')
    def test_heft_at_physical_g(self):
        path = output('heft_mg7')
        borns, reals, configs = self.libraries(path)
        self.assertTrue(borns and reals)
        self.assertTrue(all(borns) and all(reals))
        self.assertEqual(set(configs), {'1'})
        support = pjoin(path, 'Source', 'BornSupport')
        self.assertIn('[integer::], .true.)', read(pjoin(support, 'mc_born_madmatrix_table.inc')))
        adapters = ''.join(read(f) for f in glob.glob(pjoin(support, 'p*', 'adapter.f')))
        self.assertIn('state%configuration_epoch,mm_gs,0d0)', adapters)
        self.assertIn('mm_w(mm_i)=mm_e**mm_qed(mm_i)', adapters)
        self.assertNotIn('mm_gs**mm_qcd', adapters)


class TestCompiledCard(unittest.TestCase):
    """The MadMatrix libraries of an mg7 output read the card that the Fortran
    compiles: treatcards writes it next to param_card.inc."""

    card = ('BLOCK MASS\n  6 1.7312345678901234e+02 # mt\n  23 9.1188e+01 # mz\n'
            'BLOCK TADPOLE Q= 1.2345678901234567e+03\n  1 0.0 # ntadpole\n'
            'DECAY 6 1.4915123456789012 # wt\nDECAY 23 2.4414041234567891 # wz\n')

    def treatcards(self, zero, **options):
        """(the text of param_card.inc, the compiled card or None)"""
        path = tempfile.mkdtemp(prefix='compiled_card_')
        self.addCleanup(shutil.rmtree, path)
        ufo = pjoin(path, 'bin', 'internal', 'ufomodel')
        for directory in (ufo, pjoin(path, 'Cards'), pjoin(path, 'Source', 'MODEL')):
            os.makedirs(directory)
        for name in (pjoin(ufo, 'param_card.dat'), pjoin(path, 'Cards', 'param_card.dat')):
            with open(name, 'w') as stream:
                stream.write(self.card)
        with open(pjoin(path, 'Cards', 'ident_card.dat'), 'w') as stream:
            stream.write('mass 6 mdl_MT\nmass 23 mdl_MZ\ntadpole 1 mdl_ntadpole\n'
                         'decay 6 mdl_WT\ndecay 23 mdl_WZ\n')
        command = common_run_interface.CommonRunCmd.__new__(common_run_interface.CommonRunCmd)
        command.me_dir = path
        command.run_card = None
        command.stop_for_runweb = True  # for its __del__
        command.cluster = mock.Mock()
        command.proc_characteristics = {}

        def zero_nlo_widths(card, *args):
            for pid in zero:
                card['decay'].get((pid,)).value = 0
        with mock.patch.object(common_run_interface, 'zero_nlo_widths', zero_nlo_widths), \
                mock.patch.object(common_run_interface, 'import_internal_ufo'), \
                mock.patch.object(command, 'get_pid_final_initial_states', create=True):
            command.do_treatcards('param', **options)
        compiled, linked = [pjoin(path, 'Source', 'param_card_%s.dat' % name)
                            for name in ('compiled', 'linked')]
        self.assertEqual(os.path.exists(compiled), os.path.exists(linked))
        if os.path.exists(compiled):
            self.assertEqual(read(compiled), read(linked))
        return (read(pjoin(path, 'Source', 'param_card.inc')),
                check_param_card.ParamCard(compiled) if os.path.exists(compiled) else None)

    def test_same_values_as_the_fortran(self):
        for zero in ((), (6,), (6, 23)):
            with self.subTest(zero=zero):
                text, card = self.treatcards(zero, amcatnlo=True)
                values = {name.lower(): float(value.lower().replace('d', 'e'))
                          for name, value in re.findall(r'(?im)^\s*(mdl_\w+)\s*=\s*(\S+)', text)}
                self.assertEqual(len(values), 5)
                for name, block, pid in (('mt', 'mass', 6), ('mz', 'mass', 23),
                                         ('ntadpole', 'tadpole', 1),
                                         ('wt', 'decay', 6), ('wz', 'decay', 23)):
                    # to the last digit
                    self.assertEqual(card[block].get((pid,)).value, values['mdl_' + name])
                self.assertEqual(card['tadpole'].scale, 1.2345678901234567e+03)
                for pid in (6, 23):
                    self.assertEqual(card['decay'].get((pid,)).value == 0, pid in zero)

    def test_only_nlo_runs_write_it(self):
        self.assertIsNone(self.treatcards((), amcatnlo=False)[1])

    def test_every_reader_takes_it(self):
        template = pjoin(MG5DIR, 'Template', 'NLO')
        for path in (pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                           'nlo_real_bridge.cc'),
                     pjoin(template, 'Source', 'BornSupport', 'mc_born_madmatrix.f90'),
                     pjoin(template, 'SubProcesses', 'me_journal.f90')):
            with self.subTest(path=path):
                text = read(path)
                self.assertIn('/Source/param_card_compiled.dat', text)
                self.assertNotRegex(text, r'\.\./Cards/param_card\.dat')


class TestCompiledCardOfEachExecutable(unittest.TestCase):
    """--nocompile gives the MadMatrix libraries the card that the executables
    it reuses were compiled with. The other mode shares the file they read, and
    may have been compiled with another card in between."""

    p_dirs = ['P0_dxd_epem', 'P0_uxu_epem']

    def output(self, mg7):
        """An output: only the files that compile() looks for."""
        path = tempfile.mkdtemp(prefix='card_of_executable_')
        self.addCleanup(shutil.rmtree, path)
        names = ['lib/' + name for name in ('libdhelas.a', 'libgeneric.a', 'libmodel.a',
                                            'libpdf.a', 'libcts.a', 'mpmodule.mod')]
        for p_dir in self.p_dirs:
            names += ['SubProcesses/%s/%s' % (p_dir, name) for name in
                      ['madevent_mintFO', 'madevent_mintMC'] + ['nlo_real_offload.mk'] * mg7]
        for name in names + ['Events/', 'Source/']:
            os.makedirs(os.path.dirname(pjoin(path, name)), exist_ok=True)
            if not name.endswith('/'):
                open(pjoin(path, name), 'w').close()
        with open(pjoin(path, 'SubProcesses', 'subproc.mg'), 'w') as stream:
            stream.write('\n'.join(self.p_dirs) + '\n')
        return path

    def treatcards(self, path, card):
        for name in ('param_card_compiled.dat', 'param_card_linked.dat'):
            with open(pjoin(path, 'Source', name), 'w') as stream:
                stream.write(card)

    def link(self, path, exe, p_dirs=p_dirs):
        """The makefile of a P* directory makes exe, but for the link itself."""
        text = read(pjoin(MG5DIR, 'Template', 'NLO', 'SubProcesses', 'makefile_fks_dir'))
        variable = re.search(r'^KEEP_CARD = .*\\\n.*\n', text, re.M).group(0)
        recipe = re.search(r'^%s: .*\n((?:\t.*\n)+)' % exe, text, re.M).group(1)
        recipe = ''.join(line for line in recipe.splitlines(True)
                         if not re.match(r'\t(\$\(FC\)|rm|strip) ', line))
        with open(pjoin(path, 'link.mk'), 'w') as stream:
            stream.write('%s\n.PHONY: %s\n%s:\n%s' % (variable, exe, exe, recipe))
        for p_dir in p_dirs:
            subprocess.check_call(['make', '-s', '-f', pjoin(path, 'link.mk'), exe],
                                  cwd=pjoin(path, 'SubProcesses', p_dir))

    @staticmethod
    def read_marker(path, p_dir):
        """What --nocompile would read for the channels of madevent_mintFO"""
        name = pjoin(path, 'SubProcesses', p_dir, 'madevent_mintFO.real_channels_x0.dat')
        return read(name) if os.path.exists(name) else None

    def compile(self, path, mode, card, fail=False, **options):
        """Run compile() with card as the param_card, and return the card that
        the libraries read afterwards. If it fails, only the first P* directory
        is compiled. events: what is compiled and tested, in order."""
        test = self
        events, self.markers = [], []
        self.events = events

        class Command(amcatnlo_run_interface.aMCatNLOCmd):
            nothing = lambda self, *args, **opts: None
            __init__ = __del__ = nothing
            get_characteristics = check_shower_compatibility = update_status = nothing
            check_real_backend = update_make_opts = write_test_input = check_tests = nothing
            set_pdf_environment = nothing
            nlo_real_backend = nlo_born_backend = lambda self: 'scalar'

            def do_treatcards(self, line, **opts):
                test.treatcards(path, card)

        class RunCard(dict):
            check_validity = Command.nothing

        class Cluster(object):
            __init__ = remove = Command.nothing

            wait = Command.nothing

            def submit(self, prog, argument):
                events.append('test ' + argument[1])

        def build_output(me_dir, targets, nb_core, P_DIRS, EXECUTABLES):
            for p_dir in P_DIRS[:1] if fail else P_DIRS:
                events.append('compile ' + p_dir)
                test.markers.append(test.read_marker(path, p_dir))
                for exe in EXECUTABLES:
                    if exe.startswith('madevent_mint'):
                        test.link(path, exe, [p_dir])
            if fail:
                raise amcatnlo_run_interface.MadGraph5Error('a compilation that fails')

        command = Command()
        command.me_dir, command.run_name, command.run_tag = path, 'run_01', 'tag_1'
        command.banner = mock.Mock(**{'get_detail.return_value': 1})
        command.analyse_card = mock.Mock()
        command.proc_characteristics = {'has_loops': False}
        command.options, command.nb_core = {'run_mode': 2}, 1
        command.run_card = RunCard({
            'pdlabel': 'nn23nlo', 'lpp1': 1, 'lpp2': 1, 'pineappl': False,
            'vector_size': 1, 'nlo_gen_vector_size': 0, 'nlo_real_backend': 'auto',
            'hel_recycling_real': False, 'hel_recycling_born': False})
        with mock.patch.object(amcatnlo_run_interface.cluster, 'MultiCore', Cluster), \
                mock.patch.object(amcatnlo_run_interface.misc, 'compile'), \
                mock.patch.object(amcatnlo_run_interface, 'build_output', build_output):
            command.compile(mode, dict({'nocompile': False, 'reweightonly': False}, **options))
        return read(pjoin(path, 'Source', 'param_card_compiled.dat'))

    def test_launches_write_the_recycled_libraries(self):
        """hel_recycling_real and hel_recycling_born: the libraries are written
        once the card is, before anything is compiled, and --nocompile checks
        them. A standalone launch writes them too."""
        from madgraph.interface.launch_ext_program import FKSSALauncher
        path = self.output(mg7=True)
        os.makedirs(pjoin(path, 'SubProcesses', 'PMM_B1_R1'))
        calls = []

        def update(me_dir, *args, **opts):
            calls.append((read(pjoin(me_dir, 'Source', 'param_card_compiled.dat')),
                          list(self.events)))

        with mock.patch.object(amcatnlo_run_interface, 'update_hel_recycling', side_effect=update):
            self.compile(path, 'NLO', 'card 1')
        self.assertEqual(calls, [('card 1', [])])

        with open(pjoin(path, 'SubProcesses', 'PMM_B1_R1', 'HelRecyclingFilter.json'), 'w') as stream:
            stream.write('{"cards": ["x"], "recycled": true}')
        with self.assertRaisesRegex(amcatnlo_run_interface.aMCatNLOError, 'hel_recycling_real'):
            self.compile(path, 'NLO', 'card 1', nocompile=True)

        launcher = FKSSALauncher.__new__(FKSSALauncher)
        launcher.running_dir = path
        with mock.patch.object(FKSSALauncher, '_set_hel_recycling') as recycling, \
                mock.patch.object(FKSSALauncher, '_set_nlo_real_backend'), \
                mock.patch('madgraph.interface.launch_ext_program.misc.compile'):
            with self.assertRaisesRegex(Exception, 'No FKS standalone'):
                launcher.launch_program()
        recycling.assert_called_once()

    def test_card_of_the_reused_executables(self):
        path = self.output(mg7=True)
        self.assertEqual(self.compile(path, 'NLO', 'card 1'), 'card 1')
        self.assertEqual(self.compile(path, 'aMC@NLO', 'card 2'), 'card 2')
        # whatever the param_card is now
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 1')
        self.assertEqual(self.compile(path, 'aMC@NLO', 'card 3', nocompile=True), 'card 2')
        # new events from the grids of madevent_mintMC reuse it too
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 1')
        self.assertEqual(self.compile(path, 'aMC@NLO', 'card 3', only_generation=True), 'card 2')
        # does not rebuild madevent_mintMC
        self.assertEqual(self.compile(path, 'aMC@NLO', 'card 3', reweightonly=True), 'card 3')
        self.assertEqual(self.compile(path, 'aMC@NLO', 'card 3', nocompile=True), 'card 2')

    def test_directories_are_tested_once_everything_is_built(self):
        """The programs of a P* directory load libraries that another one
        lists too: none runs before all of them are there."""
        path = self.output(mg7=True)
        self.compile(path, 'NLO', 'card 1')
        self.assertEqual(self.events, [event + p_dir for event in ('compile ', 'test ')
                                       for p_dir in self.p_dirs])

    def test_channels_of_a_failed_rebuild(self):
        """The setting that the channels are compiled for is taken away before
        the compilation, and not put back if it fails."""
        path = self.output(mg7=True)
        p_dir = pjoin(path, 'SubProcesses', self.p_dirs[0])
        for name in ('real_channels.inc', 'madevent_mintFO.real_channels_x0.dat'):
            with open(pjoin(p_dir, name), 'w') as stream:
                stream.write('0.1')
        self.assertRaises(amcatnlo_run_interface.aMCatNLOError, self.compile,
                          path, 'NLO', 'card 1', fail=True)
        self.assertEqual(self.markers, ['compilation incomplete\n'])
        self.assertEqual(self.read_marker(path, self.p_dirs[0]), 'compilation incomplete\n')

    def test_executables_made_by_hand(self):
        """They have the card of the last treatcards, whatever the executables
        before them had, and whatever card --nocompile has put back."""
        path = self.output(mg7=True)
        self.compile(path, 'NLO', 'card 1')
        self.treatcards(path, 'card 2')
        self.link(path, 'madevent_mintFO')
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 2')
        self.compile(path, 'aMC@NLO', 'card 4')
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 2')
        # card 4 is that of the libraries it is linked with
        self.link(path, 'madevent_mintFO')
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 4')
        self.treatcards(path, 'card 5')
        self.link(path, 'madevent_mintFO', self.p_dirs[:1])
        self.assertRaisesRegex(InvalidCmd, 'without --nocompile', self.compile,
                               path, 'NLO', 'card 5', nocompile=True)
        self.link(path, 'madevent_mintFO', self.p_dirs[1:])
        self.assertEqual(self.compile(path, 'NLO', 'card 3', nocompile=True), 'card 5')

    def test_failed_rebuild(self):
        """It may leave executables of both cards, which are not reused, also if
        only the run_card is another one: every executable has it compiled in."""
        for mg7, card in ((True, 'card 3'), (True, 'card 1'), (False, 'card 3')):
            with self.subTest(mg7=mg7, card=card):
                path = self.output(mg7)
                self.compile(path, 'NLO', 'card 1')
                self.compile(path, 'aMC@NLO', 'card 2')
                self.assertRaises(amcatnlo_run_interface.aMCatNLOError, self.compile,
                                  path, 'NLO', card, fail=True)
                self.assertRaisesRegex(InvalidCmd, 'not all rebuilt by the last compilation',
                                       self.compile, path, 'NLO', 'card 1', nocompile=True)
                self.assertEqual(self.compile(path, 'aMC@NLO', 'card 3', nocompile=True),
                                 'card 2')
                self.assertEqual(self.compile(path, 'NLO', 'card 4'), 'card 4')
                self.assertEqual(self.compile(path, 'NLO', 'card 5', nocompile=True), 'card 4')


class TestInfoHtml(unittest.TestCase):
    """info.html lists the reals of an mg7 output as of a Fortran one."""

    @staticmethod
    def rows(path):
        text = read(pjoin(path, 'HTML', 'info.html'))
        return re.findall(r'<TD>\s*(real)\s*</TD>\s*<TD>\s*(\d+)\s*</TD>\s*<TD>\s*(\d+)\s*</TD>',
                          text)

    def test_same_real_rows(self):
        for mg7, ref in (('dy_mg7', 'dy_ref'), ('tt_mg7', 'tt_ref')):
            with self.subTest(output=mg7):
                rows, reference = self.rows(output(mg7)), self.rows(output(ref))
                self.assertTrue(reference)
                # the Fortran rows follow the order of os.listdir
                self.assertEqual(sorted(row[:2] for row in rows),
                                 sorted(row[:2] for row in reference))
                self.assertTrue(all(int(row[2]) > 0 for row in rows), rows)


if __name__ == '__main__':
    unittest.main()
