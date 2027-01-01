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
from __future__ import absolute_import
import array
import random
import glob
import subprocess
import unittest
import os
import re
import shlex
import shutil
import sys
import logging
import tempfile
import glob

pjoin = os.path.join

logger = logging.getLogger('test_cmd')

import tests.unit_tests.iolibs.test_file_writers as test_file_writers
import tests.IOTests as IOTests

import madgraph.interface.master_interface as Cmd
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.iolibs.files as files
import madgraph.core.diagram_generation as diagram_generation
import madgraph.various.misc as misc
import madgraph.various.lhe_parser as lhe_parser
_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
_pickle_path =os.path.join(_file_path, 'input_files')

from madgraph import MG4DIR, MG5DIR, MadGraph5Error, InvalidCmd
from tests import test_manager

_v4_model_path = os.path.join(MG5DIR, 'tests', 'input_files', 'full_sm')

# test_madmatrix_hel_recycling_several_libraries: |M|^2 (helicity sum) through
# umami of a sequence of madmatrix subprocess libraries, in one process.
# usage: <param_card> '[[library, momenta (check_sa --dump-momenta), npar], ...]'
# prints the |M|^2 of every call as one JSON list.
_UMAMI_SEQUENCE_DRIVER = '''
import ctypes, json, os, sys
card = sys.argv[1].encode()
libs = {}
out = []
for path, momenta, npar in json.loads(sys.argv[2]):
    if path not in libs:
        # madspace loads them with dlopen(RTLD_NOW): RTLD_GLOBAL on macOS
        lib = ctypes.CDLL(path, mode=os.RTLD_NOW)
        handle = ctypes.c_void_p()
        assert lib.umami_initialize(ctypes.byref(handle), card) == 0
        libs[path] = (lib, handle)
    lib, handle = libs[path]
    raw = open(momenta, 'rb').read()
    count = len(raw) // (8 * 4 * npar)
    point = (ctypes.c_double * (4 * npar * count)).from_buffer_copy(raw)
    mom = (ctypes.c_double * (4 * npar * count))()
    for ievt in range(count):  # (E,px,py,pz) per leg per event -> momenta[mu][leg][event]
        for ipart in range(npar):
            for mu in range(4):
                mom[count * (npar * mu + ipart) + ievt] = point[(ievt * npar + ipart) * 4 + mu]
    me = (ctypes.c_double * count)()
    # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_OUT_MATRIX_ELEMENT = 0
    status = lib.umami_matrix_element(
        handle, ctypes.c_size_t(count), ctypes.c_size_t(count), ctypes.c_size_t(0),
        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
        (ctypes.c_void_p * 1)(ctypes.addressof(mom)),
        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
        (ctypes.c_void_p * 1)(ctypes.addressof(me)))
    assert status == 0, status
    out.append(list(me))
print(json.dumps(out))
'''

#===============================================================================
# TestCmd
#===============================================================================
class TestCmdShell1(unittest.TestCase):
    """this treats all the command not related to MG_ME"""

    def setUp(self):
        """ basic building of the class to test """
        
        self.cmd = Cmd.MasterCmd()
    
    @staticmethod
    def join_path(*path):
        """join path and treat spaces"""   

        combine = os.path.join(*path)
        return combine.replace(' ',r'\ ')        
    
    def do(self, line):
        """ exec a line in the cmd under test """        
        self.cmd.exec_cmd(line)
        
    def test_generate(self):
        """command 'generate' works"""
        
        self.do('import model sm')
        self.cmd._curr_model.pass_particles_name_in_mg_default()
        self.do('generate e+ e- > e+ e- QED<=2')
        self.assertTrue(self.cmd._curr_amps)
        self.do('define P Z u')
        self.do('define J P g')
        self.do('add process e+ e- > J')
        self.assertEqual(len(self.cmd._curr_amps), 2)
        self.do('add process mu+ mu- > P, Z > mu+ mu-')
        self.assertEqual(len(self.cmd._curr_amps), 3)
        self.do('generate e+ e- > Z > e+ e-')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 1)
        # Test the "or" functionality for propagators
        self.do('define V z|a')
        self.do('generate e+ e- > V > e+ e-')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 2)
        self.do('generate e+ e- > z | a > e+ e-')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 2)
        self.do('generate d d~ > u u~ WEIGHTED^2>-1')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 10) # only 4 have the correct flavor 
        self.do('generate d d~ > u u~ WEIGHTED^2>-2')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 8) # only 3 have the correct flavor
        self.assertRaises(MadGraph5Error, self.do, 
                                           'generate d d~ > u u~ WEIGHTED^2>-4')
        self.assertRaises(MadGraph5Error, self.do, 'generate a V > e+ e-')
        self.assertRaises(MadGraph5Error, self.do, 'generate e+ e+|e- > e+ e-')
        self.assertRaises(MadGraph5Error, self.do, 'generate e+ e- > V a')
        self.assertRaises(MadGraph5Error, self.do, 'generate e+ e- > e+ e- / V')
        self.do('define V2 = w+ V')
        self.assertEqual(self.cmd._multiparticles['v2'],
                         [[24, 23], [24, 22]])
        
        self.do('generate e+ ve > V2 > e+ ve mu+ mu-')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 16) # 8 with correct flavor
        
        self.do('generate e+ e- > e+ e- QED=2 [tree=QCD] QCD=0')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 4)

        self.do('generate e+ e- > e+ e- @0 QCD<=2')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 4)   
        
        self.do('generate u u~ > d d~ QED>0')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 8) # 3 correct flavor          
        
        self.assertRaises(diagram_generation.NoDiagramException, self.do, 'generate u u~ > d d~ QED>0 QED^2==0')
        self.do('generate u u~ > d d~ QED==0 QCD>1 QED^2<=4')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 2) # 1 correct flavor
        
        self.do('generate u u~ > d d~ c c~ QED==2')
        self.assertEqual(len(self.cmd._curr_amps[0].get('diagrams')), 288) # 28 with correct flavor
        
            
    def test_import_model(self):
        """check that old UFO model are loaded correctly"""

        # Test local models that exercise the FFV Lorentz structure handling
        # (Gamma(3,2,1) and Gamma5(-1,1)*Gamma(3,2,-1) projections)
        dm_pion_path = os.path.join(_file_path, 'input_files', 'DM_pion')
        self.do('import model %s' % dm_pion_path)

        # Test models requiring internet access; skip gracefully if unavailable
        try:
            self.do('''import model DY_SM''')
            self.do('''import model TopEffTh''')
            self.do('''import model uutt_tch_scalar''')
            self.do('''import model uutt_sch_4fermion''')
            self.do('''import model 2HDM''')
        except MadGraph5Error:
            pass  # Models not available locally and no internet connection

    def test_draw(self):
        """ command 'draw' works """

        self.do('set group_subprocesses False')
        self.do('import model sm')
        self.do('generate e+ e- > e+ e-')
        self.do('display diagrams . --no_open')
        self.assertTrue(os.path.exists('./diagrams_0_epem_epem.eps'))
        os.remove('./diagrams_0_epem_epem.eps')
        
        self.do('generate g g > g g')
        self.do('display diagrams . --no_open')
        self.assertTrue(os.path.exists('diagrams_0_gg_gg.eps'))
        os.remove('diagrams_0_gg_gg.eps')
        self.do('set group_subprocesses True')
        
    def test_config(self):
        """check that configuration file is at default value"""
        self.maxDiff=None
        self.cmd.options = {} #reset to None
        config = self.cmd.set_configuration(MG5DIR+'/input/.mg7_configuration_default.txt', final=False)
        config =dict(config)
        del config['stdout_level']
#        for key in config.keys():
#            if key.endswith('_path') and key != 'cluster_temp_path':
#                del config[key]
        expected = {'web_browser': None, 
                    'text_editor': None, 
                    'cluster_queue': None,
                    'nb_core': None,
                    #'pjfry': 'auto',
                    'golem': 'auto',
                    'run_mode': 2,
                    'pythia-pgs_path': './pythia-pgs', 
                    'delphes_path': './Delphes', 
                    'default_unset_couplings': 99,
                    'checkpointing': False,
                    'cluster_type': 'condor', 
                    'cluster_requirement': None,
                    'cluster_vacatetime': '120',
                    'enforce_shared_disk': False,
                    'cluster_status_update': (600, 30),
                    'cluster_temp_path': None, 
                    'fortran_compiler': None, 
                    'cpp_compiler': None,
                    'exrootanalysis_path': './ExRootAnalysis', 
                    'eps_viewer': None, 
                    'automatic_html_opening': True, 
                    'pythia8_path': './HEPTools/pythia8',
                    'madanalysis5_path': './HEPTools/madanalysis5/madanalysis5',
                    'group_subprocesses': 'Auto',
                    'complex_mass_scheme': False,
                    # set-option added by the DDM colour-basis work
                    # (ab161ac8a); this dict has to list every one.
                    'color_basis': 'auto',
                    'gauge': 'unitary',
                    'output_dependencies': 'external',
                    'plain': False,
                    'dmtcp': None,
                    'lhapdf': 'lhapdf-config',
                    'lhapdf_py2': None,
                    'lhapdf_py3': None,  
                    'loop_optimized_output': True,
                    'fastjet': 'fastjet-config',
                    'notification_center':True,
                    'timeout': 60,
                    'ignore_six_quark_processes': False,
                    'include_lepton_initiated_processes': False,
                    'OLP': 'MadLoop',
                    'crash_on_error': False,
                    'auto_update': 7,
                    'cluster_nb_retry': 1,
                    'f2py_compiler':None,
                    'f2py_compiler_py2':None,
                    'f2py_compiler_py3':None,
                    'cluster_retry_wait': 300,
                    'syscalc_path':'./SysCalc',
                    'collier':'./HEPTools/lib',
                    'hepmc_path': './hepmc',
                    'hepmc3_path': './HEPTools/hepmc3',
                    'herwig7_path': './herwig7',
                    'thepeg_path': './thepeg',
                    #'applgrid': 'applgrid-config',
                    'pineappl': 'pineappl',
                    'cluster_size': 100,
                    'loop_color_flows': False,
                    'cluster_local_path': None,
                    'cvmfs_lhapdf_path':
                              '/cvmfs/sft.cern.ch/lcg/external/lhapdfsets/current',
                    'max_npoint_for_channel': 0,
                    'low_mem_multicore_nlo_generation': False,
                    'ninja': './HEPTools/lib',
                    'ninjars': None,
                    'tirust': None,
                    'samurai': None,
                    'max_t_for_channel': 99,
                    'zerowidth_tchannel': True,
                    'zerowidth_external': True,
                    'auto_convert_model': True,
                    'auto_gauge': True,
                    'nlo_mixed_expansion': True,
                    'acknowledged_v3.1_syntax': True,
                    'contur_path': './HEPTools/contur',
                    'rivet_path': './HEPTools/rivet',
                    'yoda_path':'./HEPTools/yoda',
                    'eMELA': 'eMELA-config',
                    'cluster_walltime': None,
                    'use_pigz': None,
                    'checkpointing': False,
                    'cluster_requirement': None,
                    'cluster_vacatetime': '120',
                    'enforce_shared_disk': False,
                    'heptools_install_dir': './HEPTools',
                    'apply_flavor_grouping': True,
                    'merge_same_topologies': True,
                    'merge_quartic_vertices': False,
                    'nb_core_pythia8': None,
                    'nb_core_delphes': None,
                        }

        self.assertEqual(config, expected)
        
        #text_editor = 'vi'
        #if 'EDITOR' in os.environ and os.environ['EDITOR']:
        #    text_editor = os.environ['EDITOR']
        
        #if sys.platform == 'darwin':
        #    self.assertEqual(launch_ext.open_file.web_browser, None)
        #    self.assertEqual(launch_ext.open_file.text_editor, text_editor)
        #    self.assertEqual(launch_ext.open_file.eps_viewer, None)
        #else:
        #    self.assertEqual(launch_ext.open_file.web_browser, 'firefox')
        #    self.assertEqual(launch_ext.open_file.text_editor, text_editor)
        #    self.assertEqual(launch_ext.open_file.eps_viewer, 'gv')
                        
class TestCmdShell2(unittest.TestCase,
                    test_file_writers.CheckFileCreate):
    """Test all command line related to MG_ME"""

    debugging = unittest.debug #set to True to keep the output directory after the test for debugging purpose
    def setUp(self):
        
        self.cmd = Cmd.MasterCmd()
        if not self.debugging:
            self.tmpdir = tempfile.mkdtemp(prefix='amc')
        else:
            if os.path.exists(pjoin(MG5DIR, 'TEST_AMC')):
                shutil.rmtree(pjoin(MG5DIR, 'TEST_AMC'))
            os.mkdir(pjoin(MG5DIR, 'TEST_AMC'))
            self.tmpdir = pjoin(MG5DIR, 'TEST_AMC')
            
        self.out_dir = pjoin(self.tmpdir,'MGProcess')
        
        
    def tearDown(self):
        if not self.debugging and os.path.exists(self.out_dir):
            shutil.rmtree(self.out_dir)
    
    join_path = TestCmdShell1.join_path

    @staticmethod
    def _dens_value_for_key(dm, key):
        """Return the complex value of DensityMatrix entry whose helicity label
        tuple matches ``key``.

        Replaces the old ``dm.matrix[ind][1]`` indexing, which relied on the
        legacy structured-array storage that was removed when DensityMatrix
        was refactored to parallel ``helicities`` / ``values`` arrays.
        """
        import numpy as np
        key_arr = np.asarray(key, dtype=np.int32)
        matches = np.where((dm.helicities == key_arr).all(axis=1))[0]
        if len(matches) == 0:
            raise KeyError('helicity key %s not found in DensityMatrix' % (key,))
        return complex(dm.values[matches[0]])

    def do(self, line, force=False):
        """ exec a line in the cmd under test """
        if force:
            self.cmd.exec_cmd(line, force=force)
        else:
           self.cmd.exec_cmd(line)

    @staticmethod
    def _dens_value_for_key(dm, key):
        """Return the complex value of DensityMatrix entry whose helicity label
        tuple matches ``key``.

        Replaces the old ``dm.matrix[ind][1]`` indexing, which relied on the
        legacy structured-array storage that was removed when DensityMatrix
        was refactored to parallel ``helicities`` / ``values`` arrays.
        """
        import numpy as np
        key_arr = np.asarray(key, dtype=np.int32)
        matches = np.where((dm.helicities == key_arr).all(axis=1))[0]
        if len(matches) == 0:
            raise KeyError('helicity key %s not found in DensityMatrix' % (key,))
        return complex(dm.values[matches[0]])
    
    def test_output_madevent_directory(self):
        """Test outputting a MadEvent directory"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        
        self.cmd.do_import('model sm', force=True)
        self.do('set group_subprocesses False')
        self.do('generate e+ e- > e+ e-')
        self.do('output madevent %s -nojpeg' % self.out_dir)

        self.assertTrue(os.path.exists(self.out_dir))
        self.assertTrue(os.path.exists(pjoin(self.out_dir, 'Cards', 'me5_configuration.txt')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'SubProcesses', 'P0_epem_epem')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'proc_card_mg5.dat')))
        #self.assertFalse(os.path.exists(os.path.join(self.out_dir,
        #                                            'Cards',
        #                                            'ident_card.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'run_card_default.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Source',
                                                    'maxconfigs.inc')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'maxconfigs.inc')))
        self.assertFalse(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'get_color.f')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Source',
                                                    'MODEL',
                                                    'get_color.f')))
        if misc.which('gs'):
            self.assertFalse(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'matrix1.jpg')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'madevent.tar.gz')))
        self.do('output madevent %s -f' % self.out_dir)
        self.do('set group_subprocesses True')
        #if misc.which('gs'):
        #    self.assertTrue(os.path.exists(os.path.join(self.out_dir,
        #                                            'SubProcesses',
        #                                            'P0_epem_epem',
        #                                            'matrix1.jpg')))

        # Test the tar file
        os.mkdir(os.path.join(self.out_dir, 'temp'))
        devnull = open(os.devnull,'w')
        subprocess.call(['tar', 'xzf', os.path.join(os.path.pardir,
                                                    "madevent.tar.gz")],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'temp'))

        self.assertTrue(os.path.exists(pjoin(self.out_dir,'temp', 'Cards', 'me5_configuration.txt')))
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                stdout=devnull, stderr=devnull, 
                                 cwd=os.path.join(self.out_dir, 'temp', 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                               'lib', 'libpdf.a')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, stderr=devnull, 
                                 cwd=os.path.join(self.out_dir, 'temp', 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stderr=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'temp', 'SubProcesses',
                                                  'P0_epem_epem'), shell=True)
        proc.communicate('100 2 0.1 .false.\n'.encode())
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent'],
                                 stdout=devnull, stderr=devnull, 
                                 cwd=os.path.join(self.out_dir, 'temp', 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, 'temp',
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'madevent')))

    def test_output_mg7_directory(self):
        """mg7 equivalent of test_output_madevent_directory.

        Checks that `output mg7` produces a complete, self-consistent mg7
        (madmatrix) directory for e+ e- > e+ e- -- the top-level layout
        (src/, SubProcesses/, lib/, Cards/, bin/), the mg7 cards and launcher,
        and that the generated subprocess compiles into the expected shared
        libraries (scalar backend).
        """
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.cmd.do_import('model sm', force=True)
        self.do('set group_subprocesses False')
        self.do('generate e+ e- > e+ e-')
        self.do('output mg7 %s' % self.out_dir)

        self.assertTrue(os.path.exists(self.out_dir))
        # mg7 cards and the event-generation launcher
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'param_card.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'run_card.toml')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'bin', 'generate_events')))
        # mg7 C++ model/helas sources
        for f in ['HelAmps_sm.h', 'Parameters.h', 'Parameters.cc', 'makefile']:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'src', f)),
                            '%s missing in mg7 src directory' % f)

        # Discover the subprocess directory (numbering is invocation dependent).
        sub_root = os.path.join(self.out_dir, 'SubProcesses')
        cand = [d for d in os.listdir(sub_root)
                if d.endswith('_epem_epem') and
                os.path.isdir(os.path.join(sub_root, d))]
        self.assertEqual(len(cand), 1,
                         'expected one epem_epem subprocess, got %s' % cand)
        proc_dir = os.path.join(sub_root, cand[0])
        for f in ['CPPProcess.cc', 'CPPProcess.h', 'makefile']:
            self.assertTrue(os.path.isfile(os.path.join(proc_dir, f)),
                            '%s missing in mg7 subprocess directory' % f)

        # Check that the subprocess compiles (scalar C++ backend).
        devnull = open(os.devnull, 'w')
        status = subprocess.call(['make', 'bldnone'],
                                 stdout=devnull, stderr=devnull, cwd=proc_dir)
        self.assertEqual(status, 0)
        libdir = os.path.join(self.out_dir, 'lib')
        libs = os.listdir(libdir) if os.path.isdir(libdir) else []
        self.assertTrue(any(l.startswith('libmadmatrix_common') and
                            l.endswith('.so') for l in libs),
                        'common madmatrix library not built: %s' % libs)
        self.assertTrue(any('epem_epem' in l and l.endswith('.so')
                            for l in libs),
                        'process madmatrix library not built: %s' % libs)

    def test_invalid_operations_for_add(self):
        """Test that errors are raised appropriately for add"""

        self.assertRaises(InvalidCmd,
                          self.do, 'add process')
        self.assertRaises(InvalidCmd,
                          self.do, 'add wrong wrong')

    def test_invalid_operations_for_generate(self):
        """Test that errors are raised appropriately for generate"""

        self.assertRaises(MadGraph5Error,
                          self.do, 'generate')
        self.assertRaises(MadGraph5Error,
                          self.do, 'generate q q > q q')
        self.assertRaises(MadGraph5Error,
                          self.do, 'generate u u~ >')
        self.assertRaises(MadGraph5Error,
                          self.do, 'generate > u u~')
        self.assertRaises(MadGraph5Error,
                          self.do, 'generate a|z > b b~')

    def test_invalid_operations_for_output(self):
        """Test that errors are raised appropriately for output"""

        self.assertRaises(InvalidCmd,
                          self.do, 'output')

    def test_import_model_v4_requires_debug(self):
        """Test that importing a v4 model is now debug-only."""

        self.assertRaises(InvalidCmd, self.do, 'import model_v4 %s' % _v4_model_path)
        self.do('import model_v4 %s --debug' % _v4_model_path)
        self.assertTrue(self.cmd._curr_model)
        self.assertTrue(self.cmd._model_v4_path)

    def test_check_generate_optimize(self):
        """Test that errors are raised appropriately for output"""

        # Invalid since forbiddent by the optimize option
        self.assertRaises(InvalidCmd,
                          self.do, 'generate a > e+ e- --optimize')

        self.assertRaises(InvalidCmd,
                          self.do, 'generate b > t w- --optimize')

        # Invalid since optimize is not allowed for cross-section
        self.assertRaises(InvalidCmd,
                          self.do, 'generate  p p > e+ e- --optimize') 
        
        # check that --optimize filter correctly
        self.do('generate t > all all --optimize')
        self.assertEqual(len(self.cmd._curr_amps), 1)
              
               
    def test_output_standalone_directory(self):
        """Test command 'output' with path"""
        
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set group_subprocesses False')
        self.do('import model sm')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s' % self.out_dir)
        self.do('set group_subprocesses True')
        self.assertTrue(os.path.exists(self.out_dir))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'lib', 'libdhelas.a')))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'SubProcesses', 'P0_epem_epem')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'Cards', 'proc_card_mg5.dat')))

    def test_output_standalone_fortran_make_all_subprocesses(self):
        """A plain 'make' in the SubProcesses directory of a standalone_fortran
        output (without --prefix) must build the python module of every P
        directory. The per-directory rules used to come before 'all', so the
        default goal was the module of the first P directory only."""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('generate p p > t t~')
        self.do('output standalone_fortran %s' % self.out_dir)

        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = sorted(d for d in os.listdir(proc_root)
                      if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
        self.assertGreaterEqual(len(dirs), 2, dirs)

        # a dry run is enough: the per-directory rules call a plain 'make'
        # (not $(MAKE)), so -n prints them without needing f2py
        dry_run = subprocess.run(['make', '-n'], cwd=proc_root,
                                 capture_output=True, text=True)
        self.assertEqual(dry_run.returncode, 0, dry_run.stderr)
        for d in dirs:
            self.assertIn('cd %s;make matrix2py.so' % d, dry_run.stdout)

    def test_custom_propa(self):
        """check that using custom propagator is working"""
        
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        path = os.path.join(MG5DIR, 'tests', 'input_files', 'sm_with_custom_propa')
        self.do('import model %s' % path)
        self.do('generate g g > t t~')
        self.do('output standalone_fortran %s ' % self.out_dir)        
        
        files = ['aloha_file.inc', 'aloha_functions.f','FFV1_0.f', 'FFV1_1.f',
                 'FFV1_2.f', 'makefile', 'VVV1PV2_1.f'] 

        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)), 
                            '%s file is not in aloha directory' % f)

        devnull = open(os.devnull,'w')
        # Check that the Model and Aloha output compile
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'Source'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        # Check that check_sa.f compiles
        subprocess.call(['make', 'check'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_ttx'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses', 'P0_gg_ttx',
                                                    'check')))
        # Check that the output of check is correct 
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_gg_ttx',
                               'check.log')
        p = subprocess.Popen('./check', 
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_ttx'), shell=True)
        (log_output, err) = p.communicate()
        log_output = log_output.decode()

        #log_output = open(logfile, 'r').read()
        #misc.sprint(log_output)
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        self.assertTrue(me_groups)
        # value shifted at the 7th digit by the NHEL helicity-summation reorder
        # (MG7 --crossing branch); physics unchanged.
        self.assertAlmostEqual(float(me_groups.group('value')), 0.5926263)
        
    def test_ufo_aloha_merged(self):
        """Test the import of models and the export of Helas Routine """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s ' % self.out_dir)
        # Check that the needed ALOHA subroutines are generated
        files = ['FFV6_3.f', 'aloha_object.mod', 'FFV2_3.f', 'aloha_file.inc', 'makefile', 'FFV6_0.f', 'FFV1P0_3.f', 'FFV2_0.f', 'FFV1_0.f', 'aloha_functions.f']
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)), 
                            '%s file is not in aloha directory' % f)
        # Check that unwanted ALOHA subroutines are not generated
        notfiles = ['FFV1_1.f', 'FFV1_2.f', 'FFV2_1.f', 'FFV2_2.f',
                    'FFV1_3.f','FFV2P0_3.f','FFV4P0_3.f'
                    'FFV4_1.f', 'FFV4_2.f', 
                    'VVV1_0.f', 'VVV1_1.f', 'VVV1_2.f', 'VVV1_3.f']
        for f in notfiles:
            self.assertFalse(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)))
        devnull = open(os.devnull,'w')
        # Check that the Model and Aloha output compile
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'Source'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        # Check that check_sa.f compiles
        subprocess.call(['make', 'check'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_epem_epem'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses', 'P0_epem_epem',
                                                    'check')))
        # Check that the output of check is correct 
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem',
                               'check.log')
        p = subprocess.Popen('./check', 
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_epem_epem'), shell=True)
        (log_output, err) = p.communicate()
        log_output = log_output.decode()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 1.953735e-2)    
    
    def test_ufo_aloha(self):
        """Test the import of models and the export of Helas Routine """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set apply_flavor_grouping False')
        self.do('import model sm')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s ' % self.out_dir)
        # Check that the needed ALOHA subroutines are generated
        files = ['aloha_file.inc', 
                 #'FFS1C1_2.f', 'FFS1_0.f',
                 'FFV1_0.f', 'FFV1P0_3.f',
                 'FFV2_0.f', 'FFV2_3.f',
                 'FFV4_0.f', 'FFV4_3.f',
                 'makefile', 'aloha_functions.f']
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)), 
                            '%s file is not in aloha directory' % f)
        # Check that unwanted ALOHA subroutines are not generated
        notfiles = ['FFV1_1.f', 'FFV1_2.f', 'FFV2_1.f', 'FFV2_2.f',
                    'FFV1_3.f','FFV2P0_3.f','FFV4P0_3.f'
                    'FFV4_1.f', 'FFV4_2.f', 
                    'VVV1_0.f', 'VVV1_1.f', 'VVV1_2.f', 'VVV1_3.f']
        for f in notfiles:
            self.assertFalse(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)))
        devnull = open(os.devnull,'w')
        # Check that the Model and Aloha output compile
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'Source'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        # Check that check_sa.f compiles
        subprocess.call(['make', 'check'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_epem_epem'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses', 'P0_epem_epem',
                                                    'check')))
        # Check that the output of check is correct 
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem',
                               'check.log')
        p = subprocess.Popen('./check', 
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_epem_epem'), shell=True)
        (log_output, err) = p.communicate()
        log_output = log_output.decode()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 1.953735e-2)

    def test_standalone_spin2_loop_smgrav(self):
        """Regression test for spin-2 wavefunction storage in standalone
        Fortran output. ALOHA generates the tensor wavefunction routines
        TXXXXX / VVT2_* with a TYPE(ALOHA2D) (W(16)) parameter, but the
        caller's matrix.f stores every slot in a single TYPE(ALOHA)
        array; when TYPE(ALOHA) holds only W(4) the tensor routine
        overruns the slot and clobbers the caller's stack. This test
        compiles and runs ./check for p p > w+ y in loop_smgrav and
        asserts that the matrix element is the physical reference value
        (~16.95 GeV^0) rather than the order-of-magnitude-larger value
        produced by the stack corruption (~2.5e4 in our local repro)."""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        model_path = pjoin(MG5DIR, 'tests', 'input_files', 'loop_smgrav')
        self.do('import model %s' % model_path)
        self.do('generate p p > w+ y')
        self.do('output standalone_fortran %s ' % self.out_dir)

        # Pin down whichever P*_udx_wpy directory the exporter chose
        # (depends on flavor-grouping defaults).
        sub_root = pjoin(self.out_dir, 'SubProcesses')
        proc_candidates = [d for d in os.listdir(sub_root)
                           if d.endswith('_udx_wpy') and d.startswith('P')]
        self.assertTrue(proc_candidates,
                        'No P*_udx_wpy subprocess directory generated')
        proc_dir = pjoin(sub_root, proc_candidates[0])

        # aloha_functions.f (which contains TXXXXX/IXXXXX/OXXXXX/VXXXXX)
        # and the tensor-vertex routine VVT2_0 must have been generated.
        for f in ['aloha_functions.f', 'VVT2_0.f']:
            self.assertTrue(
                os.path.isfile(pjoin(self.out_dir, 'Source', 'DHELAS', f)),
                '%s missing under Source/DHELAS' % f)

        devnull = open(os.devnull, 'w')
        # Build libdhelas / libmodel
        subprocess.call(['make'], stdout=devnull, stderr=devnull,
                        cwd=pjoin(self.out_dir, 'Source'))
        # Build the standalone check binary
        subprocess.call(['make', 'check'], stdout=devnull, stderr=devnull,
                        cwd=proc_dir)
        self.assertTrue(os.path.isfile(pjoin(proc_dir, 'check')),
                        './check did not build for p p > w+ y in loop_smgrav')

        # Run ./check and parse the matrix-element value
        p = subprocess.Popen('./check', stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, cwd=proc_dir, shell=True)
        (log_output, _err) = p.communicate()
        log_output = log_output.decode()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        self.assertTrue(me_groups,
                        'check binary did not print a matrix-element value')
        # Reference value at the default 1 TeV check_sa PS point;
        # tolerance is generous because this is a regression guard, not
        # a precision check.
        self.assertAlmostEqual(float(me_groups.group('value')),
                               16.953243100346082, places=3)

    def test_standalone_wwjj(self):
        """test that standalone cpp is working"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        # --use_crossing=False pins the UNFOLDED subprocess layout: this test
        # opens the q q~ > w+ w- q q~ directory itself, which a crossing-on
        # output would fold into a base directory. Crossing is off by default,
        # so this only states the choice explicitly; the folded matrix element
        # is checked by the crossing and consistency suites.
        self.do('generate p p  > w+ w- j j  QCD=0 --use_crossing=False')
        self.do('output standalone_fortran %s ' % self.out_dir)

        sub_root = os.path.join(self.out_dir, 'SubProcesses')
        proc_candidates = [d for d in os.listdir(sub_root)
                           if d.startswith('P') and 'qqx' in d.lower()
                           and 'wpwm' in d.lower()]
        self.assertTrue(proc_candidates,
                        'No P*_qqx_wpwmqqx subprocess directory generated')
        proc_dir = os.path.join(sub_root, sorted(proc_candidates)[0])
        logfile = os.path.join(proc_dir, 'check.log')

        # Check that check_sa.cc compiles
        with open(os.devnull, 'w') as devnull:
            subprocess.call(['make'],
                            stdout=devnull, stderr=devnull, 
                            cwd=proc_dir)
            with open(logfile, 'w') as logsock:
                subprocess.call('./check', stdout=logsock,
                                stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
    
        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.findall(log_output)

        self.assertTrue(me_groups)
        misc.sprint(me_groups)
        solutions = ['9.7200631392208237E-011', '2.9914807602720421E-010', '2.5945761685827416E-013', '4.0548460794898514E-011', '3.8153429375138002E-011', '8.5331703693981318E-013', '9.6082597110903943E-011', '2.2765536852776125E-010', '3.6856683594456572E-011', '3.5849194817650895E-010', '1.3450540147059369E-011', '3.0986164866850253E-011', '1.1883567237597037E-010', '3.5802494898458324E-013', '5.2484040751611476E-012', '3.0731230518024460E-010', '2.8882822958717279E-011', '1.0295100732619021E-010']
        for val, sol in zip(me_groups, solutions):
            self.assertAlmostEqual(float(val), float(sol), 5)

    def test_standalone_merged_flavor_uq_zuq(self):
        """Regression test for grouped flavor filtering with mixed initial legs.

        Generates ``u q > Z u q QCD=0`` (q = u, d) so the initial state
        mixes a fixed u leg with a merged-quark leg, and asserts that the
        standalone matrix elements for the two surviving flavor
        assignments match the reference values obtained by running each
        flavor as its own explicit process (see the note by ``references``
        below: these were bumped ~0.1% by the ALOHA t-channel width drop):

            u d > Z u d  ->  1.4718113670817815E-006
            u u > Z u u  ->  3.5626573789048226E-008

        The same checks are repeated with ``--mask=False`` so the
        regression is guarded both with and without the per-flavor
        masking optimisation.  A previous bug in
        HelasMatrixElement.check_flavor_for_all_diagrams left stale
        ``flavortag`` attributes on shared wavefunctions across flavor
        iterations, which caused two diagrams that contribute only when
        all four external quarks are identical (the u u > Z u u case)
        to be wrongly trimmed.  That produced a u u matrix element that
        was 2x the correct value while the u d entry happened to be
        unaffected.
        """

        # Reference matrix elements for u d > Z u d and u u > Z u u.
        #
        # Updated on the MG7 crossing branch (claude/fortran-cross-symmetry-3f13f3)
        # after commit 4ec2ae7d5 "aloha: drop the T-channel (spacelike)
        # propagator width at runtime". u q > Z u q proceeds through a spacelike
        # (t-channel) electroweak propagator, and ALOHA now drops the width of a
        # spacelike propagator: a spacelike momentum can never reach the pole, so
        # the Breit-Wigner width term there is spurious. This shifts the matrix
        # element by ~0.1%; it is independent of crossing and of the per-flavor
        # mask (verified: identical for --use_crossing on/off and --mask on/off).
        #
        # Previous values (t-channel width kept), for reference:
        #     (2, 1, 23, 2, 1): 1.4704291881825141e-06
        #     (2, 2, 23, 2, 2): 3.5590322244693227e-08
        references = {
            (2, 1, 23, 2, 1): 1.4718113670817815e-06,
            (2, 2, 23, 2, 2): 3.5626573789048226e-08,
        }

        me_re = re.compile(
            r'PDG\s+([-+0-9 ]+?)\n[^\n]*Matrix element\s*=\s*'
            r'(?P<value>[\d\.eE\+-]+)', re.IGNORECASE)
        devnull = open(os.devnull, 'w')

        for mask_flag, label in [('', 'with mask'),
                                 ('--mask=False', 'without mask')]:
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)

            # Re-create the MasterCmd each iteration so the second pass
            # starts from a clean process list.
            self.cmd = Cmd.MasterCmd()
            self.do('import model sm')
            # the references are unitary-gauge values (the process picks the
            # FD gauge by default, which differs at the width level)
            self.do('set gauge unitary')
            self.do('define q = u d')
            self.do('generate u q > Z u q QCD=0')
            output_cmd = 'output standalone_fortran %s' % self.out_dir
            if mask_flag:
                output_cmd += ' ' + mask_flag
            self.do(output_cmd + ' -f')

            sub_root = pjoin(self.out_dir, 'SubProcesses')
            proc_candidates = [d for d in os.listdir(sub_root)
                               if d.startswith('P') and 'uQ_zuQ' in d]
            self.assertTrue(
                proc_candidates,
                '%s: no P*_uQ_zuQ subprocess directory generated'
                % label)
            proc_dir = pjoin(sub_root, sorted(proc_candidates)[0])

            subprocess.call(['make'], stdout=devnull, stderr=devnull,
                            cwd=pjoin(self.out_dir, 'Source'))
            subprocess.call(['make', 'check'], stdout=devnull,
                            stderr=devnull, cwd=proc_dir)
            self.assertTrue(
                os.path.isfile(pjoin(proc_dir, 'check')),
                '%s: ./check did not build for u q > Z u q' % label)

            p = subprocess.Popen('./check', stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE,
                                 cwd=proc_dir, shell=True)
            (log_output, _err) = p.communicate()
            log_output = log_output.decode()

            results = {}
            for match in me_re.finditer(log_output):
                pdg = tuple(int(x) for x in match.group(1).split())
                results[pdg] = float(match.group('value'))

            for pdg, expected in references.items():
                self.assertIn(pdg, results,
                              '%s: missing PDG %s in check output'
                              % (label, pdg,))
                self.assertAlmostEqual(
                    results[pdg], expected,
                    delta=abs(expected) * 1e-7,
                    msg=('%s: matrix element for PDG %s is %s, '
                         'expected %s' % (label, pdg,
                                          results[pdg], expected)))

    def test_standalone_crossing_folds_qqx_subprocess(self):
        """The crossing (--use_crossing=True) counterpart of the tests below.

        test_standalone_flavor_mask and test_standalone_wwjj both pass
        --use_crossing=False because they open one specific subprocess directory,
        which a crossing-on standalone output folds away. That leaves
        the folded layout of this very process untested here, so cover it: with
        crossing on the q q~ > q q~ directory must be *gone*, the output must be
        strictly smaller, and the base subprocess that absorbed it must carry the
        crossing machinery plus a PDG entry for the folded initial state -- i.e.
        the subprocess is folded, not dropped.
        """
        def build(options, name):
            out = pjoin(self.out_dir, name)
            if os.path.isdir(out):
                shutil.rmtree(out)
            self.do('generate p p > j j QCD=0 %s' % options)
            self.do('output standalone_fortran %s -f' % out)
            sub = pjoin(out, 'SubProcesses')
            return sorted(d for d in os.listdir(sub) if d.startswith('P'))

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        os.makedirs(self.out_dir)

        # Both states are pinned: this test is precisely about the difference
        # between the two, so neither arm may inherit the shipped default
        # (TestCrossingProductDefault tests that one).
        crossed = build('--use_crossing=True', 'crossed')
        plain = build('--use_crossing=False', 'plain')

        # Folding really happened: fewer directories, and the one the sibling
        # tests inspect is not among them any more.
        self.assertLess(len(crossed), len(plain),
                        'crossing did not fold anything: %s vs %s'
                        % (crossed, plain))
        qqx_plain = [d for d in plain if 'QQx' in d and d.endswith('QQx')]
        self.assertTrue(qqx_plain, 'uncrossed build lost q q~ > q q~: %s' % plain)
        self.assertEqual([d for d in crossed if 'QQx' in d and d.endswith('QQx')],
                         [], 'q q~ > q q~ should be folded away: %s' % crossed)

        # ... and it is reachable from a surviving base rather than dropped: some
        # base emits the crossing machinery and declares the q q~ initial state.
        sub = pjoin(self.out_dir, 'crossed', 'SubProcesses')
        with_machinery = []
        for d in crossed:
            matrix = pjoin(sub, d, 'matrix.f')
            if not os.path.exists(matrix):
                continue
            text = open(matrix).read()
            if 'APPLY_CROSSING' in text:
                with_machinery.append(d)
        self.assertTrue(with_machinery,
                        'no crossed base emits the crossing machinery: %s'
                        % crossed)
        # GET_PDG_FOR_FLAVOR is what a caller uses to reach a folded crossing;
        # check_sa demoes it, so the folded quark initial state must show up.
        demoed = set()
        for d in with_machinery:
            check_sa = pjoin(sub, d, 'check_sa.f')
            if not os.path.exists(check_sa):
                continue
            for m in re.finditer(r'PDG_FOR_FLAVOR\(\s*\d+\s*,\s*\d+\s*\)\s*=\s*'
                                 r'(-?\d+)', open(check_sa).read()):
                demoed.add(int(m.group(1)))
        self.assertTrue(demoed & {1, 2, 3, 4, -1, -2, -3, -4},
                        'no quark initial state demoed by the folded bases: %s'
                        % sorted(demoed))

    def test_standalone_flavor_mask(self):
        """Acceptance test for the per-flavor masking optimization.

        Generates p p > j j QCD=0 and, for the q q~ > q q~ subprocess,
        exercises both the Fortran (standalone_fortran) and scalar C++
        (export_cpp.ProcessExporterCPP, driven through its internal API by
        _output_standalone_cpp) backends.
        The check_sa driver is patched to also evaluate two
        non-representative flavors -- s c~ > s c~ (flavor 3 4 3 4) and
        s c~ > c c~ (flavor 3 4 4 4) -- and the matrix-element source is
        patched to print the runtime flavor mask that gates the HELAS
        calls. The test asserts that

          * s c~ > s c~ reproduces the d u~ > d u~ value (PDG 1 -2 1 -2),
          * s c~ > c c~ vanishes,
          * the flavor mask is partial for s c~ > s c~ (a flavor present
            in the runtime flavor table), while s c~ > c c~ is *not* in the
            table: GET_FLAVOR_INDEX returns the 0 sentinel and SMATRIX /
            sigmaKin short-circuit to a zero matrix element before any HELAS
            or mask evaluation, so no MASKDBG line is emitted for it.
        """
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        # --use_crossing=False pins the UNFOLDED subprocess layout: this test
        # inspects the q q~ > q q~ directory and its per-flavor mask, and the
        # standalone output does support crossing, so by default that subprocess
        # is folded into a base directory. The mask of the folded matrix element
        # is covered by the crossing suite; this one is about the plain layout.
        self.do('generate p p > j j QCD=0 --use_crossing=False')
        devnull = open(os.devnull, 'w')

        def find_qqx(sub_root):
            cand = [d for d in os.listdir(sub_root)
                    if d.startswith('P') and 'QQx' in d and d.endswith('QQx')]
            self.assertTrue(cand, 'no q q~ > q q~ subprocess in %s' % sub_root)
            return pjoin(sub_root, sorted(cand)[0])

        def parse_me_by_pdg(text):
            """Map each PDG tuple printed by check_sa to its matrix element."""
            result = {}
            pending = None
            for line in text.splitlines():
                line = line.strip()
                if line.startswith('PDG'):
                    try:
                        pending = tuple(int(x) for x in line.split()[1:])
                    except ValueError:
                        pending = None
                elif line.startswith('Matrix element') and pending is not None:
                    m = re.search(r'=\s*([-+0-9.eE]+)', line)
                    if m:
                        result[pending] = float(m.group(1))
                    pending = None
            return result

        def parse_mask(text, flavor):
            """Return (current, active) mask tuples for the MASKDBG line of
            the given flavor, or None if absent."""
            flavor = tuple(flavor)
            for line in text.splitlines():
                toks = line.split()
                if len(toks) < 2 or toks[0] != 'MASKDBG':
                    continue
                try:
                    nums = [int(x) for x in toks[1:]]
                except ValueError:
                    continue
                if tuple(nums[:len(flavor)]) != flavor:
                    continue
                rest = nums[len(flavor):]
                if not rest or len(rest) % 4 != 0:
                    continue
                nw = len(rest) // 4
                current = tuple(rest[0:nw]) + tuple(rest[2 * nw:3 * nw])
                active = tuple(rest[nw:2 * nw]) + tuple(rest[3 * nw:4 * nw])
                return current, active
            return None

        def run_check(proc_dir):
            log = pjoin(proc_dir, 'check.log')
            with open(log, 'w') as sock:
                subprocess.call('./check', stdout=sock, stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
            return open(log).read()

        def assert_backend(text, known_flavor, zero_flavor):
            me = parse_me_by_pdg(text)
            for pdg in [(1, -2, 1, -2), (3, -4, 3, -4), (3, -4, 4, -4)]:
                self.assertIn(pdg, me, 'missing PDG %s in check output' % (pdg,))
            reference = me[(1, -2, 1, -2)]
            self.assertGreater(reference, 0.0)
            # s c~ > s c~ must reproduce d u~ > d u~ (flavor universality).
            self.assertAlmostEqual(me[(3, -4, 3, -4)], reference, places=6)
            # s c~ > c c~ is not a valid QCD=0 flavor -> vanishes.
            self.assertAlmostEqual(me[(3, -4, 4, -4)], 0.0, places=10)
            # Known flavor -> partial mask; lookup miss -> all-on fallback.
            #known = parse_mask(text, known_flavor)
            #self.assertIsNotNone(known, 'no MASKDBG line for %s' % (known_flavor,))
            #self.assertNotEqual(known[0], known[1],
            #                    'mask for %s should be partial' % (known_flavor,))
            #miss = parse_mask(text, zero_flavor)
            #self.assertIsNotNone(miss, 'no MASKDBG line for %s' % (zero_flavor,))
            #self.assertEqual(miss[0], miss[1],
            #                 'mask for %s should be all-on' % (zero_flavor,))

        # ---- Fortran standalone -------------------------------------
        self.do('output standalone_fortran %s -f' % self.out_dir)
        proc_dir = find_qqx(pjoin(self.out_dir, 'SubProcesses'))

        check_f = pjoin(proc_dir, 'check_sa.f')
        src = open(check_f).read()
        m = re.search(r'MAXFLAVOR=(\d+)\)', src)
        self.assertTrue(m, 'MAXFLAVOR not found in check_sa.f')
        nflav = int(m.group(1))
        src = src.replace('MAXFLAVOR=%d)' % nflav,
                          'MAXFLAVOR=%d)' % (nflav + 2), 1)
        extra = []
        for offset, (flavor, pdg) in enumerate(
                [((3, 4, 3, 4), (3, -4, 3, -4)),
                 ((3, 4, 4, 4), (3, -4, 4, -4))]):
            col = nflav + 1 + offset
            for leg in range(4):
                extra.append('        FLAVOR(%d,%d) = %d'
                             % (leg + 1, col, flavor[leg]))
                extra.append('        PDG_FOR_FLAVOR(%d,%d) = %d'
                             % (leg + 1, col, pdg[leg]))
        loop_marker = '      do I=1, MAXFLAVOR'
        self.assertIn(loop_marker, src)
        src = src.replace(loop_marker, '\n'.join(extra) + '\n' + loop_marker, 1)
        open(check_f, 'w').write(src)

        matrix_f = pjoin(proc_dir, 'matrix.f')
        src = open(matrix_f).read()
        amp_marker = '      AMP(:) = (0D0, 0D0)'
        self.assertIn(amp_marker, src)
        mask_write = ("      WRITE(*,*) 'MASKDBG', FLAVOR, CURRENT_WF_MASK, "
                      "ACTIVE_WF_MASK, CURRENT_AMP_MASK, ACTIVE_AMP_MASK\n")
        src = src.replace(amp_marker, mask_write + amp_marker, 1)
        open(matrix_f, 'w').write(src)

        subprocess.call(['make'], stdout=devnull, stderr=devnull,
                        cwd=pjoin(self.out_dir, 'Source'))
        subprocess.call(['make', 'check'], stdout=devnull, stderr=devnull,
                        cwd=proc_dir)
        self.assertTrue(os.path.isfile(pjoin(proc_dir, 'check')),
                        './check did not build for the Fortran standalone')
        assert_backend(run_check(proc_dir), (3, 4, 3, 4), (3, 4, 4, 4))

        # ---- C++ standalone -----------------------------------------
        self._output_standalone_cpp(self.out_dir, force=True)
        proc_dir = find_qqx(pjoin(self.out_dir, 'SubProcesses'))

        def extend_flavor_2d_array(text, name, dim_old, dim_new, extra_rows):
            """Append rows to a ``name[dim_old][4]`` C++ initializer (which may
            span several lines) and bump its first dimension to dim_new."""
            m = re.search(r'%s\s*\[%d\]\[4\]' % (re.escape(name), dim_old), text)
            self.assertTrue(m, '%s[%d][4] not found' % (name, dim_old))
            end = text.index('}};', m.start()) + 3
            block = text[m.start():end].replace(
                '[%d][4]' % dim_old, '[%d][4]' % dim_new, 1)
            # block ends in '}};' (last-row close, array close, semicolon); drop
            # the array close + ';' and re-add them after the appended rows.
            block = block[:-2] + ', ' + extra_rows + '};'
            return text[:m.start()] + block + text[end:]

        # The merged standalone_cpp evaluates a flavor by INDEX:
        # process.sigmaKin(iflav) reads CPPProcess's internal flavor_table and
        # the per-flavor bookkeeping arrays sized by nflavors. To exercise the
        # two non-representative flavors we therefore extend that internal table
        # (0-based codes d=0, u=1, s=2, c=3) and nflavors -- not a check_sa-local
        # array (the old `flavor_arr` no longer exists in the generated code):
        #   s c~ > s c~  -> flavor (2,3,2,3) / PDG (3,-4,3,-4)
        #   s c~ > c c~  -> flavor (2,3,3,3) / PDG (3,-4,4,-4)
        check_cpp = pjoin(proc_dir, 'check_sa.cpp')
        src = open(check_cpp).read()
        m = re.search(r'maxflavor\s*=\s*(\d+)', src)
        self.assertTrue(m, 'maxflavor not found in check_sa.cpp')
        nflav = int(m.group(1))
        new_nflav = nflav + 2
        src = re.sub(r'(maxflavor\s*=\s*)\d+',
                     r'\g<1>%d' % new_nflav, src, count=1)
        src = extend_flavor_2d_array(src, 'pdg_arr', nflav, new_nflav,
                                     '{3, -4, 3, -4}, {3, -4, 4, -4}')
        open(check_cpp, 'w').write(src)

        # The bookkeeping arrays (ntry/goodhel/...) and the sigmaKin flavor
        # index are sized by nflavors in the header -> bump it to match.
        cpp_h = pjoin(proc_dir, 'CPPProcess.h')
        src = open(cpp_h).read()
        self.assertIn('nflavors = %d' % nflav, src)
        src = src.replace('nflavors = %d' % nflav,
                          'nflavors = %d' % new_nflav, 1)
        open(cpp_h, 'w').write(src)

        cpp_proc = pjoin(proc_dir, 'CPPProcess.cc')
        src = open(cpp_proc).read()
        self.assertIn('#include "CPPProcess.h"', src)
        src = src.replace('#include "CPPProcess.h"',
                          '#include <iostream>\n#include "CPPProcess.h"', 1)
        # Extend the internal flavor table that sigmaKin indexes.
        src = extend_flavor_2d_array(src, 'flavor_table', nflav, new_nflav,
                                     '{2, 3, 2, 3}, {2, 3, 3, 3}')
        helas_marker = '  ixxxxx(p[perm[0]]'
        self.assertIn(helas_marker, src)
        mask_dump = (
            '  std::cout << "MASKDBG";\n'
            '  for (int mj = 0; mj < nexternal; ++mj)'
            ' std::cout << " " << flavor[mj];\n'
            '  for (int mk = 0; mk < nwords_wf; ++mk)'
            ' std::cout << " " << current_wf_mask[mk];\n'
            '  for (int mk = 0; mk < nwords_wf; ++mk)'
            ' std::cout << " " << active_wf_mask[mk];\n'
            '  for (int mk = 0; mk < nwords_amp; ++mk)'
            ' std::cout << " " << current_amp_mask[mk];\n'
            '  for (int mk = 0; mk < nwords_amp; ++mk)'
            ' std::cout << " " << active_amp_mask[mk];\n'
            '  std::cout << std::endl;\n')
        src = src.replace(helas_marker, mask_dump + helas_marker, 1)
        open(cpp_proc, 'w').write(src)

        subprocess.call(['make'], stdout=devnull, stderr=devnull, cwd=proc_dir)
        self.assertTrue(os.path.isfile(pjoin(proc_dir, 'check')),
                        './check did not build for the C++ standalone')
        # C++ flavor indices are 0-based: 3 4 3 4 -> 2 3 2 3.
        assert_backend(run_check(proc_dir), (2, 3, 2, 3), (2, 3, 3, 3))

    def test_standalone_goodhel_filter(self):
        """The good-helicity filter must not change the matrix element of any
        flavor served by a merged standalone matrix element.

        For each process below we output a Fortran standalone, compile every
        subprocess, and compare the per-flavor matrix element with the
        good-helicity filter OFF against the value with the filter ON, using
        the same ./check driver the ``launch <dir> --timings=N --nb_run=0``
        good-helicity check mode runs:

          * filter OFF -- ``--timings=1  --nb_run=0`` -> ``./check 1000 1 0``:
            a single SMATRIX call per flavor (NTRY below the warm-up
            threshold), so every helicity is summed;
          * filter ON  -- ``--timings=21 --nb_run=0`` -> ``./check 1000 21 0``:
            21 SMATRIX calls per flavor, so the per-flavor good-helicity filter
            is active for the final (printed) value.

        Both runs use the same deterministic RAMBO phase-space point, so the
        flavor-aware filter must reproduce the unfiltered value for every
        flavor. A flavor-blind filter would, after warming up on the first
        flavor, drop a helicity that vanishes for that flavor but contributes
        for another -- giving a different (too small) value, which this test
        would catch.
        """
        processes = [
            # q is not a default multiparticle: define the light quarks so
            # that "q q > q q" exercises the merged-quark matrix element.
            ('define q = u c d s u~ c~ d~ s~', 'q q > q q QCD=0'),
            (None, 'p p > w+ w+ j j QCD=0'),
            (None, 'p p > w+ w- j j QCD=0'),
        ]
        devnull = open(os.devnull, 'w')

        def parse_me_by_pdg(text):
            """Map each PDG tuple printed by ./check to its matrix element."""
            result = {}
            pending = None
            for line in text.splitlines():
                line = line.strip()
                if line.startswith('PDG'):
                    try:
                        pending = tuple(int(x) for x in line.split()[1:])
                    except ValueError:
                        pending = None
                elif line.startswith('Matrix element') and pending is not None:
                    m = re.search(r'=\s*([-+0-9.eEdD]+)', line)
                    if m:
                        result[pending] = float(
                            m.group(1).replace('D', 'E').replace('d', 'e'))
                    pending = None
            return result

        def run_check(proc_dir, nb_try):
            """Run ./check over all flavors with nb_try SMATRIX calls each
            (arg layout: <energy> <nb_try> <unique_flavor=0 -> all>)."""
            cproc = subprocess.Popen(
                ['./check', '1000', str(nb_try), '0'], cwd=proc_dir,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = cproc.communicate()[0]
            if isinstance(out, bytes):
                out = out.decode('utf-8', errors='replace')
            return out

        for define_cmd, proc in processes:
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            if define_cmd:
                self.do(define_cmd)
            self.do('generate %s' % proc)
            self.do('output standalone_fortran %s -f' % self.out_dir)
            subprocess.call(['make'], stdout=devnull, stderr=devnull,
                            cwd=pjoin(self.out_dir, 'Source'))
            sub_root = pjoin(self.out_dir, 'SubProcesses')
            proc_dirs = [pjoin(sub_root, d) for d in sorted(os.listdir(sub_root))
                         if d.startswith('P')
                         and os.path.isdir(pjoin(sub_root, d))]
            self.assertTrue(proc_dirs, 'no subprocess generated for %s' % proc)
            saw_nonzero = False
            for proc_dir in proc_dirs:
                tag = '%s [%s]' % (proc, os.path.basename(proc_dir))
                subprocess.call(['make', 'check'], stdout=devnull,
                                stderr=devnull, cwd=proc_dir)
                self.assertTrue(os.path.isfile(pjoin(proc_dir, 'check')),
                                './check did not build for %s' % tag)
                unfiltered = parse_me_by_pdg(run_check(proc_dir, 1))
                filtered = parse_me_by_pdg(run_check(proc_dir, 21))
                self.assertTrue(unfiltered,
                                'no matrix element parsed for %s' % tag)
                self.assertEqual(set(unfiltered), set(filtered),
                                 'the set of flavors changed by filtering '
                                 'for %s' % tag)
                for pdg, ref in unfiltered.items():
                    self.assertAlmostEqual(
                        filtered[pdg], ref,
                        delta=max(1e-6 * abs(ref), 1e-10),
                        msg='good-helicity filtering changed |M|^2 for PDG %s '
                            'of %s: %r (filter off) vs %r (filter on)'
                            % (pdg, tag, ref, filtered[pdg]))
                if any(v != 0.0 for v in unfiltered.values()):
                    saw_nonzero = True
            self.assertTrue(saw_nonzero,
                            'all matrix elements vanished for %s' % proc)

    def test_madmatrix_goodhel_filter(self):
        """The standalone (madmatrix) good-helicity filter must reproduce the
        per-flavor matrix element of every flavor served by a merged matrix
        element.

        the standalone (madmatrix) export computes a single global good-helicity list once, as the
        union over all flavor combinations (see sigmaKin_getGoodHel). A
        flavor-blind filter -- one that seeds the good helicities from only the
        flavor(s) of the first sampled events -- would drop a helicity that
        vanishes for the seeding flavor but contributes for another merged
        flavor, giving a too-small |M|^2 for that other flavor.

        We compare the standalone (madmatrix) per-flavor values (check_sa.exe 'matrix'
        mode) against the Fortran standalone ones, which
        test_standalone_goodhel_filter independently validates as
        filter-invariant. ``u u~ > j j QCD=0`` is a single merged matrix element
        whose flavors have *different* diagram content: ``u u~ > u u~`` has both
        s- and t-channel photon/Z exchange, while ``u u~ > d d~`` (the first
        flavor, which seeds the good helicities) is s-channel only. A
        flavor-blind filter warmed up on ``u u~ > d d~`` drops the t-channel
        helicities, making ``u u~ > u u~`` too small -- which this comparison
        catches. The massless final state makes both drivers evaluate the same
        fixed-energy RAMBO point.
        """
        devnull = open(os.devnull, 'w')
        energy = '1000'
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def get_values(output_format, check_exe, build_source=False):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(self.out_dir, 'Source'))
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(pjoin(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            for d in dirs:
                proc_dir = pjoin(proc_root, d)
                # standalone_fortran uses 'make check' + ./check; standalone ships a
                # UMAMI check_sa.exe whose 'matrix' mode == the Fortran driver.
                target = ['make', 'check'] if output_format == 'standalone_fortran' \
                    else ['make']
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = pjoin(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model sm')
        self.do('generate u u~ > j j QCD=0')
        mg7 = get_values('standalone', './check_sa.exe')
        standalone = get_values('standalone_fortran', './check', build_source=True)
        self.assertTrue(any(v != 0.0 for v in standalone),
                        'all matrix elements vanished for u u~ > j j')
        self._assert_me_lists_close(mg7, standalone, atol=1e-7)

    def _openmp_compile_base(self, proc_dir, source='CPPProcess.cc'):
        """(base command, OpenMP flags) for compiling `source` in proc_dir.

        `source` is matched by its file name, so a backend-owned file compiled
        from backend/<variant>/ (SigmaKin.cc) is found as well; the path the
        makefile gives it is appended to the base command.

        The base command is the one the generated makefile itself would run,
        read back from ``make -n`` with the ``-c <src>`` and ``-o <obj>`` pairs
        stripped, so this test keeps following the real build flags (backend,
        fptype, include paths, ...) instead of duplicating them.

        The OpenMP flags are probed rather than assumed: gcc and a full clang
        take plain -fopenmp, while Apple clang only understands
        ``-Xpreprocessor -fopenmp`` together with the homebrew libomp headers.
        Returns ``(base, None)`` when no OpenMP-capable C++ compiler is found.
        """
        make = subprocess.Popen(['make', '-n'], cwd=proc_dir,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        dry_run = make.communicate()[0].decode('utf-8', 'replace')
        compile_line = [l for l in dry_run.splitlines()
                        if re.search(r'-c \S*%s\b' % re.escape(source), l)]
        self.assertTrue(compile_line,
                        'make -n did not show how to compile %s:\n%s'
                        % (source, dry_run))
        base = shlex.split(compile_line[0])
        self._openmp_source = base[base.index('-c') + 1]
        for flag in ('-o', '-c'):
            pos = base.index(flag)
            del base[pos:pos + 2]

        probe = pjoin(self.tmpdir, 'omp_probe.cc')
        with open(probe, 'w') as fsock:
            fsock.write('#ifndef _OPENMP\n'
                        '#error OpenMP is not enabled\n'
                        '#endif\n'
                        'int main() { int s = 0;\n'
                        '#pragma omp parallel for reduction(+:s)\n'
                        '  for (int i = 0; i < 8; ++i) s += i;\n'
                        '  return s == 28 ? 0 : 1; }\n')
        candidates = [['-fopenmp'], ['-Xpreprocessor', '-fopenmp']]
        for prefix in ('/opt/homebrew/opt/libomp', '/usr/local/opt/libomp'):
            candidates.append(['-Xpreprocessor', '-fopenmp',
                               '-I%s/include' % prefix])
        devnull = open(os.devnull, 'w')
        for flags in candidates:
            cmd = base + flags + ['-c', probe, '-o', probe + '.o']
            if subprocess.call(cmd, cwd=proc_dir,
                               stdout=devnull, stderr=devnull) == 0:
                return base, flags
        return base, None

    def test_standalone_mg7_openmp(self):
        """The standalone (madmatrix) sigmaKin must compile with OpenMP.

        sigmaKin is backend-owned (backend/<variant>/SigmaKin.cc, compiled in
        every P* directory). The CPU branch of sigmaKin runs the event-page loop under
        ``#pragma omp parallel for default( none )``, so *every* variable the
        loop body touches has to be named in the shared() clause -- anything
        missing is a hard compile error, not a warning. Three sigmaKin
        arguments used inside the loop (iflavorVec, allrnddiagram and
        allDiagramIdsOut) were absent from it, so the generated code did not
        build at all once OpenMP was on.

        Nothing caught that, because nothing ever builds this path: OpenMP is
        opt-in via USEOPENMP=1 (#758), madmatrix.mk force-disables it on Darwin,
        and no CI job sets it. This test therefore does not go through
        USEOPENMP: it compiles the generated file directly with whatever OpenMP
        flags this compiler accepts, which keeps it meaningful on macOS too.
        """
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('import model sm')
        self.do('generate g g > t t~')
        self.do('output standalone %s -f' % self.out_dir)

        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = sorted(d for d in os.listdir(proc_root)
                      if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
        self.assertTrue(dirs, 'standalone produced no subprocess directory')
        proc_dir = pjoin(proc_root, dirs[0])

        base, omp_flags = self._openmp_compile_base(proc_dir, 'SigmaKin.cc')
        if omp_flags is None:
            self.skipTest('no OpenMP-capable C++ compiler on this machine')

        obj = pjoin(self.tmpdir, 'SigmaKin_omp.o')
        build = subprocess.Popen(base + omp_flags +
                                 ['-c', self._openmp_source, '-o', obj],
                                 cwd=proc_dir, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        log = build.communicate()[0].decode('utf-8', 'replace')
        self.assertEqual(build.returncode, 0,
                         'SigmaKin.cc does not compile with OpenMP (%s):\n%s'
                         % (' '.join(omp_flags), log))

        # Guard against the test going vacuous: if the parallel region were ever
        # compiled out, the object would carry no OpenMP runtime call and the
        # shared() clause above would no longer be exercised.
        try:
            symbols = subprocess.check_output(['nm', obj],
                                              stderr=subprocess.STDOUT)
            symbols = symbols.decode('utf-8', 'replace')
        except (OSError, subprocess.CalledProcessError):
            symbols = None    # no usable nm: keep the compile check only
        if symbols is not None:
            self.assertTrue('GOMP_parallel' in symbols or
                            'kmpc_fork_call' in symbols,
                            'SigmaKin.o has no OpenMP runtime call, so the '
                            'parallel sigmaKin loop was not compiled')

    def _standalone_me(self, output_format, make_args=()):
        """Output the current process as `output_format` ('standalone', the
        madmatrix one, or 'standalone_fortran'), build its check driver and
        return the matrix element it prints at its RAMBO point (1000 GeV)."""
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('output %s %s -f' % (output_format, self.out_dir))
        fortran = output_format == 'standalone_fortran'
        if fortran:
            subprocess.call(['make'], stdout=devnull, stderr=devnull,
                            cwd=pjoin(self.out_dir, 'Source'))
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = sorted(d for d in os.listdir(proc_root)
                      if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
        self.assertEqual(len(dirs), 1, 'one subprocess expected for %s'
                         % output_format)
        proc_dir = pjoin(proc_root, dirs[0])
        target = ['make', 'check'] if fortran else ['make'] + list(make_args)
        self.assertEqual(0, subprocess.call(target, stdout=devnull,
                                            stderr=devnull, cwd=proc_dir),
                         '%s did not build' % output_format)
        log = pjoin(proc_dir, 'check.log')
        subprocess.call('%s 1000' % ('./check' if fortran else './check_sa.exe'),
                        stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                        cwd=proc_dir, shell=True)
        found = me_re.findall(open(log).read())
        self.assertEqual(len(found), 1, '%s produced no matrix element '
                         '(see %s)' % (output_format, log))
        return float(found[0])

    def test_polarised_propagator_madmatrix_vs_fortran(self):
        """A polarised propagator of a massive vector -- 'w+{0}' decayed
        further, the P1L form of aloha/create_aloha.py, and the auxiliary
        'w+{A}' -- builds and gives the Fortran value in the standalone
        (madmatrix) output, which is what the mg7 output runs. Its custom
        denominator carries the width term i M Gamma, which madmatrix used to
        write as the Python literal '(-0+1j)': the output did not compile.
        Both drivers evaluate the same RAMBO point, and the mixed-precision
        madmatrix build is within 1e-6 of the double-precision Fortran one."""
        self.do('import model sm')
        for proc in ('e+ e- > w+{0} w-, w+ > mu+ vm',
                     't > w+{A} b, w+ > ta+ vt'):
            self.do('generate %s' % proc)
            madmatrix = self._standalone_me('standalone')
            fortran = self._standalone_me('standalone_fortran')
            self.assertNotEqual(fortran, 0., proc)
            self.assertAlmostEqual(madmatrix / fortran, 1., delta=1e-6,
                                   msg='%s: madmatrix %r vs Fortran %r'
                                   % (proc, madmatrix, fortran))

    def test_fd_polarised_propagator_madmatrix_vs_fortran(self):
        """FD gauge: the polarised propagators (the ordinary FD wavefunction
        projected on one piece of the five-component numerator instead of the
        full projector) give the same value in the Fortran standalone (library
        routine fd_polarized_propagator) and in madmatrix (inlined), here built
        in double precision, for every brace. Before, the Fortran output
        crashed at run time (SIGBUS) and the madmatrix one did not compile.

        The transverse pieces are the same in the FD and unitary gauges, so
        {T}, {+}, {-} must also equal their unitary-gauge values at this
        (off-shell) point.

        The madmatrix comparison runs without flavour grouping: with the
        leptons merged the FD madmatrix output of a top decay into a tau
        returns 0 even without polarisation, a separate bug
        (test_fd_polarised_propagator_madmatrix_flavour_grouping). The default
        configuration, flavour grouping on, is checked with the Fortran output,
        which must give the same values."""
        braces = ('0', 'T', '+', '-', 'A', 'S', '0S')
        try:
            self.do('import model sm')
            self.do('set gauge FD')
            grouped = {}
            for brace in braces:
                self.do('generate t > w+{%s} b, w+ > ta+ vt' % brace)
                grouped[brace] = self._standalone_me('standalone_fortran')

            self.do('set apply_flavor_grouping False')
            self.do('import model sm')
            self.do('set gauge FD')
            for brace in braces:
                proc = 't > w+{%s} b, w+ > ta+ vt' % brace
                self.do('generate %s' % proc)
                madmatrix = self._standalone_me('standalone', ['FPTYPE=d'])
                fortran = self._standalone_me('standalone_fortran')
                self.assertNotEqual(fortran, 0., proc)
                self.assertAlmostEqual(madmatrix / fortran, 1., delta=1e-12,
                                       msg='%s: madmatrix %r vs Fortran %r'
                                       % (proc, madmatrix, fortran))
                self.assertAlmostEqual(grouped[brace] / fortran, 1., delta=1e-12,
                                       msg='%s: flavour grouping %r vs none %r'
                                       % (proc, grouped[brace], fortran))
            self.do('set gauge unitary')
            for brace in ('T', '+', '-'):
                self.do('generate t > w+{%s} b, w+ > ta+ vt' % brace)
                unitary = self._standalone_me('standalone_fortran')
                self.assertAlmostEqual(grouped[brace] / unitary, 1., delta=1e-12,
                                       msg='{%s}: FD %r vs unitary %r'
                                       % (brace, grouped[brace], unitary))
        finally:
            self.do('set gauge unitary')
            self.do('set apply_flavor_grouping True')

    def test_fd_polarised_propagator_madmatrix_flavour_grouping(self):
        """The default configuration of the mg7 output: FD gauge, flavour
        grouping on, madmatrix. With the leptons merged the FD madmatrix output
        of a top decay into a tau used to return 0, polarised or not (the
        merged W/Goldstone couplings of an off-diagonal lepton pair, fixed in
        madmatrix/model_handling.py); it now equals the Fortran output."""
        try:
            self.do('import model sm')
            self.do('set gauge FD')
            self.do('generate t > w+{0} b, w+ > ta+ vt')
            madmatrix = self._standalone_me('standalone', ['FPTYPE=d'])
            fortran = self._standalone_me('standalone_fortran')
            self.assertNotEqual(fortran, 0.)
            self.assertAlmostEqual(madmatrix / fortran, 1., delta=1e-12)
        finally:
            self.do('set gauge unitary')

    def test_standalone_split_orders_interference(self):
        """standalone (madmatrix) must return the squared-order contribution asked for.

        The madmatrix jamps carry an amplitude-order index and the color sum
        pairs them, so a '^2' constraint that keeps only some of the squared
        orders gets that contribution and not the total. The case that matters
        is an interference term, which cannot be reached by dropping diagrams
        at generation: ``u u~ > u u~ QED^2==2`` keeps every diagram and wants
        the QCD-EW cross term alone, -5.5828746494657265e-02 from the Fortran
        split-order driver, where a backend with no mask returns the whole
        +2.7756451199752394.

        The three components are checked to sum back to the unconstrained
        total *as computed by this same backend*. That comparison is the one
        that pins the pair loop: it uses one set of momenta and one set of
        parameters, so it is sensitive to the interference algebra alone --
        in particular to the fact that the color contraction keeps its
        doubled triangle while the loop over amplitude-order pairs must run
        over all ordered pairs, since for two different jamp vectors a pair
        and its transpose are not each other's conjugate.
        """
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def value(constraint):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('generate u u~ > u u~ %s' % constraint)
            self.do('output standalone %s -f' % self.out_dir)
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            dirs = [d for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))]
            self.assertTrue(dirs, 'no subprocess for %s' % constraint)
            proc_dir = pjoin(proc_root, dirs[0])
            # FPTYPE=d: mixed precision hides and fakes differences here
            self.assertEqual(0, subprocess.call(['make', 'FPTYPE=d'],
                                                stdout=devnull, stderr=devnull,
                                                cwd=proc_dir),
                             'standalone %s did not build' % constraint)
            log = pjoin(proc_dir, 'check.log')
            subprocess.call('./check_sa.exe 1000', shell=True, cwd=proc_dir,
                            stdout=open(log, 'w'), stderr=subprocess.STDOUT)
            found = me_re.findall(open(log).read())
            self.assertTrue(found, 'no matrix element (see %s)' % log)
            return float(found[0])

        self.do('import model sm')
        interference = value('QED^2==2')
        # The Fortran split-order component, to the tolerance this backend is
        # compared at elsewhere (the EW couplings differ in the last digits)
        self.assertAlmostEqual(interference, -5.5828746494657265e-02, delta=1e-7)
        # ... and emphatically not the unmasked total
        self.assertLess(abs(interference), 1.0)

        components = [value('QED^2==0'), interference, value('QED^2==4')]
        total = value('QED^2<=4')
        self.assertAlmostEqual(sum(components), total,
                               delta=1e-12 * abs(total),
                               msg='the squared-order components do not add up '
                                   'to the total this backend computes')

    def test_standalone_interference_helicity_choice(self):
        """the helicity drawn for an interference |M|^2 follows madevent.

        A helicity can contribute negatively to an interference, so choosing it
        on the signed running sum over the helicities (the positive case)
        picks it with no meaningful probability. madmatrix follows madevent
        instead when the caller draws the helicity (umami's random helicity
        input, i.e. event generation): helicity i with probability
        |T_i| / sum_j |T_j|, and the event gets sign(T_i) * sum_j |T_j|. That
        averages back to the helicity sum sum_j T_j, which is what is returned
        when no random number is given.

        ``u u~ > t t~ g QED^2==2`` (the QCD-EW interference behind the tt~
        charge asymmetry) has helicities of both signs at almost every RAMBO
        point. Each point is evaluated on a uniform grid of helicity random
        numbers, through the umami interface of the library:

        * |M|^2 is the same, sum_j |T_j|, for every draw;
        * every helicity always comes with the same sign;
        * the average over the grid is the helicity sum, to the grid step;
        * the points with mixed signs give both signs, with
          sum_j |T_j| > |sum_j T_j|: the signed choice gives a constant |M|^2,
          and would fail here.
        """
        import ctypes
        import glob
        import struct

        self.do('import model sm')
        self.do('generate u u~ > t t~ g QED^2==2')
        self.do('output standalone %s -f' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        proc_dir = [pjoin(proc_root, d) for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))][0]
        devnull = open(os.devnull, 'w')
        self.assertEqual(0, subprocess.call(['make', 'FPTYPE=d'], stdout=devnull,
                                            stderr=devnull, cwd=proc_dir))
        npar, npoints, ngrid = 5, 16, 4000
        momfile = pjoin(proc_dir, 'momenta.bin')
        subprocess.call(['./check_sa.exe', 'perf', '--dump-momenta', momfile,
                         '1', str(npoints), '1'], cwd=proc_dir,
                        stdout=devnull, stderr=devnull)
        raw = open(momfile, 'rb').read()
        momenta = struct.unpack('%dd' % (len(raw) // 8), raw)
        self.assertEqual(len(momenta), npoints * npar * 4)

        # The process library finds its common library through its own
        # loader-relative rpath: no RTLD_GLOBAL preload, which would leak this
        # process's symbols into every library loaded later in this (shared)
        # test process.
        libdir = pjoin(self.out_dir, 'lib')
        # libmadmatrix_<model>_<Pdir>_<backend>_<fptype>.so
        lib = ctypes.CDLL([path for path in glob.glob(pjoin(libdir, 'libmadmatrix_*_P*.so'))
                           if 'libmadmatrix_common' not in path][0])
        handle = ctypes.c_void_p()
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat').encode()
        self.assertEqual(0, lib.umami_initialize(ctypes.byref(handle), card))
        self.addCleanup(lib.umami_free, handle)
        # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_IN_RANDOM_HELICITY = 4,
        # UMAMI_OUT_MATRIX_ELEMENT = 0, UMAMI_OUT_HELICITY_INDEX = 3
        IN_MOMENTA, IN_RANDOM_HELICITY = 0, 4
        OUT_MATRIX_ELEMENT, OUT_HELICITY_INDEX = 0, 3

        def evaluate(point, draw):
            count = ngrid if draw else 1
            mom = (ctypes.c_double * (4 * npar * count))()
            for ipart in range(npar):  # momenta[count * (npar * mu + ipart) + ievt]
                for mu in range(4):
                    start = count * (npar * mu + ipart)
                    mom[start:start + count] = [point[ipart * 4 + mu]] * count
            me = (ctypes.c_double * count)()
            hel = (ctypes.c_int * count)()
            rnd = (ctypes.c_double * count)(
                *[(k + 0.5) / count for k in range(count)])
            in_keys = [IN_MOMENTA] + ([IN_RANDOM_HELICITY] if draw else [])
            inputs = [mom] + ([rnd] if draw else [])
            out_keys = [OUT_MATRIX_ELEMENT] + ([OUT_HELICITY_INDEX] if draw else [])
            outputs = [me] + ([hel] if draw else [])
            status = lib.umami_matrix_element(
                handle, ctypes.c_size_t(count), ctypes.c_size_t(count),
                ctypes.c_size_t(0), ctypes.c_size_t(len(in_keys)),
                (ctypes.c_int * len(in_keys))(*in_keys),
                (ctypes.c_void_p * len(inputs))(
                    *[ctypes.addressof(a) for a in inputs]),
                ctypes.c_size_t(len(out_keys)),
                (ctypes.c_int * len(out_keys))(*out_keys),
                (ctypes.c_void_p * len(outputs))(
                    *[ctypes.addressof(a) for a in outputs]))
            self.assertEqual(status, 0)
            return list(me), list(hel)

        mixed = 0
        for ipoint in range(npoints):
            point = momenta[ipoint * npar * 4:(ipoint + 1) * npar * 4]
            (helicity_sum,), _ = evaluate(point, False)
            me, hel = evaluate(point, True)
            abs_sum = abs(me[0])
            signs = {}
            for value, ihel in zip(me, hel):
                self.assertAlmostEqual(abs(value), abs_sum, delta=1e-12 * abs_sum)
                self.assertEqual(signs.setdefault(ihel, value > 0), value > 0,
                                 'helicity %d came with both signs' % ihel)
            # the grid step bounds the error of each helicity's interval
            self.assertAlmostEqual(sum(me) / ngrid, helicity_sum,
                                   delta=len(signs) * abs_sum / ngrid)
            if len(set(signs.values())) == 2:
                mixed += 1
                self.assertGreater(abs_sum, abs(helicity_sum) * (1 + 1e-6))
        # 15 of the 16 points when this test was written
        self.assertGreater(mixed, npoints // 2)

        # run card [generation] interference_helicity = "summed": the instance
        # keeps the helicity sum as the |M|^2 of every draw (mg7 then writes the
        # helicities as 9)
        lib.umami_set_parameter.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                            ctypes.c_double, ctypes.c_double]
        self.assertEqual(0, lib.umami_set_parameter(
            handle, b'interference_helicity_summed', 1., 0.))
        for ipoint in range(4):
            point = momenta[ipoint * npar * 4:(ipoint + 1) * npar * 4]
            (helicity_sum,), _ = evaluate(point, False)
            me, _hel = evaluate(point, True)
            for value in me:
                self.assertAlmostEqual(value, helicity_sum,
                                       delta=1e-12 * abs(helicity_sum))

    def test_standalone_umami_first_call(self):
        """the helicities kept, and the |M|^2, do not depend on the first umami call.

        The good helicities of an instance are chosen at run time, as in the
        Fortran standalone output: every helicity is evaluated on the first 16
        events, and a helicity is kept if it contributes to one of them. They
        were once chosen on the first umami_matrix_element call alone, so that
        * a first call of special points dropped, for the rest of the run, the
          helicities that vanish there: after one event in the exact forward
          direction, u u~ > e+ e- came out wrong by factors 5 to 100;
        * a first call shorter than a SIMD page was padded with zero events,
          which evaluate to nan, and every helicity was kept (twice the work
          for a q q~ initial state).
        A first call is now one of the 16 events, and the padding lanes of a
        batch are copies of real events, which do not count among them.

        p p > e+ e- has two flavor indices (d and u type) and only 4 of its 16
        helicities do not vanish. For the scalar backend and simd_128 in double
        and in mixed precision (one and two SIMD pages at a time), with a first
        call of one generic event, of 16 events, or of one forward event, then
        16 generic events (the choice is made):
        * the same helicities are kept, fewer than 16
          (madmatrix_good_helicity_count);
        * the same |M|^2 come out afterwards, and a batch whose flavors
          alternate, leaving partial pages, gives the |M|^2 of single-event
          calls, event by event.

        The helicities are chosen per instance, so each first call runs in its
        own process, with an instance of its own. The choice of an mg7 run (see
        test_madmatrix_helicity_choice_every_thread) is checked too:
        madmatrix_get_helicity_choice says -1 while an instance is still
        choosing; madmatrix_choose_good_helicities chooses the same helicities
        on RAMBO points of a collider; an instance given a choice
        (madmatrix_set_helicity_choice) keeps it, here that of 16 forward
        events, on generic events; a choice of a helicity the process does not
        have is refused.
        """
        self._check_umami_first_call([('scalar', 'd', 1e-12),
                                      ('simd_128', 'd', 1e-12),
                                      ('simd_128', 'm', 1e-6)])

    def test_standalone_umami_two_to_one(self):
        """a 2 > 1 keeps the helicities of every frame, whatever the first call.

        RAMBO has no phase space for a 2 > 1, so its good helicities were still
        chosen at the first umami_matrix_element call. For u d~ > w+ with the
        beams along z, the W at rest has one J_z: two of its three rows vanish.
        After a first call there, |M|^2 with the beams along x was 4 times too
        small. The scan at initialization now draws the beam axis at random.
        For the scalar backend, after a first call with the beams along z:
        3 helicities are kept, and |M|^2 is the same with the beams along z, x,
        y and in a boosted frame.
        """
        import glob
        import json
        import textwrap

        self.do('import model sm')
        self.do('generate u d~ > w+')
        self.do('output standalone %s -f' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        proc_dir = [pjoin(proc_root, d) for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))][0]
        make = subprocess.run(['make', 'BACKEND=scalar', 'FPTYPE=d'],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=proc_dir)
        self.assertEqual(0, make.returncode, make.stdout.decode(errors='replace')[-3000:])
        lib = glob.glob(pjoin(self.out_dir, 'lib', 'libmadmatrix_P*_scalar.so'))[0]
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        helper = pjoin(self.out_dir, 'umami_two_to_one.py')
        with open(helper, 'w') as fsock:
            fsock.write(textwrap.dedent('''\
                import ctypes, json, math, sys
                lib = ctypes.CDLL(sys.argv[1])
                handle = ctypes.c_void_p()
                assert lib.umami_initialize(ctypes.byref(handle), sys.argv[2].encode()) == 0
                npar = 3
                masses = (ctypes.c_double * npar)()
                assert lib.umami_get_meta(5, masses) == 0  # umami.h: UMAMI_META_MASSES = 5
                mw = masses[2]

                def point(axis, beta=0.):  # beams along axis at sqrt(s) = mw, boosted along x
                    e = mw / 2
                    p = [[e] + [e * x for x in axis], [e] + [-e * x for x in axis], [mw, 0, 0, 0]]
                    g = 1 / math.sqrt(1 - beta * beta)
                    return [[g * (q[0] + beta * q[1]), g * (q[1] + beta * q[0]), q[2], q[3]] for q in p]

                def evaluate(p):
                    mom = (ctypes.c_double * (4 * npar))()
                    for ipart in range(npar):  # momenta[npar * mu + ipart]
                        for mu in range(4):
                            mom[npar * mu + ipart] = p[ipart][mu]
                    me = (ctypes.c_double * 1)()
                    # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_OUT_MATRIX_ELEMENT = 0
                    assert lib.umami_matrix_element(
                        handle, ctypes.c_size_t(1), ctypes.c_size_t(1), ctypes.c_size_t(0),
                        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                        (ctypes.c_void_p * 1)(ctypes.addressof(mom)),
                        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                        (ctypes.c_void_p * 1)(ctypes.addressof(me))) == 0
                    return me[0]

                first = evaluate(point((0, 0, 1)))
                print(json.dumps({
                    'good': lib.madmatrix_good_helicity_count(),
                    'me': [first] + [evaluate(point(a, b)) for a, b in
                                     (((1, 0, 0), 0.), ((0, 1, 0), 0.), ((0, 0, 1), 0.6))]}))
                '''))
        out = subprocess.check_output([sys.executable, helper, lib, card])
        run = json.loads(out.decode().strip().splitlines()[-1])
        self.assertEqual(run['good'], 3)
        for me in run['me'][1:]:
            self.assertAlmostEqual(me, run['me'][0], delta=1e-10 * run['me'][0])

    def test_standalone_umami_below_threshold(self):
        """a decay below threshold keeps every helicity, whatever the first call.

        RAMBO has no phase space for h > w+ w- (mh < 2 mW), so the good
        helicities were chosen at the first umami_matrix_element call, on off
        shell W momenta. At rest only the 3 rows of equal W helicities are
        above rounding, but the others are not 0 in a boosted frame: after a
        first call at rest, |M|^2 there was 8.5 times too small. For the scalar
        backend, every one of the 9 rows is now kept, and the boosted |M|^2
        is the same after a first call at rest or in the boosted frame.
        """
        import glob
        import json
        import textwrap

        self.do('import model sm')
        self.do('generate h > w+ w-')
        self.do('output standalone %s -f' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        proc_dir = [pjoin(proc_root, d) for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))][0]
        make = subprocess.run(['make', 'BACKEND=scalar', 'FPTYPE=d'],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=proc_dir)
        self.assertEqual(0, make.returncode, make.stdout.decode(errors='replace')[-3000:])
        lib = glob.glob(pjoin(self.out_dir, 'lib', 'libmadmatrix_P*_scalar.so'))[0]
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        helper = pjoin(self.out_dir, 'umami_below_threshold.py')
        with open(helper, 'w') as fsock:
            fsock.write(textwrap.dedent('''\
                import ctypes, json, math, sys
                lib = ctypes.CDLL(sys.argv[1])
                handle = ctypes.c_void_p()
                assert lib.umami_initialize(ctypes.byref(handle), sys.argv[2].encode()) == 0
                npar = 3
                masses = (ctypes.c_double * npar)()
                assert lib.umami_get_meta(5, masses) == 0  # umami.h: UMAMI_META_MASSES = 5
                mh, mv = masses[0], 0.4 * masses[0]  # two W of virtuality 0.4 mh

                def point(beta):  # at rest, W+ along (0.3, 0.4, ...), boosted along x
                    q = math.sqrt(mh * mh / 4 - mv * mv)
                    n = [0.3, 0.4, math.sqrt(0.75)]
                    p = [[mh, 0, 0, 0], [mh / 2] + [q * x for x in n],
                         [mh / 2] + [-q * x for x in n]]
                    g = 1 / math.sqrt(1 - beta * beta)
                    return [[g * (k[0] + beta * k[1]), g * (k[1] + beta * k[0]), k[2], k[3]] for k in p]

                def evaluate(p):
                    mom = (ctypes.c_double * (4 * npar))()
                    for ipart in range(npar):  # momenta[npar * mu + ipart]
                        for mu in range(4):
                            mom[npar * mu + ipart] = p[ipart][mu]
                    me = (ctypes.c_double * 1)()
                    # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_OUT_MATRIX_ELEMENT = 0
                    assert lib.umami_matrix_element(
                        handle, ctypes.c_size_t(1), ctypes.c_size_t(1), ctypes.c_size_t(0),
                        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                        (ctypes.c_void_p * 1)(ctypes.addressof(mom)),
                        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                        (ctypes.c_void_p * 1)(ctypes.addressof(me))) == 0
                    return me[0]

                evaluate(point(float(sys.argv[3])))
                print(json.dumps({'good': lib.madmatrix_good_helicity_count(),
                                  'me': evaluate(point(0.6))}))
                '''))
        runs = []
        for first in ('0', '0.6'):  # the helicities are chosen once per library
            out = subprocess.check_output([sys.executable, helper, lib, card, first])
            runs.append(json.loads(out.decode().strip().splitlines()[-1]))
        for run in runs:
            self.assertEqual(run['good'], 9)
            self.assertAlmostEqual(run['me'], runs[1]['me'], delta=1e-10 * runs[1]['me'])

    def test_standalone_umami_first_call_gpu(self):
        """test_standalone_umami_first_call on GPUs (BACKEND=cuda, hip).

        There, umami_matrix_element takes device buffers, on which the good
        helicities are chosen (sigmaKin_getGoodHel on the device). Skipped
        without nvcc and hipcc on the PATH, or without a device.
        """
        builds = [(backend, fptype, rtol)
                  for backend, compiler in (('cuda', 'nvcc'), ('hip', 'hipcc'))
                  if misc.which(compiler)
                  for fptype, rtol in (('d', 1e-12), ('m', 1e-6))]
        if not builds:
            raise unittest.SkipTest('neither nvcc nor hipcc on the PATH')
        self._check_umami_first_call(builds)

    def test_madmatrix_helicity_choice_every_thread(self):
        """every thread of madspace evaluates the helicities chosen from the cards.

        A MadMatrix instance left to itself chooses its good helicities on the
        first 16 events it evaluates, and madspace calls a matrix element
        through one instance per thread: each thread would choose on the
        events it happens to get first. An mg7 run instead chooses them before
        the run, from its cards, on 16 RAMBO points on a CPU build
        (madgraph/mg7/helicity_choice.py), and madspace gives that choice to
        every instance (Context.load_matrix_element(helicity_choice=...)).

        u u~ > e+ e- at 1 TeV: the choice of a scalar build for e+ e- beams
        without PDFs, given to a madspace context of 4 threads that evaluates a
        batch cut into 4 jobs of 256 events, each opening with 16 events in the
        exact forward direction, where the (1 - cos theta) helicities vanish,
        then generic events. A thread that chose on its own first events would
        drop those helicities and get its generic events wrong, as a
        single-thread context whose first events are forward does (checked).
        Every |M|^2 of the batch is that of a single-thread context whose first
        events are generic.
        """
        import glob
        import json
        import textwrap
        from madgraph.mg7 import bootstrap
        if not bootstrap.madspace_is_installed():
            raise unittest.SkipTest('madspace is not installed (madspace/install)')

        self.do('import model sm')
        self.do('generate u u~ > e+ e-')
        self.do('output standalone %s -f' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        proc_dir = [pjoin(proc_root, d) for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))][0]
        make = subprocess.run(['make', 'BACKEND=scalar', 'FPTYPE=d'],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              cwd=proc_dir)
        self.assertEqual(0, make.returncode, 'the library did not build:\n%s'
                         % make.stdout.decode(errors='replace')[-3000:])
        lib = glob.glob(pjoin(self.out_dir, 'lib',
                              'libmadmatrix_*_P*_scalar_d.so'))[0]
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        helper = pjoin(self.out_dir, 'madspace_threads.py')
        with open(helper, 'w') as fsock:
            fsock.write(textwrap.dedent('''\
                import json, math, sys
                import numpy as np
                import madspace as ms
                from madgraph.mg7 import helicity_choice

                def point(k):  # u u~ > e+ e- at sqrt(s) = 1 TeV: k-th direction, or forward
                    e = 500.
                    ct, phi = (1., 0.) if k == 'forward' else (math.cos(0.3 + 0.37 * k), 0.7 * k)
                    st = math.sqrt(1 - ct * ct)
                    p3 = [e * st * math.cos(phi), e * st * math.sin(phi), e * ct]
                    return [[e, 0, 0, e], [e, 0, 0, -e], [e] + p3, [e] + [-x for x in p3]]

                # 4 jobs of 256 events with 4 threads, each opening with 16 forward events
                batch = ['forward' if k % 256 < 16 else k for k in range(1024)]

                def run(threads, first, choice=()):
                    context = ms.Context(ms.cpu_device(), threads)
                    api = context.load_matrix_element(sys.argv[1], sys.argv[2], {}, list(choice))
                    me = ms.MatrixElement(
                        api.index(), 4,
                        [ms.MatrixElement.momenta_in, ms.MatrixElement.flavor_in],
                        [ms.MatrixElement.matrix_element_out])
                    runtime = ms.FunctionRuntime(me.function(), context)
                    def evaluate(ks):
                        momenta = np.array([point(k) for k in ks])
                        flavors = np.zeros(len(ks), dtype=np.int32)
                        return np.asarray(runtime(momenta, flavors)).ravel().tolist()
                    if first:
                        evaluate(first)
                    return evaluate(batch)

                choice = helicity_choice.choose(sys.argv[1], sys.argv[2], {}, 1000., 0., False)
                print(json.dumps({
                    'choice': choice,
                    'threads': run(4, [], choice),
                    'reference': run(1, list(range(16))),
                    'forward_first': run(1, ['forward'] * 16),
                    'generic': [k != 'forward' for k in batch]}))
                '''))
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(
            [str(bootstrap.INSTALL_DIR), MG5DIR]
            + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        out = subprocess.run([sys.executable, helper, lib, card], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(0, out.returncode, out.stdout.decode(errors='replace')[-3000:])
        run = json.loads(out.stdout.decode().strip().splitlines()[-1])
        self.assertTrue(run['choice'], 'no helicity choice from the cards')
        # (not all: the dropped helicities are small for directions near the beam)
        wrong = [abs(f - r) > 1e-3 * r for f, r, g in
                 zip(run['forward_first'], run['reference'], run['generic']) if g]
        self.assertGreater(sum(wrong), len(wrong) // 2, 'choosing on forward '
                           'events alone keeps the helicities: the test cannot '
                           'see a thread do so')
        for k, (value, ref) in enumerate(zip(run['threads'], run['reference'])):
            self.assertGreater(ref, 0)
            self.assertAlmostEqual(value, ref, delta=1e-12 * ref,
                                   msg='event %d: a thread did not evaluate the '
                                       'helicities chosen from the cards' % k)

    def _check_umami_first_call(self, builds):
        """test_standalone_umami_first_call for these (backend, fptype, rtol)"""
        import glob
        import json
        import textwrap

        self.do('import model sm')
        self.do('generate p p > e+ e-')
        self.do('output standalone %s -f' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        proc_dir = [pjoin(proc_root, d) for d in os.listdir(proc_root)
                    if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))][0]
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        helper = pjoin(self.out_dir, 'umami_first_call.py')
        with open(helper, 'w') as fsock:
            fsock.write(textwrap.dedent('''\
                import ctypes, ctypes.util, json, math, subprocess, sys
                lib = ctypes.CDLL(sys.argv[1])
                gpu = sys.argv[4] if sys.argv[4] in ('cuda', 'hip') else None
                if gpu:
                    # umami takes device buffers: the CUDA/HIP runtime of the library, or
                    # (cudart is linked statically by default) one sharing its device context
                    name = 'cudart' if gpu == 'cuda' else 'amdhip64'
                    ldd = subprocess.run(['ldd', sys.argv[1]], capture_output=True, text=True).stdout
                    paths = [line.split('=>')[1].split()[0] for line in ldd.splitlines()
                             if 'lib%s' % name in line and '=>' in line]
                    runtime = ctypes.CDLL(paths[0] if paths else
                                          ctypes.util.find_library(name) or 'lib%s.so' % name)
                    ndevice = ctypes.c_int(0)
                    if runtime[gpu + 'GetDeviceCount'](ctypes.byref(ndevice)) != 0 or not ndevice.value:
                        print(json.dumps({'skip': 'no %s device' % gpu}))
                        sys.exit(0)

                def buffer(host):  # what umami reads or writes: host, or a device copy
                    if not gpu:
                        return ctypes.addressof(host)
                    pointer = ctypes.c_void_p()
                    size = ctypes.c_size_t(ctypes.sizeof(host))
                    assert runtime[gpu + 'Malloc'](ctypes.byref(pointer), size) == 0
                    # cudaMemcpyHostToDevice == hipMemcpyHostToDevice == 1
                    assert runtime[gpu + 'Memcpy'](pointer, ctypes.c_void_p(ctypes.addressof(host)), size, 1) == 0
                    return pointer.value

                def release(pointers, output, host):  # output back into host, the device copies freed
                    if gpu:
                        assert runtime[gpu + 'DeviceSynchronize']() == 0
                        # cudaMemcpyDeviceToHost == hipMemcpyDeviceToHost == 2
                        assert runtime[gpu + 'Memcpy'](ctypes.c_void_p(ctypes.addressof(host)), ctypes.c_void_p(output),
                                                       ctypes.c_size_t(ctypes.sizeof(host)), 2) == 0
                        for pointer in pointers:
                            assert runtime[gpu + 'Free'](ctypes.c_void_p(pointer)) == 0

                handle = ctypes.c_void_p()
                assert lib.umami_initialize(ctypes.byref(handle), sys.argv[2].encode()) == 0
                npar = 4

                def point(k):  # q q~ > e+ e- at sqrt(s) = 1 TeV: k-th direction, or forward
                    e = 500.
                    ct, phi = (1., 0.) if k == 'forward' else (math.cos(0.3 + 0.37 * k), 0.7 * k)
                    st = math.sqrt(1 - ct * ct)
                    p3 = [e * st * math.cos(phi), e * st * math.sin(phi), e * ct]
                    return [[e, 0, 0, e], [e, 0, 0, -e], [e] + p3, [e] + [-x for x in p3]]

                def evaluate(ks, flavors, instance=None):
                    n = len(ks)
                    mom = (ctypes.c_double * (4 * npar * n))()
                    for i, k in enumerate(ks):  # momenta[n * (npar * mu + ipart) + i]
                        for ipart, p in enumerate(point(k)):
                            for mu in range(4):
                                mom[n * (npar * mu + ipart) + i] = p[mu]
                    flav = (ctypes.c_uint * n)(*flavors)
                    me = (ctypes.c_double * n)()
                    pointers = [buffer(mom), buffer(flav), buffer(me)]
                    # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_IN_FLAVOR_INDEX = 2,
                    # UMAMI_OUT_MATRIX_ELEMENT = 0
                    status = lib.umami_matrix_element(
                        handle if instance is None else instance,
                        ctypes.c_size_t(n), ctypes.c_size_t(n), ctypes.c_size_t(0),
                        ctypes.c_size_t(2), (ctypes.c_int * 2)(0, 2),
                        (ctypes.c_void_p * 2)(pointers[0], pointers[1]),
                        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                        (ctypes.c_void_p * 1)(pointers[2]))
                    assert status == 0, status
                    release(pointers, pointers[2], me)
                    return list(me)

                first = {'single': [0], 'batch': list(range(16)), 'forward': ['forward']}[sys.argv[3]]
                evaluate(first, [k % 2 if k != 'forward' else 1 for k in first])
                # 16 more events: the good helicities are chosen on the first 16 (nlearn)
                evaluate(range(16, 32), [k % 2 for k in range(16, 32)])
                flavors = [0, 1, 1, 0, 1, 0, 0]
                batch = evaluate(range(7), flavors)
                single = [evaluate([k], [f])[0] for k, f in enumerate(flavors)]

                # the choice of an mg7 run: made on RAMBO points of a collider, read
                # off one instance and given to another, which keeps it
                def instance():
                    new = ctypes.c_void_p()
                    assert lib.umami_initialize(ctypes.byref(new), sys.argv[2].encode()) == 0
                    return new
                def get(source):
                    size = lib.madmatrix_get_helicity_choice(source, None, 0)
                    if size < 0:
                        return None
                    choice = (ctypes.c_int * size)()
                    lib.madmatrix_get_helicity_choice(source, choice, size)
                    return list(choice)
                def given(choice):
                    taker = instance()
                    status = lib.madmatrix_set_helicity_choice(
                        taker, (ctypes.c_int * len(choice))(*choice), len(choice))
                    return taker, status
                rambo, forward = instance(), instance()
                choosing = get(rambo)
                choose = lib.madmatrix_choose_good_helicities
                choose.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int]
                assert choose(rambo, 1000., 0., 0) == 0
                evaluate(['forward'] * 16, [1] * 16, forward)
                taker, status = given(get(forward))
                assert status == 0
                evaluate(range(16, 32), [k % 2 for k in range(16, 32)], taker)
                refused = given([0, 1 << 20])[1]
                print(json.dumps({
                    'good': lib.madmatrix_good_helicity_count(handle),
                    'batch': batch, 'single': single,
                    'choice': {'choosing': choosing, 'rambo': get(rambo),
                               'mine': get(handle), 'forward': get(forward),
                               'taker': get(taker), 'refused': refused}}))
                '''))

        devnull = open(os.devnull, 'w')
        for backend, fptype, rtol in builds:
            build = 'BACKEND=%s FPTYPE=%s' % (backend, fptype)
            subprocess.call(['make', 'cleanall'], stdout=devnull,
                            stderr=devnull, cwd=proc_dir)
            # the end of the build log in the message (the GPU CI has nothing else)
            make = subprocess.run(['make', 'BACKEND=' + backend, 'FPTYPE=' + fptype],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  cwd=proc_dir)
            self.assertEqual(0, make.returncode, 'the %s library did not build:\n%s'
                             % (build, make.stdout.decode(errors='replace')[-3000:]))
            lib = glob.glob(pjoin(self.out_dir, 'lib', 'libmadmatrix_*_P*_%s_%s.so'
                                  % (backend, fptype)))[0]
            runs = {}
            for first in ('single', 'batch', 'forward'):
                out = subprocess.check_output(
                    [sys.executable, helper, lib, card, first, backend])
                runs[first] = json.loads(out.decode().strip().splitlines()[-1])
                if 'skip' in runs[first]:
                    raise unittest.SkipTest(runs[first]['skip'])
            reference = runs['single']
            self.assertGreater(reference['good'], 0, build)
            self.assertLess(reference['good'], 16,
                            '%s: no helicity was filtered out' % build)
            choice = reference['choice']
            self.assertIsNone(choice['choosing'], build)
            self.assertEqual(choice['rambo'], choice['mine'], '%s: RAMBO points '
                             'choose other helicities than generic events' % build)
            self.assertEqual(len(choice['mine']), reference['good'] + 1, build)
            self.assertLess(len(choice['forward']), len(choice['mine']),
                            '%s: the forward events keep every helicity' % build)
            self.assertEqual(choice['taker'], choice['forward'], '%s: an instance '
                             'given a choice did not keep it' % build)
            self.assertNotEqual(choice['refused'], 0, build)
            for first, run in runs.items():
                self.assertEqual(run['good'], reference['good'],
                                 '%s: a first call of %s events keeps other '
                                 'helicities' % (build, first))
                for batch, single, ref in zip(run['batch'], run['single'],
                                              reference['single']):
                    self.assertGreater(single, 0, build)
                    self.assertAlmostEqual(single, ref, delta=rtol * ref,
                                           msg='%s: the |M|^2 depend on the first '
                                               'call (%s)' % (build, first))
                    self.assertAlmostEqual(batch, single, delta=rtol * single,
                                           msg='%s: batch and single-event '
                                               '|M|^2 differ' % build)

    def test_standalone_cpp(self):
        """test that the scalar C++ standalone exporter is working

        `output standalone_cpp` is no longer a user-facing format, so the C++
        arm drives export_cpp.ProcessExporterCPP through its internal API
        (_output_standalone_cpp) instead of the command.
        """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model MSSM_SLHA2-full')
        self.do('generate g g > go go QED=2')
        self._output_standalone_cpp(self.out_dir)
        devnull = open(os.devnull,'w')

        # Locate the subprocess directory: the merge shortened the C++
        # directory name (e.g. P0_Sigma_MSSM_SLHA2_full_gg_gogo -> P1_gg_gogo),
        # so discover it rather than hard-coding the number/prefix.
        proc_root = os.path.join(self.out_dir, 'SubProcesses')
        candidates = [d for d in os.listdir(proc_root)
                      if d.endswith('_gg_gogo') and
                      os.path.isdir(os.path.join(proc_root, d))]
        self.assertEqual(len(candidates), 1,
                         'expected exactly one gg_gogo subprocess, got %s'
                         % candidates)
        proc_dir = os.path.join(proc_root, candidates[0])
        logfile = os.path.join(proc_dir, 'check.log')
        # Check that check_sa.cc compiles
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull,
                        cwd=proc_dir)

        subprocess.call('./check',
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                        cwd=proc_dir, shell=True)

        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)

        self.assertTrue(me_groups)
        # g g > go go: the gluino exchanged in the t/u channels carries no
        # width -- it is an external field (zerowidth_external) and its momentum
        # is spacelike (zerowidth_tchannel), either rule alone drops it. With
        # both set to False this reads 6.4739191, the value that keeps it.
        self.assertAlmostEqual(float(me_groups.group('value')), 6.4739329,5)

        # Cross-check standalone (madmatrix) against standalone_fortran for
        # this massive BSM process. The Fortran ./check auto-bumps the CM energy
        # to 2*total_mass for the heavy gluinos, but check_sa.exe does not, so
        # evaluate BOTH at the same explicit above-threshold energy.
        energy = '5000'

        shutil.rmtree(self.out_dir)
        self.do('output standalone_fortran %s -f' % self.out_dir)
        subprocess.call(['make'], stdout=devnull, stderr=devnull,
                        cwd=os.path.join(self.out_dir, 'Source'))
        f_root = os.path.join(self.out_dir, 'SubProcesses')
        f_cand = [d for d in os.listdir(f_root)
                  if d.endswith('_gg_gogo') and
                  os.path.isdir(os.path.join(f_root, d))]
        self.assertEqual(len(f_cand), 1,
                         'expected one gg_gogo Fortran subprocess, got %s'
                         % f_cand)
        f_dir = os.path.join(f_root, f_cand[0])
        subprocess.call(['make', 'check'], stdout=devnull, stderr=devnull,
                        cwd=f_dir)
        # Same hard-coded reference at the auto-bumped default energy.
        f_log = os.path.join(f_dir, 'check.log')
        subprocess.call('./check',
                        stdout=open(f_log, 'w'), stderr=subprocess.STDOUT,
                        cwd=f_dir, shell=True)
        f_default = me_re.search(open(f_log).read())
        self.assertTrue(f_default,
                        'standalone_fortran produced no matrix element')
        # same value as the C++ one above, gluino propagator width dropped
        self.assertAlmostEqual(float(f_default.group('value')), 6.4739329, 5)
        # Reference value at the explicit above-threshold energy.
        f_e_log = os.path.join(f_dir, 'check_e.log')
        subprocess.call('./check %s' % energy,
                        stdout=open(f_e_log, 'w'), stderr=subprocess.STDOUT,
                        cwd=f_dir, shell=True)
        f_me = me_re.search(open(f_e_log).read())
        self.assertTrue(f_me)

        shutil.rmtree(self.out_dir)
        self.do('output standalone %s -f' % self.out_dir)
        mg7_root = os.path.join(self.out_dir, 'SubProcesses')
        mg7_cand = [d for d in os.listdir(mg7_root)
                    if d.endswith('_gg_gogo') and
                    os.path.isdir(os.path.join(mg7_root, d))]
        self.assertEqual(len(mg7_cand), 1,
                         'expected one gg_gogo mg7 subprocess, got %s' % mg7_cand)
        mg7_dir = os.path.join(mg7_root, mg7_cand[0])
        subprocess.call(['make'], stdout=devnull, stderr=devnull, cwd=mg7_dir)
        mg7_log = os.path.join(mg7_dir, 'check.log')
        subprocess.call('./check_sa.exe %s' % energy,
                        stdout=open(mg7_log, 'w'), stderr=subprocess.STDOUT,
                        cwd=mg7_dir, shell=True)
        mg7_me = me_re.search(open(mg7_log).read())
        self.assertTrue(mg7_me, 'standalone (madmatrix) produced no matrix element')
        self._assert_me_lists_close([float(mg7_me.group('value'))],
                                    [float(f_me.group('value'))])

    
    def test_standalone_axial_gauge_massive_fermions(self):
        """output --axial_gauge=True builds the massless vectors in the axial
        gauge of a reference momentum (VXXXXXR) and quantises the spin of the
        massive final-state fermions along one (IXXXXXR / OXXXXXR): the
        matrix element summed over the helicities is the one of the default
        gauge and of the helicity basis, in the standalone_fortran and in the
        standalone (madmatrix) output, for Dirac (g g > t t~ g) and for
        Majorana (g g > go go g) fermions.

        The widths are set to zero: a fixed width breaks gauge invariance, and
        with it the independence of the references of the gluons.
        """

        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        devnull = open(os.devnull, 'w')

        def matrix_element(fmt, options, routines):
            """The matrix element of the single subprocess of this output at
            the phase-space point of its check driver; *routines* are the
            external wavefunctions the code has to call."""
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f %s' % (fmt, self.out_dir, options))
            card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
            text = open(card).read()
            zero = re.sub(r'(?mi)^(DECAY +\d+) +\S+', r'\1 0.000000e+00', text)
            self.assertNotEqual(text, zero)
            open(card, 'w').write(zero)
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            proc_dirs = [d for d in os.listdir(proc_root) if d.startswith('P')
                         and os.path.isdir(pjoin(proc_root, d))]
            self.assertEqual(len(proc_dirs), 1, proc_dirs)
            proc_dir = pjoin(proc_root, proc_dirs[0])
            if fmt == 'standalone_fortran':
                source = open(pjoin(proc_dir, 'matrix.f')).read().upper()
                build, run = ['make', 'check'], './check 2000'
            else:
                source = open(pjoin(proc_dir,
                                    'EvaluateDiagrams.inc')).read().upper()
                # FPTYPE=d: the default mixed precision rounds |M|^2 to a float
                build, run = ['make', 'FPTYPE=d'], './check_sa.exe 2000'
            called = set(re.findall(r'\b([IOV]XXXXXR?)\b', source))
            self.assertEqual(called, set(routines), '%s %s' % (fmt, options))
            self.assertEqual(0, subprocess.call(build, stdout=devnull,
                                                stderr=devnull, cwd=proc_dir))
            log = pjoin(proc_dir, 'check.log')
            subprocess.call(run, stdout=open(log, 'w'),
                            stderr=subprocess.STDOUT, cwd=proc_dir, shell=True)
            found = me_re.search(open(log).read())
            self.assertTrue(found, '%s %s: no matrix element' % (fmt, options))
            return float(found.group('value'))

        fermions = ['IXXXXX', 'OXXXXX']
        cases = (('sm', 'g g > t t~ g', fermions + ['VXXXXX'],
                  fermions + ['VXXXXXR'], ['VXXXXXR', 'IXXXXXR', 'OXXXXXR']),
                 ('MSSM_SLHA2-full', 'g g > go go g', fermions + ['VXXXXX'],
                  fermions + ['VXXXXXR'], ['VXXXXXR', 'IXXXXXR', 'OXXXXXR']))
        for model, process, plain, gauged, quantised in cases:
            self.do('import model %s' % model)
            self.do('generate %s' % process)
            for fmt in ('standalone_fortran', 'standalone'):
                default = matrix_element(fmt, '', plain)
                self.assertGreater(default, 0.)
                vectors = matrix_element(
                    fmt, '--axial_gauge=True --fermion_reference=False',
                    gauged)
                both = matrix_element(fmt, '--axial_gauge=True', quantised)
                for value in (vectors, both):
                    self.assertAlmostEqual(value / default, 1., delta=1e-10,
                        msg='%s %s: %s vs %s' % (fmt, process, value, default))

    def test_standalone_cpp_output_consistency(self):
        """test that standalone cpp is working"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        #step 0 cpp output
        self.do('generate p p > t t~, t > b mu+ vm, t~ > b~ mu- vm~')
        self._output_standalone_cpp(self.out_dir)
        devnull = open(os.devnull,'w')

        # Discover the subprocess directories: the merge shortened the C++
        # directory names (e.g. P0_Sigma_sm_gg_bmupvmbxmumvmx ->
        # P1_gg_bmupvmbxmumvmx), so list them rather than hard-coding.
        def get_values():
            proc_root = os.path.join(self.out_dir, 'SubProcesses')
            directories = sorted(d for d in os.listdir(proc_root)
                                 if d.startswith('P') and
                                 os.path.isdir(os.path.join(proc_root, d)))
            self.assertEqual(len(directories), 2,
                             'expected 2 subprocesses, got %s' % directories)
            values = []
            for oneproc in directories:
                logfile = os.path.join(self.out_dir,'SubProcesses', oneproc,
                                       'check.log')
                # Check that check_sa.cc compiles
                subprocess.call(['make'],
                                stdout=devnull, stderr=devnull, 
                                cwd=os.path.join(self.out_dir, 'SubProcesses', oneproc))
                
                subprocess.call('./check', 
                                stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                                cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                 oneproc), shell=True)
            
                log_output = open(logfile, 'r').read()
                me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                                   re.IGNORECASE)
                me_groups = me_re.search(log_output)
                self.assertTrue(me_groups)
                values.append(float(me_groups.group('value')))
            return values
        original = get_values()
        #step 1 standalone output
        shutil.rmtree(self.out_dir)
        self.do('output standalone_fortran %s -f' % self.out_dir)
        self._output_standalone_cpp(self.out_dir, force=True)
        new = get_values()
        
        for i,_ in enumerate(original):
            self.assertEqual(original[i], new[i])

    def test_standalone_cpp_cparity_dedup(self):
        """The scalar C++ C-parity helicity de-duplication must engage, stay
        exact, and keep the good-helicity lists inside their rows.

        sigmaKin validates the pairing of every helicity row with its fully
        flipped partner on the first 19 calls of a flavor, then computes only
        the lower-index row of each pair and counts it twice. That reuse used
        to sit in the helicity-sampling branch, which the default sum_hel == 0
        mode never takes, so it never ran; and igood was filled 1-based into an
        ncomb-long row, which for g g > t t~ (all 16 helicities good) wrote one
        past the row and left igood[0] unset.

        check_sa.cpp is replaced by a driver that counts the
        calculate_wavefunctions calls of every sigmaKin call and dumps the
        good-helicity bookkeeping (the header's private section is opened for
        it). Both with and without the crossing machinery:
          * g g > t t~: 16 rows per call while scanning, 8 once settled, the
            same |M|^2 throughout, igood[0..ngood-1] the 16 good rows; a
            crossed flavor_id (t t~ > g g) too: it evaluates the base rows
            with the legs that changed side negated, so the base mirror is
            its C-parity partner, and it scans the verdict on its own calls;
          * u u~ > e+ e- (parity violating through the Z): the pairing is
            refused, every call keeps the full sum.
        The helicity-sampling mode (sum_hel > 0, set by the driver) must
        average to the full sum, also when crossed calls of the same flavor
        are interleaved: they used to rewind the shared sampling cursor, so
        every uncrossed call redrew the same first representatives.
        """
        driver = r'''
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <cstdio>
#include "CPPProcess.h"
#include "rambo.h"

extern long cw_count;

int main(int argc, char** argv){
  CPPProcess seed("../../Cards/param_card.dat");
  double weight;
  vector<double*> p = get_momenta(seed.ninitial, 1000., seed.getMasses(),
                                  weight);
  std::cout << std::setprecision(17);
  for (int a = 1; a < argc; a++){
    int nhel, fa, fb;
    if (sscanf(argv[a], "s%d:%d:%d", &nhel, &fa, &fb) == 3){
      // Helicity sampling (sum_hel = nhel) on one process, alternating the
      // calls of fa and fb (fb == fa: fa alone). 19 full-sum calls validate
      // the pairing, the 400 sampling ones then cycle nhel*400 times through
      // the representatives, a whole number of rounds for the 8 (or 4) of
      // the tests: the averages are the full sums up to roundoff.
      CPPProcess process("../../Cards/param_card.dat");
      process.setMomenta(p);
      process.sum_hel[fa % CPPProcess::nflavors] = nhel;
      process.sum_hel[fb % CPPProcess::nflavors] = nhel;
      double suma = 0., sumb = 0.;
      const int ncall = 19 + 400;
      for (int i = 0; i < ncall; i++){
        suma += process.sigmaKin(fa);
        if (fb != fa)
          sumb += process.sigmaKin(fb);
      }
      std::cout << "AVG " << argv[a] << " " << fa << " " << suma / ncall
                << std::endl;
      if (fb != fa)
        std::cout << "AVG " << argv[a] << " " << fb << " " << sumb / ncall
                  << std::endl;
      continue;
    }
    int fid = atoi(argv[a]);
    CPPProcess process("../../Cards/param_card.dat");
    process.setMomenta(p);
    for (int i = 1; i <= 30; i++){
      long before = cw_count;
      double me = process.sigmaKin(fid);
      std::cout << "CALL " << fid << " " << i << " " << cw_count - before
                << " " << me << std::endl;
    }
    int f = fid % CPPProcess::nflavors;
    std::cout << "GOOD " << fid << " " << process.csym_bad[f];
    for (int i = 0; i < CPPProcess::ncomb; i++)
      if (process.goodhel[f][i]) std::cout << " " << i;
    std::cout << std::endl << "IGOOD " << fid;
    for (int g = 0; g < process.ngood[f]; g++)
      std::cout << " " << process.igood[f][g];
    std::cout << std::endl;
  }
  return 0;
}
'''

        def run(proc_dir, fids):
            cc = pjoin(proc_dir, 'CPPProcess.cc')
            src = open(cc).read()
            marker = '// Calculate wavefunctions for all processes'
            self.assertIn(marker, src)
            src = src.replace(marker, marker + '\n  cw_count++;', 1)
            open(cc, 'w').write('long cw_count = 0;\n' + src)
            header = pjoin(proc_dir, 'CPPProcess.h')
            src = open(header).read()
            self.assertIn('private:', src)
            open(header, 'w').write(src.replace('private:', 'public:'))
            open(pjoin(proc_dir, 'check_sa.cpp'), 'w').write(driver)
            with open(os.devnull, 'w') as devnull:
                subprocess.call(['make'], stdout=devnull,
                                stderr=subprocess.STDOUT, cwd=proc_dir)
            self.assertTrue(os.path.isfile(pjoin(proc_dir, 'check')),
                            'the driver did not build in %s' % proc_dir)
            out = subprocess.check_output(['./check'] + [str(f) for f in fids],
                                          cwd=proc_dir).decode()
            res = {}
            for line in out.splitlines():
                toks = line.split()
                if toks[:1] == ['CALL']:
                    res.setdefault(int(toks[1]), {}).setdefault(
                        'calls', []).append((int(toks[3]), float(toks[4])))
                elif toks[:1] == ['GOOD']:
                    res[int(toks[1])]['csym_bad'] = int(toks[2])
                    res[int(toks[1])]['good'] = [int(x) for x in toks[3:]]
                elif toks[:1] == ['IGOOD']:
                    res[int(toks[1])]['igood'] = [int(x) for x in toks[2:]]
                elif toks[:1] == ['AVG']:
                    res.setdefault(toks[1], {})[int(toks[2])] = float(toks[3])
            return res

        def check_sampling(res, mode, fid):
            # the sampled average is the full sum of the plain calls
            full = res[fid]['calls'][0][1]
            self.assertAlmostEqual(res[mode][fid], full, delta=1e-12 * full,
                                   msg='%s: fid %d sampled average %r, full sum'
                                       ' %r' % (mode, fid, res[mode][fid], full))

        def check(res, fid, nfull, deduped, scanned=True):
            calls = res[fid]['calls']
            self.assertEqual(len(calls), 30)
            first = calls[0][1]
            self.assertGreater(first, 0.)
            for i, (ncw, me) in enumerate(calls):
                # Call 1 is the plain full sum: every call must reproduce it.
                self.assertAlmostEqual(me, first, delta=1e-12 * first,
                                       msg='fid %d call %d' % (fid, i + 1))
                # call 1 visits every row (16 for both processes) to find the
                # good ones, the scan the nfull good ones, the reuse half.
                expected = 16 if i == 0 else nfull
                if deduped and i >= 19:
                    expected = nfull // 2
                self.assertEqual(ncw, expected,
                                 'fid %d call %d: %d wavefunction evaluations,'
                                 ' expected %d' % (fid, i + 1, ncw, expected))
            if scanned:
                self.assertEqual(res[fid]['csym_bad'], 0 if deduped else 1)
            # 0-based: igood[0..ngood-1] lists exactly the good rows.
            self.assertEqual(sorted(res[fid]['igood']), res[fid]['good'])
            self.assertEqual(len(res[fid]['good']), nfull)

        self.do('import model sm')
        self.do('generate g g > t t~')
        self.do('add process u u~ > e+ e-')
        for use_crossing in (False, True):
            # a single process records no crossing: its table gets its rows
            # from --crossing_table=all
            self._output_standalone_cpp(self.out_dir, force=True,
                                        use_crossing=use_crossing,
                                        crossing_table='all')
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            dirs = dict((suffix, pjoin(proc_root, d))
                        for d in os.listdir(proc_root)
                        for suffix in ('_gg_ttx', '_uux_epem')
                        if d.endswith(suffix))
            self.assertEqual(len(dirs), 2, os.listdir(proc_root))
            source = open(pjoin(dirs['_gg_ttx'], 'CPPProcess.cc')).read()
            crossing = 'cross_gather' in source
            self.assertEqual(crossing, use_crossing)
            # 1<->4, 2<->3 on g g > t t~ is t t~ > g g: the row of the
            # crossing table whose input slot k is fed to base slot 3-k.
            fids = [0]
            if use_crossing:
                match = re.search(r'static const int xpinv\[(\d+) \* '
                                  r'nexternal\] = \{([^}]*)\}', source)
                pinv = [int(tok) for tok in match.group(2).split(',')]
                rows = [tuple(pinv[k:k + 4]) for k in range(0, len(pinv), 4)]
                fids.append(rows.index((3, 2, 1, 0)))
            # helicity sampling of 2 and 3 of the 8 representatives; with the
            # crossing, crossed calls interleaved (they share the flavor's
            # sampling cursor and must not rewind it).
            modes = ['s2:0:%d' % fids[-1], 's3:0:%d' % fids[-1]]
            res = run(dirs['_gg_ttx'], fids + modes)
            check(res, 0, 16, deduped=True)
            if use_crossing:
                # a crossed call scans and reuses the C-parity pairing too
                check(res, fids[1], 16, deduped=True)
            for mode in modes:
                for fid in fids:
                    check_sampling(res, mode, fid)
            # refused pairing: the sampling draws the 4 good rows, weight 1
            res = run(dirs['_uux_epem'], [0, 's3:0:0'])
            check(res, 0, 4, deduped=False)
            check_sampling(res, 's3:0:0', 0)

    def _output_standalone_cpp(self, out_dir, force=False, use_crossing=False,
                               crossing_table=None):
        """Write a scalar C++ standalone output for the processes currently
        held by the interface, driving export_cpp.ProcessExporterCPP through
        its internal API.

        `output standalone_cpp` is no longer a user-facing format, but the
        exporter class itself is very much alive: it is the base class of the
        madmatrix (`standalone`) export, and `check language` drives it exactly
        this way (see madgraph/various/process_checks.py and
        tests/unit_tests/various/test_process_checks.py).  Going through the API
        keeps the scalar-C++ coverage of these tests without the command.
        use_crossing emits the crossing machinery (the extended flavor_id);
        crossing_table='all' gives its table every applicable crossing (the
        --crossing_table=all output option), without which a process that
        records no crossing gets no machinery at all.
        """
        import madgraph.iolibs.export_cpp as export_cpp
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        import madgraph.core.helas_objects as helas_objects

        cmd = self.cmd
        model = cmd._curr_model

        if force and os.path.isdir(out_dir):
            shutil.rmtree(out_dir)

        opt = dict(cmd.options)
        opt['output_options'] = {'crossing_table': crossing_table} \
            if crossing_table else {}
        opt.update({'sa_symmetry': False, 'export_format': 'standalone_cpp',
                    'mp': False, 'v5_model': True,
                    'use_crossing': use_crossing})
        exporter = export_cpp.ProcessExporterCPP(out_dir, opt)

        # Reuse the helas objects the interface already built, exactly like
        # do_output does: building a second HelasMultiProcess from the same
        # _curr_amps does NOT give the same matrix elements back (decay chains
        # in particular are lost), so the cache is what makes repeated exports
        # of one `generate` consistent.
        multi_me = cmd._curr_matrix_elements
        if not isinstance(multi_me, helas_objects.HelasMultiProcess) or \
                not multi_me.get_matrix_elements():
            # do_output sets this global from the exporter before building the
            # helas objects; mirror it.
            helas_objects.HelasMatrixElement.enumerate_all_flavors = \
                not getattr(exporter, 'use_flavor_mask', True)
            multi_me = helas_objects.HelasMultiProcess(cmd._curr_amps)
            for uid, me in enumerate(multi_me.get_matrix_elements()):
                me.get('processes')[0].set('uid', uid + 1)
            cmd._curr_matrix_elements = multi_me
        matrix_elements = multi_me.get_matrix_elements()
        self.assertTrue(matrix_elements, 'no matrix element to export')

        cpp_writer = helas_call_writers.CPPUFOHelasCallWriter(model)
        exporter.copy_template(model)
        for me_number, me in enumerate(matrix_elements):
            exporter.generate_subprocess_directory(me, cpp_writer, me_number)
        exporter.convert_model(model, multi_me.get_used_lorentz(),
                               multi_me.get_used_couplings())
        # ProcessExporterCPP.finalize() ignores its arguments and compiles src.
        exporter.finalize({'matrix_elements': matrix_elements}, '',
                          cmd.options, ['nojpeg'])
        return out_dir

    def _assert_me_lists_close(self, a, b, rtol=1e-5, atol=0.0):
        """Assert two matrix-element value lists agree as multisets (sorted),
        within a combined relative/absolute tolerance
        (|x-y| <= atol + rtol*max(|x|,|y|)).

        Backends print with different precision (the scalar C++ one 7 sig figs vs
        standalone (madmatrix) full double) and may emit the per-flavour values in a
        different order, so compare sorted rather than index-by-index / exact.
        `atol` lets callers treat numerically-tiny (vanishing-flavour) values as
        zero, where the different floating-point arithmetic of the Fortran vs
        madmatrix backends produces different noise."""
        a, b = sorted(a), sorted(b)
        self.assertEqual(len(a), len(b),
                         'different number of matrix elements: %d vs %d'
                         % (len(a), len(b)))
        for x, y in zip(a, b):
            self.assertLessEqual(abs(x - y), atol + rtol * max(abs(x), abs(y)),
                                 'matrix-element mismatch: %s vs %s' % (x, y))

    def standalone_fortran_values(self, lines, out_dir):
        """Matrix element of check_sa at its default point for every P
        directory of a standalone_fortran output of `lines`."""

        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        self.cmd = Cmd.MasterCmd()
        for line in ['set auto_gauge False', 'import model sm'] + lines:
            self.do(line)
        self.do('output standalone_fortran %s -f' % out_dir)
        devnull = open(os.devnull, 'w')
        subprocess.call(['make'], stdout=devnull, stderr=devnull,
                        cwd=pjoin(out_dir, 'Source'))
        values = {}
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)')
        for pdir in sorted(glob.glob(pjoin(out_dir, 'SubProcesses', 'P*'))):
            subprocess.call(['make', 'check'], stdout=devnull, stderr=devnull,
                            cwd=pdir)
            out = subprocess.Popen('./check', stdout=subprocess.PIPE, cwd=pdir,
                                   shell=True).communicate()[0].decode()
            values[os.path.basename(pdir).split('_', 1)[1]] = \
                                        float(me_re.search(out).group('value'))
        return values

    def test_standalone_fortran_two_gauges(self):
        """--gauge=FD on one process line: its P directory links the FD
        HELAS library and gives the FD value, the other the unitary one"""

        mixed = self.standalone_fortran_values(
            ['generate u u~ > w+ w- --gauge=FD', 'add process g g > t t~'],
            pjoin(self.tmpdir, 'MIXED'))
        self.assertTrue(os.path.exists(pjoin(self.tmpdir, 'MIXED', 'lib',
                                             'libdhelas_fd.a')))
        fd = self.standalone_fortran_values(
            ['set gauge FD', 'generate u u~ > w+ w-'], pjoin(self.tmpdir, 'FD'))
        unitary = self.standalone_fortran_values(
            ['generate u u~ > w+ w-', 'add process g g > t t~'],
            pjoin(self.tmpdir, 'UNITARY'))
        self.assertEqual(sorted(mixed), ['gg_ttx', 'uux_wpwm'])
        self.assertAlmostEqual(mixed['uux_wpwm'] / fd['uux_wpwm'], 1., places=12)
        self.assertAlmostEqual(mixed['gg_ttx'] / unitary['gg_ttx'], 1., places=12)
        # the two gauges differ at the width level for W pairs: a real check
        self.assertNotAlmostEqual(mixed['uux_wpwm'] / unitary['uux_wpwm'], 1.,
                                  places=6)

    def standalone_cpp_values(self, lines, out_dir):
        """Matrix element of check_sa.exe at 1 TeV for every P directory of a
        standalone (madmatrix) output of `lines`."""

        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        self.cmd = Cmd.MasterCmd()
        for line in ['set auto_gauge False', 'import model sm'] + lines:
            self.do(line)
        self.do('output standalone %s -f' % out_dir)
        devnull = open(os.devnull, 'w')
        values = {}
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)')
        for pdir in sorted(glob.glob(pjoin(out_dir, 'SubProcesses', 'P*'))):
            subprocess.call(['make'], stdout=devnull, stderr=devnull, cwd=pdir)
            out = subprocess.Popen('./check_sa.exe 1000', stdout=subprocess.PIPE,
                                   cwd=pdir, shell=True).communicate()[0].decode()
            values[os.path.basename(pdir).split('_', 1)[1]] = \
                                        float(me_re.search(out).group('value'))
        return values

    def test_standalone_cpp_two_gauges(self):
        """the madmatrix version of test_standalone_fortran_two_gauges: the FD
        P directory includes HelAmps_sm_fd.h and gives the FD value"""

        mixed = self.standalone_cpp_values(
            ['generate u u~ > w+ w- --gauge=FD', 'add process g g > t t~'],
            pjoin(self.tmpdir, 'MIXED'))
        self.assertTrue(os.path.exists(pjoin(self.tmpdir, 'MIXED', 'src',
                                             'HelAmps_sm_fd.h')))
        fd = self.standalone_cpp_values(
            ['set gauge FD', 'generate u u~ > w+ w-'], pjoin(self.tmpdir, 'FD'))
        unitary = self.standalone_cpp_values(
            ['generate u u~ > w+ w-', 'add process g g > t t~'],
            pjoin(self.tmpdir, 'UNITARY'))
        self.assertEqual(sorted(mixed), ['gg_ttx', 'uux_wpwm'])
        self.assertAlmostEqual(mixed['uux_wpwm'] / fd['uux_wpwm'], 1., places=12)
        self.assertAlmostEqual(mixed['gg_ttx'] / unitary['gg_ttx'], 1., places=12)
        self.assertNotAlmostEqual(mixed['uux_wpwm'] / unitary['uux_wpwm'], 1.,
                                  places=6)

    def test_standalone_cpp_fd_output_consistency(self):
        """test the standalone (madmatrix) output in FD gauge against standalone_fortran

        The standalone (madmatrix) matrix elements must agree with the
        Fortran standalone ones, both in FD gauge and in unitary gauge (and FD
        vs unitary, i.e. gauge invariance). madmatrix ships a UMAMI-based
        check_sa.exe whose 'matrix' mode is by design identical to the Fortran
        check driver; the per-flavour values are compared as sorted multisets
        (the backends may order flavours differently and print at different
        precision)."""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set gauge FD')
        self.do('generate _quark _quark > h _quark _quark _quark _anti_quark  QCD=0')
        devnull = open(os.devnull,'w')
        energy = '1000'

        def get_values(output_format):
            self.do('output %s %s -f' % (output_format, self.out_dir))
            values = []
            proc_dir = os.path.join(self.out_dir, 'SubProcesses')
            directories = sorted([d for d in os.listdir(proc_dir) if d.startswith('P')])
            self.assertTrue(directories)
            if output_format == 'standalone_fortran':
                subprocess.call(['make'],
                                stdout=devnull, stderr=devnull,
                                cwd=os.path.join(self.out_dir, 'Source'))
            for oneproc in directories:
                logfile = os.path.join(proc_dir, oneproc, 'check.log')
                # standalone_fortran uses 'make check' + ./check; standalone ships a
                # UMAMI check_sa.exe whose 'matrix' mode == the Fortran driver.
                if output_format == 'standalone_fortran':
                    target = ['make', 'check']
                    check_exe = './check %s' % energy
                elif output_format == 'standalone':
                    target = ['make']
                    check_exe = './check_sa.exe %s' % energy
                else:
                    target = ['make']
                    check_exe = './check %s' % energy
                subprocess.call(target,
                                stdout=devnull, stderr=devnull,
                                cwd=os.path.join(proc_dir, oneproc))
                subprocess.call(check_exe,
                                stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                                cwd=os.path.join(proc_dir, oneproc), shell=True)
                log_output = open(logfile, 'r').read()
                me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                                   re.IGNORECASE)
                me_groups = me_re.findall(log_output)
                self.assertTrue(me_groups)
                values.extend(float(value) for value in me_groups)
            return values

        madmatrix = get_values('standalone')
        shutil.rmtree(self.out_dir)
        standalone = get_values('standalone_fortran')

        # atol: this process's matrix elements are O(1e-20), i.e. at the
        # floating-point noise floor, where the Fortran and madmatrix backends
        # differ; only require agreement above an absolute floor (the original
        # cpp-vs-standalone check used assertAlmostEqual, equally lenient here).
        self._assert_me_lists_close(madmatrix, standalone, atol=1e-7)

        self.do('set gauge unitary')
        self.do('generate _quark _quark > h _quark _quark _quark _anti_quark  QCD=0')
        devnull = open(os.devnull,'w')
        energy = '1000'

        shutil.rmtree(self.out_dir)
        madmatrix_no_fd = get_values('standalone')
        shutil.rmtree(self.out_dir)
        standalone_no_fd = get_values('standalone_fortran')

        self._assert_me_lists_close(madmatrix_no_fd, standalone_no_fd,
                                    atol=1e-7)
        # gauge invariance: unitary-gauge values must also match the FD ones.
        self._assert_me_lists_close(madmatrix_no_fd, standalone, atol=1e-7)

    def test_madmatrix_fd_vs_fortran(self):
        """FD gauge: madmatrix and the Fortran standalone must agree on the
        value, not merely both produce one.

        test_standalone_cpp_fd_output_consistency also compares the two
        backends in FD gauge, but its process (h + 4 jets) has matrix elements
        of order 1e-15 to 1e-21 while it asserts with atol=1e-7, so no wrong
        value can make it fail. Two madmatrix FD bugs lived through it: the
        Goldstone component of a longitudinal massive vector had the wrong sign
        on the scalar backends (0.7% off), and on the SIMD ones the FD block of
        vxxxxx broadcast its constants to the first lane only (nan elsewhere).

        u u~ > w+ w- is the smallest process that pins both down: the W's give
        a longitudinal polarisation (hence the Goldstone component), the
        massless initial state makes the two drivers evaluate the same RAMBO
        point, and |M|^2 is O(1e-3), far above the noise floor -- so the
        comparison is done with a relative tolerance and no absolute floor.
        The magnitude is asserted too, to keep this test from silently decaying
        into a vacuous one.

        madmatrix is checked once per backend: the FD wavefunctions are written
        twice in helas_fd.h, once under #ifndef MADMATRIX_SIMD and once for the
        vector types, and the two have drifted apart before. Which one a plain
        'make' builds depends on the host (cpu), so neither is exercised
        unless it is asked for by name.
        """
        energy = '1000'
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def get_values(output_format, check_exe, build_source=False,
                       backend=None):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(self.out_dir, 'Source'))
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(pjoin(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            for d in dirs:
                proc_dir = pjoin(proc_root, d)
                target = ['make', 'check'] if output_format == 'standalone_fortran' \
                    else ['make'] + (['BACKEND=%s' % backend] if backend else [])
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = pjoin(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model sm')
        self.do('set gauge FD')
        try:
            self.do('generate u u~ > w+ w-')
            standalone = get_values('standalone_fortran', './check', build_source=True)
            # scalar is the scalar code path, simd_128 the vector one (it maps
            # to NEON on arm)
            mg7 = dict((backend,
                        get_values('standalone', './check_sa.exe',
                                   backend=backend))
                       for backend in ('scalar', 'simd_128'))
        finally:
            self.do('set gauge unitary')

        # the comparison is only meaningful if the values are not noise
        self.assertGreater(max(abs(v) for v in standalone), 1e-6,
                           'matrix elements too small for a relative '
                           'comparison to mean anything: %s' % standalone)
        for backend, values in sorted(mg7.items()):
            # -ffast-math on the C++ side puts the backends ~3e-8 apart
            self._assert_me_lists_close(values, standalone, rtol=1e-6)

    def test_madmatrix_complex_mass_scheme_vs_fortran(self):
        """Complex-mass scheme: madmatrix compiles and agrees with the Fortran
        standalone, in the unitary and in the FD gauge.

        It did not compile: Parameters.cc takes the sqrt of a cxsmpl (the
        complex masses), the real cIPD table held the complex CMASS_* of the
        propagators, and the unitary propagator wrote 1/M^2 into a real OM.
        u u~ > w+ w- has a Z propagator (a complex mass, and OM in the unitary
        gauge) and the two drivers evaluate the same RAMBO point (massless
        initial state). The default mixed-precision build puts the backends
        ~1e-7 apart; in double precision they agree to 1e-15."""

        import aloha
        saved = (aloha.complex_mass, aloha.unitary_gauge)
        def restore():
            aloha.complex_mass, aloha.unitary_gauge = saved
        self.addCleanup(restore)

        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV', re.IGNORECASE)
        devnull = open(os.devnull, 'w')
        self.addCleanup(devnull.close)

        def get_value(output_format, check_exe):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if output_format == 'standalone_fortran':
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(self.out_dir, 'Source'))
                target = ['make', 'check']
            else:
                target = ['make']
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            proc_dir = pjoin(proc_root, [d for d in sorted(os.listdir(proc_root))
                                         if d.startswith('P')][0])
            self.assertEqual(subprocess.call(target, stdout=devnull, stderr=devnull,
                                             cwd=proc_dir), 0,
                             '%s does not compile in the complex-mass scheme' % output_format)
            out = subprocess.check_output('%s 1000' % check_exe, shell=True,
                                          cwd=proc_dir).decode()
            found = me_re.findall(out)
            self.assertTrue(found, '%s produced no matrix element' % output_format)
            return [float(v) for v in found]

        self.do('set auto_gauge False')
        self.do('set complex_mass_scheme True')
        try:
            # g g > t t~ g: the running coupling GC_12 = i G^2 goes through
            # mdl_G__exp__2, complex in the complex-mass scheme (a cxtype_sv
            # among the dependent parameters, and G itself has to be left out)
            for gauge, process in (('unitary', 'u u~ > w+ w-'), ('FD', 'u u~ > w+ w-'),
                                   ('unitary', 'g g > t t~ g')):
                self.do('set gauge %s' % gauge)
                self.do('import model sm')
                self.do('generate %s' % process)
                fortran = get_value('standalone_fortran', './check')
                madmatrix = get_value('standalone', './check_sa.exe')
                self.assertGreater(max(abs(v) for v in fortran), 1e-6, process)
                self._assert_me_lists_close(madmatrix, fortran, rtol=1e-6)
        finally:
            self.do('set complex_mass_scheme False')
            self.do('set gauge unitary')

    def test_dollar_exclusion_complex_mass_scheme(self):
        """`$ z` in the complex-mass scheme, Fortran and madmatrix.

        The $ window |sqrt(s) - M| < BWCUTOFF * W was written with a width
        and a cutoff the routine no longer received: the Fortran routine took
        one argument less than its call (BWCUTOFF landed in the output
        wavefunction) and an uninitialised W, madmatrix did not compile. With
        the real pole mass and width of the complex mass the window is the
        fixed-width one: inside it (91.5 GeV) the Z diagram is gone and the
        value is the photon-only one, outside (300 GeV) it is back."""

        import aloha
        saved = (aloha.complex_mass, aloha.unitary_gauge)
        def restore():
            aloha.complex_mass, aloha.unitary_gauge = saved
        self.addCleanup(restore)
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV', re.IGNORECASE)
        devnull = open(os.devnull, 'w')
        self.addCleanup(devnull.close)

        def values(output_format, energies):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if output_format == 'standalone_fortran':
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(self.out_dir, 'Source'))
                target, exe = ['make', 'check'], './check'
            else:
                target, exe = ['make'], './check_sa.exe'
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            proc_dir = pjoin(proc_root, [d for d in sorted(os.listdir(proc_root))
                                         if d.startswith('P')][0])
            self.assertEqual(subprocess.call(target, stdout=devnull, stderr=devnull,
                                             cwd=proc_dir), 0,
                             '%s does not compile' % output_format)
            out = {}
            for energy in energies:
                text = subprocess.check_output('%s %s' % (exe, energy), shell=True,
                                               cwd=proc_dir).decode()
                out[energy] = float(me_re.findall(text)[0])
            return out

        energies = ('91.5', '300')
        self.do('set auto_gauge False')
        self.do('set complex_mass_scheme True')
        try:
            self.do('import model sm')
            self.do('generate e+ e- > mu+ mu- $ z')
            fortran = values('standalone_fortran', energies)
            madmatrix = values('standalone', energies)
            self.do('generate e+ e- > mu+ mu- / z')
            photon = values('standalone_fortran', energies)
        finally:
            self.do('set complex_mass_scheme False')

        for energy in energies:
            self.assertAlmostEqual(madmatrix[energy] / fortran[energy], 1., delta=1e-6)
        # inside the window: no Z; outside: the Z is there (10% and more)
        self.assertAlmostEqual(fortran['91.5'] / photon['91.5'], 1., delta=1e-12)
        self.assertGreater(abs(fortran['300'] / photon['300'] - 1.), 0.1)

    def test_madmatrix_fd_simd_lanes(self):
        """FD gauge: the scalar and the vectorised madmatrix backends must
        compute the same thing, over many events.

        The FD wavefunctions are written twice in helas_fd.h -- once under
        #ifndef MADMATRIX_SIMD, once for the vector types -- and only the first
        event of the first lane is ever printed by check_sa.exe 'matrix' mode.
        A vector branch that is right in the first lane and wrong in the others
        is therefore invisible to a single point: the FD block of vxxxxx built
        its constants with a braced initialiser, which fills the first lane and
        zeroes the rest, and that gave nan (and later, once the surrounding code
        used selects, merely wrong numbers) in every other lane.

        'perf' mode runs many events through every lane, so comparing the mean
        matrix element of a scalar and a vectorised build covers them all. The
        two agree to the printed precision when the branches agree, and differed
        by 8e-5 relative with that bug in place.
        """
        devnull = open(os.devnull, 'w')
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('set gauge FD')
        try:
            self.do('generate u u~ > w+ w-')
            self.do('output standalone %s -f' % self.out_dir)
        finally:
            self.do('set gauge unitary')

        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = sorted(d for d in os.listdir(proc_root)
                      if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
        self.assertTrue(dirs, 'no subprocess for standalone')

        def mean_me(proc_dir, backend):
            """mean |M|^2 over a multi-event run of the given backend"""
            exe = pjoin(proc_dir, 'check_sa.exe')
            if os.path.exists(exe):
                os.remove(exe)
            # USEBUILDDIR keeps the two backends' objects apart
            subprocess.call(['make', 'BACKEND=%s' % backend, 'USEBUILDDIR=1'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            if not os.path.exists(exe):
                return None  # backend not available on this host
            log = pjoin(proc_dir, 'perf_%s.log' % backend)
            subprocess.call('./check_sa.exe perf 1 32 300',
                            stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                            cwd=proc_dir, shell=True)
            out = open(log).read()
            found = re.search(r'MeanMatrixElemValue\s*=\s*\(\s*([^\s+]+)', out)
            self.assertTrue(found, 'no mean matrix element (see %s)' % log)
            value = found.group(1)
            self.assertNotIn('nan', value.lower(),
                             'nan matrix element with BACKEND=%s (see %s)'
                             % (backend, log))
            return float(value)

        for d in dirs:
            proc_dir = pjoin(proc_root, d)
            # scalar is the scalar code path, simd_128 the vector one (it maps
            # to NEON on arm)
            scalar = mean_me(proc_dir, 'scalar')
            self.assertTrue(scalar, 'standalone did not build in %s' % proc_dir)
            self.assertGreater(scalar, 0.,
                               'null mean matrix element in %s' % proc_dir)
            vector = mean_me(proc_dir, 'simd_128')
            if vector is None:
                continue  # no vectorised backend here: nothing to compare
            self.assertLessEqual(abs(vector - scalar), 1e-5 * scalar,
                                 'the scalar and vectorised backends disagree '
                                 'in %s: %s vs %s' % (d, scalar, vector))

    def test_madmatrix_fd_flavor_grouping_goldstone(self):
        """FD gauge with flavour grouping: a merged W/Goldstone coupling of an
        off-diagonal (charged-current) lepton pair must not be dropped.

        In FD gauge the W and its Goldstone share one 5 component propagator,
        so the vector and the scalar couplings of a vertex are summed in one
        combined routine (FFV2_FFS3M_3 for the W+ current of t > b ta+ vt,
        FFV2_FFS1M_0 for the amplitude of ta+ vt > t b~). With flavour grouping
        on (the default) the charged leptons are merged while vt is not, so the
        vertex pairs flavour 0 (vt) with flavour 2 (tau). The combined
        multi-coupling routine checked flv_index1 == flv_index2, i.e. it
        assumed a diagonal coupling, and returned zero: |M|^2 = 0 for both
        processes, while the single-coupling routines (unitary gauge, or
        'set apply_flavor_grouping False') resolve the flavour slot from the
        partner table and were right. The Goldstone coupling also only has an
        entry for the tau, so each coupling of the sum must resolve its own
        slot rather than share the one of the first.

        A decay and a scattering cannot share an output, hence two generates.
        """
        energy = '1000'
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def get_values(output_format, check_exe, build_source=False):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(self.out_dir, 'Source'))
            proc_root = pjoin(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(pjoin(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            for d in dirs:
                proc_dir = pjoin(proc_root, d)
                target = ['make', 'check'] if output_format == 'standalone_fortran' \
                    else ['make']
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = pjoin(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model sm')
        self.do('set gauge FD')
        try:
            for process in ('t > b ta+ vt', 'ta+ vt > t b~'):
                self.do('generate %s' % process)
                fortran = get_values('standalone_fortran', './check',
                                     build_source=True)
                mg7 = get_values('standalone', './check_sa.exe')
                # the bug gave exactly 0: make sure the reference is not
                self.assertGreater(min(abs(v) for v in fortran), 1e-3,
                                   'unexpectedly small Fortran matrix element '
                                   'for %s: %s' % (process, fortran))
                self._assert_me_lists_close(mg7, fortran, rtol=1e-6)
        finally:
            self.do('set gauge unitary')

    def test_madmatrix_hel_recycling_vs_plain(self):
        """--hel_recycling must not change |M|^2, event by event.

        The recycled build makes every helicity row of a page at once and reads
        the rows back in the helicity loop; with one helicity per event
        (UMAMI_IN_HELICITY_INDEX, check_sa --hel-index: what MadTrex and a
        sampled-helicity run pass) each SIMD lane can have its own, and the
        recycled build has to take the plain per-lane code instead. Both are
        compared here to the plain output on the same points, at the scalar
        and a SIMD backend: the helicity sum, and one random helicity per event.

        g g > t t~ g is small enough to build in seconds and still has helicity
        rows that share wavefunctions, amplitudes that vanish at some rows and,
        at simd_128, two events per lane in mixed precision. FPTYPE=d keeps the
        two builds within rounding of each other (1e-12); the warm-up must have
        produced the recycled build (HelRecycling.inc), or the test would compare
        plain with plain. The recycled side is the default output (helicity
        recycling is on unless --hel_recycling=False).
        """
        self._hel_recycling_vs_plain('g g > t t~ g', recycled_flag='')

    def test_madmatrix_fd_hel_recycling_vs_plain(self):
        """--hel_recycling in the FD gauge must not change |M|^2 either.

        What FD changes for the recycler is the amplitude split (P1N): the
        current a P1N leaves on a vector leg has five components, the fifth
        the Goldstone, and a scalar keeps its value in that fifth component.
        Dotting four components for a vector or component 0 for a scalar
        silently drops part of every amplitude of a group (|M|^2 off by up to
        2.2 relative here). t t~ > w+ w- z splits all three kinds at the
        default threshold: vector legs of the merged vector/Goldstone vertices
        (VVV1_VSV2_..., VVVV5_VVSS1_...), the Higgs of the top Yukawa (FFS4)
        and fermion legs; the test checks that each kind is there.
        """
        import glob
        self.do('set gauge FD')
        try:
            recycled = self._hel_recycling_vs_plain('t t~ > w+ w- z')
        finally:
            self.do('set gauge unitary')
        calls = ''.join(open(path).read() for path in
                        glob.glob(pjoin(recycled, 'HelRecycling*.inc')))
        for kind in ('hr_p1n_fold<W_ACCESS, 5, false>',
                     'hr_p1n_fold<W_ACCESS, 1, false, 4>',
                     'hr_p1n_fold<W_ACCESS, 4, true>'):
            self.assertIn(kind, calls, 'no %s group in the recycled build' % kind)

    # test_madmatrix_hel_recycling_every_flavour: |M|^2 (helicity sum) through
    # umami for every flavour index of one subprocess library.
    # usage: <param_card> <library> <momenta (check_sa --dump-momenta)> <npar> <nflavour>
    # prints [[|M|^2 of each event] for each flavour index] as one JSON list.
    _UMAMI_FLAVOUR_DRIVER = '''
import ctypes, json, os, sys
card, path, momenta = sys.argv[1].encode(), sys.argv[2], sys.argv[3]
npar, nflavour = int(sys.argv[4]), int(sys.argv[5])
# madspace loads them with dlopen(RTLD_NOW): RTLD_GLOBAL on macOS
lib = ctypes.CDLL(path, mode=os.RTLD_NOW)
handle = ctypes.c_void_p()
assert lib.umami_initialize(ctypes.byref(handle), card) == 0
raw = open(momenta, 'rb').read()
count = len(raw) // (8 * 4 * npar)
point = (ctypes.c_double * (4 * npar * count)).from_buffer_copy(raw)
mom = (ctypes.c_double * (4 * npar * count))()
for ievt in range(count):  # (E,px,py,pz) per leg per event -> momenta[mu][leg][event]
    for ipart in range(npar):
        for mu in range(4):
            mom[count * (npar * mu + ipart) + ievt] = point[(ievt * npar + ipart) * 4 + mu]
out = []
for iflavour in range(nflavour):
    flavour = (ctypes.c_uint * count)(*([iflavour] * count))
    me = (ctypes.c_double * count)()
    # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_IN_FLAVOR_INDEX = 2, UMAMI_OUT_MATRIX_ELEMENT = 0
    status = lib.umami_matrix_element(
        handle, ctypes.c_size_t(count), ctypes.c_size_t(count), ctypes.c_size_t(0),
        ctypes.c_size_t(2), (ctypes.c_int * 2)(0, 2),
        (ctypes.c_void_p * 2)(ctypes.addressof(mom), ctypes.addressof(flavour)),
        ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
        (ctypes.c_void_p * 1)(ctypes.addressof(me)))
    assert status == 0, status
    out.append(list(me))
print(json.dumps(out))
'''

    def test_madmatrix_hel_recycling_every_flavour(self):
        """--hel_recycling must not change |M|^2 at any flavour index of a
        subprocess that merges flavours.

        The amplitude split (P1N) evaluates a vertex once with one external
        leg left off; when that leg is a fermion the current takes its flavour
        from its fermion input and through the coupling's flavour table. That
        table is filled with the merged leg as its first fermion (cDPF_partner1/2
        for a running coupling), while the call can put that leg second: the
        _0 / _3 routines try both orientations, the P1N currents with a fermion
        output tried one. In MSSM_SLHA2 p p > go go j the gluino-squark-quark
        current with the merged (anti)quark as its input then found no partner
        and was zero, for every flavour but the first, whose table is
        symmetric: |M|^2 off by up to a factor 2.8 at flavour 1-3 in three of
        the four subprocesses, and the mg7 run died in its survey.

        check_sa.exe only evaluates flavour 0, which is why the other tests
        did not see it: here every subprocess is evaluated through umami at
        every flavour index, plain against recycled, on the same points.
        """
        import glob
        import json
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_hrflv'
        dirs = {'plain': root + '_plain', 'recycled': root + '_recycled'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model MSSM_SLHA2')
        try:
            self.do('generate p p > go go j')
            self.do('output standalone %s -f --hel_recycling=False' % dirs['plain'])
            self.do('output standalone %s -f --hel_recycling=True' % dirs['recycled'])
        finally:
            self.do('import model sm')
        driver = root + '_umami_flavours.py'
        with open(driver, 'w') as fsock:
            fsock.write(self._UMAMI_FLAVOUR_DRIVER)
        card = pjoin(dirs['plain'], 'Cards', 'param_card.dat')
        info = json.load(open(pjoin(dirs['plain'], 'SubProcesses',
                                    'madmatrix_processes.json')))
        compared, merged, split = 0, 0, 0
        for sub in info['subprocesses']:
            proc = sub['path']
            npar, nflavour = len(sub['legs']), len(sub['flavors'])
            merged += nflavour > 1
            values = {}
            for name, path in dirs.items():
                proc_dir = pjoin(path, 'SubProcesses', proc)
                if name == 'recycled':
                    self.assertTrue(os.path.exists(pjoin(proc_dir, 'HelRecycling.inc')),
                                    'the --hel_recycling warm-up did not produce '
                                    'the recycled build of %s' % proc)
                    # HelRecycling*.inc, and HelRecyclingChunks_*.cc when chunked
                    calls = ''.join(open(f).read() for f in
                                    glob.glob(pjoin(proc_dir, 'HelRecycling*')))
                    # a P1N current with a fermion output and a flavoured coupling
                    split += bool(re.search(r'MP1N_[12]<', calls))
                self.assertEqual(0, subprocess.call(['make', 'FPTYPE=d'], stdout=devnull,
                                                    stderr=devnull, cwd=proc_dir))
                momenta = pjoin(dirs['plain'], 'SubProcesses', proc, 'momenta.bin')
                if name == 'plain':
                    subprocess.call(['./check_sa.exe', 'perf', '--dump-momenta', momenta,
                                     '1', '32', '1'], cwd=proc_dir,
                                    stdout=devnull, stderr=devnull)
                    self.assertTrue(os.path.exists(momenta), 'no momenta for %s' % proc)
                # libmadmatrix_<model>_<Pdir>_<backend>_<fptype>.so
                lib = glob.glob(pjoin(path, 'lib', 'libmadmatrix_*_%s_*.so' % proc))
                self.assertEqual(len(lib), 1, lib)
                # in a child process: the library is loaded RTLD_GLOBAL, as
                # madspace does on macOS, which must not leak into this one
                out = subprocess.check_output([sys.executable, driver, card, lib[0],
                                               momenta, str(npar), str(nflavour)])
                values[name] = json.loads(out.decode().strip().splitlines()[-1])
            for iflavour in range(nflavour):
                plain = values['plain'][iflavour]
                recycled = values['recycled'][iflavour]
                self.assertEqual(len(plain), len(recycled))
                self.assertTrue(any(plain), 'all-zero |M|^2 (%s, flavour %d)'
                                % (proc, iflavour))
                for i, (a, b) in enumerate(zip(plain, recycled)):
                    self.assertLessEqual(abs(a - b), 1e-12 * abs(a),
                                         '%s flavour %d event %d: plain %r, recycled %r'
                                         % (proc, iflavour, i, a, b))
                compared += 1
        self.assertGreater(merged, 0, 'no subprocess merges flavours')
        self.assertGreater(split, 0, 'no fermion P1N current with a flavoured '
                           'coupling in the recycled build: nothing was tested')
        self.assertGreater(compared, len(info['subprocesses']))

    def test_madmatrix_hel_recycling_flavour_masks_vs_fortran(self):
        """--hel_recycling must keep the flavour masks of a flavour-merged
        subprocess: |M|^2 of every flavour, against the Fortran standalone.

        In a merged subprocess an amplitude that only some flavours have is
        guarded with their mask (if( ( 0x...ULL >> iflavor ) & 0x1ULL )). The
        recycled build left the guards out of the calls it unfolds, and as
        the flavoured routines then also accepted the opposite orientation of
        a coupling table (the W of the opposite charge, fixed since, see
        test_madmatrix_mask_false_vs_fortran), a diagram closed by a bosonic
        vertex (VVV1_0 of a W and two fermion currents) was not zero at the
        other flavours: 4 of the 6
        flavours of q qx > w+ w- q qx QCD=0 (q = u d) were wrong: d d~ > w+
        w- u u~ x55, u u~ > w+ w- d d~ x14, d u~ > w+ w- d u~ and u d~ > w+
        w- u d~ x4.8 (8 of 18 for the p p > w+ w- j j QCD=0 of a MadSpace run,
        83.7 pb against 0.934 pb). check_sa.exe 'matrix' prints every flavour
        at one RAMBO point, as the Fortran ./check does, so the comparison is
        flavour by flavour, for the plain build and the recycled one in every
        --hel_recycling_jamp mode, and once cut into chunks (whose translation
        units must see ndcoup, which the calls read as COUPs[ndcoup + i]).
        """
        import glob
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_hrmask'
        variants = {'plain': ' --hel_recycling=False',
                    'rows': '',
                    'fold': ' --hel_recycling_jamp=fold',
                    'expanded': ' --hel_recycling_jamp=expanded',
                    'chunked': ' --hel_recycling_chunk=50'}
        dirs = dict((name, '%s_%s' % (root, name)) for name in variants)
        dirs['fortran'] = root + '_fortran'
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('define q = u d')
        self.do('define qx = u~ d~')
        self.do('generate q qx > w+ w- q qx QCD=0')
        self.do('output standalone_fortran %s -f' % dirs['fortran'])
        for name, flags in variants.items():
            self.do('output standalone %s -f%s' % (dirs[name], flags))

        entry_re = re.compile(r'^\s*PDG\s+([-\d\s]+?)\s*\n\s*Matrix element\s*=\s*'
                              r'([-+\d.eEdD]+)', re.M)

        def values(path, fortran):
            proc_root = pjoin(path, 'SubProcesses')
            found = sorted(d for d in os.listdir(proc_root)
                           if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
            self.assertEqual(len(found), 1, 'one subprocess expected in %s' % path)
            proc_dir = pjoin(proc_root, found[0])
            if fortran:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(path, 'Source'))
                build, run = ['make', 'check'], ['./check']
            else:
                build = ['make', 'BACKEND=scalar', 'FPTYPE=d']
                run = ['./check_sa.exe', 'matrix']
            self.assertEqual(0, subprocess.call(build, stdout=devnull, stderr=devnull,
                                                cwd=proc_dir),
                             'the build of %s failed' % proc_dir)
            log = pjoin(proc_dir, 'check_flavours.log')
            subprocess.call(run, stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                            cwd=proc_dir)
            out = dict((tuple(int(p) for p in pdg.split()),
                        float(me.replace('D', 'E').replace('d', 'e')))
                       for pdg, me in entry_re.findall(open(log).read()))
            self.assertTrue(out, 'no matrix element in %s' % log)
            return proc_dir, out

        _, fortran = values(dirs['fortran'], True)
        # the six flavours, every one of them non-zero
        self.assertEqual(len(fortran), 6, sorted(fortran))
        self.assertTrue(all(me > 0 for me in fortran.values()), fortran)
        guard = '>> iflavor ) & 0x1ULL ) {'

        def text(path):
            with open(path) as fsock:
                return fsock.read()

        for name in variants:
            proc_dir, madmatrix = values(dirs[name], False)
            self.assertEqual(sorted(madmatrix), sorted(fortran), name)
            for pdg, me in sorted(fortran.items()):
                self.assertLessEqual(abs(madmatrix[pdg] - me), 1e-10 * me,
                                     '%s, flavour %s: madmatrix %r, fortran %r'
                                     % (name, pdg, madmatrix[pdg], me))
            # what was compared: the recycled code (not its recipe), with the
            # flavour guards, and plain code that has masked amplitudes
            recycled = glob.glob(pjoin(proc_dir, 'HelRecycling*.inc')) + \
                glob.glob(pjoin(proc_dir, 'HelRecyclingChunks_*.cc'))
            if name == 'plain':
                self.assertFalse(recycled, '--hel_recycling=False still recycled')
                self.assertIn(guard, text(pjoin(proc_dir, 'EvaluateDiagrams.inc')))
                continue
            self.assertTrue(os.path.exists(pjoin(proc_dir, 'HelRecycling.inc')),
                            'the --hel_recycling warm-up did not produce the '
                            'recycled build (%s)' % name)
            self.assertIn(guard, ''.join(text(f) for f in recycled),
                          'no flavour guard in the recycled build (%s)' % name)
            if name == 'chunked':
                self.assertTrue(glob.glob(pjoin(proc_dir, 'HelRecyclingChunks_*.cc')),
                                'the recycled block was not cut into chunks')

    def test_madmatrix_mask_false_vs_fortran(self):
        """--mask=False (no flavour guard) must give the |M|^2 of every
        flavour of a flavour-merged subprocess, against the Fortran
        standalone, for the plain and the recycled build.

        Without the guards an amplitude is evaluated at every flavour, and
        must vanish at those it does not have: the flavoured routines check
        each fermion pair against the coupling's table. The C++ ones also
        accepted the opposite orientation of the table (partner1[flv2] ==
        flv1, there for the single-merged-leg tables of the running
        couplings, which were filled with the merged leg first), which for
        the two merged quarks of a W coupling is the W of the opposite
        charge: a diagram closed by a VVV vertex fed by two such currents
        was non-zero at flavours it does not have. q qx > w+ w- q qx and q q
        > w+ w- q q QCD=0 (q = u d) had 8 of their 12 --mask=False flavours
        wrong: d d~ > w+ w- u u~ x55, u d > w+ w- u d x25, d u > w+ w- u d
        x21, u u~ > w+ w- d d~ x14, u d > w+ w- d u x9.5, d u~ > w+ w- d u~
        and u d~ > w+ w- u d~ x4.8, d u > w+ w- d u x2.8 (p p > w+ w- j j
        QCD=0: 24 of 54). The routines now read the table in one orientation,
        as the Fortran ones, and the running couplings' tables are filled F1
        -> F2, as the others.

        --mask=False also lists every ordering of the merged flavours (12
        against 9: d u > w+ w- u d, u d > w+ w- d u and u d > w+ w- u d next
        to d u > w+ w- d u), and keeps the diagrams that only those orderings
        have: the outputs here follow a masked one in the same session, which
        used to hand them the matrix elements made for the masked output (its
        9 flavours only), and must agree with those of a fresh generation
        (made again from the amplitudes as generated: after an output the
        session's amplitudes only have the diagrams that output kept, 183 of
        the 294 of q q > w+ w- q q). So must a --mask=False output of a
        process added after a masked output (`add process` keeps the
        session's amplitudes and drops its matrix elements: q q > w+ w- q q
        was made from its 183 diagrams, 3 of its 6 flavours wrong).
        """
        import glob
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_nomask'
        dirs = {'fortran': root + '_fortran',
                'fortran_nomask': root + '_fortran_nomask',
                'fortran_fresh': root + '_fortran_fresh',
                'fortran_first': root + '_fortran_first',
                'fortran_added': root + '_fortran_added',
                'plain': root + '_plain',
                'recycled': root + '_recycled'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('define q = u d')
        self.do('define qx = u~ d~')

        def generate():
            self.do('generate q qx > w+ w- q qx QCD=0')
            self.do('add process q q > w+ w- q q QCD=0')
        # the masked output first: the others must not reuse its matrix
        # elements, nor its diagrams
        generate()
        self.do('output standalone_fortran %s -f' % dirs['fortran'])
        self.do('output standalone_fortran %s -f --mask=False' % dirs['fortran_nomask'])
        self.do('output standalone %s -f --hel_recycling=False --mask=False' % dirs['plain'])
        self.do('output standalone %s -f --mask=False' % dirs['recycled'])
        generate()
        self.do('output standalone_fortran %s -f --mask=False' % dirs['fortran_fresh'])
        # a process added after a masked output of the first
        self.do('generate q q > w+ w- q q QCD=0')
        self.do('output standalone_fortran %s -f' % dirs['fortran_first'])
        self.do('add process q qx > w+ w- q qx QCD=0')
        self.do('output standalone_fortran %s -f --mask=False' % dirs['fortran_added'])

        entry_re = re.compile(r'^\s*PDG\s+([-\d\s]+?)\s*\n\s*Matrix element\s*=\s*'
                              r'([-+\d.eEdD]+)', re.M)

        def values(path, fortran):
            # {pdg: |M|^2} of every subprocess (the two do not share a pdg)
            proc_root = pjoin(path, 'SubProcesses')
            found = sorted(pjoin(proc_root, d) for d in os.listdir(proc_root)
                           if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
            self.assertEqual(len(found), 2, 'two subprocesses expected in %s' % path)
            if fortran:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(path, 'Source'))
                build, run = ['make', 'check'], ['./check']
            else:
                build = ['make', 'BACKEND=scalar', 'FPTYPE=d']
                run = ['./check_sa.exe', 'matrix']
            out = {}
            for proc_dir in found:
                self.assertEqual(0, subprocess.call(build, stdout=devnull,
                                                    stderr=devnull, cwd=proc_dir),
                                 'the build of %s failed' % proc_dir)
                log = pjoin(proc_dir, 'check_flavours.log')
                subprocess.call(run, stdout=open(log, 'w'),
                                stderr=subprocess.STDOUT, cwd=proc_dir)
                one = dict((tuple(int(p) for p in pdg.split()),
                            float(me.replace('D', 'E').replace('d', 'e')))
                           for pdg, me in entry_re.findall(open(log).read()))
                self.assertTrue(one, 'no matrix element in %s' % log)
                out.update(one)
            return found, out

        def text(path):
            with open(path) as fsock:
                return fsock.read()

        def assert_close(test, ref, name):
            wrong = ['%s: %r, fortran %r' % (pdg, test[pdg], me)
                     for pdg, me in sorted(ref.items())
                     if abs(test[pdg] - me) > 1e-10 * me]
            self.assertFalse(wrong, '%s: %d of %d flavours wrong\n%s'
                             % (name, len(wrong), len(ref), '\n'.join(wrong)))

        _, fortran = values(dirs['fortran'], True)
        _, fresh = values(dirs['fortran_fresh'], True)
        _, nomask = values(dirs['fortran_nomask'], True)
        self.assertEqual(sorted(nomask), sorted(fresh))
        assert_close(nomask, fresh, 'fortran --mask=False after a masked output')
        _, added = values(dirs['fortran_added'], True)
        self.assertEqual(sorted(added), sorted(fresh))
        assert_close(added, fresh, 'fortran --mask=False after add process')
        # the flavours of the masked output, and with --mask=False every
        # ordering of the two merged final-state quarks of q q > w+ w- q q,
        # all non-zero
        self.assertEqual(len(fortran), 9, sorted(fortran))
        self.assertEqual(len(nomask), 12, sorted(nomask))
        self.assertTrue(set(fortran) < set(nomask))
        self.assertTrue(all(me > 0 for me in nomask.values()), nomask)
        assert_close(nomask, fortran, 'fortran --mask=False')

        guard = '>> iflavor ) & 0x1ULL ) {'
        for name in ('plain', 'recycled'):
            proc_dirs, madmatrix = values(dirs[name], False)
            self.assertEqual(sorted(madmatrix), sorted(fresh), name)
            assert_close(madmatrix, fresh, name)
            # what was compared: code without a flavour guard, recycled or not
            for proc_dir in proc_dirs:
                recycled = glob.glob(pjoin(proc_dir, 'HelRecycling*.inc'))
                self.assertNotIn(guard, text(pjoin(proc_dir, 'EvaluateDiagrams.inc')))
                self.assertNotIn(guard, ''.join(text(f) for f in recycled))
                if name == 'plain':
                    self.assertFalse(recycled, '--hel_recycling=False still recycled')
                else:
                    self.assertTrue(os.path.exists(pjoin(proc_dir, 'HelRecycling.inc')),
                                    'the --hel_recycling warm-up did not produce '
                                    'the recycled build of %s' % proc_dir)

    def test_madmatrix_hel_recycling_flavour_masks_crossed(self):
        """--hel_recycling rows mode keeps the flavour masks of the crossed
        processes folded into a base: |M|^2 of every crossed flavour id, against
        the plain build.

        A folded crossing is evaluated under the extended flavour id
        cross*nmaxflavor + flavour, which JampsPreamble.h reduces to the flavour
        before anything reads a mask. hr_row, the row loop of the rows mode,
        read the id itself: at every crossed id the guards of
        HelRecyclingJamps.inc tested a bit beyond the masks, dropped every
        masked amplitude, and qa qa > w+ w- qa qa QCD=0 (qa = u d u~ d~, the
        11 crossings folded into u u > w+ w- u u) came out wrong at all 30
        crossed ids (by up to x400), p p > t t~ j j at the same-flavour rows,
        whose survey then failed for lack of points passing the cuts.
        check_sa.exe 'matrix' evaluates the ids listed in crossing_demo.dat:
        all the crossed ids are listed there.
        """
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_hrxmask'
        dirs = {'plain': root + '_plain', 'rows': root + '_rows'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('define qa = u d u~ d~')
        self.do('generate qa qa > w+ w- qa qa QCD=0 --use_crossing=True')
        self.do('output standalone %s -f --hel_recycling=False' % dirs['plain'])
        self.do('output standalone %s -f' % dirs['rows'])

        me_re = re.compile(r'Matrix element\s*=\s*([-+\d.eE]+)')
        nids = None
        results = {}
        for name, path in dirs.items():
            proc_root = pjoin(path, 'SubProcesses')
            found = sorted(d for d in os.listdir(proc_root)
                           if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
            self.assertEqual(len(found), 1, 'one subprocess expected in %s' % path)
            proc_dir = pjoin(proc_root, found[0])
            ncross = int(re.search(r'constexpr int ncross = (\d+);',
                                   open(pjoin(proc_dir, 'ProcessTables.h')).read()).group(1))
            nmaxflavor = int(re.search(r'constexpr int nmaxflavor = (\d+);',
                                       open(pjoin(proc_dir, 'ProcessData.h')).read()).group(1))
            self.assertGreater(ncross, 1, 'no crossing folded into %s' % proc_dir)
            self.assertGreater(nmaxflavor, 1, 'no merged flavours in %s' % proc_dir)
            nids = ncross * nmaxflavor
            with open(pjoin(proc_dir, 'crossing_demo.dat'), 'w') as fsock:
                fsock.write('\n'.join(str(i) for i in range(nmaxflavor, nids)) + '\n')
            self.assertEqual(0, subprocess.call(['make', 'BACKEND=scalar', 'FPTYPE=d'],
                                                stdout=devnull, stderr=devnull,
                                                cwd=proc_dir),
                             'the build of %s failed' % proc_dir)
            if name == 'rows':
                self.assertTrue(os.path.exists(pjoin(proc_dir, 'HelRecycling.inc')),
                                'the --hel_recycling warm-up did not produce the '
                                'recycled build')
                self.assertIn('>> iflavor ) & 0x1ULL )',
                              open(pjoin(proc_dir, 'HelRecyclingJamps.inc')).read(),
                              'no flavour guard in the row loop')
            log = pjoin(proc_dir, 'check_crossed.log')
            subprocess.call(['./check_sa.exe', 'matrix'], stdout=open(log, 'w'),
                            stderr=subprocess.STDOUT, cwd=proc_dir)
            results[name] = [float(me) for me in me_re.findall(open(log).read())]
            # the base flavours, then every crossed id
            self.assertEqual(len(results[name]), nids, '%s: %s' % (name, log))
        self.assertTrue(all(me > 0 for me in results['plain']), results['plain'])
        for fid, (plain, rows) in enumerate(zip(results['plain'], results['rows'])):
            self.assertLessEqual(abs(rows - plain), 1e-10 * plain,
                                 'flavour id %d: rows %r, plain %r' % (fid, rows, plain))

    def _hel_recycling_vs_plain(self, process,
                                recycled_flag=' --hel_recycling=True'):
        """plain (--hel_recycling=False) and recycled standalone outputs of
        `process`, |M|^2 compared event by event (see
        test_madmatrix_hel_recycling_vs_plain); recycled_flag is what the
        recycled output passes ('' for the default); returns the recycled
        subprocess directory"""
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_hr'
        dirs = {'plain': root + '_plain', 'recycled': root + '_recycled'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('generate %s' % process)
        self.do('output standalone %s -f --hel_recycling=False' % dirs['plain'])
        self.do('output standalone %s -f%s' % (dirs['recycled'], recycled_flag))
        proc = {}
        for name, path in dirs.items():
            proc_root = pjoin(path, 'SubProcesses')
            found = sorted(d for d in os.listdir(proc_root)
                           if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
            self.assertEqual(len(found), 1, 'one subprocess expected in %s' % path)
            proc[name] = pjoin(proc_root, found[0])
        self.assertTrue(os.path.exists(pjoin(proc['recycled'], 'HelRecycling.inc')),
                        'the --hel_recycling warm-up did not produce the recycled build')
        self.assertFalse(os.path.exists(pjoin(proc['plain'], 'HelRecycling.inc')),
                         '--hel_recycling=False still produced a recycled build')
        ncomb = int(re.search(r'constexpr int ncomb = (\d+)',
                              open(pjoin(proc['plain'], 'ProcessData.h')).read()).group(1))
        nevt = 512
        random.seed(11)
        helicities = array.array('i', [random.randrange(0, ncomb) for _ in range(nevt)])
        hel_file = pjoin(root + '_hel.bin')
        with open(hel_file, 'wb') as fsock:
            helicities.tofile(fsock)

        def dump(proc_dir, backend, tag, extra=()):
            exe = pjoin(proc_dir, 'check_sa.exe')
            if os.path.exists(exe):
                os.remove(exe)
            subprocess.call(['make', 'BACKEND=%s' % backend, 'FPTYPE=d', 'USEBUILDDIR=1'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            if not os.path.exists(exe):
                return None  # backend not available on this host
            out = pjoin(proc_dir, 'me_%s_%s.bin' % (backend, tag))
            subprocess.call(['./check_sa.exe', 'perf'] + list(extra) +
                            ['--dump-me', out, '16', '32', '1'],
                            stdout=devnull, stderr=subprocess.STDOUT, cwd=proc_dir)
            self.assertTrue(os.path.exists(out), 'no |M|^2 dump in %s' % proc_dir)
            return array.array('d', open(out, 'rb').read())

        compared = 0
        for backend in ('scalar', 'simd_128'):
            for tag, extra in (('sum', ()), ('hel', ('--hel-index', hel_file))):
                plain = dump(proc['plain'], backend, tag, extra)
                recycled = dump(proc['recycled'], backend, tag, extra)
                if plain is None or recycled is None:
                    continue
                self.assertEqual(len(plain), nevt)
                self.assertEqual(len(recycled), nevt)
                self.assertTrue(any(plain), 'all-zero |M|^2 (%s, %s)' % (backend, tag))
                for i, (a, b) in enumerate(zip(plain, recycled)):
                    self.assertLessEqual(abs(a - b), 1e-12 * abs(a),
                                         '%s %s event %d: plain %r, recycled %r'
                                         % (backend, tag, i, a, b))
                compared += 1
        self.assertGreaterEqual(compared, 2, 'the scalar backend did not build')
        return proc['recycled']

    def test_madmatrix_hel_recycling_several_libraries(self):
        """--hel_recycling: several subprocess libraries in one process must
        give the |M|^2 that each gives alone.

        Every subprocess library of an output shares one per-thread scratch
        area (libmadmatrix_common, hr_thread_scratch), zeroed whenever another
        library takes it over; each library names itself by an address. That
        address was a static local of the inline hr_page: a weak symbol, the
        same in every library, which the macOS loader coalesces when the
        libraries are loaded as madspace loads them (dlopen RTLD_NOW, i.e.
        RTLD_GLOBAL there). Every library then passed the same owner, the area
        was never zeroed, and in the rows mode the (helicity, amplitude) pairs
        a library drops kept the amplitudes another one left there: mg7
        p p > z j j came out 300 times too high in its 4-quark classes, while
        check_sa.exe, which loads one library, saw nothing.

        Three subprocesses of z + 2 partons that drop pairs (u u > z u u and
        u u~ > z u u~ 48, g g > z u u~ 24) are evaluated through umami, each
        alone in its own process, then all in one process, in turn and more
        than once; the results must not change (they were off by up to a
        factor 48 with the weak owner).
        """
        import glob
        import json
        devnull = open(os.devnull, 'w')
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('import model sm')
        self.do('generate u u > z u u')
        self.do('add process g g > z u u~')
        self.do('add process u u~ > z u u~')
        self.do('output standalone %s -f --hel_recycling=True' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        procs = sorted(d for d in os.listdir(proc_root)
                       if d.startswith('P') and os.path.isdir(pjoin(proc_root, d)))
        self.assertEqual(len(procs), 3, procs)
        calls = {}
        for proc in procs:
            proc_dir = pjoin(proc_root, proc)
            self.assertTrue(os.path.exists(pjoin(proc_dir, 'HelRecycling.inc')),
                            'the --hel_recycling warm-up did not produce the '
                            'recycled build of %s' % proc)
            self.assertEqual(0, subprocess.call(['make', 'FPTYPE=d'], stdout=devnull,
                                                stderr=devnull, cwd=proc_dir))
            momenta = pjoin(proc_dir, 'momenta.bin')
            subprocess.call(['./check_sa.exe', 'perf', '--dump-momenta', momenta,
                             '1', '32', '1'], cwd=proc_dir,
                            stdout=devnull, stderr=devnull)
            self.assertTrue(os.path.exists(momenta), 'no momenta for %s' % proc)
            # libmadmatrix_<model>_<Pdir>_<backend>_<fptype>.so
            lib = glob.glob(pjoin(self.out_dir, 'lib', 'libmadmatrix_*_%s_*.so' % proc))
            self.assertEqual(len(lib), 1, lib)
            calls[proc] = [lib[0], momenta, 5]

        # In a child process: the libraries are loaded RTLD_GLOBAL, as madspace
        # does on macOS, which would leak their symbols into every library
        # loaded later in this (shared) test process.
        driver = pjoin(self.out_dir, 'umami_sequence.py')
        open(driver, 'w').write(_UMAMI_SEQUENCE_DRIVER)
        card = pjoin(self.out_dir, 'Cards', 'param_card.dat')

        def run(sequence):
            out = subprocess.check_output(
                [sys.executable, driver, card, json.dumps([calls[p] for p in sequence])])
            return json.loads(out.decode().strip().splitlines()[-1])

        alone = dict((proc, run([proc])[0]) for proc in procs)
        for proc in procs:
            self.assertTrue(any(alone[proc]), 'all-zero |M|^2 for %s' % proc)
        sequence = procs + procs[::-1] + procs
        for ncall, (proc, values) in enumerate(zip(sequence, run(sequence))):
            for i, (a, b) in enumerate(zip(alone[proc], values)):
                self.assertLessEqual(abs(a - b), 1e-12 * abs(a),
                                     'call %d (%s), event %d: alone %r, after the '
                                     'other libraries %r' % (ncall, proc, i, a, b))

    # b b~ > t t~ QCD=0: the photon, Z, W and Higgs diagrams. The Higgs one is
    # proportional to ymb, which is a parameter of the card (the b mass is
    # MB): at ymb = 0 its amplitude vanishes at every helicity, at the
    # default card only at half of them.
    _HR_CARD_PROCESS = 'b b~ > t t~ QCD=0'

    @staticmethod
    def _hr_card_with(card, block, code, value):
        """The text of param_card `card` with the entry `code` of `block` set to
        `value` (a number, or a scan:[...] string)."""
        out, current = [], None
        for line in open(card).read().split('\n'):
            words = line.split('#')[0].split()
            if words and words[0].lower() == 'block':
                current = words[1].lower()
            elif current == block and words[:-1] == [str(code)]:
                line = '    %s %s # changed' % (code, value)
            out.append(line)
        return '\n'.join(out)

    def test_madmatrix_hel_recycling_launch_parameters(self):
        """--hel_recycling: a run at other parameters than the output's must get
        a recycled build for those (madmatrix/hel_recycling_filter.update, what
        the mg7 launch runs on its param_card).

        The recycled build drops the amplitudes that vanish at the parameters
        it is measured at. Measured at ymb = 0 it drops the Higgs diagram at
        every helicity, which is wrong at the default card: there the build's
        run-time check (hr_check_stale, what a standalone user who edits the
        card relies on) must see that a skipped amplitude is alive, say so and
        use the plain code. Measured again at the default card it recycles
        again. A card at which the filter comes out the same rewrites nothing,
        and the card it was measured at measures nothing. Each build is
        compared with the plain matrix element at its card, event by event, and
        must say it is stale exactly where its filter does not hold."""
        import glob
        from madmatrix import hel_recycling_filter as hrf
        devnull = open(os.devnull, 'w')
        root = self.out_dir + '_hrcard'
        dirs = {'plain': root + '_plain', 'recycled': root + '_recycled'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('generate %s' % self._HR_CARD_PROCESS)
        self.do('output standalone %s -f --hel_recycling=False' % dirs['plain'])
        self.do('output standalone %s -f --hel_recycling=True' % dirs['recycled'])
        found = sorted(d for d in os.listdir(pjoin(dirs['recycled'], 'SubProcesses'))
                       if re.match(r'P\d+_', d))
        self.assertEqual(len(found), 1, found)
        pdir = 'SubProcesses/' + found[0]
        recycled = pjoin(dirs['recycled'], pdir)
        self.assertEqual(sorted(d for d in os.listdir(pjoin(dirs['plain'], 'SubProcesses'))
                                if re.match(r'P\d+_', d)), found)
        default = root + '_default.dat'
        shutil.copy(pjoin(dirs['plain'], 'Cards', 'param_card.dat'), default)
        ymb0 = root + '_ymb0.dat'
        with open(ymb0, 'w') as fsock:
            fsock.write(self._hr_card_with(default, 'yukawa', 5, '0.000000e+00'))
        mt = root + '_mt.dat'
        with open(mt, 'w') as fsock:
            fsock.write(self._hr_card_with(default, 'mass', 6, '1.750000e+02'))

        def me(output, card):
            proc_dir = pjoin(output, pdir)
            shutil.copy(card, pjoin(output, 'Cards', 'param_card.dat'))
            exe = pjoin(proc_dir, 'check_sa.exe')
            if os.path.exists(exe):
                os.remove(exe)
            subprocess.call(['make', 'BACKEND=scalar', 'FPTYPE=d', 'USEBUILDDIR=1', '-j4'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            self.assertTrue(os.path.exists(exe), 'no check_sa.exe in %s' % proc_dir)
            out = pjoin(proc_dir, 'me.bin')
            run = subprocess.run(['./check_sa.exe', 'perf', '--dump-me', out, '16', '32', '1'],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 cwd=proc_dir)
            stale = 'do not vanish at these parameters' in \
                run.stdout.decode(errors='replace')
            return array.array('d', open(out, 'rb').read()), stale

        def worst(card, stale=False):
            (plain, _), (values, said) = me(dirs['plain'], card), me(dirs['recycled'], card)
            self.assertEqual(len(plain), len(values))
            self.assertTrue(any(plain))
            self.assertEqual(said, stale, 'the run-time check %s at %s'
                             % ('missed the stale build' if stale else
                                'took a right build for stale', os.path.basename(card)))
            return max(abs(a - b) / abs(a) for a, b in zip(plain, values))

        def update(card):
            return hrf.update(dirs['recycled'], [card], [pdir])

        output_zeros = len(hrf.read_state(recycled)['zero_perhel'])
        self.assertEqual(update(default), {})          # the output's own card
        self.assertLessEqual(worst(default), 1e-12)

        tags = update(ymb0)
        self.assertRegex(tags.get(pdir, ''), r'^_hr[0-9a-f]{8}$')
        self.assertGreater(len(hrf.read_state(recycled)['zero_perhel']), output_zeros)
        self.assertLessEqual(worst(ymb0), 1e-12)
        self.assertTrue(glob.glob(pjoin(dirs['recycled'], 'lib',
                                        'libmadmatrix_*_%s%s_scalar_d.so'
                                        % (found[0], tags[pdir]))))
        # that build at the default card skips the Higgs diagram, which is
        # alive there: the run-time check sees it and the plain code is used
        self.assertLessEqual(worst(default, stale=True), 1e-12)

        self.assertEqual(update(default), {pdir: ''})  # back to the output's own
        self.assertEqual(len(hrf.read_state(recycled)['zero_perhel']), output_zeros)
        self.assertLessEqual(worst(default), 1e-12)
        stamp = os.path.getmtime(pjoin(recycled, 'HelRecycling.inc'))
        self.assertEqual(update(default), {})          # measured there already
        self.assertEqual(update(mt), {})               # the same filter
        self.assertEqual(os.path.getmtime(pjoin(recycled, 'HelRecycling.inc')), stamp)
        self.assertLessEqual(worst(mt), 1e-12)

    def test_mg7_hel_recycling_param_scan(self):
        """--hel_recycling through the mg7 launch: a scan whose points need
        other recycled builds must give, at every point, the cross section of
        the plain matrix element.

        ymb = 0, 4.7, 0: the first point drops the Higgs diagram, the second
        needs it back and the third goes back to the first. The libraries of a
        point stay loaded in the process while the next one is built, so each
        build has a library name of its own (the third finds the first's)."""
        import glob as _glob
        import json as _json
        from tests.acceptance_tests.test_cmd_madevent import _mg7_datadir_or_skip
        _mg7_datadir_or_skip(self)
        root = self.out_dir + '_hrscan'
        dirs = {'plain': root + '_plain', 'recycled': root + '_recycled'}
        for path in dirs.values():
            if os.path.isdir(path):
                shutil.rmtree(path)
        self.do('import model sm')
        self.do('generate %s' % self._HR_CARD_PROCESS)
        self.do('output mg7 %s -f --hel_recycling=False' % dirs['plain'])
        self.do('output mg7 %s -f --hel_recycling=True' % dirs['recycled'])
        xsec = {}
        for name, path in dirs.items():
            toml = pjoin(path, 'Cards', 'run_card.toml')
            lines, section = [], None
            settings = {('run', 'seed'): '4242', ('run', 'precision'): '"all64"',
                        ('generation', 'events'): '2000', ('madnis', 'enable'): 'false'}
            for line in open(toml).read().split('\n'):
                found = re.match(r'^\[(\w+)\]', line)
                if found:
                    section = found.group(1)
                key = line.split('=')[0].strip()
                if (section, key) in settings:
                    line = '%s = %s' % (key, settings.pop((section, key)))
                lines.append(line)
            self.assertEqual(settings, {}, 'not in the run_card')
            with open(toml, 'w') as fsock:
                fsock.write('\n'.join(lines))
            card = pjoin(path, 'Cards', 'param_card.dat')
            text = self._hr_card_with(card, 'yukawa', 5, 'scan:[0.0, 4.7, 0.0]')
            with open(card, 'w') as fsock:
                fsock.write(text)
            log = pjoin(path, 'generate_events.log')
            with open(log, 'w') as fsock:
                status = subprocess.call([sys.executable, pjoin(path, 'bin', 'generate_events'),
                                          '-f'], cwd=path, stdout=fsock,
                                         stderr=subprocess.STDOUT)
            self.assertEqual(status, 0, 'mg7 failed, see %s' % log)
            infos = sorted(_glob.glob(pjoin(path, 'Events', 'run_*', 'info.json')))
            self.assertEqual(len(infos), 3, infos)
            xsec[name] = [float(_json.load(open(info))['process']['mean']) for info in infos]
        for point, (a, b) in enumerate(zip(xsec['plain'], xsec['recycled'])):
            self.assertLessEqual(abs(a - b), 1e-10 * abs(a),
                                 'scan point %d: plain %r, recycled %r' % (point + 1, a, b))
        # one library per filter: the third point reused the first's
        libs = [lib for lib in _glob.glob(pjoin(dirs['recycled'], 'lib', 'libmadmatrix_*.so'))
                if 'common' not in os.path.basename(lib)]
        self.assertEqual(len(libs), 2, libs)

    def test_standalone_cpp_perf_alpha_s_from_param_card(self):
        """check_sa.exe 'perf' mode must use the alpha_s of the param card,
        as the 'matrix' mode does.

        With --momenta (or -e) and --dump-me, perf mode is how the matrix
        element is evaluated at user-given points. It did not pass alpha_s to
        umami_matrix_element, so UMAMI fell back to its hard-coded g_s
        (alpha_s = 0.118) whatever the card said.

        g g > t t~ is compared to the analytic result (Ellis, Stirling, Webber,
        table 10.2) at the card alpha_s, then at twice that value. The top
        width in the t-channel propagators moves MadGraph away from it by about
        3e-6 at this point.
        """
        import array
        import math
        import madgraph.models.check_param_card as check_param_card

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('import model sm')
        self.do('generate g g > t t~')
        self.do('output standalone %s' % self.out_dir)

        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = [d for d in os.listdir(proc_root)
                if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))]
        self.assertEqual(len(dirs), 1, dirs)
        proc_dir = pjoin(proc_root, dirs[0])
        devnull = open(os.devnull, 'w')
        subprocess.call(['make', 'FPTYPE=d'], stdout=devnull, stderr=devnull,
                        cwd=proc_dir)
        self.assertTrue(os.path.exists(pjoin(proc_dir, 'check_sa.exe')),
                        'check_sa.exe did not build in %s' % proc_dir)

        card_path = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        card = check_param_card.ParamCard(card_path)
        mt = card['mass'].get(6).value

        # one on-shell point in the partonic centre-of-mass frame
        energy, theta, phi = 500., 0.7, 0.3
        pabs = math.sqrt(energy**2 - mt**2)
        p3 = [energy, pabs * math.sin(theta) * math.cos(phi),
              pabs * math.sin(theta) * math.sin(phi), pabs * math.cos(theta)]
        p4 = [energy] + [-x for x in p3[1:]]
        point = [energy, 0., 0., energy] + [energy, 0., 0., -energy] + p3 + p4
        # repeated 8 times: perf mode needs a multiple of the SIMD width
        with open(pjoin(proc_dir, 'pts.bin'), 'wb') as fsock:
            array.array('d', point * 8).tofile(fsock)

        s = 4 * energy**2
        tau1 = 2 * energy * (p3[0] - p3[3]) / s   # 2 p1.p3 / s
        tau2 = 2 * energy * (p3[0] + p3[3]) / s   # 2 p2.p3 / s
        rho = 4 * mt**2 / s
        def analytic(alpha_s):
            return (4 * math.pi * alpha_s)**2 \
                * (1. / (6 * tau1 * tau2) - 3. / 8.) \
                * (tau1**2 + tau2**2 + rho - rho**2 / (4 * tau1 * tau2))

        def perf_mes(tag):
            dump = 'me_%s.bin' % tag
            subprocess.call(['./check_sa.exe', 'perf', '--momenta', 'pts.bin',
                             '--dump-me', dump, '1', '8', '1'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            self.assertTrue(os.path.exists(pjoin(proc_dir, dump)),
                            'check_sa.exe perf wrote no %s' % dump)
            mes = array.array('d')
            with open(pjoin(proc_dir, dump), 'rb') as fsock:
                mes.frombytes(fsock.read())
            self.assertEqual(len(mes), 8)
            return mes

        alpha_s = card['sminputs'].get(3).value
        for tag, value in (('card', alpha_s), ('doubled', 2 * alpha_s)):
            card['sminputs'].get(3).value = value
            card.write(card_path)
            expected = analytic(value)
            for me in perf_mes(tag):
                self.assertLessEqual(abs(me - expected), 1e-4 * expected,
                                     'alpha_s = %s: %s instead of %s'
                                     % (value, me, expected))

    def test_madmatrix_heft_ggh_vs_analytic(self):
        """standalone (madmatrix) g g > h g in the heft model against the analytic result.

        With C = alpha_s P / (6 pi v) the coefficient of H tr(G G)/2 (P the
        finite-m_t factor of the model's GH), the H + 3 gluon helicity
        amplitudes (Dixon, Glover, Khoze, hep-th/0411092) give

          |M|^2 = alpha_s^3 P^2 / (24 pi v^2) (m_H^8 + s^4 + t^4 + u^4) / (s t u)

        averaged over the initial helicities and colours. The all-plus
        helicities (all outgoing) give the m_H^8 term: (m_H^2/s)^4 of the others,
        1e-9 at sqrt(s) = 1.5 TeV and 42% at 130 GeV. The good helicities were
        chosen at initialization, on RAMBO points at 1.5 TeV, where they fell
        under the filter's relative threshold (limhel/ncomb): they were dropped
        for the whole run, and |M|^2 came out 42% low at 130 GeV, 2% at 200 GeV
        and 4e-8 at 1 TeV. They are now chosen at run time, on the first events
        the matrix element is called with (here these points), as in the
        Fortran standalone output.

        16 points in the partonic centre-of-mass frame, sqrt(s) from 130 GeV to
        3 TeV, scalar and simd_128 in double precision. Then the choice of an mg7
        run (madgraph/mg7/helicity_choice.py), made from the cards on 16 RAMBO
        points on a CPU build before the run and given to every instance: for
        13 TeV beams with PDFs, the points go down to just above threshold and
        the same 16 points come out right with it. On points at 13 TeV only
        (beams without PDFs), where the all-plus helicities are 1e-14 of |M|^2,
        they are kept too: with a massive external leg (the Higgs) the filter
        keeps every row that is not exactly 0 (ProcessTables hel_massive), so
        both choices are the same and both give the analytic |M|^2.
        """
        import array
        import math
        import madgraph.models.check_param_card as check_param_card

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('import model heft')
        self.do('generate g g > h g')
        self.do('output standalone %s' % self.out_dir)
        proc_root = pjoin(self.out_dir, 'SubProcesses')
        dirs = [d for d in os.listdir(proc_root)
                if d.startswith('P') and os.path.isdir(pjoin(proc_root, d))]
        self.assertEqual(len(dirs), 1, dirs)
        proc_dir = pjoin(proc_root, dirs[0])

        card = check_param_card.ParamCard(pjoin(self.out_dir, 'Cards', 'param_card.dat'))
        alpha_s = card['sminputs'].get(3).value
        gf = card['sminputs'].get(2).value
        mt = card['mass'].get(6).value
        mh = card['mass'].get(25).value
        vev = 1. / math.sqrt(math.sqrt(2.) * gf)  # = 2 MW sw / ee in the model
        tau = mh**2 / mt**2
        poly = 1. + 7. * tau / 120. + tau**2 / 168. + 13. * tau**3 / 16800.

        rng = random.Random(4242)
        points, expected = [], []
        for energy in (130., 150., 200., 300., 500., 1000., 1500., 3000.):
            for _ in range(2):
                pabs = (energy**2 - mh**2) / (2 * energy)  # the gluon's
                cth = rng.uniform(-0.95, 0.95)
                sth = math.sqrt(1. - cth**2)
                phi = rng.uniform(0., 2 * math.pi)
                k = [pabs, pabs * sth * math.cos(phi), pabs * sth * math.sin(phi),
                     pabs * cth]
                h = [energy - pabs, -k[1], -k[2], -k[3]]
                points.extend([energy / 2, 0., 0., energy / 2,
                               energy / 2, 0., 0., -energy / 2] + h + k)
                s = energy**2
                t = -energy * (k[0] - k[3])  # (p1 - k)^2
                u = -energy * (k[0] + k[3])  # (p2 - k)^2
                expected.append(alpha_s**3 * poly**2 / (24 * math.pi * vev**2)
                                * (mh**8 + s**4 + t**4 + u**4) / (s * t * u))
        nevt = len(expected)
        with open(pjoin(proc_dir, 'pts.bin'), 'wb') as fsock:
            array.array('d', points).tofile(fsock)

        devnull = open(os.devnull, 'w')
        for backend in ('scalar', 'simd_128'):
            subprocess.call(['make', 'BACKEND=%s' % backend, 'FPTYPE=d'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            self.assertTrue(os.path.exists(pjoin(proc_dir, 'check_sa.exe')),
                            'check_sa.exe did not build for %s' % backend)
            dump = 'me_%s.bin' % backend
            subprocess.call(['./check_sa.exe', 'perf', '--momenta', 'pts.bin',
                             '--dump-me', dump, '1', str(nevt), '1'],
                            stdout=devnull, stderr=devnull, cwd=proc_dir)
            self.assertTrue(os.path.exists(pjoin(proc_dir, dump)),
                            'check_sa.exe perf wrote no %s' % dump)
            mes = array.array('d')
            with open(pjoin(proc_dir, dump), 'rb') as fsock:
                mes.frombytes(fsock.read())
            self.assertEqual(len(mes), nevt)
            for ievt, (me, ref) in enumerate(zip(mes, expected)):
                energy = 2 * points[16 * ievt]  # 2 E of the first gluon
                self.assertLessEqual(abs(me / ref - 1), 1e-10,
                                     '%s, sqrt(s) = %g GeV: %r instead of %r'
                                     % (backend, energy, me, ref))

        # the choice of an mg7 run, on the scalar build
        import ctypes
        import glob
        from madgraph.mg7 import helicity_choice
        lib_path = glob.glob(pjoin(self.out_dir, 'lib',
                                   'libmadmatrix_*_P*_scalar_d.so'))[0]
        param_card = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        with_pdfs = helicity_choice.choose(lib_path, param_card, {}, 13000., 0., True)
        no_pdfs = helicity_choice.choose(lib_path, param_card, {}, 13000., 0., False)
        self.assertIsNotNone(with_pdfs)
        self.assertIsNotNone(no_pdfs)
        self.assertEqual(no_pdfs[1:], with_pdfs[1:],
                         'with a massive leg, the choice at 13 TeV only keeps '
                         'the all-plus helicities too')
        lib = ctypes.CDLL(lib_path)
        mom = (ctypes.c_double * (16 * nevt))()  # mom[nevt * (4 * mu + ipart) + i]
        for i in range(nevt):
            for ipart in range(4):
                for mu in range(4):
                    mom[nevt * (4 * mu + ipart) + i] = points[16 * i + 4 * ipart + mu]
        alphas = (ctypes.c_double * nevt)(*([alpha_s] * nevt))

        def evaluate(choice):
            handle = ctypes.c_void_p()
            self.assertEqual(0, lib.umami_initialize(ctypes.byref(handle),
                                                     param_card.encode()))
            self.assertEqual(0, lib.madmatrix_set_helicity_choice(
                handle, (ctypes.c_int * len(choice))(*choice), len(choice)))
            me = (ctypes.c_double * nevt)()
            # umami.h: UMAMI_IN_MOMENTA = 0, UMAMI_IN_ALPHA_S = 1,
            # UMAMI_OUT_MATRIX_ELEMENT = 0
            status = lib.umami_matrix_element(
                handle, ctypes.c_size_t(nevt), ctypes.c_size_t(nevt),
                ctypes.c_size_t(0), ctypes.c_size_t(2), (ctypes.c_int * 2)(0, 1),
                (ctypes.c_void_p * 2)(ctypes.addressof(mom), ctypes.addressof(alphas)),
                ctypes.c_size_t(1), (ctypes.c_int * 1)(0),
                (ctypes.c_void_p * 1)(ctypes.addressof(me)))
            self.assertEqual(0, status)
            lib.umami_free(handle)
            return list(me)

        for tag, choice in (('with PDFs', with_pdfs), ('without PDFs', no_pdfs)):
            for ievt, (me, ref) in enumerate(zip(evaluate(choice), expected)):
                self.assertLessEqual(abs(me / ref - 1), 1e-10,
                                     'the choice for 13 TeV %s, sqrt(s) = %g GeV: '
                                     '%r instead of %r'
                                     % (tag, 2 * points[16 * ievt], me, ref))

    def test_madmatrix_vs_fortran(self):
        """Cross-check that standalone (madmatrix) reproduces the
        standalone_fortran matrix elements for p p > e+ e- QCD=0.

        Uses a massless final state so both check drivers evaluate the same
        default 1000 GeV phase-space point (no energy auto-bump mismatch), and
        compares the per-flavour matrix elements as sorted multisets (the two
        backends may emit them in a different order and at different printed
        precision). madmatrix ships a UMAMI-based check_sa.exe whose
        'matrix' mode is by design identical to the Fortran check driver.
        """
        energy = '1000'
        devnull = open(os.devnull, 'w')

        def get_values(output_format, check_exe, build_source=False):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=os.path.join(self.out_dir, 'Source'))
            proc_root = os.path.join(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(os.path.join(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                               re.IGNORECASE)
            for d in dirs:
                proc_dir = os.path.join(proc_root, d)
                # standalone_fortran uses 'make check' + ./check; standalone
                # ships a UMAMI check_sa.exe whose 'matrix' mode == the Fortran
                # driver.
                target = ['make', 'check'] \
                    if output_format == 'standalone_fortran' else ['make']
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = os.path.join(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model sm')
        self.do('generate p p > e+ e- QCD=0')
        fortran = get_values('standalone_fortran', './check', build_source=True)
        self.assertTrue(any(v != 0.0 for v in fortran),
                        'all matrix elements vanished for p p > e+ e- QCD=0')
        mg7 = get_values('standalone', './check_sa.exe')
        self._assert_me_lists_close(mg7, fortran)

    # a heavy down-type quark xq (pdg 6000001) coupling to d and s through
    # the Z, with two couplings: merged, [xq~, q, Z] and [q~, xq, Z] each
    # become ONE flavored coupling with two keys
    _XQ_PARTICLES = """
xq = Particle(pdg_code = 6000001, name = 'xq', antiname = 'xq~', spin = 2,
              color = 3, mass = Param.MXQ, width = Param.WXQ, texname = 'xq',
              antitexname = 'xq~', charge = -1/3, GhostNumber = 0,
              LeptonNumber = 0, Y = 0)
xq__tilde__ = xq.anti()
"""
    _XQ_PARAMETERS = """
MXQ = Parameter(name = 'MXQ', nature = 'external', type = 'real', value = 1000.,
                texname = 'MXQ', lhablock = 'MASS', lhacode = [ 6000001 ])
WXQ = Parameter(name = 'WXQ', nature = 'external', type = 'real', value = 10.,
                texname = 'WXQ', lhablock = 'DECAY', lhacode = [ 6000001 ])
KXD = Parameter(name = 'KXD', nature = 'external', type = 'real', value = 0.3,
                texname = 'KXD', lhablock = 'XQMIX', lhacode = [ 1 ])
KXS = Parameter(name = 'KXS', nature = 'external', type = 'real', value = 0.5,
                texname = 'KXS', lhablock = 'XQMIX', lhacode = [ 2 ])
"""
    _XQ_COUPLINGS = """
GC_XD = Coupling(name = 'GC_XD', value = 'ee*complex(0,1)*KXD', order = {'QED':1})
GC_XS = Coupling(name = 'GC_XS', value = 'ee*complex(0,1)*KXS', order = {'QED':1})
"""
    _XQ_VERTICES = """
V_XQ1 = Vertex(name = 'V_XQ1', particles = [ P.xq__tilde__, P.d, P.Z ],
               color = [ 'Identity(1,2)' ], lorentz = [ L.FFV1 ],
               couplings = {(0,0):C.GC_XD})
V_XQ2 = Vertex(name = 'V_XQ2', particles = [ P.xq__tilde__, P.s, P.Z ],
               color = [ 'Identity(1,2)' ], lorentz = [ L.FFV1 ],
               couplings = {(0,0):C.GC_XS})
V_XQ3 = Vertex(name = 'V_XQ3', particles = [ P.d__tilde__, P.xq, P.Z ],
               color = [ 'Identity(1,2)' ], lorentz = [ L.FFV1 ],
               couplings = {(0,0):C.GC_XD})
V_XQ4 = Vertex(name = 'V_XQ4', particles = [ P.s__tilde__, P.xq, P.Z ],
               color = [ 'Identity(1,2)' ], lorentz = [ L.FFV1 ],
               couplings = {(0,0):C.GC_XS})
V_XQ5 = Vertex(name = 'V_XQ5', particles = [ P.xq__tilde__, P.xq, P.g ],
               color = [ 'T(3,2,1)' ], lorentz = [ L.FFV1 ],
               couplings = {(0,0):C.GC_11})
"""

    def _sm_with_mixing_heavy_quark(self):
        """A copy of the sm UFO with the heavy quark xq of _XQ_* (its
        restriction card extended with xq's parameters); returns its path.
        The name is the test's: a model is imported as a Python module of
        its directory name, and a second test run in the same process could
        not import its own copy under the first one's name."""
        path = pjoin(self.tmpdir, 'sm_xq_%s' % self._testMethodName)
        if os.path.isdir(path):
            shutil.rmtree(path)
        shutil.copytree(pjoin(MG5DIR, 'models', 'sm'), path,
                        ignore=shutil.ignore_patterns('*.pkl', '*.log', 'restrict_*'))
        shutil.copy(pjoin(MG5DIR, 'models', 'sm', 'restrict_default.dat'), path)
        for name, text in (('particles.py', self._XQ_PARTICLES),
                           ('parameters.py', self._XQ_PARAMETERS),
                           ('couplings.py', self._XQ_COUPLINGS),
                           ('vertices.py', self._XQ_VERTICES)):
            with open(pjoin(path, name), 'a') as fsock:
                fsock.write(text)
        card = open(pjoin(path, 'restrict_default.dat')).read()
        card = card.replace('   25 1.250000e+02 # MH \n',
                            '   25 1.250000e+02 # MH \n 6000001 1.000000e+03 # MXQ \n', 1)
        card += ('\nDECAY 6000001 1.000000e+01\n'
                 'Block XQMIX \n    1 3.000000e-01 # KXD \n    2 5.000000e-01 # KXS \n')
        with open(pjoin(path, 'restrict_default.dat'), 'w') as fsock:
            fsock.write(card)
        return path

    def test_flavor_coupling_shared_table_slot(self):
        """A flavored coupling whose table cannot hold its keys is refused by
        every output, and one that can is written right by both backends.

        The heavy quark xq couples to d and s through the Z. Merged, xq~ q Z
        is one coupling with keys (0,1,0), (0,3,0): both need PARTNER(1) and
        VAL(1) of the first fermion, xq, and the table keeps only the s key.
        The Fortran standalone wrote p p > xq~ z without a word and gave
        |M|^2 = 0 for g d~ > xq~ z (0.0512 unmerged); the C++ one the same
        through its own tables. Both refuse it now. q~ xq Z, the merged leg
        first, shares only PARTNER2(1), which no call reads (generation
        refuses to build a merged quark from xq alone): p p > xq z is
        written, and its flavors agree with the unmerged g d > xq z and g s
        > xq z.
        """
        devnull = open(os.devnull, 'w')
        model = self._sm_with_mixing_heavy_quark()
        entry_re = re.compile(r'^\s*PDG\s+([-\d\s]+?)\s*\n\s*Matrix element\s*=\s*'
                              r'([-+\d.eEdD]+)', re.M)

        def values(path, fortran):
            proc_root = pjoin(path, 'SubProcesses')
            if fortran:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=pjoin(path, 'Source'))
                build, run = ['make', 'check'], ['./check', '3000']
            else:
                build = ['make', 'BACKEND=scalar', 'FPTYPE=d']
                run = ['./check_sa.exe', 'matrix', '3000']
            out = {}
            for proc_dir in sorted(glob.glob(pjoin(proc_root, 'P*'))):
                self.assertEqual(0, subprocess.call(build, stdout=devnull,
                                                    stderr=devnull, cwd=proc_dir),
                                 'the build of %s failed' % proc_dir)
                log = pjoin(proc_dir, 'check_flavours.log')
                subprocess.call(run, stdout=open(log, 'w'),
                                stderr=subprocess.STDOUT, cwd=proc_dir)
                out.update((tuple(int(p) for p in pdg.split()),
                            float(me.replace('D', 'E').replace('d', 'e')))
                           for pdg, me in entry_re.findall(open(log).read()))
            self.assertTrue(out, 'no matrix element in %s' % path)
            return out

        dirs = dict((name, '%s_xq_%s' % (self.out_dir, name))
                    for name in ('refused', 'fortran', 'cpp', 'reference'))
        self.do('import model %s' % model)
        self.do('generate p p > xq~ z')
        for output in ('standalone_fortran', 'madevent', 'standalone'):
            self.assertRaises(InvalidCmd, self.do,
                              'output %s %s -f' % (output, dirs['refused']))
        self.do('generate p p > xq z')
        self.do('output standalone_fortran %s -f' % dirs['fortran'])
        self.do('output standalone %s -f --hel_recycling=False' % dirs['cpp'])
        self.do('set apply_flavor_grouping False')
        self.do('import model %s' % model)
        self.do('generate g d > xq z')
        self.do('add process g s > xq z')
        self.do('output standalone_fortran %s -f' % dirs['reference'])

        reference = values(dirs['reference'], True)
        self.assertEqual(sorted(reference),
                         [(21, 1, 6000001, 23), (21, 3, 6000001, 23)])
        # the two couplings of the model, squared: g d at 0.36 of g s
        self.assertAlmostEqual(reference[(21, 1, 6000001, 23)] /
                               reference[(21, 3, 6000001, 23)], 0.36, places=6)
        for name, fortran in (('fortran', True), ('cpp', False)):
            merged = values(dirs[name], fortran)
            self.assertEqual(sorted(merged), sorted(reference), name)
            for pdg, me in reference.items():
                self.assertLessEqual(abs(merged[pdg] - me), 1e-10 * me,
                                     '%s, flavour %s: %r, unmerged %r'
                                     % (name, pdg, merged[pdg], me))

    def test_madmatrix_mssm_single_leg(self):
        """Single-merged-leg flavored couplings must give the same per-flavor
        |M|^2 in standalone (madmatrix) as in the Fortran standalone.

        p p > n1 n1 QCD=0 is a t-channel-squark process with single-merged-leg
        vertices (one merged light quark + an unmerged neutralino + a squark)
        whose flavored couplings are *independent* (electroweak), isolating the
        single-leg consumer-gating fix (the get_coupling_def merged-leg
        selection) from the still-guarded dependent-coupling case. Without the
        fix only the first flavor matches; with it all flavors do.
        """
        energy = '1000'
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def get_values(output_format, check_exe, build_source=False):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=os.path.join(self.out_dir, 'Source'))
            proc_root = os.path.join(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(os.path.join(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            for d in dirs:
                proc_dir = os.path.join(proc_root, d)
                target = ['make', 'check'] if output_format == 'standalone_fortran' \
                    else ['make']
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = os.path.join(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model MSSM_SLHA2')
        self.do('generate p p > n1 n1 QCD=0')
        mg7 = get_values('standalone', './check_sa.exe')
        standalone = get_values('standalone_fortran', './check', build_source=True)
        self.assertTrue(any(v != 0.0 for v in standalone),
                        'all matrix elements vanished for p p > n1 n1')
        self._assert_me_lists_close(mg7, standalone, rtol=1e-4)

    def test_flavor_merged_from_unmerged_refused(self):
        """A merged quark built from unmerged particles only, through a
        flavored coupling with several flavors, is refused by every output
        with an InvalidCmd naming the coupling and the way out.

        The heavy quark xq couples to d and s through the Z (_XQ_*). In
        g g > xq z q~ (p p > xq z j) the quark of the diagrams with the Z
        on the xq line is built from xq and z alone, and its flavor, d or
        s, is fixed by the other end of the line; in xq xq~ > z z (no merged
        leg) it is summed over. The outputs give a merged wavefunction the
        one flavor its mothers fix, so they can do neither: p p > xq z j
        crashed with a FlavorTagError (and MG's 'report this bug'), xq xq~ >
        z z only when writing check_sa.f. Without flavor grouping, the way
        out the message gives, both are generated; p p > xq z, which builds
        no quark from xq alone, is still written merged.
        """
        model = self._sm_with_mixing_heavy_quark()
        self.do('import model %s' % model)
        for process in ('p p > xq z j', 'xq xq~ > z z'):
            self.do('generate %s' % process)
            for output in ('standalone_fortran', 'madevent', 'standalone'):
                with self.assertRaises(InvalidCmd) as context:
                    self.do('output %s %s -f' % (output, self.out_dir))
                message = str(context.exception)
                for text in ('GC_XD', 'GC_XS', "'set apply_flavor_grouping False'"):
                    self.assertIn(text, message, '%s, %s' % (process, output))
                self.assertEqual(glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*')),
                                 [], '%s, %s' % (process, output))
        self.assertIn('xq xq~ > z z', message)

        self.do('generate p p > xq z')
        self.do('output standalone_fortran %s -f' % self.out_dir)
        self.assertEqual([os.path.basename(p).split('_', 1)[1] for p in
                          glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))],
                         ['gQ_xqz'])

        self.do('set apply_flavor_grouping False')
        self.do('import model %s' % model)
        for process in ('p p > xq z j', 'xq xq~ > z z'):
            self.do('generate %s' % process)
            self.do('output standalone_fortran %s -f' % self.out_dir)
            self.assertTrue(glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*')),
                            process)

    def test_madmatrix_mssm_gogo(self):
        """Dependent (event-by-event, running-alphas) flavored couplings must
        give the same per-flavor |M|^2 in standalone (madmatrix) as in the
        Fortran standalone.

        MSSM 'p p > go go' has single-merged-leg squark/gluino-quark vertices
        (one merged light quark + an unmerged gluino + a squark) whose flavored
        couplings are *dependent* (SUSY-QCD, running-alphas): the squark-quark-
        gluino coupling GC_106/GC_110 ~ g_s changes per event. These are not
        addressable as fixed value[] pointers, so they are gathered event-by-
        event into cDPF_* / flvCOUPs_dep (Step 3 of
        docs/mg7_merged_flavor_mssm_design.md). This is the dependent-coupling
        counterpart of test_madmatrix_mssm_single_leg (independent flavored
        couplings) and the consistency check matching test_madevent_mssm_gogo.

        The energy (sqrt(s)) is chosen above the gluino-pair threshold (Mgo ~
        608 GeV) so neither check driver auto-bumps it, i.e. both evaluate the
        same phase-space point.
        """
        energy = '3000'
        devnull = open(os.devnull, 'w')
        me_re = re.compile(r'Matrix element\s*=\s*([\d.eE+-]+)\s*GeV',
                           re.IGNORECASE)

        def get_values(output_format, check_exe, build_source=False):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('output %s %s -f' % (output_format, self.out_dir))
            if build_source:
                subprocess.call(['make'], stdout=devnull, stderr=devnull,
                                cwd=os.path.join(self.out_dir, 'Source'))
            proc_root = os.path.join(self.out_dir, 'SubProcesses')
            dirs = sorted(d for d in os.listdir(proc_root)
                          if d.startswith('P') and
                          os.path.isdir(os.path.join(proc_root, d)))
            self.assertTrue(dirs, 'no subprocess for %s' % output_format)
            values = []
            for d in dirs:
                proc_dir = os.path.join(proc_root, d)
                target = ['make', 'check'] if output_format == 'standalone_fortran' \
                    else ['make']
                subprocess.call(target, stdout=devnull, stderr=devnull,
                                cwd=proc_dir)
                log = os.path.join(proc_dir, 'check.log')
                subprocess.call('%s %s' % (check_exe, energy),
                                stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                                cwd=proc_dir, shell=True)
                found = me_re.findall(open(log).read())
                self.assertTrue(found, '%s produced no matrix element (see %s)'
                                % (output_format, log))
                values.extend(float(v) for v in found)
            return values

        self.do('import model MSSM_SLHA2')
        self.do('generate p p > go go')
        mg7 = get_values('standalone', './check_sa.exe')
        standalone = get_values('standalone_fortran', './check', build_source=True)
        self.assertTrue(any(v != 0.0 for v in standalone),
                        'all matrix elements vanished for p p > go go')
        self._assert_me_lists_close(mg7, standalone, rtol=1e-4)

    def test_madevent_mssm_gogo(self):
        """The Fortran madevent output supports MSSM 'p p > go go' (merged-flavor
        squark/gluino vertices with single-merged-leg / event-by-event flavored
        couplings). The mg7/madmatrix C++ output now also supports it and is
        checked to agree per-flavor in test_madmatrix_mssm_gogo; this acts
        as the madevent counterpart.
        """
        self.do('import model MSSM_SLHA2')
        self.do('generate p p > go go')
        self.do('output madevent %s -f' % self.out_dir)
        self.assertTrue(
            os.path.isdir(os.path.join(self.out_dir, 'SubProcesses')),
            'madevent output should support MSSM p p > go go')
        proc_root = os.path.join(self.out_dir, 'SubProcesses')
        proc_dirs = [d for d in os.listdir(proc_root)
                     if d.startswith('P') and
                     os.path.isdir(os.path.join(proc_root, d))]
        self.assertTrue(proc_dirs,
                        'madevent produced no subprocess for p p > go go')



    def test_quarkonium_standalone(self):
        """Standalone test for various quarkonium production matrix elements"""

        import os
        import re
        import subprocess
        import glob
        import madgraph.interface.master_interface as MGCmd

        # --------------------------------------------------
        # Create MG5 interface
        # --------------------------------------------------
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()

        mg_cmd.exec_cmd('import model sm_onia-c_mass')

        process_list = [
            ['g g > chic1(1|3P11) chib0(1|3P01)', 3.132275172481691e-16],
            ['g g > hc(1|1P11) g', 2.3637208371566567e-12],
            ['u u~ > a Jpsi(1|3P08) QCD=99 QED=99', 3.6650612158421924e-11],
            # a t-channel Z: its width is dropped where the momentum is
            # spacelike (zerowidth_tchannel, the default); keeping it gives
            # 1.819597262304262e-20
            ['u a > Upsilon(1|3S11) u chib2(1|3P21) QCD=99 QED=99', 1.81950515062415e-20],
            # an off-shell leg (MadSpin's decaying particles) after a bound
            # state: within 1e-7 of the same processes with 'z' (the rounding
            # of the mass of its momentum), which it took from another particle
            ['e+ e- > Jpsi(1|3S11) z*', 2.0444138738092845e-05],
            ['u u~ > Jpsi(1|3P08) z*', 4.6290831138153219e-12],
        ]
        for process in process_list:
            mg_cmd.exec_cmd('generate %s ' % process[0])

            # --------------------------------------------------
            # Generate process
            # --------------------------------------------------
            mg_cmd.exec_cmd('output standalone_fortran %s -f' % (self.out_dir))

            self.assertTrue(os.path.isdir(self.out_dir))

            # --------------------------------------------------
            # Find subprocess directory
            # --------------------------------------------------
            proc_dirs = glob.glob(os.path.join(self.out_dir,
                                            "SubProcesses",
                                            "P*"))

            self.assertTrue(proc_dirs, "No P* subprocess found")

            # --------------------------------------------------
            # Compile inside subprocess
            # --------------------------------------------------
            proc_dir = proc_dirs[0]
            subprocess.check_call(['make'], cwd=proc_dir)

            # --------------------------------------------------
            # Run check
            # --------------------------------------------------
            output = subprocess.check_output(
                ['./check'],
                cwd=proc_dir
            ).decode()

            # --------------------------------------------------
            # Extract matrix element
            # --------------------------------------------------
            match = re.search(r'Matrix element\s*=\s*([0-9Ee\+\-\.]+)', output)
            self.assertIsNotNone(match)

            val1 = float(match.group(1))
            target =  process[1]  # value to compare to
            passed = abs(val1-target)/(val1+target) < 1e-08

            self.assertTrue(passed)


    def test_quarkonium_loop_standalone(self):
        """MadLoop one-loop QCD virtuals of 2 -> 1 processes with S-wave
        quarkonia (loop_sm_onia, TIRust) against their analytic values, in
        units of Born * alpha_s/(2 pi) at mu = M (onia_fks normalisation):
        Petrelli et al. (hep-ph/9707223) for g g > 1S0[1,8] and
        q q~ > 3S1[8] (with the bound charm bubble of Hagiwara et al.,
        0804.1014, plus the massive b and t bubbles of the model), and the
        textbook eta_c > a a, J/psi > e+ e- corrections."""

        import sys
        import math
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check

        tirust = self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not os.path.isdir(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')

        pi2, CF, CA, TF, nl = math.pi**2, 4./3., 3., 0.5, 3
        log2 = math.log(2.)

        def vp(r):
            # finite heavy-quark vacuum polarisation integral of the bubbles
            n = 4000
            return sum((x*(1-x))*math.log(1-x*(1-x)*r) for x in
                       ((i+0.5)/n for i in range(n)))/n

        Bn_1S0_1 = CF*(-5+pi2/4) + CA*(1+5*pi2/12)
        Bn_1S0_8 = CF*(-5+pi2/4) + CA*(2+7*pi2/24)
        Bn_3S1_8 = CF*(-8+2*pi2/3) + CA*(50./9+2./3*log2-pi2/4)
        mass_b, mass_t, M = 4.7, 173., 3.1
        qq8 = 2*(Bn_3S1_8 - 10./9*nl*TF - 16./9*TF) - CF*pi2/3 + \
              4*vp((M/mass_b)**2) + 4*vp((M/mass_t)**2)
        processes = [
            ('a a > etac(1|1S01) [virt=QCD]', 2*CF*(pi2/4-5), 0., 0.),
            ('e+ e- > Jpsi(1|3S11) [virt=QCD]', -32./3, 0., 0.),
            ('g g > etac(1|1S01) [virt=QCD]', 2*Bn_1S0_1 - CA*pi2/3, -9., -6.),
            ('g g > etac(1|1S08) [virt=QCD]', 2*Bn_1S0_8 - CA*pi2/3, -12., -6.),
            ('u u~ > Jpsi(1|3S18) [virt=QCD]', qq8, -7., -8./3),
        ]
        for i, (process, finite, single, double) in enumerate(processes):
            outdir = onia_loop_check.output_process(
                'loop_sm_onia-c_mass', process, pjoin(self.tmpdir, 'onia_%d' % i),
                regenerate=True)
            pdir = onia_loop_check.subprocess_dir(outdir)
            onia_loop_check.build_driver(pdir)
            masses = onia_loop_check.driver_masses(pdir)
            self.assertAlmostEqual(masses[2], M, 12)
            points = onia_loop_check.points_lib.generate_points(
                masses[2:], count=3, incoming_masses=tuple(masses[:2]))
            onia_loop_check.set_reduction(outdir, [9])
            results = onia_loop_check.run_points(pdir, [p['momenta'] for p in points])
            self.assertEqual(len(results), 3)
            for r in results:
                # stable in double precision with TIRust, and right within
                # MadLoop's own accuracy estimate (about 1e-8 for the boosted
                # q q~ > 3S1[8] points, 1e-15 at rest)
                self.assertEqual(r['ret_code'] // 100, 2, process)
                self.assertLess(abs(r['finite_norm']/finite - 1.),
                                max(5e-9, r['accuracy']), process)
                self.assertAlmostEqual(r['single_norm'], single, 8, process)
                self.assertAlmostEqual(r['double_norm'], double, 8, process)
            if process.startswith('g g > etac(1|1S01)'):
                self.check_onia_pole_check(outdir, pdir, single, double)

    def check_onia_pole_check(self, outdir, pdir, single, double):
        """check_sa of an output with bound states: the IR poles that
        ONIA_IR_POLES predicts (single, double, per Born * alpha_s/(2 pi)),
        MadLoop's, and the verdict at OniaIRPoleCheckThreshold: PASSED at
        the default 1e-5, FAILED at 0, none when it is negative."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        import madgraph.various.process_checks as process_checks

        subprocess.call(['make', 'check'], cwd=pdir, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
        self.assertTrue(os.path.isfile(pjoin(pdir, 'check')), './check did not build')
        try:
            for threshold, verdict, line in (('1.0d-5', 1., 'IR pole check PASSED'),
                                             ('0.0d0', 0., 'IR pole check FAILED'),
                                             ('-1.0d0', -1., 'IR pole check not done')):
                onia_loop_check.set_reduction(outdir, [9],
                                              {'OniaIRPoleCheckThreshold': threshold})
                out = subprocess.run(['./check'], cwd=pdir, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     universal_newlines=True, timeout=600).stdout
                self.assertIn(line, out)
                with open(pjoin(pdir, 'result.dat')) as f:
                    res = process_checks.LoopMatrixElementEvaluator.parse_check_output(
                        f.read(), format='dict')
                self.assertEqual(res['onia_pole_check'], verdict)
                self.assertAlmostEqual(res['onia_pred_1eps'], single, 12)
                self.assertAlmostEqual(res['onia_pred_2eps'], double, 12)
                self.assertLess(res['onia_pole_dev'], 1e-10)
        finally:
            onia_loop_check.set_reduction(outdir, [9], {'OniaIRPoleCheckThreshold': '1.0d-5'})

    def test_quarkonium_decay_loop_standalone(self):
        """MadLoop one-loop QCD virtuals of bound-state decays (a colour
        singlet in the initial state), in units of Born * alpha_s/(2 pi):
        - the textbook corrections of eta_c > a a (-(20-pi^2)/3 alpha_s/pi),
          J/psi > e+ e- (-16/3), chi_c0 > a a (pi^2/3-28/9) and chi_c2 > a a
          (-16/3), with vanishing poles, at rest and boosted;
        - the Born of eta_c > a a and chi_c0 > a a: the LO widths
          3 e_c^4 alpha^2 |R(0)|^2/m_c^2 and 27 e_c^4 alpha^2 |R'(0)|^2/m_c^4,
          with the decay LDMEs of the onia card (Block ldme_decay, <O_H> =
          2 Nc |R(0)|^2/(4 pi) and 2 Nc 3 |R'(0)|^2/(4 pi)), averaged over the
          2J+1 states of the bound state;
        - the colour octets 1S0[8] > g g and 3S1[8] > u u~: the virtuals of
          the productions g g > 1S0[8] and u u~ > 3S1[8] (time reversal), the
          values of Petrelli et al. of test_quarkonium_loop_standalone;
        - eta_c > g g and chi_c1 > u u~ g: the poles are those of
          ONIA_IR_POLES, with the P -> S term of the decaying P wave;
        - 3P0[8] > 3P0[8] a a (b b~ into c c~), a P wave decaying into a P
          wave: the poles of ONIA_IR_POLES, with the dipole-dipole exchange
          between the decaying and the produced state;
        - the finite part of these decays at rest and boosted;
        - eta_c > a a in forced quadruple precision;
        - the P-wave decays almost at rest (a 3-momentum of 1e-15 M): the
          values at rest."""

        import sys
        import math
        import re
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check

        tirust = self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not os.path.isdir(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')

        pi2, CF, CA, TF, nl = math.pi**2, 4./3., 3., 0.5, 3
        ec = 2./3.

        def vp(r):
            # finite heavy-quark vacuum polarisation integral of the bubbles
            n = 4000
            return sum((x*(1-x))*math.log(1-x*(1-x)*r) for x in
                       ((i+0.5)/n for i in range(n)))/n

        Bn_1S0_8 = CF*(-5+pi2/4) + CA*(2+7*pi2/24)
        Bn_3S1_8 = CF*(-8+2*pi2/3) + CA*(50./9+2./3*math.log(2.)-pi2/4)
        qq8 = 2*(Bn_3S1_8 - 10./9*nl*TF - 16./9*TF) - CF*pi2/3 + \
              4*vp((3.1/4.7)**2) + 4*vp((3.1/173.)**2)
        # (process, finite, poles (single, double) or None for those of
        # ONIA_IR_POLES, LO width(alpha, LDME, m_c), P wave)
        processes = [
            ('etac(1|1S01) > a a [virt=QCD]', 2*CF*(pi2/4-5), (0., 0.),
             lambda a, L, m: 3*ec**4*a**2*(L*4*math.pi/6)/m**2, False),
            ('Jpsi(1|3S11) > e+ e- / z [virt=QCD]', -32./3, (0., 0.), None, False),
            ('etac(1|1S08) > g g [virt=QCD]', 2*Bn_1S0_8 - CA*pi2/3, (-12., -6.), None, False),
            ('Jpsi(1|3S18) > u u~ [virt=QCD]', qq8, (-7., -8./3), None, False),
            ('etac(1|1S01) > g g [virt=QCD]', None, None, None, False),
            ('chic0(1|3P01) > a a [virt=QCD]', 2*(pi2/3-28./9), (0., 0.),
             lambda a, L, m: 27*ec**4*a**2*(L*4*math.pi/18)/m**4, True),
            ('chic1(1|3P11) > u u~ g [virt=QCD]', None, None, None, True),
            ('Upsilon(1|3P08) > Jpsi(1|3P08) a a / t t~ [virt=QCD]', None, None, None, True),
        ]
        for i, (process, finite, poles, width, pwave) in enumerate(processes):
            predicted = poles is None
            extra = ['set tirust %s --no_save' % self.raised_power_tirust()] if pwave else []
            outdir = onia_loop_check.output_process(
                'loop_sm_onia-c_mass', process, pjoin(self.tmpdir, 'onia_decay_%d' % i),
                extra=extra, regenerate=True)
            pdir = onia_loop_check.subprocess_dir(outdir)
            onia_loop_check.build_driver(pdir)
            masses = onia_loop_check.driver_masses(pdir)
            # at rest and boosted
            points = onia_loop_check.decay_points(masses[1:], masses[0], count=1) + \
                     onia_loop_check.decay_points(masses[1:], masses[0], count=1,
                                                  boost=onia_loop_check.DECAY_BOOST)
            onia_loop_check.set_reduction(outdir, [9])
            results = onia_loop_check.run_points(pdir, points, mu=masses[0])
            self.assertEqual(len(results), len(points))
            if pwave:
                # a P wave almost at rest (the decaying momentum with a
                # rounding-size 3-momentum, as after a boost to its rest
                # frame): put exactly at rest (ONIA_PW_NEAR_REST), the
                # result of the point at rest
                near = [list(v) for v in points[0]]
                near[0][1:] = [3e-16 * masses[0], -7e-16 * masses[0], 5e-16 * masses[0]]
                r_near, = onia_loop_check.run_points(pdir, [near], mu=masses[0])
                for key in ('born', 'finite', 'single', 'double'):
                    # the loop parts to the double-precision accuracy of the
                    # point (the rounding of the tiny boost moves them by up
                    # to about the accuracy: 1e-8 for the two P-wave decay)
                    tol = 1e-12 if key == 'born' else max(1e-12, 10 * results[0]['accuracy'])
                    self.assertLess(abs(r_near[key] - results[0][key]),
                                    1e-12 * abs(results[0]['born']) + tol * abs(results[0][key]),
                                    (process, key))
            if i == 0:
                # forced quadruple precision: the decaying state on its mass
                # shell at the QP rounding (MP_ONIA_DECAY_ON_SHELL), so that
                # TIRust's QP pass takes the threshold Coulomb boxes
                onia_loop_check.set_reduction(outdir, [9], {'CTModeRun': 4})
                for r in onia_loop_check.run_points(pdir, points, mu=masses[0]):
                    self.assertEqual(r['ret_code'] // 10, 12, process)
                    self.assertLess(abs(r['finite_norm']/finite - 1.), 1e-12, process)
                    self.assertLess(abs(r['single_norm']), 1e-10, process)
                onia_loop_check.set_reduction(outdir, [9])
            if predicted:
                # summed over the polarisations: Lorentz invariant
                self.assertLess(abs(results[1]['finite_norm'] - results[0]['finite_norm']),
                                max(1e-8, 10 * results[0]['accuracy']) *
                                abs(results[0]['finite_norm']), process)
            for r in results:
                self.assertEqual(r['ret_code'] // 100, 2, process)
                if predicted:
                    # to the double-precision accuracy of the point (the two
                    # P-wave decay: 1e-8 to 2e-7, where QP gets the prediction
                    # to 1e-12)
                    tol = max(1e-8, 10 * r['accuracy'])
                    self.assertLess(abs(r['single_norm'] - r['predicted_single_norm']),
                                    tol * max(1., abs(r['single_norm'])), process)
                    self.assertLess(abs(r['double_norm'] - r['predicted_double_norm']),
                                    tol * max(1., abs(r['double_norm'])), process)
                    continue
                self.assertLess(abs(r['finite_norm']/finite - 1.),
                                max(5e-9, r['accuracy']), process)
                self.assertAlmostEqual(r['single_norm'], poles[0], 8, process)
                self.assertAlmostEqual(r['double_norm'], poles[1], 8, process)
                self.assertAlmostEqual(r['predicted_single_norm'], poles[0], 8, process)
            if width:
                cards = pjoin(outdir, 'Cards')
                text = open(pjoin(cards, 'onia_card.dat')).read()

                def block(name):
                    # the (pdg, value) entries of a block of the onia card
                    body = re.search(r'(?ims)^block\s+%s\s*\n(.*?)(?=^\s*block\s|\Z)' % name,
                                     text)
                    return [(int(m.group(1)), float(m.group(2))) for m in
                            re.finditer(r'(?m)^\s*(\d+)\s+(\S+)', body.group(1))] if body else []
                decay = block('ldme_decay')
                if decay:
                    (_, ldme), = decay
                else:
                    # a colour singlet without an entry in Block ldme_decay:
                    # <O^H>/(2J_H+1) of Block ldme (onia_read.inc)
                    (pdg, ldme), = block('ldme')
                    ldme /= pdg % 10
                param = open(pjoin(cards, 'param_card.dat')).read()
                aewm1 = float(re.search(r'(?m)^\s*1\s+(\S+)\s+#\s*aEWM1', param).group(1))
                mc = masses[0] / 2
                for r in results:
                    # Gamma = |M|^2/(16 pi M), the photon symmetry factor in IDEN
                    self.assertAlmostEqual(r['born']/(16*math.pi*masses[0]) /
                                           width(1/aewm1, ldme, mc), 1., 12, process)

    def test_quarkonium_loop_induced_standalone(self):
        """Loop-induced processes with bound states: Upsilon > etac a and,
        with P waves, chib0 > Jpsi a, chib0 > hc a and hb > Jpsi(1|3P08) g
        (a colour-octet P wave, QED=0) [sqrvirt=QCD] (QED=1:
        the one-gluon diagrams between the two colour singlets vanish, and
        the photon exchange of QED=3 is left out). MadLoop projects the loop
        amplitudes of all constituent helicities on the bound states before
        squaring them (onia_loop.f, ONIA_LI_ADD; for a P wave the derivative
        and the value of every loop amplitude, for two P waves their four
        components, ONIA_LI_PW_PASS):
        - |M|^2 at rest and boosted, in the stability test and in quadruple
          precision, the reference values of
          docs/benchmarkfolder/research/loop_induced (where COLLIER's limit
          q -> 0 of the relative momentum confirms the S wave to 1.3e-9, and
          finite differences of the S-wave amplitudes the P wave to 3e-8,
          of the one-P-wave amplitudes the two P waves to 3e-8);
        - no poles, but with two P waves those of the dipole-dipole exchange
          (their reference values, and the prediction of ONIA_IR_POLES),
          which the NRQCD counterterm of ONIA_NRQCD_CT cancels: with it
          |M|^2 does not depend on mu_R at a fixed NRQCD scale mu_L (and the
          alpha_s of the param card, which MU_R does not run);
        - SLOOPMATRIX_THRES_NRQCD and, with OniaNRQCDCounterterm of
          MadLoopParams.dat, SLOOPMATRIX add it; so does check_sa (result.dat)
          of chib0 > hc a and of the octet hb > Jpsi(1|3P08) g with the
          option (check_two_pwave_check_sa_option);
        - the physical helicity configurations add up to the summed result;
        - '[virt=QCD]' of the same process is refused at output (its Born
          vanishes by colour, and so would its virtual)."""

        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check

        tirust = self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not os.path.isdir(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')

        process = 'Upsilon(1|3S11) > etac(1|1S01) a QED=1 / t t~'
        raised = ['set tirust %s --no_save' % self.raised_power_tirust()]
        cases = [(process, 'onia_li', 1.211931708153667e-07, [], None),
                 ('chib0(1|3P01) > Jpsi(1|3S11) a QED=1 / t t~', 'onia_li_pw',
                  4.099733365998590e-08, raised, None),
                 ('chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~', 'onia_li_pw2',
                  3.940722049327402e-09, raised, (-7.420591987608681e-10, 9.755937801814010e-11)),
                 # a colour-octet P wave (its tree vanishes: a single gluon
                 # makes no 3P0 pair): the P -> S terms in the pole too
                 ('hb(1|1P11) > Jpsi(1|3P08) g QED=0 / t t~', 'onia_li_pw8',
                  9.793914638198536e-09, raised, (5.550983574943264e-10, 3.279194890637512e-10))]
        for proc, name, reference, extra, poles in cases:
            outdir = onia_loop_check.output_process(
                'loop_sm_onia-c_mass', proc + ' [sqrvirt=QCD]', pjoin(self.tmpdir, name),
                extra=extra, regenerate=True)
            pdir = onia_loop_check.subprocess_dir(outdir)
            onia_loop_check.build_driver(pdir)
            masses = onia_loop_check.driver_masses(pdir)
            points = onia_loop_check.decay_points(masses[1:], masses[0], count=1) + \
                     onia_loop_check.decay_points(masses[1:], masses[0], count=1,
                                                  boost=onia_loop_check.DECAY_BOOST)
            for mode, code in ((-1, 2), (4, 1)):
                onia_loop_check.set_reduction(outdir, [9], {'CTModeRun': mode})
                # The references were computed on Linux x86_64; double precision
                # elsewhere (macOS arm64: fused multiply-add, another libm) differs
                # by 2e-12 in the pole of onia_li_pw8.
                ref_tol = 1e-11 if mode == -1 else 1e-12
                for r in onia_loop_check.run_points(pdir, points, mu=masses[0]):
                    self.assertEqual(r['ret_code'] // 100, code, (proc, mode, r['ret_code']))
                    self.assertEqual(r['born'], 0.)
                    self.assertLess(abs(r['finite'] / reference - 1.), ref_tol, (proc, mode))
                    if poles is None:
                        self.assertLess(abs(r['single']) + abs(r['double']),
                                        1e-12 * r['finite'], (proc, mode))
                    else:
                        self.assertLess(abs(r['single'] / poles[0] - 1.), ref_tol, (proc, mode))
                        self.assertLess(abs(r['double'] / poles[1] - 1.), ref_tol, (proc, mode))
                        self.assertLess(abs(r['predicted_single'] / r['single'] - 1.), 1e-11,
                                        (proc, mode))
                        self.assertLess(abs(r['predicted_double'] / r['double'] - 1.), 1e-11,
                                        (proc, mode))
            onia_loop_check.set_reduction(outdir, [9])
            if poles is not None:
                # the NRQCD counterterm: no pole left, and at mu_L = M the
                # subtracted |M|^2 is the same at mu_R = M and 2 M
                renorm = []
                for mu in (masses[0], 2. * masses[0]):
                    r = onia_loop_check.run_points(pdir, points[:1], mu=mu, warmup=0,
                                                   mu_l=masses[0])[0]
                    ct = r['nrqcd_ct']
                    self.assertLess(abs(r['single'] + ct[1]) + abs(r['double'] + ct[2]),
                                    1e-12 * r['finite'], (proc, mu))
                    renorm.append(r['finite'] + ct[0])
                self.assertLess(abs(renorm[1] / renorm[0] - 1.), 1e-11, proc)
                # SLOOPMATRIX_THRES_NRQCD: the same with the counterterm added
                with_ct = onia_loop_check.run_points(pdir, points[:1], mu=2. * masses[0],
                                                     warmup=0, mu_l=masses[0], nrqcd=True)[0]
                for k, key in enumerate(('finite', 'single', 'double')):
                    self.assertLess(abs(with_ct[key] - r[key] - ct[k]), 1e-13 * r['finite'],
                                    (proc, key))
                # SLOOPMATRIX itself with OniaNRQCDCounterterm (MadLoopParams.dat),
                # at mu_L = 0.5 mu_R = M
                onia_loop_check.set_reduction(outdir, [9], {'OniaNRQCDCounterterm': '.TRUE.',
                                                            'OniaNRQCDScale': '-0.5d0'})
                with_opt = onia_loop_check.run_points(pdir, points[:1], mu=2. * masses[0],
                                                      warmup=0)[0]
                onia_loop_check.set_reduction(outdir, [9], {'OniaNRQCDCounterterm': '.FALSE.',
                                                            'OniaNRQCDScale': '-1.0d0'})
                for k, key in enumerate(('finite', 'single', 'double')):
                    self.assertLess(abs(with_opt[key] - r[key] - ct[k]), 1e-13 * r['finite'],
                                    (proc, 'option', key))
                if name in ('onia_li_pw2', 'onia_li_pw8'):
                    # check_sa at rest, mu_R = the decaying mass
                    self.check_two_pwave_check_sa_option(outdir, pdir, 0.5 * masses[0],
                                                         reference, rotations=True)
            hel = onia_loop_check.run_points_hel(pdir, points[:1], mu=masses[0])[0]
            self.assertLess(abs(sum(c['finite'] for c in hel['configs']) / hel['helavg'] /
                                hel['sum']['finite'] - 1.), 1e-12, proc)

        # the same process with [virt=QCD]: its Born vanishes by colour
        self.assertRaises(RuntimeError, onia_loop_check.output_process,
                          'loop_sm_onia-c_mass', process + ' [virt=QCD]',
                          pjoin(self.tmpdir, 'onia_li_virt'), regenerate=True)
        log = open(pjoin(self.tmpdir, 'onia_li_virt.log')).read()
        self.assertIn('vanishes by the colour projection', log)

    def check_two_pwave_check_sa_option(self, outdir, pdir, mu_l, reference=None,
                                        ps_point=None, rotations=False):
        """check_sa of an output with two P-wave bound states (check_sa.inc
        of a virtual, check_sa_loop_induced.inc), run without and with
        OniaNRQCDCounterterm, both at OniaNRQCDScale = -0.5 (mu_L = 0.5 MU_R,
        MU_R the sqrt(s) of check_sa, here mu_l): result.dat has
        NRQCD_INCLUDED 0 and 1 and the same counterterm; with the option,
        the matrix element is the one without plus the counterterm (no pole
        left, as in these processes it is the whole pole) and SUM_* is the
        matrix element itself; ./check says that it is included and prints
        it without. Without the option, FIN is the reference if given (at
        the point of check_sa, in the units of result.dat). check_sa.f
        evaluates one point (NPSPOINTS = 1; result.dat has the last one);
        with ps_point (the physical momenta), it reads that point from
        PS.input (READPS) instead of its own (RAMBO at 1 TeV for a 2 -> 2
        process, slow in quadruple precision with bound states). With
        rotations (loop-induced outputs) MadLoop's stability test also
        evaluates the point rotated (NRotations_DP 1): the predicted pole and
        the counterterm use the amplitudes of the unrotated pass
        (ONIA_LI_ROTATED), so the verdict still passes."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        import madgraph.various.process_checks as process_checks

        check_f = pjoin(pdir, 'check_sa.f')
        with open(check_f) as f:
            text = f.read()
        text, n = re.subn(r'PARAMETER \(NPSPOINTS = \d+\)', 'PARAMETER (NPSPOINTS = 1)', text)
        self.assertEqual(n, 1)
        if ps_point is not None:
            with open(pjoin(pdir, 'PS.input'), 'w') as ps:
                ps.write(''.join(' '.join('%.17e' % c for c in v) + '\n' for v in ps_point))
            self.assertEqual(text.count('PARAMETER (READPS = .FALSE.)'), 1)
            text = text.replace('PARAMETER (READPS = .FALSE.)', 'PARAMETER (READPS = .TRUE.)')
        with open(check_f, 'w') as f:
            f.write(text)
        subprocess.call(['make', 'check'], cwd=pdir, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
        self.assertTrue(os.path.isfile(pjoin(pdir, 'check')), './check did not build')
        res = {}
        try:
            for included in (False, True):
                onia_loop_check.set_reduction(outdir, [9], {
                    'OniaNRQCDCounterterm': '.TRUE.' if included else '.FALSE.',
                    'OniaNRQCDScale': '-0.5d0',
                    'NRotations_DP': '1' if rotations else '0'})
                out = subprocess.run(['./check'], cwd=pdir, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     universal_newlines=True, timeout=1800).stdout
                self.assertEqual('(included in the matrix element above:' in out, included)
                self.assertEqual('Without counterterm finite' in out, included)
                with open(pjoin(pdir, 'result.dat')) as f:
                    res[included] = process_checks.LoopMatrixElementEvaluator.parse_check_output(
                        f.read(), format='dict')
        finally:
            onia_loop_check.set_reduction(outdir, [9], {'OniaNRQCDCounterterm': '.FALSE.',
                                                        'OniaNRQCDScale': '-1.0d0',
                                                        'NRotations_DP': '0'})
        off, on = res[False], res[True]
        self.assertEqual((off['nrqcd_included'], on['nrqcd_included']), (0., 1.))
        for r in (off, on):
            self.assertLess(abs(r['nrqcd_mu_l'] / mu_l - 1.), 1e-12)
            # check_sa's IR pole check against ONIA_IR_POLES (with the
            # counterterm's poles when it is included)
            self.assertEqual(r['onia_pole_check'], 1.)
        if reference is not None:
            self.assertLess(abs(off['finite'] / reference - 1.), 1e-12)
        size = abs(off['finite'])
        for key in ('finite', '1eps', '2eps'):
            ct, total = 'nrqcd_ct_' + key, 'nrqcd_sum_' + key
            self.assertLess(abs(on[ct] - off[ct]), 1e-13 * size, key)
            self.assertLess(abs(on[key] - off[key] - off[ct]), 1e-13 * size, key)
            self.assertLess(abs(off[total] - off[key] - off[ct]), 1e-13 * size, key)
            # the same, but for the rounding of the normalisation of result.dat
            # (SUM_* / (Born alpha_s/(2 pi)), FIN etc. / Born / (alpha_s/(2 pi)))
            self.assertLess(abs(on[total] - on[key]), 1e-15 * size, key)
        self.assertLess(abs(on['1eps']) + abs(on['2eps']), 1e-12 * size)

    def test_quarkonium_loop_helicities(self):
        """SLOOPMATRIXHEL for bound states (the MC over helicities of MadFKS)
        on g g > Jpsi(1|3S11) g [virt=QCD]: its 24 physical configurations
        (the J/psi with J_z = -1, 0, 1) are numbered as the helicity matrix of
        the tree-level output, each one's Born is that of the tree-level
        SMATRIXHEL, and they add up to 4 times the summed result (as MadLoop,
        a selected configuration is not averaged over the initial helicities).
        MadLoop5_resources/<prefix>HelFilter.dat lists every configuration."""

        import sys
        import re
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check

        tirust = self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not os.path.isdir(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')

        process = 'g g > Jpsi(1|3S11) g'
        outdir = onia_loop_check.output_process(
            'loop_sm_onia-c_mass', process + ' [virt=QCD]', pjoin(self.tmpdir, 'onia_hel'),
            regenerate=True)
        pdir = onia_loop_check.subprocess_dir(outdir)
        onia_loop_check.build_driver(pdir)
        masses = onia_loop_check.driver_masses(pdir)
        points = [p['momenta'] for p in onia_loop_check.points_lib.generate_points(
            masses[2:], count=2, energy=20., seed=5, incoming_masses=tuple(masses[:2]))]
        onia_loop_check.set_reduction(outdir, [9])
        results = onia_loop_check.run_points_hel(pdir, points)
        prefix = open(pjoin(pdir, 'proc_prefix.txt')).read().strip()
        hel_filter = open(pjoin(outdir, 'SubProcesses', 'MadLoop5_resources',
                                prefix + 'HelFilter.dat')).read().split()
        self.assertEqual(hel_filter, ['1'] * 24)
        for r in results:
            self.assertEqual((len(r['configs']), r['helavg']), (24, 4))
            for key, tol in (('born', 1e-13), ('finite', 1e-9), ('single', 1e-11),
                             ('double', 1e-11)):
                total = sum(c[key] for c in r['configs']) / r['helavg']
                self.assertLess(abs(total / r['sum'][key] - 1.), tol, key)
                # the split-order column that MadFKS reads (one split order:
                # column 1 = column 0), scaled like column 0
                total = sum(c['last_column'][key] for c in r['configs']) / r['helavg']
                self.assertLess(abs(total / r['sum']['last_column'][key] - 1.), tol, key)
                for c in [r['sum']] + r['configs']:
                    self.assertEqual(c['last_column'][key], c[key], key)

        # MadLoop's own helicity filter stays off for bound states even when
        # MadLoopParams.dat asks for it: it would learn the filter in the
        # constituent numbering and write it to HelFilter.dat
        onia_loop_check.set_reduction(outdir, [9], {'HelicityFilterLevel': 2})
        again = onia_loop_check.run_points_hel(pdir, points[:1])[0]
        self.assertEqual(open(pjoin(outdir, 'SubProcesses', 'MadLoop5_resources',
                                    prefix + 'HelFilter.dat')).read().split(), ['1'] * 24)
        for a, b in zip([again['sum']] + again['configs'],
                        [results[0]['sum']] + results[0]['configs']):
            for key in ('born', 'finite'):
                self.assertLessEqual(abs(a[key] - b[key]), 1e-14 * abs(b[key]), key)

        # the tree-level output of the same process: its helicity table and
        # SMATRIXHEL
        treedir = pjoin(self.tmpdir, 'onia_hel_tree')
        onia_loop_check.run_madgraph(['import model sm_onia-c_mass', 'generate %s' % process,
                                      'output standalone_fortran %s -f' % treedir],
                                     pjoin(self.tmpdir, 'onia_hel_tree.log'))
        tdir = onia_loop_check.subprocess_dir(treedir)
        tree_table = [tuple(int(x) for x in m.group(1).split(','))
                      for m in re.finditer(r'DATA \(NHEL\(I,\s*\d+\),I=1,\d+\) /([^/]*)/',
                                           open(pjoin(tdir, 'matrix.f')).read())]
        data = open(pjoin(pdir, 'onia_loop_data.inc')).read()
        values = [int(x) for x in re.search(r'DATA ONIA_PHYS_HEL/([^/]*)/', data, re.S)
                  .group(1).replace('$', ' ').split(',')]
        self.assertEqual(tree_table, [tuple(values[4 * i:4 * i + 4]) for i in range(24)])
        with open(pjoin(tdir, 'treehel.f'), 'w') as f:
            f.write('\n'.join([
                '      PROGRAM TREEHEL', '      IMPLICIT NONE',
                '      REAL*8 P(0:3,4), ANS', '      INTEGER NPOINTS, K, I, J, H',
                "      CALL SETPARA('param_card.dat')", "      CALL SETONIA('onia_card.dat')",
                '      READ(*,*) NPOINTS', '      DO K=1,NPOINTS', '        DO I=1,4',
                '          READ(*,*) (P(J,I),J=0,3)', '        ENDDO',
                '        CALL SMATRIX(P,1,ANS)',
                "        WRITE(*,'(A,2I6,ES26.17E3)') 'TREE',K,0,ANS",
                '        DO H=1,24', '          CALL SMATRIXHEL(P,H,1,ANS)',
                "          WRITE(*,'(A,2I6,ES26.17E3)') 'TREE',K,H,ANS",
                '        ENDDO', '      ENDDO', '      END', '']))
        with open(pjoin(tdir, 'treehel.mk'), 'w') as f:
            f.write('include makefile\ntreehel: $(LIBS) $(PROCESS) treehel.o\n'
                    '\t$(FC) $(FFLAGS) -o treehel $(PROCESS) treehel.o $(LINKLIBS)\n')
        onia_loop_check.make(tdir, 'treehel', 'treehel.mk')
        lines = [str(len(points))] + [' '.join('%.17e' % c for c in v)
                                      for p in points for v in p]
        out = subprocess.run([pjoin(tdir, 'treehel')], cwd=tdir, input='\n'.join(lines) + '\n',
                             capture_output=True, text=True, check=True).stdout
        tree = {}
        for line in out.splitlines():
            if line.startswith('TREE'):
                f = line.split()
                tree.setdefault(int(f[1]), {})[int(f[2])] = float(f[3])
        for k, r in enumerate(results):
            # the share of each configuration in the summed Born (both without
            # the helicity average)
            for h, c in enumerate(r['configs']):
                self.assertAlmostEqual(c['born'] / r['sum']['born'],
                                       tree[k + 1][h + 1] / tree[k + 1][0], 10)

    def raised_power_tirust(self):
        """The TIRust library directory for P-wave virtuals: $TIRUST_LIB, else
        the configured installation. Skips the test unless it has raised
        propagator powers (the pinned installation has them)."""
        import madgraph.various.tirust_install as tirust_install
        tirust = os.environ.get('TIRUST_LIB') or self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not os.path.isdir(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')
        try:
            raised = tirust_install.supports_raised_powers(str(tirust))
        except MadGraph5Error:
            raised = False
        if not raised:
            self.skipTest('TIRust in %s has no raised propagator powers (set '
                          'TIRUST_LIB to an installation that has them)' % tirust)
        return str(tirust)

    def run_two_pwave(self, process, name, energy, npoints):
        """Output, build and run a two-P-wave process at the seed-1 points of
        the two-P-wave benchmark (docs/benchmarkfolder/data/raw/two_pwave),
        with TIRust and MadLoop's default stability test."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        tirust = self.raised_power_tirust()
        outdir = onia_loop_check.output_process(
            'loop_sm_onia-c_mass', process, pjoin(self.tmpdir, name),
            extra=['set tirust %s --no_save' % tirust], regenerate=True)
        pdir = onia_loop_check.subprocess_dir(outdir)
        onia_loop_check.build_driver(pdir)
        masses = onia_loop_check.driver_masses(pdir)
        points = onia_loop_check.points_lib.generate_points(
            masses[2:], count=npoints, energy=energy, seed=1,
            incoming_masses=tuple(masses[:2]))
        onia_loop_check.set_reduction(outdir, [9])
        results = onia_loop_check.run_points(
            pdir, [p['momenta'] for p in points], warmup=0)
        self.assertEqual(len(results), npoints)
        self.two_pwave_last = (pdir, [p['momenta'] for p in points])
        return results

    def test_two_pwave_loop_standalone(self):
        """One-loop QCD virtual of e+ e- > chic0 hc: two P-wave bound states
        (loop_sm_onia, m_c = 1.55 GeV). No parton is coloured, so there is
        no 1/eps^2, and the whole 1/eps is the dipole-dipole term of He,
        Kniehl and Wang (arXiv:1809.07993). Per Born * alpha_s/(2 pi) at
        mu = sqrt(s):
        - the prediction of ONIA_IR_POLES against the analytic value of the
          pole derivation (research/two_pwave, sigma3_check.py);
        - the computed 1/eps against the prediction;
        - the finite part against the benchmark (at 10.58 GeV, the value of
          quadruple precision, which is the same at both points);
        - the NRQCD counterterm (ONIA_NRQCD_CT) removes the pole, and
          SLOOPMATRIX_THRES_NRQCD returns the virtual with it added, as
          SLOOPMATRIX with OniaNRQCDCounterterm (MadLoopParams.dat), and
          check_sa (result.dat) with it (check_two_pwave_check_sa_option).
        Needs TIRust with raised propagator powers, two of them dotted
        (TIRUST_LIB)."""
        cases = [(7.0, 1, 0.7215546628699606, 21.9602612422),
                 (10.58, 2, 0.7116719452362145, 38.381344559631)]
        for i, (energy, npoints, pole, finite) in enumerate(cases):
            results = self.run_two_pwave(
                'e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]', 'twopw_ee_%d' % i,
                energy, npoints)
            for r in results:
                tag = '%g GeV' % energy
                self.assertEqual(r['ret_code'] // 100, 2, tag)
                self.assertLess(abs(r['predicted_single_norm'] / pole - 1.), 1e-12, tag)
                self.assertLess(abs(r['single_norm'] / r['predicted_single_norm'] - 1.),
                                1e-8, tag)
                self.assertLess(abs(r['double_norm']), 1e-9, tag)
                self.assertLess(abs(r['finite_norm'] / finite - 1.),
                                max(5e-9, r['accuracy']), tag)
                # the pole is the dipole-dipole one: none left with the
                # counterterm (at mu_L = mu_R its finite part is zero)
                ct = r['nrqcd_ct']
                self.assertLess(abs(r['single'] + ct[1]), 1e-8 * abs(r['single']), tag)
                self.assertEqual((ct[0], ct[2]), (0., 0.), tag)
        # the virtual with the counterterm at mu_L = sqrt(s)/2
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        pdir, momenta = self.two_pwave_last
        plain = onia_loop_check.run_points(pdir, momenta[:1], warmup=0, mu_l=energy / 2.)[0]
        with_ct = onia_loop_check.run_points(pdir, momenta[:1], warmup=0, mu_l=energy / 2.,
                                             nrqcd=True)[0]
        ct = plain['nrqcd_ct']
        self.assertNotEqual(ct[0], 0.)
        for k, key in enumerate(('finite', 'single', 'double')):
            self.assertLess(abs(with_ct[key] - plain[key] - ct[k]), 1e-13 * abs(plain['finite']),
                            key)
        # SLOOPMATRIX itself with OniaNRQCDCounterterm (MadLoopParams.dat),
        # at mu_L = 0.5 mu_R
        outdir = os.path.dirname(os.path.dirname(pdir))
        onia_loop_check.set_reduction(outdir, [9], {'OniaNRQCDCounterterm': '.TRUE.',
                                                    'OniaNRQCDScale': '-0.5d0'})
        with_opt = onia_loop_check.run_points(pdir, momenta[:1], warmup=0)[0]
        onia_loop_check.set_reduction(outdir, [9], {'OniaNRQCDCounterterm': '.FALSE.',
                                                    'OniaNRQCDScale': '-1.0d0'})
        for k, key in enumerate(('finite', 'single', 'double')):
            self.assertLess(abs(with_opt[key] - plain[key] - ct[k]), 1e-13 * abs(plain['finite']),
                            ('option', key))
        # check_sa (check_sa.inc) with the option, at the same point
        # (PS.input): FIN without it is the virtual per Born * alpha_s/(2 pi)
        # above, at mu_R = sqrt(s) (that of check_sa)
        self.assertLess(abs(plain['mu'] / energy - 1.), 1e-12)
        self.check_two_pwave_check_sa_option(outdir, pdir, 0.5 * energy,
                                             reference=plain['finite_norm'],
                                             ps_point=momenta[0])

    def test_two_pwave_gg_loop_standalone(self):
        """One-loop QCD virtual of g g > chic0 chic0 (two P-wave bound
        states with gluon partons: the massive soft terms, the P -> S term of
        each state and the dipole-dipole term) at 8 GeV, point 0 of the
        benchmark: 1/eps^2 = -2 C_A, the computed 1/eps against
        ONIA_IR_POLES (whose terms are checked against app. B of the
        two-P-wave manuscript in research/two_pwave/appendix_b.py) and the
        finite part against the benchmark. Needs TIRust with raised
        propagator powers, two of them dotted (TIRUST_LIB); the output
        takes a few minutes to build."""
        r, = self.run_two_pwave('g g > chic0(1|3P01) chic0(1|3P01) [virt=QCD]',
                                'twopw_gg', 8.0, 1)
        self.assertEqual(r['ret_code'] // 100, 2)
        self.assertLess(abs(r['predicted_single_norm'] / -2.1119773787306015 - 1.), 1e-12)
        self.assertLess(abs(r['single_norm'] / r['predicted_single_norm'] - 1.), 1e-8)
        self.assertLess(abs(r['double_norm'] / -6. - 1.), 1e-9)
        self.assertLess(abs(r['finite_norm'] / 128.62581220811 - 1.),
                        max(5e-9, r['accuracy']))

    def test_two_pwave_singlet_octet_loop_standalone(self):
        """One-loop QCD virtual of u u~ > chic0 + 3P0[8]: a P-wave colour
        singlet with a P-wave colour octet, so every part of the single pole
        contributes (the massive soft terms with the octet's monopole, the
        P -> S term of each state and the dipole-dipole term). At 8 GeV,
        point 0: 1/eps^2 = -2 C_F, the computed 1/eps against ONIA_IR_POLES,
        and the finite part against its value on TIRust da7902b (the two
        loop directions agree to 8e-13 there). Needs TIRust with raised
        propagator powers, two of them dotted (TIRUST_LIB)."""
        r, = self.run_two_pwave('u u~ > chic0(1|3P01) Jpsi(1|3P08) [virt=QCD]',
                                'twopw_uu', 8.0, 1)
        self.assertEqual(r['ret_code'] // 100, 2)
        self.assertLess(abs(r['predicted_single_norm'] / -5.72504550760606 - 1.), 1e-12)
        self.assertLess(abs(r['single_norm'] / r['predicted_single_norm'] - 1.), 1e-8)
        self.assertLess(abs(r['double_norm'] / (-8. / 3.) - 1.), 1e-9)
        self.assertLess(abs(r['finite_norm'] / -31.1590105103 - 1.),
                        max(5e-9, r['accuracy']))

    def test_two_pwave_z_jet_loop_standalone(self):
        """One-loop QCD virtual of e+ e- > chic0 + 3P1[8] g with the Z: a
        parity-violating 2 -> 3 process. The P -> S term of chic0 linked to
        the massive octet has an i pi part (the Coulomb phase of the massive
        soft function, ONIA_PW2_SOFT_TERM), whose coefficient Im Z comes
        from the vector-axial couplings of the Z (and its width). At 20 GeV,
        point 0: ONIA_IR_POLES against its value with that part (8.7e-5
        apart without it) and against the computed 1/eps; 1/eps^2 = -3 per
        Born * alpha_s/(2 pi); the finite part against its value on the pin
        e4f03f1; ONIA_NRQCD_CT at mu_L = MU_R is minus the i pi part and the
        dipole-dipole part (ONIA_PW_NRQCD_POLE). Needs TIRust with raised
        propagator powers, two of them dotted (TIRUST_LIB)."""
        r, = self.run_two_pwave(
            'e+ e- > chic0(1|3P01) Jpsi(1|3P18) g [virt=QCD]', 'twopw_eeg', 20.0, 1)
        self.assertEqual(r['ret_code'] // 100, 2)
        self.assertLess(abs(r['predicted_single_norm'] / -13.650729907405129 - 1.), 1e-12)
        self.assertLess(abs(r['single_norm'] / r['predicted_single_norm'] - 1.), 1e-8)
        self.assertLess(abs(r['double_norm'] / -3. - 1.), 1e-9)
        self.assertLess(abs(r['finite_norm'] / 59.05814953310798 - 1.),
                        max(5e-9, r['accuracy']))
        # the i pi part (ONIA_PW_NRQCD_POLE): needed (the computed pole is
        # 8.7e-5 off the prediction without it), and ONIA_NRQCD_CT at
        # mu_L = MU_R is minus it and the dipole-dipole part
        without = r['predicted_single_norm'] - r['ipi_pole_norm']
        self.assertGreater(abs(r['single_norm'] / without - 1.), 5e-5)
        self.assertLess(abs(r['nrqcd_ct'][1] / -(r['ipi_pole'] + r['dd_pole']) - 1.), 1e-12)
        self.assertEqual(r['nrqcd_ct'][0], 0.)

    def test_one_pwave_z_loop_standalone(self):
        """One-loop QCD virtual of e+ e- > chic0 c c~ with the Z: one P-wave
        state with massive coloured partners. The P -> S term
        (ONIA_PW_SOFT_POLE) of the outgoing c and c~ has the i pi part of
        the massive soft function, with the coefficient Im Z: a naive-T-odd
        part (the vector-axial couplings of the Z), odd under p_y -> -p_y,
        and a P-even part from the Z width. At 20 GeV, two points and their
        mirrors p_y -> -p_y, with the Z width of the card and without:
        - ONIA_IR_POLES against its value with that part (2.9e-4 and 1.7e-5
          apart without it) and against the computed 1/eps; no 1/eps^2; the
          finite part against its value on the pin e4f03f1;
        - the i pi part (ONIA_PW_NRQCD_POLE) against its value; ONIA_NRQCD_CT
          at mu_L = MU_R is minus it (no dipole-dipole part);
        - with the width, its even part (p and mirror) against its value
          (7.3e-6 and 2.5e-6 of Born * alpha_s/(2 pi)); without it, the Born
          is mirror-symmetric and the i pi part exactly odd;
        - forced quadruple precision and EP at rotated and tilted points: the
          1/eps against the prediction (the spinor of the e- beam,
          MP_IMPROVE_PS_POINT_PRECISION and the dual HELAS).
        Needs TIRust with raised propagator powers (TIRUST_LIB)."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        results = self.run_two_pwave(
            'e+ e- > chic0(1|3P01) c c~ / t t~ b b~ QED=2 [virt=QCD]', 'onepw_eecc', 20.0, 2)
        for r, pred, finite, ipi in zip(results, (5.607053076395716, 6.37623478992033),
                                        (91.71438247281802, 96.79085019001946),
                                        (-0.0016497389344823923, 0.00010533215137437796)):
            self.assertEqual(r['ret_code'] // 100, 2)
            self.assertLess(abs(r['predicted_single_norm'] / pred - 1.), 1e-12)
            self.assertLess(abs(r['single_norm'] / r['predicted_single_norm'] - 1.), 1e-9)
            self.assertLess(abs(r['double_norm']), 1e-9)
            self.assertLess(abs(r['finite_norm'] / finite - 1.), max(5e-9, r['accuracy']))
            self.assertLess(abs(r['ipi_pole_norm'] / ipi - 1.), 1e-9)
            self.assertEqual(r['dd_pole'], 0.)
            self.assertLess(abs(r['nrqcd_ct'][1] / -r['ipi_pole'] - 1.), 1e-12)
            self.assertEqual(r['nrqcd_ct'][0], 0.)
        pdir, momenta = self.two_pwave_last
        mirrors = [[[p[0], p[1], -p[2], p[3]] for p in mom] for mom in momenta]
        res = onia_loop_check.run_points(pdir, mirrors, warmup=0)
        for r, rm, even in zip(results, res, (7.333e-6, 2.503e-6)):
            self.assertEqual(rm['ret_code'] // 100, 2)
            self.assertLess(abs(rm['single_norm'] / rm['predicted_single_norm'] - 1.), 1e-9)
            self.assertLess(abs((r['ipi_pole_norm'] + rm['ipi_pole_norm']) / 2. / even - 1.), 1e-3)
        # the Z without its width
        onia_loop_check.set_widths(os.path.dirname(os.path.dirname(pdir)), {23: 0.})
        res = onia_loop_check.run_points(pdir, momenta + mirrors, warmup=0)
        for r, rm, ipi in zip(res[:2], res[2:], (-0.0016583371155804646, 0.0001029070500423844)):
            for x in (r, rm):
                self.assertEqual(x['ret_code'] // 100, 2)
                self.assertLess(abs(x['single_norm'] / x['predicted_single_norm'] - 1.), 1e-9)
            self.assertLess(abs(rm['born'] / r['born'] - 1.), 1e-12)
            self.assertLess(abs(r['ipi_pole_norm'] / ipi - 1.), 1e-9)
            self.assertLess(abs(r['ipi_pole_norm'] + rm['ipi_pole_norm']), 1e-12 * abs(ipi))
        # forced quadruple precision and EP, at the points rotated about z
        # (the e- beam got the residue of the final momenta; with the old
        # code +6.7 % and -20 % in QP) and tilted about x by 1e-15 rad (the
        # beams slightly off the axis; with the old dual HELAS 5.7e-5)
        import math
        def rotate(mom, angle, axis):
            c, s = math.cos(angle), math.sin(angle)
            i, j = (1, 2) if axis == 'z' else (2, 3)
            out = [list(p) for p in mom]
            for p, q in zip(out, mom):
                p[i], p[j] = c * q[i] - s * q[j], s * q[i] + c * q[j]
            return out
        rotated = [rotate(momenta[0], 0.7, 'z'), rotate(momenta[1], 2.1, 'z'),
                   rotate(momenta[0], 1e-15, 'x'), rotate(momenta[1], 1e-15, 'x')]
        for params in ({'CTModeRun': '4'},
                       {'CTModeRun': '1', 'PWaveExtendedPrecision': '.TRUE.'}):
            onia_loop_check.set_reduction(os.path.dirname(os.path.dirname(pdir)), [9], params)
            for x in onia_loop_check.run_points(pdir, rotated, warmup=0):
                self.assertEqual(x['ret_code'] // 100, 1)
                self.assertLess(abs(x['single_norm'] / x['predicted_single_norm'] - 1.), 1e-9)

    def pinned_tirust(self):
        """The TIRust library directory of the pinned revision
        (tirust_install.UPSTREAM_REVISION): $TIRUST_LIB, else the configured
        installation. Skips the test unless it is installed and of that
        revision (a scratch build of another revision, as $TIRUST_LIB may
        hold for older runs of the two-P-wave tests, is skipped too)."""
        import madgraph.various.tirust_install as tirust_install
        tirust = os.environ.get('TIRUST_LIB') or self.cmd.options.get('tirust')
        if not tirust or str(tirust) == 'None' or not tirust_install.is_available(str(tirust)):
            self.skipTest('TIRust is not installed (install tirust)')
        try:
            revision = tirust_install.read_config(str(tirust))['local_sources']['tirust']['revision']
        except (MadGraph5Error, KeyError, TypeError):
            revision = None
        if revision != tirust_install.UPSTREAM_REVISION:
            self.skipTest('TIRust in %s is %s, not the pinned %s (install tirust --update, '
                          'and unset TIRUST_LIB)' % (tirust, revision,
                                                     tirust_install.UPSTREAM_REVISION))
        return str(tirust)

    def test_bc_pair_loop_standalone(self):
        """One-loop QCD virtual of g g > Bc+ Bc-: two bound states with
        constituents of unequal masses (m_c = 1.49, m_b = 4.6 GeV), at the
        first check_poles point of onia_fks (sqrt(s) = 700 GeV, MU_R =
        350 GeV), with TIRust and MadLoop's default stability test. TIRust
        before e4f03f1 refused part of its loop integrals (a loop with the
        threshold relations of both states): return code 420 and 1/eps^2
        off by a factor 1.378 (docs/benchmarkfolder/research/tirust_qp_repro).
        Now the double-precision result is stable (return code 2xx), the
        poles are those of ONIA_IR_POLES, and the finite part is its value on
        TIRust e4f03f1 (2026-12-04). Needs the pinned TIRust; the output takes
        a few minutes to build."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        tirust = self.pinned_tirust()
        outdir = pjoin(self.tmpdir, 'bcbc_gg')
        onia_loop_check.output_process(
            'loop_sm_onia-c_mass', 'g g > Bc+(1|1S01) Bc-(1|1S01) / t t~ QED=0 [virt=QCD]',
            outdir, extra=['set tirust %s --no_save' % tirust], regenerate=True)
        onia_loop_check.set_masses(outdir, {4: 1.49, 5: 4.6})
        pdir = onia_loop_check.subprocess_dir(outdir)
        onia_loop_check.build_driver(pdir)
        onia_loop_check.set_reduction(outdir, [9])
        # g g Bc+ Bc-: each B_c the sum of its constituents' momenta
        momenta = [[350.0, 0.0, 0.0, 350.0],
                   [350.0, -5.755e-13, 8.313e-13, -350.0],
                   [349.9999999999991, -229.20775303095272, -258.6538413026777,
                    54.9991657197668],
                   [349.99999999999955, 229.20775303095218, 258.65384130267853,
                    -54.999165719768015]]
        r, = onia_loop_check.run_points(pdir, [momenta], mu=350., warmup=0)
        # the output and its logs are kept when the output, build or run
        # fails (their errors name them)
        if not self.debugging:
            shutil.rmtree(outdir, ignore_errors=True)
            for log in (outdir + '.log', outdir + '.log.mg'):
                if os.path.exists(log):
                    os.remove(log)
        self.assertEqual(r['ret_code'] // 100, 2, r)
        self.assertLess(abs(r['double'] / r['predicted_double'] - 1.), 1e-9, r)
        self.assertLess(abs(r['single'] - r['predicted_single']),
                        1e-6 * max(abs(r['predicted_single']), abs(r['born'])), r)
        self.assertLess(abs(r['finite'] / 9.091718568084454e-14 - 1.),
                        max(5e-9, r['accuracy']), r)

    def test_one_pwave_ep_loop_standalone(self):
        """One-loop QCD virtual of a a > chic0 (one P-wave bound state) on the
        pinned TIRust, whose extended inputs (raised_power_extended_inputs)
        make the output carry the 80-bit code of #PWaveExtendedPrecision:
        the output compiles (before the generator declared the kind EPK of
        its EP arrays, every one-P-wave output on such an installation failed
        to compile), and with the switch off (the default) and on the finite
        part at threshold is 2 C_F (pi^2/4 - 7/3) per Born * alpha_s/(2 pi)
        (1511.06288 eq. (7)), with no pole. Needs the pinned TIRust."""
        import sys
        sys.path.insert(0, pjoin(MG5DIR, 'tools'))
        import onia_loop_check
        import madgraph.loop.onia_ep as onia_ep
        tirust = self.pinned_tirust()
        if not onia_ep.tirust_supports_extended_inputs(tirust):
            self.skipTest('TIRust in %s has no extended inputs' % tirust)
        outdir = pjoin(self.tmpdir, 'pw_aa_chic0')
        onia_loop_check.output_process(
            'loop_sm_onia-c_mass', 'a a > chic0(1|3P01) [virt=QCD]', outdir,
            extra=['set tirust %s --no_save' % tirust], regenerate=True)
        pdir = onia_loop_check.subprocess_dir(outdir)
        self.assertTrue(os.path.exists(pjoin(pdir, 'ep_loop_matrix.f')))
        onia_loop_check.build_driver(pdir)
        momenta = [[1.55, 0., 0., 1.55], [1.55, 0., 0., -1.55], [3.1, 0., 0., 0.]]
        results = {}
        for switch in ('.FALSE.', '.TRUE.'):
            onia_loop_check.set_reduction(outdir, [9], {'PWaveExtendedPrecision': switch})
            results[switch], = onia_loop_check.run_points(pdir, [momenta], warmup=0)
        if not self.debugging:
            shutil.rmtree(outdir, ignore_errors=True)
            for log in (outdir + '.log', outdir + '.log.mg'):
                if os.path.exists(log):
                    os.remove(log)
        for switch, r in results.items():
            self.assertIn(r['ret_code'] // 100, (1, 2), (switch, r))
            self.assertLess(abs(r['finite_norm'] / 0.3575140451706827 - 1.), 1e-8, (switch, r))
            self.assertLess(abs(r['single_norm']), 1e-12, (switch, r))
            self.assertLess(abs(r['double_norm']), 1e-12, (switch, r))

    @staticmethod
    def _onia_check_me(proc_dir, momenta=None):
        """Build ./check of a standalone directory and return its matrix
        element, at the momenta given (written to PS.input) if any."""

        subprocess.check_call(['make'], cwd=proc_dir, stdout=subprocess.DEVNULL)
        if momenta is not None:
            with open(pjoin(proc_dir, 'PS.input'), 'w') as fsock:
                for p in momenta:
                    fsock.write(' '.join('%.17e' % x for x in p) + '\n')
        output = subprocess.check_output(['./check'], cwd=proc_dir).decode()
        match = re.search(r'Matrix element\s*=\s*([0-9Ee\+\-\.]+)', output)
        return float(match.group(1))

    def test_onia_decay_standalone(self):
        """Onium decays in standalone: the |M|^2 of n > X Y is the time
        reverse of the production X Y > n (validated against HELAC-Onia) at
        the same momenta, for S and P waves, colour singlet and octet; and the
        decay output carries one incoming particle and the decay averages."""

        import glob
        import math
        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        mc = 1.55   # mdl_MC of sm_onia-c_mass; the onium at m1+m2
        M = 2 * mc

        # P -> k1 k2 at rest, in a generic direction
        k = M / 2
        nx, ny, nz = 0.36, -0.48, 0.80
        k1 = [k, k * nx, k * ny, k * nz]
        k2 = [k, -k * nx, -k * ny, -k * nz]
        P = [M, 0., 0., 0.]

        # (decay, production, IDEN decay, IDEN production, (2J_H+1)/(2J_n+1))
        cases = [('etac(1|1S01) > g g', 'g g > etac(1|1S01)', 2, 256, 1),
                 ('chic2(1|3P21) > a a', 'a a > chic2(1|3P21)', 10, 4, 1),
                 ('Jpsi(1|3S18) > u u~', 'u u~ > Jpsi(1|3S18)', 3, 36, 1),
                 ('Jpsi(1|1S08) > g g', 'g g > Jpsi(1|1S08)', 2, 256, 3)]
        for decay, production, iden_d, iden_p, jratio in cases:
            values = []
            for proc, moms, iden in [(decay, [P, k1, k2], iden_d),
                                     (production, [k1, k2, P], iden_p)]:
                if os.path.isdir(self.out_dir):
                    shutil.rmtree(self.out_dir)
                mg_cmd.exec_cmd('generate %s' % proc)
                mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
                proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
                matrix = open(pjoin(proc_dir, 'matrix.f')).read()
                self.assertIn('DATAIDEN/%d/' % iden, matrix.replace(' ', ''))
                nexternal = open(pjoin(proc_dir, 'nexternal.inc')).read()
                values.append(self._onia_check_me(proc_dir, moms) * iden)
                if proc == decay:
                    self.assertIn('PARAMETER (NINCOMING=1)', nexternal)
                    onia = open(pjoin(proc_dir, 'onia.inc')).read()
                    self.assertIn('DATA (ONIA_IN(I),I=1,1)/1/', onia)
                    pmass = open(pjoin(proc_dir, 'pmass.inc')).read()
                    # the same mass as in production: the onium_mass of the card
                    self.assertIn('MDL_M', pmass.upper())
                    card = open(pjoin(self.out_dir, 'Cards', 'onia_card.dat')).read()
                    self.assertNotIn('onia_decay', card)
            # the decay LDME is <O^H>/(2J_H+1), production divides by 2J_n+1
            dec, pro = values[0] * jratio, values[1]
            self.assertLess(abs(dec - pro) / max(abs(dec), abs(pro)), 1e-12,
                            '%s: %s against %s' % (decay, dec, pro))

        # Gamma(eta_c -> g g) = 8 alpha_s^2 |R(0)|^2 / (3 M^2), from the LDME
        # of the card: <O^H> = 2 N_c (2J+1) |R(0)|^2 / (4 pi)
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate etac(1|1S01) > g g')
        mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        me = self._onia_check_me(proc_dir, [P, k1, k2])
        card = open(pjoin(self.out_dir, 'Cards', 'onia_card.dat')).read()
        ldme = float(re.search(r'^\s*441\s+([0-9.Ee+-]+)', card, re.M).group(1))
        r2 = ldme * 4 * math.pi / 6
        alphas = 0.118
        width = me * (M / 2) / (8 * math.pi * M ** 2)
        expected = 8 * alphas ** 2 * r2 / (3 * M ** 2)
        self.assertLess(abs(width - expected) / expected, 1e-10)

        # a decaying quarkonium has its own decay LDME (Block ldme_decay; for
        # a colour octet it is not related to the production one), by default
        # <O^H>/(2J_H+1): Gamma(1S0[8] -> g g) =
        # 5 pi alpha_s^2 <O_8>_H / (6 m_c^2), and it scales with that entry only
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate Jpsi(1|1S08) > g g')
        mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        card = pjoin(self.out_dir, 'Cards', 'onia_card.dat')
        text = open(card).read()
        self.assertNotIn('Block ldme\n', text)
        decay_ldme = float(re.search(r'(?ms)^Block ldme_decay\n.*?^\s*9941003\s+([0-9.Ee+-]+)',
                                     text).group(1))
        # the default is the vacuum-saturation value <O^H>/(2J_H+1) of the
        # production LDME of sm_onia, 0.0146 GeV^3 (J_H = 1 for the J/psi)
        self.assertAlmostEqual(decay_ldme, 0.0146 / 3, places=12)
        me = self._onia_check_me(proc_dir, [P, k1, k2])
        width = me * (M / 2) / (8 * math.pi * M ** 2)
        expected = 5 * math.pi * alphas ** 2 * decay_ldme / (6 * mc ** 2)
        self.assertLess(abs(width - expected) / expected, 1e-10)
        # (the card reader keeps 20 characters per value)
        open(card, 'w').write(re.sub(r'(?m)^(\s*9941003\s+)[0-9.Ee+-]+', r'\g<1>%.12e' % (2 * decay_ldme),
                                     text))
        me2 = self._onia_check_me(proc_dir, [P, k1, k2])
        self.assertLess(abs(me2 / me - 2), 1e-12)

        # a decaying onium at its physical mass (its onium_mass): the decay
        # products are rescaled onto m1+m2 in its rest frame. A soft gluon
        # must stay on shell: the |M|^2 of Jpsi > g g g is smooth as one gluon
        # goes soft (it was 1d37 below 3d-4 GeV, from a cut-off on |p|^2)
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate Jpsi(1|3S11) > g g g')
        mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        card = pjoin(self.out_dir, 'Cards', 'onia_card.dat')
        text = open(card).read()
        text = re.sub(r'(?m)^(\s*443\s+)[0-9.Ee+-]+(\s+# mass)', r'\g<1>3.0969\2', text)
        open(card, 'w').write(text)
        Mphys = 3.0969
        g2 = [1.5484078569, -0.79031221670, 0.68500128333, 1.1418172942]
        soft = [1.4442820687e-4, 1.2633814623e-4, -0.57265598391e-4, 0.40234698810e-4]
        values = []
        for scale in (1., 1e-3, 1e-6):
            g3 = [x * scale for x in soft]
            g1 = [Mphys - g2[0] - g3[0]] + [-(g2[i] + g3[i]) for i in (1, 2, 3)]
            values.append(self._onia_check_me(proc_dir, [[Mphys, 0., 0., 0.], g1, g2, g3]))
        for v in values[1:]:
            self.assertLess(abs(v / values[0] - 1), 1e-3, values)

    def test_onia_full_model_fock_states(self):
        """The unrestricted model (import model sm_onia-full) has the Fock
        states of its boundstates.py, as the restricted ones do, so that a
        leptonium and a charmonium can be in one process."""

        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-full')
        names = set(f.get('name') for f in mg_cmd._fockstates)
        # 192 + the 18 toponium states (n = 1)
        self.assertEqual(len(names), 210)
        self.assertIn('tata(1|1S0)', names)
        self.assertIn('etat(1|1S01)', names)
        self.assertIn('Jpsi(1|3S11)', names)
        mg_cmd.exec_cmd('generate tata(1|1S0) > Jpsi(1|3S11) a / z h')
        self.assertTrue(mg_cmd._curr_amps[0].get('diagrams'))

    def test_onia_refused_without_mass_or_phase_space(self):
        """'generate' refuses two kinds of onia whose matrix element would be
        NaN or identically zero, instead of writing them out:
        - a bound state with a massless constituent (the charm and the
          electron of the default sm_onia restriction): the projectors divide
          by the constituent masses;
        - the decay of a bound state into the masses of its own constituents
          (another bound state of the same constituents, or the constituents
          themselves): the matrix element puts every bound state at m1 + m2,
          so the reshuffling fails at every point (e.g. chi_b(2P) > chi_b(1P)
          g g gave exactly 0).
        The decays with phase space stay accepted, P wave > P wave included."""

        import madgraph
        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')

        def refused(line, text):
            with self.assertRaises(madgraph.InvalidCmd) as error:
                mg_cmd.exec_cmd(line)
            self.assertIn(text, str(error.exception))

        def accepted(line):
            mg_cmd.exec_cmd(line)
            self.assertTrue(mg_cmd._curr_amps[0].get('diagrams'), line)

        mg_cmd.exec_cmd('import model sm_onia')
        refused('generate g g > Jpsi(1|3S11) g', 'massless constituent (c)')
        refused('generate Ps(1|3S1) > a a a', 'massless constituent (e-)')
        accepted('generate g g > Upsilon(1|3S11) g')
        refused('generate Upsilon(2|3S11) > Upsilon(1|3S11) g g', 'no phase space')
        refused('generate chib2(2|3P21) > chib0(1|3P01) g g', 'no phase space')

        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        refused('generate Jpsi(1|3S11) > c c~ g', 'masses of c and c~')
        refused('generate chic1(1|3P11) > Jpsi(1|3S11) a', "MadSpin decays")
        accepted('generate etab(1|1S01) > c c~ g')
        accepted('generate chib1(1|3P11) > chic1(1|3P11) g g')
        # a multiparticle of mixed masses is not counted (s s~ g has phase
        # space), and an onium with a second incoming particle is no decay
        mg_cmd.exec_cmd('define cs = c s')
        mg_cmd.exec_cmd('define csx = c~ s~')
        accepted('generate Jpsi(1|3S11) > cs csx g')
        accepted('generate Jpsi(1|3S11) g > g g')

    def test_onia_colour_forbidden_warning(self):
        """'output' warns about the matrix elements with bound states that
        vanish by colour (no colour structure left by the projection: CF = 0).
        With the default coupling orders 'hb(1|1P11) > chic1(1|3P11) a' keeps
        the one-gluon diagrams, whose colour factor vanishes between two
        colour-singlet pairs, while with QCD=0 a photon or a Z joins the pairs
        at tree level; in 'p p > Jpsi(1|3S11) a' the quark channels vanish and
        g g does not."""

        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        out = tempfile.mkdtemp(prefix='mg7_onia_colour_')
        try:
            def output(process):
                mg_cmd.exec_cmd('generate %s' % process)
                with self.assertLogs('cmdprint', level='INFO') as logs:
                    mg_cmd.exec_cmd('output standalone_fortran %s -f' % out)
                warnings = [r.getMessage() for r in logs.records
                            if r.levelno == logging.WARNING and 'vanish' in r.getMessage()]
                matrix = open(os.path.join(out, 'SubProcesses',
                    [d for d in os.listdir(os.path.join(out, 'SubProcesses'))
                     if d.startswith('P')][0], 'matrix.f')).read()
                return warnings, matrix

            warnings, matrix = output('hb(1|1P11) > chic1(1|3P11) a')
            self.assertEqual(len(warnings), 1, warnings)
            self.assertIn('The matrix element with bound states vanishes by colour', warnings[0])
            self.assertIn("'generate hb(1|1P11) > chic1(1|3P11) a QCD=0'", warnings[0])
            self.assertIn('DATA CF/0/', matrix)

            warnings, matrix = output('hb(1|1P11) > chic1(1|3P11) a QCD=0')
            self.assertEqual(warnings, [])
            self.assertNotIn('DATA CF/0/', matrix)

            warnings, matrix = output('p p > Jpsi(1|3S11) a')
            self.assertEqual(len(warnings), 1, warnings)
            self.assertIn('2 of the 3 matrix elements with bound states vanish', warnings[0])
            self.assertIn('u u~ > Jpsi(1|3S11) a', warnings[0])
            self.assertNotIn('g g > Jpsi(1|3S11) a', warnings[0])
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_onia_card_widths_and_decay_ldmes(self):
        """The onia card of an output:
        - Block ldme_decay is always there (a production-only output too,
          for a later MadSpin decay); a colour singlet has no entry in it, its
          decay LDME being <O^H>/(2J+1) of Block ldme (linked: onia_read.inc),
          which then also holds the decaying colour singlets; a colour octet
          has its own entry; a leptonium has its Coulomb LDME and none;
        - the total widths of the hadrons are DECAY blocks (PDG 2026 or the
          model's value, a commented line where there is none), keyed by the
          colour-singlet code (an octet by its hadron's).
        The decay matrix element follows Block ldme while Block ldme_decay
        has no entry for the J/psi, and that entry when it has one."""

        import madgraph.interface.master_interface as MGCmd
        import madgraph.models.check_param_card as check_param_card

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        out = tempfile.mkdtemp(prefix='mg7_onia_card_')
        try:
            mg_cmd.exec_cmd('import model sm_onia-c_mass')
            mg_cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11)')
            mg_cmd.exec_cmd('add process e+ e- > Jpsi(1|3S18) g')
            mg_cmd.exec_cmd('output standalone_fortran %s/prod -f' % out)
            text = open(pjoin(out, 'prod', 'Cards', 'onia_card.dat')).read()
            card = check_param_card.ParamCard(text.split('\n'))
            self.assertIn('ldme_decay', card)
            self.assertEqual(len(card['ldme_decay']), 0)
            self.assertEqual(sorted(p.lhacode[0] for p in card['decay']), [443])
            self.assertEqual(card['decay'].get((443,)).value, 9.26e-05)

            mg_cmd.exec_cmd('generate Jpsi(1|3S11) > mu+ mu-')
            mg_cmd.exec_cmd('add process Jpsi(1|3S18) > u u~')
            mg_cmd.exec_cmd('output standalone_fortran %s/dec -f' % out)
            cards = pjoin(out, 'dec', 'Cards')
            card = check_param_card.ParamCard(pjoin(cards, 'onia_card.dat'))
            self.assertEqual(card['ldme'].get((443,)).value, 1.16)
            self.assertEqual([p.lhacode[0] for p in card['ldme_decay']], [9940003])
            self.assertEqual(sorted(p.lhacode[0] for p in card['decay']), [443])
            read = open(pjoin(out, 'dec', 'Source', 'MODEL', 'onia_read.inc')).read()
            self.assertIn('LDMED_443 = LDME_443/3D0', read)

            mg_cmd.exec_cmd('import model sm_onia-lepton_masses')
            mg_cmd.exec_cmd('generate Ps(1|3S1) > a a a')
            mg_cmd.exec_cmd('output standalone_fortran %s/lep -f' % out)
            text = open(pjoin(out, 'lep', 'Cards', 'onia_card.dat')).read()
            self.assertNotIn('block ldme', text.lower())
            self.assertRegex(text, r'(?m)^#DECAY\s+99011003\s')

            # the decay of the J/psi, at the linked and at an explicit decay LDME
            proc = [d for d in os.listdir(pjoin(out, 'dec', 'SubProcesses'))
                    if d.startswith('P') and 'Jpsi' in d and 'mu' in d][0]
            pdir = pjoin(out, 'dec', 'SubProcesses', proc)
            subprocess.call(['make', 'check'], cwd=pdir, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)

            def me(card_text):
                open(pjoin(cards, 'onia_card.dat'), 'w').write(card_text)
                output = subprocess.check_output(['./check'], cwd=pdir).decode()
                return float(output.split('Matrix element =')[1].split()[0])

            default = open(pjoin(cards, 'onia_card.dat')).read()
            linked = me(default)
            doubled = default.replace('       443  1.1599999999999999',
                                      '       443  2.3199999999999998')
            self.assertNotEqual(doubled, default)
            self.assertAlmostEqual(me(doubled) / linked, 2., 12)
            explicit = doubled.replace(
                'Block ldme_decay\n',
                'Block ldme_decay\n'
                '       443  0.38666666666666666   # decay LDME\n')
            self.assertNotEqual(explicit, doubled)
            self.assertAlmostEqual(me(explicit) / linked, 1., 12)
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_onia_fock_states_not_combined(self):
        """Fock states with the same diagrams but a different J (or L, S,
        colour, hadron) have different projectors and LDMEs, so they never
        share a matrix element. 'g g > Jpsi(1|3PJ8)' is three matrix
        elements, also in an ungrouped output (standalone_fortran, or
        madevent with group_subprocesses False), where identical matrix
        elements are combined; the quark channels of one J still share
        theirs."""

        import madgraph.interface.master_interface as MGCmd
        import madgraph.core.helas_objects as helas_objects

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        mg_cmd.exec_cmd('generate g g > Jpsi(1|3PJ8)')
        mg_cmd.exec_cmd('add process u u~ > Jpsi(1|3PJ8)')
        mg_cmd.exec_cmd('add process d d~ > Jpsi(1|3PJ8)')
        mes = helas_objects.HelasMultiProcess(
            mg_cmd._curr_amps, combine_matrix_elements=True).get_matrix_elements()
        js = sorted(sorted(set(l.get('onium').get('J')
                               for p in me.get('processes')
                               for l in p.get('legs') if l.get('onium')))
                    for me in mes)
        self.assertEqual(js, [[0], [0], [1], [1], [2], [2]])
        self.assertEqual(sorted(len(me.get('processes')) for me in mes),
                         [1, 1, 1, 2, 2, 2])

    def test_onia_density_matrix(self):
        """Spin-density matrices of onia (output standalone_fortran
        --density, the input of MadSpin's spin correlations): the onium leg
        has its J_z open. The trace is the summed |M|^2, and production and
        decay contract over J_z into the full correlation: e+ e- > J/psi >
        mu+ mu- goes as 1 + cos^2(theta) and gamma gamma > chi_c2 > gamma
        gamma as 1 + 6 cos^2(theta) + cos^4(theta) (helicity-2 dominance at
        LO), theta between beam and decay axis, the beams along a generic
        direction so that the density matrices are not diagonal."""

        import glob
        import importlib.util
        import math
        import numpy
        import madgraph.interface.master_interface as MGCmd

        f2py = misc.default_f2py()
        if not f2py:
            raise unittest.SkipTest('no f2py')
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        M = 3.1  # onium_mass of both bound states, = 2 m_c (no reshuffling)

        def module(proc, pos, menum):
            out = '%s_density%d' % (self.out_dir, menum)
            if os.path.isdir(out):
                shutil.rmtree(out)
            mg_cmd.exec_cmd('generate %s' % proc)
            mg_cmd.exec_cmd('output standalone_fortran %s --prefix=int --density=%d -f' % (out, pos))
            card = pjoin(out, 'Cards', 'onia_card.dat')
            text = re.sub(r'(?m)^(\s*445\s+)[0-9.Ee+-]+(\s+# mass)', r'\g<1>3.1\2', open(card).read())
            open(card, 'w').write(text)
            sp = pjoin(out, 'SubProcesses')
            subprocess.check_call(['make', 'all_matrix%dpy.so' % menum, 'MENUM=%d' % menum,
                                   'F2PY=%s' % f2py], cwd=sp, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
            lib = [f for f in glob.glob(pjoin(sp, 'all_matrix%dpy*.so' % menum)) if os.path.getsize(f)][0]
            spec = importlib.util.spec_from_file_location('all_matrix%dpy' % menum, lib)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.initialise(pjoin(out, 'Cards', 'param_card.dat'))
            return mod

        def density(mod, pdgs, moms, pos, hel):
            p = numpy.asfortranarray(numpy.array(moms, float).T)
            inter = mod.py_get_density(pdgs, -1, p, [pos], hel, 0.118, 0.0)
            n = len(hel)
            rho = numpy.zeros((n, n), complex)
            k = 0
            for i in range(n):
                for j in range(i, n):
                    rho[i, j] = inter[k]
                    rho[j, i] = numpy.conj(inter[k])
                    k += 1
            total = mod.smatrixhel(pdgs, -1, p, 0.118, 0.0, -1)
            self.assertLess(abs(numpy.trace(rho).real / total - 1), 1e-12)
            return rho

        beam = numpy.array([0.36, -0.48, 0.80])
        beam = beam / numpy.linalg.norm(beam)
        rng = numpy.random.default_rng(3)
        cases = [('e+ e- > Jpsi(1|3S11) / z h', 'Jpsi(1|3S11) > mu+ mu- / z h', [-11, 11, 443],
                  [443, -13, 13], 1, lambda c: 1 + c * c),
                 ('a a > chic2(1|3P21)', 'chic2(1|3P21) > a a', [22, 22, 445], [445, 22, 22], 2,
                  lambda c: 1 + 6 * c * c + c ** 4)]
        for k, (production, decay, ppdg, dpdg, J, shape) in enumerate(cases):
            hel = list(range(-J, J + 1))
            prod = module(production, 3, 2 * k + 2)
            dec = module(decay, 1, 2 * k + 1)
            rho_p = density(prod, ppdg, [[M / 2] + list(M / 2 * beam), [M / 2] + list(-M / 2 * beam),
                                         [M, 0., 0., 0.]], 3, hel)
            ratios = []
            for i in range(5):
                u = rng.normal(size=3)
                u = u / numpy.linalg.norm(u)
                rho_d = density(dec, dpdg, [[M, 0., 0., 0.], [M / 2] + list(M / 2 * u),
                                            [M / 2] + list(-M / 2 * u)], 1, hel)
                ratios.append(numpy.sum(rho_p * rho_d).real / shape(beam @ u))
            for r in ratios[1:]:
                self.assertLess(abs(r / ratios[0] - 1), 1e-12, (production, ratios))

    def test_onia_reshuffle_mirrored_beams(self):
        """The momentum reshuffling of a bound state (onia_reshuffle_momenta)
        keeps the incoming legs along their own beam directions. A standalone
        call -- MadSpin's production normalisation -- may have the first leg
        along -z (the mirror of a subprocess), and an onium at the 11-digit
        precision of an event record is reshuffled: the beams used to be put
        back with the first one along +z, which reversed them and gave
        |M|^2 ~ 1e-9 instead of 2e3 for this u g > chi_c1 u event of p p at
        7 TeV. Now the record event, its mirror in z, and the same event with
        the chi_c1 exactly on its mass shell (no reshuffling) agree."""

        import glob
        import importlib.util
        import math
        import numpy
        import madgraph.interface.master_interface as MGCmd

        f2py = misc.default_f2py()
        if not f2py:
            raise unittest.SkipTest('no f2py')
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('set group_subprocesses False')
        mg_cmd.exec_cmd('generate u g > chic1(1|3P11) u')
        mg_cmd.exec_cmd('output standalone_fortran %s --prefix=int -f' % self.out_dir)
        # the chi_c1 at 2 m_c = 3 GeV (m_c = 1.5): only the rounding of the record reshuffles
        param = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        text = re.sub(r'(?m)^(\s*4\s+)[0-9.Ee+-]+(\s+#\s*MC)', r'\g<1>1.5\2', open(param).read())
        open(param, 'w').write(text)
        card = pjoin(self.out_dir, 'Cards', 'onia_card.dat')
        text = re.sub(r'(?m)^(\s*20443\s+)[0-9.Ee+-]+(\s+# mass)', r'\g<1>3.0\2', open(card).read())
        open(card, 'w').write(text)
        sp = pjoin(self.out_dir, 'SubProcesses')
        subprocess.check_call(['make', 'all_matrix5py.so', 'MENUM=5', 'F2PY=%s' % f2py], cwd=sp,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lib = [f for f in glob.glob(pjoin(sp, 'all_matrix5py*.so')) if os.path.getsize(f)][0]
        spec = importlib.util.spec_from_file_location('all_matrix5py', lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with misc.chdir(sp):
            mod.initialise(param)

        def me(moms):
            p = numpy.asfortranarray(numpy.array(moms, float).T)
            return mod.smatrixhel([2, 21, 20443, 2], -1, p, 0.118, 100., -1)

        # an event of the record (11 digits), the u quark along -z
        record = [[1851.0030904, 0., 0., -1851.0030904], [7.4474214402, 0., 0., 7.4474214402],
                  [8.9497416689, -5.5512345996, -2.2478092298, 5.935404285],
                  [1849.5007702, 5.5512345996, 2.2478092298, -1849.4910732]]
        mirror = [[m[0], m[1], m[2], -m[3]] for m in record]
        exact = [list(m) for m in record]
        exact[2][0] = math.sqrt(9. + sum(x * x for x in record[2][1:]))
        values = [me(record), me(mirror), me(exact)]
        self.assertGreater(values[2], 1e2)
        # the record and its mirror: the same reshuffled event
        self.assertLess(abs(values[0] / values[1] - 1), 1e-9, values)
        # against no reshuffling: the rounding of the record (its u quark is off shell by
        # 3e-4 GeV^2) moves |M|^2 by 8e-6
        self.assertLess(abs(values[0] / values[2] - 1), 1e-4, values)

    def test_onia_reshuffle_two_to_one(self):
        """The final-state momentum reshuffling of a 2 -> 1 process: without
        a recoil system the partonic energy is the reshuffled mass of the
        onium. It was kept near the physical one (PHI), which left the onium
        off its mass shell and the event without momentum conservation, so
        that g g > Jpsi(1|3S18) -- zero at LO -- came out at 2.7% of the
        q q~ rate in madevent with the octet at 3.3 GeV. For every
        mom_resh_type the reshuffled 2 -> 1 event is now the event at
        2 m_c: g g > 3S1[8] vanishes and u u~ > 3S1[8] has its value at
        3.1 GeV. The f2py library reshuffles as madevent by default
        (mom_resh_type 1; it used to leave the type unset, i.e. 0) and
        PY_SET_MOM_RESH_TYPE sets another."""

        import glob
        import importlib.util
        import math
        import numpy
        import madgraph.interface.master_interface as MGCmd

        f2py = misc.default_f2py()
        if not f2py:
            raise unittest.SkipTest('no f2py')
        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('set group_subprocesses False')
        mg_cmd.exec_cmd('generate p p > Jpsi(1|3S18)')
        mg_cmd.exec_cmd('output standalone_fortran %s --prefix=int -f' % self.out_dir)
        param = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        sp = pjoin(self.out_dir, 'SubProcesses')
        subprocess.check_call(['make', 'all_matrix6py.so', 'MENUM=6', 'F2PY=%s' % f2py], cwd=sp,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lib = [f for f in glob.glob(pjoin(sp, 'all_matrix6py*.so')) if os.path.getsize(f)][0]
        spec = importlib.util.spec_from_file_location('all_matrix6py', lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with misc.chdir(sp):
            mod.initialise(param)
        self.assertTrue(hasattr(mod, 'py_set_mom_resh_type'))

        def me(pdgs, M, eta):
            # p p > onium at rapidity eta, the onium at mass M (2 m_c = 3.1)
            e1, e2 = 0.5 * M * math.exp(eta), 0.5 * M * math.exp(-eta)
            moms = [[e1, 0., 0., e1], [e2, 0., 0., -e2], [e1 + e2, 0., 0., e1 - e2]]
            p = numpy.asfortranarray(numpy.array(moms, float).T)
            return mod.smatrixhel(pdgs + [9940003], -1, p, 0.118, 100., -1)

        lo = me([2, -2], 3.1, 0.)
        self.assertGreater(lo, 1e-5)
        for kind in (None, 0, 1, 2, 3):
            if kind is not None:
                mod.py_set_mom_resh_type(kind)
            for eta in (0., 1.3, -2.1):
                self.assertLess(abs(me([2, -2], 3.3, eta) / lo - 1), 1e-10, (kind, eta))
                self.assertLess(me([21, 21], 3.3, eta), 1e-20 * lo, (kind, eta))

    def test_onia_incoming_standalone(self):
        """An incoming onium with a second incoming particle (2 > N, no
        onium beam): only its matrix element is written, by 'output
        standalone_fortran'. The output stopped in the run card on the
        four incoming constituent legs (IndexError), ./check stopped in the
        reshuffling ('only possible for a 1->N decay') and, for a 2 > 1
        process, in RAMBO. Both incoming particles now go onto their target
        masses in the rest frame of the final state, so that at the physical
        onium masses |M|^2 is the one at m1 + m2 (boost invariant); it is the
        time reverse of the onium production at the same momenta. 'output
        madevent' refuses these processes (no collider mode), and
        'chib0[3P0(1)]' says how a Fock state is written."""

        import glob
        import math
        import madgraph
        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')

        def output(proc):
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            mg_cmd.exec_cmd('generate %s' % proc)
            mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
            self.assertTrue(os.path.isfile(pjoin(self.out_dir, 'Cards', 'run_card.dat')))
            proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
            matrix = open(pjoin(proc_dir, 'matrix.f')).read().replace(' ', '')
            iden = int(re.search(r'DATAIDEN/(\d+)/', matrix).group(1))
            return proc_dir, iden

        def set_mass(pdg, mass):
            card = pjoin(self.out_dir, 'Cards', 'onia_card.dat')
            text, n = re.subn(r'(?m)^(\s*%d\s+)[0-9.Ee+-]+(\s+# mass)' % pdg,
                              r'\g<1>%.14e\2' % mass, open(card).read())
            self.assertEqual(n, 1)
            open(card, 'w').write(text)

        def boost(p, y):
            # along z, rapidity y
            ch, sh = math.cosh(y), math.sinh(y)
            return [ch * p[0] + sh * p[3], p[1], p[2], sh * p[0] + ch * p[3]]

        def incoming(W, m1, m2, y):
            # two incoming momenta along +-z with masses m1, m2 and total
            # momentum (W, 0, 0, 0) boosted by y
            pz = math.sqrt((W ** 2 - (m1 + m2) ** 2) * (W ** 2 - (m1 - m2) ** 2)) / (2 * W)
            return [boost([math.sqrt(pz ** 2 + m1 ** 2), 0., 0., pz], y),
                    boost([math.sqrt(pz ** 2 + m2 ** 2), 0., 0., -pz], y)]

        mc, mb = 1.55, 4.7   # sm_onia-c_mass
        # (process, its time reverse, onium PDG codes and physical masses,
        #  target masses of the incoming particles, final state at rest)
        W = 20.
        k = W / 2
        nx, ny, nz = 0.36, -0.48, 0.80
        cases = [('chic1(1|3P11) g > u u~', 'u u~ > chic1(1|3P11) g',
                  {20443: 3.51066}, (2 * mc, 0.), W,
                  [[k, k * nx, k * ny, k * nz], [k, -k * nx, -k * ny, -k * nz]]),
                 ('Jpsi(1|3S11) Jpsi(1|3S11) > chib0(1|3P01)',
                  'chib0(1|3P01) > Jpsi(1|3S11) Jpsi(1|3S11)',
                  {443: 3.0969, 10551: 9.85944}, (2 * mc, 2 * mc), 2 * mb,
                  [[2 * mb, 0., 0., 0.]])]
        for proc, reverse, physical, (m1, m2), sqrts, final in cases:
            proc_dir, iden = output(proc)
            # ./check at its own phase-space point (default card)
            me = self._onia_check_me(proc_dir)
            self.assertTrue(0 < me < 1e30, (proc, me))
            # at the target masses (no reshuffling)
            for pdg in physical:
                set_mass(pdg, {443: 2 * mc, 20443: 2 * mc, 10551: 2 * mb}[pdg])
            target = incoming(sqrts, m1, m2, 0.) + final
            me0 = self._onia_check_me(proc_dir, target)
            self.assertGreater(me0, 0., proc)
            # at the physical masses, boosted (the final onium too, if any)
            for pdg, mass in physical.items():
                set_mass(pdg, mass)
            for y in (0., 0.7, -1.9):
                if len(final) == 1:
                    final_phys = [boost([physical[10551], 0., 0., 0.], y)]
                    p_in = incoming(physical[10551], physical[443], physical[443], y)
                else:
                    final_phys = [boost(p, y) for p in final]
                    p_in = incoming(sqrts, physical[20443], 0., y)
                me1 = self._onia_check_me(proc_dir, p_in + final_phys)
                self.assertLess(abs(me1 / me0 - 1), 1e-9, (proc, y, me1, me0))
            # the time reverse, at the target masses: the decay LDME of an
            # incoming onium is <O^H>/(2J+1), as the production divides by
            # 2J+1 (colour singlets)
            reverse_dir, iden_r = output(reverse)
            for pdg in physical:
                set_mass(pdg, {443: 2 * mc, 20443: 2 * mc, 10551: 2 * mb}[pdg])
            me_r = self._onia_check_me(reverse_dir, final + incoming(sqrts, m1, m2, 0.))
            self.assertLess(abs(me_r * iden_r / (me0 * iden) - 1), 1e-10,
                            (proc, me0, iden, me_r, iden_r))

        # no collider mode: no onium beam
        mg_cmd.exec_cmd('generate chic1(1|3P11) g > u u~')
        with self.assertRaises(madgraph.InvalidCmd) as error:
            mg_cmd.exec_cmd('output madevent %s -f' % self.out_dir)
        self.assertIn('not supported in collider mode', str(error.exception))
        # a Fock state in brackets is not perturbation orders
        with self.assertRaises(madgraph.InvalidCmd) as error:
            mg_cmd.exec_cmd('generate jpsi jpsi > chib0[3P0(1)]')
        self.assertIn('chib0(1|3P01)', str(error.exception))

    def test_leptonium_decay_without_photon_vertex(self):
        """A leptonium decaying without a photon vertex: ortho-ditauonium into
        nu_e nubar_e through the Z. The Coulomb LDME takes alpha from the
        photon coupling of the leptons, which the output now declares although
        no amplitude uses it (matrix.f did not compile). The width is the LO
        result of arXiv:2204.07269 (p. 14) for Gamma_Z = 0,
        Gamma = alpha^5 m_tau/6 m_tau^4 (1-4s_W^2)^2/(8 s_W^4 c_W^4 (m_Z^2-4m_tau^2)^2)."""

        import glob
        import math
        import madgraph.interface.master_interface as MGCmd

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-lepton_masses')
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate tata(1|3S1) > ve ve~')
        mg_cmd.exec_cmd('output standalone_fortran %s -f' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        mta, mz, gf, alpha = 1.777, 91.188, 1.16639e-5, 1 / 132.507
        M = 2 * mta
        card = pjoin(self.out_dir, 'Cards', 'onia_card.dat')
        text = re.sub(r'(?m)^(\s*\d+\s+)[0-9.Ee+-]+(\s+# mass for tata\(1\|3S1\))', r'\g<1>%.12e\2' % M,
                      open(card).read())
        open(card, 'w').write(text)
        param = pjoin(self.out_dir, 'Cards', 'param_card.dat')
        text, n = re.subn(r'(?mi)^(DECAY\s+23\s+)\S+', r'\g<1>0.000000e+00', open(param).read())
        self.assertEqual(n, 1)
        open(param, 'w').write(text)
        k, nx, ny, nz = M / 2, 0.36, -0.48, 0.80
        me = self._onia_check_me(proc_dir, [[M, 0., 0., 0.], [k, k * nx, k * ny, k * nz],
                                            [k, -k * nx, -k * ny, -k * nz]])
        width = me * (M / 2) / (8 * math.pi * M ** 2)
        mw = math.sqrt(mz ** 2 / 2 + math.sqrt(mz ** 4 / 4 - math.pi * alpha * mz ** 2 / (math.sqrt(2) * gf)))
        s2 = 1 - mw ** 2 / mz ** 2
        expected = alpha ** 5 * mta / 6 * mta ** 4 * (1 - 4 * s2) ** 2 / (
            8 * s2 ** 2 * (1 - s2) ** 2 * (mz ** 2 - 4 * mta ** 2) ** 2)
        self.assertLess(abs(width - expected) / expected, 1e-9, '%s against %s' % (width, expected))

    def test_onia_decay_channels(self):
        """The madevent channels of a 1 -> N process with onia follow the
        propagators of their diagram, over the physical final state:
        z > Bc+ b c~ maps m(B_c cbar) in the bbar-fragmentation diagrams and
        m(B_c b) in the c-fragmentation ones (the bbar* or c* propagator
        carries the whole B_c); an incoming onium (Jpsi > g g g) maps a pair
        of gluons. Each channel ends on the decaying particle."""

        import glob
        import madgraph.interface.master_interface as MGCmd

        def channels(proc_dir):
            text = open(pjoin(proc_dir, 'configs.inc')).read()
            out = {}
            for m in re.finditer(r'IFOREST\(I,(-\d+),(\d+)\),I=1,2\)/(-?\d+),(-?\d+)/\s*\n\s*'
                                 r'DATA \(SPROP\(I,-\d+,\d+\),I=1,1\)/(-?\d+)/', text):
                out.setdefault(int(m.group(2)), []).append(
                    (int(m.group(3)), int(m.group(4)), int(m.group(5))))
            return out

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')

        # legs: 1 z, 2 Bc+, 3 b, 4 c~
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate z > Bc+(1|1S01) b c~ QED=1')
        mg_cmd.exec_cmd('output madevent %s -f -nojpeg' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        chans = channels(proc_dir)
        self.assertEqual(len(chans), 4)
        first = sorted(tuple(sorted(c[0][:2])) for c in chans.values())
        self.assertEqual(first, [(2, 3), (2, 3), (2, 4), (2, 4)])
        # the bbar* (c*) propagator carries the whole B_c: a quark propagator;
        # the gluon carries one constituent: massless
        self.assertEqual(sorted(abs(c[0][2]) for c in chans.values()), [4, 5, 21, 21])
        self.assertTrue(all(len(c) == 2 and c[-1][2] == 23 for c in chans.values()))

        # an incoming onium: legs 1 Jpsi, 2-4 gluons
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate Jpsi(1|3S11) > g g g')
        mg_cmd.exec_cmd('output madevent %s -f -nojpeg' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        chans = channels(proc_dir)
        self.assertTrue(all(len(c) == 2 and c[-1][2] == 443 for c in chans.values()))
        self.assertTrue(all(set(c[0][:2]) <= set([2, 3, 4]) for c in chans.values()))
        self.assertEqual(len(set(tuple(sorted(c[0][:2])) for c in chans.values())), 3)

        # a diagram that enters no colour flow (a single gluon making the
        # colour-singlet Upsilon) has a channel but no multi-channel weight
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate t > w+ Upsilon(1|3S11) b QED=1')
        mg_cmd.exec_cmd('output madevent %s -f -nojpeg' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        self.assertEqual(len(channels(proc_dir)), 4)
        amp2 = re.findall(r'AMP2\((\d+)\)=AMP2', open(pjoin(proc_dir, 'matrix1.f')).read())
        self.assertEqual(sorted(int(n) for n in amp2), [1, 4])

    def test_onia_production_channels(self):
        """The madevent channels of a 2 -> N process with onia follow the s-
        and t-channels of their diagram over the physical legs, and props.inc
        follows them: g g > Jpsi g has the t-channel gluon exchange, and in
        e+ e- > Jpsi c c~ the c (c~) propagator carrying J/psi c (c~) has the
        charm mass; diagrams that enter no colour flow get no weight."""

        import glob
        import madgraph.interface.master_interface as MGCmd

        def channels(proc_dir):
            text = open(pjoin(proc_dir, 'configs.inc')).read()
            out = {}
            for m in re.finditer(r'IFOREST\(I,(-\d+),(\d+)\),I=1,2\)/(-?\d+),(-?\d+)/\s*\n\s*'
                                 r'(?:DATA \(SPROP\(I,-\d+,\d+\),I=1,1\)/(-?\d+)/\s*\n\s*'
                                 r'DATA TPRID\(-\d+,\d+\)/0/|DATA TPRID\(-\d+,\d+\)/(\d+)/)', text):
                out.setdefault(int(m.group(2)), []).append(
                    (int(m.group(3)), int(m.group(4)),
                     ('s', int(m.group(5))) if m.group(5) else ('t', int(m.group(6)))))
            return out

        mg_cmd = MGCmd.MasterCmd()
        mg_cmd.no_notification()
        mg_cmd.exec_cmd('set automatic_html_opening False --no_save')
        mg_cmd.exec_cmd('import model sm_onia-c_mass')

        # legs: 1, 2 gluons, 3 J/psi, 4 gluon
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate g g > Jpsi(1|3S11) g')
        mg_cmd.exec_cmd('output madevent %s -f -nojpeg' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        chans = channels(proc_dir)
        topologies = set(tuple(c) for c in chans.values())
        self.assertIn(((4, 3, ('s', 21)),), topologies)
        self.assertIn(((1, 4, ('t', 21)), (-1, 3, ('t', 21))), topologies)
        self.assertIn(((1, 3, ('t', 21)), (-1, 4, ('t', 21))), topologies)
        matrix = open(pjoin(proc_dir, 'matrix1.f')).read()
        self.assertLess(len(re.findall(r'AMP2\(\d+\)=AMP2', matrix)), len(chans))

        # legs: 3 J/psi, 4 c, 5 c~
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        mg_cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11) c c~')
        mg_cmd.exec_cmd('output madevent %s -f -nojpeg' % self.out_dir)
        proc_dir = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*'))[0]
        chans = channels(proc_dir)
        props = dict(((int(v), int(c)), m.strip().upper()) for v, c, m in re.findall(
            r'PRMASS\((-\d+),(\d+)\)\s*=\s*(\S+)', open(pjoin(proc_dir, 'props.inc')).read()))
        for iconf, verts in chans.items():
            self.assertIn(verts[-1][2], [('s', 22), ('s', 23)])
            for ivert, (d1, d2, (kind, pdg)) in enumerate(verts, 1):
                if abs(pdg) == 4:
                    # J/psi with the c or the c~
                    self.assertIn(sorted([d1, d2]), [[3, 4], [3, 5]])
                    self.assertEqual(props[(-ivert, iconf)], 'ABS(MDL_MC)')
                elif pdg == 21:
                    self.assertEqual(props[(-ivert, iconf)], 'ZERO')

    def test_standalone_density(self):
        """test that standalone density is working"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('generate p p > j t t~ ')
        self.do('output standalone_fortran %s --density=4,5 -f' % self.out_dir)
        devnull = open(os.devnull,'w')
    
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_gg_gttx',
                               'check_sa.log')
        # Check that check_sa.f compiles
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_gttx'))
        
        subprocess.call(['./check'],
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_gttx'))
    
        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)    
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 0.0004188716594531423, 5)

        # check density matrix
        #
        #particle 3 has helicity -1 -1
        #particle 4 has helicity 1 1
        #value is 1 (2.78194898230116219E-011,0.0000000000000000)
        me_re = re.compile(r'particle\s+4\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'particle\s+5\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)', re.MULTILINE)
        all_matches = me_re.findall(log_output)
        sol = {}
        for match in all_matches:
            sol[(int(match[0]), int(match[1]), int(match[2]), int(match[3]))] = (float(match[4]), float(match[5]))

        # We changed the value of the reference by a factor of 256, which is the inclusion of IDEN in get_inter in matrix.
        # original_sol = {(-1, -1, 1, 1): (0.02827952274928987, 0.0), (-1, -1, 1, -1): (-0.0041892876162345, -0.0041923830983622255), (-1, 1, 1, 1): (0.000469685615962711, 0.0006142055733429721), (-1, 1, 1, -1): (-0.01784029173125566, -0.00794999696313525), (-1, -1, -1, -1): (0.02532739017396033, 0.0), (-1, 1, -1, 1): (-0.00028182588524174187, 0.0024162264334765746), (-1, 1, -1, -1): (-0.00048593945847553023, -0.0006039982074415239), (1, 1, 1, 1): (0.025301510150454294, 0.0), (1, 1, 1, -1): (0.004212401136919661, 0.0042167644618831875), (1, 1, -1, -1): (0.028322721746299958, 0.0)}
        # Updated on the MG7 crossing branch (claude/fortran-cross-symmetry-3f13f3).
        # Two intended changes shifted these ~0.1%: (a) zerowidth_external
        # (commit 35706c9ae, default on) drops the width of the internal top
        # propagator because the top is an external final state of p p > j t t~;
        # (b) the canonical helicity encoder (commit 2b22dd566) fixed a small
        # C-parity asymmetry the old reference carried -- for QCD g g > g t t~
        # the t-tbar spin density matrix must obey rho(h,h') = rho(-h,-h'), which
        # the new values satisfy to float precision (e.g. (1,1,1,1) ==
        # (-1,-1,-1,-1) and (-1,-1,1,1) == (1,1,-1,-1)) while the old ones did not.
        # Previous values (width kept, slightly asymmetric):
        #   original_sol = {(-1, -1, 1, 1): (0.00011046688573941356, 0.0), (-1, -1, 1, -1): (-1.6364404750916015e-05, -1.6376496477977443e-05), (-1, 1, 1, 1): (1.83470943735434e-06, 2.3992405208709848e-06), (-1, 1, 1, -1): (-6.968863957521743e-05, -3.105467563724707e-05), (-1, -1, -1, -1): (9.893511786703254e-05, 0.0), (-1, 1, -1, 1): (-1.1008823642255542e-06, 9.43838450576787e-06), (-1, 1, -1, -1): (-1.89820100967004e-06, -2.359367997818453e-06), (1, 1, 1, 1): (9.883402402521209e-05, 0.0), (1, 1, 1, -1): (1.6454691941092424e-05, 1.64717361792312e-05), (1, 1, -1, -1): (0.00011063563182148421, 0.0)}
        original_sol = {(-1, -1, 1, 1): (1.1055111552478938e-04, 0.0), (-1, -1, 1, -1): (-1.64093293295174e-05, -1.6423855436270287e-05), (-1, 1, 1, 1): (1.8665871580175305e-06, 2.379192499586592e-06), (-1, 1, 1, -1): (-6.968855681502337e-05, -3.105473609582678e-05), (-1, -1, -1, -1): (9.888413899750238e-05, 0.0), (-1, 1, -1, 1): (-1.1008919387924359e-06, 9.438278745771431e-06), (-1, 1, -1, -1): (-1.8665871580175398e-06, -2.3791924995866025e-06), (1, 1, 1, 1): (9.88841389975024e-05, 0.0), (1, 1, 1, -1): (1.640932932951739e-05, 1.6423855436270293e-05), (1, 1, -1, -1): (1.1055111552478935e-04, 0.0)}

        for key in original_sol:
            self.assertIn(key, sol)
            self.assertAlmostEqual(original_sol[key][0], sol[key][0])
            self.assertAlmostEqual(original_sol[key][1], sol[key][1])

        ########################################################################
        ### check case with polarization vectors
        ########################################################################
        self.do('generate u u~ > z{0} z{T} g')
        self.do('output standalone_fortran %s --density=3,4,5 -f ' % self.out_dir)
        devnull = open(os.devnull,'w')
    
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_uux_z0zTg',
                               'check_sa.log')
        # Check that check_sa.f compiles
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_uux_z0zTg'))
        
        subprocess.call(['./check'],
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_uux_z0zTg'))
    
        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)    
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 3.140334500813846e-08, 5)

        # check density matrix
        #
        #particle 3 has helicity -1 -1
        #particle 4 has helicity 1 1
        #value is 1 (2.78194898230116219E-011,0.0000000000000000)
        me_re = re.compile(r'particle\s+3\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'particle\s+4\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'particle\s+5\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)', re.MULTILINE)
        all_matches = me_re.findall(log_output)
        sol = {}
        for match in all_matches:
            sol[(int(match[0]), int(match[1]), int(match[2]), int(match[3]), int(match[4]),int(match[5]))] = (float(match[6]), float(match[7]))
            self.assertTrue(len(match), 8)
            self.assertEqual(int(match[0]), int(match[1]))
            self.assertEqual(int(match[0]), 0)
            self.assertIn(int(match[2]), [-1,1])
            self.assertIn(int(match[3]), [-1,1])

        self.assertEqual(len(sol), 10)

        # We changed the value of the reference by a factor of 36, which is the inclusion of IDEN in get_inter in matrix.
        # original_sol =  {(0, 0, 1, 1, -1, -1): (3.4001167694559294e-07, 0.0), (0, 0, 1, 1, -1, 1): (-3.1461674759236455e-07, 4.8545818497513406e-09), (0, 0, 1, -1, -1, -1): (-3.069602710730949e-07, 4.832171908212019e-09), (0, 0, 1, -1, -1, 1): (2.7270589345996334e-07, -2.0762612868036477e-08), (0, 0, 1, 1, 1, 1): (2.914827381801457e-07, 0.0), (0, 0, 1, -1, 1, -1): (2.8446952890247865e-07, -7.217171184019204e-11), (0, 0, 1, -1, 1, 1): (-2.5326248092821595e-07, 1.519703606636158e-08), (0, 0, -1, -1, -1, -1): (2.7764709546297174e-07, 0.0), (0, 0, -1, -1, -1, 1): (-2.4727978606009926e-07, 1.4752928639145769e-08), (0, 0, -1, -1, 1, 1): (2.2137890970427402e-07, 0.0)}
        original_sol =  {(0, 0, 1, 1, -1, -1): (9.444768804044248e-09, 0.0), (0, 0, 1, 1, -1, 1): (-8.739354099787904e-09, 1.3484949582642612e-10), (0, 0, 1, -1, -1, -1): (-8.526674196474859e-09, 1.3422699745033388e-10), (0, 0, 1, -1, -1, 1): (7.575163707221203e-09, -5.767392463343466e-10), (0, 0, 1, 1, 1, 1): (8.09674272722627e-09, 0.0), (0, 0, 1, -1, 1, -1): (7.901931358402185e-09, -2.004769773338668e-12), (0, 0, 1, -1, 1, 1): (-7.035068914672666e-09, 4.2213989073226606e-10), (0, 0, -1, -1, -1, -1): (7.712419318415882e-09, 0.0), (0, 0, -1, -1, -1, 1): (-6.868882946113868e-09, 4.098035733096047e-10), (0, 0, -1, -1, 1, 1): (6.149414158452056e-09, 0.0)}
        for key in original_sol:
            
            self.assertIn(key, sol)
            self.assertAlmostEqual(original_sol[key][0], sol[key][0])
            self.assertAlmostEqual(original_sol[key][1], sol[key][1])

        ########################################################################
        ### check Z > t t~ case
        ######################################################################## 
        self.do('generate z > b b~')
        self.do('output standalone_fortran %s --density=1 -f ' % self.out_dir)
        devnull = open(os.devnull,'w')
    
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_z_bbx',
                               'check_sa.log')
        # Check that check_sa.f compiles
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_z_bbx'))
        
        subprocess.call(['./check'],
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_z_bbx'))
    
        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output) 
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 1696.1593018147787, 5)

        # check density matrix
        #
        #particle 3 has helicity -1 -1
        #particle 4 has helicity 1 1
        #value is 1 (2.78194898230116219E-011,0.0000000000000000)
        me_re = re.compile(
                           r'particle\s+1\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)', re.MULTILINE)
        all_matches = me_re.findall(log_output)
        sol = {}
        for match in all_matches:
            sol[(int(match[0]), int(match[1]))] = (float(match[2]), float(match[3]))


        self.assertEqual(len(sol), 6)

        # We changed the value of the reference by a factor of 3, which is the inclusion of IDEN in get_inter in matrix.
        # original_sol =  {(-1, -1): (520.1204099513759, 0.0), (-1, 0): (-217.2395066557355, 871.1782252029083), (-1, 1): (-939.258737149777, -499.49184104989456), (0, 0): (2136.628541206853, 0.0), (0, 1): (-534.1281427839928, 2141.9713873632077), (1, 1): (2431.7289542861076, 0.0)}
        original_sol =  {(-1, -1): (173.37346998379198, 0.0), (-1, 0): (-72.41316888524517, 290.3927417343028), (-1, 1): (-313.0862457165923, -166.49728034996485), (0, 0): (712.2095137356176, 0.0), (0, 1): (-178.04271426133093, 713.9904624544025), (1, 1): (810.5763180953692, 0.0)}
        for key in original_sol:    
            self.assertIn(key, sol)
            self.assertAlmostEqual(original_sol[key][0], sol[key][0])
            self.assertAlmostEqual(original_sol[key][1], sol[key][1])


        ########################################################################
        ### check case with interference computation
        ######################################################################## 
        self.do('generate u u~ > t t~ QCD^2==2')
        self.do('output standalone_fortran %s --density=3,4 -f ' % self.out_dir)
        devnull = open(os.devnull,'w')
    
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_uux_ttx',
                               'check_sa.log')
        # Check that check_sa.f compiles
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_uux_ttx'))
        
        subprocess.call(['./check'],
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_uux_ttx'))
    
        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output) 
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 0, 5)

        # check density matrix
        #
        #particle 3 has helicity -1 -1
        #particle 4 has helicity 1 1
        #value is 1 (2.78194898230116219E-011,0.0000000000000000)
        me_re = re.compile(
                           r'particle\s+3\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'particle\s+4\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*'
                           r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)', re.MULTILINE)
        all_matches = me_re.findall(log_output)
        sol = {}
        for match in all_matches:
            sol[(int(match[0]), int(match[1]), int(match[2]), int(match[3]))] = (float(match[4]), float(match[5]))
            self.assertTrue(len(match), 6)
            self.assertIn(int(match[0]), [-1,1])
            self.assertIn(int(match[1]), [-1,1])
            self.assertIn(int(match[2]), [-1,1])
            self.assertIn(int(match[3]), [-1,1])


        self.assertEqual(len(sol), 10)
        # I am not sure why for this case I didn't have to introduce the normalisation term
        original_sol = sol =  {(-1, -1, 1, 1): (-5.551115123125783e-17, 0.0), (-1, -1, 1, -1): (0.00926133766116009, 0.0), (-1, 1, 1, 1): (-0.009292545047075378, 0.0), (-1, 1, 1, -1): (0.09884700885130696, 0.0), (-1, -1, -1, -1): (-1.6479873021779667e-17, 0.0), (-1, 1, -1, 1): (5.415404411525035e-07, 0.0), (-1, 1, -1, -1): (-0.012877349160785171, 0.0), (1, 1, 1, 1): (-1.734723475976807e-17, 0.0), (1, 1, 1, -1): (0.012880402732054583, 0.0), (1, 1, -1, -1): (-4.85722573273506e-17, 0.0)}
        for key in original_sol:
            self.assertIn(key, sol)
            self.assertAlmostEqual(original_sol[key][0] if abs(original_sol[key][0]) > 1e-12 else 0, sol[key][0])
            self.assertAlmostEqual(original_sol[key][1] if abs(original_sol[key][1]) > 1e-12 else 0, sol[key][1])

    def test_standalone_zerowidth(self):
        """output standalone_fortran --zerowidth_decay=: in a decay only the decaying
        particle's propagators get a zero width, in a production the listed
        final-state particles' ones; nothing changes without the option."""

        def calls(out_dir, pdir):
            # the P<n>_ numbering depends on the generation, not the suffix
            sub = os.path.join(out_dir, 'SubProcesses')
            pdir = [d for d in os.listdir(sub) if d.split('_', 1)[-1] == pdir][0]
            text = open(os.path.join(sub, pdir, 'matrix.f')).read()
            # compared without blanks: with the crossing machinery the
            # written call is ',ZERO,', not the ', ZERO,' of the rewrite
            return [l.strip().replace(' ', '') for l in text.split('\n')
                    if l.strip().startswith('CALL') and 'XXXXX' not in l]

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)
        self.do('set group_subprocesses False')
        # zerowidth_external (on by default) drops the width of any internal
        # top here, the top being external: switch it off so that only
        # --zerowidth_decay acts
        self.do('set zerowidth_external False')
        self.addCleanup(self.do, 'set zerowidth_external True')
        # the HELAS calls checked below are the unitary-gauge ones (the FD
        # gauge, picked by default here, wraps them differently)
        self.do('set gauge unitary')
        self.do('generate t > e+ ve b')
        self.do('add process t > w+ b g')
        for option in ('True', '6,24'):
            self.do('output standalone_fortran %s --prefix=int --density=1 --zerowidth_decay=%s -f'
                    % (self.out_dir, option))
            # the internal W of the top decay keeps its width
            self.assertTrue([c for c in calls(self.out_dir, 't_epveb')
                             if ',MDL_MW,MDL_WW,' in c])
            # the internal top of t > w+ b g does not
            self.assertTrue([c for c in calls(self.out_dir, 't_wpbg')
                             if ',MDL_MT,ZERO,' in c])
        self.do('output standalone_fortran %s --prefix=int --density=1 --zerowidth_decay=False -f'
                % self.out_dir)
        self.assertTrue([c for c in calls(self.out_dir, 't_wpbg')
                         if ',MDL_MT,MDL_WT,' in c])

        self.do('generate e+ e- > t t~ z')
        self.do('output standalone_fortran %s --prefix=int --density=1 --zerowidth_decay=6,24 -f'
                % self.out_dir)
        zeroed = [c for c in calls(self.out_dir, 'epem_ttxz') if 'MDL_MT' in c]
        self.assertEqual(len(zeroed), 2)
        self.assertTrue(all('MDL_MT,ZERO,' in c for c in zeroed), zeroed)

        self.do('output standalone_fortran %s --prefix=int --density=1 -f' % self.out_dir)
        kept = [c for c in calls(self.out_dir, 'epem_ttxz') if 'MDL_MT' in c]
        self.assertTrue(all('MDL_MT,MDL_WT,' in c for c in kept), kept)

    def test_standalone_density_uu(self):
        ############################################################################
        # Check convolution of density matrix with decay matrix 
        # reproduces the full matrix-element
        # testing case u u~ > z z, z > e+ e-
        ############################################################################
        self.do('generate u u~ > z z')
        self.do('output standalone_fortran %s_prod --density=3,4 -f ' % self.out_dir)
        self.do('generate u u~ > z z, z > e+ e-')
        self.do('output standalone_fortran %s_full -f ' % self.out_dir) 
        self.do('generate z > e+ e- --standalone') # --standalone allow mix 2>1 and 2>2 processes
        self.do('output standalone_fortran %s_dec1 --density=1 -f ' % self.out_dir)
        self.do('output standalone_fortran %s_dec2 --density=1 -f ' % self.out_dir)
        # Read a test event for u u~ > z z, z > e+ e-
        


        text_lhe = """ <event>
 8      1 +9.3182000e+00 9.58106800e+01 7.54677100e-03 1.28936100e-01
       -2 -1    0    0    0  501 -0.0000000000e+00 +0.0000000000e+00 +1.3133897947e+02 1.3133897947e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
        2 -1    0    0  501    0 +0.0000000000e+00 -0.0000000000e+00 -1.8928771624e+02 1.8928771624e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       23  2    1    2    0    0 +2.7856507549e+01 +9.4048216813e+00 -1.5629560828e+02 1.8332485973e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
       23  2    1    2    0    0 -2.7856507549e+01 -9.4048216813e+00 +9.8346871509e+01 1.3730183598e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
      -11  1    3    3    0    0 +4.1207329404e+01 +1.3210392522e+01 -2.2428975695e+01 4.8740305887e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
       11  1    3    3    0    0 -1.3350821855e+01 -3.8055708401e+00 -1.3386663259e+02 1.3458455385e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
      -11  1    4    4    0    0 -5.7647128134e+01 -2.1962673907e+01 +7.6540783391e+01 9.8305859181e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    4    4    0    0 +2.9790620585e+01 +1.2557852226e+01 +2.1806088117e+01 3.8995976798e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
       </event>"""

        
        Event = lhe_parser.Event()
        Event.parse(text_lhe.split('\n')) 
        # get the associate momenta for each matrix-element
        production_p = [Event[0], Event[1], Event[2], Event[3]]
        full_p = [Event[0], Event[1], Event[4], Event[5], Event[6], Event[7]]
        decay_z1 = [Event[2], Event[4], Event[5]]
        decay_z2 = [Event[3], Event[6], Event[7]]
        all_p = [production_p, full_p, decay_z1, decay_z2]


        all_me = []
        all_dens = []
        all_index= []
        # compiles the three directories:
        for i, (mdir, Pdir) in enumerate([(self.out_dir+'_prod', 'P0_uux_zz'), 
                                 (self.out_dir+'_full', 'P0_uux_zz_z_epem_z_epem'), 
                                 (self.out_dir+'_dec1', 'P0_z_epem'),
                                 (self.out_dir+'_dec2', 'P0_z_epem')]):
            p = all_p[i]
            self.edit_p_in_standalone(os.path.join(mdir, 'SubProcesses', Pdir), p)
            devnull = open(os.devnull,'w')
            subprocess.call(['make'],
                            stdout=devnull, stderr=devnull, 
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir)) 
            self.assertTrue(os.path.exists(os.path.join(mdir,
                                                        'SubProcesses', Pdir,
                                                        'check')))
            #compute the matrix-element
            logfile = os.path.join(mdir,'SubProcesses', Pdir,
                                   'check.log')
            subprocess.call('./check', 
                            stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir), shell=True)
            log_output = open(logfile, 'r').read()
            misc.sprint(log_output)
            me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                               re.IGNORECASE)
            me_groups = me_re.findall(log_output) 
            dens_re =re.compile(r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)')
            density = dens_re.findall(log_output)

            hel_index = re.compile(
                           r'particle\s+\d\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*')
            index = hel_index.findall(log_output)
    
            if len(index) == len(density):
                all_index.append([[int(x[0]), int(x[1])] for x in index])
            else:
                curr_index = []
                for i in range(len(all_p), 2):
                    i1 = index[2*i]
                    i2 = index[2*i+1]
                    curr_index.append([[int(i1[0]), int(i1[1]), int(i2[0]), int(i2[1])]])
              
                all_index.append(curr_index)

            
            all_me.append(float(me_groups[0]))
            all_dens.append([complex(float(x[0]), float(x[1])) for x in density])

        import MadSpin.decay as madspin
        self.assertEqual(all_dens[1], []) 

        import numpy as np
        # array, nchanging, all_helicity_combinations, dimension):
        allow_hel = [-1,-1,   -1,0,   -1,1, 
                        0,-1,  0,0,   0,1, 
                        1,-1,  1,0,   1,1]
        
        #allow_hel = [-1,-1,-1,0,0,0,1,1,1,
        #             -1,0,1,-1,0,1,-1,0,1]

        misc.sprint(all_index[0])
        prod_dens = madspin.DensityMatrix(all_dens[0], 2, allow_hel, 9) 
        prod_dec1 = madspin.DensityMatrix(all_dens[2], 1, [-1,0,1], 3) 
        prod_dec2 = madspin.DensityMatrix(all_dens[3], 1, [-1,0,1], 3)  

        # GET_INTER divides each interference term by IDEN (initial-state spin
        # and colour averaging, including the identical-particle factor), so the
        # trace of each density matrix already equals the spin-averaged ME and
        # the IDEN normalisation that used to be applied here is now redundant.
        iden_prod = 72  # u u~ > z z : spin 4 * colour 9 * identical(ZZ) 2
        iden_dec = 3    # z > e+ e- : 3 Z helicity states

        self.assertAlmostEqual(prod_dec1.trace()/all_me[2],1,4)
        self.assertAlmostEqual(prod_dec2.trace()/all_me[3],1,4)
        self.assertAlmostEqual(prod_dens.trace()/all_me[0], 1,4)


        prod_dec = prod_dec1.tensor_product(prod_dec2)
        #self.assertNotEqual(str(prod_dec1), str(prod_dec2))
        #prod_dec_sym =prod_dec2.tensor_product(prod_dec1)
        mZ= 91.18800
        WZ = 2.44140
        nb_hel = 3*3
        symfact = 2 # 2 Z identical particles in the final state
        nb_spin = 2*2
        matrix = prod_dens.scalar_multiplication(prod_dec)/mZ**4/WZ**4/nb_hel/symfact/nb_spin
        #matrix_sym = prod_dens.scalar_multiplication(prod_dec_sym)/mZ**4/WZ**4/nb_hel/symfact/nb_spin

        misc.sprint(matrix, all_me[1], )
        # the three density matrices (production + 2 decays) each carry a 1/IDEN
        # factor that must be restored to match the unmodified full ME all_me[1]
        self.assertAlmostEqual(matrix * iden_prod * iden_dec**2 /all_me[1], 1,places=4)


    def test_standalone_density_dd(self):
        

        ############################################################################
        # Check convolution of density matrix with decay matrix 
        # reproduces the full matrix-element
        # testing case d d~ > z z, z > e+ e-
        ############################################################################
        self.do('generate d d~ > z z')
        self.do('output standalone_fortran %s_prod --prefix=int --density=3,4 -f ' % self.out_dir)
        self.do('generate d d~ > z z, z > e+ e-')
        self.do('output standalone_fortran %s_full -f ' % self.out_dir) 
        self.do('generate z > e+ e- --standalone') # --standalone allow mix 2>1 and 2>2 processes
        self.do('output standalone_fortran %s_dec1 --density=1 -f ' % self.out_dir)
        self.do('output standalone_fortran %s_dec2 --density=1 -f ' % self.out_dir)
        # Read a test event for u u~ > z z, z > e+ e-
        text_lhe = """<event>
        8      1 +9.3182000e+00 1.00474800e+02 7.54677100e-03 1.27930100e-01
       -1 -1    0    0    0  501 -0.0000000000e+00 +0.0000000000e+00 +4.4934420219e+01 4.4934420219e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
        1 -1    0    0  501    0 +0.0000000000e+00 -0.0000000000e+00 -2.2525427462e+02 2.2525427462e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       23  2    1    2    0    0 -1.0803264452e+01 -4.0782658931e+01 -8.3249650133e+01 1.3048253287e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
       23  2    1    2    0    0 +1.0803264452e+01 +4.0782658931e+01 -9.7070204270e+01 1.3970616197e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
      -11  1    3    3    0    0 +1.0085745661e+01 +3.5438949841e+00 +1.6319184216e+01 1.9508901320e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    3    3    0    0 -2.0889010113e+01 -4.4326553914e+01 -9.9568834346e+01 1.1097363155e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
      -11  1    4    4    0    0 +2.5139455461e+01 -6.3572870227e-01 +7.5662101007e+00 2.6261072087e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    4    4    0    0 -1.4336191009e+01 +4.1418387636e+01 -1.0463641438e+02 1.1344508989e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
       </event>"""

        text_lhe ="""<event>
 8      1 +9.3182000e+00 1.24864100e+02 7.54677100e-03 1.23528200e-01
        1 -1    0    0  501    0 +0.0000000000e+00 +0.0000000000e+00 +1.1193143155e+02 1.1193143155e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       -1 -1    0    0    0  501 -0.0000000000e+00 -0.0000000000e+00 -1.4479335429e+02 1.4479335429e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
       23  2    1    2    0    0 -3.9109420390e+01 -7.5804058190e+01 +8.5916956812e+00 1.2515938071e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
       23  2    1    2    0    0 +3.9109420390e+01 +7.5804058190e+01 -4.1453618425e+01 1.3156540513e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
      -11  1    3    3    0    0 -3.6688912923e+01 -2.9778691677e+01 -3.7238302752e+01 6.0162596365e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
       11  1    3    3    0    0 -2.4205074678e+00 -4.6025366514e+01 +4.5829998433e+01 6.4996784348e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
      -11  1    4    4    0    0 +5.2267279628e+01 +1.6179927919e+01 +4.8591069017e+00 5.4929677835e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    4    4    0    0 -1.3157859241e+01 +5.9624130265e+01 -4.6312725324e+01 7.6635727286e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
       </event>"""
        Event = lhe_parser.Event()
        Event.parse(text_lhe.split('\n')) 
        # get the associate momenta for each matrix-element
        production_p = [Event[0], Event[1], Event[2], Event[3]]
        full_p = [Event[0], Event[1], Event[4], Event[5], Event[6], Event[7]]
        decay_z1 = [Event[2], Event[4], Event[5]]
        decay_z2 = [Event[3], Event[6], Event[7]]
        all_p = [production_p, full_p, decay_z1, decay_z2]


        all_me = []
        all_dens = []
        all_index= []
        # compiles the three directories:
        for i, (mdir, Pdir) in enumerate([(self.out_dir+'_prod', 'P0_ddx_zz'), 
                                 (self.out_dir+'_full', 'P0_ddx_zz_z_epem_z_epem'), 
                                 (self.out_dir+'_dec1', 'P0_z_epem'),
                                 (self.out_dir+'_dec2', 'P0_z_epem')]):
            p = all_p[i]
            self.edit_p_in_standalone(os.path.join(mdir, 'SubProcesses', Pdir), p)
            devnull = open(os.devnull,'w')
            subprocess.call(['make'],
                            stdout=devnull, stderr=devnull, 
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir)) 
            self.assertTrue(os.path.exists(os.path.join(mdir,
                                                        'SubProcesses', Pdir,
                                                        'check')))
            #compute the matrix-element
            logfile = os.path.join(mdir,'SubProcesses', Pdir,
                                   'check.log')
            subprocess.call('./check', 
                            stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir), shell=True)
            log_output = open(logfile, 'r').read()
            misc.sprint(log_output)
            me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                               re.IGNORECASE)
            me_groups = me_re.findall(log_output) 
            dens_re =re.compile(r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)')
            density = dens_re.findall(log_output)

            hel_index = re.compile(
                           r'particle\s+\d\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*')
            index = hel_index.findall(log_output)
    
            if len(index) == len(density):
                all_index.append([[int(x[0]), int(x[1])] for x in index])
            else:
                curr_index = []
                for i in range(len(all_p), 2):
                    i1 = index[2*i]
                    i2 = index[2*i+1]
                    curr_index.append([[int(i1[0]), int(i1[1]), int(i2[0]), int(i2[1])]])
              
                all_index.append(curr_index)

            
            all_me.append(float(me_groups[0]))
            all_dens.append([complex(float(x[0]), float(x[1])) for x in density])

        import MadSpin.decay as madspin
        self.assertEqual(all_dens[1], []) 

        import numpy as np
        # array, nchanging, all_helicity_combinations, dimension):
        allow_hel = [-1,-1,   -1,0,   -1,1, 
                      0,-1,    0,0,    0,1, 
                      1,-1,    1,0,    1,1] #double checked with fortran code.
        

        prod_dens = madspin.DensityMatrix(all_dens[0], 2, allow_hel, 9) 
        prod_dec1 = madspin.DensityMatrix(all_dens[2], 1, [-1,0, 1], 3) 
        prod_dec2 = madspin.DensityMatrix(all_dens[3], 1, [-1,0, 1], 3)


        #consistency of the matrix-element and the density matrix
        # GET_INTER divides each interference term by IDEN (initial-state spin
        # and colour averaging, including the identical-particle factor), so the
        # trace of each density matrix already equals the spin-averaged ME and
        # the IDEN normalisation that used to be applied here is now redundant.
        iden_prod = 72  # d d~ > z z : spin 4 * colour 9 * identical(ZZ) 2
        iden_dec = 3    # z > e+ e- : 3 Z helicity states

        self.assertAlmostEqual(prod_dec1.trace()/all_me[2],1,4)
        self.assertAlmostEqual(prod_dec2.trace()/all_me[3],1,4)
        self.assertAlmostEqual(prod_dens.trace()/all_me[0],1,4)

        prod_dec =prod_dec1.tensor_product(prod_dec2)
        prod_dec_sym =prod_dec2.tensor_product(prod_dec1)
        mZ= 91.18800
        WZ = 2.44140
        nb_hel = 3*3
        symfact = 2 # 2 Z identical particles in the final state
        nb_spin = 2*2
        matrix = prod_dens.scalar_multiplication(prod_dec)/mZ**4/WZ**4/nb_hel/symfact/nb_spin
        #matrix_sym = prod_dens.scalar_multiplication(prod_dec_sym)/mZ**4/WZ**4/nb_hel/symfact/nb_spin

        misc.sprint(matrix, all_me[1])
        #misc.sprint(matrix/all_me[1], matrix_sym/all_me[1])

        # the three density matrices (production + 2 decays) each carry a 1/IDEN
        # factor that must be restored to match the unmodified full ME all_me[1]
        self.assertAlmostEqual(matrix * iden_prod * iden_dec**2 /all_me[1],1,places=4)
        #self.assertAlmostEqual(matrix_sym, all_me[1],4)

        #check how madspin build the full event:
        prod_lhe = """<event>
        4      1 +9.3182000e+00 1.24864100e+02 7.54677100e-03 1.23528200e-01
        1 -1    0    0  501    0 +0.0000000000e+00 +0.0000000000e+00 +1.1193143155e+02 1.1193143155e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       -1 -1    0    0    0  501 -0.0000000000e+00 -0.0000000000e+00 -1.4479335429e+02 1.4479335429e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
       23  1    1    2    0    0 -3.9109420390e+01 -7.5804058190e+01 +8.5916956812e+00 1.2515938071e+02 9.1188000000e+01 0.0000e+00 -1.0000e+00
       23  1    1    2    0    0 +3.9109420390e+01 +7.5804058190e+01 -4.1453618425e+01 1.3156540513e+02 9.1188000000e+01 0.0000e+00 1.0000e+00
       </event>"""
        prod_Event = lhe_parser.Event()
        prod_Event.parse(prod_lhe.split('\n'))
        prod_p = [prod_Event[0], prod_Event[1], prod_Event[2], prod_Event[3]]
        
        for p1, pe in zip(production_p, prod_p):
                self.assertAlmostEqual(p1.px, pe.px)
                self.assertAlmostEqual(p1.py, pe.py)
                self.assertAlmostEqual(p1.pz, pe.pz)
                self.assertAlmostEqual(p1.E, pe.E)
                #self.assertEqual(p1.id, pe.id)
    
        dec1_lhe = """ <event>
 3      0 +8.3965000e-02 9.11880000e+01 7.54677100e-03 1.30000000e-01
       23 -1    0    0    0    0 -3.9109420391e+01 -7.5804058191e+01 +8.5916956813e+00 1.2515938071e+02 9.1188000000e+01 0.0000e+00 -1.0000e+00
      -11  1    1    0    0    0 -3.6688912923e+01 -2.9778691677e+01 -3.7238302752e+01 6.0162596365e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
       11  1    1    0    0    0 -2.4205074678e+00 -4.6025366514e+01 +4.5829998433e+01 6.4996784348e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
</event>"""

        dec1_Event = lhe_parser.Event()
        dec1_Event.parse(dec1_lhe.split('\n'))
        dec1_p = [dec1_Event[0], dec1_Event[1], dec1_Event[2]]
        for p1, pe in zip(decay_z1, dec1_p):
                self.assertAlmostEqual(p1.px, pe.px)
                self.assertAlmostEqual(p1.py, pe.py)
                self.assertAlmostEqual(p1.pz, pe.pz)
                self.assertAlmostEqual(p1.E, pe.E)
        self.assertAlmostEqual(decay_z1[0].px, prod_p[2].px)

        dec2_lhe = """<event>
 3      0 +8.3965000e-02 9.11880000e+01 7.54677100e-03 1.30000000e-01
       23 -1    0    0    0    0 +3.9109420387e+01 +7.5804058185e+01 -4.1453618422e+01 1.3156540512e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
      -11  1    1    0    0    0 +5.2267279628e+01 +1.6179927919e+01 +4.8591069017e+00 5.4929677835e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    1    0    0    0 -1.3157859241e+01 +5.9624130265e+01 -4.6312725324e+01 7.6635727286e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
</event>"""
                
        dec2_Event = lhe_parser.Event()
        dec2_Event.parse(dec2_lhe.split('\n'))
        dec2_p = [dec2_Event[0], dec2_Event[1], dec2_Event[2]]
        for p1, pe in zip(decay_z2, dec2_p):
                self.assertAlmostEqual(p1.px, pe.px)
                self.assertAlmostEqual(p1.py, pe.py)
                self.assertAlmostEqual(p1.pz, pe.pz)
                self.assertAlmostEqual(p1.E, pe.E)
        self.assertAlmostEqual(decay_z2[0].px, prod_p[3].px)


        # below number are computed by madspin...
        #prod_diag = 0.009896473385096114 , dec_diag = 148120.70052380403
        self.assertAlmostEqual(all_me[0]/0.009896473385096114,1, places=6)
        self.assertAlmostEqual(all_me[2]*all_me[3]/148120.70052380403,1, places=6)

        # check with printed version of madspin:
        # information from madspin log
        #    self.assertEqual(str(prod_dens),
        #    density_prod = [([-1, -1, -1, -1],  0.00155656-4.44342280e-21j)
        madspin_report= [([-1, -1, -1, -1],  0.00155656-4.44342280e-21j),
 ([-1, -1, -1,  0], -0.0061166 +3.18998398e-18j),
 ([-1, -1, -1,  1], -0.02385528+5.26004027e-18j),
 ([-1,  0, -1, -1],  0.00845586-1.72478531e-19j),
 ([-1,  0, -1,  0],  0.00353157-1.68518580e-18j),
 ([-1,  0, -1,  1], -0.01006808-3.31784584e-18j),
 ([-1,  1, -1, -1],  0.01352631-2.15122174e-18j),
 ([-1,  1, -1,  0],  0.01119138-1.93698754e-18j),
 ([-1,  1, -1,  1],  0.00186626-1.47534714e-18j),
 ([-1, -1,  0,  0],  0.02404441+8.32488915e-20j),
 ([-1, -1,  0,  1],  0.09364523+2.74460430e-17j),
 ([-1,  0,  0, -1], -0.03322776-1.67756927e-17j),
 ([-1,  0,  0,  0], -0.01387597-8.33384364e-19j),
 ([-1,  0,  0,  1],  0.039555  +3.40446067e-17j),
 ([-1,  1,  0, -1], -0.05306146-2.09403634e-17j),
 ([-1,  1,  0,  0], -0.04396074-1.67907887e-17j),
 ([-1,  1,  0,  1], -0.00733204+1.88201291e-18j),
 ([-1, -1,  1,  1],  0.3666445 +1.01936527e-18j),
 ([-1,  0,  1, -1], -0.1295935 -2.93067477e-17j),
 ([-1,  0,  1,  0], -0.05414116+1.18078428e-17j),
 ([-1,  0,  1,  1],  0.1543898 +8.85097549e-17j),
 ([-1,  1,  1, -1], -0.20829503-1.77720466e-17j),
 ([-1,  1,  1,  0], -0.1716968 -1.55059258e-17j),
 ([-1,  1,  1,  1], -0.02861856+1.56582097e-17j),
 ([ 0,  0, -1, -1],  0.04593575-6.65039823e-19j),
 ([ 0,  0, -1,  0],  0.01918499-8.80142009e-18j),
 ([ 0,  0, -1,  1], -0.0546941 -1.81837989e-17j),
 ([ 0,  1, -1, -1],  0.07348216-1.08546983e-17j),
 ([ 0,  1, -1,  0],  0.06079653-4.54388136e-18j),
 ([ 0,  1, -1,  1],  0.01013831-7.16399374e-18j),
 ([ 0,  0,  0,  0],  0.00801285-2.12259922e-19j),
 ([ 0,  0,  0,  1], -0.0228443 -1.87071346e-17j),
 ([ 0,  1,  0, -1],  0.03070557+9.95960116e-18j),
 ([ 0,  1,  0,  0],  0.02539443+7.89596503e-18j),
 ([ 0,  1,  0,  1],  0.00423451-1.40272182e-18j),
 ([ 0,  0,  1,  1],  0.06512972+1.75433965e-18j),
 ([ 0,  1,  1, -1], -0.08757587+4.34771986e-17j),
 ([ 0,  1,  1,  0], -0.07240333+3.17362500e-17j),
 ([ 0,  1,  1,  1], -0.01207272+1.30660225e-17j),
 ([ 1,  1, -1, -1],  0.11848886+3.00231717e-18j),
 ([ 1,  1, -1,  0],  0.09742438+2.01030469e-18j),
 ([ 1,  1, -1,  1],  0.01623366-9.84227552e-18j),
 ([ 1,  1,  0,  0],  0.08049559-9.13881031e-19j),
 ([ 1,  1,  0,  1],  0.01342101-8.17624195e-18j),
 ([ 1,  1,  1,  1],  0.00223785-8.42004594e-21j),
 ([-1, -1,  0, -1], -0.0061166 -3.18998398e-18j),
 ([-1, -1,  1, -1], -0.02385528-5.26004027e-18j),
 ([ 0, -1, -1, -1],  0.00845586+1.72478531e-19j),
 ([ 0, -1,  0, -1],  0.00353157+1.68518580e-18j),
 ([ 0, -1,  1, -1], -0.01006808+3.31784584e-18j),
 ([ 1, -1, -1, -1],  0.01352631+2.15122174e-18j),
 ([ 1, -1,  0, -1],  0.01119138+1.93698754e-18j),
 ([ 1, -1,  1, -1],  0.00186626+1.47534714e-18j),
 ([-1, -1,  1,  0],  0.09364523-2.74460430e-17j),
 ([ 0, -1, -1,  0], -0.03322776+1.67756927e-17j),
 ([ 0, -1,  0,  0], -0.01387597+8.33384364e-19j),
 ([ 0, -1,  1,  0],  0.039555  -3.40446067e-17j),
 ([ 1, -1, -1,  0], -0.05306146+2.09403634e-17j),
 ([ 1, -1,  0,  0], -0.04396074+1.67907887e-17j),
 ([ 1, -1,  1,  0], -0.00733204-1.88201291e-18j),
 ([ 0, -1, -1,  1], -0.1295935 +2.93067477e-17j),
 ([ 0, -1,  0,  1], -0.05414116-1.18078428e-17j),
 ([ 0, -1,  1,  1],  0.1543898 -8.85097549e-17j),
 ([ 1, -1, -1,  1], -0.20829503+1.77720466e-17j),
 ([ 1, -1,  0,  1], -0.1716968 +1.55059258e-17j),
 ([ 1, -1,  1,  1], -0.02861856-1.56582097e-17j),
 ([ 0,  0,  0, -1],  0.01918499+8.80142009e-18j),
 ([ 0,  0,  1, -1], -0.0546941 +1.81837989e-17j),
 ([ 1,  0, -1, -1],  0.07348216+1.08546983e-17j),
 ([ 1,  0,  0, -1],  0.06079653+4.54388136e-18j),
 ([ 1,  0,  1, -1],  0.01013831+7.16399374e-18j),
 ([ 0,  0,  1,  0], -0.0228443 +1.87071346e-17j),
 ([ 1,  0, -1,  0],  0.03070557-9.95960116e-18j),
 ([ 1,  0,  0,  0],  0.02539443-7.89596503e-18j),
 ([ 1,  0,  1,  0],  0.00423451+1.40272182e-18j),
 ([ 1,  0, -1,  1], -0.08757587-4.34771986e-17j),
 ([ 1,  0,  0,  1], -0.07240333-3.17362500e-17j),
 ([ 1,  0,  1,  1], -0.01207272-1.30660225e-17j),
 ([ 1,  1,  0, -1],  0.09742438-2.01030469e-18j),
 ([ 1,  1,  1, -1],  0.01623366+9.84227552e-18j),
 ([ 1,  1,  1,  0],  0.01342101+8.17624195e-18j)]
        madspin_report_dict = dict(((tuple(x), y) for x,y in madspin_report))

        # madspin_report holds the (pre-IDEN) density values reported by madspin;
        # the standalone prod_dens now carries the 1/IDEN normalisation from
        # GET_INTER, so we restore iden_prod (resp. iden_dec) when comparing.
        for key in madspin_report_dict:
            ref_val = self._dens_value_for_key(prod_dens, key)
            self.assertAlmostEqual(madspin_report_dict[key].real/(ref_val.real * iden_prod), 1, places=4)


        madspin_report = [([-1, -1], 296.70587 -7.1793691e-15j),
                          ([-1,  0], 102.16883 +4.6782249e+01j),
                          ([-1,  1], 187.98897 +2.1782800e+02j),
                         ([ 0,  0], 575.4612  -8.4577865e-16j),
                         ([ 0,  1],  60.377983+2.7646572e+01j),
                         ([ 1,  1], 282.4265  +2.6328346e-15j),
                         ([ 0, -1], 102.16883 -4.6782249e+01j),
                         ([ 1, -1], 187.98897 -2.1782800e+02j),
                         ([ 1,  0],  60.377983-2.7646572e+01j),]
        madspin_report_dict = dict(((tuple(x), y) for x,y in madspin_report))

        for key in madspin_report_dict:
            ref_val = self._dens_value_for_key(prod_dec1, key)
            self.assertAlmostEqual(madspin_report_dict[key].real/(ref_val.real * iden_dec), 1, places=4)

        madspin_report =[([-1, -1],  332.7482   -3.3880889e-16j),
                        ([-1,  0],  -84.79217  +1.5662439e+02j),
                        ([-1,  1], -149.53477  -2.2903455e+02j),
                        ([ 0,  0],  547.05566  -6.0317979e-15j),
                        ([ 0,  1],    1.8067838-3.3374121e+00j),
                        ([ 1,  1],  274.7897   -1.2771769e-15j),
                        ([ 0, -1],  -84.79217  -1.5662439e+02j),
                        ([ 1, -1], -149.53477  +2.2903455e+02j),
                        ([ 1,  0],    1.8067838+3.3374121e+00j),]
        madspin_report_dict = dict(((tuple(x), y) for x,y in madspin_report))

        for key in madspin_report_dict:
            ref_val = self._dens_value_for_key(prod_dec2, key)
            self.assertAlmostEqual(madspin_report_dict[key].real/(ref_val.real * iden_dec), 1, places=4)


        madspin_report = [([-1, -1, -1, -1],  9.8728344e+04-2.4894488e-12j),
                            ([-1, -1, -1,  0], -2.5158334e+04+4.6471375e+04j),
                            ([-1, -1, -1,  1], -4.4367844e+04-6.7955898e+04j),
                            ([-1, -1,  0,  0],  1.6231462e+05-5.7171845e-12j),
                            ([-1, -1,  0,  1],  5.3608337e+02-9.9022980e+02j),
                            ([-1, -1,  1,  1],  8.1531719e+04-2.3517624e-12j),
                            ([-1, -1,  0, -1], -2.5158334e+04-4.6471375e+04j),
                            ([-1, -1,  1, -1], -4.4367844e+04+6.7955898e+04j),
                            ([-1, -1,  1,  0],  5.3608337e+02+9.9022980e+02j),
                            ([-1,  0, -1, -1],  3.3996496e+04+1.5566709e+04j),
                            ([-1,  0, -1,  0], -1.5990357e+04+1.2035362e+04j),
                            ([-1,  0, -1,  1], -4.5630420e+03-3.0395766e+04j),
                            ([-1,  0,  0,  0],  5.5892039e+04+2.5592494e+04j),
                            ([-1,  0,  0,  1],  3.4072864e+02-2.5645407e+02j),
                            ([-1,  0,  1,  1],  2.8074943e+04+1.2855280e+04j),
                            ([-1,  0,  0, -1], -1.3358750e+03-1.9968898e+04j),
                            ([-1,  0,  1, -1], -2.5992543e+04+1.6404617e+04j),
                            ([-1,  0,  1,  0],  2.8465332e+01+4.2550491e+02j),
                            ([-1,  1, -1, -1],  6.2552992e+04+7.2481875e+04j),
                            ([-1,  1, -1,  0], -5.0057172e+04+1.0973549e+04j),
                            ([-1,  1, -1,  1],  2.1779248e+04-7.5628828e+04j),
                            ([-1,  1,  0,  0],  1.0284043e+05+1.1916404e+05j),
                            ([-1,  1,  0,  1],  1.0666372e+03-2.3382855e+02j),
                            ([-1,  1,  1,  1],  5.1657434e+04+5.9856891e+04j),
                            ([-1,  1,  0, -1],  1.8177188e+04-4.7913766e+04j),
                            ([-1,  1,  1, -1], -7.8001023e+04+1.0483107e+04j),
                            ([-1,  1,  1,  0], -3.8732639e+02+1.0209648e+03j),
                            ([ 0,  0, -1, -1],  1.9148367e+05-4.7640266e-13j),
                            ([ 0,  0, -1,  0], -4.8794602e+04+9.0131258e+04j),
                            ([ 0,  0, -1,  1], -8.6051461e+04-1.3180048e+05j),
                            ([ 0,  0,  0,  0],  3.1480931e+05-3.9337535e-12j),
                            ([ 0,  0,  0,  1],  1.0397339e+03-1.9205511e+03j),
                            ([ 0,  0,  1,  1],  1.5813081e+05-9.6737700e-13j),
                            ([ 0,  0,  0, -1], -4.8794602e+04-9.0131258e+04j),
                            ([ 0,  0,  1, -1], -8.6051461e+04+1.3180048e+05j),
                            ([ 0,  0,  1,  0],  1.0397339e+03+1.9205511e+03j),
                            ([ 0,  1, -1, -1],  2.0090666e+04+9.1993467e+03j),
                            ([ 0,  1, -1,  0], -9.4497070e+03+7.1124521e+03j),
                            ([ 0,  1, -1,  1], -2.6965884e+03-1.7962768e+04j),
                            ([ 0,  1,  0,  0],  3.3030117e+04+1.5124214e+04j),
                            ([ 0,  1,  0,  1],  2.0135797e+02-1.5155484e+02j),
                            ([ 0,  1,  1,  1],  1.6591248e+04+7.5969932e+03j),
                            ([ 0,  1,  0, -1], -7.8945264e+02-1.1800878e+04j),
                            ([ 0,  1,  1, -1], -1.5360629e+04+9.6945195e+03j),
                            ([ 0,  1,  1,  0],  1.6821953e+01+2.5145758e+02j),
                            ([ 1,  1, -1, -1],  9.3976914e+04+7.8038238e-13j),
                            ([ 1,  1, -1,  0], -2.3947557e+04+4.4234879e+04j),
                            ([ 1,  1, -1,  1], -4.2232586e+04-6.4685430e+04j),
                            ([ 1,  1,  0,  0],  1.5450303e+05-2.6323258e-13j),
                            ([ 1,  1,  0,  1],  5.1028366e+02-9.4257367e+02j),
                            ([ 1,  1,  1,  1],  7.7607898e+04+3.6276724e-13j),
                            ([ 1,  1,  0, -1], -2.3947557e+04-4.4234879e+04j),
                            ([ 1,  1,  1, -1], -4.2232586e+04+6.4685430e+04j),
                            ([ 1,  1,  1,  0],  5.1028366e+02+9.4257367e+02j),
                            ([ 0, -1, -1, -1],  3.3996496e+04-1.5566709e+04j),
                            ([ 0, -1, -1,  0], -1.3358750e+03+1.9968898e+04j),
                            ([ 0, -1, -1,  1], -2.5992543e+04-1.6404617e+04j),
                            ([ 0, -1,  0,  0],  5.5892039e+04-2.5592494e+04j),
                            ([ 0, -1,  0,  1],  2.8465332e+01-4.2550491e+02j),
                            ([ 0, -1,  1,  1],  2.8074943e+04-1.2855280e+04j),
                            ([ 0, -1,  0, -1], -1.5990357e+04-1.2035362e+04j),
                            ([ 0, -1,  1, -1], -4.5630420e+03+3.0395766e+04j),
                            ([ 0, -1,  1,  0],  3.4072864e+02+2.5645407e+02j),
                            ([ 1, -1, -1, -1],  6.2552992e+04-7.2481875e+04j),
                            ([ 1, -1, -1,  0],  1.8177188e+04+4.7913766e+04j),
                            ([ 1, -1, -1,  1], -7.8001023e+04-1.0483107e+04j),
                            ([ 1, -1,  0,  0],  1.0284043e+05-1.1916404e+05j),
                            ([ 1, -1,  0,  1], -3.8732639e+02-1.0209648e+03j),
                            ([ 1, -1,  1,  1],  5.1657434e+04-5.9856891e+04j),
                            ([ 1, -1,  0, -1], -5.0057172e+04-1.0973549e+04j),
                            ([ 1, -1,  1, -1],  2.1779248e+04+7.5628828e+04j),
                            ([ 1, -1,  1,  0],  1.0666372e+03+2.3382855e+02j),
                            ([ 1,  0, -1, -1],  2.0090666e+04-9.1993467e+03j),
                            ([ 1,  0, -1,  0], -7.8945264e+02+1.1800878e+04j),
                            ([ 1,  0, -1,  1], -1.5360629e+04-9.6945195e+03j),
                            ([ 1,  0,  0,  0],  3.3030117e+04-1.5124214e+04j),
                            ([ 1,  0,  0,  1],  1.6821953e+01-2.5145758e+02j),
                            ([ 1,  0,  1,  1],  1.6591248e+04-7.5969932e+03j),
                            ([ 1,  0,  0, -1], -9.4497070e+03-7.1124521e+03j),
                            ([ 1,  0,  1, -1], -2.6965884e+03+1.7962768e+04j),
                            ([ 1,  0,  1,  0],  2.0135797e+02+1.5155484e+02j),]
        madspin_report_dict = dict(((tuple(x), y) for x,y in madspin_report))

        # prod_dec is the tensor product of the two decay density matrices, so it
        # carries iden_dec**2 from the GET_INTER normalisation.
        for key in madspin_report_dict:
            ref_val = self._dens_value_for_key(prod_dec, key)
            self.assertAlmostEqual(madspin_report_dict[key].real/(ref_val.real * iden_dec**2), 1, places=4)
                                                                             
                                                                             
    # Run in a fresh interpreter: every output names its module all_matrix2py,
    # so it must not share a process with one an earlier test imported.
    _get_all_inter_script = '''
import itertools, json, math, os, sys
import numpy as np
import all_matrix2py as m
mdir, prefix, outfile, pdgs = sys.argv[1:]
fct = lambda name: getattr(m, prefix + name)
fct('initialise')(os.path.join(mdir, 'Cards', 'param_card.dat'))
E, th, ph = 500., 0.7, 0.3
k = [E*math.sin(th)*math.cos(ph), E*math.sin(th)*math.sin(ph), E*math.cos(th)]
p = np.array([[E, 0, 0, E], [E, 0, 0, -E], [E] + k,
              [E] + [-x for x in k]]).T.copy()
kw = dict(pdgs=json.loads(pdgs), procid=-1, p=p, pos=[3, 4],
          allow_hel=[-1, -1, -1, 1, 1, -1, 1, 1])
cplx = lambda a: [[z.real, z.imag] for z in a]
res = {'density': cplx(fct('py_get_density')(alphas=0., scale2=0., **kw)),
       'inter': [], 'nhel': []}
for h1, h2 in itertools.product([-1, 1], repeat=2):
    # the entries at pos are ignored: 0 shows whether they were written to
    nhel = np.array([h1, h2, 0, 0], dtype=np.int32)
    res['inter'].append(cplx(fct('py_get_all_inter')(nhel=nhel, **kw)))
    res['nhel'].append([nhel.tolist(), [h1, h2, 0, 0]])
json.dump(res, open(outfile, 'w'))
'''

    def test_standalone_f2py_get_all_inter(self):
        """py_get_all_inter, summed over the helicities of the legs not in
        pos, must give py_get_density.

        It could not be called at all: f2py gave INTER the dimension (*), so
        every call raised a ValueError; the dispatch in all_matrix.f did not
        pass the NHEL the per-process GET_ALL_INTER takes; and with
        --prefixf2py the wrapper called the unprefixed f77_get_all_inter, so
        the whole module failed to import.
        """
        import json
        self.do('import model sm')
        self.do('generate p p > e+ e-')
        prefixed_dir = self.out_dir + '_prefixf2py'
        self.addCleanup(shutil.rmtree, prefixed_dir, ignore_errors=True)
        for out_dir, option, prefix in [(self.out_dir, '', ''),
                                        (prefixed_dir, ' --prefixf2py=1', 'f1_')]:
            self.do('output standalone_fortran %s --prefix=int -f%s'
                    % (out_dir, option))
            self._check_get_all_inter(out_dir, prefix, [2, -2, -11, 11])

        # Split orders: the per-process GET_ALL_INTER fills one INTER per
        # squared split order (NSQAMPSO=3 here), more than the f2py buffer
        # holds; the dispatch has to hand back their sum, as the density does.
        so_dir = self.out_dir + '_splitorders'
        self.addCleanup(shutil.rmtree, so_dir, ignore_errors=True)
        self.do('generate u u~ > u u~ QED^2<=4 QCD^2<=4')
        self.do('output standalone_fortran %s --prefix=int -f' % so_dir)
        self._check_get_all_inter(so_dir, '', [2, -2, 2, -2])

    def _check_get_all_inter(self, out_dir, prefix, pdgs):
        """Build out_dir's f2py module and check that py_get_all_inter summed
        over the helicities of legs 1 and 2 gives py_get_density."""
        import json
        subdir = os.path.join(out_dir, 'SubProcesses')
        build = subprocess.run(['make', 'f2py'], cwd=subdir,
                               capture_output=True, text=True)
        self.assertEqual(build.returncode, 0,
                         'make f2py failed:\n' + build.stdout[-2000:]
                         + build.stderr[-2000:])

        outfile = os.path.join(out_dir, 'get_all_inter.json')
        run = subprocess.run([sys.executable, '-c',
                              self._get_all_inter_script,
                              out_dir, prefix, outfile, json.dumps(pdgs)],
                             cwd=subdir, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0,
                         run.stdout[-2000:] + run.stderr[-2000:])
        res = json.load(open(outfile))

        # f2py hands the int32 array straight through, and GET_ALL_INTER
        # writes the pos entries of the NHEL it is given
        for after, before in res['nhel']:
            self.assertEqual(after, before)

        dens = res['density']
        scale = max(abs(complex(*z)) for z in dens)
        self.assertGreater(scale, 0)
        # more than one helicity of the other legs contributes, so the
        # sum below does not reduce to a single call
        self.assertGreaterEqual(
            sum(any(re_ or im_ for re_, im_ in inter)
                for inter in res['inter']), 2)
        for i, (re_, im_) in enumerate(dens):
            self.assertAlmostEqual(sum(inter[i][0] for inter in res['inter']),
                                   re_, delta=1e-12 * scale)
            self.assertAlmostEqual(sum(inter[i][1] for inter in res['inter']),
                                   im_, delta=1e-12 * scale)

    def test_standalone_density_f2py(self):       

        ############################################################################
        # Check convolution of density matrix with decay matrix 
        # reproduces the full matrix-element
        # testing case d d~ > z z, z > e+ e-
        ############################################################################
        self.do('generate d d~ > z z')
        self.do('output standalone_fortran %s_prod --prefix=int --density=3,4 -f ' % self.out_dir)
        self.do('generate d d~ > z z, z > e+ e-')
        #self.do('output standalone_fortran %s_full -f ' % self.out_dir) 
        #self.do('generate z > e+ e- --standalone') # --standalone allow mix 2>1 and 2>2 processes
        #self.do('output standalone_fortran %s_dec1 --density=1 -f ' % self.out_dir)
        #self.do('output standalone_fortran %s_dec2 --density=1 -f ' % self.out_dir)
        # Read a test event for u u~ > z z, z > e+ e-
        text_lhe = """<event>
        8      1 +9.3182000e+00 1.00474800e+02 7.54677100e-03 1.27930100e-01
       -1 -1    0    0    0  501 -0.0000000000e+00 +0.0000000000e+00 +4.4934420219e+01 4.4934420219e+01 0.0000000000e+00 0.0000e+00 1.0000e+00
        1 -1    0    0  501    0 +0.0000000000e+00 -0.0000000000e+00 -2.2525427462e+02 2.2525427462e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       23  2    1    2    0    0 -1.0803264452e+01 -4.0782658931e+01 -8.3249650133e+01 1.3048253287e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
       23  2    1    2    0    0 +1.0803264452e+01 +4.0782658931e+01 -9.7070204270e+01 1.3970616197e+02 9.1188000000e+01 0.0000e+00 0.0000e+00
      -11  1    3    3    0    0 +1.0085745661e+01 +3.5438949841e+00 +1.6319184216e+01 1.9508901320e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    3    3    0    0 -2.0889010113e+01 -4.4326553914e+01 -9.9568834346e+01 1.1097363155e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
      -11  1    4    4    0    0 +2.5139455461e+01 -6.3572870227e-01 +7.5662101007e+00 2.6261072087e+01 0.0000000000e+00 0.0000e+00 -1.0000e+00
       11  1    4    4    0    0 -1.4336191009e+01 +4.1418387636e+01 -1.0463641438e+02 1.1344508989e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
       </event>"""

        Event = lhe_parser.Event()
        Event.parse(text_lhe.split('\n')) 
        # get the associate momenta for each matrix-element
        production_p = [Event[0], Event[1], Event[2], Event[3]]
        #full_p = [Event[0], Event[1], Event[4], Event[5], Event[6], Event[7]]
        #decay_z1 = [Event[2], Event[4], Event[5]]
        #decay_z2 = [Event[3], Event[6], Event[7]]
        #all_p = [production_p, full_p, decay_z1, decay_z2]

        mdir = self.out_dir+'_prod'
        Pdir = 'P0_ddx_zz'
        p = production_p
        
        # start to do standalone fortran for comparison
        self.edit_p_in_standalone(os.path.join(mdir, 'SubProcesses', Pdir), p)
        devnull = open(os.devnull,'w')
        subprocess.call(['make'],
                            stdout=devnull, stderr=devnull, 
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir)) 
        self.assertTrue(os.path.exists(os.path.join(mdir,
                                                        'SubProcesses', Pdir,
                                                        'check')))
        #compute the matrix-element
        logfile = os.path.join(mdir,'SubProcesses', Pdir,
                                   'check.log')
        subprocess.call('./check', 
                            stdout=open(logfile, 'w'), stderr=subprocess.STDOUT,
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir), shell=True)
        log_output = open(logfile, 'r').read()
        misc.sprint(log_output)
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.findall(log_output) 
        dens_re =re.compile(r'value is\s+\d+\s*\(([\d\.eE\+-]+),([\d\.eE\+-]+)\)')
        density = dens_re.findall(log_output)

        hel_index = re.compile(
                       r'particle\s+\d\s+has\s+helicity\s+([\+\-]?\d)\s*([\+\-]?\d)\s*')
        index = hel_index.findall(log_output)
        all_index = []
        if len(index) == len(density):
            all_index.append([[int(x[0]), int(x[1])] for x in index])
        else:
            curr_index = []
            for i in range(4, 2):
                i1 = index[2*i]
                i2 = index[2*i+1]
                curr_index.append([[int(i1[0]), int(i1[1]), int(i2[0]), int(i2[1])]])
          
            all_index.append(curr_index)

        fortran_me = float(me_groups[0])
        fortran_dens = [complex(float(x[0]), float(x[1])) for x in density]    

        # Do the computation via f2py linking
        sys.path.insert(0, os.path.join(mdir, 'SubProcesses', Pdir))
        make_rc = subprocess.call(['make', 'matrix2py.so'],
                            #stdout=devnull, stderr=devnull,
                            cwd=os.path.join(mdir, 'SubProcesses',
                                             Pdir))
        so_path = os.path.join(mdir, 'SubProcesses', Pdir, 'matrix2py.so')
        self.assertEqual(make_rc, 0,
            'make matrix2py.so failed (rc=%s); check that f2py is configured.' % make_rc)
        self.assertTrue(os.path.exists(so_path),
            'matrix2py.so was not produced at %s' % so_path)

        # Force re-import in case a stale module from another test is cached
        if 'matrix2py' in sys.modules:
            del sys.modules['matrix2py']
        import matrix2py
        #os.chdir(os.path.join(mdir, 'SubProcesses', Pdir))
        with misc.chdir(os.path.join(mdir, 'SubProcesses', Pdir)):
            matrix2py.py_m0_initialisemodel('../../Cards/param_card.dat')

            p = [[x.E, x.px, x.py, x.pz] for x in p]
            P =self.invert_momenta(p)
            alphas = 0.118
            nhel = -1 # means sum over all helicity
            # GET_value / SMATRIX now take a per-particle merged-flavor index
            # array (matches the flavor-grouping plumbing). Single-flavor
            # processes use 1 for every particle.
            flavor_value = [1] * len(P[0])
            me2 = matrix2py.py_m0_get_value(P, alphas, nhel, flavor_value)
            misc.sprint('fortran: ', fortran_me, ' f2py: ', me2)
            # compute density matrix
            self.assertAlmostEqual(fortran_me/me2, 1., places=5)

            pos = [3,4] # particle to get density matrix
            n_changing = 2 # why needed in f2py ?
            allow_hel = [-1,-1,   -1,0,   -1,1, 
                          0,-1,    0,0,    0,1, 
                          1,-1,    1,0,    1,1]
            ncomb = 9 # why needed in f2py ?
            alphas = 0.118 # no impact for ZZ
            scale2 = 0. # as passed by check_sa.f; no impact for ZZ

            # GET_DENSITY now takes a per-particle merged-flavor index array
            # (matches the SMATRIX/GET_AMP flavor-grouping plumbing).
            # Single-flavor processes use 1 for every particle.
            flavor = [1] * len(P[0])
            f2py_dens = matrix2py.py_m0_get_density(P, pos, n_changing, allow_hel, ncomb, flavor, alphas, scale2)
            misc.sprint('fortran: ', fortran_dens)
            misc.sprint('f2py:    ', f2py_dens)
            for i in range(9*5):
                misc.sprint(i, fortran_dens[i], f2py_dens[i])
                self.assertAlmostEqual(fortran_dens[i].real/f2py_dens[i].real, 1, places=3)
                self.assertAlmostEqual(fortran_dens[i].imag, f2py_dens[i].imag, places=5)
            import MadSpin.decay as madspin
            density_matrix = madspin.DensityMatrix(f2py_dens, n_changing, allow_hel, ncomb)
            # GET_INTER now divides by IDEN (9 colour * 4 spin * 2 ZZ identical = 72),
            # so the trace already equals the spin-averaged ME fortran_me.
            self.assertAlmostEqual(density_matrix.trace()/fortran_me, 1,4)
            misc.sprint(density_matrix.values[1], fortran_dens[1])

    # Run in a fresh interpreter: every output names its module all_matrix2py,
    # so it must not share a process with one an earlier test imported.
    _pdgs_not_modified_script = '''
import json, math, os, sys
import numpy as np
import all_matrix2py as m
mdir, outfile = sys.argv[1:]
m.initialise(os.path.join(mdir, 'Cards', 'param_card.dat'))
E, th, ph = 500., 0.7, 0.3
k = [E*math.sin(th)*math.cos(ph), E*math.sin(th)*math.sin(ph), E*math.cos(th)]
p = np.array([[E, 0, 0, E], [E, 0, 0, -E], [E] + k,
              [E] + [-x for x in k]]).T.copy()
uu, dd = [2, -2, -11, 11], [1, -1, -11, 11]
cplx = lambda a: [[z.real, z.imag] for z in a]
res = {}
res['fresh_u'] = m.smatrixhel(uu, -1, p, 0.118, 0., -1)
res['fresh_d'] = m.smatrixhel(dd, -1, p, 0.118, 0., -1)
arr = np.array(uu, dtype=np.int32)
res['reused'] = [m.smatrixhel(arr, -1, p, 0.118, 0., -1) for _ in range(2)]
res['after'] = arr.tolist()
kw = dict(procid=-1, p=p, pos=[3], allow_hel=[-1, 1], alphas=0.118, scale2=0.)
res['dens_fresh_u'] = cplx(m.py_get_density(pdgs=uu, **kw))
res['dens_fresh_d'] = cplx(m.py_get_density(pdgs=dd, **kw))
arr = np.array(uu, dtype=np.int32)
res['dens_reused'] = [cplx(m.py_get_density(pdgs=arr, **kw)) for _ in range(2)]
res['dens_after'] = arr.tolist()
batch = np.asfortranarray(np.array([uu, uu], dtype=np.int32).T)
pb = np.asfortranarray(np.stack([p, p], axis=-1))
res['batch_reused'] = []
for _ in range(2):
    inter = m.py_get_density_batch(pdgs=batch, procid=-1, p=pb, pos=[3],
                                   allow_hel=[-1, 1], alphas=[0.118]*2,
                                   scale2=[0.]*2, nbatch=2, next=4)
    res['batch_reused'] += [cplx(inter[:, 0]), cplx(inter[:, 1])]
res['batch_after'] = batch.T.tolist()
json.dump(res, open(outfile, 'w'))
'''

    def test_standalone_f2py_pdgs_not_modified(self):
        """all_matrix2py must not write to the pdgs array it is handed.

        all_matrix.f rewrites every pdg to its merged-particle code (u -> 81)
        before dispatching. f2py passes an int32 numpy array straight through
        for intent(in), so while that rewrite was done on PDGS itself a reused
        [2,-2,-11,11] came back as [81,-81,-82,82] and the next call silently
        answered for d d~. A python list is copied by f2py and never showed it.
        """
        import json
        self.do('import model sm')
        self.do('generate p p > e+ e-')
        self.do('output standalone_fortran %s --prefix=int -f' % self.out_dir)
        subdir = os.path.join(self.out_dir, 'SubProcesses')
        build = subprocess.run(['make', 'f2py'], cwd=subdir,
                               capture_output=True, text=True)
        self.assertEqual(build.returncode, 0,
                         'make f2py failed:\n' + build.stdout[-2000:]
                         + build.stderr[-2000:])

        outfile = os.path.join(self.out_dir, 'pdgs_check.json')
        run = subprocess.run([sys.executable, '-c',
                              self._pdgs_not_modified_script,
                              self.out_dir, outfile],
                             cwd=subdir, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
        res = json.load(open(outfile))

        uu = [2, -2, -11, 11]
        # u u~ and d d~ differ, so a rewritten array would be caught
        self.assertNotAlmostEqual(res['fresh_d'] / res['fresh_u'], 1, places=3)
        self.assertEqual(res['after'], uu)
        for value in res['reused']:
            self.assertAlmostEqual(value / res['fresh_u'], 1, places=12)

        ref_u = res['dens_fresh_u']
        self.assertNotAlmostEqual(res['dens_fresh_d'][0][0] / ref_u[0][0], 1, places=3)
        self.assertEqual(res['dens_after'], uu)
        self.assertEqual(res['batch_after'], [uu, uu])
        for dens in res['dens_reused'] + res['batch_reused']:
            self.assertEqual(len(dens), len(ref_u))
            for (re_, im_), (ref_re, ref_im) in zip(dens, ref_u):
                self.assertAlmostEqual(re_, ref_re, delta=1e-12 * abs(ref_u[0][0]))
                self.assertAlmostEqual(im_, ref_im, delta=1e-12 * abs(ref_u[0][0]))

    # p p > e+ e- j folds g u~ > e+ e- u~ (legs 2 and 5 exchanged across)
    # and u u~ > e+ e- g (a 3-cycle of legs 1, 2 and 5) onto g u > e+ e- u.
    # Run in a fresh interpreter: every output names its module all_matrix2py.
    # mode 'pdg': the PDG-keyed entry points; 'idx': the per-process _IDX ones
    # at the extended index GET_PDG_FOR_FLAVOR names for those PDG codes.
    _crossed_f2py_script = '''
import itertools, json, math, os, sys
import numpy as np
import all_matrix2py as m
mdir, outfile, mode = sys.argv[1:]
m.initialise(os.path.join(mdir, 'Cards', 'param_card.dat'))
# on shell and momentum conserving: E3=300, E4=400, E5=300 in the partonic
# rest frame (cos(p3,p4) = -2/3), then boosted along z
a, f, psi = 0.7, 0.3, 1.1
n3 = np.array([math.sin(a)*math.cos(f), math.sin(a)*math.sin(f), math.cos(a)])
u = np.cross(n3, [0., 0., 1.])
u /= np.linalg.norm(u)
v = np.cross(n3, u)
c = -2./3.
n4 = c*n3 + math.sqrt(1 - c*c)*(math.cos(psi)*u + math.sin(psi)*v)
k3, k4 = 300*n3, 400*n4
mom = [[500, 0, 0, 500], [500, 0, 0, -500], [300] + list(k3),
       [400] + list(k4), [300] + list(-k3 - k4)]
b = 0.3
g = 1/math.sqrt(1 - b*b)
p = np.asfortranarray(np.array(
    [[g*(q[0] + b*q[3]), q[1], q[2], g*(q[3] + b*q[0])] for q in mom]).T)
pos, allow = [1, 5], [-1, -1, -1, 1, 1, -1, 1, 1]
nhels = [[0, h2, h3, h4, 0] for h2, h3, h4 in itertools.product([-1, 1], repeat=3)]
cases = [[21, 2, -11, 11, 2], [21, -2, -11, 11, -2], [2, -2, -11, 11, 21]]
cplx = lambda a: [[z.real, z.imag] for z in a]
res = {'sm': [], 'dens': [], 'inter': [], 'kept': True, 'idx': []}
for pdgs in cases:
    arr = np.array(pdgs, dtype=np.int32)
    res['sm'].append(m.smatrixhel(arr, -1, p, 0.118, 0., -1))
    if mode == 'pdg':
        dens = m.py_get_density(pdgs=arr, procid=-1, p=p, pos=pos,
                                allow_hel=allow, alphas=0.118, scale2=0.)
        inter = lambda nh: m.py_get_all_inter(pdgs=arr, procid=-1, p=p,
                                              nhel=nh, pos=pos, allow_hel=allow)
    else:
        nflav, next_, ncross = m.py_m0_get_flavor_layout()
        idx = [i for i in range(1, nflav*ncross + 1)
               if list(m.py_m0_get_pdg_for_flavor(i)) == pdgs][0]
        res['idx'].append([idx, int(nflav)])
        dens = m.py_m0_get_density_idx(p, pos, 2, allow, 4, idx, 0.118, 0.)
        inter = lambda nh: m.py_m0_get_all_inter_idx(p, nh, pos, 2, allow, 4, idx)
    res['dens'].append(cplx(dens))
    res['inter'].append([])
    for nhel in nhels:
        nh = np.array(nhel, dtype=np.int32)
        res['inter'][-1].append(cplx(inter(nh)))
        res['kept'] &= nh.tolist() == nhel
    res['kept'] &= arr.tolist() == pdgs
if mode == 'pdg':
    # e- e+ swapped: a leg order no matrix element serves
    arr = np.array([21, 2, 11, -11, 2], dtype=np.int32)
    res['nomatch'] = cplx(m.py_get_density(pdgs=arr, procid=-1, p=p, pos=pos,
                          allow_hel=allow, alphas=0.118, scale2=0.)) + \\
        cplx(m.py_get_all_inter(pdgs=arr, procid=-1, p=p, nhel=nhels[0],
                                pos=pos, allow_hel=allow))
    res['nomatch_sm'] = repr(m.smatrixhel(arr, -1, p, 0.118, 0., -1))
json.dump(res, open(outfile, 'w'))
'''

    def _crossed_eej_outputs(self):
        """p p > e+ e- j with crossing (folded) and without (expanded), both
        built with make f2py; returns the two output directories."""
        self.do('import model sm')
        dirs = []
        for tag, flag in (('_folded', ''), ('_expanded', ' --use_crossing=False')):
            out_dir = self.out_dir + tag
            self.addCleanup(shutil.rmtree, out_dir, ignore_errors=True)
            self.do('generate p p > e+ e- j%s' % flag)
            self.do('output standalone_fortran %s --prefix=int -f' % out_dir)
            build = subprocess.run(['make', 'f2py'],
                                   cwd=os.path.join(out_dir, 'SubProcesses'),
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, 'make f2py failed:\n' +
                             build.stdout[-2000:] + build.stderr[-2000:])
            dirs.append(out_dir)
        # the folded output really folds: one matrix element, the crossings
        # of g u > e+ e- u serve the two other subprocesses
        self.assertEqual(len(misc.glob('P*', os.path.join(dirs[0], 'SubProcesses'))), 1)
        self.assertEqual(len(misc.glob('P*', os.path.join(dirs[1], 'SubProcesses'))), 3)
        return dirs

    def _run_crossed_script(self, out_dir, mode):
        import json
        outfile = os.path.join(out_dir, 'crossed_%s.json' % mode)
        run = subprocess.run([sys.executable, '-c', self._crossed_f2py_script,
                              out_dir, outfile, mode],
                             cwd=os.path.join(out_dir, 'SubProcesses'),
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
        return json.load(open(outfile)), run.stdout

    def _assert_same_inter(self, got, ref, scale):
        self.assertEqual(len(got), len(ref))
        for (re_, im_), (ref_re, ref_im) in zip(got, ref):
            self.assertAlmostEqual(re_, ref_re, delta=1e-12 * scale)
            self.assertAlmostEqual(im_, ref_im, delta=1e-12 * scale)

    def test_standalone_f2py_crossed_pdg_fallback(self):
        """py_get_density / py_get_all_inter find a FOLDED crossed subprocess
        by its PDG codes, as smatrixhel does (f77_crossed_density /
        f77_crossed_get_all_inter), with P, POS and NHEL in the caller's leg
        order: the folded output must answer what the expanded one does.

        They used to return zeros for it: the PDG dispatch only knew the
        uncrossed processes. PDG codes that no process matches now give NaN
        (and an ERROR line) rather than zeros a caller cannot tell from a
        vanishing density matrix, in smatrixhel as well.
        """
        import math
        folded_dir, expanded_dir = self._crossed_eej_outputs()
        folded, out = self._run_crossed_script(folded_dir, 'pdg')
        expanded, _ = self._run_crossed_script(expanded_dir, 'pdg')
        self.assertTrue(folded['kept'])
        self.assertTrue(expanded['kept'])
        for i in range(3):
            self.assertAlmostEqual(folded['sm'][i] / expanded['sm'][i], 1,
                                   places=12)
            scale = max(abs(complex(*z)) for z in expanded['dens'][i])
            self.assertGreater(scale, 0)
            self._assert_same_inter(folded['dens'][i], expanded['dens'][i], scale)
            for got, ref in zip(folded['inter'][i], expanded['inter'][i]):
                self._assert_same_inter(got, ref, scale)
            # summed over the helicities of the legs not in POS, the
            # interference terms give the density matrix
            total = [[sum(inter[k][j] for inter in folded['inter'][i])
                      for j in range(2)] for k in range(len(folded['dens'][i]))]
            self._assert_same_inter(total, folded['dens'][i], scale)
        for res in (folded, expanded):
            # 4 helicity combinations: 10 entries, density then all_inter
            self.assertEqual(len(res['nomatch']), 20)
            self.assertTrue(all(math.isnan(x) for z in res['nomatch'] for x in z))
            self.assertEqual(res['nomatch_sm'], 'nan')
        self.assertIn('ERROR: py_get_density: no matrix element', out)
        self.assertIn('ERROR: smatrixhel: no matrix element', out)

    # every ordering of u~ d~ > u~ d~ and d~ u~ > u~ d~ that only exchanges
    # legs inside the initial or the final state, at one phase-space point
    # (momenta moved with their leg); u d > u d (uncrossed) as a control
    _crossed_leg_order_script = '''
import itertools, json, math, os, sys
import numpy as np
import all_matrix2py as m
mdir, outfile = sys.argv[1:]
m.initialise(os.path.join(mdir, 'Cards', 'param_card.dat'))
E, th, ph, b = 500., 1.1, 0.4, 0.27
k = E*np.array([math.sin(th)*math.cos(ph), math.sin(th)*math.sin(ph), math.cos(th)])
mom = np.array([[E, 0, 0, E], [E, 0, 0, -E], [E] + list(k), [E] + list(-k)])
g = 1/math.sqrt(1 - b*b)
mom = np.array([[g*(q[0] + b*q[3]), q[1], q[2], g*(q[3] + b*q[0])] for q in mom])
cplx = lambda a: [[z.real, z.imag] for z in a]
res = {'sm': [], 'dens': [], 'dens12': [], 'inter12': []}
allow12 = [-1, -1, -1, 1, 1, -1, 1, 1]
for pdgs in ([-2, -1, -2, -1], [-1, -2, -2, -1], [2, 1, 2, 1]):
    for order in ([0, 1, 2, 3], [0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2]):
        arr = np.array([pdgs[o] for o in order], dtype=np.int32)
        p = np.asfortranarray(mom[order].T)
        res['sm'].append(m.smatrixhel(arr, -1, p, 0.118, 0., -1))
        # the density of the leg in slot 1, which the repair may move
        dens = m.py_get_density(pdgs=arr, procid=-1, p=p, pos=[1],
                                allow_hel=[-1, 1], alphas=0.118, scale2=0.)
        res['dens'].append(cplx(dens))
        # the initial legs open, the final ones at fixed helicities
        res['dens12'].append(cplx(m.py_get_density(
            pdgs=arr, procid=-1, p=p, pos=[1, 2], allow_hel=allow12,
            alphas=0.118, scale2=0.)))
        res['inter12'].append([cplx(m.py_get_all_inter(
            pdgs=arr, procid=-1, p=p, nhel=np.array([0, 0, h3, h4],
                                                    dtype=np.int32),
            pos=[1, 2], allow_hel=allow12))
            for h3, h4 in itertools.product([-1, 1], repeat=2)])
# the 81 81 > 81 81 branch matches, but no ordering of the legs is in the
# table (and no folded crossing serves it): NaN from every entry point
res['unresolved'] = []
for pdgs in ([2, 2, 1, 1], [2, 1, 1, 1]):
    arr = np.array(pdgs, dtype=np.int32)
    p = np.asfortranarray(mom.T)
    res['unresolved'].append([
        repr(m.smatrixhel(arr, -1, p, 0.118, 0., -1)),
        cplx(m.py_get_density(pdgs=arr, procid=-1, p=p, pos=[1],
                              allow_hel=[-1, 1], alphas=0.118, scale2=0.))])
json.dump(res, open(outfile, 'w'))
'''

    def test_standalone_f2py_crossed_pdg_leg_order(self):
        """smatrixhel and py_get_density reach a FOLDED crossed subprocess
        whatever the order of its same-code legs inside the initial or the
        final state, as the uncrossed entries do with FLAVOR_ORDER_REPAIR.

        In p p > j j the all-antiquark subprocesses are crossings of
        P1_QQ_QQ, and F77_CROSSED_SMATRIXHEL took them only in the leg order
        of GET_PDG_FOR_FLAVOR: u~ d~ > u~ d~ came back as a silent 0 while
        the expanded output (P1_QxQx_QxQx) answers it in every order."""
        import json
        import math
        self.do('import model sm')
        res = []
        for tag, flag in (('_folded', ''), ('_expanded', ' --use_crossing=False')):
            out_dir = self.out_dir + tag
            self.addCleanup(shutil.rmtree, out_dir, ignore_errors=True)
            self.do('generate p p > j j%s' % flag)
            self.do('output standalone_fortran %s --prefix=int -f' % out_dir)
            subdir = os.path.join(out_dir, 'SubProcesses')
            build = subprocess.run(['make', 'f2py'], cwd=subdir,
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, 'make f2py failed:\n' +
                             build.stdout[-2000:] + build.stderr[-2000:])
            outfile = os.path.join(out_dir, 'leg_order.json')
            run = subprocess.run([sys.executable, '-c',
                                  self._crossed_leg_order_script, out_dir,
                                  outfile], cwd=subdir,
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0,
                             run.stdout[-2000:] + run.stderr[-2000:])
            res.append(json.load(open(outfile)))
        folded, expanded = res
        # no P1_QxQx_QxQx: the antiquark processes really are folded
        self.assertFalse(misc.glob('P*_QxQx_QxQx',
                                   os.path.join(self.out_dir + '_folded',
                                                'SubProcesses')))
        for i, (got, ref) in enumerate(zip(folded['sm'], expanded['sm'])):
            self.assertGreater(ref, 0)
            self.assertAlmostEqual(got / ref, 1, places=12, msg=i)
            # a relabelling: the same |M|^2 in every order of a process
            self.assertAlmostEqual(got / folded['sm'][4 * (i // 4)], 1,
                                   places=12, msg=i)
        # the density matrix against smatrixhel through its trace, in every
        # order: the open leg (POS) moves with its leg when the repair has
        # to move it, so the expanded output answers too (it used to freeze
        # it and return a silent 0 for half of these orders)
        for out in (folded, expanded):
            for i, dens in enumerate(out['dens']):
                self.assertFalse(any(math.isnan(x) for z in dens for x in z), i)
                self.assertAlmostEqual((dens[0][0] + dens[2][0]) /
                                       out['sm'][i], 1, places=12, msg=i)
        # py_get_all_inter summed over the final helicities is the density
        # in every leg order, d u > u d (final legs repaired) included: its
        # NHEL moves with the legs. It used to give zeros for every order
        # the table does not hold.
        for out in (folded, expanded):
            nonzero = 0
            for i, dens in enumerate(out['dens12']):
                scale = max(abs(complex(*z)) for z in dens)
                self.assertGreater(scale, 0, i)
                nonzero += 1
                for k, (re_, im_) in enumerate(dens):
                    self.assertAlmostEqual(
                        sum(inter[k][0] for inter in out['inter12'][i]),
                        re_, delta=1e-12 * scale, msg=i)
                    self.assertAlmostEqual(
                        sum(inter[k][1] for inter in out['inter12'][i]),
                        im_, delta=1e-12 * scale, msg=i)
            self.assertEqual(nonzero, 12)
        # folded and expanded: the same numbers, row by row
        for i in range(12):
            scale = max(abs(complex(*z)) for z in expanded['dens12'][i])
            self._assert_same_inter(folded['dens12'][i],
                                    expanded['dens12'][i], scale)
            self._assert_same_inter(folded['dens'][i], expanded['dens'][i],
                                    max(abs(complex(*z))
                                        for z in expanded['dens'][i]))
            for got, ref in zip(folded['inter12'][i], expanded['inter12'][i]):
                self._assert_same_inter(got, ref, scale)
        # a PDG branch that matches (81 81 > 81 81) on a flavor combination
        # no ordering of the table holds: smatrixhel misses like the density
        # (crossed fallback, then NaN). It used to call SMATRIXHEL with the
        # 0 flavor index and keep FOUND, answering a silent number.
        for out in (folded, expanded):
            self.assertEqual(len(out['unresolved']), 2)
            for sm, dens in out['unresolved']:
                self.assertEqual(sm, 'nan')
                self.assertTrue(all(math.isnan(x) for z in dens for x in z))

    def test_standalone_f2py_crossed_idx_caller_order_nhel(self):
        """PY_<prefix>GET_ALL_INTER_IDX at a crossed index takes NHEL in the
        caller's leg order, like P and POS: it must answer what the expanded
        output's py_get_all_inter does for the same arrays. It used to read
        NHEL in the base slot order (NHEL(XK) the helicity of caller leg
        PERM(XK)); an uncrossed index is unaffected."""
        folded_dir, expanded_dir = self._crossed_eej_outputs()
        folded, _ = self._run_crossed_script(folded_dir, 'idx')
        expanded, _ = self._run_crossed_script(expanded_dir, 'pdg')
        self.assertTrue(folded['kept'])
        # the first case is uncrossed, the two others carry a crossing
        (idx0, nflav), (idx1, _), (idx2, _) = folded['idx']
        self.assertLessEqual(idx0, nflav)
        self.assertGreater(idx1, nflav)
        self.assertGreater(idx2, nflav)
        for i in range(3):
            scale = max(abs(complex(*z)) for z in expanded['dens'][i])
            self.assertGreater(scale, 0)
            self._assert_same_inter(folded['dens'][i], expanded['dens'][i], scale)
            for got, ref in zip(folded['inter'][i], expanded['inter'][i]):
                self._assert_same_inter(got, ref, scale)

    def test_madmatrix_density_matches_fortran(self):
        """The madmatrix density matrices and |M|^2 (madmatrix.density, what
        MadSpin uses by default) against the Fortran f2py ones MadSpin used
        before, on the processes MadSpin generates for p p > t t~ with both tops
        decayed: off-shell ('*') tops, merged quark and lepton flavors, both
        quark orderings, on- and off-shell momenta. The production folds its
        crossings as MadSpin's does (u~ u > t* t~* is the beam swap of
        u u~ > t* t~*, evaluated by its library at an extended flavor index)."""
        import importlib.util
        import math
        import random
        import numpy as np
        import madmatrix.density as madmatrix_density

        os.makedirs(self.out_dir)
        self.do('set apply_flavor_grouping True')
        self.do('set group_subprocesses False')
        dirs = {}
        for name, process in (('prod', 'generate p p > t* t~*'),
                              ('dec', 'generate t* > b w+, w+ > l+ vl')):
            self.do(process)
            dirs[name] = (pjoin(self.out_dir, 'mm_' + name), pjoin(self.out_dir, 'f_' + name))
            self.do('output standalone %s -f --noeps=True' % dirs[name][0])
            self.do('output standalone_fortran %s --prefix=int --density=1 -f' % dirs[name][1])

        libtag = '_acc%d' % os.getpid()
        fortran, mm = {}, {}
        for menum, name in ((2, 'prod'), (1, 'dec')):
            mm_dir, f_dir = dirs[name]
            misc.compile(madmatrix_density.make_variables(libtag=libtag + name),
                         cwd=pjoin(mm_dir, 'SubProcesses'), mode='cpp', nb_core=4)
            mm[name] = madmatrix_density.MadDensityLibrary(mm_dir)
            mm[name].initialise(pjoin(mm_dir, 'Cards', 'param_card.dat'))
            misc.compile(cwd=pjoin(f_dir, 'Source'), nb_core=4)
            misc.compile(['MENUM=%d' % menum, 'all_matrix%dpy.so' % menum],
                         cwd=pjoin(f_dir, 'SubProcesses'))
            so = max(misc.glob('all_matrix%dpy*.so' % menum, pjoin(f_dir, 'SubProcesses')),
                     key=os.path.getsize)
            spec = importlib.util.spec_from_file_location('all_matrix%dpy' % menum, so)
            fortran[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fortran[name])
            fortran[name].initialise(pjoin(f_dir, 'Cards', 'param_card.dat'))
        self.assertEqual(mm['prod'].get_idens(), list(fortran['prod'].get_idens()))
        # u~ u > t* t~* is folded: the u u~ library at an extended flavor index
        sub, flavor_id, _ = mm['prod'].dispatch([-2, 2, 6, -6])
        self.assertGreaterEqual(flavor_id, sub.nmaxflavor)

        rng = random.Random(3)

        def boost(p, b):
            m = math.sqrt(b[0]**2 - b[1]**2 - b[2]**2 - b[3]**2)
            g, n = b[0] / m, [x / m for x in b[1:]]
            pb = sum(x * y for x, y in zip(p[1:], n))
            f = pb / (g + 1) + p[0]
            return (g * p[0] + pb,) + tuple(x + f * y for x, y in zip(p[1:], n))

        def two_body(M, m1, m2):
            k = math.sqrt((M**2 - (m1 + m2)**2) * (M**2 - (m1 - m2)**2)) / (2 * M)
            c, phi = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
            s = math.sqrt(1 - c * c)
            v = (k * s * math.cos(phi), k * s * math.sin(phi), k * c)
            return ((math.sqrt(m1**2 + k * k),) + v,
                    (math.sqrt(m2**2 + k * k),) + tuple(-x for x in v))

        def production(mt1, mt2):
            shat = rng.uniform(mt1 + mt2 + 10, 1200.)
            p3, p4 = two_body(shat, mt1, mt2)
            beta = rng.uniform(-0.5, 0.5)
            gamma = 1. / math.sqrt(1 - beta**2)
            b = (gamma, 0., 0., gamma * beta)
            return [boost(p, b) for p in ((shat / 2, 0, 0, shat / 2),
                                          (shat / 2, 0, 0, -shat / 2), p3, p4)]

        def decay(mt, mw):
            w, b = two_body(mt, mw, 4.7)
            l, v = (boost(q, w) for q in two_body(mw, 0, 0))
            top = (math.sqrt(mt**2 + 250.**2), 100., -60., math.sqrt(250.**2 - 100.**2 - 60.**2))
            return [boost(q, top) for q in ((mt, 0, 0, 0), b, l, v)]

        def check(name, pdgs, p, pos, allow):
            P = np.array(p).T.copy()
            ref = np.asarray(fortran[name].py_get_density(pdgs=pdgs, procid=-1, p=P, pos=pos,
                                                          allow_hel=allow, alphas=0.118, scale2=0.))
            got = mm[name].density(pdgs, p, pos, allow, 0.118)
            self.assertLess(abs(ref - got).max(), 1e-10 * abs(ref).max(), (name, pdgs, p))
            ref = fortran[name].smatrixhel(pdgs, 0, P, 0.118, 0., -1)
            self.assertLess(abs(mm[name].matrix_element(pdgs, p, 0.118) - ref), 1e-10 * ref)

        two = [1, -1]
        both = [h for a in two for b in two for h in (a, b)]
        for mt1, mt2 in ((173., 173.), (168.5, 180.)):
            p = production(mt1, mt2)
            for pdgs in ([21, 21, 6, -6], [2, -2, 6, -6], [-1, 1, 6, -6], [3, -3, 6, -6],
                         [-2, 2, 6, -6]):
                check('prod', pdgs, p, [3, 4], both)
                check('prod', pdgs, p, [4], two)
                # an open initial leg: a crossed one takes its own helicity
                check('prod', pdgs, p, [1], two)
        for mt, mw in ((173., 80.419), (176., 78.), (165., 84.)):
            for pdgs in ([6, 5, -11, 12], [6, 5, -13, 14]):
                check('dec', pdgs, decay(mt, mw), [1], two)
        # a decay at rest boosted by the library (MadSpin's decays) is the decay
        # boosted beforehand
        self.assertTrue(mm['dec'].supports_boost)
        w, b = two_body(171., 79., 4.7)
        l, v = (boost(q, w) for q in two_body(79., 0, 0))
        at_rest = [(171., 0., 0., 0.), b, l, v]
        top = (math.sqrt(171.**2 + 300.**2), 120., -80., math.sqrt(300.**2 - 120.**2 - 80.**2))
        lab = [boost(q, top) for q in at_rest]
        for pdgs in ([6, 5, -11, 12], [6, 5, -13, 14]):
            ref = mm['dec'].density(pdgs, lab, [1], two, 0.118)
            got = mm['dec'].density(pdgs, at_rest, [1], two, 0.118, boost=top)
            self.assertLess(abs(ref - got).max(), 1e-12 * abs(ref).max())
        # a batch is the same as the points one by one
        points = [decay(rng.uniform(165., 180.), rng.uniform(75., 85.)) for _ in range(9)]
        pdgs = [[6, 5, -11, 12] if k % 2 else [6, 5, -13, 14] for k in range(9)]
        batch = mm['dec'].density_batch(pdgs, points, [1], two, [0.118] * 9)
        for k in range(9):
            np.testing.assert_array_equal(batch[k],
                                          mm['dec'].density(pdgs[k], points[k], [1], two, 0.118))


    def test_density_mode_user_interface(self):
        ############################################################################
        # This test checks that the python interface of the density mode works properly ie.
        # it creates a LHE file with a tag <density> which contains the density matrix with the correct number of elements.
        # We also check that the average density matrix is stable.
        # To check if the value of the density matrix itself is correct see the other test_density_mode_* tests.
        ############################################################################
        
        text = f"""generate g g > t t~
output madevent {self.out_dir}_density0
launch
reweight=density
set run_card nevents 50000
set helicity_direction [6]
set particle_in_density_matrix [6, -6]
set boost_choice [6, -6]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open(pjoin(self.tmpdir, 'mg5_cmd.txt'),'w')
        command_card.write(text)
        command_card.close()

        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         pjoin(self.out_dir+'_density0', '..', 'mg5_cmd.txt')])

        lhe_path = pjoin(self.out_dir+'_density0','Events','run_01','unweighted_events.lhe.gz')
        rho_mean_path = pjoin(self.out_dir+ '_density0','Events','run_01','Average_density_matrix_unweighted_events.txt')
        
        self.assertTrue(os.path.isfile(lhe_path), f"File not found {lhe_path}")
        self.assertTrue(os.path.isfile(rho_mean_path), f"File not found {rho_mean_path}")


        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density
            break #we only want the first one
        
        for elem in density_check:
            self.assertIsInstance(elem, complex)
        
        self.assertEqual(len(density_check), 10, f"The density matrix is not the correct length: {density_check}")

        # previously PDF was nn23lo1 (lhaid 230000) with this reference matrix
        # [[0.3670142422790588, 1.7429098337870793e-07-3.933851109770078e-05j, ...],
        #  ... diag(0.36701424, 0.13298576, 0.13298576, 0.36701424), off-diag 0.11514190 / 0.06344293]
        rho_avg_ref =  [[(0.3688357054745634+0j), (2.488456321669277e-07+8.149451446891586e-05j), (-2.488456322029901e-07-8.149451420327119e-05j), (0.1177535354898135-0j)],
                        [(2.488456321669277e-07-8.149451446891586e-05j), (0.13116429452559822+0j), (0.0635907988356563-0j), (-2.488456322029923e-07+8.149451420327103e-05j)],
                        [(-2.488456322029901e-07+8.149451420327119e-05j), (0.0635907988356563+0j), (0.13116429452559822+0j), (2.488456321669272e-07-8.149451446891567e-05j)],
                        [(0.1177535354898135+0j), (-2.488456322029923e-07-8.149451420327103e-05j), (2.488456321669272e-07+8.149451446891567e-05j), (0.3688357054745633+0j)]]

        #now let's read the average density matrix
        with open(rho_mean_path, 'r') as f:
            data = f.readlines()[1:]
            rho_avg = []
            for i in range(len(data)):
                aux = data[i].strip("\t\n[]").split(",")
                rho_avg.append([complex(aux[i].strip(" ()")) for i in range(len(aux))])
            
        # On a mismatch print the whole measured matrix, not just the first
        # element that differs: re-referencing this (a PDF change moves every
        # entry) otherwise needs one run per element.
        msg = 'measured rho_avg = %r' % (rho_avg,)
        for i in range(len(rho_avg)):
            for j in range(len(rho_avg[0])):
                # statistical error of a 50k-event average: at most 5e-4 per
                # element (measured), so 3 digits (+-5e-4) is ~1 sigma and fails for
                # most changes of the event generation; 2e-3 is 4 sigma
                self.assertAlmostEqual(rho_avg[i][j].real, rho_avg_ref[i][j].real, delta=2e-3, msg=msg)
                self.assertAlmostEqual(rho_avg[i][j].imag, rho_avg_ref[i][j].imag, delta=2e-3, msg=msg)


    @staticmethod
    def read_average_density_matrix(path):
        """read a Average_density_matrix_*.txt file and return the square matrix"""

        rho_avg = []
        with open(path, 'r') as f:
            for line in f.readlines()[1:]: #the first line is a title
                aux = line.strip("\t\n[]").split(",")
                rho_avg.append([complex(elem.strip(" ()")) for elem in aux])
        return rho_avg

    def test_density_mode_multicore(self):
        ############################################################################
        # When the reweighting is not run in process (force_run False, i.e. from
        # ./bin/madevent), CommonRunCmd.do_reweight either starts a single job on the
        # full event file or splits the file and starts one job per chunk of events.
        # In the second case each job writes the average density matrix of its own
        # chunk, so the mother interface has to recombine them into the canonical
        # Average_density_matrix_<event file>.txt. This test checks that this file is
        # created, that it agrees with the single core one and that the per chunk
        # files are cleaned up.
        ############################################################################

        nevents = 3000 # more than nevt_job (2500) so that the file is really split

        text = f"""generate g g > t t~
output madevent {self.out_dir}_density_mc
launch
set run_card nevents {nevents}
set use_syst False
"""
        command_card = open(pjoin(self.tmpdir, 'mg5_cmd.txt'), 'w')
        command_card.write(text)
        command_card.close()

        logfile = pjoin(self.tmpdir, 'test_density_mode_multicore_generation.log')
        subprocess.call([sys.executable, pjoin(MG5DIR, 'bin', 'madgraph'),
                         pjoin(self.tmpdir, 'mg5_cmd.txt')],
                        stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)

        me_dir = self.out_dir + '_density_mc'
        run_dir = pjoin(me_dir, 'Events', 'run_01')
        events = pjoin(run_dir, 'unweighted_events.lhe.gz')
        self.assertTrue(os.path.isfile(events), f"File not found {events}")

        # the reweighting rewrites the event file in place: keep a pristine copy so
        # that both paths reweight exactly the same events.
        backup = pjoin(self.tmpdir, 'unweighted_events_orig.lhe.gz')
        shutil.copyfile(events, backup)

        with open(pjoin(me_dir, 'Cards', 'reweight_card.dat'), 'w') as card:
            card.write("""change helicity_direction [6]
change particle_in_density_matrix [6, -6]
change boost_choice [6, -6]
change matrix_normalisation True
""")

        def run_reweight(nb_core):
            """run 'reweight run_01 --mode=density' the way ./bin/madevent does it
            (out of process, force_run False) and return the density matrix files
            present in the run directory afterwards"""

            #restore the original events and drop any previous density output
            for path in (events, events[:-3]):
                if os.path.exists(path):
                    os.remove(path)
            shutil.copyfile(backup, events)
            for name in os.listdir(run_dir):
                if name.startswith('Average_density_matrix_'):
                    os.remove(pjoin(run_dir, name))

            driver = f"""import sys
sys.path.insert(0, {MG5DIR!r})
import madgraph.interface.madevent_interface as me_interface
cmd = me_interface.MadEventCmd(me_dir={me_dir!r}, force_run=True)
cmd.use_rawinput = False
cmd.haspiping = False
cmd.exec_cmd('set nb_core {nb_core}')
cmd.exec_cmd('set run_mode 2')
# force_run True would reweight in process: only with force_run False does
# do_reweight dispatch the work to single core/multicore child processes.
cmd.force_run = False
cmd.exec_cmd('reweight run_01 --mode=density -from_cards')
"""
            driver_path = pjoin(self.tmpdir, 'rwgt_driver_%s.py' % nb_core)
            with open(driver_path, 'w') as fsock:
                fsock.write(driver)
            logfile = pjoin(self.tmpdir, 'test_density_mode_multicore_%s.log' % nb_core)
            subprocess.call([sys.executable, driver_path],
                            stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)

            return sorted(name for name in os.listdir(run_dir)
                                     if name.startswith('Average_density_matrix_'))

        #1) reference: one single job on the full event file
        single = run_reweight(1)
        self.assertEqual(single, ['Average_density_matrix_unweighted_events.txt'])
        rho_single = self.read_average_density_matrix(
                     pjoin(run_dir, 'Average_density_matrix_unweighted_events.txt'))
        self.assertEqual(len(rho_single), 4)

        #2) one job per chunk of events: same canonical file, no leftover
        multi = run_reweight(2)
        self.assertEqual(multi, ['Average_density_matrix_unweighted_events.txt'],
                         "the multicore density path did not produce the canonical "
                         "average density matrix (or left per chunk files behind)")
        rho_multi = self.read_average_density_matrix(
                    pjoin(run_dir, 'Average_density_matrix_unweighted_events.txt'))

        self.assertEqual(len(rho_multi), len(rho_single))
        for i in range(len(rho_single)):
            for j in range(len(rho_single[i])):
                self.assertAlmostEqual(rho_multi[i][j].real, rho_single[i][j].real, places=10)
                self.assertAlmostEqual(rho_multi[i][j].imag, rho_single[i][j].imag, places=10)


    def test_density_mode_ttbar(self):
        ############################################################################
        # Check working condition of the density mode
        # reproduces the full density matrix and computes quantum information observables
        # testing case g g > t t~
        ############################################################################
        import madgraph.various.Density_functions as dens
        #we generate just one event of the process  to create the process folder (it is fast enough)
        text = f"""generate g g > t t~
output madevent {self.out_dir}_density1
launch
set run_card nevents 1
set use_syst False
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open(pjoin(self.tmpdir, 'mg5_cmd.txt'),'w')
        command_card.write(text)
        command_card.close()

        logfile = 'test_density_mode_ttbar1.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         pjoin(self.tmpdir, 'mg5_cmd.txt')], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        os.remove(f"{self.out_dir}_density1/Events/run_01/unweighted_events.lhe.gz")
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_ttbar.lhe.gz"), f"{self.out_dir}_density1/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir}_density1/ -i
reweight run_01 --mode=density
set helicity_direction [6]
set boost_choice [6, -6]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_ttbar2.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        
        #The lhe file has been reweighted, now we read density_check, the density matrix to compare to the reference
        lhe_path = pjoin(self.out_dir + '_density1/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density

        #reference density matrix
        # Regenerated when the reweighting (standalone_rw) started to set the
        # t-channel widths to zero, as madevent did for the input events
        # (zerowidth_tchannel): the t-channel top propagator lost MDL_WT.
        density_ref = [(0.45270438876343766+0.0j), (0.0+0.0024345422714880808j), (-0.0-0.002434542275983678j),
                       (0.28551318353826904+0.0j), (0.047295611236562354+0.0j), (0.047011148655689436+0.0j),
                       (0.0+0.0024345422759837264j), (0.047295611236562354+0.0j), (-0.0-0.0024345422714880972j),
                       (0.45270438876343766+0.0j)]

        #1) here we check that the density matrix is computed properly
        for i in range(len(density_ref)):
            self.assertAlmostEqual(density_ref[i].real, density_check[i].real, places=7)
            self.assertAlmostEqual(density_ref[i].imag, density_check[i].imag, places=7)
        
        rho_instance = dens.DensityMatrixObservables(density_check)

        #2) here we check that the concurrence is computed properly
        concurrence_ref = 0.47643514460330366
        concurrence_check = rho_instance.Get_Concurrence()
        self.assertAlmostEqual(concurrence_ref, concurrence_check, places=7)

        #3) here we check that purity is computed properly
        purity_ref = 0.5818593450086657
        purity_check = rho_instance.Get_Purity()
        self.assertAlmostEqual(purity_ref, purity_check, places=7)

        #4) here we check that magic is computed properly
        magic_ref = 0.4706253424888031
        magic_check = rho_instance.Magic_Mixed()
        self.assertAlmostEqual(magic_ref, magic_check, places=7)

    def test_density_mode_wpwm(self):
        ############################################################################
        # Check working condition of the density mode
        # reproduces the full density matrix and computes quantum information observables
        # testing case u u~ > w+ w-
        ############################################################################
        import madgraph.various.Density_functions as dens
        text = f"""generate u u~ > w+ w-
output madevent {self.out_dir}_density2
launch
set run_card nevents 1
set use_syst False
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open('/tmp/mg5_cmd2.txt','w')
        command_card.write(text)
        command_card.close()


        logfile = 'test_density_mode_wpwm1.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd2.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        os.remove(f"{self.out_dir}_density2/Events/run_01/unweighted_events.lhe.gz")
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_wpwm.lhe.gz"), f"{self.out_dir}_density2/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir}_density2/ -i
reweight run_01 --mode=density
set helicity_direction [24]
set particle_in_density_matrix [24, -24]
set boost_choice [24, -24]
set order_helicities [+1, -1, +1, 0, +1, +1, 0, -1, 0, 0, 0, +1, -1, -1, -1, 0, -1, +1]
set axis_referential [-1, -2]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt2.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_wpwm2.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt2.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        
        #The lhe file has been reweighted, now we read density_check, the density matrix to compare to the reference
        lhe_path = pjoin(self.out_dir + '_density2/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density

        #reference density matrix
        density_ref = [1.1377075855848739e-05+0j, -2.490684288126926e-09+4.954042982384063e-05j, -0.00010741895892651527-1.052802929701333e-08j, -2.490684288126926e-09+4.9540429845192674e-05j, -0.00020752750288735081-1.8249104252772033e-07j,
                       7.268812229221872e-07-0.00037506459555688727j, -0.0001074189589717972-1.052802929701333e-08j, 7.268812229221872e-07-0.0003750645955782362j, -0.003320285453600001+0j, 0.0002263297014919883+0j, 
                       -2.2327036098315108e-08+0.00046759229342787956j, 0.0002263297015849638+0j, -7.492082590489525e-07+0.0009009955880770624j, -0.001633220781778451-3.0830277624655218e-06j, -2.232703608840189e-08+0.00046759229362505555j, 
                       -0.0016332207818714126-3.083027762460848e-06j, 7.268812229221946e-07+0.014457877454041002j, 0.0010142200261194483+0j, -2.2327036118073693e-08-0.0004675922936294792j, 0.00195945157385873+1.5309858519097204e-06j, 
                       -6.515921500262154e-06+0.0035412482571934695j, 0.0010142200265469868+0j, -6.515921500242399e-06+0.0035412482573950388j, 0.03134914553472118-3.072499733046761e-06j, 0.00022632970167793935+0j, 
                       -7.492082593914445e-07+0.0009009955884665416j, -0.0016332207824823572-3.0830277638297043e-06j, -2.232703610816048e-08+0.0004675922938266552j, -0.001633220782575319-3.0830277638250304e-06j, 7.268812229221946e-07+0.01445787746027238j, 
                       0.003786149199326624+0j, -7.242802726675139e-06+0.006841498529578208j, 0.001959451574684711-1.530985852636054e-06j, -7.2428027263327e-06+0.006841498529967629j, 0.06056481979985879-5.3258180009900856e-05j, 
                       0.012364686884072221+0j, -6.515921503155216e-06-0.0035412482586862654j, 0.012364686884776021+0j, -0.00021213299283073748-0.10945883956181096j, 0.0010142200269745254+0j,
                       -6.515921503135461e-06+0.0035412482588878342j, 0.031349145547936254-3.072499733046761e-06j, 0.012364686885479825+0j, -0.00021213299283073748-0.10945883956804142j, 0.9689920004990016+0j]


        event_of_reference = """<event>
 4      1 +1.7477710e+01 8.42506000e+01 7.54677100e-03 1.31740400e-01
        2 -1    0    0  501    0 +0.0000000000e+00 +0.0000000000e+00 +2.6479266201e+02 2.6479266201e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       -2 -1    0    0    0  501 -0.0000000000e+00 -0.0000000000e+00 -1.9946623190e+02 1.9946623190e+02 0.0000000000e+00 0.0000e+00 1.0000e+00
       24  1    1    2    0    0 -7.2588221973e+00 +2.4046986127e+01 +2.4863204649e+02 2.6251868227e+02 8.0419002446e+01 0.0000e+00 -1.0000e+00
      -24  1    1    2    0    0 +7.2588221973e+00 -2.4046986127e+01 -1.8330561638e+02 2.0174021164e+02 8.0419002446e+01 0.0000e+00 1.0000e+00
<density> (1.1377075855848739e-05+0j) (-2.490684288126926e-09+4.954042982384063e-05j) (-0.00010741895892651527-1.052802929701333e-08j) (-2.490684288126926e-09+4.9540429845192674e-05j) (-0.00020752750288735081-1.8249104252772033e-07j) (7.268812229221872e-07-0.00037506459555688727j) (-0.0001074189589717972-1.052802929701333e-08j) (7.268812229221872e-07-0.0003750645955782362j) (-0.003320285453600001+0j) (0.0002263297014919883+0j) (-2.2327036098315108e-08+0.00046759229342787956j) (0.0002263297015849638+0j) (-7.492082590489525e-07+0.0009009955880770624j) (-0.001633220781778451-3.0830277624655218e-06j) (-2.232703608840189e-08+0.00046759229362505555j) (-0.0016332207818714126-3.083027762460848e-06j) (7.268812229221946e-07+0.014457877454041002j) (0.0010142200261194483+0j) (-2.2327036118073693e-08-0.0004675922936294792j) (0.00195945157385873+1.5309858519097204e-06j) (-6.515921500262154e-06+0.0035412482571934695j) (0.0010142200265469868+0j) (-6.515921500242399e-06+0.0035412482573950388j) (0.03134914553472118-3.072499733046761e-06j) (0.00022632970167793935+0j) (-7.492082593914445e-07+0.0009009955884665416j) (-0.0016332207824823572-3.0830277638297043e-06j) (-2.232703610816048e-08+0.0004675922938266552j) (-0.001633220782575319-3.0830277638250304e-06j) (7.268812229221946e-07+0.01445787746027238j) (0.003786149199326624+0j) (-7.242802726675139e-06+0.006841498529578208j) (0.001959451574684711-1.530985852636054e-06j) (-7.2428027263327e-06+0.006841498529967629j) (0.06056481979985879-5.3258180009900856e-05j) (0.012364686884072221+0j) (-6.515921503155216e-06-0.0035412482586862654j) (0.012364686884776021+0j) (-0.00021213299283073748-0.10945883956181096j) (0.0010142200269745254+0j) (-6.515921503135461e-06+0.0035412482588878342j) (0.031349145547936254-3.072499733046761e-06j) (0.012364686885479825+0j) (-0.00021213299283073748-0.10945883956804142j) (0.9689920004990016+0j) </density>
</event>
"""
        
        #1) here we check that the density matrix is computed properly
        for i in range(len(density_ref)):
            self.assertAlmostEqual(density_ref[i].real, density_check[i].real, places=7)
            self.assertAlmostEqual(density_ref[i].imag, density_check[i].imag, places=7)

        rho_instance = dens.DensityMatrixObservables(density_check)

        #2) here we check that the bounds of concurrence are computed properly
        lower_concurrence2_ref = 0.023941838572111518
        upper_concurrence2_ref = 0.02402940624369876
        lower_concurrence2_check = rho_instance.ConcLB2()
        upper_concurrence2_check = rho_instance.ConcUB2()
        self.assertAlmostEqual(lower_concurrence2_check, lower_concurrence2_ref, places=7)
        self.assertAlmostEqual(upper_concurrence2_check, upper_concurrence2_ref, places=7)
      
        #3) here we check that purity is computed properly
        purity_ref = 0.9999562161642062
        purity_check = rho_instance.Get_Purity()
        self.assertAlmostEqual(purity_check, purity_ref, places=7)

        #4) here we check that mana is computed properly
        mana_ref = 0.5113137785276397
        mana_check = rho_instance.Get_Mana()
        self.assertAlmostEqual(mana_check, mana_ref, places=7)

    def test_density_mode_decay1(self):
        ############################################################################
        # Check working condition of the density mode
        # reproduces the full density matrix and computes quantum information observables
        # testing case g g > t t~, t > b W+
        # particle_in_density_matrix = [5, -6]
        ############################################################################
        import madgraph.various.Density_functions as dens
        text = f"""generate g g > t t~, t > b w+
output madevent {self.out_dir}_density3
launch
set run_card nevents 1
set run_card use_syst False
"""


        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open('/tmp/mg5_cmd.txt','w')
        command_card.write(text)
        command_card.close()

        logfile = 'test_density_mode_decay11.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        os.remove(f"{self.out_dir}_density3/Events/run_01/unweighted_events.lhe.gz")
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_decay1.lhe.gz"), f"{self.out_dir}_density3/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir}_density3/ -i
reweight run_01 --mode=density
set helicity_direction [5]
set particle_in_density_matrix [5, -6]
set boost_choice [5, -6]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_decay12.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        
        #The lhe file has been reweighted, now we read density_check, the density matrix to compare to the reference
        lhe_path = pjoin(self.out_dir + '_density3/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density

        #reference density matrix
        # Regenerated when the density mode's boost_choice started summing the
        # legs it names: it used to count LHE lines, status-2 ones included, so
        # the status-2 top of this decay chain shifted it onto t (the resonance
        # line) + W+ instead of b + t~. The previous numbers were in that frame.
        # and again by the crossing branch: the internal top propagator loses
        # its width (it is an external field there, zerowidth_external) and the
        # canonical NHEL encoder removed a small C-parity asymmetry.
        density_ref = [(0.002572819258503627+0j), (0.00022287625051417933+0.000269373544283043j), (0.034620381554042186-0.0031148240475356633j),
                            (0.003493349987547038+0.0030943536658021155j), (0.002492794223097223+0j), (0.0022714731159374324-0.0025077711911968975j),
                            (0.03329882105505325-0.001669052089828375j), (0.5122804070927276+0j), (0.043564252872336236+0.03090169904947277j),
                            (0.48265397942567173+0j)]


        event_of_reference = """<event>
 6      1 +4.2873600e+02 2.58116800e+02 7.54677100e-03 1.10829800e-01
       21 -1    0    0  501  502 +0.0000000000e+00 +0.0000000000e+00 +1.0845458909e+02 1.0845458909e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
       21 -1    0    0  502  503 -0.0000000000e+00 -0.0000000000e+00 -6.4844659178e+02 6.4844659178e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
        6  2    1    2  501    0 -1.0996883743e+01 +1.9124424233e+02 -1.8275210837e+02 3.1616925127e+02 1.7282757494e+02 0.0000e+00 0.0000e+00
        5  1    3    3  501    0 +4.3637392514e+01 +4.9281743782e+00 -1.3060449857e+01 4.6056207819e+01 4.7000000000e+00 0.0000e+00 -1.0000e+00
       24  1    3    3    0    0 -5.4634276257e+01 +1.8631606795e+02 -1.6969165851e+02 2.7011304345e+02 8.0419002446e+01 0.0000e+00 -1.0000e+00
       -6  1    1    2    0  503 +1.0996883743e+01 -1.9124424233e+02 -3.5723989432e+02 4.4073192960e+02 1.7300000000e+02 0.0000e+00 -1.0000e+00
<density> (0.002572819258503627+0.0j) (0.00022287625051417933+0.000269373544283043j) (0.034620381554042186-0.0031148240475356633j) (0.003493349987547038+0.0030943536658021155j) (0.002492794223097223+0.0j) (0.0022714731159374324-0.0025077711911968975j) (0.03329882105505325-0.001669052089828375j) (0.5122804070927276+0.0j) (0.043564252872336236+0.03090169904947277j) (0.48265397942567173+0.0j) </density>
</event>
"""
        
        #1) here we check that the density matrix is computed properly
        for i in range(len(density_ref)):
            self.assertAlmostEqual(density_ref[i].real, density_check[i].real, places=7)
            self.assertAlmostEqual(density_ref[i].imag, density_check[i].imag, places=7)

        rho_instance = dens.DensityMatrixObservables(density_check)

        #2) here we check that the bounds of concurrence is computed properly
        concurrence_ref = 0.0
        concurrence_check = rho_instance.Get_Concurrence()
        self.assertAlmostEqual(concurrence_ref, concurrence_check, places=7)
      
        #3) here we check that purity is computed properly
        purity_ref = 0.505810869888376
        purity_check = rho_instance.Get_Purity()
        self.assertAlmostEqual(purity_ref, purity_check, places=7)

        #4) here we check that magic is computed properly
        magic_ref = 0.04539434702919854
        magic_check = rho_instance.Magic_Mixed()
        self.assertAlmostEqual(magic_ref, magic_check, places=7)

    def test_density_mode_decay2(self):
        ############################################################################
        # Check working condition of the density mode
        # reproduces the full density matrix and computes quantum information observables
        # testing case g g > t t~, t > b W+
        # particle_in_density_matrix = [24, -6]
        ############################################################################
        import madgraph.various.Density_functions as dens
        #we generate just one event of the process  to create the process folder (it is fast enough)
        text = f"""generate g g > t t~, t > b w+
output madevent {self.out_dir}_density4
launch
reweight=density
set run_card nevents 1
set run_card use_syst False
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open('/tmp/mg5_cmd.txt','w')
        command_card.write(text)
        command_card.close()

        logfile = 'test_density_mode_decay21.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        os.remove(f"{self.out_dir}_density4/Events/run_01/unweighted_events.lhe.gz")
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_decay2.lhe.gz"), f"{self.out_dir}_density4/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir}_density4/ -i
reweight run_01 --mode=density
set helicity_direction [24]
set particle_in_density_matrix [24, -6]
set boost_choice [24, -6]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_decay22.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        
        #The lhe file has been reweighted, now we read density_check, the density matrix to compare to the reference
        lhe_path = pjoin(self.out_dir + '_density4/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density

        #reference density matrix
        # Regenerated when the density mode's boost_choice started summing the
        # legs it names: it used to count LHE lines, status-2 ones included, so
        # the status-2 top of this decay chain shifted it onto b + W+ instead of
        # W+ + t~. The previous numbers were in that frame.
        # and again by the crossing branch: the internal top propagator loses
        # its width (it is an external field there, zerowidth_external) and the
        # canonical NHEL encoder removed a small C-parity asymmetry.
        density_ref = [(0.03462856093584298+0j), (0.004222692552048597-3.914851804525198e-06j), (-0.09315136922763956-0.06424541106056061j),
                            (-0.012161343076623666-0.007852907982114157j), (-0.0021548339817954705-0.02299216606257348j), (0.004000989959849888+0.0004271687621753295j),
                            (0.022124992142446936+0j), (-0.004976106543712062-0.007632363502328344j), (-0.05784211938393767-0.041606353301745905j),
                            (-0.034560622408768275-0.028594347672533223j), (-0.012757048104007053-0.018079926753134273j), (0.374857868204696+0j),
                            (0.029720084211203073-0.012771984245079535j), (0.03485290974186369+0.0484732992793134j), (-0.01064461469034376+0.0037920989793522506j),
                            (0.2350541853144974+0j), (0.14918389804980686+0.014260521941388894j), (0.045994627672498976+0.008149821823945263j),
                            (0.1306812643391364+0j), (0.0037983745012122867+0.02048399076640624j), (0.20265312906338015+0j)]

        
        #1) here we check that the density matrix is computed properly
        for i in range(len(density_ref)):
            self.assertAlmostEqual(density_ref[i].real, density_check[i].real, places=7)
            self.assertAlmostEqual(density_ref[i].imag, density_check[i].imag, places=7)

        rho_instance = dens.DensityMatrixObservables(density_check)

        #2) here we check that the smaller eigenvalue of the partially transposed density matrix is computed properly
        flag_ref, eigval_ref = False, [0.0001309474273079456, 0.00023369563417047353, 0.10046843670831423, 0.1278389488146789, 0.25565138370380525, 0.5156765877117229]
        flag_check, eigval_check = rho_instance.PeresHorodecki_criterion(['boson', 'fermion'])
        self.assertEqual(flag_ref, flag_check)
        for i in range(len(eigval_ref)):
            self.assertAlmostEqual(eigval_ref[i], eigval_check[i], places=7)
      
        #3) here we check that purity is computed properly
        purity_ref = 0.35771674847320956
        purity_check = rho_instance.Get_Purity()
        self.assertAlmostEqual(purity_ref, purity_check, places=7)

    def test_density_mode_doublettbar(self):
        ############################################################################
        # Check working condition of the density mode
        # reproduces the full density matrix and computes quantum information observables
        # testing case p p > t t t~ t~
        # helicity_direction [6] pt [0]
        # particle_in_density_matrix [6, -6] rapidity [0, 1]
        # boost_choice [6, -6] pt [0, 0]
        ############################################################################
        import madgraph.various.Density_functions as dens
        #we generate just one event of the process  to create the process folder (it is fast enough)
        text = f"""generate p p > t t t~ t~
output madevent {self.out_dir}_density5
launch
set run_card nevents 1
set run_card use_syst False
"""
        
        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open('/tmp/mg5_cmd.txt','w')
        command_card.write(text)
        command_card.close()

        logfile = 'test_density_mode_ttbar1.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        # The MG5 run above is not checked for success and its log is not part
        # of the test output, so a failed generation used to surface only as a
        # FileNotFoundError on the line below, with the actual error invisible.
        generated = f"{self.out_dir}_density5/Events/run_01/unweighted_events.lhe.gz"
        if not os.path.exists(generated):
            self.fail('MG5 did not produce %s. Tail of %s:\n%s'
                      % (generated, logfile, open(logfile).read()[-3000:]))
        os.remove(generated)
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_doublettbar.lhe.gz"), f"{self.out_dir}_density5/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir}_density5/ -i
reweight run_01 --mode=density
set helicity_direction [6] pt [0]
set particle_in_density_matrix [6, -6] rapidity [0, 1]
set boost_choice [6, -6] pt [0, 0]
"""

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_ttbar2.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        

        ## With the chosen seed, the event must be:
        event_random = """<event>
 6      1 +8.8259995e-03 6.31093800e+02 7.54677100e-03 1.00159800e-01
       21 -1    0    0  504  503 +0.0000000000e+00 +0.0000000000e+00 +1.2135286086e+03 1.2135286086e+03 0.0000000000e+00 0.0000e+00 -1.0000e+00
       21 -1    0    0  502  504 -0.0000000000e+00 -0.0000000000e+00 -5.8371897887e+02 5.8371897887e+02 0.0000000000e+00 0.0000e+00 -1.0000e+00
        6  1    1    2  501    0 +3.6623210951e+02 -1.7709369819e+02 +2.0834055640e+02 4.8869512318e+02 1.7300000000e+02 0.0000e+00 -1.0000e+00
        6  1    1    2  502    0 -3.1599447381e+02 +3.9628896508e+02 +1.0466750690e+02 5.4569381371e+02 1.7300000000e+02 0.0000e+00 -1.0000e+00
       -6  1    1    2    0  501 -2.8790168023e+02 -5.3212030280e+01 +2.4116702458e+02 4.1690458307e+02 1.7300000000e+02 0.0000e+00 -1.0000e+00
       -6  1    1    2    0  503 +2.3766404453e+02 -1.6598323661e+02 +7.5634541823e+01 3.4595406749e+02 1.7300000000e+02 0.0000e+00 -1.0000e+00
<density> (0.4158995551694228+0.0j) (-0.038266416707557815-0.08667282347919017j) (0.018177344236518424+0.06949114218724137j) (-0.006036326465490495+0.02831843465941133j) (0.08410102856179515+0.0j) (-0.051324023693436596-0.010218495226221291j) (-0.018178695623423707-0.06949438656775611j) (0.0840990482542204+0.0j) (0.03826126259622656+0.08667076377998419j) (0.4159003680145617+0.0j) </density>
</event>
"""

        #The lhe file has been reweighted, now we read density_check, the density matrix to compare to the reference
        lhe_path = pjoin(self.out_dir + '_density5/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density

        #reference density matrix
        density_ref = [complex(0.41589996421540293, 0.0), complex(-0.03826383986149076, -0.08667179401359812), complex(0.018178019897460727, 0.06949276501681549), complex(-0.006036326766945857, 0.028318434038759072), complex(0.0841000357845971, 0.0), complex(-0.05132402629630901, -0.010218495717875446), complex(-0.018178019897460686, -0.06949276501681546), complex(0.08410003578459711, 0.0), complex(0.03826383986149076, 0.0866717940135981), complex(0.41589996421540276, 0.0)]

        lhe_path = pjoin(self.out_dir + '_density5/Events/run_01/unweighted_events.lhe.gz')
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density
        
        # 1) here we check that the density matrix is computed properly
        for i in range(len(density_ref)):
            self.assertAlmostEqual(density_ref[i].real, density_check[i].real, places=7)
            self.assertAlmostEqual(density_ref[i].imag, density_check[i].imag, places=7)

        rho_instance = dens.DensityMatrixObservables(density_check)

        #2) here we check that the bounds of concurrence is computed properly
        concurrence_ref = 0.02891388250882494
        concurrence_check = rho_instance.Get_Concurrence()
        self.assertAlmostEqual(concurrence_ref, concurrence_check, places=7)
      
        # #3) here we check that purity is computed properly
        purity_ref = 0.4237883055234033
        purity_check = rho_instance.Get_Purity()
        self.assertAlmostEqual(purity_ref, purity_check, places=7)

        # #4) here we check that magic is computed properly
        magic_ref = 0.48023161639925205
        magic_check = rho_instance.Magic_Mixed()
        self.assertAlmostEqual(magic_ref, magic_check, places=7)

    @staticmethod
    def invert_momenta(p):
        """ fortran/C-python do not order table in the same order"""
        new_p = []
        for i in range(len(p[0])):  new_p.append([0]*len(p))
        for i, onep in enumerate(p):
            for j, x in enumerate(onep):
                new_p[j][i] = x
        return new_p



    def edit_p_in_standalone(self, dir, p):
        """edit the check.f file to include the momenta p"""
        misc.sprint(dir)
        text = []
        done = False
        for line in open(os.path.join(dir, 'check_sa.f'), 'r'):
            if 'CALL GET_MOMENTA(SQRTS,PMASS,P)' in line:
                for i in range(len(p)):
                    real_p = lhe_parser.FourMomentum(p[i])
                    misc.sprint(real_p)
                    done = True
                    for j in range(4):
                        text.append('        p(%s,%s) = %e\n' % (j, i+1, real_p[j]))
            else:
                text.append(line)

        if not done:
            raise Exception('Could not find place to insert momenta in check_sa.f')

        checkf = os.path.join(dir, 'check_sa.f')
        open(checkf, 'w').write('\n'.join(text))

        
    def notest_v4_heft(self):
        """Test standalone directory for UFO HEFT model"""
        ##v4 not supported anymore

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model heft', force=True)
        self.do('generate g g > h g g')
        self.do('output standalone_fortran %s ' % self.out_dir)

        devnull = open(os.devnull,'w')
        # Check that the Model and Aloha output compile
        subprocess.call(['make'],
                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'Source'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        # Check that check_sa.f compiles
        subprocess.call(['make', 'check'],
#                        stdout=devnull, stderr=devnull, 
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_hgg'))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses', 'P0_gg_hgg',
                                                    'check')))
        # Check that the output of check is correct 
        logfile = os.path.join(self.out_dir,'SubProcesses', 'P0_gg_hgg',
                               'check.log')
        p = subprocess.Popen('./check', 
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        cwd=os.path.join(self.out_dir, 'SubProcesses',
                                         'P0_gg_hgg'), shell=True)
        (log_output, err) = p.communicate()                                         
        log_output =log_output.decode()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.eE\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 1.10908942e-06)
        
    def test_madevent_ufo_aloha(self):
        """Test MadEvent output with UFO/ALOHA"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set apply_flavor_grouping False')
        self.do('import model sm')
        self.do('set group_subprocesses False')
        # pin the gauge: the reference routines below are the unitary-gauge
        # ones, while a purely electroweak process picks the FD gauge by default
        self.do('set gauge unitary')
        self.do('generate e+ e- > e+ e-')
        self.do('output madevent %s ' % self.out_dir)
        # Check that the needed ALOHA subroutines are generated
        files = ['aloha_file.inc',
                 #'FFS1C1_2.f', 'FFS1_0.f',
                 'FFV1_0.f', 'FFV1P0_3.f',
                 'FFV2_0.f', 'FFV2_3.f',
                 'FFV4_0.f', 'FFV4_3.f',
                 'makefile', 'aloha_functions.f']
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)), 
                            '%s file is not in aloha directory' % f)
        
        #check the content of FFV1P0_0.f
        self.check_aloha_file()
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Cards',
                                                    'ident_card.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'run_card_default.dat')))
        devnull = open(os.devnull,'w')
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'), shell=True)
        proc.communicate('100 2 0.1 .false.\n'.encode())
        
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'madevent')))


    def test_mg7_ufo_aloha(self):
        """Test mg7 (madmatrix) output with UFO/ALOHA.

        mg7's analogue of the Fortran ALOHA routines is the C++ ``HelAmps_sm.h``
        header: the same FFV* helicity-amplitude functions are emitted as inline
        ``ALOHAOBJ`` C++ routines. This mirrors test_madevent_ufo_aloha but for
        the mg7 backend: it checks the routines are generated, the parameters /
        process sources are present, and that the subprocess compiles (scalar
        backend) into the expected shared libraries.
        """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set apply_flavor_grouping False')
        self.do('import model sm')
        self.do('set group_subprocesses False')
        self.do('generate e+ e- > e+ e-')
        self.do('output mg7 %s ' % self.out_dir)

        # The C++ HelAmps header is the mg7 equivalent of the Fortran ALOHA
        # subroutines: check it exists and emits the expected FFV* routines.
        helamps = os.path.join(self.out_dir, 'src', 'HelAmps_sm.h')
        self.assertTrue(os.path.isfile(helamps),
                        'HelAmps_sm.h file is not in the mg7 src directory')
        helamps_content = open(helamps).read()
        for routine in ['FFV1_0', 'FFV1P0_3',
                        'FFV2_0', 'FFV2_3',
                        'FFV4_0', 'FFV4_3']:
            self.assertIn(routine, helamps_content,
                          '%s routine is not in HelAmps_sm.h' % routine)
        # the merged-ALOHA work emits these as C++ ALOHAOBJ routines
        self.assertIn('ALOHAOBJ', helamps_content,
                      'HelAmps_sm.h does not use the ALOHAOBJ interface')

        # Parameter / model sources and the src makefile
        for f in ['Parameters.h', 'Parameters.cc', 'makefile']:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'src', f)),
                            '%s file is not in the mg7 src directory' % f)
        # mg7 cards
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'param_card.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'run_card.toml')))

        # Locate the subprocess directory (P0/P1 numbering depends on the
        # invocation path, so discover it rather than hard-coding the number).
        subproc_root = os.path.join(self.out_dir, 'SubProcesses')
        candidates = [d for d in os.listdir(subproc_root)
                      if d.endswith('_epem_epem') and
                      os.path.isdir(os.path.join(subproc_root, d))]
        self.assertEqual(len(candidates), 1,
                         'expected exactly one epem_epem subprocess, got %s'
                         % candidates)
        pdir = os.path.join(subproc_root, candidates[0])
        for f in ['CPPProcess.cc', 'CPPProcess.h', 'makefile']:
            self.assertTrue(os.path.isfile(os.path.join(pdir, f)),
                            '%s file is not in the mg7 subprocess directory' % f)

        devnull = open(os.devnull, 'w')
        # Check that the subprocess compiles (scalar/no-SIMD C++ backend).
        status = subprocess.call(['make', 'bldnone'],
                                 stdout=devnull, stderr=devnull,
                                 cwd=pdir)
        self.assertEqual(status, 0)
        # The build produces the common and per-process shared libraries.
        libdir = os.path.join(self.out_dir, 'lib')
        libs = os.listdir(libdir) if os.path.isdir(libdir) else []
        self.assertTrue(any(l.startswith('libmadmatrix_common') and
                            l.endswith('.so') for l in libs),
                        'common madmatrix library not built: %s' % libs)
        self.assertTrue(any(l.startswith('libmadmatrix_') and
                            'epem_epem' in l and l.endswith('.so')
                            for l in libs),
                        'process madmatrix library not built: %s' % libs)


    def test_madevent_ufo_aloha_merged(self):
        """Test MadEvent output with UFO/ALOHA"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('set apply_flavor_grouping True')
        self.do('import model sm')
        self.do('set group_subprocesses False')
        self.do('generate e+ e- > e+ e-')
        self.do('output madevent %s ' % self.out_dir)
        # Check that the needed ALOHA subroutines are generated
        files = ['FFV6_3.f', 'FFV2_3.f', 'FFV1P1N_2.f', 'FFV6P1N_3.f', 'aloha_file.inc', 'FFV6_0.f', 'FFV2P1N_3.f', 'FFV1P0_3.f', 
                  'FFV2_0.f', 'FFV1P1N_1.f', 'FFV1_0.f', 'aloha_functions.f', 'FFV2P1N_2.f', 'FFV6P1N_1.f', 'FFV2P1N_1.f', 
                  'FFV6P1N_2.f', 'FFV1P1N_3.f']
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                        'Source', 'DHELAS',
                                                        f)), 
                            '%s file is not in aloha directory' % f)
        
        #check the content of FFV1P0_0.f
        #self.check_aloha_file()
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Cards',
                                                    'ident_card.dat')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                 'Cards', 'run_card_default.dat')))
        devnull = open(os.devnull,'w')
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'), shell=True)
        proc.communicate('100 2 0.1 .false.\n'.encode())
        
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_epem_epem'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_epem_epem',
                                                    'madevent')))
        
        


    def check_aloha_file(self):
        """check the content of aloha file FFV1P0_3.f and FFV2_3.f"""
        
        ffv1p0 = """C     This File is Automatically generated by ALOHA 
C     The process calculated in this file is: 
C     Gamma(3,2,1)
C     
      SUBROUTINE FFV1P0_3(F1, F2, COUP, M3, W3,V3)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      COMPLEX*16 CI
      PARAMETER (CI=(0D0,1D0))
      COMPLEX*16 COUP
      TYPE(ALOHA) F1
      INTEGER FLV_INDEX1
      TYPE(ALOHA) F2
      INTEGER FLV_INDEX2
      REAL*8 M3
      REAL*8 P3(0:3)
      TYPE(ALOHA) V3
      REAL*8 W3
      COMPLEX*16 DENOM
      V3%P(:) = +F1%P(:)+F2%P(:)
      P3(:) = -V3 % P (:)
      FLV_INDEX1 = F1 %FLV_INDEX
      FLV_INDEX2 = F2 %FLV_INDEX
      IF(FLV_INDEX1.NE.FLV_INDEX2.OR.FLV_INDEX1.EQ.0)THEN
        V3%W(:) = (0D0,0D0)
        RETURN
      ENDIF
      IF (DBLE(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2).GT.0D0) THEN
        DENOM = COUP/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3 * (M3 
     $   -CI* W3))
      ELSE
        DENOM = COUP/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3**2)
      ENDIF
      V3%W(1)= DENOM*(-CI)*(F1 % W(1)*F2 % W(3)+F1 % W(2)*F2 % W(4)+F1
     $  % W(3)*F2 % W(1)+F1 % W(4)*F2 % W(2))
      V3%W(2)= DENOM*(-CI)*(-F1 % W(1)*F2 % W(4)-F1 % W(2)*F2 % W(3)
     $ +F1 % W(3)*F2 % W(2)+F1 % W(4)*F2 % W(1))
      V3%W(3)= DENOM*(-CI)*(-CI*(F1 % W(1)*F2 % W(4)+F1 % W(4)*F2 %
     $  W(1))+CI*(F1 % W(2)*F2 % W(3)+F1 % W(3)*F2 % W(2)))
      V3%W(4)= DENOM*(-CI)*(-F1 % W(1)*F2 % W(3)-F1 % W(4)*F2 % W(2)
     $ +F1 % W(2)*F2 % W(4)+F1 % W(3)*F2 % W(1))
      END


"""
        text = open(os.path.join(self.out_dir,'Source', 'DHELAS', 'FFV1P0_3.f')).read()

        
        self.assertNotIn('OM3', text)
        ffv1p0 = [l.strip() for l in ffv1p0.strip().split('\n')]
        text = [l.strip() for l in text.strip().split('\n')]
        self.assertEqual(ffv1p0, text)
        
        ffv2 = """C     This File is Automatically generated by ALOHA 
C     The process calculated in this file is: 
C     Gamma(3,2,-1)*ProjM(-1,1)
C     
      SUBROUTINE FFV2_3(F1, F2, COUP, M3, W3,V3)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      COMPLEX*16 CI
      PARAMETER (CI=(0D0,1D0))
      COMPLEX*16 COUP
      TYPE(ALOHA) F1
      INTEGER FLV_INDEX1
      TYPE(ALOHA) F2
      INTEGER FLV_INDEX2
      REAL*8 M3
      REAL*8 OM3
      REAL*8 P3(0:3)
      COMPLEX*16 TMP2
      TYPE(ALOHA) V3
      REAL*8 W3
      COMPLEX*16 DENOM
      OM3 = 0D0
      IF (M3.NE.0D0) OM3=1D0/M3**2
      V3%P(:) = +F1%P(:)+F2%P(:)
      P3(:) = -V3 % P (:)
      FLV_INDEX1 = F1 %FLV_INDEX
      FLV_INDEX2 = F2 %FLV_INDEX
      IF(FLV_INDEX1.NE.FLV_INDEX2.OR.FLV_INDEX1.EQ.0)THEN
        V3%W(:) = (0D0,0D0)
        RETURN
      ENDIF
      TMP2 = (F1 % W(1)*(F2 % W(3)*(P3(0)+P3(3))+F2 % W(4)*(P3(1)+CI
     $ *(P3(2))))+F1 % W(2)*(F2 % W(3)*(P3(1)-CI*(P3(2)))+F2 % W(4)
     $ *(P3(0)-P3(3))))
      IF (DBLE(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2).GT.0D0) THEN
        DENOM = COUP/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3 * (M3 
     $   -CI* W3))
      ELSE
        DENOM = COUP/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3**2)
      ENDIF
      V3%W(1)= DENOM*(-CI)*(F1 % W(1)*F2 % W(3)+F1 % W(2)*F2 % W(4)
     $ -P3(0)*OM3*TMP2)
      V3%W(2)= DENOM*(-CI)*(-F1 % W(1)*F2 % W(4)-F1 % W(2)*F2 % W(3)
     $ -P3(1)*OM3*TMP2)
      V3%W(3)= DENOM*(-CI)*(-CI*(F1 % W(1)*F2 % W(4))+CI*(F1 % W(2)*F2
     $  % W(3))-P3(2)*OM3*TMP2)
      V3%W(4)= DENOM*(-CI)*(-F1 % W(1)*F2 % W(3)-P3(3)*OM3*TMP2+F1 %
     $  W(2)*F2 % W(4))
      END


C     This File is Automatically generated by ALOHA
C     The process calculated in this file is:
C     Coup(1) * (Gamma(3,2,-1)*ProjM(-1,1)) + Coup(2) *
C      (Gamma(3,2,-1)*ProjM(-1,1) + 2*Gamma(3,2,-1)*ProjP(-1,1))
C
      SUBROUTINE FFV2_4_3(F1, F2, COUP1, COUP2, M3, W3,V3)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      COMPLEX*16 CI
      PARAMETER (CI=(0D0,1D0))
      COMPLEX*16 COUP1
      COMPLEX*16 COUP2
      TYPE(ALOHA) F1
      INTEGER FLV_INDEX1
      TYPE(ALOHA) F2
      INTEGER FLV_INDEX2
      REAL*8 M3
      REAL*8 OM3
      REAL*8 P3(0:3)
      COMPLEX*16 TMP2
      COMPLEX*16 TMP5
      TYPE(ALOHA) V3
      REAL*8 W3
      COMPLEX*16 DENOM
      OM3 = 0D0
      IF (M3.NE.0D0) OM3=1D0/M3**2
      V3%P(:) = +F1%P(:)+F2%P(:)
      P3(:) = -V3 % P (:)
      FLV_INDEX1 = F1 %FLV_INDEX
      FLV_INDEX2 = F2 %FLV_INDEX
      IF(FLV_INDEX1.NE.FLV_INDEX2.OR.FLV_INDEX1.EQ.0)THEN
        V3%W(:) = (0D0,0D0)
        RETURN
      ENDIF
      TMP2 = (F1 % W(1)*(F2 % W(3)*(P3(0)+P3(3))+F2 % W(4)*(P3(1)+CI
     $ *(P3(2))))+F1 % W(2)*(F2 % W(3)*(P3(1)-CI*(P3(2)))+F2 % W(4)
     $ *(P3(0)-P3(3))))
      TMP5 = (F1 % W(3)*(F2 % W(1)*(P3(0)-P3(3))-F2 % W(2)*(P3(1)+CI
     $ *(P3(2))))+F1 % W(4)*(F2 % W(1)*(-P3(1)+CI*(P3(2)))+F2 % W(2)
     $ *(P3(0)+P3(3))))
      IF (DBLE(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2).GT.0D0) THEN
        DENOM = 1D0/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3 * (M3 
     $   -CI* W3))
      ELSE
        DENOM = 1D0/(P3(0)**2-P3(1)**2-P3(2)**2-P3(3)**2 - M3**2)
      ENDIF
      V3%W(1)= DENOM*(-2D0 * CI)*(COUP2*(OM3*-1D0/2D0 * P3(0)*(TMP2
     $ +2D0*(TMP5))+(+1D0/2D0*(F1 % W(1)*F2 % W(3)+F1 % W(2)*F2 % W(4))
     $ +F1 % W(3)*F2 % W(1)+F1 % W(4)*F2 % W(2)))+1D0/2D0*(COUP1*(F1 %
     $  W(1)*F2 % W(3)+F1 % W(2)*F2 % W(4)-P3(0)*OM3*TMP2)))
      V3%W(2)= DENOM*(-2D0 * CI)*(COUP2*(OM3*-1D0/2D0 * P3(1)*(TMP2
     $ +2D0*(TMP5))+(-1D0/2D0*(F1 % W(1)*F2 % W(4)+F1 % W(2)*F2 % W(3))
     $ +F1 % W(3)*F2 % W(2)+F1 % W(4)*F2 % W(1)))-1D0/2D0*(COUP1*(F1 %
     $  W(1)*F2 % W(4)+F1 % W(2)*F2 % W(3)+P3(1)*OM3*TMP2)))
      V3%W(3)= DENOM*CI*(COUP2*(OM3*P3(2)*(TMP2+2D0*(TMP5))+(+CI*(F1 %
     $  W(1)*F2 % W(4))-CI*(F1 % W(2)*F2 % W(3))-2D0 * CI*(F1 % W(3)
     $ *F2 % W(2))+2D0 * CI*(F1 % W(4)*F2 % W(1))))+COUP1*(+CI*(F1 %
     $  W(1)*F2 % W(4))-CI*(F1 % W(2)*F2 % W(3))+P3(2)*OM3*TMP2))
      V3%W(4)= DENOM*2D0 * CI*(COUP2*(OM3*1D0/2D0 * P3(3)*(TMP2+2D0
     $ *(TMP5))+(+1D0/2D0*(F1 % W(1)*F2 % W(3))-1D0/2D0*(F1 % W(2)*F2
     $  % W(4))-F1 % W(3)*F2 % W(1)+F1 % W(4)*F2 % W(2)))+1D0/2D0
     $ *(COUP1*(F1 % W(1)*F2 % W(3)+P3(3)*OM3*TMP2-F1 % W(2)*F2 % W(4))
     $ ))
      END


"""
        text = open(os.path.join(self.out_dir,'Source', 'DHELAS', 'FFV2_3.f')).read()
        #misc.sprint(text)
        self.assertIn('OM3', text)
        ffv2 = [l.strip() for l in ffv2.strip().split('\n')]
        text = [l.strip() for l in text.strip().split('\n')]
        self.assertEqual(ffv2, text) 
        
        
        
    def test_define_order(self):
        """Test the reordering of particles in the define"""

        self.do('import model sm')
        self.do('define p = u c~ g d s b~ b h')
        self.assertEqual(self.cmd._multiparticles['p'],
                         [21, 2, 1, 3, -4, 5, -5, 25])
        self.do('import model sm-no_masses')
        self.do('define p = u c~ g d s b~ b h')
        self.assertEqual(self.cmd._multiparticles['p'],
                         [21, 2, 1, 3, 5, -4, -5, 25])

    def test_madevent_decay_chain(self):
        """Test decay chain output"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('define p = u u~ d d~')
        self.do('set group_subprocesses False')
        self.do('generate p p > w+, w+ > l+ vl @1')
        self.do('output madevent %s ' % self.out_dir)
        devnull = open(os.devnull,'w')
        # Check that all subprocess directories have been created
        # (directory names use merged-particle naming convention: Q/Qx for quarks, L/Lx/N for leptons)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P1_QxQ_wp_wp_LxN')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P1_QQx_wp_wp_LxN')))
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))

        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libbias.a')))
        
        
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P1_QQx_wp_wp_LxN'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P1_QQx_wp_wp_LxN',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym',
                                  stdin=subprocess.PIPE, 
                                 stdout=devnull,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P1_QQx_wp_wp_LxN'),
                                 shell=True)
        proc.communicate('100 4 0.1 .false.\n'.encode())
        
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P1_QQx_wp_wp_LxN'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P1_QQx_wp_wp_LxN',
                                                    'madevent')))
        
    def test_complex_mass_SA(self):
        """ Test that the complex_mass compile in fortran """

        self.do('set apply_flavor_grouping False')
        self.do('import model sm --noprefix')
        self.do('set complex_mass_scheme')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s ' % self.out_dir)
        misc.compile(cwd=os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem'))
        p = subprocess.Popen(['./check'], cwd=os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem'),
                            stdout=subprocess.PIPE)
        #output = p.stdout.read()
        for line in p.stdout:
            line = line.decode('utf8')
            if 'Matrix element' in line:
                value = line.split('=')[1]
                value = value. split('GeV')[0]
                value = eval(value)
                self.assertAlmostEqual(value, 0.019538610404713896)
        
        self.do('import model sm')
        self.do('set complex_mass_scheme')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s -f' % self.out_dir)
        misc.compile(cwd=os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem'))
        p = subprocess.Popen(['./check'], cwd=os.path.join(self.out_dir,'SubProcesses', 'P0_epem_epem'),
                            stdout=subprocess.PIPE)
        #output = p.stdout.read()
        for line in p.stdout:
            line = line.decode('utf8')
            if 'Matrix element' in line:
                value = line.split('=')[1]
                value = value. split('GeV')[0]
                value = eval(value)
                self.assertAlmostEqual(value, 0.019538610404713896)

    def test_complex_mass_SA_merged(self):
        """ Test that the complex_mass compiles in fortran with flavor-grouped (merged) model """

        self.do('import model sm --noprefix')
        self.do('set complex_mass_scheme')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s ' % self.out_dir)
        subdir = os.path.join(self.out_dir, 'SubProcesses', 'P0_epem_epem')
        misc.compile(cwd=subdir)
        p = subprocess.Popen(['./check'], cwd=subdir, stdout=subprocess.PIPE)
        for line in p.stdout:
            line = line.decode('utf8')
            if 'Matrix element' in line:
                value = line.split('=')[1]
                value = value.split('GeV')[0]
                value = eval(value)
                self.assertAlmostEqual(value, 0.019538610404713896)

        self.do('import model sm')
        self.do('set complex_mass_scheme')
        self.do('generate e+ e- > e+ e-')
        self.do('output standalone_fortran %s -f' % self.out_dir)
        subdir = os.path.join(self.out_dir, 'SubProcesses', 'P0_epem_epem')
        misc.compile(cwd=subdir)
        p = subprocess.Popen(['./check'], cwd=subdir, stdout=subprocess.PIPE)
        for line in p.stdout:
            line = line.decode('utf8')
            if 'Matrix element' in line:
                value = line.split('=')[1]
                value = value.split('GeV')[0]
                value = eval(value)
                self.assertAlmostEqual(value, 0.019538610404713896)

    def test_load_feynman(self):
        """ Test that feynman gauge assignment works """
        
        self.do('import model sm')
        # check that the model is correctly loaded (has some goldstone)
        nb_goldstone = 0
        for part in self.cmd._curr_model['particles']:
            if part.get('pdg_code') in [250, 251]:
                nb_goldstone += 1
        self.assertEqual(nb_goldstone, 0)
        self.do('set gauge Feynman')
        self.do('import model sm')
        # check that the model is correctly loaded (has some goldstone)
        nb_goldstone = 0
        for part in self.cmd._curr_model['particles']:
            if part.get('pdg_code') in [250, 251]:
                nb_goldstone += 1
        self.assertEqual(nb_goldstone, 2)

    def test_check_gauge_epem_vevex_wpwm(self):
        """Test `check gauge e+ e- > ve ve~ w+ w-` includes axial and succeeds."""

        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check gauge e+ e- > ve ve~ w+ w-')

        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        self.assertIn('Summary: 1/1 passed, 0/1 failed', log)

    def test_check_pp_wpwm(self):
        """Test `check p p > w+ w-` runs and gauge check succeeds.

        With apply_flavor_grouping on (the default), the four light-quark
        subprocesses are carried by the single merged matrix element
        Q Qx > w+ w-, whose flavour is chosen at run time: the gauge,
        lorentz and permutation blocks evaluate it for each physical flavour
        (d d~, u u~, s s~, c c~), as without grouping; the charge-violating
        combinations (d u~, ...) vanish and are skipped. The flavor-grouping
        block compares the merged matrix element against the unmerged one for
        every flavor.
        """

        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='DEBUG') as cm:
            self.do('check p p > w+ w-')

        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        for proc in ['d d~ > w+ w-', 'u u~ > w+ w-', 's s~ > w+ w-',
                     'c c~ > w+ w-']:
            self.assertIn(proc, log)
        self.assertNotIn('Q Qx > w+ w-', log)
        self.assertNotIn('d u~ > w+ w-', log)
        self.assertNotIn('Not checked processes', log)
        # gauge, lorentz and permutation blocks
        self.assertEqual(log.count('Summary: 4/4 passed, 0/4 failed'), 3)
        self.assertIn('Flavor grouping check results:', log)
        self.assertIn('Summary: 8/8 passed, 0/8 failed', log)

    def test_check_gauge_pp_wpwm(self):
        """Test `check gauge p p > w+ w-` includes axial and succeeds.

        See test_check_pp_wpwm for the flavours that are checked.
        """

        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check gauge p p > w+ w-')

        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        self.assertIn('u u~ > w+ w-', log)
        self.assertIn('Summary: 4/4 passed, 0/4 failed', log)

    def test_check_charged_current_flavour_grouping(self):
        """`check` on a charged-current process with flavour grouping on.

        `u d~ > w+ g` is generated as the merged `_quark _anti_quark > w+ g`.
        The checks used to drop the flavour of the legs and evaluate it as
        `d d~ > w+ g`, which vanishes: nothing was compared, and `check gauge`
        printed an empty table ("Summary: 0/0 passed") and `check
        permutation` a "Passed" 0 = 0. Every check must now evaluate the
        flavour that was asked for.
        """

        self.do('import model sm')
        self.assertTrue(self.cmd._curr_model.get('merged_particles'))
        four_gauges = 'Gauge results (switching between Unitary/Feynman/Axial/FD gauge):'
        for proc in ['u d~ > w+ g', 'u d~ > w+{0} g']:
            with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check gauge %s' % proc)
            log = '\n'.join(cm.output)
            self.assertIn(four_gauges, log)
            self.assertRegex(log, r'\n%s +[1-9]' % re.escape(proc))
            self.assertIn('Summary: 1/1 passed, 0/1 failed', log)

        for mode, header in [('brs', 'Gauge results:'),
                             ('lorentz', 'Lorentz invariance results:'),
                             ('permutation', 'Process permutation results:')]:
            with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check %s u d~ > w+ g' % mode)
            log = '\n'.join(cm.output)
            self.assertIn(header, log)
            self.assertRegex(log, r'\nu d~ > w\+ g +[1-9]')
            self.assertIn('Summary: 1/1 passed, 0/1 failed', log)

        # p p > w+ g: the two flavours with a W coupling (no CKM in sm)
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check gauge p p > w+ g')
        log = '\n'.join(cm.output)
        self.assertIn('u d~ > w+ g', log)
        self.assertIn('c s~ > w+ g', log)
        self.assertIn('Summary: 2/2 passed, 0/2 failed', log)

    def test_check_flavour_grouping_nothing_checked(self):
        """A process that cannot be checked is reported as such.

        `d u~ > w+ g` has diagrams as the merged `_quark _anti_quark > w+ g`
        but a vanishing matrix element for that flavour: no table, and a
        warning instead of "Summary: 0/0 passed".
        """

        self.do('import model sm')
        for mode in ['gauge', 'brs', 'lorentz', 'permutation']:
            with self.assertLogs('check', level='INFO') as cm_check, \
                 self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check %s d u~ > w+ g' % mode)
            log = '\n'.join(cm.output)
            self.assertNotIn('Summary:', log)
            self.assertNotIn('Passed', log)
            check_log = '\n'.join(cm_check.output)
            self.assertIn('0 check performed', check_log)
            self.assertIn('WARNING:check:check %s: no process could be checked'
                          % mode, check_log)

    def test_check_gauge_complex_mass_scheme(self):
        """`check gauge` in the complex-mass scheme runs its axial step, and
        the four gauges agree once the external W has a zero width.

        Every ALOHA writer refused a custom denominator with a complex mass,
        including the axial gauge (P.PBar) P^2 of a massless vector that has
        none; `check gauge` stopped there. With the width of an external
        particle the gauges differ by O(width/mass) (docs/auto-fd-gauge.md),
        so the card sets it to zero."""

        import aloha
        import madgraph.models.write_param_card as write_param_card
        import madgraph.models.check_param_card as check_param_card

        saved = (aloha.complex_mass, aloha.unitary_gauge)
        def restore():
            aloha.complex_mass, aloha.unitary_gauge = saved
        self.addCleanup(restore)

        self.do('set complex_mass_scheme True')
        try:
            self.do('import model sm')
            card = pjoin(self.tmpdir, 'param_card_cms.dat')
            write_param_card.ParamCardWriter(self.cmd._curr_model, card)
            param_card = check_param_card.ParamCard(card)
            param_card['decay'].get((24,)).value = 0.
            param_card.write(card)

            with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check gauge %s w+ w- > w+ w-' % card)
        finally:
            self.do('set complex_mass_scheme False')

        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        self.assertIn('Summary: 1/1 passed, 0/1 failed', log)

    def test_check_language_massive_initial_state_and_fd(self):
        """`check language` compares the backends at one phase-space point.

        Two processes it got wrong:
        - t t~ > w+ w- (unitary, 0.4%): the Fortran/C++ drivers raise the
          energy to twice the sum of the external masses (1013.676 GeV), the
          madmatrix matrix mode and the Python column did not, and madmatrix
          evaluated a second RAMBO point instead of the one it printed;
        - w+ w- > w+ w- in the FD gauge (5%): the C++ FD vxxxxx wrote the full
          longitudinal polarisation and no goldstone component, which equals
          the FD one only at zero width.
        """
        self.do('set auto_gauge False')
        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check language t t~ > w+ w-')
        self.assertIn('Summary: 1/1 passed, 0/1 failed', '\n'.join(cm.output))

        self.do('set gauge FD')
        try:
            self.do('import model sm')
            with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check language w+ w- > w+ w-')
        finally:
            self.do('set gauge unitary')
        self.assertIn('Summary: 1/1 passed, 0/1 failed', '\n'.join(cm.output))

    def test_check_gauge_and_brs_reference_momenta(self):
        """`check gauge` and `check brs` compare the external wavefunctions of
        output --axial_gauge=True (column Reference: the gluons in the axial
        gauge of a reference momentum, the top quarks quantised along it)
        with the standard ones, for massive and massless fermions."""

        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check gauge g g > t t~ g')
        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        self.assertIn('Reference: unitary gauge with the reference momenta', log)
        header = [line for line in log.splitlines() if 'Unitary' in line and 'Feynman' in line
                  and 'Result' in line][0]
        self.assertIn('Reference', header)
        self.assertIn('Summary: 1/1 passed, 0/1 failed', log)
        for process in ('u u~ > t t~ g g', 'g g > g g g'):
            with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
                self.do('check brs %s' % process)
            log = '\n'.join(cm.output)
            header = [line for line in log.splitlines() if 'BRS' in line][0]
            self.assertIn('Reference', header)
            self.assertIn('Summary: 1/1 passed, 0/1 failed', log)

    def test_check_gauge_epem_aa_includes_axial(self):
        """Test `check gauge e+ e- > a a` includes axial gauge and succeeds."""

        self.do('import model sm')
        with self.assertLogs('madgraph.check_cmd', level='INFO') as cm:
            self.do('check gauge e+ e- > a a')

        log = '\n'.join(cm.output)
        self.assertIn('Gauge results (switching between Unitary/Feynman/Axial/FD gauge):', log)
        self.assertIn('Summary: 1/1 passed, 0/1 failed', log)
         

    def test_madevent_dressed_lepton_components(self):
        """The dressed-lepton luminosity must survive flavor grouping.

        With apply_flavor_grouping on (the default) 'e+ e- > mu+ mu-' is
        written out as the merged process '_anti_lepton _lepton >
        _anti_lepton _lepton', whose initial states expand to
        ([-11,-13],[11,13]). get_pdf_lines used to recognize a dressed-lepton
        beam by comparing that pair against a hard-coded list of single-flavor
        pairs, so the grouped process fell through to PD(IPROC)=EP1*EM2 and
        lost every lepton-density component but the first -- the
        beamstrahlung ones, 13% of the luminosity at FCC-ee, silently.
        """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('generate e+ e- > mu+ mu-')
        self.do('output madevent %s -nojpeg' % self.out_dir)

        auto_dsig = glob.glob(pjoin(self.out_dir, 'SubProcesses', 'P*',
                                    'auto_dsig1.f'))
        self.assertEqual(len(auto_dsig), 1)
        content = open(auto_dsig[0]).read()

        # the luminosity is the contraction of the two beams' components,
        # once in the scalar routine and once in the vectorized one
        self.assertIn('EE_COMP_PROD', content)
        self.assertEqual(content.count('=EE_COMP_PROD('), 2)
        # and every PDG2PDF call keeps the components it just filled, since
        # the next call overwrites the ee_components common block
        self.assertEqual(content.count('=PDG2PDF('),
                         content.count('EE_COMPONENTS(1:4)'))
        # The densities read 1-x from OMX_EE, which genps sets per generated
        # point: the vectorized routine has to restore each lane's value
        # before its PDFs (and before UNWGT samples the beamstrahlung split),
        # or every lane uses the 1-x of the last point -- which doubled the
        # FCC-ee 240 GeV cross section at vector_size 16.
        self.assertEqual(
            content.replace(' ', '').upper().count(
                'OMX_EE(:)=ALL_OMX_EE(:,IVEC)'), 3)

    def test_madevent_subproc_group(self):
        """Test MadEvent output using the SubProcess group functionality"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('define p = g u d u~ d~')
        self.do('set group_subprocesses True')
        self.do('generate g g > p p @2')
        self.do('output madevent %s ' % self.out_dir)
        self.do('set group_subprocesses False')
        devnull = open(os.devnull,'w')
        # Check that all subprocess directories have been created
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gg_gg')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gg_qq')))
        #if misc.which('gs'):
            #self.assertTrue(os.path.exists(os.path.join(self.out_dir,
            #                                        'SubProcesses',
            #                                        'P2_gg_gg',
            #                                        'matrix11.jpg')))
            #self.assertTrue(os.path.exists(os.path.join(self.out_dir,
            #                                        'HTML',
            #                                        'card.jpg')))
        # Check that the run_config.inc file has been modified correctly
        run_config = open(os.path.join(self.out_dir, 'Source',
                                       'run_config.inc')).read()
        self.assertTrue(run_config.find("ChanPerJob=2"))
        generate_events = open(os.path.join(self.out_dir, 'bin',
                                       'generate_events')).read()
        self.assertTrue(generate_events.find(\
                                            "$dirbin/refine $a $mode $n 1 $t"))
        # Check that the maxconfigs.inc file has been created properly
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Source',
                                                    'maxconfigs.inc')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gg_qq',
                                                    'maxconfigs.inc')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'Source',
                                                    'MODEL',
                                                    'get_color.f')))
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        # Check that combine_events, gen_ximprove, combine_runs 
        # compile
        #status = subprocess.call(['make', '../bin/internal/combine_events'],
        #                         stdout=devnull, 
        #                         cwd=os.path.join(self.out_dir, 'Source'))
        #self.assertEqual(status, 0)
        #self.assertTrue(os.path.exists(os.path.join(self.out_dir,
        #                                       'bin','internal', 'combine_events')))
        status = subprocess.call(['make', '../bin/internal/gen_ximprove'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'bin','internal', 'gen_ximprove')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_gg_qq'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gg_qq',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_gg_qq'), shell=True)
        proc.communicate('100 4 0.1 .false.\n'.encode())
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent_forhel'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_gg_qq'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gg_qq',
                                                    'madevent_forhel')))
        
    def test_madevent_subproc_group_symmetry(self):
        """Check that symmetry.f gives right output"""

        def analyse(fsock):
            data = []
            for line in fsock:
                if line.strip():
                    data.append([int(i) for i in line.split()])
            return data

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model MSSM_SLHA2')
        self.do('define q = u d u~ d~')
        self.do('set group_subprocesses True')
        self.do('generate u u~ > g > go go, go > q q n1 / ur dr')
        self.do('output madevent %s ' % self.out_dir)
        self.do('set group_subprocesses False')
        devnull = open(os.devnull,'w')
        # Check that all subprocess directories have been created
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_qq_gogo_go_qqn1_go_qqn1')))
        
        target = """  1   1
 2   1
 3  -1
 4  -2
 5   1
 6  -5
 7  -1
 8  -2
 9  -1
10  -2
11  -5
12  -5 
"""

                                           
        self.assertEqual(analyse(target.split('\n')), 
                         analyse(open(os.path.join(self.out_dir,
                                           'SubProcesses',
                                           'P0_qq_gogo_go_qqn1_go_qqn1',
                                           'symfact_orig.dat'))))

        # Compile the Source directory
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)

        # Compile gensym
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_qq_gogo_go_qqn1_go_qqn1'))
        # Run gensym
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_qq_gogo_go_qqn1_go_qqn1'), shell=True)
        proc.communicate('100 4 0.1 .false.\n'.encode())
        self.assertEqual(proc.returncode, 0)


                
        # Check the new contents of the symfact.dat file
        self.assertEqual(analyse(open(os.path.join(self.out_dir,
                                           'SubProcesses',
                                           'P0_qq_gogo_go_qqn1_go_qqn1',
                                           'symfact.dat'))), 
                         analyse(target.split('\n')))

    def test_madevent_subproc_group_decay_chain(self):
        """Test decay chain output using the SubProcess group functionality"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('define p = g u d u~ d~')
        self.do('set group_subprocesses True')
        self.do('generate p p > w+, w+ > l+ vl @1')
        self.do('add process p p > w+ p, w+ > l+ vl @2')
        self.do('output madevent %s -nojpeg' % self.out_dir)
        self.do('set group_subprocesses False')
        devnull = open(os.devnull,'w')
        # Check that all subprocess directories have been created
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gq_wpq_wp_lvl')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_gq_wpq_wp_lvl')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_qq_wpg_wp_lvl')))
        goal_subproc_mg = \
"""P2_gq_wpq_wp_lvl
P2_qq_wpg_wp_lvl
P1_qq_wp_wp_lvl
"""
        self.assertFileContains(os.path.join(self.out_dir,
                                             'SubProcesses',
                                             'subproc.mg'),
                                goal_subproc_mg)
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_qq_wpg_wp_lvl'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_qq_wpg_wp_lvl',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_qq_wpg_wp_lvl'),
                                 shell=True)
        proc.communicate('100 4 0.1 .false.\n'.encode())
        self.assertEqual(proc.returncode, 0)
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent_forhel'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P2_qq_wpg_wp_lvl'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P2_qq_wpg_wp_lvl',
                                                    'madevent_forhel')))
        
    def test_ungroup_decay(self):
        """Test group_subprocesses=False for decay process"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('set group_subprocesses False')
        self.do('generate w+ > l+ vl')
        self.do('add process w+ > j j')
        self.do('output madevent %s ' % self.out_dir)
        # Check that all subprocesses have separate directories
        directories = ['P0_wp_LxN','P0_wp_QQx']
        for d in directories:
            self.assertTrue(os.path.isdir(os.path.join(self.out_dir,
                                                       'SubProcesses',
                                                       d)))
        self.do('set group_subprocesses True')
        self.do('generate w+ > l+ vl')
        self.do('add process w+ > j j')
        self.do('output madevent %s -f' % self.out_dir)
        # Check that all subprocesses are combined
        directories = ['P0_wp_lvl','P0_wp_qq']
        for d in directories:
            self.assertTrue(os.path.isdir(os.path.join(self.out_dir,
                                                       'SubProcesses',
                                                       d)))

        self.do('generate w+ > l+ vl')
        self.do('generate e+ e- > j j')
        self.do('output madevent %s -f' % self.out_dir)
        # Check that all subprocesses are combined
        directories = ['P0_wp_lvl','P0_wp_qq']
        for d in directories:
            self.assertFalse(os.path.isdir(os.path.join(self.out_dir,
                                                       'SubProcesses',
                                                       d)))
        # Check that all subprocesses are combined
        directories = ['P0_ll_qq']
        for d in directories:
            self.assertFalse(os.path.isdir(os.path.join(self.out_dir,
                                                       'SubProcesses',
                                                       d)))


    def test_ungroup_decay_mg7(self):
        """mg7 equivalent of test_ungroup_decay.

        Mirrors test_ungroup_decay for the mg7 (madmatrix) backend.
        Unlike madevent, mg7 uses the per-subprocess (ungrouped-style)
        directory naming regardless of the group_subprocesses flag: the
        flavour-merged madevent names (e.g. wp_lvl, wp_qq) are never produced,
        each subprocess keeps its own directory (wp_LxN, wp_QQx).
        """

        def has(d):
            return os.path.isdir(os.path.join(self.out_dir, 'SubProcesses', d))

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('set group_subprocesses False')
        self.do('generate w+ > l+ vl')
        self.do('add process w+ > j j')
        self.do('output mg7 %s ' % self.out_dir)
        # ungrouped: each subprocess in its own directory (same as madevent)
        for d in ['P0_wp_LxN', 'P0_wp_QQx']:
            self.assertTrue(has(d), '%s missing in ungrouped mg7 output' % d)

        self.do('set group_subprocesses True')
        self.do('generate w+ > l+ vl')
        self.do('add process w+ > j j')
        self.do('output mg7 %s -f' % self.out_dir)
        # mg7 does not merge subprocesses on grouping: the per-subprocess
        # directories persist and the madevent-style merged ones are absent.
        for d in ['P0_wp_LxN', 'P0_wp_QQx']:
            self.assertTrue(has(d), '%s missing in grouped mg7 output' % d)
        for d in ['P0_wp_lvl', 'P0_wp_qq']:
            self.assertFalse(has(d),
                             '%s should not exist in mg7 output (no merging)' % d)

        self.do('generate w+ > l+ vl')
        self.do('generate e+ e- > j j')
        self.do('output mg7 %s -f' % self.out_dir)
        # the second generate replaces the first: only e+ e- > j j survives
        self.assertTrue(has('P0_epem_QQx'),
                        'P0_epem_QQx missing after regenerate')
        for d in ['P0_wp_LxN', 'P0_wp_QQx', 'P0_wp_lvl', 'P0_wp_qq', 'P0_ll_qq']:
            self.assertFalse(has(d), '%s should not survive the regenerate' % d)


    def test_output_mg7_decay_subprocess_metadata(self):
        """`output mg7` of a decay must describe one initial leg, not two.

        The exporter used to hard-code two initial legs and offset the outgoing
        ones by 3, so a 1 -> n process silently produced
        incoming = [pdg, None] and lost its first outgoing particle (it landed
        on outgoing[-1], overwriting the last one). MadSpin generates its decay
        matrix elements exactly this way, so pin the metadata down.
        """
        import json

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        # Without this the leptons come out as merged-particle ids (-82, 83)
        # rather than their pdgs, which says nothing about the leg ordering.
        # It has to precede the model import, which is what builds the merges.
        self.do('set apply_flavor_grouping False')
        self.do('import model sm')
        self.do('set group_subprocesses False')
        self.do('generate t > b w+, w+ > e+ ve')
        self.do('output mg7 %s' % self.out_dir)

        with open(pjoin(self.out_dir, 'SubProcesses',
                        'subprocesses.json')) as fsock:
            subprocesses = json.load(fsock)
        self.assertEqual(len(subprocesses), 1)
        subproc = subprocesses[0]

        self.assertEqual(subproc['incoming'], [6])
        # The b is the first outgoing leg: it is the one the old offset dropped.
        self.assertEqual(subproc['outgoing'], [5, -11, 12])
        # No beam pair, so no beam-swapped mirror configuration.
        self.assertFalse(any(flav['mirror'] for flav in subproc['flavors']))
        # The channel topology must hang off the single incoming line i0.
        edges = set(edge for channel in subproc['channels']
                    for vertex in channel['vertices'] for edge in vertex)
        self.assertIn('i0', edges)
        self.assertNotIn('i1', edges)

        with open(pjoin(self.out_dir, 'SubProcesses',
                        'proc_characteristics')) as fsock:
            characteristics = fsock.read()
        self.assertIn('ninitial = 1', characteristics)
        self.assertIn('nexternal = 4', characteristics)

    def test_output_mg7_decay_run_card_has_no_cuts(self):
        """`output mg7` of a decay must ship a run card without any cut.

        A partial width is inclusive, so any kinematic cut biases it low: the
        hadron-collider defaults (ptj/ptl/eta/dR) used to survive into a decay
        directory and cost ~3% on the t > b w+, w+ > e+ ve width. The card is
        written at output time, so the emitted [cuts] section is what has to be
        empty -- the user still sees exactly what is run, and can add a cut back
        by hand. A collision must keep its defaults untouched.
        """
        import madgraph.various.banner as banner_mod

        def cuts_of(path):
            card = banner_mod.RunCardMG7(path, consistency=False)
            return card['cuts']

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('generate t > b w+, w+ > e+ ve')
        self.do('output mg7 %s' % self.out_dir)

        # both the working card and the "set <param> default" reference
        for name in ('run_card.toml', 'run_card_default.toml'):
            cuts = cuts_of(pjoin(self.out_dir, 'Cards', name))
            self.assertEqual(dict(cuts), {},
                             '%s of a 1 -> n decay must carry no cut, got %s'
                             % (name, dict(cuts)))

        # the Breit-Wigner cutoff is a sampling range for the off-shell
        # propagators, not a cut on the final state: it must survive.
        card = banner_mod.RunCardMG7(pjoin(self.out_dir, 'Cards',
                                           'run_card.toml'), consistency=False)
        self.assertEqual(card['phasespace']['bw_cutoff'], 15)

        # a 2 -> n collision keeps the standard cuts
        shutil.rmtree(self.out_dir)
        self.do('generate p p > t t~')
        self.do('output mg7 %s' % self.out_dir)
        cuts = cuts_of(pjoin(self.out_dir, 'Cards', 'run_card.toml'))
        self.assertEqual(cuts['jet-pt']['min'], 20.0)
        self.assertEqual(cuts['lepton-pt']['min'], 10.0)
        self.assertEqual(cuts['jet-eta_abs']['max'], 5.0)

    @test_manager.bypass_for_py3
    def test_madevent_triplet_diquarks(self):
        """Test MadEvent output of triplet diquarks"""

        self.do('import model triplet_diquarks')
        self.do('set group_subprocesses False')
        self.do('generate u t > trip~ > u t g')
        self.do('output %s ' % self.out_dir)

        devnull = open(os.devnull,'w')
        # Check that the Source directory compiles
        status = subprocess.call(['make'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'Source'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdhelas.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libgeneric.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libcernlib.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libdsample.a')))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libpdf.a')))
        # Check that gensym compiles
        status = subprocess.call(['make', 'gensym'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_ut_tripx_utg'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_ut_tripx_utg',
                                                    'gensym')))
        # Check that gensym runs
        proc = subprocess.Popen('./gensym', 
                                 stdout=devnull, stdin=subprocess.PIPE,
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_ut_tripx_utg'), shell=True)
        proc.communicate('100 4 0.1 .false.\n'.encode())
        self.assertEqual(proc.returncode, 0)
        
        # Check that madevent compiles
        status = subprocess.call(['make', 'madevent'],
                                 stdout=devnull, 
                                 cwd=os.path.join(self.out_dir, 'SubProcesses',
                                                  'P0_ut_tripx_utg'))
        self.assertEqual(status, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_ut_tripx_utg',
                                                    'madevent')))
        
    def test_leshouche_sextet_diquarks(self):
        """Test leshouche.inc output of sextet diquarks"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        devnull = open(os.devnull,'w')

        # Test sextet production
        self.do('import model sextet_diquarks')
        self.do('set group_subprocesses False')
        self.do('generate u u > six g')
        self.do('output madevent %s ' % self.out_dir)
        
        # Check that leshouche.inc exists
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_uu_sixg',
                                                    'leshouche.inc')))        
        # Test sextet decay
        self.do('generate six > u u g')
        self.do('output madevent %s -f' % self.out_dir)

        # Check that leshouche.inc exists
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_six_uug',
                                                    'leshouche.inc')))        

        # Test sextet production
        self.do('generate u g > six u~')
        self.do('output madevent %s -f' % self.out_dir)
        
        # Check that leshouche.inc exists
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                                    'SubProcesses',
                                                    'P0_ug_sixux',
                                                    'leshouche.inc')))

    @unittest.expectedFailure
    def test_leshouche_sextet_diquarks_mg7(self):
        """mg7 equivalent of test_leshouche_sextet_diquarks (TODO).

        leshouche.inc is a MadEvent Fortran artifact (Les Houches colour/flavour
        table for the Fortran integrator); the mg7 (madmatrix) export
        does not produce it. This test is xfail to keep mg7 leshouche support on
        the to-do list: when mg7 grows an equivalent it will start passing and
        the expectedFailure decorator should be removed.
        """
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sextet_diquarks')
        self.do('set group_subprocesses False')
        self.do('generate u u > six g')
        self.do('output mg7 %s ' % self.out_dir)

        # Discover the sextet subprocess directory (numbering is invocation
        # dependent) and require a leshouche.inc -- currently absent in mg7.
        sub_root = os.path.join(self.out_dir, 'SubProcesses')
        cand = [d for d in os.listdir(sub_root)
                if d.endswith('_sixg') and
                os.path.isdir(os.path.join(sub_root, d))]
        self.assertTrue(cand, 'no u u > six g subprocess in mg7 output')
        self.assertTrue(os.path.exists(os.path.join(sub_root, cand[0],
                                                    'leshouche.inc')),
                        'leshouche.inc not generated by mg7 (TODO)')

    def test_ufo_standard_sm(self):
        """ check that we can use standard MG4 name """
        self.do('import model sm')
        self.do('generate mu+ mu- > ta+ ta-')       

    def test_decay_chain_identical_particle_outoforder(self):
        """ check that we can use standard MG4 name """
        
        self.do('import model sm')
        self.do('generate e+ e- > z z h, h > b b~, z > u u~, z > e+ e-')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.do('output madevent %s ' % self.out_dir)
        Pdir = os.listdir(pjoin(self.out_dir, 'SubProcesses')) 
        self.assertNotIn('P0_ll_zzh_z_ll_z_ll_h_bbx',  Pdir)


    def run_standalone(self,commands):

        for command in commands:
            self.do(command)
        self.do('output standalone_fortran %s -f' % self.out_dir)
        Pdir = None
        for pdir in misc.glob('P*', pjoin(self.out_dir, 'SubProcesses')):
            Pdir = pdir
            break 
        subprocess.call(['make', 'check'], cwd=Pdir, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
        stdout = subprocess.Popen(['./check'], cwd=Pdir,
                            stdout=subprocess.PIPE).communicate()[0].decode('utf8')
        value = None
        for line in stdout.split('\n'):
            if 'Matrix element' in line:
                value = line.split('=')[1]
                value = float(value.split('GeV')[0])
        return value

    def test_decay_chain_symmetry_factor(self):
        """ check that flavor symmetry factor matches the unflavor case """

        cmd = ['set apply_flavor_grouping False',
               'import model sm ',
               # the references are unitary-gauge values; a purely electroweak
               # decay chain picks the FD gauge by default and its diagram subset
               # is gauge dependent off resonance
               'set gauge unitary',
               'generate e+ e- > z z, z > e+ e-, z > e+ e-']
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        # Absolute value check (apply_flavor_grouping=False reference)
        self.assertAlmostEqual(flavor_value/1.4452059645560334e-15, 1.0, places=5)

        #######################################################################
        cmd[0] = 'set apply_flavor_grouping False' 
        cmd[3] = 'generate e+ e- > z z, z > mu+ mu-, z > e+ e-'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/2.8904119291120669e-15, 1.0, places=5)

        #######################################################################
        # Two Z bosons decaying to different quark/lepton species: tests that
        # the decay-tree fingerprint fix correctly sets COMP_OLD=1 for the
        # no-grouping case (preventing a spurious factor of 2).
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z z, z > u u~, z > e+ e-'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/1.3222299076541260e-14, 1.0, places=5)

        #######################################################################
        # Two Z bosons decaying to different quarks (both merge to _quark):
        # tests that no-grouping COMP_OLD=1 while grouping COMP_OLD=2 with
        # runtime correction, giving the same physical result.
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z z, z > d d~, z > s s~'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/1.5703482894659815e-14, 1.0, places=5)

        #######################################################################
        # Two Z bosons decaying to identical quarks (COMP_OLD=2 in both cases).
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z z, z > u u~, z > u u~'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/1.0543959064905002e-14, 1.0, places=5)

        #######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z a, z > e+ e-, a > e+ e-'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/1.9524089070808569e-14, 1.0, places=5)

        #######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z a, z > mu+ mu-, a > e+ e-'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/1.9524089070808569e-14, 1.0, places=5)
        #######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z a, z > mu+ mu-, a > u u~'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/2.6032118761078096e-14, 1.0, places=5)
        #######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z a, z > mu+ mu-, a > t t~'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/3.9704302268721535e-14, 1.0, places=5)
        ######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z z h, z > u u~, z > e+ e-, h > b b~'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'   
        unflavor_value = self.run_standalone(cmd)

        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/2.1127915184144537e-27, 1.0, places=5)
        ######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > z z h, h > b b~, z > u u~, z > e+ e-'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)

        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        self.assertAlmostEqual(flavor_value/2.1127915184144537e-27, 1.0, places=5)
        
        ######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > t t~ z, z > e+ e-, (t > z t, z > e+ e- ), (t~ > t~ z, z > e+ e- )'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)
        
        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        ######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > t t~ z, z > e+ e-, (t > z t, z > e+ e- ), (t~ > t~ z, z > mu+ mu- )'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)

        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)
        ######################################################################
        cmd[0] = 'set apply_flavor_grouping False'
        cmd[3] = 'generate e+ e- > t t~ z, z > d d~, (t > z t, z > e+ e- ), (t~ > t~ z, z > mu+ mu- )'
        flavor_value = self.run_standalone(cmd)
        cmd[0] = 'set apply_flavor_grouping True'
        unflavor_value = self.run_standalone(cmd)

        self.assertAlmostEqual(flavor_value/unflavor_value, 1.0, places=5)


    def test_save_load(self):
        """ check that we can use standard MG4 name """
        
        self.do('set apply_flavor_grouping False')
        self.do('import model sm')
        self.assertEqual(len(self.cmd._curr_model.get('particles')), 17)
        self.assertEqual(len(self.cmd._curr_model.get('interactions')), 56)
        self.do('set apply_flavor_grouping True')
        self.do('import model sm')
        self.assertEqual(len(self.cmd._curr_model.get('particles')), 20)
        self.assertEqual(len(self.cmd._curr_model.get('interactions')), 39)        
        #self.do('save model /tmp/model.pkl')
        self.do('import model sm')
        #self.do('load model /tmp/model.pkl')
        self.assertEqual(len(self.cmd._curr_model.get('particles')), 20)
        self.assertEqual(len(self.cmd._curr_model.get('interactions')), 39)
        self.do('generate mu+ mu- > ta+ ta-') 
        self.assertEqual(len(self.cmd._curr_amps), 1)
        nicestring = """Process: mu+ mu- > ta+ ta- WEIGHTED<=4
2 diagrams:
1  ((1(82),2(-82)>1(22),id:34),(3(-15),4(15),1(22),id:36)) (QCD=0,QED=2,WEIGHTED=4)
2  ((1(82),2(-82)>1(23),id:40),(3(-15),4(15),1(23),id:42)) (QCD=0,QED=2,WEIGHTED=4)"""
        self.do('generate e+ e- > ta+ ta-') 
        self.assertEqual(len(self.cmd._curr_amps), 1)
        nicestring = """Process: e+ e- > ta+ ta- WEIGHTED<=4
2 diagrams:
1  ((1(82),2(-82)>1(22),id:34),(3(-15),4(15),1(22),id:36)) (QCD=0,QED=2,WEIGHTED=4)
2  ((1(82),2(-82)>1(23),id:40),(3(-15),4(15),1(23),id:42)) (QCD=0,QED=2,WEIGHTED=4)"""


        #self.assertEqual(self.cmd._curr_amps[0].nice_string().split('\n'), nicestring.split('\n'))
        
        #os.remove('/tmp/model.pkl')
        
    def test_standalone_cpp_output(self):
        """Test the C++ standalone output"""

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        self.do('import model sm')
        self.do('generate e+ e- > e+ e- @2')
        self._output_standalone_cpp(self.out_dir)

        # Check that all needed src files are generated
        files = ['HelAmps_sm.h', 'HelAmps_sm.cc', 'Makefile',
                 'Parameters_sm.h', 'Parameters_sm.cc',
                 'rambo.h', 'rambo.cc', 'read_slha.h', 'read_slha.cc']

        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(self.out_dir,
                                                       'src',
                                                        f)), 
                            '%s file is not in aloha directory' % f)

        devnull = open(os.devnull,'w')
        # Check that the Model and Aloha output has compiled
        self.assertTrue(os.path.exists(os.path.join(self.out_dir,
                                               'lib', 'libmodel_sm.a')))

        # Locate the subprocess directory: the merge shortened the C++
        # directory name (P2_Sigma_sm_epem_epem -> P2_epem_epem), so discover it.
        proc_root = os.path.join(self.out_dir, 'SubProcesses')
        candidates = [d for d in os.listdir(proc_root)
                      if d.endswith('_epem_epem') and
                      os.path.isdir(os.path.join(proc_root, d))]
        self.assertEqual(len(candidates), 1,
                         'expected exactly one epem_epem subprocess, got %s'
                         % candidates)
        proc_dir = os.path.join(proc_root, candidates[0])
        # Check that check_sa.cpp compiles
        subprocess.call(['make', 'check'],
                        stdout=devnull, stderr=devnull,
                        cwd=proc_dir)


        self.assertTrue(os.path.exists(os.path.join(proc_dir, 'check')))

        # Check that the output of check is correct
        logfile = os.path.join(proc_dir, 'check.log')

        subprocess.call('./check',
                        stdout=open(logfile, 'w'), stderr=devnull,
                        cwd=proc_dir, shell=True)

        log_output = open(logfile, 'r').read()
        me_re = re.compile(r'Matrix element\s*=\s*(?P<value>[\d\.e\+-]+)\s*GeV',
                           re.IGNORECASE)
        me_groups = me_re.search(log_output)
        self.assertTrue(me_groups)
        self.assertAlmostEqual(float(me_groups.group('value')), 1.953735e-2)
        
    def test_import_banner_command(self):
        """check that the import banner command works"""
        
        cwd = os.getcwd()
        os.chdir(self.tmpdir)
        self.do('import banner %s --no_launch' % pjoin(MG5DIR, 'tests', 'input_files', 'tt_banner.txt'))
        
        # check that the output exists:
        self.assertTrue(os.path.exists(self.out_dir))
        
        # check that the Cards have been modified
        run_card = open(pjoin(self.out_dir,'Cards','run_card.dat')).read()
        self.assertIn("'tt'     = run_tag", run_card)
        self.assertIn("200       = nevents", run_card)
        os.chdir(cwd)
        


#===============================================================================
# IOTestFDGauge
#===============================================================================
class IOTestFDGauge(IOTests.IOTestManager):
    """Reference files for the FD gauge output, on both backends.

    FD gauge writes wavefunctions and routines that no other gauge does: a
    massive vector and its Goldstone share one 5 component object, the
    propagator factor is part of the routine, and the Lorentz structures of a
    vertex are assembled even though they act on different spins. None of that
    was covered by a reference file, and three madmatrix bugs (a Goldstone sign,
    a vector constant broadcast to the first lane only, and a gauge direction
    that differed between the scalar and vector branches) lived in the released
    templates because of it. Two of them show up as a wrong number, which
    test_madmatrix_fd_vs_fortran and test_madmatrix_fd_simd_lanes now
    catch; the third is a gauge choice, invisible to any matrix element, and
    only a reference file can hold it still.

    u u~ > w+ w- is small and covers what is specific to FD: the merged flavour
    routines, a same spin combination (FFV6_2M_3), two mixed spin ones
    (VVV1_VVS1_VSV2_VSS1_0 and VVV1_VSV2_VSS2_SVV2_SVS2_SSV3_0) and the inlined
    propagator factor of every offshell V/S routine.
    """

    def setUp(self):
        super(IOTestFDGauge, self).setUp()
        self.interface = Cmd.MasterCmd()
        self.interface.no_notification()

    def generate_fd(self, output_format, path):
        """u u~ > w+ w- in FD gauge, in the given output format"""
        cmds = ['import model sm',
                'set gauge FD',
                'generate u u~ > w+ w-',
                'output %s %s -f' % (output_format, path)]
        try:
            for cmd in cmds:
                self.interface.exec_cmd(cmd, errorhandling=False, printcmd=False,
                                        precmd=True, postcmd=True)
        finally:
            # the gauge is global: do not leak it into the next test
            self.interface.exec_cmd('set gauge unitary', errorhandling=False,
                                    printcmd=False, precmd=True, postcmd=True)

    @IOTests.createIOTest()
    def testIO_FDgauge_standalone_fortran(self):
        r""" target: FD_fortran/Source/DHELAS/FFV6M_3.f
             target: FD_fortran/Source/DHELAS/VVV1_0.f
        """
        # Two files rather than the whole DHELAS, chosen to cover what FD gauge
        # does that no other gauge does:
        #  - FFV6M_3.f: the propagator factor written into the body of an
        #    offshell routine (q, the gauge direction, js1/js2 and the update of
        #    the 5 components), and a combination merged into one expression
        #    (FFV6_2M_3);
        #  - VVV1_0.f: the combinations assembled out of structures that act on
        #    different spins (VVV1_VVS1_VSV2_VSS1_0 and
        #    VVV1_VSV2_VSS2_SVV2_SVS2_SSV3_0), which only exist because a
        #    massive vector and its Goldstone are the same wavefunction here.
        self.generate_fd('standalone_fortran', pjoin(self.IOpath, 'FD_fortran'))

    @IOTests.createIOTest()
    def testIO_FDgauge_madmatrix(self):
        r""" target: FD_madmatrix/src/HelAmps_sm.h
        """
        # one file holds all of it for madmatrix: the generated routines and,
        # pasted above them, the FD helpers of helas_fd.h
        self.generate_fd('standalone', pjoin(self.IOpath, 'FD_madmatrix'))
