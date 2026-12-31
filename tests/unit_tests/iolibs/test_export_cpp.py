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
"""Unit test library for the C++ export routines"""

from __future__ import absolute_import
import copy
import fractions
import os
import re
import shutil
import subprocess
import tempfile
from tests import test_manager

import tests.unit_tests as unittest

import aloha
import aloha.aloha_writers as aloha_writers
import aloha.create_aloha as create_aloha

import madgraph.iolibs.export_cpp as export_cpp
import madgraph.iolibs.export_mg7 as export_mg7
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.file_writers as writers
import madgraph.iolibs.helas_call_writers as helas_call_writer
import madgraph.models.import_ufo as import_ufo
import madgraph.iolibs.save_load_object as save_load_object
import madgraph.iolibs.group_subprocs as group_subprocs

import madgraph.core.base_objects as base_objects
import madgraph.core.color_algebra as color
import madgraph.core.color_amp as color_amp
import madgraph.core.helas_objects as helas_objects
import madgraph.core.diagram_generation as diagram_generation

import madgraph.various.misc as misc
import madgraph.models.check_param_card as check_param_card

from madgraph import MG5DIR

import tests.unit_tests.core.test_helas_objects as test_helas_objects
import tests.unit_tests.iolibs.test_file_writers as test_file_writers

pjoin = os.path.join

#===============================================================================
# CPPTemplateWriterTest
#===============================================================================
class CPPTemplateWriterTest(unittest.TestCase, test_file_writers.CheckFileCreate):
    """The C++ process templates and the CPPWriter (formerly IOExportPythia8Test,
    whose setUp built a Pythia 8 process exporter that none of these tests
    used: 'output pythia8' is gone from MadGraph7)."""

    created_files = ['cppprocess.cc']

    def assertFileContains(self,*args,**opts):
        """Use the assertFileContains of test_file_writers."""
        return test_file_writers.CheckFileCreate.assertFileContains(
                                                               self,*args,**opts)

    def test_cpp_wavefunction_template_has_flavor_mask_placeholders(self):
        template = open(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files',
                              'cpp_process_wavefunctions.inc')).read()
        self.assertIn('%(flavor_mask_decl)s', template)
        self.assertIn('%(flavor_mask_setup)s', template)

    tearDown = test_file_writers.CheckFileCreate.clean_files




    def test_cppwriter_with_ifdefs(self):
        input_string = "hello"
        input_string ="""#include "CPPProcess.h"

  //--------------------------------------------------------------------------

  CPPProcess::CPPProcess( bool verbose, /* clang-format off */
                          bool debug )
    : m_verbose( verbose )
    , m_debug( debug )
#ifndef MADMATRIX_GPUIMPL
    , m_pars( 0 )
#endif
    , m_masses()
  {
    // Helicities for the process [NB do keep 'static' for this constexpr array, see issue #283]
    // *** NB There is no automatic check yet that these are in the same order as Fortran! #569 ***
    static constexpr short tHel[ncomb][npar] = {
      { -1, -1, -1, 1 },
      { -1, -1, -1, -1 },
      { -1, -1, 1, 1 },
      { -1, -1, 1, -1 },
      { -1, 1, -1, 1 },
      { -1, 1, -1, -1 },
      { -1, 1, 1, 1 },
      { -1, 1, 1, -1 },
      { 1, -1, -1, 1 },
      { 1, -1, -1, -1 },
      { 1, -1, 1, 1 },
      { 1, -1, 1, -1 },
      { 1, 1, -1, 1 },
      { 1, 1, -1, -1 },
      { 1, 1, 1, 1 },
      { 1, 1, 1, -1 } };
    static constexpr short tFlavors[nmaxflavor][npar] = {
      { 20, 20, 5, 5 } };
#ifdef MADMATRIX_GPUIMPL
    gpuMemcpyToSymbol( cHel, tHel, ncomb * npar * sizeof( short ) );
    gpuMemcpyToSymbol( cFlavors, tFlavors, nmaxflavor * npar * sizeof( short ) );
#else
    memcpy( cHel, tHel, ncomb * npar * sizeof( short ) );
    memcpy( cFlavors, tFlavors, nmaxflavor * npar * sizeof( short ) );
#endif

    // Enable SIGFPE traps for Floating Point Exceptions
#ifdef MADMATRIX_DEBUG
    fpeEnable();
#endif
  }

  //--------------------------------------------------------------------------

  int                                          // output: nGoodHel (the number of good helicity combinations out of ncomb)
  sigmaKin_setGoodHel( const bool* isGoodHel ) // input: isGoodHel[ncomb] - host array (CUDA and C++)
  {
    int nGoodHel = 0;
    int goodHel[ncomb] = { 0 }; // all zeros https://en.cppreference.com/w/c/language/array_initialization#Notes
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      //std::cout << "sigmaKin_setGoodHel ihel=" << ihel << ( isGoodHel[ihel] ? " true" : " false" ) << std::endl;
      if( isGoodHel[ihel] )
      {
        goodHel[nGoodHel] = ihel;
        nGoodHel++;
      }
    }
#ifdef MADMATRIX_GPUIMPL
    gpuMemcpyToSymbol( dcNGoodHel, &nGoodHel, sizeof( int ) );
    gpuMemcpyToSymbol( dcGoodHel, goodHel, ncomb * sizeof( int ) );
#endif
    cNGoodHel = nGoodHel;
    for( int ihel = 0; ihel < ncomb; ihel++ ) cGoodHel[ihel] = goodHel[ihel];
    return nGoodHel;
  }

  //--------------------------------------------------------------------------

#ifdef MADMATRIX_GPUIMPL
  __global__ void
  add_and_select_hel( int* allselhel,          // output: helicity selection[nevt]
                      const fptype* allrndhel, // input: random numbers[nevt] for helicity selection
                      fptype* ghelAllMEs,      // input/tmp: allMEs for nGoodHel <= ncomb individual/runningsum helicities (index is ighel)
                      fptype* allMEs,          // output: allMEs[nevt], final sum over helicities
                      const int nevt )         // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
  {
    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread)
    // Compute the sum of MEs over all good helicities (defer this after the helicity loop to avoid breaking streams parall>
    for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
    {
      allMEs[ievt] += ghelAllMEs[ighel * nevt + ievt];
      ghelAllMEs[ighel * nevt + ievt] = allMEs[ievt]; // reuse the buffer to store the running sum for helicity selection
    }
    // Event-by-event random choice of helicity #403
    //printf( "select_hel: ievt=%4d rndhel=%f\n", ievt, allrndhel[ievt] );
    for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
    {
      if( allrndhel[ievt] < ( ghelAllMEs[ighel * nevt + ievt] / allMEs[ievt] ) )
      {
        const int ihelF = dcGoodHel[ighel] + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
        allselhel[ievt] = ihelF;
        //printf( "select_hel: ievt=%4d ihel=%4d\n", ievt, ihelF );
        break;
      }
    }
    return;
  }
#endif

  //--------------------------------------------------------------------------"""

        writer = writers.CPPWriter(self.give_pos('cppprocess.cc'))
        writer.write(input_string)
        goal_string = """#include "CPPProcess.h"

  //--------------------------------------------------------------------------

  CPPProcess::CPPProcess( bool verbose, /* clang-format off */
                          bool debug )
    : m_verbose( verbose )
    , m_debug( debug )
#ifndef MADMATRIX_GPUIMPL
    , m_pars( 0 )
#endif
    , m_masses()
  {
    // Helicities for the process [NB do keep 'static' for this constexpr array, see issue #283]
    // *** NB There is no automatic check yet that these are in the same order as Fortran! #569 ***
    static constexpr short tHel[ncomb][npar] = {
      { -1, -1, -1, 1 },
      { -1, -1, -1, -1 },
      { -1, -1, 1, 1 },
      { -1, -1, 1, -1 },
      { -1, 1, -1, 1 },
      { -1, 1, -1, -1 },
      { -1, 1, 1, 1 },
      { -1, 1, 1, -1 },
      { 1, -1, -1, 1 },
      { 1, -1, -1, -1 },
      { 1, -1, 1, 1 },
      { 1, -1, 1, -1 },
      { 1, 1, -1, 1 },
      { 1, 1, -1, -1 },
      { 1, 1, 1, 1 },
      { 1, 1, 1, -1 } };
    static constexpr short tFlavors[nmaxflavor][npar] = {
      { 20, 20, 5, 5 } };
#ifdef MADMATRIX_GPUIMPL
    gpuMemcpyToSymbol( cHel, tHel, ncomb * npar * sizeof( short ) );
    gpuMemcpyToSymbol( cFlavors, tFlavors, nmaxflavor * npar * sizeof( short ) );
#else
    memcpy( cHel, tHel, ncomb * npar * sizeof( short ) );
    memcpy( cFlavors, tFlavors, nmaxflavor * npar * sizeof( short ) );
#endif

    // Enable SIGFPE traps for Floating Point Exceptions
#ifdef MADMATRIX_DEBUG
    fpeEnable();
#endif
  }

  //--------------------------------------------------------------------------

  int                                          // output: nGoodHel (the number of good helicity combinations out of ncomb)
  sigmaKin_setGoodHel( const bool* isGoodHel ) // input: isGoodHel[ncomb] - host array (CUDA and C++)
  {
    int nGoodHel = 0;
    int goodHel[ncomb] = { 0 }; // all zeros https://en.cppreference.com/w/c/language/array_initialization#Notes
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      //std::cout << "sigmaKin_setGoodHel ihel=" << ihel << ( isGoodHel[ihel] ? " true" : " false" ) << std::endl;
      if( isGoodHel[ihel] )
      {
        goodHel[nGoodHel] = ihel;
        nGoodHel++;
      }
    }
#ifdef MADMATRIX_GPUIMPL
    gpuMemcpyToSymbol( dcNGoodHel, &nGoodHel, sizeof( int ) );
    gpuMemcpyToSymbol( dcGoodHel, goodHel, ncomb * sizeof( int ) );
#endif
    cNGoodHel = nGoodHel;
    for( int ihel = 0; ihel < ncomb; ihel++ ) cGoodHel[ihel] = goodHel[ihel];
    return nGoodHel;
  }

  //--------------------------------------------------------------------------

#ifdef MADMATRIX_GPUIMPL
  __global__ void
  add_and_select_hel( int* allselhel,          // output: helicity selection[nevt]
                      const fptype* allrndhel, // input: random numbers[nevt] for helicity selection
                      fptype* ghelAllMEs,      // input/tmp: allMEs for nGoodHel <= ncomb individual/runningsum helicities (index is ighel)
                      fptype* allMEs,          // output: allMEs[nevt], final sum over helicities
                      const int nevt )         // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
  {
    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread)
    // Compute the sum of MEs over all good helicities (defer this after the helicity loop to avoid breaking streams parall>
    for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
    {
      allMEs[ievt] += ghelAllMEs[ighel * nevt + ievt];
      ghelAllMEs[ighel * nevt + ievt] = allMEs[ievt]; // reuse the buffer to store the running sum for helicity selection
    }
    // Event-by-event random choice of helicity #403
    //printf( "select_hel: ievt=%4d rndhel=%f
", ievt, allrndhel[ievt] );
    for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
    {
      if( allrndhel[ievt] < ( ghelAllMEs[ighel * nevt + ievt] / allMEs[ievt] ) )
      {
        const int ihelF = dcGoodHel[ighel] + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
        allselhel[ievt] = ihelF;
        //printf( "select_hel: ievt=%4d ihel=%4d
", ievt, ihelF );
        break;
      }
    }
    return;
  }
#endif

  //--------------------------------------------------------------------------"""

        self.assertFileContains('cppprocess.cc', goal_string)


class IOExportMatchBox(unittest.TestCase,
                         test_file_writers.CheckFileCreate):
    """Test class for the export v4 module"""

    def setUp(self):

        if not hasattr(self, 'model'):
            self.mymodel = base_objects.Model()
            self.mymatrixelement = helas_objects.HelasMatrixElement()


        test_file_writers.CheckFileCreate.clean_files

        # Set up model
        mypartlist = base_objects.ParticleList()
        myinterlist = base_objects.InteractionList()

        # u and c quarkd and their antiparticles
        mypartlist.append(base_objects.Particle({'name':'u',
                      'antiname':'u~',
                      'spin':2,
                      'color':3,
                      'mass':'ZERO',
                      'width':'ZERO',
                      'texname':'u',
                      'antitexname':'\bar u',
                      'line':'straight',
                      'charge':2. / 3.,
                      'pdg_code':2,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        u = mypartlist[len(mypartlist) - 1]
        antiu = copy.copy(u)
        antiu.set('is_part', False)

        mypartlist.append(base_objects.Particle({'name':'c',
                      'antiname':'c~',
                      'spin':2,
                      'color':3,
                      'mass':'MC',
                      'width':'ZERO',
                      'texname':'c',
                      'antitexname':'\bar c',
                      'line':'straight',
                      'charge':2. / 3.,
                      'pdg_code':4,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        c = mypartlist[len(mypartlist) - 1]
        antic = copy.copy(c)
        antic.set('is_part', False)

        # A gluon
        mypartlist.append(base_objects.Particle({'name':'g',
                      'antiname':'g',
                      'spin':3,
                      'color':8,
                      'mass':'ZERO',
                      'width':'ZERO',
                      'texname':'g',
                      'antitexname':'g',
                      'line':'curly',
                      'charge':0.,
                      'pdg_code':21,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))

        g = mypartlist[len(mypartlist) - 1]

        # A photon
        mypartlist.append(base_objects.Particle({'name':'Z',
                      'antiname':'Z',
                      'spin':3,
                      'color':1,
                      'mass':'MZ',
                      'width':'WZ',
                      'texname':'Z',
                      'antitexname':'Z',
                      'line':'wavy',
                      'charge':0.,
                      'pdg_code':23,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        z = mypartlist[len(mypartlist) - 1]

        # A gluino
        mypartlist.append(base_objects.Particle({'name':'go',
                      'antiname':'go',
                      'spin':2,
                      'color':8,
                      'mass':'MGO',
                      'width':'WGO',
                      'texname':'go',
                      'antitexname':'go',
                      'line':'straight',
                      'charge':0.,
                      'pdg_code':1000021,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))

        go = mypartlist[len(mypartlist) - 1]

        # A sextet diquark
        mypartlist.append(base_objects.Particle({'name':'six',
                      'antiname':'six~',
                      'spin':1,
                      'color':6,
                      'mass':'MSIX',
                      'width':'WSIX',
                      'texname':'six',
                      'antitexname':'sixbar',
                      'line':'straight',
                      'charge':4./3.,
                      'pdg_code':6000001,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))

        six = mypartlist[len(mypartlist) - 1]
        antisix = copy.copy(six)
        antisix.set('is_part', False)
        

        # Gluon couplings to quarks
        myinterlist.append(base_objects.Interaction({
                      'id': 1,
                      'particles': base_objects.ParticleList(\
                                            [antiu, \
                                             u, \
                                             g]),
                      'color': [color.ColorString([color.T(2, 1, 0)])],
                      'lorentz':['FFV1'],
                      'couplings':{(0, 0):'GC_10'},
                      'orders':{'QCD':1}}))

        # Gamma couplings to quarks
        myinterlist.append(base_objects.Interaction({
                      'id': 2,
                      'particles': base_objects.ParticleList(\
                                            [antiu, \
                                             u, \
                                             z]),
                      'color': [color.ColorString([color.T(1, 0)])],
                      'lorentz':['FFV2', 'FFV5'],
                      'couplings':{(0,0): 'GC_35', (0,1): 'GC_47'},
                      'orders':{'QED':1}}))

        # Gluon couplings to gluinos
        myinterlist.append(base_objects.Interaction({
                      'id': 3,
                      'particles': base_objects.ParticleList(\
                                            [go, \
                                             go, \
                                             g]),
                      'color': [color.ColorString([color.f(0,1,2)])],
                      'lorentz':['FFV1'],
                      'couplings':{(0, 0):'GC_8'},
                      'orders':{'QCD':1}}))

        # Sextet couplings to quarks
        myinterlist.append(base_objects.Interaction({
                      'id': 4,
                      'particles': base_objects.ParticleList(\
                                            [u, \
                                             u, \
                                             antisix]),
                      'color': [color.ColorString([color.K6Bar(2, 0, 1)])],
                      'lorentz':['FFS1'],
                      'couplings':{(0,0): 'GC_24'},
                      'orders':{'QSIX':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 5,
                      'particles': base_objects.ParticleList(\
                                            [antiu, \
                                             antiu, \
                                             six]),
                      'color': [color.ColorString([color.K6(2, 0, 1)])],
                      'lorentz':['FFS1'],
                      'couplings':{(0,0): 'GC_24'},
                      'orders':{'QSIX':1}}))

        self.mymodel.set('particles', mypartlist)
        self.mymodel.set('interactions', myinterlist)
        self.mymodel.set('name', 'sm')

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':-2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':2,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':-2,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                       'model':self.mymodel,
                                       'orders':{'QSIX':0}})
        
        myamplitude = diagram_generation.Amplitude({'process': myproc})

        self.mymatrixelement = helas_objects.HelasMultiProcess(myamplitude)

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':4,
                                           'state':False,
                                           'number' : 1}))
        myleglist.append(base_objects.Leg({'id':-4,
                                         'state':False,
                                           'number' : 2}))
        myleglist.append(base_objects.Leg({'id':4,
                                         'state':True,
                                           'number' : 3}))
        myleglist.append(base_objects.Leg({'id':-4,
                                         'state':True,
                                           'number' : 4}))

        myproc = base_objects.Process({'legs':myleglist,
                                       'model':self.mymodel,
                                       'orders':{'QSIX':0}})

        self.mymatrixelement.get('matrix_elements')[0].\
                                               get('processes').append(myproc)

        self.mycppwriter = helas_call_writer.CPPUFOHelasCallWriter(self.mymodel)
    
#         self.pythia8_exporter = export_cpp.ProcessExporterMatchbox(\
#             self.mymatrixelement, self.mycppwriter,
#             process_string = "q q~ > q q~")
#         
#         self.cpp_exporter = export_cpp.ProcessExporterCPP(\
#             self.mymatrixelement, self.mycppwriter,
#             process_string = "q q~ > q q~")

    tearDown = test_file_writers.CheckFileCreate.clean_files

    def test_fail_on_process_cc_file_uu_six(self):
        """Test writing the .cc Pythia file for u u > six"""

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':2,
                                           'state':False,
                                           'number' : 1}))
        myleglist.append(base_objects.Leg({'id':2,
                                           'state':False,
                                           'number' : 2}))
        myleglist.append(base_objects.Leg({'id':6000001,
                                           'number' : 3}))

        myproc = base_objects.Process({'legs':myleglist,
                                       'model':self.mymodel})

        myamplitude = diagram_generation.Amplitude({'process': myproc})

        mymatrixelement = helas_objects.HelasMultiProcess(myamplitude)

        exporter = export_cpp.OneProcessExporterMatchbox( mymatrixelement, self.mycppwriter, process_string="q q > six")
        
        self.assertRaises(export_cpp.OneProcessExporterCPP.ProcessExporterCPPError,
                          exporter.write_process_cc_file,
                          writers.CPPWriter(self.give_pos('test.cc')))

                          
    def test_write_match_go_process_cc_file(self):
        """Test writing the .cc C++ standalone file for u u~ > go go"""

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':-2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':1000021,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':1000021,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                       'model':self.mymodel})
        
        myamplitude = diagram_generation.Amplitude({'process': myproc})

        matrix_element = helas_objects.HelasMultiProcess(myamplitude)
        matrix_element.get('matrix_elements')[0].set('has_mirror_process',
                                                     True)

        exporter = export_cpp.OneProcessExporterMatchbox(matrix_element,
                                                 self.mycppwriter)

        exporter.write_process_cc_file(\
                  writers.CPPWriter(self.give_pos('test.cc')))

        goal_string = """int CPPProcess::colorstring(int i, int j) 
{
  static const double res[2][5] = {{3, 4, 2, 1, 0}, {4, 3, 2, 1, 0}}; 
  return res[i][j]; 
}"""

        #print open(self.give_pos('test.cc')).read()
        self.assertFileContains('test.cc', goal_string, partial=True)


class BrokenSymmetryCPPExportTest(unittest.TestCase):
    """Ensure C++ exporter receives decay-aware broken symmetry metadata."""

    def _make_process(self, model, initial_ids, final_ids, decays):
        legs = base_objects.LegList()
        for i, pid in enumerate(initial_ids + final_ids, 1):
            legs.append(base_objects.Leg({'id': pid,
                                          'state': i > len(initial_ids),
                                          'number': i}))
        process = base_objects.Process({'legs': legs,
                                        'model': model,
                                        'is_decay_chain': bool(decays)})
        decay_chains = base_objects.ProcessList()
        for parent_id, decay_finals in decays:
            decay_legs = base_objects.LegList([base_objects.Leg({'id': parent_id,
                                                                 'state': False,
                                                                 'number': 1})])
            for j, pid in enumerate(decay_finals, 2):
                decay_legs.append(base_objects.Leg({'id': pid,
                                                    'state': True,
                                                    'number': j}))
            decay_chains.append(base_objects.Process({'legs': decay_legs,
                                                      'model': model,
                                                      'is_decay_chain': True}))
        process.set('decay_chains', decay_chains)
        return process

    def test_cpp_export_decay_chain_broken_symmetry_metadata(self):
        model = import_ufo.import_model('sm')
        decay_process = self._make_process(model, [2, -2], [23, 23],
                                           [(23, [1, -1]), (23, [4, -4])])
        sym_data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(decay_process, 2)
        replace_dict = {
            'process_lines': '',
            'model_name': 'sm',
            'initProc_lines': '',
            'refreshMasses_lines': '',
            'reset_jamp_lines': '',
            'sigmaKin_lines': '',
            'sigmaHat_lines': 'return 0.;',
            'all_sigmaKin': '',
            'nexternal': 6,
            'nincoming': 2,
            'broken_sym_ncomponents': sym_data['ncomponents'],
            'broken_sym_nentries': sym_data['nentries'],
            'broken_sym_component_starts': ",".join(str(v) for v in sym_data['component_starts']),
            'broken_sym_component_ends': ",".join(str(v) for v in sym_data['component_ends']),
            'broken_sym_component_old_factors': ",".join(str(v) for v in sym_data['component_old_factors']),
            'broken_sym_pid_list': ",".join(str(v) for v in sym_data['pid_list']),
            'broken_sym_block_starts': ",".join(str(v) for v in sym_data['block_starts']),
            'broken_sym_block_lengths': ",".join(str(v) for v in sym_data['block_lengths']),
            'ident_cross_function': ''
        }
        template_path = pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files',
                              'cpp_process_function_definitions.inc')
        with open(template_path) as stream:
            rendered = stream.read() % replace_dict
        self.assertIn('const int n_components = 3;', rendered)
        self.assertIn('const int comp_old[n_components] = {1,1,1};', rendered)
        self.assertIn('const int block_len[n_entries] = {2,2,1,1,1,1};', rendered)


#===============================================================================
# DDMColorFlowMG7Test
#===============================================================================
class DDMColorFlowMG7Test(unittest.TestCase):
    """The mg7 exporter picks a color flow among the (n-1)! trace structures
    even when the color sum runs on the (n-2)! DDM ones, so everything which
    indexes a color flow must be built on the trace basis. Switching the color
    basis changes how the jamps are computed, never which color flows exist,
    so none of it may depend on the mode."""

    def get_exporter(self, ids, ddm, cls=None):
        """The mg7 exporter for the all-gluon process with npar = len(ids),
        built with or without the DDM color basis. `cls` selects a subclass
        (the madmatrix one shares this constructor)."""

        cls = cls if cls else export_mg7.OneProcessExporterMG7
        color_amp.set_ddm_basis(ddm, with_flow=ddm)
        try:
            model = import_ufo.import_model('sm')
            legs = base_objects.LegList(
                [base_objects.Leg({'id': pdg, 'state': i > 1})
                 for i, pdg in enumerate(ids)])
            amplitude = diagram_generation.Amplitude(
                base_objects.Process({'legs': legs, 'model': model}))
            matrix_element = helas_objects.HelasMatrixElement(amplitude)
            return cls(
                matrix_element, helas_call_writer.CPPUFOHelasCallWriter(model))
        finally:
            color_amp.set_ddm_basis(False)

    def test_ddm_color_flow_basis_is_the_trace_one(self):
        """The color sum shrinks to (n-2)! structures, the color flows stay
        the (n-1)! trace ones."""

        for npar, ncolor, nflow in [(4, 2, 6), (5, 6, 24)]:
            exporter = self.get_exporter([21] * npar, ddm=True)
            self.assertEqual(len(exporter.color_basis), ncolor)
            self.assertEqual(len(exporter.color_flow_basis), nflow)

    def test_ddm_active_colors_index_the_color_flows(self):
        """active_colors ends up in the icolamp mask, which the color
        selection walks over ncolor_flow entries: it must be the same mask
        the trace basis writes, not one indexed on the smaller DDM basis."""

        for npar in (4, 5):
            trace = self.get_exporter([21] * npar, ddm=False)
            ddm = self.get_exporter([21] * npar, ddm=True)
            self.assertEqual(ddm.active_color_map, trace.active_color_map)
            # and it is a mask over the color flows, not over the color sum
            nflow = len(ddm.color_flow_basis)
            for active_colors in ddm.active_color_map:
                self.assertTrue(active_colors)
                self.assertLess(max(active_colors), nflow)

    def test_ddm_colordata_is_written_and_mode_independent(self):
        """ColorData.h bakes the canonical color flow code of each flow, which
        has to be decomposed on the flow basis: asking the DDM basis itself
        raises (its elements are products of f's and have no single flow
        each). That left a 0 byte header and no CPPProcess.cc at all for
        every all-gluon process, silently and with a zero exit code."""

        import madmatrix.model_handling as model_handling

        written = {}
        for npar in (4, 5):
            for ddm in (False, True):
                exporter = self.get_exporter(
                    [21] * npar, ddm=ddm,
                    cls=model_handling.OneProcessExporterMadMatrix)
                exporter.path = tempfile.mkdtemp()
                try:
                    exporter.edit_colordata()
                    with open(pjoin(exporter.path, 'ColorData.h')) as stream:
                        # the color flow half: the color matrix before it is
                        # the one of the basis the color sum runs on
                        text = stream.read()
                        written[(npar, ddm)] = text[text.index('namespace madmatrix'):]
                finally:
                    shutil.rmtree(exporter.path)
                self.assertTrue(written[(npar, ddm)])
                self.assertIn('colorflowcode_valid = true',
                              written[(npar, ddm)])
            # switching the color basis changes how the jamps are computed,
            # never which color flows exist
            self.assertEqual(written[(npar, True)], written[(npar, False)])


#===============================================================================
# AlohaModelPathTest
#===============================================================================
class AlohaModelPathTest(unittest.TestCase):
    """The ALOHA model has to be located from the directory the model was
    imported from, never from its name: the name can carry a restriction
    suffix ('SMEFTatNLO-NLO') and it says nothing at all about a model
    living outside of MG5DIR/models."""

    def get_model(self, name, modeldir):
        model = base_objects.Model()
        model.set('name', name)
        model.set('version_tag', '%s##1' % modeldir)
        return model

    def get_aloha_model(self, model):
        """Build the aloha model, recording which name reaches load_model
        (and faking the UFO module, so that nothing is imported here)."""

        recorded = []
        class FakeUFO(object):
            pass
        def fake_load_model(name, decay=False):
            recorded.append(name)
            ufo = FakeUFO()
            ufo.__file__ = os.path.join(name, '__init__.py')
            return ufo

        real_load_model = create_aloha.models.load_model
        create_aloha.models.load_model = fake_load_model
        try:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(model)
        finally:
            create_aloha.models.load_model = real_load_model
        return aloha_model, recorded

    def test_aloha_model_of_a_model_outside_of_mg5dir(self):
        """A restricted model outside of MG5DIR/models used to be looked for
        by name ('SMEFTatNLO-NLO'), which is neither a directory we know of
        nor an importable module."""

        modeldir = tempfile.mkdtemp(prefix='aloha_model_path')
        try:
            model = self.get_model('SMEFTatNLO-NLO',
                                   os.path.join(modeldir, 'SMEFTatNLO'))
            os.mkdir(os.path.join(modeldir, 'SMEFTatNLO'))
            aloha_model, recorded = self.get_aloha_model(model)
        finally:
            shutil.rmtree(modeldir)

        self.assertEqual(recorded, [os.path.join(modeldir, 'SMEFTatNLO')])
        self.assertEqual(aloha_model.model_pos,
                         os.path.join(modeldir, 'SMEFTatNLO'))

    def test_aloha_model_of_a_restricted_model_of_mg5dir(self):
        """The restriction is dropped for a model of MG5DIR/models as well."""

        model = self.get_model('sm-no_b_mass', os.path.join(MG5DIR, 'models', 'sm'))
        aloha_model, recorded = self.get_aloha_model(model)
        self.assertEqual(recorded, [os.path.join(MG5DIR, 'models', 'sm')])
        self.assertEqual(aloha_model.model_pos,
                         os.path.join(MG5DIR, 'models', 'sm'))


#===============================================================================
# MG7LeptonDensityShippingTest
#===============================================================================
class MG7LeptonDensityShippingTest(unittest.TestCase):
    """Source/PDF/lep_densities ships only for beams that can use it.

    A dressed-lepton run resolves beam.lepton_density against that directory,
    so without it the run stops at startup; a hadronic output has no business
    carrying 3.5 MB of e+ e- tables.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def exporter(self, ninitial, pdg1, pdg2):
        # the method only needs dir_path and proc_characteristic, and
        # ProcessExporterMG7.__init__ wants a full set of export arguments
        exporter = export_cpp.ProcessExporterMG7.__new__(
            export_cpp.ProcessExporterMG7)
        exporter.dir_path = self.tmpdir
        exporter.proc_characteristic = {'ninitial': ninitial,
                                        'pdg_initial1': pdg1,
                                        'pdg_initial2': pdg2}
        return exporter

    def shipped(self):
        return os.path.isdir(os.path.join(self.tmpdir, 'Source', 'PDF',
                                          'lep_densities', 'fcce240ll'))

    def test_shipped_for_electron_beams(self):
        self.exporter(2, [-11], [11]).copy_lepton_densities()
        self.assertTrue(self.shipped())

    def test_shipped_for_muon_beams(self):
        self.exporter(2, [-13], [13]).copy_lepton_densities()
        self.assertTrue(self.shipped())

    def test_not_shipped_for_hadronic_beams(self):
        self.exporter(2, [2, 21], [-2, 21]).copy_lepton_densities()
        self.assertFalse(self.shipped())

    def test_not_shipped_for_photon_beams(self):
        # beam.leptonic is true for these too, so gating on that flag rather
        # than on the beam PDGs would ship tables they cannot use
        self.exporter(2, [22], [22]).copy_lepton_densities()
        self.assertFalse(self.shipped())

    def test_not_shipped_for_a_decay(self):
        self.exporter(1, [6], []).copy_lepton_densities()
        self.assertFalse(self.shipped())

    def test_existing_directory_is_left_alone(self):
        target = os.path.join(self.tmpdir, 'Source', 'PDF', 'lep_densities')
        os.makedirs(target)
        self.exporter(2, [-11], [11]).copy_lepton_densities()
        self.assertEqual(os.listdir(target), [])


class TestFlavorTableGuard(unittest.TestCase):
    """The C++ output refuses a flavored coupling whose table cannot hold its
    keys (FLV_Coupling.assert_table_representable), fixed or running: it
    would lose all its keys but one, with no error."""

    def test_a_coupling_the_table_cannot_hold_is_refused(self):
        import madgraph.core.base_objects as base_objects
        from madgraph import InvalidCmd
        FLV = base_objects.FLV_Coupling
        # one heavy quark coupled to two merged quarks sitting second
        lossy = FLV(name='FLV_TEST', flavors={(0, 1, 0): 'GC_XD',
                                               (0, 3, 0): 'GC_XS'})
        # through the guard of the fixed couplings (write_flv_couplings)
        converter = export_cpp.UFOModelConverterCPP.__new__(
                                            export_cpp.UFOModelConverterCPP)
        self.assertRaises(InvalidCmd,
                          converter._assert_flv_couplings_supported, [lossy])
        # the tables that can be written pass, the merged leg first included
        for flavors in ({(2, 1, 0): 'GC_100', (4, 3, 0): 'GC_100'},
                        {(1, 0, 0): 'GC_XD', (3, 0, 0): 'GC_XS'},
                        {(0, 2, 0): 'GC_1'}):
            converter._assert_flv_couplings_supported([FLV(flavors=flavors)])


#===============================================================================
# TestMergedFlavorCPP
#===============================================================================
class TestMergedFlavorCPP(unittest.TestCase):
    """The scalar C++ export (check language) and matchbox_cpp with merged
    flavors: every flavor has to give what the ungrouped output gives."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mg5_test_merged_cpp_')
        self.old_gauge = aloha.unitary_gauge

    def tearDown(self):
        aloha.unitary_gauge = self.old_gauge
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def matrix_element(self, ids, grouping, gauge=1, ninitial=2,
                       model='sm-no_b_mass'):
        """Matrix element of a process given by its codes, 81 being the merged
        quark of the grouped model."""

        aloha.unitary_gauge = gauge
        model = import_ufo.import_model(
            model, options={'apply_flavor_grouping': grouping})
        legs = base_objects.LegList(
            [base_objects.Leg({'id': pdg, 'state': i >= ninitial})
             for i, pdg in enumerate(ids)])
        amplitude = diagram_generation.Amplitude(
            base_objects.Process({'legs': legs, 'model': model}))
        return helas_objects.HelasMatrixElement(amplitude)

    def export(self, exporter_class, matrix_element, name):
        """Write and compile an output, return its P directory"""

        path = pjoin(self.tmpdir, name)
        exporter = exporter_class(path, {'cpp_compiler': 'g++'})
        model = matrix_element.get('processes')[0].get('model')
        exporter.copy_template(model)
        directory = exporter.generate_subprocess_directory(
            matrix_element, helas_call_writer.CPPUFOHelasCallWriter(model), 0)
        # the merged couplings are not hashable: one entry per name
        couplings = dict((c if isinstance(c, str) else c.get('name'), c)
                         for l in matrix_element.get_used_couplings()
                         for c in l)
        exporter.convert_model(
            model, misc.make_unique(matrix_element.get_used_lorentz()),
            list(couplings.values()))
        exporter.finalize()
        return pjoin(path, 'SubProcesses', directory)

    def run_command(self, command, cwd):
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
        output = process.communicate()[0].decode(errors='replace')
        self.assertEqual(process.returncode, 0, output)
        return output

    def standalone_values(self, matrix_element, name):
        """{pdg codes: |M|^2} printed by check_sa.cpp"""

        directory = self.export(export_cpp.ProcessExporterCPP, matrix_element,
                                name)
        self.run_command(['make', 'check'], directory)
        output = self.run_command(['./check', '1000'], directory)
        return dict((tuple(int(i) for i in pdgs.split()), float(value))
                    for pdgs, value in re.findall(
                        r'PDG([-\d ]+)\n\s*Matrix element = (\S+)', output))

    def matchbox_values(self, matrix_element, name, flavors, copied=False):
        """Sum over the helicities of |jamp|^2 (first color flow) for each
        entry of flavors, evaluated through the interface of matchbox_cpp.
        copied: evaluate the copy of a process which is then initialized again
        with an electromagnetic coupling 100 times smaller."""

        directory = self.export(export_cpp.ProcessExporterMatchbox,
                                matrix_element, name)
        helicities = export_cpp.OneProcessExporterMatchbox.get_helicity_matrix(
            None, matrix_element)
        init = 'process.initProc("../../Cards/param_card.dat");'
        if copied:
            card = check_param_card.ParamCard(
                pjoin(self.tmpdir, name, 'Cards', 'param_card.dat'))
            card['sminputs'].get((1,)).value *= 100.
            card.write(pjoin(directory, 'other_card.dat'))
            init = '''CPPProcess original;
  original.initProc("../../Cards/param_card.dat");
  process = original;
  original.initProc("other_card.dat");'''
        with open(pjoin(directory, 'driver.cc'), 'w') as driver:
            driver.write('''#include "CPPProcess.h"
#include "rambo.h"
#include <cstdio>
int main() {
  CPPProcess process;
  %(init)s
  const int ncomb = %(ncomb)d, nexternal = %(nexternal)d;
  %(helicities)s
  const int flavors[%(nflavor)d][nexternal] = {%(flavors)s};
  vector<double> masses;
  double all[] = {%(masses)s};
  int perm[nexternal];
  for (int i = 0; i < nexternal; i++) { masses.push_back(all[i]); perm[i] = i; }
  double weight;
  vector<double*> p = get_momenta(process.ninitial, 1000., masses, weight);
  process.setMomenta(p);
  for (int f = 0; f < %(nflavor)d; f++) {
    double total = 0.;
    for (int h = 0; h < ncomb; h++) {
      process.calculate_wavefunctions(perm, helicities[h], flavors[f]);
      total += norm(process.get_jamp(0));
    }
    printf("JAMP2 %%.12e\\n", total);
  }
}
''' % {'init': init,
       'ncomb': matrix_element.get_helicity_combinations(),
       'nexternal': len(flavors[0]), 'nflavor': len(flavors),
       'helicities': helicities,
       'flavors': ', '.join('{%s}' % ', '.join(str(i) for i in f)
                            for f in flavors),
       'masses': ', '.join(
           {'mdl_MZ': '91.188', 'mdl_MW': '80.419', 'mdl_MT': '173.'}.get(
               wf.get('mass'), '0.')
           for wf in matrix_element.get_external_wavefunctions())})
        library = [f for f in os.listdir(pjoin(self.tmpdir, name, 'lib'))
                   if f.endswith('.a')][0]
        self.run_command(['g++', '-O1', '-I../../src', '-I.', 'driver.cc',
                          'CPPProcess.cc', '../../lib/%s' % library, '-o',
                          'driver'], directory)
        output = self.run_command(['./driver'], directory)
        return [float(v) for v in re.findall(r'JAMP2 (\S+)', output)]

    def assertClose(self, value, reference, tolerance=1e-6):
        self.assertGreater(reference, 0.)
        self.assertLess(abs(value / reference - 1.), tolerance,
                        '%s != %s' % (value, reference))

    def test_cpp_merged_five_flavors(self):
        """g q > z q with a massless b: the coupling tables hold the five
        merged quarks (they had four slots: the fifth one overwrote the entry
        of the d quark, whose matrix element was zero)"""

        merged = self.standalone_values(
            self.matrix_element([21, 81, 23, 81], True), 'merged')
        self.assertEqual(sorted(merged), [(21, 1, 23, 1), (21, 2, 23, 2)])
        for pdg in (1, 2):
            codes = (21, pdg, 23, pdg)
            alone = self.standalone_values(
                self.matrix_element(codes, False), 'alone%d' % pdg)
            self.assertClose(merged[codes], alone[codes])

    def test_cpp_flavor_table_of_the_b_quark(self):
        """the row of a flavor is the position in the merged group, for the b
        quark (and the squarks) too"""

        matrix_element = self.matrix_element([21, 81, 23, 81], True)
        matrix_element['allowed_flavors_with_iden'] = [[(1, 5, 1, 5)],
                                                       [(1, 2, 1, 2)]]
        exporter = export_cpp.OneProcessExporterCPP(
            matrix_element, helas_call_writer.CPPUFOHelasCallWriter(
                matrix_element.get('processes')[0].get('model')))
        table = exporter.get_flavor_table(matrix_element)
        self.assertIn('{{0,4,0,4},{0,1,0,1}}', table.replace(' ', ''))

    def test_cpp_running_flavor_couplings_are_set(self):
        """the tables of the couplings proportional to a power of g_s are
        filled as well (they were left empty: g q > go sq was zero)"""

        model = import_ufo.import_model(
            'sm', options={'apply_flavor_grouping': True})
        coupling = base_objects.FLV_Coupling(
            name='FLV_RUN', flavors={(1, 0, 0): 'GC_11', (2, 0, 0): 'GC_11'})
        converter = export_cpp.UFOModelConverterCPP(
            model, self.tmpdir, [], ['GC_11', coupling])
        self.assertEqual(converter.coups_flv_dep, [coupling])
        _, source = converter.generate_parameters_class_files()
        self.assertIn('FLV_RUN.partner[1] = 0;', source)
        self.assertIn('FLV_RUN.val[1]  =  &GC_11;', source)

    def test_matchbox_cpp_merged_flavors(self):
        """the process code of matchbox_cpp compiles, and gives for the u and
        d quarks the color flow of the ungrouped output"""

        merged = self.matchbox_values(
            self.matrix_element([21, 81, 23, 81], True), 'merged',
            [(0, 0, 0, 0), (0, 1, 0, 1), (0, 4, 0, 4)])
        self.assertClose(merged[2], merged[0])
        for pdg, value in zip((1, 2), merged):
            alone = self.matchbox_values(
                self.matrix_element([21, pdg, 23, pdg], False),
                'alone%d' % pdg, [(0, 0, 0, 0)])
            self.assertClose(value, alone[0])

    def test_matchbox_cpp_copied_process(self):
        """the copy of a process does not depend on what happens to the
        original (its coupling tables pointed to the original)"""

        matrix_element = self.matrix_element([21, 81, 23, 81], True)
        flavors = [(0, 0, 0, 0), (0, 1, 0, 1)]
        reference = self.matchbox_values(matrix_element, 'direct', flavors)
        copied = self.matchbox_values(matrix_element, 'copied', flavors,
                                      copied=True)
        for value, expected in zip(copied, reference):
            self.assertClose(value, expected)

    def test_matchbox_cpp_merged_combined_routines(self):
        """g b > t w- in FD gauge: the W and its goldstone are summed by a
        routine which calls the ones of the merged flavors (FFV2M, FFS3M) with
        their coupling tables (it gave them a number: no compilation)"""

        merged = self.matchbox_values(
            self.matrix_element([21, 81, 6, -24], True, gauge=3), 'merged',
            [(0, 4, 0, 0)])
        alone = self.matchbox_values(
            self.matrix_element([21, 5, 6, -24], False, gauge=3), 'alone',
            [(0, 0, 0, 0)])
        self.assertClose(merged[0], alone[0])

    def test_cpp_wavefunction_of_a_tensor(self):
        """the wavefunction of a model with a spin 2 particle holds the 16
        components written by its routines, with and without a coupling for
        the flavors (they were written over the next wavefunction)"""

        model = import_ufo.import_model('sm')
        converter = export_cpp.UFOModelConverterCPP(model, self.tmpdir)
        for ext, size in (('h', 4), ('fd_h', 5)):
            self.assertIn('static const int nw = %d;' % size,
                          '\n'.join(converter.read_aloha_template_files(ext)))
        tensor_model = base_objects.Model({'particles': base_objects.ParticleList(
            list(model.get('particles')) + [base_objects.Particle(
                {'name': 'gr', 'antiname': 'gr', 'spin': 5, 'pdg_code': 39})])})
        converter.model = tensor_model
        self.assertIn('static const int nw = 16;',
                      '\n'.join(converter.read_aloha_template_files('fd_h')))
        # (the compiler options are stripped from the template files)
        source = ['#include <cmath>\n#include <complex>\n#include <cstdio>\n'
                  '#include <iostream>\nusing namespace std;']
        source.extend(converter.read_aloha_template_files('h'))
        source.append('''
struct FLV_COUPLING { int partner[4]; int partner2[4];
                      std::complex<double>* val[4]; };''')

        aloha.unitary_gauge = 1
        aloha_model = create_aloha.AbstractALOHAModel.from_model(
            model, explicit_combine=True)
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        vertex = copy.copy(model.get('lorentz')[0])
        vertex.name, vertex.spins = 'FFT1', [2, 2, 5]
        vertex.structure = 'P(2003,1)*Gamma(1003,2,1)'
        aloha_model.add_Lorentz_object([vertex])
        aloha_model.compute_subset([(('FFT1',), ('M',), 3)])
        for routine in aloha_model.values():
            source.extend(routine.write(output_dir=None, language='CPP',
                                        mode='no_include'))
        source.append('''
int main() {
  std::complex<double> g(1., 0.);
  FLV_COUPLING c = {{-1, 1, -1, -1}, {-1, 1, -1, -1}, {0, &g, 0, 0}};
  for (int flavor = 0; flavor < 2; flavor++) {
    ALOHAOBJ w[4];
    for (int k = 0; k < 4; k++) {
      for (int i = 0; i < 4; i++) w[k].p[i] = 10. + i;
      for (int i = 0; i < ALOHAOBJ::nw; i++) w[k].W[i] = 5.;
    }
    w[0].flv_index = 1;
    w[1].flv_index = flavor;    // the coupling only has 1 -> 1
    FFT1M_3(w[0], w[1], c, 0., 0., w[2]);
    int zero = 0, changed = 0;
    for (int i = 0; i < 16; i++) zero += (w[2].W[i] == 0.);
    for (int i = 0; i < 4; i++) changed += (w[3].p[i] != 10. + i);
    for (int i = 0; i < 4; i++) changed += (w[3].W[i] != 5.);
    printf("%d %d ", zero, changed);
  }
}
''')
        with open(pjoin(self.tmpdir, 'tensor.cc'), 'w') as stream:
            stream.write('\n'.join(source))
        self.run_command(['g++', '-O0', 'tensor.cc', '-o', 'tensor'],
                         self.tmpdir)
        output = self.run_command(['./tensor'], self.tmpdir).split()
        # all the components are zero without coupling, not with one, and the
        # next wavefunction never changes
        self.assertEqual(output[0], '16')
        self.assertLess(int(output[2]), 16)
        self.assertEqual((output[1], output[3]), ('0', '0'))

    def test_cpp_merged_couplings_off_diagonal(self):
        """two couplings in one routine, for a vertex changing the flavor (a
        W' with both chiralities): each coupling follows its own F1 -> F2
        table, and one without entry for the flavor does not contribute"""

        aloha.unitary_gauge = 1
        model = import_ufo.import_model('sm')
        aloha_model = create_aloha.AbstractALOHAModel.from_model(
            model, explicit_combine=True)
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        names = ('FFV2', 'FFV3')
        aloha_model.compute_subset(
            [(names, tag, out) for tag in ((), ('M',)) for out in (0, 1, 2, 3)])
        with open(pjoin(MG5DIR, 'aloha', 'template_files',
                        'aloha_aux_functions.h')) as stream:
            source = [stream.read(), '''
struct FLV_COUPLING { int partner[4]; int partner2[4];
                      std::complex<double>* val[4]; };''']
        for routine in aloha_model.values():
            source.extend(reversed(routine.write(
                output_dir=None, language='CPP', mode='no_include')))
        source.append('''
#include <cstdio>
typedef std::complex<double> C;
double diff(const ALOHAOBJ &a, const ALOHAOBJ &b) {
  double d = 0., n = 0.;
  for (int i = 0; i < 4; i++) { d += abs(a.W[i] - b.W[i]); n += abs(b.W[i]); }
  return n > 0. ? d / n : 1.;
}
void check(FLV_COUPLING c1, FLV_COUPLING c2, C g1, C g2) {
  ALOHAOBJ f1, f2, v, a, b;
  for (int i = 0; i < 4; i++) {
    f1.p[i] = 1. + 2. * i; f2.p[i] = 3. - i; v.p[i] = 7. - 3. * i * i;
    f1.W[i] = C(1. + i, 2.); f2.W[i] = C(3., 1. - i); v.W[i] = C(i, 2. - i);
  }
  C x, y;
  f1.flv_index = 2; f2.flv_index = 1;    // F1 -> F2: 2 -> 1
  FFV2_3M_0(f1, f2, v, c1, c2, x);
  FFV2_3M_3(f1, f2, c1, c2, 80., 2., a);
  f2.flv_index = 2; FFV2_3_0(f1, f2, v, g1, g2, y);
  printf("%.3e\\n", abs(x - y) / abs(y));
  FFV2_3_3(f1, f2, g1, g2, 80., 2., b); printf("%.3e\\n", diff(a, b));
  f2.flv_index = 1;
  FFV2_3M_1(f2, v, c1, c2, 0., 0., a); FFV2_3_1(f2, v, g1, g2, 0., 0., b);
  printf("%.3e\\n%d\\n", diff(a, b), a.flv_index - 2);
  FFV2_3M_2(f1, v, c1, c2, 0., 0., a); FFV2_3_2(f1, v, g1, g2, 0., 0., b);
  printf("%.3e\\n%d\\n", diff(a, b), a.flv_index - 1);
}
int main() {
  C g1(0.3, 0.1), g2(-0.7, 0.2), zero(0., 0.);
  FLV_COUPLING none = {{-1, -1, -1, -1}, {-1, -1, -1, -1}, {0, 0, 0, 0}};
  FLV_COUPLING c1 = none, c2 = none;
  c1.partner[2] = c2.partner[2] = 1; c1.partner2[1] = c2.partner2[1] = 2;
  c1.val[2] = &g1; c2.val[2] = &g2;
  check(c1, c2, g1, g2);
  check(c1, none, g1, zero);
  check(none, c2, zero, g2);
}
''')
        with open(pjoin(self.tmpdir, 'aloha.cc'), 'w') as stream:
            stream.write('#include <cmath>\nusing namespace std;\n'
                         + '\n'.join(source))
        self.run_command(['g++', '-O0', 'aloha.cc', '-o', 'aloha'], self.tmpdir)
        output = self.run_command(['./aloha'], self.tmpdir).split()
        self.assertEqual(len(output), 18)
        for value in output:
            self.assertLess(abs(float(value)), 1e-12, ' '.join(output))


#===============================================================================
# MG7MergedChannelsTest
#===============================================================================
class MG7MergedChannelsTest(unittest.TestCase):
    """get_merged_info when the diagrams of one channel sit in several merged
    channels.

    A crossed subprocess folded into its base keeps, per crossing-table row,
    only the diagrams that row needs (export_mg7.crossed_entries_of), so the
    diagrams of one of its channels can land in two merged channels. A later
    subprocess whose channel holds both used to take the merged channel of the
    last match with the diagram index of another one: an IndexError in the
    output of p p > l+ l- + 0-4 jets, or a diagram filed under the wrong
    channel.
    """

    @staticmethod
    def merged(subprocesses):
        # get_merged_info only reads merged_subprocesses and process_info;
        # ProcessExporterMG7.__init__ wants a full set of export arguments
        exporter = export_cpp.ProcessExporterMG7.__new__(
            export_cpp.ProcessExporterMG7)
        exporter.process_info = []
        group = []
        for index, channels in enumerate(subprocesses):
            exporter.process_info.append({
                'incoming': [21, 21], 'outgoing': [21, 21],
                'flavors': [{'options': [[21, 21, 21, 21]]}],
                'channels': [{'diagrams': [
                    {'diagram': diagram, 'permutation': [0, 1, 2, 3],
                     'active_flavors': [0]}
                    for diagram, _ in channel]} for channel in channels]})
            group.append((index, [[tag for _, tag in channel]
                                  for channel in channels]))
        exporter.merged_subprocesses = {'class': group}
        (info,) = exporter.get_merged_info()
        return info['channels']

    def test_channel_split_over_two_merged_channels(self):
        channels = self.merged([
            # the first subprocess: tags a, b in one channel, c in another
            [[(1, 'a'), (2, 'b')], [(3, 'c')]],
            # the second one: b and c together, and a new d
            [[(10, 'b'), (11, 'c'), (12, 'd')]]])
        self.assertEqual(len(channels), 2)
        # each diagram stays in the merged channel that holds its tag
        self.assertEqual([d['diagram'] for d in channels[0]['diagrams']],
                         [[1, -1], [2, 10], [-1, 12]])
        self.assertEqual([d['diagram'] for d in channels[1]['diagrams']],
                         [[3, 11]])
        # the flavours of the second subprocess follow the first one's
        self.assertEqual(channels[0]['diagrams'][1]['active_flavors'], [0, 1])
        self.assertEqual(channels[1]['diagrams'][0]['active_flavors'], [0, 1])

    def test_new_channel_when_nothing_matches(self):
        channels = self.merged([[[(1, 'a')]], [[(5, 'z')]]])
        self.assertEqual([c['subprocess'] for c in channels], [0, 1])
        self.assertEqual(channels[1]['diagrams'][0]['diagram'], [-1, 5])
