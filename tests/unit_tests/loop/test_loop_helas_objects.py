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

"""Unit test library for the various properties of objects in 
   loop_helas_objects.py"""

from __future__ import absolute_import
import copy
import itertools
import logging
import math
import os
import sys
root_path = os.path.split(os.path.dirname(os.path.realpath( __file__ )))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import tests.unit_tests.loop.test_loop_diagram_generation as looptest
import madgraph.core.drawing as draw_lib
import aloha.create_aloha as create_aloha
import madgraph.iolibs.drawing_eps as draw
import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation
import madgraph.core.helas_objects as helas_objects
import madgraph.core.color_amp as color_amp
import madgraph.loop.loop_color_amp as loop_color_amp
import madgraph.loop.loop_base_objects as loop_base_objects
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph.loop.loop_helas_objects as loop_helas_objects
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.iolibs.save_load_object as save_load_object
import madgraph.models.import_ufo as models
from madgraph import MadGraph5Error


_file_path = os.path.dirname(os.path.realpath(__file__))
_input_file_path = os.path.join(_file_path, os.path.pardir, os.path.pardir,
                                'input_files')

#===============================================================================
# LoopDiagramGeneration Test
#===============================================================================
class LoopHelasMatrixElementTest(unittest.TestCase):
    """Test class for all functions related to the LoopHelasMatrixElement"""
    
    myloopmodel = loop_base_objects.LoopModel()

    def test_loop_denominators_use_exported_cms_mass(self):
        """Different CMS propagators must not share a reduction group."""
        from unittest.mock import Mock, patch

        initial = Mock()
        initial.get_loop_mother.return_value = None
        final = Mock()
        final.get_loop_mother.return_value = initial
        final.get_struct_external_leg_ids.return_value = [1, 2]
        loop = loop_helas_objects.LoopHelasAmplitude()
        with patch.object(loop, 'get_final_loop_wavefunction', return_value=final), \
             patch.object(create_aloha.aloha, 'complex_mass', True):
            for width, mass in [('WW', 'CMASS_MW'), ('ZERO', 'MW')]:
                final.get.side_effect = {'mass': 'MW', 'width': width}.__getitem__
                self.assertEqual(loop.get_denominators(), (((1, 2), mass),))
    
    def setUp(self):
        """load the NLO toy model"""

#        self.myloopmodel = models.import_full_model(os.path.join(\
#            _input_file_path,'LoopModelTest'))
        self.myloopmodel = models.import_full_model(os.path.join(\
            _input_file_path,'LoopSMTest'))
        
    def test_get_aloha_input(self):
        """ Check that the function aloha_get_input in the class 
        HelasWavefunction and HelasAmplitude behaves as expected """
        
        d_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(1),
                                'number':1,
                                'is_loop':False,
                                'state':'initial'})
        antid_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(-1),
                                'number':2,
                                'is_loop':True,
                                'state':'initial'})
        g_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(21),
                                'number':3,
                                'is_loop':True,
                                'lorentz':['FFV1','FFV2','FFV3'],
                                'state':'final',
                                'pdg_codes':[1,-1,21],
                                'interaction_id':18})
        
        g_helas_wf.set('mothers',helas_objects.HelasWavefunctionList(\
                                                   [antid_helas_wf,d_helas_wf]))
        
        a_opt_input = g_helas_wf.get_aloha_info(optimized_output=True)
        a_def_input = g_helas_wf.get_aloha_info(optimized_output=False)
        
        self.assertEqual(a_opt_input,(('FFV1', 'FFV2', 'FFV3'), ('L1', 'P0'), 3))
        self.assertEqual(a_def_input,(('FFV1', 'FFV2', 'FFV3'), ('L', 'P0'), 3))
        
    def test_get_analytic_info(self):
        """ Check that the function get_analytic_info and compute_analytic
        info in the class HelasWavefunction behaves as expected """

        alohaModel = create_aloha.AbstractALOHAModel(self.myloopmodel.get('modelpath'))
        alohaModel.add_Lorentz_object(self.myloopmodel.get('lorentz'))
        
        d_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(1),
                                'number':1,
                                'is_loop':False,
                                'state':'initial'})
        antid_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(21),
                                'number':2,
                                'is_loop':True,
                                'state':'initial'})
        g_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(1),
                                'number':5,
                                'is_loop':True,
                                'lorentz':['FFV1','FFV2'],
                                'state':'intermediate',
                                'pdg_codes':[1,-1,21],
                                'interaction_id':18})
        
        g_helas_wf.set('mothers',helas_objects.HelasWavefunctionList(\
                                                   [antid_helas_wf,d_helas_wf]))
        
        final_d_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(1),
                                'number':3,
                                'is_loop':False,
                                'state':'final'})
        final_antid_helas_wf = helas_objects.HelasWavefunction({
                                'particle':self.myloopmodel.get_particle(21),
                                'number':4,
                                'is_loop':True,
                                'pdg_codes':[1,-1,21],
                                'lorentz':['FFV1','FFV2'],
                                'interaction_id':18,
                                'state':'final'})
        
        final_antid_helas_wf.set('mothers',helas_objects.HelasWavefunctionList(\
                                                 [g_helas_wf,final_d_helas_wf]))

        
        # First make sure that, alone, with an alohaModel, the wavefunction can
        # return some analytic information.
        for (lwf, trgt_interaction_rank, trgt_wavefunction_rank) in \
            [(antid_helas_wf,0,0),(g_helas_wf,1,1),(final_antid_helas_wf,0,1)]:
            
            wf_rank = lwf.get_analytic_info('wavefunction_rank', \
                                                        alohaModel = alohaModel)
            self.assertEqual(wf_rank,trgt_wavefunction_rank)
            self.assertIn('wavefunction_rank', list(lwf['analytic_info'].keys()))
            inter_rank = lwf.get_analytic_info('interaction_rank', \
                                                        alohaModel = alohaModel)
            self.assertEqual(inter_rank,trgt_interaction_rank)
            self.assertIn('interaction_rank', list(lwf['analytic_info'].keys()))
            
            # Now make sure it is recovered without the alohaModel (so that the
            # caching works
            wf_rank = lwf.get_analytic_info('wavefunction_rank')
            self.assertEqual(wf_rank,trgt_wavefunction_rank)        
            inter_rank = lwf.get_analytic_info('interaction_rank')
            self.assertEqual(inter_rank,trgt_interaction_rank)
            
        for lwf in [antid_helas_wf,g_helas_wf,final_antid_helas_wf]:
            # Clean up for the next tests
            lwf['analytic_info'] = {}
        
        myProcess = base_objects.Process({'model':self.myloopmodel})
        
        
        # Build a loopME by hand. I know, it looks very complicated and...
        # ... in fact, it is very involved.
        
        myLoopHelasAmp = loop_helas_objects.LoopHelasAmplitude({
                        'amplitudes':helas_objects.HelasAmplitudeList([
                            helas_objects.HelasAmplitude({
                                'mothers':helas_objects.HelasWavefunctionList(
                                                  [final_antid_helas_wf,])})])})
        myLoopME = loop_helas_objects.LoopHelasMatrixElement({
            'diagrams':helas_objects.HelasDiagramList([
                loop_helas_objects.LoopHelasDiagram({
                    'amplitudes':helas_objects.HelasAmplitudeList([
                        myLoopHelasAmp]),
                    'wavefunctions':helas_objects.HelasWavefunctionList([
                        d_helas_wf,final_d_helas_wf]),
                    'loop_wavefunctions':helas_objects.HelasWavefunctionList([
                        antid_helas_wf,g_helas_wf,final_antid_helas_wf])
                    }
                )]),
            'processes':base_objects.ProcessList([myProcess])})

        # Now make sure that the compute_all_analytic information works indeed
        myLoopME.compute_all_analytic_information()
        for (lwf, trgt_interaction_rank, trgt_wavefunction_rank) in \
            [(antid_helas_wf,0,0),(g_helas_wf,1,1),(final_antid_helas_wf,0,1)]:
            wf_rank = lwf.get_analytic_info('wavefunction_rank')
            self.assertEqual(wf_rank,trgt_wavefunction_rank)        
            inter_rank = lwf.get_analytic_info('interaction_rank')
            self.assertEqual(inter_rank,trgt_interaction_rank)
            
        # Check that it works for the loop amplitude too
        wf_rank = myLoopHelasAmp.get_analytic_info('wavefunction_rank')
        self.assertEqual(wf_rank,1)
        inter_rank = myLoopHelasAmp.get_analytic_info('interaction_rank')
        self.assertEqual(inter_rank,0)        
            
        for lwf in [antid_helas_wf,g_helas_wf,final_antid_helas_wf]:
            # Clean up for the test that follows            
            lwf['analytic_info'] = {}

        # Also check the compute_all_analytic_information works when one
        # provides its own aloha model
        myLoopME.compute_all_analytic_information(alohaModel)
        for (lwf, trgt_interaction_rank, trgt_wavefunction_rank) in \
            [(antid_helas_wf,0,0),(g_helas_wf,1,1),(final_antid_helas_wf,0,1)]:
            wf_rank = lwf.get_analytic_info('wavefunction_rank')
            self.assertEqual(wf_rank,trgt_wavefunction_rank)        
            inter_rank = lwf.get_analytic_info('interaction_rank')
            self.assertEqual(inter_rank,trgt_interaction_rank)

        # Check that it works for the loop amplitude too
        wf_rank = myLoopHelasAmp.get_analytic_info('wavefunction_rank')
        self.assertEqual(wf_rank,1)
        inter_rank = myLoopHelasAmp.get_analytic_info('interaction_rank')
        self.assertEqual(inter_rank,0)

    def check_HME_individual_diag_sanity(self,Amplitude, process,\
          mode='collective', selection=None, verbose=False, checkColor=True):
        """ Check that the HelasDiagrams are correctly generated in
        HelasMatrixElement (HME) by generate_diagram() when initiated with
        the Amplitude given in argument. It does so by basically checking
        that the reconstructed (loop_)base_objects.(Loop)Diagram correctly match
        the original one used. The optional user arguments are:
        selection: list specifying what diagrams should be checked 
        mode: In 'individual' mode, a new matrix element is created for each
              diagram tested while in 'collective' mode, a single matrix element
              creates all the HelasDiagrams for the selection so that the dynamic
              effects of wavefunction recycling are tested.
        verbose: To display some information on the diagram checked.
        checkColor: To also check the color generation"""
       
        alldiags=Amplitude['diagrams']
        # By default, try them all
        if not selection:
            if mode=='individual':
                DiagProcessed=list(range(len(alldiags)))
            elif mode=='collective':
                DiagProcessed=[len(alldiags)-1]                
            else:
                raise Error("Mode can only be 'individual' or 'collective'")
        else:
            DiagProcessed=selection
            
        for idiag in DiagProcessed:
            diagSelection=base_objects.DiagramList()
            selectionStart=0
            if mode=='individual':
                diagSelection=base_objects.DiagramList([alldiags[idiag]])
                selectionStart=idiag
            elif mode=='collective':
                if isinstance(idiag,int):
                    diagSelection=base_objects.DiagramList(alldiags[:idiag+1])
                elif isinstance(idiag,tuple):
                    diagSelection=base_objects.DiagramList(alldiags[idiag[0]:idiag[1]+1])
                    selectionStart=idiag[0]
                else:
                    raise Error("Selection must be a list of integers or 2-tuple of integers.")                                        
            else:
                raise Error("Mode can only be 'individual' or 'collective'")
            Amplitude.set('diagrams',diagSelection)
            myME=helas_objects.HelasMatrixElement(Amplitude,gen_color=False)
            # Keep in mind that the loop diagram is always placed before its
            # corresponding CT diagrams.
            AllReconstructedDiags=myME.get_base_amplitude()['diagrams']
            colorize_obj=[]
            if checkColor:
                col_basis = color_amp.ColorBasis()
                newamp=myME.get_base_amplitude()
                myME.set('base_amplitude',newamp)
                colorize_obj = col_basis.create_color_dict_list(myME.get('base_amplitude'))
                self.assertEqual(len(colorize_obj),len(diagSelection))
                col_basis.build(myME.get('base_amplitude'))
                myME.set('color_basis',col_basis)
                col_matrix = color_amp.ColorMatrix(col_basis)
                if verbose:
                    print("color matrix =",col_matrix)
                self.assertEqual(len(col_matrix),len(col_basis)**2)
                myME.set('color_matrix',col_matrix)
                color_amplitudes=myME.get_color_amplitudes()
                self.assertEqual(len(color_amplitudes),len(col_basis))
                # Create list of amplitude number appearing
                amp_number_apparition=[]
                for jamp in color_amplitudes:
                    amp_number_apparition.extend([a[1] for a in jamp])
                # A four gluon contribution summed into another amplitude is
                # dropped from the jamps on purpose, its colour factor being
                # carried by the amplitude it was summed into
                amp_number_apparition.extend(
                    myME.get_quartic_amplitude_merges().keys())

            diagIndex=0
            for i, diag in enumerate(diagSelection):
                if verbose: 
                    print("============")
                    print("Checking diag",selectionStart+i,"with type :",\
                      diag.nice_string())
                    print("============")
                if mode=='individual':
                    reconstructedDiags=AllReconstructedDiags
                else:
                    reconstructedDiags=AllReconstructedDiags[diagIndex:\
                                                                 diagIndex+1]
                    diagIndex+=1

                if verbose: print("Reconstructed diag :",\
                  reconstructedDiags[0].nice_string())
                # Initialize some quantities for the tests
                origDiagNVertices=len(diag['vertices'])

                # Check of the loop diagram    
                self.assertEqual(len(reconstructedDiags[0]['vertices']),\
                             origDiagNVertices)
                
                if checkColor:
                    numEntries=1
                    for vert in diag['vertices']:
                        numColorKeys=\
        len(process['model'].get('interaction_dict')[vert['id']].get('color'))
                        if numColorKeys>1:
                             numEntries*=numColorKeys
                    if verbose: print("Diag colorization :",list(colorize_obj[i].keys()))
                    self.assertEqual(len(list(colorize_obj[i].keys())),numEntries)
                    # Commented because it is only true when there is only one
                    # lorentz structure per vertex.
                    #self.assertEqual(len(colorize_obj[i].keys()),\
                    #  len(myME['diagrams'][i]['amplitudes']))
                    for amp in myME['diagrams'][i]['amplitudes']:
                        # Check that the amplitude 'color_indices' is in the
                        # color keys tuples generated
                        self.assertIn(
                            tuple(amp['color_indices']),
                            list(colorize_obj[i].keys())
                        )
                        # Check that this amplitude number appear in the result
                        # from get_color_amplitude
                        self.assertIn(amp['number'], amp_number_apparition)
                        # For the verbose mode, show to which color basis element each
                        # amplitude contributes to
                        contribution_list=[]
                        for j, a in enumerate(color_amplitudes):
                            if amp['number'] in [b[1] for b in a]:
                                contribution_list.append(j)
                        if verbose:
                            print("Amplitude number",amp['number'],\
                            "contributes to the following color basis elements",contribution_list)
        return myME

    def check_LHME_individual_diag_sanity(self,loopAmplitude, process,\
            mode='collective', selection=None, verbose=False, checkColor=True):
        """ Check that the HelasDiagrams are correctly generated in
        LoopHelasMatrixElement (LHME) by generate_diagram() when initiated with
        the (loop)Amplitude given in argument. It does so by basically checking
        that the reconstructed (loop_)base_objects.(Loop)Diagram correctly match
        the original one used. The optional user arguments are:
        selection: list specifying what diagrams should be checked 
        mode: In 'individual' mode, a new matrix element is created for each
              diagram tested while in 'collective' mode, a single matrix element
              creates all the HelasDiagrams for the selection so that the dynamic
              effects of wavefunction recycling are tested.
        verbose: To display some information on the diagram checked.
        checkColor: To also check the color generation of the tested diagrams"""
       
        alldiags=loopAmplitude['born_diagrams']
        alldiags.extend(loopAmplitude['loop_diagrams'])
        alldiags.extend(loopAmplitude['loop_UVCT_diagrams'])
        # By default, try them all
        if not selection:
            if mode=='individual':
                DiagProcessed=list(range(len(alldiags)))
            elif mode=='collective':
                DiagProcessed=[len(alldiags)-1]                
            else:
                raise Error("Mode can only be 'individual' or 'collective'")
        else:
            DiagProcessed=selection
            
        for idiag in DiagProcessed:
            diagSelection=base_objects.DiagramList()
            selectionStart=0
            if mode=='individual':
                diagSelection=base_objects.DiagramList([alldiags[idiag]])
                selectionStart=idiag
            elif mode=='collective':
                if isinstance(idiag,int):
                    diagSelection=base_objects.DiagramList(alldiags[:idiag+1])
                elif isinstance(idiag,tuple):
                    diagSelection=base_objects.DiagramList(alldiags[idiag[0]:idiag[1]+1])
                    selectionStart=idiag[0]
                else:
                    raise Error("Selection must be a list of integers or 2-tuple of integers.")                                        
            else:
                raise Error("Mode can only be 'individual' or 'collective'")
            
  #          diagSelection = base_objects.DiagramList(\
  #            [diag for diag in diagSelection if not isinstance(diag,\
  #             loop_base_objects.LoopUVCTDiagram) and diag['type']!=0])
            bornDiagSelected=base_objects.DiagramList(\
              [diag for diag in diagSelection if not isinstance(diag,\
               loop_base_objects.LoopUVCTDiagram) and diag['type']==0])
            loopDiagSelected=base_objects.DiagramList(\
              [diag for diag in diagSelection if not isinstance(diag,\
               loop_base_objects.LoopUVCTDiagram) and diag['type']!=0])
            loopUVCTDiagSelected=base_objects.DiagramList(\
              [diag for diag in diagSelection if isinstance(diag, \
                loop_base_objects.LoopUVCTDiagram)])
            loopAmplitude.set('diagrams',diagSelection)
            myloopME=loop_helas_objects.LoopHelasMatrixElement(loopAmplitude,
                                                                gen_color=False)
            # Keep in mind that the loop diagram is always placed before its
            # corresponding CT diagrams.
            AllReconstructedDiags=myloopME.get_base_amplitude().get('diagrams')

            loop_colorize_obj=[]
            born_colorize_obj=[]
            nBornRecDiags = len(bornDiagSelected)
            nLoopUVCTDiags = len(loopUVCTDiagSelected)
            nLoopDiags = 0
            for diag in loopDiagSelected:
                # We don't want to count twice the counterterms with same ID
                nLoopDiags += (1+len(set(vert.get('id') for vert in \
                                                      diag.get('CT_vertices'))))
            if checkColor:
                if (loopDiagSelected or loopUVCTDiagSelected):
                    loop_col_basis = loop_color_amp.LoopColorBasis()
                    newloopamp=myloopME.get_base_amplitude()
                    myloopME.set('base_amplitude',newloopamp)
                    loop_colorize_obj = loop_col_basis.create_loop_color_dict_list(\
                                          myloopME.get('base_amplitude'))
                    self.assertEqual(len(loop_colorize_obj),nLoopDiags+nLoopUVCTDiags)
                    loop_col_basis.build()
                    myloopME.set('loop_color_basis',loop_col_basis)
                    loop_color_amplitudes=myloopME.get_loop_color_amplitudes()
                    self.assertEqual(len(loop_color_amplitudes),len(loop_col_basis))
                    loop_amp_number_apparition=[]
                    for jamp in loop_color_amplitudes:
                        loop_amp_number_apparition.extend([a[1] for a in jamp])
                if bornDiagSelected:
                    born_col_basis = loop_color_amp.LoopColorBasis()
                    born_colorize_obj = born_col_basis.create_born_color_dict_list(\
                                          myloopME.get('base_amplitude'))
                    self.assertEqual(len(born_colorize_obj),nBornRecDiags)
                    born_col_basis.build()
                    myloopME.set('born_color_basis',born_col_basis)
                    born_color_amplitudes=myloopME.get_born_color_amplitudes()
                    self.assertEqual(len(born_color_amplitudes),len(born_col_basis))
                    born_amp_number_apparition=[]
                    for jamp in born_color_amplitudes:
                        born_amp_number_apparition.extend([a[1] for a in jamp])
                
                if bornDiagSelected and (loopDiagSelected or loopUVCTDiagSelected):
                    col_matrix=color_amp.ColorMatrix(loop_col_basis,\
                                                       born_col_basis)
                    if verbose:
                        print("color matrix virt_vs_born =",col_matrix)
                    self.assertEqual(len(col_matrix),len(loop_col_basis)*len(born_col_basis))
                elif (loopDiagSelected or loopUVCTDiagSelected) and not bornDiagSelected:
                    col_matrix=color_amp.ColorMatrix(loop_col_basis)
                    if verbose:
                        print("color matrix virt_vs_virt =",col_matrix)
                    self.assertEqual(len(col_matrix),len(loop_col_basis)**2)
                elif bornDiagSelected and not (loopDiagSelected or loopUVCTDiagSelected):
                    col_matrix=color_amp.ColorMatrix(born_col_basis)
                    if verbose:
                        print("color matrix born_vs_born =",col_matrix)
                    self.assertEqual(len(col_matrix),len(born_col_basis)**2)
                myloopME.set('color_matrix',col_matrix)
                
            diagIndex=0
            bornColorDiagIndex=0
            loopColorDiagIndex=0            
            for i, diag in enumerate(diagSelection):
                if verbose: 
                    print("============")
                    if isinstance(diag,loop_base_objects.LoopUVCTDiagram):
                        print("Checking diag #",selectionStart+i," with type UVCT and interaction ids ",\
                        [coupl for coupl in diag.get('UVCT_couplings')])
                    else:
                        print("Checking diag #",selectionStart+i,"with type",diag['type'],":",\
                          diag.nice_string(loopAmplitude['structure_repository']))
                    print("============")
                if mode=='individual':
                    reconstructedDiags=AllReconstructedDiags
                    if checkColor:
                        this_born_colorize_obj=born_colorize_obj
                        this_loop_colorize_obj=loop_colorize_obj
                else:
                    if not isinstance(diag,loop_base_objects.LoopUVCTDiagram) and diag['type']==0:
                        reconstructedDiags=AllReconstructedDiags[diagIndex:\
                                                                 diagIndex+1]
                        diagIndex+=1
                        if checkColor:
                            this_born_colorize_obj=born_colorize_obj[bornColorDiagIndex:
                                                        bornColorDiagIndex+1]
                            this_loop_colorize_obj=[]
                            bornColorDiagIndex+=1
                    else:
                        # We assume here the number of base_object.Diagram
                        # generated is correct.
                        if not isinstance(diag,loop_base_objects.LoopUVCTDiagram):
                            # We don't want to count twice the counterterms with
                            # same ID
                            shift=len(set(vert.get('id') for vert in \
                                                       diag.get('CT_vertices')))
                        else:
                            shift=0
                        reconstructedDiags=AllReconstructedDiags[diagIndex:\
                                    diagIndex+shift+1]
                        diagIndex=diagIndex+shift+1
                        if checkColor:
                            this_loop_colorize_obj=loop_colorize_obj[loopColorDiagIndex:
                              loopColorDiagIndex+shift+1]
                            this_born_colorize_obj=[]
                            loopColorDiagIndex+=shift+1                         
                
                if verbose: print("Reconstructed loop diag :",\
                  reconstructedDiags[0].nice_string())
                # Initialize some quantities for the tests
                origDiagNVertices=len(diag['vertices'])
                structNVertices=0
                if isinstance(diag,loop_base_objects.LoopDiagram):
                    for tagElem in diag['tag']:
                        for structID in tagElem[1]:
                            # Just taking out possible vertices with id=0 for safety
                            structNVertices=structNVertices+\
                  len([vert for vert in loopAmplitude['structure_repository'][structID]['vertices']\
                       if vert['id']!=0])
                
                # Check of the loop diagram    
                self.assertEqual(len(reconstructedDiags[0]['vertices']),\
                             origDiagNVertices+structNVertices)
            
                origStructListlength=len(loopAmplitude['structure_repository'])
                if not isinstance(reconstructedDiags[0], loop_base_objects.LoopUVCTDiagram) \
                   and reconstructedDiags[0]['type']!=0:
                    start_leg=reconstructedDiags[0].get_starting_loop_line()
                    finish_leg=reconstructedDiags[0].get_finishing_loop_line()
                    reconstructedDiags[0].tag(loopAmplitude['structure_repository'],\
                      process['model'],start_leg.get('number'),finish_leg.get('number'))
                    # Then make sure it leads to the same canonical tag
                    self.assertEqual(diag['canonical_tag'],\
                                 reconstructedDiags[0]['canonical_tag'])
                    # And that the structure repository is left untouched
                    self.assertEqual(origStructListlength,\
                                 len(loopAmplitude['structure_repository']))
            
                # Check CT diagrams
                if not isinstance(diag, loop_base_objects.LoopUVCTDiagram) \
                   and diag.get('CT_vertices'):
                    # Check that the right number of counter-diagrams is produced
                    # We don't want to count twice the counterterms with same ID
                    self.assertEqual(len(reconstructedDiags)-1,
                      len(set(vert.get('id') for vert in diag.get('CT_vertices'))))
                    for ct_number in range(1,len(reconstructedDiags)):
                        if verbose: print('reconstructed CT diag',ct_number,':',\
                          reconstructedDiags[ct_number].nice_string())
                        # Superficial check of the sanity of the Counter-terms diagrams, based
                        # on the number of vertices building them.
                        self.assertEqual(len(reconstructedDiags[ct_number]['vertices']),\
                             1+structNVertices)

                if checkColor:
                    numEntries=1
                    for vert in [v for v in diag['vertices'] if v['id']!=-1]:
                        numColorKeys=\
          len(process['model'].get('interaction_dict')[vert['id']].get('color'))
                        if numColorKeys>1:
                            numEntries*=numColorKeys
                    if not isinstance(diag, loop_base_objects.LoopUVCTDiagram) and diag['type']==0:
                        # Check born
                        if verbose:
                            print("Born diag colorization :",\
                              list(this_born_colorize_obj[0].keys()))
                        self.assertEqual(len(this_born_colorize_obj[0]),
                          numEntries)

                        # Commented because it is only true when there is only one
                        # lorentz structure per vertex.
                        #self.assertEqual(len(myloopME['diagrams'][i]['amplitudes']),
                        #                 len(this_born_colorize_obj[0].keys()))
                        # Check that the amplitude attribute 'color_indices' is in the
                        # color keys tuples generated
                        for amp in myloopME['diagrams'][i]['amplitudes']:
                            self.assertIn(
                                tuple(amp['color_indices']),
                                list(this_born_colorize_obj[0].keys())
                            )
                            # Make sure the born amplitude number appear in the color key
                            # generated
                            self.assertIn(amp['number'], born_amp_number_apparition)
                            # For the verbose mode, show to which color basis element each
                            # born amplitude contributes to
                            contribution_list=[]
                            for j, a in enumerate(born_color_amplitudes):
                                if amp['number'] in [b[1] for b in a]:
                                    contribution_list.append(j)
                            if verbose:
                                print("Born amplitude number",amp['number'],\
                                "contributes to the following born color basis elements",contribution_list)
                    elif isinstance(diag, loop_base_objects.LoopUVCTDiagram):
                        # Check UVCT diagrams
                        if verbose:
                            print("UVCT diag colorization :",\
                              list(this_loop_colorize_obj[0].keys()))
                        self.assertEqual(len(this_loop_colorize_obj[0]),
                          numEntries)

                        # Commented because it is only true when there is only one
                        # lorentz structure per vertex.
                        #self.assertEqual(len(myloopME['diagrams'][i]['amplitudes']),
                        #                 len(this_born_colorize_obj[0].keys()))
                        # Check that the amplitude attribute 'color_indices' is in the
                        # color keys tuples generated
                        for amp in myloopME['diagrams'][i]['amplitudes']:
                            self.assertIn(
                                tuple(amp['color_indices']),
                                list(this_loop_colorize_obj[0].keys())
                            )
                            # Make sure the born amplitude number appear in the color key
                            # generated
                            self.assertIn(amp['number'], loop_amp_number_apparition)
                            # For the verbose mode, show to which color basis element each
                            # born amplitude contributes to
                            contribution_list=[]
                            for j, a in enumerate(loop_color_amplitudes):
                                if amp['number'] in [b[1] for b in a]:
                                    contribution_list.append(j)
                            if verbose:
                                print("UVCT amplitude number",amp['number'],\
                                "contributes to the following born color basis elements",contribution_list)                        
                    else:
                        structEntries=1
                        for tagElem in diag['canonical_tag']:
                            for structID in tagElem[1]:
                                # Just taking out possible vertices with id=0
                                # for safety
                                for vert in [v for v in \
          loopAmplitude['structure_repository'][structID]['vertices'] if v['id']!=0]:
                                    numColorKeys=\
          len(process['model'].get('interaction_dict')[vert['id']].get('color'))
                                    if numColorKeys>1:
                                        structEntries*=numColorKeys
                        # Check the number of key entries for the loop diagram
                        if verbose:
                            print("Loop diag colorization :",\
                              list(this_loop_colorize_obj[0].keys()))
                        self.assertEqual(len(list(this_loop_colorize_obj[0].keys())),
                          numEntries*structEntries)
                        loop_amps=[]
                        for loopamp in myloopME['diagrams'][i].get_loop_amplitudes():
                            loop_amps.extend(loopamp['amplitudes'])
                        # Commented because it is only true when there is only one
                        # lorentz structure per vertex.                        
                        #self.assertEqual(len(loop_amps),\
                        #          len(this_loop_colorize_obj[0].keys()))
                        # Check that the loop amplitudes attributes 'color_indices' are in the
                        # color keys tuples generated
                        for amp in loop_amps:
                            self.assertIn(
                                tuple(amp['color_indices']),
                                list(this_loop_colorize_obj[0].keys())
                            )
                            self.assertIn(amp['number'], loop_amp_number_apparition)
                            # For the verbose mode, show to which color basis element each
                            # loop amplitude contributes to
                            contribution_list=[]
                            for j, a in enumerate(loop_color_amplitudes):
                                if amp['number'] in [b[1] for b in a]:
                                    contribution_list.append(j)
                            if verbose:
                                print("Loop amplitude number",amp['number'],\
                                "contributes to the following loop color basis elements",contribution_list)
                        # Check the number of key entries for the counter-terms                        
                        if diag.get('CT_vertices'):
                            # We don't want to count twice the counterterms with same ID
                            self.assertEqual(len(set(vert.get('id') for vert in \
                              diag.get('CT_vertices'))),len(this_loop_colorize_obj)-1)
                            # Don't forget that in get_base_amplitude the CT are given sorted
                            # according to their vertex id
                            ctverts=copy.copy(diag.get('CT_vertices'))
                            ctverts=sorted(ctverts, key=lambda vert: vert['id'])
                            for ct_number in range(1,len(reconstructedDiags)):
                                ct_vert=ctverts[ct_number-1]                                
                                nCTColor=len(process['model'].get('interaction_dict')[ct_vert['id']].get('color'))
                                if nCTColor==0: nCTColor=1
                                if verbose:
                                    print("CT diag",ct_number,"colorization :",\
                                      list(this_loop_colorize_obj[ct_number].keys()))
                                self.assertEqual(len(list(this_loop_colorize_obj[ct_number].keys())),\
                                  structEntries*nCTColor)
                                ct_amps=[a for a in myloopME['diagrams'][i].get_ct_amplitudes() \
                                  if a['interaction_id']==ct_vert['id']]
                                # Commented because it is only true when there is only one
                                # lorentz structure per vertex.      
                                #self.assertEqual(len(ct_amps),\
                                #  len(this_loop_colorize_obj[ct_number].keys()))
                                # Check that the ct amplitudes attributes 'color_indices' are in the
                                # color keys tuples generated
                                for amp in ct_amps:
                                    self.assertIn(
                                        tuple(amp['color_indices']),
                                        list(this_loop_colorize_obj[ct_number].keys())
                                    )
                                    self.assertIn(amp['number'], loop_amp_number_apparition)
                                    # For the verbose mode, show to which color basis element each
                                    # CT amplitude contributes to
                                    contribution_list=[]
                                    for j, a in enumerate(loop_color_amplitudes):
                                        if amp['number'] in [b[1] for b in a]:
                                            contribution_list.append(j)
                                    if verbose:
                                        print("CT amplitude number",amp['number'],\
                                        "contributes to the following loop color basis elements",contribution_list)
        return myloopME                                                                              
    
    def test_helas_diagrams_ddx_uux(self):
        """Test the generation of the helas diagrams for the process dd~>uu
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':-1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':2,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':-2,
                                         'state':True}))
        
        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        self.check_HME_individual_diag_sanity(myamplitude,myproc)
                
        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{'QED':0},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)

    def test_helas_diagrams_gg_gg(self):
        """Test the generation of the helas diagrams for the loop process g g > g g
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        self.check_HME_individual_diag_sanity(myamplitude,myproc)
        
        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        #print "CT interaction considered=",self.myloopmodel.get_interaction(8)
        #self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc,selection=[(152,155)],verbose=True)
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)
        
    def test_helas_diagrams_gg_ggg(self):
        """Test the generation of all the helas diagrams for the loop process 
           gg > ggg. This test is quite time consuming (30 sec) so it is
           commented out by default.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        
        self.check_HME_individual_diag_sanity(myamplitude,myproc)
        
        # Skip the lengthy check for the equivalent NLO process
        return
    
        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)

    def test_helas_diagrams_gg_wpwmttx(self):
        """Test the generation of all the helas diagrams for the loop process 
           gg > w+w-tt~ for which Fabio got an error in the color keys at
           helas generation time.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':24,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':-24,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':6,
                                         'state':True}))

        myleglist.append(base_objects.Leg({'id':-6,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{'WEIGHTE':6},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        self.check_HME_individual_diag_sanity(myamplitude,myproc)
        
        # Skip the lengthy check for the equivalent NLO process
        return
        
        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{'WEIGHTED':6},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        #print "CT interaction considered=",self.myloopmodel.get_interaction(8)
        #self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc,selection=[(152,155)],verbose=True)
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)

    def test_helas_diagrams_gd_gd(self):
        """Test the generation of all the helas diagrams for the loop process 
           gd > gd.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        
        self.check_HME_individual_diag_sanity(myamplitude,myproc)

        # Skip the lengthy check for the equivalent NLO process
        #return

        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        ME=self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)
        target_lorentz=[(('VVVV1',), ('L','P0'), 1), (('FFV1',), (), 1), 
                        (('R2_GG_1', 'R2_GG_3'), (), 0), (('VVV1',), ('L','P0'), 1),
                        (('FFV1',), ('L',), 1), (('FFV1',), (), 0),
                        (('GHGHG',), ('L',), 1), (('VVV1',), (), 0), 
                        (('R2_GG_1',), (), 0), (('FFV1',), (), 2), 
                        (('GHGHG',), ('L',), 2), 
                        (('R2_GG_1', 'R2_GG_2'), (), 0), (('VVV1',), ('P0',), 1),
                        (('FFV1',), ('L','P0'), 3), (('FFV1',), ('P0',), 3),
                        (('FFV1',), ('L',), 2), (('VVVV4',), ('L','P0'), 1), 
                        (('R2_QQ_1',), (), 0), (('VVVV3',), ('L','P0'), 1)]
        self.assertEqual(set(target_lorentz),set(ME.get_used_lorentz()))

    def test_helas_diagrams_gd_ggd(self):

        """Test the generation of all the helas diagrams for the loop process 
           gd > ggd. This test is quite time consuming (30 sec) so it is
           commented out by default.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':True}))

        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        
        self.check_HME_individual_diag_sanity(myamplitude,myproc)

        # Skip the lengthy check for the equivalent NLO process
        return

        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)

    def test_helas_diagrams_ud_ggdu(self):

        """Test the generation of all the helas diagrams for the loop process 
           ud > ggdu. This test is quite time consuming (1min) so it is
           commented out by default.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':2,
                                         'state':True}))
        
        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        
        self.check_HME_individual_diag_sanity(myamplitude,myproc)

        # Skip the lengthy check for the equivalent NLO process
        return

        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)
        
    def test_helas_diagrams_dxd_gz(self):

        """Test the generation of all the helas diagrams for the loop process 
           d~d > gz.
        """

        myleglist = base_objects.LegList()
        myleglist.append(base_objects.Leg({'id':-1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':1,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                         'state':True}))
        myleglist.append(base_objects.Leg({'id':23,
                                         'state':True}))
        
        myproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'squared_orders':{}})
    
        myamplitude = diagram_generation.Amplitude()
        myamplitude.set('process', myproc)
        myamplitude.generate_diagrams()
        
        self.check_HME_individual_diag_sanity(myamplitude,myproc)

        # Skip the lengthy check for the equivalent NLO process
        #return

        myloopproc = base_objects.Process({'legs':myleglist,
                                        'model':self.myloopmodel,
                                        'orders':{},
                                        'perturbation_couplings':['QCD',],
                                        'squared_orders':{}})
    
        myloopamplitude = loop_diagram_generation.LoopAmplitude()
        myloopamplitude.set('process', myloopproc)
        myloopamplitude.generate_diagrams()
        
        self.check_LHME_individual_diag_sanity(myloopamplitude,myloopproc)

    def test_fermionfactor_flipped_lcut_fermion(self):
        """Test the sign of the loops whose starting L-cut fermion has a
        flipped fermion flow.

        They start from the charge conjugate of the unit currents, WL(*,*,*,-1)
        in loop_matrix_standalone.inc. This single matrix is the one for an
        incoming fermion, as in g u > ul go. For an outgoing one, as in
        g u~ > ul~ go, it has the wrong sign, which the fermion factor must
        compensate. The signs were checked with the numerical result of the
        same processes with swapped legs (u g > go ul and u~ g > go ul~), where
        no L-cut fermion is flipped.

        The non-optimized output must start from the same currents, which it
        gets from LCUT_CF and LCUT_CAF."""

        model = models.import_model(os.path.join(_file_path, os.path.pardir,
                                    os.path.pardir, 'input_files', 'loop_MSSM'),
                                    options={'apply_flavor_grouping': False})

        for ids, state, sign in (((21, 2, 1000002, 1000021), 'incoming', 1),
                                 ((21, -2, -1000002, 1000021), 'outgoing', -1)):
            legs = base_objects.LegList([base_objects.Leg(
                {'id': pdg, 'state': i > 1}) for i, pdg in enumerate(ids)])
            amplitude = loop_diagram_generation.LoopAmplitude()
            amplitude.set('process', base_objects.Process(
                {'legs': legs, 'model': model, 'orders': {'QED': 0},
                 'perturbation_couplings': ['QCD'], 'squared_orders': {}}))
            amplitude.generate_diagrams()
            me = loop_helas_objects.LoopHelasMatrixElement(
                amplitude, gen_color=False, optimized_output=True)

            # All the Born amplitudes have the same sign
            born = set(amp.get('fermionfactor') for diag in
                       me.get_born_diagrams() for amp in diag.get('amplitudes'))
            self.assertEqual(len(born), 1)
            born = born.pop()

            flipped = []
            writer = helas_call_writers.FortranUFOHelasCallWriter(model)
            for diag in me.get_loop_diagrams():
                for loopamp in diag.get_loop_amplitudes():
                    start = loopamp.get_starting_loop_wavefunction()
                    self.assertEqual('LCUT_C' in
                                     writer.get_wavefunction_call(start),
                                     start.get('fermionflow') < 0)
                    if start.get('fermionflow') < 0:
                        self.assertEqual(start.get('state'), state)
                        flipped.extend(amp.get('fermionfactor')
                                       for amp in loopamp.get('amplitudes'))
            self.assertEqual(flipped, [sign * born] * 2)


class GroupedLoopFlavorTest(unittest.TestCase):
    """Flavour rows of a grouped virtual: q q > q q, q = u d.

    Its rows are d d > d d, d u > d u and u u > u u. Each row must keep the
    loop diagrams of its ungrouped process, have them reduced, and be
    normalised with its own identical-particle factor
    (dev/notes/nlo_flavour_grouping_validation.md, K16).
    """

    @classmethod
    def setUpClass(cls):
        import madgraph.interface.master_interface as MGCmd
        cls.matrix_elements = {}
        for grouped in (True, False):
            interface = MGCmd.MasterCmd()
            interface.no_notification()
            for line in ['set apply_flavor_grouping %s --no_save' % grouped,
                         'set nlo_flavor_grouping %s --no_save' % grouped,
                         'import model loop_sm-no_b_mass',
                         'define q = u d',
                         'generate q q > q q [virt=QCD]']:
                interface.exec_cmd(line, errorhandling=False)
            cls.matrix_elements[grouped] = loop_helas_objects.LoopHelasProcess(
                interface._curr_amps, optimized_output=True
            ).get_matrix_elements()

    @staticmethod
    def virtual_entries(matrix_element):
        """The loop-template entries and flavour masks, as the exporter
        makes them."""
        import madgraph.loop.loop_exporters as loop_exporters
        exporter_class = loop_exporters.LoopProcessOptimizedExporterFortranSA
        exporter = exporter_class.__new__(exporter_class)
        replace_dict = {'proc_prefix': ''}
        exporter.set_virtual_flavor_replace_dict_entries(replace_dict,
                                                         matrix_element)
        return replace_dict

    @staticmethod
    def key(pdgs):
        return (tuple(sorted(pdgs[:2])), tuple(sorted(pdgs[2:])))

    def test_grouped_rows_keep_the_loops_of_their_process(self):
        """Loop diagrams whose flavour cannot flow around the loop are
        dropped for that row.

        In u u > u u, the boxes that join the two initial quarks to the two
        final ones in crossed order have no u d > u d counterpart: the loop
        quark would change flavour. Loop amplitudes used to pass the flavour
        check unseen, so the grouped d u > d u kept them, and also kept rows
        such as d d > u u that no diagram allows.
        """

        loops = {}
        for matrix_element in self.matrix_elements[False]:
            for process in matrix_element.get('processes'):
                pdgs = [leg.get('id') for leg in process.get('legs')]
                loops[self.key(pdgs)] = len(
                    matrix_element.get_loop_diagrams())
            # One row: no identical-particle correction is written.
            replace_dict = self.virtual_entries(matrix_element)
            self.assertEqual(replace_dict['virtual_iden_broken_sym'], '')
            self.assertEqual(replace_dict['virtual_broken_sym_decl'], '')
        self.assertEqual(loops[((1, 2), (1, 2))], 10)
        self.assertEqual(loops[((2, 2), (2, 2))], 20)

        [grouped] = self.matrix_elements[True]
        self.virtual_entries(grouped)
        rows = [tuple(row) for row in grouped.get('allowed_flavors')]
        self.assertEqual(sorted(self.key(row) for row in rows),
                         sorted(loops))
        for bit, row in enumerate(rows):
            kept = [ldiag for ldiag in grouped.get_loop_diagrams()
                    if 'flavor_mask' not in ldiag or
                    ldiag['flavor_mask'] >> bit & 1]
            self.assertEqual(len(kept), loops[self.key(row)], row)

    def test_grouped_loop_groups_are_reduced_for_every_row(self):
        """A loop group is reduced for each row any of its loops is kept for,
        and the loop parts get the identical-particle factor of the row.

        A group adds the coefficients of loops with the same denominators: in
        the grouped u u > u u a crossed box, dropped for d u > d u, shares
        them with a box that d u > d u keeps. Its reduction used to follow the
        mask of the group's first loop, the crossed box, so the kept box was
        left out of d u > d u.
        """
        import re
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        import madgraph.loop.loop_exporters as loop_exporters

        [grouped] = self.matrix_elements[True]
        replace_dict = self.virtual_entries(grouped)
        self.assertEqual(replace_dict['virtual_iden_broken_sym'],
                         '*DBLE(BROKEN_SYM(FLAVOR))')
        self.assertEqual(replace_dict['virtual_broken_sym_decl'],
                         ',BROKEN_SYM')
        # born_matrix.f defines BROKEN_SYM: a second one would clash.
        self.assertEqual(replace_dict['virtual_broken_sym_function'], '')
        template_dir = os.path.join(root_path, os.path.pardir, os.path.pardir,
                                    'madgraph', 'iolibs', 'template_files')
        for loop_dir, ans in (('loop', 'ANS(K)'),
                              ('loop_optimized', 'ANS(K,I)')):
            with open(os.path.join(template_dir, loop_dir,
                                   'loop_matrix_standalone.inc')) as stream:
                self.assertIn('%s=%s/DBLE(IDEN)%%(virtual_iden_broken_sym)s'
                              % (ans, ans), stream.read())
        n_rows = len(grouped.get('allowed_flavors'))
        model = grouped.get('processes')[0].get('model')
        aloha_model = create_aloha.AbstractALOHAModel(model.get('modelpath'))
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        grouped.compute_all_analytic_information(aloha_model)
        writer = helas_call_writers.FortranUFOHelasCallWriterOptimized(model)
        loop_exporters.LoopProcessOptimizedExporterFortranSA.\
            set_virtual_flavor_writer_state(writer, replace_dict, grouped)

        def rows_of(mask):
            if mask is None:
                return set(range(n_rows))
            return set(bit for bit in range(n_rows) if mask >> bit & 1)

        def guarded_rows(call):
            if not call.startswith('IF'):
                return set(range(n_rows))
            rows = set()
            for literal, first in re.findall(
                    r'BTEST\((-?\d+)_8,ACTIVE_VIRTUAL_FLAVOR_INDEX-(\d+)\)',
                    call):
                mask = int(literal) % (1 << 64)
                rows |= set(int(first) - 1 + bit for bit in range(64)
                            if mask >> bit & 1)
            return rows

        lamps = dict((lamp.get('number'), lamp)
                     for ldiag in grouped.get_loop_diagrams()
                     for lamp in ldiag.get_loop_amplitudes())
        calls = writer.get_loop_CT_calls(grouped)
        mixed = 0
        groups = 0
        for comment, call in zip(calls, calls[1:]):
            if not comment.startswith('# CutTools call for loop numbers'):
                continue
            groups += 1
            members = [lamps[int(number)] for number in
                       comment.split()[-1].split(',')]
            masks = [lamp['flavor_mask'] if 'flavor_mask' in lamp else None
                     for lamp in members]
            mixed += len(set(masks)) > 1
            needed = set()
            for mask in masks:
                needed |= rows_of(mask)
            self.assertEqual(guarded_rows(call), needed, comment)
        self.assertEqual(groups, len(grouped.get('loop_groups')))
        self.assertGreater(mixed, 0)


class LoopGroupDenominatorTest(unittest.TestCase):
    """Loops with the same propagators are in one group, reduced once.

    The key of a group held the external legs of each propagator in the order
    in which they were combined: loops with the legs (1,2) and (2,1) made two
    groups, and the same integrals were reduced twice, e.g. 272 groups instead
    of 164 for g g > t t~ g.
    """

    @staticmethod
    def matrix_element(grouped, *commands):
        """The one loop matrix element of the commands, with its ranks."""
        import madgraph.interface.master_interface as MGCmd
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ('set apply_flavor_grouping %s --no_save' % grouped,
                     'set nlo_flavor_grouping %s --no_save' % grouped
                     ) + commands:
            interface.exec_cmd(line, errorhandling=False)
        [matrix_element] = loop_helas_objects.LoopHelasProcess(
            interface._curr_amps, optimized_output=True).get_matrix_elements()
        model = matrix_element.get('processes')[0].get('model')
        aloha_model = create_aloha.AbstractALOHAModel(model.get('modelpath'))
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        matrix_element.compute_all_analytic_information(aloha_model)
        return matrix_element

    def check_groups(self, matrix_element):
        """Each loop is in the one group of its propagators, whatever the
        order of the legs of a propagator. Returns the number of groups."""
        def propagators(lamp):
            legs = []
            lwf = lamp.get_final_loop_wavefunction()
            while lwf.get_loop_mother():
                legs.append((frozenset(lwf.get_struct_external_leg_ids()),
                             lamp.get_loop_mass(lwf)))
                lwf = lwf.get_loop_mother()
            return tuple(legs)

        groups = matrix_element.get('loop_groups')
        found = []
        for index, (_, lamps) in enumerate(groups):
            self.assertEqual(len(set(propagators(lamp) for lamp in lamps)), 1)
            found.append(propagators(lamps[0]))
            self.assertEqual([lamp.get('loop_group_id') for lamp in lamps],
                             [index] * len(lamps))
            # the first loop is the one the reduction takes its rank from
            ranks = [lamp.get_analytic_info('wavefunction_rank')
                     for lamp in lamps]
            self.assertEqual(ranks[0], max(ranks))
        self.assertEqual(len(set(found)), len(found))
        self.assertEqual(
            sum(len(lamps) for _, lamps in groups),
            sum(len(ldiag.get_loop_amplitudes())
                for ldiag in matrix_element.get_loop_diagrams()))
        return len(groups)

    def test_loop_groups_do_not_depend_on_the_leg_order(self):
        """g g > t t~ has 26 sets of loop propagators (28 groups before)."""
        matrix_element = self.matrix_element(
            False, 'import model loop_sm', 'generate g g > t t~ [virt=QCD]')
        self.assertEqual(self.check_groups(matrix_element), 26)

    def test_loop_groups_of_several_flavour_rows(self):
        """q q > q q g, q = u d: 69 groups (102 before), some of loops kept
        for different rows. Each row is reduced once per group with a loop
        kept for it, with a rank that covers all the loops of the row."""
        matrix_element = self.matrix_element(
            True, 'import model loop_sm-no_b_mass', 'define q = u d',
            'generate q q > q q g [virt=QCD]')
        GroupedLoopFlavorTest.virtual_entries(matrix_element)
        self.assertEqual(self.check_groups(matrix_element), 69)
        n_rows = len(matrix_element.get('allowed_flavors'))
        self.assertEqual(n_rows, 3)
        every_row = (1 << n_rows) - 1

        def rows_of(obj):
            return obj['flavor_mask'] if 'flavor_mask' in obj else every_row

        def rank(lamp):
            return lamp.get_analytic_info('wavefunction_rank')

        mixed = 0
        for _, lamps in matrix_element.get('loop_groups'):
            mixed += len(set(rows_of(lamp) for lamp in lamps)) > 1
            reductions = [
                (lamp, rows_of(lamp) if rows is None else rows)
                for lamp, rows in loop_helas_objects.loop_group_reductions(
                    lamps, n_rows)]
            for bit in range(n_rows):
                kept = [lamp for lamp in lamps if rows_of(lamp) >> bit & 1]
                calls = [lamp for lamp, rows in reductions if rows >> bit & 1]
                self.assertEqual(len(calls), 1 if kept else 0)
                if kept:
                    self.assertGreaterEqual(rank(calls[0]),
                                            max(rank(lamp) for lamp in kept))
        self.assertEqual(mixed, 17)


class GroupedLoopSingleRowFlavorTest(unittest.TestCase):
    """A grouped virtual with a single flavour row: u d > u d.

    Its final state is _quark _quark, so IDEN counts two identical particles
    where u d has none. BROKEN_SYM(FLAVOR) corrects IDEN per row, but it was
    only written for several rows: the grouped u d > u d virtual was half the
    ungrouped one (finite part 1.90178155E-03 instead of 3.80356310E-03 at the
    point of check_sa.f). The split of a [virt=] multiprocess makes such
    processes, e.g. u d > u d from p p > j j.
    """

    @classmethod
    def setUpClass(cls):
        import madgraph.interface.master_interface as MGCmd
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set nlo_flavor_grouping True --no_save',
                     'import model loop_sm-no_b_mass',
                     'generate u d > u d [virt=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        [cls.matrix_element] = loop_helas_objects.LoopHelasProcess(
            interface._curr_amps, optimized_output=True
        ).get_matrix_elements()

    def test_single_row_gets_its_identical_particle_factor(self):
        """The one row gets the BROKEN_SYM correction of born_matrix.f."""
        replace_dict = GroupedLoopFlavorTest.virtual_entries(
            self.matrix_element)
        self.assertEqual(replace_dict['nvirtual_flavors'], 1)
        self.assertEqual([tuple(row) for row in
                          self.matrix_element.get('allowed_flavors_pdgs')],
                         [(2, 1, 2, 1)])
        self.assertEqual(replace_dict['virtual_iden_broken_sym'],
                         '*DBLE(BROKEN_SYM(FLAVOR))')
        self.assertEqual(replace_dict['virtual_broken_sym_decl'],
                         ',BROKEN_SYM')
        self.assertEqual(replace_dict['virtual_broken_sym_function'], '')


class GroupedLoopCkmFlavorTest(unittest.TestCase):
    """The reduction of a loop group reads momenta computed for its row (K49).

    With the CKM matrix, the u d~ and u s~ rows of the grouped q q~ > w+ g
    attach the W to the quark with two wavefunctions, each computed for its
    own rows, and the loops of both rows share their denominators. The one
    reduction call of the group took its momenta from the wavefunction of the
    u d~ rows: a u s~ point got those of an earlier point, or none, and
    stopped with 'energy is not conserved (flag:CT692)'.
    """

    def test_reduction_momenta_are_computed_for_the_row(self):
        import re
        import madgraph.interface.master_interface as MGCmd
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        import madgraph.loop.loop_exporters as loop_exporters
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set nlo_flavor_grouping True --no_save',
                     'import model loop_sm-ckm', 'define q = u c',
                     'define qx = d~ s~', 'generate q qx > w+ g [virt=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        [grouped] = loop_helas_objects.LoopHelasProcess(
            interface._curr_amps, optimized_output=True).get_matrix_elements()
        replace_dict = GroupedLoopFlavorTest.virtual_entries(grouped)
        model = grouped.get('processes')[0].get('model')
        aloha_model = create_aloha.AbstractALOHAModel(model.get('modelpath'))
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        grouped.compute_all_analytic_information(aloha_model)
        writer = helas_call_writers.FortranUFOHelasCallWriterOptimized(model)
        loop_exporters.LoopProcessOptimizedExporterFortranSA.\
            set_virtual_flavor_writer_state(writer, replace_dict, grouped)
        every_row = (1 << len(grouped.get('allowed_flavors'))) - 1

        def rows_of(obj):
            return obj['flavor_mask'] if 'flavor_mask' in obj else every_row

        computed = dict((wf.get('number'), rows_of(wf))
                        for wf in grouped.get_all_wavefunctions()
                        if not wf.get('is_loop'))
        needed = {}
        for group, (_, lamps) in enumerate(grouped.get('loop_groups'), 1):
            needed[group] = 0
            for lamp in lamps:
                needed[group] |= rows_of(lamp)
        # Each loop is kept for the rows whose W coupling it has only: the
        # diagonal couplings of FLV_11, or the others, never all four rows.
        # The R2 of the W vertex, in the same diagram, has all of them.
        for ldiag in grouped.get_loop_diagrams():
            for lamp in ldiag.get_loop_amplitudes():
                self.assertEqual(bin(rows_of(lamp)).count('1'), 2)
        closed = {}
        for call in writer.get_coef_construction_calls(grouped)[0]:
            match = re.search(r'CREATE_LOOP_COEFS\(.*,(\d+),H\)', call)
            if match:
                guard = re.search(r'BTEST\((\d+)_8', call)
                closed[int(match.group(1))] = \
                    int(guard.group(1)) if guard else every_row
        self.assertEqual(closed, dict(
            (lamp.get('amplitudes')[0].get('number'), rows_of(lamp))
            for ldiag in grouped.get_loop_diagrams()
            for lamp in ldiag.get_loop_amplitudes()))
        reduced = {}
        for call in writer.get_loop_CT_calls(grouped):
            if call.startswith('#'):
                continue
            lines, arguments = re.search(r'LOOP_(\d+)\((.*)\)', call).groups()
            arguments = arguments.split(',')
            guard = re.search(r'BTEST\((\d+)_8', call)
            rows = int(guard.group(1)) if guard else every_row
            group = int(arguments[-1])
            self.assertFalse(reduced.get(group, 0) & rows,
                             'a row is reduced twice: %s' % call)
            reduced[group] = reduced.get(group, 0) | rows
            for number in arguments[:int(lines)]:
                self.assertFalse(rows & ~computed[int(number)],
                                 'momenta not computed for a row: %s' % call)
        self.assertEqual(reduced, needed)


class GroupedLoopInducedFlavorTest(unittest.TestCase):
    """Flavour rows of a grouped loop-induced virtual: g g > l+ l- g, l = e mu.

    loop_matrix.f normalises each row with ANS/IDEN*BROKEN_SYM(FLAVOR), as
    for any grouped virtual (GroupedLoopFlavorTest). BROKEN_SYM is defined in
    born_matrix.f, which a loop-induced process does not have: the
    g g > e+ e- g subprocess of the grouped standalone output of
    p p > e+ e- j [virt=QCD] did not link (ML5_4_BROKEN_SYM undefined).
    loop_matrix.f now defines it for such a process.
    """

    @classmethod
    def setUpClass(cls):
        import madgraph.interface.master_interface as MGCmd
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set nlo_flavor_grouping True --no_save',
                     'import model loop_sm-no_b_mass',
                     'generate g g > l+ l- g [sqrvirt=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        [cls.matrix_element] = loop_helas_objects.LoopHelasProcess(
            interface._curr_amps, optimized_output=True
        ).get_matrix_elements()

    def test_loop_induced_rows_define_their_broken_sym(self):
        """loop_matrix.f defines the BROKEN_SYM that it calls."""
        import re
        self.assertFalse(
            self.matrix_element.get('processes')[0].get('has_born'))
        self.assertEqual(len(self.matrix_element.get('allowed_flavors')), 2)
        replace_dict = GroupedLoopFlavorTest.virtual_entries(
            self.matrix_element)
        self.assertEqual(replace_dict['virtual_iden_broken_sym'],
                         '*DBLE(BROKEN_SYM(FLAVOR))')
        self.assertEqual(
            re.findall(r'INTEGER FUNCTION (\w+)\(FLAV\)',
                       replace_dict['virtual_broken_sym_function']),
            ['BROKEN_SYM'])
        # Both loop templates write it next to GET_VIRTUAL_FLAVOR.
        template_dir = os.path.join(root_path, os.path.pardir, os.path.pardir,
                                    'madgraph', 'iolibs', 'template_files')
        for loop_dir in ('loop', 'loop_optimized'):
            with open(os.path.join(template_dir, loop_dir,
                                   'loop_matrix_standalone.inc')) as stream:
                self.assertIn('%(virtual_flavor_array_function)s'
                              '%(virtual_broken_sym_function)s',
                              stream.read())

    def test_couplings_inside_the_loop_separate_rows(self):
        """Rows are identical if the couplings around each loop are too. The
        vertex loop of q q~ > z holds the Z q q coupling, and nothing else in
        its diagram depends on it: u and d are not one flavour class."""
        import madgraph.interface.master_interface as MGCmd
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set nlo_flavor_grouping True --no_save',
                     'import model loop_sm-no_b_mass',
                     'define q = u d s c',
                     'define qx = u~ d~ s~ c~',
                     'generate q qx > z [sqrvirt=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        [matrix_element] = loop_helas_objects.LoopHelasProcess(
            interface._curr_amps, optimized_output=True
        ).get_matrix_elements()
        model = matrix_element.get('processes')[0].get('model')
        loops = [amplitude for diagram in matrix_element.get('diagrams')
                 for amplitude in diagram.get('amplitudes')
                 if isinstance(amplitude,
                               loop_helas_objects.LoopHelasAmplitude)]
        self.assertTrue(loops)
        couplings = {}
        for flavor, pdgs in zip(*matrix_element.get_external_flavors(
                                                          return_pdgs=True)):
            matrix_element.get_coupling_for_flv(flavor, model)
            couplings[abs(pdgs[0])] = [loop.get_coupling_for_flavor(model)
                                       for loop in loops]
        self.assertEqual(couplings[2], couplings[4])
        self.assertEqual(couplings[1], couplings[3])
        self.assertNotEqual(couplings[1], couplings[2])
        # one flavour of the L-cut quark closes the loop, with its 3 vertices
        self.assertEqual([len(couplings[1][0]), len(couplings[1][0][0])],
                         [1, 3])
        classes = matrix_element.get_external_flavors_with_iden(
                                                          return_pdgs=True)[1]
        self.assertEqual(sorted(sorted(abs(pdgs[0]) for pdgs in rows)
                                for rows in classes), [[1, 3], [2, 4]])


class GroupedLoopMultiprocessFlavorTest(unittest.TestCase):
    """The flavours a grouped [virt=] multiprocess asks for.

    loop_interface.do_add splits a process definition with a multiparticle
    label into its processes (ProcessDefinition.__iter__) and adds each one
    again from its printed form. That form names the merged particle of a leg
    (_anti_lepton) where the definition named some of its flavours only
    (e+), so p p > e+ e- j [virt=QCD] got the mu+ mu- rows too, and every
    row of a merged quark with `define qa = u d~`. The iteration also kept a
    single process per set of merged ids: of the u u~ and d~ d of qa qb,
    only u u~.
    """

    @classmethod
    def setUpClass(cls):
        import madgraph.interface.master_interface as MGCmd
        cls.interface = MGCmd.MasterCmd()
        cls.interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set nlo_flavor_grouping True --no_save',
                     'import model loop_sm',
                     'define qa = u d~',
                     'define qb = u~ d']:
            cls.interface.exec_cmd(line, errorhandling=False)

    def test_split_processes_keep_their_leg_flavors(self):
        """Every process of the definition keeps the flavours of its legs."""
        procdef = self.interface.extract_process('p p > e+ e- j')
        processes = list(procdef)
        # 6 initial states (g g, g q, g q~, q q, q q~, q~ q~) x 3 jets: the
        # double counting of unrestricted legs is removed as before.
        self.assertEqual(len(processes), 18)
        for process in processes:
            self.assertEqual([leg.get('flavor') for leg in
                              process.get('legs')[2:4]], [[-11], [11]])
        # The initial-state flavours are crossed, as in
        # MultiProcess.generate_multi_amplitudes.
        found = set()
        for process in self.interface.extract_process('qa qb > e+ e-'):
            legs = process.get('legs')[:2]
            found.add(tuple((leg.get('id'), tuple(leg.get('flavor')))
                            for leg in legs))
        self.assertEqual(found, set([((81, (-2,)), (-81, (2,))),
                                     ((81, (-2,)), (81, (-1,))),
                                     ((-81, (1,)), (-81, (2,))),
                                     ((-81, (1,)), (81, (-1,)))]))

    def test_split_virtuals_have_the_rows_asked_for(self):
        """qa qb > e+ e- [virt=QCD]: u u~ and d~ d, with e only."""
        self.interface.exec_cmd('generate qa qb > e+ e- [virt=QCD]',
                                errorhandling=False)
        rows = []
        for matrix_element in loop_helas_objects.LoopHelasProcess(
                self.interface._curr_amps,
                optimized_output=True).get_matrix_elements():
            if not matrix_element._flavor_is_populated():
                matrix_element.populate_flavor_validity()
            rows.extend(tuple(row) for row in
                        matrix_element.get('allowed_flavors_pdgs'))
        self.assertEqual(sorted(rows), [(-1, 1, -11, 11), (2, -2, -11, 11)])

    def rows_of_matrix_elements(self):
        """The rows of each matrix element of the current processes."""
        rows = []
        for matrix_element in loop_helas_objects.LoopHelasProcess(
                self.interface._curr_amps,
                optimized_output=True).get_matrix_elements():
            rows.append(sorted(tuple(row) for row in
                               matrix_element.get_external_flavors(
                                   return_pdgs=True)[1]))
        return rows

    def test_split_drops_processes_without_rows(self):
        """u u~ > v [virt=QCD], v = z w+: u u~ > w+ allows no row.

        Its amplitude has the diagrams of u d~ > w+, the other flavours of the
        merged quarks. A loop matrix element is not trimmed, so it was kept
        with no row: the output stopped with NoFlavorError, or a loop-induced
        one was written with an invented row. It is dropped like a tree-level
        one."""
        self.interface.exec_cmd('define v = z w+', errorhandling=False)
        self.interface.exec_cmd('generate u u~ > v [virt=QCD]',
                                errorhandling=False)
        self.assertEqual(len(self.interface._curr_amps), 2)
        self.assertEqual(self.rows_of_matrix_elements(), [[(2, -2, 23)]])

    def test_add_process_with_other_flavours(self):
        """u u~ > mu+ mu- [virt=QCD] after u u~ > e+ e- [virt=QCD].

        Their amplitudes only differ by the flavours of the lepton legs, which
        the test for a process already generated did not look at: the second
        one was dropped as already there."""
        self.interface.exec_cmd('generate u u~ > e+ e- [virt=QCD]',
                                errorhandling=False)
        self.interface.exec_cmd('add process u u~ > mu+ mu- [virt=QCD]',
                                errorhandling=False)
        self.assertEqual(len(self.interface._curr_amps), 2)
        self.assertEqual(sorted(sum(self.rows_of_matrix_elements(), [])),
                         [(2, -2, -13, 13), (2, -2, -11, 11)])
        # A process asked for twice is still dropped.
        self.interface.exec_cmd('add process u u~ > e+ e- [virt=QCD]',
                                errorhandling=False)
        self.assertEqual(len(self.interface._curr_amps), 2)

    def test_split_keeps_polarizations_apart(self):
        """u d~ > v{0} v{T}, v = z w+: z{0} w+{T} and w+{0} z{T} are two
        processes, but the double-counting tags had no polarizations and kept
        the first one only."""
        self.interface.exec_cmd('define v = z w+', errorhandling=False)
        found = []
        for process in self.interface.extract_process('u d~ > v{0} v{T}'):
            found.append(tuple((leg.get('id'), tuple(leg.get('polarization')))
                               for leg in process.get('legs')[2:]))
        ids = sorted(tuple(pdg for pdg, _ in legs) for legs in found)
        self.assertEqual(ids, [(23, 23), (23, 24), (24, 23), (24, 24)])
        longitudinal = found[0][0][1]
        for legs in found:
            self.assertEqual(legs[0][1], longitudinal)
            self.assertNotEqual(legs[1][1], longitudinal)
