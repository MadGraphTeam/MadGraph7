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

"""Testing modules for fks_helas_objects module"""

from __future__ import absolute_import
import sys
import os
import shutil
root_path = os.path.split(os.path.dirname(os.path.realpath( __file__ )))[0]
sys.path.insert(0, os.path.join(root_path,'..','..'))

import tests.unit_tests as unittest
import madgraph.various.misc as misc
from madgraph import MadGraph5Error
import madgraph.interface.master_interface as MGCmd
import madgraph.fks.fks_base as fks_base
import madgraph.fks.fks_common as fks_common
import madgraph.fks.fks_helas_objects as fks_helas
from madgraph import InvalidCmd
import madgraph.core.base_objects as MG
import madgraph.core.helas_objects as helas_objects
import madgraph.core.color_algebra as color
import madgraph.core.color_amp as color_amp
import madgraph.core.diagram_generation as diagram_generation
import collections
import copy
import array
import pickle
from unittest.mock import patch
import madgraph.models.import_ufo as import_ufo
from madgraph import MG5DIR


def physical_rows(flavor_map):
    """Every physical row of a grouped FKS flavour map (K13).

    An entry is one FKS configuration, a class of rows with identical matrix
    elements, carrying its representative's fields; each row of
    ``class_rows`` overrides the fields it has of its own.
    """
    return [dict(entry, **row) for entry in flavor_map
            for row in entry['class_rows']]

class testFKSHelasObjects(unittest.TestCase):
    """a class to test the module FKSHelasObjects"""

    def test_make_unique_couplings_handles_flavor_tables_linearly(self):
        first = MG.FLV_Coupling(
            'FLV_A', {(1, 1): 'GC_1', (2, 2): 'GC_2'})
        duplicate = copy.deepcopy(first)
        renamed = MG.FLV_Coupling(
            'FLV_B', {(1, 1): 'GC_1', (2, 2): 'GC_2'})
        couplings = ['GC_0', first, 'GC_0', duplicate, renamed]
        self.assertEqual(
            fks_helas.make_unique_couplings(couplings),
            ['GC_0', first, renamed])

    def _prepare_rs_model(self):
        cache_root = os.path.join(os.path.expanduser('~'), '.cache', 'UFOMODEL')
        cached_model = os.path.join(cache_root, 'RS')

        if not os.path.isdir(cached_model):
            source_model = os.path.join(MG5DIR, 'models', 'RS')
            if not os.path.isdir(source_model):
                try:
                    import_ufo.import_model_from_db('RS')
                except Exception:
                    self.skipTest('RS UFO model is unavailable locally and could not be downloaded')
            if not os.path.isdir(source_model):
                self.skipTest('RS UFO model is unavailable locally')
            if not os.path.isdir(cache_root):
                os.makedirs(cache_root)
            shutil.copytree(source_model, cached_model)

        object_library = os.path.join(cached_model, 'object_library.py')
        if os.path.exists(object_library):
            with open(object_library) as stream:
                content = stream.read()
            if '.iteritems()' in content:
                cmd = MGCmd.MasterCmd()
                cmd.no_notification()
                cmd.exec_cmd('convert model %s' % cached_model,
                             precmd=False, postcmd=False)

        return cached_model

    def setUp(self):
        if not hasattr(self, 'mymodel') or \
           not hasattr(self, 'myleglist3') or \
           not hasattr(self, 'myproc1') or \
           not hasattr(self, 'myproc3'):

            myleglist1 = MG.LegList()
            # PROCESS: u g > u g 
            mylegs = [{'id': 2, 'number': 1, 'state': False},
                      {'id': 21, 'number': 2, 'state': False},
                      {'id': 2, 'number': 3, 'state': True},
                      {'id': 21, 'number': 4, 'state': True}]
            for i in mylegs:
                myleglist1.append(MG.Leg(i))
                
            myleglist3 = MG.LegList()
            # PROCESS: d d~ > u u~
            mylegs = [{'id': 1, 'number': 1, 'state': False},
                      {'id': -1, 'number': 2, 'state': False},
                      {'id': 2, 'number': 3, 'state': True},
                      {'id': -2, 'number': 4, 'state': True}]
            for i in mylegs:
                myleglist3.append(MG.Leg(i))

            mymodel = import_ufo.import_model('sm', options={'apply_flavor_grouping':False} )

            dict1 = {'legs' : myleglist1, 
                               'model': mymodel,
                               'id': 1,
                               'required_s_channels':[],
                               'forbidden_s_channels':[],
                               'forbidden_particles':[],
                               'is_decay_chain': False,
                               'born_sq_orders': {'QED': 0, 'QCD':4},
                               'squared_orders': {'QED': 0, 'QCD':6},
                               'sqorders_types':{'QED':'=', 'QCD':'='},
                               'perturbation_couplings' : ['QCD'],
                               'decay_chains': MG.ProcessList(),
                               'overall_orders': {}}
            
            dict1_qed = {'legs' : myleglist1, 
                               'model': mymodel,
                               'id': 1,
                               'required_s_channels':[],
                               'forbidden_s_channels':[],
                               'forbidden_particles':[],
                               'is_decay_chain': False,
                               'born_sq_orders': {'QED': 0, 'QCD':4},
                               'squared_orders': {'QED': 2, 'QCD':4},
                               'sqorders_types':{'QED':'=', 'QCD':'='},
                               'perturbation_couplings' : ['QED'],
                               'decay_chains': MG.ProcessList(),
                               'overall_orders': {}}

            dict3 = {'legs' : myleglist3,
                               'model': mymodel,
                               'id': 1,
                               'required_s_channels':[],
                               'forbidden_s_channels':[],
                               'forbidden_particles':[],
                               'is_decay_chain': False,
                               'born_sq_orders': {'QED': 0, 'QCD':4},
                               'squared_orders': {'QED': 0, 'QCD':6},
                               'sqorders_types':{'QED':'=', 'QCD':'='},
                               'perturbation_couplings' : ['QCD'],
                               'decay_chains': MG.ProcessList(),
                               'overall_orders': {}}
            
            dict3_qed = {'legs' : myleglist3,
                               'model': mymodel,
                               'id': 1,
                               'required_s_channels':[],
                               'forbidden_s_channels':[],
                               'forbidden_particles':[],
                               'is_decay_chain': False,
                               'born_sq_orders': {'QED': 0, 'QCD':4},
                               'squared_orders': {'QED': 2, 'QCD':4},
                               'sqorders_types':{'QED':'=', 'QCD':'='},
                               'perturbation_couplings' : ['QED'],
                               'decay_chains': MG.ProcessList(),
                               'overall_orders': {}}
            
            testFKSHelasObjects.mymodel = mymodel
            testFKSHelasObjects.myleglist3 = myleglist3
            testFKSHelasObjects.myproc1 = MG.Process(dict1)
            testFKSHelasObjects.myproc3 = MG.Process(dict3)
            testFKSHelasObjects.myproc1_qed = MG.Process(dict1_qed)
            testFKSHelasObjects.myproc3_qed = MG.Process(dict3_qed)


    def test_fks_helas_multi_process_ppz(self):
        """tests the correct recycling of color infos for MEs with the same 
        color flow (e.g. uu~>z and dd~>z)
        """
        p= [21, 1, 2, 3, 4, -1, -2, -3, -4]
        z_leg= MG.MultiLeg({'ids':[23], 'state': True})
        p_leg = MG.MultiLeg({'ids': p, 'state': False});

        # Define the multiprocess
        my_multi_leglist = MG.MultiLegList([copy.copy(leg) for leg in [p_leg] * 2] \
                    + MG.MultiLegList([z_leg]))

        my_process_definition = MG.ProcessDefinition({ \
                        'born_sq_orders': {'QED':2,'QCD':0},
                        'squared_orders': {'QED':2,'QCD':2},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'real',
                        'model': self.mymodel})
        my_process_definitions = MG.ProcessDefinitionList(\
            [my_process_definition])

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, gen_color = True)

        misc.sprint('Skipping ISR/FSR check')
        #self.assertEqual(my_helas_mp['has_isr'], True)
        #self.assertEqual(my_helas_mp['has_fsr'], False)

        for me in my_helas_mp['matrix_elements']:
            self.assertEqual(len(me.born_me['color_basis']), 1)
            self.assertEqual(me.get_nexternal_ninitial(), (4,2))


    def test_fks_helas_multi_process_ppz_loonly(self):
        """tests the LOonly NLO mode. In particular test that no
        reals are generated and that the get_nexternal_ninitial function
        returns the values as if the reals were generated.
        """
        p= [21, 1, 2, 3, 4, -1, -2, -3, -4]
        z_leg= MG.MultiLeg({'ids':[23], 'state': True})
        p_leg = MG.MultiLeg({'ids': p, 'state': False});

        # Define the multiprocess
        my_multi_leglist = MG.MultiLegList([copy.copy(leg) for leg in [p_leg] * 2] \
                    + MG.MultiLegList([z_leg]))

        my_process_definition = MG.ProcessDefinition({ \
                        'born_sq_orders': {'QED':2,'QCD':0},
                        'squared_orders': {'QED':2,'QCD':2},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'LOonly',
                        'model': self.mymodel})
        my_process_definitions = MG.ProcessDefinitionList(\
            [my_process_definition])

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, gen_color = True)

        for me in my_helas_mp['matrix_elements']:
            #
            self.assertEqual(len(me.real_processes), 0)
            self.assertEqual(me.get_nexternal_ninitial(), (4,2))


    def test_fks_ppzz_in_RS(self):
        """"""

        p = [21, 1, 2, 3, -1, -2, -3 ]
        z_leg = MG.MultiLeg({'ids':[23], 'state': True})
        p_leg = MG.MultiLeg({'ids': p, 'state': False});
        my_multi_leglist = MG.MultiLegList([copy.copy(leg) for leg in [p_leg] * 2] \
                    + MG.MultiLegList([z_leg, z_leg]))
        mymodel = import_ufo.import_model(self._prepare_rs_model(),
                                          options={'apply_flavor_grouping':False})
        my_process_definition = MG.ProcessDefinition({ \
                        'born_sq_orders': {'QCD':0, 'QED':4, 'QTD':4},
                        'squared_orders': {'QCD':2, 'QED':4, 'QTD':4},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'real',
                        'model': mymodel})
        my_process_definitions = MG.ProcessDefinitionList(\
            [my_process_definition])

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        for born in my_multi_process['born_processes']:
            born_pdg_list = [l['id'] for l in born.get_leglist()]
            if born_pdg_list[0] == 21:
            # gg initiated
                self.assertEqual(len(born.born_amp['diagrams']), 1)
                for amp in born.real_amps:
                    if amp.pdgs[0] != 21 or amp.pdgs[1] != 21:
                        self.assertEqual(len(amp.amplitude['diagrams']), 12)
                    else:
                        self.assertEqual(len(amp.amplitude['diagrams']), 4)
            else:
            # qq initiated
                self.assertEqual(len(born.born_amp['diagrams']), 4)
                for amp in born.real_amps:
                    self.assertEqual(len(amp.amplitude['diagrams']), 12)

        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, gen_color = False)
        for born in my_helas_mp['matrix_elements']:
            born_pdg_list = [l['id'] for l in born.born_me['base_amplitude']['process']['legs']]
            if born_pdg_list[0] == 21:
            # gg initiated
                self.assertEqual(len(born.born_me['diagrams']), 1)
                for real in born.real_processes:
                    pdgs = [l['id'] for l in real.matrix_element['base_amplitude']['process']['legs']]
                    if pdgs[0] != 21 or pdgs[1] != 21:
                        self.assertEqual(len(real.matrix_element['diagrams']), 12)
                    else:
                        self.assertEqual(len(real.matrix_element['diagrams']), 4)
            else:
            # qq initiated
                self.assertEqual(len(born.born_me['diagrams']), 4)
                for real in born.real_processes:
                    self.assertEqual(len(real.matrix_element['diagrams']), 12)



    def test_fks_helas_multi_process_ppwj(self):
        """tests the correct initialization of a FKSHelasMultiProcess, 
        given an FKSMultiProcess. This also checks that, when combining 
        2 FKSHelasProcess using the add_process function, the real
        emissions are combined consistently.
        The p p > w+ j process is studied
        """
        p= [21, 1, 2, 3, 4, -1, -2, -3, -4]
        w_leg= MG.MultiLeg({'ids':[24], 'state': True})
        j_leg= MG.MultiLeg({'ids':p, 'state': True})
        p_leg = MG.MultiLeg({'ids': p, 'state': False});

        # Define the multiprocess
        my_multi_leglist = MG.MultiLegList([copy.copy(leg) for leg in [p_leg] * 2] \
                    + MG.MultiLegList([w_leg, j_leg]))
        
        my_process_definition = MG.ProcessDefinition({ \
                        'born_sq_orders': {'QED':2,'QCD':2},
                        'squared_orders': {'QED':2,'QCD':4},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'real',
                        'model': self.mymodel})
        my_process_definitions = MG.ProcessDefinitionList(\
            [my_process_definition])

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, gen_color = False)

        #there are 6  borns 
        self.assertEqual(len(my_helas_mp.get('matrix_elements')),6)
        #born processes are initiated by : gu, gdx, ug, udx, dxg, dxu
        n_real_processes = [8,8,8,6,8,6]
        real_subprocesses = \
                [     [ #these are for gu -initiated born
                    [ [21,2,24,1,21], [21,4,24,3,21] ], #subrpocs for real 1
                    [ [-1,2,24,1,-1], [-3,4,24,3,-3] ], #subrpocs for real 2
                    [ [1,2,24,1,1], [3,4,24,3,3] ],     #subrpocs for real 3
                    [ [-3,2,24,1,-3], [-4,2,24,1,-4], [-1,4,24,3,-1], [-2,4,24,3,-2] ], #subrpocs for real 4
                    [ [3,2,24,1,3], [4,2,24,1,4], [1,4,24,3,1], [2,4,24,3,2] ], #subrpocs for real 5
                    [ [-2,2,24,1,-2], [-4,4,24,3,-4] ], #subrpocs for real 6
                    [ [2,2,24,1,2], [4,4,24,3,4] ],     #subrpocs for real 7
                    [ [21,21,24,1,-2], [21,21,24,3,-4] ]#subrpocs for real 8
                    ],[ #these are for gdx-initiated born
                    [ [21,-1,24,-2,21], [21,-3,24,-4,21] ], #subrpocs for real 1
                    [ [-1,-1,24,-2,-1], [-3,-3,24,-4,-3] ], #subrpocs for real 2
                    [ [1,-1,24,1,-2], [3,-3,24,3,-4] ],     #subrpocs for real 3
                    [ [-3,-1,24,-2,-3], [-4,-1,24,-2,-4], [-1,-3,24,-4,-1], [-2,-3,24,-4,-2] ], #subrpocs for real 4
                    [ [3,-1,24,3,-2], [4,-1,24,4,-2], [1,-3,24,1,-4], [2,-3,24,2,-4] ], #subrpocs for real 5
                    [ [-2,-1,24,-2,-2], [-4,-3,24,-4,-4] ], #subrpocs for real 6
                    [ [2,-1,24,2,-2], [4,-3,24,4,-4] ],     #subrpocs for real 7
                    [ [21,21,24,1,-2], [21,21,24,3,-4] ]#subrpocs for real 8
                    ],[ #these are for ug -initiated born
                    [ [2,21,24,1,21], [4,21,24,3,21] ], #subrpocs for real 1
                    [ [21,21,24,1,-2], [21,21,24,3,-4] ],#subrpocs for real 2
                    [ [2,-1,24,1,-1], [4,-3,24,3,-3] ], #subrpocs for real 3
                    [ [2,1,24,1,1], [4,3,24,3,3] ],     #subrpocs for real 4
                    [ [2,-3,24,1,-3], [2,-4,24,1,-4], [4,-1,24,3,-1], [4,-2,24,3,-2] ], #subrpocs for real 5
                    [ [2,3,24,1,3], [2,4,24,1,4], [4,1,24,3,1], [4,2,24,3,2] ], #subrpocs for real 6
                    [ [2,-2,24,1,-2], [4,-4,24,3,-4] ], #subrpocs for real 7
                    [ [2,2,24,1,2], [4,4,24,3,4] ]     #subrpocs for real 8
                    ],[ #these are for udx-initiated born
                    [ [2,-1,24,21,21], [4,-3,24,21,21] ], #subrpocs for real 1
                    [ [21,-1,24,-2,21], [21,-3,24,-4,21] ],#subrpocs for real 2
                    [ [2,21,24,1,21], [4,21,24,3,21] ], #subrpocs for real 3
                    [ [2,-1,24,1,-1], [4,-3,24,3,-3] ],     #subrpocs for real 4
                    [ [2,-1,24,3,-3], [2,-1,24,4,-4], [4,-3,24,1,-1], [4,-3,24,2,-2] ], #subrpocs for real 5
                    [ [2,-1,24,2,-2], [4,-3,24,4,-4]] #subrpocs for real 6
                    ],[ #these are for dxg-initiated born
                    [ [-1,21,24,-2,21], [-3,21,24,-4,21] ], #subrpocs for real 1
                    [ [21,21,24,1,-2], [21,21,24,3,-4] ],#subrpocs for real 2
                    [ [-1,-1,24,-2,-1], [-3,-3,24,-4,-3] ], #subrpocs for real 3
                    [ [-1,1,24,1,-2], [-3,3,24,3,-4] ],     #subrpocs for real 4
                    [ [-1,-3,24,-2,-3], [-1,-4,24,-2,-4], [-3,-1,24,-4,-1], [-3,-2,24,-4,-2] ], #subrpocs for real 5
                    [ [-1,3,24,3,-2], [-1,4,24,4,-2], [-3,1,24,1,-4], [-3,2,24,2,-4] ], #subrpocs for real 6
                    [ [-1,-2,24,-2,-2], [-3,-4,24,-4,-4] ], #subrpocs for real 7
                    [ [-1,2,24,2,-2], [-3,4,24,4,-4] ]     #subrpocs for real 8
                    ],[ #these are for dxu-initiated born
                    [ [-1,2,24,21,21], [-3,4,24,21,21] ], #subrpocs for real 1
                    [ [21,2,24,1,21], [21,4,24,3,21] ],#subrpocs for real 2
                    [ [-1,21,24,-2,21], [-3,21,24,-4,21] ], #subrpocs for real 3
                    [ [-1,2,24,1,-1], [-3,4,24,3,-3] ],     #subrpocs for real 4
                    [ [-1,2,24,3,-3], [-1,2,24,4,-4], [-3,4,24,1,-1], [-3,4,24,2,-2] ], #subrpocs for real 5
                    [ [-1,2,24,2,-2], [-3,4,24,4,-4]] #subrpocs for real 6
                ]]
                  
        #each born correspond to 2 partonic processes
        for i, me in enumerate(my_helas_mp.get('matrix_elements')):
            # gu and gc
            self.assertEqual(len(me.get('processes')),2)
            self.assertEqual(len(me.real_processes), n_real_processes[i])
            for j,real in enumerate(me.real_processes):
                pdgs = [ [leg['id'] for leg in proc['legs'] ] for proc in real.matrix_element['processes']]
                self.assertEqual(real_subprocesses[i][j], pdgs)


    def test_fks_helas_multi_process_pptt(self):
        """tests the correct initialization of a FKSHelasMultiProcess, 
        given an FKSMultiProcess. This test also checks that each real
        process corresponds to the correct number of FKS configurations.
        The p p > t t~ process is studied
        """
        p= [21, 1, 2, 3, 4, -1, -2, -3, -4]
        t= MG.MultiLeg({'ids':[6], 'state': True})
        tx= MG.MultiLeg({'ids':[-6], 'state': True})

        p_leg = MG.MultiLeg({'ids': p, 'state': False});

        # Define the multiprocess
        my_multi_leglist = MG.MultiLegList([copy.copy(leg) for leg in [p_leg] * 2] \
                    + MG.MultiLegList([t, tx]))
        
        my_process_definition = MG.ProcessDefinition({ \
                        'born_sq_orders': {'QCD':4, 'QED':0},
                        'squared_orders': {'QCD':6, 'QED':0},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'real',
                        'model': self.mymodel})
        my_process_definitions = MG.ProcessDefinitionList(\
            [my_process_definition])

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, False)
        
        #there are 3 (gg uux uxu initiated) borns 
        self.assertEqual(len(my_helas_mp.get('matrix_elements')),3)
        # and 25 real matrix elements
        self.assertEqual(len(my_helas_mp.get('real_matrix_elements')), 25)
        # the first me is gg tt, with 5 different real emissions
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[0].real_processes), 5)
        # the first real emission corresponds to gg ttxg, with 4 different configs
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[0].real_processes[0].matrix_element['processes']), 1)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[0].real_processes[0].fks_infos), 4)
        # for the 2nd to the 5th real emissions, corresponding to the q g > t tx g and crossings
        # there is only one config per processes, and the 4 quark flavours should be combined together
        for real in my_helas_mp.get('matrix_elements')[0].real_processes[1:]:
            self.assertEqual(len(real.matrix_element['processes']), 4)
            self.assertEqual(len(real.fks_infos), 1)

        # the 2nd me is uux tt, with 3 different real emissions
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes), 3)
        # the first real emission corresponds to qqx ttxg, with 4 different configs
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[0].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[0].fks_infos), 4)
        # the 2nd and 3rd real emission corresponds to qg ttxq (and gqx...), with 1 config
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[1].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[1].fks_infos), 1)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[2].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[1].real_processes[2].fks_infos), 1)

        # the 3rd me is uxu tt, with 3 different real emissions
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes), 3)
        # the first real emission corresponds to qxq ttxg, with 4 different configs
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[0].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[0].fks_infos), 4)
        # the 2nd and 3rd real emission corresponds to qxg ttxqx (and gq...), with 1 config
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[1].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[1].fks_infos), 1)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[2].matrix_element['processes']), 4)
        self.assertEqual(len(my_helas_mp.get('matrix_elements')[2].real_processes[2].fks_infos), 1)
        
    
    def test_fks_helas_multi_process_polarizations_not_combined(self):
        """tests that two born processes which differ only by the polarization
        of one of their legs are NOT combined into a single FKS matrix
        element. helas_objects.IdentifyMETag -- which is what
        FKSHelasProcess.__eq__ starts from -- is blind to the polarization of
        the external legs, so without an explicit check
        'p p > t{+} t~' and 'p p > t{-} t~' share a single matrix element and
        only the first polarization is ever written out (silently). The reals
        must be kept apart as well, since they inherit their polarization from
        the born they belong to.
        """
        p = [21, 2, -2]
        p_leg = MG.MultiLeg({'ids': p, 'state': False})
        tx = MG.MultiLeg({'ids': [-6], 'state': True})

        my_process_definitions = MG.ProcessDefinitionList()
        for pol in ([1], [-1]):
            t = MG.MultiLeg({'ids': [6], 'state': True, 'polarization': pol})
            my_multi_leglist = MG.MultiLegList(\
                        [copy.copy(leg) for leg in [p_leg] * 2] \
                        + MG.MultiLegList([t, tx]))
            my_process_definitions.append(MG.ProcessDefinition({ \
                        'born_sq_orders': {'QCD':4, 'QED':0},
                        'squared_orders': {'QCD':6, 'QED':0},
                        'legs': my_multi_leglist,
                        'perturbation_couplings': ['QCD'],
                        'NLO_mode': 'real',
                        'model': self.mymodel}))

        my_multi_process = fks_base.FKSMultiProcess(\
                {'process_definitions': my_process_definitions})
        my_helas_mp = fks_helas.FKSHelasMultiProcess(my_multi_process, False)

        matrix_elements = my_helas_mp.get('matrix_elements')

        def top_polarizations(process_list):
            """the polarizations of the final-state top of each process"""
            return set(tuple(leg.get('polarization')) \
                       for proc in process_list \
                       for leg in proc.get('legs') \
                       if leg.get('id') == 6 and leg.get('state'))

        # 3 borns (gg, uux and uxu initiated) for each of the 2 polarizations
        self.assertEqual(len(matrix_elements), 6)

        polarizations = []
        for me in matrix_elements:
            # a given matrix element holds a single polarization ...
            me_pols = top_polarizations(me.born_me.get('processes'))
            self.assertEqual(len(me_pols), 1)
            pol = me_pols.pop()
            polarizations.append(pol)
            # ... and its reals carry that same polarization, i.e. they have
            # not been recycled from the born with the other polarization
            for real in me.real_processes:
                self.assertEqual(\
                    top_polarizations(real.matrix_element.get('processes')),
                    set([pol]))

        # both polarizations survived, 3 matrix elements each
        self.assertEqual(sorted(polarizations), [(-1,)] * 3 + [(1,)] * 3)


    def test_fks_helas_real_process_init(self):
        """tests the correct initialization of an FKSHelasRealProcess, from a 
        FKSRealProc. The process uu~>dd~ is used as born.
        For the real we use dd~>uu~(j) g(i) and dd~>uu~(j)a(i).
        We test The correct initialization of:
        --i/j fks
        --permutation
        --matrix element
        """         
        #dd~> uu~
        fks3 = fks_base.FKSProcess(self.myproc3)
        fks3_qed = fks_base.FKSProcess(self.myproc3_qed)
        fksleglist = copy.copy(fks_common.to_fks_legs(self.myleglist3,
                                                      self.mymodel))
        fksleglist_qed = copy.copy(fksleglist)
        amplist = []
        amp_id_list = []
        me_list=[]
        me_id_list=[]
        amplist_qed = []
        amp_id_list_qed = []
        me_list_qed = []
        me_id_list_qed = []
        
        fksleglist.append(fks_common.to_fks_leg(MG.Leg({'id' : 21,
                                                 'state' : True,
                                                 'number' : 5,
                                                 'from_group' : True}),
                                                 self.mymodel))
        fksleglist_qed.append(fks_common.to_fks_leg(MG.Leg({'id' : 22,
                                                 'state' : True,
                                                 'number' : 5,
                                                 'from_group' : True}),
                                                 self.mymodel))
        
        fksleglist[0]['fks']='n'
        fksleglist[1]['fks']='n'
        fksleglist[2]['fks']='n'
        fksleglist[3]['fks']='j'
        fksleglist[4]['fks']='i'
        fksleglist_qed[0]['fks']='n'
        fksleglist_qed[1]['fks']='n'
        fksleglist_qed[2]['fks']='n'
        fksleglist_qed[3]['fks']='j'
        fksleglist_qed[4]['fks']='i'
        
        real_proc = fks_base.FKSRealProcess(fks3.born_amp['process'], fksleglist, 4, 0,\
                                            [[1,-1,2,-2]],\
                                            ['QCD'], perturbed_orders = ['QCD'])
        real_proc.generate_real_amplitude()
        helas_real_proc = fks_helas.FKSHelasRealProcess(real_proc, me_list, me_id_list)
        real_proc_qed = fks_base.FKSRealProcess(fks3_qed.born_amp['process'], fksleglist_qed, 4, 0,\
                                            [[1,-1,2,-2]],\
                                            ['QED'], perturbed_orders = ['QED'])
        real_proc_qed.generate_real_amplitude()
        helas_real_proc_qed = fks_helas.FKSHelasRealProcess(real_proc_qed, me_list_qed, me_id_list_qed)
        self.assertEqual(helas_real_proc.fks_infos,
                [{'i':5, 'j':4, 'ij':4, 'ij_id':0, 'need_color_links': True,
                  'need_charge_links':False, 'extra_cnt_index':-1, 'splitting_type':['QCD'],
                  'underlying_born':[[1,-1,2,-2]]}])
        self.assertEqual(helas_real_proc_qed.fks_infos,
                [{'i':5, 'j':4, 'ij':4, 'ij_id':0, 'need_color_links': False,
                  'need_charge_links':True, 'extra_cnt_index':-1, 'splitting_type':['QED'],
                  'underlying_born':[[1,-1,2,-2]]}])
        target_me = helas_objects.HelasMatrixElement(real_proc.amplitude)
        target_me_qed = helas_objects.HelasMatrixElement(real_proc_qed.amplitude)
        self.assertEqual(helas_real_proc.matrix_element, target_me)
        self.assertEqual(helas_real_proc.matrix_element.get('color_matrix'), 
                         target_me.get('color_matrix'))
        self.assertEqual(helas_real_proc_qed.matrix_element, target_me_qed)
        self.assertEqual(helas_real_proc_qed.matrix_element.get('color_matrix'), 
                         target_me_qed.get('color_matrix'))
        
        
    def test_find_real_amplitude(self):
        """the real amplitude of an FKSRealProcess is the amplitude itself in
        the list of the real amplitudes, not the first equal one (Amplitude
        equality ignores the orders: it can be the real of another process
        definition); an amplitude which is not in the list is an error"""
        amplitudes = [diagram_generation.Amplitude(),
                      diagram_generation.Amplitude()]
        self.assertEqual(amplitudes[0], amplitudes[1])
        self.assertEqual(
            fks_helas.find_real_amplitude(amplitudes, amplitudes[1]), 1)
        self.assertRaises(fks_common.FKSProcessError,
                          fks_helas.find_real_amplitude, amplitudes,
                          copy.copy(amplitudes[0]))


    def test_fks_helas_process_eq_ewsudakov(self):
        """two FKSHelasProcesses are not combined if one of them, whichever,
        has the EW Sudakov corrections: the serial mode compares an existing
        matrix element with a new one (list.index), the
        low_mem_multicore_nlo_generation mode a new one with an existing one"""
        from unittest import mock
        def matrix_element(ewsudakov):
            me = fks_helas.FKSHelasProcess()
            # an ungrouped model: __eq__ also compares the flavour grouping
            me.born_me = {'base_amplitude': None,
                          'processes': [{'model': {'merged_particles': []}}]}
            me.virt_matrix_element = None
            me.real_processes = []
            me.ewsudakov = ewsudakov
            return me
        # (the same born tags)
        with mock.patch.object(helas_objects.IdentifyMETag, 'create_tag',
                               return_value=[]):
            self.assertEqual(matrix_element(False), matrix_element(False))
            for ewsudakovs in [(False, True), (True, False), (True, True)]:
                first, second = [matrix_element(e) for e in ewsudakovs]
                self.assertFalse(first == second)
                self.assertRaises(ValueError, [first].index, second)


    def test_low_mem_generation_error(self):
        """after an error in the low_mem_multicore_nlo_generation mode, the
        loggers which the generation silences are restored, and its
        temporary files removed"""
        import logging
        import tempfile
        from unittest import mock
        legs = MG.MultiLegList([MG.MultiLeg({'ids': [pdg], 'state': n > 1})
                                for n, pdg in enumerate([2, -2, 11, -11])])
        procdef = MG.ProcessDefinition({'legs': legs,
                                        'born_sq_orders': {'QCD': 0, 'QED': 4},
                                        'squared_orders': {'QCD': 2, 'QED': 4},
                                        'perturbation_couplings': ['QCD'],
                                        'NLO_mode': 'real',
                                        'model': self.mymodel})
        multi = fks_base.FKSMultiProcess(
                {'process_definitions': MG.ProcessDefinitionList([procdef])},
                {'ncores_for_proc_gen': 2})
        loggers = [logging.getLogger('madgraph.diagram_generation'),
                   logging.getLogger('madgraph.helas_objects')]
        levels = [logger.level for logger in loggers]
        def tmpdirs():
            return set(name for name in os.listdir(tempfile.gettempdir())
                       if name.startswith('nlo_low_mem_'))
        before = tmpdirs()
        # (the first step: what the other ones would write in the temporary
        # directory needs the classes of the model of this test, which another
        # test may have replaced by importing another model)
        def fail(args):
            raise fks_common.FKSProcessError('the real failed')
        with mock.patch.object(fks_helas, 'async_generate_real', fail):
            self.assertRaises(fks_common.FKSProcessError,
                              fks_helas.FKSHelasMultiProcess, multi)
        self.assertEqual([logger.level for logger in loggers], levels)
        self.assertEqual(tmpdirs() - before, set())
        
        
    def test_fks_helas_process_init(self):
        """tests the correct initialization of a FKSHelasProcess object.
        in particular checks:
        -- born ME
        -- list of FKSHelasRealProcesses
        -- color links
        -- fks_infos
        """
        #ug> ug
        fks1 = fks_base.FKSProcess(self.myproc1)
        #ug>gu
        fks1_qed = fks_base.FKSProcess(self.myproc1_qed)
        #dd~> uu~
        fks3 = fks_base.FKSProcess(self.myproc3)
        
        pdg_list1 = []
        real_amp_list1 = diagram_generation.AmplitudeList()
        pdg_list1_qed = []
        real_amp_list1_qed = diagram_generation.AmplitudeList()
        pdg_list3 = [] 
        real_amp_list3 = diagram_generation.AmplitudeList()
        fks1.generate_reals(pdg_list1, real_amp_list1)
        fks1_qed.generate_reals(pdg_list1_qed, real_amp_list1_qed)
        fks3.generate_reals(pdg_list3, real_amp_list3)

        me_list=[]
        me_id_list=[]
        me_list_qed=[]
        me_id_list_qed=[]
        me_list3=[]
        me_id_list3=[]
        res_me_list=[]
        res_me_id_list=[]

        helas_born_proc = fks_helas.FKSHelasProcess(
                                    fks1, me_list, me_id_list)
        helas_born_proc_qed = fks_helas.FKSHelasProcess(
                                    fks1_qed, me_list_qed, me_id_list_qed)
        helas_born_proc3 = fks_helas.FKSHelasProcess(
                                    fks3, me_list3, me_id_list3)
        
        self.assertEqual(helas_born_proc.born_me,
                          helas_objects.HelasMatrixElement(
                                    fks1.born_amp))
        self.assertEqual(helas_born_proc_qed.born_me,
                          helas_objects.HelasMatrixElement(
                                    fks1_qed.born_amp))
        res_reals = []
        for real in fks1.real_amps:
            res_reals.append(fks_helas.FKSHelasRealProcess(
                                real,res_me_list, res_me_id_list))
            # the process u g > u g g corresponds to 4 fks configs
            # it is testing fks_base.FKSProcess.combine_real_amplitudes
            if real.pdgs == array.array('i', [2,21,2,21,21]):
                self.assertEqual(len(real.fks_infos), 4)
            else:
            # any other process has only 1 fks config
                self.assertEqual(len(real.fks_infos), 1)

        self.assertEqual(me_list, res_me_list)
        self.assertEqual(me_id_list, res_me_id_list)
        self.assertEqual(8, len(helas_born_proc.real_processes))
        self.assertNotEqual(helas_born_proc.born_me,
                            helas_born_proc3.born_me)
        misc.sprint('Check this')
        #self.assertNotEqual(helas_born_proc.born_me,\
        #                    helas_born_proc_qed.born_me)
        for a,b in zip(helas_born_proc3.real_processes, 
                    helas_born_proc.real_processes):
            self.assertNotEqual(a,b)

    def test_set_color_links(self):
        """tests that the set_color_links of a FKSHelasProcess
        returns the correct list of color_links."""
        #ug> ug
        fks1 = fks_base.FKSProcess(self.myproc1)
        fks1_qed = fks_base.FKSProcess(self.myproc1_qed)
        me_list=[]
        me_list_qed = []
        me_id_list=[]
        me_id_list_qed = []
        pdg_list1 = []
        pdg_list1_qed = []
        real_amp_list1 = diagram_generation.AmplitudeList()
        real_amp_list1_qed = diagram_generation.AmplitudeList()
        fks1.generate_reals(pdg_list1, real_amp_list1)
        fks1_qed.generate_reals(pdg_list1_qed,real_amp_list1_qed)
        helas_born_proc = fks_helas.FKSHelasProcess(
                                    fks1, me_list, me_id_list)
        helas_born_proc_qed = fks_helas.FKSHelasProcess(\
                                    fks1_qed,me_list_qed,me_id_list_qed)
        helas_born_proc.set_color_links()
        helas_born_proc_qed.set_color_links()
        legpair = [link['link'] for link in helas_born_proc.color_links]
        legpair_qed = [link['link'] for link in helas_born_proc_qed.color_links]
        tar_legpair = [[1,2],[1,3],[1,4],[2,3],[2,4],[3,4]]
        tar_legpair_qed = [[1,3]]
        self.assertEqual(legpair,tar_legpair)
        self.assertEqual(legpair_qed,tar_legpair_qed)
        
    def test_get_fks_info_list(self):
        """tests that the get_fks_info_list of a FKSHelasProcess 
        returns the correct list of configurations/fks_configs"""
        
        #ug> ug
        fks1 = fks_base.FKSProcess(self.myproc1)
        me_list=[]
        me_id_list=[]
        pdg_list1 = []
        real_amp_list1 = diagram_generation.AmplitudeList()
        fks1.generate_reals(pdg_list1, real_amp_list1)
        helas_born_proc = fks_helas.FKSHelasProcess(
                                    fks1, me_list, me_id_list)
        goal = \
               [
                {'n_me' : 1, 'pdgs':[2,21,2,21,21], \
                 'fks_info': {'i':5, 'j':1, 'ij':1, 'ij_id':2, 'need_color_links':True,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 11},
                               {'born_conf': 1, 'real_conf': 10},
                               {'born_conf': 2, 'real_conf': 9}],
                            }},
                {'n_me' : 1, 'pdgs':[2,21,2,21,21], \
                 'fks_info': {'i':5, 'j':2, 'ij':2, 'ij_id':21, 'need_color_links':True,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 14},
                               {'born_conf': 1, 'real_conf': 4},
                               {'born_conf': 2, 'real_conf': 7}],
                            }},
                {'n_me' : 1, 'pdgs':[2,21,2,21,21], \
                 'fks_info': {'i':5, 'j':3, 'ij':3, 'ij_id':2, 'need_color_links':True,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 1},
                               {'born_conf': 1, 'real_conf': 13},
                               {'born_conf': 2, 'real_conf': 8}],
                            }},
                {'n_me' : 1, 'pdgs':[2,21,2,21,21], \
                 'fks_info': {'i':5, 'j':4, 'ij':4, 'ij_id':21, 'need_color_links':True,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 2},
                               {'born_conf': 1, 'real_conf': 5},
                               {'born_conf': 2, 'real_conf': 12}],
                            }},
                {'n_me' : 2, 'pdgs':[21,21,2,-2,21], \
                 'fks_info': {'i':4, 'j':1, 'ij':1, 'ij_id':2, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 8},
                               {'born_conf': 1, 'real_conf': 7},
                               {'born_conf': 2, 'real_conf': 6}],
                            }},
                {'n_me' : 3, 'pdgs':[2,-1,2,-1,21], \
                 'fks_info': {'i':4, 'j':2, 'ij':2, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 4},
                               {'born_conf': 1, 'real_conf': 0},
                               {'born_conf': 2, 'real_conf': 3}],
                            }},
                {'n_me' : 4, 'pdgs':[2,1,2,1,21], \
                 'fks_info': {'i':4, 'j':2, 'ij':2, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 4},
                               {'born_conf': 1, 'real_conf': 0},
                               {'born_conf': 2, 'real_conf': 3}],
                            }},
                {'n_me' : 5, 'pdgs':[2,-2,2,-2,21], \
                 'fks_info': {'i':4, 'j':2, 'ij':2, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 8},
                               {'born_conf': 1, 'real_conf': 3},
                               {'born_conf': 2, 'real_conf': 6}],
                            }},
                {'n_me' : 6, 'pdgs':[2,2,2,2,21], \
                 'fks_info': {'i':4, 'j':2, 'ij':2, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 9},
                               {'born_conf': 1, 'real_conf': 0},
                               {'born_conf': 2, 'real_conf': 7}]
                            }},
                {'n_me' : 7, 'pdgs':[2,21,2,1,-1], \
                 'fks_info': {'i':5, 'j':4, 'ij':4, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 0},
                               {'born_conf': 1, 'real_conf': 3},
                               {'born_conf': 2, 'real_conf': 4}]
                            }},
                {'n_me' : 8, 'pdgs':[2,21,2,2,-2], \
                 'fks_info': {'i':5, 'j':4, 'ij':4, 'ij_id':21, 'need_color_links':False,
                 'need_charge_links':False, 'splitting_type':['QCD'], 'underlying_born':[[2,21,2,21]],
                 'extra_cnt_index':-1,
                  'rb_links': [{'born_conf': 0, 'real_conf': 1},
                               {'born_conf': 1, 'real_conf': 4},
                               {'born_conf': 2, 'real_conf': 8}],
                            }}
             ]

        self.assertEqual(len(goal), len( helas_born_proc.get_fks_info_list()))
        for a, b in zip(goal, helas_born_proc.get_fks_info_list()):
            self.assertEqual(a,b)

        self.assertEqual(goal, helas_born_proc.get_fks_info_list())

    def test_grouped_fks_physical_flavor_map(self):
        """Each physical real row resolves its own local real and underlying
        Born indices; topology-level merged charges never enter the map.
        """
        model = import_ufo.import_model(
            'sm', options={'apply_flavor_grouping': True})
        legs = MG.LegList([
            MG.Leg({'id': 81, 'number': 1, 'state': False}),
            MG.Leg({'id': -81, 'number': 2, 'state': False}),
            MG.Leg({'id': 24, 'number': 3, 'state': True}),
            MG.Leg({'id': -24, 'number': 4, 'state': True}),
        ])
        process = MG.Process({
            'legs': legs,
            'model': model,
            'squared_orders': {'QCD': 2, 'QED': 4},
            'sqorders_types': {'QCD': '=', 'QED': '='},
            'born_sq_orders': {'QCD': 0, 'QED': 4},
            'perturbation_couplings': ['QCD'],
            'NLO_mode': 'real',
            'split_orders': ['QCD', 'QED'],
        })
        fks_process = fks_base.FKSProcess(process)
        fks_process.generate_reals([], diagram_generation.AmplitudeList())
        helas_process = fks_helas.FKSHelasProcess(fks_process, [], [])

        flavor_map = helas_process.get_fks_flavor_map()
        self.assertIs(flavor_map, helas_process.get_fks_flavor_map())
        # Four topologies, each with an up-type and a down-type class.
        self.assertEqual(len(flavor_map), 8)
        rows = physical_rows(flavor_map)
        self.assertEqual(len(rows), 16)
        self.assertEqual(
            set(entry['fks_config_index'] for entry in flavor_map),
            {1, 2, 3, 4})

        for entry in rows:
            real = helas_process.real_processes[entry['n_me'] - 1]
            self.assertEqual(
                real.matrix_element.get_external_flavor_index(
                    entry['real_pdgs'], from_pdgs=True),
                entry['real_flavor_index'])
            self.assertEqual(
                helas_process.born_me.get_external_flavor_index(
                    entry['born_pdgs'], from_pdgs=True),
                entry['born_flavor_index'])
            self.assertGreater(entry['real_flavor_index'], 0)
            self.assertGreater(entry['born_flavor_index'], 0)
            self.assertTrue(all(isinstance(charge, float)
                                for charge in entry['real_charges']))
            self.assertTrue(all(abs(pdg) not in model['merged_particles']
                                for pdg in entry['real_pdgs']))
            self.assertTrue(all(abs(pdg) not in model['merged_particles']
                                for pdg in entry['born_pdgs']))

        # Check one crossed g q~ real row explicitly: the real and Born indices
        # are looked up in separate local tables even when their numeric values
        # happen to coincide for this process.
        crossed = [entry for entry in rows
                   if entry['real_pdgs'] == [21, -2, 24, -24, -2]]
        self.assertEqual(len(crossed), 1)
        self.assertEqual(crossed[0]['born_pdgs'], [2, -2, 24, -24])
        self.assertEqual(crossed[0]['real_flavor_index'], 2)
        self.assertEqual(crossed[0]['born_flavor_index'], 2)

        # Low-memory generation serializes intermediate FKS objects.  The
        # physical mapping and its equality identity must survive that boundary.
        restored = pickle.loads(pickle.dumps(helas_process))
        self.assertEqual(restored.get_fks_flavor_signature(),
                         helas_process.get_fks_flavor_signature())
        self.assertEqual(restored, helas_process)

        incompatible = copy.deepcopy(helas_process)
        self.assertEqual(incompatible, helas_process)
        self.assertEqual(helas_process, incompatible)
        incompatible.real_processes[0].fks_infos[0][
            'underlying_born'][0][0] = 82
        incompatible.clear_fks_flavor_map_cache()
        self.assertNotEqual(incompatible, helas_process)
        self.assertNotEqual(helas_process, incompatible)
        self.assertRaises(fks_common.FKSProcessError,
                          incompatible.get_fks_flavor_map)
        self.assertRaises(fks_common.FKSProcessError,
                          helas_process.add_process, incompatible)

        # Virtual rows are another local table.  Reverse a copy deliberately so
        # that the same physical Born row has a different integer index and
        # prove get_fks_flavor_map resolves it rather than reusing born_index.
        virtual = copy.deepcopy(helas_process.born_me)
        virtual['allowed_flavors'] = list(
            reversed(virtual['allowed_flavors']))
        virtual['allowed_flavors_pdgs'] = list(
            reversed(virtual['allowed_flavors_pdgs']))
        virtual._external_flavor_index_maps = {}
        helas_process.virt_matrix_element = virtual
        helas_process.clear_fks_flavor_map_cache()
        virtual_map = helas_process.get_fks_flavor_map()
        first_physical = [entry for entry in virtual_map
                          if entry['fks_config_index'] == 1 and
                          entry['born_pdgs'] == [1, -1, 24, -24]][0]
        self.assertEqual(first_physical['born_flavor_index'], 1)
        self.assertEqual(first_physical['virtual_flavor_index'], 4)

        # Extra counterterms own a third independent local table.  Reuse the
        # same physical underlying Born in this focused table-order test; the
        # alternate-mother reconstruction itself is covered in fks_common.
        extra_cnt = copy.deepcopy(helas_process.born_me)
        extra_cnt['allowed_flavors'] = list(
            reversed(extra_cnt['allowed_flavors']))
        extra_cnt['allowed_flavors_pdgs'] = list(
            reversed(extra_cnt['allowed_flavors_pdgs']))
        extra_cnt._external_flavor_index_maps = {}
        helas_process.extra_cnt_me_list = [extra_cnt]
        first_info = helas_process.real_processes[0].fks_infos[0]
        first_info['underlying_born'].append(
            list(first_info['underlying_born'][0]))
        first_info['extra_cnt_index'] = 0
        helas_process.clear_fks_flavor_map_cache()
        extra_map = helas_process.get_fks_flavor_map()
        first_physical = [entry for entry in extra_map
                          if entry['fks_config_index'] == 1 and
                          entry['born_pdgs'] == [1, -1, 24, -24]][0]
        self.assertEqual(first_physical['born_flavor_index'], 1)
        self.assertEqual(first_physical['extra_cnt_flavor_index'], 4)

    def test_grouped_fks_explicit_flavor_restrictions(self):
        """Fixed particles inside merged groups stay fixed in NLO syntax."""

        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('import model loop_sm')
        interface.exec_cmd('generate e+ e- > d d~ [real=QCD]')
        self.assertTrue(interface.options['include_lepton_initiated_processes'])

        process = interface._fks_multi_proc['born_processes'][0].born_amp[
            'process']
        self.assertEqual([leg['flavor'] for leg in process['legs']],
                         [[11], [-11], [1], [-1]])

        helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        matrix_elements = helas.get_matrix_elements()
        self.assertEqual(len(matrix_elements), 1)
        flavor_map = matrix_elements[0].get_fks_flavor_map()
        self.assertTrue(flavor_map)
        self.assertTrue(all(entry['born_pdgs'] == [-11, 11, 1, -1]
                            for entry in flavor_map))

        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('import model loop_sm')
        interface.exec_cmd('generate u u~ > w+ w- [real=QED]')
        matrix_element = fks_helas.FKSHelasMultiProcess(
            interface._fks_multi_proc).get_matrix_elements()[0]
        self.assertTrue(matrix_element.born_me.get_color_amplitudes())
        self.assertTrue(all(entry['born_pdgs'] == [2, -2, 24, -24]
                            for entry in matrix_element.get_fks_flavor_map()))

    def test_loonly_and_ewsudakov_use_physical_flavours(self):
        """[LOonly=] and --ewsudakov have no grouped output: they use physical
        flavours with nlo_flavor_grouping True too, and are refused after a
        process with merged ones (K24, K40)."""
        def generate(*processes):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in ['set apply_flavor_grouping True --no_save',
                         'set low_mem_multicore_nlo_generation False --no_save',
                         'import model sm'] + [
                             process if process.startswith('import') else
                             'add process ' + process for process in processes]:
                interface.exec_cmd(line, errorhandling=False)
            elements = fks_helas.FKSHelasMultiProcess(
                interface._fks_multi_proc).get_matrix_elements()
            return (interface._curr_model.merged_particles,
                    [[leg['id'] for leg in process['legs']] for element in elements
                     for process in element.born_me['processes']])

        grouped = 'u u~ > e+ e- [real=QCD]'
        merged, legs = generate(grouped)
        self.assertTrue(merged)
        self.assertTrue(all(abs(pdg) in merged for pdg in legs[0]))
        for process in ['%s %s > e+ e- [real=QCD] --ewsudakov',
                        '%s %s > e+ e- [LOonly=QCD]']:
            with self.subTest(process=process):
                merged, legs = generate(process % ('u', 'u~'))
                self.assertFalse(merged)
                self.assertEqual(legs, [[2, -2, 11, -11]])
                self.assertRaisesRegex(
                    InvalidCmd, 'A process that needs physical flavours can '
                    'not join processes with merged ones',
                    generate, grouped, process % ('d', 'd~'))
                # a new import gives the model its merged particles back, but
                # the process before it has physical flavours
                _, legs = generate(process % ('u', 'u~'), 'import model sm',
                                   process % ('d', 'd~'))
                self.assertEqual(sorted(legs), [[1, -1, 11, -11], [2, -2, 11, -11]])

    @patch.object(helas_objects.HelasMatrixElement,
                  'enumerate_all_flavors', False)
    def test_grouped_fks_pairs_are_those_of_the_physical_row(self):
        """The S-function pairs of a grouped sector are its physical ones.

        fks_j_from_i of a grouped real is found on the merged process, which
        pairs every final Q with the initial Q of Q Q~ > w+ Q Q~ whatever
        their flavours. For u d~ > w+ s s~ only s and s~ can be collinear;
        the extra pairs lowered every S function of such a row, and with it
        the real contribution of p p > e+ e- j by 2% (dev/notes/
        nlo_flavour_grouping_validation.md). Each physical real process must
        have the pairs of its ungrouped output.

        A pair must also have a physical Born (K32). For p p > t j $$ w+ w-,
        g u > t d b~ has no pair (d, g), because d~ u > t b~ has no diagram:
        the merged Q Q~ > t Q~ has some, and the NLO rate was 1.8% low. With
        labels that leave out members of a merged group, the Born may not
        have been asked for.
        """
        def canonical(pdgs, fks_j_from_i):
            label = lambda leg: (pdgs[leg - 1], leg <= 2)
            key = (tuple(pdgs[:2]), tuple(sorted(pdgs[2:])))
            pairs = tuple(sorted(tuple(sorted((label(i), label(j))))
                                 for i, js in fks_j_from_i.items()
                                 for j in js))
            return key, pairs

        quarks = 'g u c d s b u~ c~ d~ s~ b~'
        for partons, process, row, row_pairs in [
                (quarks, 'p p > w+ j [real=QCD]', [2, -1, 24, 3, -3],
                 {(((-3, False), (3, False)),)}),
                (quarks, 'p p > t j $$ w+ w- [real=QCD]', [21, 2, 6, 1, -5],
                 {(((-5, False), (21, True)),)}),
                ('g u c u~', 'p p > z j [real=QCD]', [21, 21, 23, 4, -4],
                 {(((-4, False), (21, True)),)*2})]:
            pairs = {}
            for grouped in (False, True):
                interface = MGCmd.MasterCmd()
                interface.options['nlo_flavor_grouping'] = True
                interface.no_notification()
                for line in [
                        'set apply_flavor_grouping %s --no_save' % grouped,
                        'set low_mem_multicore_nlo_generation False --no_save',
                        'import model loop_sm-no_b_mass',
                        'define p = ' + partons,
                        'define j = p',
                        'generate ' + process]:
                    interface.exec_cmd(line, errorhandling=False)
                elements = fks_helas.FKSHelasMultiProcess(
                    interface._fks_multi_proc).get_matrix_elements()
                found = {}
                for element in elements:
                    for real in element.real_processes:
                        if grouped:
                            rows = [(row['real_pdgs'],
                                     fks_common.physical_fks_j_from_i(
                                         real, {'flavor_class': row}))
                                    for info in element.get_fks_info_list()
                                    if element.real_processes[info['n_me'] - 1] is real
                                    for row in info['flavor_class']['class_rows']]
                        else:
                            rows = [([leg['id'] for leg in proc.get_legs_with_decays()],
                                     real.fks_j_from_i)
                                    for proc in real.matrix_element['processes']]
                        for pdgs, fks_j_from_i in rows:
                            key, value = canonical(pdgs, fks_j_from_i)
                            found.setdefault(key, set()).add(value)
                pairs[grouped] = found
            with self.subTest(process=process, partons=partons):
                self.assertTrue(all(len(values) == 1 for values in pairs[True].values()))
                self.assertEqual(pairs[True], pairs[False])
                self.assertEqual(pairs[True][canonical(row, {})[0]], row_pairs)

    def fks_configurations(self, commands, grouped):
        """Sorted FKS configurations of a process, grouped or not (K13).

        A configuration is the set of its physical rows, each with the FKS i
        and j flavours, which compares between the two outputs.
        """
        def configuration(rows, info, n):
            i, j = info['i'], info['j']
            return frozenset(((tuple(pdgs[:n]), tuple(sorted(pdgs[n:]))),
                              pdgs[i - 1], pdgs[j - 1], j <= n)
                             for pdgs in rows)

        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set apply_flavor_grouping %s --no_save' % grouped,
                     'set low_mem_multicore_nlo_generation False --no_save'
                     ] + commands:
            interface.exec_cmd(line, errorhandling=False)
        elements = fks_helas.FKSHelasMultiProcess(
            interface._fks_multi_proc).get_matrix_elements()
        configurations = []
        for element in elements:
            for info in element.get_fks_info_list():
                if grouped:
                    rows = info['flavor_class']['class_rows']
                    self.assertEqual(rows[0]['real_pdgs'], info['pdgs'])
                    positions = [row['born_row_position'] for row in rows]
                    self.assertEqual(positions, sorted(positions))
                    self.assertEqual(
                        set(positions),
                        set(range(1, info['flavor_class'][
                            'born_class_size'] + 1)))
                    rows = [row['real_pdgs'] for row in rows]
                else:
                    rows = [[leg['id'] for leg in proc.get_legs_with_decays()]
                            for proc in element.real_processes[
                                info['n_me'] - 1].matrix_element['processes']]
                configurations.append(configuration(
                    rows, info['fks_info'], element.get_nexternal_ninitial()[1]))
        return sorted(configurations, key=sorted)

    def test_grouped_fks_configurations_are_the_ungrouped_ones(self):
        """A grouped FKS configuration is an ungrouped one (K13).

        Rows of one grouped FKS topology with identical matrix elements share
        a configuration and sum their PDFs, as the processes of an ungrouped
        real matrix element do. Each configuration must therefore hold the
        physical rows of one ungrouped configuration, with the same FKS i and
        j flavours. W+j has rows whose identical matrix elements differ only
        in diagrams that vanish (u d~ > w+ s s~ and u d~ > w+ c c~, ungrouped
        together); with one configuration per row, grouped had 152 against 56.
        Rows are also ordered by their Born row in its Born class, so that a
        soft configuration has the Born class order, which the event code
        (iproc_map.f) relies on.

        A u and a d quark have different couplings to the Z and the photon.
        In q q~ > z b b~ some first enter in a diagram that vanishes for the
        row, and u u~ and d d~ shared a configuration (K33). For p = g u c u~,
        the reals g g > z u u~ and g g > z c c~ have different pairs, hence
        the Borns g u > z u and g c > z c different configurations.
        """
        commands = ['import model loop_sm-no_b_mass',
                    'define p = g u c d s b u~ c~ d~ s~ b~',
                    'define j = p',
                    'generate p p > w+ j [real=QCD]']
        found = dict((grouped, self.fks_configurations(commands, grouped))
                     for grouped in (False, True))
        self.assertEqual(len(found[False]), 56)
        self.assertEqual(found[True], found[False])

        for labels, process, number in [
                (['define q = u d c s b', 'define qx = u~ d~ c~ s~ b~'],
                 'q qx > z b b~ [real=QCD]', 18),
                (['define q = u d c s b', 'define qx = u~ d~ c~ s~ b~'],
                 'e+ e- > q qx b b~ [real=QCD]', 10),
                (['define p = g u c u~', 'define j = p'],
                 'p p > z j [real=QCD]', 76)]:
            pair = [self.fks_configurations(
                        ['import model loop_sm-no_b_mass'] + labels +
                        ['generate ' + process], grouped)
                    for grouped in (False, True)]
            with self.subTest(process=process):
                self.assertEqual(len(pair[0]), number)
                self.assertEqual(pair[1], pair[0])

        # One configuration per physical row without the merge.
        with patch.object(fks_helas, 'MERGE_IDENTICAL_FLAVOR_ROWS', False):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in [
                    'set apply_flavor_grouping True --no_save',
                    'set low_mem_multicore_nlo_generation False --no_save',
                    'import model loop_sm-no_b_mass',
                    'define p = g u c d s b u~ c~ d~ s~ b~',
                    'define j = p',
                    'generate p p > w+ j [real=QCD]']:
                interface.exec_cmd(line, errorhandling=False)
            infos = [info for element in fks_helas.FKSHelasMultiProcess(
                         interface._fks_multi_proc).get_matrix_elements()
                     for info in element.get_fks_info_list()]
        self.assertEqual(len(infos), sum(len(c) for c in found[True]))
        self.assertTrue(all(len(info['flavor_class']['class_rows']) == 1
                            for info in infos))

    def test_grouped_reals_with_incomplete_labels(self):
        """Labels that leave out members of a merged group lose no real (K25).

        A leg of a real has the flavours of its label when it comes from the
        Born, and every flavour when it comes from a splitting. The reals of
        u g > z u, with any antiquark in the initial state, and of u u~ > z g
        are both Q Q~ > z Q Q~: one took the amplitude of the other, and
        u d~ > z u d~ had no configuration.
        """
        commands = ['import model loop_sm-no_b_mass',
                    'define p = g u c u~ c~',
                    'define j = p',
                    'generate p p > z j [real=QCD]']
        rows = dict((grouped, sorted(
                        row for configuration in
                        self.fks_configurations(commands, grouped)
                        for row in configuration))
                    for grouped in (False, True))
        self.assertEqual(len(rows[False]), 152)
        self.assertEqual(rows[True], rows[False])

    def test_grouped_borns_without_new_flavours_are_left_out(self):
        """A Born whose physical flavours others have, or that has none (K31).

        The Borns of e+ e- > bb j with the quark from bb and from j both are
        e+ e- > b b~, and stopped the output (two directories of one name).
        With pp = g u d~, the Born Q Q~ > z g has no flavours (u d~ > z g): its
        missing matrix element stopped the output too.

        The flavours of two Borns may have another order of the final legs
        (z > b b~ and z > b~ b, whose directories have different names: the
        width was twice the ungrouped one), and a Born may have complete
        labels: in g q > x jb with x = g b, g b > b g is also in g q > g q
        (K35). A second process line may repeat flavours too (K36), with its
        orders or forbidden particles written in another way.

        The antiquark of the label aa can only be b~. Its quark had b~ among
        its flavours, and e+ e- > aa qall lost the other quarks (K34).
        """
        labels = ['import model loop_sm-no_b_mass',
                  'define q = u c d s b',
                  'define qall = q u~ c~ d~ s~ b~',
                  'define j = g qall',
                  'define bb = b b~',
                  'define aa = q b~',
                  'define x = g b',
                  'define pp = g u d~',
                  'define j1 = c d b~',
                  'define j2 = g c u d b d~ s']
        for processes, number in [
                (['e+ e- > bb j [real=QCD]'], 2),
                (['z > bb j QED=1 QCD=0 [real=QCD]'], 2),
                (['e+ e- > j1 j2 [real=QCD]'], 4),
                (['pp pp > z pp [real=QCD]'], 56),
                (['g d > bb d j [real=QCD]'], 16),
                (['g q > x j [real=QCD]'], 100),
                (['e+ e- > aa qall [real=QCD]'], 10),
                (['e+ e- > j j [real=QCD]', 'e+ e- > b b~ [real=QCD]'], 10),
                (['e+ e- > j j QED=2 QCD=0 [real=QCD]', 'e+ e- > b b~ [real=QCD]'], 10),
                (['e+ e- > j j / h a [real=QCD]', 'e+ e- > b b~ / a h [real=QCD]'], 10)]:
            commands = labels + ['add process ' + process for process in processes]
            rows = dict((grouped, sorted(
                            row for configuration in self.fks_configurations(commands, grouped)
                            for row in configuration))
                        for grouped in (False, True))
            with self.subTest(processes=processes):
                self.assertEqual(len(rows[False]), number)
                self.assertEqual(rows[True], rows[False])

    def physical_content(self, commands, grouped, low_memory=False):
        """(FKS sectors, S-function pairs, Born rows, virtual rows, directories)
        of an NLO process, whatever the classes of rows and the directories.

        A sector is a physical real process, its FKS i and j flavours and the
        identical-particle factors of the real and of the Born."""
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set apply_flavor_grouping %s --no_save' % grouped,
                     'set nb_core 2 --no_save',
                     'set low_mem_multicore_nlo_generation %s --no_save' % low_memory
                     ] + commands:
            interface.exec_cmd(line, errorhandling=False)
        multi = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        elements = multi.get_matrix_elements()
        if low_memory:
            elements = [fks_helas.load_tmpfile(path) for path in elements]
            multi.remove_tmpdir()

        sectors, borns, virtuals = [collections.Counter() for _ in range(3)]
        pairs = collections.defaultdict(set)
        directories = []
        for element in elements:
            ninitial = element.get_nexternal_ninitial()[1]

            def key(pdgs):
                return tuple(pdgs[:ninitial]), tuple(sorted(pdgs[ninitial:]))

            def physical_rows(matrix_element):
                if grouped:
                    return matrix_element.get_external_flavors(return_pdgs=True)[1]
                return [[leg['id'] for leg in process.get_legs_with_decays()]
                        for process in matrix_element['processes']]

            directories.append(element.born_me['processes'][0].shell_string())
            borns.update(key(row) for row in physical_rows(element.born_me))
            if element.virt_matrix_element:
                self.assertEqual(
                    element.virt_matrix_element['processes'][0].shell_string(),
                    directories[-1])
                virtuals.update(key(row) for row in
                                physical_rows(element.virt_matrix_element))
            for info in element.get_fks_info_list():
                i, j = info['fks_info']['i'], info['fks_info']['j']
                real = element.real_processes[info['n_me'] - 1]
                processes = fks_common.physical_fks_processes(
                    real.matrix_element, info)
                if grouped:
                    factors = (processes[0].identical_particle_factor(),
                               fks_common.physical_fks_processes(
                                   element.born_me, info, 'born')[0]
                               .identical_particle_factor())
                else:
                    factors = (real.matrix_element['identical_particle_factor'],
                               element.born_me['identical_particle_factor'])
                for process in processes:
                    row = [leg['id'] for leg in process.get_legs_with_decays()]
                    sectors[key(row), row[i - 1], row[j - 1],
                            j if j <= ninitial else 0, factors] += 1

                    def label(leg):
                        return row[leg - 1], leg if leg <= ninitial else 0
                    partners = fks_common.physical_fks_j_from_i(
                        real, {'flavor_class': {'real_pdgs': row}})
                    pairs[key(row)].add(tuple(sorted(
                        tuple(sorted((label(leg), label(partner))))
                        for leg, legs in partners.items() for partner in legs)))
        return sectors, dict(pairs), borns, virtuals, directories

    overlap_labels = ['import model loop_sm-no_b_mass',
                      'define q = u c d s b',
                      'define qall = q u~ c~ d~ s~ b~',
                      'define j = g qall',
                      'define bb = b b~',
                      'define aa = q b~',
                      'define a1 = u d u~ d~', 'define b1 = d s d~ s~',
                      'define p1 = d b', 'define p2 = d~ b~',
                      'define q1 = u d', 'define q2 = u~ d~',
                      'define q3 = c s', 'define q4 = c~ s~']

    def test_grouped_borns_with_common_flavours(self):
        """Two Borns with some physical flavours in common share them out (K31).

        In e+ e- > qall aa the antiquark can come from both labels, and the
        two Borns have b b~ in common: this was refused. The second one leaves
        b b~ to the first, and everything follows from its rows: sectors,
        S-function pairs, symmetry factors, Borns and virtuals are those of
        the ungrouped process. The common rows can be in the initial state, or
        come from two process lines, and lines can have other flavours of the
        same groups, which was refused too: the directories had one name.
        """
        for processes, nsectors, nborns, ndirectories in [
                (['e+ e- > qall aa [real=QCD]'], 10, 5, 2),
                # common rows in the initial and final states
                (['p1 p2 > bb j [real=QCD]'], 24, 4, 2),
                # two lines, with both orders of the beams
                (['a1 a1 > z [real=QCD]', 'b1 b1 > z [real=QCD]'], 24, 6, 4),
                # no common rows but one name, also with other orders
                (['e+ e- > q1 q2 QED=2 [real=QCD]',
                  'e+ e- > q3 q4 QED=2 QCD=2 [real=QCD]'], 8, 4, 2),
                # the last Born has rows of the two others
                (['e+ e- > q1 q2 [real=QCD]', 'e+ e- > q3 q4 [real=QCD]',
                  'e+ e- > j j [real=QCD]'], 10, 5, 3)]:
            commands = self.overlap_labels + [
                'add process ' + process for process in processes]
            with self.subTest(processes=processes):
                ungrouped = self.physical_content(commands, False)
                grouped = self.physical_content(commands, True)
                self.assertEqual(sum(ungrouped[0].values()), nsectors)
                self.assertEqual(sum(ungrouped[2].values()), nborns)
                self.assertEqual(grouped[:3], ungrouped[:3])
                self.assertEqual(max(grouped[2].values()), 1)
                self.assertEqual(len(grouped[4]), ndirectories)
                self.assertEqual(len(set(grouped[4])), ndirectories)

    def test_grouped_common_flavours_virtual_and_low_memory(self):
        """The virtual of a Born that shares its flavours has its rows and its
        directory name, for one and for two process lines, and the
        low-memory generation gives the same (K31)."""
        for processes in (['e+ e- > qall aa [QCD]'],
                          ['e+ e- > q1 q2 [QCD]', 'e+ e- > bb j [QCD]',
                           'e+ e- > j j [QCD]']):
            commands = self.overlap_labels + [
                'add process ' + process for process in processes]
            with self.subTest(processes=processes):
                serial = self.physical_content(commands, True)
                self.assertEqual(sum(serial[3].values()), 5)
                self.assertEqual(serial[3], serial[2])
                self.assertEqual(self.physical_content(commands, True, True),
                                 serial)

    def test_grouped_excluded_flavours_drop_their_diagrams(self):
        """A row left to another Born leaves no diagram behind: it would be an
        integration channel that is always zero (K31)."""
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set apply_flavor_grouping True --no_save',
                     'set low_mem_multicore_nlo_generation False --no_save'
                     ] + self.overlap_labels + [
                     'generate u u~ > q1 q2 [real=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        born, = interface._fks_multi_proc['born_processes']
        # d d~ has the s channel only, u u~ the t channel too
        self.assertEqual(sorted(row[1][1][0] for row in born.flavor_rows), [1, 2])
        self.assertEqual(len(born.born_amp['diagrams']), 2)
        born.exclude_flavor_rows(set(row for row in born.flavor_rows
                                     if row[1][1][0] == 2))
        self.assertEqual([row[1][1][0] for row in born.flavor_rows], [1])
        element, = fks_helas.FKSHelasMultiProcess(
            interface._fks_multi_proc).get_matrix_elements()
        self.assertEqual(
            element.born_me.get_external_flavors(return_pdgs=True)[1],
            [[2, -2, 1, -1]])
        self.assertEqual(len(element.born_me.get('diagrams')), 1)
        self.assertEqual(set(tuple(row['born_pdgs']) for info in
                             element.get_fks_info_list()
                             for row in info['flavor_class']['class_rows']),
                         {(2, -2, 1, -1)})
        # the reals keep all their rows, whatever those of the Born
        for real in born.real_amps:
            self.assertFalse(real.process.excluded_flavors)

    def test_grouped_common_flavours_with_other_reals(self):
        """Common flavours in two lines with other S-functions are refused (K31).

        The Born u u~ > z g of the first line has all of u u~ > z u u~, of
        which g u > z u, in the second line only, would have a part again. The
        ungrouped mode has two directories of one name there, and stops. The
        order in which nothing of the second line is new is fine.
        """
        lines = ['add process u u~ > z g [real=QCD]',
                 'add process pp pp > z pp [real=QCD]']
        labels = ['import model loop_sm-no_b_mass', 'define pp = g u u~']
        for low_memory in (False, True):
            with self.subTest(low_memory=low_memory):
                interface = MGCmd.MasterCmd()
                interface.options['nlo_flavor_grouping'] = True
                interface.no_notification()
                for line in ['set apply_flavor_grouping True --no_save',
                             'set low_mem_multicore_nlo_generation %s --no_save'
                             % low_memory] + labels + lines[:1]:
                    interface.exec_cmd(line, errorhandling=False)
                self.assertRaisesRegex(
                    InvalidCmd, 'with other real emissions',
                    interface.exec_cmd, lines[1], errorhandling=False)
                # the first line is still there, as it was
                born, = interface._fks_multi_proc['born_processes']
                self.assertEqual(len(born.flavor_rows), 1)
                self.assertFalse(born.born_amp['process'].excluded_flavors)
        alone = self.physical_content(labels + lines[1:], True)
        self.assertEqual(self.physical_content(labels + lines[::-1], True), alone)

    def test_grouped_common_flavours_with_other_constraints(self):
        """A Born in two lines that write its orders or excluded particles
        differently was counted twice (K57), and a virtual asked for by the
        second line only was left out (K58): both are refused."""
        labels = ['import model loop_sm-no_b_mass', 'define q = u d s c b',
                  'define qx = u~ d~ s~ c~ b~']
        refused = [
            (['u u~ > e+ e- [real=QCD]', 'q qx > e+ e- QED=2 [real=QCD]'],
             'coupling orders or excluded particles'),
            (['q qx > e+ e- [real=QCD]', 'b b~ > e+ e- / h [real=QCD]'],
             'coupling orders or excluded particles'),
            (['e+ e- > q qx [real=QCD]', 'e+ e- > u u~ [QCD]'], 'corrections')]
        accepted = [
            # equal constraints
            ['u u~ > e+ e- QED=2 [real=QCD]', 'q qx > e+ e- QED=2 [real=QCD]'],
            # no common flavour
            ['u u~ > e+ e- [real=QCD]', 'd d~ > e+ e- QED=2 [real=QCD]'],
            # other diagrams
            ['e+ e- > u u~ / z [real=QCD]', 'e+ e- > q qx / a [real=QCD]'],
            # all flavours agree: combined at the output
            ['q qx > e+ e- [real=QCD]', 'q qx > e+ e- QED=2 [real=QCD]']]

        def run(lines):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in ['set apply_flavor_grouping True --no_save',
                         'set low_mem_multicore_nlo_generation False --no_save'
                         ] + labels + ['add process ' + line for line in lines]:
                interface.exec_cmd(line, errorhandling=False)

        for lines, reason in refused:
            with self.subTest(lines=lines):
                self.assertRaisesRegex(InvalidCmd, 'with other ' + reason, run, lines)
        for lines in accepted:
            with self.subTest(lines=lines):
                run(lines)

    def test_grouped_links_number_the_diagrams_of_the_rows(self):
        """The Born and real configurations are linked with the numbers of the
        diagrams that the physical rows keep (K27).

        u d > d u has one of the two diagrams of Q Q > Q Q. The links had the
        numbers of all diagrams: the H events took the resonances of another
        diagram, and u u~ > e+ e- mu+ mu- stopped. The matrix elements in the
        files of the low-memory mode still had all diagrams.
        """
        def matrix_elements(multi):
            elements = multi.get_matrix_elements()
            if isinstance(elements[0], str):
                elements = [fks_helas.load_tmpfile(path) for path in elements]
            return elements

        def summary(element):
            """The numbers of diagrams, and the links of each configuration"""
            born = element.born_me.get('base_amplitude')
            found = []
            for info in element.get_fks_info_list():
                real = element.real_processes[info['n_me'] - 1].matrix_element
                self.assertEqual(len(real.get('diagrams')),
                                 len(real.get('base_amplitude')['diagrams']))
                fks_info = info['fks_info']
                self.assertEqual(
                    fks_info['rb_links'],
                    fks_common.link_rb_configs(
                        born, real.get('base_amplitude'),
                        fks_info['i'], fks_info['j'], fks_info['ij']))
                found.append((len(real.get('diagrams')),
                              [link['real_conf'] for link in fks_info['rb_links']]))
            return len(element.born_me.get('diagrams')), len(born['diagrams']), found

        results = []
        for low_mem in (False, True):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in [
                    'set apply_flavor_grouping True --no_save',
                    'set nb_core 2 --no_save',
                    'set low_mem_multicore_nlo_generation %s --no_save' % low_mem,
                    'import model loop_sm',
                    'generate u d > d u QED=0 [real=QCD]']:
                interface.exec_cmd(line, errorhandling=False)
            # a second output starts again from the same generation
            for output in range(2):
                multi = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
                try:
                    element, = matrix_elements(multi)
                    results.append(summary(element))
                finally:
                    if low_mem:
                        multi.remove_tmpdir()
        n_helas, n_born, configurations = results[0]
        self.assertEqual((n_helas, n_born), (1, 1))
        self.assertEqual(len(configurations), 6)
        for n_real, links in configurations:
            self.assertEqual(len(links), 1)
            self.assertLess(links[0], n_real)
        for result in results[1:]:
            self.assertEqual(result, results[0])

    def test_grouped_reals_with_a_ckm_matrix(self):
        """g u > w+ d has the real u~ u > w+ d c~, but its initial u~ does not
        split into that c~ and the gluon of the Born: no FKS sector has it."""
        rows = dict((grouped, sorted(
                        row for configuration in self.fks_configurations(
                            ['import model loop_sm-ckm', 'define j = d s',
                             'generate g u > w+ j [real=QCD]'], grouped)
                        for row in configuration))
                    for grouped in (False, True))
        self.assertEqual(len(rows[False]), 24)
        self.assertEqual(rows[True], rows[False])

    def test_grouped_emissions_share_the_real(self):
        """The emissions off different legs share one real (K59).

        A label with some members only of a merged group restricts the flavours
        of its leg. The daughter of this leg after the emission of a gluon or a
        photon has the same restriction: without it u u~ > d d~ g had one real
        matrix element per emitter, and the photon emission off the e+ of
        p p > e+ ve did not share the one off the quarks.
        """
        for model, process, reals in [
                ('loop_sm-no_b_mass', 'u u~ > d d~ [real=QCD]', 3),
                ('loop_qcd_qed_sm_Gmu',
                 'p p > e+ ve QED^2=4 QCD^2=0 [real=QED]', 6)]:
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in ['set apply_flavor_grouping True --no_save',
                         'set low_mem_multicore_nlo_generation False --no_save',
                         'import model ' + model, 'generate ' + process]:
                interface.exec_cmd(line, errorhandling=False)
            elements = fks_helas.FKSHelasMultiProcess(
                interface._fks_multi_proc).get_matrix_elements()
            with self.subTest(process=process):
                self.assertEqual(
                    sum(len(element.real_processes) for element in elements),
                    reals)

    def test_grouped_ew_virtual_splits_rows_with_equal_borns(self):
        """A row whose EW virtual differs keeps its own configurations (K13).

        q q~ > z has one Born for d, s and b, but the W loops of its [QED]
        virtual hold a top for b and an up or charm quark for d and s. The
        loop couplings are therefore part of the Born class when the
        perturbation goes beyond QCD. Without them b would share the
        configurations, and the virtual, of d.
        """
        commands = ['import model loop_qcd_qed_sm',
                    'define qq = u c d s b',
                    'define qx = u~ c~ d~ s~ b~',
                    'generate qq qx > z [QED]']
        found = self.fks_configurations(commands, False)
        self.assertEqual(len(found), 12)
        self.assertEqual(self.fks_configurations(commands, True), found)
        for configuration in found:
            flavors = set(abs(flavor) for (incoming, _), _, _, _
                          in configuration for flavor in incoming
                          if abs(flavor) != 22)
            self.assertIn(flavors, ({1, 3}, {2, 4}, {5}))

    def test_grouped_extra_counterterm_has_its_own_legs(self):
        """The process of an extra counterterm is a copy of the Born with
        another mother (q q~ > a a for the Born q q~ > a g). It kept the
        legs_with_decays that a grouped Born has cached: the mg7 output
        stopped with a ColorBasisError."""
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set low_mem_multicore_nlo_generation False --no_save',
                     'import model sm', 'define q = u c', 'define qx = u~ c~',
                     'define jj = g a',
                     'generate q qx > a jj QED^2=6 QCD^2=2 [real=QCD]']:
            interface.exec_cmd(line, errorhandling=False)
        legs = []
        for born in interface._fks_multi_proc['born_processes']:
            for amplitude in born.extra_cnt_amp_list:
                process = amplitude['process']
                legs.append([leg['id'] for leg in process['legs']])
                self.assertEqual(
                    [leg['id'] for leg in process.get_legs_with_decays()], legs[-1])
        self.assertTrue(any(row[2:] == [22, 22] for row in legs), legs)

    def check_extra_counterterm_order(self, grouping, definitions, process):
        """The extra counterterms of process, with nlo_flavor_grouping grouping.

        The legs of an extra counterterm are those of the Born, in the same
        order, with another mother at ij, for its matrix element, the FKS
        configurations and the libraries of --me_exporter=mg7. Returns the pdgs
        of the counterterms that an Amplitude would write in another order."""
        from madmatrix.output import ProcessExporterMadMatrixNLOReal as exporter
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = grouping
        interface.no_notification()
        for line in ['set low_mem_multicore_nlo_generation False --no_save',
                     'import model sm'] + definitions + ['generate ' + process]:
            interface.exec_cmd(line, errorhandling=False)
        helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        reordered = []
        for me in helas.get_matrix_elements():
            born = [leg['id'] for leg in
                    me.born_me.get('processes')[0].get('legs')]
            infos = me.get_fks_info_list()
            for number, extra in enumerate(me.extra_cnt_me_list, 1):
                extra_process = extra.get('processes')[0]
                legs = extra_process.get('legs')
                pdgs = [leg['id'] for leg in legs]
                self.assertEqual([leg['number'] for leg in legs],
                                 list(range(1, len(born) + 1)))
                self.assertEqual([leg['id'] for leg in
                                  extra_process.get_legs_with_decays()], pdgs)
                used = [info['fks_info'] for info in infos
                        if info['fks_info']['extra_cnt_index'] == number - 1]
                self.assertTrue(used)
                for info in used:
                    changed = list(born)
                    changed[info['ij'] - 1] = 22
                    self.assertEqual(born[info['ij'] - 1], 21)
                    self.assertEqual(pdgs, changed)
                    self.assertEqual(info['underlying_born'], [born, changed])
                rows = (extra.get_external_flavors(return_pdgs=True)[1]
                        if grouping else [pdgs])
                sectors = exporter._nlo_extra_sectors(me, number, rows, [])
                self.assertEqual(len(sectors), len(used))
                in_order = fks_common.to_fks_legs(legs, interface._curr_model)
                in_order.sort()
                if [leg['id'] for leg in in_order] != pdgs:
                    reordered.append(pdgs)
        return reordered

    def test_extra_counterterm_leg_order(self):
        """g u > u g g with a gluon from a photon: the counterterm g u > u a g
        was written as g u > u g a, but ij is the first gluon of the Born.
        The output stopped with --me_exporter=mg7."""
        self.assertEqual(self.check_extra_counterterm_order(
            False, [], 'g u > u g g QCD^2=6 QED^2=2 [real=QCD QED]'),
            [[21, 2, 2, 22, 21]])

    def test_grouped_extra_counterterm_leg_order(self):
        """The same with flavour grouping, which stopped at the generation:
        "Cannot map extra counterterm"."""
        self.assertEqual(self.check_extra_counterterm_order(
            True, ['define q = u c'],
            'g q > q g g QCD^2=6 QED^2=2 [real=QCD QED]'),
            [[21, 81, 81, 22, 21]])

    def test_grouped_unused_extra_counterterm(self):
        """q q~ > g g: the splittings of the two gluons are the same physical
        sectors. The counterterm of the second one, q q~ > g a, is dropped."""
        self.assertEqual(self.check_extra_counterterm_order(
            True, ['define q = u c', 'define qx = u~ c~'],
            'q qx > g g QED^2=4 QCD^2=4 [real=QCD]'), [])

    def test_grouped_qed_corrections_of_two_processes(self):
        """The loops of the first process register the vertices of physical
        flavours in the model. The FKS splittings of the second one mixed them
        with the merged vertices and stopped with TypeError."""
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set low_mem_multicore_nlo_generation False --no_save',
                     'import model loop_qcd_qed_sm_Gmu-no_widths',
                     'generate u u~ > e+ e- [QED]']:
            interface.exec_cmd(line, errorhandling=False)
        model = interface._curr_model
        self.assertTrue(model._loop_interactions)
        found = fks_common.find_pert_particles_interactions(model, 'QED')
        self.assertFalse([inter['id'] for inter in found['interactions']
                          if inter['id'] in model._loop_interactions])
        interface.exec_cmd('add process d d~ > e+ e- [QED]',
                           errorhandling=False)
        self.assertEqual(
            len(interface._fks_multi_proc['born_processes']), 2)

    def test_grouped_fks_sectors_with_two_flavours_of_one_merged_leg(self):
        """Grouped FKS sectors are the ungrouped ones with mixed flavours (K17).

        qb qb > e+ e- qb qb with qb = d~ s~ has two incoming and two final
        legs of one merged particle. The NLO Born has no mirror process, so
        it must keep both incoming orders (d~ s~ and s~ d~) as rows. The real
        configurations with the gluon next to the first or the second final
        qb are one merged FKS pair, but two physical ones for d~ s~ > d~ s~ g.
        Without these, grouped lost 7 of the 22 ungrouped sectors; the LO
        cross section was 0.1399 pb against 0.1839 pb.
        """
        def generate(grouped, process=['define qb = d~ s~',
                                       'generate qb qb > e+ e- qb qb [QCD]']):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in [
                    'set apply_flavor_grouping %s --no_save' % grouped,
                    'set low_mem_multicore_nlo_generation False --no_save',
                    'import model loop_sm-no_b_mass'] + process:
                interface.exec_cmd(line, errorhandling=False)
            return fks_helas.FKSHelasMultiProcess(
                interface._fks_multi_proc).get_matrix_elements()

        def sectors(elements):
            found = []
            for element in elements:
                for info in element.get_fks_info_list():
                    if 'flavor_class' in info:
                        rows = [row['real_pdgs'] for row in
                                info['flavor_class']['class_rows']]
                    else:
                        rows = [[leg['id'] for leg in proc['legs']]
                                for proc in element.real_processes[
                                    info['n_me'] - 1].matrix_element[
                                        'processes']]
                    i, j = info['fks_info']['i'], info['fks_info']['j']
                    found.extend(((tuple(pdgs[:2]), tuple(sorted(pdgs[2:]))),
                                  pdgs[i - 1], pdgs[j - 1], j <= 2)
                                 for pdgs in rows)
            return sorted(found)

        # One incoming leg with a part of the merged particle: q u > q u asks
        # for d u, not for u d, whose sectors are not missing.
        # The virtual has to have a row for each Born (K26).
        for flavors, process in [('u d', 'q u > q u'), ('u d', 'u q > u q'),
                                 ('u d s', 'q u > q u'), ('u d', 'u d > u d')]:
            partial = ['define q = %s' % flavors, 'generate %s [QCD]' % process]
            with self.subTest(process=process, q=flavors):
                grouped = generate(True, partial)
                self.assertEqual(sectors(grouped), sectors(generate(False, partial)))
                for element in grouped:
                    self.assertTrue(all(entry['virtual_flavor_index']
                                        for entry in element.get_fks_flavor_map()))

        ungrouped = sectors(generate(False))
        self.assertEqual(len(ungrouped), 22)
        grouped_elements = generate(True)
        self.assertEqual(sectors(grouped_elements), ungrouped)
        born_rows = [tuple(row[:2]) for element in grouped_elements
                     for row in element.born_me.get_external_flavors(
                         return_pdgs=True)[1]]
        self.assertIn((-1, -3), born_rows)
        self.assertIn((-3, -1), born_rows)
        # Without merged_symmetric (the old merged-level dedup) or with the
        # LO Born orientation, a sector has no configuration.
        original = fks_base.FKSProcess.find_reals_to_integrate

        def merged_dedup(process):
            original(process)
            process.real_amps = [
                real for real in process.real_amps
                if not real.fks_infos[0].get('merged_symmetric')]

        with patch.object(fks_base.FKSProcess, 'find_reals_to_integrate',
                          merged_dedup):
            with self.assertRaisesRegex(fks_common.FKSProcessError,
                                        'has no configuration'):
                sectors(generate(True))
        constructor = helas_objects.HelasMatrixElement.__init__

        def lo_orientation(element, *args, **opts):
            opts.pop('ordered_initial_flavors', None)
            constructor(element, *args, **opts)

        with patch.object(helas_objects.HelasMatrixElement, '__init__',
                          lo_orientation):
            with self.assertRaisesRegex(fks_common.FKSProcessError,
                                        'has no configuration'):
                sectors(generate(True))

    @patch.object(helas_objects.HelasMatrixElement,
                  'enumerate_all_flavors', False)
    def test_grouped_wj_runtime_preserves_fks_flavor_order(self):
        """Runtime W+j metadata must retain every ungrouped physical class.

        Sorting flavour assignments before selecting the FKS mother can discard
        the only assignment mapping a real channel to its physical Born row.
        Exercise the actual Les Houches writer, rather than the larger in-memory
        amplitude alias set.
        """
        import tempfile
        import math
        from collections import Counter
        from madgraph.iolibs import export_fks

        exporter = export_fks.ProcessExporterFortranFKS.__new__(
            export_fks.ProcessExporterFortranFKS)
        coverage = {}
        sectors = {}
        grouped_entries = []

        def normalized_sector(element, real, pdgs, born, info):
            pdgs, born = tuple(pdgs), tuple(born)
            i, j = info['i'], info['j']
            real_den = exporter.get_flavor_denominator_factors(
                real.matrix_element, physical_rows=[pdgs])[0]
            born_den = exporter.get_flavor_denominator_factors(
                element.born_me, physical_rows=[born])[0]
            identical_real = math.prod(math.factorial(n)
                                       for n in Counter(pdgs[2:]).values())
            identical_born = math.prod(math.factorial(n)
                                       for n in Counter(born[2:]).values())
            fac_i = pdgs[2:].count(pdgs[i - 1])
            fac_j = (1 if j <= 2 else pdgs[2:].count(pdgs[j - 1]) -
                     (pdgs[i - 1] == pdgs[j - 1]))
            return (pdgs, born, i, j, info['ij'],
                    tuple(info['splitting_type']), info['need_color_links'],
                    info['need_charge_links'], real_den, born_den,
                    fac_i, fac_j, identical_real, identical_born)

        for grouped in (False, True):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            for line in [
                    'set apply_flavor_grouping %s --no_save' % grouped,
                    'set low_mem_multicore_nlo_generation False --no_save',
                    'import model loop_sm-no_b_mass',
                    'define p = g u c d s b u~ c~ d~ s~ b~',
                    'define j = p',
                    'generate p p > w+ j [real=QCD]']:
                interface.exec_cmd(line, errorhandling=False)
            elements = fks_helas.FKSHelasMultiProcess(
                interface._fks_multi_proc).get_matrix_elements()
            rows = []
            sector_rows = []
            for element in elements:
                if grouped:
                    for entry in physical_rows(
                            element.get_fks_flavor_map(False)):
                        sector_rows.append(normalized_sector(
                            element, element.real_processes[entry['n_me'] - 1],
                            entry['real_pdgs'], entry['born_pdgs'],
                            entry['fks_info']))
                else:
                    for real in element.real_processes:
                        for info in real.fks_infos:
                            for proc in real.matrix_element['processes']:
                                legs = fks_common.to_fks_legs(copy.deepcopy(
                                    proc.get_legs_with_decays()), proc['model'])
                                pdgs = tuple(leg['id'] for leg in legs)
                                mothers = fks_common.combine_ij(
                                    legs[info['i'] - 1], legs[info['j'] - 1],
                                    proc['model'], {}, pert='QCD')
                                self.assertEqual(len(mothers), 1)
                                born = [pdg for number, pdg in enumerate(pdgs, 1)
                                        if number not in (info['i'], info['j'])]
                                born.insert(info['ij'] - 1, mothers[0]['id'])
                                sector_rows.append(normalized_sector(
                                    element, real, pdgs, born, info))
            sectors[grouped] = Counter(sector_rows)
            with tempfile.TemporaryDirectory() as directory:
                for index, element in enumerate(elements):
                    path = os.path.join(directory, 'leshouche_%d.dat' % index)
                    exporter.write_leshouche_info_file(path, element)
                    with open(path) as stream:
                        rows.extend(tuple(map(int, line.split()[3:]))
                                    for line in stream if line.startswith('I'))
                    if grouped:
                        grouped_entries.extend(
                            physical_rows(element.get_fks_flavor_map()))
            coverage[grouped] = {
                (tuple(sorted(row[:2])), tuple(sorted(row[2:])))
                for row in rows}
        self.assertEqual(len(coverage[False]), 54)
        self.assertEqual(coverage[True], coverage[False])
        # Preserve ordered emitter/spectator multiplicities and every physical
        # spin/color/identical-particle normalization, not just particle sets.
        self.assertEqual(sum(sectors[False].values()), 152)
        self.assertEqual(sectors[True], sectors[False])
        self.assertTrue(all(count == 1 for count in sectors[True].values()))
        needed = [entry for entry in grouped_entries
                  if entry['real_pdgs'] == [-3, -3, 24, -4, -3]
                  and entry['born_pdgs'] == [-3, 21, 24, -4]
                  and entry['fks_info']['i'] == 5
                  and entry['fks_info']['j'] == 2]
        self.assertTrue(needed)
        self.assertTrue(all(entry['real_flavor_index'] > 0 and
                            entry['born_flavor_index'] > 0 for entry in needed))
        # Per-NLO-instance policy must not change the standalone/LO class default.
        self.assertFalse(helas_objects.HelasMatrixElement.enumerate_all_flavors)

    def test_grouped_mixed_wj_physical_maps(self):
        """Mixed QCD/QED W+j keeps only executable physical FKS classes."""

        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('set nlo_mixed_expansion True')
        interface.exec_cmd(
            'import model ./tests/input_files/LoopSMEWTest')
        interface.exec_cmd(
            'define p = 21 2 4 1 3 -2 -4 -1 -3 5 -5 22')
        interface.exec_cmd('define j = p')
        interface.exec_cmd(
            'generate p p > w+ j QED^2=4 QCD^2=4 [real=QCD QED]')

        matrix_elements = fks_helas.FKSHelasMultiProcess(
            interface._fks_multi_proc).get_matrix_elements()
        maps = [matrix_element.get_fks_flavor_map(resolve_virtual=False)
                for matrix_element in matrix_elements]
        self.assertTrue(all(flavor_map for flavor_map in maps))
        self.assertEqual(
            sorted(set(entry['extra_cnt_flavor_index']
                       for entry in physical_rows(maps[0])
                       if entry['extra_cnt_flavor_index'])),
            [1, 2])
        for flavor_map in maps:
            config_indices = sorted(set(entry['fks_config_index']
                                        for entry in flavor_map))
            self.assertEqual(config_indices,
                             list(range(1, len(config_indices) + 1)))

    def test_grouped_fks_low_memory_flavor_map(self):
        """The real multicore/low-memory path must preserve flavor couplings
        and produce the same physical class cardinality as in-process QCD
        generation.
        """
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('set nb_core 1')
        interface.exec_cmd('set low_mem_multicore_nlo_generation True')
        interface.exec_cmd('import model loop_sm')
        interface.exec_cmd('generate p p > w+ w- [QCD]')

        helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        matrix_element_files = helas.get_matrix_elements()
        self.assertEqual(len(matrix_element_files), 2)
        try:
            matrix_elements = []
            for path in matrix_element_files:
                with open(path, 'rb') as stream:
                    matrix_elements.append(pickle.load(stream))
            self.assertEqual([len(me.get_fks_flavor_map())
                              for me in matrix_elements], [8, 8])
            self.assertEqual([len(physical_rows(me.get_fks_flavor_map()))
                              for me in matrix_elements], [16, 16])
            self.assertTrue(all(me.virt_matrix_element is not None
                                for me in matrix_elements))
            self.assertTrue(all(
                entry['virtual_flavor_index'] > 0
                for me in matrix_elements
                for entry in me.get_fks_flavor_map()))
            self.assertTrue(any(isinstance(coupling, MG.FLV_Coupling)
                                for coupling in helas.get_used_couplings()))
        finally:
            for path in matrix_element_files:
                if os.path.exists(path):
                    os.remove(path)

    def test_grouped_virtual_has_the_rows_of_the_born(self):
        """The virtual of a process with physical legs has the flavours that
        its legs ask for, in their order (K26).

        It had every row of the group, with its own order of the final quarks:
        for u d > u d the output stopped, without a row for the Born.
        """
        for low_memory in (False, True):
            for process, row in [('u d > u d', [2, 1, 2, 1]),
                                 ('d u > d u', [1, 2, 1, 2]),
                                 ('u u~ > d d~', [2, -2, 1, -1])]:
                interface = MGCmd.MasterCmd()
                interface.options['nlo_flavor_grouping'] = True
                interface.no_notification()
                for line in ['set nb_core 1',
                             'set low_mem_multicore_nlo_generation %s' % low_memory,
                             'import model loop_sm-no_b_mass',
                             'generate %s [QCD]' % process]:
                    interface.exec_cmd(line, errorhandling=False)
                helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
                [matrix_element] = helas.get_matrix_elements()
                if low_memory:
                    path = matrix_element
                    try:
                        with open(path, 'rb') as stream:
                            matrix_element = pickle.load(stream)
                    finally:
                        os.remove(path)
                with self.subTest(process=process, low_memory=low_memory):
                    self.assertEqual(
                        [list(r) for r in matrix_element.virt_matrix_element.
                             get_external_flavors(return_pdgs=True)[1]], [row])
                    self.assertEqual(
                        set(entry['virtual_flavor_index']
                            for entry in matrix_element.get_fks_flavor_map()), {1})

    def test_grouped_fks_qed_virtual_flavor_map(self):
        """Grouped QED virtuals retain every physical FKS charge and row."""
        model_path = os.path.abspath(os.path.join(
            root_path, os.pardir, 'input_files', 'LoopSMEWTest'))
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('import model %s' % model_path)
        interface.exec_cmd('generate p p > w+ w- [QED]')
        helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        matrix_elements = helas.get_matrix_elements()
        self.assertEqual(len(matrix_elements), 3)
        flavor_maps = [me.get_fks_flavor_map() for me in matrix_elements]
        # QED links need the charges, so up- and down-type rows stay apart.
        self.assertEqual([len(mapping) for mapping in flavor_maps],
                         [18, 18, 14])
        self.assertEqual([len(physical_rows(mapping))
                          for mapping in flavor_maps], [30, 30, 22])
        for me, mapping in zip(matrix_elements, flavor_maps):
            self.assertIsNotNone(me.virt_matrix_element)
            self.assertTrue(all(entry['virtual_flavor_index'] > 0
                                for entry in mapping))
            self.assertTrue(all(
                isinstance(charge, float)
                for entry in mapping for charge in entry['real_charges']))

    def test_grouped_drell_yan_default_run_card_has_hadron_beams(self):
        """The default NLO run card of grouped p p > e+ e- uses proton beams.

        With flavour grouping the Born initial state is the merged quark
        only (no gluon channel as in p p > t t~), which the beam detection
        must recognise as its physical quark flavours.
        """
        import madgraph.various.banner as banner_mod
        for grouping in (True, False):
            interface = MGCmd.MasterCmd()
            interface.options['nlo_flavor_grouping'] = True
            interface.no_notification()
            interface.exec_cmd('set apply_flavor_grouping %s' % grouping)
            interface.exec_cmd('import model loop_sm')
            interface.exec_cmd('generate p p > e+ e- [real=QCD]')
            helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
            run_card = banner_mod.RunCardNLO()
            run_card.create_default_for_process(
                banner_mod.ProcCharacteristic(), [], helas.get_processes())
            self.assertEqual((run_card['lpp1'], run_card['lpp2']), (1, 1),
                             'grouping %s' % grouping)
            self.assertEqual(run_card['maxjetflavor'], 4)

    def test_grouped_fks_extra_counterterm_flavor_map(self):
        """Grouped g/a -> q q~ configurations map every physical member to
        an independently indexed extra-counterterm matrix element.
        """
        model_path = os.path.abspath(os.path.join(
            root_path, os.pardir, 'input_files', 'LoopSMEWTest'))
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        interface.exec_cmd('import model %s' % model_path)
        interface.exec_cmd('set include_lepton_initiated_processes True')
        interface.exec_cmd('define p p a')
        interface.exec_cmd(
            'generate p p > t t~ QED^2=4 QCD^2=4 [real=QCD QED]')

        helas = fks_helas.FKSHelasMultiProcess(interface._fks_multi_proc)
        extra_entries = []
        merged_pdgs = set(interface._curr_model.get('merged_particles'))
        for me in helas.get_matrix_elements():
            extra_entries.extend(
                entry for entry in physical_rows(me.get_fks_flavor_map())
                if entry['extra_cnt_flavor_index'] > 0)
        self.assertEqual(len(extra_entries), 40)
        for entry in extra_entries:
            self.assertIsNotNone(entry['extra_cnt_pdgs'])
            self.assertTrue(all(abs(pdg) not in merged_pdgs
                                for pdg in entry['real_pdgs']))
            self.assertTrue(all(abs(pdg) not in merged_pdgs
                                for pdg in entry['extra_cnt_pdgs']))

        
