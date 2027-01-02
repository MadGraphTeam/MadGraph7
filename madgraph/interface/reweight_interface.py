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
""" Command interface for Re-Weighting """
from __future__ import division
from __future__ import absolute_import
import difflib
import logging
import copy
import math
import numbers
import os
import re
import shutil
import sys
import tempfile
import time
import subprocess
from subprocess import Popen, PIPE, STDOUT
pjoin = os.path.join

import madgraph
import madgraph.interface.extended_cmd as extended_cmd
import madgraph.interface.madgraph_interface as mg_interface
import madgraph.interface.master_interface as master_interface
import madgraph.interface.common_run_interface as common_run_interface
import madgraph.interface.madevent_interface as madevent_interface
import madgraph.iolibs.files as files
#import MadSpin.interface_madspin as madspin_interface
import madgraph.various.misc as misc
import madgraph.various.banner as banner
import madgraph.various.lhe_parser as lhe_parser
import madgraph.various.cluster as cluster
import madgraph.fks.fks_common as fks_common
import madgraph.core.diagram_generation as diagram_generation

from madgraph.various import fxfx_ewsudakov
from madgraph.various.fxfx_ewsudakov import FxFxEWSudakovMixin

import madgraph.models.import_ufo as import_ufo
import madgraph.models.check_param_card as check_param_card 
#import MadSpin.decay as madspin


logger = logging.getLogger('decay.stdout') # -> stdout
logger_stderr = logging.getLogger('decay.stderr') # ->stderr
cmd_logger = logging.getLogger('cmdprint2') # -> print

# global to check which f2py module have been already loaded. (to avoid border effect)
dir_to_f2py_free_mod = {}
nb_f2py_module = 0 # each time the process/model is changed this number is modified to 
               # forced the python module to re-create an executable
# names (output directory name + suffix, e.g. rw_me, rw_me_r2) under which a
# reweighting f2py module and its shared library were imported in this python
# process. Nothing loaded can be unloaded: the dynamic loader resolves a
# library by its install name/SONAME to the one already loaded, whichever
# directory it comes from (e.g. the rw_me of a previous reweighting in the same
# session, or of another sample). A new build must therefore use a name that is
# not in here (see get_f2py_suffix), or it gets the previous matrix elements.
loaded_f2py_names = set()

#lhapdf = None


class SoftEikonalUnavailable(Exception):
    """The eikonal sum of the colour-linked Borns of a soft counterterm cannot
    be computed (see ReweightInterface.calculate_matrix_element)."""


class AmbiguousMatrixElements(lhe_parser.AmbiguousDecays):
    """An event that several matrix elements can evaluate, with different
    values. decays: whether they have decaying particles"""

    def __init__(self, event, decays=True):
        super().__init__(str(event))
        self.number = getattr(event, 'ievent', 0)
        self.decays = decays

    def __str__(self):
        text = ("two different matrix-element have the same initial/final "
                "state. Leading to an ambiguity: ")
        if self.decays:
            text += ("the lines of the decaying particles do not tell which "
                     "one gives this event. If your events are ALWAYS written "
                     "in the correct-order (look at the numbering in the "
                     "Feynman Diagram). Then you can add inside your "
                     "reweight_card the line 'change keep_ordering True'. ")
        else:
            text += ("nothing in the event tells which one gives it (for "
                     "polarised particles the helicities do, unless the "
                     "reweight_card has 'change helicity False'). ")
        if self.number > 0:
            text += ("If the process numbers of the events (@%d for this one) "
                     "are the ones of the matrix elements, add the line "
                     "'change use_eventid True'." % self.number)
        else:
            text += ("The events have no process number: reweight a sample of "
                     "each process alone.")
        return '%s\n%s' % (text, self.args[0])


def first_add_process_to_generate(commands):
    """Turn the first 'add process' of the command sequence into 'generate'.

    A command may start with definitions ('define pert_QCD = ...; add process
    ...'), so the first occurrence is searched inside each command, as for a
    single concatenated command line.
    """
    commands = list(commands)
    for idx, cmd in enumerate(commands):
        if 'add process' in cmd:
            commands[idx] = cmd.replace('add process', 'generate', 1)
            break
    return commands


# The "change <option>" lines of a reweight card that ReweightInterface.do_change
# understands, and those DensityInterface adds (its do_change_<option>
# methods). The reweighting-backend selector (madgraph/various/
# reweight_backend.py) uses them to tell which lines need this (the classic)
# backend.
REWEIGHT_CHANGE_OPTIONS = frozenset([
    'backend', 'model', 'process', 'keep_ordering', 'use_eventid',
    'allow_missing_finalstate', 'boost', 'virtual_path', 'tree_path',
    'output', 'helicity', 'mode', 'rwgt_dir', 'systematics', 'soft_threshold',
    'multicore', 'identical_particle_in_prod_and_decay', 'include_sudakov',
    'sudakov_xi', 'sudakov_density_prescription', 'sudakov_density_keep_initial'])
DENSITY_CHANGE_OPTIONS = frozenset([
    'helicity_direction', 'boost_choice', 'order_helicities',
    'symmetrise_initial_state', 'axis_referential', 'matrix_normalisation',
    'particle_in_density_matrix'])
# "change" options of the shared reweight-card vocabulary that only MadtRex
# (MG7 outputs) understands; an error here rather than a discarded line.
MADTREX_ONLY_CHANGE_OPTIONS = frozenset([
    'fptype', 'verbose', 'max_batch', 'max_deferred_iterations', 'streaming',
    'stream_batch_size', 'nb_core', 'min_batch', 'alpha_s_power',
    'scale_variation_output'])


class ReweightInterface(FxFxEWSudakovMixin, extended_cmd.Cmd):
    """Basic interface for reweighting operation"""

    # {(Pdir, tag of id_to_path): [(order, helicities)]} of the tags that
    # several matrix elements have, see load_module
    shared_tags = {}
    warned_no_decay = False # see choose_matrix_elements
    # True if rwgt_mode is the default of the event file, not the one of the
    # card: a rwgt_dir can be used for several event files, and keeps its own
    # mode (see save_to_pickle)
    rwgt_mode_from_sample = False
    rwgt_dir_mode = ''

    prompt = 'Reweight>'
    debug_output = 'Reweight_debug'
    sa_class = 'standalone_rw'
    nb_rw=0
    
    @misc.mute_logger()
    def __init__(self, event_path=None, allow_madspin=False, mother=None, *completekey, **stdin):
        """initialize the interface with potentially an event_path"""
        
        
        self.me_dir = os.getcwd()
        if not event_path:
            cmd_logger.info('************************************************************')
            cmd_logger.info('*                                                          *')
            cmd_logger.info('*               Welcome to Reweight Module                 *')
            cmd_logger.info('*                                                          *')
            cmd_logger.info('************************************************************')
        extended_cmd.Cmd.__init__(self, *completekey, **stdin)
        
        self.model = None
        self.has_standalone_dir = False
        self.mother= mother # calling interface
        self.multicore=False
        
        self.options = {'curr_dir': os.path.realpath(os.getcwd()),
                        'rwgt_name':None,
                        "allow_missing_finalstate":False,
                        "identical_particle_in_prod_and_decay": "average"}

        self.events_file = None
        self.processes = {}
        self.f2pylib = {}
        self.second_model = None
        self.second_process = None
        self.nb_library = 1
        self.dedicated_path = {}
        self.soft_threshold = None
        self.systematics = False # allow to run systematics in ouput2.0 mode
        self.boost_event = False
        self.mg5cmd = master_interface.MasterCmd()
        # the reweighting runs in the gauge of the sample: the one of its
        # proc_card ('set gauge FD' when it was chosen automatically at
        # generation time), never a new automatic choice
        self.mg5cmd.options['auto_gauge'] = False
        if mother:
            self.mg5cmd.options.update(mother.options)
        self.seed = None
        self.output_type = "default"
        self.helicity_reweighting = True
        self.rwgt_mode = '' # can be LO, NLO, NLO_tree, '' is default 
        self.has_nlo = False
        self.amcatnlo_sample = False # events from aMC@NLO (widths, see get_amcatnlo_param_card)
        self.rwgt_dir = None
        self.exitted = False # Flag to know if do_quit was already called.
        self.keep_ordering = False
        self.use_eventid = False
        self.inc_sudakov = False
        # 'sudakov_xi' card values (ickkw=3 only): clustering threshold xi*M_W^2
        # on |s_ij|, with xi >= 1; one set of Sudakov variants per xi.
        # None -> [mW2_cluster_scale] (1.5).
        self.sudakov_xi_scan = None
        self._sudakov_xi_list = None      # xi values of the output weight layout
        self._current_xi_idx = 0          # index of the xi being evaluated
        self.event_path = event_path
        self.path2prefix = {} # store the f2pyprefix associated to a library
        # output directory name (rw_me, rw_mevirt, ...) -> suffix of the names
        # its f2py modules and library were built with ('' = default names)
        self.f2py_suffix = {}
        # id_to_path-style tag -> folded crossed subprocesses reachable through
        # a base matrix element (see build_cross_resolve); empty when crossing
        # folded nothing.
        self.cross_resolve = {}
        self.cross_resolve_second = {}
        self.served_flavors = {} # cache of serves_flavors
        self.scale2_is_rooted = set() # loop libraries expecting mu^4 (see load_module)
        self.fxfx_clustered_final_states = set()
        self.fxfx_clustered_decay_processes = set()
        self._fxfx_cluster_catalog_ready = False
        self.fxfx_catalogue_source = None
        self.density_decay_dirname = 'rw_me_density_decay'
        self.density_decay_id_to_path = {}
        self.density_decay_f2pylib = {}

        self.beampol = None # (pol1, pol2) of the events' beams (see get_beampol)
        self.beampol_legs = None # per incoming leg: is it polarised
        self._beampol_set = {} # id(module) -> value its /to_beampol/ holds
        self._spin_cache = {}
        self._pickled_spins = {} # pdg -> spin, from rwgt.pkl (see save_to_pickle)
        # dictionary to fortran evaluator
        self.calculator = {}
        self.calculator_nbcall = {}

        #all the cross-section for convenience
        self.all_cross_section = {}

        #If we are using the DensityInterface
        self.flag_density_matrix = False

        # Last: if do_import raises, __del__ -> do_quit still uses the attributes above.
        if event_path:
            logger.info("Extracting the banner ...")
            self.do_import(event_path, allow_madspin=allow_madspin)

    @staticmethod
    def is_lo_sample(path):
        """True if the events of an aMC@NLO process directory were generated at
        LO (launch aMC@LO): all their contributions are of type 2 (Born). The
        NLO reweighting puts the change of the virtual on those, which an LO
        sample does not have. An NLO sample has the other types from its first
        events on: only an LO file is read to its end."""

        events = lhe_parser.EventFile(path)
        events.parsing = False
        born = False
        try:
            for event in events:
                text = ''.join(event)
                start, stop = text.find('<mgrwgt>'), text.find('</mgrwgt>')
                if start == -1 or stop == -1:
                    continue
                text = lhe_parser._fortran_reals(text[start + 8:stop])
                for line in text.split('\n'):
                    # the other lines are the momenta (4 numbers)
                    if len(line.split()) > 16:
                        contribution = lhe_parser.OneNLOWeight(line).type
                        # 20 and above: EW Sudakov, on LO events as well
                        if contribution != 2 and contribution < 20:
                            return False
                        born = True
        finally:
            events.close()
        return born

    def do_import(self, inputfile, allow_madspin=False):
        """import the event file"""

        args = self.split_arg(inputfile)
        if not args:
            return self.InvalidCmd, 'import requires arguments'
        
        # change directory where to write the output
        self.options['curr_dir'] = os.path.realpath(os.path.dirname(inputfile))
        if os.path.basename(os.path.dirname(os.path.dirname(inputfile))) == 'Events':
            self.options['curr_dir'] = pjoin(self.options['curr_dir'], 
                                                    os.path.pardir, os.pardir)
            
        
        if not os.path.exists(inputfile):
            if inputfile.endswith('.gz'):
                if not os.path.exists(inputfile[:-3]):
                    raise self.InvalidCmd('No such file or directory : %s' % inputfile)
                else: 
                    inputfile = inputfile[:-3]
            elif os.path.exists(inputfile + '.gz'):
                inputfile = inputfile + '.gz'
            else: 
                raise self.InvalidCmd('No such file or directory : %s' % inputfile)
        
        if inputfile.endswith('.gz'):
            misc.gunzip(inputfile)
            inputfile = inputfile[:-3]

        # Read the banner of the inputfile
        self.lhe_input = lhe_parser.EventFile(os.path.realpath(inputfile))
        if not self.lhe_input.banner:
            value = self.ask("What is the path to banner", 0, [0], "please enter a path", timeout=0)
            self.lhe_input.banner = open(value).read()
        self.banner = self.lhe_input.get_banner()
        if self.banner.proc_card_in_one_gauge():
            # a sample whose processes are in two gauges: the processes are
            # generated again with the automatic choice, and the one library
            # of the reweighting gets one gauge (single_gauge_for_output: FD
            # when every process can be, else unitary)
            self.mg5cmd.options['auto_gauge'] = True
        
        #get original cross-section/error
        if 'init' not in self.banner:
            self.orig_cross = (0,0)
            #raise self.InvalidCmd('Event file does not contain init information')
        else:
            for line in self.banner['init'].split('\n'):
                    split = line.split()
                    if len(split) == 4:
                        cross, error = float(split[0]), float(split[1])
            self.orig_cross = (cross, error)
        
        
        
        # Check the validity of the banner:
        if 'slha' not in self.banner:
            self.events_file = None
            raise self.InvalidCmd('Event file does not contain model information')
        elif 'mg5proccard' not in self.banner:
            self.events_file = None
            raise self.InvalidCmd('Event file does not contain generation information')

        if 'madspin' in self.banner and not allow_madspin:
            raise self.InvalidCmd('Reweight should be done before running MadSpin')
        
                
        # load information
        process = self.banner.get_detail('proc_card', 'generate')
        if '[' in process and isinstance(self.banner.get('run_card'), banner.RunCardNLO):
            # aMC@NLO sample: its matrix elements had the widths of the
            # external particles set to zero (see get_amcatnlo_param_card)
            self.amcatnlo_sample = True
            if not self.banner.get_detail('run_card', 'store_rwgt_info'):
                logger.warning("The information to perform a proper NLO reweighting is not present in the event file.")
                logger.warning("       We will perform a LO reweighting instead. This does not guarantee NLO precision.")
                self.rwgt_mode = 'LO'
            elif self.is_lo_sample(self.lhe_input.name):
                logger.info('Events generated at LO (Born contributions only): '
                            'LO reweighting by default.')
                self.rwgt_mode = 'LO'

            if self.mother and 'OLP' in self.mother.options:
                if self.mother.options['OLP'].lower() != 'madloop':
                    logger.warning("Accurate NLO mode only works for OLP=MadLoop not for OLP=%s. An approximate (LO) reweighting will be performed instead")
                    self.rwgt_mode = 'LO'
            
            if self.mother and 'lhapdf' in self.mother.options and not self.mother.options['lhapdf']:
                logger.warning('NLO accurate reweighting requires lhapdf to be installed. Pass in approximate LO mode.')
                self.rwgt_mode = 'LO'
        else:
            self.rwgt_mode = 'LO'
        self.rwgt_mode_from_sample = bool(self.rwgt_mode)

        if not process:
            msg = 'Invalid proc_card information in the file (no generate line):\n %s' % self.banner['mg5proccard']
            raise Exception(msg)
        process, option = mg_interface.MadGraphCmd.split_process_line(process)
        self.proc_option = option
        self.is_decay = len(process.split('>',1)[0].split()) == 1 
        
        logger.info("process: %s" % process)
        logger.info("options: %s" % option)

    @staticmethod
    def get_LO_definition_from_NLO(proc, model, real_only=False, ewsudakov=False):
        """return the LO definitions of the process corresponding to the born/real"""
        
        # split the line definition with the part before and after the NLO tag
        process, order, final = re.split(r'\[\s*(.*)\s*\]', proc)
        if process.strip().startswith(('generate', 'add process')):
            process = process.replace('generate', '')
            process = process.replace('add process','')
        
        # add the part without any additional jet.
        commandline="add process %s %s --no_warning=duplicate;" % (process, final)
        if not order:
            #NO NLO tag => nothing to do actually return input
            return proc
        elif not order.startswith(('virt','LOonly','noborn')):
            # OK this a standard NLO process            
            if real_only:
                commandline= '' 
            
            if '=' in order:
                # get the type NLO QCD/QED/...
                order = order.split('=',1)[1].strip()

            # define the list of particles that are needed for the radiation
            pert = fks_common.find_pert_particles_interactions(model,
                                        pert_order = order)['soft_particles']
            for pdg in pert[:]:
                if pdg in model.merged_particles:
                    pert.remove(pdg)
                    pert += model.merged_particles[pdg]
                elif -pdg in model.merged_particles:
                    pert.remove(pdg)
                    pert += [-i for i in model.merged_particles[-pdg]]
            pert.sort()                     
            commandline += "define pert_%s = %s;" % (order.replace(' ',''), ' '.join(map(str,pert)) )
            
            # check if we have to increase by one the born order
            
            if '%s=' % order in process or '%s<=' % order in process:
                result=re.split(' ',process)
                process=''
                for r in result:
                    if '%s=' % order in r:
                        ior=re.split('=',r)
                        r='QCD=%i' % (int(ior[1])+1)
                    elif '%s<=' % order in r:
                        ior=re.split('=',r)
                        r='QCD<=%i' % (int(ior[1])+1)
                    process=process+r+' '
            #handle special tag $ | / @
            result = re.split(r'([/$@]|\w+(?:^2)?(?:=|<=|>)+\w+)', process, 1)                    
            if len(result) ==3:
                process, split, rest = result
                commandline+="add process %s pert_%s %s%s %s --no_warning=duplicate;" % (process, order.replace(' ','') ,split, rest, final)
            else:
                commandline +='add process %s pert_%s %s --no_warning=duplicate;' % (process,order.replace(' ',''), final)
            if ewsudakov:
                # EW sudakov reweight
                # this is a NLO-type generation, so [LOonly=QCD] must be added, together
                # with the proper flag for the EW sudakov.
                # Also, --no_warning=duplicate can be removed
                commandline = commandline.replace("--no_warning=duplicate", "[LOonly=QCD] --ewsudakov")
        elif order.startswith(('noborn')):
            # pass in sqrvirt=
            return "add process %s [%s] %s;" % (process, order.replace('noborn', 'sqrvirt'), final)
        elif order.startswith('LOonly'):
            #remove [LOonly] flag
            return "add process %s %s;" % (process, final)
        else:
            #just return the input. since this Madloop.
            if order:
                return "add process %s [%s] %s ;" % (process, order,final)
            else:
                return "add process %s %s ;" % (process, final)
        return commandline


    def born_multiplicities(self, processes):
        """The numbers of external legs of the Borns of the NLO ([...])
        definitions among `processes`: the matrix elements of the tree
        library that get the colour-linked Borns (--color_links)."""
        out = set()
        for proc in processes:
            if '[' not in proc:
                continue
            born = proc.split('[', 1)[0]
            for keyword in ('generate', 'add process'):
                if born.strip().startswith(keyword):
                    born = born.strip()[len(keyword):]
            try:
                out.add(len(self.mg5cmd.extract_process(born).get('legs')))
            except Exception as error:
                logger.debug('no Born multiplicity for %s: %s', proc, error)
        return out

    def check_events(self):
        """Check some basic property of the events file"""
        
        sum_of_weight = 0
        sum_of_abs_weight = 0
        negative_event = 0
        positive_event = 0
        
        bannerfile = banner.Banner(self.lhe_input.banner)
        start = time.time()
        for event_nb,event in enumerate(self.lhe_input):
            #control logger
            if (event_nb % max(int(10**int(math.log10(float(event_nb)+1))),10)==0): 
                    running_time = misc.format_timer(time.time()-start)
                    logger.info('Event nb %s %s' % (event_nb, running_time))
            if (event_nb==10001): logger.info('reducing number of print status. Next status update in 10000 events')

            try:
                event.check() #check 4 momenta/...
            except Exception as error:
                print(event)
                raise error
            
            # check that event does not have more energy than the beam
            if event[1].status == -1:
                if event[0].E > bannerfile.get('run_card', 'ebeam1'):
                    print(event)
                    raise Exception("Event %s has more energy than the beam" % event_nb)
                if event[1].E > bannerfile.get('run_card', 'ebeam2'):
                    print(event)
                    raise Exception("Event %s has more energy than the beam" % event_nb)

            sum_of_weight += event.wgt
            sum_of_abs_weight += abs(event.wgt)
            if event.wgt < 0 :
                negative_event +=1
            else:
                positive_event +=1
        
        logger.info("total cross-section: %s" % sum_of_weight)
        logger.info("total abs cross-section: %s" % sum_of_abs_weight) 
        logger.info("fraction of negative event %s", negative_event/(negative_event+positive_event))      
        logger.info("total number of events %s", (negative_event+positive_event))
        logger.info("negative event %s", negative_event)
        
        
        
        
    @extended_cmd.debug()
    def complete_import(self, text, line, begidx, endidx):
        "Complete the import command"
        
        args=self.split_arg(line[0:begidx])
        
        if len(args) == 1:
            base_dir = '.'
        else:
            base_dir = args[1]
        
        return self.path_completion(text, base_dir)
        
        # Directory continuation
        if os.path.sep in args[-1] + text:
            return self.path_completion(text,
                                    pjoin(*[a for a in args if \
                                                    a.endswith(os.path.sep)]))

    def help_change(self):
        """help for change command"""

        print("change backend classic|auto: the reweighting program (MadtRex, the other")
        print("               backend, needs an MG7 output)")
        print("change model X :use model X for the reweighting")
        print("change process p p > e+ e-: use a new process for the reweighting")
        print("change process p p > mu+ mu- --add : add one new process to existing ones")
        print("change output [default|2.0|unweight]:")
        print("               default: add weight(s) to the current file")
        print("change sudakov_xi XI [XI ...]: FxFx clustering factors, each finite and >= 1")

    def do_change(self, line):
        """allow to define a second model/processes"""
        
        global nb_f2py_module
        
        args = self.split_arg(line)
        if len(args)<2 and args[:1] != ['sudakov_xi']:
            logger.critical("not enough argument (need at least two). Discard line")
        if args[0] in MADTREX_ONLY_CHANGE_OPTIONS or \
                (args[0] == 'mode' and len(args) > 1 and args[1].lower() == 'pdf'):
            raise self.InvalidCmd(
                "'change %s' is MadtRex only: MadtRex reweights MG7 outputs "
                "(change backend madtrex)" % ' '.join(args))
        if args[0] not in REWEIGHT_CHANGE_OPTIONS:
            logger.critical("unknown option! %s.  Discard line." % args[0])
        elif args[0] == "backend":
            # which backend reads the card (madgraph/various/reweight_backend.py)
            if len(args) < 2 or args[1].lower() not in ('classic', 'auto', 'madtrex'):
                raise self.InvalidCmd(
                    "change backend: expected classic, madtrex or auto")
            if args[1].lower() == 'madtrex':
                raise self.InvalidCmd(
                    "the reweight card asks for MadtRex ('change backend madtrex'): "
                    "MadtRex needs an MG7 output; use 'change backend classic' or auto")
        elif args[0] == "model":
            nb_f2py_module += 1 # tag to force the f2py to reload
            self.second_model = " ".join(args[1:])
            if self.has_standalone_dir:
                self.terminate_fortran_executables()
                self.has_standalone_dir = False
        elif args[0] in ["keep_ordering", "use_eventid"]:
            setattr(self, args[0], banner.ConfigFile.format_variable(args[1], bool, args[0]))
        elif args[0] == "allow_missing_finalstate":
            self.options["allow_missing_finalstate"] = banner.ConfigFile.format_variable(args[1], bool, "allow_missing_finalstate")
        elif args[0] == "process":
            nb_f2py_module += 1
            if self.has_standalone_dir:
                self.terminate_fortran_executables()
                self.has_standalone_dir = False
            if args[-1] == "--add":
                self.second_process.append(" ".join(args[1:-1]))
            else:
                self.second_process = [" ".join(args[1:])]
        elif args[0] == "boost":
            self.boost_event = eval(' '.join(args[1:]))
        elif args[0] in ['virtual_path', 'tree_path']:
            self.dedicated_path[args[0]] = os.path.abspath(args[1])
        elif args[0] == "output":
            if args[1] in ['default', '2.0', 'unweight']:
                self.output_type = args[1]
        elif args[0] == "helicity":
            self.helicity_reweighting = banner.ConfigFile.format_variable(args[1], bool, "helicity")
        elif args[0] == "mode":
            if args[1] != 'LO':
                if 'OLP' in self.mother.options and self.mother.options['OLP'].lower() != 'madloop':
                    logger.warning("Only LO reweighting is allowed for OLP!=MadLoop. Keeping the mode to LO.")
                    self.rwgt_mode = 'LO'
                elif not self.banner.get_detail('run_card','store_rwgt_info', default=False):
                    logger.warning("Missing information for NLO type of reweighting. Keeping the mode to LO.")
                    self.rwgt_mode = 'LO'
                elif 'lhapdf' in self.mother.options and not self.mother.options['lhapdf']:
                    logger.warning('NLO accurate reweighting requires lhapdf to be installed. Pass in approximate LO mode.')
                    self.rwgt_mode = 'LO'
                else:
                    self.rwgt_mode = args[1]
                    self.rwgt_mode_from_sample = False
            else:
                self.rwgt_mode = args[1]
                self.rwgt_mode_from_sample = False
        elif args[0] == "rwgt_dir":
            self.rwgt_dir = args[1]
            if not os.path.exists(self.rwgt_dir):
                os.mkdir(self.rwgt_dir)
            self.rwgt_dir = os.path.abspath(self.rwgt_dir)
        elif args[0] == 'systematics':
            if self.output_type == 'default' and args[1].lower() not in ['none', 'off']:
                logger.warning('systematics can only be computed for non default output type. pass to output mode \'2.0\'')
                self.output_type = '2.0'
            if len(args) == 2:
                try:
                    self.systematics = banner.ConfigFile.format_variable(args[1], bool)
                except Exception as error:
                    self.systematics = args[1:]
            else:
                self.systematics = args[1:]
        elif args[0] == 'soft_threshold':
            self.soft_threshold = banner.ConfigFile.format_variable(args[1], float, 'soft_threshold')
        elif args[0] == 'multicore':
            pass 
            # this line is meant to be parsed by common_run_interface and change the way this class is called.
            #It has no direct impact on this class.
        elif args[0] == "identical_particle_in_prod_and_decay":
            if args[1].lower() not in ['average', 'max', 'crash']:
                raise Exception("option identical_particle_in_prod_and_decay can only be one of the following ['average', 'max', 'crash']")
            self.options[args[0]] = args[1].lower()
        elif args[0] == 'include_sudakov':
            if args[1] == 'True':
                self.inc_sudakov = True
                self.rwgt_mode = 'LO'
                self.rwgt_mode_from_sample = False
        elif args[0] == 'sudakov_density_prescription':
            if len(args) != 2 or args[1] not in fxfx_ewsudakov.DENSITY_PRESCRIPTIONS:
                raise self.InvalidCmd('sudakov_density_prescription must be %s' %
                                      ' or '.join(fxfx_ewsudakov.DENSITY_PRESCRIPTIONS))
            self.sudakov_density_prescription = args[1]
        elif args[0] == 'sudakov_density_keep_initial':
            if len(args) != 2:
                raise self.InvalidCmd('sudakov_density_keep_initial must be True or False')
            self.sudakov_density_keep_initial = banner.ConfigFile.format_variable(
                args[1], bool, args[0])
        elif args[0] == 'sudakov_xi':
            try:
                xi_values = fxfx_ewsudakov.validate_sudakov_xi(args[1:])
            except ValueError as error:
                raise self.InvalidCmd(str(error)) from error
            self.sudakov_xi_scan = xi_values
        
            
    def check_launch(self, args):
        """check the validity of the launch command"""
        
        if not self.lhe_input:
            if isinstance(self.lhe_input, lhe_parser.EventFile):
                self.lhe_input = lhe_parser.EventFile(self.lhe_input.name)
            else:
                raise self.InvalidCmd("No events files defined.")
            
        opts = {'rwgt_name':None, 'rwgt_info':None}
        if any(a.startswith('--') for a in args):
            for a in args[:]:
                if a.startswith('--') and '=' in a:
                    key,value = a[2:].split('=')
                    opts[key] = value .replace("'","") .replace('"','')

        return opts

    def help_launch(self):
        """help for the launch command"""
        
        logger.info('''Add to the loaded events a weight associated to a 
        new param_card (to be define). The weight returned is the ratio of the 
        square matrix element by the squared matrix element of production.
        All scale are kept fix for this re-weighting.''')


    def get_weight_names(self):
        """ return the various name for the computed weights """
        
        if self.rwgt_mode == 'LO':
            return ['']
        elif self.rwgt_mode == 'NLO':
            return ['_nlo']
        elif self.rwgt_mode == 'LO+NLO':
            return ['_lo', '_nlo']
        elif self.rwgt_mode == 'NLO_tree':
            return ['_tree']        
        elif not self.rwgt_mode and self.has_nlo :
            return ['_nlo']
        else:
            return ['']

    @misc.mute_logger()
    def do_launch(self, line):
        """end of the configuration launched the code"""
        args = self.split_arg(line)
        opts = self.check_launch(args)
        mgcmd = self.mg5cmd
        if opts['rwgt_name']:
            self.options['rwgt_name'] = opts['rwgt_name']
        if opts['rwgt_info']:
            self.options['rwgt_info'] = opts['rwgt_info']
        model_line = self.banner.get('proc_card', 'full_model_line')

        # combine_ij (event clustering) needs the model.
        if self.inc_sudakov:
            model = self.banner.get('proc_card', 'model')
            self.load_model(model, True, False)

        self._ensure_fxfx_cluster_catalogue()
        if self.inc_sudakov:
            self._collect_sudakov_weight_sources()
            self.check_sudakov_param_card()

        if not self.has_standalone_dir:
            out = self.setup_f2py_interface()
            # Loading cached settings can clear the explicitly requested name.
            if opts['rwgt_name']:
                self.options['rwgt_name'] = opts['rwgt_name']
            if out:
                return

        # get the mode of reweighting #LO/NLO/NLO_tree/...
        type_rwgt = self.get_weight_names() 

        if self.rwgt_dir:
            path_me =self.rwgt_dir
        else:
            path_me = self.me_dir 
        
        if self.inc_sudakov:
            type_rwgt = self._prepare_sudakov_weight_ids()

        # get iterator over param_card and the name associated to the current reweighting.
        param_card_iterator, tag_name = self.handle_param_card(model_line, args, type_rwgt)

        return self.launch_actual_reweighting(param_card_iterator, 
                                              tag_name,
                                              type_rwgt,
                                              path_me)



    def launch_actual_reweighting(self, param_card_iterator, 
                                              tag_name,
                                              type_rwgt,
                                              path_me):
       
        if self.inc_sudakov:
            tag_name = ''
            import importlib
            import numpy as np
            rwgt_dir_possibility =   ['rw_me','rw_me_%s' % self.nb_library,'rw_mevirt','rw_mevirt_%s' % self.nb_library]
            for onedir in rwgt_dir_possibility:
                if not os.path.exists(pjoin(path_me,onedir)):
                    continue 

                sys.path.insert(0, path_me)
                sud_mod = importlib.import_module('%s.bin.internal.ewsud_pydispatcher' % onedir)
            logger.info('EW Sudakov reweight module imported')
            self._validate_fxfx_sudakov_catalogue(sud_mod)

        if not type_rwgt:
            type_rwgt = self._prepare_sudakov_weight_ids() if self.inc_sudakov else ['2001']

        if self.second_model or self.second_process or self.dedicated_path:
            rw_dir = pjoin(path_me, 'rw_me_%s' % self.nb_library)
        else:
            rw_dir = pjoin(path_me, 'rw_me')

         
        start = time.time()
        # initialize the collector for the various re-weighting
        cross, ratio, ratio_square,error = {},{},{}, {}
        for name in type_rwgt + ['orig']:
            cross[name], error[name] = 0.,0.
            ratio[name],ratio_square[name] = 0., 0.# to compute the variance and associate error

        if self.output_type == "default":
            output = open( self.lhe_input.path +'rw', 'w')
            #write the banner to the output file
            self.banner.write(output, close_tag=False)
        else:
            output = {}
            if tag_name.isdigit():
                name_tag= 'rwgt_%s' % tag_name
            else:
                name_tag = tag_name
            base = os.path.dirname(self.lhe_input.name)
            for rwgttype in  type_rwgt:
                output[(name_tag,rwgttype)] = lhe_parser.EventFile(pjoin(base,'rwgt_events%s_%s.lhe.gz' %(rwgttype,tag_name)), 'w')
                #write the banner to the output file
                self.banner.write(output[(name_tag,rwgttype)], close_tag=False)

        if self.lhe_input.closed:
            self.lhe_input = lhe_parser.EventFile(self.lhe_input.name)


        self.lhe_input.seek(0)
        # FKS accounting is module-level (it would accumulate over param scans and
        # repeated launches), so reset it here. CURRENT_EVENT_ID is 1-based in the
        # event loop; 0 (catalogue prescan) is not counted.
        fxfx_ewsudakov.CURRENT_EVENT_ID = 0
        fxfx_ewsudakov.fks_reset_accounting()
        for event_nb,event in enumerate(self.lhe_input):
            fxfx_ewsudakov.CURRENT_EVENT_ID = event_nb + 1
            #control logger
            if (event_nb % max(int(10**int(math.log10(float(event_nb)+1))),10)==0):
                    running_time = misc.format_timer(time.time()-start)
                    logger.info('Event nb %s %s' % (event_nb, running_time))
            if (event_nb==10001): logger.info('reducing number of print status. Next status update in 10000 events')
            if (event_nb==100001): logger.info('reducing number of print status. Next status update in 100000 events')

            if self.inc_sudakov:
                weight = self.calculate_weight(event, sud_mod)
            else:
                weight = self.calculate_weight(event)

            if not isinstance(weight, dict):
                weight = {'':weight}

            for name in weight:
                if name not in cross:
                    cross[name], error[name] = 0., 0.
                    ratio[name], ratio_square[name] = 0., 0.
                cross[name] += weight[name]
                ratio[name] += weight[name]/event.wgt
                ratio_square[name] += (weight[name]/event.wgt)**2

            if self.inc_sudakov:
                event.reweight_order = [key for key in event.reweight_order
                                       if key not in self._sudakov_weight_metadata]
                event.reweight_order.extend(key for key in type_rwgt if key in weight)
            else:
                for tag in type_rwgt:
                    try:
                        event.reweight_order.remove('%s%s' % (tag_name, tag))
                    except ValueError:
                        continue
                event.reweight_order += ['%s%s' % (tag_name, name) for name in type_rwgt]
            if self.output_type == "default":
                for name in weight:
                    if 'orig' in name:
                        continue          
                    event.reweight_data['%s%s' % (tag_name,name)] = weight[name]
                    #write this event with weight
                output.write(str(event))
            else:
                for i,name in enumerate(weight):
                    if 'orig' in name:
                        continue 
                    if weight[name] == 0:
                        continue
                    new_evt = lhe_parser.Event(str(event))
                    new_evt.wgt = weight[name]
                    new_evt.parse_reweight()
                    new_evt.reweight_data = {}  
                    output[(tag_name,name)].write(str(new_evt))

        # check normalisation of the events:
        if self.run_card and self.run_card.get_event_norm() in ['average','bias']:
            for key, value in cross.items():
                cross[key] = value / (event_nb+1)
                
        running_time = misc.format_timer(time.time()-start)
        logger.info('All event done  (nb_event: %s) %s' % (event_nb+1, running_time))
        self.log_soft_fallbacks()
        if self.inc_sudakov:
            # FKS-mapping/clustering summary. Events are never dropped; fallback
            # handling is set by fxfx_ewsudakov.FKS_FALLBACK_POLICY.
            for line in fxfx_ewsudakov.fks_accounting_summary().splitlines():
                logger.info(line)
        
        if self.output_type == "default":
            output.write('</LesHouchesEvents>\n')
            output.close()
        else:
            for key in output:
                output[key].write('</LesHouchesEvents>\n')
                output[key].close()
                if self.systematics and len(output) ==1:
                    try:
                        logger.info('running systematics computation')
                        import madgraph.various.systematics as syst
                        
                        if not isinstance(self.systematics, bool):
                            args = [output[key].name, output[key].name] + self.systematics
                        else:
                            args = [output[key].name, output[key].name]
                        if self.mother and self.mother.options['lhapdf']:
                            args.append('--lhapdf_config=%s' % self.mother.options['lhapdf'])
                        syst.call_systematics(args, result=open('rwg_syst_%s.result' % key[0],'w'),
                                            log=logger.info)
                    except Exception:
                        logger.error('fail to add systematics')
                        raise
        # add output information        
        if self.mother and hasattr(self.mother, 'results'):
            run_name = self.mother.run_name
            results = self.mother.results
            results.add_run(run_name, self.run_card, current=True)
            results.add_detail('nb_event', event_nb+1)
            name = type_rwgt[0]
            results.add_detail('cross', cross[name])
            event_nb +=1
            for name in type_rwgt:
                variance = ratio_square[name]/event_nb - (ratio[name]/event_nb)**2
                orig_cross, orig_error = self.orig_cross
                error[name] = math.sqrt(max(0,variance/math.sqrt(event_nb))) * orig_cross + ratio[name]/event_nb * orig_error
            results.add_detail('error', error[type_rwgt[0]])
            import madgraph.interface.madevent_interface as ME_interface

        self.lhe_input.close()
        if not self.mother:
            name, ext = self.lhe_input.name.rsplit('.',1)
            target = '%s_out.%s' % (name, ext)            
        elif self.output_type != "default" :
            target = pjoin(self.mother.me_dir, 'Events', run_name, 'events.lhe')
        else:
            target = self.lhe_input.name
        
        if self.output_type == "default":
            files.mv(output.name, target)
            logger.info('Event %s have now the additional weight' % self.lhe_input.name)
        elif self.output_type == "unweight":
            for key in output:
                #output[key].write('</LesHouchesEvents>\n')
                #output.close()
                lhe = lhe_parser.EventFile(output[key].name)
                nb_event = lhe.unweight(target)
                if self.mother and  hasattr(self.mother, 'results'):
                    results = self.mother.results
                    results.add_detail('nb_event', nb_event)
                    results.current.parton.append('lhe')
                logger.info('Event %s is now unweighted under the new theory: %s(%s)' % (lhe.name, target, nb_event))                
        else:
            if self.mother and  hasattr(self.mother, 'results'):
                results = self.mother.results
                results.current.parton.append('lhe')       
            logger.info('Eventfiles is/are now created with new central weight')
        
        if self.multicore != 'create':
            for name in cross:
                if name == 'orig':
                    continue
                logger.info('new cross-section is %s: %g pb (indicative error: %g pb)' %\
                        ('(%s)' %name if name else '',cross[name], error[name]))
            
        self.terminate_fortran_executables(new_card_only=True)
        #store result
        for name in cross:
            if name == 'orig':
                self.all_cross_section[name] = (cross[name], error[name])
            else:
                self.all_cross_section[(tag_name,name)] = (cross[name], error[name])

        # perform the scanning
        if param_card_iterator:
            if self.options['rwgt_name']:
                reweight_name = self.options['rwgt_name'].rsplit('_',1)[0] # to avoid side effect during the scan
            else:
                reweight_name = None
            for i,card in enumerate(param_card_iterator):
                if reweight_name:
                    self.options['rwgt_name'] = '%s_%s' % (reweight_name, i+1)
                self.new_param_card = card
                #card.write(pjoin(rw_dir, 'Cards', 'param_card.dat'))
                self.exec_cmd("launch --keep_card", printcmd=False, precmd=True)
        
        self.options['rwgt_name'] = None

    def setup_f2py_interface(self):
        """ ensure that all f2py interface are ready/loaded/compiled
            if this function does not return None then nothing is executed after this
            useful for some plugin
        """

        if self.rwgt_dir and os.path.exists(pjoin(self.rwgt_dir,'rw_me','rwgt.pkl')):
            self.load_from_pickle()
            if not self.rwgt_dir:
                self.me_dir = self.rwgt_dir
            self.load_module()       # load the fortran information from the f2py module
            if self.inc_sudakov:
                self.load_density_modules()
        elif self.multicore == 'wait':
            i=0
            while not os.path.exists(pjoin(self.me_dir,'rw_me','rwgt.pkl')):
                time.sleep(10+i)
                i+=5
            if not self.rwgt_dir:
                self.rwgt_dir = self.me_dir
            self.load_from_pickle(keep_name=True)
            self.load_module()
            if self.inc_sudakov:
                self.load_density_modules()
        else:
            self.create_standalone_directory()
            self.compile()
            self.load_module()
            if self.inc_sudakov:
                self.load_density_modules()
            if self.multicore == 'create':
                self.load_module()
                if not self.rwgt_dir:
                    self.rwgt_dir = self.me_dir
                self.save_to_pickle()  



    def check_sudakov_param_card(self):
        """Stop before compiling if the event card breaks the Sudakov kernels.

        Their parameter renormalisation needs YMT = MT, and otherwise stops
        the Fortran process at the first event. (ntadpole is set to 1 when the
        Sudakov library writes its param_card.inc.) A card without these
        parameters is left to the model.
        """
        if not isinstance(self.banner, dict) or 'slha' not in self.banner:
            return
        try:
            card = check_param_card.ParamCard(self.banner['slha'].splitlines())
            mt, ymt = card['mass'].get(6).value, card['yukawa'].get(6).value
        except KeyError:
            return
        if mt != ymt:
            raise self.InvalidCmd('EW Sudakov reweighting needs YMT = MT in the param card '
                                  '(MT=%s, YMT=%s)' % (mt, ymt))

    @staticmethod
    def write_card_atomically(path, text):
        """write text to path through a temporary file and a rename, so that
        a process reading path never sees it half written"""
        tmp = '%s.%d.tmp' % (path, os.getpid())
        with open(tmp, 'w') as fsock:
            fsock.write(text)
        os.replace(tmp, path)

    def handle_param_card(self, model_line, args, type_rwgt):
        

        if self.rwgt_dir:
            path_me =self.rwgt_dir
        else:
            path_me = self.me_dir 
            
        if self.second_model or self.second_process or self.dedicated_path:
            rw_dir = pjoin(path_me, 'rw_me_%s' % self.nb_library)
        else:
            rw_dir = pjoin(path_me, 'rw_me')
        if not '--keep_card' in args:
            if self.has_nlo and self.rwgt_mode != "LO":
                rwdir_virt = rw_dir.replace('rw_me', 'rw_mevirt')
            # the reweighting runs in several processes sharing rw_dir: they
            # all write this same card, atomically, so that none can read it
            # half written
            self.write_card_atomically(pjoin(rw_dir, 'Cards', 'param_card.dat'), self.banner['slha'])
            out, cmd = common_run_interface.CommonRunCmd.ask_edit_card_static(cards=['param_card.dat'],
                                ask=self.ask, pwd=rw_dir, first_cmd=self.stored_line,
                                write_file=False, return_instance=True
                                )
            self.stored_line = None
            card = cmd.param_card
            new_card = card.write()
        elif self.new_param_card:
            new_card = self.new_param_card.write()
        else:
            new_card = open(pjoin(rw_dir, 'Cards', 'param_card.dat')).read()
        
        # check for potential scan in the new card 
        pattern_scan = re.compile(r'''^(decay)?[\s\d]*scan''', re.I+re.M) 
        param_card_iterator = []
        if pattern_scan.search(new_card):
            import madgraph.interface.extended_cmd as extended_cmd
            try:
                import internal.extended_cmd as extended_internal
                Shell_internal = extended_internal.CmdShell
            except:
                Shell_internal = None
            if not isinstance(self.mother, (extended_cmd.CmdShell, Shell_internal)): 
                raise Exception("scan are not allowed on the Web")
            # at least one scan parameter found. create an iterator to go through the cards
            main_card = check_param_card.ParamCardIterator(new_card)
            if self.options['rwgt_name']:
                self.options['rwgt_name'] = '%s_0' % self.options['rwgt_name']

            param_card_iterator = main_card
            first_card = param_card_iterator.next(autostart=True)
            new_card = first_card.write()
            self.new_param_card = first_card
            #first_card.write(pjoin(rw_dir, 'Cards', 'param_card.dat'))  

        # check if "Auto" is present for a width parameter)
        if 'block' not in new_card.lower():
            raise Exception(str(new_card))
        tmp_card = new_card.lower().split('block',1)[1]
        if "auto" in tmp_card: 
            # the widths are computed in place: on a card of this process
            # only, the other reweighting processes share rw_dir
            path = pjoin(rw_dir, 'Cards', 'param_card_%d.dat' % os.getpid())
            with open(path, 'w') as fsock:
                fsock.write(first_card.write() if param_card_iterator else new_card)
            try:
                self.mother.check_param_card(path)
                new_card = open(path).read()
            finally:
                os.remove(path)

        # Find new tag in the banner and add information if needed
        if self.inc_sudakov:
            header_rwgt_other = self.banner['initrwgt'] if 'initrwgt' in self.banner else ''
            mg_rwgt_info = []
            rewgtid = 1
        elif 'initrwgt' in self.banner and self.output_type == 'default':
            if 'name=\'mg_reweighting\'' in self.banner['initrwgt']:
                blockpat = re.compile(r'''<weightgroup name=\'mg_reweighting\'\s*weight_name_strategy=\'includeIdInWeightName\'>(?P<text>.*?)</weightgroup>''', re.I+re.M+re.S)
                before, content, after = blockpat.split(self.banner['initrwgt'])
                header_rwgt_other = before + after
                pattern = re.compile('<weight id=\'(?:rwgt_(?P<id>\\d+)|(?P<id2>[_\\w\\-\\.]+))(?P<rwgttype>\\s*|_\\w+)\'>(?P<info>.*?)</weight>', re.S+re.I+re.M)
                mg_rwgt_info = pattern.findall(content)
                maxid = 0
                for k,(i, fulltag, nlotype, diff) in enumerate(mg_rwgt_info):
                    if i:
                        if int(i) > maxid:
                            maxid = int(i)
                        mg_rwgt_info[k] = (i, nlotype, diff) # remove the pointless fulltag tag
                    else:
                        mg_rwgt_info[k] = (fulltag, nlotype, diff) # remove the pointless id tag
                        
                maxid += 1
                rewgtid = maxid
                if self.options['rwgt_name']:
                    #ensure that the entry is not already define if so overwrites it
                    for (i, nlotype, diff) in mg_rwgt_info[:]:
                        for flag in type_rwgt:
                            if 'rwgt_%s' % i == '%s%s' %(self.options['rwgt_name'],flag) or \
                                i == '%s%s' % (self.options['rwgt_name'], flag):
                                    logger.warning("tag %s%s already defines, will replace it", self.options['rwgt_name'],flag)
                                    mg_rwgt_info.remove((i, nlotype, diff))
                                                
            else:
                header_rwgt_other = self.banner['initrwgt'] 
                mg_rwgt_info = []
                rewgtid = 1
        else:
            self.banner['initrwgt']  = ''
            header_rwgt_other = ''
            mg_rwgt_info = []
            rewgtid = 1

        # add the reweighting in the banner information:
        #starts by computing the difference in the cards.
        s_orig = self.banner['slha']
        self.orig_param_card_text = s_orig
        s_new = new_card
        if self.flag_density_matrix: #for the density mode we don't use rw_me/Cards/param_card.dat
            self.new_param_card = check_param_card.ParamCard(s_orig.splitlines())
        else:
            self.new_param_card = check_param_card.ParamCard(s_new.splitlines())
        #define tag for the run
        if self.options['rwgt_name']:
            tag = self.options['rwgt_name']
        else:
            tag = str(rewgtid)

        if 'rwgt_info' in self.options and self.options['rwgt_info']:
            card_diff = self.options['rwgt_info']
            for name in type_rwgt:
                mg_rwgt_info.append((tag, name, self.options['rwgt_info']))
        elif not self.second_model and not self.dedicated_path:
            old_param = check_param_card.ParamCard(s_orig.splitlines())
            new_param =  self.new_param_card
            card_diff = old_param.create_diff(new_param)
            if card_diff == '' and not self.second_process and not self.flag_density_matrix: #if we are in the density mode, the param_card are not modified, warning useless
                    logger.warning(' REWEIGHTING: original card and new card are identical.')
            try:
                if old_param['sminputs'].get(3)- new_param['sminputs'].get(3) > 1e-3 * new_param['sminputs'].get(3):
                    logger.warning("We found different value of alpha_s. Note that the value of alpha_s used is the one associate with the event and not the one from the cards.")
            except Exception as error:
                logger.debug("error in check of alphas: %s" % str(error))
                pass #this is a security                
            if not self.second_process:
                for name in type_rwgt:
                    mg_rwgt_info.append((tag, name, card_diff))
            else:
                str_proc = "\n change process  ".join([""]+self.second_process)
                for name in type_rwgt:
                    mg_rwgt_info.append((tag, name, str_proc + '\n'+ card_diff))
        else:
            if self.second_model:
                str_info = "change model %s" % self.second_model
            else:
                str_info =''
            if self.second_process:
                str_info += "\n change process  ".join([""]+self.second_process)
            if self.dedicated_path:
                for k,v in self.dedicated_path.items():
                    str_info += "\n change %s %s" % (k,v)
            card_diff = str_info
            str_info += '\n' + s_new
            for name in type_rwgt:
                mg_rwgt_info.append((tag, name, str_info))

        if self.inc_sudakov:
            self.banner['initrwgt'] = self._sudakov_weight_header()
        else:
            # re-create the banner.
            self.banner['initrwgt'] = header_rwgt_other
            if self.output_type == 'default':
                self.banner['initrwgt'] += '\n<weightgroup name=\'mg_reweighting\' weight_name_strategy=\'includeIdInWeightName\'>\n'
            else:
                self.banner['initrwgt'] += '\n<weightgroup name=\'main\'>\n'
            for tag, rwgttype, diff in mg_rwgt_info:
                if tag.isdigit():
                    self.banner['initrwgt'] += '<weight id=\'rwgt_%s%s\'>%s</weight>\n' % \
                                        (tag, rwgttype, diff)
                else:
                    self.banner['initrwgt'] += '<weight id=\'%s%s\'>%s</weight>\n' % \
                                        (tag, rwgttype, diff)
            self.banner['initrwgt'] += '\n</weightgroup>\n'
            self.banner['initrwgt'] = self.banner['initrwgt'].replace('\n\n', '\n')

        if self.flag_density_matrix:
            logger.info('starts to compute density matrices for events with the inputs from the reweight_card:')
        else:
            logger.info('starts to compute weight for events with the following modification to the param_card:')
            logger.info(card_diff.replace('\n','\nKEEP:'))
        try:
            self.run_card = banner.Banner(self.banner).charge_card('run_card')
        except Exception:
            logger.debug('no run card found -- reweight interface')
            self.run_card = None

        if self.options['rwgt_name']:
            tag_name = self.options['rwgt_name']
        else:
            tag_name = 'rwgt_%s' % rewgtid

        #initialise module.
        for (path,tag), module in self.f2pylib.items():

            with misc.chdir(pjoin(os.path.dirname(rw_dir), path)):
                with misc.stdchannel_redirected(sys.stdout, os.devnull):                    
                    if self.use_new_param_card(path, tag):
                        param_card = self.new_param_card
                    else:
                        param_card = check_param_card.ParamCard(self.orig_param_card_text)
                    param_card = self.get_amcatnlo_param_card(param_card)
                    module.initialise('../Cards/param_card.dat')
                    for block in param_card:
                        if block.lower() == 'qnumbers':
                            continue
                        for param   in param_card[block]:
                            lhacode = param.lhacode
                            value = param.value
                            name = '%s_%s' % (block.upper(), '_'.join([str(i) for i in lhacode]))
                            module.change_para(name, value)
                        if param_card[block].scale:
                            name = "mdl__%s__scale" % block.upper()
                            module.change_para(name, param_card[block].scale)

                    # the $-syntax propagators veto |m-M| < bwcutoff*Gamma: use
                    # the window the events were generated with rather than
                    # the standalone default of 15
                    if hasattr(module, 'set_bwcutoff') and 'mgruncard' in self.banner:
                        try:
                            module.set_bwcutoff(float(self.banner.get_detail('run_card', 'bwcutoff')))
                        except Exception as error:
                            logger.warning('bwcutoff not passed to %s: %s. The '
                                           '$-syntax propagators keep the '
                                           'default window of 15 widths.',
                                           path, error)

                    #check for running attribute
                    update_running_info = False
                    if tag == 2:
                        if not self.model:
                            update_running_info = True
                        elif  self.model["running_elements"]:
                            update_running_info = True
                    elif self.second_model:
                        if self.second_model["running_elements"]:
                            update_running_info = True
                    elif  not self.model:
                        update_running_info = True
                    elif self.model["running_elements"]:
                        update_running_info = True
                    if update_running_info:
                        try:
                            run_card = banner.RunCard(self.banner.get('run_card'))
                            module.set_fixed_extra_scale(run_card['fixed_extra_scale'])
                            module.set_mue_over_ref(run_card['mue_over_ref'])
                            module.set_mue_ref_fixed(run_card['mue_ref_fixed'])
                            module.set_maxjetflavor(run_card['maxjetflavor'])
                            module.set_asmz(param_card.get('sminputs').get((3,)).value)
                            module.set_nloop(2)
                        except Exception:
                            if self.model:
                                raise
                    module.update_all_coup()

        self.beampol = self.get_beampol()
        self._beampol_set = {}
        return param_card_iterator, tag_name

    def get_beampol(self):
        """The beam polarisation of the events, (pol1, pol2) per beam in the
        convention of the /to_beampol/ common of the matrix elements -- the
        internal one of madevent's /to_polarization/ (setrun.f):
        sign(1 + |polbeam|/100, polbeam), so 1 is unpolarised and 2 fully
        polarised -- or None when no beam polarisation enters the matrix
        element of the events.

        madevent applies the polarisation only to a leg of the process whose
        particles are all spin-1/2 fermions, across all the processes of the
        output (export_v4.beam_polarization), and with the EVA pdf it is the
        pdf that carries it. The value is the one of the beam the particle of
        that leg comes from: beam 2 for leg 1 of a mirror process, as in the
        `e- a > e- a` and `a e- > e- a` of an e- e- collider. self.beampol_legs
        keeps that decision per leg of the library (whose legs are the ones of
        the madevent process), for set_event_beampol. Unpolarised legs stay
        unpolarised here as well: a polarised ratio on events generated
        unpolarised would be as wrong as an unpolarised one on polarised
        events. An NLO or mg7 run_card has no beam polarisation, and a decay
        no beam.
        """
        run_card = getattr(self, 'run_card', None)
        pol = self.events_beampol(run_card) if run_card is not None else None
        if not pol:
            return None
        pol = list(pol)
        model = getattr(self, 'original_model', None) or self.model
        self.beampol_legs = []
        orders = []
        for key, (order, Pdir, _) in self.id_to_path.items():
            if isinstance(key[1], str):
                continue
            # id_to_path has one of the matrix elements with the same
            # particles: take the first of each definition (e- a > e- a and
            # a e- > a e-), the next ones are its mirror processes
            first = {}
            for same, _ in self.shared_tags.get((Pdir, key), [(order, None)]):
                first.setdefault(getattr(same, 'procid', None), same)
            orders += first.values()
        for j in (0, 1):
            partons = set(order[0][j] for order in orders)
            self.beampol_legs.append(all(self._is_fermion(model, pid) for pid in partons))
            if not self.beampol_legs[-1]:
                logger.warning('As in madevent, incoming leg %i of the processes has no '
                               'beam polarisation: one of its particles (%s) is not a '
                               'spin-1/2 fermion.', j + 1,
                               ', '.join(str(p) for p in sorted(partons)))
        if not any(self.beampol_legs):
            return None
        logger.info('Beam polarisation of the events in the matrix elements: '
                    'polbeam1=%s, polbeam2=%s', run_card['polbeam1'], run_card['polbeam2'])
        return tuple(pol)

    def events_beampol(self, run_card=None):
        """(pol1, pol2) the run_card of the events asks for, in the
        /to_beampol/ convention of get_beampol, or None when it asks for no
        beam polarisation (or is no LO run_card, or the events are decays).
        Unlike get_beampol it needs no matrix element: it is what the run_card
        says, before deciding which incoming legs are spin-1/2 fermions, so
        tree_crossing_flag can read it before the matrix elements exist.
        run_card defaults to the one of the events' banner."""
        if getattr(self, 'is_decay', False):
            return None
        if run_card is None and getattr(self, 'banner', None) is not None:
            try:
                run_card = banner.Banner(self.banner).charge_card('run_card')
            except Exception:
                return None
        if not isinstance(run_card, banner.RunCardLO):
            return None
        pol = [1., 1.]
        for b in (1, 2):
            value = float(run_card['polbeam%i' % b])
            if not value:
                continue
            if 'eva' in (run_card['pdlabel'], run_card.get('pdlabel%i' % b)):
                continue
            pol[b-1] = math.copysign(1 + abs(value) / 100., value)
        if pol == [1., 1.]:
            return None
        return tuple(pol)

    def _is_fermion(self, model, pid):
        """True when pid is a spin-1/2 particle of model, or -- for a job set
        up from rwgt.pkl, which has no model -- of the spins saved there. An
        unknown spin is an error: taking it as "not a fermion" would silently
        reweight with unpolarised matrix elements."""
        if pid not in self._spin_cache:
            particle = model.get_particle(pid) if model else None
            spin = particle.get('spin') if particle else None
            if spin is None:
                spin = getattr(self, '_pickled_spins', {}).get(pid)
            if spin is None:
                raise self.InvalidCmd('The spin of particle %s is not known: the beam '
                                      'polarisation (polbeam1/polbeam2) can not be '
                                      'applied. Remove the rw_me directory to have it '
                                      'regenerated.' % pid)
            self._spin_cache[pid] = spin == 2
        return self._spin_cache[pid]

    def set_event_beampol(self, module, event, lab_p, pdg, n_initial, virtual=False,
                          crossed=False):
        """Hand the beam polarisation of this event to the /to_beampol/ of
        module. SMATRIX applies BEAMPOL(J) to its incoming leg J, which is not
        beam J when the legs of the event are reordered to the ones of the
        library (an e+ e- event computed by an `e- e+ >` matrix element):
        beam 1 is the incoming particle that runs along +z in the lab.

        lab_p: lab-frame momenta in the order of the library (pdg).
        crossed: the event is evaluated at a folded crossing's flavor index.
        The value is set again only when it changes, which is rare.
        """
        if not self.beampol or n_initial != 2:
            return
        model = getattr(self, 'original_model', None) or self.model
        if virtual or hasattr(module, 'set_madloop_path'):
            raise self.InvalidCmd('Polarised beams (polbeam1/polbeam2 of the run_card) '
                                  'are not supported by the loop matrix elements of '
                                  'the reweighting.')
        incoming = [(part.E, part.px, part.py, part.pz) for part in event
                    if part.status == -1]
        legs = [tuple(p) for p in lab_p[:2]]
        if any(p not in incoming for p in legs):
            raise self.InvalidCmd('Polarised beams (polbeam1/polbeam2 of the run_card) '
                                  'can not be reweighted with a crossed matrix element: '
                                  'a final-state particle of the event is an incoming '
                                  'leg of %s.' % pdg)
        beams = (0, 1) if legs[0][3] >= legs[1][3] else (1, 0)
        value = tuple(self.beampol[b]
                      if self.beampol_legs[j] and self._is_fermion(model, pdg[j]) else 1.
                      for j, b in enumerate(beams))
        if crossed and any(abs(v) > 1 for v in value):
            # The crossing-aware SMATRIX refuses a polarised beam at a crossed
            # flavor index with a Fortran STOP, which would end the session.
            # tree_crossing_flag generates unfolded matrix elements for
            # polarised events, so this is a library folded by an earlier run.
            raise self.InvalidCmd('Polarised beams (polbeam1/polbeam2 of the run_card) '
                                  'can not be reweighted with a matrix element folded '
                                  'by crossing symmetry (event %s): remove the rw_me '
                                  'directories to have them regenerated without '
                                  'crossing.' % (pdg,))
        if self._beampol_set.get(id(module)) == value:
            return
        if not hasattr(module, 'py_set_beampol'):
            raise self.InvalidCmd('The reweighting matrix elements predate the beam '
                                  'polarisation support (no py_set_beampol): remove '
                                  'the rw_me directories to have them regenerated.')
        module.py_set_beampol(*value)
        self._beampol_set[id(module)] = value

        
    @staticmethod
    def use_new_param_card(path, tag):
        """True if the library is the one of the new hypothesis: either the second
        library (tag 3) of the original process or the one of a new process/model,
        for the tree (rw_me_<N>) and for the virtual (rw_mevirt_<N>)."""

        return tag == 3 or path.startswith(('rw_me_', 'rw_mevirt_'))

    def do_set(self, line):
        "Not in help"
        
        logger.warning("Invalid Syntax. The command 'set' should be placed after the 'launch' one. Continuing by adding automatically 'launch'")
        self.stored_line = "set %s" % line
        return self.exec_cmd("launch")

    def default(self, line, log=True):
        """Default action if line is not recognized"""

        if os.path.isfile(line):
            if log:
                logger.warning("Invalid Syntax. The path to a param_card' should be placed after the 'launch' command. Continuing by adding automatically 'launch'")
            self.stored_line =  line
            return self.exec_cmd("launch")
        else:
            return super(ReweightInterface,self).default(line, log=log)

    def check_answer_in_input_file(self, question_instance, default, path=False, line=None):
        """The reweight card is the whole input of this interface. The
        param_card question opened by a launch block is answered by the lines
        that follow it, and ends with the card or with the next launch/change
        line: the question then takes its default (done) quietly. The base
        version reads stdin instead whenever stdin is not a tty (haspiping),
        so a script run with stdin left open waited there forever."""

        if line is None and self.inputfile:
            line = self.get_stored_line()
            if not line:
                line = next(self.inputfile, None)
                if line is None:
                    return str(default)
            if line.split() and line.split()[0] in ['launch', 'change']:
                self.store_line(line)
                return str(default)
        with misc.TMP_variable(self, 'haspiping', False):
            return super(ReweightInterface, self).check_answer_in_input_file(
                                        question_instance, default, path, line)

    def write_reweighted_event(self, event, tag_name, **opt):
        """a function for running in multicore"""
        
        if not hasattr(opt['thread_space'], "calculator"):
            opt['thread_space'].calculator = {}
            opt['thread_space'].calculator_nbcall = {}
            opt['thread_space'].cross = 0
            opt['thread_space'].output = open( self.lhe_input.name +'rw.%s' % opt['thread_id'], 'w')
            if self.mother:
                out_path = pjoin(self.mother.me_dir, 'Events', 'reweight.lhe.%s' % opt['thread_id'])
                opt['thread_space'].output2 = open(out_path, 'w')
                
        weight = self.calculate_weight(event, space=opt['thread_space'])
        opt['thread_space'].cross += weight
        if self.output_type == "default":
            event.reweight_data[tag_name] = weight
            #write this event with weight
            opt['thread_space'].output.write(str(event))
            if self.mother:
                event.wgt = weight
                event.reweight_data = {}
                opt['thread_space'].output2.write(str(event))
        else:
            event.wgt = weight
            event.reweight_data = {}
            if self.mother:
                opt['thread_space'].output2.write(str(event))
            else:
                opt['thread_space'].output.write(str(event))
        
        return 0

    def do_compute_widths(self, line):
        return self.mother.do_compute_widths(line)


    dynamical_scale_warning=True
    def change_kinematics(self, event):

        if isinstance(self.run_card, banner.RunCardLO):
            jac = event.change_ext_mass(self.new_param_card)
            new_event = event
        else:
            jac =1
            new_event = event

        if jac != 1:
            if self.output_type == 'default':
                logger.critical('mass reweighting requires dedicated lhe output!. Please include "change output 2.0" in your reweight_card')
                raise Exception
            mode = self.run_card['dynamical_scale_choice']
            if mode == -1:
                if self.dynamical_scale_warning:
                    logger.warning('dynamical_scale is set to -1. New sample will be with HT/2 dynamical scale for renormalisation scale')
                mode = 3
            new_event.scale = event.get_scale(mode)
            new_event.aqcd = self.lhe_input.get_alphas(new_event.scale, lhapdf_config=self.mother.options['lhapdf'])
        
        return jac, new_event


    def calculate_weight(self, event, sud_mod=None):
        """space defines where to find the calculator (in multicore)"""
        
        if not self.inc_sudakov:
            if self.has_nlo and self.rwgt_mode != "LO":
                if not hasattr(self,'pdf'):
                    self.lpp = self.get_lpp()
                    if any(self.lpp):
                        lhapdf = misc.import_python_lhapdf(self.mg5cmd.options['lhapdf'])
                        self.pdf = lhapdf.mkPDF(self.banner.run_card.get_lhapdf_id())
                    else:
                        self.pdf = None # no beam with PDF
                
                return self.calculate_nlo_weight(event)
        
            event.parse_reweight()                    
            orig_wgt = event.wgt
            # LO reweighting    
            w_orig = self.calculate_matrix_element(event, 0)
            # reshuffle event for mass effect # external mass only
            # careful that new_event can sometimes be = to event
            # (i.e. change can be in place)
            jac, new_event = self.change_kinematics(event)
        
        
            if event.wgt != 0: # impossible reshuffling
                w_new =  self.calculate_matrix_element(new_event, 1)
            else:
                w_new = 0

            if w_orig == 0:
                tag, order = event.get_tag_and_order()
                orig_order, Pdir, hel_dict = self.id_to_path[tag]
                misc.sprint(w_orig, w_new)
                misc.sprint(event)
                misc.sprint(self.invert_momenta(event.get_momenta(orig_order)))
                misc.sprint(event.get_momenta(orig_order))
                misc.sprint(event.aqcd)
                hel_order = event.get_helicity(orig_order)
                if self.helicity_reweighting and 9 not in hel_order:
                    nhel = hel_dict[tuple(hel_order)]
                else:
                    nhel = 0
                raise Exception("Invalid matrix element for original computation (weight=0)")

            return {'orig': orig_wgt, '': w_new/w_orig*orig_wgt*jac}
        else:
            ickkw = getattr(self, '_sudakov_ickkw', None)
            if ickkw is None:
                try:
                    ickkw = int(self.banner.get('run_card', 'ickkw'))
                except Exception:
                    ickkw = 0

            if ickkw == 0:
                # Clustering cut fixed at M_W^2 (sud_cut): no xi loop.
                self._current_xi_idx = 0
                return self._compute_ewsudakov_reweight(event, sud_mod)
            elif ickkw == 3:
                xi_list = (self._sudakov_xi_list or self.sudakov_xi_scan
                           or [getattr(self, 'mW2_cluster_scale', 1.5)])
                merged = {}
                with self._fxfx_event_preparation(event):
                    for k, xi in enumerate(xi_list):
                        self.mW2_cluster_scale = xi
                        self._current_xi_idx = k
                        sub = self._compute_density_ewsudakov_reweight(event, sud_mod)
                        merged.update((key, value) for key, value in sub.items()
                                      if key != 'orig' or k == 0)
                return merged
            else:
                raise Exception("EW Sudakov reweighting not supported for run_card ickkw=%s" % ickkw)

    def _compute_ewsudakov_reweight(self, event, sud_mod):
        """EW Sudakov weights for one event with the ickkw=0 clustering."""
        buff_event = copy.deepcopy(event)
        mW = 80.3

        # 2->1 events (e.g. q qbar -> Z) get unit factors, as in the FxFx paths:
        # no Sudakov logs at s = M^2, and the kernel returns res[2] = -res[0]
        # (a zero central factor) there.
        n_init  = sum(1 for p in buff_event if p.status == -1)
        n_final = sum(1 for p in buff_event if p.status ==  1)
        if n_init == 2 and n_final == 1:
            names = getattr(self, '_sudakov_variant_names', self.SUDAKOV_LO_VARIANT_NAMES)
            return self._build_sudakov_rwgt_dict(event, [1.0] * len(names), names)

        # identify the process
        try:
            process = self.banner.get_detail('proc_card', 'generate')
        except KeyError:
            process = self.banner.get_detail('proc_card', 'add process')
        process, opts = mg_interface.MadGraphCmd.split_process_line(process)
        nexternal = len([p for p in process.split() if p != '>'])

        # Remove all propagator particles from the event to be passed to Sud module
        for ip, part in enumerate(list(buff_event)):
            if (abs(part.status) != 1):
                buff_event.pop(ip)

        x = 1.0
        sud_cut = x * (mW ** 2)
        min_inv = 1000000000.0
        inv_dict = {}

        if (len(buff_event) == nexternal + 1):  # is an H-event
            for ievt, evt in enumerate(buff_event):
                if (ievt <= 1):
                    sign1 = 1.0
                else:
                    sign1 = -1.0
                for ievt2, evt2 in enumerate(buff_event):
                    if (ievt2 <= 1):
                        sign2 = 1.0
                    else:
                        sign2 = -1.0
                    if (ievt2 > ievt):
                        inv = (sign1 * evt.E + sign2 * evt2.E) ** 2 - (sign1 * evt.px + sign2 * evt2.px) ** 2 \
                              - (sign1 * evt.py + sign2 * evt2.py) ** 2 - (sign1 * evt.pz + sign2 * evt2.pz) ** 2
                        inv_dict[(ievt, ievt2)] = abs(inv)
                        if (abs(inv) < min_inv):
                            min_inv = abs(inv)
                            min_i = ievt
                            min_j = ievt2

            ij_comb = []
            if min_i <= 1:
                state = False
            else:
                state = True
            comb_i = fks_common.FKSLeg({'id': buff_event[min_i].pid, 'number': min_i + 1, 'state': state})
            if min_j <= 1:
                state = False
            else:
                state = True
            comb_j = fks_common.FKSLeg({'id': buff_event[min_j].pid, 'number': min_j + 1, 'state': state})
            ij_comb = fks_common.combine_ij(comb_i, comb_j, self.model, dict={}, pert='QCD')
            if ij_comb == []:
                ij_comb = fks_common.combine_ij(comb_j, comb_i, self.model, dict={}, pert='QCD')

            if min_inv <= sud_cut and ij_comb:
                buff_event.merge_particles_kinematics(min_i, min_j, ij_comb)
            event_to_sud = buff_event
        elif (len(buff_event) == nexternal):  # is an S-event
            event_to_sud = buff_event
        else:
            logger.critical('ERROR: neither H nor S event!')
            logger.critical(buff_event)
            sys.exit(2)

        prep = self._prepare_sudakov_inputs(event, sud_mod, event_to_sud)
        res = sud_mod.ewsudakov(prep['sorted_tag'], prep['p_in'], prep['gstr'])

        # Do the reewightings
        sudrat0 = 1. + res[1]/res[0] # SUD0            s_to_rij ON  rij_ge_mw ON
        sudrat1 = 1. + res[2]/res[0] # SUD1 (SKD_weak) s_to_rij ON  rij_ge_mw ON
        sudrat2 = 1. + res[3]/res[0] # SUD1 (SKD_weak) s_to_rij OFF  rij_ge_mw ON
        sudrat3 = 1. + res[4]/res[0] # SUD1 (SKD_weak) s_to_rij OFF  rij_ge_mw OFF
        sudrat4 = 1. + res[5]/res[0] # SUD1 (SKD_weak) s_to_rij ON  rij_ge_mw OFF

        factors = fxfx_ewsudakov.limit_sudakov_factors(
            [sudrat1, sudrat2, sudrat0, sudrat3, sudrat4])
        event.rescale_weights(1.)
        names = getattr(self, '_sudakov_variant_names', self.SUDAKOV_LO_VARIANT_NAMES)
        return self._build_sudakov_rwgt_dict(event, factors, names)

    def get_pdg_tuple(self, pdgs, nincoming):
        """write a tuple of 2 tuple, with the incoming particles unsorted
        and the outgoing ones sorted
        """
        incoming = pdgs[:nincoming]
        outgoing = pdgs[nincoming:]
        return (tuple(incoming), tuple(sorted(outgoing)))

    def calculate_nlo_weight(self, event):

        type_nlo = self.get_weight_names()
        final_weight = {'orig': event.wgt}
            
        event.parse_reweight()
        event.parse_nlo_weight(threshold=self.soft_threshold) 
        # A mixed expansion (squared orders with different powers of g_s in
        # one event) needs no special treatment: every contribution is
        # rescaled with matrix elements evaluated at its own g_s (below).

        if self.output_type != 'default':
            event.nloweight.modified = True # the internal info will be changed
                                            # so set this flag to True to change
                                            # the writing of those data

        #initialise the input to the function which recompute the weight
        scales2 = []
        pdg = []
        bjx = []
        wgt_tree = [] # reweight for loop-improved type
        wgt_virt  = [] #reweight b+v together
        base_wgt = []
        gs=[]
        qcdpower = []
        ref_wgts = [] #for debugging

        # Every contribution is rescaled with the ratio of the matrix element
        # it is proportional to, evaluated with its own strong coupling:
        #  - the soft counterterms (types 4 and 8) are eikonal sums of
        #    colour-linked Borns, S = sum_l E_l B_l (sbornsoft): the ratio of
        #    S, from the colour-linked Borns of the two hypotheses with the
        #    eikonal factors of the counterterm (soft_eikonal_me). The ratio
        #    of the Borns would assume that the two hypotheses give the same
        #    relative weights to the colour flows, which fails when they mix
        #    colour structures differently (four-fermion operators, ...).
        #    For a soft photon the charge-linked Borns are the Born times
        #    the charges, so the ratio of the Borns is the exact one.
        #  - any other contribution: the matrix element of its kinematic
        #    configuration (real emission, or Born for an n-body one).
        # Within such a contribution type, the weights of the different
        # squared orders are all proportional to the corresponding pieces of
        # that matrix element *at the contribution's g_s*. One ratio of the
        # summed matrix element is then exact, without splitting the orders;
        # but with a dynamical scale g_s differs between contributions (and
        # from the event's alpha_s), and the orders carry different powers of
        # it, so the matrix element has to be evaluated at that g_s.
        me_cache = {}
        def tree_me(obj, key, alphas):
            if (key, alphas) not in me_cache:
                me_cache[(key, alphas)] = (
                    self.calculate_matrix_element(obj, 0, alphas=alphas),
                    self.calculate_matrix_element(obj, 1, alphas=alphas))
            return me_cache[(key, alphas)]
        soft_directions = {}
        orig_wgt = 0
        for icev, cevent in enumerate(event.nloweight.cevents):
            born_kinematics = len(cevent) < cevent.wgts[0].nexternal
            for c_wgt in cevent.wgts:
                alphas = c_wgt.gs**2 / (4 * math.pi)
                w_orig = None
                i_fks = c_wgt.to_merge_pdg[0] - 1
                if born_kinematics and c_wgt.type in (4, 8) and \
                   c_wgt.pdgs[i_fks] != 22:
                    w_orig, w_new = self.soft_eikonal_me(
                        event.nloweight, cevent, c_wgt, alphas, me_cache,
                        soft_directions)
                if w_orig is None:
                    w_orig, w_new = tree_me(cevent, icev, alphas)
                ratio_T = w_new / w_orig
                # The virtual and the virt-trick (sect. 2.4.3 of
                # arXiv:1405.0301): at a phase-space point the sample carries
                # the surrogate S (type 15, S = c_k(x) B_k per split order)
                # and, with probability f, the residual (V - S)/f (type 14,
                # in a 'virt' event of its own). E[W15 + W14] = V_orig, so
                # both are kept as they are and the change of the virtual,
                # V_new - V_orig, goes on the Born (type 2) of the same
                # point: W2 (B_new + V_new - V_orig) / B_orig. A ratio of
                # virtuals would be exact as well, but V_orig changes sign
                # over the phase space and V_new/V_orig has no finite
                # variance; B_orig, a full squared matrix element, does not
                # vanish.
                if '_nlo' in type_nlo and c_wgt.type == 2:
                    # the virtual's own g_s, and the Ellis-Sexton scale
                    # (already squared in the LHE; smatrixhel takes mu^2)
                    virt = next((w for w in cevent.wgts if w.type in (14, 15)), c_wgt)
                    alphas_V = virt.gs**2 / (4 * math.pi)
                    scale2 = virt.scales2[0]
                    if ('V', icev, alphas_V, scale2) not in me_cache:
                        me_cache[('V', icev, alphas_V, scale2)] = (
                            self.calculate_matrix_element(cevent, 'V0', scale2=scale2, alphas=alphas_V),
                            self.calculate_matrix_element(cevent, 'V1', scale2=scale2, alphas=alphas_V))
                    w_origV, w_newV = me_cache[('V', icev, alphas_V, scale2)]
                    ratio_BV = (w_new + w_newV - w_origV) / w_orig
                else:
                    ratio_BV = "should not be used"

                orig_wgt += c_wgt.ref_wgt
                #add the information to the input
                scales2.append(c_wgt.scales2)
                pdg.append(c_wgt.pdgs[:2])

                bjx.append(c_wgt.bjks)
                qcdpower.append(c_wgt.qcdpower)
                gs.append(c_wgt.gs)
                ref_wgts.append(c_wgt.ref_wgt)
                
                if '_nlo' in type_nlo:
                    if c_wgt.type in [14, 15]:
                        R = 1.
                    elif c_wgt.type == 2:
                        R = ratio_BV
                    else:
                        R = ratio_T
                    
                    new_wgt = [c_wgt.pwgt[0] * R,
                            c_wgt.pwgt[1] * ratio_T,
                            c_wgt.pwgt[2] * ratio_T]
                    wgt_virt.append(new_wgt)

                if '_tree' in type_nlo:
                    new_wgt = [c_wgt.pwgt[0] * ratio_T,
                            c_wgt.pwgt[1] * ratio_T,
                            c_wgt.pwgt[2] * ratio_T]
                    wgt_tree.append(new_wgt)
                    
                base_wgt.append(c_wgt.pwgt[:3])
        
        
        orig_wgt_check, partial_check = self.combine_wgt_local(scales2, pdg, bjx, base_wgt, gs, qcdpower, self.pdf)
        #change the ordering to the fortran one: 
        #scales2_i = self.invert_momenta(scales2)
        #pdg_i = self.invert_momenta(pdg)
        #bjx_i = self.invert_momenta(bjx)
        # re-compute original weight to reduce numerical inacurracy
        #base_wgt_i = self.invert_momenta(base_wgt)
        #orig_wgt_check, partial_check = self.combine_wgt(scales2_i, pdg_i, bjx_i, base_wgt_i, gs, qcdpower, 1., 1.)
        
        if '_nlo' in type_nlo:
            #wgt = self.invert_momenta(wgt_virt)
            with misc.stdchannel_redirected(sys.stdout, os.devnull):
                new_out, partial = self.combine_wgt_local(scales2, pdg, bjx, wgt_virt, gs, qcdpower, self.pdf)
            # try to correct for precision issue
            avg = [partial_check[i]/ref_wgts[i] for i in range(len(ref_wgts))]
            out = sum(partial[i]/avg[i] if 0.85<avg[i]<1.15 else 0 \
                        for i in range(len(avg)))
            final_weight['_nlo'] = out/orig_wgt*event.wgt

            
        if '_tree' in type_nlo:
            #wgt = self.invert_momenta(wgt_tree)
            with misc.stdchannel_redirected(sys.stdout, os.devnull):
                out, partial = self.combine_wgt_local(scales2, pdg, bjx, wgt_tree, gs, qcdpower, self.pdf)
            # try to correct for precision issue
            avg = [partial_check[i]/ref_wgts[i] for i in range(len(ref_wgts))]
            new_out = sum(partial[i]/avg[i] if 0.85<avg[i]<1.15 else partial[i] \
                        for i in range(len(avg)))
            final_weight['_tree'] = new_out/orig_wgt*event.wgt    
                
            
        if '_lo' in type_nlo:
            w_orig = self.calculate_matrix_element(event, 0)
            w_new =  self.calculate_matrix_element(event, 1)      
            final_weight['_lo'] = w_new/w_orig*event.wgt
            
            
        if self.output_type != 'default' and len(type_nlo)==1 and '_lo' not in type_nlo:
            to_write = [partial[i]/ref_wgts[i]*partial_check[i]
                            if 0.85<avg[i]<1.15 else 0
                            for i in range(len(ref_wgts))]
            for cevent in event.nloweight.cevents:
                for c_wgt in cevent.wgts:
                        c_wgt.ref_wgt = to_write.pop(0)
                        if '_tree' in type_nlo:
                            c_wgt.pwgt = wgt_tree.pop(0)
                        else:
                            c_wgt.pwgt = wgt_virt.pop(0)
            assert not to_write
            assert not wgt_tree

        return final_weight 

    def soft_eikonal_me(self, nloweight, cevent, c_wgt, alphas, me_cache,
                        directions):
        """(S_orig, S_new) for the soft counterterm c_wgt, whose Born
        kinematics is cevent: S = sum_l E_l B_l, the eikonal sum of the
        colour-linked Borns B_l of each hypothesis, with the eikonal factors
        E_l of the counterterm (up to a factor common to all the links, which
        cancels in S_new / S_orig), at the strong coupling alphas of the
        contribution, summed over the squared orders like the other
        matrix elements. (None, None), reported in the log, when it is not
        available: the counterterm then follows the Born."""
        skey = self.soft_limit_key(c_wgt)
        if skey not in directions:
            directions[skey] = self.get_soft_direction(nloweight, c_wgt)
        k, reason = directions[skey]
        if k is None:
            self.report_soft_fallback(reason)
            return None, None
        key = ('eikonal', skey, alphas)
        if key not in me_cache:
            try:
                me_cache[key] = tuple(
                    self.calculate_matrix_element(cevent, hyp, alphas=alphas,
                                                  soft_vector=k)
                    for hyp in (0, 1))
            except SoftEikonalUnavailable as error:
                me_cache[key] = str(error)
        if isinstance(me_cache[key], str):
            self.report_soft_fallback(me_cache[key])
            return None, None
        return me_cache[key]

    @staticmethod
    def soft_limit_key(c_wgt):
        """what identifies the soft direction of get_soft_direction: the Born
        and real kinematics, the FKS pair, and the flavours, since one
        momentum configuration is shared by the contributions of the several
        flavours (IPROC) of an event"""
        return (c_wgt.born_related, c_wgt.real_related,
                tuple(c_wgt.to_merge_pdg), tuple(c_wgt.pdgs))

    @staticmethod
    def get_soft_direction(nloweight, c_wgt):
        """The direction k = (1, n) of the soft FKS parton i_fks of the soft
        counterterm c_wgt, in the frame of its Born momenta (those of the
        counter-event calculate_nlo_weight evaluates the Born of), for the
        eikonal factors p_m.p_n / ((p_m.k)(p_n.k)) of its colour-linked
        Borns (see ProcessExporterFortranSA.get_eikonal_link_routine).

        It is the direction i_fks has in the real-emission kinematics of the
        contribution, each configuration taken in its partonic centre-of-mass
        frame, where FKS defines the angles of i_fks (genps_fks.f). For a
        final-state j_fks those angles are measured from the mother
        i_fks + j_fks, which in the soft limit is along the Born j_fks:
        cos(theta) = y_ij, the cosine between i_fks and j_fks in the real
        kinematics, at the azimuth i_fks has around the mother.

        Returns (k, None), or (None, reason) when there is no such direction
        (a decay, or a real configuration that does not define it)."""

        nexternal = c_wgt.nexternal
        nincoming = sum(1 for p in nloweight.event if p.status == -1)
        i_fks, j_fks = [i - 1 for i in c_wgt.to_merge_pdg]
        if nincoming != 2:
            return None, 'not a 2 > n process'
        if i_fks < nincoming:
            return None, 'initial-state i_fks'
        def config(n):
            return [list(p.get_tuple()) for p in
                    nloweight.momenta[nexternal * (n - 1): nexternal * n]]
        born, real = config(c_wgt.born_related), config(c_wgt.real_related)
        if len(born) != nexternal or len(real) != nexternal:
            return None, 'no Born or real configuration'

        def boost(p, b):
            b2 = sum(x * x for x in b)
            if b2 == 0:
                return list(p)
            g = 1 / math.sqrt(1 - b2)
            bp = sum(b[i] * p[i + 1] for i in range(3))
            g2 = (g - 1) / b2
            return [g * (p[0] + bp)] + [p[i + 1] + g2 * bp * b[i] + g * b[i] * p[0] for i in range(3)]
        def add(a, b, sign=1):
            return [a[i] + sign * b[i] for i in range(4)]
        def unit(v):
            n = math.sqrt(sum(x * x for x in v))
            return [x / n for x in v] if n else None

        # the n-body Born: i_fks merged into j_fks, and its centre-of-mass
        # frame, from which k goes back to the frame of the Born momenta
        born[j_fks] = add(born[j_fks], born[i_fks], 1 if j_fks >= nincoming else -1)
        total = add(born[0], born[1])
        to_cm = [-total[i + 1] / total[0] for i in range(3)]
        born_jfks = boost(born[j_fks], to_cm)
        rtotal = add(real[0], real[1])
        real = [boost(p, [-rtotal[i + 1] / rtotal[0] for i in range(3)]) for p in real]
        direction = unit(real[i_fks][1:])
        if direction is None:
            return None, 'soft parton without a direction'
        if j_fks >= nincoming:
            pi, pj = direction, unit(real[j_fks][1:])
            mother = unit([real[i_fks][k] + real[j_fks][k] for k in (1, 2, 3)])
            axis = unit(born_jfks[1:])
            if pj is None or mother is None or axis is None:
                return None, 'collinear configuration without an axis'
            y = sum(a * b for a, b in zip(pi, pj))
            perp = [a - sum(x * m for x, m in zip(pi, mother)) * m for a, m in zip(pi, mother)]
            perp = [a - sum(x * b for x, b in zip(perp, axis)) * b for a, b in zip(perp, axis)]
            perp = unit(perp)
            if perp is None:
                direction = axis
            else:
                s = math.sqrt(max(0., 1 - y * y))
                direction = [y * a + s * b for a, b in zip(axis, perp)]
        return boost([1.] + direction, [-x for x in to_cm]), None

    def report_soft_fallback(self, reason):
        """A soft counterterm rescaled with the ratio of the Borns, because
        the eikonal sum of its colour-linked Borns is not available (reason):
        warned the first time, counted, and summed up by
        log_soft_fallbacks."""
        counts = self.__dict__.setdefault('soft_fallbacks', {})
        if reason not in counts:
            logger.warning('NLO reweighting: soft counterterm rescaled with the '
                           'ratio of the Borns instead of the one of the '
                           'eikonal sums of the colour-linked Borns: %s. '
                           'Further cases are counted.', reason)
        counts[reason] = counts.get(reason, 0) + 1

    def log_soft_fallbacks(self):
        """The count of the soft counterterms report_soft_fallback saw."""
        counts = self.__dict__.get('soft_fallbacks')
        if counts:
            logger.warning('NLO reweighting: %d soft counterterm(s) rescaled '
                           'with the ratio of the Borns (%s)',
                           sum(counts.values()), '; '.join(
                               '%s: %d' % item for item in sorted(counts.items())))
            counts.clear()


    def get_lpp(self):
        """type of the two beams (0: no PDF)"""

        return (self.banner.run_card['lpp1'], self.banner.run_card['lpp2'])

    @staticmethod
    def get_pdf_factor(pdf, lpp, pdg, bjx, muf2):
        """PDF of the parton pdg in the beam lpp. pdf is the one of the proton."""

        if lpp == 0:
            return 1. # beam without PDF
        elif lpp == -1 and pdg not in (21, 22):
            pdg = -pdg # antiproton
        return pdf.xfxQ2(pdg, bjx, muf2)/bjx

    def combine_wgt_local(self, scale2s, pdgs, bjxs, base_wgts, gss, qcdpowers, pdf):

        wgt = 0.
        wgts = []
        for (scale2, pdg, bjx, base_wgt, gs, qcdpower) in   zip(scale2s, pdgs, bjxs, base_wgts, gss, qcdpowers):
            Q2, mur2, muf2 = scale2 #Q2 is Ellis-Sexton scale
            #misc.sprint(Q2, mur2, muf2, base_wgt, gs, qcdpower)
            pdf1 = self.get_pdf_factor(pdf, self.lpp[0], pdg[0], bjx[0], muf2)
            pdf2 = self.get_pdf_factor(pdf, self.lpp[1], pdg[1], bjx[1], muf2)
            tmp = base_wgt[0] + base_wgt[1] * math.log(mur2/Q2) + base_wgt[2] * math.log(muf2/Q2)
            tmp *= gs**qcdpower*pdf1*pdf2
            wgt += tmp
            wgts.append(tmp)
        return wgt, wgts
        

    
    @staticmethod   
    def invert_momenta(p):
        """ fortran/C-python do not order table in the same order"""
        new_p = []
        for i in range(len(p[0])):  new_p.append([0]*len(p))
        for i, onep in enumerate(p):
            for j, x in enumerate(onep):
                new_p[j][i] = x
        return new_p

    @staticmethod
    def rename_f2py_lib(Pdir, tag):
        if tag == 2:
            return
        if os.path.exists(pjoin(Pdir, 'matrix%spy.so' % tag)):
            return
        else:
            open(pjoin(Pdir, 'matrix%spy.so' % tag),'w').write(open(pjoin(Pdir, 'matrix2py.so')
                                        ).read().replace('matrix2py', 'matrix%spy' % tag))

    def get_amcatnlo_param_card(self, param_card):
        """The param_card the matrix elements of an aMC@NLO sample were
        evaluated with. aMC@NLO sets the width of the external particles to
        zero when it writes its param_card.inc (common_run_interface,
        update_make_opts_full / --keepwidth): all of them for a mixed
        expansion (nlo_mixed_expansion, the default), the coloured ones
        otherwise, every width for the EW Sudakov approximation without the
        complex mass scheme. The banner keeps the card as given, so the
        reweighting has to do the same, or the ratios differ (soft gluons off
        a top quark with and without its width, for instance).
        Returns param_card itself if nothing changes, a modified copy
        otherwise."""

        if not self.amcatnlo_sample or self.flag_density_matrix:
            return param_card
        try:
            decay = param_card['decay']
        except KeyError:
            return param_card
        characteristics = getattr(self.mother, 'proc_characteristics', None) or {}
        def characteristic(name, default):
            try:
                return characteristics[name]
            except (KeyError, TypeError):
                return default
        model = getattr(self, 'original_model', None) or self.model

        if characteristic('ew_sudakov', False) and not characteristic('complex_mass_scheme', False):
            pdgs = set(abs(p.lhacode[0]) for p in decay)
        else:
            pdgs = set()
            def collect(obj):
                # the keys hold numpy integers
                if isinstance(obj, numbers.Integral):
                    pdgs.add(abs(int(obj)))
                elif isinstance(obj, (tuple, list)):
                    for o in obj:
                        collect(o)
            collect(list(self.id_to_path.keys()))
            if not characteristic('nlo_mixed_expansion', True):
                coloured = set()
                for pdg in pdgs:
                    try:
                        if model.get_particle(pdg).get('color') != 1:
                            coloured.add(pdg)
                    except Exception:
                        coloured.add(pdg)
                pdgs = coloured

        to_zero = []
        for pdg in sorted(pdgs):
            try:
                if decay.get((pdg,)).value != 0:
                    to_zero.append(pdg)
            except KeyError:
                continue
        if not to_zero:
            return param_card
        if not getattr(self, '_amcatnlo_width_logged', False):
            logger.info('The matrix elements of the aMC@NLO sample were evaluated with zero '
                        'width for the external particle(s) %s: so are the ones of the reweighting.',
                        ', '.join(str(p) for p in to_zero))
            self._amcatnlo_width_logged = True
        param_card = copy.deepcopy(param_card)
        for pdg in to_zero:
            param_card['decay'].get((pdg,)).value = 0.
        return param_card

    def _get_revert_merged_for(self, model):
        """Return the {individual_pdg: merged_pdg} mapping for a given model.

        The merged PDG codes (81 for jets, 82 for charged leptons, ...) are
        defined inside the model object itself (model['merged_particles'])
        when apply_flavor_grouping is on. For models where flavor grouping
        is not applied -- automatically the case for any loop / perturbative
        model, and also the case for every reweight model load since the
        reweight forces apply_flavor_grouping=False -- the dict is empty
        and we return None, so callers treat event PDGs as-is (the
        pre-flavor-grouping behavior)."""
        if model is None:
            return None
        merged = model.get('merged_particles')
        if not merged:
            return None
        rm = {}
        for key, value in merged.items():
            for val in value:
                rm[val] = key
        return rm

    def _pdg_for_me_call(self, event, orig_order, momenta, relevant_model):
        """Return the PDG list to hand to the fortran for one permutation.

        orig_order holds the leg ids of the generated process, which under
        flavor grouping are the merged codes (81 for jets, 82 for charged
        leptons, ...). Those are SIGNED: a subprocess whose grouped legs are
        anti-particles -- g q~ > w+ q~, whose get_pdg_order is
        [21,-81,24,-81] -- carries the negative code. model['merged_particles']
        is keyed by the POSITIVE code only ({81: [1,2,3,4], ...}), hence the
        abs(): without it the merged labels are handed to the fortran as-is,
        the flavor mapping there resolves them to "no flavour", and both
        SMATRIXHEL and GET_DENSITY return an exact zero.

        Kept in one place because both calculate_matrix_element implementations
        (matrix element and density matrix) need exactly this."""
        pdg = list(orig_order[0]) + list(orig_order[1])
        merged = relevant_model.get('merged_particles') if relevant_model \
                 else self.merged_particles
        if merged and any(abs(p) in merged for p in pdg):
            return event.get_pdg(momenta)
        return pdg

    def calculate_matrix_element(self, event, hypp_id, scale2=0, alphas=None,
                                 soft_vector=None):
        """routine to return the matrix element (alphas: the strong coupling
        to evaluate it with, by default the one of the event).

        With soft_vector, a direction k in the frame of the momenta of event,
        it returns the eikonal sum of the colour-linked Borns instead,
        sum_l p_m.p_n/((p_m.k)(p_n.k)) B_l over the colour links l = (m, n)
        (see ProcessExporterFortranSA.get_eikonal_link_routine): k goes
        through the boost of the momenta, the library computes the eikonal
        factors. Raises SoftEikonalUnavailable when it cannot."""

        if alphas is None:
            alphas = event.aqcd

        # The merged-particle mapping is taken from the model that built the
        # id_to_path being looked up: id_to_path is from the original model
        # (self.original_model), id_to_path_second from self.model (the
        # second-model load overwrote self.model). When apply_flavor_grouping
        # is off (the default in reweight contexts, and the automatic case
        # for any loop/perturbative model), merged_particles is empty for
        # both and revert_merged stays None -- giving the pre-flavor-grouping
        # behavior (raw event PDGs everywhere).
        is_virtual_tag = isinstance(hypp_id, str) and hypp_id.startswith('V')
        use_original = (not self.second_model and not self.second_process and
                        not self.dedicated_path) or hypp_id == 0 or is_virtual_tag
        if use_original:
            relevant_model = getattr(self, 'original_model', None) or self.model
        else:
            relevant_model = self.model
        if relevant_model:
            self.revert_merged = self._get_revert_merged_for(relevant_model)

        tag_orig, order = event.get_tag_and_order(None)
        tag, order = event.get_tag_and_order(self.revert_merged)
        if self.keep_ordering:
            tag = self.get_ordered_tag(tag, order)

        if is_virtual_tag:
            tag = (tag,'V')
            hypp_id = int(hypp_id[1:])
        #    base = "rw_mevirt"
        #else:
        #    base = "rw_me"

        # A crossed subprocess folded in by crossing symmetry has no id_to_path
        # entry of its own; it is reached through the base's crossing-aware
        # SMATRIX at an extended flavor index (see build_cross_resolve).
        # procindex / flav_idx stay None for every ordinary lookup.
        if (not self.second_model and not self.second_process and not self.dedicated_path) or hypp_id==0:
            found = self.find_matrix_elements(tag, tag_orig, self.id_to_path,
                                              self.cross_resolve, hypp_id,
                                              event)
            if not found:
                logger.critical('The following initial/final state %s matches no matrix element generated for the reweighting.', tag)
                raise Exception('no matrix element for %s' % (tag,))
        else:
            found = self.find_matrix_elements(tag, tag_orig,
                                              self.id_to_path_second,
                                              self.cross_resolve_second,
                                              hypp_id, event)
            if not found:
                return self.missing_matrix_element(tag_orig)
        return self.get_common_value(event, [
            self.evaluate_matrix_element(event, hypp_id, one, relevant_model,
                                         is_virtual_tag, scale2, alphas,
                                         soft_vector) for one in found],
            any(getattr(one[0], 'decays', None) for one in found))

    @staticmethod
    def get_common_value(event, values, decays=True):
        """The value that several matrix elements give for an event: the same
        process in two definitions (the real emission of p p > w+ [QCD] and
        the Born of p p > w+ j [QCD]). Refused if they do not agree.
        decays: whether a matrix element has decaying particles"""

        first = values[0]
        for other in values[1:]:
            pairs = list(zip(first, other)) if hasattr(first, '__len__') \
                    else [(first, other)]
            scale = max(abs(value) for pair in pairs for value in pair)
            if any(abs(one - two) > 1e-6 * scale for one, two in pairs):
                raise AmbiguousMatrixElements(event, decays)
        return first

    def evaluate_matrix_element(self, event, hypp_id, found, relevant_model,
                                is_virtual_tag=False, scale2=0, alphas=None,
                                soft_vector=None):
        """The value for an event of `found`, one of the matrix elements of
        find_matrix_elements. The other arguments: see
        calculate_matrix_element"""

        if self.has_nlo:
            nb_retry, sleep = 10, 60
        else:
            nb_retry, sleep = 5, 20

        orig_order, Pdir, hel_dict, procindex, flav_idx = found
        merged_map = self.get_merged_map(orig_order)

        base = os.path.basename(os.path.dirname(Pdir))
        module = self.get_library(Pdir, hypp_id)
        if flav_idx is None:
            self.set_order_flavors(orig_order, module, merged_map)
        if self.keep_ordering:
            all_p = [event.get_momenta(orig_order, merged_map=merged_map)]
        else:
            all_p = event.get_all_momenta(orig_order, merged_map=merged_map,
                                          decay_chain=True)
            if len(all_p) >1:
                if self.helicity_reweighting:
                    logger.warning("due to ordering ambiguity, we flip off helicity per helicity reweighting.")
                self.helicity_reweighting = False

        # add helicity information
        hel_order = event.get_helicity(orig_order, merged_map=merged_map,
                                       decay_chain=not self.keep_ordering)
        if self.helicity_reweighting and 9 not in hel_order:
            nhel = hel_dict[tuple(hel_order)]

        else:
            nhel = -1
        pdg = self._pdg_for_me_call(event, orig_order, all_p[0], relevant_model)

        # the permutations of all_p differ in their final state only: the
        # incoming legs, still lab-frame here, say which beam is which leg
        self.set_event_beampol(module, event, all_p[0], pdg, len(orig_order[0]),
                               virtual=is_virtual_tag or 'virt' in base,
                               crossed=flav_idx is not None)

        # aMC@NLO writes its LHE with the partons on the Monte-Carlo mass shell
        # (add_write_info.f, put_on_MC_mshell_in / put_on_MC_mshell_Hevout)
        # while these matrix elements are massless ones. Undo that on both
        # sides before the momenta are handed over -- and before any boost,
        # which is what turns the O(m^2/shat) mismatch into an O(1) one. See
        # lhe_parser.project_massless_partons.  The projection is for the
        # matrix-element call only: it works on the copy get_momenta handed
        # back, so the event that is rewritten to the LHE keeps its own
        # (massive) momenta and only the weights move.
        n_ini = len(orig_order[0])
        all_p = [lhe_parser.project_massless_partons(
                     p, pdg, relevant_model or self.model, n_initial=n_ini)
                 for p in all_p]

        if soft_vector is not None:
            # k rides along with the momenta through the boost, so that the
            # library sees it in the frame of the momenta it is handed
            all_p = [list(p) + [tuple(soft_vector)] for p in all_p]

        #boosting the event
        all_p = self.method_boost_event(event, all_p, orig_order, hypp_id)

        soft_k = []
        if soft_vector is not None:
            n_ext = len(orig_order[0]) + len(orig_order[1])
            if any(len(p) != n_ext + 1 for p in all_p):
                # a boost of the new hypothesis set by 'change boost' re-reads
                # the momenta from the event
                raise SoftEikonalUnavailable('the momenta are boosted by a '
                                             'user function')
            soft_k = [p[-1] for p in all_p]
            all_p = [list(p[:-1]) for p in all_p]
            if not hasattr(module, 'set_eikonal'):
                raise SoftEikonalUnavailable('the library %s has no colour-'
                                             'linked Borns' % base)
        
        if self.options['identical_particle_in_prod_and_decay'] == 'crash':
            if len(all_p) > 1:
                raise Exception("Ambiguous particle in production and decay. crash as requested by \'identical_particle_in_prod_and_decay\'")

        me_value = 0
        for ip, p in enumerate(all_p):
            pold = list(p)
                                   
            p = self.invert_momenta(p)
            pid = self.get_procid(orig_order)
            
            if not scale2:
                # mu_R: the mur of the <scales> tag when the event has one
                # (mg7), else SCALUP, which holds mu_F
                if hasattr(event, 'get_ren_scale'):
                    scale2 = event.get_ren_scale()**2
                elif hasattr(event, 'scale'):
                    scale2 = event.scale**2
                else:
                    scale2 = 0
            me_scale2 = scale2**2 if base in self.scale2_is_rooted else scale2

            with misc.chdir(Pdir):
                with misc.stdchannel_redirected(sys.stdout, os.devnull):
                    if soft_k:
                        module.set_eikonal(soft_k[ip], 1)
                        ncall = module.get_eikonal_ncall()
                    try:
                        if flav_idx is None:
                            new_value = module.smatrixhel(pdg, pid, p, alphas, me_scale2, nhel)
                        else:
                            # folded crossing: name the matrix element by its slot
                            # and the process by the extended flavor index the
                            # event was resolved to (build_cross_resolve), rather
                            # than by its PDG codes. NPDG is f2py-derived from p.
                            new_value = module.smatrixhel_idx(procindex, flav_idx, p,
                                                        alphas, me_scale2, nhel)
                    finally:
                        if soft_k:
                            module.set_eikonal([0., 0., 0., 0.], 0)
                    if soft_k and module.get_eikonal_ncall() == ncall:
                        # the matrix element has no EIK_HOOK: the call gave
                        # the Born
                        raise SoftEikonalUnavailable('no colour-linked Borns '
                                    'for %s in %s' % (pdg, base))
                    #misc.sprint(new_value)
                    # NaN: no matrix element of the module serves these PDG
                    # codes (its ERROR line goes to the silenced stdout)
                    if new_value == 0 or (isinstance(new_value, float)
                                          and math.isnan(new_value)):
                        raise Exception("Invalid matrix element")
            # for loop we have also the stability status code
            if isinstance(new_value, tuple):
                new_value, code = new_value
                #if code points instability -> returns 0
                hundred_value = (code % 1000) //100
                if hundred_value in [4]:
                    new_value = 0.
            if self.options["identical_particle_in_prod_and_decay"] == "average":
                me_value += new_value
            elif self.options["identical_particle_in_prod_and_decay"] == "max":
                if abs(new_value) > abs(me_value):
                    me_value = new_value
            else: 
                raise Exception("not valid option")

        if self.options["identical_particle_in_prod_and_decay"] == "average":
            return me_value / len(all_p)        
        else:
            return me_value
        

    def missing_matrix_element(self, tag):
        """The matrix element of an event whose initial/final state tag is not
        in the new hypothesis: 0 if the user allows it, stop otherwise"""

        if self.options['allow_missing_finalstate']:
            return 0.0
        message = ('The following initial/final state %s can not be found in '
                   'the new model/process. If you want to set the weights of '
                   'such events to zero use "change allow_missing_finalstate '
                   'True"' % (tag,))
        logger.critical(message)
        raise Exception(message)

    def get_library(self, Pdir, hypp_id):
        """The f2py library of the SubProcesses directory Pdir"""

        base = os.path.basename(os.path.dirname(Pdir))
        # rw_me and rw_mevirt have one module per parameter set (2: original,
        # 3: new); the second-library directories (rw_me_<N>, rw_mevirt_<N>)
        # only have module 2, which carries the new parameters.
        if base in ['rw_me', 'rw_mevirt']:
            return self.f2pylib[(base, 2+hypp_id)]
        return self.f2pylib[(base, 2)]

    def serves_flavors(self, module, phys_tag, order=None):
        """Whether a matrix element of the f2py library has the physical
        initial/final state phys_tag in its flavor table (without its folded
        crossings). With flavor grouping an entry of id_to_path only says that
        the merged codes exist: g b > z b has those of g q > z q / b. True when
        the library can not tell (no GET_PDG_FOR_FLAVOR in it).
        order: only the matrix elements of this slot (LegOrder.slot)."""

        prefixes = self.get_serving_prefixes(module, phys_tag, order)
        return prefixes is None or bool(prefixes)

    def get_serving_prefixes(self, module, phys_tag, order=None):
        """The prefixes of the matrix elements of serves_flavors, None when
        the library can not tell"""

        key = (module, phys_tag, getattr(order, 'slot', None))
        if key not in self.served_flavors:
            self.served_flavors[key] = self._get_serving_prefixes(
                module, phys_tag, order)
        return self.served_flavors[key]

    def check_same_slot(self, event, module, phys_tag, order):
        """Refuse an event that several matrix elements of the slot `order`
        can give with other decays (h > z z and h > z a, with z > e+ e- and
        a > e+ e-, in one definition): the library can not be asked for one of
        them. See number_processes for the ones it can be asked for."""

        decays = getattr(order, 'decays', None)
        if not decays or len(decays) == 1:
            return
        prefixes = self.get_serving_prefixes(module, phys_tag, order) or []
        if len(set(order.get_decay_content(prefix) for prefix in prefixes
                   if prefix in decays)) > 1:
            raise Exception('Several decays of one process definition give the '
                'same particles, and the reweighting can not tell them apart. '
                'Please write one definition (add process) for each of them.'
                '\n%s' % event)

    @staticmethod
    def get_flavor_prefixes(module):
        """The prefixes of the matrix elements of a f2py library, the ones that
        get_prefix does not list (same_pdg_info of the exporter) included"""

        return [name[len('py_'):-len('get_flavor_layout')] for name in
                dir(module) if name.startswith('py_') and
                name.endswith('get_flavor_layout')]

    @staticmethod
    def get_flavor_rows(module, prefix):
        """The physical pdg codes of the flavors of a matrix element"""

        nflav = int(getattr(module, 'py_%sget_flavor_layout' % prefix)()[0])
        get_pdg = getattr(module, 'py_%sget_pdg_for_flavor' % prefix)
        return [[int(pdg) for pdg in get_pdg(flav)]
                for flav in range(1, nflav + 1)]

    def set_order_flavors(self, order, module, merged_map):
        """Give to `order` (a LegOrder with decays) the flavors of its matrix
        elements, to place the quarks of an event without the resonances.
        Beams with the same code can be in any order."""

        if not merged_map or not getattr(order, 'decays', None) or \
                                                    order.flavors is not None:
            return
        merged = self.revert_merged_groups()
        codes = order[0] + order[1]
        order.flavors = {}
        for prefix in order.decays:
            if prefix not in self.get_flavor_prefixes(module):
                continue
            rows = set(tuple(pdg if abs(code) in merged else 0
                             for pdg, code in zip(row, codes))
                       for row in self.get_flavor_rows(module, prefix))
            if len(order[0]) == 2 and order[0][0] == order[0][1]:
                rows.update([(row[1], row[0]) + row[2:] for row in rows])
            order.flavors[prefix] = rows

    def _get_serving_prefixes(self, module, phys_tag, order=None):
        """get_serving_prefixes, without its cache"""

        if not hasattr(module, 'get_prefix') or \
                not hasattr(module, 'get_pdg_order'):
            return None
        merged = self.revert_merged_groups()
        ninitial = 1 if self.is_decay else 2
        prefixes = self.get_flavor_prefixes(module)
        listed = [bytes(name).decode(errors='ignore').strip().lower()
                  for name in module.get_prefix()]
        if not set(listed).issubset(prefixes):
            return None
        # the processes of a prefix with other codes than its flavor table
        entries = {}
        slot = getattr(order, 'slot', None)
        for i, (prefix, pdgs) in enumerate(zip(listed,
                                               module.get_pdg_order()[0]), 1):
            if slot in (None, i):
                entries.setdefault(prefix, []).append(
                                                 [int(p) for p in pdgs if p])
        if slot is not None:
            prefixes = order.prefixes or list(entries)
        return [prefix for prefix in prefixes if any(
                    self.pdgs_match_event(
                        [r if abs(c) in merged else c
                         for r, c in zip(row, codes)],
                        ninitial, phys_tag, merged)
                    for row in self.get_flavor_rows(module, prefix)
                    for codes in entries.get(prefix, []) or [row])]

    def find_matrix_elements(self, tag, phys_tag, id_to_path, cross_resolve,
                             hypp_id=None, event=None):
        """[(orig_order, Pdir, hel_dict, procindex, flav_idx)] of the matrix
        elements that can evaluate an event of (merged) tag `tag` and physical
        tag `phys_tag`, among `id_to_path` and the crossings folded into it
        (`cross_resolve`, see build_cross_resolve); empty when there is none.
        procindex and flav_idx are None unless the event is a folded crossing.

        A matrix element with the (merged) codes of the event may not have its
        flavors (see serves_flavors, for the libraries of hypp_id; None: not
        checked). A folded crossing can have them; if none does, the event is
        not in this hypothesis. If several do, the resonances of the event
        tell which one it is, see choose_matrix_elements.

        The folded crossing is looked up BEFORE the legacy get_crossing_tag.
        That one matches the event's merged all-leg multiset, which a crossed
        q q~ pair leaves unchanged (u d~ > w+ g g and g g > w+ q q~ are both
        {81,-81,24,21,21}), so it would claim such a folded event for the base
        and evaluate it through get_all_momenta's sign flips -- which cannot
        move a gluon across (ValueError) and keep the base's spin and colour
        averages -- instead of through the crossing the generation folded. The
        legacy lookup also searches `id_to_path` only: the second hypothesis'
        must not fall back on the original matrix elements, whose library is
        not even loaded with the second card (load_module stops at MENUM=2)."""

        def get_slots(tag):
            order, Pdir, hel = id_to_path[tag]
            return [(slot, Pdir, slot_hel, None, None) for slot, slot_hel in
                    self.shared_tags.get((Pdir, tag), [(order, hel)])]

        found = get_slots(tag) if tag in id_to_path else []
        if hypp_id is not None:
            found = [one for one in found if self.serves_flavors(
                self.get_library(one[1], hypp_id), phys_tag, one[0])]
            for order, Pdir, _, _, _ in found:
                self.check_same_slot(event, self.get_library(Pdir, hypp_id),
                                     phys_tag, order)
        found += self.get_folded_crossings(tag, phys_tag, cross_resolve)
        if not found and tag not in id_to_path and \
                                not (cross_resolve and tag in cross_resolve):
            cross_tag = self.get_crossing_tag(tag, id_to_path)
            if cross_tag:
                found = get_slots(cross_tag)
        if len(found) > 1 and event is not None:
            found = self.choose_matrix_elements(found, event, hypp_id)
        return found

    def choose_matrix_elements(self, found, event, hypp_id=None):
        """The ones of `found` (see find_matrix_elements) that `event` can be:
        those whose decays the event has, e+ e- > z h and not e+ e- > z z for
        ta+ ta- ta+ ta- with a z and a h line, and among them the ones with
        most decays, then with the fewest lines in the event of a particle
        that they do not have. A matrix element without decays fits every
        event, but an event with the decays of another one is for the latter.

        For an event without the resonances: with 'change keep_ordering True'
        the one in the order of the event. Then the ones that have the
        helicities of the event (e+ e- > z{0} h and e+ e- > z{T} h).

        Several are left if nothing tells which one it is. The same subprocess
        is given once."""

        if self.use_eventid:
            found = self.choose_process_number(found, event)
        rank = []
        for order, Pdir, _, _, flav_idx in found:
            decays = getattr(order, 'decays', None)
            if not decays:
                rank.append((0, 0))
                continue
            merged_map = self.get_merged_map(order)
            if flav_idx is None and hypp_id is not None:
                self.set_order_flavors(order, self.get_library(Pdir, hypp_id),
                                       merged_map)
            if not event.has_decays(order, merged_map):
                rank.append((-1, 0))
                continue
            mothers = set(abs(mother) for chain in decays.values()
                          for mother, _ in chain)
            rank.append((max(len(chain) for chain in decays.values()),
                         -sum(1 for part in event if part.status == 2 and
                              abs(part.pid) not in mothers)))
        best = max(rank)
        if best[0] == 0 and (-1, 0) in rank and not self.warned_no_decay:
            self.warned_no_decay = True
            logger.warning('Events without the lines of the decaying particles '
                           'are reweighted with the process without decay that '
                           'has the same initial/final state.')
        found = [one for one, value in zip(found, rank) if value == best]
        if best[0] == -1 and self.keep_ordering:
            found = [one for one in found if event.has_order(
                         one[0], self.get_merged_map(one[0]))] or found
        if len(found) > 1 and self.helicity_reweighting:
            found = [one for one in found
                     if self.has_helicity(event, one)] or found

        # One definition has each subprocess once: the same decays and the
        # same polarisations are the same subprocess (v{0} v{T} with v = w+ z
        # gives w+{0} z{T} and z{0} w+{T})
        different = {}
        for one in found:
            order, _, _, _, flav_idx = one
            decays = getattr(order, 'decays', None) or {}
            key = (getattr(order, 'procid', None),
                   tuple(sorted(order.get_decay_content(prefix)
                                for prefix in decays)),
                   # the codes of the legs do not give the flavors
                   order.slot if decays and flav_idx is None else None,
                   None if decays else self.get_event_states(event, order))
            different.setdefault(key, one)
        return list(different.values())

    def get_event_states(self, event, order):
        """The helicity states that the matrix element `order` has for each
        particle of the event, without the order of the legs: they tell the
        polarisations apart. None when they are not known."""

        states = getattr(order, 'states', None)
        if not states:
            return None
        try:
            mapping, _ = event.get_mapping(order,
                                        merged_map=self.get_merged_map(order))
        except ValueError:
            return None # legacy crossing (get_crossing_tag)
        return tuple(sorted(
            (part.status, part.pid, states[mapping[pos]]) for pos, part in
            enumerate(part for part in event if abs(part.status) == 1)))

    def choose_process_number(self, found, event):
        """'change use_eventid True': the ones of `found` with the process
        number of the event. The 0 of the mg7 events is not a process number:
        it is not the @0 of a definition."""

        numbers = [getattr(one[0], 'number', None) for one in found]
        chosen = [one for one, number in zip(found, numbers)
                  if number == event.ievent]
        if event.ievent == 0 and \
                        'mg7runcard' in (getattr(self, 'banner', None) or {}):
            raise Exception("'change use_eventid True': the mg7 events do not "
                'have the process number of the matrix element that gives them '
                '(0 for all of them, here for one of %s). Please remove this '
                'line of the reweight_card.\n%s' % (', '.join(
                    '@%s' % number for number in
                    misc.make_unique(numbers)), event))
        if not chosen:
            raise Exception("'change use_eventid True': the process number of "
                'an event (%s) is not one of the matrix elements that have its '
                'initial/final state (%s). Please remove this line of the '
                'reweight_card.\n%s' % (event.ievent, ', '.join(
                    '@%s' % number for number in
                    misc.make_unique(numbers)), event))
        return chosen

    def has_helicity(self, event, one):
        """Whether `one` of the matrix elements of find_matrix_elements has the
        helicities of the event"""

        order, _, hel_dict, _, _ = one
        helicities = event.get_helicity(order,
                                        merged_map=self.get_merged_map(order),
                                        decay_chain=not self.keep_ordering)
        return 9 in helicities or tuple(helicities) in hel_dict

    def get_procid(self, order):
        """The process number to ask to the library for the legs `order`, -1
        when there is one matrix element with these particles"""

        return order.procid if getattr(order, 'shared', False) else -1

    def get_crossing_tag(self, tag, id_to_path=None):
        """find if using crossing symmetry allow to find the correct tag and return the associated tag
        (a key of `id_to_path`, self.id_to_path by default)"""

        if id_to_path is None:
            id_to_path = self.id_to_path
        # get list of possible crossing tag
        # id_to_path is not uniformly keyed: the NLO path also stores the
        # virtual matrix element under ((initial, final), 'V'), so t[1] can be a
        # string rather than a list of PDGs. Only a plain (initial, final) pair
        # can carry a crossing, so skip anything else instead of trying to sort
        # a string against a tuple (and keep the keys aligned with what is kept).
        crossing_tag = []
        keys = []
        for t in id_to_path.keys():
            try:
                crossing_tag.append(
                    tuple([int(x) for x in sorted(list(t[0]) + list(t[1]))]))
            except (TypeError, ValueError):
                continue
            keys.append(t)

        mytag = list(tag[0])+list(tag[1])
        if self.revert_merged:
            for i in range(len(mytag)):
                if mytag[i] in self.revert_merged:
                    mytag[i] = self.revert_merged[mytag[i]]
                elif -mytag[i] in self.revert_merged:
                    mytag[i] = -self.revert_merged[-mytag[i]]
        mytag.sort()
        mytag=tuple(mytag)
        nb_found = crossing_tag.count(mytag)
        if nb_found == 0 :
            return None
        elif nb_found > 1:
            raise Exception('more than one cross-matrix element found')
        else:
            index = crossing_tag.index(mytag)
        return keys[index]




    @staticmethod
    def boost_momenta_to_rest_frame(momenta, pboost, rest_leg=None):
        """``momenta`` -- (E, px, py, pz) in the matrix element's leg order --
        boosted into the rest frame of ``pboost``; the convention of
        ``Event.boost``. ``rest_leg`` (0-based) is forced to exactly zero
        three-momentum: HELAS picks the frame's z axis as quantisation axis
        only for a momentum that is exactly at rest, and the boost arithmetic
        leaves ~1e-14 (see boost_to_frame in Template/LO/SubProcesses/genps.f).
        """
        if pboost.mass_sqr <= 1e-10 * pboost.E ** 2:
            # a light-like (e.g. a single massless leg) system has no rest
            # frame: FourMomentum.boost would divide by its zero mass
            raise madgraph.InvalidCmd(
                "The frame asked for (me_frame / boost choice) is the rest "
                "frame of a massless system (m^2 = %g GeV^2): it does not "
                "exist. Select massive legs, or several legs." % pboost.mass_sqr)
        neg = lhe_parser.FourMomentum(pboost.E, -pboost.px, -pboost.py,
                                      -pboost.pz)
        out = []
        for mom in momenta:
            new = lhe_parser.FourMomentum(mom).boost(neg)
            out.append((new.E, new.px, new.py, new.pz))
        if rest_leg is not None:
            out[rest_leg] = (out[rest_leg][0], 0., 0., 0.)
        return out

    @classmethod
    def boost_momenta_to_me_frame(cls, momenta, nb_initial, selected):
        """madevent's ``boost_to_frame``: ``momenta`` (lab frame, matrix
        element's leg order) in the rest frame of the legs ``selected``
        (counted from 1), a single one exactly at rest.

        For a collision that frame is reached by a boost along z, to zero
        rapidity of the selected legs, and then a transverse one
        (get_me_frame_boosts in Template/Common/Source/impose_frame_rest.f),
        which lands in the same frame whichever frame along the beam it
        starts from -- the lab here, the partonic CM in madevent. A single
        boost from either would not: two boosts along different directions
        compose to a boost *and* a rotation (Wigner), and the quantisation
        axis of a single leg at rest turns with it -- by 25 degrees already
        for a W of pT = 100 GeV in a partonic CM at rapidity 1. A decay has
        no beam: its frame is a single boost from the rest frame of the
        decaying particle, the frame madevent works in.
        """
        rest_leg = selected[0] - 1 if len(selected) == 1 else None
        if nb_initial != 2:
            pinit = lhe_parser.FourMomentum()
            for i in range(nb_initial):
                pinit += lhe_parser.FourMomentum(momenta[i])
            rest = cls.boost_momenta_to_rest_frame(momenta, pinit)
            pboost = lhe_parser.FourMomentum()
            for n in selected:
                pboost += lhe_parser.FourMomentum(rest[n - 1])
            return cls.boost_momenta_to_rest_frame(rest, pboost, rest_leg)
        pboost = lhe_parser.FourMomentum()
        for n in selected:
            pboost += lhe_parser.FourMomentum(momenta[n - 1])
        along_z = cls.boost_momenta_to_rest_frame(
            momenta, lhe_parser.FourMomentum(pboost.E, 0., 0., pboost.pz))
        transverse = lhe_parser.FourMomentum(
            math.sqrt((pboost.E - pboost.pz) * (pboost.E + pboost.pz)),
            pboost.px, pboost.py, 0.)
        return cls.boost_momenta_to_rest_frame(along_z, transverse, rest_leg)

    def get_me_frame(self, n_incoming, n_external):
        """The legs -- counted from 1, in the matrix element's order -- whose
        rest frame the events' own matrix element was evaluated in, from the
        run_card of the banner. None when that is the rest frame of the
        incoming system (the partonic centre of mass of a collision), which
        the zboost branch of method_boost_event reaches on its own; [] when
        the matrix element saw the momenta unboosted, mg7's default.

        me_frame is read rather than frame_id. frame_id is a system parameter,
        computed only when the include files are written, so a run_card read
        back from an LHE banner keeps its default 6 whatever me_frame says --
        a polarised sample was reweighted in the partonic centre of mass. An
        mg7 banner has no frame_id at all, and there [] means no boost:
        madspace evaluates the matrix element on the lab-frame momenta it
        writes out, not in madevent's partonic centre of mass.
        """
        run_card = self.banner.run_card
        if isinstance(run_card, banner.RunCardMG7):
            me_frame = list(run_card['beam']['me_frame'])
            if not me_frame:
                return []
        elif 'me_frame' in run_card:
            me_frame = list(run_card['me_frame'])
            # madevent and aMC@NLO skip [1, 2] (frame_id 6) outright, decays
            # included: their matrix element is handed momenta already in
            # the partonic centre of mass, or the decaying particle's rest
            # frame
            if sorted(set(me_frame)) == [1, 2]:
                return None
        else:
            return None
        # madevent reads only the bits of the legs the matrix element has
        # (mapid), and with none of them selected boosts by nothing, i.e.
        # stays in the partonic centre of mass
        me_frame = sorted(set(n for n in me_frame if 1 <= n <= n_external))
        if not me_frame or me_frame == list(range(1, n_incoming + 1)):
            return None
        return me_frame

    def method_boost_event(self, event, all_p, orig_order, hypp_id):
        # For 2>N pass in the center of mass frame
        #   - required for helicity by helicity re-weighitng
        #   - Speed-up loop computation 
        
        n_incoming = len(orig_order[0])
        me_frame = None
        if not (hypp_id == 1 and self.boost_event):
            me_frame = self.get_me_frame(n_incoming, len(all_p[0]))
        if me_frame is not None:
            # The frame the events were generated in (see get_me_frame for why
            # it is read from me_frame and not frame_id). Both matrix elements
            # are evaluated in it: the weight is w_new/w_orig, and a ratio of
            # two helicity-dependent matrix elements taken in two frames means
            # nothing. A boost set explicitly for the new one ('change boost')
            # still takes precedence.
            # me_frame counts legs in the *matrix element's* order, the order
            # all_p is already in -- walking the event's own lines instead
            # picks whatever particle the LHE wrote at that place. The momenta
            # are boosted directly, like the zboost below, rather than re-read
            # from a boosted copy of the event, so the Monte-Carlo-mass
            # projection the caller applied to all_p survives the boost.
            if not me_frame:
                # mg7's default: its matrix element saw the lab-frame momenta
                return all_p
            # each assignment of the identical particles is its own guess of
            # which particle is leg n: its frame is built from its own legs
            return [self.boost_momenta_to_me_frame(p, n_incoming, me_frame)
                    for p in all_p]
        # None: the rest frame of the incoming system, i.e. the default
        # partonic-CM boost below (madevent's frame_id 6, or no leg selected)

        if (hypp_id == 1 and self.boost_event):
            if self.boost_event is not True:
                new_event = copy.deepcopy(event)
                new_event.boost(self.boost_event)
                merged_map = self.get_merged_map(orig_order)
                if self.keep_ordering:
                    new_all_p = [new_event.get_momenta(orig_order, merged_map=merged_map)]
                else:     
                    new_all_p = new_event.get_all_momenta(orig_order, merged_map=merged_map,
                                                          decay_chain=True)

                return new_all_p
            return all_p #if we arrive here, we should return the input no ?

        elif (hasattr(event[1], 'status') and event[1].status == -1) or \
        (event[1].px == event[1].py == 0.):
            p = all_p[0]
            pboost = lhe_parser.FourMomentum(p[0]) + lhe_parser.FourMomentum(p[1])
            for p in all_p:
                for i,thisp in enumerate(p):
                    p[i] = lhe_parser.FourMomentum(thisp).zboost(pboost).get_tuple()
                assert p[0][1] == p[0][2] == 0 == p[1][2] == p[1][2] == 0 
            
            return all_p
        
        else:
            return all_p


    def terminate_fortran_executables(self, new_card_only=False):
        """routine to terminate all fortran executables"""

        for (mode, production) in dict(self.calculator):
            
            if new_card_only and production == 0:
                continue            
            del self.calculator[(mode, production)]

    def do_quit(self, line):
        if self.exitted:
            return
        self.exitted = True
        
        if 'init' in self.banner:
            cross = 0 
            error = 0
            for line in self.banner['init'].split('\n'):
                split = line.split()
                if len(split) == 4:
                    cross, error = float(split[0]), float(split[1])
                    
        if not self.multicore == 'create':
            # No print of results for the multicore mode for the one printed on screen
            if self.flag_density_matrix:
                import madgraph.various.Density_functions as dens
                logger.info("Cross-section: %s +- %s pb" % (cross, error))
            else:
                if 'orig' not in self.all_cross_section:
                    logger.info('Original cross-section: %s +- %s pb' % (cross, error))
                else: 
                    logger.info('Original cross-section: %s +- %s pb (cross-section from sum of weights: %s)' % (cross, error, self.all_cross_section['orig'][0]))
                logger.info('Computed cross-section:')
                keys = list(self.all_cross_section.keys())
                keys.sort(key=lambda x: str(x))
                for key in keys:
                    if key == 'orig':
                        continue
                    logger.info('%s : %s +- %s pb' % (key[0] if not key[1] else '%s%s' % key,
                        self.all_cross_section[key][0],self.all_cross_section[key][1] ))  

        self.terminate_fortran_executables()

        if self.rwgt_dir and self.multicore == False:
            self.save_to_pickle()
        
        with misc.stdchannel_redirected(sys.stdout, os.devnull):
            for run_id in self.calculator:
                del self.calculator[run_id]
            del self.calculator
        
            
    def __del__(self):
        self.do_quit('')


    def adding_me(self, matrix_elements, path):
        """Adding one element to the list based on the matrix element"""
        

    def tree_crossing_flag(self, processes):
        """The --use_crossing option appended to every TREE definition of
        `processes` when the reweight generates its own matrix elements (see
        create_standalone_tree_directory).

        The reweight reads the crossed subprocesses folded (build_cross_resolve),
        so that they cost neither a generation nor a compilation of their own:
        ' --use_crossing=True', which is also the default of a generation, but
        stated so that the reweight does not depend on it. The modes that need
        the crossed subprocesses back as separate entries get
        ' --use_crossing=False' (appended last, so it also overrides a True
        replayed from the card):
         - 'keep_ordering' promises that the events are written in the matrix
           element's own leg order, which makes the id_to_path key
           order-sensitive; a folded crossing has no directory and hence no
           such order to promise, so a crossed event would miss the lookup.
         - the density mode evaluates py_get_density, not SMATRIX, and finds
           the matrix element and its leg order through get_pdg_order, which
           lists no folded crossing. py_get_density itself falls back to a
           folded crossing (f77_crossed_density), but only for legs in that
           crossing's own order (GET_PDG_FOR_FLAVOR) up to exchanges of
           same-code legs not in POS inside the initial or the final state,
           which this mode does not build.
         - 'use_eventid' chooses the matrix element by its process number: each
           subprocess has its own entry of get_pdg_order for it.
         - beam polarisation (polbeam1/polbeam2 of an LO run_card): SMATRIX
           weights BEAMPOL(J) with the helicity of its incoming leg J, which for
           a crossed flavor index is the base's leg, not the event's beam; the
           crossing-aware SMATRIX therefore refuses that combination with a
           Fortran STOP, which would end the whole session at the first
           crossed event. madevent folds such a process when the crossing
           does not move the polarised beam (e- u > e- u with e- u~ > e- u~),
           so the events can be polarised while the reweight folds.
        So do, whatever the card says:
         - a perturbative ([...]) definition among `processes`: the reweight
           reads its LO lines (get_LO_definition_from_NLO) unfolded, and
           create_standalone_tree_directory appends the flag to them as well
           (the [...] lines themselves are never crossed);
         - the EW Sudakov output (ewsudakovsa): it is no folding format, so the
           folded crossings would only be expanded back.
        Nothing is appended, leaving the generation as the lines ask, when a
        line already carries --use_crossing, or its deprecated alias
        --no_crossing: the proc card replays the user's own choice, and an
        explicit False is sticky for the whole definition (see
        MadGraphCmd.do_add), so it is respected as is.
        A folded generation whose crossing records come out incomplete is
        redone unfolded afterwards (see create_standalone_tree_directory).
        """
        if self.keep_ordering or self.flag_density_matrix or self.use_eventid:
            return ' --use_crossing=False'
        if self.events_beampol():
            return ' --use_crossing=False'
        if self.inc_sudakov or any('[' in proc for proc in processes):
            return ' --use_crossing=False'
        if any(arg in ('--use_crossing', '--no_crossing')
               or arg.startswith('--use_crossing=')
               for proc in processes for arg in proc.split()):
            return ''
        return ' --use_crossing=True'

    @staticmethod
    def with_crossing_flag(commandline, xflag):
        """`commandline` (';'-separated commands, get_LO_definition_from_NLO)
        with `xflag` appended to every tree 'add process' line: the others
        (define, and the [...] lines, which take the loop path and read no
        --use_crossing) are left as they are."""
        if not xflag:
            return commandline
        out = []
        for command in commandline.split(';'):
            if command.split()[:2] == ['add', 'process'] and '[' not in command:
                command = command.rstrip() + xflag + ' '
            out.append(command)
        return ';'.join(out)

    @misc.mute_logger()
    def create_standalone_tree_directory(self, data ,second=False):
        """generate the various directory for the weight evaluation"""

        mgcmd = self.mg5cmd
        path_me = data['path']
        fxfx_mode = data.get('fxfx_mode', False)
        fxfx_extra_set = data.get('fxfx_extra_set', set())
        fxfx_clean = lambda expression: re.sub(r'\[[^\]]*\]', '', expression).strip()
        # 2. compute the production matrix element -----------------------------
        has_nlo = False
        mgcmd.exec_cmd("set group_subprocesses False")

        if not second:
            logger.info('generating the square matrix element for reweighting')
        else:
            logger.info('generating the square matrix element for reweighting (second model and/or processes)')
        start = time.time()
        # The reweight matches each event's flavor to a subprocess matrix
        # element (id_to_path), and reaches a FOLDED crossed subprocess through
        # the base's crossing-aware SMATRIX (see build_cross_resolve), so it
        # asks for the folding itself: the crossed subprocesses then cost
        # neither a generation nor a compilation. See tree_crossing_flag for the
        # modes that cannot fold, and for the explicit choice it leaves alone.
        # The flag goes on every tree line, the LO lines of a perturbative
        # definition included, but never inside a [...] line: those take the
        # loop path (never crossed), which reads no --use_crossing.
        xflag = self.tree_crossing_flag(data['processes'])
        command_list = []
        numbers = [] # process number of the events of each command
        for i,proc in enumerate(data['processes']):
            if fxfx_mode:
                clean_proc = fxfx_clean(proc)
                if clean_proc not in fxfx_extra_set:
                    continue
                ordered_proc = f"{clean_proc}"
                single_cmd = "add process %s [LOonly=QCD] --ewsudakov;" % ordered_proc
                logger.info("FxFx Sudakov process: %s", single_cmd.strip(';'))
                command_list.append(single_cmd)
                continue
            numbers.append(self.get_process_number(proc, i + 1))
            if '[' not in proc:
                single_cmd = "add process %s%s ;" % (proc, xflag)
                logger.info("Process: %s", single_cmd.strip(';'))
                command_list.append(single_cmd)
            else:
                has_nlo = True
                if self.banner.get('run_card','ickkw') == 3:
                    if len(proc) == min([len(p.strip()) for p in data['processes']]):
                        single_cmd = self.get_LO_definition_from_NLO(proc, self.model, ewsudakov=self.inc_sudakov)
                    else:
                        single_cmd = self.get_LO_definition_from_NLO(proc,
                                                    self.model, real_only=True, ewsudakov=self.inc_sudakov)
                else:
                    single_cmd = self.get_LO_definition_from_NLO(proc, self.model, ewsudakov=self.inc_sudakov)
                single_cmd = self.with_crossing_flag(single_cmd, xflag)
                logger.info("Process: %s", single_cmd.strip(';'))
                command_list.append(single_cmd)

        if not command_list:
            raise Exception("No processes defined for reweighting generation.")

        command_list = first_add_process_to_generate(command_list)

        def exec_command_sequence(cmds, log_fxfx_failure=False):
            """{process number in the library: the one of the events}"""
            ends = []
            for idx, cmd in enumerate(cmds):
                try:
                    mgcmd.exec_cmd(cmd, precmd=True, errorhandling=False)
                except diagram_generation.NoDiagramException:
                    raise
                except Exception:
                    if log_fxfx_failure and fxfx_mode:
                        logger.error("FxFx Sudakov command %02d failed: %s", idx+1, cmd.strip())
                    raise
                ends.append(len(mgcmd._curr_amps))
            if fxfx_mode or self.inc_sudakov:
                return {}
            # the output generates the processes again if they have not all the
            # same gauge: do it before they get their numbers
            with misc.TMP_variable(mgcmd, '_export_format', self.sa_class):
                mgcmd.single_gauge_for_output([])
            return dict((number, numbers[definition]) for number, definition in
                        self.number_processes(mgcmd._curr_amps, ends).items())

        try:
            library_numbers = exec_command_sequence(command_list,
                                                    log_fxfx_failure=True)
        except diagram_generation.NoDiagramException:
            if fxfx_mode:
                raise
            fallback_commands = []
            for proc in data['processes']:
                if '[' not in proc:
                    raise
                # pass to virtsq=
                base, post = proc.split('[',1)
                nlo_order, post = post.split(']',1)
                if '=' not in nlo_order:
                    nlo_order = 'virt=%s' % nlo_order
                elif 'noborn' in nlo_order:
                    nlo_order = nlo_order.replace('noborn', 'virt')
                fallback_commands.append("add process %s [%s] %s;" % (base,nlo_order,post))
            fallback_commands = first_add_process_to_generate(fallback_commands)
            if fallback_commands:
                logger.info("RETRY with fallback virtual commands.")
                library_numbers = exec_command_sequence(fallback_commands)
                has_nlo = False
        except Exception as error:
            if fxfx_mode:
                logger.error("FxFx Sudakov generation aborted due to: %s", str(error))
            misc.sprint(type(error))
            raise
        
        self.path2prefix[pjoin(path_me,data['paths'][0])] = self.nb_rw
        self.nb_rw += 1
        # no --prefixf2py for the tree output: rw_me and rw_me_<N> are kept
        # apart by the name of their shared library (see compile_SubProcess_dir)
        commandline = 'output %s %s --prefix=int --density=1' % (self.sa_class, pjoin(path_me,data['paths'][0]))
        # the Borns of the NLO processes get the eikonal sum of their
        # colour-linked Borns, which rescales the soft counterterms
        # (calculate_nlo_weight)
        born_legs = self.born_multiplicities(data['processes'])
        if has_nlo and born_legs and self.sa_class == 'standalone_rw':
            commandline += ' --color_links=%s' % ','.join(
                str(n) for n in sorted(born_legs))
        if self.inc_sudakov:
            # in this case, the sudakov output format has to be changed
            commandline = 'output ewsudakovsa %s --prefix=int' % pjoin(path_me,data['paths'][0])
        mgcmd.exec_cmd(commandline, precmd=True)

        # The folded crossings are read back from the records this output wrote
        # (build_cross_resolve). A record that could not name every crossed
        # subprocess it folded (complete 0) leaves those events without a
        # matrix element, and the first of them would stop the reweighting; so
        # such a generation is redone with the crossings unfolded, which gives
        # every subprocess an entry of its own.
        incomplete = sorted(prefix for prefix, (_codes, complete) in
            self.read_crossing_records(pjoin(path_me, data['paths'][0],
                                             'SubProcesses')).items()
            if not complete)
        if incomplete and not self.inc_sudakov and \
           not any('[' in proc for proc in data['processes']) and \
           xflag != ' --use_crossing=False':
            logger.warning('Crossing symmetry folded subprocesses into %s that '
                           'the reweighting could not reach back; generating '
                           'the matrix elements again with --use_crossing=False.',
                           ', '.join(incomplete))
            unfolded = first_add_process_to_generate(
                ["add process %s --use_crossing=False ;" % proc
                 for proc in data['processes']])
            logger.info(''.join(unfolded))
            library_numbers = exec_command_sequence(unfolded)
            shutil.rmtree(pjoin(path_me, data['paths'][0]))
            mgcmd.exec_cmd(commandline, precmd=True)
        self.write_process_numbers(pjoin(path_me, data['paths'][0],
                                         'SubProcesses'), library_numbers)

        logger.info('Done %.4g' % (time.time()-start))
        self.has_standalone_dir = True
        

        # 3. Store id to directory information ---------------------------------
        if False:
            # keep this for debugging
            matrix_elements = mgcmd._curr_matrix_elements.get_matrix_elements()
            
            to_check = [] # list of tag that do not have a Pdir at creation time.
            for me in matrix_elements:
                for proc in me.get('processes'):
                    initial = []    #filled in the next line
                    final = [l.get('id') for l in proc.get('legs')\
                        if l.get('state') or initial.append(l.get('id'))]
                    order = (initial, final)
                    tag = proc.get_initial_final_ids()
                    decay_finals = proc.get_final_ids_after_decay()

                    if tag[1] != decay_finals:
                        order = (initial, list(decay_finals))
                        decay_finals.sort()
                        tag = (tag[0], tuple(decay_finals))
                    Pdir = pjoin(path_me, data['paths'][0], 'SubProcesses', 
                                    'P%s' % me.get('processes')[0].shell_string())

                    if not os.path.exists(Pdir):
                        to_check.append(tag)
                        continue                        
                    if tag in data['id2path']:
                        if not Pdir == data['id2path'][tag][1]:
                            misc.sprint(tag, Pdir, data['id2path'][tag][1])
                            raise self.InvalidCmd('2 different process have the same final states. This module can not handle such situation')
                        else:
                            continue
                    # build the helicity dictionary
                    hel_nb = 0
                    hel_dict = {9:0} # unknown helicity -> use full ME
                    for helicities in me.get_helicity_matrix():
                        hel_nb +=1 #fortran starts at 1
                        hel_dict[tuple(helicities)] = hel_nb

                    data['id2path'][tag] = [order, Pdir, hel_dict]        
    
            for tag in to_check:
                if tag not in self.id_to_path:
                    logger.warning("no valid path for %s" % (tag,))
                    #raise self.InvalidCmd, "no valid path for %s" % (tag,)
        
        # 4. Check MadLoopParam for Loop induced
        if os.path.exists(pjoin(path_me, data['paths'][0], 'Cards', 'MadLoopParams.dat')):
            MLCard = banner.MadLoopParam(pjoin(path_me, data['paths'][0], 'Cards', 'MadLoopParams.dat'))
            MLCard.set('WriteOutFilters', False)
            MLCard.set('UseLoopFilter', False)
            MLCard.set("DoubleCheckHelicityFilter", False)
            MLCard.set("HelicityFilterLevel", 0)
            MLCard.write(pjoin(path_me, data['paths'][0], 'SubProcesses', 'MadLoopParams.dat'),
                        pjoin(path_me, data['paths'][0], 'Cards', 'MadLoopParams.dat'), 
                        commentdefault=False)
            
            #if self.multicore == 'create':
            #    print "compile OLP", data['paths'][0]
            #    misc.compile(['OLP_static'], cwd=pjoin(path_me, data['paths'][0],'SubProcesses'),
            #                 nb_core=self.mother.options['nb_core'])
        
        if os.path.exists(pjoin(path_me, data['paths'][1], 'Cards', 'MadLoopParams.dat')):
            if self.multicore == 'create':
                print("compile OLP", data['paths'][1])
                # It is potentially unsafe to use several cores, We limit ourself to one for now
                # n_cores = self.mother.options['nb_core']
                n_cores = 1
                misc.compile(['OLP_static'], cwd=pjoin(path_me, data['paths'][1],'SubProcesses'),
                            nb_core=self.mother.options['nb_core'])
                
        return has_nlo

                
    @misc.mute_logger()
    def create_standalone_virt_directory(self, data ,second=False):
        """generate the various directory for the weight evaluation"""
                
        mgcmd = self.mg5cmd
        path_me = data['path'] 
        # Do not pass here for LO/NLO_tree
        start = time.time()
        commandline=''
        numbers = []
        for i, proc in enumerate(data['processes']):
            if '[' not in proc:
                pass
            else:
                numbers.append(self.get_process_number(proc, i + 1))
                proc = proc.replace('[', '[ virt=')
                commandline += "add process %s ;" % proc
        commandline = re.sub(r'@\s*\d+', '', commandline)
        # deactivate golem since it creates troubles
        old_options = dict(mgcmd.options)
        if mgcmd.options['golem']:
            logger.info(" When doing NLO reweighting, MadGraph7 cannot use the loop reduction algorithms Golem")
        mgcmd.options['golem'] = None            
        commandline = commandline.replace('add process', 'generate',1)
        logger.info(commandline)
        mgcmd.exec_cmd(commandline, precmd=True)
        commandline = 'output standalone_rw %s --prefix=int -f --prefixf2py=%i ' % (pjoin(path_me, data['paths'][1]), self.nb_rw)
        self.path2prefix[pjoin(path_me,data['paths'][1])] = self.nb_rw
        self.nb_rw += 1
        mgcmd.exec_cmd(commandline, precmd=True) 
        # without their @N the definitions are numbered 1, 2, ...
        self.write_process_numbers(pjoin(path_me, data['paths'][1],
                                         'SubProcesses'),
                                   dict(enumerate(numbers, 1)))
        
        #put back golem to original value
        mgcmd.options['golem'] = old_options['golem']
        # update make_opts

        if not mgcmd.options['lhapdf']:
            raise Exception("NLO reweighting requires LHAPDF to work correctly")

        # Download LHAPDF SET
        if any(self.get_lpp()):
            common_run_interface.CommonRunCmd.install_lhapdf_pdfset_static(\
                mgcmd.options['lhapdf'], None, self.banner.run_card.get_lhapdf_id())
        
        # now store the id information             
        if False:
            # keep it for debugging purposes
            matrix_elements = mgcmd._curr_matrix_elements.get_matrix_elements()            
            for me in matrix_elements:
                for proc in me.get('processes'):
                    initial = []    #filled in the next line
                    final = [l.get('id') for l in proc.get('legs')\
                        if l.get('state') or initial.append(l.get('id'))]
                    order = (initial, final)
                    tag = proc.get_initial_final_ids()
                    decay_finals = proc.get_final_ids_after_decay()

                    if tag[1] != decay_finals:
                        order = (initial, list(decay_finals))
                        decay_finals.sort()
                        tag = (tag[0], tuple(decay_finals))
                    Pdir = pjoin(path_me, data['paths'][1], 'SubProcesses', 
                                    'P%s' % me.get('processes')[0].shell_string())
                    assert os.path.exists(Pdir), "Pdir %s do not exists" % Pdir                        
                    if (tag,'V') in data['id2path']:
                        if not Pdir == data['id2path'][(tag,'V')][1]:
                            misc.sprint(tag, Pdir, self.id_to_path[(tag,'V')][1])
                            raise self.InvalidCmd('2 different process have the same final states. This module can not handle such situation')
                        else:
                            continue
                    # build the helicity dictionary
                    hel_nb = 0
                    hel_dict = {9:0} # unknown helicity -> use full ME
                    for helicities in me.get_helicity_matrix():
                        hel_nb +=1 #fortran starts at 1
                        hel_dict[tuple(helicities)] = hel_nb

                    data['id2path'][(tag,'V')] = [order, Pdir, hel_dict]

    def create_density_tree_directory(self, data, processes, out_dirname, label):
        """Generate a standalone directory for density matrix evaluation."""
        if not processes:
            return False

        mgcmd = self.mg5cmd
        path_me = data['path']
        out_path = pjoin(path_me, out_dirname)
        if os.path.exists(out_path):
            try:
                shutil.rmtree(out_path)
            except Exception as error:
                misc.sprint('fail to rm density dir:', error)
                pass

        density_clean = lambda expression: re.sub(r'\[[^\]]*\]', '', expression).strip()
        mgcmd.exec_cmd("set group_subprocesses False")
        command_list = []
        for proc in processes:
            clean_proc = density_clean(proc)
            if not clean_proc:
                continue
            command_list.append("add process %s ;" % clean_proc)

        if not command_list:
            return False

        command_list = first_add_process_to_generate(command_list)

        for cmd in command_list:
            mgcmd.exec_cmd(cmd, precmd=True, errorhandling=False)

        commandline = 'output %s %s --prefix=int' % (self.sa_class, out_path)
        mgcmd.exec_cmd(commandline, precmd=True)
        self.write_card_atomically(pjoin(out_path, 'Cards', 'param_card.dat'),
                                   self.banner['slha'])
        logger.info('Density output (%s) written to %s', label, out_path)
        return True

    def load_interface_model(self, second=False):
        data={}
        if not second:
            data['paths'] = ['rw_me', 'rw_mevirt']
            # model
            info = self.banner.get('proc_card', 'full_model_line')
            if '-modelname' in info:
                data['mg_names'] = False
            else:
                data['mg_names'] = True
            data['model_name'] = self.banner.get('proc_card', 'model')
            #processes
            data['processes'] = [line[9:].strip() for line in self.banner.proc_card
                    if line.startswith('generate')]
            data['processes'] += [' '.join(line.split()[2:]) for line in self.banner.proc_card
                        if re.search(r'^\s*add\s+process', line)]  
            #object_collector
            #self.id_to_path = {}
            #data['id2path'] = self.id_to_path
        else:
            for key in list(self.f2pylib.keys()):
                if 'rw_me_%s' % self.nb_library in key[0]:
                    del self.f2pylib[key]
                
            self.nb_library += 1
            data['paths'] = ['rw_me_%s' % self.nb_library, 'rw_mevirt_%s' % self.nb_library]


            # model
            if self.second_model:
                data['mg_names'] = True
                if ' ' in self.second_model:
                    args = self.second_model.split()
                    if '--modelname' in args:
                        data['mg_names'] = False
                    data['model_name'] = args[0]
                else:
                    data['model_name'] = self.second_model
            else:
                # The 'set' and 'define' lines of the proc_card are executed
                # again below: 'set gauge unitary' unloads a model supporting
                # only the Feynman gauge (e.g. loop_qcd_qed_sm*) and 'define'
                # then imports sm. Reload the original model explicitly.
                info = self.banner.get('proc_card', 'full_model_line')
                data['mg_names'] = '-modelname' not in info
                data['model_name'] = self.banner.get('proc_card', 'model')
            #processes
            if self.second_process:
                data['processes'] = self.second_process
            else:
                data['processes'] = [line[9:].strip() for line in self.banner.proc_card
                                if line.startswith('generate')]
                data['processes'] += [' '.join(line.split()[2:]) 
                                        for line in self.banner.proc_card
                                        if re.search(r'^\s*add\s+process', line)]
            #object_collector
            #self.id_to_path_second = {}   
            #data['id2path'] = self.id_to_path_second 

        #if not self.keep_ordering:
        #    for i,line in enumerate(data['processes']):
        #        data['processes'][i] = '%s --use_crossing=False' % line
            
        # FxFx EW Sudakov: add the clustered final states catalogued from the events.
        fxfx_clean = lambda expression: re.sub(r'\[[^\]]*\]', '', expression).strip()
        extra_processes = []
        fxfx_extra_set = set()
        fxfx_mode = (not second) and self.inc_sudakov and self._needs_fxfx_cluster_catalogue()
        if fxfx_mode:
            extra_processes = self._get_fxfx_extra_processes()
            if extra_processes:
                existing = set(data['processes'])
                for proc in extra_processes:
                    if proc in existing:
                        continue
                    data['processes'].append(proc)
                    existing.add(proc)
                logger.info('Added %d FxFx clustered final-state processes for Sudakov reweighting',
                            len(extra_processes))
                fxfx_extra_set = set(fxfx_clean(proc) for proc in extra_processes)

        data['fxfx_mode'] = fxfx_mode
        data['fxfx_extra_set'] = fxfx_extra_set

        # Decay processes of the decay density matrices, from the same
        # catalogue. The production matrices come from the Sudakov kernel.
        density_decay_processes = []
        if fxfx_mode:
            density_decay_processes = self._get_fxfx_density_decay_processes()
            if density_decay_processes:
                logger.info('Added %d decay processes for density matrices',
                            len(density_decay_processes))
        data['density_decay_processes'] = density_decay_processes

        # 0. clean previous run ------------------------------------------------
        if not self.rwgt_dir:
            path_me = self.me_dir
        else:
            path_me = self.rwgt_dir
        data['path'] = path_me

        for i in range(2):
            pdir = pjoin(path_me,data['paths'][i])
            if os.path.exists(pdir):
                try:
                    shutil.rmtree(pdir)
                except Exception as error:
                    misc.sprint('fail to rm rwgt dir:', error) 
                    pass 

        # 1. prepare the interface----------------------------------------------
        mgcmd = self.mg5cmd
        complex_mass = False  
        has_cms = re.compile(r'''set\s+complex_mass_scheme\s*(True|T|1|true|$|;)''')
        for line in self.banner.proc_card:
            # 'set gauge X' is run: the matrix elements must be the ones of
            # the sample; the automatic choice stays off (auto_gauge False)
            if line.startswith('set') and \
                                    line.split()[:2] != ['set', 'auto_gauge']:
                try:
                    mgcmd.exec_cmd(line, printcmd=False, precmd=False,
                                   postcmd=False)
                except madgraph.InvalidCmd:
                    # A proc card can carry a `set` that is no MG5 option --
                    # an answer to a launch card question (`set width 6
                    # auto`) was written into it before those were kept
                    # out.  It says nothing about the process: skip it.
                    logger.debug('proc card line ignored: %s', line)
                    continue
                if has_cms.search(line):
                    complex_mass = True
            elif line.startswith('define'):
                try:
                    mgcmd.exec_cmd(line, printcmd=False, precmd=False, postcmd=False)
                except madgraph.InvalidCmd:
                    pass 
                        
        if self.keep_tchannel_width(self.banner):
            mgcmd.options['zerowidth_tchannel'] = False

        # 1. Load model---------------------------------------------------------  
        if  not data['model_name'] and not second:
            raise self.InvalidCmd('Only UFO model can be loaded in this module.')
        elif data['model_name']:
            # the EW scheme of the process card belongs to the original model; a second model
            # (change model) keeps its own scheme
            asked_scheme = ew_scheme = maybe_lost = None
            if not (second and self.second_model):
                asked_scheme, ew_scheme, maybe_lost = self.get_ew_scheme(self.banner.proc_card)
            self.load_model(data['model_name'], data['mg_names'], complex_mass, ew_scheme)
            if ew_scheme and self.lost_ew_scheme(maybe_lost):
                ew_scheme = None
                self.load_model(data['model_name'], data['mg_names'], complex_mass)
            if asked_scheme != ew_scheme:
                logger.warning('The sample does not have the EW scheme of `set EWscheme %s`: the'
                               ' generation loaded the model again after that line. The'
                               ' reweighting uses the scheme of the sample.', asked_scheme)
            modelpath = self.model.get('modelpath')
            if os.path.basename(modelpath) != mgcmd._curr_model['name']:
                name, restrict = mgcmd._curr_model['name'].rsplit('-',1)
                if os.path.exists(pjoin(os.path.dirname(modelpath),name, 'restrict_%s.dat' % restrict)):
                    modelpath = pjoin(os.path.dirname(modelpath), mgcmd._curr_model['name'])
                
            commandline="import model %s " % modelpath
            if not data['mg_names']:
                commandline += ' -modelname '
            mgcmd.exec_cmd(commandline)
            # `import model` restores the default EW scheme of the model, and the `set EWscheme`
            # of the process card above ran before the model was loaded. Apply it again (if it
            # comes after the last `import model` of the card and if the sample has it), so that
            # the reweight matrix elements are built in the scheme of the generation.
            if ew_scheme:
                mgcmd.exec_cmd('set EWscheme %s' % ew_scheme, printcmd=False, precmd=False, postcmd=False)
            
            #multiparticles
            for name, content in self.banner.get('proc_card', 'multiparticles'):
                try:
                    mgcmd.exec_cmd("define %s = %s" % (name, content))
                except madgraph.InvalidCmd:
                    pass
        return path_me, data, mgcmd

    @staticmethod
    def get_ew_scheme(proc_card):
        """The scheme of the last `set EWscheme` of the proc card, the one that
        the model still has at the end of it (None: the default one), and True
        if this is not sure.
        A model which is loaded has its default scheme: with `import model`, but
        also when the gauge (`set gauge FD` is written for the automatic choice)
        or the complex mass scheme changes, and maybe for a [QCD] process. The
        proc card has such a lost `set EWscheme` only if it was written before
        MadGraphCmd.forget_EWscheme existed."""

        # not `set EWscheme XXX`, a refused command which stays in the history
        has_ew = re.compile(r'''set\s+EWscheme\s*=?\s*(external|MZ_MW_alpha)\b''', re.I)
        asked, scheme, maybe_lost = None, None, False
        options = {'gauge': 'unitary', 'complex_mass_scheme': 'False'}
        for line in proc_card:
            words = line.replace(';', ' ').split()
            if words[:2] == ['import', 'model']:
                asked, scheme = None, None
            elif has_ew.match(line):
                asked = scheme = has_ew.match(line).group(1)
                maybe_lost = False
            elif words[:1] == ['set'] and len(words) > 2 and \
                     options.get(words[1], words[2]).lower() != words[2].lower():
                options[words[1]] = words[2]
                scheme = None
            elif re.match(r'(generate|add\s+process)\b', line) and '[' in line:
                maybe_lost = True
        return asked, scheme, maybe_lost

    def lost_ew_scheme(self, maybe_lost):
        """True if the param_card of the sample shows that its model did not
        have the scheme just applied to self.model. The scheme makes the W mass
        and sw2 inputs of the model: they have to be in the card. If the scheme
        is maybe_lost, the W mass should also not be written as a dependent one
        (which is no proof: the user can give the card of another output)."""

        if 'slha' not in self.banner:
            return False
        card = banner.Banner(self.banner).charge_card('slha')
        for param in self.model.get('parameters')[('external',)]:
            block, code = param.lhablock.lower(), tuple(param.lhacode)
            if (block, code) in [('mass', (24,)), ('sminputs', (4,))]:
                try:
                    comment = card[block].get(code).comment
                except KeyError:
                    return True
                if maybe_lost and ' : ' in comment:
                    # a dependent mass: '# w+ : cmath.sqrt(MZ__exp__2/2. ...'
                    return True
        return False

    @staticmethod
    def keep_tchannel_width(event_banner):
        """True if the sample was generated with finite t-channel widths:
        only madevent (since 2.8.0) sets them to zero (zerowidth_tchannel),
        aMC@NLO keeps them. The version is in the header of the proc_card."""

        if 'mgruncard' in event_banner and \
               isinstance(event_banner.get('run_card'), banner.RunCardNLO):
            return True
        version = re.search(r'VERSION\s+(\d+)\.(\d+)', event_banner['mg5proccard'])
        return bool(version) and \
                         (int(version.group(1)), int(version.group(2))) < (2, 8)

    @misc.mute_logger()
    def create_standalone_directory(self, second=False):
        """generate the various directory for the weight evaluation"""
    ############################## def load_interface            
        path_me, data, mgcmd = self.load_interface_model(second)
        if  second and 'tree_path' in self.dedicated_path:
            files.ln(self.dedicated_path['tree_path'], path_me,name=data['paths'][0])
            if 'virtual_path' in self.dedicated_path:
                has_nlo=True
            else:
                has_nlo=False
        else:
            has_nlo = self.create_standalone_tree_directory(data, second)
            if (not second) and self.inc_sudakov:
                decay_procs = data.get('density_decay_processes', [])
                if decay_procs:
                    self.create_density_tree_directory(
                        data, decay_procs, self.density_decay_dirname, label='decay'
                    )

        if has_nlo and not self.rwgt_mode:
            self.rwgt_mode = 'NLO'

        # 5. create the virtual for NLO reweighting  ---------------------------
        if second and 'virtual_path' in self.dedicated_path:
            files.ln(self.dedicated_path['virtual_path'], path_me, name=data['paths'][1])
        elif has_nlo and 'NLO' in self.rwgt_mode:
            self.create_standalone_virt_directory(data, second)
            
            if self.multicore == 'create':
                try:
                    misc.compile(['OLP_static'], cwd=pjoin(path_me, data['paths'][1],'SubProcesses'),
                            nb_core=self.mother.options['nb_core'])
                except:
                    misc.compile(['OLP_static'], cwd=pjoin(path_me, data['paths'][1],'SubProcesses'),
                            nb_core=1)
        elif has_nlo and not second and self.rwgt_mode == ['NLO_tree']:
            # We do not have any virtual reweighting to do but we still have to
            #combine the weights.
            #Idea:create a fake directory.
            start = time.time()
            commandline='import model loop_sm;generate g g > e+ ve [virt=QCD]'
            # deactivate golem since it creates troubles
            old_options = dict(mgcmd.options)
            mgcmd.options['golem'] = None             
            commandline = commandline.replace('add process', 'generate',1)
            logger.info(commandline)
            mgcmd.exec_cmd(commandline, precmd=True)
            commandline = 'output standalone_rw %s --prefix=int -f --prefixf2py=%i' % (pjoin(path_me, data['paths'][1]), self.nb_rw)
            self.path2prefix[pjoin(path_me,data['paths'][1])] = self.nb_rw
            self.nb_rw+=1
            mgcmd.exec_cmd(commandline, precmd=True)    
            #put back golem to original value
            mgcmd.options['golem'] = old_options['golem']
            # update make_opts
            if not mgcmd.options['lhapdf']:
                raise Exception("NLO_tree reweighting requires LHAPDF to work correctly")
            
            # Download LHAPDF SET
            if any(self.get_lpp()):
                common_run_interface.CommonRunCmd.install_lhapdf_pdfset_static(\
                    mgcmd.options['lhapdf'], None, self.banner.run_card.get_lhapdf_id())
            
                
            
        # 6. If we need a new model/process-------------------------------------
        if (self.second_model or self.second_process or self.dedicated_path) and not second :
            self.create_standalone_directory(second=True)    

        if not second:
            self.has_nlo = has_nlo
            


    def compile(self):
        """compile the code"""
        
        if self.multicore=='wait':
            return
        
        if not self.rwgt_dir:
            path_me = self.me_dir
        else:
            path_me = self.rwgt_dir
        
        if self.inc_sudakov:
            # The case of EW sudakov is a bit different
            # first, copy the run/param cards in the reweight process folder
            sarw_path = pjoin(path_me, 'rw_me')
            logger.info('Splitting the banner in %s' % os.path.join(sarw_path, 'Cards'))
            self.banner.split(sarw_path)

            logger.info('Compiling reweight Source dir')
            sourcedir = pjoin(sarw_path, 'Source') 
            # set the environmental variable ewsudsa in make_opts
            common_run_interface.CommonRunCmd.update_make_opts_full(pjoin(sourcedir, 'make_opts'), {'ewsudsa': 'True'})
            misc.compile(cwd=sourcedir)
            logger.info('Compiling reweight P* dirs')
            p_dirs = [d for d in \
                open(pjoin(sarw_path, 'SubProcesses', 'subproc.mg')).read().split('\n') if d]
            # determine the number of core to use for compilation
            try:
                nb_core = int(self.options['nb_core'])
            except (TypeError, KeyError):
                nb_core = misc.available_cores()

            compile_options = copy.copy(self.options)
            compile_options['nb_core'] = nb_core
            compile_cluster = cluster.MultiCore(**compile_options)
            logger.info('Compiling on %d cores...' % nb_core)

            update_status = lambda i, r, f: (i,r,f) 
            for p_dir in p_dirs:
                compile_cluster.submit(prog = misc.compile, 
                               argument = [['libsudpy'], pjoin(sarw_path, 'SubProcesses', p_dir) ])
            try:
                compile_cluster.wait(self.me_dir, update_status)
            except Exception as  error:
                logger.warning("Compilation of the Subprocesses failed")
                if __debug__:
                    raise
                compile_cluster.remove()
                self.do_quit('')
            logger.info('...done')
            self._compile_density_subprocesses()

        else:
            rwgt_dir_possibility =   ['rw_me','rw_me_%s' % self.nb_library,'rw_mevirt','rw_mevirt_%s' % self.nb_library]
            for onedir in rwgt_dir_possibility:
                if not os.path.isdir(pjoin(path_me,onedir)):
                    continue
                pdir = pjoin(path_me, onedir, 'SubProcesses')
                self.f2py_suffix[onedir] = self.get_f2py_suffix(pdir)
                self.compile_SubProcess_dir(pdir, self.f2py_suffix[onedir])

    @staticmethod
    def get_f2py_suffix(Sdir):
        """suffix for the names of the f2py modules/library built in Sdir:
        '' (the default names) unless that name was already imported in this
        process, from this or any other directory (see loaded_f2py_names).
        """
        name = os.path.basename(os.path.dirname(os.path.normpath(Sdir)))
        suffix = ''
        i = 1
        while name + suffix in loaded_f2py_names:
            i += 1
            suffix = '_r%i' % i
        return suffix

    def compile_SubProcess_dir(self, Sdir, suffix=''):
        """compile a full Subprocess directory. A non-empty suffix is appended
        to the names of the f2py modules and of their shared library."""

        if self.mother:
            nb_core = self.mother.options['nb_core'] if self.mother.options['run_mode'] !=0 else 1
        else:
            nb_core = 1
        # rw_me and rw_me_<N> are loaded in the same process: their shared
        # library (liball<PROCNAME>_<MENUM>me) needs a distinct name, otherwise
        # the loader hands the second f2py module the first library.
        # The leading '_' keeps it different from the liball<dir>_<N>me.so
        # name that load_module tries to preload with RTLD_GLOBAL.
        # A rebuild of a name already loaded in this process (suffix) also
        # renames the f2py module, and for the loop output (rw_mevirt, whose
        # makefile names its library after ROOTNAME) the library too.
        dirname = os.path.basename(os.path.dirname(os.path.normpath(Sdir)))
        names = ['PROCNAME=_%s%s' % (dirname, suffix)]
        if suffix:
            names.append('ROOTNAME=%s%s' % (dirname, suffix))
        for menum in ['2', '3']:
            if menum == '3' and (self.second_model or self.second_process or self.dedicated_path):
                break
            os.environ['MENUM'] = menum
            args = names + ['all_matrix%spy.so' % menum]
            if suffix:
                args.insert(-1, 'F2PYMOD=all_matrix%spy%s' % (menum, suffix))
            try:
                misc.compile(args, cwd=Sdir, nb_core=nb_core)
            except Exception as e:
                misc.compile(args, cwd=Sdir, nb_core=1)


    def _compile_density_subprocesses(self):
        """Compile the decay density matrix subprocess directory if present."""
        path_me = self.rwgt_dir if self.rwgt_dir else self.me_dir
        dir_name = self.density_decay_dirname
        if not dir_name:
            return
        sub_dir = pjoin(path_me, dir_name, 'SubProcesses')
        if not os.path.isdir(sub_dir):
            return
        logger.info('Compiling density modules in %s', sub_dir)
        self.f2py_suffix[dir_name] = self.get_f2py_suffix(sub_dir)
        self.compile_SubProcess_dir(sub_dir, self.f2py_suffix[dir_name])

    def load_density_modules(self):
        """Load the decay density matrix modules."""
        if not self.inc_sudakov:
            return
        self._density_initialized_modules = {}
        self.density_decay_id_to_path = {}
        self.density_decay_f2pylib = {}
        self._load_density_dir(self.density_decay_dirname, nincoming=1,
                               id_to_path=self.density_decay_id_to_path,
                               f2pylib=self.density_decay_f2pylib)

    def _load_density_dir(self, dir_name, nincoming, id_to_path, f2pylib):
        """Load a standalone density directory and populate mappings."""
        required = (self._needs_fxfx_cluster_catalogue()
                    and bool(getattr(self, 'fxfx_clustered_decay_processes', None)))
        if not dir_name:
            if required:
                raise fxfx_ewsudakov.DensityLibraryError('A required density directory is not configured.')
            return
        path_me = self.rwgt_dir if self.rwgt_dir else self.me_dir
        base_dir = pjoin(path_me, dir_name)
        if not os.path.isdir(base_dir):
            if required:
                raise fxfx_ewsudakov.DensityLibraryError(
                    'Required density directory is missing: %s. Regenerate and compile the density libraries.'
                    % base_dir)
            return
        pdir = pjoin(base_dir, 'SubProcesses')
        suffix = self.f2py_suffix.get(dir_name, '')
        for tag in [2, 3]:
            mod_name = '%s.SubProcesses.all_matrix%spy%s' % (dir_name, tag, suffix)
            try:
                with misc.TMP_variable(sys, 'path', [pjoin(path_me), pdir] + sys.path):
                    tmp_mod_name = mod_name
                    while tmp_mod_name:
                        sys.modules.pop(tmp_mod_name, None)
                        tmp_mod_name = tmp_mod_name.rpartition('.')[0]
                    # Native extension names are shared across directories.
                    sys.modules.pop('all_matrix%spy%s' % (tag, suffix), None)
                    import importlib
                    importlib.invalidate_caches()
                    mymod = importlib.import_module(mod_name)
                    loaded_f2py_names.add(dir_name + suffix)
                    if hasattr(mymod, 'set_madloop_path'):
                        mymod.set_madloop_path(pjoin(pdir, 'MadLoop5_resources'))
            except Exception as error:
                # DensityHelper uses the tree module (tag 2). Tag 3 is optional.
                if required and tag == 2:
                    raise fxfx_ewsudakov.DensityLibraryError(
                        'Cannot load required density module %s from %s: %s: %s'
                        % (mod_name, pdir, type(error).__name__, error)) from error
                logger.debug('Optional density module %s unavailable: %s', mod_name, error)
                continue
            f2pylib[(dir_name, tag)] = mymod

        mymod = f2pylib.get((dir_name, 2))
        if mymod is None:
            return

        try:
            allids, all_pids = mymod.get_pdg_order()
            all_pdgs = [[pdg for pdg in pdgs if pdg != 0] for pdgs in allids]
            all_prefix = [bytes(j).decode(errors="ignore").strip().lower() for j in mymod.get_prefix()]
            prefix_set = set(all_prefix)

            hel_dict = {}
            for prefix in prefix_set:
                if hasattr(mymod, '%sprocess_nhel' % prefix):
                    # Copy the ME helicity table into the f2py common block.
                    getattr(mymod, '%sget_nhel_entry' % prefix)()
                    nhel = getattr(getattr(mymod, '%sprocess_nhel' % prefix), '%snhel' % prefix)
                    hel_dict[prefix] = {}
                    for i, onehel in enumerate(zip(*nhel)):
                        hel_dict[prefix][tuple(onehel)] = i + 1
                elif hasattr(mymod, 'set_madloop_path') and \
                     os.path.exists(pjoin(pdir, 'MadLoop5_resources', '%sHelConfigs.dat' % prefix.upper())):
                    hel_dict[prefix] = {}
                    with open(pjoin(pdir, 'MadLoop5_resources', '%sHelConfigs.dat' % prefix.upper())) as helicities:
                        for i, line in enumerate(helicities):
                            hel_dict[prefix][tuple(int(h) for h in line.split())] = i + 1

            for i, (pdg, pid) in enumerate(zip(all_pdgs, all_pids)):
                incoming = pdg[:nincoming]
                outgoing = pdg[nincoming:]
                order = (list(incoming), list(outgoing))
                if not self.keep_ordering:
                    incoming.sort()
                    outgoing.sort()
                tag = (tuple(incoming), tuple(outgoing))
                prefix = all_prefix[i]
                hel = hel_dict.get(prefix, {})
                id_to_path[tag] = order, pdir, hel
            if required and not id_to_path:
                raise ValueError('No density subprocesses were loaded.')
        except Exception as error:
            if required:
                raise fxfx_ewsudakov.DensityLibraryError(
                    'Invalid required density module %s in %s: %s: %s'
                    % (dir_name, pdir, type(error).__name__, error)) from error
            raise

    def load_module(self, metag=1):
        """load the various module and load the associate information"""
        
        if not self.rwgt_dir:
            path_me = self.me_dir
        else:
            path_me = self.rwgt_dir       

        self.id_to_path = {}
        self.id_to_path_second = {}
        self.cross_resolve = {}
        self.cross_resolve_second = {}
        self.shared_tags = {}
        rwgt_dir_possibility =   ['rw_me','rw_me_%s' % self.nb_library,'rw_mevirt','rw_mevirt_%s' % self.nb_library]
        fprefix = ''
        for onedir in rwgt_dir_possibility:
            if pjoin(path_me,onedir) in self.path2prefix:
                fprefix = self.path2prefix[pjoin(path_me,onedir)]
            if not os.path.exists(pjoin(path_me,onedir)):
                continue 
            if self.inc_sudakov:
                return
            pdir = pjoin(path_me, onedir, 'SubProcesses')
            for tag in [2*metag,2*metag+1]:
                with misc.TMP_variable(sys, 'path', [pjoin(path_me), pjoin(path_me,onedir, 'SubProcesses')]+sys.path): 
                    tmp = sys.path[0]
                    import ctypes
                    alllib = pjoin(sys.path[0], ('liball%s_%sme.so' % (onedir, tag)))
                    if os.path.exists(alllib):
                            #os.environ['LD_PRELOAD'] = pjoin(pdir, 'liballme%s' % ext) + os.pathsep + os.environ.get('LD_PRELOAD','')
                            #if ext == '.dylib':
                            #    mode=os.RTLD_LOCAL
                            #else:
                            mode=os.RTLD_GLOBAL | os.RTLD_DEEPBIND
                            try:
                                ctypes.CDLL(alllib, mode=mode)
                            except Exception as err:
                                logger.debug('ctypes trick fail for module')
                            break
                    suffix = self.f2py_suffix.get(onedir, '')
                    mod_name = '%s.SubProcesses.all_matrix%spy%s' % (onedir, tag, suffix)
                    # forget the module and its packages: the packages of a
                    # previous reweighting may point to another rwgt_dir
                    tmp_mod_name = mod_name
                    while tmp_mod_name:
                        sys.modules.pop(tmp_mod_name, None)
                        tmp_mod_name = tmp_mod_name.rpartition('.')[0]
                    import importlib
                    importlib.invalidate_caches()
                    mymod = importlib.import_module(mod_name)
                    loaded_f2py_names.add(onedir + suffix)

                if fprefix != '':
                    fprefix = 'f%i_' % fprefix
                    for attr in dir(mymod):
                        if attr.startswith(fprefix):
                            setattr(mymod, attr[len(fprefix):], getattr(mymod, attr)    )
                elif any(attr.startswith('f') and attr[1:].split('_')[0].isdigit() for attr in dir(mymod)):
                    fprefix = [attr for attr in dir(mymod) if attr.startswith('f') and attr[1:].split('_')[0].isdigit()][0].split('_')[0] + '_'
                    for attr in dir(mymod):
                        if attr.startswith(fprefix):
                            setattr(mymod, attr[len(fprefix):], getattr(mymod, attr))
                else:
                    logger.debug("Could not find the fortran prefix in module %s", mod_name)
                fprefix = ''
                # Param card not available -> no initialisation
                self.f2pylib[(onedir,tag)] = mymod
                # loop libraries written before the fix of the dispatcher passed
                # DSQRT(SCALES2) to get_me, which takes the square root again:
                # such a (re-used) library needs mu^4 to run at mu.
                allmatrix = pjoin(pdir, 'all_matrix.f')
                if os.path.exists(allmatrix) and 'DSQRT(SCALES2)' in open(allmatrix).read():
                    self.scale2_is_rooted.add(onedir)
                if hasattr(mymod, 'set_madloop_path'):
                    mymod.set_madloop_path(pjoin(path_me,onedir,'SubProcesses','MadLoop5_resources'))
                if (self.second_model or self.second_process or self.dedicated_path):
                    break



            data = self.id_to_path
            cross_data = self.cross_resolve
            if onedir not in ["rw_me",  "rw_mevirt"]:
                data = self.id_to_path_second
                cross_data = self.cross_resolve_second

            # get all the information

            allids, all_pids = getattr(mymod, 'get_pdg_order')()
            all_pdgs = [[pdg for pdg in pdgs if pdg!=0] for pdgs in  allids]
            all_prefix = [bytes(j).decode(errors="ignore").strip().lower() for j in mymod.get_prefix()]
            prefix_set = set(all_prefix)
            hel_dict={}
            for prefix in prefix_set:
                if hasattr(mymod,'%s%sprocess_nhel' % (fprefix,prefix)):
                    #transfer nhel information from fortran to wrapper
                    getattr(mymod, '%sget_nhel_entry' % prefix)()
                    #transfer now to python dictionary
                    nhel = getattr(getattr(mymod, '%sprocess_nhel' % prefix), '%snhel' %prefix)
                    hel_dict[prefix] = {}
                    for i, onehel in enumerate(zip(*nhel)):
                        hel_dict[prefix][tuple(onehel)] = i+1
                elif hasattr(mymod, '%sset_madloop_path' % fprefix) or  hasattr(mymod, 'set_madloop_path') and \
                     os.path.exists(pjoin(path_me,onedir,'SubProcesses','MadLoop5_resources', '%sHelConfigs.dat' % prefix.upper())):
                    hel_dict[prefix] = {}
                    for i,line in enumerate(open(pjoin(path_me,onedir,'SubProcesses','MadLoop5_resources', '%sHelConfigs.dat' % prefix.upper()))):
                        onehel = [int(h) for h in line.split()]
                        hel_dict[prefix][tuple(onehel)] = i+1
                else:
                    misc.sprint(pjoin(path_me,onedir,'SubProcesses','MadLoop5_resources', '%sHelConfigs.dat' % prefix.upper()))
                    misc.sprint(dir(mymod))
                    raise Exception
                    continue
            if not hel_dict:
                raise Exception("No helicity information found for reweighting ME in %s" % pdir)    
            decay_legs = self.read_decay_legs(pdir)
            slot_prefixes = self.read_slot_prefixes(pdir)
            numbers = self.read_process_numbers(pdir)
            slots = {} # {tag: [(order, helicities)]}
            leg_states = dict((prefix, self.get_leg_states(hel))
                              for prefix, hel in hel_dict.items())
            for i,(pdg,pid) in enumerate(zip(all_pdgs,all_pids)):
                if self.is_decay:
                    incoming = [pdg[0]]
                    outgoing = pdg[1:]
                else:
                    incoming = pdg[0:2]
                    outgoing = pdg[2:]
                order = lhe_parser.LegOrder([incoming, outgoing],
                                            decay_legs.get(i + 1))
                incoming.sort()
                if not self.keep_ordering:
                    outgoing.sort()
                tag = (tuple(incoming), tuple(outgoing))
                if 'virt' in onedir:
                    tag = (tag, 'V')
                prefix = all_prefix[i]
                if prefix in hel_dict:
                    hel = hel_dict[prefix]
                else:
                    hel = {}
                order.slot, order.procid = i + 1, int(pid)
                order.number = numbers.get(order.procid, order.procid)
                order.prefixes = slot_prefixes.get(i + 1)
                order.states = leg_states.get(prefix)
                slots.setdefault(tag, []).append((order, hel))
            for tag, same in slots.items():
                data[tag] = same[0][0], pdir, same[0][1]
                if len(same) == 1:
                    continue
                # e+ e- > z z and e+ e- > z h with decays to ta+ ta-, or
                # p p > j w+ and p p > w- j with flavor grouping: the event
                # tells which one it is (choose_matrix_elements)
                self.shared_tags[pdir, tag] = same
                for order, _ in same:
                    order.shared = True

            # The merged-particle convention of the model that built `data`:
            # get_pdg_order (hence every id_to_path key) may speak merged codes,
            # and the crossed subprocesses must be keyed the same way.
            if onedir in ("rw_me", "rw_mevirt"):
                cross_model = getattr(self, 'original_model', None) or self.model
            else:
                cross_model = self.model
            if cross_model is not None:
                merged_map = self._get_revert_merged_for(cross_model)
            else:
                # restored from a pickle without a model loaded: the saved map
                merged_map = getattr(self, 'revert_merged', None)
            self.build_cross_resolve(mymod, all_prefix, all_pdgs, hel_dict,
                                     pdir, 'virt' in onedir, cross_data,
                                     merged_map, all_pids)

    def build_cross_resolve(self, mymod, all_prefix, all_pdgs, hel_dict, pdir,
                            is_virt, cross_data, merged_map, all_pids=None):
        """Add to `cross_data` every CROSSED subprocess folded into this
        module's matrix elements, keyed exactly like id_to_path.

        With crossing on (merge_crossing='record') a crossed subprocess is not
        generated as a directory of its own: the base's crossing-aware SMATRIX
        evaluates it at an *extended* flavor index (FLAV_IDX = K*NFLAV+flav, K a
        row of the matrix element's crossing table), so it has no get_pdg_order
        entry and id_to_path cannot see it -- a crossed event would silently
        lose its weight. The per-process f2py entry points
        PY_<prefix>GET_FLAVOR_LAYOUT / GET_PDG_FOR_FLAVOR let us walk that index
        space and ask each entry which process it evaluates, over the rows the
        generation recorded (crossed_flavors.dat, which also gives each row's
        permutation, and its flavors when not all of them were asked for).

        A matrix element covers several subprocesses in two independent ways, and
        the crossing has to be applied to each: as FLAVOR indices inside one
        get_pdg_order entry (flavor grouping: 81 for jets), and as several
        get_pdg_order entries sharing one prefix (the exporter combining
        processes with an identical matrix element, e.g. g u > h u and g s > h s).
        So each recorded crossing is applied to EVERY base entry of the prefix,
        by permuting and conjugating its PDGs the way GET_PDG_FOR_FLAVOR did for
        the representative -- which is what makes the tags come out in the same
        vocabulary the base entries use.

        Each entry maps an id_to_path-style tag to a LIST of candidates
        ``(order, pdir, hel, procindex, flav_idx, pdgs)``, one per flavor of the
        tag's merged matrix element: the matrix element is NOT flavor blind
        across those -- g d > z d and g u > z u differ by ~25% -- so the flavor is
        picked per event from the signed PDGs (see get_folded_crossings).
        `procindex` is the 1-based get_prefix slot the crossing-aware
        SMATRIXHEL_IDX dispatch expects.

        The helicity dictionary maps the event's helicities, in the crossed leg
        order, to the crossed process's OWN helicity code, which is what
        SMATRIXHEL takes for an extended index (CROSS_HELCODE translates it
        into the base row it evaluates) -- the same code the expanded output
        takes, the madevent output writes and the C++ backends report. Crossed
        leg k carries base leg D[k] with its helicity states in the same order
        (tau leaves the helicity slots alone), so its digit is that leg's.
        Keying on the base rows read positionally in the crossed leg order
        asks for a different helicity configuration of the crossed process,
        often an exactly vanishing one. D[k] is the base leg sitting in crossed
        leg k, both for the PDGs and for the helicities."""
        codes = self.get_recorded_crossings(pdir)
        if not codes:
            return
        perms = self.read_crossing_perms(pdir)
        decay_legs = self.read_decay_legs(pdir)
        numbers = self.read_process_numbers(pdir)
        flavors = self.read_crossing_flavors(pdir)
        ninitial = 1 if self.is_decay else 2
        # merged codes (81, ...) as they appear in a base entry, i.e. the legs
        # whose flavor a base entry leaves open and the flavor index resolves.
        labels = set(merged_map.values()) if merged_map else set()
        slots = {}
        for i, (prefix, pdgs) in enumerate(zip(all_prefix, all_pdgs), 1):
            slots.setdefault(prefix, []).append((i, [int(x) for x in pdgs]))
        for prefix, entries in slots.items():
            if not codes.get(prefix):
                continue
            layout = getattr(mymod, 'py_%sget_flavor_layout' % prefix, None)
            get_pdg = getattr(mymod, 'py_%sget_pdg_for_flavor' % prefix, None)
            if layout is None or get_pdg is None:
                # matrix element written without the crossing machinery
                continue
            nflav, nexternal, ncross = (int(x) for x in layout())
            entries = [e for e in entries if len(e[1]) == nexternal]
            for cross in codes[prefix]:
                if not 0 < cross < ncross:
                    continue           # 0 is the base, already in id_to_path
                D = perms.get(prefix, {}).get(cross)
                if D is None or len(D) != nexternal:
                    logger.debug('crossing row %s of %s comes without its '
                                 'permutation: skipped' % (cross, prefix))
                    continue
                # per base leg, its helicity states in code order: the base
                # table is the mixed-radix product, so the values of a leg
                # appear in state order
                leg_states = [[] for _ in range(nexternal)]
                for row, ihel in sorted(
                        ((r, i) for r, i in hel_dict.get(prefix, {}).items()
                         if isinstance(r, tuple)), key=lambda x: x[1]):
                    for b in range(nexternal):
                        if row[b] not in leg_states[b]:
                            leg_states[b].append(row[b])
                # -1 where crossed leg k sits on the other side of the
                # initial/final line than its base leg D[k]
                ic = [-1 if ((k < ninitial) != (D[k] < ninitial)) else 1
                      for k in range(nexternal)]
                # The event's helicities (crossed leg order) -> the crossed
                # process's OWN helicity code, which SMATRIXHEL takes for an
                # extended index (CROSS_HELCODE): crossed leg k carries base
                # leg D[k] with its own states, so its digit is that leg's.
                hel = {}
                for row, ihel in hel_dict.get(prefix, {}).items():
                    if not isinstance(row, tuple):
                        hel[row] = ihel        # the 9 -> 0 'unknown' entry
                        continue
                    xrow = tuple(row[D[k]] for k in range(nexternal))
                    code = 0
                    for k in range(nexternal):
                        states = leg_states[D[k]]
                        code = code * len(states) + states.index(row[D[k]])
                    hel[xrow] = code + 1
                allowed = flavors.get(prefix, {}).get(cross)
                for flav in range(1, nflav+1):
                    if allowed is not None and flav not in allowed:
                        continue       # not in the generated processes
                    crossed = [int(x) for x in get_pdg(cross*nflav + flav)]
                    if not any(crossed):
                        continue       # names no valid flavor/crossing
                    base = [int(x) for x in get_pdg(flav)]
                    # Which legs the crossing conjugated: those it moved between
                    # the initial and the final state, except a self-conjugate
                    # one (a gluon crossed to the other side is still a gluon).
                    # Read off the representative rather than from the model, so
                    # that this needs nothing but the generated entry points.
                    conj = [ic[k] == -1 and crossed[k] != base[D[k]]
                            for k in range(nexternal)]
                    for (procindex, pdgs) in entries:
                        xpdgs = [-pdgs[D[k]] if conj[k] else pdgs[D[k]]
                                 for k in range(nexternal)]
                        # The physical process this candidate evaluates: the
                        # crossed base entry, with the legs it leaves merged
                        # resolved by the flavor index.
                        phys = [crossed[k] if abs(xpdgs[k]) in labels
                                else xpdgs[k] for k in range(nexternal)]
                        tag, order = self.tag_from_pdgs(xpdgs)
                        # the products of a decay are never crossed
                        order = lhe_parser.LegOrder(order, dict(
                            (name, [(mother, tuple(D.index(leg)
                                                   for leg in legs))
                                    for mother, legs in decays])
                            for name, decays in
                            decay_legs.get(procindex, {}).items()
                            if name == prefix))
                        if all(leg_states):
                            order.states = [tuple(sorted(leg_states[D[k]]))
                                            for k in range(nexternal)]
                        if all_pids is not None:
                            order.procid = int(all_pids[procindex - 1])
                            order.number = numbers.get(order.procid,
                                                       order.procid)
                        if is_virt:
                            tag = (tag, 'V')
                        cross_data.setdefault(tag, []).append(
                            (order, pdir, hel,
                             procindex, cross*nflav + flav, phys))

    def tag_from_pdgs(self, pdgs):
        """(tag, order) of a subprocess given its per-leg PDG codes, in the same
        convention load_module uses to key id_to_path."""
        if self.is_decay:
            incoming, outgoing = [pdgs[0]], list(pdgs[1:])
        else:
            incoming, outgoing = list(pdgs[0:2]), list(pdgs[2:])
        order = (list(incoming), list(outgoing))
        incoming.sort()
        if not self.keep_ordering:
            outgoing.sort()
        return (tuple(incoming), tuple(outgoing)), order

    @staticmethod
    def read_decay_legs(pdir):
        """{get_pdg_order slot: {prefix: [(decaying particle, (leg, ...))]}},
        with the 0-based legs of its products, from the decay_legs.dat of
        `pdir` (see export_v4.write_decay_legs); empty without decays."""

        path = pjoin(pdir, 'decay_legs.dat')
        decays = {}
        if os.path.exists(path):
            with open(path) as fsock:
                for line in fsock:
                    slot, prefix, mother, *legs = line.split()
                    decays.setdefault(int(slot), {}).setdefault(
                        prefix.lower(), []).append(
                        (int(mother), tuple(int(leg) - 1 for leg in legs)))
        return decays

    @staticmethod
    def get_leg_states(hel_dict):
        """The helicity states of each leg in the helicity table of a matrix
        element ({helicities: code}), None without a table"""

        rows = [row for row in hel_dict if isinstance(row, tuple)]
        return [tuple(sorted(set(leg))) for leg in zip(*rows)] or None

    @staticmethod
    def read_slot_prefixes(pdir):
        """{get_pdg_order slot: [prefix]} from the slot_prefixes.dat of `pdir`
        (see export_v4.write_slot_prefixes); empty without this file (loops)"""

        path = pjoin(pdir, 'slot_prefixes.dat')
        prefixes = {}
        if os.path.exists(path):
            with open(path) as fsock:
                for line in fsock:
                    slot, *names = line.lower().split()
                    prefixes[int(slot)] = names
        return prefixes

    @staticmethod
    def number_processes(amplitudes, ends):
        """Set the process numbers of the amplitudes such that the library can
        be asked for each process: 1, 2, ... for each definition, and for each
        set of decaying particles of a definition (e+ e- > v v with v = z h,
        z > ta+ ta-, h > ta+ ta-). The numbers of the user can be the same for
        two definitions, or 0, which is any process for the library.

        ends: the number of amplitudes after each definition.
        Returns the definition (from 0) of each number, {number: definition}"""

        numbers = {}
        for i, amplitude in enumerate(amplitudes):
            definition = sum(1 for end in ends if end <= i)
            cores, decaying = [amplitude], set()
            if isinstance(amplitude, diagram_generation.DecayChainAmplitude):
                cores = amplitude.get('amplitudes')
                decaying = set(decay.get('process').get('legs')[0].get('id')
                               for chain in amplitude.get('decay_chains')
                               for decay in chain.get('amplitudes'))
            for core in cores:
                process = core.get('process')
                key = (definition, tuple(sorted(
                    leg.get('id') for leg in process.get('legs')
                    if leg.get('state') and leg.get('id') in decaying)))
                number = numbers.setdefault(key, len(numbers) + 1)
                process.set('id', number)
                if 'crossed_processes' in core:
                    for crossed in core.get('crossed_processes'):
                        crossed[0].set('id', number)
        return dict((number, key[0]) for key, number in numbers.items())

    @staticmethod
    def get_process_number(definition, rank):
        """The process number that the events of a definition have: its @N,
        by default its rank in the process card (from 1)"""

        number = re.findall(r'@\s*(\d+)', definition)
        return int(number[-1]) if number else rank

    @staticmethod
    def write_process_numbers(pdir, numbers):
        """Write in process_numbers.dat the process number (@N) of the events
        for each number of the library, {number of the library: @N}"""

        with open(pjoin(pdir, 'process_numbers.dat'), 'w') as fsock:
            for one in sorted(numbers.items()):
                fsock.write('%d %d\n' % one)

    @staticmethod
    def read_process_numbers(pdir):
        """The numbers of write_process_numbers, empty without its file"""

        path = pjoin(pdir, 'process_numbers.dat')
        if not os.path.exists(path):
            return {}
        with open(path) as fsock:
            return dict(tuple(map(int, line.split())) for line in fsock)

    @staticmethod
    def read_crossing_records(pdir):
        """{prefix: ([crossing rows K], complete)} as written in the
        crossed_flavors.dat of `pdir` (see export_v4.write_crossing_records);
        empty when there is no such file."""
        path = pjoin(pdir, 'crossed_flavors.dat')
        if not os.path.exists(path):
            return {}
        records = {}
        for line in open(path):
            line = line.split('#', 1)[0].split()
            if not line or line[0] in ('perm', 'flav'):
                continue
            records[line[0].lower()] = ([int(c) for c in line[2:]],
                                        line[1] == '1')
        return records

    @staticmethod
    def read_crossing_perms(pdir):
        """{prefix: {K: D}} from the 'perm' lines of crossed_flavors.dat: D[k]
        the 0-based base leg sitting in crossed leg k for crossing-table row
        K."""
        return dict((prefix, dict((K, tuple(d - 1 for d in legs))
                                  for K, legs in rows.items()))
                    for prefix, rows in ReweightInterface.read_crossing_rows(
                        pdir, 'perm').items())

    @staticmethod
    def read_crossing_flavors(pdir):
        """{prefix: {K: (flavor, ...)}} from the 'flav' lines of
        crossed_flavors.dat: the only flavors (1-based) to use with the
        crossing-table row K. A row without such a line takes all of them."""
        return ReweightInterface.read_crossing_rows(pdir, 'flav')

    @staticmethod
    def read_crossing_rows(pdir, keyword):
        """{prefix: {K: (integer, ...)}} from the lines
        '<keyword> <prefix> <K> <integer> ...' of crossed_flavors.dat"""
        path = pjoin(pdir, 'crossed_flavors.dat')
        rows = {}
        if not os.path.exists(path):
            return rows
        with open(path) as fsock:
            for line in fsock:
                line = line.split('#', 1)[0].split()
                if len(line) >= 3 and line[0] == keyword:
                    rows.setdefault(line[1].lower(), {})[int(line[2])] = \
                        tuple(int(value) for value in line[3:])
        return rows

    def get_recorded_crossings(self, pdir):
        """{prefix: [crossing rows K]} of the crossed subprocesses folded into the
        matrix elements of `pdir`, from the crossed_flavors.dat written at output
        time (see export_v4.write_crossing_records).

        An absent file means an output produced before crossings were recorded,
        hence one with nothing folded; an empty list for a prefix means that
        matrix element folds no crossing."""
        codes = {}
        for prefix, (pcodes, complete) in \
                self.read_crossing_records(pdir).items():
            codes[prefix] = pcodes
            if not complete:
                logger.warning('Crossing symmetry folded a subprocess into the '
                               'matrix element %s that could not be resolved '
                               'back to a flavor. An event of that flavor will '
                               'stop the reweighting rather than be given a '
                               'wrong weight; if that happens, rerun with '
                               '"change keep_ordering True" (which keeps the '
                               'crossed subprocesses separate) and report it.',
                               prefix)
        return codes

    def get_folded_crossings(self, tag, phys_tag, cross_data):
        """[(order, Pdir, hel, procindex, flav_idx)] of the folded crossed
        subprocesses that can be an event.

        `tag` is the (merged) id_to_path key the event was looked up with and
        `phys_tag` its signed *physical* PDG twin. All candidates under one tag
        share the merged flavor pattern, so the physical PDGs pick which flavor
        of the merged matrix element the event actually is -- the matrix element
        is not flavor blind. A candidate leg that the flavor index does not
        resolve keeps its merged label and matches any member of the group.

        flav_idx says which flavor sits on which leg, and SMATRIXHEL_IDX does
        not move the legs: the order returned is the one of the physical PDGs,
        for the u~ and the b~ of u~ b~ > z b~ u~ to get their own momenta and
        helicities.

        Several candidates can have the physical PDGs of the event, z > u u~
        with d d~ and z > d d~ with u u~: see choose_matrix_elements."""

        merged = self.revert_merged_groups()
        ninitial = 1 if self.is_decay else 2
        found = []
        for (order, Pdir, hel, procindex, flav_idx, pdgs) in \
                                             (cross_data or {}).get(tag, []):
            if self.pdgs_match_event(pdgs, ninitial, phys_tag, merged):
                if not any(abs(pdg) in merged for pdg in pdgs):
                    codes = [list(pdgs[:ninitial]), list(pdgs[ninitial:])]
                    order = order.with_codes(codes) if \
                        isinstance(order, lhe_parser.LegOrder) else codes
                found.append((order, Pdir, hel, procindex, flav_idx))
        return found

    def get_ordered_tag(self, tag, order):
        """The key of id_to_path with 'change keep_ordering True': the final
        state (order[1], physical PDGs) as the event has it, in the codes of
        the matrix elements (81, ... with flavor grouping)"""

        merged = self.revert_merged or {}
        return (tag[0], tuple(merged.get(pdg, -merged[-pdg] if -pdg in merged
                                         else pdg) for pdg in order[1]))

    def get_merged_map(self, order):
        """The {pdg: merged code} map to place the particles of an event on
        the legs `order` of a matrix element: None if these legs are physical
        PDGs (see get_folded_crossings)."""

        merged = self.revert_merged_groups()
        if any(abs(pdg) in merged for side in order for pdg in side):
            return self.revert_merged
        return None

    def revert_merged_groups(self):
        """{merged code: [member pdgs]} of the model the current lookup uses
        (empty without flavor grouping)."""
        if not self.revert_merged:
            return {}
        groups = {}
        for pdg, code in self.revert_merged.items():
            groups.setdefault(code, []).append(pdg)
        return groups

    @staticmethod
    def pdgs_match_event(pdgs, ninitial, phys_tag, merged):
        """Can `pdgs` (a subprocess' per-leg codes, possibly carrying merged
        labels) be the event whose physical tag is `phys_tag`? Compared as
        multisets per side, a merged label absorbing any one member flavor of the
        same sign. Merged groups are disjoint, so the greedy assignment below is
        exact."""
        sides = ((pdgs[:ninitial], phys_tag[0]), (pdgs[ninitial:], phys_tag[1]))
        for legs, want in sides:
            left = list(want)
            labels = []
            for pdg in legs:
                if abs(pdg) in merged:
                    labels.append(pdg)
                elif pdg in left:
                    left.remove(pdg)
                else:
                    return False
            for pdg in labels:
                hit = next((q for q in left if (q > 0) == (pdg > 0)
                            and abs(q) in merged[abs(pdg)]), None)
                if hit is None:
                    return False
                left.remove(hit)
            if left:
                return False
        return True


    def load_model(self, name, use_mg_default, complex_mass=False, ew_scheme=None):
        """load the model"""

        loop = False

        logger.info('detected model: %s. Loading...' % name)
        model_path = name

        # Decide whether to ask for flavor grouping. We prefer it on
        # (matches the rest of MG5) but the loop machinery does not
        # support it yet, so for any reweight that touches a loop
        # process we force it off for every model loaded -- otherwise
        # the original (LO) model would end up with merged PDGs (e.g.
        # 81 for jets) in id_to_path while the loop model's
        # id_to_path_second would have raw PDGs, and the two would not
        # agree.
        apply_flavor_grouping = self._reweight_use_flavor_grouping()
        import_options = {'apply_flavor_grouping': apply_flavor_grouping}
        # Import model
        base_model = import_ufo.import_model(name, decay=False,
                                               complex_mass_scheme=complex_mass,
                                               options=import_options)

        if use_mg_default:
            base_model.pass_particles_name_in_mg_default()

        # Keep a handle on the first (original) model loaded. self.model
        # gets overwritten when a second model is loaded for
        # second_model / second_process / dedicated_path; we still want
        # to consult the original model's merged_particles when looking
        # up id_to_path (built from the original model).
        if getattr(self, 'original_model', None) is None:
            self.original_model = base_model
        self.model = base_model
        self.mg5cmd._curr_model = self.model
        # Propagate the flavor-grouping decision to the main MG5
        # interface so the subsequent `import model` command (issued
        # from create_standalone_directory) uses the same convention.
        try:
            self.mg5cmd.options['apply_flavor_grouping'] = apply_flavor_grouping
        except Exception:
            pass
        if ew_scheme:
            self.model.change_electroweak_mode(ew_scheme)
        self.mg5cmd.process_model()

    def _reweight_use_flavor_grouping(self):
        """Return whether flavor grouping should be applied when loading
        models for this reweight. We default to the user's MG5 setting
        (True unless changed) but force it off as soon as we see any
        signal that the reweight involves a loop / perturbative
        computation -- since the loop output cannot use merged particles
        and a mixed convention between id_to_path (original model) and
        id_to_path_second (second model) breaks the tag lookup."""
        try:
            default = bool(self.mg5cmd.options.get('apply_flavor_grouping', True))
        except Exception:
            default = True
        if not default:
            return False

        def _looks_like_loop(text):
            return text and ('[' in text)

        if getattr(self, 'has_nlo', False):
            return False
        if self.second_process:
            if any(_looks_like_loop(p) for p in self.second_process):
                return False
        proc_card = self.banner.get('proc_card') if self.banner else None
        if proc_card:
            for line in proc_card:
                stripped = line.strip()
                if (stripped.startswith('generate') or
                        re.search(r'^\s*add\s+process', stripped)):
                    if _looks_like_loop(stripped):
                        return False
        return default
        

    def save_to_pickle(self):
        import madgraph.iolibs.save_load_object as save_load_object
        
        to_save = {}
        to_save['id_to_path'] = self.id_to_path
        if hasattr(self, 'id_to_path_second'):
            to_save['id_to_path_second'] = self.id_to_path_second
        else:
            to_save['id_to_path_second'] = {}
        to_save['all_cross_section'] = self.all_cross_section
        to_save['processes'] = self.processes
        to_save['second_process'] = self.second_process
        to_save['merged_map'] = self._get_revert_merged_for(self.model)
        to_save['merged_particles'] = self.model.get('merged_particles') if self.model else None
        if self.second_model:
            to_save['second_model'] =True
        else:
            to_save['second_model'] = None
        to_save['rwgt_dir'] = self.rwgt_dir
        to_save['has_nlo'] = self.has_nlo
        # not the default of this event file: the next one can be of another type
        to_save['rwgt_mode'] = self.rwgt_dir_mode if self.rwgt_mode_from_sample \
                               else self.rwgt_mode
        to_save['rwgt_name'] = self.options['rwgt_name']
        to_save['allow_missing_finalstate'] = self.options['allow_missing_finalstate']
        to_save['identical_particle_in_prod_and_decay'] = self.options['identical_particle_in_prod_and_decay']
        to_save['nb_library'] = self.nb_library
        if self.inc_sudakov:
            to_save['sudakov_source_ids'] = self._sudakov_source_ids
        # the jobs that load this pickle (--multicore=wait, a reused rwgt_dir)
        # have no model, and get_beampol needs the spin of the incoming
        # particles, flavour-merged ones included
        spins = {}
        for model in (getattr(self, 'original_model', None), self.model):
            if model:
                spins.update((pid, part.get('spin'))
                             for pid, part in model.get('particle_dict').items())
        to_save['spins'] = spins
        to_save['f2py_suffix'] = self.f2py_suffix

        name = pjoin(self.rwgt_dir, 'rw_me', 'rwgt.pkl')
        save_load_object.save_to_file(name, to_save)


    def load_from_pickle(self, keep_name=False):
        import madgraph.iolibs.save_load_object as save_load_object
        
        obj = save_load_object.load_from_file( pjoin(self.rwgt_dir, 'rw_me', 'rwgt.pkl'))

        self.rwgt_dir_mode = obj['rwgt_mode']
        mode = self.rwgt_mode or self.rwgt_dir_mode or ('NLO' if obj['has_nlo'] else 'LO')
        if obj['has_nlo'] and 'NLO' in mode and \
                       not os.path.isdir(pjoin(self.rwgt_dir, 'rw_mevirt')):
            # before anything is loaded: do_quit must not save this state
            raise self.InvalidCmd("The matrix elements in %s were generated for a LO reweighting: "
                "the virtual, needed for the NLO one, is not there. Use another directory "
                "('change rwgt_dir') for this event file, or 'change mode LO' for "
                "approximate weights." % self.rwgt_dir)

        self.has_standalone_dir = True
        if self.inc_sudakov and self.multicore == 'wait':
            sources = set(obj['sudakov_source_ids'])
            if not set(self._sudakov_source_ids).issubset(sources):
                raise ValueError('Worker source weights are absent from the shared Sudakov layout.')
            self._sudakov_source_ids = sources
        previous_options = dict(self.options)
        self.options = dict(previous_options)
        self.options.update({'curr_dir': os.path.realpath(os.getcwd()),
                             'rwgt_name': None})
        
        if keep_name:
            self.options['rwgt_name'] = (
                previous_options['rwgt_name']
                if previous_options.get('rwgt_name') is not None
                else obj['rwgt_name']
            )


        self.options['allow_missing_finalstate'] = obj['allow_missing_finalstate']
        self.options['identical_particle_in_prod_and_decay'] = obj['identical_particle_in_prod_and_decay']
        old_rwgt = obj['rwgt_dir']
        self.revert_merged = obj['merged_map']
        self.merged_particles = obj['merged_particles']
        if not self.revert_merged:
            self.revert_merged = self._get_revert_merged_for(self.model) 
        # path to fortran executable
        self.id_to_path = {}
        for key , (order, Pdir, hel_dict) in obj['id_to_path'].items():
            new_P = Pdir.replace(old_rwgt, self.rwgt_dir)
            self.id_to_path[key] = [order, new_P, hel_dict]
            
        # path to fortran executable (for second directory)
        self.id_to_path_second = {}
        for key , (order, Pdir, hel_dict) in obj['id_to_path_second'].items():
            new_P = Pdir.replace(old_rwgt, self.rwgt_dir)
            self.id_to_path_second[key] = [order, new_P, hel_dict]            
        
        self.all_cross_section = obj['all_cross_section']            
        self.processes = obj['processes']
        self.second_process = obj['second_process']
        self.second_model = obj['second_model']
        self.has_nlo = obj['has_nlo']
        self.nb_library = obj['nb_library']
        self._pickled_spins = obj.get('spins') or {}
        self.f2py_suffix = obj.get('f2py_suffix', {})
        if not self.rwgt_mode:
            self.rwgt_mode = mode
            logger.info("mode set to %s" % self.rwgt_mode)
        if False:#self.has_nlo and 'NLO' in self.rwgt_mode:
            #use python version
            path = pjoin(obj['rwgt_dir'], 'rw_mevirt','Source')
            sys.path.insert(0, path)
            try:
                mymod = __import__('rwgt2py', globals(), locals())
            except ImportError:
                misc.compile(['rwgt2py.so'], cwd=path)
                mymod = __import__('rwgt2py', globals(), locals())
            with misc.stdchannel_redirected(sys.stdout, os.devnull):
                mymod.initialise([self.banner.run_card['lpp1'], 
                              self.banner.run_card['lpp2']],
                             self.banner.run_card.get_lhapdf_id())
            self.combine_wgt = mymod.get_wgt
                    
        
        
        






#===============================================================================
# Helper functions for the average density matrix (density mode)
#
# Those are module level functions since the average density matrix is written
# either by DensityInterface itself (single core) or by the mother interface
# recombining the output of the various multicore jobs
# (common_run_interface.do_reweight).
#===============================================================================
def parse_matrix_normalisation(value):
    """interpret the argument of 'change matrix_normalisation'.
    return (value, understood) where understood is False if the argument is
    neither 'True' nor 'False' (in which case the default, True, is kept)"""

    value = value.strip("[],()")
    if value == 'True':
        return True, True
    elif value == 'False':
        return False, True
    return True, False

def get_matrix_normalisation(card_path):
    """return the matrix_normalisation option of a density mode reweight card.
    The default (option absent from the card) is the one of DensityInterface."""

    matrix_normalisation = True # default value of DensityInterface
    if not card_path or not os.path.exists(card_path):
        return matrix_normalisation

    with open(card_path) as card:
        for line in card:
            line = line.strip()
            if not line or line[0] in ('#', '!'):
                continue
            split_line = line.split()
            if len(split_line) < 3 or split_line[0] != 'change' or \
                                        split_line[1] != 'matrix_normalisation':
                continue
            # last occurence wins, as when the card is executed line by line
            matrix_normalisation, _ = parse_matrix_normalisation(split_line[2])
    return matrix_normalisation

def average_density_matrix_label(lhe_path):
    """the label identifying an event file in the average density matrix output"""

    if lhe_path.endswith('.gz'):
        lhe_path = lhe_path[:-3]
    return os.path.basename(lhe_path)[:-4]

def average_density_matrix_path(lhe_path, output_dir=None):
    """the canonical path of the average density matrix associated to an event file"""

    if output_dir is None:
        output_dir = os.path.dirname(lhe_path)
    return pjoin(output_dir,
                 "Average_density_matrix_%s.txt" % average_density_matrix_label(lhe_path))

def write_average_density_matrix(rho_avg, lhe_path, output_dir=None):
    """log the average density matrix rho_avg (line form) and write it in square
    form next to the event file it has been computed from. return the path used."""

    import madgraph.various.Density_functions as dens

    rho_avg_square = dens.DensityMatrixObservables(rho_avg).square_matrix()

    logger.info("Average density matrix:")
    for i in range(len(rho_avg_square)):
        print("\t",list(rho_avg_square[i]))

    path = average_density_matrix_path(lhe_path, output_dir)
    file_density = open(path, 'w')
    file_density.write(f'Average density matrix of LHE file {average_density_matrix_label(lhe_path)}:\n')
    # Cast each entry to a plain Python ``complex`` so that the file is
    # written in the legacy ``(re+imj)`` repr regardless of the underlying
    # numpy dtype (newer numpy prints np.complex64 values with a
    # ``np.complex64(...)`` wrapper which the consumer parser cannot read).
    for i in range(len(rho_avg_square)):
            row = [complex(v) for v in rho_avg_square[i]]
            file_density.write('\t' + str(row) + '\n')
    file_density.close()
    return path

def average_density_matrix_from_lhe(lhe_path, matrix_normalisation=True):
    """re-compute the average density matrix from the <density> tag of every
    event of an already reweighted event file. This reproduces exactly what
    DensityInterface.launch_actual_reweighting accumulates on the fly:
     - matrix_normalisation True: the per event matrices stored in the file are
       already normalised by their trace, the average is weighted by the weight
       of the events.
     - matrix_normalisation False: the per event matrices are the raw ones, the
       average is a plain average over the events.
    return the average density matrix in line form (None if no event of the file
    carries a density matrix)."""

    average_rho = None
    total_wgt = 0.
    nb_event = 0

    lhe = lhe_parser.EventFile(lhe_path)
    lhe.parsing = "wgt_only" # we only need the weight and the <density> tag
    for event in lhe:
        if not event.density:
            continue
        if matrix_normalisation:
            contrib = [value * event.wgt for value in event.density]
            total_wgt += event.wgt
        else:
            contrib = event.density
        nb_event += 1
        if average_rho is None:
            average_rho = list(contrib)
        elif len(contrib) != len(average_rho):
            raise Exception("Inconsistent size of the density matrices within %s" % lhe_path)
        else:
            for i in range(len(average_rho)):
                average_rho[i] += contrib[i]
    lhe.close()

    if average_rho is None:
        return None

    norm = total_wgt if matrix_normalisation else nb_event
    return [value / norm for value in average_rho]

def combine_density_matrix(lhe_path, chunk_paths=(), reweight_card=None):
    """write the canonical average density matrix of lhe_path after a multicore
    reweighting: each job has written the average of its own chunk of events, so
    the average of the full (recombined) file is re-computed here and the per
    chunk files are removed. return the path of the file written (None if the
    average could not be computed)."""

    matrix_normalisation = get_matrix_normalisation(reweight_card)
    rho_avg = average_density_matrix_from_lhe(lhe_path, matrix_normalisation)

    if rho_avg is None:
        # keep the per chunk files: they are the only output left in that case
        logger.warning("No density matrix found in %s: the average density matrix is not written." % lhe_path)
        return None

    path = write_average_density_matrix(rho_avg, lhe_path)
    for chunk in chunk_paths:
        chunk_path = average_density_matrix_path(chunk)
        if chunk_path != path and os.path.exists(chunk_path):
            os.remove(chunk_path)
    return path


class DensityInterface(ReweightInterface):
    """Basic interface for computing density matrix"""

    def __init__(self, *args, **opts):
        """init the class"""

        logger.info('Using density mode for reweighting')
        
        self.flag_particle_in_density_matrix = False

        self.helicity_direction = [[0], '', []] #pid of the particle chosen as reference for the helicity frame
        self.particle_in_density_matrix = None #pid of the particles selected for the study
        self.momenta_boost = [[0], '', []] #pid of the particles in whose center of mass frame the system will be boosted
        self.allowed_helicities = [0] #basis of helicities
        self.axis_referential = [0]
        self.symmetrise_initial_state = False
        self.matrix_normalisation = True
        self.spins = None 
        self.number_changing_helicities = None
        self.number_combinations = None
        self.new_param_card = False #Needed to not call ask_edit_card_static
        self.average_rho = 0
        self.total_wgt = 0
        self.nevents = 0
        
        ReweightInterface.__init__(self, *args, **opts)
        self.flag_density_matrix = True
        self.has_run = False

        #This block imports the model, because I need it before do_launch() starts
        mgcmd = self.mg5cmd
        complex_mass = False   
        has_cms = re.compile(r'''set\s+complex_mass_scheme\s*(True|T|1|true|$|;)''')
        for line in self.banner.proc_card:
            # 'set gauge X' is run: the matrix elements must be the ones of
            # the sample; the automatic choice stays off (auto_gauge False)
            if line.startswith('set') and \
                                    line.split()[:2] != ['set', 'auto_gauge']:
                try:
                    mgcmd.exec_cmd(line, printcmd=False, precmd=False,
                                   postcmd=False)
                except madgraph.InvalidCmd:
                    # A proc card can carry a `set` that is no MG5 option --
                    # an answer to a launch card question (`set width 6
                    # auto`) was written into it before those were kept
                    # out.  It says nothing about the process: skip it.
                    logger.debug('proc card line ignored: %s', line)
                    continue
                if has_cms.search(line):
                    complex_mass = True
        data = {}
        data['model_name'] = self.banner.get('proc_card', 'model')

        info = self.banner.get('proc_card', 'full_model_line')
        if '-modelname' in info:
            data['mg_names'] = False
        else:
            data['mg_names'] = True
        super().load_model(data['model_name'], data['mg_names'], complex_mass)

    def _reweight_use_flavor_grouping(self):
        """Density-matrix computation is per-flavor: merging quark flavors
        into a single generic tag would sum subprocesses and break the
        density matrix interpretation. Disable flavor grouping in this
        mode regardless of the user's global setting."""
        return False

    def do_change(self, line):
        """Method called to read the reweight card, redirects to the correct do_change_ method"""
        keyword = line.split()[0]

        if hasattr(self, 'do_change_%s' % keyword):
            return getattr(self, 'do_change_%s' % keyword)(line.split()[1:])
        
        return super().do_change(line)
        

    def find_arrays(self, input_text):
        pattern = re.compile(r"\[[^\]]*\]", re.IGNORECASE)
        return pattern.findall(input_text)

    def find_observable(self, input_text): #we accept input as "observable" or "observable_name"
        # pattern = re.compile(r"lambda p: p\.[A-Za-z0-9]+", re.IGNORECASE)
        # output = pattern.findall(input_text)
        # if output == []:
        pattern = re.compile(r"[A-Za-z]+", re.IGNORECASE)
        output = pattern.findall(input_text)
        if len(output) > 1:
            pattern = re.compile(r"[A-Za-z]+_[A-Za-z]+", re.IGNORECASE)
            output = pattern.findall(input_text)
        return pattern.findall(input_text)

    def do_change_helicity_direction(self, line):
        """Change the reference particle for the helicity frame, returns a list of pdg-codes.
        The structure accepted is change helicitty_direction [list of pdg-codes] observable [order of observable values]
        """
        
        pdg_codes = []
        lambda_function = ''
        order_particles = []
        reconstructed_line = ''

        for i in range(len(line)): #we reconstruct the line to use regex on the line
            reconstructed_line += str(line[i]) + ' '

        observable = self.find_observable(reconstructed_line)
        Arrays = self.find_arrays(reconstructed_line)

        for i in range(len(Arrays)):
            Arrays[i]  = [int(y) for y in Arrays[i].strip("[]").split(',') if y.strip()]
        
        pdg_codes = Arrays[0]
        if len(Arrays) > 1:
            order_particles = Arrays[1]
        else:
            order_particles = []
        if len(observable) > 0:
            lambda_function = observable[0]
        else:
            lambda_function = ''

        #check if the number of ordering parameters is the same as the number of particles selected
        if lambda_function == '' and len(order_particles) > 0:
            logger.error("An order option is given when no observable is selected (helicity referential direction option), the order can not be computed. Please ensure to select an observable among the one defined in the class lhe_parser.FourMomentum")
        if len(order_particles) > 0 and len(order_particles) != len(pdg_codes):
            logger.error("The number of ordering parameters is not the same as the number of particles selected for the helicity referential direction. Please ensure you give the same number of parameters")

        # We don't check what values are put in the arrays, if it is not correct, it will return an error later.

        self.helicity_direction = (pdg_codes, lambda_function, order_particles)


    def do_change_boost_choice(self, line):
        """change the momenta reference for the boost, returns a list of pdg-codes"""
        
        pdg_codes = []
        lambda_function = ''
        order_particles = []
        reconstructed_line = ''

        for i in range(len(line)): #we reconstruct the line to use regex on the line
            reconstructed_line += str(line[i]) + ' '

        observable = self.find_observable(reconstructed_line)
        Arrays = self.find_arrays(reconstructed_line)
        for i in range(len(Arrays)):
            Arrays[i]  = [int(y) for y in Arrays[i].strip("[]").split(',') if y.strip()]
        
        pdg_codes = Arrays[0]
        if len(Arrays) > 1:
            order_particles = Arrays[1]
        else:
            order_particles = []
        if len(observable) > 0:
            lambda_function = observable[0]
        else:
            lambda_function = ''

        #check if the number of ordering parameters is the same as the number of particles selected
        if lambda_function == '' and len(order_particles) > 0:
            logger.error("An order option is given when no observable is selected (boost option), the order can not be computed. Please ensure to select an observable among the one defined in the class lhe_parser.FourMomentum")
        if len(order_particles) > 0 and len(order_particles) != len(pdg_codes): #The code should work even if the two length are different but it is more clear like that for the user too
            logger.error("The number of ordering parameters is not the same as the number of particles selected for the boost. Please ensure you give the same number of parameters")

        # We don't check what values are put in the arrays, if it is not correct, it will return an error later.
        
        self.momenta_boost = (pdg_codes, lambda_function, order_particles)



    def do_change_order_helicities(self, line):
        """Change the order of the basis of helicities. It accepts inputs for density matrices full and partial"""

        if len(line) == 1 and line[0] == '[0]': # if order_helicitites [0], we take the default value
            return
        
        for i in range(len(line)):
            aux = line[i].strip("[],()")
            if aux != 'None':
                line[i] = int(aux)
            else:
                return #if "change order_helicities None" is the option, we do not change the default value 

        #Let the user enter the allowed_helicities in the complex form ie. [+1, +1, +1, -1, -1, +1, -1, -1] for 2 qubits for instance
        if len(line) == self.number_changing_helicities * self.number_combinations:
            self.allowed_helicities = line
        else: #this part deals with input of the form [basis for particle1] [basis for particle2] 
            cutted_line = []
            counter = 0
            for i in range(len(self.spins)):
                cutted_line.append(line[counter: counter + self.spins[i]])
                counter += self.spins[i]
            
            allowed_hel = []
            for i in range(len(cutted_line[0])):
                for j in range(len(cutted_line[1])):
                    allowed_hel.append(cutted_line[0][i])
                    allowed_hel.append(cutted_line[1][j])
                self.allowed_helicities = allowed_hel
    
    def do_change_symmetrise_initial_state(self, line):
        """
        Chooses whether the initial state should be symmetrised according to 2307.09675. For each event the production matrix calculated is
        R = R(theta) + R(theta + pi)
        """
        for i in range(len(line)): 
            line[i] = line[i].strip("[],()") 
        if line[0] == 'True':
            self.symmetrise_initial_state = True
        elif line[0] == 'False':
            self.symmetrise_initial_state = False
        else:
            logger.warning('Option symmetrise_initial_state not understood, set it to False. Please use the syntax: change symmetrise_initial_state True if you want to enable it.')
            self.symmetrise_initial_state = False
        

    def do_change_axis_referential(self, line):
        """
        Choses a particle in the initial state that is used as referential to define the production angle theta
        It can be useful for non-symetric initial states like u u~.
        It does accept only one pdg-code
        """
        for i in range(len(line)):
            aux = line[i].strip("[],()")
            if aux != 'None':
                line[i] = int(aux)
            else:
                return #if "change axis_referential None" is the option, we do not change the default value 
        self.axis_referential = line
    
    def do_change_matrix_normalisation(self,line):
        """
        Choses if the production matrix should be normalised by its trace or not.
        Default = True
        """
        self.matrix_normalisation, understood = parse_matrix_normalisation(line[0])
        if not understood:
            logger.warning('Option matrix_normalisation not understood, set it to True (the default). Please use the syntax: change matrix_normalisation False if you want to disable it.')


    def do_change_particle_in_density_matrix(self, line):
        """change the particle in the density matrix, calculates the number of particles changes,
           their spins and the number of combinations"""
        import itertools

        pdg_codes = []
        lambda_function = ''
        order_particles = []
        reconstructed_line = ''

        for i in range(len(line)): #we reconstruct the line to use regex on the line
            reconstructed_line += str(line[i]) + ' '

        observable = self.find_observable(reconstructed_line)
        Arrays = self.find_arrays(reconstructed_line)
        for i in range(len(Arrays)):
            Arrays[i]  = [int(y) for y in Arrays[i].strip("[]").split(',') if y.strip()]
        
        pdg_codes = Arrays[0]
        if len(Arrays) > 1:
            order_particles = Arrays[1]
        else:
            order_particles = []
        if len(observable) > 0:
            lambda_function = observable[0]
        else:
            lambda_function = ''

        #check if the number of ordering parameters is the same as the number of particles selected
        if lambda_function == '' and len(order_particles) > 0:
            logger.error("An order option is given when no observable is selected (particle in density matrix option), the order can not be computed. Please ensure to select an observable among the one defined in the class lhe_parser.FourMomentum")
        if len(order_particles) > 0 and len(order_particles) != len(pdg_codes):
            logger.error("The number of ordering parameters is not the same as the number of particles selected for the particles in density matrix. Please ensure you give the same number of parameters")

        # We don't check what values are put in the arrays, if it is not correct, it will return an error later.

        self.particle_in_density_matrix = (pdg_codes, lambda_function, order_particles) 

        self.number_changing_helicities = len(pdg_codes)

        particles = self.model['particles']

        self.spins = [] #list of spins degrees of freedom for each particle studied
        for particle_id in pdg_codes: #list on the pdg-code of the particles that we study
            for n_particles_model in range(len(particles)):
                if particles[n_particles_model]['pdg_code'] == particle_id or particles[n_particles_model]['pdg_code'] == -particle_id:
                    if particles[n_particles_model]['spin'] == 3 and particles[n_particles_model]['mass'] == 'ZERO': #if the particle is a massless boson, we set the spin d.o.f. to 2. Can it be problemtaic for some gauges ?
                        self.spins.append(particles[n_particles_model]['spin'] - 1)
                    else: #if the boson has a mass, we keep the 3 spin d.o.f.
                        self.spins.append(particles[n_particles_model]['spin'])

        #Calculation of the number of helicity combinations
        n_comb = 1
        for i in range(len(self.spins)):
            n_comb *= self.spins[i]
        self.number_combinations = n_comb

        #if the user didn't use the option or if it has not been read yet, fill it automatically here
        if self.allowed_helicities == None or self.allowed_helicities == [0]:
            base = {"2": [1, -1], "3": [1, 0, -1]} #if you want to have particles with higher spin, you need to add it here
            list_base = []
            for spin in self.spins:
                list_base.append(base[str(spin)])
                        
            new_combination = list_base[0]
            for i in range(1, len(list_base)):
                new_combination = list(itertools.product(new_combination, list_base[i]))
            aux = str(new_combination)
            new_combination_corrected = aux[1:-1].replace("(", "").replace(")", "").split(",")
            self.allowed_helicities = [int(elem) for elem in new_combination_corrected]

        # the default values for allowed_helicities are:
        # [+1, +1, +1, -1, -1, +1, -1, -1]
        # [+1, +1, +1, 0, +1, -1, 0, +1, 0, 0, 0, -1, -1, +1, -1, 0, -1, -1]
        # ....

        self.flag_particle_in_density_matrix = True


    def do_quit(self, line):
        """exit the reweighting module"""
        if self.has_run:
            return super().do_quit(line)
        
        if self.particle_in_density_matrix == None:
            logger.error("You have not chosen which particle to put in the density matrix, the density matrix computation can not be done. The command to specify the particles to take is 'change particle_in_density_matrix'.")

        logger.info("helicity_direction = \t" + str(self.helicity_direction))
        logger.info("particle_in_density_matrix = \t" + str(self.particle_in_density_matrix))
        logger.info("momenta_boost = \t" + str(self.momenta_boost))
        logger.info("allowed_helicities = \t" + str(self.allowed_helicities))
        logger.info("spins = \t" + str(self.spins))
        logger.info("number_changing_helicities = \t" + str(self.number_changing_helicities))
        logger.info("number_combinations = \t" + str(self.number_combinations))
        logger.info("axis_referential = \t" + str(self.axis_referential))
        logger.info("symmetrise_initial_state = \t" + str(self.symmetrise_initial_state))
        logger.info("matrix_normalisation = \t" + str(self.matrix_normalisation))

        if self.flag_particle_in_density_matrix == False:
            logger.error("Error: the reweight_card contains no option for the density mode")

        self.has_run = True
        self.run_cmd('launch --keep_card') #calls the function do_launch()



    def launch_actual_reweighting(self, param_card_iterator, 
                                              tag_name,
                                              type_rwgt,
                                              path_me):
        """
            This method overwrites the one in the parent class ReweightInterface when we want to do density matrix computation.
            It launches the computation of the density matrix for each event and computes the average density matrix.
        """
       
        import madgraph.various.Density_functions as dens
         
        start = time.time()
        # initialize the collector for the various re-weighting
        cross, ratio, ratio_square,error = {},{},{}, {}
        for name in type_rwgt + ['orig']:
            cross[name], error[name] = 0.,0.
            ratio[name],ratio_square[name] = 0., 0.# to compute the variance and associate error
        
        self.banner['MGDensity'] = 'helicity_direction = ' + str(self.helicity_direction) + '\n' + \
                                    'particle_in_density_matrix = ' + str(self.particle_in_density_matrix) + '\n' + \
                                    'momenta_boost = ' + str(self.momenta_boost) + '\n' + \
                                    'allowed_helicities = ' + str(self.allowed_helicities) + '\n' + \
                                    'number_changing_helicities = ' + str(self.number_changing_helicities) + '\n' + \
                                    'number_combinations = ' + str(self.number_combinations) + '\n' + \
                                    'axis_referential = ' + str(self.axis_referential) + '\n' + \
                                    'symmetrise_initial_state = ' + str(self.symmetrise_initial_state) + '\n' + \
                                    'matrix_normalisation = ' + str(self.matrix_normalisation)
        self.banner.pop('initrwgt') #we remove the reweight header because it does not correspond to the operations done
        output = open( self.lhe_input.path +'rw', 'w')
        #write the banner to the output file
        self.banner.write(output, close_tag=False)
            
        if self.lhe_input.closed:
            self.lhe_input = lhe_parser.EventFile(self.lhe_input.name)

        self.lhe_input.seek(0)
        count_errors = 0
        for event_nb,event in enumerate(self.lhe_input):
            #control logger
            if (event_nb % max(int(10**int(math.log10(float(event_nb)+1))),10)==0): 
                    running_time = misc.format_timer(time.time()-start)
                    logger.info('Event nb %s %s' % (event_nb, running_time))
            if (event_nb==10001): logger.info('reducing number of print status. Next status update in 10000 events')
            if (event_nb==100001): logger.info('reducing number of print status. Next status update in 100000 events')
            
            weight = self.calculate_weight(event)
            rho_temp = dens.DensityMatrixObservables(weight['orig'])

            if self.matrix_normalisation:
                event.density = rho_temp.get_rho_normalised().tolist()
                self.average_rho += rho_temp.get_rho_normalised() * event.wgt # weighted sum of the density matrices for the total density matrix
                self.total_wgt += event.wgt
            else:
                event.density = weight['orig']
                self.average_rho += rho_temp.density_array() # direct sum of non-normalised density matrices
                self.nevents +=1

            output.write(str(event))
                
        running_time = misc.format_timer(time.time()-start)
        logger.info('All event done  (nb_event: %s) %s' % (event_nb+1, running_time))     
        
        # Compute the average density matrix on write it on a .txt file
        rho_avg = [0 for i in range(len(self.average_rho))]
        if self.matrix_normalisation:
            for i in range(len(rho_avg)):
                rho_avg[i] = self.average_rho[i] / self.total_wgt
        else:
            for i in range(len(rho_avg)):
                rho_avg[i] = self.average_rho[i] / self.nevents

        write_average_density_matrix(rho_avg, self.lhe_input.name,
                                    output_dir=os.path.dirname(self.event_path))


        if self.output_type == "default":
            output.write('</LesHouchesEvents>\n')
            output.close()
        else:
            for key in output:
                output[key].write('</LesHouchesEvents>\n')
                output[key].close()
                if self.systematics and len(output) ==1:
                    try:
                        logger.info('running systematics computation')
                        import madgraph.various.systematics as syst
                        
                        if not isinstance(self.systematics, bool):
                            args = [output[key].name, output[key].name] + self.systematics
                        else:
                            args = [output[key].name, output[key].name]
                        if self.mother and self.mother.options['lhapdf']:
                            args.append('--lhapdf_config=%s' % self.mother.options['lhapdf'])
                        syst.call_systematics(args, result=open('rwg_syst_%s.result' % key[0],'w'),
                                            log=logger.info)
                    except Exception:
                        logger.error('fail to add systematics')
                        raise

        self.lhe_input.close()
        

        if not self.mother:
            name, ext = self.lhe_input.name.rsplit('.',1)
            target = '%s_out.%s' % (name, ext)            
        elif self.output_type != "default" :
            target = pjoin(self.mother.me_dir, 'Events', run_name, 'events.lhe')
        else:
            target = self.lhe_input.name
        
        if self.output_type == "default":
            files.mv(output.name, target)
            logger.info('Event %s have now the additional weight' % self.lhe_input.name)
        else:
            raise ValueError("Only the 'default' output_type is available for the density mode.")
        

        self.terminate_fortran_executables(new_card_only=True)

        #store result
        for name in cross:
            if name == 'orig':
                self.all_cross_section[name] = (cross[name], error[name])
            else:
                self.all_cross_section[(tag_name,name)] = (cross[name], error[name])


    def calculate_matrix_element(self, event, hypp_id, scale2=0, alphas=None):
        """ This method overwrites the method of the same name in the class ReweightInterface.
            It computes the production matrix R given the user's inputs.
            Output: new_value (the production matrix R for a single event)
        """

        relevant_model = getattr(self, 'original_model', None) or self.model
        if relevant_model:
            self.revert_merged = self._get_revert_merged_for(relevant_model)

        tag, order = event.get_tag_and_order(self.revert_merged)
        tag_orig, _ = event.get_tag_and_order(None)
        if self.keep_ordering:
            tag = self.get_ordered_tag(tag, order)

        # the crossings are not folded in this mode (tree_crossing_flag)
        found = self.find_matrix_elements(tag, tag_orig, self.id_to_path, {},
                                          0, event)
        if not found:
            misc.sprint(tag)
            misc.sprint(self.id_to_path)
            raise KeyError('This issue is caused because two different processes were used in the same terminal session with the density mode. Please retry in a new terminal.')
        return self.get_common_value(event, [
            self.evaluate_matrix_element(event, hypp_id, one, relevant_model)
            for one in found],
            any(getattr(one[0], 'decays', None) for one in found))

    def evaluate_matrix_element(self, event, hypp_id, found, relevant_model):
        """The production matrix of an event from `found`, one of the matrix
        elements of find_matrix_elements"""

        import madgraph.various.Density_functions as dens
        orig_order, Pdir, hel_dict, _, _ = found
        base = os.path.basename(os.path.dirname(Pdir))

        if base == 'rw_me':
            moduletag = (base, 2+hypp_id)
        else:
            moduletag = (base, 2)

        module = self.f2pylib[moduletag]

        if self.keep_ordering:
            all_p = [event.get_momenta(orig_order, merged_map=self.revert_merged)]
        else:
            all_p = event.get_all_momenta(orig_order, merged_map=self.revert_merged,
                                          decay_chain=True)

            if len(all_p) >1:
                if self.helicity_reweighting:
                    logger.warning("due to ordering ambiguity, we flip off helicity per helicity reweighting.")
                self.helicity_reweighting = False

        # add helicity information
        hel_order = event.get_helicity(orig_order, merged_map=self.revert_merged,
                                       decay_chain=not self.keep_ordering)
        if self.helicity_reweighting and 9 not in hel_order:
            nhel = hel_dict[tuple(hel_order)]
        else:
            nhel = -1

        pdg = self._pdg_for_me_call(event, orig_order, all_p[0], relevant_model)

        # same Monte-Carlo-mass projection as in ReweightInterface, and for the
        # same reason: this path boosts and rotates the momenta before the
        # matrix element sees them.  Again on the copy only.
        n_ini = len(orig_order[0])
        all_p = [lhe_parser.project_massless_partons(
                     p, pdg, relevant_model or self.model, n_initial=n_ini)
                 for p in all_p]

        # the particles are chosen -- and ranked, for an observable -- on the
        # lab-frame momenta, laid out in the matrix element's order like pdg
        # and all_p, so that a returned position is a leg for all three
        lab_p = event.get_momenta(orig_order, merged_map=self.revert_merged,
                                 decay_chain=not self.keep_ordering)
        self.set_event_beampol(module, event, lab_p, pdg, n_ini)
        boost_corrected = self.chose_particle_user_input(lab_p, pdg, self.momenta_boost, 'momenta_boost', fortran_format = False)
        all_p = self.method_boost_event(event, all_p, orig_order, hypp_id, boost_corrected)
        
        refChoice_corrected = self.chose_particle_user_input(lab_p, pdg, self.helicity_direction, 'helicity_direction', fortran_format = True)
        phi, theta = self.calculate_angles_rotation(refChoice_corrected, all_p, module)
        
        for i in range(len(all_p)):
            #This block allows to choose which initial state particle is chosen as reference to define theta.
            #If its pz is > 0 the default definition is correct, if it is < 0, then we need to add pi
            if 0 not in self.axis_referential:
                for k in range(len(self.axis_referential)):
                    if self.axis_referential[k] in orig_order[0]: #check whether the pdg is in the initial state
                        for j in range(len(orig_order[0])):
                            if self.axis_referential[k] == orig_order[0][j]:
                                pz_axis_referential = all_p[i][j][3]
                                break #we quit the loop once we found which particle in the initial state is in axis_referential
                        if pz_axis_referential < 0:
                            theta[i] += math.pi

            if self.symmetrise_initial_state: # if we want to calculate R(theta) + R(theta + pi)
                import copy
                theta_bis = [elem + math.pi for elem in theta]
                all_p_bis = copy.deepcopy(all_p)
                all_p_bis = self.rotation_density(module, all_p_bis, phi, theta_bis)

        all_p = self.rotation_density(module, all_p, phi, theta)

        if self.options['identical_particle_in_prod_and_decay'] == 'crash':
            if len(all_p) > 1:
                raise Exception("Ambiguous particle in production and decay. crash as requested by \'identical_particle_in_prod_and_decay\'")


        # POS of py_get_density: a leg of the matrix element, like pdg and all_p
        pos_corrected = self.chose_particle_user_input(lab_p, pdg, self.particle_in_density_matrix, 'particle_in_density_matrix', fortran_format = True)

        status = []
        for particle in event:
            status.append(int(particle.status))

        PDGs, _ = module.get_pdg_order()
        PREFIX = module.get_prefix()
        prefix_cor = []
        All_PDGs = []
        prefix_unique = []
            
        #Block to determine which sets of pdg-codes corresponds to which prefix
        for i in range(len(PREFIX)):
            prefix_cor.append(PREFIX[i].decode('UTF-8').strip().lower())
            if prefix_cor[i] not in prefix_unique:
                prefix_unique.append(prefix_cor[i])
        for i in range(len(PDGs)):
            All_PDGs.append(self.permutations_PGD(PDGs[i], status))

        # the module already holds the param_card of the events' banner
        # (handle_param_card)

        #The prefix is defined for a given event
        for k in range(len(All_PDGs)):
                if pdg in All_PDGs[k]:
                    prefix = prefix_cor[k]

        get_density = lambda *args: module.py_get_density(pdg, *args)
        procid = self.get_procid(orig_order)
        # mu_R: the mur of the <scales> tag when the event has one (mg7), else
        # SCALUP, which holds mu_F
        ren_scale2 = (event.get_ren_scale() if hasattr(event, 'get_ren_scale')
                      else event.scale)**2
        for i in range(len(all_p)):
            pinv = self.invert_momenta(all_p[i])
            # npdg = len(all_p[i]) #number of particles in the event
            # the argument mu_R**2 is a dummy argument for LO processes, else it is taken as the value given in the LHE file
            production_matrix = get_density(procid, pinv, pos_corrected, #self.number_changing_helicities,
                                            self.allowed_helicities, event.aqcd, ren_scale2)
            # NaN (z != z): no matrix element of the module evaluates these
            # legs in this order (f77_no_process in all_matrix.f).
            if any(z != z for z in production_matrix):
                raise Exception("Invalid density matrix: NaN returned for "
                    "event %s (pdg %s): no matrix element evaluates these "
                    "legs in this order." % (getattr(event, 'ievent', -1),
                                             list(pdg)))

            if self.symmetrise_initial_state:
                pinv_bis = self.invert_momenta(all_p_bis[i])
                production_matrix_bis = get_density(procid, pinv_bis, pos_corrected, #self.number_changing_helicities,
                                            self.allowed_helicities, event.aqcd, ren_scale2)
                
            if self.symmetrise_initial_state:
                rho_instance = dens.DensityMatrixObservables(production_matrix + production_matrix_bis, self.number_combinations * (self.number_combinations + 1) / 2)
                new_value = rho_instance.density_matrix
            else:
                rho_instance = dens.DensityMatrixObservables(production_matrix, self.number_combinations * (self.number_combinations + 1) / 2)
                new_value = rho_instance.density_matrix

        # An identically-zero density matrix is not a physical answer for an
        # event that is in the event file: either GET_DENSITY could not resolve
        # the flavour of the legs it was handed (typically merged-particle
        # labels 81/82/... reaching the fortran instead of the concrete PDGs),
        # or 'allowed_helicities' selects a helicity configuration that carries
        # no amplitude. Do not average it in: the trace is zero, so with
        # matrix_normalisation on the normalisation is 0/0 and the average
        # density matrix comes back as NaN; with it off the event silently
        # dilutes the average. Refuse loudly, as the matrix-element path does.
        if not any(new_value):
            raise Exception("Invalid density matrix: only zeros returned for "
                "event %s (pdg %s). Check that the flavour of every leg can be "
                "resolved and that 'allowed_helicities' selects a contributing "
                "helicity configuration." % (getattr(event, 'ievent', -1), list(pdg)))

        return new_value



    def calculate_weight(self, event, sud_mod=None):
        """ This method overwrites the method of the same name in the class ReweightInterface.
            For this mode, it does not do a lot.
            Output: {'orig': w_orig} (dictionary with the production matrix as value)
        """
        w_orig = self.calculate_matrix_element(event, 0)
        return {'orig': w_orig}


    def method_boost_event(self, event, all_p, orig_order, hypp_id, boost_corrected):
        """ This method overwrites the method of the same name in the class ReweightInterface.
            boost_corrected are positions (python format) in orig_order, like the momenta in all_p.
            Output: new_all_p (all the boosted momenta of a given event)
        """

        if 0 in self.momenta_boost[0]: #if we don't want to boost the system
            return all_p
        if -1 in boost_corrected:
            return all_p

        # boost_corrected holds legs of the matrix element (0-based), the
        # order all_p is in. This used to count the event's own lines,
        # status-2 ones included, against them -- another particle whenever
        # the LHE order is not the matrix element's, or a resonance line sits
        # before the chosen leg.
        # Each assignment of identical particles in all_p is its own guess of
        # which particle sits on those legs, so each gets the frame of its own
        # legs (one boost from all_p[0] for all of them left the others'
        # chosen legs moving). Boosted directly, like the base class's frame
        # and zboost branches, rather than re-read from a boosted copy of the
        # event.
        return [self._boost_to_chosen_legs(p, boost_corrected) for p in all_p]

    def _boost_to_chosen_legs(self, momenta, positions):
        """``momenta`` in the rest frame of the legs ``positions`` (0-based)"""
        pboost = lhe_parser.FourMomentum()
        for position in positions:
            pboost += lhe_parser.FourMomentum(momenta[position])

        if abs(pboost.px/pboost.E) < 1e-10 and abs(pboost.py/pboost.E) < 1e-10 and abs(pboost.pz/pboost.E) < 1e-10:
            #if we try to boost with a 4-momentum like [M, 0, 0, 0], we return the momenta without any boost
            return momenta
                
        if abs(pboost.px/pboost.E) < 1e-10:
            pboost.px = 0.
        if abs(pboost.py/pboost.E) < 1e-10:
            pboost.py = 0.
        if abs(pboost.pz/pboost.E) < 1e-10:
            pboost.pz = 0.

        return self.boost_momenta_to_rest_frame(momenta, pboost)



    @staticmethod
    def chose_particle_user_input(momenta, pdg, user_input, name_input, fortran_format = False):
        """
        This function transforms the user_input for a given name_input into the position of particles in the original order.
        The position of the particles can then be used to boost, rotate the event, etc.
        user_input = (pdg codes, observable, ranks). The j-th position returned corresponds to the j-th pdg code given by the user,
        such that the order of the user is kept (it is the order of the particles in the density matrix).
        For each pdg code, the candidates are the particles of the process with this pdg code:
          - without observable, the k-th occurrence of a pdg code in the user input takes the k-th candidate in the original order
          - with an observable, the candidates are ranked in decreasing order of the observable (evaluated on momenta). The k-th
            occurrence of a pdg code takes the k-th candidate, or the candidate of rank user_input[2][j] if ranks are given.
        momenta: momenta of the event in the original order, pdg: pdg codes in the original order
        fortran_format = True, means that we use the Fortran format for indices, so lists begin at 1, else we use Python format.
        Output: position_particles ([-1] if the option is not used)
        """
        pdg_to_chose, observable = list(user_input[0]), user_input[1]
        if 0 in pdg_to_chose: # if the user does not want to use this input
            return [-1]

        ranks = list(user_input[2]) if observable else [] # a ranking without observable is ignored (an error is already printed when reading the card)
        if observable and not isinstance(getattr(lhe_parser.FourMomentum, observable, None), property):
            raise ValueError(f'The observable {observable} is not recognised. Observables are defined in the class FourMomentum of lhe_parser.')
        if ranks and len(ranks) != len(pdg_to_chose):
            raise ValueError(f'The number of particle in {name_input}[0] and the number of ranks in {name_input}[2] do not match.')

        # candidates[pid] are the positions of the particles with this pdg code, in the original order
        candidates = {pid: [i for i in range(len(pdg)) if pdg[i] == pid] for pid in set(pdg_to_chose)}
        for pid in candidates:
            if not candidates[pid]:
                raise ValueError(f'The pdg inputs for {name_input} are not correct. The pdg {pid} is not present in the process.')

        if observable:
            values = {i: getattr(lhe_parser.FourMomentum(momenta[i]), observable) for pos in candidates.values() for i in pos}
            if any(len(set(values[i] for i in pos)) != len(pos) for pos in candidates.values()):
                # if several particles of same pdg have the same value of the observable, we can not rank them so we use the default order.
                # we do not crash the code because it can happen randomly for an event, even if the user_input is correct
                logger.warning(f"Some particles in {name_input} have the same value for the observable given. For this event the order of the observable is not taken into account.")
            else:
                for pid in candidates:
                    candidates[pid] = sorted(candidates[pid], key=lambda i: values[i], reverse=True) #ranking the particles via the observable's value

        position_particles = []
        for j, pid in enumerate(pdg_to_chose):
            rank = ranks[j] if ranks else pdg_to_chose[:j].count(pid)
            try:
                position = candidates[pid][rank]
            except IndexError:
                if ranks:
                    raise ValueError(f'There are not enough identical particles for the rank you chose in {name_input}. Please change your input')
                raise ValueError(f'The pdg inputs for {name_input} are not correct. The pdg {pid} is not present {pdg_to_chose.count(pid)} times in the process.')
            if position in position_particles:
                raise ValueError(f'The same particle (pdg {pid}) is selected twice in {name_input}. Please change your input')
            position_particles.append(position)

        if fortran_format: # we add +1 because Fortran indices begin at 1 instead of 0 as in Python
            position_particles = [i + 1 for i in position_particles]
        return position_particles

    def calculate_angles_rotation(self, position_particles, all_p, module):
        """ Compute the angles theta and phi given the user's inputs.
            Output: phi and theta for each element of all_p
        """
        if -1 not in position_particles:
            phi, theta = [0] * len(all_p), [0] * len(all_p)
            for i in range(len(all_p)):
                pref = [0, 0, 0, 0]
                for j in range(len(position_particles)):
                    for k in range(len(pref)):
                        pref[k] += all_p[i][position_particles[j] - 1][k]
                phi[i], theta[i] = module.refchoicep(pref)
        else:
            phi, theta = [0] * len(all_p), [0] * len(all_p)

        return phi, theta
    
    def rotation_density(self, module, all_p, phi, theta):
        nexternal = len(all_p[0])
        for i in range(len(all_p)):
                all_p[i] = self.invert_momenta(all_p[i]) #put in fortran format
                all_p[i] = module.rotationp(all_p[i], phi[i], theta[i], nexternal)
                all_p[i] = self.invert_momenta(all_p[i]) #put back into python format

                for j in range(len(all_p[i])):
                    all_p[i][j] = tuple(all_p[i][j])
        return all_p
    
    def permutations_PGD(self, PDG: list[int], status: list[int])-> list[list[int]]:
        """
        Input: a list of PDGs + a list of status
        Output: all the possible PDGs permutations keeping incoming and outcoming particles separate
        """
        from itertools import permutations
        nincoming, noutcoming = 0, 0
        End = []

        for i in range(len(status)):
            if status[i] == -1:
                nincoming += 1
            elif status[i] == +1:
                noutcoming += 1
            elif status[i] == 2 or status[i] == -2: #if the particle is an intermediate particle, we keep them in the final state, it is to the user to not put them in the density matrix
                noutcoming += 1
            else:
                raise ValueError("Status not recognised.")

        InitialState = PDG[0:nincoming]
        FinalState = PDG[nincoming:]
        All_InitialState = list(set(list(permutations(InitialState))))
        All_FinalState = list(set(list(permutations(FinalState))))
        
        list_initial_states = [list(All_InitialState[i]) for i in range(len(All_InitialState))]
        list_final_states = [list(All_FinalState[i]) for i in range(len(All_FinalState))]
        
        for i in range(len(list_initial_states)):
                for j in range(len(list_final_states)):
                        End.append(list_initial_states[i] + list_final_states[j])

        return End
