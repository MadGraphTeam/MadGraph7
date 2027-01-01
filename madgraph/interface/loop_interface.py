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
"""A user friendly command line interface to access all MadGraph7 features.
   Uses the cmd package for command interpretation and tab completion.
"""

from __future__ import absolute_import
import copy
import os
import shutil
import time
import logging
import re
import sys

import madgraph
from madgraph import MG4DIR, MG5DIR, MadGraph5Error, FlavorGroupingError, \
                     MadMatrixRefusal
import madgraph.interface.madgraph_interface as mg_interface
import madgraph.interface.extended_cmd as cmd
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.interface.extended_cmd as extended_cmd
import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph.loop.loop_base_objects as loop_base_objects
import madgraph.loop.loop_helas_objects as loop_helas_objects
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.core.helas_objects as helas_objects
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.iolibs.file_writers as writers
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.various.misc as misc
from madgraph.various import ninjars_install
import madgraph.fks.fks_base as fks_base
import aloha

# Special logger for the Cmd Interface
logger = logging.getLogger('cmdprint')

#useful shortcut
pjoin = os.path.join

class CheckLoop(mg_interface.CheckValidForCmd):

    def check_display(self, args):
        """ Check the arguments of the display diagrams command in the context
        of the Loop interface."""
        
        mg_interface.MadGraphCmd.check_display(self,args)

        # 'display diagrams' also accepts options (--no_open, --merge, ...) which
        # must not be mistaken for a diagram type or for the output directory
        positional = [a for a in args[1:] if not a.startswith('-')]

        if all([not amp['process']['has_born'] for amp in self._curr_amps]):
            if args[0]=='diagrams' and positional and positional[0]=='born':
                raise self.InvalidCmd("Processes generated do not have born diagrams.")

        if args[0]=='diagrams' and len(positional)>=2 and positional[0] not in ['born','loop']:
            raise self.InvalidCmd("Can only display born or loop diagrams, not %s."%positional[0])

    def check_tutorial(self, args):
        """check the validity of the line"""
        if len(args) == 0:
            #this means mg5 tutorial
            args.append('MadLoop')
        else:
            return mg_interface.CheckValidForCmd.check_tutorial(self,args)

    def check_add(self, args):
        """ If no model is defined yet, make sure to load the right loop one """
        
        if not self._curr_model:
            pert_coupl_finder = re.compile(r"^(?P<proc>.+)\s*\[\s*((?P<option>\w+)"+
                        r"\s*\=)?\s*(?P<pertOrders>(\w+\s*)*)\s*\]\s*(?P<rest>.*)$")
            pert_coupl = pert_coupl_finder.match(' '.join(args))
            model_name = 'loop_sm'
            if pert_coupl:
                pert_coupls = pert_coupl.group("pertOrders")
                if "QED" in pert_coupls:
                    model_name = 'loop_qcd_qed_sm'
            self.do_import('model %s'%model_name)
        
        mg_interface.MadGraphCmd.check_add(self,args)
    
    def check_output(self, args, default='standalone_fortran'):
        """ Check the arguments of the output command in the context
        of the Loop interface."""

        # `standalone` is the C++ virtual of MadMatrix where it can evaluate the
        # processes, and otherwise `standalone_fortran`, the Fortran of MadLoop
        # (LoopInterface.do_output).
        mg_interface.MadGraphCmd.check_output(self,args, default=default)

        if self._export_format != 'standalone' and \
                self._export_format not in self.supported_ML_format:
            raise self.InvalidCmd("not supported format %s" % self._export_format)

        
    def check_launch(self, args, options):
        """ Further check that only valid options are given to the MadLoop
        default launcher."""
        
        mg_interface.MadGraphCmd.check_launch(self,args,options)
        if int(options.cluster) != 0 :
            return self.InvalidCmd, 'MadLoop standalone runs cannot be '+\
                                    'performed on a cluster.'
        
        if int(options.multicore) != 0 :
            logger.warning('MadLoop standalone can only run on a single core,'+\
                                                ' so the -m option is ignored.')
            options.multicore = '0'
        
        if options.laststep != '' :
            logger.warning('The -laststep option is only used for Madevent.'+\
                           'Ignoring this option')
            options.multicore = ''
        
        if options.interactive :
            logger.warning('No interactive mode for MadLoop standalone runs.')
            options.interactive = False

class CheckLoopWeb(mg_interface.CheckValidForCmdWeb, CheckLoop):
    pass

class CompleteLoop(mg_interface.CompleteForCmd):
    
    def complete_display(self, text, line, begidx, endidx):
        "Complete the display command in the context of the Loop interface"

        args = self.split_arg(line[0:begidx])

        if len(args) == 2 and args[1] == 'diagrams':
            return self.list_completion(text, ['born', 'loop'])
        else:
            return mg_interface.MadGraphCmd.complete_display(self, text, line,
                                                                 begidx, endidx)

class HelpLoop(mg_interface.HelpToCmd):

    def help_display(self):   
        mg_interface.MadGraphCmd.help_display(self)
        logger.info("   In ML5, after display diagrams, the user can add the option")
        logger.info("   \"born\" or \"loop\" to display only the corresponding diagrams.")


class CommonLoopInterface(mg_interface.MadGraphCmd):
    """ An additional layer between MadGraphInterface and LoopInterface as well
    as aMCatNLO interface, to put the common feature of these two here."""

    def rate_proc_difficulty(self, proc, mode):
        """ Gives an integer more or less representing the difficulty of the process.
        For now it is very basic and such that "difficult" processes start at 
        a value of about 35."""
        
        def pdg_difficulty(pdg):
            """ Gives a score from the pdg of a leg to state how it increases the
            difficulty of the process """
            # For now, it is only based on the color charge. One can change that
            # of course.
            part=self._curr_model.get_particle(pdg)
            if abs(part.get_color())==1:
                return 2
            elif abs(part.get_color())==3:
                return 3
            elif abs(part.get_color())==6:
                return 4
            elif abs(part.get_color())==8:
                return 6

        score = 0
        for leg in proc.get('legs'):
            if isinstance(leg,base_objects.MultiLeg):
                score += max([pdg_difficulty(id) for id in leg['ids']])
                # add one if it has more than one particle
                if len(leg['ids'])>1:
                    score += 1
            else:
                score += pdg_difficulty(leg.get('id'))
        
        # No integration planned right away if only virtual, remove 6
        if proc['NLO_mode']=='virt':
            score = score - 6
        # Only reals, then again remove 6
        if proc['NLO_mode']=='real':
            score = score - 6
        # If tree only then it is easy
        if proc['NLO_mode']=='tree':
            return 0
        return score

    def do_set(self, line, log=True):
        """Set the loop optimized output while correctly switching to the
        Feynman gauge if necessary.
        """

        mg_interface.MadGraphCmd.do_set(self,line,log)
        
        args = self.split_arg(line)
        self.check_set(args)

        if args[0] == 'gauge' and args[1] == 'unitary' and \
            not self.options['gauge']=='unitary' and \
            isinstance(self._curr_model,loop_base_objects.LoopModel) and \
                 not self._curr_model['perturbation_couplings'] in [[],['QCD']]:
            if log: logger.warning('You will only be able to do tree level and QCD'+\
                                           ' corrections in the unitary gauge.')

    def proc_validity(self, proc, mode):
        """ Check that the process or processDefinition describes a process that 
        ML5 can handle. Mode specifies who called the function,
        typically ML5, ML5_check or aMCatNLO. This allows to relieve some limitation
        depending on the functionality."""

        tool = 'MadLoop' if mode.startswith('ML5') else 'aMC@NLO'
        # The threshold for the triggering of the 'Warning difficult process'
        # message.
        difficulty_threshold = 100
        # Check that we have something    
        if not proc:
            raise self.InvalidCmd("Empty or wrong format process, please try again.")
        
        # Check that we have the same number of initial states as
        # existing processes
        if self._curr_amps and self._curr_amps[0].get_ninitial() != \
            proc.get_ninitial():
            raise self.InvalidCmd("Can not mix processes with different number of initial states.")               

#        It is partially supported for now if the initial state is not charged
#        under the gauge group perturbed.
#        if proc.get_ninitial()==1 and tool=='aMC@NLO':            
#            raise self.InvalidCmd("At this stage %s cannot handle decay process."%tool+\
#                                  "\nIt is however a straight-forward extension which "+\
#                                  "will come out with the next release.")                           

#        Now all checks should support multi-particle label for loops as well.
        if isinstance(proc, base_objects.ProcessDefinition) and mode=='ML5':
            if proc.has_multiparticle_label():
                raise self.InvalidCmd(
                  "When running ML5 standalone, multiparticle labels cannot be"+\
                  " employed.")
        
        if proc['decay_chains']:
            raise self.InvalidCmd(
                  "ML5 cannot yet decay a core process including loop corrections.")
        
        if proc.are_decays_perturbed():
            raise self.InvalidCmd(
                  "The processes defining the decay of the core process cannot"+\
                  " include loop corrections.")
        
        if not proc['perturbation_couplings'] and mode.startswith('ML5'):
            raise self.InvalidCmd(
                "Please perform tree-level generations within default MG5 interface.")
        if not 'real':
            if not isinstance(self._curr_model,loop_base_objects.LoopModel) or \
                                             not proc['perturbation_couplings']:
                raise self.InvalidCmd(
                "The current model does not allow for loop computations.")
        
            miss_order = [ p_order for p_order in proc['perturbation_couplings'] \
                if p_order not in self._curr_model.get('perturbation_couplings')]
            if len(miss_order)>0 and not 'real' in mode:
                raise self.InvalidCmd(
                    "Perturbation orders %s not among"%str(miss_order) + \
                    " the perturbation orders allowed for by the loop model.")
                
            if proc['perturbation_couplings'] not in [[],['QCD']]:
                raise self.InvalidCmd(
                    "The process perturbation coupling orders %s are beyond "+\
                    "tree level or only QCD corrections. MadLoop can only work"+\
                    " in the Feynman gauge for these. Please set the gauge to "+\
                                                      " Feynman and try again.")
                
        proc_diff = self.rate_proc_difficulty(proc, mode)
        logger.debug('Process difficulty estimation: %d'%proc_diff)
        if proc_diff >= difficulty_threshold:
            msg = """
  The %s you attempt to generate appears to be of challenging difficulty, but it will be tried anyway. If you have successfully studied it with MadGraph7, please report it.
"""
            logger.warning(msg%proc.nice_string().replace('Process:','process'))

        if proc['perturbation_couplings'] and proc['orders'] and not proc['squared_orders']:
            if any(val not in [0,99] for val in proc['orders'].values()):
                message = "Potentially ambiguous syntax detected. Note that the syntax of paper 1804.10017 (used in 3.0.x) is not used anymore (since version 3.1.0).\n" +\
                    'If you want to follow the syntax of that paper, you can just replace "QED" by "aEW" and "QCD" by "aS".\n' +\
                    'More information here: http://amcatnlo.cern.ch/co.htm\n'
                if not self.options['acknowledged_v3.1_syntax']:
                    raise Exception(message+ 'If you know the current meaning of the syntax you can bypass this crash by running (once per machine) this command:\n set acknowledged_v3.1_syntax True --global')





    # The loop_type that 'nlo_flavor_grouping auto' groups: those of the aMC@NLO
    # interface, and [noborn=], which only 'output madevent' writes with merged
    # flavours (MadGraphCmd.do_output). Not [virt=]: other codes link its
    # libraries. Nor [LIxtree=]: no rate with several flavours was ever checked.
    _auto_grouped_loop_types = ('all', 'real', 'LOonly', 'real_init', 'noborn')

    def nlo_flavor_grouping_kept(self, loop_type='virtual'):
        """Whether NLO, [virt=] and [noborn=] processes keep the merged
        flavours of the current model (set nlo_flavor_grouping)."""
        grouping = self.options.get('nlo_flavor_grouping', 'auto')
        if not (grouping and self.options.get('apply_flavor_grouping', True)):
            return False
        if grouping == 'auto' and \
                loop_type not in self._auto_grouped_loop_types:
            return False
        if self._curr_model and not self._curr_model.merged_particles:
            return False
        # [LOonly=]: the physical flavour rows of a P directory come from its real
        # emission processes, and it has a single, fake FKS configuration.
        # --ewsudakov: the SU(2) partners and the charges are those of one flavour,
        # and its amplitudes have no merged class yet
        # (dev/notes/nlo_madmatrix_ewsudakov_phase3f.md).
        physical = '[LOonly=]' if loop_type == 'LOonly' else \
                   '--ewsudakov' if getattr(self, 'ewsudakov', False) else None
        if physical:
            logger.info('Flavor grouping is not supported for %s: using '
                        'physical flavours.' % physical)
            return False
        if not self._curr_model:
            # _validate_loop_model imports sm, which keeps its grouping
            return True
        reason = self._curr_model.get_flavor_grouping_unsupported_reason()
        if reason:
            logger.info('Flavor grouping is not supported at NLO for model '
                        '%s (%s): using physical flavours.' %
                        (self._curr_model.get('name'), reason))
            return False
        return True

    def validate_model(self, loop_type='virtual', coupling_type='QCD', stop=True):
        """Use physical flavours for NLO, including any automatic model upgrade,
        unless nlo_flavor_grouping keeps the merged flavours."""
        if self.nlo_flavor_grouping_kept(loop_type):
            return self._validate_loop_model(loop_type, coupling_type, stop)

        if self._curr_model and self._curr_model.merged_particles:
            # (NLO processes survive an 'import model': they can be physical
            # although the current model is merged)
            if any(amp.get('process').get('model').merged_particles
                   for amp in self.get_joined_amplitudes(loop_type)):
                raise FlavorGroupingError('A process that needs physical '
                    'flavours can not join processes with merged ones')
            self.reload_model_with_physical_flavors()
        with misc.TMP_variable(self.options, 'apply_flavor_grouping', False):
            return self._validate_loop_model(loop_type, coupling_type, stop)

    def reload_model_with_physical_flavors(self):
        """Import the current model again without its merged flavours. The
        multiparticle labels are kept, the generated processes are lost."""

        if self.model_edited_since_import():
            raise self.InvalidCmd('NLO generation requires physical flavours. '
                'Use "set apply_flavor_grouping False" before importing and '
                'modifying this model.')
        logger.info('Reloading the model with physical flavours, which it keeps '
                    "until the next 'import model'.")
        model = self._curr_model.get('modelpath+restriction')
        import_flags = [flag for flag in self.history.get('full_model_line').split()
                        if flag in ('-modelname', '--modelname', '--noprefix')]
        multiparticles = self.get_physical_labels(self._multiparticles)
        # do_import clears both the current process and its generate line.
        generate_info = self._generate_info
        with misc.TMP_variable(self.options, 'apply_flavor_grouping', False):
            mg_interface.MadGraphCmd.do_import(
                self, ' '.join(['model', model] + import_flags))
        self._generate_info = generate_info
        self._multiparticles.update(multiparticles)

    def get_physical_labels(self, labels):
        """Multiparticle labels with the members of the merged particles of the
        current model instead of the merged particles."""

        merged = self._curr_model.merged_particles

        def physical_members(values):
            # Aliases such as "all" can contain merged IDs. Preserve signed
            # members and alternative groups.
            result = []
            for value in values:
                if isinstance(value, list):
                    expanded = [physical_members(value)]
                elif abs(value) in merged:
                    sign = 1 if value > 0 else -1
                    expanded = [sign * pid for pid in merged[abs(value)]]
                else:
                    expanded = [value]
                for member in expanded:
                    if member not in result:
                        result.append(member)
            return result

        return {name: physical_members(values)
                for name, values in labels.items()}

    def get_joined_amplitudes(self, loop_type):
        """The amplitudes generated so far that a process of this loop_type
        joins. ('virtual' is also the type of the check command, which joins
        none.)"""

        if loop_type in ('noborn', 'LIxtree'):
            return self._curr_amps
        if loop_type != 'virtual' and getattr(self, '_fks_multi_proc', None):
            return [born.born_amp for born in
                    self._fks_multi_proc.get('born_processes')]
        return []

    def get_generation_settings(self):
        """What the processes of a line depend on, besides the line: the model,
        the multiparticle labels and the options."""

        options = dict((key, self.options[key]) for key in
                       self.options_madgraph if key != 'stdout_level')
        model = (self._curr_model['name'] if self._curr_model else None,
                 options.pop('gauge'), options.pop('complex_mass_scheme'))
        return model, copy.deepcopy(self._multiparticles), options

    def generate_or_ungroup(self, line, generate, previous):
        """generate(line), a process with loop or real corrections. With
        'nlo_flavor_grouping auto', a request that needs physical flavours gets
        them, and so do the previous lines of the process definition, given as
        (line, get_generation_settings)."""

        try:
            generate(line)
        except FlavorGroupingError as error:
            if self.options['nlo_flavor_grouping'] != 'auto':
                raise
            self.generate_with_physical_flavors(error.reason, generate,
                previous + ((line, self.get_generation_settings()),))

    def generate_with_physical_flavors(self, reason, generate, lines):
        """Reload the model with physical flavours, and generate the lines
        again with them, each with its own labels and options."""

        current = self.get_generation_settings()[0]
        if not lines or any(model != current for _, (model, _, _) in lines):
            raise self.InvalidCmd('%s. The previous processes have merged '
                'flavours and can not be generated again: their lines are not '
                'known, or the model changed since then. Use "set '
                'nlo_flavor_grouping False" before the first process.' % reason)
        logger.info('No flavor grouping: %s.' % reason, '$MG:BOLD')
        lines = [(line, self.get_physical_labels(labels), options)
                 for line, (_, labels, options) in lines]
        self.reload_model_with_physical_flavors()
        self._fks_multi_proc = fks_base.FKSMultiProcess()
        self._fks_process_lines = ()
        if len(lines) > 1:
            logger.info('Generating all the process lines again with physical '
                        'flavours.')
        for line, labels, options in lines:
            with misc.TMP_variable(self, '_multiparticles', labels), \
                 misc.TMP_variable(self.options, list(options),
                                   list(options.values())):
                generate(line)

    def _validate_loop_model(self, loop_type, coupling_type, stop):
        """Upgrade sm to loop_sm and select a supported gauge if needed."""

        # Allow to call this function with a string instead of a list of
        # perturbation orders.
        if isinstance(coupling_type,str):
            coupling_type = [coupling_type,]

        # Everything below assumes a model. [virt=]/[real=] get one from
        # check_generate before we are called, but master_interface calls us
        # directly for [noborn=], ahead of create_loop_induced's check_add.
        if not self._curr_model:
            logger.info("No model currently active, so we import the Standard Model")
            self.do_import('model sm')

        active_interface = getattr(self, 'current_interface', None)

##        if coupling_type!= ['QCD'] and loop_type not in ['virtual','noborn']:
##            c = ' '.join(coupling_type)
##            raise self.InvalidCmd('MadGraph7 can only handle QCD at NLO accuracy.\n We can however compute loop with [virt=%s].\n We can also compute cross-section for loop-induced processes with [noborn=%s]' % (c,c))
        if self._curr_model.merged_particles:
            unsupported_reason = self._curr_model.\
                get_flavor_grouping_unsupported_reason()
            if unsupported_reason:
                raise self.InvalidCmd(
                    'Flavor grouping is not supported for NLO model %s: %s. '
                    'Run "set apply_flavor_grouping False" and re-import the '
                    'model.' % (self._curr_model.get('name'),
                                unsupported_reason))
            logger.debug('Keep supported flavor grouping for loop computations')
        
        if not isinstance(self._curr_model,loop_base_objects.LoopModel) or \
           self._curr_model['perturbation_couplings']==[] or \
           any((coupl not in self._curr_model['perturbation_couplings']) \
           for coupl in coupling_type):
            if loop_type.startswith('real') or loop_type == 'LOonly' and self._curr_model:
                if loop_type == 'real':
                    logger.info(\
                      "Beware that real corrections are generated from a tree-level model.")
                if loop_type == 'real_init' and \
                               self._curr_model.get('name').split('-')[0]!='sm':
                    logger.info(\
                      "You are entering aMC@NLO with a model which does not "+\
                                                   " support loop corrections.")
            else:
                logger.info(\
                  "The current model %s does not allow to generate"%self._curr_model.get('name')+
                  " loop corrections of type %s."%str(coupling_type))
                model_path = self._curr_model.get('modelpath')
                model_name = self._curr_model.get('name')
                if model_name.split('-')[0]=='loop_sm':
                    model_name = model_name[5:]
                if model_name.split('-')[0]=='sm':
                    # So that we don't load the model twice
                    if not self.options['gauge']=='Feynman' and 'QED' in coupling_type:
                        logger.info('Switch to Feynman gauge because '+\
                          'model loop_qcd_qed_sm is restricted only to Feynman gauge.')
                        self._curr_model = None
                        mg_interface.MadGraphCmd.do_set(self,'gauge Feynman')
                    if coupling_type == ['QCD',]:
                        add_on = ''
                    elif coupling_type in [['QED'],['QCD','QED']]:
                        add_on = 'qcd_qed_'
                    else:
                        raise MadGraph5Error(
                          "The perturbation coupling cannot be '%s'"\
                                    %str(coupling_type)+" in SM loop processes")

                    logger.info("MadGraph7 now loads 'loop_%s%s'."%(add_on,model_name))

                    #import model with correct treatment of the history
                    #self.history.move_to_last('generate')
                    #last_command = self.history[-1]
                    self.exec_cmd(" import model loop_%s%s" % (add_on,model_name), precmd=False)
                    if active_interface and hasattr(self, 'change_principal_cmd') and \
                        getattr(self, 'current_interface', None) != active_interface:
                        self.change_principal_cmd(active_interface)
                    #self.history.append(last_command)
                elif stop:
                    raise self.InvalidCmd(
                      "The model %s cannot handle loop processes"%model_name)    
                    
        if loop_type and not loop_type.startswith('real') and \
                 not self.options['gauge']=='Feynman' and \
                 not self._curr_model['perturbation_couplings'] in [[],['QCD']]:
            if 1 in self._curr_model.get('gauge'):
                logger.info("Setting gauge to Feynman in order to process all"+\
                           " possible loop computations available in the model.")
                mg_interface.MadGraphCmd.do_set(self,'gauge Feynman')
            else:
                logger.warning("You will only be able to do tree level and QCD"+\
      " corrections with this model because it does not support Feynman gauge.")

class LoopInterface(CheckLoop, CompleteLoop, HelpLoop, CommonLoopInterface):
          
    supported_ML_format = ['standalone_fortran', 'standalone_rw', 'matchbox'] 
    
    def __init__(self, mgme_dir = '', *completekey, **stdin):
        """ Special init tasks for the Loop Interface """

        mg_interface.MadGraphCmd.__init__(self, mgme_dir = '', *completekey, **stdin)
        self.setup()
    
    def setup(self):
        """ Special tasks when switching to this interface """

        # Refresh all the interface stored value as things like generated
        # processes and amplitudes are not to be reused in between different
        # interfaces
        # Clear history, amplitudes and matrix elements when a model is imported
        # Remove previous imports, generations and outputs from history
        self.history.clean(remove_bef_last='import',
                           to_keep=['set','load','import', 'define'])
        # Reset amplitudes and matrix elements
        self._done_export=False
        self._curr_amps = diagram_generation.AmplitudeList()
        self._curr_matrix_elements = helas_objects.HelasMultiProcess()
        self._v4_export_formats = []
        self._export_formats = [ 'matrix', 'standalone_fortran', 'standalone' ]
        self._nlo_modes_for_completion = ['virt']
        self.validate_model()
        # Set where to look for CutTools installation.
        # In further versions, it will be set in the same manner as _mgme_dir so that
        # the user can chose its own CutTools distribution.
        self._cuttools_dir=str(os.path.join(self._mgme_dir,'vendor','CutTools'))
        if not os.path.isdir(os.path.join(self._cuttools_dir, 'src','cts')):
            logger.warning(('Warning: Directory %s is not a valid CutTools directory.'+\
                           'Using default CutTools instead.') % \
                             self._cuttools_dir)
            self._cuttools_dir=str(os.path.join(self._mgme_dir,'vendor','CutTools'))
        # Set where to look for IREGI installation
        self._iregi_dir=str(os.path.join(self._mgme_dir,'vendor','IREGI','src'))
        if not os.path.isdir(self._iregi_dir):
            logger.warning(('Warning: Directory %s is not a valid IREGI directory.'+\
                            'Using default IREGI instead.')%\
                           self._iregi_dir)
            self._iregi_dir=str(os.path.join(self._mgme_dir,'vendor','IREGI','src'))
    
    def do_display(self,line, *argss, **opt):
        """ Display born or loop diagrams, otherwise refer to the default display
        command """
        
        args = self.split_arg(line)
        #check the validity of the arguments
        self.check_display(args)
        
        if args[0]=='diagrams':
            if len(args)>=2 and args[1] in ['loop','born']:
                self.draw(' '.join(args[2:]),args[1])
            else:
                self.draw(' '.join(args[1:]),'all')
        else:
            mg_interface.MadGraphCmd.do_display(self,line,*argss,**opt)

    def do_output(self, line):
        """Main commands:Initialize a new Template or reinitialize one"""
        
        args = self.split_arg(line)
        # Check Argument validity
        self.check_output(args)
        
        noclean = '-noclean' in args
        force = '-f' in args 
        nojpeg = '-nojpeg' in args
        line_options = dict(arg[2:].split('=') for arg in args if arg.startswith('--') and '=' in arg)

        if self._export_format == 'standalone':
            if self.output_madmatrix(args, line_options, noclean):
                return
            # the directory, if it exists, is to be replaced (output_madmatrix)
            force = force or not noclean
            self._export_format = 'standalone_fortran'

        # Whatever the format we always output the quadruple precision routines
        # to allow for curing possible unstable points.
        aloha_original_quad_mode = aloha.mp_precision
        aloha.mp_precision = True

        if self._export_format not in self.supported_ML_format:
            raise self.InvalidCmd('ML5 only support "%s" as export format.' % \
                                  ''.join(self.supported_ML_format))

        if not os.path.isdir(self._export_dir) and self._export_format in ['matrix']:
            raise self.InvalidCmd('Specified export directory %s does not exist.'\
                                                         %str(self._export_dir))

        if not force and not noclean and os.path.isdir(self._export_dir)\
               and self._export_format.startswith('standalone'):
            # Don't ask if user already specified force or noclean
            logger.info('INFO: directory %s already exists.' % self._export_dir)
            logger.info('If you continue this directory will be cleaned')
            answer = self.ask('Do you want to continue?', 'y', ['y','n'])
            if answer != 'y':
                raise self.InvalidCmd('Stopped by user request')
            else:
                try:
                    shutil.rmtree(self._export_dir)
                except OSError:
                    raise self.InvalidCmd('Could not remove directory %s.'\
                                                         %str(self._export_dir))

        if self._export_format.startswith('standalone'):
            output_type = 'madloop'
        elif self._export_format == 'matchbox':
            output_type = 'madloop_matchbox'

        self._curr_exporter = export_v4.ExportV4Factory(self, \
                     noclean, output_type=output_type, group_subprocesses=False,
                     cmd_options=line_options)

        if self._export_format in ['standalone_fortran', 'matchbox']:
            self._curr_exporter.copy_template(self._curr_model)

        if self._export_format == "standalone_rw":
            self._export_format = "standalone_fortran"
            self._curr_exporter.copy_template(self._curr_model)
            self._export_format = "standalone_rw"

        # Reset _done_export, since we have new directory
        self._done_export = False

        # Perform export and finalize right away
        self.ML5export(nojpeg)

        # Automatically run finalize
        self.ML5finalize(nojpeg)
            
        # Remember that we have done export
        self._done_export = (self._export_dir, self._export_format)

        # Reset _export_dir, so we don't overwrite by mistake later
        self._export_dir = None

        # Put aloha back in its original mode.
        aloha.mp_precision = aloha_original_quad_mode


    def output_madmatrix(self, args, line_options, noclean):
        """`output standalone` with the C++ virtual of MadMatrix
        (madmatrix.output.ProcessExporterMadMatrixLoopStandalone). Returns
        False, with a warning that gives the reason, when MadMatrix cannot
        evaluate one of the processes: the output is then that of
        standalone_fortran. An existing directory is removed in both cases,
        once the user agrees, unless noclean."""
        from madmatrix import output as madmatrix_output
        exporter_class = madmatrix_output.MadMatrixExporterFactory.\
            get_exporter_class('loop_standalone')

        exists = os.path.isdir(self._export_dir)
        if exists and not noclean and \
                (os.path.realpath(os.getcwd()) + os.sep).startswith(
                    os.path.realpath(self._export_dir) + os.sep):
            raise self.InvalidCmd('The output cannot replace the current directory (%s).'
                                  % self._export_dir)
        if exists and '-f' not in args and not noclean:
            logger.info('INFO: directory %s already exists.' % self._export_dir)
            logger.info('If you continue this directory will be cleaned')
            if self.ask('Do you want to continue?', 'y', ['y','n']) != 'y':
                raise self.InvalidCmd('Stopped by user request')

        options = dict((arg[2:], True) for arg in args
                       if arg.startswith('--') and '=' not in arg)
        options.update(line_options)
        reasons = ((amp.get('process'), exporter_class.fortran_reason(
            amp.get('process'), self.options, options)) for amp in self._curr_amps)
        process, reason = next(((p, r) for p, r in reasons if r), (None, None))
        if reason:
            reason = 'The C++ virtual cannot replace the Fortran one for %s: %s.' % (
                process.nice_string(print_weighted=False, prefix=False), reason)
        elif noclean and exists:
            reason = 'The C++ virtual cannot be added to an existing directory (-noclean).'
        else:
            # not the matrix elements of a previous output, which its exporter
            # may have changed, nor these for a next one
            self._curr_matrix_elements = helas_objects.HelasMultiProcess()
            cwd = os.getcwd()
            try:
                self.write_madmatrix(exporter_class, options)
            except MadMatrixRefusal as error:
                reason = str(error)
            finally:
                os.chdir(cwd)
                self._curr_matrix_elements = helas_objects.HelasMultiProcess()
        if reason:
            if os.path.isdir(self._export_dir) and not (exists and noclean):
                shutil.rmtree(self._export_dir)
            logger.warning('MadMatrix (C++) cannot evaluate this output: it has '
                'the Fortran matrix elements of MadLoop, as "output '
                'standalone_fortran" writes. The reason: %s' % reason)
            return False
        logger.info('Output to directory %s done, with the C++ virtual of MadMatrix '
                    '("output standalone_fortran" writes the Fortran of MadLoop).'
                    % self._export_dir)
        self._done_export = (self._export_dir, self._export_format)
        # so that a next output does not overwrite it by mistake
        self._export_dir = None
        return True

    def write_madmatrix(self, exporter_class, line_options):
        """Write the output directory with the C++ virtual (output_madmatrix)."""
        loop_exporter = export_v4.ExportV4Factory(self, False,
            output_type='madloop', group_subprocesses=False, cmd_options=line_options)
        exporter_options = dict(self.options)
        exporter_options['output_options'] = line_options
        exporter = exporter_class(self._export_dir, exporter_options, loop_exporter)
        exporter.pass_information_from_cmd(self)
        matrix_elements = self.generate_loop_matrix_elements()
        self._done_export = False
        if os.path.isdir(self._export_dir):
            shutil.rmtree(self._export_dir)
        os.makedirs(self._export_dir)
        # the exporters change the model
        model = copy.deepcopy(self._curr_model)
        exporter.copy_template(model)
        for matrix_element in matrix_elements:
            exporter.generate_subprocess_directory(matrix_element)
        exporter.finalize(self._curr_model, self.history)

    def install_reduction_library(self, force=False):
        """Code to install the reduction library if needed"""
        
        opt = self.options
                
        # Check if first time:
        # NinjaRS is the default for Born processes, but loop-induced outputs
        # retain 7|6|1. Do not suppress their Ninja/COLLIER installation offer
        # just because a usable NinjaRS library happens to be installed.
        processes = [amp.get('process') for amp in self._curr_amps]
        if not processes and getattr(self, '_fks_multi_proc', None):
            processes = self._fks_multi_proc.get('process_definitions')
        ninjars_ready = bool(processes) and all(
            proc.get('has_born') for proc in processes) and \
            ninjars_install.is_available(opt.get('ninjars'))
        collier_ready = isinstance(opt.get('collier'), str) and any(
            os.path.isfile(pjoin(MG5DIR, opt['collier'], suffix))
            for suffix in ('libcollier.a', pjoin('lib', 'libcollier.a')))
        if not force and ((opt['ninja'] is None) or ninjars_ready or
                collier_ready or
                os.path.isfile(pjoin(MG5DIR, opt['ninja'], 'libninja.a'))):
            return

        # do not trigger the question for tests
        if 'test_manager.py' in sys.argv[0]:
            from unittest.case import SkipTest
            return
            #raise SkipTest
        
        logger.info("First output using loop matrix-elements has been detected. Now asking for loop reduction:", '$MG:BOLD')
        to_install = self.ask('install', '0',  ask_class=AskLoopInstaller, timeout=300, 
                              path_msg=' ')
        

        for key, value in to_install.items():
            if key in ['cuttools', 'iregi']:
                if os.path.sep not in value:
                    continue
                import madgraph.iolibs.files as files
                if key == 'cuttools':
                    if os.path.exists(pjoin(value, 'includects')):
                        path = pjoin(value, 'includects')
                    elif os.path.exists(pjoin(value, 'CutTools','includects')):
                        path = pjoin(value, 'CutTools', 'includects')
                    elif os.path.exists(pjoin(value, 'vendor','CutTools','includects')):
                        path = pjoin(value, 'vendor','CutTools', 'includects')
                    else:
                        logger.warning('invalid path for cuttools import')
                        continue
                    
                    target = pjoin(MG5DIR,'vendor','CutTools','includects')
                    if not os.path.exists(target):
                        os.mkdir(target)
                    files.cp(pjoin(path,'libcts.a'), target)
                    files.cp(pjoin(path,'mpmodule.mod'), target, log=True)
                    if os.path.exists(pjoin(path,'compiler_version.log')):
                        files.cp(pjoin(path,'compiler_version.log'), target)

                if key == 'iregi':
                    if os.path.exists(pjoin(value, 'src','IREGI4ML5_interface.f90')):
                        path = pjoin(value, 'src')
                    elif os.path.exists(pjoin(value, 'IREGI','src','IREGI4ML5_interface.f90')):
                        path = pjoin(value, 'IREGI', 'src')
                    elif os.path.exists(pjoin(value, 'vendor','IREGI','src','IREGI4ML5_interface.f90')):
                        path = pjoin(value, 'vendor', 'IREGI', 'src')
                    else:
                        logger.warning('invalid path for IREGI import')
                        continue    
                                         
                    target = pjoin(MG5DIR,'vendor','IREGI','src')
                    files.cp(pjoin(path,'libiregi.a'), target, log=True)
            elif value == 'local':
                ## LOCAL INSTALLATION OF NINJA/COLLIER
                    logger.info(
"""MadGraph7 will now install the loop reduction tool '%(p)s' from the local offline installer.
Use the command 'install $(p)s' if you want to update to the latest online version.
This installation can take some time but only needs to be performed once.""" %{'p': key},'$MG:color:GREEN')
                    additional_options = ['--ninja_tarball=%s'%pjoin(MG5DIR,'vendor','%s.tar.gz' % key)]
                    if key == 'ninja':
                        additional_options.append('--oneloop_tarball=%s'%pjoin(MG5DIR,'vendor','oneloop.tar.gz'))
                    
                    try:
                        self.do_install(key,paths={'HEPToolsInstaller':
                                pjoin(MG5DIR,'vendor','OfflineHEPToolsInstaller.tar.gz')},
                        additional_options=additional_options)
                    except (self.InvalidCmd, FileNotFoundError):
                            logger.warning(
"""The offline installation of %(p)s was unsuccessful, and MadGraph7 disabled it.
In the future, if you want to reactivate Ninja, you can do so by re-attempting
its online installation with the command 'install %(p)s' or install it on your
own and set the path to its library in the MadGraph7 option '%(p)s'.""" % {'p': key})
                            self.exec_cmd("set %s ''" % key)
                            self.exec_cmd('save options %s' % key)
            
            elif key == 'ninjars' and value in ['install', 'update']:
                # The other tools can do the reduction: go on without NinjaRS
                # if its build fails.
                logger.info("MadGraph7 will now build NinjaRS, the fastest loop reduction tool. This takes ten to "
                            "thirty minutes, but only needs to be done once.", '$MG:color:GREEN')
                try:
                    with ninjars_install.temporary_build_files(
                            self.heptools_install_target(self.options['heptools_install_dir'])[0]):
                        self.do_install('ninjars --update')
                except Exception as error:
                    logger.warning("The installation of NinjaRS failed: %s\nThe loop reduction will use %s. "
                        "To try again, use the command 'install ninjars'.", error,
                        "the version installed before" if value == 'update' else "the other tools")
            # ONLINE INSTALLATION
            elif value == 'install':
                prog = {'golem': 'Golem95'}
                if key in prog:
                    self.exec_cmd('install %s' % prog[key])
                else:
                    self.exec_cmd('install %s' % key)
            # Not install
            elif value == 'off':
                self.exec_cmd("set %s ''" % key)
                self.exec_cmd('save options %s' % key)
            else:
                self.exec_cmd("set %s %s" % (key,value))
                self.exec_cmd('save options %s' % key)                
        
        
    
    def generate_loop_matrix_elements(self):
        """Generate the matrix elements of the processes, each with an id of
        its own"""

        # Sort amplitudes according to number of diagrams,
        # to get most efficient multichannel output
        self._curr_amps.sort(key=lambda x: x.get_number_of_diagrams())
        self._curr_matrix_elements = \
            loop_helas_objects.LoopHelasProcess(self._curr_amps,
            optimized_output = self.options['loop_optimized_output'])
        matrix_elements = self._curr_matrix_elements.get_matrix_elements()
        # assign a unique id number to all process
        for uid, me in enumerate(matrix_elements, 1):
            me.get('processes')[0].set('uid', uid)
        # the id needs also to be different to ensure that all the
        # prefix are different which allows to have a unique library
        loop_exporters.LoopProcessExporterFortranSA.\
            set_unique_process_ids(matrix_elements)
        return matrix_elements

    # Export a matrix element
    def ML5export(self, nojpeg=False):
        """Export a generated amplitude to file"""

        # Always use a new writer: the one of a previous output caches calls
        # formatted for that exporter (e.g. fk_ widths of madevent/standalone_rw)
        self._curr_helas_model = helas_call_writers.FortranUFOHelasCallWriter(self._curr_model)
        # Start of the actual routine
        cpu_time = time.time()
        ndiags = 0
        if not self._curr_matrix_elements.get_matrix_elements():
            ndiags = sum(len(me.get('diagrams'))
                         for me in self.generate_loop_matrix_elements())
        cpu_time = time.time() - cpu_time

        calls = 0

        path = self._export_dir
        if self._export_format in self.supported_ML_format:
            path = pjoin(path, 'SubProcesses')
            
        cpu_time1 = time.time()

        # Pick out the matrix elements in a list
        matrix_elements = \
                        self._curr_matrix_elements.get_matrix_elements()
        
        # Fortran MadGraph7 Standalone
        if self._export_format in self.supported_ML_format:
            for unique_id, me in enumerate(matrix_elements):
                calls = calls + \
                        self._curr_exporter.generate_subprocess_directory(\
                            me, self._curr_helas_model)
            # If all ME's do not share the same maximum loop vertex rank and the
            # same loop maximum wavefunction size, we need to set the maximum
            # in coef_specs.inc of the HELAS Source. The SubProcesses/P* directory
            # all link this file, so it should be properly propagated
            if self.options['loop_optimized_output'] and len(matrix_elements)>1:
                max_lwfspins = [m.get_max_loop_particle_spin() for m in \
                                                                matrix_elements]
                max_loop_vert_ranks = [me.get_max_loop_vertex_rank() for me in \
                                                                matrix_elements]
                if len(set(max_lwfspins))>1 or len(set(max_loop_vert_ranks))>1:
                    self._curr_exporter.fix_coef_specs(max(max_lwfspins),\
                                                       max(max_loop_vert_ranks))

        # Just the matrix.f files
        if self._export_format == 'matrix':
            for me in matrix_elements:
                filename = pjoin(path, 'matrix_' + \
                           me.get('processes')[0].shell_string() + ".f")
                if os.path.isfile(filename):
                    logger.warning("Overwriting existing file %s" % filename)
                else:
                    logger.info("Creating new file %s" % filename)
                calls = calls + self._curr_exporter.write_matrix_element_v4(\
                    writers.FortranWriter(filename),\
                    me, self._curr_helas_model)
                
        cpu_time2 = time.time() - cpu_time1

        logger.info(("Generated helas calls for %d subprocesses " + \
              "(%d diagrams) in %0.3f s") % \
              (len(matrix_elements),
               ndiags, cpu_time))

        if calls:
            if "cpu_time2" in locals():
                logger.info("Wrote files for %d OPP calls in %0.3f s" % \
                            (calls, cpu_time2))
            else:
                logger.info("Wrote files for %d OPP calls" % \
                            (calls))

        # Keep self._curr_amps as generated: the 'base_amplitude' of a
        # LoopHelasMatrixElement is rebuilt from its helas diagrams, without
        # the loop tags and structure repository, so it cannot regenerate the
        # matrix element of a later output (e.g. after 'set loop_color_flows').
        # The tree-level replacement only serves decay chains, which loop
        # processes do not support.

    def ML5finalize(self, nojpeg, online = False):
        """Copy necessary sources and output the ps representation of 
        the diagrams, if needed"""

        self._curr_exporter.export_onia_files(self._curr_matrix_elements)

        if self._export_format in self.supported_ML_format:
            logger.info('Export UFO model to MG4 format')
            # wanted_lorentz are the lorentz structures which are
            # actually used in the wavefunctions and amplitudes in
            # these processes
            wanted_lorentz = self._curr_matrix_elements.get_used_lorentz()
            wanted_couplings = self._curr_matrix_elements.get_used_couplings()
            # For a unique output of multiple type of exporter model information
            # are save in memory
            if hasattr(self, 'previous_lorentz'):
                wanted_lorentz = misc.make_unique(self.previous_lorentz + wanted_lorentz)
                wanted_couplings = misc.make_unique(self.previous_couplings + wanted_couplings)
                del self.previous_lorentz
                del self.previous_couplings
            
            self._curr_exporter.convert_model(self._curr_model,
                                           wanted_lorentz,
                                           wanted_couplings)
        
        if self._export_format in self.supported_ML_format:
            flags = []
            if nojpeg:
                flags.append('nojpeg')
            if online:
                flags.append('online')
                
            self._curr_exporter.finalize( \
                                           self._curr_matrix_elements,
                                           self.history,
                                           self.options,
                                           flags)

        if self._export_format in self.supported_ML_format:
            logger.info('Output to directory ' + self._export_dir + ' done.')

    def do_launch(self, line, *args,**opt):
        """Main commands: Check that the type of launch is fine before proceeding with the
        mother function. """
                
        args = self.split_arg(line)
        # check argument validity and normalise argument
        (options, args) = mg_interface._launch_parser.parse_args(args)

        self.check_launch(args, options)

        if not args[0].startswith('standalone'):
            raise self.InvalidCmd('ML5 can only launch standalone runs.')

        start_cwd = os.getcwd()
        options = options.__dict__
        # args is now MODE PATH
        
        # the C++ virtual of `output standalone`, or the Fortran of MadLoop
        launcher = launch_ext.MadMatrixLauncher if args[0] == 'standalone' else \
            launch_ext.MadLoopLauncher
        ext_program = launcher(self, args[1], options=self.options, **options)
        ext_program.run()
        os.chdir(start_cwd) #ensure to go to the initial path
        
    def do_check(self, line, *args,**opt):
        """Check a given process or set of processes"""

        argss = self.split_arg(line, *args,**opt)
        # Check args validity
        perturbation_couplings_pattern = \
          re.compile(r"^(?P<proc>.+)\s*\[\s*((?P<option>\w+)\s*\=)?\s*(?P<pertOrders>(\w+\s*)*)\s*\]\s*(?P<rest>.*)$")
        perturbation_couplings_re = perturbation_couplings_pattern.match(line)
        perturbation_couplings=""
        if perturbation_couplings_re:
            perturbation_couplings = perturbation_couplings_re.group("pertOrders")
        QED_found=re.search("QED",perturbation_couplings)
        if QED_found:
            self.validate_model(coupling_type='QED')
        else:
            self.validate_model()
        
        param_card = self.check_check(argss)
        reuse = argss[1]=="-reuse"   
        argss = argss[:1]+argss[2:]
        # For the stability check the user can specify the statistics (i.e
        # number of trial PS points) as a second argument
        if argss[0] in ['stability', 'profile']:
            stab_statistics = int(argss[1])
            argss = argss[:1]+argss[2:]
        # Remove the extra options
        i=-1
        while argss[i].startswith('--'):
            i=i-1
        # Now make sure the process is acceptable
        proc = " ".join(argss[1:i+1])
        myprocdef = self.extract_process(proc)
        myprocdef.check_nlo_flavor_restrictions()
        merged = self._curr_model.get('merged_particles') or {}
        if any(abs(pdg) in merged and len(leg.get('flavor') or []) != 1
               for leg in myprocdef.get('legs') for pdg in leg.get('ids')):
            logger.warning('check evaluates only the first flavour of a matrix '
                'element with several ones, and can combine flavours without '
                'diagrams. Use "set nlo_flavor_grouping False" to check every '
                'flavour.')
        self.proc_validity(myprocdef,'ML5_check_cms' if argss[0]=='cms' else \
                                                                    'ML5_check')
        
        return mg_interface.MadGraphCmd.do_check(self, line, *args,**opt)
    
    @staticmethod
    def get_split_leg_flavors(process):
        """The flavour restriction of each leg of process, one of the
        processes ProcessDefinition.__iter__ yields, as a multi-leg holds it
        (initial-state flavours not crossed): [-11] for the e+ (merged into
        _anti_lepton) of p p > e+ e- j."""
        return [list(leg.get('flavor')) if leg.get('state') else
                [-flavor for flavor in leg.get('flavor')]
                for leg in process.get('legs')]

    def do_add(self, line, *args,**opt):
        """Generate an amplitude for a given process and add to
        existing amplitudes
        """

        args = self.split_arg(line)
        # Check the validity of the arguments
        self.check_add(args)
        perturbation_couplings_pattern = \
          re.compile(r"^(?P<proc>.+)\s*\[\s*((?P<option>\w+)\s*\=)?\s*(?P<pertOrders>(\w+\s*)*)\s*\]\s*(?P<rest>.*)$")
        perturbation_couplings_re = perturbation_couplings_pattern.match(line)
        perturbation_couplings=""
        if perturbation_couplings_re:
            perturbation_couplings = perturbation_couplings_re.group("pertOrders")
        QED_found=re.search('QED',perturbation_couplings)
        if QED_found:
            self.validate_model(coupling_type='QED')
        else:
            self.validate_model()

        loop_filter=None
        diagram_filter=False
        # filter options, given back to each process of a multiprocess below
        filter_options = [a for a in args if a.startswith('--loop_filter=')
                          or a.startswith('--diagram_filter')]
        if args[0] == 'process':

            # Extract potential loop_filter          
            for arg in args:
                if arg.startswith('--loop_filter='):
                    start = arg[14]
                    end = arg[-1]
                    if start == end and start in ["'", '"']:
                        loop_filter = arg[15:-1]
                    else:
                        loop_filter = arg[14:]
                if not isinstance(self, extended_cmd.CmdShell):
                    raise self.InvalidCmd("loop_filter is not allowed in web mode")
            args = [a for a in args if not a.startswith('--loop_filter=')]
            diagram_filter = self.extract_diagram_filter(args)

            # Rejoin line
            line = ' '.join(args[1:])
            
            # store the first process (for the perl script)
            if not self._generate_info:
                self._generate_info = line
                
            # Reset Helas matrix elements
            self._curr_matrix_elements = helas_objects.HelasMultiProcess()
            
        # Extract process from process definition
        myprocdef = self.extract_process(line)
        # A process of the multiprocess split below: its command names the
        # merged particle of a leg (_anti_lepton) where the definition named
        # some of its flavours only (e+), so these come back here.
        for mleg, flavors in zip(myprocdef.get('legs'),
                                 opt.get('leg_flavors') or []):
            mleg.set('flavor', list(flavors))
        # hack for multiprocess:
        if myprocdef.has_multiparticle_label():
            # split it in a loop
            succes, failed = 0, 0
            last_error = None
            for base_proc in myprocdef:
                command = "add process %s" % base_proc.nice_string(prefix=False, print_weighted=True)
                if '@' not in command:
                    command += ' @%s'  % base_proc.get('id')
                command = ' '.join([command] + filter_options)
                leg_flavors = self.get_split_leg_flavors(base_proc)
                try:
                    if any(leg_flavors):
                        self.exec_cmd(command, leg_flavors=leg_flavors)
                    else:
                        self.exec_cmd(command)
                    succes += 1
                except Exception as error:
                    failed +=1
                    last_error = error
            logger.info("%s/%s processes succeeded" % (succes, failed+succes))
            if succes == 0:
                raise last_error or self.InvalidCmd('No process to generate')
            else:
                return
             
             
        # If it is a process for MadLoop standalone, make sure it has a 
        # unique ID. It is important for building a BLHA library which
        # contains unique entry point for each process generated.
        #all_ids = [amp.get('process').get('id') for amp in self._curr_amps]
        #if myprocdef.get('id') in all_ids:
        #        myprocdef.set('id',max(all_ids)+1)
        #This is ensure at the output stage! by checking that every output have
        # a different id => No need here.
             
        self.proc_validity(myprocdef,'ML5')

        cpu_time1 = time.time()

        # Decide here whether one needs a LoopMultiProcess or a MultiProcess
        multiprocessclass=None
        if myprocdef['perturbation_couplings']!=[]:
            multiprocessclass=loop_diagram_generation.LoopMultiProcess
        else:
            multiprocessclass=diagram_generation.MultiProcess

        myproc = multiprocessclass(myprocdef, collect_mirror_procs = False,
                                            ignore_six_quark_processes = False,
                                            loop_filter = loop_filter,
                                            diagram_filter = diagram_filter)
        
        for amp in myproc.get('amplitudes'):
            if not self.is_duplicate_loop_process(amp):
                self._curr_amps.append(amp)
            else:
                warning = "Warning: Already in processes:\n%s" % \
                                                     amp.nice_string_processes()
                logger.warning(warning)

            # Reset _done_export, since we have new process
            self._done_export = False
            
            cpu_time2 = time.time()
            
            ndiags = sum([len(amp.get('loop_diagrams')) for \
                      amp in myproc.get('amplitudes')])
            logger.info("Process generated in %0.3f s" % \
            (cpu_time2 - cpu_time1))
            

class LoopInterfaceWeb(mg_interface.CheckValidForCmdWeb, LoopInterface):
    pass


class AskLoopInstaller(cmd.OneLinePathCompletion):
    
    local_installer = ['ninja', 'collier']
    required = ['cuttools', 'iregi']
    order = ['cuttools', 'iregi', 'ninja', 'collier', 'golem', 'ninjars', 'tirust']
    bypassed = ['pjfry']

    @property
    def answer(self):
        return self.code
    
    
    def __init__(self, question, *args, **opts):

        import urllib.request, urllib.error, urllib.parse
        try:
            response=urllib.request.urlopen('http://madgraph.phys.ucl.ac.be/F1.html', timeout=3)
            self.online=True
        except urllib.error.URLError as err: 
            self.online=False              
        #self.online = True # We assume that the user is online, but we will adapt the question if it is not the case.
        
        self.code = {'ninja': 'install',
                     'collier': 'install',
                     'ninjars': 'install',
                     'tirust': 'off',
                     'golem': 'off',
                     'cuttools': 'required',
                     'iregi': 'required'}
        self.order = list(type(self).order)
        if not self.online:
            self.code['ninja'] = 'local'
            self.code['collier'] = 'local'
            self.code['golem'] = 'fail'
            self.code['ninjars'] = 'off'
        if not misc.which('cmake'):
            self.code['collier'] = 'off'
        # Why NinjaRS, which is installed by default, is not.
        self.ninjars_missing = None
        if not sys.platform.startswith('linux'):
            self.order.remove('ninjars')
            del self.code['ninjars']
        elif self.online:
            compiler = opts['mother_interface'].options.get('fortran_compiler') \
                if 'mother_interface' in opts else None
            self.ninjars_missing = ninjars_install.missing_requirement(compiler)
            if self.ninjars_missing:
                self.code['ninjars'] = 'off'
        
        #check if some partial installation is already done.  
        if 'mother_interface' in opts:
            mother = opts['mother_interface']
            if mother.options['heptools_install_dir']:
                install_dir1 = mother.options['heptools_install_dir'] 
                install_dir2 = mother.options['heptools_install_dir']
                if os.path.exists(pjoin(install_dir1, 'CutTools')):
                    self.code['cuttools'] =  mother.options['heptools_install_dir']           
                if os.path.exists(pjoin(install_dir1, 'IREGI')):
                    self.code['iregi'] =  mother.options['heptools_install_dir']
            else:
                install_dir1 = pjoin(MG5DIR, 'HEPTools')
                install_dir2 = MG5DIR     
            if os.path.exists(pjoin(install_dir1, 'collier')):
                self.code['collier'] =  pjoin(install_dir1, 'collier')
            if os.path.exists(pjoin(install_dir2, 'golem95')):
                self.code['golem'] =  pjoin(install_dir2, 'golem95')
            if os.path.exists(pjoin(install_dir1, 'ninja')):
                self.code['ninja'] =  pjoin(install_dir2, 'ninja','lib')
            if 'ninjars' in self.code:
                self.check_installed_ninjars(pjoin(install_dir1, 'ninjars', 'lib'),
                                             mother.options.get('ninjars'))
            from madgraph.various import tirust_install
            if tirust_install.is_available(pjoin(install_dir1, 'tirust', 'lib')):
                self.code['tirust'] = pjoin(install_dir1, 'tirust', 'lib')
        
        # 1. create the question
        question, allowed_answer = self.create_question(first=True)
        
        opts['allow_arg'] = allowed_answer
        
        cmd.OneLinePathCompletion.__init__(self, question, *args, **opts)
        

    def check_installed_ninjars(self, default_path, configured):
        """Keep a usable NinjaRS. The one that 'install' wrote is updated if its
        sources have changed since, or if it is not usable anymore."""

        if isinstance(configured, str) and configured and \
           os.path.realpath(pjoin(MG5DIR, configured)) != os.path.realpath(default_path) and \
           ninjars_install.is_available(configured):
            # the choice of the user
            self.code['ninjars'] = os.path.join(MG5DIR, configured)
        elif ninjars_install.is_available(default_path):
            if self.code['ninjars'] == 'install' and ninjars_install.is_outdated(default_path):
                self.code['ninjars'] = 'update'
            else:
                self.code['ninjars'] = default_path
            self.ninjars_missing = None

    def create_question(self, first = False):
        """ """

        question = "For loop computations, MadLoop requires dedicated tools to"+\
        " perform the reduction of loop Feynman diagrams using OPP-based and/or TIR approaches.\n"+\
        "\nWhich one do you want to install? (this needs to be done only once)\n"
        
        allowed_answer = set(['0','done'])
        
        descript =  {'cuttools': ['cuttools','(OPP)','[0711.3596]'],
                     'iregi': ['iregi','(TIR)','[1405.0301]'],
                     'ninja': ['ninja','(OPP)','[1403.1229]'],
                     'ninjars': ['ninjars','(OPP)','[NinjaRS]'],
                     'tirust': ['tirust','(TIR)','[TIRust]'],
                     'golem': ['golem','(TIR)','[0807.0605]'],
                     'collier': ['collier','(TIR)','[1604.06792]']} 

        
        status = {'off': '%(start_red)sdo not install%(stop)s',
                  'install': '%(start_green)swill be installed %(stop)s',
                  'update': '%(start_green)swill be updated %(stop)s',
                  'local': '%(start_green)swill be installed %(stop)s(offline installation from local repository)',
                  'fail': 'not available without internet connection',
                  'required': 'will be installed (required)'}
        
        for i,key in enumerate(self.order,1):
            if key in self.bypassed and self.code[key] == 'off':
                continue
            if os.path.sep not in self.code[key]:
                question += '%s. %%(start_blue)s%-9s %-5s %-13s%%(stop)s : %s%s\n' % \
                   tuple([i,]+descript[key]+[status[self.code[key]],]+\
                     ['(recommended)' if key in ['ninja','collier','ninjars'] and self.code[key] in ['install', 'update'] else
                      '(%s)' % self.ninjars_missing if key == 'ninjars' and self.ninjars_missing else ''])
            else:
                question += '%s. %%(start_blue)s%-9s %-5s %-13s%%(stop)s : %s\n' % tuple([i,]+descript[key]+[self.code[key],])
            if key in self.required:
                continue
            allowed_answer.update([str(i), key])
            if key in self.local_installer:
                allowed_answer.update(['key=local','key=off'])
            if self.online:
                allowed_answer.update(['key=on','key=install', 'key=off'])
                
        question += "You can:\n -> hit 'enter' to proceed\n -> type a number to cycle its options\n -> enter the following command:\n"+\
          '    %(start_blue)s{tool_name}%(stop)s [%(start_blue)sinstall%(stop)s|%(start_blue)snoinstall%(stop)s|'+\
          '%(start_blue)s{prefixed_installation_path}%(stop)s]\n'
        if first:
            question += '\n%(start_bold)s%(start_red)sIf you are unsure about what this question means, just type enter to proceed. %(stop)s'

        question = question % {'start_green' : '\033[92m',
                               'start_red' : '\033[91m',
                               'start_blue' : '\033[34m',
     'stop':  '\033[0m',
     'start_bold':'\033[1m', 
     }
        return question, allowed_answer
        
    def default(self, line):
        """Default action if line is not recognized"""
        
        line = line.strip()
        args = line.split()

        if line in ['0', 'done','','EOF']:
            self.value = 'done'
            return self.answer
        self.value = 'repeat'        
        if args:
            if len(args) ==1 and '=' in args[0]:
                args = args[0].split('=')
            args[0] = args[0].lower()
            if len(args) == 1:
                # loop over the possibility
                if args[0].isdigit():
                    if len(self.order) < int(args[0]):
                        logger.warning('Invalid integer %s. Please Retry' % args[0])
                        return 
                    args[0] = self.order[int(args[0])-1]
                key = args[0]
                if key in self.code:
                    if self.code[key] in ['off']:
                        if self.online:
                            self.code[key] = 'install'
                        elif key in self.local_installer:
                            self.code[key] = 'local'
                    elif self.code[key] == 'install':
                        if key in self.local_installer:
                            self.code[key] = 'local'
                        else:
                            self.code[key] = 'off'
                    elif self.code[key] in ['local', 'update']:
                        self.code[key] = 'off'
                else: 
                    logger.warning('Unknown entry \'%s\'. Please retry' % key)
                    return 
            elif len(args) == 2:
                key = args[0]
                if key not in self.code:
                    logger.warning('unknown %s type of entry. Bypass command.')
                    return                     
                if os.path.sep not in args[1]:
                    value = args[1].lower()
                    if value in ['off', 'not','noinstall']:
                        self.code[key] = 'off'
                    elif value in ['on', 'install']:
                        if self.online:
                            self.code[key] = 'install'
                        elif key in self.local_installer:
                            self.code[key] = 'local'
                        else:
                            logger.warning('offline installer not available for %s', key)
                            self.code[key] = 'off'
                    elif value in ['local']:
                        if key in self.local_installer:
                            self.code[key] = 'local'
                        else:
                            logger.warning('offline installer not available for %s', key)
                            self.code[key] = 'off'
                else:
                    self.code[key] = args[1]
            else:
                self.value = 0
        self.question,self.allow_arg = self.create_question()
        return self.answer

    def apply_name(self, name, line):

        if line.startswith('='):
            line = line[1:]
        return self.default('%s %s' % (name,line))


    do_ninja = lambda self,line : self.apply_name('ninja', line)
    do_ninjars = lambda self,line : self.apply_name('ninjars', line)
    do_tirust = lambda self,line : self.apply_name('tirust', line)
    do_collier = lambda self,line : self.apply_name('collier', line)
    do_golem = lambda self,line : self.apply_name('golem', line)
    do_cuttools = lambda self,line : self.apply_name('cuttools', line)
    do_iregi =  lambda self,line : self.apply_name('iregi', line)
    
 
    def complete_prog(self, text, line, begidx, endidx, formatting=True):
        
        if os.path.sep in line:
            args = line[0:begidx].split()
            if args[-1].endswith(os.path.sep):
                return self.path_completion(text,
                                        pjoin(*[a for a in args if a.endswith(os.path.sep)]),
                                        only_dirs = True)
            else:
                return self.path_completion(text, '.', only_dirs = True)
        else:
            return self.list_completion(text, ['install', 'noinstall', 'local'], line)
    
    complete_ninja = complete_prog 
    complete_ninjars = complete_prog
    complete_tirust = complete_prog
    complete_collier = complete_prog
    complete_golem = complete_prog
    complete_cuttools = complete_prog
    complete_iregi = complete_prog
    
    
               
   
