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
"""Methods and classes to export matrix elements to fks format."""

from __future__ import absolute_import
from __future__ import division
import glob
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import string
import copy
import errno
import platform

import madgraph
import madgraph.core.color_algebra as color
import madgraph.core.helas_objects as helas_objects
import madgraph.core.base_objects as base_objects
import madgraph.fks.fks_helas_objects as fks_helas_objects
import madgraph.fks.fks_base as fks
import madgraph.fks.fks_common as fks_common
import madgraph.fks.fks_real_channels_auto as fks_real_channels_auto
import fractions
import math
import madgraph.iolibs.drawing_eps as draw
import madgraph.iolibs.gen_infohtml as gen_infohtml
import madgraph.iolibs.files as files
import madgraph.various.misc as misc
import madgraph.iolibs.file_writers as writers
import madgraph.iolibs.template_files as template_files
import madgraph.iolibs.ufo_expression_parsers as parsers
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.born_support as born_support
from madgraph.iolibs.export_ewsud_density import (colour_matrix,
    DensityExporter, sudakov_gmu_scheme, sudakov_lo_orders,
    sudakov_term_expressions)
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.various.q_polynomial as q_polynomial
import madgraph.various.banner as banner_mod
import madgraph.various.shower_card as shower_mod

import aloha.create_aloha as create_aloha

import madgraph.models.write_param_card as write_param_card
import madgraph.models.check_param_card as check_param_card
from madgraph import MadGraph5Error, MG5DIR, InvalidCmd, MadMatrixRefusal
from madgraph.iolibs.files import cp, ln, mv
pjoin = os.path.join

_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0] + '/'
logger = logging.getLogger('madgraph.export_fks')
if madgraph.ordering:
    set	= misc.OrderedSet


def get_splitting_types(fksborn):
    """The splitting types of the FKS configurations of the FKSHelasProcess
    fksborn, without the doubles, in order"""
    return list(dict.fromkeys(split_type for real in fksborn.real_processes
                              for info in real.fks_infos
                              for split_type in info['splitting_type']))


def add_splitting_types(splitting_types, split_types):
    """The splitting types of proc_characteristic with those of a matrix
    element added, as generate_directories_fks accumulates them (also used
    by the low_mem_multicore_nlo_generation mode: the order of the result,
    from the set of this module, goes in proc_characteristics)"""
    return list(set(splitting_types).union(set(split_types)))


def born_dir_name(process):
    """The name of the P directory of the matrix element whose first born
    process is process"""
    return "P%s" % process.shell_string()


# the base to compute the orders_tag
orderstag_base = 100

def get_orderstag(ords):
    step = 1
    tag = 0
    for o in ords:
        tag += step*o
        step *= orderstag_base
    return tag


def make_jpeg_async(args):
    Pdir = args[0]
    old_pos = args[1]
    dir_path = args[2]
  
    devnull = os.open(os.devnull, os.O_RDWR)
  
    os.chdir(Pdir)
    subprocess.call(['perl', '-w', os.path.join(old_pos, dir_path, 'bin', 'internal', 'gen_jpeg-pl')],
                    stdout = devnull)
    os.chdir(os.path.pardir)  


#=================================================================================
# Class for used of the (non-optimized) Loop process
#=================================================================================
FORTRAN_REAL_MARKERS = ('# begin Fortran real matrix elements',
                        '# end Fortran real matrix elements')


def remove_fortran_real_rules(dir_path):
    """An --me_exporter=mg7 output has no Fortran real matrix elements:
    remove the rules that compile them, marked in SubProcesses/makefile_fks_dir,
    and Utilities/build_openmp_benchmark.sh, which rebuilds them with OpenMP."""
    path = pjoin(dir_path, 'SubProcesses', 'makefile_fks_dir')
    with open(path) as stream:
        text = stream.read()
    begin, end = FORTRAN_REAL_MARKERS
    block = re.compile(r'^%s\n.*?^%s\n' % (re.escape(begin), re.escape(end)),
                       re.M | re.S)
    blocks = block.findall(text)
    if not blocks or len(blocks) != text.count(begin) or \
       len(blocks) != text.count(end) or any(block.count(begin) != 1 for block in blocks):
        raise MadGraph5Error('%s does not mark the rules of the Fortran real matrix '
                             'elements as pairs of "%s" and "%s" lines.' % (path, begin, end))
    with open(path, 'w') as stream:
        stream.write(block.sub('', text))
    script = pjoin(dir_path, 'Utilities', 'build_openmp_benchmark.sh')
    if os.path.exists(script):
        os.remove(script)


def check_real_channel_numbering(pdir, manifest, reals):
    """Stop the output of P directory pdir when the diagram weights of its
    MadMatrix real libraries cannot serve its Fortran real channels.

    The Fortran multi-channel of the reals reads REAL_AMP2(n) as the weight
    of diagram number n (get_real_channels), and the bridge fills REAL_AMP2
    with the diagram weights of the library, which adds the first amplitude
    of each channel diagram of its multi-channel map
    (dev/notes/nlo_mg7_fortran_free_phase3e.md, item 2b). Both agree when the
    diagrams are numbered 1..n, every Fortran channel diagram is a channel
    of the library, and has one amplitude.

    manifest is the nlo_real_manifest.json of pdir; reals, one per real
    matrix element in its order, gives 'process' (for the message),
    'numbers' (the diagram numbers in order), 'channels' (the diagram
    numbers of its Fortran channels) and 'amplitudes' (diagram number ->
    number of amplitudes)."""
    libraries = manifest['real_matrix_elements']
    if len(libraries) != len(reals):
        raise MadMatrixRefusal('%s has %d real matrix elements and %d MadMatrix '
                               'real libraries.'
                               % (pdir, len(reals), len(libraries)))
    for library, real in zip(libraries, reals):
        problems = []
        numbers = list(real['numbers'])
        if library['diagram_count'] != len(numbers):
            problems.append('%d diagrams in the library, %d in the process'
                            % (library['diagram_count'], len(numbers)))
        if numbers != list(range(1, len(numbers) + 1)):
            problems.append('diagram numbers %s are not 1..%d'
                            % (numbers, len(numbers)))
        missing = sorted(set(real['channels']) - set(library['channel_diagrams']))
        if missing:
            problems.append('channel diagrams %s are no channel of the library'
                            % missing)
        several = sorted(number for number in set(real['channels'])
                         if real['amplitudes'].get(number, 0) != 1)
        if several:
            problems.append('channel diagrams %s have more than one amplitude'
                            % several)
        if problems:
            raise MadMatrixRefusal(
                'The diagram weights of the MadMatrix real %s of %s (%s) '
                'cannot serve its multi-channel: %s.'
                % (library['library_process_id'], pdir, real['process'],
                   '; '.join(problems)))


class ProcessExporterFortranFKS(loop_exporters.LoopProcessExporterFortranSA):
    """Class to take care of exporting a set of matrix elements to
    Fortran (v4) format."""

    # Default MadLoop output normally exposes only its process-wide sum in
    # slot zero.  The FKS BinothLHA ABI iterates positive split-order slots, so
    # this exporter asks the shared loop writer for one explicit summed slot.
    default_loop_fks_abi = True

    # The current FKS callers exchange explicit saved-amplitude arrays, also
    # for ungrouped processes. The combined-colour template's scalar COMMON
    # interface cannot provide those arrays yet.
    born_color_links_in_born = False
    # density_matrix_wrapper.f, the EW Sudakov spin-interference kernel, is
    # written only for the reweighting library (ProcessExporterEWSudakovSA).
    sudakov_density_kernel = False
    # An mg7 output (--me_exporter=mg7) writes the C++ virtual of each P
    # directory (madmatrix/output.py, generate_virtual_process)
    writes_virtuals = True

#===============================================================================
# copy the Template in a new directory.
#===============================================================================
    def copy_fkstemplate(self, model):
        """create the directory run_name as a copy of the MadEvent
        Template, and clean the directory
        For now it is just the same as copy_v4template, but it will be modified
        """
        
        mgme_dir = self.mgme_dir
        dir_path = self.dir_path
        clean =self.opt['clean']
        
        #First copy the full template tree if dir_path doesn't exit
        if not os.path.isdir(dir_path):
            if not mgme_dir:
                raise MadGraph5Error("No valid MG_ME path given for MG4 run directory creation.")
            logger.info('initialize a new directory: %s' % \
                        os.path.basename(dir_path))
            misc.copytree(os.path.join(mgme_dir, 'Template', 'NLO'), dir_path, True)
            # misc.copytree since dir_path already exists
            misc.copytree(pjoin(self.mgme_dir, 'Template', 'Common'),dir_path)
            
        elif not os.path.isfile(os.path.join(dir_path, 'TemplateVersion.txt')):
            if not mgme_dir:
                raise MadGraph5Error("No valid MG_ME path given for MG4 run directory creation.")
        try:
            shutil.copy(os.path.join(mgme_dir, 'MGMEVersion.txt'), dir_path)
        except IOError:
            MG5_version = misc.get_pkg_info()
            open(os.path.join(dir_path, 'MGMEVersion.txt'), 'w').write( \
                "5." + MG5_version['version'])
        
        #Ensure that the Template is clean
        if clean:
            logger.info('remove old information in %s' % os.path.basename(dir_path))
            if 'MADGRAPH_BASE' in os.environ:
                subprocess.call([os.path.join('bin', 'internal', 'clean_template'), 
                                    '--web'],cwd=dir_path)
            else:
                try:
                    subprocess.call([os.path.join('bin', 'internal', 'clean_template')], \
                                                                       cwd=dir_path)
                except Exception as why:
                    raise MadGraph5Error('Failed to clean correctly %s: \n %s' \
                                                % (os.path.basename(dir_path),why))
            #Write version info
            MG_version = misc.get_pkg_info()
            open(os.path.join(dir_path, 'SubProcesses', 'MGVersion.txt'), 'w').write(
                                                              MG_version['version'])

        # We must link the CutTools to the Library folder of the active Template
        self.link_CutTools(dir_path)
        
        link_tir_libs=[]
        tir_libs=[]
        os.remove(os.path.join(self.dir_path,'SubProcesses','makefile_loop.inc'))
        dirpath = os.path.join(self.dir_path, 'SubProcesses')
        filename = pjoin(self.dir_path, 'SubProcesses','makefile_loop')
        calls = self.write_makefile_TIR(writers.MakefileWriter(filename),
                                                        link_tir_libs,tir_libs)
        os.remove(os.path.join(self.dir_path,'Source','make_opts.inc'))
        filename = pjoin(self.dir_path, 'Source','make_opts')
        calls = self.write_make_opts(writers.MakefileWriter(filename),
                                                        link_tir_libs,tir_libs)
        

        # Duplicate FO_analyse_card
        for card in ['FO_analyse_card']:
            try:
                shutil.copy(pjoin(self.dir_path, 'Cards',
                                         card + '.dat'),
                           pjoin(self.dir_path, 'Cards',
                                        card + '_default.dat'))
            except IOError:
                logger.warning("Failed to copy " + card + ".dat to default")

        cwd = os.getcwd()
        dirpath = os.path.join(self.dir_path, 'SubProcesses')
        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0

        # Copy the Pythia8 Sudakov tables (needed for MC@NLO-DELTA matching)
        shutil.copy(os.path.join(self.mgme_dir,'vendor','SudGen','sudakov.f'), \
                    os.path.join(self.dir_path,'SubProcesses','sudakov.f'),follow_symlinks=True)

        # We add here the user-friendly MadLoop option setter.
        cpfiles= ["SubProcesses/MadLoopParamReader.f",
                  "Cards/MadLoopParams.dat",
                  "SubProcesses/MadLoopParams.inc"]
        
        for file in cpfiles:
            shutil.copy(os.path.join(self.loop_dir,'StandAlone/', file),
                        os.path.join(self.dir_path, file))
        
        shutil.copy(pjoin(self.dir_path, 'Cards','MadLoopParams.dat'),
                    pjoin(self.dir_path, 'Cards','MadLoopParams_default.dat'))

        if os.path.exists(pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat')):          
                self.MadLoopparam = banner_mod.MadLoopParam(pjoin(self.dir_path, 
                                                  'Cards', 'MadLoopParams.dat'))
                if self.set_default_reduction_library(self.MadLoopparam):
                    self.MadLoopparam.write(pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat'))
                    self.MadLoopparam.write(pjoin(self.dir_path, 'Cards', 'MadLoopParams_default.dat'))
                # write the output file
                self.MadLoopparam.write(pjoin(self.dir_path,"SubProcesses",
                                                           "MadLoopParams.dat"))
                                       
        # We need minimal editing of MadLoopCommons.f
        MadLoopCommon = open(os.path.join(self.loop_dir,'StandAlone', 
                                    "SubProcesses","MadLoopCommons.inc")).read()
        writer = writers.FortranWriter(os.path.join(self.dir_path, 
                                             "SubProcesses","MadLoopCommons.f"))
        writer.writelines(MadLoopCommon%{
                                   'print_banner_commands':self.MadLoop_banner},
                                            context={'collier_available':False})
        writer.close()
                                       
        # Write the cts_mpc.h and cts_mprec.h files imported from CutTools
        self.write_mp_files(writers.FortranWriter('cts_mprec.h'),\
                                           writers.FortranWriter('cts_mpc.h'))

        
        # Finally make sure to turn off MC over Hel for the default mode.
        FKS_card_path = pjoin(self.dir_path,'Cards','FKS_params.dat')
        FKS_card_file = open(FKS_card_path,'r')
        FKS_card = FKS_card_file.read()
        FKS_card_file.close()
        FKS_card = re.sub(r"#NHelForMCoverHels\n-?\d+",
                                             "#NHelForMCoverHels\n-1", FKS_card)
        FKS_card_file = open(FKS_card_path,'w')
        FKS_card_file.write(FKS_card)
        FKS_card_file.close()

        # Return to original PWD
        os.chdir(cwd)
        # Copy the different python files in the Template
        self.copy_python_files()

        # We need to create the correct open_data for the pdf
        self.write_pdf_opendata()
        
        if model["running_elements"]:
            if not os.path.exists(pjoin(MG5DIR, 'Template',"Running")):
                raise Exception("Library for the running have not been installed. To install them please run \"install RunningCoupling\"")
                
            misc.copytree(pjoin(MG5DIR, 'Template',"Running"), 
                            pjoin(self.dir_path,'Source','RUNNING'))
        
        
        
    # I put it here not in optimized one, because I want to use the same makefile_loop.inc
    # Also, we overload this function (i.e. it is already defined in 
    # LoopProcessExporterFortranSA) because the path of the template makefile
    # is different.
    def write_makefile_TIR(self, writer, link_tir_libs,tir_libs,tir_include=[]):
        """ Create the file makefile_loop which links to the TIR libraries."""
            
        file = open(os.path.join(self.mgme_dir,'Template','NLO',
                                 'SubProcesses','makefile_loop.inc')).read()  
        replace_dict={}
        replace_dict['link_tir_libs']=' '.join(link_tir_libs)
        replace_dict['tir_libs']=' '.join(tir_libs)
        replace_dict['dotf']='%.f'
        replace_dict['doto']='%.o'
        replace_dict['tir_include']=' '.join(tir_include)
        file=file%replace_dict
        if writer:
            writer.writelines(file)
        else:
            return file
        
    # I put it here not in optimized one, because I want to use the same make_opts.inc
    def write_make_opts(self, writer, link_tir_libs,tir_libs):
        """ Create the file make_opts which links to the TIR libraries."""
        file = open(os.path.join(self.mgme_dir,'Template','NLO',
                                 'Source','make_opts.inc')).read()  
        replace_dict={}
        # External TIR libraries are linked from their installation directory.
        # Add those directories to the runtime search path as well: ``-L`` only
        # helps the linker and does not let the generated executable find a
        # shared library such as libninja.so when it is launched.
        rpath_dirs = []
        for lib in link_tir_libs:
            for flag in lib.split():
                if flag.startswith('-L') and len(flag) > 2:
                    libdir = flag[2:]
                    if libdir not in rpath_dirs:
                        rpath_dirs.append(libdir)
        rpath_flags = ['-Wl,-rpath,%s' % libdir for libdir in rpath_dirs]
        replace_dict['link_tir_libs']=' '.join(rpath_flags + link_tir_libs)

        replace_dict['tir_libs']=' '.join(tir_libs)
        replace_dict['dotf']='%.f'
        replace_dict['doto']='%.o'
        file=file%replace_dict
        if writer:
            writer.writelines(file)
        else:
            return file

    #===========================================================================
    # copy_python_files 
    #===========================================================================        
    def copy_python_files(self):
        """copy python files required for the Template"""

        files_to_copy = [ \
          pjoin('interface','amcatnlo_run_interface.py'),
          pjoin('interface','extended_cmd.py'),
          pjoin('interface','common_run_interface.py'),
          pjoin('interface','coloring_logging.py'),
          pjoin('various','misc.py'),
          pjoin('various','shower_card.py'),
          pjoin('various','mcatnlo_shower.py'),
          pjoin('various','FO_analyse_card.py'),
          pjoin('various','histograms.py'),      
          pjoin('various','banner.py'),          
          pjoin('various','cluster.py'),
          pjoin('various','systematics.py'),          
          pjoin('various','lhe_parser.py'),
          # imported by common_run_interface: picks the beamstrahlung Pythia8 main
          pjoin('various','py8_bstrahl.py'),
          pjoin('various','collect_events.py'),
          # citation tracking (module + bibliography database)
          pjoin('various','citation.py'),
          pjoin('various','citations.bib'),
          pjoin('madevent','sum_html.py'),
          pjoin('madevent','gen_crossxhtml.py'),          
          pjoin('iolibs','files.py'),
          pjoin('iolibs','save_load_object.py'),
          pjoin('iolibs','file_writers.py'),
          pjoin('models','check_param_card.py'),
          pjoin('__init__.py')
        ]
        cp(_file_path+'/interface/.mg5_logging.conf', 
                                 self.dir_path+'/bin/internal/me5_logging.conf')
        
        for cp_file in files_to_copy:
            cp(pjoin(_file_path,cp_file),
                pjoin(self.dir_path,'bin','internal',os.path.basename(cp_file)))

    def fortran_aloha_routines(self):
        """An mg7 output has no Fortran matrix element: its MadMatrix
        libraries have the routines in C++ (G7)."""
        return not self.opt.get('nlo_real_offload')

    def convert_model(self, model, wanted_lorentz = [], 
                                            wanted_couplings = [], **opts):

        # npwave (if any) is deliberately not forwarded: the FKS output has no
        # dual-number HELAS library.
        super(ProcessExporterFortranFKS,self).convert_model(model, 
                                               wanted_lorentz, wanted_couplings)
        
        IGNORE_PATTERNS = ('*.pyc','*.dat','*.py~')
        try:
            shutil.rmtree(pjoin(self.dir_path,'bin','internal','ufomodel'))
        except OSError as error:
            pass
        model_path = model.get('modelpath')
        misc.copytree(model_path, 
                               pjoin(self.dir_path,'bin','internal','ufomodel'),
                               ignore=shutil.ignore_patterns(*IGNORE_PATTERNS))
        if hasattr(model, 'restrict_card'):
            out_path = pjoin(self.dir_path, 'bin', 'internal','ufomodel',
                                                         'restrict_default.dat')
            if isinstance(model.restrict_card, check_param_card.ParamCard):
                model.restrict_card.write(out_path)
            else:
                files.cp(model.restrict_card, out_path)


    #===============================================================================
    # write a procdef_mg5 (an equivalent of the MG4 proc_card.dat)
    #===============================================================================
    def write_procdef_mg5(self, file_pos, modelname, process_str):
        """ write an equivalent of the MG4 proc_card in order that all the Madevent
        Perl script of MadEvent4 are still working properly for pure MG5 run."""
        
        proc_card_template = template_files.mg4_proc_card.mg4_template
        process_template = template_files.mg4_proc_card.process_template
        process_text = ''
        coupling = ''
        new_process_content = []
        
        # First find the coupling and suppress the coupling from process_str
        #But first ensure that coupling are define without spaces:
        process_str = process_str.replace(' =', '=')
        process_str = process_str.replace('= ', '=')
        process_str = process_str.replace(',',' , ')
        #now loop on the element and treat all the coupling
        for info in process_str.split():
            if '=' in info:
                coupling += info + '\n'
            else:
                new_process_content.append(info)
        # Recombine the process_str (which is the input process_str without coupling
        #info)
        process_str = ' '.join(new_process_content)
        
        #format the SubProcess
        process_text += process_template.substitute({'process': process_str, \
                                                            'coupling': coupling})
        
        text = proc_card_template.substitute({'process': process_text,
                                            'model': modelname,
                                            'multiparticle':''})
        ff = open(file_pos, 'w')
        ff.write(text)
        ff.close()


    #===============================================================================
    # write an initial states map, useful for the fast PDF NLO interface
    #===============================================================================
    def write_maxproc_files(self, nmaxpdf, subproc_path):
        """write the c++ and fortran header files with the max number of pdf pairs
        """
        # fortran
        content = "      integer mxpdflumi\n      integer max_nproc\n      parameter(mxpdflumi=%d,max_nproc=%d)\n" \
                % (nmaxpdf, nmaxpdf)
        fout = open(pjoin(subproc_path, 'pineappl_maxproc.inc'), 'w')
        fout.write(content)
        fout.close()

        # c++
        content = "#define  __max_nproc__ %d" % (nmaxpdf)
        fout = open(pjoin(subproc_path, 'pineappl_maxproc.h'), 'w')
        fout.write(content)
        fout.close()



    #===============================================================================
    # write an initial states map, useful for the fast PDF NLO interface
    #===============================================================================
    def write_init_map(self, file_pos, initial_states):
        """ Write an initial state process map. Each possible PDF
        combination gets a unique identifier."""
        
        text=''
        i=0
        for i,e in enumerate(initial_states):
            text=text+str(i+1)+' '+str(len(e))
            for t in e:
                if len(t) ==1:
                    t.append(0)
                text=text+'   '
                try:
                    for p in t:
                        if p == None : p = 0
                        text=text+' '+str(p)
                except TypeError:
                        text=text+' '+str(t)
            text=text+'\n'
        
        ff = open(file_pos, 'w')
        ff.write(text)
        ff.close()

        return i+1

    def get_ME_identifier(self, matrix_element, *args, **opts):
        """ A function returning a string uniquely identifying the matrix 
        element given in argument so that it can be used as a prefix to all
        MadLoop5 subroutines and common blocks related to it. This allows
        to compile several processes into one library as requested by the 
        BLHA (Binoth LesHouches Accord) guidelines. The MadFKS design
        necessitates that there is no process prefix."""
        
        return ''

    #===============================================================================
    # write_coef_specs
    #===============================================================================
    def write_coef_specs_file(self, virt_me_list):
        """writes the coef_specs.inc in the DHELAS folder. Should not be called in the 
        non-optimized mode"""
        raise fks_common.FKSProcessError()("write_coef_specs should be called only in the loop-optimized mode")
        
        
    #===============================================================================
    # mkdir_born_dir
    #===============================================================================
    def mkdir_born_dir(self, borndir, process):
        """Create the P<shell_string> directory of one born matrix element.

        shell_string() concatenates particle names and polarization labels
        with no separator, and every FKS born process carries id 0, so two
        distinct matrix elements can ask for the same name: 'p p > w+ L{-}'
        and 'p p > w+{-} L' both give 0_uu_wpLL.  Defence in depth -- replace
        the opaque FileExistsError with one naming both processes.
        """
        # lazy rather than in __init__: this class defines none of its own.
        if not hasattr(self, 'born_dirs'):
            # directory name -> the process which claimed it
            self.born_dirs = {}
        try:
            os.mkdir(borndir)
        except OSError as error:
            if error.errno != errno.EEXIST:
                raise
            # low_mem_multicore_nlo_generation forks: each worker has its own
            # born_dirs copy, so the previous owner may be unknown here.
            previous = self.born_dirs.get(borndir)
            msg = ["Cannot create the subprocess directory '%s' in %s: it already exists." \
                       % (borndir, os.getcwd()),
                   "Two different matrix elements are asking for the same directory name.",
                   "  wants it now : %s" % process.nice_string(prefix=False).strip()]
            if previous is not None:
                msg.append("  already there: %s" % previous)
            else:
                msg.append("  already there: another matrix element of this output "
                           "(written by a parallel worker; rerun with "
                           "'set low_mem_multicore_nlo_generation False' to see which one)")
            msg.append("This is a name clash, not a duplicated process: "
                       "Process.shell_string() gave both of them the name '%s'." % borndir)
            raise MadGraph5Error('\n'.join(msg))
        self.born_dirs[borndir] = process.nice_string(prefix=False).strip()

    #===============================================================================
    # generate_directories_fks
    #===============================================================================
    def generate_directories_fks(self, matrix_element, fortran_model, me_number,
                                    me_ntot, path=os.getcwd(),OLP='MadLoop',
                                    second_exporter=None, second_helas=None):
        """Generate the Pxxxxx_i directories for a subprocess in MadFKS,
        including the necessary matrix.f and various helper files.
        The caller lists the directories in subproc.mg and makes the info page
        with write_born_dirs, once all of them are written (possibly in
        parallel, in the low_mem_multicore_nlo_generation mode)"""
        proc = matrix_element.born_me['processes'][0]

        if not self.model:
            self.model = matrix_element.get('processes')[0].get('model')
        
        cwd = os.getcwd()
        try:
            os.chdir(path)
        except OSError as error:
            error_msg = "The directory %s should exist in order to be able " % path + \
                        "to \"export\" in it. If you see this error message by " + \
                        "typing the command \"export\" please consider to use " + \
                        "instead the command \"output\". "
            raise MadGraph5Error(error_msg) 
        
        calls = 0
        
        #first make and cd the direcrory corresponding to the born process:
        borndir = born_dir_name(matrix_element.born_me.get('processes')[0])
        self.mkdir_born_dir(borndir, matrix_element.born_me.get('processes')[0])
        os.chdir(borndir)
        logger.info('Writing files in %s (%d / %d)' % (borndir, me_number + 1, me_ntot))

## write the files corresponding to the born process in the P* directory
        self.generate_born_fks_files(matrix_element,
                fortran_model, me_number, path)

        # With NJET you want to generate the order file per subprocess and most
        # likely also generate it for each subproc.
        if OLP=='NJET':
            filename = 'OLE_order.lh'
            self.write_lh_order(filename, [matrix_element.born_me.get('processes')[0]], OLP)
        
        if matrix_element.virt_matrix_element:
                    matrix_element.virt_matrix_element.evaluated_flavor_pdgs = \
                        self.get_virtual_evaluated_flavor_pdgs(matrix_element)
                    if self.opt.get('nlo_real_offload'):
                        # the C++ virtual (second_exporter) in place of
                        # MadLoop's: no V directory (G7). Its numerator
                        # reads the ranks of the loop wave functions, which
                        # MadLoop's writer would compute, with the same
                        # cached ALOHA model
                        loop_me = matrix_element.virt_matrix_element
                        loop_me.compute_all_analytic_information(
                            self.get_aloha_model(
                                loop_me.get('processes')[0].get('model')))
                        # the row of its helicity filters, which
                        # write_fks_info_file reads for
                        # HELFILTER_PER_VIRTUAL_FLAVOR, from where the C++
                        # library takes its own (MadLoop's writer would
                        # set it)
                        from madmatrix import loop_numerator
                        loop_numerator.virtual_filter_flavor(loop_me)
                        self.write_madloop_resources(os.path.join(path, borndir))
                    else:
                        calls += self.generate_virt_directory( \
                            matrix_element.virt_matrix_element, \
                            fortran_model, \
                            os.path.join(path, borndir))

#write the infortions for the different real emission processes
        sqsorders_list = \
            self.write_real_matrix_elements(matrix_element, fortran_model)

        filename = 'extra_cnt_wrapper.f'
        self.write_extra_cnt_wrapper(writers.FortranWriter(filename),
                                     matrix_element.extra_cnt_me_list, 
                                     fortran_model, matrix_element)
        for i, extra_cnt_me in enumerate(matrix_element.extra_cnt_me_list):
            if (hasattr(self, 'born_support_registry') and
                    self.born_support_registry[borndir]['source'] != borndir):
                continue
            replace_dict = {}

            den_factor_lines = self.get_den_factor_lines(matrix_element,
                                                         extra_cnt_me)
            replace_dict['den_factor_lines'] = '\n'.join(den_factor_lines)

            ij_lines = self.get_ij_lines(matrix_element)
            replace_dict['ij_lines'] = '\n'.join(ij_lines)

            filename = 'born_cnt_%d.f' % (i+1)
            self.write_split_me_fks(writers.FortranWriter(filename),
                                        extra_cnt_me, 
                                        fortran_model, 'cnt', '%d' % (i+1),
                                        replace_dict)

        self.write_pdf_calls(matrix_element, fortran_model)

        filename = 'nFKSconfigs.inc'
        self.write_nfksconfigs_file(writers.FortranWriter(filename), 
                                    matrix_element, 
                                    fortran_model)

        filename = 'iproc.dat'
        self.write_iproc_file(writers.FortranWriter(filename),
                              me_number)

        filename = 'fks_info.inc'
        # write_fks_info_list returns a set of the splitting types
        split_types = self.write_fks_info_file(writers.FortranWriter(filename), 
                                 matrix_element, 
                                 fortran_model)

        self.write_mc_history_files(matrix_element)

        # update the splitting types
        self.proc_characteristic['splitting_types'] = add_splitting_types(
                self.proc_characteristic['splitting_types'], split_types)

        filename = 'leshouche_info.dat'
        nfksconfs,maxproc,maxflow,nexternal=\
                self.write_leshouche_info_file(filename,matrix_element)

        # if no corrections are generated ([LOonly] mode), get 
        # these variables from the born
        if nfksconfs == maxproc == maxflow == 0:
            nfksconfs = 1
            (dummylines, maxproc, maxflow) = self.get_leshouche_lines(
                    matrix_element.born_me, 1)

        filename = 'leshouche_decl.inc'
        self.write_leshouche_info_declarations(
                              writers.FortranWriter(filename), 
                              nfksconfs,maxproc,maxflow,nexternal,
                              fortran_model)
        filename = 'genps.inc'
        ngraphs = matrix_element.born_me.get_number_of_amplitudes()
        ncolor = max(1,len(matrix_element.born_me.get('color_basis')))
        self.write_genps(writers.FortranWriter(filename),maxproc,ngraphs,\
                         ncolor,maxflow,fortran_model)

        filename = 'configs_and_props_info.dat'
        nconfigs,max_leg_number=self.write_configs_and_props_info_file(
                              filename, 
                              matrix_element)

        filename = 'configs_and_props_decl.inc'
        self.write_configs_and_props_info_declarations(
                              writers.FortranWriter(filename), 
                              nconfigs,max_leg_number,nfksconfs,
                              fortran_model)
        
        # For a directory with QCD splittings, write
        # the file with the mapping of born vs real diagrams
        # Otherwise, write a dummy file
        # (the mapping of each FKS configuration with a QCD splitting, the
        # rb_links set by FKSProcess.link_born_reals: it does not depend on
        # the directories written before this one. An [LOonly] directory,
        # which has no FKS configuration, gets its trivial mapping.)
        filename = 'real_from_born_configs.inc'
        fks_info_list = matrix_element.get_fks_info_list()
        if not fks_info_list or \
           any(info['fks_info'].get('rb_links') is not None for info in fks_info_list):
            self.write_real_from_born_configs(
                              writers.FortranWriter(filename), 
                              matrix_element,
                              fortran_model)
        else:
            self.write_real_from_born_configs_dummy(
                              writers.FortranWriter(filename), 
                              matrix_element,
                              fortran_model)

        filename = 'frame_info.inc'
        self.write_frame_info_file(writers.FortranWriter(filename),
                              matrix_element)

        filename = 'maxconfigs.inc'
        self.write_maxconfigs_file(writers.FortranWriter(filename),
                max(nconfigs,matrix_element.born_me.get_number_of_amplitudes()))

#write the wrappers for real ME's
        filename_me = 'real_me_chooser.f'
        filename_lum = 'parton_lum_chooser.f'
        if self.opt.get('nlo_real_offload') and matrix_element.real_processes:
            # the MadMatrix exporter writes real_me_chooser.f
            # (generate_real_processes)
            self.write_parton_lum_chooser(writers.FortranWriter(filename_lum),
                                          matrix_element)
        else:
            self.write_real_wrappers(writers.FortranWriter(filename_me),
                                     writers.FortranWriter(filename_lum),
                                     matrix_element, sqsorders_list,
                                     fortran_model)

        filename = 'nexternal.inc'
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = 'orders.inc'
        amp_split_orders, amp_split_size, amp_split_size_born = \
			   self.write_orders_file(
                            writers.FortranWriter90(filename),
                            matrix_element)

        filename = 'a0Gmuconv.inc'
        startfroma0 = self.write_a0gmuconv_file(
                            writers.FortranWriter(filename),
                            matrix_element)

        filename = 'rescale_alpha_tagged.f'
        self.write_rescale_a0gmu_file(
                            writers.FortranWriter(filename),
                            startfroma0, matrix_element, split_types)

        filename = 'orders.h'
        self.write_orders_c_header_file(
                            writers.CPPWriter(filename),
                            amp_split_size, amp_split_size_born)

        filename = 'amp_split_orders.inc'
        self.write_amp_split_orders_file(
                            writers.FortranWriter(filename),
                            amp_split_orders)
        if second_exporter is not None:
            quad = getattr(self, 'quad_precision_libraries', None)
            manifest = second_exporter.generate_real_processes(
                matrix_element, second_helas, me_number, borndir,
                amp_split_orders,
                born_registry=getattr(self, 'born_support_registry', None),
                quad_libraries=quad() if quad else None,
                virtual=self.writes_virtuals)
            if manifest is not None:
                self.check_real_channels_of(matrix_element, manifest, borndir)
        self.proc_characteristic['ninitial'] = ninitial
        self.proc_characteristic['nexternal'] = max(self.proc_characteristic['nexternal'], nexternal)
        
        filename = 'maxparticles.inc'
        self.write_maxparticles_file(writers.FortranWriter(filename),
                                     nexternal)
        
        filename = 'pmass.inc'
        try:
            self.write_pmass_file(writers.FortranWriter(filename),
                             matrix_element.real_processes[0].matrix_element)
        except IndexError:
            self.write_pmass_file(writers.FortranWriter(filename),
                             matrix_element.born_me)

        #draw the diagrams
        self.draw_feynman_diagrams(matrix_element)

        linkfiles = ['BinothLHADummy.f',
                     'check_poles.f',
                     'check_sudakov.f',
                     'check_sudakov_angle2.f',
                     'momentum_reshuffling.f',
                     'MCmasses_HERWIG6.inc',
                     'MCmasses_HERWIG7.inc',
                     'MCmasses_PYTHIA6Q.inc',
                     'MCmasses_PYTHIA6PT.inc',
                     'MCmasses_PYTHIA8.inc',
                     'add_write_info.f',
                     'coupl.inc',
                     'cuts.f',
                     'dummy_fct.f',
                     'FKS_params.dat',
                     'initial_states_map.dat',
                     'OLE_order.olc',
                     'FKSParams.f90',
                     'cuts.inc',
                     'driver_mintMC.f',
                     'driver_mintFO.f',
                     'driver.f90',
                     'driver_vec.f',
                     'pineappl_interface.cc',
                     'pineappl_interface_dummy.f',
                     'pineappl_common.inc',
                     'reweight_pineappl.inc',
                     'fastjetfortran_madfks_full.cc',
                     'fastjet_wrapper.f',
                     'fks_Sij.f',
                     'fks_powers.inc',
                     'fks_singular.f',
                     'fks_buffered.f',
                     'splitorders_stuff.f',
                     'orderstags_glob.f',
                     'chooser_functions.f',
                     'mc_native_runtime.f',
                     'weight_lines.f',
                     'weight_lines_vec.f',
                     'fks_phase_space_data.f',
                     'genps_fks.f',
                     'genps_fks_sampling.f',
                     'genps_fks_radiation.f',
                     'genps_fks_helpers.f',
                     'resonance_recoil.f',
                     'initial_recoil.f',
                     'recoil_selection.f',
                     'recoil_selection.inc',
                     'resonance_histories.f',
                     'boostwdir2.f',
                     'boost_to_frame.f',
                     'open_output_files.f',
                     'open_output_files_dummy.f',
                     'HwU_dummy.f',
                     'madfks_plot.f',
                     'analysis_dummy.f',
                     'analysis_lhe.f',
                     'mint_module.f90',
                     'mc_decision_ledger.f90',
                     'mc_batch_trace.f90',
                     'me_journal.f90',
                     'mc_point_state.f',
                     'mc_shower_state.f',
                     'mc_context_memory.f90', 'mc_event_records.f90',
                     'mc_gathered_reals.f90',
                     'native_mc_point.f',
                     'mc_native_cohort.f90',
                     'mc_event_queues.f90',
                     'mc_native_generation.f90',
                     'virtual_surrogate.f90',
                     'virtual_approximation.f',
                     'MC_integer.f',
                     'montecarlocounter.f',
                     'mcatnlo_delta_scales.f90',
                     'herwig7_scales.f90',
                     'q_es.inc',
                     'reweight_xsec.f',
                     'reweight_xsec_events.f',
                     'reweight_xsec_events_pdf_dummy.f',
                     'iproc_map.f',
                     'run.inc',
                     'eepdf.inc',
                     'run_card.inc',
                     'setcuts.f',
                     'setscales.f',
                     'recmom.f',
                     'test_soft_col_limits.f',
                     'symmetry_fks_v3.f',
                     'vegas2.for',
                     'write_ajob.f',
                     'handling_lhe_events.f',
                     'write_event.f',
                     'fill_MC_mshell.f',
                     'cluster.f',
                     'row_topologies.inc',
                     'randinit',
                     'pineappl_maxproc.inc',
                     'pineappl_maxproc.h',
                     'timing_variables.inc',
                     'sudakov.f',
                     'orderstag_base.inc',
                     'orderstags_glob.dat',
                     'polfit.f',
                     'qed_shower_support.f90',
                     'process_module.f90',
                     'scale_module.f90']

        if matrix_element.ewsudakov:
            linkfiles.append('ewsudakov_functions.f')
            if self.has_madmatrix_born():
                # what the ewsudakov_wrapper.f of an mg7 output calls
                linkfiles.append('ewsudakov_madmatrix.f')
        else:
            linkfiles.append('ewsudakov_functions_dummy.f')
            if self.has_madmatrix_born():
                # instead of an ewsudakov_wrapper.f, which calls the Fortran
                # Born (generate_ewsudakov_fks_files)
                linkfiles.append('ewsudakov_wrapper_absent.f')

        if self.has_madmatrix_born() and not matrix_element.real_processes:
            linkfiles.append('nlo_born_prefetch.f')

        for file in linkfiles:
            ln('../' + file , '.')
        os.system("ln -s ../../Cards/param_card.dat .")

        #copy the makefile 
        os.system("ln -s ../makefile_fks_dir ./makefile")
        if matrix_element.virt_matrix_element:
            os.system("ln -s ../BinothLHA.f ./BinothLHA.f")
        elif OLP!='MadLoop':
            os.system("ln -s ../BinothLHA_OLP.f ./BinothLHA.f")
        else:
            os.system("ln -s ../BinothLHA_user.f ./BinothLHA.f")

        if hasattr(self, 'born_support_registry'):
            born_support.worker_record(self, matrix_element, amp_split_orders)

        # (subproc.mg and the info page: write_born_dirs)
        os.chdir(cwd)

        return calls, amp_split_orders

    def write_born_dirs(self, borndirs):
        """Once all the P directories are written (possibly in parallel): the
        list of them, in order, in subproc.mg, and the info page"""
        with open(pjoin(self.dir_path, 'SubProcesses', 'subproc.mg'), 'a') as subproc:
            for borndir in borndirs:
                self.write_subproc(subproc, borndir)
        gen_infohtml.make_info_html_nlo(self.dir_path)

    def born_support_record(self, matrix_element):
        """The HELAS tag and the compatibility signature of the
        FKSHelasProcess matrix_element, from which prepare_born_support
        assigns the Born providers (None instead of this method for an
        exporter without them). In the low_mem_multicore_nlo_generation mode,
        the process which finalizes the matrix element computes it."""
        return born_support.context_record(self, matrix_element)

    def prepare_born_support(self, records):
        """Assign the Born providers of the P directories, before writing
        them, from records: the name of the P directory (born_dir_name) of
        each matrix element, followed by its born_support_record"""
        # Native providers build their own packed Born colour density. Keep
        # the ordinary Born/linked sources as their input; the standalone
        # outputs use the integrated MG7 colour-link template instead.
        self.born_color_links_in_born = False
        born_support.prepare(self, records)

    #===========================================================================
    #  create the run_card 
    #===========================================================================
    def create_run_card(self, processes, history):
        """ """
 
        run_card = banner_mod.RunCardNLO()
        run_card.create_default_for_process(self.proc_characteristic, 
                                            history,
                                            processes)
        if self.proc_characteristic['me_exporter'] != 'mg7':
            # the backend of input/default_run_card_nlo.dat is for the MadMatrix
            # outputs: the launch of a Fortran one refuses it
            run_card.set('nlo_real_backend', 'auto')
            run_card.user_set.discard('nlo_real_backend')
        if 'nlo_real_vector_size' in self.opt:
            # str: --vector_size without a value is True, and is refused like
            # any other text
            run_card.set('vector_size', banner_mod.ConfigFile.format_variable(
                str(self.opt['nlo_real_vector_size']), int, 'vector_size'),
                user=True)

        run_card.write(pjoin(self.dir_path, 'Cards', 'run_card_default.dat'))
        run_card.write(pjoin(self.dir_path, 'Cards', 'run_card.dat'))

    #===========================================================================
    #  create the run_card 
    #===========================================================================
    def create_shower_card(self, processes, history):
        """ """
 
        shower_card = shower_mod.ShowerCard()
        shower_card.create_default_for_process(self.proc_characteristic, 
                                            history,
                                            processes)
        
        shower_card.write(pjoin(self.dir_path, 'Cards', 'shower_card_default.dat'),
                          template=pjoin(MG5DIR, 'Template', 'NLO', 'Cards', 'shower_card.dat'))
        shower_card.write(pjoin(self.dir_path, 'Cards', 'shower_card.dat'),
                          template=pjoin(MG5DIR, 'Template', 'NLO', 'Cards', 'shower_card.dat'))


    def pass_information_from_cmd(self, cmd):
        """pass information from the command interface to the exporter.
           Please do not modify any object of the interface from the exporter.
        """
        self.proc_defs = cmd._curr_proc_defs
        if hasattr(cmd,'born_processes'):
            self.born_processes = cmd.born_processes
        else:
            self.born_processes = []
        return

    def finalize(self, matrix_elements, history, mg5options, flaglist):
        """Finalize FKS directory by creating jpeg diagrams, html
                pages,proc_card_mg5.dat and madevent.tar.gz and create the MA5 card if
        necessary."""
        
        devnull = os.open(os.devnull, os.O_RDWR)
        try:
            res = misc.call([mg5options['lhapdf'], '--version'], \
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            res = 1
        if res != 0:
            logger.info('The value for lhapdf in the current configuration does not ' + \
                        'correspond to a valid executable.\nPlease set it correctly either in ' + \
                        'input/mg7_configuration or with "set lhapdf /path/to/lhapdf-config" ' + \
                        'and regenrate the process. \nTo avoid regeneration, edit the ' + \
                        ('%s/Cards/amcatnlo_configuration.txt file.\n' % self.dir_path ) + \
                        'Note that you can still compile and run aMC@NLO with the built-in PDFs\n')
        
        compiler_dict = {'fortran':  mg5options['fortran_compiler'],
                             'cpp':  mg5options['cpp_compiler'],
                             'f2py':  mg5options['f2py_compiler']}
        
        if 'nojpeg' in flaglist:
            makejpg = False
        else:
            makejpg = True
        output_dependencies = mg5options['output_dependencies']
        
        self.proc_characteristic['ew_sudakov'] = 'ewsudakov' in matrix_elements.keys() and \
                                                 matrix_elements['ewsudakov']
        
        self.proc_characteristic['grouped_matrix'] = False
        self.proc_characteristic['me_exporter'] = \
            'mg7' if self.opt.get('nlo_real_offload') else 'fortran'
        self.proc_characteristic['complex_mass_scheme'] = mg5options['complex_mass_scheme']
        self.proc_characteristic['nlo_mixed_expansion'] = mg5options['nlo_mixed_expansion']
        # whether the output really is grouped: nlo_flavor_grouping may still
        # give physical flavours (apply_flavor_grouping False, unsupported model)
        model = getattr(self, 'model', None)
        self.proc_characteristic['nlo_flavor_grouping'] = bool(
            model and model.get('merged_particles'))
        # determine perturbation order
        perturbation_order = []
        firstprocess = history.get('generate')
        order = re.findall(r"\[(.*)\]", firstprocess)
        if 'QED' in order[0]:
            perturbation_order.append('QED')
        if 'QCD' in order[0]:
            perturbation_order.append('QCD')
        self.proc_characteristic['perturbation_order'] = perturbation_order 
        self.set_real_channels_default()
        self.set_me_frame_characteristics()

        self.create_proc_charac()

        filename = os.path.join(self.dir_path,'SubProcesses','orderstag_base.inc')
        self.write_orderstag_base_file(writers.FortranWriter(filename))

        self.create_run_card(matrix_elements.get_processes(), history)
        self.create_shower_card(matrix_elements.get_processes(), history)
#        modelname = self.model.get('name')
#        if modelname == 'mssm' or modelname.startswith('mssm-'):
#            param_card = os.path.join(self.dir_path, 'Cards','param_card.dat')
#            mg5_param = os.path.join(self.dir_path, 'Source', 'MODEL', 'MG5_param.dat')
#            check_param_card.convert_to_mg5card(param_card, mg5_param)
#            check_param_card.check_valid_param_card(mg5_param)

#        # write the model functions get_mass/width_from_id
        filename = os.path.join(self.dir_path,'Source','MODEL','get_mass_width_fcts.f')
        makeinc = os.path.join(self.dir_path,'Source','MODEL','makeinc.inc')
        self.write_get_mass_width_file(writers.FortranWriter(filename), makeinc, self.model)

        born_support.finalize(self)
        
        # Touch "done" file
        os.system('touch %s/done' % os.path.join(self.dir_path,'SubProcesses'))
        
        # Check for compiler
        fcompiler_chosen = self.set_fortran_compiler(compiler_dict)
        ccompiler_chosen = self.set_cpp_compiler(compiler_dict['cpp'])

        # Every source and build recipe of the loop directories now exists:
        # keep the private DP terminal updaters only where the rendered proof
        # succeeds (optimized output), before the export is packed below.
        finalize_dp_terminal = getattr(self, 'finalize_dp_terminal_updates', None)
        if finalize_dp_terminal and getattr(self, '_dp_terminal_pending', None):
            finalize_dp_terminal()

        old_pos = os.getcwd()
        os.chdir(os.path.join(self.dir_path, 'SubProcesses'))
        P_dir_list = [proc for proc in os.listdir('.') if os.path.isdir(proc) and \
                                                                    proc[0] == 'P']

        devnull = os.open(os.devnull, os.O_RDWR)
        # Convert the poscript in jpg files (if authorize)
        if makejpg:
            logger.info("Generate jpeg diagrams")
            for Pdir in P_dir_list:
                os.chdir(Pdir)
                subprocess.call(['perl', '-w', os.path.join(old_pos, self.dir_path, 'bin', 'internal', 'gen_jpeg-pl')],
                                stdout = devnull)
                os.chdir(os.path.pardir)
#
        logger.info("Generate web pages")
        # Create the WebPage using perl script

        subprocess.call(['perl', '-w', os.path.join(old_pos, self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')], \
                                                                stdout = devnull)

        os.chdir(os.path.pardir)
#
#        obj = gen_infohtml.make_info_html(self.dir_path)
#        [mv(name, './HTML/') for name in os.listdir('.') if \
#                            (name.endswith('.html') or name.endswith('.jpg')) and \
#                            name != 'index.html']               
#        if online:
#            nb_channel = obj.rep_rule['nb_gen_diag']
#            open(os.path.join('./Online'),'w').write(str(nb_channel))
        
        # Write command history as proc_card_mg5
        if os.path.isdir('Cards'):
            output_file = os.path.join('Cards', 'proc_card_mg5.dat')
            history.write(output_file)

        # Duplicate run_card and FO_analyse_card
        for card in ['run_card', 'FO_analyse_card', 'shower_card']:
            try:
                shutil.copy(pjoin(self.dir_path, 'Cards',
                                         card + '.dat'),
                           pjoin(self.dir_path, 'Cards',
                                        card + '_default.dat'))
            except IOError:
                logger.warning("Failed to copy " + card + ".dat to default")


        subprocess.call(['perl', '-w', os.path.join(old_pos, self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')],
                        stdout = devnull)

        if self.opt.get('nlo_real_offload'):
            remove_fortran_real_rules(pjoin(old_pos, self.dir_path))
            # the P directories with a C++ virtual link it (nlo_virtual.mk)
            from madmatrix import nlo_virtual
            nlo_virtual.include_bridge_fragments(
                pjoin(old_pos, self.dir_path, 'SubProcesses', 'makefile_fks_dir'))

        # Run "make" to generate madevent.tar.gz file
        if os.path.exists(pjoin('SubProcesses', 'subproc.mg')):
            if os.path.exists('amcatnlo.tar.gz'):
                os.remove('amcatnlo.tar.gz')
            subprocess.call([os.path.join(old_pos, self.dir_path, 'bin', 'internal', 'make_amcatnlo_tar')],
                        stdout = devnull)
#
        subprocess.call(['perl', '-w', os.path.join(old_pos, self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')],
                        stdout = devnull)

        #return to the initial dir
        os.chdir(old_pos)
        
        # Setup stdHep. StdHEP is only used to write HERWIG6 and PYTHIA6
        # event files; it is compiled when such a shower is first run (see
        # aMCatNLOCmd.ensure_stdhep), not here.
        # Find the correct fortran compiler
        base_compiler= ['FC=g77','FC=gfortran']
        
        StdHep_path = pjoin(MG5DIR, 'vendor', 'StdHEP')
        if output_dependencies == 'external':
            # Link the libraries, even if they are not compiled yet.
            for name in ['libstdhep.a', 'libFmcfio.a']:
                files.ln(pjoin(StdHep_path, 'lib', name),
                         pjoin(self.dir_path, 'MCatNLO', 'lib'))

        elif output_dependencies == 'internal':
            StdHEP_internal_path = pjoin(self.dir_path,'Source','StdHEP')
            misc.copytree(StdHep_path,StdHEP_internal_path, symlinks=True)
            # Create the links to the lib folder
            linkfiles = ['libstdhep.a', 'libFmcfio.a']
            for file in linkfiles:
                ln(pjoin(os.path.pardir,os.path.pardir,'Source','StdHEP','lib',file),
                                  os.path.join(self.dir_path, 'MCatNLO', 'lib'))
                if 'FC' not in os.environ or not os.environ['FC']:
                    path = pjoin(StdHEP_internal_path, 'src', 'make_opts')
                    text = open(path).read()
                    for base in base_compiler:
                        text = text.replace(base,'FC=%s' % fcompiler_chosen)
                    open(path, 'w').writelines(text)
                # To avoid compiler version conflicts, we force a clean here
                misc.compile(['clean'],cwd = StdHEP_internal_path)
        
        elif output_dependencies == 'environment_paths':
            # Here the user chose to define the dependencies path in one of 
            # his environmental paths
            libStdHep = misc.which_lib('libstdhep.a')
            libFmcfio = misc.which_lib('libFmcfio.a')
            if not libStdHep is None and not libFmcfio is None:
                logger.info('MadGraph7 is using StdHep installation found at %s.'%\
                                                     os.path.dirname(libStdHep)) 
                ln(pjoin(libStdHep),pjoin(self.dir_path, 'MCatNLO', 'lib'),abspath=True)
                ln(pjoin(libFmcfio),pjoin(self.dir_path, 'MCatNLO', 'lib'),abspath=True)
            else:
                raise InvalidCmd("Could not find the location of the files"+\
                    " libstdhep.a and libFmcfio.a in you environment paths.")
            
        else:
            raise MadGraph5Error('output_dependencies option %s not recognized'\
                                                            %output_dependencies)
           
        # Create the default MadAnalysis5 cards
        if 'madanalysis5_path' in self.opt and not \
                self.opt['madanalysis5_path'] is None and not self.proc_defs is None:
            # When using 
            processes = sum([me.get('processes') if not isinstance(me, str) else [] \
                                for me in matrix_elements.get('matrix_elements')],[])

            # Try getting the processes from the generation info directly if no ME are
            # available (as it is the case for parallel generation: the born
            # processes of each matrix element, as above)
            if len(processes)==0:
                processes = sum(self.born_processes, [])
            if len(processes)==0:
                logger.warning(
"""MadGraph7 could not provide to Madanalysis5 the list of processes generated.
As a result, the default card will not be tailored to the process generated.""")
            # For now, simply assign all processes to each proc_defs.
            # That shouldn't really affect the default analysis card created by MA5
            self.create_default_madanalysis5_cards(
                history, self.proc_defs, [processes,]*len(self.proc_defs),
                self.opt['madanalysis5_path'], pjoin(self.dir_path,'Cards'),
                levels =['hadron'])





    def write_real_from_born_configs(self, writer, matrix_element, fortran_model):
        """Writes the real_from_born_configs.inc file that contains
        the mapping to go for a given born configuration (that is used
        e.g. in the multi-channel phase-space integration to the
        corresponding real-emission diagram, i.e. the real emission
        diagram in which the combined ij is split in i_fks and
        j_fks."""
        lines = []
        lines2 = []
        max_links = 0
        born_me = matrix_element.born_me
        for iFKS, conf in enumerate(matrix_element.get_fks_info_list()):
            iFKS = iFKS+1
            links = conf['fks_info'].get('rb_links')
            if links is None:
                # an FKS configuration with another splitting than QCD, not
                # mapped (see FKSProcess.link_born_reals)
                continue
            max_links = max(max_links,len(links))
            for i,diags in enumerate(links):
                if not i == diags['born_conf']:
                    print(links)
                    raise MadGraph5Error( "born_conf should be canonically ordered")
            real_configs = ', '.join(['%d' % int(diags['real_conf']+1) for diags in links])
            lines.append("data (real_from_born_conf(irfbc,%d),irfbc=1,%d) /%s/" \
                             % (iFKS,len(links),real_configs))

        # this is for 'LOonly' processes; in this case, a fake configuration 
        # with all the born diagrams is written
        if not matrix_element.get_fks_info_list():
            # compute (again) the number of configurations at the born
            base_diagrams = born_me.get('base_amplitude').get('diagrams')
            minvert = min([max([len(vert.get('legs')) for vert in \
                                    diag.get('vertices')]) for diag in base_diagrams])
    
            for idiag, diag in enumerate(base_diagrams):
                if any([len(vert.get('legs')) > minvert for vert in
                        diag.get('vertices')]):
                # Only 3-vertices allowed in configs.inc
                    continue
                max_links = max_links + 1
                
            real_configs=', '.join(['%d' % i for i in range(1, max_links+1)])
            lines.append("data (real_from_born_conf(irfbc,%d),irfbc=1,%d) /%s/" \
                             % (1,max_links,real_configs))

        lines2.append("integer irfbc")
        lines2.append("integer real_from_born_conf(%d,%d)" \
                         % (max_links, max(len(matrix_element.get_fks_info_list()),1)))
        # Write the file
        writer.writelines(lines2+lines)

    def write_real_from_born_configs_dummy(self, writer, matrix_element, fortran_model):
        """write a dummy file"""
        max_links = 10
        lines2 = []
        lines2.append("integer irfbc")
        lines2.append("integer real_from_born_conf(%d,%d)" \
                         % (max_links,len(matrix_element.get_fks_info_list())))
        # Write the file
        writer.writelines(lines2)


    def write_amp_split_orders_file(self, writer, amp_split_orders):
        """ write the include file with the information of the coupling power for the 
        different entries in the amp_split array"""
        text = "integer iaso, amp_split_orders(%d, nsplitorders)\n" % len(amp_split_orders)

        for i, amp_orders in enumerate(amp_split_orders):
            text+= "data (amp_split_orders(%d, iaso), iaso=1,nsplitorders) / %s /\n" % \
                (i + 1, ', '.join(['%d' % o for o in amp_orders]))

        writer.writelines(text)

    def write_orderstag_file(self, splitorders, outdir):
        outfile = open(os.path.join(outdir, 'SubProcesses', 'orderstags_glob.dat'), 'w')
        outfile.write('%d\n' % len(splitorders))
        tags = ['%d' % get_orderstag(ords) for ords in splitorders]
        outfile.write(' '.join(tags) + '\n')
        outfile.close()

    def write_orderstag_base_file(self, writer):
        """write a small include file containing the 'base'
        to compute the orders_tag"""

        text = "integer orders_tag_base\n"
        text+= "parameter (orders_tag_base=%d)\n" % orderstag_base
        writer.writelines(text)


    def write_a0gmuconv_file(self, writer, matrix_element):
        """writes an include file with the information about the
        alpha0 < > gmu conversion, to be used when the process has
        tagged photons
        """

        bool_dict = {True: '.true.', False: '.false.'}
        bornproc = matrix_element.born_me['processes'][0]
        startfromalpha0 = False
        if any([l['is_tagged'] and l['id'] == 22 for l in bornproc['legs']]):
            startfromalpha0 = bornproc['model'].get('startfromalpha0')

        text = 'logical  startfroma0\nparameter (startfroma0=%s)\n' % bool_dict[startfromalpha0]
        writer.writelines(text)
        return startfromalpha0

    def write_orders_c_header_file(self, writer, amp_split_size, amp_split_size_born):
        """writes the header file including the amp_split_size declaration for amcblast
	"""
        text = "#define __amp_split_size %d\n" % amp_split_size
        text+= "#define __amp_split_size_born %d" % amp_split_size_born

        writer.writelines(text)


    def write_rescale_a0gmu_file(self, writer, startfroma0, matrix_element, split_types):
        """writes the function that computes the rescaling factor needed in
        the case of external photons.
        If split types does not contain [QED] or if there are not tagged photons,
        dummy information is filled
        """

        # get the model parameters
        params = sum([v for v in self.model.get('parameters').values()], [])
        parnames = [p.name.lower() for p in params]

        bornproc = matrix_element.born_me['processes'][0]
        # this is to ensure compatibility with standard processes
        if not any([l['is_tagged'] and l['id'] == 22 for l in bornproc['legs']])\
                or 'QED' not in split_types:
            to_check = []
            expr = '1d0'
            conv_pol = '0d0'
            conv_fin = '0d0'
        
        elif startfroma0:
            to_check = ['mdl_aewgmu', 'mdl_aew']
            base = 'mdl_aewgmu/mdl_aew'
            exp = 'qed_pow/2d0-ntag'
            expr = '(%s)**(%s)' % (base, exp)
            conv_fin = '(qed_pow - ntagph * 2d0) * MDL_ECOUP_DGMUA0_UV_EW_FIN_ * born_wgt'
            conv_pol = '(qed_pow - ntagph * 2d0) * MDL_ECOUP_DGMUA0_UV_EW_1EPS_ * born_wgt'
        else:
            to_check = ['mdl_aew', 'mdl_aew0']
            base = 'mdl_aew0/mdl_aew'
            exp = 'ntag'
            expr = '(%s)**(%s)' % (base, exp)
            conv_fin = '- ntagph * 2d0 * MDL_ECOUP_DGMUA0_UV_EW_FIN_ * born_wgt'
            conv_pol = '- ntagph * 2d0 * MDL_ECOUP_DGMUA0_UV_EW_1EPS_ * born_wgt'

        replace_dict = {'rescale_fact': expr,
                        'virtual_a0Gmu_conv_finite': conv_fin,
                        'virtual_a0Gmu_conv_pole': conv_pol}

        if not all(p in parnames for p in to_check):
            raise fks_common.FKSProcessError(
                    'Some parameters needed when there are tagged '+\
                    'photons cannot be found in the model.\n' +\
                    'Please load the correct model and restriction ' +\
                    '(e.g loop_qcd_qed_sm_Gmu-a0 or loop_qcd_qed_sm_a0-Gmu)')

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/rescale_alpha_tagged.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)



    def write_orders_file(self, writer, matrix_element):
        """writes the include file with the information about coupling orders.
        In particular this file should contain the constraints requested by the user
        for all the orders which are split"""

        born_orders = {}
        for ordd, val in matrix_element.born_me['processes'][0]['born_sq_orders'].items():
            born_orders[ordd] = val 

        nlo_orders = {}
        for ordd, val in matrix_element.born_me['processes'][0]['squared_orders'].items():
            nlo_orders[ordd] = val
        
        split_orders = \
                matrix_element.born_me['processes'][0]['split_orders']

        pert_orders = \
                matrix_element.born_me['processes'][0]['perturbation_couplings']

        max_born_orders = {}
        max_nlo_orders = {}

        model = matrix_element.born_me['processes'][0]['model']

        # first get the max_born_orders
        if list(born_orders.keys()) == ['WEIGHTED']:
            # if user has not specified born_orders, check the 'weighted' for each
            # of the split_orders contributions
            wgt_ord_max = born_orders['WEIGHTED']
            squared_orders, amp_orders = matrix_element.born_me.get_split_orders_mapping()
            for sq_order in squared_orders:
                # put the numbers in sq_order in a dictionary, with as keys
                # the corresponding order name
                ord_dict = {}
                assert len(sq_order) == len(split_orders) 
                for o, v in zip(split_orders, list(sq_order)):
                    ord_dict[o] = v

                wgt = sum([v * model.get('order_hierarchy')[o] for \
                        o, v in ord_dict.items()])
                if wgt > wgt_ord_max:
                    continue

                for o, v in ord_dict.items():
                    try:
                        max_born_orders[o] = max(max_born_orders[o], v)
                    except KeyError:
                        max_born_orders[o] = v

        else:
            for o in [oo for oo in split_orders if oo != 'WEIGHTED']:
                try:
                    max_born_orders[o] = born_orders[o]
                except KeyError:
                    # if the order is not in born_orders set it to 1000
                    max_born_orders[o] = 1000
                try:
                    max_nlo_orders[o] = nlo_orders[o]
                except KeyError:
                    # if the order is not in born_orders set it to 1000
                    max_nlo_orders[o] = 1000

        # keep track also of the position of QED, QCD in the order array
        # might be useful in the fortran code
        qcd_pos = -1
        qed_pos = -1
        if 'QCD' in split_orders:
            qcd_pos = split_orders.index('QCD') + 1
        if 'QED' in split_orders:
            qed_pos = split_orders.index('QED') + 1

        # determine the size of the array that keeps track
        # of the different split orders, and the position 
        # of the different split order combinations in this array
        # to be written in orders_to_amp_split_pos.inc and
        #                  amp_split_pos_to_orders.inc
                          
        # the number of squared orders of the born ME
        amp_split_orders = []
        squared_orders, amp_orders = matrix_element.born_me.get_split_orders_mapping()
        amp_split_size_born =  len(squared_orders)
        amp_split_orders += squared_orders
        
        #then check the real emissions
        for realme in matrix_element.real_processes:
            squared_orders, amp_orders = realme.matrix_element.get_split_orders_mapping()
            for order in squared_orders:
                if not order in amp_split_orders:
                    amp_split_orders.append(order)

        # check also the virtual 
        #  may be needed for processes without real emissions, e.g. z > v v 
        #  Note that for a loop_matrix_element squared_orders has a different format
        #  (see the description of the get_split_orders_mapping function in loop_helas_objects)
        try:
            squared_orders, amp_orders = matrix_element.virt_matrix_element.get_split_orders_mapping()
            squared_orders = [so[0] for so in squared_orders]
            for order in squared_orders:
                if not order in amp_split_orders:
                    amp_split_orders.append(order)
        except AttributeError:
            pass

        # special treatment needed for the case when the sudakov
        # matrix elements are generated. This can be either the case
        # of LOonly=SDK (no virtual/reals, only sudakov)
        # or of [QCD SDK] virtual and reals, but of QCD origin.
        # In both case a coupling combination corresponding to 
        # born_orders + 2*QED must be added
        if  matrix_element.ewsudakov:
            # compute the born orders
            born_orders = []
            split_orders = matrix_element.born_me['processes'][0]['split_orders'] 
            for ordd in split_orders:
                born_orders.append(matrix_element.born_me['processes'][0]['born_sq_orders'][ordd])
            # increase the QED order
            born_orders[split_orders.index('QED')] += 2
            if tuple(born_orders) not in amp_split_orders:
                amp_split_orders.append(tuple(born_orders))

        amp_split_size=len(amp_split_orders)

        text = '! The orders to be integrated for the Born and at NLO\n'
        text += 'integer nsplitorders\n'
        text += 'parameter (nsplitorders=%d)\n' % len(split_orders)

        text += 'character*%d ordernames(nsplitorders)\n' % max([len(o) for o in split_orders])
        step = 5
        if len(split_orders) < step:
            text += 'data ordernames / %s /\n' % ', '.join(['"%3s"' % o for o in split_orders])
        else:
            # this file is linked from f77 and f90 so need to be smart about line splitting
            text += "INTEGER ORDERNAMEINDEX\n"
            for i in range(1,len(split_orders),step):
                start = i
                stop = i+step -1
                data = ', '.join(['"%3s"' % o for o in split_orders[start-1: stop]])
                if stop > len(split_orders):
                    stop = len(split_orders)
                text += 'data (ordernames(ORDERNAMEINDEX), ORDERNAMEINDEX=%s,%s)  / %s /\n' % (start, stop, data)

        text += 'integer born_orders(nsplitorders), nlo_orders(nsplitorders)\n'
        text += '! the order of the coupling orders is %s\n' % ', '.join(split_orders)
        text += 'data born_orders / %s /\n' % ', '.join([str(max_born_orders[o]) for o in split_orders])
        text += 'data nlo_orders / %s /\n' % ', '.join([str(max_nlo_orders[o]) for o in split_orders])
        text += '! The position of the QCD /QED orders in the array\n'
        text += 'integer qcd_pos, qed_pos\n'
        text += '! if = -1, then it is not in the split_orders\n'
        text += 'parameter (qcd_pos = %d)\n' % qcd_pos
        text += 'parameter (qed_pos = %d)\n' % qed_pos
        text += '! this is to keep track of the various \n'
        text += '! coupling combinations entering each ME\n'
        text += 'integer amp_split_size, amp_split_size_born\n'
        text += 'parameter (amp_split_size = %d)\n' % amp_split_size
        text += '! the first entries in the next line in amp_split are for the born \n'
        text += 'parameter (amp_split_size_born = %d)\n' % amp_split_size_born
        text += 'double precision amp_split(amp_split_size)\n'
        text += 'double complex amp_split_cnt(amp_split_size,2,nsplitorders)\n'
        text += 'common /to_amp_split/amp_split, amp_split_cnt\n'
        writer.line_length=132
        writer.writelines(text)

        return amp_split_orders, amp_split_size, amp_split_size_born


    #===============================================================================
    # write_get_mass_width_file
    #===============================================================================
    #test written
    def write_get_mass_width_file(self, writer, makeinc, model):
        """Write the get_mass_width_file.f file for MG4.
        Also update the makeinc.inc file
        """
        mass_particles = [p for p in model['particles'] if p['mass'].lower() != 'zero'] 
        width_particles = [p for p in model['particles'] if p['width'].lower() != 'zero'] 
        
        iflines_mass = ''
        iflines_width = ''

        for i, part in enumerate(mass_particles):
            if i == 0:
                ifstring = 'if'
            else:
                ifstring = 'else if'
            if part['self_antipart']:
                iflines_mass += '%s (id.eq.%d) then\n' % \
                        (ifstring, part.get_pdg_code())
            else:
                iflines_mass += '%s (id.eq.%d.or.id.eq.%d) then\n' % \
                        (ifstring, part.get_pdg_code(), part.get_anti_pdg_code())
            iflines_mass += 'get_mass_from_id=abs(%s)\n' % part.get('mass')

        if mass_particles:
            iflines_mass += 'else\n'
        else:
            iflines_mass = 'if (.true.) then\n'

        for i, part in enumerate(width_particles):
            if i == 0:
                ifstring = 'if'
            else:
                ifstring = 'else if'
            if part['self_antipart']:
                iflines_width += '%s (id.eq.%d) then\n' % \
                        (ifstring, part.get_pdg_code())
            else:
                iflines_width += '%s (id.eq.%d.or.id.eq.%d) then\n' % \
                        (ifstring, part.get_pdg_code(), part.get_anti_pdg_code())
            iflines_width += 'get_width_from_id=abs(%s)\n' % part.get('width')

        if width_particles:
            iflines_width += 'else\n'
        else:
            iflines_width = 'if (.true.) then\n'

        replace_dict = {'iflines_mass' : iflines_mass,
                        'iflines_width' : iflines_width}

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/get_mass_width_fcts.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)

        # update the makeinc
        makeinc_content = open(makeinc).read()
        makeinc_content = makeinc_content.replace('MODEL = ', 'MODEL = get_mass_width_fcts.o ')
        open(makeinc, 'w').write(makeinc_content)

        return 


    def write_configs_and_props_info_declarations(self, writer, max_iconfig, max_leg_number, nfksconfs, fortran_model):
        """writes the declarations for the variables relevant for configs_and_props
        """
        lines = []
        lines.append("integer lmaxconfigs_used,max_branch_used")
        lines.append("parameter (lmaxconfigs_used=%4d)" % max_iconfig)
        lines.append("parameter (max_branch_used =%4d)" % -max_leg_number)
        lines.append("integer mapconfig_d(%3d,0:lmaxconfigs_used)" % nfksconfs)
        lines.append("integer iforest_d(%3d,2,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)
        lines.append("integer sprop_d(%3d,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)
        lines.append("integer tprid_d(%3d,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)
        lines.append("double precision pmass_d(%3d,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)
        lines.append("double precision pwidth_d(%3d,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)
        lines.append("integer pow_d(%3d,-max_branch_used:-1,lmaxconfigs_used)" % nfksconfs)

        writer.writelines(lines)


    @staticmethod
    def get_configurations(me):
        """The configurations of a matrix element: its diagrams with the
        smallest vertices only, as a list of (index of the diagram, s-channel
        vertices, t-channel vertices)."""
        ninitial = me.get_nexternal_ninitial()[1]
        diagrams = me.get('base_amplitude').get('diagrams')
        model = me.get('base_amplitude').get('process').get('model')
        sizes = [max([len(vert.get('legs')) for vert in diag.get('vertices')])
                 for diag in diagrams]
        return [(idiag,) + tuple(
                    me.get('diagrams')[idiag].get('amplitudes')[0].\
                    get_s_and_t_channels(ninitial, model, 990))
                for idiag, size in enumerate(sizes) if size == min(sizes)]

    @staticmethod
    def get_row_propagator_ids(me, configurations, flavor):
        """The PDG codes of the propagators in the configurations of a matrix
        element (get_configurations) for one row of external flavors.

        In a grouped model the propagators carry the code of a merged
        particle, while the clustering of the run time compares them with the
        physical external particles of a row. Returns one entry per
        configuration: None if its diagram vanishes for the row, otherwise
        {leg number: PDG code}, without sign for the t-channels (as in SPROP
        and TPRID)."""
        legs = frozenset(range(1, me.get_nexternal_ninitial()[0] + 1))
        merged = me.get('processes')[0].get('model').get('merged_particles')
        propagators = me.get_physical_propagators(flavor)
        rows = []
        for idiag, schannels, tchannels in configurations:
            if propagators[idiag] is None:
                rows.append(None)
                continue
            below = dict((leg, frozenset([leg])) for leg in legs)
            ids = {}
            for i, vertex in enumerate(schannels + tchannels[:-1]):
                last_leg = vertex.get('legs')[-1]
                number, pdg = last_leg.get('number'), last_leg.get('id')
                below[number] = frozenset().union(
                    *[below[leg.get('number')]
                      for leg in vertex.get('legs')[:-1]])
                particle = abs(pdg)
                if particle in merged:
                    # the wavefunction of this propagator is built from the
                    # legs on either of its sides
                    below_or_above = below[number]
                    if below_or_above not in propagators[idiag]:
                        below_or_above = legs - below_or_above
                    particle = abs(propagators[idiag][below_or_above])
                ids[number] = -particle if pdg < 0 and i < len(schannels) \
                    else particle
            rows.append(ids)
        if all(ids is None for ids in rows):
            # The integration channels are the configurations: such a row
            # would silently be left out of the cross section.
            raise MadGraph5Error(
                'Flavor grouping: none of the integration channels of %s '
                'exists for the external particles %s. Generate this process '
                'with "set nlo_flavor_grouping False".' %
                (me.get('processes')[0].nice_string().replace('Process: ', ''),
                 list(flavor)))
        return rows

    def write_configs_and_props_info_file(self, filename, matrix_element):
        """writes the configs_and_props_info.inc file that contains
        all the (real-emission) configurations (IFOREST) as well as
        the masses and widths of intermediate particles. For a grouped
        model, the particles are those of the physical row of each FKS
        configuration (get_row_propagator_ids), and the file also has the
        propagators of its underlying Born, whose topologies are written
        once for all rows (write_born_conf_file), and the configurations of
        both that vanish for the row (row_topologies.inc)."""
        lines = []
        lines.append("# C -> MAPCONFIG_D") 
        lines.append("# F/D -> IFOREST_D") 
        lines.append("# S -> SPROP_D") 
        lines.append("# T -> TPRID_D") 
        lines.append("# M -> PMASS_D/PWIDTH_D") 
        lines.append("# P -> POW_D") 
        lines2 = []
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        max_iconfig=0
        max_leg_number=0

        # the configurations of each real matrix element and of the Born, and
        # their propagators for each row of external flavors
        configurations = {}
        row_ids = {}
        def get_row_ids(key, me, flavor):
            if key not in configurations:
                configurations[key] = self.get_configurations(me)
            if (key, tuple(flavor)) not in row_ids:
                row_ids[key, tuple(flavor)] = self.get_row_propagator_ids(
                    me, configurations[key], flavor)
            return row_ids[key, tuple(flavor)]

        if any('flavor_class' in conf
               for conf in matrix_element.get_fks_info_list()):
            lines.append("# U -> UBORN_PROP")
            lines.append("# V -> VANISHING/UBORN_VANISHING")

        ########################################################
        # this is for standard processes with [(real=)XXX]
        ########################################################
        for iFKS, conf in enumerate(matrix_element.get_fks_info_list()):
            iFKS=iFKS+1
            iconfig = 0
            s_and_t_channels = []
            mapconfigs = []
            fks_matrix_element=matrix_element.real_processes[conf['n_me'] - 1].matrix_element
            if conf['n_me'] not in configurations:
                configurations[conf['n_me']] = \
                    self.get_configurations(fks_matrix_element)
            flavor_class = conf.get('flavor_class')
            if flavor_class:
                real_ids = get_row_ids(conf['n_me'], fks_matrix_element,
                                       flavor_class['real_flavor'])
            else:
                real_ids = [{}] * len(configurations[conf['n_me']])
    
            lines.append("# ")
            lines.append("# nFKSprocess %d" % iFKS)
            for (idiag, schannels, tchannels), ids in zip(
                                    configurations[conf['n_me']], real_ids):
                iconfig = iconfig + 1
                helas_diag = fks_matrix_element.get('diagrams')[idiag]
                mapconfigs.append(helas_diag.get('number'))
                lines.append("# Diagram %d for nFKSprocess %d" % \
                                 (helas_diag.get('number'),iFKS))
                # Correspondence between the config and the amplitudes
                lines.append("C   %4d   %4d   %4d " % (iFKS,iconfig,
                                                           helas_diag.get('number')))
    
                # The topology is reorganized (get_configurations) so that we
                # start with all final state external particles and work our
                # way inwards
                if ids is None:
                    # the diagram vanishes for the flavors of this row
                    lines.append("V   %4d   %4d   %4d" % (iFKS,1,iconfig))
                    ids = {}
                s_and_t_channels.append([schannels, tchannels, ids])
    
                # Write out propagators for s-channel and t-channel vertices
                allchannels = schannels
                if len(tchannels) > 1:
                    # Write out tchannels only if there are any non-trivial ones
                    allchannels = schannels + tchannels
    
                for vert in allchannels:
                    daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                    last_leg = vert.get('legs')[-1]
                    pdg = ids.get(last_leg.get('number'), last_leg.get('id'))
                    lines.append("F   %4d   %4d   %4d   %4d" % \
                                     (iFKS,last_leg.get('number'), iconfig, len(daughters)))
                    for d in daughters:
                        lines.append("D   %4d" % d)
                    if vert in schannels:
                        lines.append("S   %4d   %4d   %4d   %10d" % \
                                         (iFKS,last_leg.get('number'), iconfig,
                                          pdg))
                    elif vert in tchannels[:-1]:
                        lines.append("T   %4d   %4d   %4d   %10d" % \
                                         (iFKS,last_leg.get('number'), iconfig,
                                          abs(pdg)))

                # update what the array sizes (mapconfig,iforest,etc) will be
                    max_leg_number = min(max_leg_number,last_leg.get('number'))
                max_iconfig = max(max_iconfig,iconfig)
    
            # Write out number of configs
            lines.append("# Number of configs for nFKSprocess %d" % iFKS)
            lines.append("C   %4d   %4d   %4d" % (iFKS,0,iconfig))

            if flavor_class:
                lines.append("# Underlying Born of nFKSprocess %d" % iFKS)
                for iconf, ids in enumerate(get_row_ids(
                        'born', matrix_element.born_me,
                        flavor_class['born_flavor']), 1):
                    if ids is None:
                        lines.append("V   %4d   %4d   %4d" % (iFKS,0,iconf))
                        continue
                    for number, pdg in ids.items():
                        lines.append("U   %4d   %4d   %4d   %10d" % \
                                         (iFKS,number,iconf,pdg))
            
            # write the props.inc information
            lines2.append("# ")
            particle_dict = fks_matrix_element.get('processes')[0].get('model').\
                get('particle_dict')
    
            for iconf, configs in enumerate(s_and_t_channels):
                for vertex in configs[0] + configs[1][:-1]:
                    leg = vertex.get('legs')[-1]
                    if leg.get('id') not in particle_dict:
                        # Fake propagator used in multiparticle vertices
                        pow_part = 0
                    else:
                        particle = particle_dict[leg.get('id')]
    
                        pow_part = 1 + int(particle.is_boson())
    
                    lines2.append("M   %4d   %4d   %4d   %10d " % \
                                     (iFKS,leg.get('number'), iconf + 1,
                                      configs[2].get(leg.get('number'),
                                                     leg.get('id'))))
                    lines2.append("P   %4d   %4d   %4d   %4d " % \
                                     (iFKS,leg.get('number'), iconf + 1, pow_part))

        ########################################################
        # this is for [LOonly=XXX]
        ########################################################
        if not matrix_element.get_fks_info_list():
            born_me = matrix_element.born_me
            # as usual, in this case we assume just one FKS configuration 
            # exists with diagrams corresponding to born ones X the ij -> i,j
            # splitting. Here j is chosen to be the last colored particle in
            # the particle list
            bornproc = born_me.get('processes')[0]
            colors = [l.get('color') for l in bornproc.get('legs')] 

            fks_i = len(colors)
            # use the last colored particle if it exists, or 
            # just the last
            fks_j=1
            for cpos, col in enumerate(colors):
                if col != 1:
                    fks_j = cpos+1
                    fks_j_id = [l.get('id') for l in bornproc.get('legs')][cpos]

            # for the moment, if j is initial-state, we do nothing
            if fks_j > ninitial:
                iFKS=1
                iconfig = 0
                s_and_t_channels = []
                mapconfigs = []
                base_diagrams = born_me.get('base_amplitude').get('diagrams')
                model = born_me.get('base_amplitude').get('process').get('model')
                minvert = min([max([len(vert.get('legs')) for vert in \
                                        diag.get('vertices')]) for diag in base_diagrams])
        
                lines.append("# ")
                lines.append("# nFKSprocess %d" % iFKS)
                for idiag, diag in enumerate(base_diagrams):
                    if any([len(vert.get('legs')) > minvert for vert in
                            diag.get('vertices')]):
                    # Only 3-vertices allowed in configs.inc
                        continue
                    iconfig = iconfig + 1
                    helas_diag = born_me.get('diagrams')[idiag]
                    mapconfigs.append(helas_diag.get('number'))
                    lines.append("# Diagram %d for nFKSprocess %d" % \
                                     (helas_diag.get('number'),iFKS))
                    # Correspondence between the config and the amplitudes
                    lines.append("C   %4d   %4d   %4d " % (iFKS,iconfig,
                                                           helas_diag.get('number')))

                    # Need to reorganize the topology so that we start with all
                    # final state external particles and work our way inwards
                    schannels, tchannels = helas_diag.get('amplitudes')[0].\
                        get_s_and_t_channels(ninitial, model, 990)
        
                    s_and_t_channels.append([schannels, tchannels])

                    #the first thing to write is the splitting ij -> i,j
                    lines.append("F   %4d   %4d   %4d   %4d" % \
                                     (iFKS,-1,iconfig,2))
                                     #(iFKS,last_leg.get('number'), iconfig, len(daughters)))
                    lines.append("D   %4d" % nexternal)
                    lines.append("D   %4d" % fks_j)
                    lines.append("S   %4d   %4d   %4d   %10d" % \
                                         (iFKS,-1, iconfig,fks_j_id)) 
                    # now we continue with all the other vertices of the diagrams;
                    # we need to shift the 'last_leg' by 1 and replace leg fks_j with -1

                    # Write out propagators for s-channel and t-channel vertices
                    allchannels = schannels
                    if len(tchannels) > 1:
                        # Write out tchannels only if there are any non-trivial ones
                        allchannels = schannels + tchannels

                    for vert in allchannels:
                        daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                        last_leg = vert.get('legs')[-1]
                        lines.append("F   %4d   %4d   %4d   %4d" % \
                                         (iFKS,last_leg.get('number')-1, iconfig, len(daughters)))

                        # legs with negative number in daughters have to be shifted by -1
                        for i_dau in range(len(daughters)):
                            if daughters[i_dau] < 0:
                                daughters[i_dau] += -1
                        # finally relable fks with -1 if it appears in daughters
                        if fks_j in daughters:
                            daughters[daughters.index(fks_j)] = -1
                        for d in daughters:
                            lines.append("D   %4d" % d)
                        if vert in schannels:
                            lines.append("S   %4d   %4d   %4d   %10d" % \
                                             (iFKS,last_leg.get('number')-1, iconfig,
                                              last_leg.get('id')))
                        elif vert in tchannels[:-1]:
                            lines.append("T   %4d   %4d   %4d   %10d" % \
                                             (iFKS,last_leg.get('number')-1, iconfig,
                                              abs(last_leg.get('id'))))

                        # update what the array sizes (mapconfig,iforest,etc) will be
                        max_leg_number = min(max_leg_number,last_leg.get('number')-1)
                    max_iconfig = max(max_iconfig,iconfig)
        
                # Write out number of configs
                lines.append("# Number of configs for nFKSprocess %d" % iFKS)
                lines.append("C   %4d   %4d   %4d" % (iFKS,0,iconfig))

                # write the props.inc information
                lines2.append("# ")
                particle_dict = born_me.get('processes')[0].get('model').\
                    get('particle_dict')
        
                for iconf, configs in enumerate(s_and_t_channels):
                    lines2.append("M   %4d   %4d   %4d   %10d " % \
                                    (iFKS,-1, iconf + 1, fks_j_id))
                    pow_part = 1 + int(particle_dict[fks_j_id].is_boson())
                    lines2.append("P   %4d   %4d   %4d   %4d " % \
                                    (iFKS,-1, iconf + 1, pow_part))
                    for vertex in configs[0] + configs[1][:-1]:
                        leg = vertex.get('legs')[-1]
                        if leg.get('id') not in particle_dict:
                            # Fake propagator used in multiparticle vertices
                            pow_part = 0
                        else:
                            particle = particle_dict[leg.get('id')]
        
                            pow_part = 1 + int(particle.is_boson())
        
                        lines2.append("M   %4d   %4d   %4d   %10d " % \
                                         (iFKS,leg.get('number')-1, iconf + 1, leg.get('id')))
                        lines2.append("P   %4d   %4d   %4d   %4d " % \
                                         (iFKS,leg.get('number')-1, iconf + 1, pow_part))
    
        # Write the file
        open(filename,'w').write('\n'.join(lines+lines2))

        return max_iconfig, max_leg_number


    def write_leshouche_info_declarations(self, writer, nfksconfs, 
                                  maxproc, maxflow, nexternal, fortran_model):
        """writes the declarations for the variables relevant for leshouche_info
        """
        lines = []
        lines.append('integer maxproc_used, maxflow_used')
        lines.append('parameter (maxproc_used = %d)' % maxproc)
        lines.append('parameter (maxflow_used = %d)' % maxflow)
        lines.append('integer idup_d(%d,%d,maxproc_used)' % (nfksconfs, nexternal))
        lines.append('integer mothup_d(%d,%d,%d,maxproc_used)' % (nfksconfs, 2, nexternal))
        lines.append('integer icolup_d(%d,%d,%d,maxflow_used)' % (nfksconfs, 2, nexternal))
        lines.append('integer niprocs_d(%d)' % (nfksconfs))

        writer.writelines(lines)


    def write_maxparticles_file(self, writer, maxparticles):
        """Write the maxparticles.inc file for MadEvent"""
        lines = "integer max_particles, max_branch\n"
        lines += "parameter (max_particles=%d) \n" % maxparticles
        lines += "parameter (max_branch=max_particles-1)"
        writer.writelines(lines)


    def write_frame_info_file(self, writer, matrix_element):
        """Write frame_info.inc, the bridge between the me_frame entries of the
        run_card and the leg positions the fortran actually uses.

        me_frame is given in the numbering of the process as the user wrote it,
        but sort_proc() reorders and renumbers the born legs, so the two do not
        coincide. frame_map_born(i) is the user number of the born leg sitting
        at position i.

        No table is needed for the real emissions: the FKS convention fixes the
        real->born correspondence in terms of i_fks alone (see set_pdg in
        chooser_functions.f), so get_frame_mask_real derives it at runtime.
        """
        born_legs = matrix_element.born_me.get('processes')[0].get('legs')
        nexternal_born = len(born_legs)

        user_order = getattr(matrix_element, 'user_leg_order', [])
        if len(user_order) != nexternal_born:
            # No recorded ordering (e.g. a matrix element built by hand in the
            # tests). Fall back to the identity: correct whenever the FKS sort
            # left the user's ordering alone, which is the common case.
            user_order = list(range(1, nexternal_born + 1))

        lines = []
        lines.append("integer frame_map_born(nexternal-1)")
        lines.append("data frame_map_born /%s/" % \
                     ','.join('%d' % n for n in user_order))
        writer.writelines(lines)


    def write_maxconfigs_file(self, writer, maxconfigs):
        """Write the maxconfigs.inc file for MadEvent"""
        lines = "integer lmaxconfigs\n"
        lines += "parameter (lmaxconfigs=%d)" % maxconfigs
        writer.writelines(lines)


    def write_genps(self, writer, maxproc,ngraphs,ncolor,maxflow, fortran_model):
        """writes the genps.inc file
        """
        lines = []
        lines.append("include 'maxparticles.inc'")
        lines.append("include 'maxconfigs.inc'")
        lines.append("integer maxproc,ngraphs,ncolor,maxflow")
        lines.append("parameter (maxproc=%d,ngraphs=%d,ncolor=%d,maxflow=%d)" % \
                     (maxproc,ngraphs,ncolor,maxflow))
        writer.writelines(lines)


    def write_leshouche_info_file(self, filename, matrix_element):
        """writes the leshouche_info.inc file which contains 
        the LHA information for all the real emission processes
        """
        lines = []
        lines.append("# I -> IDUP_D")
        lines.append("# M -> MOTHUP_D")
        lines.append("# C -> ICOLUP_D")
        nfksconfs = len(matrix_element.get_fks_info_list())
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        maxproc = 0
        maxflow = 0
        for i, conf in enumerate(matrix_element.get_fks_info_list()):
            physical_rows = None
            if conf.get('flavor_class'):
                physical_rows = [row['real_pdgs'] for row in
                                 conf['flavor_class']['class_rows']]
            (newlines, nprocs, nflows) = self.get_leshouche_lines(
                    matrix_element.real_processes[
                        conf['n_me'] - 1].matrix_element,
                    i + 1, physical_rows=physical_rows)
            lines.extend(newlines)
            maxproc = max(maxproc, nprocs)
            maxflow = max(maxflow, nflows)

        # this is for LOonly
        if not matrix_element.get_fks_info_list():
            (newlines, nprocs, nflows) = self.get_leshouche_lines_dummy(matrix_element.born_me, 1)
            lines.extend(newlines)

        # Write the file
        open(filename,'w').write('\n'.join(lines))

        return nfksconfs, maxproc, maxflow, nexternal


    def write_real_wrappers(self, writer_me, writer_lum, matrix_element, sqsolist, fortran_model):
        """writes the wrappers which allows to chose among the different real matrix elements
        and among the different parton luminosities and 
        among the various helper functions for the split-orders"""

        # the real me wrapper
        text = \
            """subroutine smatrix_real(p, ret_amp_split, wgt)
            implicit none
            include 'nexternal.inc'
            include 'orders.inc'
            double precision ret_amp_split(amp_split_size)
            double precision p(0:3, nexternal)
            double precision wgt
            integer nfksprocess
            common/c_nfksprocess/nfksprocess
            """ 
        # the real me wrapper
        text_vec = \
             """recursive subroutine smatrix_real_vec(p, ret_amp_split, wgt, ivec, nfksprocess, real_flav_idx)
             implicit none
             include 'nexternal.inc'
             include 'orders.inc'
             double precision ret_amp_split(amp_split_size)
             double precision p(0:3, nexternal)
             double precision wgt
             integer ivec
             integer nfksprocess, real_flav_idx
            """ 

        if matrix_element.real_processes:
            for n, info in enumerate(matrix_element.get_fks_info_list()):
                text += \
                    """if (nfksprocess.eq.%(n)d) then
                    call smatrix%(n_me)d_amp(p, ret_amp_split, wgt)
                    else""" % {'n': n + 1, 'n_me' : info['n_me']}
                text_vec += \
                    """if (nfksprocess.eq.%(n)d) then
                    call smatrix%(n_me)d_amp_vec(p, ret_amp_split, wgt, ivec,
     $                   real_flav_idx, nfksprocess)
                    else""" % {'n': n + 1, 'n_me' : info['n_me']}

            text += \
                """
                write(*,*) 'ERROR: invalid n in real_matrix :', nfksprocess
                stop\n endif
                return \n end
                """
            text_vec += \
                """
                write(*,*) 'ERROR: invalid n in real_matrix_vec :', nfksprocess
                stop\n endif
                return \n end
                """
        else:
            text += \
                """
                wgt=0d0
                return
                end
                """
            text_vec += \
                """
                wgt=0d0
                return
                end
                """

        text_vec_batch = """
             recursive subroutine smatrix_real_vec_batch(p,g_strong,
     $            ret_amp_split,wgt,active,coup_index,vector_size,
     $            nfksprocess,real_flav_idx)
              implicit none
              include 'nexternal.inc'
              include 'orders.inc'
              integer vector_size,nfksprocess,real_flav_idx,ivec
              integer coup_index(vector_size)
              logical active(vector_size)
              double precision p(0:3,nexternal,vector_size)
              double precision g_strong(vector_size)
              double precision ret_amp_split(amp_split_size,vector_size)
              double precision wgt(vector_size)
              ret_amp_split(:,:) = 0d0
              wgt(:) = 0d0
              do ivec = 1,vector_size
                 if (active(ivec)) then
                    call smatrix_real_vec(p(:,:,ivec),
     $                   ret_amp_split(:,ivec),wgt(ivec),
     $                   coup_index(ivec),nfksprocess,real_flav_idx)
                 endif
              enddo
              return
              end
              """

        # Write the file
        writer_me.writelines(text)
        writer_me.writelines(text_vec)
        writer_me.writelines(text_vec_batch)
        writer_me.writelines("""
              logical function mc_provider_can_batch(row,flav)
              implicit none
              integer row,flav
              mc_provider_can_batch=.false.
              end

              subroutine mc_evaluate_provider_batch(p,g,g_extra,ew,rows,
     $             flavs,n,wgt,amps,ok)
              implicit none
              include 'nexternal.inc'
              include 'orders.inc'
              integer n,rows(n),flavs(n)
              double precision p(0:3,nexternal,n),g(n),g_extra(n),ew
              double precision wgt(n),amps(amp_split_size,n)
              logical ok
              ok=.false.
              wgt=0d0
              amps=0d0
              end

c The strong coupling at the extra scale of running.py: an input of the
c MadMatrix real matrix elements only (--me_exporter=mg7). The Fortran ones
c read it from the model.
              double precision function mg7_nlo_real_extra_scale_g(slot)
              implicit none
              integer slot
              mg7_nlo_real_extra_scale_g=0d0
              end

              logical function mg7_nlo_real_is_fortran()
              implicit none
              mg7_nlo_real_is_fortran=.true.
              end
              """)
        # An mg7 output without real emission has nlo_born_prefetch.f instead
        # (generate_directories_fks)
        if not self.has_madmatrix_born():
            writer_me.writelines("""c Fixed-order real prefetch: available only with --me_exporter=mg7
              integer function mg7_fo_real_prefetch_mode()
              implicit none
              mg7_fo_real_prefetch_mode=0
              end

              subroutine mg7_fo_real_prefetch_begin()
              implicit none
              end

              subroutine mg7_fo_real_prefetch_record(lane)
              implicit none
              integer lane
              end

              subroutine mg7_fo_real_prefetch_consume(lane)
              implicit none
              integer lane
              end

              subroutine mg7_fo_real_prefetch_dispatch()
              implicit none
              end

              subroutine mg7_fo_real_prefetch_report()
              implicit none
              end
              """)
        self.write_parton_lum_chooser(writer_lum, matrix_element)
        return 0


    def write_parton_lum_chooser(self, writer_lum, matrix_element):
        """writes the wrapper which allows to chose among the parton
        luminosities of the FKS configurations (parton_lum_chooser.f)"""
        # the pdf wrapper
        text1 = \
            """\n\ndouble precision function dlum()
            implicit none
            integer nfksprocess
            common/c_nfksprocess/nfksprocess
            """
        # the pdf wrapper
        text1_vec = \
            """\n\ndouble precision function dlum_vec(nfksprocess)
            implicit none
            integer nfksprocess
            """

        if matrix_element.real_processes:
            for n, info in enumerate(matrix_element.get_fks_info_list()):
                text1 += \
                    """if (nfksprocess.eq.%(n)d) then
                    call dlum_%(n_me)d(dlum)
                    else""" % {'n': n + 1, 'n_me' : info['n_me']}
                text1_vec += \
                    """if (nfksprocess.eq.%(n)d) then
                    call dlum_%(n_me)d(dlum_vec)
                    else""" % {'n': n + 1, 'n_me' : info['n_me']}
            text1 += \
                """
                write(*,*) 'ERROR: invalid n in dlum :', nfksprocess\n stop\n endif
                return \nend
                """
            text1_vec += \
                """
                write(*,*) 'ERROR: invalid n in dlum_vec :', nfksprocess\n stop\n endif
                return \nend
                """
        else:
            text1 += \
                """
                call dlum_0(dlum)
                return
                end
                """
            text1_vec += \
                """
                call dlum_0(dlum_vec)
                return
                end
                """
        writer_lum.writelines(text1)
        writer_lum.writelines(text1_vec)


    def draw_feynman_diagrams(self, matrix_element):
        """Create the ps files containing the feynman diagrams for the born process,
        as well as for all the real emission processes"""

        filename = 'born.ps'
        plot = draw.MultiEpsDiagramDrawer(
                matrix_element.born_me.get('base_amplitude').get('diagrams'),
                filename,
                model=matrix_element.born_me.get('processes')[0].get('model'),
                amplitude=True, diagram_type='born')
        plot.draw()

        for n, fksreal in enumerate(matrix_element.real_processes):
            filename = 'matrix_%d.ps' % (n + 1)
            plot = draw.MultiEpsDiagramDrawer(fksreal.matrix_element.\
                                        get('base_amplitude').get('diagrams'),
                                        filename,
                                        model=fksreal.matrix_element.\
                                        get('processes')[0].get('model'),
                                        amplitude=True, diagram_type='real')
            plot.draw()


    def write_real_matrix_elements(self, matrix_element, fortran_model):
        """writes the matrix_i.f files which contain the real matrix elements""" 
        
        self.write_real_channels_file(writers.FortranWriter('real_channels.inc'),
                                     matrix_element)
        self.write_real_channels_structure('real_channels_structure.json',
                                           matrix_element)
        if self.opt.get('nlo_real_offload') and matrix_element.real_processes:
            # The MadMatrix libraries evaluate the reals of an mg7 output
            # (generate_real_processes writes the chooser, the diagram
            # weights and their BLOCK DATA): no Fortran real matrix element
            # (dev/notes/nlo_mg7_fortran_free_phase3e.md, item 2b)
            for fksreal in matrix_element.real_processes:
                self.update_max_n_matched_jets(fksreal.matrix_element)
            return []
        max_diagrams = max([1] + [real.matrix_element.get_number_of_amplitudes()
                                 for real in matrix_element.real_processes])
        weights_writer = writers.FortranWriter('real_matrix_weights.inc')
        weights_writer.writelines([
            'double precision real_amp2(%d)' % max_diagrams,
            'common /c_real_diagram_weights/ real_amp2',
            'logical get_real_diagram_weights',
            'common /c_get_real_diagram_weights/ get_real_diagram_weights'])
        weights_writer.close()

        sqsorders_list = []
        for n, fksreal in enumerate(matrix_element.real_processes):
            filename = 'matrix_%d.f' % (n + 1)
            writer = writers.FortranWriter(filename)
            ncalls, ncolors, nsplitorders, nsqsplitorders = \
                                    self.write_split_me_fks(\
                                        writer,
                                        fksreal.matrix_element, 
                                        fortran_model, 'real', "%d" % (n+1))
            if n == 0:
                writer.writelines("""
      block data initialize_real_diagram_weights
      implicit none
      include 'real_matrix_weights.inc'
      data get_real_diagram_weights /.false./
      end
""")
            writer.close()
            sqsorders_list.append(nsqsplitorders)
        return sqsorders_list

    def check_real_channels_of(self, matrix_element, manifest, pdir):
        """check_real_channel_numbering for the FKS matrix element of pdir
        and the manifest of its MadMatrix real libraries."""
        channels = self.get_real_channels(matrix_element)[0]
        reals = []
        for ime, fksreal in enumerate(matrix_element.real_processes, 1):
            diagrams = fksreal.matrix_element.get('diagrams')
            reals.append({
                'process': fksreal.matrix_element.get('processes')[0].base_string().strip(),
                'numbers': [diagram.get('number') for diagram in diagrams],
                'channels': sorted(set(diagram for real, sector, config, diagram
                                       in channels if real == ime)),
                'amplitudes': dict((diagram.get('number'),
                                    len(diagram.get('amplitudes')))
                                   for diagram in diagrams)})
        check_real_channel_numbering(pdir, manifest, reals)

    def get_real_channels(self, matrix_element):
        """Return independent real topologies and their locally owned sectors.

        Configuration numbers follow configs_and_props_info.dat, whereas
        diagram numbers index the uncompressed, per-diagram real_amp2 array.
        The same real process in another Born directory owns different sectors
        and deliberately retains its own hard channels.
        """
        sectors = matrix_element.get_fks_info_list()
        sector_me = [info['n_me'] for info in sectors]
        representative = [sector_me.index(ime + 1) + 1 if ime + 1 in sector_me else 0
                          for ime in range(len(matrix_element.real_processes))]
        # A generated real ME can contain several physical flavours with
        # different denominators, diagrams and PDFs. Each owns its partition.
        representatives_by_flavour = {}
        for isector, info in enumerate(sectors, 1):
            iflav = info.get('flavor_class', {}).get('real_flavor_index', 1)
            representatives_by_flavour.setdefault((info['n_me'], iflav), isector)
        channels = []
        for ime, real in enumerate(matrix_element.real_processes, 1):
            if not representative[ime - 1]:
                continue
            me = real.matrix_element
            diagrams = me.get('base_amplitude').get('diagrams')
            minvert = min(max(len(vertex.get('legs'))
                              for vertex in diag.get('vertices'))
                          for diag in diagrams)
            iconfig = 0
            eligible = []
            for idiag, diag in enumerate(diagrams):
                if any(len(vertex.get('legs')) > minvert
                       for vertex in diag.get('vertices')):
                    continue
                iconfig += 1
                eligible.append((iconfig, me.get('diagrams')[idiag].get('number')))
            for (real_id, iflav), isector in representatives_by_flavour.items():
                if real_id == ime:
                    channels.extend((ime, isector, config, diagram)
                                    for config, diagram in eligible)
        return channels, sector_me, representative

    def write_real_channels_structure(self, filename, matrix_element):
        """Write what finalize needs to choose the default of
        real_channels_x0. Written per directory, since directories can be
        written by separate processes."""
        try:
            structure = fks_real_channels_auto.real_structures(matrix_element)
        except Exception as error:
            # the decision is an optimisation only: never fail the output
            logger.debug('Cannot analyse the real-emission diagrams: %s' % error)
            return
        structure['n_hard_channels'] = len(self.get_real_channels(matrix_element)[0])
        with open(filename, 'w') as stream:
            json.dump(structure, stream)

    def set_real_channels_default(self):
        """Choose the default of real_channels_x0 in the run_card of the
        process, from the real_channels_structure.json of all directories"""
        # all directories are written: the model analysers are not needed
        fks_real_channels_auto.clear_analysers()
        directories = []
        for path in glob.glob(pjoin(self.dir_path, 'SubProcesses', 'P*',
                                    'real_channels_structure.json')):
            with open(path) as stream:
                directories.append(json.load(stream))
        if not directories:
            return
        n_hard_channels = sum(d['n_hard_channels'] for d in directories)
        try:
            x0, summary = fks_real_channels_auto.decide(directories,
                                                        n_hard_channels)
        except Exception as error:
            logger.debug('Cannot analyse the real-emission diagrams: %s' % error)
            return
        self.proc_characteristic['real_channels_x0'] = x0
        if x0 > 0:
            logger.info('%d of the %d real-emission diagrams have propagators '
                        'that the Born integration channels do not follow: '
                        'fixed-order runs will integrate the hard real emission '
                        'with dedicated channels (real_channels_x0 = %s in the '
                        'run_card; -1 to disable).'
                        % (summary['n_uncovered'], summary['n_diagrams'], x0))
        elif summary['n_uncovered']:
            logger.info('Real-emission integration channels not enabled by '
                        'default: %d hard channels (more than %d).'
                        % (n_hard_channels,
                           fks_real_channels_auto.MAX_HARD_CHANNELS))

    def set_me_frame_characteristics(self):
        """Record the default me_frame of the run_card, what me_frame = [1, 2]
        means for these processes at NLO, and which legs may not enter an
        me_frame once real emission is computed
        (fks_common.me_frame_characteristics). RunCardNLO uses the first for
        its default and resolves the run_card against all three at launch."""
        cm_legs, unsafe_legs, default_legs = \
            fks_common.me_frame_characteristics(
                getattr(self, 'proc_defs', None) or [],
                density=self.proc_characteristic['density_matrix'],
                splitting_types=self.proc_characteristic['splitting_types']
                                or ['QCD'])
        self.proc_characteristic['me_frame_cm_legs'] = cm_legs
        self.proc_characteristic['me_frame_unsafe_legs'] = unsafe_legs
        self.proc_characteristic['me_frame_default_legs'] = default_legs
        if default_legs:
            logger.info(
                'Polarised NLO: the default me_frame is %s, the rest frame of '
                'the massive final-state particles. The partonic c.m. [1, 2] '
                'is not infrared safe once the initial state radiates.'
                % default_legs)

    def write_real_channels_file(self, writer, matrix_element):
        """Write compact hard-channel IDs without a Born-channel factor."""
        channels, sector_me, representative = self.get_real_channels(matrix_element)
        max_diagrams = max([1] + [real.matrix_element.get_number_of_amplitudes()
                                 for real in matrix_element.real_processes])
        lines = [
            'integer n_real_channels,n_real_matrix_elements,max_real_diagrams',
            'parameter (n_real_channels=%d)' % len(channels),
            'parameter (n_real_matrix_elements=%d)' % len(representative),
            'parameter (max_real_diagrams=%d)' % max_diagrams]
        tables = [('real_channel_me', [channel[0] for channel in channels]),
                  ('real_channel_fks', [channel[1] for channel in channels]),
                  ('real_channel_config', [channel[2] for channel in channels]),
                  ('real_channel_diagram', [channel[3] for channel in channels]),
                  ('real_sector_me', sector_me),
                  ('real_me_fks', representative)]
        for name, values in tables:
            values = values or [0]
            lines.append('integer %s(%d)' % (name, len(values)))
            lines.append('data %s /%s/' %
                         (name, ','.join(str(value) for value in values)))
        writer.writelines(lines)
        writer.close()

        
    
    def write_extra_cnt_wrapper(self, writer, cnt_me_list, fortran_model,
                                fksborn=None):
        """write a wrapper for the extra born counterterms that may be 
        present e.g. if the process has gluon at the born
        """

        replace_dict = {'ncnt': max(len(cnt_me_list),1)}
        grouped = bool(fksborn and fksborn.born_me.get('processes')[0].
                       get('model').get('merged_particles'))
        if grouped:
            replace_dict['cnt_metadata_common'] = """INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      INCLUDE 'fks_info.inc'"""
            replace_dict['cnt_color_result'] = \
                'GET_EXTRA_CNT_COLOR=EXTRA_CNT_COLOR_D(NFKSPROCESS,IPART)'
            replace_dict['cnt_pdg_result'] = \
                'GET_EXTRA_CNT_PDG=EXTRA_CNT_PDG_D(NFKSPROCESS,IPART)'
            replace_dict['cnt_charge_result'] = \
                'GET_EXTRA_CNT_CHARGE=EXTRA_CNT_CHARGE_D(NFKSPROCESS,IPART)'
        else:
            replace_dict['cnt_metadata_common'] = ''
            replace_dict['cnt_color_result'] = \
                'GET_EXTRA_CNT_COLOR=CNT_COLOR(ICNT,IPART)'
            replace_dict['cnt_pdg_result'] = \
                'GET_EXTRA_CNT_PDG=CNT_PDG(ICNT,IPART)'
            replace_dict['cnt_charge_result'] = \
                'GET_EXTRA_CNT_CHARGE=CNT_CHARGE(ICNT,IPART)'

        # this is the trivial case with no cnt.
        # fill everything with 0s (or 1 for color)
        if not cnt_me_list:
            replace_dict['cnt_charge_lines'] = \
                    "data (cnt_charge(1,i), i=1,nexternalB) / nexternalB * 0d0 /" 
            replace_dict['cnt_color_lines'] = \
                    "data (cnt_color(1,i), i=1,nexternalB) / nexternalB * 1 /" 
            replace_dict['cnt_pdg_lines'] = \
                    "data (cnt_pdg(1,i), i=1,nexternalB) / nexternalB * 0 /" 

            replace_dict['iflines'] = ''

        else:
            iflines = ''
            cnt_charge_lines = ''
            cnt_color_lines = ''
            cnt_pdg_lines = ''

            for i, cnt in enumerate(cnt_me_list):
                icnt = i+1
                if not iflines:
                    iflines = \
                       'if (icnt.eq.%d) then\n call sborn_cnt%d(p,cnts)\n' % (icnt, icnt)
                else:
                    iflines += \
                       'else if (icnt.eq.%d) then\n call sborn_cnt%d(p,cnts)\n' % (icnt, icnt)

                if grouped:
                    nlegs = len(cnt['processes'][0]['legs'])
                    cnt_charges = [0.] * nlegs
                    cnt_colors = [1] * nlegs
                    cnt_pdgs = [0] * nlegs
                else:
                    cnt_charges = [leg['charge']
                                   for leg in cnt['processes'][0]['legs']]
                    cnt_colors = [leg['color']
                                  for leg in cnt['processes'][0]['legs']]
                    cnt_pdgs = [leg['id']
                                for leg in cnt['processes'][0]['legs']]
                cnt_charge_lines += 'data (cnt_charge(%d,i), i=1,nexternalB) / %s /\n' % \
                        (icnt, ', '.join('%19.15fd0' % charge
                                         for charge in cnt_charges))
                cnt_color_lines += 'data (cnt_color(%d,i), i=1,nexternalB) / %s /\n' % \
                        (icnt, ', '.join('%d' % color
                                         for color in cnt_colors))
                cnt_pdg_lines += 'data (cnt_pdg(%d,i), i=1,nexternalB) / %s /\n' % \
                        (icnt, ', '.join('%d' % pdg for pdg in cnt_pdgs))

            iflines += 'endif\n'

            replace_dict['iflines'] = iflines
            replace_dict['cnt_color_lines'] = cnt_color_lines
            replace_dict['cnt_charge_lines'] = cnt_charge_lines
            replace_dict['cnt_pdg_lines'] = cnt_pdg_lines

        file = open(pjoin(_file_path, \
            'iolibs/template_files/extra_cnt_wrapper_fks.inc')).read()

        file = file % replace_dict

        # Write the file
        writer.writelines(file)



    #===========================================================================
    # write_split_me_fks
    #===========================================================================
    def update_max_n_matched_jets(self, matrix_element):
        """Raise proc_characteristic['max_n_matched_jets'], which FxFx and
        the shower read, to the number of final-state light jets that
        matrix_element can match: its maximum QCD power, at most its number of
        massless coloured final-state particles. Every matrix element that
        write_split_me_fks writes counts, and the reals of an mg7 output,
        which it does not write, too (for t t~, only the reals give 1)."""
        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return
        max_qcd_order = 0
        for diag in matrix_element.get('diagrams'):
            orders = diag.calculate_orders()
            if 'QCD' in orders:
                max_qcd_order = max(max_qcd_order,orders['QCD'])
        max_n_light_final_partons = max(len([1 for id in proc.get_final_ids()
        if proc.get('model').get_particle(id).get('mass')=='ZERO' and
               proc.get('model').get_particle(id).get('color')>1])
                                    for proc in matrix_element.get('processes'))
        self.proc_characteristic['max_n_matched_jets'] = max(
                               self.proc_characteristic['max_n_matched_jets'],
                                   min(max_qcd_order,max_n_light_final_partons))

    def write_split_me_fks(self, writer, matrix_element, fortran_model,
                                    proc_type, proc_prefix='',start_dict={}):
        """Export a matrix element using the split_order format
        proc_type is either born, bhel, real or cnt,
        start_dict contains additional infos to be put in replace_dict"""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
            
        if 'sa_symmetry 'not  in self.opt:
            self.opt['sa_symmetry']=False

        self.update_max_n_matched_jets(matrix_element)

        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False

        replace_dict = {'global_variable':'', 'amp2_lines':'',
                        'flavor_mask_decl':'', 'flavor_mask_setup':'',
                        'flavor_den_factor_setup':''}
        if proc_prefix:
            replace_dict['proc_prefix'] = proc_prefix

        # update replace_dict according to start_dict
        for k,v in start_dict.items():
            replace_dict[k] = v

        # Grouped matrix elements need independent helicity-discovery state for
        # each physical FKS class.  Ordinary output historically shared that
        # state between configurations represented by the same matrix element;
        # keep that cheaper behavior instead of unconditionally multiplying the
        # tables and first-point scan by FKS_CONFIGS.
        grouped = bool(matrix_element.get('processes')[0].get('model').get(
            'merged_particles'))
        replace_dict['hel_configs'] = 'FKS_CONFIGS' if grouped else '1'
        replace_dict['hel_index_setup'] = (
            'HEL_INDEX=NFKSPROCESS' if grouped else 'HEL_INDEX=1')

        # Reuse the standalone flavor-table and per-call mask machinery.  The
        # NLO templates keep their historical public entry points and obtain
        # the local row from the physical NFKSPROCESS class instead.
        mask_decl, mask_setup, n_mask, active_flavor_mask = \
            self._get_flavor_mask_blocks(matrix_element)
        if proc_type in ('born', 'cnt', 'bhel'):
            # nexternal.inc describes the real process in an FKS directory;
            # underlying-Born matrix elements have one fewer external leg.
            mask_decl = mask_decl.replace('NEXTERNAL', 'NEXTERNAL-1')
            mask_setup = mask_setup.replace('NEXTERNAL', 'NEXTERNAL-1')
        replace_dict['flavor_mask_decl'] = mask_decl
        replace_dict['flavor_mask_setup'] = mask_setup

        fortran_model.use_flavor_mask = (n_mask > 0)
        fortran_model.me_n_flavors = n_mask
        fortran_model.me_active_flavor_mask = active_flavor_mask
        try:
            helas_calls = fortran_model.get_matrix_element_calls(
                matrix_element)
        finally:
            fortran_model.use_flavor_mask = False
            fortran_model.me_n_flavors = 0
            fortran_model.me_active_flavor_mask = None
        replace_dict['helas_calls'] = "\n".join(helas_calls)
        
        coupling_dep = fortran_model.get('model').get('coupling_dep')
        hel_vec = "\n".join(helas_calls)
        # Only couplings recomputed for each scale point are arrays in the
        # generated COUPLINGS module.  Electroweak-only dependencies such as
        # aEWM1 remain scalar and must not acquire a spurious _VEC suffix.
        for coup, dependencies in coupling_dep.items():
            if not any(dep in ('aS', 'MU_R') for dep in dependencies):
                continue
            hel_vec = hel_vec.replace(coup+",", coup + "_vec(ivec),")
        
        replace_dict['helas_calls_vec'] = hel_vec

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        # Set the size of Wavefunction
        if not self.model or any([p.get('spin') in [4,5] for p in self.model.get('particles') if p]):
            replace_dict['wavefunctionsize'] = 20
        else:
            replace_dict['wavefunctionsize'] = 8

        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        replace_dict['nexternal'] = nexternal

        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb

        # Extract helicity lines
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines

        # Extract overall denominator
        # Averaging initial state color, spin, and identical FS particles
        den_factor_line = self.get_den_factor_line(matrix_element)
        if proc_type == 'real' and matrix_element.get('processes')[0].get(
                'model').get('merged_particles'):
            den_factors = self.get_flavor_denominator_factors(
                matrix_element)
            # IDEN is selected at run time for grouped physical rows.  Do not
            # retain the ordinary DATA initialization: DATA implies SAVE and
            # would turn this otherwise-local value into shared writable state
            # in the OpenMP amplitude loop.
            den_factor_line = (
                'INTEGER IDEN_FLAVOR(%d)\nDATA IDEN_FLAVOR / %s /' %
                (len(den_factors),
                 ', '.join('%d' % factor for factor in den_factors)))
            replace_dict['flavor_den_factor_setup'] = (
                'IF (FLAV_IDX.GE.1.AND.FLAV_IDX.LE.%d) '
                'IDEN=IDEN_FLAVOR(FLAV_IDX)' % len(den_factors))
        replace_dict['den_factor_line'] = den_factor_line

        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs'] = ngraphs

        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs

        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor

        replace_dict['hel_avg_factor'] = matrix_element.get_hel_avg_factor()

        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': ''}

        if self.opt['export_format']=='standalone_msP':
        # For MadSpin need to return the AMP2
            amp2_lines = self.get_amp2_lines(matrix_element, [] )
            replace_dict['amp2_lines'] = '\n'.join(amp2_lines)
            replace_dict['global_variable'] = "       Double Precision amp2(NGRAPHS)\n       common/to_amps/  amp2\n"

        if proc_type == 'real':
            replace_dict['real_amp2_lines'] = '\n'.join(
                line.replace('AMP2(', 'REAL_AMP2(')
                for line in self.get_amp2_lines(matrix_element))

        # JAMP definition, depends on the number of independent split orders
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines, nb_temp_jamp = self.get_JAMP_lines(matrix_element)
        else:
            split_orders_name = matrix_element['processes'][0]['split_orders']
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['nAmpSplitOrders']=len(amp_orders)
            replace_dict['nSqAmpSplitOrders']=len(squared_orders)
            replace_dict['nSplitOrders']=len(split_orders)
            amp_so = self.get_split_orders_lines(
                    [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
            sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
            replace_dict['ampsplitorders']='\n'.join(amp_so)
            # add a comment line
            replace_dict['sqsplitorders']= \
    'C the values listed below are for %s\n' % ', '.join(split_orders_name)
            replace_dict['sqsplitorders']+='\n'.join(sqamp_so)           
            jamp_lines, nb_temp_jamp = self.get_JAMP_lines_split_order(\
                       matrix_element,amp_orders,split_order_names=split_orders)
            
        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)    
        replace_dict['nb_temp_jamp'] = nb_temp_jamp
        
        if proc_type=='born':
            replace_dict.update(self.get_born_coupling_check_dict(matrix_element))
            file = open(pjoin(_file_path, \
            'iolibs/template_files/bornmatrix_splitorders_fks.inc')).read()
        elif proc_type=='born_links':
            raise MadGraph5Error(
                'The combined-colour Born template does not implement the '
                'explicit saved-amplitude FKS interface')
            file = open(pjoin(_file_path, \
            'iolibs/template_files/bornmatrix_colorlinks_fks.inc')).read()
        elif proc_type=='bhel':
            file = open(pjoin(_file_path, \
            'iolibs/template_files/born_hel_splitorders_fks.inc')).read()
        elif proc_type=='real':
            file = open(pjoin(_file_path, \
            'iolibs/template_files/realmatrix_splitorders_fks.inc')).read()
        elif proc_type=='cnt':
            # MZ this is probably not the best way to go
            file = open(pjoin(_file_path, \
            'iolibs/template_files/born_cnt_splitorders_fks.inc')).read()

        file = file % replace_dict

        # Write the file
        writer.writelines(file)

        return len(list([call for call in helas_calls if call.find('#') != 0])), ncolor, \
                replace_dict['nAmpSplitOrders'], replace_dict['nSqAmpSplitOrders']


    def write_pdf_calls(self, matrix_element, fortran_model):
        """writes the parton_lum_i.f files which contain the real matrix elements.
        If no real emission existst, write the one for the born""" 

        if matrix_element.real_processes:
            for n, fksreal in enumerate(matrix_element.real_processes):
                filename = 'parton_lum_%d.f' % (n + 1)
                self.write_pdf_file(writers.FortranWriter(filename),
                                                fksreal.matrix_element, n + 1, 
                                                fortran_model)
        else:
                filename = 'parton_lum_0.f'
                self.write_pdf_file(writers.FortranWriter(filename),
                                                matrix_element.born_me, 0, 
                                                fortran_model)


    def generate_born_fks_files(self, matrix_element, fortran_model, me_number, path):
        """generates the files needed for the born amplitude in the P* directory, which will
        be needed by the P* directories"""
        pathdir = os.getcwd()

        born_me = matrix_element.born_me

        # the .inc files
        filename = 'born_conf.inc'
        nconfigs, mapconfigs, s_and_t_channels = \
                    self.write_born_conf_file(
                    writers.FortranWriter(filename),
                    born_me, fortran_model)

        filename = 'born_props.inc'
        self.write_born_props_file(
                    writers.FortranWriter(filename),
                    born_me, s_and_t_channels, fortran_model)

        filename = 'born_leshouche.inc'
        nflows = self.write_born_leshouche_file(writers.FortranWriter(filename),
                             born_me, fortran_model)

        filename = 'born_nhel.inc'
        self.write_born_nhel_file(writers.FortranWriter(filename),
                           born_me, nflows, fortran_model)

        filename = 'born_coloramps.inc'
        self.write_coloramps_file(writers.FortranWriter(filename),
                                  mapconfigs, born_me, fortran_model)

        # Equivalent contexts keep their own immutable mapping data, but only
        # the preassigned provider worker emits the evaluator implementations.
        borndir = os.path.basename(pathdir)
        if (hasattr(self, 'born_support_registry') and
                self.born_support_registry[borndir]['source'] != borndir):
            self.write_maxamps_file(writers.FortranWriter('born_maxamps.inc'),
                                    len(matrix_element.get('diagrams')),
                                    max(1, len(born_me['color_basis'])),
                                    len(born_me['processes']), 1)
            self.color_link_files = []
            self.generate_ewsudakov_fks_files(matrix_element, fortran_model)
            return
        
        # the born ME's and color/charge links
        sqsorders_list = []
        filename = 'born.f'

        born_dict = {}
        # Resolving virtual rows trims and renumbers a grouped loop ME. MadLoop
        # must be exported first because its split-order bookkeeping still owns
        # the original amplitude numbering. Born generation only needs the
        # physical class cardinality, not the virtual local row.
        born_dict['nconfs'] = max(len(matrix_element.get_fks_info_list(
            resolve_virtual=False)), 1)

        den_factor_lines = self.get_den_factor_lines(
            matrix_element, resolve_virtual=False)
        born_dict['den_factor_lines'] = '\n'.join(den_factor_lines)

        ij_lines = self.get_ij_lines(matrix_element, resolve_virtual=False)
        born_dict['ij_lines'] = '\n'.join(ij_lines)

        #this is to skip computing amp_split_cnt if the process has no corrections
        if not matrix_element.real_processes:
            born_dict['skip_amp_cnt'] = 'goto 999 ! LOonly, no need to compute amp_split_cnt'
        else:
            born_dict['skip_amp_cnt'] = ''

        if self.born_color_links_in_born:
            born_dict.update(self.get_born_color_link_dict(matrix_element))
            born_type = 'born_links'
        else:
            born_type = 'born'

        calls_born, ncolor_born, norders, nsqorders = \
            self.write_split_me_fks(writers.FortranWriter(filename),
                                    born_me, fortran_model, born_type, '',
                                    start_dict = born_dict)

        filename = 'born_maxamps.inc'
        maxamps = len(matrix_element.get('diagrams'))
        maxflows = ncolor_born
        self.write_maxamps_file(writers.FortranWriter(filename),
                           maxamps,
                           maxflows,
                           max([len(matrix_element.get('processes')) for me in \
                                matrix_element.born_me]),1)


        # the second call is for the born_hel file. use the same writer
        # function
        filename = 'born_hel.f'
        calls_born, ncolor_born, norders, nsqorders = \
            self.write_split_me_fks(writers.FortranWriter(filename),
                                    born_me, fortran_model, 'bhel', '',
                                    start_dict = born_dict)

        sqsorders_list.append(nsqorders)
    
        self.color_link_files = [] 
        for j in range(len(matrix_element.color_links)):
            if self.born_color_links_in_born:
                # the colour-linked Borns live in born.f (SB_SF_LINK)
                break
            filename = 'b_sf_%3.3d.f' % (j + 1)
            self.color_link_files.append(filename)
            self.write_b_sf_fks(writers.FortranWriter(filename),
                         matrix_element, j,
                         fortran_model)

        #write the sborn_sf.f and the b_sf_files
        filename = 'sborn_sf.f'
        self.write_sborn_sf(writers.FortranWriter(filename),
                            matrix_element,
                            nsqorders,
                            fortran_model)

        self.generate_ewsudakov_fks_files(matrix_element, fortran_model)

    def has_madmatrix_born(self):
        """Are the Born amplitudes of the output in MadMatrix libraries, with
        those of the EW Sudakov approximation: an NLO output with
        --me_exporter=mg7. The EW Sudakov standalone, which has no Born
        provider, keeps its Fortran ones."""
        return bool(self.opt.get('nlo_real_offload')) and self.born_support_record is not None

    def generate_ewsudakov_fks_files(self, matrix_element, fortran_model):
        """Write context-local EW files, also for a reused Born provider."""
        if matrix_element.ewsudakov:
            self.check_sudakov_beams(matrix_element)
        # finally the matrix elements needed for the sudakov approximation
        # of ew corrections. 
        # First, the squared amplitudes involving the goldstones

        filename = 'has_ewsudakov.inc'
        self.write_has_ewsudakov(writers.FortranWriter(filename), matrix_element.ewsudakov)

        filename = 'ewsudakov_haslo.inc'
        has_lo = self.write_ewsud_has_lo(writers.FortranWriter(filename), matrix_element)

        if self.has_madmatrix_born():
            # An mg7 output has these amplitudes and their derivatives in the
            # MadMatrix library of the Born (madmatrix/nlo_ewsudakov.py), and
            # links ewsudakov_wrapper_absent.f without them
            # (generate_directories_fks)
            if matrix_element.ewsudakov:
                self.write_sudakov_wrapper_madmatrix(
                    writers.FortranWriter('ewsudakov_wrapper.f'), matrix_element)
            return

        for j, sud_me in enumerate([me for me in matrix_element.sudakov_matrix_elements if me['type'] == 'goldstone']):
            filename = "ewsudakov_goldstone_me_%d.f" % (j + 1)
            self.write_sudakov_goldstone_me(writers.FortranWriter(filename),
                         sud_me['matrix_element'], j, fortran_model)
            # the file where the numeric derivative for the parameter renormalisation
            #   is computed 
            filename = "numder_ewsudakov_goldstone_me_%d.f" % (j + 1)
            self.write_numder_me(writers.FortranWriter(filename),
                         j, fortran_model)

        if matrix_element.ewsudakov:
            # the file where the numeric derivative for the parameter renormalisation
            #   is computed for the born 
            filename = "numder_born.f" 
            self.write_numder_me(writers.FortranWriter(filename),
                             None, fortran_model)

        # Then, the interferences with the goldstones or with the born amplitudes.
        # Their colour matrices are reused by the density kernel below.
        color_matrices = {}
        for j, sud_me in enumerate([me for me in matrix_element.sudakov_matrix_elements if me['type'] != 'goldstone']):
            filename = "ewsudakov_me_%d.f" % (j + 1)
            if sud_me['base_amp']:
                # remember, base_amp ==0 means the born, from 1 onwards it refers
                # to the sudakov matrix elements
                base_me = matrix_element.sudakov_matrix_elements[sud_me['base_amp']-1]['matrix_element']
            else:
                base_me = matrix_element.born_me
            self.write_sudakov_me(writers.FortranWriter(filename),
                         base_me, sud_me, j, fortran_model, color_matrices)

        # finally, the wrapper for all matrix elements needed
        # for the Sudakov approximation
        filename = "ewsudakov_wrapper.f"
        self.write_sudakov_wrapper(writers.FortranWriter(filename),
                                   matrix_element,has_lo,fortran_model)

        # full spin-interference kernel for the spin-correlated reweighting,
        # which only the reweighting library links
        if matrix_element.ewsudakov and self.sudakov_density_kernel:
            filename = "density_matrix_wrapper.f"
            self.write_density_matrix_wrapper(writers.FortranWriter(filename),
                                              matrix_element, fortran_model,
                                              color_matrices)



    def generate_virtuals_from_OLP(self,process_list,export_path, OLP):
        """Generates the library for computing the loop matrix elements
        necessary for this process using the OLP specified."""
        
        # Start by writing the BLHA order file
        virtual_path = pjoin(export_path,'OLP_virtuals')
        if not os.path.exists(virtual_path):
            os.makedirs(virtual_path)
        filename = os.path.join(virtual_path,'OLE_order.lh')
        self.write_lh_order(filename, process_list, OLP)

        fail_msg='Generation of the virtuals with %s failed.\n'%OLP+\
            'Please check the virt_generation.log file in %s.'\
                                 %str(pjoin(virtual_path,'virt_generation.log'))

        # Perform some tasks specific to certain OLP's
        if OLP=='GoSam':
            cp(pjoin(self.mgme_dir,'Template','loop_material','OLP_specifics',
                             'GoSam','makevirt'),pjoin(virtual_path,'makevirt'))
            cp(pjoin(self.mgme_dir,'Template','loop_material','OLP_specifics',
                             'GoSam','gosam.rc'),pjoin(virtual_path,'gosam.rc'))
            ln(pjoin(export_path,'Cards','param_card.dat'),virtual_path)
            # Now generate the process
            logger.info('Generating the loop matrix elements with %s...'%OLP)
            virt_generation_log = \
                            open(pjoin(virtual_path,'virt_generation.log'), 'w')
            retcode = subprocess.call(['./makevirt'],cwd=virtual_path, 
                            stdout=virt_generation_log, stderr=virt_generation_log)
            virt_generation_log.close()
            # Check what extension is used for the share libraries on this system
            possible_other_extensions = ['so','dylib']
            shared_lib_ext='so'
            for ext in possible_other_extensions:
                if os.path.isfile(pjoin(virtual_path,'Virtuals','lib',
                                                            'libgolem_olp.'+ext)):
                    shared_lib_ext = ext

            # Now check that everything got correctly generated
            files_to_check = ['olp_module.mod',str(pjoin('lib',
                                                'libgolem_olp.'+shared_lib_ext))]
            if retcode != 0 or any([not os.path.exists(pjoin(virtual_path,
                                       'Virtuals',f)) for f in files_to_check]):
                raise fks_common.FKSProcessError(fail_msg)
            # link the library to the lib folder
            ln(pjoin(virtual_path,'Virtuals','lib','libgolem_olp.'+shared_lib_ext),
                                                       pjoin(export_path,'lib'))
            
        # Specify in make_opts the right library necessitated by the OLP
        make_opts_content=open(pjoin(export_path,'Source','make_opts')).read()
        make_opts=open(pjoin(export_path,'Source','make_opts'),'w')
        if OLP=='GoSam':
            if platform.system().lower()=='darwin':
                # On mac the -rpath is not supported and the path of the dynamic
                # library is automatically wired in the executable
                make_opts_content=make_opts_content.replace('libOLP=',
                                                          'libOLP=-Wl,-lgolem_olp')
            else:
                # On other platforms the option , -rpath= path to libgolem.so is necessary
                # Using a relative path is not ideal because the file libgolem.so is not
                # copied on the worker nodes.
#                make_opts_content=make_opts_content.replace('libOLP=',
#                                      'libOLP=-Wl,-rpath=../$(LIBDIR) -lgolem_olp')
                # Using the absolute path is working in the case where the disk of the 
                # front end machine is mounted on all worker nodes as well.
                make_opts_content=make_opts_content.replace('libOLP=', 
                 'libOLP=-Wl,-rpath='+str(pjoin(export_path,'lib'))+' -lgolem_olp')
            
            
        make_opts.write(make_opts_content)
        make_opts.close()

        # A priori this is generic to all OLP's
        
        # Parse the contract file returned and propagate the process label to
        # the include of the BinothLHA.f file            
        proc_to_label = self.parse_contract_file(
                                            pjoin(virtual_path,'OLE_order.olc'))

        self.write_BinothLHA_inc(process_list,proc_to_label,\
                                              pjoin(export_path,'SubProcesses'))
        
        # Link the contract file to within the SubProcess directory
        ln(pjoin(virtual_path,'OLE_order.olc'),pjoin(export_path,'SubProcesses'))
        
    def write_BinothLHA_inc(self, processes, proc_to_label, SubProcPath):
        """ Write the file Binoth_proc.inc in each SubProcess directory so as 
        to provide the right process_label to use in the OLP call to get the
        loop matrix element evaluation. The proc_to_label is the dictionary of
        the format of the one returned by the function parse_contract_file."""
        
        for proc in processes:
            name = "P%s"%proc.shell_string()
            proc_pdgs=(tuple([leg.get('id') for leg in proc.get('legs') if \
                                                         not leg.get('state')]),
                       tuple([leg.get('id') for leg in proc.get('legs') if \
                                                             leg.get('state')]))                             
            incFile = open(pjoin(SubProcPath, name,'Binoth_proc.inc'),'w')
            try:
                incFile.write(
"""      INTEGER PROC_LABEL
      PARAMETER (PROC_LABEL=%d)"""%(proc_to_label[proc_pdgs]))
            except KeyError:
                raise fks_common.FKSProcessError('Could not found the target'+\
                  ' process %s > %s in '%(str(proc_pdgs[0]),str(proc_pdgs[1]))+\
                          ' the proc_to_label argument in write_BinothLHA_inc.')
            incFile.close()

    def parse_contract_file(self, contract_file_path):
        """ Parses the BLHA contract file, make sure all parameters could be 
        understood by the OLP and return a mapping of the processes (characterized
        by the pdg's of the initial and final state particles) to their process
        label. The format of the mapping is {((in_pdgs),(out_pdgs)):proc_label}.
        """
        
        proc_def_to_label = {}
        
        if not os.path.exists(contract_file_path):
            raise fks_common.FKSProcessError('Could not find the contract file'+\
                                 ' OLE_order.olc in %s.'%str(contract_file_path))

        comment_re=re.compile(r"^\s*#")
        proc_def_re=re.compile(
            r"^(?P<in_pdgs>(\s*-?\d+\s*)+)->(?P<out_pdgs>(\s*-?\d+\s*)+)\|"+
            r"\s*(?P<proc_class>\d+)\s*(?P<proc_label>\d+)\s*$")
        line_OK_re=re.compile(r"^.*\|\s*OK")
        for line in open(contract_file_path):
            # Ignore comments
            if not comment_re.match(line) is None:
                continue
            # Check if it is a proc definition line
            proc_def = proc_def_re.match(line)
            if not proc_def is None:
                if int(proc_def.group('proc_class'))!=1:
                    raise fks_common.FKSProcessError(
'aMCatNLO can only handle loop processes generated by the OLP which have only '+\
' process class attribute. Found %s instead in: \n%s'\
                                           %(proc_def.group('proc_class'),line))
                in_pdgs=tuple([int(in_pdg) for in_pdg in \
                                             proc_def.group('in_pdgs').split()])
                out_pdgs=tuple([int(out_pdg) for out_pdg in \
                                            proc_def.group('out_pdgs').split()])
                proc_def_to_label[(in_pdgs,out_pdgs)]=\
                                               int(proc_def.group('proc_label'))
                continue
            # For the other types of line, just make sure they end with | OK
            if line_OK_re.match(line) is None:
                raise fks_common.FKSProcessError(
                      'The OLP could not process the following line: \n%s'%line)
        
        return proc_def_to_label
            
                                
    @staticmethod
    def get_virtual_evaluated_flavor_pdgs(matrix_element):
        """Return the physical Born rows (signed PDGs) for which this P
        directory evaluates its virtual.

        MadLoop only keeps its filters, and so writes the HelFilter.dat that
        BinothLHA reads for the MC over helicities, when these are a single
        row of the virtual (see
        LoopProcessExporterFortranSA.get_virtual_filter_flavor).  The rows
        are read without resolving the virtual ones, since that can trim the
        loop matrix element before it is exported.
        """
        return [info['flavor_class']['born_pdgs'] for info in
                matrix_element.get_fks_info_list(resolve_virtual=False)
                if 'flavor_class' in info]


    def write_bornmatrix(self, writer, matrix_element, fortran_model):
        """Write born_matrix.f in the MadLoop V* directory. check_sudakov.f in
        the P* directory above it includes the nsqso_born.inc written next to
        born_matrix.f, so copy that file one level up."""

        calls = super(ProcessExporterFortranFKS, self).write_bornmatrix(
                                         writer, matrix_element, fortran_model)
        nsqso_born = pjoin(os.path.dirname(os.path.abspath(writer.name)),
                           'nsqso_born.inc')
        if os.path.exists(nsqso_born):
            files.cp(nsqso_born, pjoin(os.path.dirname(nsqso_born),
                                       os.path.pardir))
        return calls

    def write_madloop_resources(self, dir_name):
        """MadLoop5_resources of the P directory dir_name in an mg7 output,
        which has no V directory: MadLoopParams.dat, a link to the output's
        SubProcesses/MadLoopParams.dat as generate_virt_directory makes it,
        and later the filter files that the C++ virtual writes at its first
        calls (virtual_madmatrix.f)"""
        dirpath = os.path.join(dir_name, 'MadLoop5_resources')
        os.mkdir(dirpath)
        os.symlink(pjoin(os.path.pardir, os.path.pardir, 'MadLoopParams.dat'),
                   pjoin(dirpath, 'MadLoopParams.dat'))

    def generate_virt_directory(self, loop_matrix_element, fortran_model, dir_name):
        """writes the V**** directory inside the P**** directories specified in
        dir_name"""

        cwd = os.getcwd()

        matrix_element = loop_matrix_element

        # Create the MadLoop5_resources directory if not already existing
        dirpath = os.path.join(dir_name, 'MadLoop5_resources')
        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        # Create the directory PN_xx_xxxxx in the specified path
        name = "V%s" % matrix_element.get('processes')[0].shell_string()
        dirpath = os.path.join(dir_name, name)

        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0

        logger.info('Creating files in directory %s' % name)

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        calls=self.write_loop_matrix_element_v4(None,matrix_element,fortran_model)
        # The born matrix element, if needed
        filename = 'born_matrix.f'
        calls = self.write_bornmatrix(
            writers.FortranWriter(filename),
            matrix_element,
            fortran_model)

        filename = 'nexternal.inc'
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = 'pmass.inc'
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = 'ngraphs.inc'
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           len(matrix_element.get_all_amplitudes()))

        filename = "loop_matrix.ps"
        plot = draw.MultiEpsDiagramDrawer(base_objects.DiagramList(
              matrix_element.get('base_amplitude').get('loop_diagrams')),
              filename,
              model=matrix_element.get('processes')[0].get('model'),
              amplitude='')
        logger.info("Drawing loop Feynman diagrams for " + \
            matrix_element.get('processes')[0].nice_string(print_weighted=False))
        plot.draw()

        filename = "born_matrix.ps"
        plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
            get('born_diagrams'),filename,model=matrix_element.get('processes')[0].\
                                                      get('model'),amplitude='')
        logger.info("Generating born Feynman diagrams for " + \
            matrix_element.get('processes')[0].nice_string(print_weighted=False))
        plot.draw()

        # We also need to write the overall maximum quantities for this group
        # of processes in 'global_specs.inc'. In aMCatNLO, there is always
        # only one process, so this is trivial
        self.write_global_specs(matrix_element, output_path=pjoin(dirpath,'global_specs.inc'))
        open('unique_id.inc','w').write(
"""      integer UNIQUE_ID
      parameter(UNIQUE_ID=1)""")

        linkfiles = ['coupl.inc', 'mp_coupl.inc', 'mp_coupl_same_name.inc',
                     'cts_mprec.h', 'cts_mpc.h', 'MadLoopParamReader.f',
                     'MadLoopCommons.f','MadLoopParams.inc']

        # We should move to MadLoop5_resources directory from the SubProcesses
        ln(pjoin(os.path.pardir,os.path.pardir,'MadLoopParams.dat'),
                                              pjoin('..','MadLoop5_resources'))

        for file in linkfiles:
            ln('../../%s' % file)

        os.system("ln -s ../../makefile_loop makefile")

        linkfiles = ['mpmodule.mod']

        for file in linkfiles:
            ln('../../../lib/%s' % file)

        linkfiles = ['coef_specs.inc']

        for file in linkfiles:        
            ln('../../../Source/DHELAS/%s' % file)

        # Return to original PWD
        os.chdir(cwd)

        if not calls:
            calls = 0
        return calls


    #===============================================================================
    # write_lh_order
    #===============================================================================
    #test written
    def write_lh_order(self, filename, process_list, OLP='MadLoop'):
        """Creates the OLE_order.lh file. This function should be edited according
        to the OLP which is used. For now it is generic."""
        
        
        if len(process_list)==0:
            raise fks_common.FKSProcessError('No matrix elements provided to '+\
                                                 'the function write_lh_order.')
            return
        
        # We assume the orders to be common to all Subprocesses
        
        orders = process_list[0].get('orders') 
        if not orders:
            orders = {o : v / 2 for (o, v) in process_list[0].get('squared_orders').items()}
        if 'QED' in list(orders.keys()) and 'QCD' in list(orders.keys()):
            QED=orders['QED']
            QCD=orders['QCD']
        elif 'QED' in list(orders.keys()):
            QED=orders['QED']
            QCD=0
        elif 'QCD' in list(orders.keys()):
            QED=0
            QCD=orders['QCD']
        else:
            QED, QCD = fks_common.get_qed_qcd_orders_from_weighted(\
                    len(process_list[0].get('legs')),
                    process_list[0].get('model').get('order_hierarchy'),
                    orders['WEIGHTED'])

        replace_dict = {}
        replace_dict['mesq'] = 'CHaveraged'
        replace_dict['corr'] = ' '.join(process_list[0].\
                                                  get('perturbation_couplings'))
        replace_dict['irreg'] = 'CDR'
        replace_dict['aspow'] = QCD
        replace_dict['aepow'] = QED
        replace_dict['modelfile'] = './param_card.dat'
        replace_dict['params'] = 'alpha_s'
        proc_lines=[]
        for proc in process_list:
            proc_lines.append('%s -> %s' % \
                    (' '.join(str(l['id']) for l in proc['legs'] if not l['state']),
                     ' '.join(str(l['id']) for l in proc['legs'] if l['state'])))
        replace_dict['pdgs'] = '\n'.join(proc_lines)
        replace_dict['symfin'] = 'Yes'
        content = \
"#OLE_order written by MadGraph7\n\
\n\
MatrixElementSquareType %(mesq)s\n\
CorrectionType          %(corr)s\n\
IRregularisation        %(irreg)s\n\
AlphasPower             %(aspow)d\n\
AlphaPower              %(aepow)d\n\
NJetSymmetrizeFinal     %(symfin)s\n\
ModelFile               %(modelfile)s\n\
Parameters              %(params)s\n\
\n\
# process\n\
%(pdgs)s\n\
" % replace_dict 
        
        file = open(filename, 'w')
        file.write(content)
        file.close
        return


    #===============================================================================
    # write_born_fks
    #===============================================================================
    # test written
    def write_born_fks(self, writer, fksborn, fortran_model):
        """Export a matrix element to a born.f file in MadFKS format"""

        matrix_element = fksborn.born_me
        
        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
            
        # Add information relevant for FxFx matching:
        # Maximum QCD power in all the contributions
        max_qcd_order = 0
        for diag in matrix_element.get('diagrams'):
            orders = diag.calculate_orders()
            if 'QCD' in orders:
                max_qcd_order = max(max_qcd_order,orders['QCD'])  
        max_n_light_final_partons = max(len([1 for id in proc.get_final_ids() 
        if proc.get('model').get_particle(id).get('mass')=='ZERO' and
               proc.get('model').get_particle(id).get('color')>1])
                                    for proc in matrix_element.get('processes'))
        # Maximum number of final state light jets to be matched
        misc.sprint(self.proc_characteristic['max_n_matched_jets'], max_qcd_order,max_n_light_final_partons)
        self.proc_characteristic['max_n_matched_jets'] = max(
                               self.proc_characteristic['max_n_matched_jets'],
                                   min(max_qcd_order,max_n_light_final_partons))    
            
            
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False
    
        replace_dict = {}
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines
        
    
        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb
    
        # Extract helicity lines
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines
    
        # Extract IC line
        ic_line = self.get_ic_line(matrix_element)
        replace_dict['ic_line'] = ic_line
    
        # Extract overall denominator
        # Averaging initial state color, spin, and identical FS particles
        #den_factor_line = get_den_factor_line(matrix_element)
    
        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs'] = ngraphs
    
        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs
    
        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor
    
        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': ''}
    
        # Extract helas calls
        helas_calls = fortran_model.get_matrix_element_calls(\
                    matrix_element)
        replace_dict['helas_calls'] = "\n".join(helas_calls)
    
        # Extract amp2 lines
        amp2_lines = self.get_amp2_lines(matrix_element)
        replace_dict['amp2_lines'] = '\n'.join(amp2_lines)
    
        # Extract JAMP lines
        jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element)
        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = nb_tmp_jamp


        # Set the size of Wavefunction
        if not self.model or any([p.get('spin') in [4,5] for p in self.model.get('particles') if p]):
            replace_dict['wavefunctionsize'] = 20
        else:
            replace_dict['wavefunctionsize'] = 8

        # Extract glu_ij_lines
        ij_lines = self.get_ij_lines(fksborn, resolve_virtual=False)
        replace_dict['ij_lines'] = '\n'.join(ij_lines)

        # Extract den_factor_lines
        den_factor_lines = self.get_den_factor_lines(
            fksborn, resolve_virtual=False)
        replace_dict['den_factor_lines'] = '\n'.join(den_factor_lines)

        # Extract the number of FKS process
        replace_dict['nconfs'] = max(len(fksborn.get_fks_info_list()),1)

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/born_fks.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
        logger.warning('This function should not be called')
    
        return len([call for call in helas_calls if call.find('#') != 0]), ncolor


    def write_born_hel(self, writer, fksborn, fortran_model):
        """Export a matrix element to a born_hel.f file in MadFKS format"""

        matrix_element = fksborn.born_me
        
        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False
    
        replace_dict = {}
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines
        
    
        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb
    
        # Extract helicity lines
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines
    
        # Extract IC line
        ic_line = self.get_ic_line(matrix_element)
        replace_dict['ic_line'] = ic_line
    
        # Extract overall denominator
        # Averaging initial state color, spin, and identical FS particles
        #den_factor_line = get_den_factor_line(matrix_element)
    
        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs'] = ngraphs
    
        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs
    
        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor
    
        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': ''}
   
        # Extract amp2 lines
        amp2_lines = self.get_amp2_lines(matrix_element)
        replace_dict['amp2_lines'] = '\n'.join(amp2_lines)
    
        # Extract JAMP lines
        jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element)
        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = nb_tmp_jamp

        # Extract den_factor_lines
        den_factor_lines = self.get_den_factor_lines(
            fksborn, resolve_virtual=False)
        replace_dict['den_factor_lines'] = '\n'.join(den_factor_lines)
        misc.sprint(replace_dict['den_factor_lines'])
        replace_dict['den_factor_lines'] = ''

        # Extract the number of FKS process
        replace_dict['nconfs'] = len(fksborn.get_fks_info_list(
            resolve_virtual=False))

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/born_fks_hel.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
    
        return


    #===============================================================================
    # write_born_sf_fks
    #===============================================================================
    #test written
    def write_sborn_sf(self, writer, me, nsqorders, fortran_model):
        """Creates the sborn_sf.f file, containing the calls to the different 
        color linked borns"""
        
        replace_dict = {}
        color_links = me.color_links
        nlinks = len(color_links)

        replace_dict['nsqorders'] = nsqorders
        replace_dict['iflines_col'] = ''
        replace_dict['iflines_col_nocheck'] = ''
         
        for i, c_link in enumerate(color_links):
            ilink = i+1
            iff = {True : 'if', False : 'elseif'}[i==0]
            m, n = c_link['link']
            if m != n:
                replace_dict['iflines_col'] += \
                "c link partons %(m)d and %(n)d \n\
                    %(iff)s ((m.eq.%(m)d .and. n.eq.%(n)d).or.(m.eq.%(n)d .and. n.eq.%(m)d)) then \n\
                    call sb_sf_%(ilink)3.3d(p_born,wgt_col,ret_amp_split_cnt,loc_saveamp)\n" \
                    % {'m':m, 'n': n, 'iff': iff, 'ilink': ilink}
                replace_dict['iflines_col_nocheck'] += \
                "c link partons %(m)d and %(n)d \n\
                    %(iff)s ((m.eq.%(m)d .and. n.eq.%(n)d).or.(m.eq.%(n)d .and. n.eq.%(m)d)) then \n\
                    call sb_sf_nocheck_%(ilink)3.3d(p_born,wgt_col,ret_amp_split_cnt,loc_saveamp)\n" \
                    % {'m':m, 'n': n, 'iff': iff, 'ilink': ilink}
            else:
                replace_dict['iflines_col'] += \
                "c link partons %(m)d and %(n)d \n\
                    %(iff)s (m.eq.%(m)d .and. n.eq.%(n)d) then \n\
                    call sb_sf_%(ilink)3.3d(p_born,wgt_col,ret_amp_split_cnt,loc_saveamp)\n" \
                    % {'m':m, 'n': n, 'iff': iff, 'ilink': ilink}
                replace_dict['iflines_col_nocheck'] += \
                "c link partons %(m)d and %(n)d \n\
                    %(iff)s (m.eq.%(m)d .and. n.eq.%(n)d) then \n\
                    call sb_sf_nocheck_%(ilink)3.3d(p_born,wgt_col,ret_amp_split_cnt,loc_saveamp)\n" \
                    % {'m':m, 'n': n, 'iff': iff, 'ilink': ilink}

        
        if replace_dict['iflines_col']:
            replace_dict['iflines_col'] += 'endif\n'
            replace_dict['iflines_col_nocheck'] += 'endif\n'
        else:
            # this is when no color links are there
            replace_dict['iflines_col'] += 'write(*,*) \'Error in sborn_sf, no color links\'\nstop\n'
            replace_dict['iflines_col_nocheck'] += 'write(*,*) \'Error in sborn_sf, no color links\'\nstop\n'

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/sborn_sf_fks.inc')).read()
        file = file % replace_dict
        writer.writelines(file)

    
    def get_born_color_link_dict(self, matrix_element):
        """The replace_dict entries of the born.f template carrying the
        colour-linked Borns (born_color_links_in_born): the number of links
        and the DATA lines of all the colour matrices, the Born one (index 0)
        and one per colour link (index 1..nlinks, the order of
        matrix_element.color_links, i.e. of sborn_sf and born_links.dat),
        all in the Born colour basis."""
        born_me = matrix_element.born_me
        col_basis = born_me.get('color_basis')
        ncolor = max(1, len(col_basis))

        # the Born colour matrix
        if born_me.get('color_matrix'):
            cm = born_me.get('color_matrix').col_matrix_fixed_Nc
            born = {}
            for i in range(ncolor):
                for j in range(ncolor):
                    val, imag = cm[(i, j)]
                    born[(i, j)] = (fractions.Fraction(0), fractions.Fraction(val)) \
                                   if imag else (fractions.Fraction(val), fractions.Fraction(0))
        else:
            born = {(0, 0): (fractions.Fraction(1), fractions.Fraction(0))}
        matrices = [born]

        # the colour links, found exactly as FKSHelasProcess.set_color_links
        if len(col_basis):
            legs = born_me.get('base_amplitude').get('process').get('legs')
            model = born_me.get('base_amplitude').get('process').get('model')
            links_info = fks_common.find_color_links(
                fks_common.to_fks_legs(legs, model), symm=True,
                pert=matrix_element.perturbation)
            link_mats = fks_common.born_basis_link_matrices(col_basis,
                                                            links_info)
            if [l['link'] for l in link_mats] != \
               [l['link'] for l in matrix_element.color_links]:
                raise MadGraph5Error('colour links in the Born basis do not '
                                     'match the ones of the matrix element')
            matrices += [l['matrix'] for l in link_mats]
        else:
            # colourless Born: only charge links, which sborn_sf builds from
            # the charges and the Born, never from a colour matrix
            matrices += [{} for l in matrix_element.color_links]

        lines = self.get_color_link_data_lines(matrices, ncolor)
        out = {'nlinks': len(matrices) - 1,
               'color_link_data_lines': '\n'.join(lines)}
        out.update(self.get_born_coupling_check_dict(born_me))
        return out

    @staticmethod
    def get_born_coupling_check_dict(born_me):
        """The replace_dict entries with which the Born of born.f records
        the couplings its amplitudes are computed with, and compares them
        before reusing cached amplitudes (see set_ren_scale). If a coupling
        is not a plain Fortran name the check is switched off
        (born_checks_amps false) and the cached amplitudes are discarded
        as before.

        When only the strong coupling changed (set_alphaS, e.g. the Born
        of the MC counterterm at the coupling of the real emission), the
        Born rescales its cached amplitudes instead of recomputing them
        ('gscale', BORN_GSCALE): each amplitude by (G'/G)**n, n its QCD
        order, so that every split order gets its own power. It does so
        only if every coupling it uses changed by (G'/G)**n, n the QCD
        order of its interaction, which SBORN checks at run time with
        the coup_gscale_lines."""
        out = ProcessExporterFortranFKS.get_born_gscale_data(born_me)
        names = []
        for c in born_me.get_used_couplings(output="set"):
            names.extend(c if isinstance(c, (list, tuple)) else [c])
        if not names or not all(isinstance(c, str) and
                re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', c) for c in names):
            out.update({'ncoup_check': 1, 'coup_check_lines': '',
                        'coup_record_lines': '', 'coup_gscale_lines': '',
                        'born_checks_amps': '.FALSE.',
                        'born_gscale': '.FALSE.'})
            return out
        names = sorted(set(names))
        check = ['         if (saved_coup(%d).ne.%s) coup_changed=.true.'
                 % (i + 1, c) for i, c in enumerate(names)]
        record = ['         saved_coup(%d)=%s' % (i + 1, c)
                  for i, c in enumerate(names)]

        # the QCD order of each coupling, from the interactions using it
        coup_qcd = {}
        gscale = True
        for wa in born_me.get_all_wavefunctions() + \
                  born_me.get_all_amplitudes():
            if wa.get('interaction_id') in [0, -1]:
                continue
            nqcd = wa.get('orders').get('QCD', 0)
            for c in wa.get('coupling'):
                if not isinstance(c, str):
                    gscale = False
                    continue
                c = c[1:] if c.startswith('-') else c
                if coup_qcd.setdefault(c, nqcd) != nqcd:
                    gscale = False
        if any(c not in coup_qcd for c in names):
            gscale = False
        gscale_lines = ['            if (abs(%s-saved_coup(%d)*rpow(%d)).gt.'
                        'gscale_tol*abs(%s)) gscaled=.false.'
                        % (c, i + 1, coup_qcd.get(c, 0), c)
                        for i, c in enumerate(names)]
        out['maxqcdpow'] = max([out['maxqcdpow']] + list(coup_qcd.values()))
        out.update({'ncoup_check': len(names),
                    'coup_check_lines': '\n'.join(check),
                    'coup_record_lines': '\n'.join(record),
                    'coup_gscale_lines': '\n'.join(gscale_lines),
                    'born_checks_amps': '.TRUE.',
                    'born_gscale': '.TRUE.' if gscale and out['amp_qcd_ok']
                                   else '.FALSE.'})
        return out

    @staticmethod
    def get_born_gscale_data(born_me):
        """The powers of the strong coupling with which BORN_GSCALE
        rescales what the Born keeps from its last evaluation: AMPQCD for
        each amplitude (its QCD order), AMPSOQCD for each amplitude split
        order (the JAMPs and JAMP2) and SQSOQCD for each squared split
        order (the result and the colour density RHO). With several split
        orders these powers differ (e.g. QCD^2=4, QCD^2=2 QED^2=2 and
        QED^2=4 for u u~ > t t~). The result, RHO and JAMP2 are rescaled
        directly only if each split order has a single QCD power
        (gscale_fast); otherwise only the amplitudes are, and SBORN redoes
        the colour sums from them."""
        ngraphs = born_me.get_number_of_amplitudes()
        amp_qcd = {}
        for diag in born_me.get('diagrams'):
            nqcd = diag.calculate_orders().get('QCD', 0)
            for amp in diag.get('amplitudes'):
                amp_qcd[amp.get('number')] = nqcd
        amp_qcd_ok = sorted(amp_qcd) == list(range(1, ngraphs + 1))

        squared_orders, amp_orders = born_me.get_split_orders_mapping()
        ampso_qcd = []
        for orders, numbers in amp_orders:
            powers = set(amp_qcd.get(n) for n in numbers)
            ampso_qcd.append(powers.pop() if len(powers) == 1 else None)
        sqso_qcd = [set() for _ in squared_orders]
        for (orders1, _), q1 in zip(amp_orders, ampso_qcd):
            for (orders2, _), q2 in zip(amp_orders, ampso_qcd):
                k = squared_orders.index(
                    tuple(o1 + o2 for o1, o2 in zip(orders1, orders2)))
                sqso_qcd[k].add(None if None in (q1, q2) else q1 + q2)
        fast = amp_qcd_ok and None not in ampso_qcd and \
               all(len(s) == 1 and None not in s for s in sqso_qcd)
        ampso_qcd = [q if q is not None else 0 for q in ampso_qcd]
        sqso_qcd = [max(s) if fast else 0 for s in sqso_qcd]
        amps = [amp_qcd.get(n, 0) for n in range(1, ngraphs + 1)]

        def data_lines(name, values, n=64):
            lines = []
            for start in range(0, len(values), n):
                chunk = values[start:start + n]
                lines.append('      DATA (%s(I),I=%d,%d) /%s/' % (
                    name, start + 1, start + len(chunk),
                    ','.join('%d' % v for v in chunk)))
            return lines

        lines = data_lines('AMPQCD', amps) + \
                data_lines('AMPSOQCD', ampso_qcd) + \
                data_lines('SQSOQCD', sqso_qcd) + \
                ['      DATA GSCALE_FAST /%s/' % ('.TRUE.' if fast
                                                 else '.FALSE.')]
        return {'gscale_data_lines': '\n'.join(lines),
                'maxqcdpow': max([1, max(sqso_qcd or [0])] +
                                 [2 * q for q in amps + ampso_qcd]),
                'amp_qcd_ok': amp_qcd_ok}

    @staticmethod
    def get_color_link_data_lines(matrices, ncolor, n=64):
        """DATA lines for CF(NCOLOR*(NCOLOR+1)/2, 0:NLINKS) and
        DENOM(0:NLINKS): for each (real, symmetric) matrix the upper
        triangle, row by row, off-diagonal entries doubled, as integers over
        the common denominator of the matrix."""
        lines = []
        for ilink, mat in enumerate(matrices):
            den = 1
            for (i, j), (re, im) in mat.items():
                if im != 0:
                    raise MadGraph5Error('complex colour matrix %d' % ilink)
                if mat.get((j, i), (0, 0)) != (re, im):
                    raise MadGraph5Error('non-symmetric colour matrix %d'
                                         % ilink)
                den = den * fractions.Fraction(re).denominator // \
                      math.gcd(den, fractions.Fraction(re).denominator)
            vals = []
            for i in range(ncolor):
                for j in range(i, ncolor):
                    num = fractions.Fraction(mat.get((i, j), (0, 0))[0]) * den
                    assert num.denominator == 1
                    vals.append(int(num) * (1 if i == j else 2))
            lines.append('DATA DENOM(%d)/%d/' % (ilink, den))
            for start in range(0, len(vals), n):
                chunk = vals[start:start + n]
                lines.append('DATA (CF(I,%d),I=%d,%d) /%s/' % (
                    ilink, start + 1, start + len(chunk),
                    ','.join('%d' % v for v in chunk)))
        return lines

    def get_sudakov_imag_power(self, base_me, sudakov_me):
        """return the exponent of I to account for the Z -> Chi replacement.
        Since the result is base * conj(sudakov), the exponent is the difference
        between the number of Chi's in base_me and in sudakov_me
        """
        base_ids = [leg['id'] for leg in base_me['processes'][0]['legs']]
        other_ids = [leg['id'] for leg in sudakov_me['processes'][0]['legs']]
        return base_ids.count(250) - other_ids.count(250)



    def get_chargeprod(self, charge_list, ninitial, n, m):
        """return the product of charges (as a string) of particles m and n.
        Special sign conventions may be needed for initial/final state particles
        """
        return charge_list[n - 1] * charge_list[m - 1]


    def write_sudakov_wrapper(self, writer, matrix_element, has_lo, fortran_model):
        """Write the wrapper for the sudakov matrix elements.
        has_lo is a dictionary with keys i=1,2, which tells if LO_i exists
        """

        born_me = matrix_element.born_me
        sudakov_list = matrix_element.sudakov_matrix_elements

        # need to know the number of splitorders at the born
        squared_orders, amp_orders = born_me.get_split_orders_mapping()
        amp_split_size_born =  len(squared_orders)

        # classify the different kind of matrix-elements
        goldstone_mes = [sud for sud in sudakov_list if sud['type'] == 'goldstone']
        non_goldstone_mes = [sud for sud in sudakov_list if sud['type'] != 'goldstone']

        replace_dict = {}

        # number of matrix elements
        replace_dict['ngoldstone_me'] = max(len(goldstone_mes),1)
        # identical particle factors
        if goldstone_mes:
            replace_dict['sdk_ident_goldstone'] = ",".join(
                    [str(me['matrix_element']['identical_particle_factor']) for me in goldstone_mes])
        else:
            replace_dict['sdk_ident_goldstone'] = "0"

        den_factor_lines = self.get_den_factor_lines(
            matrix_element, resolve_virtual=False)
        replace_dict['den_factor_lines'] = '\n'.join(den_factor_lines)
        replace_dict['bornspincol'] = born_me.get_denominator_factor() / born_me['identical_particle_factor']

        helicity_lines = self.get_helicity_lines(born_me)
        replace_dict['helicity_lines'] = helicity_lines

        # Extract ncomb
        ncomb = born_me.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb

        ifsign_dict = {True: 1, False: -1}
        replace_dict['iflist'] = "iflist = (/%s/)" % ','.join([str(ifsign_dict[leg['state']]) for leg in born_me['processes'][0]['legs']])

        calls_to_me = ""

        # the calls to the goldstone matrix elements (for longitudinal polarisations and the born
        for i, me in enumerate(goldstone_mes+[{'matrix_element': born_me}]):
            # skip everything if there are no sudakovs
            if not matrix_element.ewsudakov:
                continue


            if i==len(goldstone_mes):
                # the last one (or only one if no MEs with goldstones exists), will use the born
                if goldstone_mes:
                    calls_to_me += "else\n"
                calls_to_me += "call sborn_onehel(p,nhel(1,ihel),ihel,ans_summed,ret_saveamp)\n"
                calls_to_me += "comp_idfac = 1d0\n"
                par_ren = "par_ren_sborn_onehel"
                i = -1 # so that i+1 is 0
            else:
                # these will use the ME's with goldstones
                if i==0:
                    # the first one
                    calls_to_me += "if"
                else:
                    calls_to_me += "else if"

                conditions = ["nhel(%d,ihel).eq.0" % (leg['number']) for leg in me['legs']]
                calls_to_me += " (%s) then\n" % ".and.".join(conditions)
                calls_to_me += "call EWSDK_GOLD_ME_%d(p,nhel(1,ihel),ans_summed)\n" % (i + 1)
                calls_to_me += "comp_idfac = compensate_identical_factor(%d)\n" % (i + 1)
                par_ren = "par_ren_EWSDK_GOLD_ME_%d" % (i + 1)

            # the PDG codes of base_amp, also for GET_QCD_LO2 without a LO1
            calls_to_me += "pdglist = (/%s/)\n" % ','.join([str(leg['id']) for leg in me['matrix_element']['processes'][0]['legs']])

            # here the calls to all contributions where the particles of base_amp are not changed
            # these are corrections on top of the LO1
            if has_lo[1]:
                calls_to_me += "C the LSC term (diagonal)\n" 
                calls_to_me += "AMP_SPLIT_EWSUD_LSC(:) = AMP_SPLIT_EWSUD_LSC(:)+AMP_SPLIT_EWSUD(:)*get_lsc_diag(pdglist,nhel(1,ihel),iflist,invariants)*comp_idfac\n"
                calls_to_me += "C the SSC term (neutral/diagonal)\n" 
                calls_to_me += "AMP_SPLIT_EWSUD_SSC(:) = AMP_SPLIT_EWSUD_SSC(:)+AMP_SPLIT_EWSUD(:)*get_ssc_n_diag(pdglist,nhel(1,ihel),iflist,invariants)*comp_idfac\n"
                calls_to_me += "C the C term (diagonal)\n" 
                calls_to_me += "AMP_SPLIT_EWSUD_XXC(:) = AMP_SPLIT_EWSUD_XXC(:)+AMP_SPLIT_EWSUD(:)*get_xxc_diag(pdglist,nhel(1,ihel),iflist,invariants)*comp_idfac\n"

            # terms of QCD origin on top of LO2, if it exists
            if has_lo[2]:
                calls_to_me += "C the terms stemming from QCD corrections on top of the LO2\n" 
#                calls_to_me += "AMP_SPLIT_EWSUD_QCD(:) = AMP_SPLIT_EWSUD_QCD(:)+AMP_SPLIT_EWSUD_LO2(:)*get_qcd_lo2(pdglist,nhel(1,ihel),iflist,invariants)*comp_idfac\n"
                calls_to_me += "DO IAMP = 1, AMP_SPLIT_SIZE\n"
                calls_to_me += "  AMP_SPLIT_EWSUD_QCD(IAMP) = AMP_SPLIT_EWSUD_QCD(IAMP)+AMP_SPLIT_EWSUD_LO2(IAMP)*GET_QCD_LO2(PDGLIST,NHEL(1,IHEL),IFLIST,INVARIANTS,IAMP)*COMP_IDFAC\n"
                calls_to_me += "ENDDO\n"

            # the parameter renormalisation needs to be written in any case, and it will check internally
            # what parameters to take into account base on ewsudakov_haslo.inc
            calls_to_me += "C the parameter renormalisation\n"
            calls_to_me += "call %s(P,nhel(1,ihel),ihel,invariants)\n" % par_ren
            calls_to_me += "AMP_SPLIT_EWSUD_PAR(:) = AMP_SPLIT_EWSUD_PAR(:)+AMP_SPLIT_EWSUD(:)*comp_idfac\n"

            # now the call to the LSC and C non-diagonal, if LO1 exists
            if not has_lo[1]: 
                continue

            # the non-diagonal LSC/C (cew) and SSC (iz1, iz2, ipm2) terms of
            # the auxiliary amplitudes built on this base amplitude
            for kind, comment in (('cew', 'LSC and C non diag'),
                                  ('iz1', 'SSC non diag #1'),
                                  ('iz2', 'SSC non diag #2'),
                                  ('ipm2', 'the SSC terms (charged)')):
                mes_kind = [me for me in non_goldstone_mes
                            if me['type'] == kind and me['base_amp'] == i+1]
                if mes_kind:
                    calls_to_me += "C %s\n" % comment
                for mesc in mes_kind:
                    idx = non_goldstone_mes.index(mesc)
                    calls_to_me += "call EWSDK_ME_%d(p,nhel(1,ihel),ans_summed)\n" % (idx + 1)
                    calls_to_me += "pdglist_oth = (/%s/)\n" % ','.join([str(leg['id']) for leg in mesc['matrix_element']['processes'][0]['legs']])
                    for term, expression in sudakov_term_expressions(mesc, 'nhel(1,ihel)'):
                        calls_to_me += "AMP_SPLIT_EWSUD_%s(:) = AMP_SPLIT_EWSUD_%s(:)+AMP_SPLIT_EWSUD(:)*%s*comp_idfac\n" % \
                                       (term, term, expression)

        if goldstone_mes:
            calls_to_me += "endif\n"
            
        replace_dict['calls_to_me'] = calls_to_me
        replace_dict['process_declarations'] = '\n'.join(
            declaration for name, declaration in (
                ('pdglist', 'integer pdglist(nexternal-1)'),
                ('pdglist_oth', 'integer pdglist_oth(nexternal-1)'),
                ('comp_idfac', 'double precision comp_idfac'))
            if re.search(r'\b%s\b' % name, calls_to_me, re.IGNORECASE))

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/ewsudakov_wrapper.inc')).read()
        file = file % replace_dict

        # Write the file
        writer.writelines(file)

        return


    def write_sudakov_wrapper_madmatrix(self, writer, matrix_element):
        """Write the ewsudakov_wrapper.f of an mg7 output: the description of
        the Sudakov amplitudes, for the routine that takes them from the
        MadMatrix library of the Born (ewsudakov_madmatrix.f)."""
        from madmatrix import nlo_ewsudakov
        process = matrix_element.born_me['processes'][0]
        bases, partners = nlo_ewsudakov.amplitudes(matrix_element)
        nlegs = len(process['legs'])
        name = born_dir_name(process)

        def data(array, rows):
            """A DATA statement for each column of a table"""
            return '\n'.join('data (%s(i,%d),i=1,%d) /%s/' % (
                array, column, len(row), ','.join(map(str, row)))
                for column, row in enumerate(rows, 1))

        template = open(os.path.join(
            _file_path, 'iolibs/template_files/ewsudakov_wrapper_madmatrix.inc')).read()
        writer.writelines(template % {
            'provider': self.born_support_registry[name]['provider'],
            'nbases': len(bases), 'npartners': len(partners),
            # an array has at least one column
            'partner_columns': max(1, len(partners)),
            'iflist': ','.join('1' if leg['state'] else '-1' for leg in process['legs']),
            'base_ids': data('base_ids', [
                [leg['id'] for leg in base['matrix_element']['processes'][0]['legs']]
                for base in bases]),
            'base_legs': data('base_legs', [
                [int(leg in base['legs']) for leg in range(1, nlegs + 1)] for base in bases]),
            'partners': data('partners', [
                [nlo_ewsudakov.PARTNER_TYPES.index(partner['type']) + 1, partner['base'] + 1] +
                [value for leg in zip(partner['legs'], *partner['pdgs']) for value in leg] +
                [0] * (6 - 3 * len(partner['legs']))
                for partner in partners] or [[0] * 8]),
            'gmu_scheme': '.true.' if sudakov_gmu_scheme(process['model']) else '.false.'})


    def check_sudakov_beams(self, matrix_element):
        """Stop the export of EW Sudakov corrections for a massive beam.

        The Sudakov charges and the initial-state momentum reshuffling assume
        massless incoming particles, so neither the scalar nor the density
        kernel may run with a W, Z, top or other massive beam.
        """
        for process in matrix_element.born_me['processes']:
            model = process['model']
            for leg in process['legs']:
                if (not leg['state'] and
                        model.get_particle(leg['id'])['mass'].lower() != 'zero'):
                    raise MadGraph5Error('EW Sudakov corrections require massless '
                                         'beams: %s' % process.base_string())

    #===============================================================================
    # write_density_matrix_wrapper
    #===============================================================================
    def write_density_matrix_wrapper(self, writer, matrix_element, fortran_model,
                                     color_matrices=None):
        """Write density_matrix_wrapper.f for the spin-correlated EW Sudakov.

        It holds the kernel of export_ewsud_density: the complex Born and
        linear Sudakov interference matrices of the resonance helicities,
        summed over spectator helicities and colours. color_matrices holds
        the colour matrices already computed for the Sudakov interferences.
        """
        DensityExporter(self, matrix_element, fortran_model,
                        color_matrices).write(writer)


    #===============================================================================
    # write_sudakov_goldstone_me
    #===============================================================================
    def write_numder_me(self, writer, ime, fortran_model):
        """Create the file where the derivative of the ime-th sudakov matrix element 
        (or of the Born, if ime=None) is computed
        """

        replace_dict = {}
        
        if ime != None:
            replace_dict['mename'] = 'EWSDK_GOLD_ME_%d' % (ime + 1)
            replace_dict['hell'] = ''
            replace_dict['saved_amplitude_declarations'] = ''
            replace_dict['saved_amplitude_argument'] = ''
        else:
            replace_dict['mename'] = 'SBORN_ONEHEL'
            replace_dict['hell'] = 'hell,'
            replace_dict['saved_amplitude_declarations'] = (
                "      INCLUDE 'genps.inc'\n"
                "      INCLUDE 'born_nhel.inc'\n"
                '      DOUBLE COMPLEX SAVED_AMPLITUDES(NGRAPHS,MAX_BHEL)')
            replace_dict['saved_amplitude_argument'] = ',SAVED_AMPLITUDES'

        if not sudakov_gmu_scheme(self.model):
            logger.warning('Warning, the parameter renormalisation should be done in the alpha(MZ) scheme')
            file = open(os.path.join(_file_path, \
                              'iolibs/template_files/ewsudakov_numder_me_alphamz.inc')).read()
        else:
            logger.warning('Warning, the parameter renormalisation should be done in the Gmu scheme')
            file = open(os.path.join(_file_path, \
                              'iolibs/template_files/ewsudakov_numder_me_gmu.inc')).read()

        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
    
        return 



    def write_has_ewsudakov(self, writer, has_sudakov):
        """Write the include file which tells whether the process
        has been generated with or without Sudakov matrix elements
        """

        bool_dict = {True: '.true.', False: '.false.'}
        text = "      logical has_ewsudakov\n      parameter (has_ewsudakov=%s)\n" % \
                bool_dict[has_sudakov]
        
        # Write the file
        writer.writelines(text)
    
        return 


    def write_ewsud_has_lo(self, writer, matrix_element):
        """write an include file with the information whether the matrix element
        has contributions from LO1 and has a LO2, and the corresponding 
        position (iamp)
        """

        has_lo1 = has_lo2 = False
        lo1_pos = lo2_pos = -100
        if matrix_element.ewsudakov:
            squared_orders_born, _ = matrix_element.born_me.get_split_orders_mapping()
            lo1, lo2 = sudakov_lo_orders(matrix_element.born_me)
            has_lo1, has_lo2 = lo1 is not None, lo2 is not None
            if has_lo1:
                lo1_pos = squared_orders_born.index(lo1) + 1
            if has_lo2:
                lo2_pos = squared_orders_born.index(lo2) + 1

        bool_dict = {True: '.true.', False: '.false.'}

        text = "      logical has_lo1, has_lo2\n      parameter (has_lo1=%s)\n      parameter (has_lo2=%s)\n" % \
                        (bool_dict[has_lo1], bool_dict[has_lo2])
        text+= "      integer lo1_pos, lo2_pos\n      parameter (lo1_pos=%d)\n      parameter (lo2_pos=%d)\n" % \
                        (lo1_pos, lo2_pos)
        
        # Write the file
        writer.writelines(text)

        return {1: has_lo1, 2: has_lo2}




    #===============================================================================
    # write_sudakov_goldstone_me
    #===============================================================================
    def write_sudakov_goldstone_me(self, writer, sudakov_me, ime, fortran_model):
        """Create the sudakov_goldstone_me_*.f file with external goldstone bosones
        for the sudakov approximation of EW corrections
        """

        matrix_element = copy.copy(sudakov_me)

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False

        replace_dict = {}
        
        replace_dict['ime'] = ime + 1
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines 
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(sudakov_me)
        replace_dict['process_lines'] = self.get_process_info_lines(sudakov_me)

        # Extract den_factor_lines
        den_factor = matrix_element.get_denominator_factor()
        replace_dict['den_factor'] = den_factor
    
        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs'] = ngraphs

        # Set the size of Wavefunction
        if not self.model or any([p.get('spin') in [4,5] for p in self.model.get('particles') if p]):
            replace_dict['wavefunctionsize'] = 20
        else:
            replace_dict['wavefunctionsize'] = 8
    
        # Extract nwavefuncs (this is for the sudakov me)
        nwavefuncs = sudakov_me.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs
    
        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor

        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        # get_color_data_lines emits "%(proc_prefix)s" placeholders for a second
        # pass (as in the other Sudakov-ME writers); left unsubstituted they break
        # the Fortran DATA statements of ewsudakov_goldstone_me_*.f.
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': ''}

        # Extract helas calls of the base  matrix element
        helas_calls = fortran_model.get_matrix_element_calls(\
                    matrix_element)
        replace_dict['helas_calls'] = "\n".join(helas_calls).replace('AMP','AMP')

        # Extract JAMP lines
        # JAMP definition, depends on the number of independent split orders
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines = self.get_JAMP_lines(matrix_element)
        else:
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['nAmpSplitOrders']=len(amp_orders)
            replace_dict['nSqAmpSplitOrders']=len(squared_orders)
            replace_dict['nSplitOrders']=len(split_orders)
            amp_so = self.get_split_orders_lines(
                    [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
            sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
            replace_dict['ampsplitorders']='\n'.join(amp_so)
            replace_dict['sqsplitorders']='\n'.join(sqamp_so)           
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines_split_order(\
                       matrix_element,amp_orders,split_order_names=split_orders)

        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = nb_tmp_jamp

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/ewsudakov_goldstone_splitorders_fks.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
    
        return 



    #===============================================================================
    # write_sudakov_me
    #===============================================================================
    def write_sudakov_me(self, writer, base_me, sudakov, ime, fortran_model,
                         color_matrices=None):
        """Create the sudakov_me_*.f file for the sudakov approximation of EW
        corrections. color_matrices caches the colour matrices of the
        base/Sudakov pairs for the density kernel.
        """

        sudakov_me = sudakov['matrix_element']
        ibase_me = sudakov['base_amp']
        pdgs = copy.copy(sudakov['pdgs'])
        legs = copy.copy(sudakov['legs'])

        matrix_element = copy.copy(base_me)
        model = matrix_element.get('processes')[0].get('model')

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False

        replace_dict = {}
        
        replace_dict['ime'] = ime + 1
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines 
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(sudakov_me)
        replace_dict['process_lines'] = "C  Sudakov approximation for the interference " + \
         "between\n" + self.get_process_info_lines(base_me) + "\nC" + \
         " and\n" + self.get_process_info_lines(sudakov_me)

        # Extract den_factor_lines
        den_factor = base_me.get_denominator_factor()
        replace_dict['den_factor'] = den_factor
    
        # Extract ngraphs
        ngraphs1 = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs1'] = ngraphs1
        ngraphs2 = sudakov_me.get_number_of_amplitudes()
        replace_dict['ngraphs2'] = ngraphs2

        # Set the size of Wavefunction
        if not self.model or any([p.get('spin') in [4,5] for p in self.model.get('particles') if p]):
            replace_dict['wavefunctionsize'] = 20
        else:
            replace_dict['wavefunctionsize'] = 8
    
        # Extract nwavefuncs (take the max of base_me and sudakov me)
        nwavefuncs1 = matrix_element.get_number_of_wavefunctions()
        nwavefuncs2 = sudakov_me.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = max([nwavefuncs1, nwavefuncs2])
    
        # Extract ncolor
        ncolor1 = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor1'] = ncolor1
        ncolor2 = max(1, len(sudakov_me.get('color_basis')))
        replace_dict['ncolor2'] = ncolor2

        # compute the color matrix between basis of the Born and of the Sudakov
        color_matrix = colour_matrix({} if color_matrices is None else color_matrices,
                                     matrix_element.get('color_basis'),
                                     sudakov_me.get('color_basis'))
    
        # Extract color data lines
        color_data_lines = self.get_color_data_lines_from_color_matrix(color_matrix)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines)

        # the power of the imaginary unit to compensate for the neutral Goldstones
        replace_dict['imag_power'] = self.get_sudakov_imag_power(base_me, sudakov_me)

        # Extract helas calls of the base  matrix element
        helas_calls = fortran_model.get_matrix_element_calls(\
                    matrix_element)
        replace_dict['helas_calls1'] = "\n".join(helas_calls).replace('AMP','AMP1')

        # Extract helas calls of the sudakov matrix element
        helas_calls = fortran_model.get_matrix_element_calls(\
                    sudakov_me)
        replace_dict['helas_calls2'] = "\n".join(helas_calls).replace('AMP','AMP2')
    
        # Extract JAMP lines
        # JAMP definition, depends on the number of independent split orders
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines = self.get_JAMP_lines(matrix_element)
        else:
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['nAmpSplitOrders']=len(amp_orders)
            replace_dict['nSqAmpSplitOrders']=len(squared_orders)
            replace_dict['nSplitOrders']=len(split_orders)
            amp_so = self.get_split_orders_lines(
                    [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
            sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
            replace_dict['ampsplitorders']='\n'.join(amp_so)
            replace_dict['sqsplitorders']='\n'.join(sqamp_so)           
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines_split_order(\
                       matrix_element,amp_orders,split_order_names=split_orders,
                                                        JAMP_format="JAMP1(%s,{0})")

        replace_dict['jamp1_lines'] = '\n'.join(jamp_lines).replace('AMP(', 'AMP1(') 
        replace_dict['nb_temp_jamp1'] = nb_tmp_jamp

        # now the jamp for the sudakov me
        # NOTE: this ASSUMES that the splitorders of the sudakov and of the born me
        # are the same
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines = self.get_JAMP_lines(sudakov_me)
        else:
            squared_orders, amp_orders = sudakov_me.get_split_orders_mapping()
            # safety check
            if replace_dict['nAmpSplitOrders'] != len(amp_orders) or \
               replace_dict['nSqAmpSplitOrders'] != len(squared_orders) or \
               replace_dict['nSplitOrders'] != len(split_orders):
                raise MadGraph5Error("ERROR in write_sudakov_me (%d,%d,%d) != (%d,%d,%d)" % (
                             replace_dict['nAmpSplitOrders'],replace_dict['nSqAmpSplitOrders'],replace_dict['nSplitOrders'],
                                len(amp_orders),len(squared_orders),len(split_orders)))

            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines_split_order(\
                       sudakov_me,amp_orders,split_order_names=split_orders,
                                                    JAMP_format="JAMP2(%s,{0})")

        replace_dict['jamp2_lines'] = '\n'.join(jamp_lines).replace('AMP(', 'AMP2(')   
        replace_dict['nb_temp_jamp2'] = nb_tmp_jamp

        # the calls for the momentum reshuffling
        replace_dict['reshuffle_calls'] = 'pass_reshuffle = .true.\n'

        pdgs_in, pdgs_out = pdgs
        # make sure all the lists have length = 2. In case, pad with zero's
        for resh_list in [legs, pdgs_in, pdgs_out]:
            while len(resh_list) < 2:
                if resh_list == legs:
                    resh_list.append({'number':0})
                else:
                    resh_list.append(0)

        replace_dict['reshuffle_calls'] += "call reshuffle_momenta(p,p_resh,(/%s/),(/%s/),(/%s/),pass_reshuffle)\n" \
                                        % (','.join(['%d' % leg['number'] for leg in legs]), 
                                           ','.join(['%d' % p for p in pdgs_in]),
                                           ','.join(['%d' % p for p in pdgs_out]))
        replace_dict['reshuffle_calls'] += "p(:,:)=p_resh(:,:)\n"
    
        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/ewsudakov_splitorders_fks.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
    
        return


    def get_chargeprod(self, charge_list, ninitial, n, m):
        """return the product of charges (as a string) of particles m and n.
        Special sign conventions may be needed for initial/final state particles
        """
        return charge_list[n - 1] * charge_list[m - 1]

    
    #===============================================================================
    # write_b_sf_fks
    #===============================================================================
    #test written
    def write_b_sf_fks(self, writer, fksborn, ilink, fortran_model):
        """Create the b_sf_xxx.f file for the ilink-th soft linked born 
        """

        matrix_element = copy.copy(fksborn.born_me)

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False

        link = fksborn.color_links[ilink]
    
        replace_dict = {}
        
        replace_dict['ilink'] = ilink + 1
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines 
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines + \
            "\nc spectators: %d %d \n" % tuple(link['link'])
    
        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb
    
        # Extract helicity lines
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines
    
        # Extract IC line
        ic_line = self.get_ic_line(matrix_element)
        replace_dict['ic_line'] = ic_line

        # Extract den_factor_lines
        den_factor_lines = self.get_den_factor_lines(
            fksborn, resolve_virtual=False)
        replace_dict['den_factor_lines'] = '\n'.join(den_factor_lines)
    
        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        replace_dict['ngraphs'] = ngraphs
    
        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs
    
        # Extract ncolor
        ncolor1 = max(1, len(link['orig_basis']))
        replace_dict['ncolor1'] = ncolor1
        ncolor2 = max(1, len(link['link_basis']))
        replace_dict['ncolor2'] = ncolor2
    
        # Extract color data lines
        color_data_lines = self.get_color_data_lines_from_color_matrix(\
                                link['link_matrix'])
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': ''}
    
        # Extract amp2 lines
        amp2_lines = self.get_amp2_lines(matrix_element)
        replace_dict['amp2_lines'] = '\n'.join(amp2_lines)
    
        # Extract JAMP lines
        # JAMP definition, depends on the number of independent split orders
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element, JAMP_format="JAMP1(%s)")
        else:
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['nAmpSplitOrders']=len(amp_orders)
            replace_dict['nSqAmpSplitOrders']=len(squared_orders)
            replace_dict['nSplitOrders']=len(split_orders)
            amp_so = self.get_split_orders_lines(
                    [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
            sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
            replace_dict['ampsplitorders']='\n'.join(amp_so)
            replace_dict['sqsplitorders']='\n'.join(sqamp_so)           
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines_split_order(\
                                      matrix_element,amp_orders,split_order_names=split_orders,
                                                                      JAMP_format="JAMP1(%s,{0})")

        replace_dict['jamp1_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = nb_tmp_jamp

        matrix_element.set('color_basis', link['link_basis'] )
        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element, JAMP_format="JAMP2(%s)")
        else:
            jamp_lines,nb_tmp_jamp  = self.get_JAMP_lines_split_order(\
                                            matrix_element,amp_orders,split_order_names=split_orders,
                                            JAMP_format="JAMP2(%s,{0})")
        replace_dict['jamp2_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = max(nb_tmp_jamp, replace_dict['nb_temp_jamp'])
        
        # Extract the number of FKS process
        replace_dict['nconfs'] = len(fksborn.get_fks_info_list(
            resolve_virtual=False))

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/b_sf_xxx_splitorders_fks.inc')).read()
        file = file % replace_dict
        
        # Write the file
        writer.writelines(file)
    
        return 0 , ncolor1
    

    #===============================================================================
    # write_born_nhel_file_list
    #===============================================================================
    def write_born_nhel_file(self, writer, me, nflows, fortran_model):
        """Write the born_nhel.inc file for MG4. Write the maximum as they are
        typically used for setting array limits."""
    
        ncomb = me.get_helicity_combinations()
        file = "integer    max_bhel, max_bcol \n"
        file += "parameter (max_bhel=%d)\nparameter(max_bcol=%d)" % \
               (ncomb, nflows)
    
        # Write the file
        writer.writelines(file)
    
        return True
    
    #===============================================================================
    # write_nfksconfigs_file
    #===============================================================================
    def write_nfksconfigs_file(self, writer, fksborn, fortran_model):
        """Writes the content of nFKSconfigs.inc, which just gives the
        total FKS dirs as a parameter.
        nFKSconfigs is always >=1 (use a fake configuration for LOonly)"""
        replace_dict = {}
        replace_dict['nconfs'] = max(len(fksborn.get_fks_info_list()), 1)
        content = \
"""      INTEGER FKS_CONFIGS
      PARAMETER (FKS_CONFIGS=%(nconfs)d)
      
"""   % replace_dict

        writer.writelines(content)

            
    #===============================================================================
    # write_fks_info_file
    #===============================================================================
    @staticmethod
    def get_fks_row_table(fks_info_list, nexternal):
        """Row tables of fks_info.inc (K13): for each FKS configuration, the
        physical rows whose PDFs it sums (the class rows of a grouped
        configuration, otherwise its first process), with their initial-state
        PDGs, the position of their underlying Born row in its Born class and
        the PDGs of that Born row. Only the grouped run time reads them.
        """
        rows = []
        for info in fks_info_list:
            flavor_class = info.get('flavor_class')
            if flavor_class:
                rows.append([(row['real_pdgs'][:2], row['born_row_position'],
                              row['born_pdgs'])
                             for row in flavor_class['class_rows']])
            else:
                rows.append([(info['pdgs'][:2], 1, [0] * (nexternal - 1))])
        if not rows:
            rows = [[([0, 0], 1, [0] * (nexternal - 1))]]
        max_rows = max(len(config) for config in rows)
        lines = ['DATA FKS_NPROC_D / %s /' %
                 ', '.join('%d' % len(config) for config in rows)]
        # Each statement covers its own rows only (FKS_NPROC_D): the run time
        # reads no further, and native_histories.py can then stitch sectors
        # of directories with different MAX_FKS_CLASS_ROWS.
        for i, config in enumerate(rows, 1):
            lines.append(
                'DATA ((FKS_ROW_PDG_D(%d, IPOS, IROW), IPOS=1, 2), '
                'IROW=1, %d) / %s /' %
                (i, len(config), ', '.join('%d, %d' % tuple(pdgs)
                                           for pdgs, unused, unused2
                                           in config)))
            lines.append(
                'DATA (FKS_BORN_ROW_D(%d, IROW), IROW=1, %d) / %s /' %
                (i, len(config), ', '.join('%d' % position for unused,
                                           position, unused2 in config)))
            lines.append(
                'DATA ((FKS_ROW_BORN_PDG_D(%d, IPOS, IROW), '
                'IPOS=1, NEXTERNAL-1), IROW=1, %d) / %s /' %
                (i, len(config), ', '.join(
                    ', '.join('%d' % pdg for pdg in born_pdgs)
                    for unused, unused2, born_pdgs in config)))
        return {'max_fks_class_rows': max_rows,
                'fks_row_lines': '\n'.join(lines)}

    def write_fks_info_file(self, writer, fksborn, fortran_model): #test_written
        """Writes the content of fks_info.inc, which lists the information on the
        possible splittings of the born ME.
        nconfs is always >=1 (use a fake configuration for LOonly).
        The fake configuration use an 'antigluon' (id -21, color=8) as i_fks and 
        the last colored particle as j_fks."""

        replace_dict = {}
        fks_info_list = fksborn.get_fks_info_list()
        split_orders = fksborn.born_me['processes'][0]['split_orders']
        replace_dict['nconfs'] = max(len(fks_info_list), 1)
        replace_dict['nsplitorders'] = len(split_orders)
        replace_dict['splitorders_name'] = ', '.join(split_orders)

        bool_dict = {True: '.true.', False: '.false.'}
        split_types_return = set(get_splitting_types(fksborn))

        # this is for processes with 'real' or 'all' as NLO mode 
        if len(fks_info_list) > 0:
            replace_dict['fks_i_values'] = ', '.join(['%d' % info['fks_info']['i'] \
                                                 for info in fks_info_list]) 
            replace_dict['fks_j_values'] = ', '.join(['%d' % info['fks_info']['j'] \
                                                 for info in fks_info_list]) 
            replace_dict['extra_cnt_values'] = ', '.join(['%d' % (info['fks_info']['extra_cnt_index'] + 1) \
                                                 for info in fks_info_list]) 
            # extra array to be filled, with the type of the splitting of the born and of the extra cnt
            isplitorder_born = []
            isplitorder_cnt = []
            for info in fks_info_list:
                # fill 0 if no extra_cnt is needed
                if info['fks_info']['extra_cnt_index'] == -1:
                    isplitorder_born.append(0)
                    isplitorder_cnt.append(0)
                else:
                    # the 0th component of split_type correspond to the born, the 1st
                    # to the extra_cnt
                    isplitorder_born.append(split_orders.index(
                                            info['fks_info']['splitting_type'][0]) + 1)
                    isplitorder_cnt.append(split_orders.index(
                                           info['fks_info']['splitting_type'][1]) + 1)

            replace_dict['isplitorder_born_values'] = \
                            ', '.join(['%d' % n for n in isplitorder_born])
            replace_dict['isplitorder_cnt_values'] = \
                            ', '.join(['%d' % n for n in isplitorder_cnt])

            replace_dict['need_color_links'] = ', '.join(\
                    [bool_dict[info['fks_info']['need_color_links']] for \
                    info in fks_info_list ])
            replace_dict['need_charge_links'] = ', '.join(\
                    [bool_dict[info['fks_info']['need_charge_links']] for \
                    info in fks_info_list ])
            replace_dict['real_flavor_index_values'] = ', '.join(
                '%d' % info.get('flavor_class', {}).get(
                    'real_flavor_index', 1)
                for info in fks_info_list)
            replace_dict['born_flavor_index_values'] = ', '.join(
                '%d' % info.get('flavor_class', {}).get(
                    'born_flavor_index', 1)
                for info in fks_info_list)
            replace_dict['extra_cnt_flavor_index_values'] = ', '.join(
                '%d' % info.get('flavor_class', {}).get(
                    'extra_cnt_flavor_index', 0)
                for info in fks_info_list)
            virtual_flavor_indices = [
                info.get('flavor_class', {}).get(
                    'virtual_flavor_index', 0)
                for info in fks_info_list]
            replace_dict['virtual_flavor_index_values'] = ', '.join(
                '%d' % index for index in virtual_flavor_indices)
            replace_dict['max_virtual_flavor_index'] = max(
                [1] + virtual_flavor_indices)
            replace_dict['n_virtual_flavor_configs'] = len(set(
                index for index in virtual_flavor_indices if index > 0))
            # The virtual directory is already written: with several rows,
            # MadLoop keeps one helicity filter per row (FILTER_FLAV_IDX=-1,
            # see LoopProcessExporterFortranSA.get_virtual_filter_flavor),
            # unless it could not resolve them. The drivers then sum the
            # helicities explicitly, since BinothLHA has no filter to read.
            replace_dict['helfilter_per_virtual_flavor'] = bool_dict[
                replace_dict['n_virtual_flavor_configs'] > 1 and
                getattr(fksborn.virt_matrix_element, 'virtual_filter_flavor',
                        None) == -1]
            has_physical_fks_classes = all(
                info.get('flavor_class') for info in fks_info_list)
            replace_dict['has_physical_fks_classes'] = (
                '.true.' if has_physical_fks_classes else '.false.')
            replace_dict['fks_flavor_class_values'] = ', '.join(
                '%d' % (index if has_physical_fks_classes else 0)
                for index, unused in enumerate(fks_info_list, 1))
            replace_dict['fks_topology_values'] = ', '.join(
                '%d' % info.get('flavor_class', {}).get(
                    'fks_config_index', index)
                for index, info in enumerate(fks_info_list, 1))

            # Pick one soft-capable representative for each physical Born
            # row whenever possible.  BORN_FKS_MAP_D is the direct map from
            # every physical FKS class to that representative; unlike the
            # compact BORN_FKS_CONFIG_D list it does not assume dense local
            # Born row numbers.
            born_representatives = {}
            for config_index, info in enumerate(fks_info_list, 1):
                born_flavor_index = info.get('flavor_class', {}).get(
                    'born_flavor_index', 1)
                current = born_representatives.get(born_flavor_index)
                has_links = (info['fks_info']['need_color_links'] or
                             info['fks_info']['need_charge_links'])
                if current is None or (has_links and not current[1]):
                    born_representatives[born_flavor_index] = (
                        config_index, has_links)
            born_flavor_configs = [
                value[0] for unused, value in
                sorted(born_representatives.items())]
            replace_dict['n_born_flavor_configs'] = len(
                born_flavor_configs)
            replace_dict['born_fks_config_values'] = ', '.join(
                '%d' % config_index
                for config_index in born_flavor_configs)
            replace_dict['born_fks_map_values'] = ', '.join(
                '%d' % born_representatives[
                    info.get('flavor_class', {}).get(
                        'born_flavor_index', 1)][0]
                if has_physical_fks_classes else '%d' % config_index
                for config_index, info in enumerate(fks_info_list, 1))

            col_lines = []
            pdg_lines = []
            charge_lines = []
            born_pdg_lines = []
            born_charge_lines = []
            extra_cnt_pdg_lines = []
            extra_cnt_color_lines = []
            extra_cnt_charge_lines = []
            tag_lines = []
            fks_j_from_i_lines = []
            split_type_lines = []
            for i, info in enumerate(fks_info_list):
                flavor_class = info.get('flavor_class')
                if flavor_class:
                    colors = flavor_class['real_colors']
                    charges = flavor_class['real_charges']
                    born_pdgs = flavor_class['born_pdgs']
                    born_charges = flavor_class['born_charges']
                    extra_cnt_pdgs = flavor_class['extra_cnt_pdgs']
                    extra_cnt_colors = flavor_class['extra_cnt_colors']
                    extra_cnt_charges = flavor_class['extra_cnt_charges']
                else:
                    real_process = fksborn.real_processes[info['n_me']-1]
                    colors = real_process.colors
                    charges = real_process.charges
                    born_pdgs = [0] * (len(charges) - 1)
                    born_charges = fksborn.charges_born
                    extra_cnt_index = info['fks_info']['extra_cnt_index']
                    if extra_cnt_index != -1:
                        extra_process = fksborn.extra_cnt_me_list[
                            extra_cnt_index].get('processes')[0]
                        extra_cnt_pdgs = [leg.get('id')
                                          for leg in extra_process.get('legs')]
                        extra_cnt_colors = [leg.get('color')
                                            for leg in extra_process.get('legs')]
                        extra_cnt_charges = [leg.get('charge')
                                             for leg in extra_process.get('legs')]
                    else:
                        extra_cnt_pdgs = None
                        extra_cnt_colors = None
                        extra_cnt_charges = None
                if extra_cnt_pdgs is None:
                    extra_cnt_pdgs = [0] * len(born_charges)
                    extra_cnt_colors = [1] * len(born_charges)
                    extra_cnt_charges = [0.] * len(born_charges)
                col_lines.append( \
                    'DATA (PARTICLE_TYPE_D(%d, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                    % (i + 1, ', '.join('%d' % col for col in colors)))
                pdg_lines.append( \
                    'DATA (PDG_TYPE_D(%d, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                    % (i + 1, ', '.join('%d' % pdg for pdg in info['pdgs'])))
                charge_lines.append(\
                    'DATA (PARTICLE_CHARGE_D(%d, IPOS), IPOS=1, NEXTERNAL) / %s /'\
                    % (i + 1, ', '.join('%19.15fd0' % charg\
                                         for charg in charges)))
                born_pdg_lines.append(
                    'DATA (BORN_PDG_TYPE_D(%d, IPOS), '
                    'IPOS=1, NEXTERNAL-1) / %s /' %
                    (i + 1, ', '.join('%d' % pdg for pdg in born_pdgs)))
                born_charge_lines.append(
                    'DATA (BORN_PARTICLE_CHARGE_D(%d, IPOS), '
                    'IPOS=1, NEXTERNAL-1) / %s /' %
                    (i + 1, ', '.join('%19.15fd0' % charge
                                      for charge in born_charges)))
                extra_cnt_pdg_lines.append(
                    'DATA (EXTRA_CNT_PDG_D(%d, IPOS), '
                    'IPOS=1, NEXTERNAL-1) / %s /' %
                    (i + 1, ', '.join('%d' % pdg
                                      for pdg in extra_cnt_pdgs)))
                extra_cnt_color_lines.append(
                    'DATA (EXTRA_CNT_COLOR_D(%d, IPOS), '
                    'IPOS=1, NEXTERNAL-1) / %s /' %
                    (i + 1, ', '.join('%d' % color
                                      for color in extra_cnt_colors)))
                extra_cnt_charge_lines.append(
                    'DATA (EXTRA_CNT_CHARGE_D(%d, IPOS), '
                    'IPOS=1, NEXTERNAL-1) / %s /' %
                    (i + 1, ', '.join('%19.15fd0' % charge
                                      for charge in extra_cnt_charges)))
                tag_lines.append( \
                    'DATA (PARTICLE_TAG_D(%d, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                    % (i + 1, ', '.join(bool_dict[tag] for tag in fksborn.real_processes[info['n_me']-1].particle_tags) ))
                real_process = fksborn.real_processes[info['n_me']-1]
                fks_j_from_i_lines.extend(self.get_fks_j_from_i_lines(
                    real_process, i + 1, fks_common.physical_fks_j_from_i(
                        real_process, info)))
                split_type_lines.append( \
                    'DATA (SPLIT_TYPE_D (%d, IPOS), IPOS=1, %d) / %s /' %
                      (i + 1, len(split_orders), 
                       ', '.join([bool_dict[ordd in info['fks_info']['splitting_type']] for ordd in split_orders])))
        else:
        # this is for 'LOonly', generate a fake FKS configuration with
        # - i_fks = nexternal, pdg type = -21 and color =8
        # - j_fks = the last colored particle
            bornproc = fksborn.born_me.get('processes')[0]
            model = bornproc.get('model')
            if model.get('merged_particles'):
                # The fake LOonly configuration has no real-emission mapping
                # from which to recover scalar properties.  Use its first
                # executable physical Born row; pseudo-PDGs and tuple-valued
                # merged charges must never enter the generated FKS tables.
                pdgs = fksborn.born_me.get_external_flavors(
                    return_pdgs=True)[1][0]
                particles = [model.get_particle(pdg) for pdg in pdgs]
                colors = [particle.get('color') for particle in particles]
                charges = [particle.get('charge') for particle in particles]
            else:
                pdgs = [leg.get('id') for leg in bornproc.get('legs')]
                colors = [leg.get('color') for leg in bornproc.get('legs')]
                charges = [leg.get('charge') for leg in bornproc.get('legs')]
            pdgs = pdgs + [-21]
            colors = colors + [8]
            charges = charges + [0.]
            tags = [l.get('is_tagged') for l in bornproc.get('legs')] + [False]

            fks_i = len(colors)
            # fist look for a colored legs (set j to 1 otherwise)
            fks_j=0
            for cpos, col in enumerate(colors[:-1]):
                if col != 1:
                    fks_j = cpos+1
            # if no colored leg exist, look for a charged leg
            if fks_j == 0:
                for cpos, chg in enumerate(charges[:-1]):
                    if chg != 0.:
                        fks_j = cpos+1
            # no coloured or charged particle found. Pick the final particle in the (Born) process
            if fks_j==0: fks_j=len(colors)-1    

            # this is special for 2->1 processes: j must be picked initial
            # keep in mind that colors include the fake extra particle
            if len(colors) == 4:
                fks_j = 2

            replace_dict['fks_i_values'] = str(fks_i)
            replace_dict['fks_j_values'] = str(fks_j)
            replace_dict['extra_cnt_values'] = '0'
            replace_dict['isplitorder_born_values'] = '0'
            replace_dict['isplitorder_cnt_values'] = '0'
            # set both color/charge links to true
            replace_dict['need_color_links'] = '.true.'
            replace_dict['need_charge_links'] = '.true.'
            replace_dict['real_flavor_index_values'] = '1'
            replace_dict['born_flavor_index_values'] = '1'
            replace_dict['extra_cnt_flavor_index_values'] = '0'
            replace_dict['virtual_flavor_index_values'] = '0'
            replace_dict['max_virtual_flavor_index'] = 1
            replace_dict['n_virtual_flavor_configs'] = 0
            replace_dict['helfilter_per_virtual_flavor'] = '.false.'
            replace_dict['has_physical_fks_classes'] = '.false.'
            replace_dict['fks_flavor_class_values'] = '0'
            replace_dict['fks_topology_values'] = '1'
            replace_dict['born_fks_map_values'] = '1'
            replace_dict['n_born_flavor_configs'] = 1
            replace_dict['born_fks_config_values'] = '1'

            col_lines = ['DATA (PARTICLE_TYPE_D(1, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                            % ', '.join([str(col) for col in colors])]
            pdg_lines = ['DATA (PDG_TYPE_D(1, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                            % ', '.join([str(pdg) for pdg in pdgs])]
            charge_lines = ['DATA (PARTICLE_CHARGE_D(1, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                            % ', '.join('%19.15fd0' % charg for charg in charges)]
            born_pdg_lines = [
                'DATA (BORN_PDG_TYPE_D(1, IPOS), '
                'IPOS=1, NEXTERNAL-1) / %s /' %
                ', '.join('0' for unused in charges[:-1])]
            born_charge_lines = [
                'DATA (BORN_PARTICLE_CHARGE_D(1, IPOS), '
                'IPOS=1, NEXTERNAL-1) / %s /' %
                ', '.join('%19.15fd0' % charge for charge in charges[:-1])]
            extra_cnt_pdg_lines = [
                'DATA (EXTRA_CNT_PDG_D(1, IPOS), '
                'IPOS=1, NEXTERNAL-1) / %s /' %
                ', '.join('0' for unused in charges[:-1])]
            extra_cnt_color_lines = [
                'DATA (EXTRA_CNT_COLOR_D(1, IPOS), '
                'IPOS=1, NEXTERNAL-1) / %s /' %
                ', '.join('1' for unused in charges[:-1])]
            extra_cnt_charge_lines = [
                'DATA (EXTRA_CNT_CHARGE_D(1, IPOS), '
                'IPOS=1, NEXTERNAL-1) / %s /' %
                ', '.join('0D0' for unused in charges[:-1])]
            tag_lines = ['DATA (PARTICLE_TAG_D(1, IPOS), IPOS=1, NEXTERNAL) / %s /' \
                            %  ', '.join(bool_dict[tag] for tag in tags)]
            fks_j_from_i_lines = ['DATA (FKS_J_FROM_I_D(1, %d, JPOS), JPOS = 0, 1)  / 1, %d /' \
                            % (fks_i, fks_j)]
            split_type_lines = [ \
                    'DATA (SPLIT_TYPE_D (%d, IPOS), IPOS=1, %d) / %s /' %
                      (1, len(split_orders), 
                       ', '.join([bool_dict[False]] * len(split_orders)))]
            

        replace_dict['col_lines'] = '\n'.join(col_lines)
        replace_dict['pdg_lines'] = '\n'.join(pdg_lines)
        replace_dict['charge_lines'] = '\n'.join(charge_lines)
        replace_dict['born_pdg_lines'] = '\n'.join(born_pdg_lines)
        replace_dict['born_charge_lines'] = '\n'.join(born_charge_lines)
        replace_dict['extra_cnt_pdg_lines'] = '\n'.join(
            extra_cnt_pdg_lines)
        replace_dict['extra_cnt_color_lines'] = '\n'.join(
            extra_cnt_color_lines)
        replace_dict['extra_cnt_charge_lines'] = '\n'.join(
            extra_cnt_charge_lines)
        replace_dict['tag_lines'] = '\n'.join(tag_lines)
        replace_dict['fks_j_from_i_lines'] = '\n'.join(fks_j_from_i_lines)
        replace_dict['split_type_lines'] = '\n'.join(split_type_lines)
        replace_dict.update(self.get_fks_row_table(
            fks_info_list,
            fksborn.born_me.get_nexternal_ninitial()[0] + 1))

        content = open(os.path.join(_file_path, \
                    'iolibs/template_files/fks_info.inc')).read() % replace_dict

        if not isinstance(writer, writers.FortranWriter):
            raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
        # Set lowercase/uppercase Fortran code
        writers.FortranWriter.downcase = False
        
        writer.writelines(content)
    
        return split_types_return


    def write_mc_history_files(self, fksborn):
        """Export the statistical ledger and the full ordered MC history sum.

        FKS_INFO remains the reduced outer integration list. Each row here has
        unit multiplicity and refers back to its native FKS_INFO entry for the
        Born/extra-counterterm, splitting orders and native colour basis. No
        outer-to-inner colour-flow identification is made: flows are sampled
        independently at each native Born point.

        Outer statistical factors can compensate photon label permutations
        excluded from the strict identities used by these history rows.
        """
        infos = fksborn.get_fks_info_list()
        nexternal, nincoming = fksborn.born_me.get_nexternal_ninitial()
        nexternal += 1
        born_iden = fksborn.born_me['identical_particle_factor']
        symmetry = []
        groups = []
        allowed_pairs = []
        group_keys = []
        sector_groups = []
        native_rows = [0] * len(infos)

        def process_identity(proc, tags):
            # Decay-chain NLO generation is not supported by the FKS exporter.
            # Do not silently erase resonance ancestry if that ever changes.
            if proc['decay_chains']:
                raise MadGraph5Error('MC histories require explicit resonance ancestry '
                                     'for decay-chain processes')
            legs = proc.get_legs_with_decays()
            if len(legs) != nexternal or len(tags) != nexternal:
                raise MadGraph5Error('Inconsistent external states in MC history export')
            return fks_common.external_process_identity(proc, tags)

        def statistical_identity(state):
            # Photon tags select the Born multiplicity/isolation requirement;
            # the real ME denominator and photon cuts remain symmetric in
            # final photons. Their omitted label permutations therefore need
            # statistical compensation, without making them safe MC relabels.
            state = list(state)
            if state[0] == 22 and state[1]:
                state[3] = False
            return tuple(state)

        for sector, info in enumerate(infos, 1):
            real = fksborn.real_processes[info['n_me']-1]
            real_iden = real.matrix_element['identical_particle_factor']
            sector_processes = fks_common.physical_fks_processes(real.matrix_element, info)
            sector_born_iden = born_iden
            if 'flavor_class' in info:
                real_iden = sector_processes[0].identical_particle_factor()
                sector_born_iden = fks_common.physical_fks_processes(
                    fksborn.born_me, info, 'born')[0].identical_particle_factor()
            if sector_born_iden <= 0 or real_iden <= 0:
                raise MadGraph5Error('Non-positive MC statistical denominator')
            # Preserve the entire ordered subprocess list: the inner PDF index
            # is subsequently interpreted in the outer event's flavour list.
            processes = tuple(process_identity(proc, real.particle_tags)
                              for proc in sector_processes)
            key = (processes, real_iden)
            if key not in group_keys:
                if any(any(proc in old_processes for proc in processes)
                       for old_processes, _ in group_keys):
                    raise MadGraph5Error('Incompatible ordered subprocess lists in MC '
                                         'history export; separate these process groups')
                group_keys.append(key)
                groups.append([])
                allowed_pairs.append(set())
            group = group_keys.index(key)
            fks_j_from_i = fks_common.physical_fks_j_from_i(real, info)
            allowed_pairs[group].update((i, j) for i, js in fks_j_from_i.items()
                                        for j in js if i > nincoming and i != j)
            sector_groups.append(group)
            states = tuple(tuple(proc[1][leg] for proc in processes)
                           for leg in range(nexternal))
            fks_info = info['fks_info']
            i, j = fks_info['i'], fks_info['j']
            if not (nincoming < i <= nexternal and 1 <= j <= nexternal and i != j):
                raise MadGraph5Error('Invalid ordered MC history in FKS sector %d' % sector)
            ii_list = [k for k in range(nincoming+1, nexternal+1)
                       if states[k-1] == states[i-1]]
            jj_list = ([j] if j <= nincoming else
                       [k for k in range(nincoming+1, nexternal+1)
                        if states[k-1] == states[j-1]])
            statistical_states = tuple(tuple(statistical_identity(state)
                                             for state in leg_states)
                                       for leg_states in states)
            stat_ii_list = [k for k in range(nincoming+1, nexternal+1)
                            if statistical_states[k-1] == statistical_states[i-1]]
            stat_jj_list = ([j] if j <= nincoming else
                            [k for k in range(nincoming+1, nexternal+1)
                             if statistical_states[k-1] == statistical_states[j-1]])
            fac_i = len(stat_ii_list)
            fac_j = len(stat_jj_list) - int(i in stat_jj_list)
            # A common matrix element/PDF list must have one common orbit.
            # Otherwise split the process group instead of losing histories.
            for _, proc_states in processes:
                if (ii_list != [k for k in range(nincoming+1, nexternal+1)
                                if proc_states[k-1] == proc_states[i-1]] or
                    (j > nincoming and jj_list !=
                     [k for k in range(nincoming+1, nexternal+1)
                      if proc_states[k-1] == proc_states[j-1]])):
                    raise MadGraph5Error('Different FKS orbits in grouped subprocesses '
                                         'of sector %d; separate these processes' % sector)
                stat_proc_states = tuple(statistical_identity(state) for state in proc_states)
                if (stat_ii_list != [k for k in range(nincoming+1, nexternal+1)
                                    if stat_proc_states[k-1] == stat_proc_states[i-1]] or
                    (j > nincoming and stat_jj_list !=
                     [k for k in range(nincoming+1, nexternal+1)
                      if stat_proc_states[k-1] == stat_proc_states[j-1]])):
                    raise MadGraph5Error('Different FKS statistical factors in grouped '
                                         'subprocesses of sector %d; separate these processes' % sector)
            symmetry.append((fac_i, fac_j, sector_born_iden, real_iden))
            orbit = []
            for ii in ii_list:
                for jj in jj_list:
                    if ii == jj:
                        continue
                    # p_native(:,leg) = p_outer(:,perm(leg)). Locate jj
                    # AFTER the first swap so overlapping swaps remain bijective.
                    perm = list(range(1, nexternal+1))
                    perm[i-1], perm[ii-1] = perm[ii-1], perm[i-1]
                    pos = perm.index(jj)
                    perm[j-1], perm[pos] = perm[pos], perm[j-1]
                    if (sorted(perm) != list(range(1, nexternal+1)) or
                        perm[:nincoming] != list(range(1, nincoming+1)) or
                        any(states[k] != states[label-1] for k, label in enumerate(perm)) or
                        perm[i-1] != ii or perm[j-1] != jj):
                        raise MadGraph5Error('Invalid MC permutation in FKS sector %d' % sector)
                    # The existing native evaluator already handles the full
                    # splitting-order/extra-Born content of a fixed pair. Two
                    # retained representatives covering that same ordered pair
                    # would double its real term; never resolve this with seen().
                    if any(row[1:3] == (ii, jj) for row in groups[group]):
                        raise MadGraph5Error('Overlapping MC history (%d,%d) in FKS '
                                             'sector %d; ambiguous Born/splitting identity' %
                                             (ii, jj, sector))
                    row = (sector, ii, jj, perm)
                    groups[group].append(row)
                    orbit.append(row)
            # Statistical photon compensation may exceed the strict identity
            # orbit. Only safe label permutations belong in this history list.
            if len(orbit) != len(ii_list) * (len(jj_list) - int(i in jj_list)) or not orbit:
                raise MadGraph5Error('Incorrect MC orbit size in FKS sector %d' % sector)

        # No real correction: retain the fake LO-only sector, but no MC histories.
        if not infos:
            symmetry = [(1, 1, born_iden, born_iden)]
        lines = ['C Generated statistical factors: no initial spin/colour averages.',
                 'INTEGER FKS_FAC_I_D(%d),FKS_FAC_J_D(%d)' %
                 (len(symmetry), len(symmetry)),
                 'DOUBLE PRECISION FKS_IDEN_BORN_D(%d),FKS_IDEN_REAL_D(%d)' %
                 (len(symmetry), len(symmetry))]
        for column, name in enumerate(('FKS_FAC_I_D', 'FKS_FAC_J_D',
                                       'FKS_IDEN_BORN_D', 'FKS_IDEN_REAL_D')):
            fmt = '%d' if column < 2 else '%dd0'
            lines.append('DATA %s / %s /' %
                         (name, ', '.join(fmt % row[column] for row in symmetry)))
        # Extra Born counterterms use the primary Born statistical convention;
        # see get_den_factor_lines(). Do not substitute their raw denominators.
        lines.append('C I_B follows get_den_factor_lines, including extra Borns.')
        writers.FortranWriter('fks_symmetry.inc').writelines(lines)

        # fks_j_from_i can refer to a Born in ANOTHER P* directory. Such a
        # history cannot be evaluated by this directory's sborn. Flag this
        # explicitly for the hatted-H driver; fixed-order export still works.
        missing_pairs = [allowed - set(row[1:3] for row in group)
                         for allowed, group in zip(allowed_pairs, groups)]
        rows = []
        starts, ends = [], []
        for group in groups:
            starts.append(len(rows)+1)
            rows.extend(group)
            ends.append(len(rows))
        for index, (sector, ii, jj, perm) in enumerate(rows, 1):
            fks_info = infos[sector-1]['fks_info']
            if (ii, jj) == (fks_info['i'], fks_info['j']):
                native_rows[sector-1] = index
        if any(index == 0 for index in native_rows):
            raise MadGraph5Error('Missing native MC history')
        size = max(len(rows), 1)
        lines = ['C Ordered MC histories; each row has UNIT multiplicity.',
                 'C NATIVE points to fks_info.inc: Born, orders and colour basis.',
                 'C Both gg orientations are kept; native fks_Hij supplies eta.',
                 'INTEGER MC_HIST_COUNT,MC_HIST_POS',
                 'PARAMETER (MC_HIST_COUNT=%d)' % len(rows),
                 'INTEGER MC_HIST_FIRST(%d),MC_HIST_LAST(%d),MC_HIST_OWN(%d)' %
                 (len(symmetry), len(symmetry), len(symmetry)),
                 'LOGICAL MC_HIST_COMPLETE(%d)' % len(symmetry),
                 'INTEGER MC_HIST_NATIVE(%d),MC_HIST_I(%d),MC_HIST_J(%d)' %
                 (size, size, size),
                 'INTEGER MC_HIST_PERM(NEXTERNAL,%d)' % size]
        for name, values in (
                ('MC_HIST_FIRST', [starts[g] for g in sector_groups] or [1]),
                ('MC_HIST_LAST', [ends[g] for g in sector_groups] or [0]),
                ('MC_HIST_OWN', native_rows or [0])):
            lines.append('DATA %s / %s /' % (name, ', '.join(str(v) for v in values)))
        for column, name in enumerate(('MC_HIST_NATIVE', 'MC_HIST_I', 'MC_HIST_J')):
            lines.append('DATA %s / %s /' %
                         (name, ', '.join(str(row[column]) for row in rows) or '0'))
        lines.append('DATA MC_HIST_COMPLETE / %s /' %
                     (', '.join('.false.' if missing_pairs[g] else '.true.'
                                for g in sector_groups) or '.true.'))
        for sector, group in enumerate(sector_groups, 1):
            if missing_pairs[group]:
                lines.append('C Sector %d needs histories from another Born context: %s' %
                             (sector, ', '.join('(%d,%d)' % pair
                                               for pair in sorted(missing_pairs[group]))))
        for index, (sector, ii, jj, perm) in enumerate(rows, 1):
            info = infos[sector-1]
            native = info['fks_info']
            lines.append('C History %d: native %d, real ME %d, father %d (PDG %d),' %
                         (index, sector, info['n_me'], native['ij'], native['ij_id']))
            lines.append('C primary Born 0, extra Born %d, splitting %s.' %
                         (native['extra_cnt_index']+1, '/'.join(native['splitting_type'])))
            lines.append('DATA (MC_HIST_PERM(MC_HIST_POS,%d),MC_HIST_POS=1,NEXTERNAL) / %s /' %
                         (index, ', '.join(str(label) for label in perm)))
        if not rows:
            lines.append('DATA MC_HIST_PERM / %d*0 /' % nexternal)
        writers.FortranWriter('mc_histories.inc').writelines(lines)

 
    #===============================================================================
    # write_pdf_file
    #===============================================================================
    def write_pdf_file(self, writer, matrix_element, n, fortran_model):
        #test written
        """Write the auto_dsig.f file for MadFKS, which contains 
          pdf call information"""
    
        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0
    
        nexternal, ninitial = matrix_element.get_nexternal_ninitial()
    
        if ninitial < 1 or ninitial > 2:
            raise writers.FortranWriter.FortranWriterError("""Need ninitial = 1 or 2 to write auto_dsig file""")
    
        replace_dict = {}

        replace_dict['N_me'] = n
    
        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines
    
        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines
    
        pdf_vars, pdf_data, pdf_lines, eepdf_vars = \
                self.get_pdf_lines_mir(matrix_element, ninitial, False, False)
        replace_dict['pdf_vars'] = pdf_vars
        replace_dict['ee_comp_vars'] = eepdf_vars
        replace_dict['pdf_data'] = pdf_data
        replace_dict['pdf_lines'] = pdf_lines
        replace_dict['photon_pdf_declaration'] = (
            'DOUBLE PRECISION PHOTONPDFSQUARE'
            if 'PHOTONPDFSQUARE(' in pdf_lines.upper() else '')

        file = open(os.path.join(_file_path, \
                          'iolibs/template_files/parton_lum_n_fks.inc')).read()
        file = file % replace_dict
    
        # Write the file
        writer.writelines(file)



    #===============================================================================
    # write_coloramps_file
    #===============================================================================
    def write_coloramps_file(self, writer, mapconfigs, me, fortran_model):
        """Write the coloramps.inc file for MadEvent"""

        lines = []
        lines.append( "logical icolamp(%d,%d,1)" % \
                        (max([len(list(me.get('color_basis').keys())), 1]),
                         len(mapconfigs)))

        lines += self.get_icolamp_lines(mapconfigs, me, 1)
    
        # Write the file
        writer.writelines(lines)
    
        return True


    #===============================================================================
    # write_leshouche_file_list
    #===============================================================================
    def write_born_leshouche_file(self, writer, me, fortran_model):
        """Write the leshouche.inc file for MG4"""
    
        # Extract number of external particles
        (nexternal, ninitial) = me.get_nexternal_ninitial()
    
        lines = []

        for iproc, proc in enumerate(me.get('processes')):
            legs = proc.get_legs_with_decays()
            lines.append("DATA (IDUP(i,%d),i=1,%d)/%s/" % \
                         (iproc + 1, nexternal,
                          ",".join([str(l.get('id')) for l in legs])))
            for i in [1, 2]:
                lines.append("DATA (MOTHUP(%d,i,%3r),i=1,%2r)/%s/" % \
                         (i, iproc + 1, nexternal,
                          ",".join([ "%3r" % 0 ] * ninitial + \
                                   [ "%3r" % i ] * (nexternal - ninitial))))
    
            # Here goes the color connections corresponding to the JAMPs
            # Only one output, for the first subproc!
            if iproc == 0:
                # If no color basis, just output trivial color flow
                if not me.get('color_basis'):
                    for i in [1, 2]:
                        lines.append("DATA (ICOLUP(%d,i,  1),i=1,%2r)/%s/" % \
                                 (i, nexternal,
                                  ",".join([ "%3r" % 0 ] * nexternal)))
                    color_flow_list = []
    
                else:
                    # First build a color representation dictionary
                    repr_dict = {}
                    for l in legs:
                        repr_dict[l.get('number')] = \
                            proc.get('model').get_particle(l.get('id')).get_color()\
                            * (-1)**(1+l.get('state'))
                    # Get the list of color flows
                    color_flow_list = \
                        me.get('color_basis').color_flow_decomposition(repr_dict, ninitial)
                    # And output them properly
                    for cf_i, color_flow_dict in enumerate(color_flow_list):
                        for i in [0, 1]:
                            lines.append("DATA (ICOLUP(%d,i,%3r),i=1,%2r)/%s/" % \
                                 (i + 1, cf_i + 1, nexternal,
                                  ",".join(["%3r" % color_flow_dict[l.get('number')][i] \
                                            for l in legs])))

        lines.append("INTEGER IPROC_BORN")
        lines.append("PARAMETER (IPROC_BORN=%d)"%(iproc+1))
        # Write the file
        writer.writelines(lines)
    
        return len(color_flow_list)


    #===============================================================================
    # write_born_conf_file
    #===============================================================================
    def write_born_conf_file(self, writer, me, fortran_model):
        """Write the configs.inc file for the list of born matrix-elements"""
    
        # Extract number of external particles
        (nexternal, ninitial) = me.get_nexternal_ninitial()
        model = me.get('processes')[0].get('model')
        lines = ['', 'C Here are the congifurations']
        lines_P = ['', 'C Here are the propagators']
        lines_BW = ['', 'C Here are the BWs']
    
        iconfig = 0
    
        iconfig_list = []
        mapconfigs_list = [] 
        s_and_t_channels_list = []
        nschannels = []
    
        particle_dict = me.get('processes')[0].get('model').\
                        get('particle_dict')

        booldict = {True: '.false.', False: '.false'} 

        max_leg_number = 0

        ######first get the configurations
        s_and_t_channels = []
        mapconfigs = []
        lines.extend(['C     %s' % proc.nice_string() for proc in me.get('processes')])
        base_diagrams = me.get('base_amplitude').get('diagrams')
        minvert = min([max([len(vert.get('legs')) for vert in \
                            diag.get('vertices')]) for diag in base_diagrams])

        for idiag, diag in enumerate(base_diagrams):
            if any([len(vert.get('legs')) > minvert for vert in
                    diag.get('vertices')]):
                # Only 3-vertices allowed in configs.inc
                continue
            iconfig = iconfig + 1
            helas_diag = me.get('diagrams')[idiag]
            mapconfigs.append(helas_diag.get('number'))
            lines.append("# Diagram %d, Amplitude %d" % \
                         (helas_diag.get('number'),helas_diag.get('amplitudes')[0]['number']))
            # Correspondence between the config and the amplitudes
            lines.append("data mapconfig(%4d)/%4d/" % (iconfig,
                                                     helas_diag.get('amplitudes')[0]['number']))
    
            # Need to reorganize the topology so that we start with all
            # final state external particles and work our way inwards
            schannels, tchannels = helas_diag.get('amplitudes')[0].\
                                         get_s_and_t_channels(ninitial, model, 990)
    
            s_and_t_channels.append([schannels, tchannels])
    
            # Write out propagators for s-channel and t-channel vertices
            allchannels = schannels
            if len(tchannels) > 1:
                # Write out tchannels only if there are any non-trivial ones
                allchannels = schannels + tchannels
    
            for vert in allchannels:
                daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                last_leg = vert.get('legs')[-1]
                lines.append("data (iforest(ifr,%3d,%4d),ifr=1,%d)/%s/" % \
                             (last_leg.get('number'), iconfig, len(daughters),
                              ",".join(["%3d" % d for d in daughters])))
                if vert in schannels:
                    lines.append("data sprop(%4d,%4d)/%8d/" % \
                                 (last_leg.get('number'), iconfig,
                                  last_leg.get('id')))
                elif vert in tchannels[:-1]:
                    lines.append("data tprid(%4d,%4d)/%8d/" % \
                                 (last_leg.get('number'), iconfig,
                                  abs(last_leg.get('id'))))

                max_leg_number = min(max_leg_number,last_leg.get('number'))

        ##### Write out number of configs
        lines.append("# Number of configs")
        lines.append("data mapconfig(0)/%4d/" % (iconfig))

        ######finally the BWs
        for iconf, config in enumerate(s_and_t_channels):
            schannels = config[0]
            nschannels.append(len(schannels))
            for vertex in schannels:
                # For the resulting leg, pick out whether it comes from
                # decay or not, as given by the from_group flag
                leg = vertex.get('legs')[-1]
                lines_BW.append("data gForceBW(%d,%d)/%s/" % \
                             (leg.get('number'), iconf + 1,
                              booldict[leg.get('from_group')]))

        #lines for the declarations
        firstlines = []
        firstlines.append('integer ifr')
        firstlines.append('integer lmaxconfigsb_used\nparameter (lmaxconfigsb_used=%d)' % iconfig)
        firstlines.append('integer max_branchb_used\nparameter (max_branchb_used=%d)' % -max_leg_number)
        firstlines.append('integer mapconfig(0 : lmaxconfigsb_used)')
        firstlines.append('integer iforest(2, -max_branchb_used:-1, lmaxconfigsb_used)')
        firstlines.append('integer sprop(-max_branchb_used:-1, lmaxconfigsb_used)')
        firstlines.append('integer tprid(-max_branchb_used:-1, lmaxconfigsb_used)')
        firstlines.append('logical gforceBW(-max_branchb_used : -1, lmaxconfigsb_used)')
    
        # Write the file
        writer.writelines(firstlines + lines + lines_BW)
    
        return iconfig, mapconfigs, s_and_t_channels


    #===============================================================================
    # write_born_props_file
    #===============================================================================
    def write_born_props_file(self, writer, me, s_and_t_channels, fortran_model):
        """Write the configs.inc file for the list of born matrix-elements"""
    
        # Extract number of external particles
        lines_P = ['', 'C Here are the propagators']
    
        particle_dict = me.get('processes')[0].get('model').\
                        get('particle_dict')

        for iconf, configs in enumerate(s_and_t_channels):
            for vertex in configs[0] + configs[1][:-1]:
                leg = vertex.get('legs')[-1]
                if leg.get('id') not in particle_dict:
                    # Fake propagator used in multiparticle vertices
                    mass = 'zero'
                    width = 'zero'
                    pow_part = 0
                else:
                    particle = particle_dict[leg.get('id')]
                    # Get mass
                    if particle.get('mass').lower() == 'zero':
                        mass = particle.get('mass')
                    else:
                        mass = "abs(%s)" % particle.get('mass')
                    # Get width
                    if particle.get('width').lower() == 'zero':
                        width = particle.get('width')
                    else:
                        width = "abs(%s)" % particle.get('width')
    
                    pow_part = 1 + int(particle.is_boson())
    
                lines_P.append("pmass(%3d,%4d)  = %s" % \
                             (leg.get('number'), iconf + 1, mass))
                lines_P.append("pwidth(%3d,%4d) = %s" % \
                             (leg.get('number'), iconf + 1, width))
                lines_P.append("pow(%3d,%4d) = %d" % \
                             (leg.get('number'), iconf + 1, pow_part))

        # Write the file
        writer.writelines(lines_P)

    
    
    #===============================================================================
    # write_dname_file
    #===============================================================================
    def write_dname_file(self, writer, matrix_element, fortran_model):
        """Write the dname.mg file for MG4"""
    
        line = "DIRNAME=P%s" % \
               matrix_element.get('processes')[0].shell_string()
    
        # Write the file
        writer.write(line + "\n")
    
        return True

    
    #===============================================================================
    # write_iproc_file
    #===============================================================================
    def write_iproc_file(self, writer, me_number):
        """Write the iproc.dat file for MG4"""
    
        line = "%d" % (me_number + 1)
    
        # Write the file
        for line_to_write in writer.write_line(line):
            writer.write(line_to_write)
        return True

    
    #===============================================================================
    # Helper functions
    #===============================================================================


    #===============================================================================
    # get_fks_j_from_i_lines
    #===============================================================================

    def get_fks_j_from_i_lines(self, me, i = 0, fks_j_from_i = None): #test written
        """generate the lines for fks.inc describing initializing the
        fks_j_from_i array (by default the one of me; a grouped sector passes
        the pairs of its physical row, see fks_common.physical_fks_j_from_i)"""
        lines = []
        if fks_j_from_i is None:
            fks_j_from_i = me.fks_j_from_i
        if not me.isfinite:
            for ii, js in fks_j_from_i.items():
                if js:
                    lines.append('DATA (FKS_J_FROM_I_D(%d, %d, JPOS), JPOS = 0, %d)  / %d, %s /' \
                             % (i, ii, len(js), len(js), ', '.join(["%d" % j for j in js])))
        else:
            lines.append('DATA (FKS_J_FROM_I_D(%d, JPOS), JPOS = 0, %d)  / %d, %s /' \
                     % (2, 1, 1, '1'))
        lines.append('')

        return lines


    #===============================================================================
    # get_leshouche_lines
    #===============================================================================
    def get_leshouche_lines(self, matrix_element, ime, physical_rows=None):
        #test written
        """Write the leshouche.inc file for MG4.

        Grouped FKS output exports one class of physical rows with identical
        matrix elements per ``NFKSPROCESS`` (``physical_rows``, the
        representative first). Its IDUP_D rows, one per IPROC, must contain
        these physical PDGs, not the merged pseudo-PDGs carried by the
        topology process used to generate the matrix element.
        """
    
        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
    
        lines = []
        processes = matrix_element.get('processes')
        if physical_rows is not None:
            for pdgs in physical_rows:
                if len(pdgs) != nexternal:
                    raise fks_common.FKSProcessError(
                        'Physical Les Houches row has %d PDGs, expected %d' %
                        (len(pdgs), nexternal))
            # The rows share the topology process's mothers/color flows.
            processes = [processes[0]] * len(physical_rows)
        for iproc, proc in enumerate(processes):
            legs = proc.get_legs_with_decays()
            pdgs = (physical_rows[iproc] if physical_rows is not None else
                    [leg.get('id') for leg in legs])
            lines.append("I   %4d   %4d       %s" % \
                         (ime, iproc + 1,
                          " ".join(str(pdg) for pdg in pdgs)))
            for i in [1, 2]:
                lines.append("M   %4d   %4d   %4d      %s" % \
                         (ime, i, iproc + 1,
                          " ".join([ "%3d" % 0 ] * ninitial + \
                                   [ "%3d" % i ] * (nexternal - ninitial))))
    
            # Here goes the color connections corresponding to the JAMPs
            # Only one output, for the first subproc!
            if iproc == 0:
                # If no color basis, just output trivial color flow
                if not matrix_element.get('color_basis'):
                    for i in [1, 2]:
                        lines.append("C   %4d   %4d   1      %s" % \
                                 (ime, i, 
                                  " ".join([ "%3d" % 0 ] * nexternal)))
                    color_flow_list = []
                    nflow = 1
    
                else:
                    # First build a color representation dictionary
                    repr_dict = {}
                    for l in legs:
                        repr_dict[l.get('number')] = \
                            proc.get('model').get_particle(l.get('id')).get_color()\
                            * (-1)**(1+l.get('state'))
                    # Get the list of color flows
                    color_flow_list = \
                        matrix_element.get('color_basis').color_flow_decomposition(repr_dict,
                                                                                   ninitial)
                    # And output them properly
                    for cf_i, color_flow_dict in enumerate(color_flow_list):
                        for i in [0, 1]:
                            lines.append("C   %4d   %4d   %4d      %s" % \
                                 (ime, i + 1, cf_i + 1,
                                  " ".join(["%3d" % color_flow_dict[l.get('number')][i] \
                                            for l in legs])))

                    nflow = len(color_flow_list)

        nproc = len(processes)
    
        return lines, nproc, nflow


    def get_leshouche_lines_dummy(self, matrix_element, ime):
        #test written
        """As get_leshouche_lines, but for 'fake' real emission processes (LOonly
        In this case, write born color structure times ij -> i,j splitting)
        """

        bornproc = matrix_element.get('processes')[0]
        colors = [l.get('color') for l in bornproc.get('legs')] 

        fks_i = len(colors)
        # use the last colored particle if it exists, or 
        # just the last
        fks_j=1
        for cpos, col in enumerate(colors):
            if col != 1:
                fks_j = cpos+1
    
        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nexternal+=1 # remember, in this case matrix_element is born
    
        lines = []
        for iproc, proc in enumerate(matrix_element.get('processes')):
            # add the fake extra leg
            legs = proc.get_legs_with_decays() + \
                   [fks_common.FKSLeg({'id': -21,
                                       'number': nexternal,
                                       'state': True,
                                       'fks': 'i',
                                       'color': 8,
                                       'charge': 0.,
                                       'massless': True,
                                       'spin': 3,
                                       'is_part': True,
                                       'self_antipart': True})]
                                        
            lines.append("I   %4d   %4d       %s" % \
                         (ime, iproc + 1,
                          " ".join([str(l.get('id')) for l in legs])))
            for i in [1, 2]:
                lines.append("M   %4d   %4d   %4d      %s" % \
                         (ime, i, iproc + 1,
                          " ".join([ "%3d" % 0 ] * ninitial + \
                                   [ "%3d" % i ] * (nexternal - ninitial))))
    
            # Here goes the color connections corresponding to the JAMPs
            # Only one output, for the first subproc!
            if iproc == 0:
                # If no color basis, just output trivial color flow
                if not matrix_element.get('color_basis'):
                    for i in [1, 2]:
                        lines.append("C   %4d   %4d   1      %s" % \
                                 (ime, i, 
                                  " ".join([ "%3d" % 0 ] * nexternal)))
                    color_flow_list = []
                    nflow = 1
    
                else:
                    # in this case the last particle (-21) has two color indices
                    # and it has to be emitted by j_fks
                    # First build a color representation dictionary
                    repr_dict = {}
                    for l in legs[:-1]:
                        repr_dict[l.get('number')] = \
                            proc.get('model').get_particle(l.get('id')).get_color()\
                            * (-1)**(1+l.get('state'))
                    # Get the list of color flows
                    color_flow_list = \
                        matrix_element.get('color_basis').color_flow_decomposition(repr_dict,
                                                                                   ninitial)
                    # And output them properly
                    for cf_i, color_flow_dict in enumerate(color_flow_list):
                        # we have to add the extra leg (-21), linked to the j_fks leg
                        # first, find the maximum color label
                        maxicol = max(sum(list(color_flow_dict.values()), []))
                        #then, replace the color labels
                        if color_flow_dict[fks_j][0] == 0:
                            anti = True
                            icol_j = color_flow_dict[fks_j][1]
                        else:
                            anti = False
                            icol_j = color_flow_dict[fks_j][0]

                        if anti:
                            color_flow_dict[nexternal] = (maxicol + 1, color_flow_dict[fks_j][1])
                            color_flow_dict[fks_j][1] = maxicol + 1
                        else:
                            color_flow_dict[nexternal] = (color_flow_dict[fks_j][0], maxicol + 1) 
                            color_flow_dict[fks_j][0] = maxicol + 1

                        for i in [0, 1]:
                            lines.append("C   %4d   %4d   %4d      %s" % \
                                 (ime, i + 1, cf_i + 1,
                                  " ".join(["%3d" % color_flow_dict[l.get('number')][i] \
                                            for l in legs])))

                    nflow = len(color_flow_list)

        nproc = len(matrix_element.get('processes'))
    
        return lines, nproc, nflow


    @staticmethod
    def get_flavor_denominator_factors(matrix_element, physical_rows=None,
                                       normalization_process=None):
        """Return the denominator for each physical matrix-element row.

        Members of one merged topology share initial spin/color averages but
        can have different final-state identical-particle factors.  Rebuild a
        physical process for each row rather than inheriting the representative
        pseudo-particle factor.
        """

        if physical_rows is None:
            physical_rows = matrix_element.get_external_flavors(
                return_pdgs=True)[1]
        if normalization_process is None:
            normalization_process = matrix_element.get('processes')[0]
        base_denominator = (matrix_element.get_denominator_factor() //
                            matrix_element['identical_particle_factor'])
        factors = []
        for physical_pdgs in physical_rows:
            physical_process = copy.deepcopy(normalization_process)
            for leg, pdg in zip(
                    physical_process.get_legs_with_decays(), physical_pdgs):
                leg.set('id', pdg)
            factors.append(
                base_denominator *
                physical_process.identical_particle_factor())
        return factors

    #===============================================================================
    # get_den_factor_lines
    #===============================================================================
    def get_den_factor_lines(self, fks_born, born_me=None,
                             resolve_virtual=True):
        """returns the lines with the information on the denominator keeping care
        of the identical particle factors in the various real emissions
        If born_me is provided, it is used instead of fksborn.born_me"""
        
        compensate = True
        if not born_me:
            born_me = fks_born.born_me
            compensate = False
    
        lines = []
        info_list = fks_born.get_fks_info_list(
            resolve_virtual=resolve_virtual)
        if info_list:
            # if the reals have been generated, fill with the corresponding average factor
            lines.append('INTEGER IDEN_VALUES(%d)' % len(info_list))
            if any(info.get('flavor_class') for info in info_list):
                born_process = fks_born.born_me.get('processes')[0]
                physical_rows = [info['flavor_class']['born_pdgs']
                                 for info in info_list]
                factors = self.get_flavor_denominator_factors(
                    born_me, physical_rows=physical_rows,
                    normalization_process=born_process)
                lines.append('DATA IDEN_VALUES /' +
                             ', '.join('%d' % factor
                                       for factor in factors) + '/')
            elif not compensate:
                lines.append('DATA IDEN_VALUES /' + \
                             ', '.join(['%d' % ( 
                             born_me.get_denominator_factor()) \
                             for info in info_list]) + '/')
            else:
                lines.append('DATA IDEN_VALUES /' + \
                             ', '.join(['%d' % ( 
                             born_me.get_denominator_factor() / \
                                     born_me['identical_particle_factor'] * \
                                     fks_born.born_me['identical_particle_factor']) \
                             for info in info_list]) + '/')
        else:
            # otherwise use the born
            lines.append('INTEGER IDEN_VALUES(1)')
            lines.append('DATA IDEN_VALUES / %d /' \
                    % fks_born.born_me.get_denominator_factor())

        return lines


    #===============================================================================
    # get_ij_lines
    #===============================================================================
    def get_ij_lines(self, fks_born, resolve_virtual=True):
        """returns the lines with the information on the particle number of the born 
        that splits"""
        info_list = fks_born.get_fks_info_list(
            resolve_virtual=resolve_virtual)
        lines = []
        if info_list:
            # if the reals have been generated, fill with the corresponding value of ij if
            # ij is massless, or with 0 if ij is massive (no collinear singularity)
            ij_list = [info['fks_info']['ij']if \
                    fks_born.born_me['processes'][0]['legs'][info['fks_info']['ij']-1]['massless'] \
                    else 0 for info in info_list]
            lines.append('INTEGER IJ_VALUES(%d)' % len(info_list))
            lines.append('DATA IJ_VALUES /' + ', '.join(['%d' % ij for ij in ij_list]) + '/')
        else:
            #otherwise just put zero
            lines.append('INTEGER IJ_VALUES(1)')
            lines.append('DATA IJ_VALUES / 0 /')

        return lines


    def get_pdf_lines_mir(self, matrix_element, ninitial, subproc_group = False,\
                          mirror = False): #test written
        """Generate the PDF lines for the auto_dsig.f file"""

        processes = matrix_element.get('processes')
        model = processes[0].get('model')

        if model.get('merged_particles') and not subproc_group:
            return self.get_grouped_pdf_lines_mir(ninitial, mirror=mirror)

        pdf_definition_lines = ""
        ee_pdf_definition_lines = ""
        pdf_data_lines = ""
        pdf_lines = ""

        if ninitial == 1:
            pdf_lines = "PD(0) = 0d0\nIPROC = 0\n"
            for i, proc in enumerate(processes):
                process_line = proc.base_string()
                pdf_lines = pdf_lines + "IPROC=IPROC+1 ! " + process_line
                pdf_lines = pdf_lines + "\nPD(IPROC) = 1d0\n"
                pdf_lines = pdf_lines + "\nPD(0)=PD(0)+PD(IPROC)\n"
        else:
            # Pick out all initial state particles for the two beams
            initial_states = [sorted(list(set([p.get_initial_pdg(1) for \
                                               p in processes]))),
                              sorted(list(set([p.get_initial_pdg(2) for \
                                               p in processes])))]

            # Prepare all variable names
            pdf_codes = dict([(p, model.get_particle(p).get_name()) for p in \
                              sum(initial_states,[])])
            for key,val in pdf_codes.items():
                pdf_codes[key] = val.replace('~','x').replace('+','p').replace('-','m')

            # Set conversion from PDG code to number used in PDF calls
            pdgtopdf = {21: 0, 22: 7, -11: -8, 11: 8, -13: -9, 13: 9, -15: -10, 15: 10}
            # Fill in missing entries of pdgtopdf
            for pdg in sum(initial_states,[]):
                if not pdg in pdgtopdf and not pdg in list(pdgtopdf.values()):
                    pdgtopdf[pdg] = pdg
                elif pdg not in pdgtopdf and pdg in list(pdgtopdf.values()):
                    # If any particle has pdg code 7, we need to use something else
                    pdgtopdf[pdg] = 6000000 + pdg

            # Get PDF variable declarations for all initial states
            for i in [0,1]:
                pdf_definition_lines += "DOUBLE PRECISION " + \
                                       ",".join(["%s%d" % (pdf_codes[pdg],i+1) \
                                                 for pdg in \
                                                 initial_states[i]]) + \
                                                 "\n"
                ee_pdf_definition_lines += "DOUBLE PRECISION " + \
                                       ",".join(["%s%d_components(n_ee)" % (pdf_codes[pdg],i+1) \
                                                 for pdg in \
                                                 initial_states[i]]) + \
                                                 "\n"

            # Get PDF data lines for all initial states
            for i in [0,1]:
                pdf_data_lines += "DATA " + \
                                       ",".join(["%s%d" % (pdf_codes[pdg],i+1) \
                                                 for pdg in initial_states[i]]) + \
                                                 "/%d*1D0/" % len(initial_states[i]) + \
                                                 "\n"

            # Get PDF lines for UPC (non-factorized PDF)
            if 22 in initial_states[0] and 22 in initial_states[1]:
                if subproc_group:
                    pdf_lines = pdf_lines + \
                        "IF (ABS(LPP(IB(1))).EQ.2.AND.ABS(LPP(IB(2))).EQ.2.AND.(PDLABEL(1:2).EQ.'ed'.OR.PDLABEL(1:2).EQ.'ch'))THEN\n"
                    pdf_lines = pdf_lines + \
                        ("%s%d=PHOTONPDFSQUARE(XBK(IB(1)),XBK(IB(2)))\n%s%d=DSQRT(%s%d)\n%s%d=%s%d\n") % \
                        (pdf_codes[22],1,pdf_codes[22],2,pdf_codes[22],1,pdf_codes[22],1,pdf_codes[22],2)
                else:
                    pdf_lines = pdf_lines + \
                        "IF (ABS(LPP(1)).EQ.2.AND.ABS(LPP(2)).EQ.2.AND.(PDLABEL(1:2).EQ.'ed'.OR.PDLABEL(1:2).EQ.'ch'))THEN\n"
                    pdf_lines = pdf_lines + \
                        ("%s%d=PHOTONPDFSQUARE(XBK(1),XBK(2))\n%s%d=DSQRT(%s%d)\n%s%d=%s%d\n") % \
                        (pdf_codes[22],1,pdf_codes[22],2,pdf_codes[22],1,pdf_codes[22],1,pdf_codes[22],2)
                pdf_lines = pdf_lines + "ELSE\n"

            # Get PDF values for the different initial states
            for i, init_states in enumerate(initial_states):
                if not mirror:
                    ibeam = i + 1
                else:
                    ibeam = 2 - i
                if subproc_group:
                    pdf_lines = pdf_lines + \
                           "IF (ABS(LPP(IB(%d))).GE.1) THEN\n" \
                                 % (ibeam)
                else:
                    pdf_lines = pdf_lines + \
                           "IF (ABS(LPP(%d)) .GE. 1) THEN\n" \
                                 % (ibeam)

#                for iproc, initial_state in enumerate(init_states):
                for initial_state in init_states:
                    if initial_state in list(pdf_codes.keys()):
                        if subproc_group:
                            if abs(pdgtopdf[initial_state]) <= 10:  
                                pdf_lines = pdf_lines + \
                                     ("%s%d=PDG2PDF(LPP(IB(%d)),%d, IB(%d)," + \
                                         "XBK(IB(%d)),DSQRT(Q2FACT(%d)))\n" + \
                                     "IF ((ABS(LPP(%d)).EQ.4.or.ABS(LPP(%d)).EQ.3).and.pdlabel.ne.'none') %s%d_components(1:n_ee) = ee_components(1:n_ee)\n") % \
                                         (
                                           pdf_codes[initial_state], i + 1, ibeam, pdgtopdf[initial_state], ibeam,
                                          ibeam, ibeam,
                                          ibeam, ibeam, pdf_codes[initial_state], ibeam)
                            else:
                                # setting other partons flavours outside quark, gluon, photon to be 0d0
                                pdf_lines = pdf_lines + \
                                    ("c settings other partons flavours outside quark, gluon, photon to 0d0\n" + \
                                     "%s%d=0d0\n") % \
                                         (pdf_codes[initial_state],i + 1)                                
                        else:
                            if abs(pdgtopdf[initial_state]) <= 10:  
                                pdf_lines = pdf_lines + \
                                     ("%s%d=PDG2PDF(LPP(%d),%d,%d," + \
                                         "XBK(%d),DSQRT(Q2FACT(%d)))\n" + \
                                     "IF ((ABS(LPP(%d)).EQ.4.or.ABS(LPP(%d)).EQ.3).and.pdlabel.ne.'none') %s%d_components(1:n_ee) = ee_components(1:n_ee)\n") % \
                                         (
                                           pdf_codes[initial_state], i + 1, ibeam, pdgtopdf[initial_state], ibeam,
                                          ibeam, ibeam,
                                          ibeam, ibeam, pdf_codes[initial_state], ibeam)
                            else:
                                # setting other partons flavours outside quark, gluon, photon to be 0d0
                                pdf_lines = pdf_lines + \
                                    ("c settings other partons flavours outside quark, gluon, photon to 0d0\n" + \
                                     "%s%d=0d0\n") % \
                                         (pdf_codes[initial_state],i + 1)                                

                pdf_lines = pdf_lines + "ENDIF\n"

            if 22 in initial_states[0] and 22 in initial_states[1]:
                pdf_lines = pdf_lines + "ENDIF\n"

            # Add up PDFs for the different initial state particles
            pdf_lines = pdf_lines + "PD(0) = 0d0\nIPROC = 0\n"
            for proc in processes:
                process_line = proc.base_string()
                pdf_lines = pdf_lines + "IPROC=IPROC+1 ! " + process_line
                pdf_lines = pdf_lines + "\nPD(IPROC) = "
                comp_list = []
                for ibeam in [1, 2]:
                    initial_state = proc.get_initial_pdg(ibeam)
                    if initial_state in list(pdf_codes.keys()):
                        pdf_lines = pdf_lines + "%s%d*" % \
                                    (pdf_codes[initial_state], ibeam)
                        comp_list.append("%s%d" % (pdf_codes[initial_state], ibeam))
                    else:
                        pdf_lines = pdf_lines + "1d0*"
                        comp_list.append("DUMMY")

                # Remove last "*" from pdf_lines
                pdf_lines = pdf_lines[:-1] + "\n"

                # this is for the lepton collisions with electron luminosity 
                # put here "%s%d_components(i_ee)*%s%d_components(i_ee)"
                pdf_lines += "if (ABS(LPP(1)).EQ.ABS(LPP(2)).and. (ABS(LPP(1)).EQ.3.or.ABS(LPP(1)).EQ.4).and.pdlabel.ne.'none')" + \
                             "PD(IPROC)=ee_comp_prod(%s_components,%s_components)\n" % \
                             tuple(comp_list)

        if 'DUMMY_COMPONENTS' in pdf_lines.upper():
            ee_pdf_definition_lines = "DOUBLE PRECISION dummy_components(n_ee)\n" + ee_pdf_definition_lines

        # Remove last line break from pdf_lines
        return pdf_definition_lines[:-1], pdf_data_lines[:-1], pdf_lines[:-1], ee_pdf_definition_lines

    def get_grouped_pdf_lines_mir(self, ninitial=2, mirror=False):
        """Return NLO luminosity code selected by the physical FKS class.

        A grouped topology carries pseudo-PDGs whose names are neither valid
        Fortran identifiers nor valid PDF flavors. An FKS configuration of a
        grouped directory is a class of physical rows with identical matrix
        elements: resolve the incoming PDF codes of each of its rows
        (FKS_ROW_PDG_D) from ``NFKSPROCESS`` at runtime, one IPROC per row,
        instead of creating topology-named scalar variables. The rows of a
        decay have weight one.
        """

        pdf_vars = """INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      INCLUDE 'fks_info.inc'"""
        if ninitial == 1:
            return pdf_vars, '', """IPROC=FKS_NPROC_D(NFKSPROCESS)
      PD(1:IPROC)=1D0
      PD(0)=DBLE(IPROC)""", ''

        pdf_vars += """
      INTEGER FKS_ROW
      INTEGER FKS_PDF_PDG1,FKS_PDF_PDG2
      DOUBLE PRECISION FKS_PDF1,FKS_PDF2"""
        ee_vars = """DOUBLE PRECISION DUMMY_COMPONENTS(N_EE)
      DOUBLE PRECISION FKS_PDF1_COMPONENTS(N_EE)
      DOUBLE PRECISION FKS_PDF2_COMPONENTS(N_EE)"""

        def beam_lines(beam):
            pdf_beam = 3 - beam if mirror else beam
            return """FKS_PDF_PDG%(beam)d=FKS_ROW_PDG_D(NFKSPROCESS,%(beam)d,FKS_ROW)
      IF (FKS_PDF_PDG%(beam)d.EQ.21) THEN
        FKS_PDF_PDG%(beam)d=0
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.22) THEN
        FKS_PDF_PDG%(beam)d=7
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.-11) THEN
        FKS_PDF_PDG%(beam)d=-8
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.11) THEN
        FKS_PDF_PDG%(beam)d=8
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.-13) THEN
        FKS_PDF_PDG%(beam)d=-9
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.13) THEN
        FKS_PDF_PDG%(beam)d=9
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.-15) THEN
        FKS_PDF_PDG%(beam)d=-10
      ELSEIF (FKS_PDF_PDG%(beam)d.EQ.15) THEN
        FKS_PDF_PDG%(beam)d=10
      ENDIF
      FKS_PDF%(beam)d=1D0
      FKS_PDF%(beam)d_COMPONENTS(1:N_EE)=0D0
      IF (ABS(LPP(%(pdf_beam)d)).GE.1) THEN
        IF (ABS(FKS_PDF_PDG%(beam)d).LE.10) THEN
          FKS_PDF%(beam)d=PDG2PDF(LPP(%(pdf_beam)d),
     $      FKS_PDF_PDG%(beam)d,%(pdf_beam)d,
     $      XBK(%(pdf_beam)d),DSQRT(Q2FACT(%(pdf_beam)d)))
          IF ((ABS(LPP(%(pdf_beam)d)).EQ.4.OR.
     $         ABS(LPP(%(pdf_beam)d)).EQ.3)
     $        .AND.PDLABEL.NE.'none')
     $      FKS_PDF%(beam)d_COMPONENTS(1:N_EE)=EE_COMPONENTS(1:N_EE)
        ELSE
          FKS_PDF%(beam)d=0D0
        ENDIF
      ENDIF""" % {'beam': beam, 'pdf_beam': pdf_beam}

        pdf_lines = """PD(0)=0D0
      IPROC=0
      DO FKS_ROW=1,FKS_NPROC_D(NFKSPROCESS)
      IF (FKS_ROW_PDG_D(NFKSPROCESS,1,FKS_ROW).EQ.22.AND.
     $    FKS_ROW_PDG_D(NFKSPROCESS,2,FKS_ROW).EQ.22.AND.
     $    ABS(LPP(1)).EQ.2.AND.ABS(LPP(2)).EQ.2.AND.
     $    (PDLABEL(1:2).EQ.'ed'.OR.PDLABEL(1:2).EQ.'ch')) THEN
        FKS_PDF1=DSQRT(PHOTONPDFSQUARE(XBK(1),XBK(2)))
        FKS_PDF2=FKS_PDF1
      ELSE
%(beam1)s
%(beam2)s
      ENDIF
      IPROC=IPROC+1
      PD(IPROC)=FKS_PDF1*FKS_PDF2
      IF (ABS(LPP(1)).EQ.ABS(LPP(2)).AND.
     $   (ABS(LPP(1)).EQ.3.OR.ABS(LPP(1)).EQ.4).AND.
     $    PDLABEL.NE.'none')
     $  PD(IPROC)=EE_COMP_PROD(FKS_PDF1_COMPONENTS,
     $                         FKS_PDF2_COMPONENTS)
      ENDDO""" % {
            'beam1': beam_lines(1),
            'beam2': beam_lines(2),
        }
        return pdf_vars, '', pdf_lines, ee_vars


    #test written
    def get_color_data_lines_from_color_matrix(self, color_matrix, n=6):
        """Return the color matrix definition lines for the given color_matrix. Split
        rows in chunks of size n."""
    
        if not color_matrix:
            return ["DATA Denom(1)/1/", "DATA (CF(i,1),i=1,1) /1/"]
        else:
            ret_list = []
            my_cs = color.ColorString()
            denominator = min(color_matrix.get_line_denominators())
            ret_list.append("DATA Denom/%i/" % denominator)
            
            for index in range(len(color_matrix._col_basis1)):
                num_list = color_matrix.get_line_numerators(index, denominator)  
                for k in range(0, len(num_list), n):
                    ret_list.append("DATA (CF(i,%3r),i=%3r,%3r) /%s/" % \
                                    (index + 1, k + 1, min(k + n, len(num_list)),
                                     ','.join(["%u" % int(i) for i in num_list[k:k + n]])))
            return ret_list

    #===========================================================================
    # write_maxamps_file
    #===========================================================================
    def write_maxamps_file(self, writer, maxamps, maxflows,
                           maxproc,maxsproc):
        """Write the maxamps.inc file for MG4."""

        file = "       integer    maxamps, maxflow, maxproc, maxsproc\n"
        file = file + "parameter (maxamps=%d, maxflow=%d)\n" % \
               (maxamps, maxflows)
        file = file + "parameter (maxproc=%d, maxsproc=%d)" % \
               (maxproc, maxsproc)

        # Write the file
        writer.writelines(file)

        return True
    
    #===========================================================================
    # write_colors_file
    #===========================================================================
    def write_colors_file(self, writer, matrix_element):
        """Write the get_color.f file for MadEvent, which returns color
        for all particles used in the matrix element."""

        try:
            matrix_elements=matrix_element.real_processes[0].matrix_element
        except IndexError:
            matrix_elements=[matrix_element.born_me]

        if isinstance(matrix_elements, helas_objects.HelasMatrixElement):
            matrix_elements = [matrix_elements]

        model = matrix_elements[0].get('processes')[0].get('model')

        # We need the both particle and antiparticle wf_ids, since the identity
        # depends on the direction of the wf.
        # loop on the real emissions
        wf_ids = set(sum([sum([sum([sum([[wf.get_pdg_code(),wf.get_anti_pdg_code()] \
                              for wf in d.get('wavefunctions')],[]) \
                              for d in me.get('diagrams')],[]) \
                              for me in [real_proc.matrix_element]],[])\
                              for real_proc in matrix_element.real_processes],[]))
        # and also on the born
        wf_ids = wf_ids.union(set(sum([sum([[wf.get_pdg_code(),wf.get_anti_pdg_code()] \
                              for wf in d.get('wavefunctions')],[]) \
                              for d in matrix_element.born_me.get('diagrams')],[])))

        # loop on the real emissions
        leg_ids = set(sum([sum([sum([[l.get('id') for l in \
                                p.get_legs_with_decays()] for p in \
                                me.get('processes')], []) for me in \
                                [real_proc.matrix_element]], []) for real_proc in \
                                matrix_element.real_processes],[]))
        # and also on the born
        leg_ids = leg_ids.union(set(sum([[l.get('id') for l in \
                                p.get_legs_with_decays()] for p in \
                                matrix_element.born_me.get('processes')], [])))
        particle_ids = sorted(list(wf_ids.union(leg_ids)))

        lines = """function get_color(ipdg)
        implicit none
        integer get_color, ipdg

        if(ipdg.eq.%d)then
        get_color=%d
        return
        """ % (particle_ids[0], model.get_particle(particle_ids[0]).get_color())

        for part_id in particle_ids[1:]:
            lines += """else if(ipdg.eq.%d)then
            get_color=%d
            return
            """ % (part_id, model.get_particle(part_id).get_color())
        # Dummy particle for multiparticle vertices with pdg given by
        # first code not in the model
        lines += """else if(ipdg.eq.%d)then
c           This is dummy particle used in multiparticle vertices
            get_color=2
            return
            """ % model.get_first_non_pdg()
        lines += """else
        write(*,*)'Error: No color given for pdg ',ipdg
        stop 1
        return
        endif
        end
        """
        
        lines+= """
        function get_spin(ipdg)
        implicit none
        integer get_spin, ipdg

        if(ipdg.eq.%d)then
        get_spin=%d
        return
        """ % (particle_ids[0], model.get_particle(particle_ids[0]).get('spin'))

        for part_id in particle_ids[1:]:
            lines += """else if(ipdg.eq.%d)then
            get_spin=%d
            return
            """ % (part_id, model.get_particle(part_id).get('spin'))
        # Dummy particle for multiparticle vertices with pdg given by
        # first code not in the model
        lines += """else if(ipdg.eq.%d)then
c           This is dummy particle used in multiparticle vertices
            get_spin=-2
            return
            """ % model.get_first_non_pdg()
        lines += """else
        write(*,*)'Error: No spin given for pdg ',ipdg
        stop 1
        return
        endif
        end
        """
        
        # Write the file
        writer.writelines(lines)

        return True

    #===============================================================================
    # write_props_file
    #===============================================================================
    #test_written
    def write_props_file(self, writer, matrix_element, fortran_model, s_and_t_channels):
        """Write the props.inc file for MadEvent. Needs input from
        write_configs_file. With respect to the parent routine, it has some 
        more specific formats that allow the props.inc file to be read by the 
        link program"""
    
        lines = []
    
        particle_dict = matrix_element.get('processes')[0].get('model').\
                        get('particle_dict')
    
        for iconf, configs in enumerate(s_and_t_channels):
            for vertex in configs[0] + configs[1][:-1]:
                leg = vertex.get('legs')[-1]
                if leg.get('id') not in particle_dict:
                    # Fake propagator used in multiparticle vertices
                    mass = 'zero'
                    width = 'zero'
                    pow_part = 0
                else:
                    particle = particle_dict[leg.get('id')]
                    # Get mass
                    if particle.get('mass').lower() == 'zero':
                        mass = particle.get('mass')
                    else:
                        mass = "abs(%s)" % particle.get('mass')
                    # Get width
                    if particle.get('width').lower() == 'zero':
                        width = particle.get('width')
                    else:
                        width = "abs(%s)" % particle.get('width')
    
                    pow_part = 1 + int(particle.is_boson())
    
                lines.append("pmass(%3d,%4d)  = %s" % \
                             (leg.get('number'), iconf + 1, mass))
                lines.append("pwidth(%3d,%4d) = %s" % \
                             (leg.get('number'), iconf + 1, width))
                lines.append("pow(%3d,%4d) = %d" % \
                             (leg.get('number'), iconf + 1, pow_part))
    
        # Write the file
        writer.writelines(lines)
    
        return True


    #===========================================================================
    # write_subproc
    #===========================================================================
    def write_subproc(self, writer, subprocdir):
        """Append this subprocess to the subproc.mg file for MG4"""

        # Write line to file
        writer.write(subprocdir + "\n")

        return True



#=================================================================================
# Class for using the optimized Loop process
#=================================================================================
class ProcessOptimizedExporterFortranFKS(loop_exporters.LoopProcessOptimizedExporterFortranSA,\
                                         ProcessExporterFortranFKS):
    """Class to take care of exporting a set of matrix elements to
    Fortran (v4) format."""

    jamp_optim = True 

    # The private DP terminal calls are kept without the rendered-source proof.
    # The HELAS graph (get_terminal_wavefunctions) already selects loop
    # wavefunctions read only by CREATE_LOOP_COEFS, i.e. on the diagonal, and
    # this exporter (no subclass, see get_dp_terminal_wavefunctions) renders
    # them from the repository templates, where nothing else reads the loop
    # COMMON.  prepare_dp_terminal_batch must still recognize every producer
    # call, and dp_terminal_selection_is_terminal checks, in the batches of
    # each loop directory, that no updater reads a selected wavefunction and
    # that each reaches CREATE_LOOP_COEFS.  Other template or writer drift in
    # the loop directories, MODEL and DHELAS is caught by the proof in
    # test_export_fks (test_w_nlo_gen_qcd, and test_w_nlo_gen_qcd_mg7 for an
    # --me_exporter=mg7 output), not at every output.  When the proof also
    # scanned the whole export, running it on every V directory was
    # quadratic in the process count.  With
    # loop_optimized_tensor_ops False nothing is selected, so only the dense
    # updaters are written and finalize_dp_terminal_updates does not run.
    dp_terminal_rendered_proof = False

    def finalize(self, *args, **opts):
        ProcessExporterFortranFKS.finalize(self, *args, **opts)
        #export_v4.ProcessExporterFortranSA.finalize(self, *args, **opts)

#===============================================================================
# copy the Template in a new directory.
#===============================================================================
    def copy_fkstemplate(self, model):
        """create the directory run_name as a copy of the MadEvent
        Template, and clean the directory
        For now it is just the same as copy_v4template, but it will be modified
        """
        mgme_dir = self.mgme_dir
        dir_path = self.dir_path
        clean =self.opt['clean']
        
        #First copy the full template tree if dir_path doesn't exit
        if not os.path.isdir(dir_path):
            if not mgme_dir:
                raise MadGraph5Error("No valid MG_ME path given for MG4 run directory creation.")
            logger.info('initialize a new directory: %s' % \
                        os.path.basename(dir_path))
            misc.copytree(os.path.join(mgme_dir, 'Template', 'NLO'), dir_path, True)
            # misc.copytree since dir_path already exists
            misc.copytree(pjoin(self.mgme_dir, 'Template', 'Common'),
                               dir_path)

        elif not os.path.isfile(os.path.join(dir_path, 'TemplateVersion.txt')):
            if not mgme_dir:
                raise MadGraph5Error("No valid MG_ME path given for MG4 run directory creation.")
        try:
            shutil.copy(os.path.join(mgme_dir, 'MGMEVersion.txt'), dir_path)
        except IOError:
            MG5_version = misc.get_pkg_info()
            open(os.path.join(dir_path, 'MGMEVersion.txt'), 'w').write( \
                "5." + MG5_version['version'])
        
        #Ensure that the Template is clean
        if clean:
            logger.info('remove old information in %s' % os.path.basename(dir_path))
            if 'MADGRAPH_BASE' in os.environ:
                subprocess.call([os.path.join('bin', 'internal', 'clean_template'), 
                    '--web'], cwd=dir_path)
            else:
                try:
                    subprocess.call([os.path.join('bin', 'internal', 'clean_template')], \
                                                                       cwd=dir_path)
                except Exception as why:
                    raise MadGraph5Error('Failed to clean correctly %s: \n %s' \
                                                % (os.path.basename(dir_path),why))
            #Write version info
            MG_version = misc.get_pkg_info()
            open(os.path.join(dir_path, 'SubProcesses', 'MGVersion.txt'), 'w').write(
                                                              MG_version['version'])

        # We must link the CutTools to the Library folder of the active Template
        self.link_CutTools(dir_path)
        # We must link the TIR to the Library folder of the active Template
        link_tir_libs=[]
        tir_libs=[]
        tir_include=[]
        for tir in self.all_tir:
            tir_dir="%s_dir"%tir
            libpath=getattr(self,tir_dir)
            libpath = self.link_TIR(os.path.join(self.dir_path, 'lib'),
                                              libpath,"lib%s.a"%tir,tir_name=tir)
            setattr(self,tir_dir,libpath)
            if libpath != "":
                if tir in ['pjfry','ninja','golem', 'samurai','collier','ninjars','tirust']:
                    # We should link dynamically when possible, so we use the original
                    # location of these libraries.
                    copied_ninjars = tir in ('ninjars', 'tirust') and self.dependencies == 'internal'
                    if tir == 'ninjars':
                        from madgraph.various import ninjars_install
                        # Recorded flags are argv words; quote them for the makefile shell.
                        link_tir_libs.extend(shlex.quote(flag) for flag in
                            ninjars_install.pre_link_flags(
                                libpath, getattr(self, 'fortran_compiler', None) or 'gfortran'))
                    if tir == 'tirust':
                        from madgraph.various import tirust_install
                        link_tir_libs.extend(tirust_install.pre_link_flags(libpath))
                    if copied_ninjars:
                        link_tir_libs.append('-L$(LIBDIR) -l' + tir)
                        tir_libs.append('$(LIBDIR)lib' + tir + '.a')
                    else:
                        link_tir_libs.append('-L%s/ -l%s'%(libpath,tir))
                        tir_libs.append('%s/lib%s.%s' % (
                            libpath, tir, 'a' if tir in ('ninjars', 'tirust') else '$(libext)'))
                    if tir == 'ninjars':
                        from madgraph.various import ninjars_install
                        link_tir_libs.extend(shlex.quote(flag) for flag in
                            ninjars_install.native_link_flags(libpath))
                    if tir == 'tirust':
                        from madgraph.various import tirust_install
                        link_tir_libs.extend(tirust_install.native_link_flags(libpath))
                        # Executables live in SubProcesses or its process directories;
                        # shared process libraries live in lib.
                        link_tir_libs.extend(tirust_install.runtime_search_flags(
                            libpath, copied_ninjars))
                    # For Ninja, we must also link against OneLoop.
                    if tir in ['ninja']:
                        if not any(os.path.isfile(pjoin(libpath,'libavh_olo.%s'%ext)) 
                                              for ext in ['a','dylib','so']):
                            raise MadGraph5Error(
"The OneLOop library 'libavh_olo.(a|dylib|so)' could no be found in path '%s'. Please place a symlink to it there."%libpath)
                        link_tir_libs.append('-L%s/ -l%s'%(libpath,'avh_olo'))
                        tir_libs.append('%s/lib%s.$(libext)'%(libpath,'avh_olo'))
                    # We must add the corresponding includes for these TIR
                    if tir in ['golem','samurai','ninja','collier','ninjars','tirust']:
                        trg_path = pjoin(os.path.dirname(libpath),'include')
                        trg_path2 = pjoin(trg_path,tir)
                        to_include = None
                        if os.path.isdir(trg_path):
                            to_include = misc.find_includes_path(trg_path,
                                                        self.include_names[tir])
                        if to_include is None and os.path.isdir(trg_path2):
                            to_include = misc.find_includes_path(trg_path2,
                                                        self.include_names[tir])
                        if to_include is None and tir in ('ninjars', 'tirust'):
                            to_include = misc.find_includes_path(
                                libpath, self.include_names[tir])
                        # Special possible location for collier
                        if to_include is None and tir=='collier':
                            to_include = misc.find_includes_path(
                               pjoin(libpath,'modules'),self.include_names[tir])
                        if to_include is None:
                            logger.error(
'Could not find the include directory for %s, looking in %s and %s.\n' % (tir ,str(trg_path), str(trg_path2))+
'Generation carries on but you will need to edit the include path by hand in the makefiles.')
                            to_include = '<Not_found_define_it_yourself>'
                        tir_include.append('-I %s' % (
                            '$(LIBDIR)' if copied_ninjars else to_include))
                else:
                    link_tir_libs.append('-l%s'%tir)
                    tir_libs.append('$(LIBDIR)lib%s.$(libext)'%tir)
            
        os.remove(os.path.join(self.dir_path,'SubProcesses','makefile_loop.inc'))
        cwd = os.getcwd()
        dirpath = os.path.join(self.dir_path, 'SubProcesses')
        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0
        filename = 'makefile_loop'
        calls = self.write_makefile_TIR(writers.MakefileWriter(filename),
                                 link_tir_libs,tir_libs,tir_include=tir_include)
        os.remove(os.path.join(self.dir_path,'Source','make_opts.inc'))
        dirpath = os.path.join(self.dir_path, 'Source')
        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0
        filename = 'make_opts'
        calls = self.write_make_opts(writers.MakefileWriter(filename),
                                                        link_tir_libs,tir_libs)
        # Return to original PWD
        os.chdir(cwd)

        cwd = os.getcwd()
        dirpath = os.path.join(self.dir_path, 'SubProcesses')
        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0

        # Copy the Pythia8 Sudakov tables (needed for MC@NLO-DELTA matching)
        shutil.copy(os.path.join(self.mgme_dir,'vendor','SudGen','sudakov.f'), \
                    os.path.join(self.dir_path,'SubProcesses','sudakov.f'),follow_symlinks=True)
        
        # We add here the user-friendly MadLoop option setter. An mg7 output
        # has the C++ virtual (G7), which reads only MadLoopParams.dat: none
        # of MadLoop's Fortran.
        madloop = not self.opt.get('nlo_real_offload')
        cpfiles= ["Cards/MadLoopParams.dat"]
        if madloop:
            cpfiles += ["SubProcesses/MadLoopParamReader.f",
                        "SubProcesses/MadLoopParams.inc"]

        for file in cpfiles:
            shutil.copy(os.path.join(self.loop_dir,'StandAlone/', file),
                        os.path.join(self.dir_path, file))
        
        shutil.copy(pjoin(self.dir_path, 'Cards','MadLoopParams.dat'),
                      pjoin(self.dir_path, 'Cards','MadLoopParams_default.dat'))

        
        
        if os.path.exists(pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat')):          
                self.MadLoopparam = banner_mod.MadLoopParam(pjoin(self.dir_path, 
                                                  'Cards', 'MadLoopParams.dat'))
                if self.set_default_reduction_library(self.MadLoopparam):
                    self.MadLoopparam.write(pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat'))
                    self.MadLoopparam.write(pjoin(self.dir_path, 'Cards', 'MadLoopParams_default.dat'))
                # write the output file
                self.MadLoopparam.write(pjoin(self.dir_path,"SubProcesses",
                                                           "MadLoopParams.dat"))

        if madloop:
            # We need minimal editing of MadLoopCommons.f
            MadLoopCommon = open(os.path.join(self.loop_dir,'StandAlone', 
                                    "SubProcesses","MadLoopCommons.inc")).read()
            writer = writers.FortranWriter(os.path.join(self.dir_path, 
                                             "SubProcesses","MadLoopCommons.f"))
            writer.writelines(MadLoopCommon%{
                                   'print_banner_commands':self.MadLoop_banner},
               context={'collier_available':self.tir_available_dict['collier']})
            writer.close()

            # link the files from the MODEL
            model_path = self.dir_path + '/Source/MODEL/'
            # Note that for the [real=] mode, these files are not present
            if os.path.isfile(os.path.join(model_path,'mp_coupl.inc')):
                ln(model_path + '/mp_coupl.inc', self.dir_path + '/SubProcesses')
            if os.path.isfile(os.path.join(model_path,'mp_coupl_same_name.inc')):
                ln(model_path + '/mp_coupl_same_name.inc', \
                                                self.dir_path + '/SubProcesses')

            # Write the cts_mpc.h and cts_mprec.h files imported from CutTools
            self.write_mp_files(writers.FortranWriter('cts_mprec.h'),\
                                writers.FortranWriter('cts_mpc.h'),)

        self.copy_python_files()


        # We need to create the correct open_data for the pdf
        self.write_pdf_opendata()


        if model["running_elements"]:
            shutil.copytree(pjoin(MG5DIR, 'Template',"Running"), 
                            pjoin(self.dir_path,'Source','RUNNING'))
        
        # Return to original PWD
        os.chdir(cwd)
        
    def generate_virt_directory(self, loop_matrix_element, fortran_model, dir_name):
        """writes the V**** directory inside the P**** directories specified in
        dir_name"""

        cwd = os.getcwd()

        matrix_element = loop_matrix_element

        # Create the MadLoop5_resources directory if not already existing
        dirpath = os.path.join(dir_name, 'MadLoop5_resources')
        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        # Create the directory PN_xx_xxxxx in the specified path
        name = "V%s" % matrix_element.get('processes')[0].shell_string()
        dirpath = os.path.join(dir_name, name)

        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        try:
            os.chdir(dirpath)
        except os.error:
            logger.error('Could not cd to directory %s' % dirpath)
            return 0

        logger.info('Creating files in directory %s' % name)

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        calls=self.write_loop_matrix_element_v4(None,matrix_element,fortran_model)
        
        # We need a link to coefs.inc from DHELAS
        ln(pjoin(self.dir_path, 'Source', 'DHELAS', 'coef_specs.inc'),
                                                        abspath=False, cwd=None)
    
        # The born matrix element, if needed
        filename = 'born_matrix.f'
        calls = self.write_bornmatrix(
            writers.FortranWriter(filename),
            matrix_element,
            fortran_model)

        filename = 'nexternal.inc'
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = 'pmass.inc'
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = 'ngraphs.inc'
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           len(matrix_element.get_all_amplitudes()))

        filename = "loop_matrix.ps"
        #writers.FortranWriter(filename).writelines("""C Post-helas generation loop-drawing is not ready yet.""")
        plot = draw.MultiEpsDiagramDrawer(base_objects.DiagramList(
              matrix_element.get('base_amplitude').get('loop_diagrams')),
              filename,
              model=matrix_element.get('processes')[0].get('model'),
              amplitude='')
        logger.info("Drawing loop Feynman diagrams for " + \
                     matrix_element.get('processes')[0].nice_string(\
                                                          print_weighted=False))
        plot.draw()

        filename = "born_matrix.ps"
        plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                             get('born_diagrams'),
                                          filename,
                                          model=matrix_element.get('processes')[0].\
                                             get('model'),
                                          amplitude='')
        logger.info("Generating born Feynman diagrams for " + \
                     matrix_element.get('processes')[0].nice_string(\
                                                          print_weighted=False))
        plot.draw()

        # We also need to write the overall maximum quantities for this group
        # of processes in 'global_specs.inc'. In aMCatNLO, there is always
        # only one process, so this is trivial
        self.write_global_specs(matrix_element, output_path=pjoin(dirpath,'global_specs.inc'))
        
        open('unique_id.inc','w').write(
"""      integer UNIQUE_ID
      parameter(UNIQUE_ID=1)""")

        linkfiles = ['coupl.inc', 'mp_coupl.inc', 'mp_coupl_same_name.inc',
                     'cts_mprec.h', 'cts_mpc.h', 'MadLoopParamReader.f',
                     'MadLoopParams.inc','MadLoopCommons.f']

        for file in linkfiles:
            ln('../../%s' % file)
                
        os.system("ln -s ../../makefile_loop makefile")
        
# We should move to MadLoop5_resources directory from the SubProcesses
        ln(pjoin(os.path.pardir,os.path.pardir,'MadLoopParams.dat'),
                                              pjoin('..','MadLoop5_resources'))        

        linkfiles = ['mpmodule.mod']

        for file in linkfiles:
            ln('../../../lib/%s' % file)

        linkfiles = ['coef_specs.inc']

        for file in linkfiles:        
            ln('../../../Source/DHELAS/%s' % file)

        # Return to original PWD
        os.chdir(cwd)

        if not calls:
            calls = 0
        return calls


    #===============================================================================
    # write_coef_specs
    #===============================================================================
    def write_coef_specs_file(self, max_loop_vertex_ranks):
        """ writes the coef_specs.inc in the DHELAS folder. Should not be called in the 
        non-optimized mode"""
        filename = os.path.join(self.dir_path, 'Source', 'DHELAS', 'coef_specs.inc')

        replace_dict = {}
        replace_dict['max_lwf_size'] = 4
        replace_dict['vertex_max_coefs'] = max(\
                [q_polynomial.get_number_of_coefs_for_rank(n) 
                    for n in max_loop_vertex_ranks])
        IncWriter=writers.FortranWriter(filename,'w')
        IncWriter.writelines("""INTEGER MAXLWFSIZE
                           PARAMETER (MAXLWFSIZE=%(max_lwf_size)d)
                           INTEGER VERTEXMAXCOEFS
                           PARAMETER (VERTEXMAXCOEFS=%(vertex_max_coefs)d)"""\
                           % replace_dict)
        IncWriter.close()
    


            
class ProcessExporterEWSudakovSA(ProcessOptimizedExporterFortranFKS):
    """exports the EW sudakov matrix element in a standalone format
    """
    # The reweighting library links the spin-interference kernel.
    sudakov_density_kernel = True

    # No Born providers (prepare_born_support): keep Born evaluators in each
    # standalone Sudakov library. This exporter builds libsudpy instead of
    # the FKS runtime and does not finalize a shared Born registry.
    # Deduplicating here would remove the Born sources needed by equivalent
    # subprocesses such as u u~ and u~ u.
    born_support_record = None

    def finalize(self, *args, **opts):
        """do the usual finalize, then call the function that writes
        the python module with all the calls
        """
        super(ProcessExporterEWSudakovSA, self).finalize(*args, **opts)
        self.write_python_wrapper(os.path.join(self.dir_path, 'bin', 'internal', 'ewsud_pydispatcher.py'))

    def write_python_wrapper(self, fname):
        """write a wrapper to be able to call the Sudakov for a specific subfolder given its PDG"""
        
        template = open(os.path.join(_file_path, \
                          'iolibs/template_files/ewsudakov_pydispatcher.inc')).read()

        # the P directory of each born process (see born_dir_name), with its
        # pdgs and number of incoming particles
        dirstopdg = [(born_dir_name(processes[0]),
                      [l.get('id') for l in pp['legs']],
                      [l.get('state') for l in pp['legs']].count(False)) \
                     for processes in self.born_processes for pp in processes]

        replace_dict = {}
        replace_dict['path'] = os.path.join(self.dir_path, 'SubProcesses')
        replace_dict['pdir_list'] = ", ".join(["'%s'" % dd[0] for dd in dirstopdg])  
        replace_dict['pdg2sud'] = ",\n".join([str(self.get_pdg_tuple(dd[1], dd[2], sortfinal=True)) + \
                ": import_lib('%s')" % dd[0] for dd in dirstopdg])

        replace_dict['pdgsorted'] = ",\n".join(["%s: %s" % (
                        str(self.get_pdg_tuple(dd[1], dd[2], sortfinal=True)),
                        str(self.get_pdg_tuple(dd[1], dd[2], sortfinal=False))) \
                                                for dd in dirstopdg])

        outfile = open(fname ,'w')
        outfile.write(misc.apply_template(template, replace_dict))
        outfile.close()

    def get_pdg_tuple(self, pdgs, nincoming, sortfinal):
        """write a tuple of 2 tuple, with the incoming particles unsorted
        and the outgoing ones sorted if sortfinal = True
        """
        incoming = pdgs[:nincoming]
        outgoing = pdgs[nincoming:]
        if sortfinal:
            return (tuple(incoming), tuple(sorted(outgoing)))
        else:
            return (tuple(incoming), tuple(outgoing))


    #===============================================================================
    # generate_directories_fks
    #===============================================================================
    def generate_directories_fks(self, matrix_element, fortran_model, me_number,
                                    me_ntot, path=os.getcwd(),OLP='MadLoop',
                                    second_exporter=None, second_helas=None):
        """Generate the Pxxxxx_i directories for a subprocess in MadFKS,
        only generating the relevant files for the EW Sudakov (the caller
        then calls write_born_dirs, as for ProcessExporterFortranFKS)"""
        proc = matrix_element.born_me['processes'][0]

        if not self.model:
            self.model = matrix_element.get('processes')[0].get('model')
        
        cwd = os.getcwd()
        try:
            os.chdir(path)
        except OSError as error:
            error_msg = "The directory %s should exist in order to be able " % path + \
                        "to \"export\" in it. If you see this error message by " + \
                        "typing the command \"export\" please consider to use " + \
                        "instead the command \"output\". "
            raise MadGraph5Error(error_msg) 
        
        calls = 0
        
        #first make and cd the direcrory corresponding to the born process:
        borndir = born_dir_name(matrix_element.born_me.get('processes')[0])
        self.mkdir_born_dir(borndir, matrix_element.born_me.get('processes')[0])
        os.chdir(borndir)
        logger.info('Writing files in %s (%d / %d)' % (borndir, me_number + 1, me_ntot))

## write the files corresponding to the born process in the P* directory
        self.generate_born_fks_files(matrix_element,
                fortran_model, me_number, path)


#write the infortions for the different real emission processes
        sqsorders_list = \
            self.write_real_matrix_elements(matrix_element, fortran_model)

        filename = 'extra_cnt_wrapper.f'
        self.write_extra_cnt_wrapper(writers.FortranWriter(filename),
                                     matrix_element.extra_cnt_me_list, 
                                     fortran_model, matrix_element)

        filename = 'nFKSconfigs.inc'
        self.write_nfksconfigs_file(writers.FortranWriter(filename),
                                    matrix_element, fortran_model)

        filename = 'iproc.dat'
        self.write_iproc_file(writers.FortranWriter(filename),
                              me_number)

        filename = 'fks_info.inc'
        # write_fks_info_list returns a set of the splitting types
        self.proc_characteristic['splitting_types'] = add_splitting_types(
                self.proc_characteristic['splitting_types'],
                self.write_fks_info_file(writers.FortranWriter(filename), 
                                 matrix_element, 
                                 fortran_model))

        filename = 'leshouche_info.dat'
        nfksconfs,maxproc,maxflow,nexternal=\
                self.write_leshouche_info_file(filename,matrix_element)

        # if no corrections are generated ([LOonly] mode), get 
        # these variables from the born
        if nfksconfs == maxproc == maxflow == 0:
            nfksconfs = 1
            (dummylines, maxproc, maxflow) = self.get_leshouche_lines(
                    matrix_element.born_me, 1)

        self.write_maxconfigs_file(writers.FortranWriter('maxconfigs.inc'),
            max(1, matrix_element.born_me.get_number_of_amplitudes()))

        filename = 'genps.inc'
        ngraphs = matrix_element.born_me.get_number_of_amplitudes()
        ncolor = max(1,len(matrix_element.born_me.get('color_basis')))
        self.write_genps(writers.FortranWriter(filename),maxproc,ngraphs,\
                         ncolor,maxflow,fortran_model)

#        filename = 'maxconfigs.inc'
#        self.write_maxconfigs_file(writers.FortranWriter(filename),
#                max(nconfigs,matrix_element.born_me.get_number_of_amplitudes()))

        filename = 'nexternal.inc'
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = 'orders.inc'
        amp_split_orders, amp_split_size, amp_split_size_born = \
			   self.write_orders_file(
                            writers.FortranWriter90(filename),
                            matrix_element)

        filename = 'amp_split_orders.inc'
        self.write_amp_split_orders_file(
                            writers.FortranWriter(filename),
                            amp_split_orders)
        if second_exporter is not None:
            quad = getattr(self, 'quad_precision_libraries', None)
            manifest = second_exporter.generate_real_processes(
                matrix_element, second_helas, me_number, borndir,
                amp_split_orders,
                born_registry=getattr(self, 'born_support_registry', None),
                quad_libraries=quad() if quad else None,
                virtual=self.writes_virtuals)
            if manifest is not None:
                self.check_real_channels_of(matrix_element, manifest, borndir)
        self.proc_characteristic['ninitial'] = ninitial
        self.proc_characteristic['nexternal'] = max(self.proc_characteristic['nexternal'], nexternal)
        
        filename = 'maxparticles.inc'
        self.write_maxparticles_file(writers.FortranWriter(filename),
                                     nexternal)
        
        filename = 'pmass.inc'
        try:
            self.write_pmass_file(writers.FortranWriter(filename),
                             matrix_element.real_processes[0].matrix_element)
        except IndexError:
            self.write_pmass_file(writers.FortranWriter(filename),
                             matrix_element.born_me)

        #draw the diagrams
        self.draw_feynman_diagrams(matrix_element)

        linkfiles = ['sa_ewsudakov.f',
                     'fks_phase_space_data.f',
                     'driver.f90',
                     'sub_f2py_ewsudakov.f',
                     'sa_ewsudakov_dummyfcts.f',
                     'ewsudakov_functions.f',
                     'momentum_reshuffling.f',
                     'splitorders_stuff.f',
                     'add_write_info.f',
                     'coupl.inc',
                     'weight_lines.f',
                     'weight_lines_vec.f',
                     'run.inc',
                     'run_card.inc',
                     'q_es.inc',
                     'setscales.f',
                     'randinit',
                     'timing_variables.inc',
                     'orderstag_base.inc',
                     'orderstags_glob.dat']

        for file in linkfiles:
            ln('../' + file , '.')
        os.system("ln -s ../../Cards/param_card.dat .")

        #copy the makefile 
        os.system("ln -s ../makefile_fks_dir ./makefile")

        # touch a dummy analyse_opts

        os.system('touch %s/analyse_opts' % os.path.join(self.dir_path,'SubProcesses'))

        # (subproc.mg and the info page: write_born_dirs)
        os.chdir(cwd)

        return calls, amp_split_orders


class _ProcessExporterFortranFKSSAMixin(object):
    """FKS Born building-block standalone output.

    Selected by ``output standalone_fortran --fks``.

    The full optimized FKS directory is generated as usual (so the Born,
    color/charge-linked Born and spin-correlated Born code is byte-for-byte
    the production one). On top of that, each born subprocess directory gets
    a self-contained driver (check_sa_fks.f) and the link-topology file
    (born_links.dat) so that 'launch' can build and run a lightweight
    Born-only 'check_fks' executable printing, for one phase-space point,
    the Born B, the spin-correlated Born BORNTILDE and the linked Borns B_ij.
    """

    # Neither check_fks nor test_soft_col_limits uses a virtual: an mg7
    # output (--me_exporter=mg7) writes no C++ virtual (PMM_B<n>_V)
    writes_virtuals = False

    def generate_directories_fks(self, matrix_element, fortran_model, me_number,
                                 me_ntot, path=os.getcwd(), OLP='MadLoop',
                                 second_exporter=None, second_helas=None):
        """Run the regular FKS generation, then drop in the standalone
        Born driver and its data files."""
        result = super(_ProcessExporterFortranFKSSAMixin, self).\
            generate_directories_fks(matrix_element, fortran_model, me_number,
                                     me_ntot, path, OLP,
                                     second_exporter=second_exporter,
                                     second_helas=second_helas)

        born_path = os.path.join(path,
                            born_dir_name(matrix_element.born_me.get('processes')[0]))

        # masses of the born external legs (used by the driver to build the
        # phase-space point with RAMBO)
        self.write_pmass_file(
            writers.FortranWriter(os.path.join(born_path, 'born_pmass.inc')),
            matrix_element.born_me)

        # the color/charge link topology
        self.write_born_links_file(
            os.path.join(born_path, 'born_links.dat'), matrix_element)

        # the electric charges of the born legs (used by sborn_sf's charge
        # branch for a [QED] correction)
        self.write_born_charges_file(
            os.path.join(born_path, 'born_charges.inc'), matrix_element)

        # the (process-independent) standalone driver
        shutil.copy(
            os.path.join(_file_path, 'iolibs/template_files/check_sa_fks.f'),
            os.path.join(born_path, 'check_sa_fks.f'))

        # (trimmed by write_born_dirs)
        return result

    def write_born_dirs(self, borndirs):
        """The list of the P directories and the info page, made from all
        their files, then remove those which the standalone checks do not
        need"""
        super(_ProcessExporterFortranFKSSAMixin, self).write_born_dirs(borndirs)
        for borndir in borndirs:
            born_path = os.path.join(self.dir_path, 'SubProcesses', borndir)
            if self.opt.get('fks_limits') or self.opt.get('nlo_real_offload'):
                # keep the real-emission / counterterm chain that
                # test_soft_col_limits links; only the virtuals are never used.
                # An mg7 output (--me_exporter=mg7) keeps it too: it has no
                # Fortran Born, and check_fks evaluates its MadMatrix Born
                # through the facades and the Born support glue
                # (dev/notes/nlo_mg7_fortran_free_phase3e.md)
                self.drop_virtuals(born_path)
            else:
                # strip the Born directory down to just what 'check_fks' needs
                self.trim_born_dir(born_path)

    @staticmethod
    def drop_virtuals(born_path):
        """Remove the one-loop (MadLoop) directory and its resources: neither
        check_fks nor test_soft_col_limits (which links BinothLHADummy) uses
        them, and they are by far the heaviest part to compile."""
        for heavy in glob.glob(os.path.join(born_path, 'V[0-9]*')) + \
                [os.path.join(born_path, 'MadLoop5_resources')]:
            if os.path.isdir(heavy) and not os.path.islink(heavy):
                shutil.rmtree(heavy, ignore_errors=True)
            elif os.path.lexists(heavy):
                os.remove(heavy)

    # the source files linked into the 'check_fks' executable, i.e. the FKSSA
    # target of the P* makefile. Kept in sync with the makefile template;
    # b_sf_*.f is globbed because the count is process dependent (a pure [QED]
    # Born has none) and check_sa_fks.f is the driver we just copied in.
    check_fks_sources = ('check_sa_fks.f', 'born.f', 'driver.f90',
                         'sborn_sf.f', 'splitorders_stuff.f',
                         'orderstags_glob.f')
    # the build file plus the run-time inputs the driver reads (the
    # param_card.dat symlink and the link-topology data file), and the files
    # the 'launch' flow itself touches in each P* directory. born_leshouche.inc
    # is one such file: building libmodel runs 'aMCatNLO treatcards param',
    # whose get_pid_final_initial_states() reads born_leshouche.inc from every
    # P* directory to force the final-state widths to zero.
    check_fks_runtime = ('makefile', 'param_card.dat', 'born_links.dat',
                         'born_leshouche.inc')

    def trim_born_dir(self, born_path):
        """Delete every file in born_path that 'check_fks' does not need.

        The Born-only check links only the FKSSA objects (born, sborn_sf, the
        b_sf_* color/charge links, ...) and nothing else, so the rest of the
        full FKS directory -- the one-loop virtuals (V*/MadLoop), the
        real-emission matrix elements (matrix_*.f), and the whole
        integration/shower/analysis driver chain -- is dead weight here and,
        the virtuals especially, very heavy to compile. Keep only the compiled
        sources, the transitive closure of the includes they pull in, the
        makefile and the run-time data files; remove all the rest.
        """
        keep = set(self.check_fks_sources) | set(self.check_fks_runtime)
        keep |= set(os.path.basename(f)
                    for f in glob.glob(os.path.join(born_path, 'b_sf_*.f')))
        # follow the 'include' statements of the compiled sources so that no
        # needed .inc is dropped (a missed one would only surface as a build
        # failure, which the acceptance suite would catch, but be safe here)
        inc_re = re.compile(r"^\s*include\s+['\"]([^'\"]+)['\"]", re.IGNORECASE)
        queue = [f for f in keep if f.endswith('.f')]
        while queue:
            src = os.path.join(born_path, queue.pop())
            if not os.path.isfile(src):
                continue
            for line in open(src, errors='replace'):
                m = inc_re.match(line)
                if m and m.group(1) not in keep:
                    keep.add(m.group(1))
                    queue.append(m.group(1))
        for name in os.listdir(born_path):
            if name in keep:
                continue
            full = os.path.join(born_path, name)
            if os.path.isdir(full) and not os.path.islink(full):
                shutil.rmtree(full, ignore_errors=True)
            else:
                os.remove(full)

    def write_born_links_file(self, filename, matrix_element):
        """Write born_links.dat: the soft-link topology of the Born.

        Format (flat, so a flavour-merging test can diff topology on its own):
            line 1 : number of links
            then    : 'm n pdg_m pdg_n col_m col_n itype' per link
        where (m,n) are the born leg positions exactly as used by sborn_sf.f,
        pdg/col come from the born legs, and itype is 0 (color) or 1 (charge).

        For a [QCD] correction the links are the colour links between the
        coloured Born legs (itype=0, the ones the b_sf_*.f files encode); for
        a [QED] correction they are the charge links between every pair of
        charged Born legs (itype=1). sborn_sf dispatches on the run-time
        need_color_links/need_charge_links flags. The two cases use different
        sources on purpose: the colour case must match the colour-basis
        ordering of the b_sf files, whereas the charge case is a plain
        enumeration of charged pairs (the colour-basis insertion drops the
        colourless legs, e.g. the W bosons, which still carry charge links).

        Whether this Born is colour- or charge-linked is taken from the first
        FKS configuration's fks_info, the very one the driver selects with
        NFKSPROCESS=1 (need_*_links_d(1)). This is the authoritative source:
        the FKSProcess.perturbation attribute is unreliable here because it
        keeps its 'QCD' default when the process is built from an amplitude.
        """
        model = matrix_element.born_me.get('base_amplitude').\
            get('process').get('model')
        born_legs = matrix_element.born_me.get('processes')[0].get('legs')
        fks_info_entry = matrix_element.get_fks_info_list(
            resolve_virtual=False)[0]
        flavor_class = fks_info_entry.get('flavor_class')
        if flavor_class:
            # Link positions are topology-level, but charge-link discovery must
            # never inspect tuple-valued merged charges. Use the first physical
            # class as the representative topology; all members of an NLO
            # flavor group have the same charged-leg positions.
            born_legs = copy.deepcopy(born_legs)
            for leg, physical_pdg in zip(
                    born_legs, flavor_class['born_pdgs']):
                leg.set('id', physical_pdg)
        fks_legs = fks_common.to_fks_legs(born_legs, model)
        pdg, col = {}, {}
        for i, leg in enumerate(fks_legs):
            pdg[i + 1] = leg.get('id')
            col[i + 1] = leg.get('color')

        # config 1 (NFKSPROCESS=1) decides the link type, matching the driver
        fks_info = fks_info_entry['fks_info']
        lines = []
        if fks_info['need_charge_links']:
            for c_link in fks_common.find_color_links(fks_legs, symm=True,
                                                      pert='QED'):
                m = c_link['legs'][0].get('number')
                n = c_link['legs'][1].get('number')
                lines.append("%d %d %d %d %d %d %d" %
                             (m, n, pdg[m], pdg[n], col[m], col[n], 1))
        else:
            for c_link in matrix_element.color_links:
                m, n = c_link['link']
                lines.append("%d %d %d %d %d %d %d" %
                             (m, n, pdg[m], pdg[n], col[m], col[n], 0))

        out = open(filename, 'w')
        out.write("%d\n" % len(lines))
        out.write("\n".join(lines))
        out.write("\n")
        out.close()

    def write_born_charges_file(self, filename, matrix_element):
        """Write born_charges.inc: fixed-form assignments filling the
        /c_charges_born/ common with the electric charge of each Born leg.

        sborn_sf's charge ([QED]) branch builds the charge-linked Born as
        born * charges_born(m) * charges_born(n) * gal**2, so the driver needs
        these charges; the colour ([QCD]) branch ignores them."""
        lines = []
        nexternal, _ = matrix_element.get_nexternal_ninitial()
        for i in range(1, nexternal):
            lines.append(
                "      particle_charge_born(%d) = "
                "born_particle_charge_d(nfksprocess,%d)" % (i, i))
        out = open(filename, 'w')
        out.write("\n".join(lines))
        out.write("\n")
        out.close()

    def finalize(self, matrix_elements, history, mg5options, flaglist):
        """Regular FKS finalize, plus a marker file so that 'launch' routes
        to the lightweight Born 'check_fks' build/run instead of the full
        aMC@NLO integration."""
        result = super(_ProcessExporterFortranFKSSAMixin, self).\
            finalize(matrix_elements, history, mg5options, flaglist)
        subproc = os.path.join(self.dir_path, 'SubProcesses')
        open(os.path.join(subproc, 'check_sa_fks_mode'), 'w').write('1\n')
        # the P*/makefile 'include's these run-time option files; the Born
        # 'check_fks' target does not use their content, so empty stubs are
        # enough to let make resolve the includes without a full run setup
        for stub in ('analyse_opts', 'pythia8_opts'):
            stub_path = os.path.join(subproc, stub)
            if not os.path.isfile(stub_path):
                open(stub_path, 'w').write('')
        if self.opt.get('fks_limits'):
            # marker for 'launch' to also run test_soft_col_limits, which
            # links the analysis objects: use the dummy analysis (as the
            # aMC@NLO launch does for its own tests)
            open(os.path.join(subproc, 'check_sa_fks_limits'), 'w').write('1\n')
            open(os.path.join(subproc, 'analyse_opts'), 'w').write(
                'FO_ANALYSE=analysis_dummy.o dbook.o '
                'open_output_files_dummy.o HwU_dummy.o\n')
        return result

    def create_run_card(self, processes, history):
        """Regular NLO run_card with no external PDF dependency.

        ``check_fks`` does not use PDF values. ``test_soft_col_limits`` only
        compares the real emission with its counterterms; hadronic beams are
        nevertheless needed when an FKS parton is in the initial state (the
        momentum fraction must vary), and setrun then initialises a PDF for
        alpha_s(MZ). Use the built-in set for both paths to keep LHAPDF out of
        these self-contained checks."""
        super(_ProcessExporterFortranFKSSAMixin, self).create_run_card(
            processes, history)
        for name in ('run_card_default.dat', 'run_card.dat'):
            path = pjoin(self.dir_path, 'Cards', name)
            run_card = banner_mod.RunCardNLO(path)
            run_card['pdlabel'] = 'nn23nlo'
            run_card['reweight_pdf'] = [False]
            run_card.write(path)


class ProcessExporterFortranFKS_SA(
        _ProcessExporterFortranFKSSAMixin,
        ProcessOptimizedExporterFortranFKS):
    """Optimized-loop FKS standalone exporter."""


class ProcessExporterFortranFKS_SA_Default(
        _ProcessExporterFortranFKSSAMixin,
        ProcessExporterFortranFKS):
    """Default-loop FKS standalone exporter."""
