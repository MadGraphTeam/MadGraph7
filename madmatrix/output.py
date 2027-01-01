# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
# Created originally by: A. Valassi (Sep 2021) for the MadGraph7 CUDACPP plugin.
# Further modified by: S. Hageboeck, O. Mattelaer, S. Roiser, J. Teig, A. Valassi, Z. Wettersten (2021-2024).
# Integrated with the MadGraph7 project in Feb 2026.

import shutil
import os
import sys
import subprocess
import json
import copy
import glob
import hashlib
import re

PLUGIN_NAME = __name__.rsplit('.',1)[0]
PLUGINDIR = os.path.dirname( __file__ )

# AV - model_handling includes the custom FileWriter, ALOHAWriter, UFOModelConverter, OneProcessExporter and HelasCallWriter, plus additional patches
from . import model_handling
from . import hel_recycling_filter
from . import nlo_born
from . import nlo_ewsudakov
from . import nlo_pair_fp64

# AV - create a plugin-specific logger
import logging
logger = logging.getLogger('madgraph.%s.output'%PLUGIN_NAME)
from madgraph import MG5DIR, MadMatrixRefusal
#------------------------------------------------------------------------------------

from os.path import join as pjoin
import madgraph.iolibs.files as files
import madgraph.iolibs.born_support as born_support
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.export_cpp as export_cpp
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.madevent.hel_recycle as hel_recycle
import madgraph.various.misc as misc



# Version 4: the diagram numbering of each real (diagram_count,
# channel_diagrams), with which the Fortran multi-channel reads the diagram
# weights of the library (dev/notes/nlo_mg7_fortran_free_phase3e.md, 2b)
NLO_REAL_MANIFEST_VERSION = 4
# nlo_born_manifest.json, the NLO Born library of a Born provider
# (ProcessExporterMadMatrixNLOReal.generate_born_process)
NLO_BORN_MANIFEST_VERSION = 1
# nlo_virtual_manifest.json, the C++ virtual of a P directory (generate_virtual_process)
NLO_VIRTUAL_MANIFEST_VERSION = 1
NLO_REAL_MANIFEST_TOP_LEVEL_KEYS = (
    'version', 'library_model', 'process_id', 'nexternal', 'split_order_names',
    'global_squared_orders', 'real_matrix_elements', 'fks_rows')
NLO_REAL_MANIFEST_REAL_ME_KEYS = (
    'id', 'library_process_id', 'local_flavours',
    'local_squared_orders', 'running', 'backend_capabilities',
    'process_fingerprint', 'diagram_count', 'channel_diagrams')
NLO_REAL_MANIFEST_FKS_ROW_KEYS = (
    'fks_row', 'topology', 'real_me_id', 'fortran_flavour_index',
    'madmatrix_flavour_index', 'pdgs', 'local_to_global', 'identity')

def relative_path_list(relative_path, files_list):
    return list(map(lambda f: pjoin(relative_path, f), files_list))

def template_sources(dirpath, extensions=('.h', '.cc')):
    """The C++ sources of a template directory, sorted. Only regular files with
    a source extension: whatever else lies there (.DS_Store, editor backups
    such as foo.cc~ or .#foo.cc, merge leftovers) must not be copied into every
    generated output."""
    return sorted(f for f in os.listdir(dirpath)
                  if f.endswith(extensions) and not f.startswith('.')
                  and os.path.isfile(pjoin(dirpath, f)))

# AV - define the plugin's process exporter
# (NB: this is the plugin's main class, enabled in the new_output dictionary in __init__.py)
class ProcessExporterMadMatrix(export_cpp.ProcessExporterMG7):
    # Class structure information
    #  - object
    #  - VirtualExporter(object) [in madgraph/iolibs/export_v4.py]
    #  - ProcessExporterCPP(VirtualExporter) [in madgraph/iolibs/export_cpp.py]
    #  - ProcessExporterMG7(ProcessExporterCPP) [in madgraph/iolibs/export_cpp.py]
    #  - ProcessExporterMadMatrix(ProcessExporterMG7)
    #      This class

    # Below are the class variable that are defined in export_v4.VirtualExporter
    # AV - keep defaults from export_v4.VirtualExporter
    # Check status of the directory. Remove it if already exists
    ###check = True
    # Output type: [Template/dir/None] copy the Template (via copy_template), just create dir or do nothing
    ###output = 'Template'

    # If sa_symmetry is true, generate fewer matrix elements
    # AV - keep OM's default for this plugin (using grouped_mode=False, "can decide to merge uu~ and u~u anyway")
    sa_symmetry = True

    # The name this exporter is reached by on the 'output' line, for the error
    # messages that have to name it back to the user.
    format_name = 'mg7'

    # The color sum can run on the (n-2)! Del Duca-Dixon-Maltoni basis for a
    # multi-gluon process, but a color flow still has to be picked among the
    # (n-1)! trace structures, so the trace basis is built alongside and the
    # trace jamps are rebuilt from the DDM ones through the Kleiss-Kuijf
    # relations (see set_color_flow_lines_cpp in model_handling.py).
    ddm_color_basis = 'auto'
    ddm_needs_flow_basis = True

    # Below are the class variable that are defined in export_cpp.ProcessExporterGPU
    # AV - keep defaults from export_cpp.ProcessExporterGPU
    # Decide which type of merging is used [madevent/madweight]
    grouped_mode = False
    # Other options
    default_opt = {'clean': False, 'complex_mass':False, 'export_format':'madevent', 'mp': False, 'v5_model': True }

    # AV - keep defaults from export_cpp.ProcessExporterGPU
    # AV - used in MadGraphCmd.do_output to assign export_cpp.ExportCPPFactory to MadGraphCmd._curr_exporter (if cpp or gpu)
    # AV - used in MadGraphCmd.export to assign helas_call_writers.(CPPUFO|GPUFO)HelasCallWriter to MadGraphCmd._curr_helas_model (if cpp or gpu)
    # Language type: 'v4' for f77, 'cpp' for C++ output
    exporter = 'gpu'

    # AV - use a custom OneProcessExporter
    oneprocessclass = model_handling.OneProcessExporterMadMatrix

    # Whether the libraries of the output evolve the parameters of running.py
    # to the extra scale of each event (UMAMI_IN_G_STRONG_EXTRA_SCALE): not
    # those of an mg7 output, which madspace evaluates at the param card
    # values (warn_rge_not_supported). The model library then has no running
    # parameters (MadMatrixUFOModelConverter.evolves_running).
    evolves_running = False

    # Crossing symmetry (extended flavor id) is supported by the madmatrix
    # backends, cpu/simd and GPU (gated by --use_crossing, default on,
    # and by the matrix element recording a crossed subprocess: see
    # ProcessExporterMG7.generate_subprocess_directory). The MG7 (pure-cpp
    # mg7_v5) exporter keeps supports_crossing=False. When the machinery is off
    # the generated output is byte-identical to before.
    supports_crossing = True

    # Information to find the template files to include from madgraph
    templates_path = pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files')
    mg7_templates = pjoin(templates_path, 'mg7')
    madmatrix_templates = pjoin(templates_path, 'madmatrix')
    home_path = pjoin(MG5DIR, "madmatrix")

    from_template = {'.': relative_path_list(home_path, ['COPYRIGHT', 'COPYING', 'COPYING.LESSER']),
                     'src': relative_path_list(madmatrix_templates, [
                         'read_slha.h', 'read_slha.cc',
                         # --hel_recycling: the per-thread tables, shared by the subprocess libraries
                         'HelRecyclingScratch.h', 'HelRecyclingScratch.cc'
                     ]),
                     # Backend-owned skeleton files live only under backend/<variant>/ now
                     # (see backend_variants below); only genuinely backend-agnostic files
                     # (no backend/ counterpart) are copied flat into SubProcesses/. umami.h
                     # is the only one needed outside standalone mode too (it's the header
                     # for backend/<variant>/umami.cc's UMAMI API); nvtx.h is
                     # standalone-driver-only (see _standalone_extra_files below). The
                     # rambo/random-number sources live once in src/rambo/
                     'SubProcesses': relative_path_list(madmatrix_templates, ['umami.h']),
                     # run_card.toml is generated in finalize() (ProcessExporterMG7.create_run_card)
                     # from the template, not copied verbatim.
                     # Default cards for the optional post-processing tools
                     # (Pythia8/Delphes/MadSpin/reweight/analysis) so that
                     # bin/generate_events can offer to enable and edit them.
                     # The reweight card is the MG7 one: it documents both
                     # reweighting backends (classic module, MadtRex).
                     'Cards': relative_path_list(pjoin(MG5DIR, 'Template', 'Common', 'Cards'),
                                  ['madspin_card_default.dat',
                                   'density_card_default.dat',
                                   'delphes_card_default.dat']) +
                              relative_path_list(mg7_templates, ['reweight_card_default.dat']) +
                              relative_path_list(pjoin(MG5DIR, 'Template', 'LO', 'Cards'),
                                  ['pythia8_card_default.dat',
                                   'madanalysis5_parton_card_default.dat',
                                   'madanalysis5_hadron_card_default.dat',
                                   'rivet_card_default.dat']),
                     # the script do_delphes launches (from Events/): without
                     # it Delphes failed with "No such file or directory"
                     'bin/internal': relative_path_list(pjoin(MG5DIR, 'Template', 'LO', 'bin', 'internal'),
                                  ['run_delphes3'])}

    # Backend split: mirror template_files/madmatrix/backend/{common,cpu,simd,gpu}/
    # as a top-level backend/ dir, sibling of SubProcesses/src/lib; madmatrix.mk
    # picks the variant (BACKENDDIR) at make time.
    # backend/common/ holds the files that are identical for every variant; it
    # is searched after backend/<variant>/ and no file name is in both, since a
    # quoted #include resolves in the including file's own directory first.
    backend_variants = ('cpu', 'simd', 'gpu')
    backend_template_dir = pjoin(madmatrix_templates, 'backend')
    for _backend_variant in ('common',) + backend_variants:  # plain loop: comprehension wouldn't see the locals above
        from_template[pjoin('backend', _backend_variant)] = relative_path_list(
            pjoin(backend_template_dir, _backend_variant),
            template_sources(pjoin(backend_template_dir, _backend_variant)))
    del _backend_variant

    # Rambo/random-number files copy in src/rambo/
    rambo_template_dir = pjoin(madmatrix_templates, 'src', 'rambo')
    from_template['src/rambo'] = relative_path_list(
        rambo_template_dir, template_sources(rambo_template_dir))

    # Backend-owned skeleton files (GpuRuntime.h, color_sum.{h,cc}, the
    # MemoryAccess*.h family, umami.cc, etc.) are NOT linked into P* at all: they are read straight from the
    # top-level backend/<variant>/ and backend/common/ dirs via the Makefile's
    # INCFLAGS/vpath (see BACKENDDIR in madmatrix.mk). They are still compiled
    # once per P* directory, into its own build.<BACKEND>_<FPTYPE>/, and have to be:
    # they include that directory's generated ProcessData.h, ColorData.h and
    # ProcessTables.h. Only files with no backend/ counterpart - genuinely
    # backend-agnostic - stay here.
    to_link_in_P = ['umami.h']

    template_src_make = pjoin(madmatrix_templates, 'madmatrix_src.mk')
    # SubProcesses/makefile is only a dispatcher over the P* directories: it is
    # what makes 'make -j N' in SubProcesses build all the subprocesses with a
    # single, shared pool of N jobs.
    template_Sub_make = pjoin(madmatrix_templates, 'madmatrix_subprocesses.mk')

    # The actual build rules, rendered into SubProcesses/. Each P* directory
    # links one of them (p_makefile, see OneProcessExporterMadMatrix) as its own
    # 'makefile'.
    p_makefiles = ['madmatrix.mk']

    dirs_to_create = ['bin', 'bin/internal', 'src', 'src/rambo', 'lib', 'Cards', 'SubProcesses',
                      'backend',
                      'backend/common',
                      'backend/cpu',
                      'backend/simd',
                      'backend/gpu']

    # AV - use a custom UFOModelConverter (model/aloha exporter)
    create_model_class = model_handling.MadMatrixUFOModelConverter

    # AV - use a custom GPUFOHelasCallWriter
    # (NB: use "helas_exporter" - see class MadGraphCmd in madgraph_interface.py - not "aloha_exporter" that is never used!)
    ###helas_exporter = None
    helas_exporter = model_handling.MadMatrixUFOHelasCallWriter # this is one of the main fixes for issue #341!

    # AV (default from OM's tutorial) - add a debug printout
    def __init__(self, *args, **kwargs):
        self.in_madevent_mode = False # see MR #747
        # {model} is resolved by ProcessExporterMG7.generate_subprocess_directory()
        # alongside {process_id}, from the matrix element's own model -- same
        # sanitized name (get_model_name()) used for MADMATRIX_LIB/
        # MADMATRIX_COMMONLIB's %(model)s in madmatrix.mk. {{device}}/{{fptype}}
        # stay literal ("{device}"/"{fptype}") in the resulting me_path: which
        # concrete BACKEND/FPTYPE a given process directory was compiled for is
        # a per-build choice made when the libraries are compiled and loaded
        # (see compile_matrix_elements() in mg7/launch.py), not something
        # subprocesses.json commits to at generation time.
        args[1]["me_lib_format"] = pjoin(
            "lib", "libmadmatrix_{model}_{process_id}_{{device}}_{{fptype}}.so"
        )
        super().__init__(*args, **kwargs)
        # Honor the output command's --mask=True|False (flavor-mask
        # optimization for grouped/merged flavors). Default: enabled.
        self.use_flavor_mask = self._parse_flavor_mask_option()
        # --axial_gauge is read per matrix element by the helas call writer;
        # say here, once per output, if the FD gauge drops it
        helas_call_writers.axial_gauge_requested(
                            self.opt.get('output_options'), warn=True)
        # --hel_recycling: a new output starts with nothing deferred of its own;
        # what an earlier one left registered (one that died before its
        # finalize) must never be recorded for this one
        del model_handling.OneProcessExporterMadMatrix._hr_warmups[:]

    @property
    def derivatives(self):
        """--derivatives=True (see model_handling.derivatives_requested)"""
        return model_handling.derivatives_requested(
                                            self.opt.get('output_options'))

    def arithmetics_headers(self):
        """The headers of Arithmetics/ this output needs, besides CompleXDW."""
        headers = ['Invariant.h', 'MadMatrixDouble.h', 'MadMatrixDoubleSIMD.h']
        if self.derivatives:
            headers += ['MadMatrixDual.h', 'MadMatrixDualSIMD.h']
        return headers

    def configure_model_builder(self, model_builder):
        model_builder.derivatives = self.derivatives
        model_builder.evolves_running = self.evolves_running

    def _parse_flavor_mask_option(self):
        """Read --mask=True|False from the output command line (default True)."""
        out_opts = self.opt.get('output_options', {}) if hasattr(self, 'opt') else {}
        val = out_opts.get('mask', True)
        if isinstance(val, str):
            return val.strip().lower() not in ('false', '0', 'no', 'off')
        return bool(val)

    def get_makefile_replace_dict(self, model):
        """Add what madmatrix.mk needs to know about a host BLAS for the C++
        color sum. Whether a given process actually takes it is decided when
        that process is written out (see cpp_blas_wanted); this only settles
        whether one could be linked at all. Only Accelerate has established
        evidence for enabling it by default: a generic linkable BLAS can be
        scalar Netlib, slower than the generated SIMD colour sum. Keep its
        flags available for an explicit CPPBLAS=hasBlas override."""

        replace_dict = super().get_makefile_replace_dict(model)
        flags = self.oneprocessclass.blas_available_flags()
        replace_dict['cpp_blas_default'] = (
            'hasBlas' if flags == '-framework Accelerate' else 'hasNoBlas')
        replace_dict['cpp_blas_libflags'] = flags
        return replace_dict

    # AV - overload the default version: create CMake directory, do not create lib directory
    def copy_template(self, model):
        if not getattr(self, 'has_madmatrix', True):
            # only the cards and the launcher: no src/, backend/ or makefiles
            self.dirs_to_create = ['bin', 'bin/internal', 'lib', 'Cards', 'SubProcesses']
            self.from_template = {key: self.from_template[key]
                                  for key in ('.', 'Cards', 'bin/internal')}
            self.template_src_make = self.template_Sub_make = None
            return super().copy_template(model)
        super().copy_template(model)
        arithmetics_src = pjoin(self.madmatrix_templates, 'Arithmetics')
        if os.path.isdir(arithmetics_src):
            arithmetics_dst = pjoin(self.dir_path, 'src', 'Arithmetics')
            try:
                os.makedirs(arithmetics_dst, exist_ok=True)
            except os.error:
                pass
            for f in self.arithmetics_headers():
                files.cp(pjoin(arithmetics_src, f), arithmetics_dst)
            shutil.copytree(pjoin(arithmetics_src, 'CompleXDW'), pjoin(arithmetics_dst, 'CompleXDW'), dirs_exist_ok=True)

        # Rename Makefile to makefile
        if self.template_src_make:
            shutil.move(os.path.join(self.dir_path, "src", "Makefile"), os.path.join(self.dir_path, "src", "makefile"))
        if self.template_Sub_make:
            shutil.move(os.path.join(self.dir_path, "SubProcesses", "Makefile"), os.path.join(self.dir_path, "SubProcesses", "makefile"))
        self.write_p_makefiles(model)

    def write_p_makefiles(self, model):
        """Render the build rules shared by all the P* directories into
        SubProcesses/ (they are linked from there as each P*/makefile)."""
        # through the hook, not an inline dict: madmatrix.mk also carries the
        # host-BLAS placeholders that get_makefile_replace_dict fills in
        replace_dict = self.get_makefile_replace_dict(model)
        # kept to render the --hel_recycling probe makefile at finalize
        self._p_makefile_replace = replace_dict
        for name in self.p_makefiles:
            rendered = self.read_template_file(pjoin(self.madmatrix_templates, name)) % replace_dict
            open(pjoin(self.dir_path, 'SubProcesses', name), 'w').write(rendered)

    def check_split_orders(self, matrix_element):
        """Report what a squared-order constraint will produce here.

        The jamps carry an amplitude-order index and the color sum pairs them
        (color_sum_cpu_splitorders in backend/{cpu,simd}/color_sum.cc and
        color_sum_kernel in backend/gpu/color_sum.cc, the Fortran GET_MATRIX
        contract), so a '^2' constraint that keeps only some squared orders gets
        the contribution it asked for rather than the total. That is what makes
        the interference case work -- `u u~ > u u~ QED^2==2` keeps every diagram
        and wants the QCD-EW cross term alone, which no amount of dropping
        diagrams at generation can produce.

        The BLAS color sums (CPU: compile time, GPU: per run)
        cannot pair split orders and are not used for such a process.
        """

        so = export_v4.split_order_tables(matrix_element)
        if not so or so['nampso'] <= 1:
            return
        process = matrix_element.get('processes')[0]
        kept = [n for n, k in zip(so['names'], so['chosen']) if k]
        dropped = [n for n, k in zip(so['names'], so['chosen']) if not k]
        logger.info(
            "%s: '%s' has %d squared-order components (%s); keeping %s%s. "
            "The jamps are split over %d amplitude orders and the color sum "
            "pairs them.",
            self.__class__.format_name,
            process.nice_string().replace('Process: ', ''),
            so['nsqampso'], ', '.join(so['names']),
            ', '.join(kept) if kept else 'nothing',
            '' if not dropped else ', dropping %s' % ', '.join(dropped),
            so['nampso'])

    @classmethod
    def check_spins(cls, matrix_element):
        """Refuse a matrix element with particles of spin 3/2 or 2, external or
        not: they have 16 components, a wavefunction of MadMatrix nwave
        (model_handling), of which their routines would write past the end."""
        cls.refuse_high_spins(
            matrix_element.get('processes')[0],
            set(wf.get('particle').get_name()
                for wf in matrix_element.get_all_wavefunctions()
                if wf.get('spin') > 3))

    @staticmethod
    def refuse_high_spins(process, names):
        """The refusal of check_spins for the particles names of process. An LO
        output calls it with those of the diagrams, before it replaces the
        directory (madgraph_interface.do_output)."""
        if names:
            raise MadMatrixRefusal(
                '%s has particles of spin 3/2 or 2 (%s), which only the generated '
                'Fortran matrix elements evaluate (output madevent, '
                'standalone_fortran or, at NLO, mcatnlo_fortran).'
                % (process.nice_string(print_weighted=False, prefix=False),
                   ', '.join(sorted(names))))

    # AV - add debug printouts (in addition to the default one from OM's tutorial)
    def generate_subprocess_directory(self, matrix_element, cpp_helas_call_writer, proc_number=None):
        self.check_spins(matrix_element)
        self.check_split_orders(matrix_element)
        # Propagate the --mask toggle to the helas call writer that emits the
        # guarded wavefunction/amplitude calls, and the output command line as
        # a whole for the --jamp_optim toggle of the color-flow optimisation.
        if cpp_helas_call_writer is not None:
            cpp_helas_call_writer.use_flavor_mask = self.use_flavor_mask
            cpp_helas_call_writer.cmd_options = self.opt.get('output_options', {})
        return super().generate_subprocess_directory(matrix_element, cpp_helas_call_writer, proc_number)

    def write_aloha_library(self, model, wanted_lorentz, gauge='', **opts):
        """The HELAS header of the other gauge of an output whose processes
        are in two gauges, src/HelAmps_<model>_fd.h (called under its
        aloha.gauge_scope; the parameters are those of the session model)."""

        builder = self.create_model_class(model, pjoin(self.dir_path, 'src'),
                                          wanted_lorentz, [])
        builder.helamps_suffix = '_' + gauge.lower()
        builder.write_aloha_routines()

    # AV (default from OM's tutorial) - add a debug printout
    def convert_model(self, model, wanted_lorentz=[], wanted_couplings=[], **opts):
        # **opts: an option meant for one exporter (npwave, for the dual HELAS
        # libraries of P-wave bound states) is passed by keyword to all of them
        if not getattr(self, 'has_madmatrix', True):
            return
        if hasattr(model , 'madmatrix_wanted_ordered_couplings'):
            wanted_couplings = model.madmatrix_wanted_ordered_couplings
            del model.madmatrix_wanted_ordered_couplings
        model_builder = self.create_model_class(model, pjoin(self.dir_path, 'src'),
                                                wanted_lorentz, wanted_couplings)
        self.configure_model_builder(model_builder)
        model_builder.write_files()

    # AV (default from OM's tutorial) - overload settings and add a debug printout
    def modify_grouping(self, matrix_element):
        """allow to modify the grouping (if grouping is in place)
            return two value:
            - True/False if the matrix_element was modified
            - the new(or old) matrix element"""
        # Irrelevant here since group_mode=False so this function is never called
        misc.sprint('Entering ProcessExporterMadMatrix.modify_grouping')
        return False, matrix_element

    def finalize(self, *args, **kwargs):
        super().finalize(*args, **kwargs)
        # --hel_recycling: once every P* directory is complete, record it as
        # unmeasured (the launch measures it, CPU/SIMD only)
        self._hel_recycling_at_output()

    def _write_hr_probe_sources(self):
        """SubProcesses/hrprobe.mk, the makefile of the probe builds. The probe
        itself is backend/cpu/HelRecyclingProbe.cc."""
        files.cp(pjoin(self.madmatrix_templates, 'madmatrix_hrprobe.mk'),
                 pjoin(self.dir_path, 'SubProcesses',
                       hel_recycling_filter.PROBE_MAKEFILE))

    # Whether an output measures the --hel_recycling filter itself. An mg7
    # output does not: its launch measures it at the parameters of the run
    # (each scan point at its own card). A standalone output is never launched,
    # so it measures at its own param_card (see ProcessExporterMadMatrixStandalone).
    _hr_measure_at_output = False

    def _hel_recycling_at_output(self):
        """For each --hel_recycling P* directory of this output, either record
        that its filter is not measured yet and keep the plain code
        (hel_recycling_filter.defer_at_output; the first launch measures it at
        its own parameters, and each scan point at its own, through
        hel_recycling_filter.update from MadgraphProcess.update_hel_recycling),
        or, for an output that is never launched, measure it now at the
        output's param_card and write the recycled build
        (hel_recycling_filter.measure_at_output).

        The probe is built in a mirror of the output (.hrprobe), never in the
        P* directory itself. On any failure the directory keeps the plain
        code: correct but not recycled."""
        exporters = model_handling.OneProcessExporterMadMatrix._hr_warmups
        # only this output's directories, whatever happens: the list is shared
        # by every exporter of the session
        mine = [e for e in exporters if self._is_own_dir(e.path)]
        del exporters[:]
        if not mine:
            return
        self._write_hr_probe_sources()
        if self._hr_measure_at_output:
            hel_recycling_filter.measure_at_output(
                self.dir_path, mine, pjoin(self.dir_path, 'Cards', 'param_card.dat'))
        else:
            hel_recycling_filter.defer_at_output(self.dir_path, mine)

    def _is_own_dir(self, path):
        """Whether path lies in this output's directory."""
        own = os.path.realpath(self.dir_path)
        return os.path.commonpath([own, os.path.realpath(path)]) == own

    @staticmethod
    def _parse_hel_warmup(output):
        """See hel_recycling_filter.parse_probe_output."""
        return hel_recycling_filter.parse_probe_output(output)


class ProcessExporterMadMatrixNLOReal(ProcessExporterMadMatrix):
    """MadMatrix's tree-only companion to the ordinary FKS exporter.

    This class deliberately does not own, copy or finalize an LO output tree.
    It writes one uniquely named process directory for every distinct real
    ``N_ME`` while reusing the same OneProcess exporter and model converter as
    the LO exporter.
    """

    # the reals evolve the parameters of running.py (real_running_blocks)
    evolves_running = True

    format_name = 'mg7 NLO real'

    # the build rules of the libraries (nlo_libraries.mk, P*/nlo_real.mk)
    from_template = dict(ProcessExporterMadMatrix.from_template)
    from_template['SubProcesses'] = (
        ProcessExporterMadMatrix.from_template['SubProcesses'] +
        relative_path_list(ProcessExporterMadMatrix.madmatrix_templates,
                           ['madmatrix_nlo.mk']))

    # the lists of libraries in these makefiles
    library_lists = ('NLO_REAL_DIRS', 'NLO_REAL_GPU_DIRS', 'NLO_BORN_DIRS',
                     'NLO_VIRTUAL_DIRS', 'NLO_SUDAKOV_DIRS')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._nlo_model_prepared = False
        self._wanted_lorentz = []
        self._wanted_couplings = []
        # the loop routines of the C++ virtuals (src/LoopHelAmps_<model>.h)
        self._wanted_loop_lorentz = []
        self._wanted_pair_routines = []

    @staticmethod
    def _append_unique(destination, values):
        for value in values:
            if value not in destination:
                destination.append(value)

    def _collect_couplings(self, cpp_helas_call_writer):
        """Add the couplings of the matrix element that the HELAS writer has
        just written, and its FP64 pair routines, to those of the shared
        model library."""
        for attribute in ('wanted_ordered_dep_couplings',
                          'wanted_ordered_indep_couplings',
                          'wanted_ordered_flv_couplings'):
            self._append_unique(self._wanted_couplings,
                                getattr(cpp_helas_call_writer, attribute, []))
        self._append_unique(self._wanted_pair_routines,
                            sorted(getattr(cpp_helas_call_writer, 'pair_fp64_routines', ())))

    def prepare_nlo_tree(self, model):
        """Install only the common files required by generated real MEs."""
        if self._nlo_model_prepared:
            return
        for directory in ('src', 'lib', 'SubProcesses'):
            os.makedirs(pjoin(self.dir_path, directory), exist_ok=True)
        destinations = ('src', 'src/rambo', 'SubProcesses', 'backend/common',
                        'backend/cpu', 'backend/simd', 'backend/gpu')
        for destination in destinations:
            os.makedirs(pjoin(self.dir_path, destination), exist_ok=True)
            for source in self.from_template.get(destination, []):
                files.cp(source, pjoin(self.dir_path, destination,
                                       os.path.basename(source)))
        # the Fortran shims of the reductions of the C++ virtual and the
        # kinematics of its rescue (madmatrix/nlo_virtual.py)
        common = pjoin(self.backend_template_dir, 'common')
        for name in template_sources(common, ('.f90', '.inc')):
            files.cp(pjoin(common, name), pjoin(self.dir_path, 'backend', 'common', name))
        replacements = self.get_makefile_replace_dict(model)
        self.lib_model_name = replacements['model']
        src_make = self.read_template_file(self.template_src_make) % replacements
        with open(pjoin(self.dir_path, 'src', 'makefile'), 'w') as stream:
            stream.write(src_make)
        self.write_p_makefiles(model)
        arithmetics_src = pjoin(self.madmatrix_templates, 'Arithmetics')
        arithmetics_dst = pjoin(self.dir_path, 'src', 'Arithmetics')
        if os.path.isdir(arithmetics_src):
            os.makedirs(arithmetics_dst, exist_ok=True)
            for name in self.arithmetics_headers():
                files.cp(pjoin(arithmetics_src, name),
                         pjoin(arithmetics_dst, name))
            shutil.copytree(pjoin(arithmetics_src, 'CompleXDW'), pjoin(arithmetics_dst, 'CompleXDW'), dirs_exist_ok=True)
        files.cp(pjoin(self.madmatrix_templates, 'src', nlo_pair_fp64.SUPPORT_HEADER),
                 pjoin(self.dir_path, 'src', nlo_pair_fp64.SUPPORT_HEADER))
        self._nlo_model_prepared = True

    def nlo_tree_dependencies(self):
        """Return worker-local tree dependencies for low-memory generation."""
        return {
            'lorentz': self._wanted_lorentz,
            'couplings': self._wanted_couplings,
            'loop_lorentz': self._wanted_loop_lorentz,
            'pair_routines': self._wanted_pair_routines,
        }

    def merge_nlo_tree_dependencies(self, dependencies):
        """Merge dependencies returned by an isolated low-memory worker."""
        if not dependencies:
            return
        self._append_unique(self._wanted_lorentz,
                            dependencies.get('lorentz', []))
        self._append_unique(self._wanted_couplings,
                            dependencies.get('couplings', []))
        self._append_unique(self._wanted_loop_lorentz,
                            dependencies.get('loop_lorentz', []))
        self._append_unique(self._wanted_pair_routines,
                            dependencies.get('pair_routines', []))

    def _configure_nlo_process_exporter(self, matrix_element,
                                        cpp_helas_call_writer, **options):
        """Create an NLO-real process writer with the production settings
        (options: those of an NLO Born library, see generate_born_process)."""
        self.check_spins(matrix_element)
        self.check_split_orders(matrix_element)
        cpp_helas_call_writer.use_flavor_mask = self.use_flavor_mask
        cpp_helas_call_writer.physical_flavor_indices = True
        # The reals only: the Borns run in FP64 (madmatrix_nlo.mk)
        cpp_helas_call_writer.pair_fp64 = not (
            options.get('library_unit') or 'nlo_born_data' in options)
        cpp_helas_call_writer.zero_width_parameters = self.nlo_zero_widths(
            matrix_element.get('processes')[0])
        cpp_helas_call_writer.cmd_options = self.nlo_output_options(**options)
        options.setdefault('evolves_running', True)
        return self.oneprocessclass(
            matrix_element, cpp_helas_call_writer,
            merge_same_topologies=self.opt.get('merge_same_topologies', True),
            physical_flavor_indices=True, nlo_real_order_blocks=True,
            **options)

    def nlo_output_options(self, library_unit=False, **_options):
        """The output options of an NLO matrix element. Its directory carries
        the recipe of the recycled build, as in an LO output ('auto',
        madgraph_interface.do_output), unless --hel_recycling=False: the run
        card (hel_recycling_real, hel_recycling_born) decides at launch whether
        it is built (madmatrix/nlo_hel_recycling.py). An EW Sudakov unit has no
        build of its own and is compiled for the derivatives too, which are
        never recycled: it stays plain."""
        output_options = dict(self.opt.get('output_options') or {})
        if library_unit:
            output_options['hel_recycling'] = False
        else:
            output_options.setdefault('hel_recycling', 'auto')
        return output_options

    @staticmethod
    def _defer_hel_recycling(process_exporter, write=True):
        """Record the recipe of the recycled build of the directory that
        process_exporter has just written (hel_recycling_filter.defer_at_output),
        now and not in a pass over every directory at the end: the low-memory
        generation writes the directories in worker processes. Without write,
        only forget it (prime_nlo_tree_dependencies writes no directory)."""
        warmups = model_handling.OneProcessExporterMadMatrix._hr_warmups
        if process_exporter not in warmups:
            return
        warmups.remove(process_exporter)
        if write:
            hel_recycling_filter.defer_directory(process_exporter)

    def nlo_zero_widths(self, process):
        """The widths that an NLO run compiles as zero (zero_nlo_widths) in
        the matrix elements of process: those of the external particles, but
        only of the coloured ones without the mixed expansion."""
        model = process.get('model')
        externals = [model.get_particle(leg.get('id'))
                     for leg in process.get('legs_with_decays')]
        mixed = self.opt.get('nlo_mixed_expansion', True)
        return set(particle.get('width') for particle in externals
                   if mixed or particle.get('color') != 1) - {'ZERO'}

    def prime_nlo_tree_dependencies(self, fks_matrix_element,
                                    cpp_helas_call_writer, born_registry=None):
        """Preseed global coupling indices before low-memory workers fork.

        Every low-memory worker owns a copy of the HELAS writer. Without this
        ordered, one-matrix-element-at-a-time pass each copy would number its
        first coupling from zero while the shared model library retains one
        global coupling table. Building the C++ replacement dictionary is
        sufficient to discover the exact production order. It writes no file:
        the exporters are priming ones (OneProcessExporterMadMatrix.priming),
        whose path is no directory of the output. The Born libraries
        (generate_born_process) come after the reals of their FKS matrix
        element, as when they are written.
        """
        primed = [(fksreal.matrix_element, {})
                  for fksreal in fks_matrix_element.real_processes]
        born = self.nlo_born_library(fks_matrix_element, born_registry)
        if born and born['data']:
            primed.append((fks_matrix_element.born_me,
                           dict(nlo_born_data=born['data']['header'])))
            # its EW Sudakov amplitudes (_generate_ewsudakov_units)
            primed += [(entry['matrix_element'], {})
                       for entry in nlo_ewsudakov.units(born['sudakov'])]
            # its extra counterterms (generate_extra_counterterm)
            for extra in fks_matrix_element.extra_cnt_me_list:
                try:
                    header = nlo_born.counterterm_data(extra)['header']
                except nlo_born.NloBornDataError:
                    continue
                primed.append((extra, dict(nlo_born_data=header)))
        for matrix_element, options in primed:
            self._append_unique(self._wanted_lorentz,
                                matrix_element.get_used_lorentz())
            process_exporter = self._configure_nlo_process_exporter(
                matrix_element, cpp_helas_call_writer, **options)
            process_exporter.priming = True
            try:
                process_exporter.write_process_cc_file(False)
            finally:
                process_exporter.restore_original_numbering()
                self._defer_hel_recycling(process_exporter, write=False)
            self._collect_couplings(cpp_helas_call_writer)

    def _generate_real_directory(self, matrix_element, cpp_helas_call_writer,
                                 directory, **options):
        """PMM_B<born>_R<real> (directory) of a real, or PMM_B<born>_B with
        the options of an NLO Born library (generate_born_process)."""
        process_exporter = self._configure_nlo_process_exporter(
            matrix_element, cpp_helas_call_writer, **options)
        dirpath = pjoin(self.dir_path, 'SubProcesses', directory)
        if os.path.exists(dirpath):
            raise RuntimeError('duplicate MadMatrix NLO directory %s' %
                               dirpath)
        os.makedirs(dirpath)
        unit = options.get('library_unit', False)
        with misc.chdir(dirpath):
            logger.info('Creating NLO %s files in directory %s',
                        'EW Sudakov' if unit else
                        'Born' if 'nlo_born_data' in options else 'real', dirpath)
            process_exporter.path = dirpath
            process_exporter.generate_process_files()
            self._defer_hel_recycling(process_exporter)
            # a unit is built by the makefile of the library it belongs to
            for name in self.to_link_in_P if not unit else ():
                files.ln(pjoin(self.dir_path, 'SubProcesses', name), '.',
                         name=name)
        return process_exporter

    def _generate_ewsudakov_units(self, sudakov, cpp_helas_call_writer, directory):
        """The amplitudes of the EW Sudakov approximation of the Born whose
        library is directory (sudakov: its nlo_ewsudakov.ewsudakov_data), each
        in directory/EWSudakov/<name>: units of that library
        (backend/common/EWSudakovUnit.cc)."""
        for entry in nlo_ewsudakov.units(sudakov):
            matrix_element = entry['matrix_element']
            name = '%s/EWSudakov/%s' % (directory, entry['name'])
            if self.real_running_blocks(matrix_element, name, kind='EW Sudakov amplitude'):
                raise MadMatrixRefusal(
                    'The EW Sudakov amplitudes of an NLO Born with parameters that '
                    'running.py evolves are not available in MadMatrix.')
            self._append_unique(self._wanted_lorentz,
                                matrix_element.get_used_lorentz())
            self._generate_real_directory(matrix_element, cpp_helas_call_writer,
                                          name, library_unit=True)
            self._collect_couplings(cpp_helas_call_writer)

    def generate_real_processes(self, fks_matrix_element,
                                cpp_helas_call_writer, born_number,
                                process_id, global_squared_orders,
                                born_registry=None, quad_libraries=None,
                                virtual=True):
        """Write all distinct real MEs and the exact physical-row manifest,
        then the NLO Born library of the P directory, if it writes one
        (generate_born_process: born_registry is born_support's). A process
        without real emission ([LOonly]) has no real library, no manifest and
        no bridge: its Fortran chooser returns zero (None). Its P directory
        still builds its Born library (_write_nlo_born_build). Without
        virtual (output standalone_fortran --fks, whose checks never call
        it), no C++ virtual is written."""
        if not fks_matrix_element.real_processes:
            born = self.generate_born_process(
                fks_matrix_element, cpp_helas_call_writer, born_number,
                process_id, born_registry)
            virtual = self.generate_virtual_process(
                fks_matrix_element, born_number, process_id,
                quad_libraries) if virtual else None
            if (born and born['library_process_id']) or \
                    self.virtual_library_directories(virtual):
                self._write_nlo_born_build(
                    pjoin(self.dir_path, 'SubProcesses', process_id),
                    self.born_library_directories(born),
                    self.sudakov_library_directories(born),
                    self.virtual_library_directories(virtual))
            return None
        reals = []
        local_orders = {}
        for real_number, fksreal in enumerate(
                fks_matrix_element.real_processes, start=1):
            matrix_element = fksreal.matrix_element
            directory = 'PMM_B%d_R%d' % (born_number + 1, real_number)
            running = self.real_running_blocks(matrix_element, directory)
            # Capture tree dependencies before OneProcess generation: HELAS
            # writers are allowed to annotate the shared model for their own
            # later conversion pass.
            self._append_unique(self._wanted_lorentz,
                                matrix_element.get_used_lorentz())
            process_exporter = self._generate_real_directory(
                matrix_element, cpp_helas_call_writer, directory)
            self._collect_couplings(cpp_helas_call_writer)
            squared_orders = [list(order) for order in
                              matrix_element.get_split_orders_mapping()[0]]
            if not squared_orders:
                squared_orders = [[]]
            local_orders[real_number] = squared_orders
            split = export_v4.split_order_tables(matrix_element)
            # The GPU kernels return a single squared order, and do not
            # evolve the parameters of running.py
            gpu = not running and (not split or split['nampso'] <= 1)
            reals.append({
                'id': real_number,
                'library_process_id': directory,
                'local_flavours': process_exporter.physical_flavor_rows(),
                'local_squared_orders': squared_orders,
                'running': self.running_entry(running),
                'physical_g': self.physical_g(matrix_element, running),
                'backend_capabilities': {
                    'scalar': True,
                    'simd': True,
                    'cuda': gpu,
                    'hip': gpu,
                },
                'process_fingerprint': process_exporter.process_fingerprint(),
                'diagram_count': len(matrix_element.get('diagrams')),
                'channel_diagrams': self.real_channel_diagrams(
                    matrix_element, process_exporter),
            })

        global_orders = [list(order) for order in global_squared_orders]
        rows = []
        flavor_map = fks_matrix_element.get_fks_flavor_map(
            resolve_virtual=False)
        fks_infos = fks_matrix_element.get_fks_info_list(
            resolve_virtual=False)
        for row_number, entry in enumerate(flavor_map, start=1):
            real_number = entry['n_me']
            mapping = []
            for order in local_orders[real_number]:
                try:
                    mapping.append(global_orders.index(order) + 1)
                except ValueError:
                    raise RuntimeError(
                        'local real squared order %s is absent from global '
                        'AMP_SPLIT for %s' % (order, process_id))
            rows.append({
                'fks_row': row_number,
                'topology': entry['fks_config_index'],
                'real_me_id': real_number,
                'fortran_flavour_index': entry['real_flavor_index'],
                'madmatrix_flavour_index': entry['real_flavor_index'] - 1,
                'pdgs': list(entry['real_pdgs']),
                'local_to_global': mapping,
                'identity': self.real_row_identity(
                    fks_matrix_element, fks_infos, row_number, entry),
            })

        process = fks_matrix_element.born_me.get('processes')[0]
        manifest = {
            'version': NLO_REAL_MANIFEST_VERSION,
            'library_model': self.lib_model_name,
            'process_id': process_id,
            'nexternal': fks_matrix_element.get_nexternal_ninitial()[0],
            'split_order_names': list(process.get('split_orders') or []),
            'global_squared_orders': global_orders,
            'real_matrix_elements': reals,
            'fks_rows': rows,
        }
        self.check_manifest_rows(manifest)
        process_path = pjoin(self.dir_path, 'SubProcesses', process_id)
        self._write_real_manifest(manifest, process_path)
        born = self.generate_born_process(
            fks_matrix_element, cpp_helas_call_writer, born_number,
            process_id, born_registry)
        virtual = self.generate_virtual_process(
            fks_matrix_element, born_number, process_id,
            quad_libraries) if virtual else None
        # The P directory's build makes its Born and virtual libraries with
        # its reals
        self._write_bridge_config(manifest, process_path,
                                  self.born_library_directories(born),
                                  self.sudakov_library_directories(born),
                                  self.virtual_library_directories(virtual))
        self._write_fortran_routing(manifest, process_path,
                                    born_prefetch=born_registry is not None)
        return manifest

    @staticmethod
    def real_channel_diagrams(matrix_element, process_exporter):
        """The numbers of the diagrams of a real library whose weight it
        returns with the squared orders (the diagram weights of
        nlo_real_bridge.h): those of the channels of its multi-channel map.
        The Fortran real channels (export_fks.get_real_channels) must be
        among them."""
        diagrams = matrix_element.get('diagrams')
        return sorted(set(diagrams[index].get('number')
                          for indices in process_exporter.multi_channel_map.values()
                          for index in indices))

    @staticmethod
    def real_running_blocks(matrix_element, directory, kind='real'):
        """The running_blocks of a real (or Born) matrix element
        (model_handling), which its library evolves to the extra scale of
        each event. Refuses one that follows the scales of the event in any
        other way: through MU_R or mu' (event_scale_dependence), or through
        running that MadMatrix does not evaluate (process_running_blocks)."""
        scale = ProcessExporterMadMatrixStandalone.event_scale_dependence(
            matrix_element)
        if scale:
            raise MadMatrixRefusal(
                'NLO %s %s depends on the scales of the event through %s, '
                'which the MadMatrix matrix elements do not follow.'
                % (kind, directory, ', '.join(scale)))
        try:
            return model_handling.process_running_blocks(matrix_element)
        except MadMatrixRefusal as error:
            raise MadMatrixRefusal('NLO %s %s: %s' % (kind, directory, error))

    def physical_g(self, matrix_element, running):
        """Is the MadMatrix NLO library of matrix_element (a real, a Born or
        an extra counterterm) evaluated at the physical g, not at unit g and
        rescaled by g**QCD (nlo_real_bridge.cc, mc_born_madmatrix)? So is a
        running one, and one whose squared orders are not g**QCD times their
        value at unit g (born_support.scales_as_qcd: heft's G**2 Higgs
        couplings have order HIG)."""
        if running:
            return True
        model = matrix_element.get('processes')[0].get('model')
        if getattr(self, '_qcd_scaling', (None,))[0] is not model:
            self._qcd_scaling = (model, born_support.couplings_scaling_as_qcd(model))
        if born_support.scales_as_qcd(matrix_element, model, self._qcd_scaling[1]):
            return False
        logger.info('%s is not g**QCD times its value at unit g: its MadMatrix '
                    'library takes the physical g',
                    matrix_element.get('processes')[0].nice_string(
                        print_weighted=False, prefix=False))
        return True

    @staticmethod
    def running_entry(running):
        """The manifest entry of running_blocks: the param_card blocks of the
        parameters that running.py evolves and the couplings use, each with
        the Fortran variable of its scale (RunningBlocks.h); None for an
        ordinary matrix element."""
        return [{'block': block, 'scale': 'mdl__%s__scale' % block}
                for block in dict.fromkeys(entry.scale_block for entry in running)] or None

    @staticmethod
    def real_row_identity(fks_matrix_element, fks_infos, row_number, entry):
        """The identity of the process that an FKS row evaluates: its
        external states (PDG, initial or final, polarization, tag, on-shell
        flag) in leg order, and its amplitude restrictions, as
        born_support.json lists the processes of a sector
        (fks_common.external_process_identity). A replay of the ME journal
        finds the same process in another output by it (me_journal.f90)."""
        import madgraph.fks.fks_common as fks_common
        if row_number > len(fks_infos) or \
                fks_infos[row_number - 1]['n_me'] != entry['n_me']:
            raise RuntimeError(
                'NLO real row %d has no FKS sector of real %d'
                % (row_number, entry['n_me']))
        info = fks_infos[row_number - 1]
        real = fks_matrix_element.real_processes[entry['n_me'] - 1]
        pdgs = list(entry['real_pdgs'])
        for process in fks_common.physical_fks_processes(
                real.matrix_element, info):
            if [leg['id'] for leg in process.get_legs_with_decays()] == pdgs:
                return json.loads(json.dumps(
                    fks_common.external_process_identity(
                        process, real.particle_tags)))
        raise RuntimeError('NLO real row %d (PDGs %s) is no process of its '
                           'FKS sector' % (row_number, pdgs))

    @classmethod
    def check_nlo_processes(cls, options, fks_matrix_elements):
        """Refuse what MadMatrix cannot evaluate, as far as the options of the
        interface and the generated FKSHelasProcesses tell it: before the
        output writes anything. The rest is refused while it is written."""
        if options['OLP'] != 'MadLoop':
            raise MadMatrixRefusal('The virtuals of an OLP (%s) need the generated '
                                   'Fortran matrix elements.' % options['OLP'])
        for me in fks_matrix_elements:
            born, virtual = me.born_me, me.virt_matrix_element
            name = 'P%s' % born.get('processes')[0].shell_string()
            if virtual and not options['loop_optimized_output']:
                raise MadMatrixRefusal('MadMatrix evaluates the virtual of %s only '
                                       'with loop_optimized_output True.' % name)
            reason = cls.nlo_born_fortran_reason(me)
            if reason:
                raise MadMatrixRefusal('The NLO Born of %s cannot be evaluated by '
                                       'MadMatrix (%s).' % (name, reason))
            trees = [('Born', born)] + \
                    [('extra counterterm', extra) for extra in me.extra_cnt_me_list] + \
                    [('real', real.matrix_element) for real in me.real_processes]
            for matrix_element in [tree for _, tree in trees] + ([virtual] if virtual else []):
                cls.check_spins(matrix_element)
            running = [cls.real_running_blocks(
                           tree, tree.get('processes')[0].shell_string(), kind)
                       for kind, tree in trees]
            if me.ewsudakov and any(running):
                raise MadMatrixRefusal(
                    'The EW Sudakov amplitudes of an NLO process with parameters '
                    'that running.py evolves are not available in MadMatrix.')

    @staticmethod
    def nlo_born_fortran_reason(fks_matrix_element):
        """Why the Born provider of fks_matrix_element keeps the Fortran Born,
        or None when its MadMatrix NLO Born library can serve it."""
        born = fks_matrix_element.born_me
        process = born.get('processes')[0]
        legs = process.get('legs')
        if any(leg.get('polarization') for leg in legs):
            return 'polarised Born legs'
        if process.get('decay_chains') or any(leg.get('onium') for leg in legs):
            return 'decay chains or bound states in the Born'
        # Parameters that running.py evolves are evaluated by the library at
        # the extra scale of each event (the manifest's running entry), as
        # for the NLO reals; any other scale dependence is not
        scale = ProcessExporterMadMatrixStandalone.event_scale_dependence(born)
        if scale:
            return 'scale dependence beyond alpha_s (%s)' % ', '.join(scale)
        return None

    def nlo_born_library(self, fks_matrix_element, born_registry):
        """What the P directory of fks_matrix_element writes of the NLO Born
        library of its Born provider: None when it writes nothing (no
        born_support registry, or another P directory of the same provider
        writes it), else dict(process_id, entry=its registry entry,
        data=nlo_born.born_data or None, reason=why the provider keeps the
        Fortran Born, or None, sudakov=nlo_ewsudakov.ewsudakov_data of its
        EW Sudakov amplitudes, None without them)."""
        if not born_registry:
            return None
        from madgraph.iolibs import export_fks
        process_id = export_fks.born_dir_name(
            fks_matrix_element.born_me.get('processes')[0])
        entry = born_registry.get(process_id)
        if entry is None or entry['source'] != process_id:
            return None
        reason = self.nlo_born_fortran_reason(fks_matrix_element)
        data = sudakov = None
        if reason is None:
            try:
                data = nlo_born.born_data(fks_matrix_element)
                if fks_matrix_element.ewsudakov:
                    sudakov = nlo_ewsudakov.ewsudakov_data(fks_matrix_element)
            except (nlo_born.NloBornDataError, nlo_ewsudakov.NloEwSudakovError) as error:
                data, reason = None, str(error)
        return dict(process_id=process_id, entry=entry, data=data,
                    sudakov=sudakov, reason=reason)

    def generate_born_process(self, fks_matrix_element, cpp_helas_call_writer,
                              born_number, process_id, born_registry):
        """The MadMatrix library of the Born of a Born provider,
        PMM_B<born>_B, and its nlo_born_manifest.json, in the P directory
        that is the provider's source (born_support.prepare: P directories
        with equal Born providers share one), from the Born matrix element of
        born.f (dev/notes/nlo_madmatrix_born_phase3c.md). A Born that the
        library cannot serve is refused: an mg7 output has no
        Fortran Born. Returns the manifest, None if the P directory writes
        none."""
        library = self.nlo_born_library(fks_matrix_element, born_registry)
        if library is None:
            return None
        if library['process_id'] != process_id:
            raise RuntimeError('NLO Born library of %s written for %s' %
                               (library['process_id'], process_id))
        entry = library['entry']
        born = fks_matrix_element.born_me
        process = born.get('processes')[0]
        manifest = {
            'version': NLO_BORN_MANIFEST_VERSION,
            'library_model': self.lib_model_name,
            'process_id': process_id,
            'provider': entry['provider'],
            'contexts': sorted(name for name, other in born_registry.items()
                               if other['provider'] == entry['provider']),
            'library_process_id': None,
            'fortran_reason': library['reason'],
        }
        if library['reason']:
            # An mg7 output has no Fortran Born to fall back to
            # (dev/notes/nlo_mg7_fortran_free_phase3e.md, "The Born part")
            raise MadMatrixRefusal(
                'The NLO Born of %s cannot be evaluated by MadMatrix (%s).'
                % (process_id, library['reason']))
        else:
            data = library['data']
            directory = 'PMM_B%d_B' % (born_number + 1)
            # A running Born: the library evolves its parameters to the
            # extra scale of each event (mc_born_madmatrix)
            running = self.real_running_blocks(born, directory, kind='Born')
            self._append_unique(self._wanted_lorentz, born.get_used_lorentz())
            sudakov = library['sudakov']
            process_exporter = self._generate_real_directory(
                born, cpp_helas_call_writer, directory,
                nlo_born_data=data['header'],
                nlo_ewsudakov_data=sudakov and sudakov['header'])
            self._collect_couplings(cpp_helas_call_writer)
            if sudakov:
                self._generate_ewsudakov_units(sudakov, cpp_helas_call_writer, directory)
            squared_orders, amplitude_orders = born.get_split_orders_mapping()
            # The rows of born.f's NHEL (FKS export, get_helicity_lines) in
            # the order of the library's tHel
            helicities = [list(h) for h in born.get_helicity_matrix(
                allow_reverse=True)]
            fortran_helicities = [list(h) for h in born.get_helicity_matrix()]
            if sorted(map(tuple, helicities)) != sorted(map(tuple, fortran_helicities)):
                raise RuntimeError('the helicities of the MadMatrix Born of %s '
                                   'are not those of born.f' % process_id)
            flavours = process_exporter.physical_flavor_rows()
            channels = self.born_channel_diagrams(born, process_exporter,
                                                  process_id)
            manifest.update({
                'library_process_id': directory,
                'process_fingerprint': process_exporter.process_fingerprint(),
                'color_basis_fingerprint': data['fingerprint'],
                'nexternal': born.get_nexternal_ninitial()[0],
                'nincoming': born.get_nexternal_ninitial()[1],
                'ncolor': max(1, len(born.get('color_basis'))),
                'ndiagrams': len(born.get('diagrams')),
                # the amplitude order of each diagram (0-based), as
                # UMAMI_META_DIAGRAM_AMPLITUDE_ORDERS
                'diagram_amplitude_orders': data['diagram_orders'],
                # the number of the first amplitude of each diagram: the
                # Born multi-channel (born_conf.inc's mapconfig) reads the
                # weight of a channel diagram there
                'diagram_amplitudes': [diagram.get('amplitudes')[0].get('number')
                                       for diagram in born.get('diagrams')],
                'channel_diagrams': channels,
                'split_order_names': list(process.get('split_orders') or []),
                'squared_orders': [list(order) for order in squared_orders] or [[]],
                'amplitude_orders': [list(order) for order, _ in amplitude_orders] or [[]],
                'flavours': flavours,
                'helicities': helicities,
                'fortran_helicity_rows': [helicities.index(h) + 1
                                          for h in fortran_helicities],
                # the colour representation of each leg and the pairs of legs
                # of UMAMI_OUT_COLOR_CORRELATED, as the library's metadata
                'colors': data['colors'],
                'color_pairs': data['color_pairs'],
                'spin_legs': data['spin_legs'],
                'sectors': self._nlo_born_sectors(fks_matrix_element, flavours,
                                                  data['spin_legs']),
                'running': self.running_entry(running),
                'physical_g': self.physical_g(born, running),
                'ewsudakov': sudakov and nlo_ewsudakov.manifest_entry(sudakov),
                'backend_capabilities': {'scalar': True, 'simd': True,
                                         'cuda': False, 'hip': False},
            })
            manifest['extra_counterterms'] = [
                self.generate_extra_counterterm(
                    fks_matrix_element, cpp_helas_call_writer, born_number,
                    process_id, number)
                for number in range(1, len(fks_matrix_element.extra_cnt_me_list) + 1)]
        path = pjoin(self.dir_path, 'SubProcesses', process_id,
                     'nlo_born_manifest.json')
        with open(path, 'w') as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2)
            stream.write('\n')
        return manifest

    def generate_extra_counterterm(self, fks_matrix_element, cpp_helas_call_writer,
                                   born_number, process_id, number):
        """The MadMatrix library of extra counterterm number (born_cnt_<k>.f,
        extra_cnt_me_list) of the Born provider of fks_matrix_element,
        PMM_B<born>_C<number>, beside its Born library, and its entry in the
        manifest's extra_counterterms: the Born of another process (a photon
        for a gluon) that some FKS sectors subtract, with its spin-correlated
        form at their leg ij (extra_cnt, born_support.madmatrix_extra).
        Refused as the Born is."""
        extra = fks_matrix_element.extra_cnt_me_list[number - 1]
        directory = 'PMM_B%d_C%d' % (born_number + 1, number)
        try:
            data = nlo_born.counterterm_data(extra)
        except nlo_born.NloBornDataError as error:
            raise MadMatrixRefusal(
                'The extra counterterm %d of the NLO Born of %s cannot be '
                'evaluated by MadMatrix (%s).'
                % (number, process_id, error))
        running = self.real_running_blocks(extra, directory,
                                           kind='extra counterterm')
        self._append_unique(self._wanted_lorentz, extra.get_used_lorentz())
        process_exporter = self._generate_real_directory(
            extra, cpp_helas_call_writer, directory, nlo_born_data=data['header'])
        self._collect_couplings(cpp_helas_call_writer)
        squared_orders, amplitude_orders = extra.get_split_orders_mapping()
        flavours = process_exporter.physical_flavor_rows()
        process = extra.get('processes')[0]
        return {
            'counterterm': number,
            'library_process_id': directory,
            'library_model': self.lib_model_name,
            'process_fingerprint': process_exporter.process_fingerprint(),
            'color_basis_fingerprint': data['fingerprint'],
            'nexternal': extra.get_nexternal_ninitial()[0],
            'ncolor': max(1, len(extra.get('color_basis'))),
            'ndiagrams': len(extra.get('diagrams')),
            'diagram_amplitude_orders': data['diagram_orders'],
            'split_order_names': list(process.get('split_orders') or []),
            'squared_orders': [list(order) for order in squared_orders] or [[]],
            'amplitude_orders': [list(order) for order, _ in amplitude_orders] or [[]],
            'flavours': flavours,
            'helicities': [list(h) for h in extra.get_helicity_matrix(allow_reverse=True)],
            'colors': data['colors'],
            'color_pairs': [],
            'spin_legs': data['spin_legs'],
            'sectors': self._nlo_extra_sectors(fks_matrix_element, number, flavours,
                                               data['spin_legs']),
            'running': self.running_entry(running),
            'physical_g': self.physical_g(extra, running),
        }

    @staticmethod
    def born_library_directories(manifest):
        """The library directories of an nlo_born_manifest.json: the Born's
        and those of its extra counterterms; none for None."""
        if not manifest or not manifest.get('library_process_id'):
            return []
        return [manifest['library_process_id']] + [
            extra['library_process_id']
            for extra in manifest.get('extra_counterterms') or ()]

    @staticmethod
    def virtual_library_directories(manifest):
        """The library directory of an nlo_virtual_manifest.json: none for
        None or a virtual that keeps the Fortran."""
        if not manifest or not manifest.get('library_process_id'):
            return []
        return [manifest['library_process_id']]

    def generate_virtual_process(self, fks_matrix_element, born_number,
                                 process_id, quad_libraries=None):
        """The C++ virtual of the P directory process_id, PMM_B<born>_V
        (madmatrix/nlo_virtual.py), and its nlo_virtual_manifest.json: its
        kernel, couplings, UMAMI entry point and rescue. The reductions are
        those that MadLoop would link, from the link line of
        SubProcesses/makefile_loop and quad_libraries, the loop exporter's
        quad_precision_libraries (_write_virtual_common). Its loop routines are those of
        src/LoopHelAmps_<model>.h, its tree routines among those of the
        output's tree model (finalize_nlo_model). The output has no
        MadLoop virtual (G7, dev/notes/nlo_madmatrix_virtual_phase3d.md): a
        virtual that the C++ cannot evaluate is refused. Returns the
        manifest, None without a virtual."""
        loop_me = fks_matrix_element.virt_matrix_element
        if not loop_me:
            return None
        from madmatrix import nlo_virtual
        process_path = pjoin(self.dir_path, 'SubProcesses', process_id)
        # the filter files have MadLoop's names, without a prefix in an NLO output
        manifest, writer = self._write_virtual_library(
            loop_me, 'PMM_B%d_V' % (born_number + 1), process_id,
            nlo_virtual.madloop_link_line(
                pjoin(self.dir_path, 'SubProcesses', 'makefile_loop')),
            quad_libraries, self.nlo_zero_widths(loop_me.get('processes')[0]))
        # the Fortran bridge (virtual_madmatrix.f) in place of MadLoop
        with open(pjoin(process_path, 'nlo_virtual.inc'), 'w') as stream:
            stream.write(nlo_virtual.bridge_include(manifest, writer.nsqso_born))
        with open(pjoin(process_path, nlo_virtual.RUNNING_SOURCE), 'w') as stream:
            stream.write(nlo_virtual.running_source(manifest))
        with open(pjoin(process_path, 'nlo_virtual.mk'), 'w') as stream:
            stream.write(nlo_virtual.bridge_fragment(manifest))
        files.ln(pjoin(self.dir_path, 'SubProcesses', nlo_virtual.BRIDGE_SOURCE),
                 process_path)
        self._write_virtual_manifest(manifest, process_path)
        return manifest

    @staticmethod
    def _write_virtual_manifest(manifest, dirpath):
        """nlo_virtual_manifest.json, which finalize_nlo_virtuals reads."""
        with open(pjoin(dirpath, 'nlo_virtual_manifest.json'), 'w') as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2)
            stream.write('\n')

    def _write_virtual_library(self, loop_me, directory, process_id, link_line,
                               quad_libraries, zero_widths=(), filter_prefix=''):
        """The library of the C++ virtual loop_me in SubProcesses/<directory>,
        and what the virtuals share (_write_virtual_common): of the NLO output
        (generate_virtual_process) and of the standalone one
        (ProcessExporterMadMatrixLoopStandalone). Its reductions are those of
        link_line, MadLoop's, and of quad_libraries, the loop exporter's
        quad_precision_libraries; the widths zero_widths are zero in its
        couplings; filter_prefix starts the names of its filter files in
        MadLoop5_resources. Returns its manifest and the writer of its
        kernel."""
        from madmatrix import loop_numerator, loop_couplings, nlo_virtual
        model = loop_me.get('processes')[0].get('model')
        struct = 'LoopNumerator_%s' % re.sub(r'\W', '_', directory)
        complex_mass = bool(self.opt.get('complex_mass_scheme'))
        try:
            text, writer = loop_numerator.write_loop_numerator(
                loop_me, struct, complex_mass)
            # the parameters that running.py evolves, which the couplings of
            # the virtual follow to the extra scale of each event as the
            # Born's and the reals' do (MadLoop's, through C_RUNNING)
            running = model_handling.running_blocks(
                model, set(writer.coupling_names))
            couplings_text, _, extra_scale = loop_couplings.write_loop_couplings(
                model, directory, writer.coupling_names,
                writer.parameter_names, zero_widths, running)
            fc = self.opt.get('fortran_compiler') or 'gfortran'
            words = nlo_virtual.link_words(
                link_line, pjoin(self.dir_path, 'lib') + os.sep)
            libraries = nlo_virtual.loop_libraries(words, self.dir_path,
                                                   quad_libraries, fc)
        except MadMatrixRefusal as error:
            raise MadMatrixRefusal('MadMatrix cannot evaluate the virtual of %s (%s).'
                                   % (process_id, error))
        dirpath = pjoin(self.dir_path, 'SubProcesses', directory)
        if os.path.exists(dirpath):
            raise RuntimeError('duplicate MadMatrix NLO directory %s' % dirpath)
        os.makedirs(dirpath)
        logger.info('Creating NLO virtual files in directory %s', dirpath)
        tag = nlo_virtual.model_tag(model)
        numerator = nlo_virtual.numerator_header(
            text, writer, ['HelAmps_%s.h' % tag, 'LoopHelAmps_%s.h' % tag])
        fingerprint = nlo_virtual.fingerprint(numerator + couplings_text)
        rescue = nlo_virtual.has_rescue(libraries)
        written = {
            'LoopNumerator.h': numerator,
            'LoopCouplings.h': couplings_text,
            'LoopUmami.cc': nlo_virtual.umami_main(
                process_id, struct, filter_prefix, fingerprint),
        }
        if rescue:
            written['LoopRescue.cc'] = nlo_virtual.rescue_main(process_id, struct)
        for name, content in written.items():
            with open(pjoin(dirpath, name), 'w') as stream:
                stream.write(content)
        nlo_virtual.write_export_lists(dirpath, rescue)
        self._link_library_files(dirpath)
        self._write_virtual_common(
            libraries, nlo_virtual.double_link_words(words, self.dir_path), fc)
        self._append_unique(self._wanted_loop_lorentz,
                            nlo_virtual.loop_routine_infos(loop_me))
        self._append_unique(self._wanted_lorentz,
                            nlo_virtual.tree_routine_infos(loop_me))
        manifest = {
            'version': NLO_VIRTUAL_MANIFEST_VERSION,
            'library_model': self.lib_model_name,
            'process_id': process_id,
            'library_process_id': directory,
            'fingerprint': fingerprint,
            'filter_prefix': filter_prefix,
            'split_order_names': list(writer.split_orders),
            'squared_order_count': len(writer.sqso),
            'flavour_count': len(writer.flavour_rows),
            'reductions': sorted(set(
                m for macros, _, _ in libraries for m in macros)),
            'rescue': rescue,
            'loop_routines': sorted(writer.used_routines()),
            'loop_updaters': nlo_virtual.updater_calls(numerator),
            'tree_routines': sorted(writer.used_tree_routines()),
            'running': self.running_entry(running),
            # the extra scale of running.py that its couplings read for each event
            'extra_scale': extra_scale,
            # for HTML/info.html, with the loop diagrams that MadLoop draws
            'processes': [proc.nice_string().replace('Process: ', '')
                          for proc in loop_me.get('processes')],
            'diagram_count': len([
                diagram for diagram in
                loop_me.get('base_amplitude').get('loop_diagrams')
                if diagram.get('type') > 0]),
        }
        return manifest, writer

    def _link_library_files(self, dirpath):
        """The links that a library directory without a process exporter needs
        for madmatrix.mk."""
        for name in self.to_link_in_P:
            files.ln(pjoin(self.dir_path, 'SubProcesses', name), dirpath,
                     name=name)
        files.ln(pjoin(self.dir_path, 'SubProcesses', self.p_makefiles[0]),
                 dirpath, name='makefile')

    def _write_virtual_common(self, libraries, link_words, fc):
        """The directory of what the C++ virtuals share, with their reductions
        (nlo_virtual.loop_libraries, double_link_words), which are the same
        for all of them. finalize_nlo_virtuals adds the loop routines."""
        from madmatrix import nlo_virtual
        dirpath = pjoin(self.dir_path, 'SubProcesses', nlo_virtual.COMMON_DIRECTORY)
        text = nlo_virtual.build_fragment(libraries, link_words, fc,
                                          self.dir_path, dirpath)
        path = pjoin(dirpath, 'LoopBuild.mk')
        if os.path.exists(path):
            with open(path) as stream:
                if stream.read() != text:
                    raise RuntimeError('two C++ virtuals with other reductions')
            return
        os.makedirs(dirpath, exist_ok=True)
        # the workers of a low-memory generation may write it at the same time
        partial = '%s.%d' % (path, os.getpid())
        with open(partial, 'w') as stream:
            stream.write(text)
        os.replace(partial, path)

    @staticmethod
    def sudakov_library_directories(manifest):
        """Those of born_library_directories with EW Sudakov amplitudes."""
        if not manifest or not manifest.get('ewsudakov'):
            return []
        return [manifest['library_process_id']]

    @staticmethod
    def _nlo_extra_sectors(fks_matrix_element, number, flavours, spin_legs):
        """The FKS sectors that subtract extra counterterm number (their
        extra_cnt_index), as _nlo_born_sectors: the library's flavour row of
        the counterterm (EXTRA_CNT_FLAVOR_INDEX_D) and the spin slot of the
        sector's leg ij (IJ_VALUES, born_cnt_<k>.f's GLU_IJ), and the
        identical-particle factors of the counterterm's row and of the
        sector's Born row ('identical'). born_cnt_<k>.f averages with the
        Born's factor (export_fks.get_den_factor_lines with born_me), the
        library with its own: for u u~ > d d~ g, whose d d~ pair comes from
        a gluon (Born u u~ > g g, factor 2) or a photon (u u~ > a g, 1)."""
        extra = fks_matrix_element.extra_cnt_me_list[number - 1]
        process = extra.get('processes')[0]
        born = fks_matrix_element.born_me.get('processes')[0]
        sectors = []
        for sector, info in enumerate(fks_matrix_element.get_fks_info_list(), 1):
            if info['fks_info']['extra_cnt_index'] + 1 != number:
                continue
            if 'flavor_class' in info:
                index = info['flavor_class']['extra_cnt_flavor_index'] - 1
                pdgs = list(info['flavor_class']['extra_cnt_pdgs'])
                born_pdgs = list(info['flavor_class']['born_pdgs'])
            else:
                index = 0
                pdgs = [leg['id'] for leg in process.get_legs_with_decays()]
                born_pdgs = [leg['id'] for leg in born.get_legs_with_decays()]
            if not 0 <= index < len(flavours) or list(flavours[index]) != pdgs:
                raise RuntimeError(
                    'FKS sector %d of %s: its extra counterterm %d %s is not '
                    'flavour %d of the MadMatrix library' % (
                        sector, process.shell_string(), number, pdgs, index))
            ij = info['fks_info']['ij']
            if not process['legs'][ij - 1]['massless']:
                ij = 0
            sectors.append({
                'sector': sector, 'madmatrix_flavour_index': index, 'pdgs': pdgs,
                'ij': ij, 'spin_slot': spin_legs.index(ij) if ij in spin_legs else -1,
                'identical': [born_support.identical_particle_factor(process, pdgs),
                              born_support.identical_particle_factor(born, born_pdgs)]})
        if not sectors:
            raise RuntimeError('No FKS sector of %s subtracts its extra counterterm %d'
                               % (process.shell_string(), number))
        return sectors

    @classmethod
    def born_channel_diagrams(cls, born, process_exporter, process_id):
        """The numbers of the diagrams of the Born library whose weight it
        returns (real_channel_diagrams). Refuses a Born whose Fortran
        multi-channel (export_fks.write_born_conf_file: the diagrams with
        vertices of the smallest size) has a channel that the library does
        not weigh."""
        channels = cls.real_channel_diagrams(born, process_exporter)
        numbers = [diagram.get('number') for diagram in born.get('diagrams')]
        base = born.get('base_amplitude').get('diagrams')
        smallest = min(max(len(vertex.get('legs')) for vertex in diagram.get('vertices'))
                       for diagram in base)
        fortran = [born.get('diagrams')[index].get('number')
                   for index, diagram in enumerate(base)
                   if all(len(vertex.get('legs')) <= smallest
                          for vertex in diagram.get('vertices'))]
        problems = []
        if numbers != list(range(1, len(numbers) + 1)):
            problems.append('diagram numbers %s are not 1..%d' % (numbers, len(numbers)))
        missing = sorted(set(fortran) - set(channels))
        if missing:
            problems.append('channel diagrams %s are no channel of the library' % missing)
        if problems:
            raise MadMatrixRefusal(
                'The diagram weights of the MadMatrix Born of %s cannot serve '
                'its multi-channel: %s.'
                % (process_id, '; '.join(problems)))
        return channels

    @staticmethod
    def _nlo_born_sectors(fks_matrix_element, flavours, spin_legs):
        """For each FKS sector (born.f's NFKSPROCESS): its Born row (the
        library's flavour index, 0-based, and the PDGs), the Born leg ij
        (IJ_VALUES: 0 for a massive one) and the spin slot of ij (the index
        of ij in spin_legs, -1 when the sector has no spin-correlated
        Born: the FKS subtraction uses it for gluon and photon mothers
        only)."""
        from madgraph.fks import fks_common
        born = fks_matrix_element.born_me
        process = born.get('processes')[0]
        sectors = []
        for number, info in enumerate(fks_matrix_element.get_fks_info_list(), 1):
            if 'flavor_class' in info:
                index = info['flavor_class']['born_flavor_index'] - 1
                pdgs = [leg['id'] for leg in fks_common.physical_fks_processes(
                    born, info, 'born')[0].get_legs_with_decays()]
            else:
                index = 0
                pdgs = [leg['id'] for leg in process.get_legs_with_decays()]
            if not 0 <= index < len(flavours) or list(flavours[index]) != pdgs:
                raise RuntimeError(
                    'FKS sector %d of %s: its Born row %s is not flavour %d of '
                    'the MadMatrix Born' % (number, process.shell_string(),
                                            pdgs, index))
            ij = info['fks_info']['ij']
            if not process['legs'][ij-1]['massless']:
                ij = 0
            sectors.append({
                'sector': number, 'madmatrix_flavour_index': index,
                'born_pdgs': pdgs, 'ij': ij,
                'spin_slot': spin_legs.index(ij) if ij in spin_legs else -1})
        return sectors

    @staticmethod
    def check_manifest_rows(manifest):
        """Every physical FKS row must name a flavour row of its real library
        with the same PDGs, since the bridge evaluates that row for it."""
        reals = dict((real['id'], real)
                     for real in manifest['real_matrix_elements'])
        for row in manifest['fks_rows']:
            real = reals.get(row['real_me_id'])
            index = row['madmatrix_flavour_index']
            if real is None:
                raise RuntimeError(
                    'NLO real row %d of %s names no real matrix element (%s)'
                    % (row['fks_row'], manifest['process_id'],
                       row['real_me_id']))
            flavours = real['local_flavours']
            if (row['fortran_flavour_index'] != index + 1 or
                    not 0 <= index < len(flavours) or
                    list(flavours[index]) != list(row['pdgs'])):
                raise RuntimeError(
                    'NLO real row %d of %s (PDGs %s, flavour %d) does not '
                    'match flavour row %d of %s' % (
                        row['fks_row'], manifest['process_id'], row['pdgs'],
                        row['fortran_flavour_index'], index,
                        real['library_process_id']))

    @staticmethod
    def running_scales(manifest):
        """The param_card blocks of the running reals of a manifest, each
        with the Fortran variable of its scale, in the order of the g0 that
        the generated Fortran gives the bridge (mg7_nlo_real_set_running)."""
        scales = {}
        for real in manifest['real_matrix_elements']:
            for entry in real['running'] or ():
                scales[entry['block']] = entry['scale']
        return scales

    def _write_bridge_config(self, manifest, process_path,
                             born_directories=(), sudakov_directories=(),
                             virtual_directories=()):
        """Materialize checked compile-time identities for the generic bridge
        (and the build of the reals and of born_directories, the NLO Born
        libraries the P directory writes: CPU backends only;
        sudakov_directories: those with EW Sudakov amplitudes)."""
        lines = [
            '#ifndef MG7_NLO_REAL_BRIDGE_CONFIG_H',
            '#define MG7_NLO_REAL_BRIDGE_CONFIG_H 1',
            'static const char MG7_NLO_LIBRARY_MODEL[] = %s;' %
            json.dumps(manifest['library_model']),
            'struct MG7NLORealConfig {',
            '  const char* library_process_id;',
            '  const char* fingerprint;',
            '  int squared_order_count;',
            '  int flavour_count;',
            '  // the param_card blocks of the parameters that running.py evolves',
            '  // and the couplings use, comma separated: empty for an ordinary real',
            '  const char* running_blocks;',
            '  // evaluated at the physical G, not at unit G and rescaled by g**QCD:',
            '  // running, or not g**QCD at unit G (born_support.scales_as_qcd)',
            '  int physical_g;',
            '  // bit a: leg a is a final-state QCD parton in some flavour (the xi gate)',
            '  unsigned parton_legs;',
            '};',
            'static const int MG7_NLO_PARTICLE_COUNT = %d;' %
            manifest['nexternal'],
            'static const char MG7_NLO_COUPLINGS[] = %s;' %
            json.dumps(','.join(manifest['split_order_names'])),
            'static const int MG7_NLO_COUPLING_COUNT = %d;' %
            len(manifest['split_order_names']),
            '// the running_blocks of all the reals, in the order of the g0 of',
            '// mg7_nlo_real_set_running',
            'static const char MG7_NLO_RUNNING_BLOCKS[] = %s;' %
            json.dumps(','.join(self.running_scales(manifest))),
            'static const int MG7_NLO_REAL_COUNT = %d;' %
            len(manifest['real_matrix_elements']),
            'static const MG7NLORealConfig MG7_NLO_REAL_CONFIGS[] = {']
        for real in manifest['real_matrix_elements']:
            parton_legs = sum(
                1 << leg for leg in range(2, manifest['nexternal'])
                if any(abs(row[leg]) <= 6 or row[leg] == 21
                       for row in real['local_flavours']))
            lines.append('  {"%s", "%s", %d, %d, "%s", %d, 0x%xu},' % (
                real['library_process_id'], real['process_fingerprint'],
                len(real['local_squared_orders']),
                len(real['local_flavours']),
                ','.join(entry['block'] for entry in real['running'] or ()),
                bool(real.get('physical_g') or real['running']), parton_legs))
        lines.extend(['};', '#endif'])
        with open(pjoin(process_path, 'nlo_real_bridge_config.h'), 'w') as stream:
            stream.write('\n'.join(lines) + '\n')
        for name in ('nlo_real_bridge.h', 'nlo_real_bridge.cc', 'umami.h'):
            files.ln(pjoin(self.madmatrix_templates, name), process_path,
                     name=name)
        self._write_nlo_dispatcher(
            process_path,
            [real['library_process_id']
             for real in manifest['real_matrix_elements']] + list(born_directories)
            + list(virtual_directories),
            [real['library_process_id']
             for real in manifest['real_matrix_elements']
             if real['backend_capabilities']['cuda']],
            born_directories=born_directories,
            sudakov_directories=sudakov_directories,
            virtual_directories=virtual_directories)

    def _write_nlo_born_build(self, process_path, born_directories,
                              sudakov_directories, virtual_directories=()):
        """The build of the NLO Born libraries of a P directory without real
        emission ([LOonly]): nlo_real.mk without bridge, and the fragment
        that makefile_fks_dir includes (nlo_real_offload.mk), which builds
        them before the executables. They are found at run time by the Born
        loader (mc_born_madmatrix), with the backend of the run card
        (NLO_REAL_RUNTIME_BACKEND in Source/make_opts)."""
        self._write_nlo_dispatcher(process_path,
                                   list(born_directories) + list(virtual_directories),
                                   [], bridge=False,
                                   born_directories=born_directories,
                                   sudakov_directories=sudakov_directories,
                                   virtual_directories=virtual_directories)
        fragment = [
            '# Generated build of the MadMatrix NLO Born libraries of a P',
            '# directory without real emission: no real library, no bridge.',
            *self._library_options(),
            '',
            '# The executables evaluate the Born with these libraries',
            'gensym test_soft_col_limits check_poles check_fks madevent_mintFO '
            'madevent_mintMC reweight_xsec_events: | nlo_libraries',
            '',
            '.PHONY: nlo_real_clean',
            'clean: nlo_real_clean',
            'nlo_real_clean:',
            '\t$(MAKE) -f nlo_real.mk clean',
        ]
        with open(pjoin(process_path, 'nlo_real_offload.mk'), 'w') as stream:
            stream.write('\n'.join(fragment) + '\n')

    @staticmethod
    def _library_options():
        """The lines of nlo_real_offload.mk that make the MadMatrix libraries
        of a P directory with the options of the run card.

        No file of the P directory depends on their content: the executables
        open them at run time (umami.h). So the libraries are an order-only
        prerequisite, up to date by the rules of nlo_real.mk, and the launch
        builds them itself, next to the executables
        (NLO_LIBRARIES_EXTERNAL=1, SubProcesses/build.mk)."""
        return [
            '# NLO_REAL_RUNTIME_BACKEND is the run-card nlo_real_backend, auto',
            '# resolved (set in Source/make_opts by the run interface).',
            '# NLO_REAL_BACKEND is the MadMatrix backend built.',
            '# NLO_BORN_RUNTIME_BACKEND, the CPU backend of the Born libraries,',
            '# is the same but for a GPU backend.',
            'NLO_REAL_RUNTIME_BACKEND ?= scalar',
            'NLO_REAL_BACKEND ?= $(NLO_REAL_RUNTIME_BACKEND)',
            'NLO_BORN_RUNTIME_BACKEND ?= $(NLO_REAL_BACKEND)',
            'NLO_BORN_BACKEND ?= $(NLO_BORN_RUNTIME_BACKEND)',
            'NLO_REAL_FPTYPE ?= d',
            'NLO_REAL_LIBTAG ?= $(LIBTAG)',
            'NLO_LIBRARY_MAKE = $(MAKE) --no-print-directory -f nlo_real.mk '
            'BACKEND=$(NLO_REAL_BACKEND) NLO_BORN_BACKEND=$(NLO_BORN_BACKEND) '
            'FPTYPE=$(NLO_REAL_FPTYPE) LIBTAG=$(NLO_REAL_LIBTAG)',
            '',
            '# SubProcesses/build.mk builds the libraries of all the P*',
            '# directories itself (NLO_LIBRARIES_EXTERNAL=1)',
            '.PHONY: nlo_libraries',
            'nlo_libraries:',
            'ifneq ($(NLO_LIBRARIES_EXTERNAL),1)',
            '\t+@$(NLO_LIBRARY_MAKE) libraries',
            'endif']

    def _write_nlo_dispatcher(self, process_path, directories, gpu_directories,
                              bridge=True, born_directories=(),
                              sudakov_directories=(), virtual_directories=()):
        """nlo_real.mk, the build of the MadMatrix NLO libraries of a P
        directory (directories: its reals and the Born libraries it writes;
        gpu_directories: the reals a GPU backend builds; born_directories:
        its Born libraries) and, with bridge, of its real bridge.

        The Born libraries are built for NLO_BORN_BACKEND, a CPU backend
        (the run interface sets it, NLO_BORN_RUNTIME_BACKEND): with a GPU
        backend the reals run on the GPU and the Born on the CPU, which has
        no GPU Born library (mc_born_madmatrix). Without NLO_BORN_BACKEND
        it is BACKEND, or auto (the best CPU backend) for a GPU one. Those
        with EW Sudakov amplitudes (sudakov_directories) are built with DUAL=1
        too, for the derivative of the parameter renormalisation. The
        libraries of the C++ virtual (virtual_directories) are built for the
        same CPU backend, in double (FPTYPE=d), with their reductions."""

        lists = zip(self.library_lists, (directories, gpu_directories, born_directories,
                                         virtual_directories, sudakov_directories))
        makefile = [
            '# Generated: the MadMatrix libraries that the executables of this',
            '# directory open%s (../madmatrix_nlo.mk).' % (
                ', and the bridge to its reals' if bridge else ''),
            'CXX ?= g++',
            'SUBPROCESSES := ..',
            # once each: reals of a P directory can share a library
            *('%s := %s' % (name, ' '.join(dict.fromkeys(values))) for name, values in lists),
            '',
            '.DEFAULT_GOAL := all',
            '.PHONY: all bridge clean',
            'all: libraries%s' % (' bridge' if bridge else ''),
            'include ../madmatrix_nlo.mk',
            '',
            *self._bridge_rules(bridge),
            'clean: clean_libraries',
            '\trm -f libnlo_real_bridge.so nlo_real_build_identity.h',
        ]
        with open(pjoin(process_path, 'nlo_real.mk'), 'w') as stream:
            stream.write('\n'.join(makefile) + '\n')

    @staticmethod
    def _bridge_rules(bridge=True):
        """The rules of nlo_real.mk that build the bridge of a P directory
        (none without bridge).

        The header with the identity of the build (precision, library tag,
        backends) is checked in every build. The bridge has a fixed name and is
        built from this header, so a new identity removes it before the header
        is replaced: a newer header alone is not enough, as make 3.81
        (/usr/bin/make on macOS) compares mtimes to the whole second, and a
        header rewritten in the second the bridge was linked looked up to date.
        The bridge kept loading the library of the previous identity. Its mtime
        is then read by a make of its own, after the header is settled, whatever
        the number of jobs."""
        if not bridge:
            return ['bridge:', '']
        definitions = [
            '#define MG7_NLO_REAL_FPTYPE "$(FPTYPE)"',
            '#define MG7_NLO_REAL_LIBTAG "$(LIBTAG)"',
            '#define MG7_NLO_REAL_HARD_FPTYPE "$(NLO_REAL_HARD_FPTYPE)"',
            '// backend=$(BACKEND) born_backend=$(NLO_BORN_BACKEND) CPPBLAS=$(CPPBLAS) '
            'HELINL=$(HELINL) NLO_REAL_STRICT=1 except v']
        quoted = ' '.join("'"+line+"'" for line in definitions)
        return [
            'NLO_REAL_BRIDGE := libnlo_real_bridge.so',
            'ifeq ($(shell uname -s),Darwin)',
            'NLO_REAL_BRIDGE_SONAME := -Wl,-install_name,@rpath/libnlo_real_bridge.so',
            'else',
            'NLO_REAL_BRIDGE_SONAME :=',
            'endif',
            '',
            '# The identity of the build first: a new one removes the bridge,',
            '# which a make of its own then builds',
            'bridge: nlo_real_identity',
            '\t+@$(MAKE) --no-print-directory -f nlo_real.mk $(NLO_REAL_BRIDGE)',
            '',
            '.PHONY: nlo_real_identity',
            'nlo_real_identity:',
            "\t@printf '%s\\n' "+quoted+' > nlo_real_build_identity.h.new',
            '\t@if cmp -s nlo_real_build_identity.h.new nlo_real_build_identity.h; '
            'then rm -f nlo_real_build_identity.h.new; else \\',
            '\t  rm -f $(NLO_REAL_BRIDGE); '
            'mv nlo_real_build_identity.h.new nlo_real_build_identity.h; fi',
            '',
            '$(NLO_REAL_BRIDGE): nlo_real_bridge.cc nlo_real_bridge.h '
            'nlo_real_bridge_config.h nlo_real_build_identity.h umami.h',
            '\t$(CXX) -O2 -std=c++17 -Wall -Wextra -fPIC -shared -I. '
            'nlo_real_bridge.cc -ldl $(NLO_REAL_BRIDGE_SONAME) -o $@',
            '']

    def _write_fortran_routing(self, manifest, process_path, born_prefetch=False):
        """The Fortran side of the MadMatrix reals of a P directory: the bridge
        module (nlo_real_offload.f90), the real chooser and its diagram
        weights (_write_real_chooser) and the build fragment. born_prefetch:
        the output has Born providers (born_support.f in every P directory),
        whose MadMatrix NLO Born the fixed-order cohorts prefetch too."""
        def born_use(name):
            # A stage of the MadMatrix NLO Born prefetch (mc_born_support)
            return ['  use mc_born_support, only: ' + name] if born_prefetch else []

        def born_call(call):
            return ['  call ' + call] if born_prefetch else []
        real_by_id = {
            real['id']: real for real in manifest['real_matrix_elements']}
        max_local = max(
            len(real['local_squared_orders'])
            for real in manifest['real_matrix_elements'])
        real_count = len(manifest['real_matrix_elements'])
        running_scales = self.running_scales(manifest)

        # An mg7 output has no other real matrix element: a real ME that the
        # selected GPU backend cannot evaluate stops the run. The launch
        # refuses it first (dev/notes/nlo_mg7_fortran_free_phase3e.md); these
        # stops keep a hand-made build from running anyway.
        capability_lines = []
        for backend in ('cuda', 'hip'):
            for running, reason in (
                    (False, 'have several squared orders, which the %s '
                            'backend does not return'),
                    (True, 'use parameters that running.py evolves, which the '
                           '%s backend does not evaluate')):
                refused = [str(real['id'])
                           for real in manifest['real_matrix_elements']
                           if not real['backend_capabilities'][backend] and
                           bool(real['running']) == running]
                if not refused:
                    continue
                capability_lines.extend([
                    '    if (trim(backend) == "%s") then' % backend,
                    '      write(*,\'(A)\') "MG7 NLO real MEs %s %s: use a CPU '
                    'backend"' % (','.join(refused), reason % backend),
                    '      stop 1',
                    '    end if',
                ])

        # The running constants (initialize_bridge) and the extra scale of the
        # events (mg7_nlo_real_extra_scale_g) of the reals that use
        # parameters that running.py evolves
        running_declarations = []
        running_lines = []
        running_interface = []
        extra_scale_g = [
            '',
            '! The strong coupling at the extra scale of running.py, which the',
            '! real matrix elements of this output do not use.',
            'double precision function mg7_nlo_real_extra_scale_g(slot)',
            '  implicit none',
            '  integer, intent(in) :: slot',
            '  mg7_nlo_real_extra_scale_g = 0d0',
            'end function',
        ]
        if running_scales:
            running_declarations = [
                '    use me_journal, only: journal_parameter',
                '    real(c_double) :: running_flavours, running_g0(%d)'
                % len(running_scales),
            ]
            # the ME journal records the constants under their UMAMI names,
            # as the bridge sets them (mg7_nlo_real_set_running)
            running_lines = [
                '    call mg7_nlo_real_running_constants(running_flavours, running_g0)',
                '    if (mg7_nlo_real_set_running(context, running_flavours, &',
                '        %d_c_int, running_g0) /= 0_c_int) then' % len(running_scales),
                '      call print_bridge_error("MG7 NLO real running constants")',
                '      stop 1',
                '    end if',
                '    call journal_parameter("umami:running_flavours", running_flavours)',
            ] + ['    call journal_parameter("umami:running_g0:%s", running_g0(%d))'
                 % (block, index)
                 for index, block in enumerate(running_scales, start=1)]
            running_interface = [
                '    integer(c_int) function mg7_nlo_real_set_running(handle, &',
                '        flavours, block_count, g0) bind(C)',
                '      import :: c_int, c_ptr, c_double',
                '      type(c_ptr), value :: handle',
                '      real(c_double), value :: flavours',
                '      integer(c_int), value :: block_count',
                '      real(c_double), intent(in) :: g0(*)',
                '    end function',
            ]
            extra_scale_g = [
                '',
                '! The strong coupling at the extra scale of running.py that the model',
                '! set for the event (UPDATE_AS_PARAM): the scalar one (slot 0), or',
                '! that of a coupling slot of the vector of events. 0 until the model',
                '! sets one (test_soft_col_limits sets no scale): the bridge then',
                '! leaves the parameters at their param card values, as the Fortran.',
                'double precision function mg7_nlo_real_extra_scale_g(slot)',
                '  use couplings, only: gother, gother_vec',
                '  implicit none',
                '  integer, intent(in) :: slot',
                '  if (slot > 0) then',
                '    mg7_nlo_real_extra_scale_g = gother_vec(slot)',
                '  else',
                '    mg7_nlo_real_extra_scale_g = gother',
                '  end if',
                'end function',
            ]
            self._write_running_constants(running_scales, process_path)

        cases = []
        for row in manifest['fks_rows']:
            nlocal = len(real_by_id[row['real_me_id']][
                'local_squared_orders'])
            mapping = ', '.join(str(index)
                                for index in row['local_to_global'])
            cases.extend([
                '  case (%d)' % row['fks_row'],
                '    real_me_id = %d' % row['real_me_id'],
                '    flavour = %d' % row.get('fortran_flavour_index', 1),
                '    nlocal = %d' % nlocal,
                '    local_to_global(1:nlocal) = (/ %s /)' % mapping,
            ])

        source = [
            'module mg7_nlo_real_offload_state',
            '  use, intrinsic :: iso_c_binding',
            '  implicit none',
            '  type(c_ptr), save :: context = c_null_ptr',
            '  logical, save :: initialization_attempted = .false.',
            '  ! The diagram counts of the real libraries, for the weights of the',
            '  ! real-channel partition (get_real_diagram_weights).',
            '  integer, save :: diagram_count(%d) = 0, max_diagram_count = 0' % real_count,
            '  logical, save :: trace_batches = .false., trace_ownership = .false.',
            '  ! The reals whose couplings use parameters that running.py evolves:',
            '  ! the strong coupling at the extra scale of an event (g_extra) is',
            '  ! one of their inputs.',
            '  logical, parameter :: running_real(%d) = (/ %s /)' % (
                real_count, ', '.join('.true.' if real['running'] else '.false.'
                                      for real in manifest['real_matrix_elements'])),
            '  ! The process-local bridge consumes one synchronous batch at a time.',
            '  ! Reuse packing storage; the logical count remains the order stride.',
            '  real(c_double), allocatable, save :: packed_momenta(:), packed_g(:), &',
            '    packed_g_extra(:)',
            '  real(c_double), allocatable, target, save :: packed_orders(:), packed_weights(:)',
            '  integer(c_int32_t), allocatable, save :: packed_flavour(:)',
            '  integer, allocatable, save :: packed_lanes(:)',
            '  ! Fixed-order real prefetch (dev/notes/nlo_flavour_grouping_validation.md,',
            '  ! Phase 3b). madevent_mintFO first runs a cheap pass over a cohort of',
            '  ! draws that records each real request (fo_recording), evaluates them',
            '  ! in one batch per real ME, then runs the integrand of each draw, whose',
            '  ! mg7_nlo_real_try takes the result queued by that draw (fo_lane) for',
            '  ! the same real ME, flavour, momenta, g, g_extra and e, bit for bit.',
            '  ! Any other request is evaluated as before. fo_state: 0 queued,',
            '  ! 1 evaluated, 3 used. A request that needs the diagram weights',
            '  ! (fo_diagrams) is batched only with such requests and keeps them',
            '  ! in fo_weights.',
            '  logical, save :: fo_recording = .false.',
            '  integer, save :: fo_lane = 0, fo_count = 0, fo_mode = -1',
            '  integer, allocatable, save :: fo_me(:), fo_owner(:), fo_state(:), fo_nlocal(:)',
            '  ! The FKS row and mu_R of a request are kept for the ME journal',
            '  ! (me_journal.f90); neither is part of the lookup key.',
            '  integer, allocatable, save :: fo_row(:)',
            '  real(c_double), allocatable, save :: fo_mur(:)',
            '  integer(c_int32_t), allocatable, save :: fo_flavour(:)',
            '  real(c_double), allocatable, save :: fo_momenta(:,:), fo_g(:), fo_g_extra(:), &',
            '    fo_e(:), fo_local(:,:)',
            '  logical, allocatable, save :: fo_diagrams(:)',
            '  real(c_double), allocatable, save :: fo_weights(:,:)',
            '  integer(c_int64_t), save :: fo_requests = 0, fo_batches = 0, fo_hits = 0, &',
            '    fo_misses = 0, fo_unused = 0',
            "  include 'nlo_real_backend.inc'",
            '  character(len=64), save :: backend_name = "uninitialized"',
            '',
            '  interface',
            '    integer(c_int) function mg7_nlo_real_initialize(handle, &',
            '        param_card, library_dir, backend) bind(C)',
            '      import :: c_int, c_ptr, c_char',
            '      type(c_ptr) :: handle',
            '      character(c_char), intent(in) :: param_card(*)',
            '      character(c_char), intent(in) :: library_dir(*)',
            '      character(c_char), intent(in) :: backend(*)',
            '    end function',
            '    integer(c_int) function mg7_nlo_real_evaluate_ew(handle, &',
            '        real_me_id, event_count, momenta, g_strong, g_extra, g_ew, &',
            '        flavour, squared_orders) bind(C)',
            '      import :: c_int, c_int32_t, c_size_t, c_ptr, c_double',
            '      type(c_ptr), value :: handle',
            '      integer(c_int), value :: real_me_id',
            '      integer(c_size_t), value :: event_count',
            '      real(c_double), intent(in) :: momenta(*)',
            '      real(c_double), intent(in) :: g_strong(*), g_extra(*)',
            '      real(c_double), value :: g_ew',
            '      integer(c_int32_t), intent(in) :: flavour(*)',
            '      real(c_double), intent(out) :: squared_orders(*)',
            '    end function',
            '    integer(c_int) function mg7_nlo_real_diagram_count(handle, real_id) bind(C)',
            '      import :: c_int, c_ptr',
            '      type(c_ptr), value :: handle',
            '      integer(c_int), value :: real_id',
            '    end function',
            '    integer(c_int) function mg7_nlo_real_evaluate_ew_diagrams(handle, &',
            '        real_me_id, event_count, momenta, g_strong, g_extra, g_ew, &',
            '        flavour, squared_orders, diagram_weights) bind(C)',
            '      import :: c_int, c_int32_t, c_size_t, c_ptr, c_double',
            '      type(c_ptr), value :: handle',
            '      integer(c_int), value :: real_me_id',
            '      integer(c_size_t), value :: event_count',
            '      real(c_double), intent(in) :: momenta(*)',
            '      real(c_double), intent(in) :: g_strong(*), g_extra(*)',
            '      real(c_double), value :: g_ew',
            '      integer(c_int32_t), intent(in) :: flavour(*)',
            '      real(c_double), intent(out) :: squared_orders(*)',
            '      real(c_double), intent(out) :: diagram_weights(*)',
            '    end function',
            *running_interface,
            '    subroutine mg7_nlo_real_set_trace(handle,input,output) bind(C)',
            '      import :: c_ptr, c_funptr',
            '      type(c_ptr), value :: handle',
            '      type(c_funptr), value :: input, output',
            '    end subroutine',
            '    type(c_ptr) function mg7_nlo_real_last_error(handle) bind(C)',
            '      import :: c_ptr',
            '      type(c_ptr), value :: handle',
            '    end function',
            '  end interface',
            '',
            'contains',
            '',
            '  subroutine print_bridge_error(prefix)',
            '    character(len=*), intent(in) :: prefix',
            '    character(kind=c_char), pointer :: chars(:)',
            '    character(len=1024) :: message',
            '    type(c_ptr) :: pointer',
            '    integer :: index',
            '    message = ""',
            '    pointer = mg7_nlo_real_last_error(context)',
            '    if (c_associated(pointer)) then',
            '      call c_f_pointer(pointer, chars, (/ 1024 /))',
            '      do index = 1, 1024',
            '        if (chars(index) == c_null_char) exit',
            '        message(index:index) = chars(index)',
            '      end do',
            '    end if',
            '    write(*,\'(A,A,A)\') trim(prefix), ": ", trim(message)',
            '  end subroutine',
            '',
            '  subroutine abort_bridge_evaluation(real_me_id)',
            '    ! An mg7 output has no other real matrix element.',
            '    integer, intent(in) :: real_me_id',
            '    character(len=64) :: prefix',
            '    write(prefix,\'(A,I0)\') &',
            '      "MG7 NLO real evaluation failed for real ME ", real_me_id',
            '    call print_bridge_error(trim(prefix))',
            '    stop 1',
            '  end subroutine',
            '',
            '  subroutine initialize_bridge()',
            '    use mc_batch_trace, only: batch_trace_unit,trace_umami_input,trace_umami_output,real_profile_active',
            *running_declarations,
            '    character(kind=c_char, len=1024) :: param_card, library_dir',
            '    character(kind=c_char, len=64) :: backend',
            '    character(len=1024) :: env_value',
            '    integer(c_int) :: status',
            '    integer :: length, env_status, index',
            '    if (initialization_attempted) return',
            '    initialization_attempted = .true.',
            '    param_card = "auto"',
            '    library_dir = "auto"',
            '    ! The backend is the run-card nlo_real_backend compiled into',
            '    ! nlo_real_backend.inc; there is no run-time override.',
            '    backend = default_backend',
            '    env_value = ""',
            '    call get_environment_variable("MG7_NLO_REAL_PARAM_CARD", &',
            '      env_value, length=length, status=env_status)',
            '    if (env_status == 0 .and. length > 0) &',
            '      param_card = env_value(1:length)',
            '    env_value = ""',
            '    call get_environment_variable("MG7_NLO_REAL_LIBRARY_DIR", &',
            '      env_value, length=length, status=env_status)',
            '    if (env_status == 0 .and. length > 0) &',
            '      library_dir = env_value(1:length)',
            '    env_value = ""',
            '    call get_environment_variable("MG7_NLO_REAL_TRACE", &',
            '      env_value, length=length, status=env_status)',
            '    trace_batches = .false.',
            '    if (env_status == 0 .and. length > 0) &',
            '      trace_batches = trim(env_value(1:length)) /= "0"',
            '    backend_name = trim(backend)',
            '    if (trim(backend) == "fortran") then',
            '      write(*,\'(A)\') "MG7 NLO real backend fortran: an output made with "// &',
            '        "--me_exporter=mg7 has no Fortran real matrix elements"',
            '      stop 1',
            '    end if',
        ]
        source.extend(capability_lines)
        source.extend([
            '    status = mg7_nlo_real_initialize(context, &',
            '      trim(param_card)//c_null_char, &',
            '      trim(library_dir)//c_null_char, trim(backend)//c_null_char)',
            '    if (status /= 0_c_int) then',
            '      call print_bridge_error("MG7 NLO real bridge unavailable")',
            '      stop 1',
            '    end if',
            *running_lines,
            '    trace_ownership = batch_trace_unit() /= -1',
            '    if (trace_ownership .or. real_profile_active) call mg7_nlo_real_set_trace(context, &',
            '      c_funloc(trace_umami_input),c_funloc(trace_umami_output))',
            '    do index = 1, size(diagram_count)',
            '      diagram_count(index) = mg7_nlo_real_diagram_count(context, int(index,c_int))',
            '    end do',
            '    max_diagram_count = maxval(diagram_count)',
            '    write(*,\'(A,A,A,I0)\') &',
            '      "MG7 NLO real offload initialized: backend=", &',
            '      trim(backend), ", real_libraries=", &',
            '      %d' % real_count,
            '  end subroutine',
            '',
            '  subroutine refuse_row(row, flavour)',
            '    ! Every FKS row of an mg7 output has its real matrix element in',
            '    ! nlo_real_manifest.json, with the flavour row of its sector.',
            '    integer, intent(in) :: row, flavour',
            '    write(*,\'(A,I0,A,I0,A)\') "MG7 NLO real: FKS row ", row, &',
            '      " with flavour ", flavour, " has no real matrix element"',
            '    stop 1',
            '  end subroutine',
            '',
            '  subroutine refuse_diagrams(real_me_id)',
            '    ! The real-channel partition needs the diagram weights of every',
            '    ! real ME, and an mg7 output has no other real matrix element.',
            '    integer, intent(in) :: real_me_id',
            '    character(len=96) :: prefix',
            '    write(prefix,\'(A,I0)\') &',
            '      "MG7 NLO real diagram weights failed for real ME ", real_me_id',
            '    call print_bridge_error(trim(prefix))',
            '    stop 1',
            '  end subroutine',
            '',
            '  subroutine fo_prefetch_queue(row, real_me_id, flavour, momenta, g, g_extra, &',
            '      e, mur, nlocal, diagrams)',
            '    integer, intent(in) :: row, real_me_id, nlocal',
            '    integer(c_int32_t), intent(in) :: flavour',
            '    real(c_double), intent(in) :: momenta(:), g, g_extra, e, mur',
            '    logical, intent(in) :: diagrams',
            '    integer :: capacity',
            '    integer, allocatable :: me(:), owner(:), state(:), nloc(:), rows(:)',
            '    integer(c_int32_t), allocatable :: flav(:)',
            '    real(c_double), allocatable :: mom(:,:), gs(:), gxs(:), es(:), murs(:), &',
            '      loc(:,:), wts(:,:)',
            '    logical, allocatable :: dia(:)',
            '    if (fo_lane <= 0) error stop "Fixed-order real prefetch without a draw"',
            '    capacity = 0',
            '    if (allocated(fo_me)) capacity = size(fo_me)',
            '    if (fo_count == capacity) then',
            '      capacity = max(64, 2*capacity)',
            '      allocate(me(capacity), owner(capacity), state(capacity), nloc(capacity), &',
            '        rows(capacity), murs(capacity), &',
            '        flav(capacity), mom(size(momenta),capacity), gs(capacity), gxs(capacity), &',
            '        es(capacity), loc(%d,capacity), dia(capacity), &' % max_local,
            '        wts(max(1,max_diagram_count),capacity))',
            '      if (fo_count > 0) then',
            '        me(:fo_count) = fo_me(:fo_count)',
            '        owner(:fo_count) = fo_owner(:fo_count)',
            '        state(:fo_count) = fo_state(:fo_count)',
            '        nloc(:fo_count) = fo_nlocal(:fo_count)',
            '        rows(:fo_count) = fo_row(:fo_count)',
            '        murs(:fo_count) = fo_mur(:fo_count)',
            '        flav(:fo_count) = fo_flavour(:fo_count)',
            '        mom(:,:fo_count) = fo_momenta(:,:fo_count)',
            '        gs(:fo_count) = fo_g(:fo_count)',
            '        gxs(:fo_count) = fo_g_extra(:fo_count)',
            '        es(:fo_count) = fo_e(:fo_count)',
            '        loc(:,:fo_count) = fo_local(:,:fo_count)',
            '        dia(:fo_count) = fo_diagrams(:fo_count)',
            '        wts(:,:fo_count) = fo_weights(:,:fo_count)',
            '      end if',
            '      call move_alloc(me, fo_me)',
            '      call move_alloc(owner, fo_owner)',
            '      call move_alloc(state, fo_state)',
            '      call move_alloc(nloc, fo_nlocal)',
            '      call move_alloc(rows, fo_row)',
            '      call move_alloc(murs, fo_mur)',
            '      call move_alloc(flav, fo_flavour)',
            '      call move_alloc(mom, fo_momenta)',
            '      call move_alloc(gs, fo_g)',
            '      call move_alloc(gxs, fo_g_extra)',
            '      call move_alloc(es, fo_e)',
            '      call move_alloc(loc, fo_local)',
            '      call move_alloc(dia, fo_diagrams)',
            '      call move_alloc(wts, fo_weights)',
            '    end if',
            '    fo_count = fo_count + 1',
            '    fo_me(fo_count) = real_me_id',
            '    fo_owner(fo_count) = fo_lane',
            '    fo_state(fo_count) = 0',
            '    fo_nlocal(fo_count) = nlocal',
            '    fo_row(fo_count) = row',
            '    fo_mur(fo_count) = mur',
            '    fo_flavour(fo_count) = flavour',
            '    fo_momenta(:,fo_count) = momenta',
            '    fo_g(fo_count) = g',
            '    fo_g_extra(fo_count) = g_extra',
            '    fo_e(fo_count) = e',
            '    fo_diagrams(fo_count) = diagrams',
            '    fo_requests = fo_requests + 1',
            '  end subroutine',
            '',
            '  elemental logical function same_bits(a, b)',
            '    real(c_double), intent(in) :: a, b',
            '    same_bits = transfer(a, 0_c_int64_t) == transfer(b, 0_c_int64_t)',
            '  end function',
            '',
            '  logical function fo_prefetch_lookup(real_me_id, flavour, momenta, g, g_extra, &',
            '      e, nlocal, local, diagrams, weights) result(hit)',
            '    integer, intent(in) :: real_me_id, nlocal',
            '    integer(c_int32_t), intent(in) :: flavour',
            '    real(c_double), intent(in) :: momenta(:), g, g_extra, e',
            '    real(c_double), intent(inout) :: local(:), weights(:)',
            '    logical, intent(in) :: diagrams',
            '    integer :: i',
            '    hit = .false.',
            '    if (fo_lane <= 0) return',
            '    do i = 1, fo_count',
            '      if (fo_owner(i) /= fo_lane .or. fo_me(i) /= real_me_id) cycle',
            '      if (fo_state(i) /= 1 .and. fo_state(i) /= 3) cycle',
            '      if (fo_flavour(i) /= flavour .or. fo_nlocal(i) /= nlocal) cycle',
            '      if (fo_diagrams(i) .neqv. diagrams) cycle',
            '      if (.not. (same_bits(fo_g(i), g) .and. same_bits(fo_g_extra(i), g_extra) &',
            '        .and. same_bits(fo_e(i), e))) cycle',
            '      if (.not. all(same_bits(fo_momenta(:,i), momenta))) cycle',
            '      local(1:nlocal) = fo_local(1:nlocal,i)',
            '      if (diagrams) weights(1:diagram_count(real_me_id)) = &',
            '        fo_weights(1:diagram_count(real_me_id),i)',
            '      fo_state(i) = 3',
            '      fo_hits = fo_hits + 1',
            '      hit = .true.',
            '      return',
            '    end do',
            '    fo_misses = fo_misses + 1',
            '  end function',
            '',
            '  subroutine resolve_real_row(row, real_me_id, flavour, nlocal, local_to_global)',
            '    integer, intent(in) :: row',
            '    integer, intent(out) :: real_me_id, flavour, nlocal, local_to_global(%d)' % max_local,
            '    real_me_id = 0',
            '    flavour = 0',
            '    nlocal = 0',
            '    local_to_global = 0',
            '    select case (row)',
            *cases,
            '    end select',
            '  end subroutine',
            '',
            'end module',
            '',
            '! The real matrix element of FKS row nfksprocess and flavour',
            '! real_flav_idx of the event: there is no Fortran one to fall back',
            '! to (an mg7 output), every failure of the bridge stops the run.',
            'subroutine mg7_nlo_real_try(p, ret_amp_split, wgt, &',
            '    nfksprocess, real_flav_idx, g_input)',
            '  use, intrinsic :: iso_c_binding',
            '  implicit none',
            "  include 'nexternal.inc'",
            "  include 'orders.inc'",
            '  real(c_double), intent(in) :: p(0:3,nexternal)',
            '  real(c_double), intent(out) :: ret_amp_split(amp_split_size)',
            '  real(c_double), intent(out) :: wgt',
            '  integer, intent(in) :: nfksprocess, real_flav_idx',
            '  real(c_double), intent(in) :: g_input',
            '  real(c_double) :: weights(1)',
            '  call mg7_nlo_real_try_impl(p, ret_amp_split, wgt, nfksprocess, &',
            '    real_flav_idx, g_input, .false., weights, 1)',
            'end subroutine',
            '',
            '! mg7_nlo_real_try for a request that also needs the diagram weights',
            '! of the real-channel partition (real_amp2 of the Fortran real ME,',
            '! the same diagram numbering; only their ratios are meaningful).',
            'subroutine mg7_nlo_real_try_diagrams(p, ret_amp_split, wgt, &',
            '    nfksprocess, real_flav_idx, g_input, weights, nweights)',
            '  use, intrinsic :: iso_c_binding',
            '  implicit none',
            "  include 'nexternal.inc'",
            "  include 'orders.inc'",
            '  real(c_double), intent(in) :: p(0:3,nexternal)',
            '  real(c_double), intent(out) :: ret_amp_split(amp_split_size)',
            '  real(c_double), intent(out) :: wgt',
            '  integer, intent(in) :: nfksprocess, real_flav_idx, nweights',
            '  real(c_double), intent(in) :: g_input',
            '  real(c_double), intent(inout) :: weights(nweights)',
            '  call mg7_nlo_real_try_impl(p, ret_amp_split, wgt, nfksprocess, &',
            '    real_flav_idx, g_input, .true., weights, nweights)',
            'end subroutine',
            '',
            'subroutine mg7_nlo_real_try_impl(p, ret_amp_split, wgt, &',
            '    nfksprocess, real_flav_idx, g_input, diagrams, weights, nweights)',
            '  use, intrinsic :: iso_c_binding',
            '  use mg7_nlo_real_offload_state',
            '  use mc_batch_trace, only: trace_mapping',
            '  use me_journal, only: journal_on, journal_real',
            '  implicit none',
            "  include 'nexternal.inc'",
            "  include 'orders.inc'",
            '  real(c_double), intent(in) :: p(0:3,nexternal)',
            '  real(c_double), intent(out) :: ret_amp_split(amp_split_size)',
            '  real(c_double), intent(out) :: wgt',
            '  integer, intent(in) :: nfksprocess, real_flav_idx',
            '  real(c_double), intent(in) :: g_input',
            '  logical, intent(in) :: diagrams',
            '  integer, intent(in) :: nweights',
            '  real(c_double), intent(inout) :: weights(nweights)',
            '  real(c_double) :: momenta(4*nexternal), g_strong(1), g_extra(1)',
            '  real(c_double) :: local(%d), ans_max' % max_local,
            '  integer(c_int32_t) :: flavour(1)',
            '  integer :: local_to_global(%d)' % max_local,
            '  integer :: real_me_id, row_flavour, nlocal, ipart, imu, index, ndiag',
            '  integer :: component_orders(nsplitorders)',
            '  complex(c_double_complex) :: gal(2)',
            '  common /weak/ gal',
            '  real(c_double) :: scale_mu_r, scale_all_mu_r',
            '  common /rscale/ scale_mu_r, scale_all_mu_r',
            '  integer(c_int) :: status',
            '  logical :: fresh',
            '  double precision, external :: mg7_nlo_real_extra_scale_g',
            '  ret_amp_split(:) = 0d0',
            '  wgt = 0d0',
            '  ndiag = 0',
            '  if (diagrams) weights(:) = 0d0',
            '  call resolve_real_row(nfksprocess, real_me_id, row_flavour, nlocal, local_to_global)',
            '  if (real_me_id == 0 .or. real_flav_idx /= row_flavour) &',
            '    call refuse_row(nfksprocess, real_flav_idx)',
            '  call initialize_bridge()',
            '  if (diagrams) then',
            '    ndiag = diagram_count(real_me_id)',
            '    if (ndiag <= 0 .or. ndiag > nweights) call refuse_diagrams(real_me_id)',
            '  end if',
            '  do imu = 0, 3',
            '    do ipart = 1, nexternal',
            '      momenta(imu*nexternal + ipart) = p(imu,ipart)',
            '    end do',
            '  end do',
            '  g_strong(1) = g_input',
            '  ! The model sets the extra scale of the event with G (UPDATE_AS_PARAM).',
            '  g_extra(1) = mg7_nlo_real_extra_scale_g(0)',
            '  flavour(1) = int(real_flav_idx - 1, c_int32_t)',
            '  ! A fixed-order prefetch pass records the request this call would',
            '  ! evaluate and returns zero (fo_prefetch_queue).',
            '  if (fo_recording) then',
            '    call fo_prefetch_queue(nfksprocess, real_me_id, flavour(1), momenta, &',
            '      g_strong(1), g_extra(1), real(gal(1),c_double), scale_mu_r, nlocal, &',
            '      diagrams)',
            '    return',
            '  end if',
            '  local(:) = 0d0',
            '  ! A prefetched result was journaled when the cohort was evaluated.',
            '  fresh = .false.',
            '  if (fo_prefetch_lookup(real_me_id, flavour(1), momenta, g_strong(1), &',
            '      g_extra(1), real(gal(1),c_double), nlocal, local, diagrams, weights)) then',
            '    status = 0_c_int',
            '  else if (diagrams) then',
            '    fresh = .true.',
            '    ! One event: the weights of its diagrams are weights(1:ndiag).',
            '    status = mg7_nlo_real_evaluate_ew_diagrams(context, &',
            '      int(real_me_id,c_int), 1_c_size_t, momenta, g_strong, g_extra, &',
            '      real(gal(1),c_double), flavour, local, weights)',
            '    if (status == 2_c_int) call refuse_diagrams(real_me_id)',
            '  else',
            '    fresh = .true.',
            '    status = mg7_nlo_real_evaluate_ew(context, &',
            '      int(real_me_id,c_int), 1_c_size_t, momenta, g_strong, g_extra, &',
            '      real(gal(1),c_double), flavour, local)',
            '  end if',
            '  if (status /= 0_c_int) call abort_bridge_evaluation(real_me_id)',
            '  if (fresh) then',
            '    if (journal_on()) call journal_real(nfksprocess, real_me_id, &',
            '      int(flavour(1)), nexternal, p, g_strong(1), real(gal(1),c_double), &',
            '      scale_mu_r, .true., g_extra(1), running_real(real_me_id), nlocal, &',
            '      local, ndiag, weights)',
            '  end if',
            '  ans_max = maxval(abs(local(1:nlocal)))',
            '  do index = 1, nlocal',
            '    call amp_split_pos_to_orders(local_to_global(index), component_orders)',
            '    if (trace_ownership) call trace_mapping(index,local_to_global(index),all(component_orders <= nlo_orders))',
            '    if (any(component_orders > nlo_orders)) cycle',
            '    wgt = wgt + local(index)',
            '    if (abs(local(index)) > ans_max*1d-12) &',
            '      ret_amp_split(local_to_global(index)) = local(index)',
            '  end do',
            '  if (abs(wgt) < ans_max*1d-12) wgt = 0d0',
            'end subroutine',
        ])
        source.extend([
            '',
            '! One batch is one real matrix element: the FKS row and its flavour',
            '! come per event (nfksprocess, real_flav_idx), and the kernels read',
            '! the flavour of each event (dev/notes/nlo_flavour_grouping_validation.md,',
            '! Phase 3). Every row of a real matrix element has its order map.',
            '! g_extra is the strong coupling at the extra scale of running.py of',
            '! each event (mg7_nlo_real_extra_scale_g).',
            'subroutine mg7_nlo_real_try_batch(p, g_values, g_extra, ew, &',
            '    ret_amp_split, wgt, active, vector_size, nfksprocess, &',
            '    real_flav_idx)',
            '  use, intrinsic :: iso_c_binding',
            '  use mg7_nlo_real_offload_state',
            '  use mc_batch_trace, only: trace_mapping',
            '  use me_journal, only: journal_on, journal_real',
            '  implicit none',
            "  include 'nexternal.inc'",
            "  include 'orders.inc'",
            '  integer, intent(in) :: vector_size',
            '  integer, intent(in) :: nfksprocess(vector_size), real_flav_idx(vector_size)',
            '  real(c_double), intent(in) :: p(0:3,nexternal,vector_size)',
            '  real(c_double), intent(in) :: g_values(vector_size), g_extra(vector_size), ew',
            '  real(c_double), intent(out) :: &',
            '    ret_amp_split(amp_split_size,vector_size)',
            '  real(c_double), intent(out) :: wgt(vector_size)',
            '  logical, intent(in) :: active(vector_size)',
            '  real(c_double), pointer, contiguous :: local(:,:)',
            '  integer :: local_to_global(%d)' % max_local,
            '  integer :: real_me_id, lane_real_me_id, row_flavour, nlocal, event_count',
            '  integer :: lane, event, ipart, imu, index',
            '  integer :: component_orders(nsplitorders)',
            '  real(c_double) :: ans_max, no_weights(1)',
            '  integer(c_int) :: status',
            '  ret_amp_split(:,:) = 0d0',
            '  wgt(:) = 0d0',
            '  event_count = count(active)',
            '  if (event_count == 0) return',
            '  real_me_id = 0',
            '  do lane = 1, vector_size',
            '    if (.not. active(lane)) cycle',
            '    call resolve_real_row(nfksprocess(lane), lane_real_me_id, row_flavour, &',
            '      nlocal, local_to_global)',
            '    if (lane_real_me_id == 0 .or. real_flav_idx(lane) /= row_flavour) &',
            '      call refuse_row(nfksprocess(lane), real_flav_idx(lane))',
            '    ! The callers batch the rows of one real ME (mc_compatible_real).',
            '    if (real_me_id /= 0 .and. lane_real_me_id /= real_me_id) &',
            '      error stop "MG7 NLO real batch of several real matrix elements"',
            '    real_me_id = lane_real_me_id',
            '  end do',
            '  call initialize_bridge()',
            '  if (trace_batches) write(*,\'(A,A,A,I0,A,I0,A,I0)\') &',
            '    "MG7 NLO real batch: backend=", trim(backend_name), &',
            '    ", real_me_id=", real_me_id, ", vector_size=", &',
            '    vector_size, ", event_count=", event_count',
            '  if (allocated(packed_lanes)) then',
            '    if (size(packed_lanes) < event_count) &',
            '      deallocate(packed_lanes,packed_momenta,packed_g,packed_g_extra, &',
            '        packed_flavour,packed_orders)',
            '  end if',
            '  if (.not. allocated(packed_lanes)) then',
            '    allocate(packed_lanes(event_count),packed_momenta(event_count*4*nexternal), &',
            '      packed_g(event_count),packed_g_extra(event_count),packed_flavour(event_count), &',
            '      packed_orders(event_count*%d))' % max_local,
            '  end if',
            '  local(1:event_count,1:nlocal) => packed_orders(1:event_count*nlocal)',
            '  event = 0',
            '  do lane = 1, vector_size',
            '    if (.not. active(lane)) cycle',
            '    event = event + 1',
            '    packed_lanes(event) = lane',
            '    packed_g(event) = g_values(lane)',
            '    packed_g_extra(event) = g_extra(lane)',
            '    packed_flavour(event) = int(real_flav_idx(lane) - 1, c_int32_t)',
            '    do imu = 0, 3',
            '      do ipart = 1, nexternal',
            '        packed_momenta(event_count*(imu*nexternal+ipart-1)+event) = &',
            '          p(imu,ipart,lane)',
            '      end do',
            '    end do',
            '  end do',
            '  local(:,:) = 0d0',
            '  status = mg7_nlo_real_evaluate_ew(context, &',
            '    int(real_me_id,c_int), int(event_count,c_size_t), packed_momenta, &',
            '    packed_g, packed_g_extra, ew, packed_flavour, local)',
            '  if (status /= 0_c_int) call abort_bridge_evaluation(real_me_id)',
            '  ! The batch has no mu_R per lane: the journal records none.',
            '  if (journal_on()) then',
            '    do event = 1, event_count',
            '      lane = packed_lanes(event)',
            '      call journal_real(nfksprocess(lane), real_me_id, &',
            '        int(packed_flavour(event)), nexternal, p(:,:,lane), &',
            '        packed_g(event), ew, 0d0, .false., packed_g_extra(event), &',
            '        running_real(real_me_id), nlocal, local(event,1:nlocal), 0, no_weights)',
            '    end do',
            '  end if',
            '  do event = 1, event_count',
            '    lane = packed_lanes(event)',
            '    ans_max = maxval(abs(local(event,1:nlocal)))',
            '    do index = 1, nlocal',
            '      call amp_split_pos_to_orders(local_to_global(index), component_orders)',
            '      if (trace_ownership .and. event == 1) call trace_mapping(index,local_to_global(index),all(component_orders <= nlo_orders))',
            '      if (any(component_orders > nlo_orders)) cycle',
            '      wgt(lane) = wgt(lane) + local(event,index)',
            '      if (abs(local(event,index)) > ans_max*1d-12) &',
            '        ret_amp_split(local_to_global(index),lane) = &',
            '          local(event,index)',
            '    end do',
            '    if (abs(wgt(lane)) < ans_max*1d-12) wgt(lane) = 0d0',
            '  end do',
            'end subroutine',
        ])
        source.extend([
            '',
            'logical function mc_provider_can_batch(row, flav)',
            '  use mg7_nlo_real_offload_state',
            '  use mc_point_state, only: declare_real_components, real_components_declared',
            '  implicit none',
            "  include 'orders.inc'",
            '  integer, intent(in) :: row, flav',
            '  integer :: real_me_id, row_flavour, nlocal, mapping(%d)' % max_local,
            '  integer :: component_orders(nsplitorders), index',
            '  logical :: kept(%d)' % max_local,
            '  call resolve_real_row(row, real_me_id, row_flavour, nlocal, mapping)',
            '  if (real_me_id == 0 .or. flav /= row_flavour) call refuse_row(row, flav)',
            '  ! The components that mg7_nlo_real_try_batch can fill for this row',
            '  if (.not. real_components_declared(row)) then',
            '    kept = .false.',
            '    do index = 1, nlocal',
            '      call amp_split_pos_to_orders(mapping(index), component_orders)',
            '      kept(index) = all(component_orders <= nlo_orders)',
            '    end do',
            '    call declare_real_components(row, pack(mapping, kept))',
            '  end if',
            '  call initialize_bridge()',
            '  mc_provider_can_batch = .true.',
            'end function',
            '',
            'subroutine mc_evaluate_provider_batch(p, g, g_extra, ew, rows, flavs, n, &',
            '    wgt, amps, ok)',
            '  implicit none',
            "  include 'nexternal.inc'",
            "  include 'orders.inc'",
            '  integer, intent(in) :: n, rows(n), flavs(n)',
            '  real(8), intent(in) :: p(0:3,nexternal,n), g(n), g_extra(n), ew',
            '  real(8), intent(out) :: wgt(n), amps(amp_split_size,n)',
            '  logical, intent(out) :: ok',
            '  logical :: active(n)',
            '  active = .true.',
            '  call mg7_nlo_real_try_batch(p, g, g_extra, ew, amps, wgt, active, n, rows, &',
            '    flavs)',
            '  ok = .true.',
            'end subroutine',
            *extra_scale_g,
            '',
            'logical function mg7_nlo_real_is_fortran()',
            '  use mg7_nlo_real_offload_state, only: default_backend',
            '  implicit none',
            "  mg7_nlo_real_is_fortran = trim(default_backend).eq.'fortran'",
            'end function',
            '',
            '! Fixed-order real prefetch, driven by madevent_mintFO. Mode 0: no',
            '! offloaded real ME, the integration is not batched; 1: draws are',
            '! batched but nothing is prefetched (MG7_FO_REAL_PREFETCH=0, to check',
            '! that prefetching changes no result); 2: prefetch.',
            'integer function mg7_fo_real_prefetch_mode()',
            '  use mg7_nlo_real_offload_state',
            '  implicit none',
            '  character(len=16) :: value',
            '  integer :: length, status',
            '  if (fo_mode < 0) then',
            '    call initialize_bridge()',
            '    fo_mode = 2',
            '    value = ""',
            '    call get_environment_variable("MG7_FO_REAL_PREFETCH", value, &',
            '      length=length, status=status)',
            '    if (fo_mode == 2 .and. status == 0 .and. length > 0) then',
            '      if (trim(value) == "0" .or. trim(value) == "off") fo_mode = 1',
            '    end if',
            '  end if',
            '  mg7_fo_real_prefetch_mode = fo_mode',
            'end function',
            '',
            '! The stages of the cohort drive the prefetch of the MadMatrix NLO',
            '! Born too (born_prefetch_*, mc_born_support): its providers',
            '! record the Born requests of the prefetch pass, and one library call',
            '! per provider evaluates them before the real batches.',
            'subroutine mg7_fo_real_prefetch_begin()',
            '  use mg7_nlo_real_offload_state',
            *born_use('born_prefetch_begin'),
            '  implicit none',
            *born_call('born_prefetch_begin()'),
            '  if (fo_count > 0) fo_unused = fo_unused + count(fo_state(:fo_count) == 1)',
            '  fo_count = 0',
            '  fo_lane = 0',
            '  fo_recording = .false.',
            'end subroutine',
            '',
            '! The prefetch pass of draw lane: mg7_nlo_real_try records its requests,',
            '! and the Born providers theirs.',
            'subroutine mg7_fo_real_prefetch_record(lane)',
            '  use mg7_nlo_real_offload_state',
            *born_use('born_prefetch_recording'),
            '  implicit none',
            '  integer, intent(in) :: lane',
            '  fo_lane = lane',
            '  fo_recording = lane > 0',
            *born_call('born_prefetch_recording(lane > 0)'),
            'end subroutine',
            '',
            '! The integrand of draw lane: mg7_nlo_real_try uses its prefetched',
            '! results (lane 0: none).',
            'subroutine mg7_fo_real_prefetch_consume(lane)',
            '  use mg7_nlo_real_offload_state',
            '  implicit none',
            '  integer, intent(in) :: lane',
            '  fo_lane = lane',
            '  fo_recording = .false.',
            'end subroutine',
            '',
            '! One bridge call per real ME (and electroweak coupling) for every',
            '! request of the cohort; the events of a call may have different',
            '! FKS rows and flavours (Phase 3). Requests that need the diagram',
            '! weights (real-channel jobs) get their own call. A failure stops',
            '! the run, as for a single event.',
            'subroutine mg7_fo_real_prefetch_dispatch()',
            '  use mg7_nlo_real_offload_state',
            '  use me_journal, only: journal_on, journal_real',
            *born_use('born_prefetch_dispatch'),
            '  implicit none',
            "  include 'nexternal.inc'",
            '  real(c_double), pointer, contiguous :: local(:,:)',
            '  real(c_double) :: momenta(0:3,nexternal)',
            '  integer :: i, j, k, m, n, nlocal, real_me_id, ndiag, imu, ipart',
            '  integer(c_int) :: status',
            '  logical :: diagrams',
            '  fo_recording = .false.',
            '  fo_lane = 0',
            *born_call('born_prefetch_dispatch()'),
            '  do i = 1, fo_count',
            '    if (fo_state(i) /= 0) cycle',
            '    real_me_id = fo_me(i)',
            '    nlocal = fo_nlocal(i)',
            '    diagrams = fo_diagrams(i)',
            '    ndiag = diagram_count(real_me_id)',
            '    n = 0',
            '    do j = i, fo_count',
            '      if (fo_state(j) /= 0 .or. fo_me(j) /= real_me_id) cycle',
            '      if (fo_diagrams(j) .neqv. diagrams) cycle',
            '      if (same_bits(fo_e(j), fo_e(i))) n = n + 1',
            '    end do',
            '    if (allocated(packed_lanes)) then',
            '      if (size(packed_lanes) < n) &',
            '        deallocate(packed_lanes,packed_momenta,packed_g,packed_g_extra, &',
            '          packed_flavour,packed_orders,packed_weights)',
            '    end if',
            '    if (.not. allocated(packed_lanes)) then',
            '      allocate(packed_lanes(n),packed_momenta(n*4*nexternal), &',
            '        packed_g(n),packed_g_extra(n),packed_flavour(n),packed_orders(n*%d), &'
            % max_local,
            '        packed_weights(n*max(1,max_diagram_count)))',
            '    end if',
            '    local(1:n,1:nlocal) => packed_orders(1:n*nlocal)',
            '    k = 0',
            '    do j = i, fo_count',
            '      if (fo_state(j) /= 0 .or. fo_me(j) /= real_me_id) cycle',
            '      if (fo_diagrams(j) .neqv. diagrams) cycle',
            '      if (.not. same_bits(fo_e(j), fo_e(i))) cycle',
            '      k = k + 1',
            '      packed_lanes(k) = j',
            '      packed_g(k) = fo_g(j)',
            '      packed_g_extra(k) = fo_g_extra(j)',
            '      packed_flavour(k) = fo_flavour(j)',
            '      do m = 1, 4*nexternal',
            '        packed_momenta(n*(m-1)+k) = fo_momenta(m,j)',
            '      end do',
            '    end do',
            '    if (trace_batches) write(*,\'(A,A,A,I0,A,I0)\') &',
            '      "MG7 NLO real FO batch: backend=", trim(backend_name), &',
            '      ", real_me_id=", real_me_id, ", event_count=", n',
            '    local(:,:) = 0d0',
            '    if (diagrams) then',
            '      status = mg7_nlo_real_evaluate_ew_diagrams(context, &',
            '        int(real_me_id,c_int), int(n,c_size_t), packed_momenta, &',
            '        packed_g, packed_g_extra, fo_e(i), packed_flavour, local, &',
            '        packed_weights)',
            '      if (status == 2_c_int) call refuse_diagrams(real_me_id)',
            '    else',
            '      status = mg7_nlo_real_evaluate_ew(context, &',
            '        int(real_me_id,c_int), int(n,c_size_t), packed_momenta, &',
            '        packed_g, packed_g_extra, fo_e(i), packed_flavour, local)',
            '    end if',
            '    if (status /= 0_c_int) call abort_bridge_evaluation(real_me_id)',
            '    do k = 1, n',
            '      j = packed_lanes(k)',
            '      fo_local(1:nlocal,j) = local(k,1:nlocal)',
            '      if (diagrams) then',
            '        do m = 1, ndiag',
            '          fo_weights(m,j) = packed_weights(n*(m-1)+k)',
            '        end do',
            '      end if',
            '      fo_state(j) = 1',
            '      if (journal_on()) then',
            '        do imu = 0, 3',
            '          do ipart = 1, nexternal',
            '            momenta(imu,ipart) = fo_momenta(imu*nexternal+ipart,j)',
            '          end do',
            '        end do',
            '        call journal_real(fo_row(j), real_me_id, int(fo_flavour(j)), &',
            '          nexternal, momenta, fo_g(j), fo_e(j), fo_mur(j), .true., &',
            '          fo_g_extra(j), running_real(real_me_id), nlocal, &',
            '          fo_local(1:nlocal,j), merge(ndiag, 0, diagrams), fo_weights(:,j))',
            '      end if',
            '    end do',
            '    fo_batches = fo_batches + 1',
            '  end do',
            'end subroutine',
            '',
            '! Called in every mode: the NLO Born may use its library without',
            '! prefetch.',
            'subroutine mg7_fo_real_prefetch_report()',
            '  use mg7_nlo_real_offload_state',
            *born_use('born_prefetch_report'),
            '  implicit none',
            '  call mg7_fo_real_prefetch_begin()',
            *born_call('born_prefetch_report()'),
            '  if (fo_mode <= 0) return',
            '  write(*,\'(A,6(A,I0))\') "MG7 FO real prefetch:", " mode=", fo_mode, &',
            '    ", requests=", fo_requests, ", batches=", fo_batches, ", hits=", fo_hits, &',
            '    ", misses=", fo_misses, ", unused=", fo_unused',
            'end subroutine',
        ])
        with open(pjoin(process_path, 'nlo_real_offload.f90'), 'w') as stream:
            stream.write('\n'.join(source) + '\n')

        self._write_real_chooser(manifest, process_path)
        self._write_nlo_build_fragment(manifest, process_path, born_prefetch)

    @staticmethod
    def _write_real_chooser(manifest, process_path):
        """The real matrix elements of an mg7 output, for the Fortran FKS
        driver: real_me_chooser.f calls the MadMatrix libraries through the
        bridge (nlo_real_offload.f90) and nothing else, since the output has
        no Fortran real matrix element (dev/notes/nlo_mg7_fortran_free_phase3e.md,
        item 2b). real_matrix_weights.inc sizes the diagram weights of the
        real-channel partition (REAL_AMP2) for the largest real library."""
        max_diagrams = max([1] + [real['diagram_count']
                                  for real in manifest['real_matrix_elements']])
        with open(pjoin(process_path, 'real_matrix_weights.inc'), 'w') as stream:
            stream.write(
                '      DOUBLE PRECISION REAL_AMP2(%d)\n'
                '      COMMON /C_REAL_DIAGRAM_WEIGHTS/ REAL_AMP2\n'
                '      LOGICAL GET_REAL_DIAGRAM_WEIGHTS\n'
                '      COMMON /C_GET_REAL_DIAGRAM_WEIGHTS/ GET_REAL_DIAGRAM_WEIGHTS\n'
                % max_diagrams)
        # SMATRIX_REAL keeps the three-argument interface of the Fortran
        # chooser, which native_histories.write_dispatchers renames to
        # SMATRIX_REAL_LOCAL. SMATRIX_REAL_VEC_BATCH serves the vector chain
        # (boost_to_frame.f SMATRIX_REAL_VEC_BATCH_FRAME).
        chooser = """C The real matrix elements of this --me_exporter=mg7 output: the
C MadMatrix libraries, through the bridge (nlo_real_offload.f90). There is
C no Fortran real matrix element to fall back to: a failure stops the run.

      SUBROUTINE SMATRIX_REAL(P,RET_AMP_SPLIT,WGT)
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'orders.inc'
      INCLUDE 'fks_info.inc'
      INCLUDE 'real_matrix_weights.inc'
      DOUBLE PRECISION P(0:3,NEXTERNAL),RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE PRECISION WGT
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      DOUBLE PRECISION G,ALL_G
      COMMON/STRONG/G,ALL_G
C     The real-channel partition also needs the diagram weights (REAL_AMP2)
      IF (GET_REAL_DIAGRAM_WEIGHTS) THEN
         CALL MG7_NLO_REAL_TRY_DIAGRAMS(P,RET_AMP_SPLIT,WGT,NFKSPROCESS,
     $    REAL_FLAVOR_INDEX_D(NFKSPROCESS),G,REAL_AMP2,SIZE(REAL_AMP2))
      ELSE
         CALL MG7_NLO_REAL_TRY(P,RET_AMP_SPLIT,WGT,NFKSPROCESS,
     $    REAL_FLAVOR_INDEX_D(NFKSPROCESS),G)
      ENDIF
      END

      RECURSIVE SUBROUTINE SMATRIX_REAL_VEC_BATCH(P,G_STRONG,
     $ RET_AMP_SPLIT,WGT,ACTIVE,COUP_INDEX,VECTOR_SIZE,
     $ NFKSPROCESS,REAL_FLAV_IDX)
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'orders.inc'
      INTEGER VECTOR_SIZE,NFKSPROCESS,REAL_FLAV_IDX,IVEC
      INTEGER COUP_INDEX(VECTOR_SIZE)
      INTEGER ROWS(VECTOR_SIZE),FLAVS(VECTOR_SIZE)
      LOGICAL ACTIVE(VECTOR_SIZE)
      DOUBLE PRECISION P(0:3,NEXTERNAL,VECTOR_SIZE)
      DOUBLE PRECISION G_STRONG(VECTOR_SIZE),G_EXTRA(VECTOR_SIZE)
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE,VECTOR_SIZE)
      DOUBLE PRECISION WGT(VECTOR_SIZE)
      DOUBLE PRECISION MG7_NLO_REAL_EXTRA_SCALE_G
      EXTERNAL MG7_NLO_REAL_EXTRA_SCALE_G
      DOUBLE COMPLEX GAL(2)
      COMMON/WEAK/GAL
C     One FKS row and flavour for the batch; MG7_NLO_REAL_TRY_BATCH takes
C     them per event, with the extra scale of running.py of its coupling
C     slot, which the model sets for the active events only
      ROWS(:)=NFKSPROCESS
      FLAVS(:)=REAL_FLAV_IDX
      G_EXTRA(:)=0D0
      DO IVEC=1,VECTOR_SIZE
         IF (ACTIVE(IVEC)) G_EXTRA(IVEC)=
     $    MG7_NLO_REAL_EXTRA_SCALE_G(COUP_INDEX(IVEC))
      ENDDO
      CALL MG7_NLO_REAL_TRY_BATCH(P,G_STRONG,G_EXTRA,DBLE(GAL(1)),
     $ RET_AMP_SPLIT,WGT,ACTIVE,VECTOR_SIZE,ROWS,FLAVS)
      END

      BLOCK DATA INITIALIZE_REAL_DIAGRAM_WEIGHTS
      IMPLICIT NONE
      INCLUDE 'real_matrix_weights.inc'
      DATA GET_REAL_DIAGRAM_WEIGHTS /.FALSE./
      END
"""
        with open(pjoin(process_path, 'real_me_chooser.f'), 'w') as stream:
            stream.write(chooser)

    @staticmethod
    def _write_running_constants(running_scales, process_path):
        """nlo_real_running.f: the constants of the evolution of the parameters
        that running.py evolves, which initialize_bridge gives the real
        libraries (mg7_nlo_real_set_running), as the model computes them
        (C_RUNNING): the number of flavours of beta0, and the strong coupling
        at the scale of each param_card block (running_scales). In fixed
        form, for the model's input.inc."""
        lines = [
            '      SUBROUTINE MG7_NLO_REAL_RUNNING_CONSTANTS(FLAVOURS,G0)',
            '      IMPLICIT NONE',
            "      INCLUDE 'cuts.inc'",
            "      INCLUDE '../../Source/MODEL/input.inc'",
            '      DOUBLE PRECISION FLAVOURS,G0(%d),PI,ALPHAS' % len(running_scales),
            '      PARAMETER (PI=3.141592653589793D0)',
            '      EXTERNAL ALPHAS',
            '      FLAVOURS=MAXJETFLAVOR']
        lines.extend('      G0(%d)=SQRT(4.0D0*PI*ALPHAS(%s))' % (index, scale.upper())
                     for index, scale in enumerate(running_scales.values(), start=1))
        lines.append('      END')
        with open(pjoin(process_path, 'nlo_real_running.f'), 'w') as stream:
            stream.write('\n'.join(lines) + '\n')

    def _write_nlo_build_fragment(self, manifest, process_path, born_prefetch=False):
        """nlo_real_offload.mk, which makefile_fks_dir includes: the objects of
        the routing, the bridge and the MadMatrix libraries of a P directory
        (born_prefetch: the routing uses the Born providers' mc_born_support)."""
        # The reals whose couplings use parameters that running.py evolves
        # read the extra scale from the model's couplings module, and the
        # constants of the evolution from nlo_real_running.f
        # (_write_fortran_routing). The executables get the objects of this
        # fragment through nlo_real_offload.o (makefile_fks_dir).
        running = bool(self.running_scales(manifest))
        running_object = ' nlo_real_running.o' if running else ''
        fragment = [
            '# Generated NLO-real production routing.',
            *self._library_options(),
            '',
            'FILES += nlo_real_offload.o me_journal.o' + running_object,
            'FKSSA += nlo_real_offload.o mc_batch_trace.o me_journal.o mc_point_state.o' + running_object,
            'ifeq ($(shell uname -s),Darwin)',
            'NLO_REAL_RUNTIME_LIBS := -lc++ -Wl,-rpath,@loader_path',
            'else',
            "NLO_REAL_RUNTIME_LIBS := -lstdc++ -Wl,-rpath,'$$ORIGIN'",
            'endif',
            'NLO_REAL_LINKLIBS := -L$(HERE) -lnlo_real_bridge $(NLO_REAL_RUNTIME_LIBS) -ldl',
            'LINKLIBS += $(NLO_REAL_LINKLIBS)',
            'LINKLIBSSUD += $(NLO_REAL_LINKLIBS)',
            '',
            '# The bridge that the wrapper calls: linked with it, so built first',
            '.PHONY: nlo_real_bridge',
            'nlo_real_bridge:',
            '\t+@$(NLO_LIBRARY_MAKE) bridge',
            '',
            '# The run-card backend is compiled into the wrapper',
            '.PHONY: nlo_real_backend_force',
            'nlo_real_backend.inc: nlo_real_backend_force',
            '\t@echo \'character(len=*), parameter :: default_backend = '
            '"$(NLO_REAL_RUNTIME_BACKEND)"\' > $@.new',
            '\t@cmp -s $@.new $@ || mv $@.new $@; rm -f $@.new',
            '',
            'nlo_real_offload.o: nlo_real_offload.f90 '
            'nlo_real_backend.inc mc_batch_trace.o me_journal.o mc_point_state.o' +
            running_object +
            (' $(LIBDIR)mc_born_support.mod' if born_prefetch else '') +
            ' | nlo_real_bridge nlo_libraries' + (' couplmod' if running else ''),
            '\t$(FC) $(FFLAGS) -ffree-line-length-none -c' +
            (' -I$(LIBDIR)' if born_prefetch else '') + ' $< -o $@',
            '',
            '.PHONY: nlo_real_clean',
            'clean: nlo_real_clean',
            'nlo_real_clean:',
            '\t$(MAKE) -f nlo_real.mk clean',
            '\trm -f nlo_real_backend.inc',
        ]
        with open(pjoin(process_path, 'nlo_real_offload.mk'), 'w') as stream:
            stream.write('\n'.join(fragment) + '\n')

    @classmethod
    def read_library_lists(cls, process_path):
        """The library_lists of the nlo_real.mk of a P directory: {name: values}"""
        with open(pjoin(process_path, 'nlo_real.mk')) as stream:
            found = [line.partition(':=') for line in stream]
        values = {name.strip(): value.split() for name, _, value in found}
        return {name: values[name] for name in cls.library_lists}

    @staticmethod
    def _directory_digest(path):
        """A digest of the files of a library directory: names and contents
        (the targets of links)."""
        digest = hashlib.sha256()
        for root, directories, names in os.walk(path):
            directories.sort()
            for name in sorted(names):
                file = pjoin(root, name)
                if os.path.islink(file):
                    content = os.readlink(file).encode()
                else:
                    with open(file, 'rb') as stream:
                        content = stream.read()
                for part in (os.path.relpath(file, path).encode(), content):
                    digest.update(b'%d:' % len(part) + part)
        return digest.hexdigest()

    def _share_identical_reals(self):
        """Keep one directory of the reals whose libraries are the same.

        P directories can have the same real matrix element: g g > t t~ j j is
        a real of four of the P directories of p p > t t~ j, with the same
        legs in the same order. Each wrote its own PMM_B<n>_R<m>. The directory
        does not name itself, so identical ones have the same files. The first
        one serves them all: the others are removed, and their manifests and
        build files name it. Returns {directory removed: the one kept}."""
        subprocesses = pjoin(self.dir_path, 'SubProcesses')
        manifests = {}
        for path in sorted(glob.glob(pjoin(subprocesses, 'P*', 'nlo_real_manifest.json'))):
            with open(path) as stream:
                manifests[os.path.dirname(path)] = json.load(stream)
        names = dict.fromkeys(real['library_process_id'] for manifest in manifests.values()
                              for real in manifest['real_matrix_elements'])
        kept, shared = {}, {}
        for name in sorted(names, key=lambda name: [int(n) for n in re.findall(r'\d+', name)]):
            first = kept.setdefault(self._directory_digest(pjoin(subprocesses, name)), name)
            if first != name:
                shared[name] = first
        if not shared:
            return shared
        for process_path, manifest in manifests.items():
            reals = [real for real in manifest['real_matrix_elements']
                     if real['library_process_id'] in shared]
            if not reals:
                continue
            for real in reals:
                real['library_process_id'] = shared[real['library_process_id']]
            self._write_real_manifest(manifest, process_path)
            lists = self.read_library_lists(process_path)
            self._write_bridge_config(manifest, process_path, lists['NLO_BORN_DIRS'],
                                      lists['NLO_SUDAKOV_DIRS'], lists['NLO_VIRTUAL_DIRS'])
        for name in shared:
            shutil.rmtree(pjoin(subprocesses, name))
        logger.info('%d of the %d real matrix elements are the same as another one: '
                    'they share its library', len(shared), len(names))
        return shared

    @staticmethod
    def _write_real_manifest(manifest, process_path):
        with open(pjoin(process_path, 'nlo_real_manifest.json'), 'w') as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2)
            stream.write('\n')

    def _write_library_lists(self):
        """SubProcesses/nlo_libraries.mk: the libraries of all the P
        directories, which SubProcesses/build.mk makes together."""
        lists = {name: [] for name in self.library_lists}
        for path in sorted(glob.glob(pjoin(self.dir_path, 'SubProcesses', 'P*', 'nlo_real.mk'))):
            for name, values in self.read_library_lists(os.path.dirname(path)).items():
                self._append_unique(lists[name], values)
        with open(pjoin(self.dir_path, 'SubProcesses', 'nlo_libraries.mk'), 'w') as stream:
            stream.write('# Generated: the MadMatrix libraries of this output, for build.mk\n'
                         'SUBPROCESSES := .\n')
            for name in self.library_lists:
                stream.write('%s := %s\n' % (name, ' '.join(lists[name])))
            stream.write('include madmatrix_nlo.mk\n')

    def finalize_nlo_model(self, model):
        """Run the one shared tree-level model/common conversion pass, once all
        the P directories are written."""
        self._share_identical_reals()
        self._write_library_lists()
        self._convert_nlo_model(model)

    def _convert_nlo_model(self, model):
        """The model files of src/ for the matrix elements that the exporter
        has written, the loop routines of the C++ virtuals included."""
        # MadLoop's preceding virtual generation leaves loop-specific ALOHA
        # variables in the process-global symbolic kernel. A tree-only second
        # exporter must start from a clean kernel, just as a fresh LO output
        # does, or names such as P1 can retain an incompatible loop type.
        import aloha.aloha_lib as aloha_lib
        aloha_lib.KERNEL.clean()
        # The primary MadLoop exporter may cache its ordered loop/UV coupling
        # set on the shared UFO model. ProcessExporterMadMatrix honors that
        # cache for an ordinary dual export, but this lifecycle is deliberately
        # tree-only: use only dependencies collected from the real MEs above.
        # Snapshot only after the real HELAS writers have registered generated
        # FLV_Coupling objects on the grouped model. Exact coupling filtering
        # below excludes all loop/UV cache content from this copy.
        tree_model = copy.deepcopy(model)
        if hasattr(tree_model, 'madmatrix_wanted_ordered_couplings'):
            del tree_model.madmatrix_wanted_ordered_couplings
        tree_couplings = []
        for coupling in self._wanted_couplings:
            if isinstance(coupling, str):
                tree_couplings.append(coupling)
            else:
                # Generated FLV_Coupling objects are not registered in the
                # UFO model's ordinary coupling dictionary. Give the isolated
                # conversion pass its own copy of the exact generated object.
                tree_couplings.append(copy.deepcopy(coupling))
        wanted_lorentz = list(self._wanted_lorentz)
        if self._finalize_hel_recycling():
            self._append_unique(
                wanted_lorentz,
                hel_recycle.amplitude_split_lorentz(self._wanted_lorentz))
        self.convert_model(tree_model, wanted_lorentz, tree_couplings)
        if self._wanted_pair_routines:
            nlo_pair_fp64.write_routines(pjoin(self.dir_path, 'src'),
                                         self._wanted_pair_routines)
        self.finalize_nlo_virtuals(model)

    def _finalize_hel_recycling(self):
        """Give the output the sources of the probe that measures the filters of
        its recycled builds at launch. Returns whether a directory of the output
        has a recipe (_defer_hel_recycling)."""
        if not glob.glob(pjoin(self.dir_path, 'SubProcesses', 'PMM_*',
                               hel_recycling_filter.RECIPE)):
            return False
        self._write_hr_probe_sources()
        if str((self.opt.get('output_options') or {}).get('hel_recycling')).lower() in ('true', '1', 'yes'):
            logger.info('--hel_recycling=True: at NLO the run card decides on recycling '
                        '(hel_recycling_real and hel_recycling_born, True by default).')
        return True

    def finalize_nlo_virtuals(self, model):
        """The loop routines of the C++ virtuals of the output,
        src/LoopHelAmps_<model>.h and the units that compile them once for all
        of the virtuals, and the check that each virtual
        (nlo_virtual_manifest.json) finds its loop and tree routines there and
        in src/HelAmps_<model>.h."""
        from madmatrix import loop_aloha, nlo_virtual
        manifests = []
        for path in sorted(glob.glob(pjoin(self.dir_path, 'SubProcesses', 'P*',
                                           'nlo_virtual_manifest.json'))):
            with open(path) as stream:
                manifest = json.load(stream)
            if manifest.get('library_process_id'):
                manifests.append(manifest)
        if not manifests:
            return
        tag = nlo_virtual.model_tag(model)
        loop_text, shapes = nlo_virtual.write_loop_helamps(
            model, self._wanted_loop_lorentz,
            bool(self.opt.get('complex_mass_scheme')),
            sorted(set(name for manifest in manifests
                       for name in manifest['loop_updaters'])))
        with open(pjoin(self.dir_path, 'src', 'LoopHelAmps_%s.h' % tag), 'w') as stream:
            stream.write(loop_text)
        common = pjoin(self.dir_path, 'SubProcesses', nlo_virtual.COMMON_DIRECTORY)
        for name, text in loop_aloha.routine_units(loop_text, tag).items():
            with open(pjoin(common, name), 'w') as stream:
                stream.write(text)
        nlo_virtual.write_export_list(common, 'LoopReductions',
                                      nlo_virtual.REDUCTIONS_SYMBOLS)
        self._link_library_files(common)
        with open(pjoin(self.dir_path, 'src', 'HelAmps_%s.h' % tag)) as stream:
            tree_text = stream.read()
        for manifest in manifests:
            missing = sorted(set(manifest['loop_routines']) - set(shapes))
            missing += nlo_virtual.undefined_routines(tree_text, manifest['tree_routines'])
            if missing:
                raise MadMatrixRefusal('The C++ virtual of %s calls routines without a C++ form: %s.'
                                       % (manifest['process_id'], ', '.join(missing)))


class ProcessExporterMadMatrixLoopStandalone(ProcessExporterMadMatrixNLOReal):
    """`output standalone` of one-loop processes with a Born: the C++ virtual
    of the NLO output (_write_virtual_library) without the integrator
    (dev/plans/standalone_loop_virtual.md). A directory
    SubProcesses/P<id>_<process> for each matrix element holds its library,
    which gives the virtual and the Born through UMAMI
    (backend/common/LoopUmami.h), and its check program check_sa.exe
    (check_loop_sa.cc). The reductions are those that the Fortran output would
    link (loop_exporter, its exporter), read from Cards/MadLoopParams.dat."""

    format_name = 'standalone'

    # the makefile of the directories that hold only a library, then the one
    # of the process directories, which adds the check program
    p_makefiles = ProcessExporterMadMatrix.p_makefiles + ['madmatrix_standalone.mk']
    check_program = 'check_loop_sa.cc'
    from_template = dict(ProcessExporterMadMatrix.from_template)
    from_template['SubProcesses'] = (
        ProcessExporterMadMatrix.from_template['SubProcesses'] +
        relative_path_list(ProcessExporterMadMatrix.madmatrix_templates,
                           [check_program]))

    def __init__(self, dir_path, opt, loop_exporter):
        super().__init__(dir_path, opt)
        self.loop_exporter = loop_exporter
        # IREGI has no C++ interface: do not compile it
        loop_exporter.all_tir = [tir for tir in loop_exporter.all_tir if tir != 'iregi']

    @staticmethod
    def fortran_reason(process, options, line_options):
        """Why the C++ virtual cannot replace the Fortran of `output
        standalone` for process, as far as the process and the options tell
        it (options: those of the interface; line_options: those of the
        output line), or None. The rest is refused by the exporter
        (MadMatrixRefusal)."""
        if not process.get('has_born'):
            return 'it has no Born (loop-induced)'
        if not options['loop_optimized_output']:
            return 'it needs loop_optimized_output True'
        if options['loop_color_flows']:
            return 'it does not give the colour flows of loop_color_flows'
        if 'density' in line_options:
            return 'it has no density matrix (--density)'
        return None

    def copy_template(self, model):
        """The common files, the cards and the links of the reduction
        libraries."""
        from madgraph.various import banner as banner_mod
        self.prepare_nlo_tree(model)
        for directory in ('bin', 'Cards'):
            os.makedirs(pjoin(self.dir_path, directory), exist_ok=True)
        for source in self.from_template['.']:
            files.cp(source, self.dir_path)
        replacements = self.get_makefile_replace_dict(model)
        with open(pjoin(self.dir_path, 'SubProcesses', 'makefile'), 'w') as stream:
            stream.write(self.read_template_file(self.template_Sub_make) % replacements)
        launcher = pjoin(self.dir_path, 'bin', 'generate_events')
        files.cp(pjoin(self.madmatrix_templates, 'generate_events_standalone'), launcher)
        os.chmod(launcher, 0o755)
        self.write_model_reference(model)
        param_card = model.write_param_card()
        for name in ('param_card.dat', 'param_card_default.dat'):
            with open(pjoin(self.dir_path, 'Cards', name), 'w') as stream:
                stream.write(param_card)
        # the reductions: MadLoop's link line and card
        self.loop_exporter.link_CutTools(self.dir_path)
        self.link_line = ' '.join(
            ['-L$(LIBDIR)', '-lcts'] + self.loop_exporter.link_reduction_libraries()[0])
        card = banner_mod.MadLoopParam(pjoin(
            MG5DIR, 'Template', 'loop_material', 'StandAlone', 'Cards', 'MadLoopParams.dat'))
        self.loop_exporter.set_default_reduction_library(card)
        for name in ('MadLoopParams.dat', 'MadLoopParams_default.dat'):
            card.write(pjoin(self.dir_path, 'Cards', name))
        # where the libraries look for it, and write their filter files
        resources = pjoin(self.dir_path, 'lib', 'MadLoop5_resources')
        os.makedirs(resources, exist_ok=True)
        files.ln(pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat'), resources)

    def _link_library_files(self, dirpath):
        super()._link_library_files(dirpath)
        if not os.path.exists(pjoin(dirpath, 'LoopNumerator.h')):
            return
        subprocesses = pjoin(self.dir_path, 'SubProcesses')
        for name in (self.p_makefiles[0], self.check_program):
            files.ln(pjoin(subprocesses, name), dirpath)
        files.ln(pjoin(subprocesses, self.p_makefiles[1]), dirpath, name='makefile')

    def generate_subprocess_directory(self, matrix_element, cpp_helas_call_writer=None,
                                      proc_number=None):
        """The directory of the one-loop matrix element. Returns its name."""
        from madmatrix import loop_numerator
        process = matrix_element.get('processes')[0]
        directory = 'P%s' % process.shell_string()
        self.check_spins(matrix_element)
        # what MadLoop's writer computes on the matrix element before the
        # kernel reads it, as for an NLO output (export_fks)
        matrix_element.compute_all_analytic_information(
            self.loop_exporter.get_aloha_model(process.get('model')))
        # every flavour can be evaluated: each row with its own filters
        if not matrix_element._flavor_is_populated():
            matrix_element.populate_flavor_validity()
        flavours = matrix_element.get('allowed_flavors_pdgs') or []
        if len(flavours) > 1:
            matrix_element.evaluated_flavor_pdgs = [list(row) for row in flavours]
        loop_numerator.virtual_filter_flavor(matrix_element)
        # the widths are those of the card, as in the Fortran standalone
        # output; the filter files of all the processes are in one directory
        manifest, writer = self._write_virtual_library(
            matrix_element, directory, directory, self.link_line,
            self.loop_exporter.quad_precision_libraries(),
            filter_prefix=directory + '_')
        if manifest['extra_scale']:
            raise MadMatrixRefusal(
                'The couplings of %s read the scale %s of running.py, which only an '
                'integrator gives.' % (directory, manifest['extra_scale']))
        dirpath = pjoin(self.dir_path, 'SubProcesses', directory)
        self._write_virtual_manifest(manifest, dirpath)
        with open(pjoin(dirpath, 'LoopProcess.h'), 'w') as stream:
            stream.write(self.loop_process_header(
                process, writer, flavours))
        # the couplings of src/Parameters.h, which the common library has and
        # the virtual does not read: those of the Born (LoopCouplings.h has
        # all of the virtual's own)
        self._append_unique(self._wanted_couplings, self.born_coupling_names(matrix_element))
        return directory

    @staticmethod
    def born_coupling_names(matrix_element):
        """The couplings of the Born diagrams of a one-loop matrix element."""
        names = set()
        for diagram in matrix_element.get_born_diagrams():
            for call in list(diagram.get('wavefunctions')) + list(diagram.get('amplitudes')):
                for coupling in call.get('coupling'):
                    members = [coupling] if isinstance(coupling, str) else \
                        [str(name) for name in coupling.get('flavors').values()]
                    names.update(name.lstrip('-') for name in members)
        return sorted(names - {'none'})

    @staticmethod
    def loop_process_header(process, writer, flavours):
        """LoopProcess.h: what the check program needs besides the metadata
        of the library."""
        # without merged particles, the one flavour of the process
        rows = [[int(pdg) for pdg in row] for row in flavours] or \
            [[leg.get('id') for leg in process.get('legs')]]
        if len(rows) != len(writer.flavour_rows):
            raise RuntimeError('%d flavours of %d rows' % (len(rows), len(writer.flavour_rows)))
        return '\n'.join([
            '// Generated by madmatrix/output.py: the process of check_loop_sa.cc',
            '#ifndef LoopProcess_H',
            '#define LoopProcess_H 1',
            '',
            'namespace madmatrix::loop_process',
            '{',
            '  constexpr const char* name = %s;' % json.dumps(
                process.nice_string(print_weighted=False).replace('Process: ', '')),
            '  constexpr int ninitial = %d, nexternal = %d, nflavours = %d;'
            % (writer.ninitial, writer.nexternal, len(rows)),
            '  // the PDG codes of the legs for each flavour index',
            '  constexpr int flavours[nflavours][nexternal] = { %s };'
            % ', '.join('{ %s }' % ', '.join(map(str, row)) for row in rows),
            '}',
            '',
            '#endif // LoopProcess_H', ''])

    def finalize(self, model, history=None):
        """The model files, once all the process directories are written."""
        self._convert_nlo_model(model)
        if history:
            history.write(pjoin(self.dir_path, 'Cards', 'proc_card_mg5.dat'))


MADMATRIX_EXPORTER_REGISTRY = {
    'lo': ProcessExporterMadMatrix,
    'nlo_real': ProcessExporterMadMatrixNLOReal,
    'loop_standalone': ProcessExporterMadMatrixLoopStandalone,
}


class MadMatrixExporterFactory(object):
    """Explicit lifecycle selection; exporter construction remains ordinary."""

    @classmethod
    def get_exporter_class(cls, lifecycle):
        try:
            return MADMATRIX_EXPORTER_REGISTRY[lifecycle]
        except KeyError:
            raise ValueError('unknown MadMatrix exporter lifecycle %r' %
                             lifecycle)


# Standalone mode: in addition to the normal madmatrix exports, this writes
# an additional wrapper makefile (madmatrix_standalone.mk) on top of madmatrix.mk,
# so that when running `make` in a P* folder, it builds check_sa.exe as well as the process library (predicatable behaviour)
class ProcessExporterMadMatrixStandalone(ProcessExporterMadMatrix):

    format_name = 'standalone'

    # its callers give the extra scale of running.py (MadSpin's densities)
    evolves_running = True

    # No subprocesses.json (see finalize): the crossed subprocesses are reached
    # through the extended flavor id alone, and the crossings recorded inside
    # a decay chain fold as well (the standalone crossing tables span the
    # decay leaves).
    writes_subprocess_info = False
    folds_decay_chain_crossings = True

    # Each P* directory links madmatrix_standalone.mk (which itself includes
    # madmatrix.mk) as its 'makefile'; both have to be rendered in SubProcesses/
    p_makefiles = ProcessExporterMadMatrix.p_makefiles + ['madmatrix_standalone.mk']

    # Standalone-only template files needed to build check_sa.exe
    _standalone_extra_files = ['check_sa.cc', 'nvtx.h', 'timer.h', 'timermap.h']

    from_template = dict(ProcessExporterMadMatrix.from_template)
    from_template['SubProcesses'] = (ProcessExporterMadMatrix.from_template['SubProcesses']
                                     + relative_path_list(ProcessExporterMadMatrix.madmatrix_templates,
                                                          _standalone_extra_files))

    # We don't need the run_card.toml
    from_template['Cards'] = []
    # nor, without the tool cards, the Delphes script
    from_template['bin/internal'] = []

    # Symlink the madmatrix.mk file to each P* folder (madmatrix_standalone.mk,
    # linked there as 'makefile', includes it by name)
    to_link_in_P = ProcessExporterMadMatrix.to_link_in_P + _standalone_extra_files + ['madmatrix.mk']

    # P*/makefile points at the standalone wrapper, so that a plain 'make' in a
    # P* directory (or from the SubProcesses dispatcher) also builds check_sa.exe
    oneprocessclass = model_handling.OneProcessExporterMadMatrixStandalone

    def copy_template(self, model):
        super().copy_template(model)

        # Write another custom bin/generate_events to orchestrate the standalone mode
        gen_events = pjoin(self.dir_path, 'bin', 'generate_events')
        if os.path.exists(gen_events):
            os.remove(gen_events)
        files.cp(pjoin(self.madmatrix_templates, 'generate_events_standalone'),
                 gen_events)
        os.chmod(gen_events, 0o755)

        # no run_card here (so no create_run_card), but `launch` still needs
        # the model, e.g. for the widths set to 'auto' in the param_card
        self.write_model_reference(model)

    # What a caller evaluating the libraries one phase-space point at a time
    # (madmatrix.density, used by MadSpin) needs to find the library and the
    # flavor index of a given process
    processes_file = 'madmatrix_processes.json'

    def generate_subprocess_directory(self, matrix_element, cpp_helas_call_writer, proc_number=None):
        out = super().generate_subprocess_directory(matrix_element, cpp_helas_call_writer, proc_number)
        if not hasattr(self, 'processes_of_subprocess'):
            self.processes_of_subprocess = []
        crossed, crossed_flavors = self.crossed_flavor_ids(
            matrix_element, os.path.basename(self.process_info[-1]['path']))
        self.processes_of_subprocess.append((
            [[leg.get('id') for leg in process.get_legs_with_decays()]
             for process in matrix_element.get('processes')],
            # the legs marked off-shell ('*'), evaluated at the invariant mass of
            # their momentum (offshell_mass, backend/*/SigmaKin.cc)
            sorted(wf.get('number_external')
                   for wf in matrix_element.get_external_wavefunctions()
                   if wf.get('offshell')),
            # the crossed processes folded onto this one (--use_crossing):
            # listed nowhere else, and evaluated through the extended flavor
            # index only
            crossed, crossed_flavors,
            self.event_scale_dependence(matrix_element),
            # the massive fermions whose spin is quantised along a reference
            # (--axial_gauge): their states are not helicity states
            helas_call_writers.get_spin_reference_legs(matrix_element,
                helas_call_writers.get_output_axial_gauge_refs(matrix_element,
                                             self.opt.get('output_options')))))
        return out

    def crossed_flavor_ids(self, matrix_element, proc_dir_name):
        """The crossed processes folded onto matrix_element, as their leg ids
        (decays expanded to their leaves, merged labels as they are), and
        [extended flavor id, pdgs] for every pdg combination of theirs, the pdgs
        in the leg order of the crossed process: the rows of the crossing table
        (the one ProcessTables.h was written from, in the coupling-class
        convention of the C++ flavor index, export_cpp get_crossing_table) that
        serve them. No flavor id when the directory has no crossing machinery."""
        folded = self.folded_crossed_processes(matrix_element)
        legs = [[leg.get('id') for leg in process.get_legs_with_decays()]
                for process in folded]
        if not folded:
            return legs, []
        tables = pjoin(self.dir_path, 'SubProcesses', proc_dir_name, 'ProcessTables.h')
        try:
            with open(tables) as fsock:
                if 'constexpr bool use_crossing = true;' not in fsock.read():
                    return legs, []
        except IOError:
            return legs, []
        crossing_all = str((self.opt.get('output_options') or {}).get(
            'crossing_table', '')).lower() == 'all'
        table = export_v4.ProcessExporterFortran.get_crossing_table(
            self, matrix_element, 'classes', all_applicable=crossing_all)
        nflav = len(matrix_element.get_external_flavors_with_iden())
        # a decay-chain base records its crossings at the production level:
        # the table's records carry their leaf ids
        legs = [list(record.labels) for record in table.records]
        return legs, [[a.index(nflav), list(a.pdgs)] for a in table.assignments()]

    @staticmethod
    def event_scale_dependence(matrix_element):
        """The couplings and the masses/widths of the matrix element that
        depend on the scales the Fortran output sets for each event besides
        alpha_s (model_handling.event_scales): the libraries compute their
        couplings from G alone and keep these scales at their param-card
        values."""
        model = matrix_element.get('processes')[0].get('model')
        scales = model_handling.event_scales(model)
        scale_coups = set(coup.name for key, coups in model.get('couplings').items()
                          if scales.intersection(key) for coup in coups)
        reasons = sorted(model_handling.used_coupling_names(matrix_element) & scale_coups)
        scale_params = set(param.name for key, params in model.get('parameters').items()
                           if scales.intersection(key) for param in params)
        for wf in matrix_element.get_all_wavefunctions():
            for name in (wf.get('mass'), wf.get('width')):
                if name in scale_params and name not in reasons:
                    reasons.append(name)
        return reasons

    def finalize(self, *args, **kwargs):
        # no subprocesses.json (nor anything else the mg7 launcher needs), only
        # the --hel_recycling warm-up, which can only run once every P*
        # directory is complete and buildable (measured here: a standalone
        # output is never launched), and the process table of the standalone
        # libraries
        self._hel_recycling_at_output()
        self.write_processes_file()

    # never launched: nothing but the output would measure the filter. A user
    # who edits the param_card relies on the build's run-time check
    # (hr_check_stale), which falls back to the plain code
    _hr_measure_at_output = True

    def write_processes_file(self):
        """SubProcesses/madmatrix_processes.json: per subprocess, its library
        (with the make variables LIBTAG, BACKEND and FPTYPE left as '{libtag}',
        '{backend}' and '{fptype}', as for the common library, common_library),
        its legs, the processes it evaluates, its off-shell legs, the legs
        whose two states are not helicity states (spin_reference, output
        --axial_gauge=True; numbered as the legs of the subprocess), the
        crossed processes folded onto it, per flavor index, every pdg
        combination (in the leg order of the process) that this index stands
        for and, for the crossed processes, [extended flavor id, pdgs] for
        each of their pdg combinations (crossed_flavors).

        A crossed process is evaluated with an extended flavor index (crossing
        row K of ProcessTables.h, K*nmaxflavor + flavor). Its selected
        helicity is the crossed process's own code, but its colour-flow and
        diagram indices number the BASE subprocess's flows and diagrams: decode
        them through row K (see the note above umami_matrix_element in
        umami.cc), as `output mg7` does.

        It also lists what of a subprocess depends on the event scales beyond
        alpha_s and g_extra (event_scale_dependence): a caller passing
        per-event scales needs the Fortran output when it is not empty."""
        import json
        subprocesses = []
        for info, (processes, offshell, crossed, crossed_flavors, scale,
                   spin_reference) in zip(
                self.process_info, getattr(self, 'processes_of_subprocess', [])):
            path = os.path.basename(info['path'])
            flavors = []
            for flavor in info['flavors']:
                while len(flavors) <= flavor['index']:
                    flavors.append([])
                flavors[flavor['index']].extend(list(pdgs) for pdgs in flavor['options'])
            subprocesses.append({
                'path': path,
                'library': 'libmadmatrix{libtag}_%s_%s_{backend}_{fptype}.so'
                           % (self.lib_model_name, path),
                'ninitial': len(info['incoming']),
                'legs': list(info['incoming']) + list(info['outgoing']),
                'processes': processes,
                'offshell': offshell,
                'crossed': crossed,
                'spin_reference': spin_reference,
                'scale_dependence': scale,
                'flavors': flavors,
                'crossed_flavors': crossed_flavors})
        with open(pjoin(self.dir_path, 'SubProcesses', self.processes_file), 'w') as fsock:
            json.dump({'common_library': 'libmadmatrix_common{libtag}_%s_{backend}_{fptype}.so'
                                         % self.lib_model_name,
                       'subprocesses': subprocesses}, fsock, indent=1)
