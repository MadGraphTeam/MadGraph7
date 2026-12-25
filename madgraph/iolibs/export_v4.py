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
from __future__ import absolute_import, division
from madgraph.iolibs.helas_call_writers import HelasCallWriter
from madgraph.core import base_objects
"""Methods and classes to export matrix elements to v4 format."""

import bisect
import contextlib
import copy
import math, cmath
from io import StringIO
import itertools
import fractions
import glob
import logging
import math
import os
import io
import re
import shutil
import subprocess
import sys
import time
import traceback
import  collections

import aloha

import madgraph
import madgraph.models as models
import madgraph.core.base_objects as base_objects
import madgraph.core.color_algebra as color
import madgraph.core.color_amp as color_amp
import madgraph.core.helas_objects as helas_objects
import madgraph.iolibs.drawing_eps as draw
import madgraph.iolibs.files as files
import madgraph.iolibs.group_subprocs as group_subprocs
import madgraph.iolibs.file_writers as writers
import madgraph.iolibs.crossing_table as crossing_table
import madgraph.iolibs.gen_infohtml as gen_infohtml
import madgraph.iolibs.jamp_optimiser as jamp_optimiser
import madgraph.iolibs.template_files as template_files
import madgraph.iolibs.ufo_expression_parsers as parsers
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.interface.common_run_interface as common_run_interface
import madgraph.various.diagram_symmetry as diagram_symmetry
import madgraph.various.misc as misc
import madgraph.various.banner as banner_mod
import madgraph.various.process_checks as process_checks
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph
import aloha.create_aloha as create_aloha
import madgraph.models.import_ufo as import_ufo
import madgraph.models.write_param_card as param_writer
import madgraph.models.check_param_card as check_param_card
from madgraph.models import UFOError


from madgraph import MadGraph5Error, MG5DIR, ReadWrite
from madgraph.iolibs.files import cp, ln, mv

from madgraph import InvalidCmd


pjoin = os.path.join

_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0] + '/'
logger = logging.getLogger('madgraph.export_v4')
if madgraph.ordering:
    set = misc.OrderedSet


default_compiler= {'fortran': 'gfortran',
                       'f2py': 'f2py',
                       'cpp':'g++'}


# Number of fortran statements per amplitude-chunk file. The HELAS call
# sequence of a high-multiplicity matrix element is one enormous basic block
# and gfortran's cost on it grows faster than linearly, so it is emitted as its
# own set of files (matrix<i>_origamp<k>.f / matrix<i>_optimamp<k>.f), one
# subroutine each, called in sequence. A matrix element whose sequence is
# shorter than this is written inline exactly as before, which keeps every
# small process byte-identical to the unchunked output.
# Overridable at output time with 'output madevent --amp_chunk_size=N' and, for
# the helicity-recycled copy, with the 'amp_chunk_size' run_card parameter.
# 0 (or a negative value) disables the split entirely.
# 2000 was measured on the recycled matrix element of g g > 5g (14 MB, 386k
# lines): serial compile 158 s at 500, 140 s at 1000, 111 s at 2000, 114 s at
# 10000, so the curve is flat past 2000 while the peak memory of one file keeps
# growing (70 / 115 / 204 / 779 MB).
AMP_CHUNK_SIZE_DEFAULT = 2000


_AMP_COMMENT_RE = re.compile(r"^(\s*#|c\$|c$|(c\s+([^=]|$))|cf2py|c\-\-|c\*\*|\s*!|!\$)",
                             re.IGNORECASE)
_AMP_CONTINUATION_RE = re.compile(r"^(?:     )[$&]")


def chunk_fortran_statements(lines, chunk_size, fixed_form=True):
    """Group *lines* into slices of about *chunk_size* statements each, and
    return the list of slices.

    With fixed_form=True the lines are already column-formatted fortran (what
    hel_recycle produces); with fixed_form=False they are the raw HELAS calls
    the exporter hands to the FortranWriter, one statement per entry and with
    '#' comments.

    A slice boundary may only fall where a new statement starts at nesting
    depth zero: continuation lines (5 blanks then '$' or '&') stay with their
    statement, comments attach to the statement that follows them, and an
    IF(...)THEN / DO block -- hel_recycle emits those around a flavor-masked
    split amplitude -- is never cut in half.
    """

    def is_continuation(line):
        return fixed_form and bool(_AMP_CONTINUATION_RE.match(line))

    def is_comment(line):
        if not line.strip():
            return True
        if fixed_form:
            return bool(_AMP_COMMENT_RE.search(line))
        return line.lstrip().startswith('#')

    def depth_change(line):
        code = line.upper().split('!')[0].strip()
        if code.startswith('IF') and code.endswith('THEN'):
            return 1
        if code.startswith('DO ') or code == 'DO':
            return 1
        if code.startswith('END IF') or code.startswith('ENDIF') or \
           code.startswith('END DO') or code.startswith('ENDDO'):
            return -1
        return 0

    chunks = []
    current = []
    pending = []          # comments waiting for the statement they annotate
    nb_statements = 0
    depth = 0
    for line in lines:
        if is_comment(line):
            pending.append(line)
            continue
        if is_continuation(line):
            # a continuation can only follow a statement already in flight
            (current if current else pending).append(line)
            continue
        if depth == 0 and nb_statements >= chunk_size and current:
            chunks.append(current)
            current = []
            nb_statements = 0
        current.extend(pending)
        pending = []
        current.append(line)
        nb_statements += 1
        depth += depth_change(line)
        if depth < 0:
            depth = 0
    if pending:
        (current if current else chunks[-1] if chunks else current).extend(pending)
    if current:
        chunks.append(current)
    return chunks


class VirtualExporter(object):
    
    #exporter variable who modified the way madgraph interacts with this class
    
    grouped_mode = 'madevent'  
    # This variable changes the type of object called within 'generate_subprocess_directory'
    #functions. 
    # False to avoid grouping (only identical matrix element are merged)
    # 'madevent' group the massless quark and massless lepton
    # 'madweight' group the gluon with the massless quark
    sa_symmetry = False
    # If no grouped_mode=False, uu~ and u~u will be called independently. 
    #Putting sa_symmetry generates only one of the two matrix-element.
    check = True
    # Ask madgraph to check if the directory already exists and propose to the user to 
    #remove it first if this is the case
    output = 'Template'
    # [Template, None, dir]
    #    - Template, madgraph will call copy_template
    #    - dir, madgraph will just create an empty directory for initialisation
    #    - None, madgraph do nothing for initialisation
    exporter = 'v4'
    # language of the output 'v4' for Fortran output
    #                        'cpp' for C++ output
    ddm_color_basis = 'never'
    # Whether the format can use the (n-2)! Del Duca-Dixon-Maltoni basis for
    # the color sum of multi-gluon processes (MadGraphCmd.set_color_basis_mode):
    #  'auto'       yes: with 'set color_basis auto' (the default) and 'ddm'
    #  'on_request' only after an explicit 'set color_basis ddm'
    #  'never'      no: the trace basis is kept even after 'ddm'. The default,
    #               so that a format has to declare that it handles the DDM
    #               basis: one which reads a color flow from each element of
    #               its color basis (color_flow_decomposition rather than
    #               get_flow_basis()) or passes its color strings on (Matchbox)
    #               would fail or be wrong with it.
    ddm_needs_flow_basis = False
    # True when the format also needs a color flow per event: the trace basis
    # is then built next to the DDM one, and the trace JAMPs are obtained from
    # the DDM ones through the Kleiss-Kuijf relations.
    folds_decay_chain_crossings = True
    # For a folding format (MadGraphCmd._crossing_folding_formats): whether
    # the crossings recorded inside a decay chain are folded as well, or the
    # chain is regenerated without them.

    default_vector_size = 0

    def crossing_foldable(self, amplitude, record):
        """For a folding format: whether the crossing `record` = (process,
        base_perm, crossed_perm) recorded on `amplitude` can be folded into
        its base. One it cannot is expanded into a subprocess of its own."""
        return True
    
    
    def __init__(self, dir_path = "", opt=None):
        # cmd_options is a dictionary with all the optional argurment passed at output time
        
        # Activate some monkey patching for the helas call writer.
        helas_call_writers.HelasCallWriter.customize_argument_for_all_other_helas_object = \
                self.helas_call_writer_custom
        
        self.has_second_exporter = None
        

    # helper function for customise helas writer
    @staticmethod
    def custom_helas_call(call, arg):
        """static method to customise the way aloha function call are written
        call is the default template for the call
        arg are the dictionary used for the call
        """
        return call, arg
    
    helas_call_writer_custom = lambda x,y,z: x.custom_helas_call(y,z)


    def copy_template(self, model):
        return

    def generate_subprocess_directory(self, subproc_group, helicity_model, me=None, **opt):
    #    generate_subprocess_directory(self, matrix_element, helicity_model, me_number) [for ungrouped]
        return 0 # return an integer stating the number of call to helicity routine

    def generate_subprocess_directory_end(self, **opt):
        """ This is called only if the class is used as a second exporter. (like simd plugin)
            in that case opt contains all the local variable defined in the upstream class.
            so if multiple option exists this can lead to variable existing in some setup and not other
        """
        return 

    def convert_model(self, model, wanted_lorentz=[], wanted_couplings=[], **opts):
        return
    
    def finalize(self,matrix_element, cmdhistory, MG5options, outputflag, second_exporter=None):
        return
    
    
    def pass_information_from_cmd(self, cmd):
        """pass information from the command interface to the exporter.
           Please do not modify any object of the interface from the exporter.
        """
        return

    def expand_merged_particle_legs(self, proc_defs):
        """Return a copy of the process definitions in which merged-flavor beam
        PDG codes (81/82/83 = _quark/_lepton/_neutrino, and their conjugates)
        are expanded to the concrete signed flavour PDGs, using the model's
        ``merged_particles`` map.

        Tools that reverse-map a process leg's ids to a multiparticle name
        (e.g. MadAnalysis5) do not understand the merged codes, which is why
        they must be expanded before the process is handed to them."""
        if not proc_defs:
            return proc_defs
        try:
            merged = proc_defs[0].get('model').get('merged_particles') or {}
        except Exception:
            merged = {}
        if not merged:
            return proc_defs

        import copy
        # deep-copy the definitions but keep the (large) model object shared
        memo = {}
        try:
            model = proc_defs[0].get('model')
            memo[id(model)] = model
        except Exception:
            pass
        proc_defs = copy.deepcopy(proc_defs, memo)
        for procdef in proc_defs:
            for leg in procdef.get('legs'):
                expanded = []
                for pid in leg.get('ids'):
                    base = abs(pid)
                    if base in merged:
                        sign = 1 if pid > 0 else -1
                        expanded.extend(sign * real for real in merged[base])
                    else:
                        expanded.append(pid)
                leg.set('ids', sorted(set(expanded)))
        return proc_defs

    def modify_grouping(self, matrix_element):
        return False, matrix_element
           
    def export_model_files(self, model_v4_path):
        raise Exception("V4 model not supported by this type of exporter. Please use UFO model")
        return
    
    def export_helas(self, HELAS_PATH):
        raise Exception("V4 model not supported by this type of exporter. Please use UFO model")
        return

#===============================================================================
# Squared split orders: which components the user's constraint keeps
#===============================================================================
def chosen_squared_orders(process, squared_orders):
    """Which entries of squared_orders the user's '^2' constraint keeps.

    squared_orders is the list of squared split-order tuples actually present
    in the matrix element, as get_split_orders_mapping returns it; the process
    carries the constraint. A False entry is a component that contributes to
    the amplitude but that the user asked *not* to have summed into the total,
    so a backend which cannot mask it does not compute what was asked for.

    This is the boolean form of what set_chosen_SO_index writes as the Fortran
    CHOSEN_SO_CONFIGS DATA statement, kept here so that a backend can ask the
    question without parsing that string.
    """

    user_squared_orders = process.get('squared_orders')
    split_orders = process.get('split_orders')

    if len(user_squared_orders)==0:
        return [True]*len(squared_orders)

    res = []
    for sqsos in squared_orders:
        is_a_match = True
        for user_sqso, value in user_squared_orders.items():
            if user_sqso == 'WEIGHTED' :
                logger.debug('WEIGHTED^2%s%s encountered. Please check behavior for' + \
                        'https://bazaar.launchpad.net/~maddevelopers/mg5amcnlo/3.0.1/revision/613', \
                        (process.get_squared_order_type(user_sqso), sqsos[split_orders.index(user_sqso)]))
            if user_sqso not in split_orders:
                is_a_match = False
            elif (process.get_squared_order_type(user_sqso) =='==' and \
                    value!=sqsos[split_orders.index(user_sqso)]) or \
               (process.get_squared_order_type(user_sqso) in ['<=','='] and \
                            value<sqsos[split_orders.index(user_sqso)]) or \
               (process.get_squared_order_type(user_sqso) == '>' and \
                            value>=sqsos[split_orders.index(user_sqso)]):
                is_a_match = False
                break
        res.append(is_a_match)

    return res

def split_order_tables(matrix_element):
    """The squared split-order bookkeeping a backend needs, or None.

    Returns a dict with

      nampso      how many amplitude split orders the amplitudes fall into
      nsqampso    how many squared orders their pairs produce
      amp_so      {amplitude number -> amplitude-order index}, 0-based
      sqsoindex   sqsoindex[m][n] -> squared-order index, 0-based. SYMMETRIC,
                  because a squared order is the SUM of the two amplitude
                  orders (Fortran SQSOINDEX), which is what lets a masked sum
                  stay real: (m,n) and (n,m) are kept or dropped together.
      chosen      [bool] per squared order, the user's constraint
      names       ['QED=0', ...] per squared order, for comments

    None when the process has no split orders, i.e. when there is one implicit
    component and every backend already computes it.
    """

    process = matrix_element.get('processes')[0]
    split_orders = process.get('split_orders')
    if not split_orders:
        return None
    squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
    if not squared_orders:
        return None

    amp_so = {}
    for iampso, (_orders, amp_numbers) in enumerate(amp_orders):
        for namp in amp_numbers:
            amp_so[namp] = iampso

    # The squared order a pair of amplitude orders lands in: add the two
    # amplitude orders and look the sum up. A pair whose sum is not in the
    # list cannot happen (the list is built from exactly these sums), but
    # guard anyway rather than write a negative index into the generated code.
    index_of = {tuple(sqso): i for i, sqso in enumerate(squared_orders)}
    sqsoindex = []
    for m, (orders_m, _a) in enumerate(amp_orders):
        row = []
        for n, (orders_n, _b) in enumerate(amp_orders):
            key = tuple(om + on for om, on in zip(orders_m, orders_n))
            row.append(index_of.get(key, -1))
        sqsoindex.append(row)

    return {'nampso': len(amp_orders),
            'nsqampso': len(squared_orders),
            'amp_so': amp_so,
            'sqsoindex': sqsoindex,
            'chosen': chosen_squared_orders(process, squared_orders),
            'names': [' '.join('%s=%d' % (o, v)
                               for o, v in zip(split_orders, sqso))
                      for sqso in squared_orders]}

# The templates the compressed color matrix may be written for: those that
# declare CF in the common block INIT_CF fills, call INIT_CF before the color
# sum, and carry a %(color_init_routine)s slot for it. Every other template
# leaves CF as a plain array whose only filling is the DATA statements of
# get_color_data_lines, so dropping those in favour of the compressed form
# would leave the color matrix at zero and the matrix element with it.
COLOR_MATRIX_ENCODING_TEMPLATES = frozenset((
    'matrix_standalone_v4.inc',
    # --hel_recycling rewrites SMATRIX/MATRIX into this one and appends the
    # rest of matrix_standalone_v4.inc verbatim, INIT_CF included, so the
    # answer color_matrix_encoding_allowed gives for the template it is
    # selected through (matrix_standalone_v4.inc) holds for it too
    'matrix_standalone_hel_orig_v4.inc',
    'matrix_standalone_v4_onia.inc',
    'matrix_standalone_v4_onia_pwave.inc',
    'matrix_madevent_v4.inc',
    'matrix_madevent_group_v4.inc',
    'matrix_madevent_group_v4_hel.inc',
    'matrix_madevent_group_v4_onia.inc',
    'matrix_madevent_group_v4_onia_pwave.inc',
))

# The initial states a dressed-lepton beam (pdlabel='dressed') can be made of.
# Source/PDF/eepdf.f only provides the lepton densities of an electron or a
# muon beam (|lpp| = 3 or 4), and only these get a <part><beam>_components
# array written out next to their PDG2PDF call, so only these may take the
# ee_comp_prod path below.
DRESSED_LEPTON_PDGS = frozenset((11, 13))


def is_dressed_lepton_beam(pdgs):
    """Whether every initial state of one beam carries lepton-density
    components, i.e. whether that beam can be a dressed-lepton beam."""

    return bool(pdgs) and all(abs(pdg) in DRESSED_LEPTON_PDGS for pdg in pdgs)


#===============================================================================
# ProcessExporterFortran
#===============================================================================
class ProcessExporterFortran(VirtualExporter,
                             jamp_optimiser.JampOptimiser):
    """Class to take care of exporting a set of matrix elements to
    Fortran (v4) format."""

    default_opt = {'clean': False, 'complex_mass':False,
                        'export_format':'madevent', 'mp': False,
                        'v5_model': True,
                        'output_options':{}
                        }
    grouped_mode = False
    # jamp_optim, myjamp_count and jamp_integer_walk come from JampOptimiser,
    # and so does the orbit equivariant optimisation itself: jamp_orbit,
    # jamp_greedy_tail and jamp_compare_max_size. What is left here is how the
    # definitions it produces are written out.
    # How the definitions reach memory: 'recipes' rebuilds them at the first
    # call from one recipe per orbit, 'tables' writes the operand indices out
    # as DATA. Both run the very same loop, and both start from the orbit
    # equivariant optimisation, so they only differ in the source they need.
    jamp_emit = 'tables'
    # Read the amplitudes of the current helicity into a buffer before running
    # the definitions over it, instead of holding the definitions at the end of
    # AMP. Needed where AMP is indexed by helicity, which is what madevent does
    # once it rewrites the matrix element for helicity recycling.
    jamp_gather = False
    # Below this many definitions writing them out is both smaller and faster:
    # the lines still fit in the instruction cache, while the loop reading the
    # operands from a table pays for the two indirections whatever the size.
    # Measured on g g > n g, the two cost the same at about five thousand
    # definitions (795 definitions: 0.47 us written out against 1.40 us;
    # 9990 definitions: 39.4 us against 26.4 us).
    jamp_orbit_min_def = 5000
    # how much smaller the compressed color matrix has to be before it is used
    # instead of writing every entry out (see get_color_matrix_encoding)
    color_encoding_margin = 4
    run_card_class = None
    use_flavor_mask = True
    # Whether this exporter can honor the --use_crossing of the generate/add
    # command, i.e. emit a matrix element whose FLAV_IDX carries a crossing.
    # Only the fortran standalone implements the machinery, so every other
    # exporter must refuse the request rather than silently write code that
    # cannot answer a crossed FLAV_IDX (see _check_crossing_support).
    supports_crossing = False

    def __init__(self,  dir_path = "", opt=None):
        """Initiate the ProcessExporterFortran with directory information"""
        self.mgme_dir = MG5DIR
        self.dir_path = dir_path
        self.model = None
        self.beam_polarization = [True,True]

        self.opt = dict(self.default_opt)
        if opt:
            self.opt.update(opt)
        self.cmd_options = self.opt['output_options']
        if isinstance(self.cmd_options, dict) and 'axial_gauge' in self.cmd_options:
            self.opt['axial_gauge'] = banner_mod.ConfigFile.format_variable(
                  self.cmd_options['axial_gauge'], bool, 'axial_gauge')
            # once per output: says so if the FD gauge drops the option
            helas_call_writers.axial_gauge_requested(self.opt, warn=True)
        self._configure_flavor_mask_from_cmd_options()
        self._check_crossing_support()
        
        #place holder to pass information to the run_interface
        self.proc_characteristic = banner_mod.ProcCharacteristic()
        self.proc_characteristic['density_matrix'] = \
            isinstance(self.cmd_options, dict) and 'density' in self.cmd_options
        # call mother class
        super(ProcessExporterFortran,self).__init__(dir_path, opt)

    @staticmethod
    def _get_broken_symmetry_data(process, ninitial):
        """Return decay-aware symmetry metadata for broken_sym generation."""

        if any(leg.get('onium') for leg in process.get('legs')):
            # Bound states are generated without flavour grouping: there is no
            # broken symmetry to correct (COMP_OLD=1 skips the computation).
            # One entry per external final particle, a bound state counting
            # once, so that the table stays within FLAV(NEXTERNAL).
            pids = []
            onium = False
            for leg in process.get_final_legs():
                if leg.get('onium'):
                    onium = not onium
                    if not onium:
                        continue
                    pids.append(leg.get('onium').get('id'))
                else:
                    pids.append(leg.get('id'))
            entries = [{'pid': pid, 'start': ninitial + 1 + i, 'length': 1,
                        'fingerprint': (pid, i)} for i, pid in enumerate(pids)]
            return {'ncomponents': 1, 'nentries': len(pids),
                    'component_starts': [1], 'component_ends': [len(pids)],
                    'component_old_factors': [1], 'pid_list': pids,
                    'block_starts': [e['start'] for e in entries],
                    'block_lengths': [1] * len(pids),
                    'components': [entries]}

        def sort_decay_chains_by_leg(proc):
            decay_chains = copy.copy(proc.get('decay_chains'))
            sorted_decay_chains = []
            for leg in proc.get_final_legs():
                init_ids = [d.get('legs')[0].get('id') for d in decay_chains]
                if leg.get('id') in init_ids:
                    sorted_decay_chains.append(decay_chains.pop(init_ids.index(leg.get('id'))))
            return sorted_decay_chains

        def recurse(proc, next_flav_index):
            components = []
            current_entries = []
            decay_chains = sort_decay_chains_by_leg(proc)
            for leg in proc.get_final_legs():
                decay = None
                for i, candidate in enumerate(decay_chains):
                    if candidate.get('legs')[0].get('id') == leg.get('id'):
                        decay = decay_chains.pop(i)
                        break
                if decay:
                    start = next_flav_index
                    child_components, child_fingerprints, next_flav_index = \
                        recurse(decay, next_flav_index)
                    end = next_flav_index - 1
                    components.extend(child_components)
                    # Fingerprint encodes the entire decay sub-tree so that
                    # two entries with the same PID but different decay
                    # products are not counted as identical when computing
                    # the symmetry factor COMP_OLD.
                    fingerprint = (leg.get('id'), tuple(child_fingerprints))
                else:
                    start = next_flav_index
                    end = next_flav_index
                    next_flav_index += 1
                    fingerprint = (leg.get('id'),)
                current_entries.append({
                    'pid': leg.get('id'),
                    'start': start,
                    'length': end - start + 1,
                    'fingerprint': fingerprint,
                })
            components.insert(0, current_entries)
            current_fingerprints = [e['fingerprint'] for e in current_entries]
            return components, current_fingerprints, next_flav_index

        components, _, _ = recurse(process, ninitial + 1)

        comp_starts = []
        comp_ends = []
        comp_old_factors = []
        pid_list = []
        block_starts = []
        block_lengths = []
        entry_idx = 1
        for entries in components:
            comp_starts.append(entry_idx)
            # Count identical entries by (pid, full-decay-tree fingerprint).
            # Two entries with the same top-level PID but different decay
            # sub-trees are NOT identical and must not contribute to the
            # over-counting factor.  Using only the PID (old behaviour) was
            # wrong: e.g. two Z bosons decaying to _quark and _lepton were
            # both counted as PID=23 giving COMP_OLD=2, even though the base
            # IDEN already treats them as distinguishable.
            fp_counts = {}
            old_factor = 1
            for entry in entries:
                key = entry['fingerprint']
                fp_counts[key] = fp_counts.get(key, 0) + 1
                pid_list.append(entry['pid'])
                block_starts.append(entry['start'])
                block_lengths.append(entry['length'])
                entry_idx += 1
            for multiplicity in fp_counts.values():
                old_factor *= math.factorial(multiplicity)
            comp_old_factors.append(old_factor)
            comp_ends.append(entry_idx - 1)

        return {
            'ncomponents': len(components),
            'nentries': len(pid_list),
            'component_starts': comp_starts,
            'component_ends': comp_ends,
            'component_old_factors': comp_old_factors,
            'pid_list': pid_list,
            'block_starts': block_starts,
            'block_lengths': block_lengths,
            # Per-component list of entries (pid, start, length, fingerprint).
            # Two entries within a component that share a fingerprint describe
            # identical, interchangeable decay sub-trees; used to enumerate the
            # flavor permutations that GET_FLAVOR_INDEX must also resolve.
            'components': components,
        }

    @staticmethod
    def _fill_broken_sym_replace_dict(replace_dict, sym_data):
        """Populate *replace_dict* with the eight broken_sym_* Fortran DATA
        keys that are consumed by the BROKEN_SYM function in every matrix
        template.  Centralised here so that callers never drift out of sync.
        Also used by the C++ and Python exporters which keep the individual
        DATA keys in their own templates.
        """
        replace_dict['broken_sym_ncomponents'] = sym_data['ncomponents']
        replace_dict['broken_sym_nentries'] = sym_data['nentries']
        replace_dict['broken_sym_component_starts'] = \
            ",".join(str(v) for v in sym_data['component_starts'])
        replace_dict['broken_sym_component_ends'] = \
            ",".join(str(v) for v in sym_data['component_ends'])
        replace_dict['broken_sym_component_old_factors'] = \
            ",".join(str(v) for v in sym_data['component_old_factors'])
        replace_dict['broken_sym_pid_list'] = \
            ",".join(str(v) for v in sym_data['pid_list'])
        replace_dict['broken_sym_block_starts'] = \
            ",".join(str(v) for v in sym_data['block_starts'])
        replace_dict['broken_sym_block_lengths'] = \
            ",".join(str(v) for v in sym_data['block_lengths'])

    @staticmethod
    def _make_broken_sym_fortran_function(func_name, sym_data,
                                          nexternal_decl='include'):
        """Return the complete Fortran BROKEN_SYM function as a string.

        This single implementation is shared by all Fortran matrix templates
        via the %(broken_sym_function)s placeholder, eliminating copy-paste
        duplication.

        Args:
            func_name      : full Fortran function name, e.g. 'BROKEN_SYM1'
                             or 'MYSMATRIX_BROKEN_SYM'.
            sym_data       : dict returned by _get_broken_symmetry_data.
            nexternal_decl : 'include' (default) to emit
                             "include 'nexternal.inc'", or an integer to emit
                             an explicit PARAMETER (NEXTERNAL=N) declaration
                             (used by templates that lack the include file).
        """
        template_path = pjoin(_file_path, 'iolibs', 'template_files',
                              'fortran_matrix_broken_sym_fct.inc')
        template = open(template_path).read()

        if nexternal_decl == 'include':
            nexternal_lines = "      include 'nexternal.inc'"
        else:
            nexternal_lines = ('      INTEGER NEXTERNAL\n'
                               '      PARAMETER (NEXTERNAL=%d)' % int(nexternal_decl))

        replace_dict = {
            'func_name': func_name,
            'nexternal_decl': nexternal_lines,
        }
        ProcessExporterFortran._fill_broken_sym_replace_dict(replace_dict, sym_data)
        return template % replace_dict

    @staticmethod
    def _set_onia_flavor_tables(matrix_element, replace_dict):
        """FLAVOR tables of a bound-state matrix element: a single flavor (no
        flavour grouping) over the external particles, a bound state counting
        once rather than as its two constituents."""

        nexternal = matrix_element.get_nexternal_ninitial()[0]
        ones = ', '.join(['1'] * nexternal)
        replace_dict['max_flavor'] = 1
        replace_dict['get_flavor_matrix'] = \
            ' DATA (FLAVOR(i,  1),i=  1, NEXTERNAL) /%s/\n' % ones
        replace_dict['max_flavor_row'] = 1
        replace_dict['get_flavor_row_matrix'] = \
            ' DATA (FLAVOR_ROW(i,  1),i=  1, NEXTERNAL) /%s/\n' % ones

    def _build_flav_table_flat(self, matrix_element):
        """Return (n_flavors, flav_table_flat) for this matrix element.

        Return type: a 2-tuple (int, list[int]) -- n_flavors is the number of
        allowed flavors (>= 1) and flav_table_flat is a flat list of ints.

        flav_table_flat is the column-major (leg-fastest) flattening of
        FLAV_TABLE(NEXTERNAL, NFLAV), where column f holds the per-leg group
        position (1..N within each merged-particle group) of the f-th allowed
        flavor. This is the single source of the flavor table consumed both by
        GET_FLAVOR_INDEX (forward FLAVOR->index lookup) and by the FLAVOR
        rebuild inside MATRIX/GET_AMP.

        The flavor machinery is now always present (consistent API): an ME with
        no merged-particle variants is treated as a single flavor whose group
        position is 1 on every leg, i.e. n_flavors=1 and an all-ones table row.
        This matches the FLAVOR(:)=1 convention the drivers/callers use and the
        flv=1 argument HELAS expects for an unmerged leg.
        """

        if matrix_element.get_nonia():
            # Bound states are only generated without flavour grouping, and a
            # bound state is one external particle for the matrix element
            # (its two constituents are not legs of FLAVOR).
            nexternal = matrix_element.get_nexternal_ninitial()[0]
            return (1, [1] * nexternal)

        allowed_flavors = matrix_element.compute_flavor_masks()
        n_flavors = len(allowed_flavors)
        if n_flavors == 0:
            nexternal = matrix_element.get_nexternal_ninitial()[0]
            return (1, [1] * nexternal)
        model = matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = self._build_flavor_group_lookup(model)
        # FLAV_TABLE laid out column-major: FLAV_TABLE(NEXTERNAL, NMASK_FLAV).
        # Fortran DATA without explicit indices iterates fastest in the first
        # dimension, so we emit (leg, flavor) tuples with leg-first ordering.
        flav_table_flat = []
        for flavor in allowed_flavors:
            for p in flavor:
                flav_table_flat.append(self._map_flavor_to_group_pos(
                    p, pdg_to_group_pos, max_group_size))
        return (n_flavors, flav_table_flat)

    def _build_flav_pdg_tables(self, matrix_element):
        """Return (n_flavors, pdg_flat, antipdg_flat) for this matrix element.

        The FLAVOR array threaded through matrix.f holds unsigned group
        *positions* (see _build_flav_table_flat), which is all the matrix
        element needs: every member of a flavor group shares the couplings, so
        the position alone selects the mask. A caller working in PDG codes --
        the f2py layer -- cannot use that: a position means nothing without
        knowing which group and which leg it belongs to, and nothing in the
        generated code maps one back to a PDG. These tables are that missing
        map, and they are the only thing standing between an f2py caller and
        being able to ask for a process by its PDG codes.

        Two tables are emitted rather than one, both column-major
        (leg-fastest, matching FLAV_TABLE):

        - pdg_flat:     the signed PDG of each leg for each flavor.
        - antipdg_flat: the PDG of the *antiparticle* of that same leg.

        The antiparticle table exists because a crossing conjugates every leg
        that swaps between the initial and the final state, and conjugation is
        NOT "negate the PDG": a self-conjugate particle (the gluon, 21) must
        stay itself. Tabulating both here lets the generated fortran pick one
        or the other by the sign of SGNI(k) -- which GET_CROSS_PINV already
        returns -- instead of trying to re-derive the model's conjugation rule
        at runtime. It is the same get_anti_pdg_code() that
        compute_crossing_tables uses for ANTIPID_BASE, so the two stay
        consistent by construction.

        The per-leg sign comes from the process's own leg id (e.g. -81 for an
        incoming anti-quark), while the magnitude comes from the group member
        sitting at that position; a leg that is not part of a merged group
        (a gluon) keeps its own PDG whatever the flavor.
        """

        allowed_flavors = matrix_element.compute_flavor_masks()
        process = matrix_element.get('processes')[0]
        model = process.get('model')
        # compute_flavor_masks() is indexed by the FULL external legs, so for a
        # decay chain (p p > w+ w-, w+ > j j, w- > j j) the flavor tuple spans the
        # 6 decay leaves, not the 4 core legs of process.get('legs'). Expand the
        # decays so leg_ids lines up with the flavor tuple (a no-op without decays).
        legs = process.get_legs_with_decays() if hasattr(process, 'get_legs_with_decays') \
            else process.get('legs')
        leg_ids = [leg.get('id') for leg in legs]
        nexternal = len(leg_ids)

        if not allowed_flavors:
            allowed_flavors = [tuple([1] * nexternal)]

        merged_particles = (model.get('merged_particles') or {}) if model else {}

        def leg_pdg(leg_id, pos):
            """The signed PDG of a leg whose flavor is `pos` in the flavor
            masks: the member's PDG magnitude (what compute_flavor_masks
            holds), or, failing that, its 1-based position in the group. The
            two coincide for the light quarks (u is member 2 of [1,2,3,4]),
            which is why reading only the position went unnoticed: a merged
            lepton (11 of [11,13]) fell through to the merged label itself."""
            members = merged_particles.get(abs(leg_id))
            if not members:
                # Not a merged leg: its PDG does not depend on the flavor.
                return int(leg_id)
            try:
                if abs(int(pos)) in [abs(int(m)) for m in members]:
                    magnitude = abs(int(pos))
                else:
                    magnitude = int(members[int(pos) - 1])
            except (IndexError, ValueError, TypeError):
                return int(leg_id)
            # The group id carries the particle/antiparticle sign of the leg.
            return magnitude if leg_id > 0 else -magnitude

        pdg_flat = []
        antipdg_flat = []
        for flavor in allowed_flavors:
            for leg, pos in enumerate(flavor):
                pdg = leg_pdg(leg_ids[leg], pos)
                pdg_flat.append(pdg)
                try:
                    antipdg_flat.append(
                        model.get('particle_dict')[pdg].get_anti_pdg_code())
                except KeyError:
                    # No such particle in the model (should not happen): fall
                    # back to the naive conjugation rather than crash the
                    # export. A wrong entry here can only mis-*match* a PDG
                    # request, never corrupt a matrix element.
                    antipdg_flat.append(-pdg)

        return (len(allowed_flavors), pdg_flat, antipdg_flat)

    def _build_flav_index_lookup(self, matrix_element, n_flavors, flav_table_flat):
        """Build the expanded GET_FLAVOR_INDEX lookup for decay-chain MEs.

        The mask/goodhel FLAV_TABLE keeps a single representative per
        identical-decay-block permutation class: get_external_flavors dedups
        flavors that differ only by swapping identical, identically-decaying
        particles (e.g. the two Z systems of `z z, z>l+l-, z>l+l-`). A caller
        such as MadSpin can legitimately present such a swapped ordering, which
        is NOT a column of FLAV_TABLE; an exact lookup would then return 0
        (-> |M|=0 -> the MadSpin unweighting loop spins forever).

        Returns (lookup_flat, index_map): a column-major table of every
        interchangeable-block permutation of every representative flavor, plus a
        parallel 1-based index_map giving, for each permutation, the
        representative's FLAV_TABLE column it resolves to. Returns (None, None)
        when there are no interchangeable blocks (the common, non-decay case),
        leaving the simple one-row-per-flavor lookup -- and the goldens --
        unchanged.
        """
        if n_flavors <= 1:
            return (None, None)
        process = matrix_element.get('processes')[0]
        if not process.get('decay_chains'):
            return (None, None)
        nexternal = len(flav_table_flat) // n_flavors
        ninitial = matrix_element.get_nexternal_ninitial()[1]
        try:
            sym = self._get_broken_symmetry_data(process, ninitial)
        except Exception:
            return (None, None)
        # Groups of interchangeable position-blocks: entries within a component
        # that share a fingerprint (same PID and same decay sub-tree).
        swap_groups = []
        for entries in sym.get('components', []):
            by_fp = {}
            for entry in entries:
                by_fp.setdefault(entry['fingerprint'], []).append(
                    (entry['start'], entry['length']))
            for blocks in by_fp.values():
                if len(blocks) > 1:
                    swap_groups.append(blocks)
        if not swap_groups:
            return (None, None)
        reps = [tuple(flav_table_flat[i * nexternal:(i + 1) * nexternal])
                for i in range(n_flavors)]
        perms_per_group = [list(itertools.permutations(blocks))
                           for blocks in swap_groups]
        lookup = {}  # group-position tuple -> 1-based representative index
        for ridx, rep in enumerate(reps, 1):
            for combo in itertools.product(*perms_per_group):
                v = list(rep)
                for blocks, perm in zip(swap_groups, combo):
                    # Destination block i receives the content the representative
                    # has at perm[i] (same fingerprint => identical block length).
                    for (dst_s, dst_l), (src_s, _src_l) in zip(blocks, perm):
                        for k in range(dst_l):
                            v[dst_s - 1 + k] = rep[src_s - 1 + k]
                lookup.setdefault(tuple(v), ridx)
        if len(lookup) == n_flavors:
            return (None, None)
        lookup_flat = []
        index_map = []
        for gpos, ridx in lookup.items():
            lookup_flat.extend(gpos)
            index_map.append(ridx)
        return (lookup_flat, index_map)

    def _make_flavor_index_fortran_function(self, func_name, n_flavors,
                                            flav_table_flat, nexternal_decl='include',
                                            lookup_flat=None, index_map=None):
        """Return the complete Fortran GET_FLAVOR_INDEX function as a string.

        Emitted via the %(flavor_index_function)s placeholder and used to
        resolve the input FLAVOR(NEXTERNAL) vector to its 1-based allowed-flavor
        index exactly once per phase-space point. The resulting FLAV_IDX is then
        threaded into MATRIX/GET_AMP and used to index the per-flavor
        good-helicity filter.

        Args mirror _make_broken_sym_fortran_function: *func_name* is the full
        Fortran name (e.g. 'MG5_1_GET_FLAVOR_INDEX'); *nexternal_decl* is
        'include' for "include 'nexternal.inc'" or an integer for an explicit
        PARAMETER declaration.

        *lookup_flat*/*index_map* (from _build_flav_index_lookup) request the
        permutation-aware variant: the lookup table holds every interchangeable
        decay-block permutation of each flavor and index_map maps each back to
        its representative FLAV_TABLE column. When None (the common case), the
        plain one-row-per-flavor lookup is emitted (byte-identical to before).
        """
        if nexternal_decl == 'include':
            nexternal_lines = "      include 'nexternal.inc'"
        else:
            nexternal_lines = ('      INTEGER NEXTERNAL\n'
                               '      PARAMETER (NEXTERNAL=%d)' % int(nexternal_decl))

        if lookup_flat is not None:
            template_path = pjoin(_file_path, 'iolibs', 'template_files',
                                  'fortran_matrix_flavor_index_fct_perm.inc')
            template = open(template_path).read()
            return template % {
                'func_name': func_name,
                'nexternal_decl': nexternal_lines,
                'nlookup': len(index_map),
                'flav_table_data': ', '.join(str(v) for v in lookup_flat),
                'flav_index_map': ', '.join(str(v) for v in index_map),
            }

        template_path = pjoin(_file_path, 'iolibs', 'template_files',
                              'fortran_matrix_flavor_index_fct.inc')
        template = open(template_path).read()
        return template % {
            'func_name': func_name,
            'nexternal_decl': nexternal_lines,
            'nflav': n_flavors,
            'flav_table_data': ', '.join(str(v) for v in flav_table_flat),
        }

    def _make_flavor_array_fortran_function(self, func_name, n_flavors,
                                            flav_table_flat, nexternal_decl='include'):
        """Return the complete Fortran GET_FLAVOR(FLAV_IDX, FLAVOR) function as a
        string: the reverse of GET_FLAVOR_INDEX, filling FLAVOR from the table.
        Emitted via the %(flavor_array_function)s placeholder and used by the
        outer entry points (SMATRIX, ...) which now receive FLAV_IDX but still
        need the FLAVOR array (e.g. for BROKEN_SYM). Same args/convention as
        _make_flavor_index_fortran_function."""
        template_path = pjoin(_file_path, 'iolibs', 'template_files',
                              'fortran_matrix_flavor_array_fct.inc')
        template = open(template_path).read()

        if nexternal_decl == 'include':
            nexternal_lines = "      include 'nexternal.inc'"
        else:
            nexternal_lines = ('      INTEGER NEXTERNAL\n'
                               '      PARAMETER (NEXTERNAL=%d)' % int(nexternal_decl))

        return template % {
            'func_name': func_name,
            'nexternal_decl': nexternal_lines,
            'nflav': n_flavors,
            'flav_table_data': ', '.join(str(v) for v in flav_table_flat),
        }

    def _make_flavor_pdg_fortran_function(self, func_name, n_flavors, pdg_flat,
                                          antipdg_flat, cross_snippets,
                                          nexternal_decl='include'):
        """Return the complete Fortran GET_PDG_FOR_FLAVOR routine as a string.

        Emitted via the %(flavor_pdg_function)s placeholder. It is the inverse
        of the GET_FLAVOR/GET_FLAVOR_INDEX pair in the PDG vocabulary: those two
        only ever speak group positions, so without this an f2py caller has no
        way to learn which physical process a FLAV_IDX denotes -- let alone
        which one a *crossed* FLAV_IDX denotes.

        *cross_snippets* is the (decl, decode, apply) triple filled by
        fill_crossing_replace_dict: with crossing on it defers to
        GET_CROSS_PERM so the permutation/conjugation follows exactly the same
        code path the matrix element itself uses; with crossing off there is no
        crossing to decode and the plain table lookup is emitted.
        Same args/convention as _make_flavor_index_fortran_function.
        """
        template_path = pjoin(_file_path, 'iolibs', 'template_files',
                              'fortran_matrix_flavor_pdg_fct.inc')
        template = open(template_path).read()

        if nexternal_decl == 'include':
            nexternal_lines = "      include 'nexternal.inc'"
        else:
            nexternal_lines = ('      INTEGER NEXTERNAL\n'
                               '      PARAMETER (NEXTERNAL=%d)' % int(nexternal_decl))

        decl, decode, apply_block = cross_snippets
        return template % {
            'func_name': func_name,
            'nexternal_decl': nexternal_lines,
            'nflav': n_flavors,
            'pdg_table_data': ', '.join(str(v) for v in pdg_flat),
            'antipdg_table_data': ', '.join(str(v) for v in antipdg_flat),
            'pdg_cross_decl': decl,
            'pdg_cross_decode': decode,
            'pdg_cross_apply': apply_block,
        }

    #===========================================================================
    # process exporter fortran switch between group and not grouped
    #===========================================================================
    def export_processes(self, matrix_elements, fortran_model, second_exporter=None, second_helas=None):
        """Make the switch between grouped and not grouped output"""

        calls = 0
        self._crossgroup = {}   # (group_idx, me_idx) -> base info; Track B below
        self._router_base_mes = set()  # id(me) of the within-group (Track A) bases
        self._crossgroup_dirs = []  # (dependent_dir, base_dir) for the parallel makefile
        # base_dir -> {base_proc_id -> set of the P directories routing through
        # it from another group}, see write_crossgroup_shared
        self._crossgroup_shared = {}
        if isinstance(matrix_elements, group_subprocs.SubProcessGroupList):
            # check handling for the polarization
            for m in matrix_elements:
                for me in m.get('matrix_elements'):
                    for p in me.get('processes'):
                        for beamid in [1,2]:
                            for pid in p.get_initial_ids(beamid):
                                spin = p.get('model').get_particle(pid).get('spin')
                                if spin != 2:
                                    self.beam_polarization[beamid-1] = False
                                    break

            # Cross-group crossing (Track B): a group whose matrix element is a
            # crossing of another group's reuses (symlinks) that base group's
            # compiled matrix element. Detect it here, where every group is
            # visible, and hand the per-group routing to generate_subprocess_
            # directory (keyed by the same enumerate index it receives).
            self._crossgroup = self.compute_crossgroup_routing(matrix_elements)
            # The MEs that serve as a cross-group base must publish their per-flow
            # JAMP2 (so dependents can reselect colour natively); gate that emission
            # to these MEs only, keeping every other madevent ME byte-identical.
            self._crossgroup_base_mes = set(
                id(cg['base_me']) for cg in self._crossgroup.values())
            if self._crossgroup:
                logger.info('Cross-group crossing: %d subprocess(es) will reuse '
                            'a base group\'s matrix element via crossing.'
                            % len({k[0] for k in self._crossgroup}))
                # A shared matrix element now spans physically distinct (crossed)
                # initial states, so a per-beam property is ill-defined. Tag it so
                # check_card_consistency blocks beam polarisation / EVA (same guard
                # as the within-group case; see fill of 'limitations' there).
                if 'crossing' not in self.proc_characteristic['limitations']:
                    self.proc_characteristic['limitations'].append('crossing')

            for (group_number, me_group) in enumerate(matrix_elements):
                writer, scope = self.export_processes_in_gauge(me_group, fortran_model)
                with scope:
                    calls = calls + self.generate_subprocess_directory(\
                                          me_group, writer, group_number,
                                          second_exporter=second_exporter, second_helas=second_helas
                                          )
            if self._crossgroup_dirs:
                self.write_crossgroup_parallel_makefile(
                    pjoin(self.dir_path, 'SubProcesses'))
            if self._crossgroup_shared:
                self.write_crossgroup_shared(
                    pjoin(self.dir_path, 'SubProcesses'))
        else:
             # check handling for the polarization
            self.beam_polarization = [True,True]
            for me in matrix_elements.get_matrix_elements():
                for p in me.get('processes'):
                    for beamid in [1,2]:
                        for pid in p.get_initial_ids(beamid):
                            spin = p.get('model').get_particle(pid).get('spin')
                            if spin != 2:
                                self.beam_polarization[beamid-1] = False
                                break
            for me_number, me in enumerate(matrix_elements.get_matrix_elements()):
                writer, scope = self.export_processes_in_gauge(me, fortran_model)
                with scope:
                    calls = calls + self.generate_subprocess_directory(\
                                                   me, writer, me_number,
                                                   second_exporter=second_exporter, second_helas=second_helas)    

        return calls    
        

    #===========================================================================
    #  create the run_card 
    #===========================================================================
    def create_run_card(self, matrix_elements, history):
        """ """


        # bypass this for the loop-check
        import madgraph.loop.loop_helas_objects as loop_helas_objects
        if isinstance(matrix_elements, loop_helas_objects.LoopHelasMatrixElement):
            matrix_elements = None


        run_card = banner_mod.RunCard(self.run_card_class)
        
        default=True
        if isinstance(matrix_elements, group_subprocs.SubProcessGroupList):            
            processes = [me.get('processes')  for megroup in matrix_elements 
                                        for me in megroup['matrix_elements']]
        elif matrix_elements:
            processes = [me.get('processes') 
                                 for me in matrix_elements['matrix_elements']]
        else:
            default =False
    
        if default:
            run_card.create_default_for_process(self.proc_characteristic, 
                                            history,
                                            processes)
        
        run_card.write(pjoin(self.dir_path, 'Cards', 'run_card_default.dat'))
        shutil.copyfile(pjoin(self.dir_path, 'Cards', 'run_card_default.dat'),
                        pjoin(self.dir_path, 'Cards', 'run_card.dat'))
        
        
    #===========================================================================
    # write_vector_size
    #===========================================================================
    def write_vector_size(self, fsock):
        """Write the vector.inc which indicates how many events are handled in parallel."""

        try:
            vector_size = self.opt['output_options']['vector_size']
        except KeyError:
            vector_size = 1
        vector_size = banner_mod.ConfigFile.format_variable(vector_size, int, name='vector_size')
        vector_size = max(1, vector_size)

        try:
            nb_warp = self.opt['output_options']['nb_warp']
        except KeyError:
            nb_warp = 1
        nb_warp = banner_mod.ConfigFile.format_variable(nb_warp, int, name='nb_warp')
        nb_warp = max(1, nb_warp)

        text=["""C
C If VECSIZE_MEMMAX is greater than 1, a vector API is used:
C this is designed for offloading MEs to GPUs or vectorized C++,
C but it can also be used for computing MEs in Fortran.
C If VECSIZE_MEMMAX equals 1, the old scalar API is used:
C this can only be used for computing MEs in Fortran.
C
C Fortran arrays in the vector API can hold up to VECSIZE_MEMMAX
C events and are statically allocated at compile time.
C The constant value of VECSIZE_MEMMAX is fixed at codegen time
C (output madevent ... --vector_size=<VECSIZE_MEMMAX>).
C
C While the arrays can hold up to VECSIZE_MEMMAX events,
C only VECSIZE_USED (<= VECSIZE_MEMAMX) are used in Fortran loops.
C The value of VECSIZE_USED can be chosen at runtime
C (typically 8k-16k for GPUs, 16-32 for vectorized C++).
C
C The value of VECSIZE_USED represents the number of events
C handled by one call to the matrix element library.
C This is not necessarily the number of events which are
C processed in lockstep within a single SIMD vector on CPUs
C or within a single "warp" of threads on GPUs. These parameters
C are internal to the library and need not be exposed
C to the Fortran program which calls it.
C
C NB: THIS FILE CANNOT CONTAIN #ifdef DIRECTIVES
C BECAUSE IT DOES NOT GO THROUGH THE CPP PREPROCESSOR
C (see https://github.com/madgraph5/madgraph4gpu/issues/458).
C
      INTEGER WARP_SIZE
      PARAMETER (WARP_SIZE=%i)
      INTEGER NB_WARP
      PARAMETER (NB_WARP=%i)
      INTEGER VECSIZE_MEMMAX
      PARAMETER (VECSIZE_MEMMAX=%i)
              
              """ % (vector_size,nb_warp, vector_size*nb_warp)]
        fsock.writelines(text)
        return vector_size        


    #===========================================================================
    # copy the Template in a new directory.
    #===========================================================================
    def copy_template(self, model):
        """create the directory run_name as a copy of the MadEvent
        Template, and clean the directory
        """

        #First copy the full template tree if dir_path doesn't exit
        if not os.path.isdir(self.dir_path):
            assert self.mgme_dir, \
                     "No valid MG_ME path given for MG4 run directory creation."
            logger.info('initialize a new directory: %s' % \
                        os.path.basename(self.dir_path))
            misc.copytree(pjoin(self.mgme_dir, 'Template/LO'),
                            self.dir_path, True)
            # misc.copytree since dir_path already exists
            misc.copytree(pjoin(self.mgme_dir, 'Template/Common'), 
                               self.dir_path)
        elif os.getcwd() == os.path.realpath(self.dir_path):
            logger.info('working in local directory: %s' % \
                                                os.path.realpath(self.dir_path))
            # misc.copytree since dir_path already exists
            misc.copytree(pjoin(self.mgme_dir, 'Template/LO'), 
                               self.dir_path)
#            for name in misc.glob('Template/LO/*', self.mgme_dir):
#                name = os.path.basename(name)
#                filname = pjoin(self.mgme_dir, 'Template','LO',name)
#                if os.path.isfile(filename):
#                    files.cp(filename, pjoin(self.dir_path,name))
#                elif os.path.isdir(filename):
#                     misc.copytree(filename, pjoin(self.dir_path,name), True)
            # misc.copytree since dir_path already exists
            misc.copytree(pjoin(self.mgme_dir, 'Template/Common'), 
                               self.dir_path)
        elif not os.path.isfile(pjoin(self.dir_path, 'TemplateVersion.txt')):
            assert self.mgme_dir, \
                      "No valid MG_ME path given for MG4 run directory creation."
        try:
            shutil.copy(pjoin(self.mgme_dir, 'MGMEVersion.txt'), self.dir_path)
        except IOError:
            MG5_version = misc.get_pkg_info()
            open(pjoin(self.dir_path, 'MGMEVersion.txt'), 'w').write(MG5_version['version'])

        #Ensure that the Template is clean
        if self.opt['clean']:
            logger.info('remove old information in %s' % \
                                                  os.path.basename(self.dir_path))
            if 'MADGRAPH_BASE' in os.environ:
                misc.call([pjoin('bin', 'internal', 'clean_template'),
                                 '--web'], cwd=self.dir_path)
            else:
                try:
                    misc.call([pjoin('bin', 'internal', 'clean_template')], \
                                                                       cwd=self.dir_path)
                except Exception as why:
                    raise MadGraph5Error('Failed to clean correctly %s: \n %s' \
                                                % (os.path.basename(self.dir_path),why))

            #Write version info
            MG_version = misc.get_pkg_info()
            open(pjoin(self.dir_path, 'SubProcesses', 'MGVersion.txt'), 'w').write(
                                                              MG_version['version'])

        # add the makefile in Source directory 
        # now moved to finalize

        self.write_vector_size(writers.FortranWriter(pjoin(self.dir_path, 'Source','vector.inc')))
        
        # add the DiscreteSampler information
        files.cp(pjoin(MG5DIR,'vendor', 'DiscreteSampler', 'DiscreteSampler.f'), 
                 pjoin(self.dir_path, 'Source'))
        files.cp(pjoin(MG5DIR,'vendor', 'DiscreteSampler', 'StringCast.f'), 
                 pjoin(self.dir_path, 'Source'))
        
        # We need to create the correct open_data for the pdf
        self.write_pdf_opendata()
        
        
    #===========================================================================
    # Call MadAnalysis5 to generate the default cards for this process
    #=========================================================================== 
    def create_default_madanalysis5_cards(self, history, proc_defs, processes,
                            ma5_path, output_dir, levels = ['parton','hadron']):
        """ Call MA5 so that it writes default cards for both parton and
        post-shower levels, tailored for this particular process."""
        
        if len(levels)==0:
            return
        start = time.time()
        logger.info('Generating MadAnalysis5 default cards tailored to this process')
        try:
            MA5_interpreter = common_run_interface.CommonRunCmd.\
                          get_MadAnalysis5_interpreter(MG5DIR,ma5_path,loglevel=100)
        except (Exception, SystemExit) as e:
            logger.warning('Fail to create a MadAnalysis5 instance. Therefore the default analysis with MadAnalysis5 will be empty')
            return
        if MA5_interpreter is None:
            return

        # expand merged-flavor beam codes (81/82/...) so MA5 recognises the legs
        proc_defs = self.expand_merged_particle_legs(proc_defs)

        MA5_main = MA5_interpreter.main
        for lvl in ['parton','hadron']:
            if lvl in levels:
                card_to_generate = pjoin(output_dir,'madanalysis5_%s_card_default.dat'%lvl)
                try:
                    text = MA5_main.madgraph.generate_card(history, proc_defs, processes,lvl)
                except (Exception, SystemExit) as e:
                    # keep the default card (skip only)
                    logger.warning('MadAnalysis5 failed to write a %s-level'%lvl+
                                                  ' default analysis card for this process.')
                    logger.warning('Therefore, %s-level default analysis with MadAnalysis5 will be empty.'%lvl)
                    error=StringIO()
                    traceback.print_exc(file=error)
                    logger.debug('MadAnalysis5 error was:')
                    logger.debug('-'*60)
                    logger.debug(error.getvalue()[:-1])
                    logger.debug('-'*60)
                else:
                    open(card_to_generate,'w').write(text)
        stop = time.time()
        if stop-start >1:
            logger.info('Cards created in %.2fs' % (stop-start))

    #===========================================================================
    # write a procdef_mg5 (an equivalent of the MG4 proc_card.dat)
    #===========================================================================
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
        replace_dict = {'process': process_str,
                        'coupling': coupling}
        process_text += process_template.substitute(replace_dict)
        
        replace_dict = {'process': process_text,
                                            'model': modelname,
                                            'multiparticle':''}
        text = proc_card_template.substitute(replace_dict)
        
        if file_pos:
            ff = open(file_pos, 'w')
            ff.write(text)
            ff.close()
        else:
            return replace_dict


    def pass_information_from_cmd(self, cmd):
        """Pass information for MA5"""
        
        self.proc_defs = cmd._curr_proc_defs
        # only a model that defines Fock states can ever need setonia (and
        # therefore rw_onia.f) in the model library
        self.has_boundstates = bool(getattr(cmd, '_fockstates', []))
        # A bound state is an external particle of the event record but not a
        # particle of the model, so get_color/get_spin have to learn about it
        # (its PDG code fixes its colour and its total angular momentum).
        self.boundstates = sorted(set(
            (fock.get('pdg_code'), fock.get('color'), 2 * fock.get('J') + 1)
            for fock in getattr(cmd, '_fockstates', [])))

    #===========================================================================
    # Create jpeg diagrams, html pages,proc_card_mg5.dat and madevent.tar.gz
    #===========================================================================
    def finalize(self, matrix_elements, history='', mg5options={}, flaglist=[], second_exporter=None):
        """Function to finalize v4 directory, for inheritance.""" 

        filename = pjoin(self.dir_path,'Source','makefile')
        if not second_exporter:
            self.write_source_makefile(writers.FileWriter(filename), self.model)
        else:
           replace_dict = self.write_source_makefile(None, model=self.model)
           second_exporter.write_source_makefile(writers.FileWriter(filename), model=self.model, default=replace_dict)  

        if second_exporter:
            self.has_second_exporter = second_exporter

        if self.has_second_exporter and hasattr(self.has_second_exporter, 'run_card_class'):
            with misc.TMP_variable(self, 'run_card_class', self.has_second_exporter.run_card_class):
                self.create_run_card(matrix_elements, history)
        else:
            self.create_run_card(matrix_elements, history)
        self.create_MA5_cards(matrix_elements, history)
    
    def create_MA5_cards(self,matrix_elements,history):
        """ A wrapper around the creation of the MA5 cards so that it can be 
        bypassed by daughter classes (i.e. in standalone)."""
        if 'madanalysis5_path' in self.opt and not \
                self.opt['madanalysis5_path'] is None and not self.proc_defs is None:
            processes = None
            if isinstance(matrix_elements, group_subprocs.SubProcessGroupList):            
                processes = [me.get('processes')  for megroup in matrix_elements 
                                        for me in megroup['matrix_elements']]
            elif matrix_elements:
                processes = [me.get('processes') 
                                 for me in matrix_elements['matrix_elements']]
            
            self.create_default_madanalysis5_cards(
                history, self.proc_defs, processes,
                self.opt['madanalysis5_path'], pjoin(self.dir_path,'Cards'),
                levels = ['hadron','parton'])
            
            for level in ['hadron','parton']:
                # Copying these cards turn on the use of MadAnalysis5 by default.
                if os.path.isfile(pjoin(self.dir_path,'Cards','madanalysis5_%s_card_default.dat'%level)):
                    shutil.copy(pjoin(self.dir_path,'Cards','madanalysis5_%s_card_default.dat'%level),
                                pjoin(self.dir_path,'Cards','madanalysis5_%s_card.dat'%level))

    #===========================================================================
    # Create the proc_characteristic file passing information to the run_interface
    #===========================================================================
    def create_proc_charac(self, matrix_elements=None, history="", **opts):

        limitations = self.proc_characteristic['limitations']
        if 'crossing' in limitations:
            # Which beams a shared (crossed) matrix element moves: the POL
            # weight of a beam reads the helicity of ITS base slot, so it is
            # only ill-defined when some routed crossing feeds that beam's leg
            # to another slot (e- p > e- j moves the proton side only). The
            # 'crossing_beams' marker tells check_card_consistency that the
            # per-beam tags are complete (an older output has 'crossing' alone).
            for beam in self.crossing_moved_beams():
                tag = 'crossing_moves_beam%d' % beam
                if tag not in limitations:
                    limitations.append(tag)
            if 'crossing_beams' not in limitations:
                limitations.append('crossing_beams')
        self.proc_characteristic.write(pjoin(self.dir_path, 'SubProcesses', 'proc_characteristics'))

    def crossing_moved_beams(self):
        """The 1-based beams whose incoming leg some committed madevent crossing
        row feeds to another slot of its base matrix element (D[b] != b)."""
        moved = set()
        for table in getattr(self, '_madevent_tables', {}).values():
            for K in range(1, len(table)):
                if not table.valid(K):
                    continue
                D = table[K].D
                moved.update(b + 1 for b in range(table.ninitial) if D[b] != b)
        return sorted(moved)

    #===========================================================================
    # write_matrix_element_v4
    #===========================================================================
    def write_matrix_element_v4(self):
        """Function to write a matrix.f file, for inheritance.
        """
        pass

    def _check_crossing_support(self):
        """Note that this output cannot read folded crossings.

        `--use_crossing` (on by default) tells the generation not to write out
        the crossed subprocesses separately, because the matrix element is
        expected to reach them through an extended FLAV_IDX instead. Only the
        folding-capable standalone backends implement that decoding.

        This used to refuse the export and ask the user to regenerate with
        --use_crossing=False. It no longer does: the crossed subprocesses are
        recorded as metadata at generation, so an output that cannot read them
        gets them expanded back into explicit subprocesses automatically (see
        MadGraphCmd._expand_recorded_crossings, applied on both the grouped and
        the ungrouped path). Erroring out here would additionally be wrong for
        the many processes that fold NO crossing at all -- nothing would be
        missing from their output -- and it fired on the flag rather than on the
        data. --use_crossing=False stays available, but is no longer needed just
        to reach a non-folding output.
        """

        if self.supports_crossing:
            return
        if not self.opt.get('use_crossing', True):
            return
        logger.debug("The '%s' output does not read folded crossings; any "
                     "recorded crossed subprocess will be expanded back into "
                     "an explicit subprocess.",
                     self.opt.get('export_format', 'unknown'))

    def get_unknown_helicity_lines(self, matrix_element, indent='   '):
        """Fortran lines for get_helicities: the helicity reported for a
        massive fermion whose spin is quantised along a reference (IXXXXXR /
        OXXXXXR) is 9, unknown, since its state is not a helicity state."""

        refs = helas_call_writers.get_output_axial_gauge_refs(matrix_element,
                                                         self.cmd_options)
        return ['%snhel(%d) = 9' % (indent, leg) for leg in
                helas_call_writers.get_spin_reference_legs(matrix_element, refs)]

    def _configure_flavor_mask_from_cmd_options(self):
        """Honor `--mask=True|False` from the output command line."""

        if 'mask' not in self.cmd_options:
            return
        val = self.cmd_options['mask']
        if isinstance(val, bool):
            self.use_flavor_mask = val
        elif isinstance(val, str):
            token = val.strip().lower()
            if token in ('false', '0', 'no', 'off'):
                self.use_flavor_mask = False
            elif token in ('true', '1', 'yes', 'on'):
                self.use_flavor_mask = True

    def _build_flavor_group_lookup(self, model):
        """Return (pdg_or_group_id -> group_position, max_group_size)."""

        merged_particles = (model.get('merged_particles') or {}) if model else {}
        pdg_to_group_pos = {}
        max_group_size = 0

        for merged_id, members in merged_particles.items():
            members = list(members)
            if members:
                max_group_size = max(max_group_size, len(members))
                # If a merged pseudo-id appears in a flavor tuple, map it to a
                # deterministic valid partner index.
                pdg_to_group_pos[int(merged_id)] = 1
                pdg_to_group_pos[-int(merged_id)] = 1
            for pos, pdg in enumerate(members, 1):
                pdg = int(pdg)
                pdg_to_group_pos[pdg] = pos
                pdg_to_group_pos[-pdg] = pos

        return pdg_to_group_pos, max_group_size

    def _map_flavor_to_group_pos(self, flavor, pdg_to_group_pos, max_group_size=0):
        """Map a raw flavor token to a valid FLV_COUPLING partner index."""

        f = int(flavor)
        if f in pdg_to_group_pos:
            return pdg_to_group_pos[f]
        af = abs(f)
        if af in pdg_to_group_pos:
            return pdg_to_group_pos[af]
        if max_group_size and 1 <= af <= max_group_size:
            return af
        # Keep non-merged particles as their original PDG so downstream
        # flavor-dependent logic (e.g. reweighting/broken-sym bookkeeping)
        # still sees the physical flavor assignment.
        return f

    def _compress_mask_list_to_flavor_groups(self, matrix_element, allowed_flavors,
                                             object_masks):
        """Project per-flavor masks onto coupling-equivalent flavor groups."""

        grouped_flavors = [list(group)
                           for group in matrix_element.get_external_flavors_with_iden()]
        if not grouped_flavors:
            return allowed_flavors, object_masks

        if len(grouped_flavors) == len(allowed_flavors) and all(
                len(group) == 1 and tuple(group[0]) == tuple(flavor)
                for group, flavor in zip(grouped_flavors, allowed_flavors)):
            return allowed_flavors, object_masks

        flavor_to_idx = {tuple(flavor): idx
                         for idx, flavor in enumerate(allowed_flavors)}
        runtime_flavors = []
        group_bitsets = []
        for group in grouped_flavors:
            runtime_flavors.append(tuple(group[0]))
            bits = 0
            for flavor in group:
                bits |= (1 << flavor_to_idx[tuple(flavor)])
            group_bitsets.append(bits)

        grouped_masks = []
        for mask in object_masks:
            grouped_mask = 0
            for group_idx, bits in enumerate(group_bitsets):
                if mask & bits:
                    grouped_mask |= (1 << group_idx)
            grouped_masks.append(grouped_mask)

        return runtime_flavors, grouped_masks

    def _build_flavor_index_masks(self, object_masks, n_flavors, nwords):
        """Transpose a per-object flavor bitset list into per-word, per-flavor
        index bitsets, plus the OR-combined active mask.

        object_masks[i] is the flavor bitset of wavefunction/amplitude i. In
        the result index_masks[word][flav] bit p is set iff object
        64*word + p contributes for flavor flav, and active[word] is the OR
        over all flavors of that word.
        """

        index_masks = [[0] * n_flavors for _ in range(nwords)]
        for obj_idx, mask in enumerate(object_masks):
            word = obj_idx // 64
            bit = obj_idx % 64
            for flav_idx in range(n_flavors):
                if (mask >> flav_idx) & 1:
                    index_masks[word][flav_idx] |= (1 << bit)
        active = [0] * nwords
        for word in range(nwords):
            for flav_idx in range(n_flavors):
                active[word] |= index_masks[word][flav_idx]
        return index_masks, active

    def _format_flavor_mask_decl(self, n_flavors, n_wfs, n_amps,
                                 nwords_wf, nwords_amp,
                                 wf_index_masks, amp_index_masks,
                                 active_wf_index_masks, active_amp_index_masks,
                                 flav_table_flat, thread_flav_idx=False):
        """Format the Fortran declaration / DATA block for the flavor-mask
        machinery. Shared verbatim by the standalone and madevent matrix
        element exporters so the runtime lookup layout cannot drift apart.

        When *thread_flav_idx* is True the resolved flavor index is passed into
        GET_AMP as the FLAV_IDX argument, so the per-call FLAV_TABLE scan is
        gone: only the loop counters needed to rebuild FLAVOR and copy the
        per-flavor masks remain (MASK_J, MASK_K). The default keeps the
        self-contained lookup locals used by the madevent / matchbox backends.
        """

        def _fmt_int8_2d(name, matrix):
            items = []
            for row in matrix:
                for v in row:
                    # INTEGER*8 is signed; convert unsigned 64-bit values that
                    # have the high bit set to their two's-complement equivalent
                    # so gfortran does not reject them with "integer too big".
                    if v >= (1 << 63):
                        v -= (1 << 64)
                    items.append('%d_8' % v)
            return '      DATA %s / %s /' % (name, ', '.join(items))

        def _fmt_int_array(name, values):
            items = [str(v) for v in values]
            return '      DATA %s / %s /' % (name, ', '.join(items))

        # WF_INDEX_MASK / AMP_INDEX_MASK are declared (NWORDS, NMASK_FLAV).
        # Fortran DATA fills column-major (first index fastest), so the value
        # stream must be word-fastest. wf_index_masks/amp_index_masks are
        # indexed [word][flavor]; transpose to [flavor][word] before emitting.
        def _transpose(matrix):
            return [list(col) for col in zip(*matrix)] if matrix else matrix

        decl_lines = [
            'C     Flavor-mask machinery (compute_flavor_masks).',
            '      INTEGER NMASK_FLAV, NMASK_WF, NMASK_AMP',
            '      INTEGER NWORDS_WF, NWORDS_AMP',
            '      PARAMETER (NMASK_FLAV=%d)' % n_flavors,
            '      PARAMETER (NMASK_WF=%d, NMASK_AMP=%d)' % (n_wfs, n_amps),
            '      PARAMETER (NWORDS_WF=%d, NWORDS_AMP=%d)' % (nwords_wf, nwords_amp),
            '      INTEGER*8 WF_INDEX_MASK(NWORDS_WF, NMASK_FLAV)',
            '      INTEGER*8 AMP_INDEX_MASK(NWORDS_AMP, NMASK_FLAV)',
            '      INTEGER*8 CURRENT_WF_MASK(NWORDS_WF)',
            '      INTEGER*8 CURRENT_AMP_MASK(NWORDS_AMP)',
            '      INTEGER*8 ACTIVE_WF_MASK(NWORDS_WF)',
            '      INTEGER*8 ACTIVE_AMP_MASK(NWORDS_AMP)',
            ('      INTEGER MASK_J, MASK_K' if thread_flav_idx else
             '      INTEGER FLAV_IDX_LOOKUP, MASK_I, MASK_J, MASK_K\n'
             '      LOGICAL FLAV_MATCH'),
            '      INTEGER FLAV_TABLE(NEXTERNAL, NMASK_FLAV)',
            _fmt_int8_2d('WF_INDEX_MASK', _transpose(wf_index_masks)),
            _fmt_int8_2d('AMP_INDEX_MASK', _transpose(amp_index_masks)),
            _fmt_int8_2d('ACTIVE_WF_MASK', [active_wf_index_masks]),
            _fmt_int8_2d('ACTIVE_AMP_MASK', [active_amp_index_masks]),
            _fmt_int_array('FLAV_TABLE', flav_table_flat),
        ]
        return '\n'.join(decl_lines)

    def _format_flavor_mask_setup(self, leading_comment=None,
                                  append_amp_init=False,
                                  thread_flav_idx=False):
        """Format the Fortran runtime flavor-lookup block for the flavor-mask
        machinery. Shared by the standalone and madevent matrix element
        exporters; leading_comment and append_amp_init cover the only
        backend-specific wrapping around the common lookup loop.

        When *thread_flav_idx* is True the caller has already resolved the
        flavor index once (in SMATRIX) and passed it down as FLAV_IDX, so the
        per-call FLAV_TABLE scan is replaced by a direct rebuild of FLAVOR and a
        direct copy of the FLAV_IDX-th mask column. FLAV_IDX <= 0 (an unresolved
        flavor) falls back to FLAV_TABLE column 1 with the all-flavors-active
        masks, matching the miss behaviour of the lookup variant.
        """

        setup_lines = []
        if leading_comment:
            setup_lines.append(leading_comment)
        if thread_flav_idx:
            setup_lines += [
                '      IF (FLAV_IDX .GE. 1 .AND. FLAV_IDX .LE. NMASK_FLAV) THEN',
                '        DO MASK_J = 1, NEXTERNAL',
                '          FLAVOR(MASK_J) = FLAV_TABLE(MASK_J, FLAV_IDX)',
                '        ENDDO',
                '        DO MASK_K = 1, NWORDS_WF',
                '          CURRENT_WF_MASK(MASK_K) = WF_INDEX_MASK(MASK_K, FLAV_IDX)',
                '        ENDDO',
                '        DO MASK_K = 1, NWORDS_AMP',
                '          CURRENT_AMP_MASK(MASK_K) = AMP_INDEX_MASK(MASK_K, FLAV_IDX)',
                '        ENDDO',
                '      ELSE',
                'C       Unresolved flavor: rebuild from column 1 and keep all',
                'C       active calls enabled (HELAS still checks compatibility).',
                '        DO MASK_J = 1, NEXTERNAL',
                '          FLAVOR(MASK_J) = FLAV_TABLE(MASK_J, 1)',
                '        ENDDO',
                '        DO MASK_K = 1, NWORDS_WF',
                '          CURRENT_WF_MASK(MASK_K) = ACTIVE_WF_MASK(MASK_K)',
                '        ENDDO',
                '        DO MASK_K = 1, NWORDS_AMP',
                '          CURRENT_AMP_MASK(MASK_K) = ACTIVE_AMP_MASK(MASK_K)',
                '        ENDDO',
                '      ENDIF',
            ]
            if append_amp_init:
                setup_lines += [
                    'C     Zero-initialise AMP so that JAMP reads 0 from any slot whose',
                    'C     CALL is skipped by the IAND guard below. Without this, AMP',
                    'C     would carry uninitialised stack data into JAMP.',
                    '      AMP(:) = (0D0, 0D0)',
                ]
            return '\n'.join(setup_lines)
        setup_lines += [
            '      FLAV_IDX_LOOKUP = 0',
            '      DO MASK_I = 1, NMASK_FLAV',
            '        FLAV_MATCH = .TRUE.',
            '        DO MASK_J = 1, NEXTERNAL',
            '          IF (FLAVOR(MASK_J) .NE. FLAV_TABLE(MASK_J, MASK_I)) THEN',
            '            FLAV_MATCH = .FALSE.',
            '            EXIT',
            '          ENDIF',
            '        ENDDO',
            '        IF (FLAV_MATCH) THEN',
            '          FLAV_IDX_LOOKUP = MASK_I',
            '          EXIT',
            '        ENDIF',
            '      ENDDO',
            'C     If the lookup misses, keep all active calls enabled. HELAS',
            'C     still checks flavor compatibility internally, so this is a',
            'C     safe fallback for grouped flavor tables and MadSpin probes.',
            '      IF (FLAV_IDX_LOOKUP .EQ. 0) THEN',
            '        DO MASK_K = 1, NWORDS_WF',
            '          CURRENT_WF_MASK(MASK_K) = ACTIVE_WF_MASK(MASK_K)',
            '        ENDDO',
            '        DO MASK_K = 1, NWORDS_AMP',
            '          CURRENT_AMP_MASK(MASK_K) = ACTIVE_AMP_MASK(MASK_K)',
            '        ENDDO',
            '      ELSE',
            '        DO MASK_K = 1, NWORDS_WF',
            '          CURRENT_WF_MASK(MASK_K) = WF_INDEX_MASK(MASK_K, FLAV_IDX_LOOKUP)',
            '        ENDDO',
            '        DO MASK_K = 1, NWORDS_AMP',
            '          CURRENT_AMP_MASK(MASK_K) = AMP_INDEX_MASK(MASK_K, FLAV_IDX_LOOKUP)',
            '        ENDDO',
            '      ENDIF',
        ]
        if append_amp_init:
            setup_lines += [
                'C     Zero-initialise AMP so that JAMP reads 0 from any slot whose',
                'C     CALL is skipped by the IAND guard below. Without this, AMP',
                'C     would carry uninitialised stack data into JAMP.',
                '      AMP(:) = (0D0, 0D0)',
            ]
        return '\n'.join(setup_lines)

    def _get_flavor_mask_blocks(self, matrix_element):
        """Return declaration/setup blocks for per-call flavor masks.

        This madevent variant projects the per-flavor masks onto
        coupling-equivalent flavor groups; ProcessExporterFortranSA overrides
        the method to keep every flavor instead. Both share the Fortran
        formatting through _build_flavor_index_masks, _format_flavor_mask_decl
        and _format_flavor_mask_setup.
        """

        if not getattr(self, 'use_flavor_mask', False):
            return ('', '', 0, 0)

        allowed_flavors = matrix_element.compute_flavor_masks()
        if not allowed_flavors:
            return ('', '', 0, 0)

        if matrix_element.flavor_mask_is_trivial():
            return ('', '', len(allowed_flavors), (1 << len(allowed_flavors)) - 1)

        all_wfs = matrix_element.get_all_wavefunctions()
        all_amps = matrix_element.get_all_amplitudes()
        wf_numbers = [wf.get('number') for wf in all_wfs
                      if isinstance(wf.get('number'), int) and wf.get('number') > 0]
        amp_numbers = [amp.get('number') for amp in all_amps
                       if isinstance(amp.get('number'), int) and amp.get('number') > 0]
        n_wfs = max(matrix_element.get_number_of_wavefunctions(),
                    len(all_wfs),
                    max(wf_numbers) if wf_numbers else 0)
        n_amps = max(matrix_element.get_number_of_amplitudes(),
                     len(all_amps),
                     max(amp_numbers) if amp_numbers else 0)
        nwords_wf = max(1, (n_wfs + 63) // 64)
        nwords_amp = max(1, (n_amps + 63) // 64)

        wf_masks = [0] * n_wfs
        amp_masks = [0] * n_amps
        for wf in all_wfs:
            idx = wf.get('number')
            if isinstance(idx, int) and 0 < idx <= n_wfs:
                wf_masks[idx - 1] = wf['flavor_mask'] if 'flavor_mask' in wf else 0
        for amp in all_amps:
            idx = amp.get('number')
            if isinstance(idx, int) and 0 < idx <= n_amps:
                amp_masks[idx - 1] = amp['flavor_mask'] if 'flavor_mask' in amp else 0

        # madevent collapses coupling-equivalent flavors into one runtime
        # table entry; the standalone exporter overrides this method to skip
        # the compression and keep every flavor.
        runtime_flavors, wf_masks = self._compress_mask_list_to_flavor_groups(
            matrix_element, allowed_flavors, wf_masks)
        _, amp_masks = self._compress_mask_list_to_flavor_groups(
            matrix_element, allowed_flavors, amp_masks)
        n_flavors = len(runtime_flavors)

        active_flavor_mask = 0
        for amp_mask in amp_masks:
            active_flavor_mask |= amp_mask
        if active_flavor_mask == 0:
            active_flavor_mask = (1 << n_flavors) - 1

        wf_index_masks, active_wf_index_masks = self._build_flavor_index_masks(
            wf_masks, n_flavors, nwords_wf)
        amp_index_masks, active_amp_index_masks = self._build_flavor_index_masks(
            amp_masks, n_flavors, nwords_amp)

        model = matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = self._build_flavor_group_lookup(model)
        flav_table_flat = []
        for flavor in runtime_flavors:
            for p in flavor:
                flav_table_flat.append(self._map_flavor_to_group_pos(
                    p, pdg_to_group_pos, max_group_size))

        decl_block = self._format_flavor_mask_decl(
            n_flavors, n_wfs, n_amps, nwords_wf, nwords_amp,
            wf_index_masks, amp_index_masks,
            active_wf_index_masks, active_amp_index_masks, flav_table_flat)
        setup_block = self._format_flavor_mask_setup()

        return (decl_block, setup_block, n_flavors, active_flavor_mask)

    #===========================================================================
    # write_pdf_opendata
    #===========================================================================
    def write_pdf_opendata(self):
        """ modify the pdf opendata file, to allow direct access to cluster node
        repository if configure"""
        
        if not self.opt["cluster_local_path"]:
            changer = {"pdf_systemwide": ""}
        else: 
            to_add = """
            tempname='%(path)s'//Tablefile
            open(IU,file=tempname,status='old',ERR=1)
            return
 1          tempname='%(path)s/Pdfdata/'//Tablefile
            open(IU,file=tempname,status='old',ERR=2)
            return
 2          tempname='%(path)s/lhapdf'//Tablefile
            open(IU,file=tempname,status='old',ERR=3)
            return            
 3          tempname='%(path)s/../lhapdf/pdfsets/'//Tablefile
            open(IU,file=tempname,status='old',ERR=4)
            return              
 4          tempname='%(path)s/../lhapdf/pdfsets/6.1/'//Tablefile
            open(IU,file=tempname,status='old',ERR=5)
            return  
            """ % {"path" : self.opt["cluster_local_path"]}
            
            changer = {"pdf_systemwide": to_add}


        ff = writers.FortranWriter(pjoin(self.dir_path, "Source", "PDF", "opendata.f"))        
        template = open(pjoin(MG5DIR, "madgraph", "iolibs", "template_files", "pdf_opendata.f"),"r").read()
        ff.writelines(template % changer)

        # Do the same for lhapdf set
        if not self.opt["cluster_local_path"]:
            changer = {"cluster_specific_path": ""}
        else:
            to_add="""
         LHAPath='%(path)s/PDFsets'
         Inquire(File=LHAPath, exist=exists)
         if(exists)return        
         LHAPath='%(path)s/../lhapdf/pdfsets/6.1/'
         Inquire(File=LHAPath, exist=exists)
         if(exists)return
         LHAPath='%(path)s/../lhapdf/pdfsets/'
         Inquire(File=LHAPath, exist=exists)
         if(exists)return  
         LHAPath='./PDFsets'            
         """ % {"path" : self.opt["cluster_local_path"]}
            changer = {"cluster_specific_path": to_add}

        # The CVMFS mirror is tried after every local candidate, so that a set
        # copied into lib/PDFsets still wins. Emitting it costs nothing when
        # CVMFS is not mounted (the Inquire simply fails), and the directory
        # may well be mounted on the running node but not on this one, so it is
        # written out without checking that it exists here.
        cvmfs = self.opt.get("cvmfs_lhapdf_path", misc.CVMFS_LHAPDF_PATH)
        if not cvmfs:
            changer["cvmfs_specific_path"] = ""
        else:
            changer["cvmfs_specific_path"] = """
         LHAPath='%(path)s'
         Inquire(File=LHAPath, exist=exists)
         if(exists)return
         LHAPath='./PDFsets'
         """ % {"path": cvmfs}

        # this is for LHAPDF
        ff = writers.FortranWriter(pjoin(self.dir_path, "Source", "PDF", "pdfwrap_lhapdf.f"))        
        #ff = open(pjoin(self.dir_path, "Source", "PDF", "pdfwrap_lhapdf.f"),"w")
        template = open(pjoin(MG5DIR, "madgraph", "iolibs", "template_files", "pdf_wrap_lhapdf.f"),"r").read()
    
        NLO = isinstance(self, madgraph.iolibs.export_fks.ProcessExporterFortranFKS)
        ff.writelines(template % changer, {'LO': not NLO})

        # this is for eMELA
        ff = writers.FortranWriter(pjoin(self.dir_path, "Source", "PDF", "pdfwrap_emela.f"))        
        #ff = open(pjoin(self.dir_path, "Source", "PDF", "pdfwrap_lhapdf.f"),"w")
        template = open(pjoin(MG5DIR, "madgraph", "iolibs", "template_files", "pdf_wrap_emela.f"),"r").read()
        ff.writelines(template % changer)
        
        
        return



    #===========================================================================
    # write_maxparticles_file
    #===========================================================================
    def write_maxparticles_file(self, writer, matrix_elements):
        """Write the maxparticles.inc file for MadEvent"""

        if isinstance(matrix_elements, helas_objects.HelasMultiProcess):
            maxparticles = max([me.get_nexternal_ninitial()[0] for me in \
                              matrix_elements.get('matrix_elements')])
        else:
            maxparticles = max([me.get_nexternal_ninitial()[0] \
                              for me in matrix_elements])

        lines = "integer max_particles\n"
        lines += "parameter(max_particles=%d)" % maxparticles

        # Write the file
        writer.writelines(lines)

        return True

    
    #===========================================================================
    # export the model
    #===========================================================================
    def export_model_files(self, model_path):
        """Configure the files/link of the process according to the model"""

        # Import the model
        for file in os.listdir(model_path):
            if os.path.isfile(pjoin(model_path, file)):
                shutil.copy2(pjoin(model_path, file), \
                                     pjoin(self.dir_path, 'Source', 'MODEL'))

        # add file for EWA 
        template = open(pjoin(MG5DIR,'madgraph/iolibs/template_files/madevent_electroweakFlux.inc')).read()
        fsock = open(pjoin(self.dir_path, 'Source', 'ElectroweakFlux.inc'),'w')
        fsock.write(template % {'MW': 'wmass','MZ':'zmass'})                 
        fsock.close() 
        ln(pjoin(self.dir_path, 'Source', 'ElectroweakFlux.inc'), self.dir_path + '/Source/PDF')


    def make_model_symbolic_link(self):
        """Make the copy/symbolic links"""
        model_path = self.dir_path + '/Source/MODEL/'
        open(pjoin(model_path, 'ldme.inc'), 'w')
        if os.path.exists(pjoin(model_path, 'ident_card.dat')):
            mv(model_path + '/ident_card.dat', self.dir_path + '/Cards')
        if os.path.exists(pjoin(model_path, 'particles.dat')):
            ln(model_path + '/particles.dat', self.dir_path + '/SubProcesses')
            ln(model_path + '/interactions.dat', self.dir_path + '/SubProcesses')
        cp(model_path + '/param_card.dat', self.dir_path + '/Cards')
        mv(model_path + '/param_card.dat', self.dir_path + '/Cards/param_card_default.dat')
        ln(model_path + '/coupl.inc', self.dir_path + '/Source')
        ln(model_path + '/coupl.inc', self.dir_path + '/SubProcesses')
        ln(model_path + 'ldme.inc', self.dir_path + '/Source')
        ln(model_path + '/coupl.f90', self.dir_path + '/Source')
        ln(model_path + '/coupl.f90', self.dir_path + '/SubProcesses')
        self.make_source_links()
        
    def make_source_links(self):
        """ Create the links from the files in sources """

        ln(self.dir_path + '/Source/run.inc', self.dir_path + '/SubProcesses', log=False)
        ln(self.dir_path + '/Source/maxparticles.inc', self.dir_path + '/SubProcesses', log=False)
        ln(self.dir_path + '/Source/run_config.inc', self.dir_path + '/SubProcesses', log=False)
        ln(self.dir_path + '/Source/lhe_event_infos.inc', self.dir_path + '/SubProcesses', log=False)
        

    #===========================================================================
    # export the helas routine
    #===========================================================================
    def export_helas(self, helas_path):
        """Configure the files/link of the process according to the model"""

        # Import helas routine
        for filename in os.listdir(helas_path):
            filepos = pjoin(helas_path, filename)
            if os.path.isfile(filepos):
                if filepos.endswith('Makefile.template'):
                    cp(filepos, self.dir_path + '/Source/DHELAS/Makefile')
                elif filepos.endswith('Makefile'):
                    pass
                else:
                    cp(filepos, self.dir_path + '/Source/DHELAS')
    # following lines do the same but without symbolic link
    # 
    #def export_helas(mgme_dir, dir_path):
    #
    #        # Copy the HELAS directory
    #        helas_dir = pjoin(mgme_dir, 'HELAS')
    #        for filename in os.listdir(helas_dir): 
    #            if os.path.isfile(pjoin(helas_dir, filename)):
    #                shutil.copy2(pjoin(helas_dir, filename),
    #                            pjoin(dir_path, 'Source', 'DHELAS'))
    #        shutil.move(pjoin(dir_path, 'Source', 'DHELAS', 'Makefile.template'),
    #                    pjoin(dir_path, 'Source', 'DHELAS', 'Makefile'))
    #  

    #===========================================================================
    # generate_subprocess_directory
    #===========================================================================
    def generate_subprocess_directory(self, matrix_element,
                                         fortran_model,
                                         me_number, **opt):
        """Routine to generate a subprocess directory (for inheritance)"""

        pass

    #===========================================================================
    # get_source_libraries_list
    #===========================================================================
    def get_source_libraries_list(self):
        """ Returns the list of libraries to be compiling when compiling the
        SOURCE directory. It is different for loop_induced processes and 
        also depends on the value of the 'output_dependencies' option"""
        
        return ['$(LIBDIR)libmodel.$(libext)',
                '$(LIBDIR)libdhelas.$(libext)',
                '$(LIBDIR)libpdf.$(libext)',
                '$(LIBDIR)libgammaUPC.$(libext)',
                '$(LIBDIR)libcernlib.$(libext)',
                '$(LIBDIR)libbias.$(libext)']

    #===========================================================================
    # write_source_makefile
    #===========================================================================
    def write_source_makefile(self, writer, model=None):
        """Write the nexternal.inc file for MG4"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_makefile_source')
        set_of_lib = ' '.join(self.get_source_libraries_list()+['$(LIBRARIES)'])
        if self.opt['model'] == 'mssm' or self.opt['model'].startswith('mssm-'):
            model_line='''$(LIBDIR)libmodel.$(libext): MODEL param_card.inc vector.inc\n\tcd MODEL && make
MODEL/MG5_param.dat: ../Cards/param_card.dat\n\t../bin/madevent --allow-stdin treatcards param
param_card.inc: MODEL/MG5_param.dat\n\t../bin/madevent --allow-stdin treatcards param\n'''
        else:
            model_line='''$(LIBDIR)libmodel.$(libext): MODEL param_card.inc vector.inc\n\tcd MODEL && make
param_card.inc: ../Cards/param_card.dat\n\t../bin/madevent --allow-stdin treatcards param\n'''
        
        dual_libs, dhelas_dual = self.helas_library_rules()

        replace_dict= {'libraries': set_of_lib, 
                       'model':model_line,
                       'additional_dsample': '',
                       'additional_dependencies':'',
                       'additional_clean':'',
                       'running': '',
                       'dual_libs': dual_libs,
                       'dhelas_dual': dhelas_dual}

        if self.opt['running']:
            replace_dict['running'] ="  $(LIBDIR)librunning.$(libext): RUNNING\n\tcd RUNNING; make"
            replace_dict['libraries'] += " $(LIBDIR)librunning.$(libext) "
        
        if writer:
            text = open(path).read() % replace_dict
            writer.write(text)
            
        return replace_dict

    #===========================================================================
    # write_nexternal_madspin
    #===========================================================================
    def write_nexternal_madspin(self, writer, nexternal, ninitial):
        """Write the nexternal_prod.inc file for madspin"""

        replace_dict = {'flavor_mask_decl':'',
                        'flavor_mask_setup':''}

        replace_dict['nexternal'] = nexternal
        replace_dict['ninitial'] = ninitial

        file = """ \
          integer    nexternal_prod
          parameter (nexternal_prod=%(nexternal)d)
          integer    nincoming_prod
          parameter (nincoming_prod=%(ninitial)d)""" % replace_dict

        # Write the file
        if writer:
            writer.writelines(file)
            return True
        else:
            return replace_dict

    #===========================================================================
    # write_helamp_madspin
    #===========================================================================
    def write_helamp_madspin(self, writer, ncomb):
        """Write the helamp.inc file for madspin"""

        replace_dict = {}

        replace_dict['ncomb'] = ncomb

        file = """ \
          integer    ncomb1
          parameter (ncomb1=%(ncomb)d)
          double precision helamp(ncomb1)    
          common /to_helamp/helamp """ % replace_dict

        # Write the file
        if writer:
            writer.writelines(file)
            return True
        else:
            return replace_dict



    #===========================================================================
    # write_nexternal_file
    #===========================================================================
    def write_nexternal_file(self, writer, nexternal, ninitial):
        """Write the nexternal.inc file for MG4"""

        replace_dict = {}

        replace_dict['nexternal'] = nexternal
        replace_dict['ninitial'] = ninitial

        file = """ \
          integer    nexternal
          parameter (nexternal=%(nexternal)d)
          integer    nincoming
          parameter (nincoming=%(ninitial)d)""" % replace_dict

        # Write the file
        if writer:
            writer.writelines(file)
            return True
        else:
            return replace_dict

    #===========================================================================
    # write_pmass_file
    #===========================================================================
    def write_pmass_file(self, writer, matrix_element):
        """Write the pmass.inc file for MG4"""

        model = matrix_element.get('processes')[0].get('model')
        
        lines = []
        onium = -1
        onium_mass = 0
        counter = 0
        for wf in matrix_element.get_external_wavefunctions():
            mass = model.get('particle_dict')[wf.get('pdg_code')].get('mass')
            if wf.get('onium'):
                if onium == -1:
                    onium = wf.get('onium').get('index')
                    mass = "mdl_M%i"%abs(wf.get('onium').get('id'))
                elif onium == wf.get('onium').get('index'):
                    onium = -1
                    counter += 1
                    continue
                # if onium == -1:
                #     onium = wf.get('onium').get('index')
                #     if mass.lower() != "zero":
                #         onium_mass = "abs(%s)" % mass
                #     else:
                #         onium_mass = mass
                #     counter += 1
                #     continue
                # elif onium == wf.get('onium').get('index'):
                #     onium = -1
                #     if mass.lower() != "zero":
                #         mass = "abs(%s)" % mass
                #     if onium_mass.lower() != "zero":
                #         if mass.lower() != "zero":
                #             mass = onium_mass+"+"+mass
                #         else:
                #             mass = onium_mass
                else:
                    raise MadGraph5Error("The file 'pmass.inc' cannot be produced.")
            elif mass.lower() != "zero":
                mass = "abs(%s)" % mass

            lines.append("pmass(%d)=%s" % \
                         (wf.get('number_external')-counter, mass))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_onia_file
    #===========================================================================
    def write_onia_file(self, writer, matrix_element):
        """Write the onia.inc file for MG4"""

        model = matrix_element.get('processes')[0].get('model')

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nonia = matrix_element.get_nonia()
        npwave = matrix_element.get_npwave()
        der_order = matrix_element.get_highest_derivate_order()

        lines = []
        lines.append("INTEGER    NONIA")
        if npwave: 
            lines.append("INTEGER    NPWAVE")
            lines.append("INTEGER    DER_ORDER")
        lines.append("PARAMETER (NONIA=%d)"%nonia)
        if npwave: 
            lines.append("PARAMETER (NPWAVE=%d)"%npwave)
            lines.append("PARAMETER (DER_ORDER=%d)"%der_order)

        # Get mapping between production of bound states and open production mode
        mapping = []
        pairs = []
        n = []
        s = []
        l = []
        j = []
        c = []
        onia = [0]*nonia
        onium = -1
        onium_mass = 0
        counter = 0
        for wf in matrix_element.get_external_wavefunctions():
            mass = model.get('particle_dict')[wf.get('pdg_code')].get('mass')
            if wf.get('onium'):
                if onium == -1:
                    onium = wf.get('onium').get('index')
                    mapping.append(wf.get('number_external')-counter)
                    if wf.get('is_part'):
                        pairs.append(wf.get('onium').get('index')+1)
                    else:
                        pairs.append(-(wf.get('onium').get('index')+1))
                    n.append(wf.get('onium').get('N'))
                    s.append(wf.get('onium').get('S'))
                    l.append(wf.get('onium').get('L'))
                    j.append(wf.get('onium').get('J'))
                    c.append(wf.get('onium').get('C'))
                    onia[onium] = wf.get('number')-counter
                    counter += 1
                    continue
                elif onium == wf.get('onium').get('index'):
                    onium = -1
                    if wf.get('is_part'):
                        pairs.append(wf.get('onium').get('index')+1)
                    else:
                        pairs.append(-(wf.get('onium').get('index')+1))
                else:
                    raise MadGraph5Error("The file 'onia.inc' cannot be produced.")
            else:
                pairs.append(0)
            mapping.append(wf.get('number_external')-counter)

        lines.append("\nINTEGER MAPPING(%i)"%(nexternal+nonia))
        lines.append("INTEGER PAIRS(%i)"%(nexternal+nonia))
        lines.append("DATA (MAPPING(i),i=1,%d)/%s/" % \
                         (nexternal+nonia,",".join(str(x) for x in mapping)))
        lines.append("DATA (PAIRS(i),i=1,%d)/%s/" % \
                         (nexternal+nonia,",".join(str(x) for x in pairs)))

        lines.append("\nINTEGER ONIA(NONIA), N_ONIA(NONIA), S_ONIA(NONIA), L_ONIA(NONIA), J_ONIA(NONIA), C_ONIA(NONIA)")
        lines.append("DATA (ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in onia)))
        lines.append("DATA (N_ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in n)))
        lines.append("DATA (S_ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in s)))
        lines.append("DATA (L_ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in l)))
        lines.append("DATA (J_ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in j)))
        lines.append("DATA (C_ONIA(i),i=1,%d)/%s/" % \
                         (nonia,",".join(str(x) for x in c)))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_dual_opts_file
    #===========================================================================
    def write_dual_opts_file(self, writer, matrix_element):
        """Write the dual_opts.inc file for MG4"""
        
        model = matrix_element.get('processes')[0].get('model')

        # auxiliary functions
        def falling_factorial_int(n, k):
            if k > n and n > 0:
                return 0
            else:
                prod = 1
                for i in range(0, k):
                    prod *= (n - i)
                return prod
            
        def falling_factorial_real(n, k):
            prod = 1
            for i in range(0, k):
                prod *= (n - float(i))
            return prod

        def stirling_second_kind(n, k):
            S_table = [[0]*(k+1) for _ in range(n+1)]
            
            for i in range(n+1):
                for j in range(k+1):
                    if j == 0 or j > i:
                        S_table[i][j] = 0
                    elif j == 1 or j == i:
                        S_table[i][j] = 1
                    else:
                        S_table[i][j] = j*S_table[i-1][j] + S_table[i-1][j-1]
            
            return S_table[n][k]

        def get_indep_partitions(n):
            def get_subpartitions(n, max_part):
                if n == 0: return [[]]
                result = []
                for k in range(min(max_part, n), 0, -1): 
                    for rest in get_subpartitions(n - k, k - 1):
                        if all((k & r) == 0 for r in rest):
                            result.append([k] + rest)
                return result
            
            parts = get_subpartitions(n, n)
            parts = [sorted(p) for p in parts]
            return sorted(parts, key=lambda x: (len(x), x))


        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nonia = matrix_element.get_nonia()
        npwave = matrix_element.get_npwave()
        der_order = matrix_element.get_highest_derivate_order()
        
        # These lists collect the hardcoded values used in the dual module
        nd_list = []                                        # Number of derivatives of the dual number i-th component
        bn_list = []                                        # bell numbers associated with a group of order nd
        sn_list = [[] for _ in range(npwave)]               # Stirling numbers that decomposed the dual number i-th component
                                                            # Note that: b(n) = sum_m s_n(m)
        split_part_list = [[] for _ in range(2**npwave-1)]  # Independent partitions of the dual number i-th component
        ffi_list = [[] for _ in range(9)]                   # falling factorials used for integer powers -4<n<4
        ffr_list = [[] for _ in range(4)]                   # falling factorials used for real powers |n| = 0.5, 1.5

        for k in range(1, 2**npwave):
            nd_list.append(bin(k).count('1'))
        

        for k in range(1,npwave+1):
            T = [[0 for _ in range(k+1)] for _ in range(k+1)]
            T[0][0] = 1
            for i in range(1,k+1):
                T[i][0] = T[i-1][i-1]
                for j in range(1,k+1):
                    T[i][j] = T[i-1][j-1] + T[i][j-1]

            bn_list.append(T[k][0])

        for k in range(1,npwave+1):
            for j in range(1,npwave+1):
                sn_list[k-1].append(stirling_second_kind(k,j))

        for k in range(2**npwave-1):
            split_part_list[k] = get_indep_partitions(k+1)


        for k in range(1,npwave+1):
            for j in range(len(ffi_list)):
                ffi_list[j].append(falling_factorial_int(-4+j,k))


        for k in range(1,npwave+1):
            for j in range(len(ffr_list)):
                ffr_list[j].append(falling_factorial_real(-1.5+j,k))

        # building document lines
        lines = []
        lines.append("INTEGER    NONIA")
        lines.append("INTEGER    NPWAVE")
        lines.append("INTEGER    DER_ORDER")
        lines.append("PARAMETER (NONIA=%d)"%nonia)
        lines.append("PARAMETER (NPWAVE=%d)"%npwave)
        lines.append("PARAMETER (DER_ORDER=%d)"%der_order)

        nd_max_str = ",".join(str(int(i)) for i in nd_list)
        bn_array_str = ",".join(str(int(i)) for i in bn_list)
        lines.append(f"INTEGER, PARAMETER :: ND_MAX({len(nd_list)}) = (/{nd_max_str}/)")
        lines.append(f"INTEGER, PARAMETER :: BN_ARRAY({len(bn_list)}) = (/{bn_array_str}/)")
        lines.append(f"INTEGER :: SN_ARRAY(NPWAVE,NPWAVE)")
        lines.append(f"INTEGER :: SPLIT(1:2**NPWAVE-1,{max(bn_list)},NPWAVE)")
        lines.append(f"INTEGER :: FALLFACT_INT(-4:6,NPWAVE)")
        lines.append(f"REAL*8 :: FALLFACT_REAL(-1:2,NPWAVE)")

        lines.append("")
        lines.append("INTEGER    SN, FF")
        for i in range(1,npwave+1):
            sn_array_str = ",".join(str(int(j)) for j in sn_list[i-1])
            lines.append(f"DATA (SN_ARRAY({i}, SN), SN = 1, {npwave}) /{sn_array_str}/")

        for i in range(2**npwave-1):
            bn = 0
            for j in range(len(split_part_list[i])):
                bn+=1
                split_str = ",".join(str(int(n)) for n in split_part_list[i][j])
                lines.append(f"DATA (SPLIT({i+1}, {bn}, SN), SN = 1, {len(split_part_list[i][j])}) /{split_str}/")


        lines.append("")
        for i in range(len(ffi_list)):
            fallfac_str = ",".join(str(int(j)) for j in ffi_list[i])
            lines.append(f"DATA (FALLFACT_INT({-4+i}, FF), FF = 1, {npwave}) /{fallfac_str}/")

        for i in range(len(ffr_list)):
            if i == 0:
                fallfac_str = ",".join(str(j) for j in ffr_list[i])
                lines.append(f"DATA (FALLFACT_REAL({-1+i}, FF), FF = 1, {npwave}) /{fallfac_str}/!POW = {-1.5+i}")
            else:
                fallfac_str = ",".join(str(j) for j in ffr_list[i])
                lines.append(f"DATA (FALLFACT_REAL({-1+i}, FF), FF = 1, {npwave}) /{fallfac_str}/\t!POW = {-1.5+i}")

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_pmassonia_file
    #===========================================================================
    def write_pmassonia_file(self, writer, matrix_element):
        """Write the onia.inc file for MG4"""

        model = matrix_element.get('processes')[0].get('model')

        lines = []
        for wf in matrix_element.get_external_wavefunctions():
            mass = model.get('particle_dict')[wf.get('pdg_code')].get('mass')
            if mass.lower() != "zero":
                mass = "abs(%s)" % mass

            lines.append("pmass_onia(%d)=%s" % \
                         (wf.get('number_external'), mass))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_ngraphs_file
    #===========================================================================
    def write_ngraphs_file(self, writer, nconfigs):
        """Write the ngraphs.inc file for MG4. Needs input from
        write_configs_file."""

        file = "       integer    n_max_cg\n"
        file = file + "parameter (n_max_cg=%d)" % nconfigs

        # Write the file
        writer.writelines(file)

        return True

    #===========================================================================
    # write_leshouche_file
    #===========================================================================
    def write_leshouche_file(self, writer, matrix_element):
        """Write the leshouche.inc file for MG4"""

        # Write the file
        writer.writelines(self.get_leshouche_lines(matrix_element, 0))

        return True

    #===========================================================================
    # get_leshouche_lines
    #===========================================================================
    def get_leshouche_lines(self, matrix_element, numproc, drop_icolup=False):
        """Write the leshouche.inc file for MG4

        With *drop_icolup* the ICOLUP table is omitted for any ME whose colour
        flows have a canonical code: the consumer (addmothers) rebuilds the tags
        from colorflow.inc instead, so the table would be dead weight. It is
        still written for an ME without a usable code, which is what addmothers
        falls back to. Only the madevent exporters set this -- MadWeight ships
        no addmothers.f and keeps reading ICOLUP."""

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        if drop_icolup and self._color_code_tables(matrix_element):
            drop_icolup = True
        else:
            drop_icolup = False

        lines = []
        real_iproc = -1
        # Both sources of flavor multiplicity (several processes mapped onto one
        # matrix element, and merged legs within a process) are enumerated by
        # HelasMatrixElement.get_flavor_pdg_combinations, shared with the mg7
        # exporter so the two backends cannot drift apart (per process of
        # get_flavor_row_processes).
        processes = matrix_element.get_flavor_row_processes()
        for iproc, (pdg_lists, has_merged_particles) in enumerate(
                matrix_element.get_flavor_pdg_combinations(self.model)):
            proc = processes[iproc]
            legs = proc.get_legs_with_decays()
            real_iproc += 1
            if any(l.get('onium') for l in legs):
                # the two constituents of a bound state are one LHE particle
                idup = []
                onium = False
                for l in legs:
                    if l.get('onium'):
                        if not onium:
                            onium = True
                            idup.append(str(l.get('onium').get('id')))
                        else:
                            onium = False
                    else:
                        idup.append(str(l.get('id')))
                lines.append("DATA (IDUP(i,%d,%d),i=1,%d)/%s/" % \
                         (real_iproc + 1, numproc+1, nexternal, ",".join(idup)))
            elif has_merged_particles:
                for ids in pdg_lists:
                    lines.append("DATA (IDUP(i,%d,%d),i=1,%d)/%s/" % \
                         (real_iproc + 1, numproc+1, nexternal,
                          ",".join([str(id) for id in ids])))
                    real_iproc += 1
            else:
                lines.append("DATA (IDUP(i,%d,%d),i=1,%d)/%s/" % \
                         (real_iproc + 1, numproc+1, nexternal,
                          ",".join([str(id) for id in pdg_lists[0]])))

            if iproc == 0 and numproc == 0:
                for i in [1, 2]:
                    lines.append("DATA (MOTHUP(%d,i),i=1,%2r)/%s/" % \
                             (i, nexternal,
                              ",".join([ "%3r" % 0 ] * ninitial + \
                                       [ "%3r" % i ] * (nexternal - ninitial))))

            # Here goes the color connections corresponding to the JAMPs
            # Only one output, for the first subproc!
            if iproc == 0 and not drop_icolup:
                # If no color basis, just output trivial color flow
                if not matrix_element.get('color_basis'):
                    for i in [1, 2]:
                        lines.append("DATA (ICOLUP(%d,i,1,%d),i=1,%2r)/%s/" % \
                                 (i, numproc+1,nexternal,
                                  ",".join([ "%3r" % 0 ] * nexternal)))

                else:
                    # First build a color representation dictionary
                    repr_dict = {}
                    onium = False
                    for l in legs:
                        if l.get('onium'):
                            if not onium:
                                onium = True
                                repr_dict[l.get('number')] = \
                                    l.get('onium').get('C')\
                                    * (-1)**(1+l.get('state'))
                            else:
                                onium = False
                                continue
                        else:
                            repr_dict[l.get('number')] = \
                                proc.get('model').get_particle(l.get('id')).get_color()\
                                * (-1)**(1+l.get('state'))

                    # Get the list of color flows
                    color_flow_list = \
                        matrix_element.get('color_basis').get_flow_basis().\
                                  color_flow_decomposition(repr_dict, ninitial)
                    # And output them properly
                    for cf_i, color_flow_dict in enumerate(color_flow_list):
                        for i in [0, 1]:
                            color_flow = []
                            onium = False
                            for l in legs:
                                if l.get('onium'):
                                    if not onium:
                                        onium = True
                                        color_flow.append("%3r" % color_flow_dict[l.get('number')][i])
                                    else:
                                        onium = False
                                        continue
                                else:
                                    color_flow.append("%3r" % color_flow_dict[l.get('number')][i])
                            lines.append("DATA (ICOLUP(%d,i,%d,%d),i=1,%2r)/%s/" % \
                                 (i + 1, cf_i + 1, numproc+1, nexternal,
                                  ",".join(color_flow)))

        return lines




    #===========================================================================
    # write_maxamps_file
    #===========================================================================
    def write_maxamps_file(self, writer, maxamps, maxflows, max_flav_per_proc,
                           maxproc,maxsproc):
        """Write the maxamps.inc file for MG4."""

        file = "       integer    maxamps, maxflow, maxproc, maxsproc, maxflavperproc\n"
        file = file + "parameter (maxamps=%d, maxflow=%d)\n" % \
               (maxamps, maxflows)
        file = file + "parameter (maxproc=%d, maxsproc=%d)\n" % \
               (maxproc, maxsproc)
        file += "parameter (maxflavperproc=%d)" % max_flav_per_proc

        # Write the file
        writer.writelines(file)

        return True



        raise Exception("This function is deprecated. maxamps.inc is no longer used in MadGraph7.")
        file = "       integer    maxamps, maxflow, maxproc, maxsproc\n"
        file = file + "parameter (maxamps=%d, maxflow=%d)\n" % \
               (maxamps, maxflows)
        file = file + "parameter (maxproc=%d, maxsproc=%d)" % \
               (maxproc, maxsproc)

        # Write the file
        writer.writelines(file)

        return True


    #===========================================================================
    # Routines to output UFO models in MG4 format
    #===========================================================================

    def convert_model(self, model, wanted_lorentz = [],
                             wanted_couplings = [],
                             npwave = 0, **opts):
        """ Create a full valid MG4 model from a MG5 model (coming from UFO)

        Every exporter takes **opts so that an option meant for one of them
        (npwave here) can be passed by keyword to all of them and silently
        ignored by those that do not care about it."""

        # Make sure aloha is in quadruple precision if needed
        old_aloha_mp=aloha.mp_precision
        aloha.mp_precision=self.opt['mp']
        self.model = model
        # create the MODEL
        write_dir=pjoin(self.dir_path, 'Source', 'MODEL')
        self.opt['exporter'] = self.__class__
        if 'vector_size' in self.opt:
            self.opt['output_options']['vector_size'] = self.opt['vector_size']
        if 'vector_size' not in self.opt['output_options']:
            self.opt['output_options']['vector_size'] = self.default_vector_size

        model_opts = self.opt + self.proc_characteristic
        model_opts['onia'] = getattr(self, 'has_boundstates', False)
        model_opts['boundstates'] = getattr(self, 'boundstates', [])
        model_builder = UFO_model_to_mg4(model, write_dir, model_opts)
        model_builder.build(wanted_couplings)

        self.write_aloha_library(model, wanted_lorentz, npwave=npwave)

        # Make final link in the Process
        self.make_model_symbolic_link()
    
        # Re-establish original aloha mode
        aloha.mp_precision=old_aloha_mp
    

    def write_aloha_library(self, model, wanted_lorentz, npwave=0, gauge=''):
        """The ALOHA routines of the matrix elements and their helper file:
        Source/DHELAS, Source/DHELAS<n> for P-wave onia, and for the other
        gauge of an output that mixes gauges Source/DHELAS_<GAUGE> (called
        under its aloha.gauge_scope, see gauge_libraries)."""

        old_aloha_mp = aloha.mp_precision
        aloha.mp_precision = self.opt['mp']

        # Backup the loop and dual modes, because they can be changed in what follows.
        old_loop_mode = aloha.loop_mode
        old_dual_mode = aloha.dual_mode

        # Create the aloha model or use the existing one (for loop exporters
        # this is useful as the aloha model will be used again in the 
        # LoopHelasMatrixElements generated). We do not save the model generated
        # here if it didn't exist already because it would be a waste of
        # memory for tree level applications since aloha is only needed at the
        # time of creating the aloha fortran subroutines.
        if hasattr(self, 'aloha_model') and not gauge:
            aloha_model = self.aloha_model
        else:
            try:
                with misc.MuteLogger(['madgraph.models'], [60]):
                    aloha_model = create_aloha.AbstractALOHAModel(os.path.basename(model.get('modelpath')))
            except (ImportError, UFOError):
                aloha_model = create_aloha.AbstractALOHAModel(model.get('modelpath'))
        aloha_model.add_Lorentz_object(model.get('lorentz'))

        # Compute the subroutines
        if wanted_lorentz:
            aloha_model.compute_subset(wanted_lorentz)
        else:
            aloha_model.compute_all(save=False)

        # Write them out
        write_dir=pjoin(self.dir_path, 'Source', 'DHELAS')
        if npwave > 0:
            write_dir=pjoin(self.dir_path, 'Source', 'DHELAS%i'%npwave)
        elif gauge:
            write_dir=pjoin(self.dir_path, 'Source',
                            'DHELAS' + self.gauge_libraries[gauge][0])
            if not os.path.isdir(write_dir):
                os.mkdir(write_dir)
        options= {}
        options['vector.inc'] = True if self.opt['export_format']=='madevent' else False
        aloha_model.write(write_dir, 'Fortran', options=options)

        # Revert the original aloha loop and dual modes
        aloha.loop_mode = old_loop_mode
        aloha.dual_mode = old_dual_mode

        #copy Helas Template
        cp(MG5DIR + '/aloha/template_files/Makefile_F', write_dir+'/makefile')
        if gauge:
            # the library of the other gauge: libdhelas_fd for DHELAS_FD
            with open(write_dir+'/makefile') as f:
                text = f.read()
            with open(write_dir+'/makefile', 'w') as f:
                f.write(text.replace('libdhelas', 'libdhelas' +
                                     self.gauge_libraries[gauge][1]))
        if any([any([tag.startswith('L') for tag in d[1]]) for d in wanted_lorentz]):
            cp(MG5DIR + '/aloha/template_files/aloha_functions_loop.f',
                                                 write_dir+'/aloha_functions.f')
            aloha_model.loop_mode = False
        elif npwave>0:
            cp(MG5DIR + '/aloha/template_files/Makefile_F_dual', write_dir+'/makefile')
            content = []
            with open(write_dir+'/makefile', 'r') as f:
                for line in f.readlines():
                    content.append(line.replace('__npwave__',str(npwave)))
            with open(write_dir+'/makefile', 'w') as f:
                for line in content:
                    f.write(line)
            cp(MG5DIR + '/aloha/template_files/aloha_functions_dual.f',
                                                 write_dir+'/aloha_functions.f')
            cp(MG5DIR + '/aloha/template_files/dual_variables.f',
                                                 write_dir+'/dual_variables.f')
            aloha_model.dual_mode = True
        else:
            if aloha.unitary_gauge !=3:
                cp(MG5DIR + '/aloha/template_files/aloha_functions.f',
                                                 write_dir+'/aloha_functions.f')
            else:
                cp(MG5DIR + '/aloha/template_files/aloha_functions_fd.f',
                                                 write_dir+'/aloha_functions.f')

        # For models with tensor (spin-2) or Rarita-Schwinger (spin-3/2)
        # particles, ALOHA generates routines whose tensor parameter is
        # TYPE(ALOHA2D) (W(16)), but the caller's wavefunction array
        # stores all slots as TYPE(ALOHA). Make TYPE(ALOHA) share the
        # TYPE(ALOHA2D) memory layout *only in this model's DHELAS copy*
        # so the tensor routine no longer overruns its slot. Models
        # without tensors keep the compact TYPE(ALOHA) %W(4) layout.
        if model and any(p.get('spin') in [4, 5]
                         for p in model.get('particles') if p):
            self._widen_aloha_type(pjoin(write_dir, 'aloha_functions.f'))

        create_aloha.write_aloha_file_inc(write_dir, '.f', '.o')
        aloha.mp_precision = old_aloha_mp

    # The HELAS libraries of the other gauges of an output that mixes gauges,
    # by gauge: (directory suffix, library suffix), DHELAS_FD/libdhelas_fd for
    # 'FD'.  Set by the interface with the writer of each gauge.
    gauge_libraries = {}
    gauge_writers = {}

    @staticmethod
    def gauge_of(matrix_element):
        """The gauge of a matrix element (or subprocess group) in an output
        that mixes gauges, '' for the gauge of the session."""

        if isinstance(matrix_element, group_subprocs.SubProcessGroup):
            matrix_element = matrix_element.get('matrix_elements')[0]
        return matrix_element.get('processes')[0].get_gauge()

    def helas_suffixes(self, matrix_element):
        """(directory, library) suffix of the HELAS library a P directory
        links: ('', '') for Source/DHELAS, (n, n) for P-wave onia,
        ('_FD', '_fd') for the FD processes of an output in two gauges."""

        npwave = matrix_element.get_npwave()
        if npwave > 0:
            return '%i' % npwave, '%i' % npwave
        return self.gauge_libraries.get(self.gauge_of(matrix_element), ('', ''))

    def record_gauge_of_dir(self, matrix_element, dirpath):
        """Note a P directory written in another gauge than the session one,
        for proc_characteristics' gauge_of_dirs."""

        gauge = self.gauge_of(matrix_element)
        if gauge in self.gauge_libraries:
            if not hasattr(self, 'gauge_of_dirs'):
                self.gauge_of_dirs = []
            self.gauge_of_dirs.append('%s=%s' % (
                os.path.basename(os.path.normpath(dirpath)), gauge))

    def helas_library_rules(self):
        """(dual_libs, dhelas_dual) of the Source makefile: the libraries
        besides libdhelas, P-wave onia and the other gauges."""

        dual_libs = ''
        dhelas_dual = ''
        libraries = ['%i' % n for n in getattr(aloha, 'npwave', [0]) if n > 0]
        libraries = [(n, n) for n in libraries] + \
                    sorted(self.gauge_libraries.values())
        for directory, library in libraries:
            dual_libs += ' $(LIBDIR)libdhelas%s.$(libext)' % library
            dhelas_dual += '\n$(LIBDIR)libdhelas%s.$(libext): DHELAS%s\n' % \
                                                          (library, directory)
            dhelas_dual += '\tcd DHELAS%s; make; cd ..' % directory
        return dual_libs, dhelas_dual

    def export_processes_in_gauge(self, matrix_element, writer):
        """(writer, scope) of a matrix element or group: the writer of its
        gauge, and a context that writes it in that gauge (aloha.gauge_scope)
        with the model of that gauge as self.model (its interaction ids)."""

        gauge = self.gauge_of(matrix_element)
        if gauge not in self.gauge_writers:
            return writer, aloha.gauge_scope('')
        writer = self.gauge_writers[gauge]
        scope = contextlib.ExitStack()
        scope.enter_context(aloha.gauge_scope(gauge))
        scope.enter_context(misc.TMP_variable(self, 'model', writer.get('model')))
        return writer, scope

    @staticmethod
    def _widen_aloha_type(aloha_file):
        """Extend TYPE(ALOHA) %W to 16 complex (matching TYPE(ALOHA2D))
        so a uniform TYPE(ALOHA) wavefunction array can safely hold
        tensor wavefunctions written by TXXXXX/VVT2_*. Only used for
        models that contain spin-2 or spin-3/2 particles.

        Operates in place on the just-copied aloha_functions.f, so the
        rest of the install (and other models) keep the compact %W(4)
        layout for free."""
        import re
        with open(aloha_file) as fh:
            text = fh.read()
        # Patch the TYPE ALOHA block (and its MP_ALOHA mirror) to use
        # the same %W size as the TYPE ALOHA2D block. Touch only the
        # %W declaration; leave %P / %flv_index alone.
        def _bump(match):
            block = match.group(0)
            block = re.sub(r'double complex\s*::\s*W\(\d+\)',
                           'double complex::W(16)', block)
            block = re.sub(r'complex\*32\s*::\s*W\(\d+\)',
                           'complex*32 :: W(16)', block)
            return block
        text = re.sub(
            r'TYPE\s+ALOHA\s*\n.*?END\s+TYPE\s+ALOHA\s*\n',
            _bump, text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(
            r'TYPE\s+MP_ALOHA\s*\n.*?END\s+TYPE\s+MP_ALOHA\s*\n',
            _bump, text, flags=re.IGNORECASE | re.DOTALL)
        with open(aloha_file, 'w') as fh:
            fh.write(text)

    #===========================================================================
    # Helper functions
    #===========================================================================
    def modify_grouping(self, matrix_element):
        """allow to modify the grouping (if grouping is in place)
            return two value:
            - True/False if the matrix_element was modified
            - the new(or old) matrix element"""

        return False, matrix_element
        
    #===========================================================================
    # Helper functions
    #===========================================================================
    def get_mg5_info_lines(self):
        """Return info lines for MG5, suitable to place at beginning of
        Fortran files"""

        info = misc.get_pkg_info()
        info_lines = ""
        if info and 'version' in info and  'date' in info:
            info_lines = "#  Generated by MadGraph7 v. %s, %s\n" % \
                         (info['version'], info['date'])
            info_lines = info_lines + \
                         "#  By the MadGraph7 Development Team\n" + \
                         "#  Visit launchpad.net/madgraph5 and amcatnlo.web.cern.ch"
        else:
            info_lines = "#  Generated by MadGraph7\n" + \
                         "#  By the MadGraph7 Development Team\n" + \
                         "#  Visit launchpad.net/madgraph5 and amcatnlo.web.cern.ch"        

        return info_lines

    def get_process_info_lines(self, matrix_element):
        """Return info lines describing the processes for this matrix element"""

        return"\n".join([ "C " + process.nice_string().replace('\n', '\nC * ') \
                         for process in matrix_element.get('processes')])


    def get_helicity_lines(self, matrix_element,array_name='NHEL', add_nb_comb=False):
        """Return the Helicity matrix definition lines for this matrix element"""

        #misc.sprint(matrix_element.get_external_nhel())

        helicity_line_list = []
        i = 0            
        if add_nb_comb:
            spins = matrix_element.get_spin_state()
            spins.insert(0, len(spins))
            helicity_line_list.append(\
                ("DATA ("+array_name+"(I,0),I=1,%d) /" + \
                 ",".join(['%2r'] * (len(spins)-1)) + "/") % tuple(spins))
            
        for helicities in matrix_element.get_helicity_matrix():
            i = i + 1
            int_list = [i, len(helicities)]
            int_list.extend(helicities)
            helicity_line_list.append(\
                ("DATA ("+array_name+"(I,%4r),I=1,%d) /" + \
                 ",".join(['%2r'] * len(helicities)) + "/") % tuple(int_list))

        return "\n".join(helicity_line_list)

    @staticmethod
    def _fortran_data_stmt(name, values, per_line=10):
        """Emit a fixed-form 'DATA name /v1,v2,.../' statement with
        continuation lines (column-6 '&') so long value lists stay within the
        Fortran line-length limit. name may contain an implied-DO, e.g.
        '(STATES(I,1),I=1,3)'."""
        strs = ["%d" % v for v in values]
        if len(strs) <= per_line:
            return "      DATA %s /%s/" % (name, ",".join(strs))
        lines = ["      DATA %s /" % name]
        for i in range(0, len(strs), per_line):
            seg = strs[i:i + per_line]
            tail = "," if i + per_line < len(strs) else "/"
            lines.append("     & %s%s" % (",".join(seg), tail))
        return "\n".join(lines)

    def _helstate_data(self, matrix_element):
        """Return the Fortran DATA blocks for the canonical helicity
        encoder/decoder that replaces the explicit NHEL config table.

        A helicity configuration is encoded as a single mixed-radix integer
        (the 'canonical code') over the per-leg helicity states, with the last
        external leg as the least-significant digit -- matching the
        itertools.product ordering used by get_helicity_matrix(). The per-leg
        states are the very lists get_helicity_matrix() runs over, a
        polarization restriction ({0}/{T}/{L}...) included, so the code of the
        i-th row is exactly i for EVERY process and HELALLOW is [1..NCOMB].

        That identity is load-bearing. Every producer and consumer of a single
        helicity label speaks rows: madevent stores the row it sampled and its
        GET_NHEL decodes the event's helicities (and, for the EVA PDF, the beam
        helicity and multiplicity) from these tables; the reweighting asks
        SMATRIXHEL for a row; madmatrix reports a row. A radix over the FULL
        per-leg states made the code differ from the row as soon as one leg was
        polarized, and the row was then decoded as a code: p p > w+{0} j wrote
        W+ helicity -1 in most of its events.

        Returns a dict with keys:
          maxhel          - max per-leg helicity multiplicity (STATES 1st dim)
          nhstate_data    - DATA for NHSTATE(NEXTERNAL)   (states per leg)
          states_data     - DATA for STATES(MAXHEL,NEXTERNAL) (helicity values)
          hel_allow_data  - DATA for HELALLOW(NCOMB)      (allowed codes)
          flip_data       - DATA for FLIP(NCOMB)          (C-parity partner row)
        """
        ext = matrix_element.get_external_wavefunctions()
        # The per-leg lists get_helicity_matrix() enumerates: the polarization
        # when the leg has one, else the particle's states in allow_reverse=True
        # order -- so that code == row (see the docstring).
        states = [list(s) for s in matrix_element.get_helicity_per_particle()]
        if matrix_element.get_nonia() > 0:
            # A bound state is one helicity digit, its 2J+1 states, in place of
            # its two constituents -- the rows get_helicity_matrix enumerates.
            # No onium template reads these tables; they only have to encode.
            constituents = []
            for pair in matrix_element.get_onia_pairs():
                j = ext[pair[0] - 1].get('onium').get('J')
                states[pair[0] - 1] = list(range(-j, j + 1))
                constituents.append(pair[1])
            for i in sorted(constituents, reverse=True):
                del states[i - 1]
        nstate = [len(s) for s in states]
        nexternal = len(states)
        maxhel = max(nstate) if nstate else 1

        # Allowed canonical codes: encode each enumerated helicity row.
        allowed = []
        for row in matrix_element.get_helicity_matrix():
            code = 0
            for k, val in enumerate(row):
                code = code * nstate[k] + states[k].index(val)
            allowed.append(code + 1)

        # C-parity partner of every row: the configuration with EVERY helicity
        # negated. In code space that is a digit-wise complement, so it is known
        # here and need not be rediscovered by an O(NCOMB^2 * NEXTERNAL) search
        # over the materialized NHEL table at run time.
        #
        # FLIP(i) = i means "no distinct partner", which is what every consumer
        # reads as "this row is not part of a C-symmetric pair, keep the
        # de-duplication off". Two ways to land there, both deliberate: a row
        # that negates to itself (all helicities 0), and a row whose negation is
        # not a configuration of this process -- a polarized leg whose list
        # does not hold the negated state ({L} has no +1).
        code_to_row = {code: i + 1 for i, code in enumerate(allowed)}
        flip = []
        for i, row in enumerate(matrix_element.get_helicity_matrix()):
            neg, ok = 0, True
            for k, val in enumerate(row):
                if -val not in states[k]:
                    ok = False
                    break
                neg = neg * nstate[k] + states[k].index(-val)
            flip.append(code_to_row.get(neg + 1, i + 1) if ok else i + 1)

        states_lines = []
        for k in range(nexternal):
            vals = [states[k][i] if i < nstate[k] else 0
                    for i in range(maxhel)]
            states_lines.append(self._fortran_data_stmt(
                '(STATES(I,%d),I=1,%d)' % (k + 1, maxhel), vals))

        return {'maxhel': maxhel,
                'nhstate_data': self._fortran_data_stmt('NHSTATE', nstate),
                'states_data': "\n".join(states_lines),
                'hel_allow_data': self._fortran_data_stmt('HELALLOW', allowed),
                'flip_data': self._fortran_data_stmt('FLIP', flip)}

    def get_ic_line(self, matrix_element):
        """Return the IC definition line coming after helicities, required by
        switchmom in madevent"""

        nexternal = matrix_element.get_nexternal_ninitial()[0]
        int_list = list(range(1, nexternal + 1))

        return "DATA (IC(I,1),I=1,%i) /%s/" % (nexternal,
                                                     ",".join([str(i) for \
                                                               i in int_list]))

    def set_chosen_SO_index(self, process, squared_orders):
        """ From the squared order constraints set by the user, this function
        finds what indices of the squared_orders list the user intends to pick.
        It returns this as a string of comma-separated successive '.true.' or 
        '.false.' for each index."""

        return ','.join('.true.' if keep else '.false.' for keep in
                        chosen_squared_orders(process, squared_orders))

    def get_split_orders_lines(self, orders, array_name, n=5):
        """ Return the split orders definition as defined in the list orders and
        for the name of the array 'array_name'. Split rows in chunks of size n."""
        
        ret_list = []  
        for index, order in enumerate(orders):      
            for k in range(0, len(order), n):
                ret_list.append("DATA (%s(%3r,i),i=%3r,%3r) /%s/" % \
                  (array_name,index + 1, k + 1, min(k + n, len(order)),
                              ','.join(["%5r" % i for i in order[k:k + n]])))
        return ret_list
    
    def format_integer_list(self, list, name, n=5):
        """ Return an initialization of the python list in argument following 
        the fortran syntax using the data keyword assignment, filling an array 
        of name 'name'. It splits rows in chunks of size n."""
        
        ret_list = []
        for k in range(0, len(list), n):
            ret_list.append("DATA (%s(i),i=%3r,%3r) /%s/" % \
                  (name, k + 1, min(k + n, len(list)),
                                  ','.join(["%5r" % i for i in list[k:k + n]])))
        return ret_list

#    def write_namelist_file(self, matrix_element, dirpath):
#
#        fsock = open(pjoin(dirpath, 'namelist.def'), 'w')
#
#        fsock.write(' &NM_CF\n')
#        if not matrix_element.get('color_matrix'):
#            fsock.write('  CF = 1\n')
#        else:
#            cf = []
#            for index, denominator in \
#                enumerate(matrix_element.get('color_matrix').\
#                                                 get_line_denominators()): 
#                num_list = matrix_element.get('color_matrix').\
#                                            get_line_numerators(index, denominator)
#                num_list[index] /= 2
#                cf += [str(int(2*coeff)) for coeff in num_list[index:]]
#            fsock.write('  CF = %s\n' % (','.join(cf))) 
#            fsock.write(' /\n')



    def color_matrix_encoding_allowed(self, matrix_element):
        """Whether the compressed color matrix may be used here: only the
        templates which rebuild CF at run time, the same check as
        jamp_orbit_allowed makes for the definitions. Anywhere else the DATA
        statements are the only thing filling CF, and dropping them would
        leave the color matrix -- and the matrix element -- at zero."""

        if isinstance(self, ProcessExporterFortranME):
            if matrix_element.get_nonia() > 0:
                template = self.matrix_file.replace('.inc',
                                '_onia_pwave.inc' if matrix_element.get_npwave()
                                else '_onia.inc')
            else:
                template = self.matrix_file
            return template in COLOR_MATRIX_ENCODING_TEMPLATES

        # matchbox and the loop/FKS exporters derive from the standalone one
        # but write their own templates
        if type(self) is not ProcessExporterFortranSA:
            return False
        if self.matrix_template not in COLOR_MATRIX_ENCODING_TEMPLATES:
            return False
        if self.opt.get('export_format') in ('standalone_msP',
                                             'standalone_msF', 'matchbox',
                                             'madloop_matchbox'):
            return False
        # split orders select matrix_standalone_splitOrders_v4.inc; the onium
        # templates are reached from matrix_standalone_v4.inc and do rebuild CF
        return not matrix_element.get('processes')[0].get('split_orders')

    def get_color_matrix_encoding(self, matrix_element):
        """Describe the color matrix by one line per orbit of the index
        permutations leaving the color basis invariant, plus the permutations
        needed to reach every other line from it (see ColorBasisSymmetry).

        Every line of the matrix is one of those lines with its columns
        permuted, so this replaces the N*(N+1)/2 entries by (nrep+ngen+3)*N
        numbers. That is only a gain once the basis is large enough, and None
        is returned otherwise so that the entries are written out as before."""

        if not self.color_matrix_encoding_allowed(matrix_element):
            return None

        color_matrix = matrix_element.get('color_matrix')
        if not color_matrix:
            return None
        # an asymmetric matrix does not have the line structure exploited here
        if color_matrix._col_basis1 is not color_matrix._col_basis2:
            return None

        keys = color_matrix._sorted_keys1
        nb_color = len(keys)
        symmetry = color_amp.ColorBasisSymmetry(keys)
        if not symmetry.has_symmetry():
            return None

        representatives, representative, parent, gens = \
                                                    symmetry.spanning_tree()

        # Writing the entries out is well trodden and the compressed form
        # carries a routine of its own, so only take it when it pays clearly.
        # In practice this leaves everything below about a hundred color
        # structures alone, which is where the matrix is not the bulk of the
        # generated file anyway.
        size = (len(representatives) + len(gens) + 3) * nb_color
        if size * self.color_encoding_margin > nb_color * (nb_color + 1) // 2:
            return None

        place = dict((line, index) for index, line in enumerate(representatives))
        denominator = max(color_matrix.get_line_denominators())
        rows = []
        for line in representatives:
            num_list = color_matrix.get_line_numerators(line, denominator)
            assert all(int(i) == i for i in num_list)
            rows.append([int(i) for i in num_list])

        return {'denom': denominator,
                'nb_color': nb_color,
                'rows': rows,
                'gens': gens,
                # for each line, the line it comes from and the generator
                # reaching it, or (0,0) when the line is a representative
                'parent': [(0, 0) if p is None else (p[0] + 1, p[1] + 1)
                           for p in parent],
                'slot': [place[representative[i]] + 1
                         for i in range(nb_color)]}

    def get_color_data_lines(self, matrix_element, n=128):
        """Return the color matrix definition lines for this matrix element. Split
        rows in chunks of size n."""

        if not matrix_element.get('color_matrix'):
            if matrix_element.get_nonia() > 0:
                # colour-forbidden Fock state: the matrix element has to vanish
                return ["DATA %(proc_prefix)sDenom/1/", "DATA %(proc_prefix)sCF/0/"]
            # unchanged for everything else: a single trivial colour structure
            return ["DATA %(proc_prefix)sDenom/1/", "DATA %(proc_prefix)sCF/1/"]

        if self.get_color_matrix_encoding(matrix_element):
            # the entries are rebuilt at run time by INIT_CF, only the overall
            # denominator is still needed here
            denominator = max(matrix_element.get('color_matrix').\
                                                    get_line_denominators())
            return ["DATA %%(proc_prefix)sDenom/%(denom)i/" % \
                                                       {'denom': denominator}]


        ret_list = []
        my_cs = color.ColorString()
        denominator = max(matrix_element.get('color_matrix').get_line_denominators())
        ret_list.append("DATA %%(proc_prefix)sDenom/%(denom)i/" % {'denom':denominator})

        cf_index = 0
        col_basis = matrix_element.get('color_matrix')._col_basis1
        is_asym = matrix_element.get('color_matrix')._col_basis1 is not matrix_element.get('color_matrix')._col_basis2
        for index in range(len(col_basis)):
            num_list = matrix_element.get('color_matrix').get_line_numerators(index, denominator)
            assert all(int(i) == i for i in num_list)
            if is_asym:
                min_k = 0
            else:
                min_k = index # only include the upper diagonal
            for k in range(min_k, len(num_list), n):
                chunk = num_list[k:k+n]
                if is_asym:
                    ret_list.append("DATA (%%(proc_prefix)sCF(i,%3r),i=%3r,%3r) /%s/" % \
                                    (index+1, k + 1, k+len(chunk),
                                     ','.join([("%i" % (int(i))) for i in chunk])))  
                else: 
                    ret_list.append("DATA (%%(proc_prefix)sCF(i),i=%3r,%3r) /%s/" % \
                                    (cf_index+1, cf_index + len(chunk),
                                     ','.join([("%i" % ((1 if (k==index and pos==0) else 2)*int(i))) for pos,i in enumerate(chunk)])))
                cf_index += len(chunk)

            my_cs.from_immutable(sorted(matrix_element.get('color_basis').keys())[index])
            ret_list.append("C %s" % repr(my_cs))

        return ret_list

    @staticmethod
    def get_int_data_lines(name, values, n=128, var='i'):
        """DATA statements filling the one dimensional integer array name."""

        lines = []
        for start in range(0, len(values), n):
            chunk = values[start:start + n]
            lines.append("      DATA (%s(%s),%s=%d,%d) /%s/" % \
                         (name, var, var, start + 1, start + len(chunk),
                          ','.join(str(int(v)) for v in chunk)))
        return lines

    def get_color_init_routine(self, matrix_element, proc_prefix,
                               suffix=''):
        """Fortran source rebuilding the color matrix from its compressed
        description, or an empty routine when the entries are written out."""

        encoding = self.get_color_matrix_encoding(matrix_element)
        nb_color = encoding['nb_color'] if encoding else \
                   (len(matrix_element.get('color_matrix')._sorted_keys1)
                    if matrix_element.get('color_matrix') else 0)
        header = ["      SUBROUTINE %sINIT_CF%s()" % (proc_prefix, suffix)]
        if not encoding:
            return header + ["      RETURN", "      END"]

        nb_rep = len(encoding['rows'])
        nb_gen = len(encoding['gens'])
        body = header + [
            "C     Rebuild the color matrix from one line per",
            "C     orbit of the index permutations leaving the",
            "C     color basis invariant. Every other line is one",
            "C     of those with its columns permuted, which is",
            "C     what following CFPAR back to the representative",
            "C     line gives. Done once, on the first call.",
            "      IMPLICIT NONE",
            "      INTEGER NCOLOR, NCFREP, NCFGEN",
            "      PARAMETER (NCOLOR=%d)" % nb_color,
            "      PARAMETER (NCFREP=%d)" % nb_rep,
            "      PARAMETER (NCFGEN=%d)" % nb_gen,
            "      INTEGER %sCF(NCOLOR*(NCOLOR+1)/2)" % proc_prefix,
            "      INTEGER %sDENOM" % proc_prefix,
            "      COMMON /%scolor_matrix%s/ %sCF,%sDENOM" % \
                            (proc_prefix, suffix, proc_prefix, proc_prefix),
            "      INTEGER CFROW(NCOLOR*NCFREP)",
            "      INTEGER CFGEN(NCOLOR*NCFGEN)",
            "      INTEGER CFPAR(2*NCOLOR)",
            "      INTEGER CFSLOT(NCOLOR)",
            "      INTEGER PERM(NCOLOR)",
            "      INTEGER I,J,NODE,G,CF_INDEX,BASE",
            "      LOGICAL CF_DONE",
            "      DATA CF_DONE/.FALSE./",
            "      SAVE CF_DONE",
        ]
        body += self.get_int_data_lines("CFROW",
                            sum(encoding['rows'], []))
        body += self.get_int_data_lines("CFGEN",
                            sum(([x + 1 for x in g] for g in encoding['gens']),
                                []))
        body += self.get_int_data_lines("CFPAR",
                            sum(([p[0], p[1]] for p in encoding['parent']), []))
        body += self.get_int_data_lines("CFSLOT", encoding['slot'])
        body += [
            "      IF (CF_DONE) RETURN",
            "      CF_DONE = .TRUE.",
            "      CF_INDEX = 0",
            "      DO I = 1, NCOLOR",
            "        DO J = 1, NCOLOR",
            "          PERM(J) = J",
            "        ENDDO",
            "        NODE = I",
            "        DO WHILE (CFPAR(2*NODE-1) .NE. 0)",
            "          G = (CFPAR(2*NODE)-1)*NCOLOR",
            "          DO J = 1, NCOLOR",
            "            PERM(J) = CFGEN(G+PERM(J))",
            "          ENDDO",
            "          NODE = CFPAR(2*NODE-1)",
            "        ENDDO",
            "        BASE = (CFSLOT(NODE)-1)*NCOLOR",
            "        CF_INDEX = CF_INDEX + 1",
            "        %sCF(CF_INDEX) = CFROW(BASE+PERM(I))" % proc_prefix,
            "        DO J = I+1, NCOLOR",
            "          CF_INDEX = CF_INDEX + 1",
            "          %sCF(CF_INDEX) = 2*CFROW(BASE+PERM(J))" % proc_prefix,
            "        ENDDO",
            "      ENDDO",
            "      END",
        ]
        return body

    def get_den_factor_line(self, matrix_element):
        """Return the denominator factor line for this matrix element"""
        return "DATA IDEN/%2r/" % \
               matrix_element.get_denominator_factor()

    def get_flow_jamp_lines(self, projection, JAMP_format, AMP_format):
        """The Kleiss-Kuijf definitions of the trace JAMPs in terms of the DDM
        ones. The common subexpression pass is skipped: the map has only a
        handful of terms per line and its temporaries would collide with the
        ones of the JAMP definitions proper."""

        cmd_options = dict(self.cmd_options)
        self.cmd_options['jamp_optim'] = False
        try:
            lines, nb_temp = self.get_JAMP_lines(projection,
                                                 JAMP_format=JAMP_format,
                                                 AMP_format=AMP_format)
        finally:
            self.cmd_options = cmd_options

        return lines

    def set_color_flow_lines_sa(self, matrix_element, replace_dict, ncolor):
        """Same as set_color_flow_lines, for the standalone template: the JAMPs
        are not split per amplitude order there, and the flow JAMPs get their
        own routine so that they can be timed on their own."""

        prefix = replace_dict['proc_prefix']
        color_basis = matrix_element.get('color_basis')
        flow_basis = color_basis.get_flow_basis() if color_basis else None

        if flow_basis is None or flow_basis is color_basis:
            replace_dict['ncolor_flow'] = ncolor
            replace_dict['jampflow_decl'] = ''
            replace_dict['jampflow_call'] = ''
            replace_dict['jampflow_routine'] = ''
            return ncolor

        ncolor_flow = max(1, len(flow_basis))
        projection = color_basis.get_flow_projection()
        lines = self.get_flow_jamp_lines(projection, JAMP_format="JAMPF(%s)",
                                         AMP_format="JAMP(%s)")

        replace_dict['ncolor_flow'] = ncolor_flow
        replace_dict['jampflow_decl'] = "\n".join([
            "      INTEGER NCOLOR_FLOW",
            "      PARAMETER (NCOLOR_FLOW=%d)" % ncolor_flow,
            "      COMPLEX*16 JAMPF(NCOLOR_FLOW)",
            "      DOUBLE PRECISION %sJAMP2(NCOLOR_FLOW)" % prefix,
            "      COMMON /%sJAMP2_COMMON/ %sJAMP2" % (prefix, prefix)])
        # accumulated exactly like madevent does, so that the work is real
        replace_dict['jampflow_call'] = "\n".join([
            "      CALL %sGET_JAMPF(JAMP,JAMPF)" % prefix,
            "      DO I = 1, NCOLOR_FLOW",
            "        %sJAMP2(I) = %sJAMP2(I)" % (prefix, prefix),
            "     $           + DABS(DBLE(JAMPF(I)*DCONJG(JAMPF(I))))",
            "      ENDDO"])
        replace_dict['jampflow_routine'] = "\n".join([
            "      SUBROUTINE %sGET_JAMPF(JAMP,JAMPF)" % prefix,
            "CF2PY INTENT(OUT) :: JAMPF",
            "CF2PY INTENT(IN) :: JAMP",
            "      IMPLICIT NONE",
            "      INTEGER    NCOLOR, NCOLOR_FLOW",
            "      PARAMETER (NCOLOR=%d)" % ncolor,
            "      PARAMETER (NCOLOR_FLOW=%d)" % ncolor_flow,
            "      COMPLEX*16 IMAG1",
            "      PARAMETER (IMAG1=(0D0,1D0))",
            "      COMPLEX*16 JAMP(NCOLOR), JAMPF(NCOLOR_FLOW)"] + lines +
            ["      END"])

        logger.debug('Color sum on %d DDM structures, color flow on %d trace '
                     'structures (%d Kleiss-Kuijf terms)',
                     ncolor, ncolor_flow,
                     sum(len(row) for row in projection))

        return ncolor_flow

    def set_color_flow_lines(self, matrix_element, replace_dict, ncolor):
        """Fill in replace_dict everything the matrix element template needs to
        know about the color flow basis, and return its size.

        For a fully adjoint (multi-gluon) process the color sum can be done on
        the (n-2)! Del Duca-Dixon-Maltoni basis, but a color flow still has to
        be picked among the (n-1)! trace structures. The trace JAMPs are then
        not built from the amplitudes but obtained from the DDM ones through
        the Kleiss-Kuijf relations, which is (n-1) times cheaper."""

        color_basis = matrix_element.get('color_basis')
        flow_basis = color_basis.get_flow_basis() if color_basis else None

        if flow_basis is None or flow_basis is color_basis:
            replace_dict['ncolor_flow'] = ncolor
            replace_dict['jampflow_decl'] = ''
            replace_dict['jampflow_lines'] = ''
            replace_dict['jamp_flow'] = 'JAMP'
            replace_dict['ncolor_flow_name'] = 'NCOLOR'
            replace_dict['jampflow_decl_tail'] = ''
            replace_dict['jampflow_lines_tail'] = ''
            return ncolor

        ncolor_flow = max(1, len(flow_basis))
        projection = color_basis.get_flow_projection()

        # The Kleiss-Kuijf map only acts on color, so it is the same for every
        # split order
        lines = []
        for iso in range(replace_dict['nAmpSplitOrders']):
            lines.extend(self.get_flow_jamp_lines(projection,
                    JAMP_format="JAMPF(%%s,%d)" % (iso + 1),
                    AMP_format="JAMP(%%s,%d)" % (iso + 1)))

        replace_dict['ncolor_flow'] = ncolor_flow
        replace_dict['jampflow_decl'] = \
                             '    COMPLEX*16 JAMPF(NCOLOR_FLOW,NAMPSO)'
        replace_dict['jampflow_lines'] = '\n'.join(lines)
        replace_dict['jamp_flow'] = 'JAMPF'
        replace_dict['ncolor_flow_name'] = 'NCOLOR_FLOW'
        # matrix_madevent_group_v4.inc declares NCOLOR_FLOW itself and gives the
        # two keys above a line of their own. matrix_madevent_v4.inc instead
        # appends the *_tail keys to the end of a line it already writes, so
        # that a matrix element staying on the trace basis (every process with a
        # quark line) comes out byte for byte as before this basis existed.
        replace_dict['jampflow_decl_tail'] = '\n'.join([
                             '',
                             '    INTEGER NCOLOR_FLOW',
                             '    PARAMETER (NCOLOR_FLOW=%d)' % ncolor_flow,
                             replace_dict['jampflow_decl']])
        replace_dict['jampflow_lines_tail'] = \
                             '\n' + replace_dict['jampflow_lines']

        logger.debug('Color sum on %d DDM structures, color flow on %d trace '
                     'structures (%d Kleiss-Kuijf terms)',
                     ncolor, ncolor_flow,
                     sum(len(row) for row in projection))

        return ncolor_flow

    @staticmethod
    def breaks_crossing_symmetry(process):
        """True if `process` constrains a specific s-channel propagator.

        Crossing permutes legs between the initial and the final state, so a
        channel that is s-channel in the generated process is not s-channel in
        its crossings. A constraint naming a specific s-channel therefore does
        not survive the crossing and the crossing machinery must not be emitted:
          - required_s_channels  (the `> A >` syntax)
          - forbidden_s_channels (the `$$` syntax, diagram removed)
        `forbidden_onsh_s_channels` (a single `$`) only forbids the on-shell
        *region* of a kept diagram, so it does not break crossing symmetry and
        is deliberately not listed here.

        Works for both Process and ProcessDefinition (same attributes), and
        recurses into decay chains, whose constraints bind just as much. A decay
        chain itself does NOT break crossing: p p > t t~ j j, t > ... still
        crosses at the production level (force-onshell decays ride along on the
        legs they hang off), so crossing stays enabled -- the crossing tables
        just have to be built over the full decay leaves (see
        compute_crossing_tables) so the identical-particle/denominator factors
        reflect the real final state.
        """
        if process.get('required_s_channels') or \
           process.get('forbidden_s_channels'):
            return True
        # Crossing is a tree-level construction; a perturbative (loop / loop-
        # induced) process must not go through it. Its matrix element has no
        # flavor/PDG crossing tables (the crossing-table builders would index
        # past them), so treat it as crossing-breaking to keep every crossing
        # gate -- and the crossed-group detection -- clear of it.
        if process.get('perturbation_couplings'):
            return True
        # An interference process ([treextree], [LIxtree=...]) carries a
        # right-hand process with its own s-channel constraints, which no
        # crossing preserves either (generation records no crossing for it).
        if hasattr(process, 'get_interference_mode') and \
                process.get_interference_mode():
            return True
        # Leg polarization ({0}/{T}/...) selects helicity STATES on a named leg,
        # and a crossing moves legs between the initial and the final state, so
        # the selection would have to be re-read through the crossing before the
        # per-row polarization gate (IS_BORN_HEL_SELECTED) could mean anything.
        # Beam polarization is already refused outright against crossing (see
        # common_run_interface); this is the same decision for the per-leg case,
        # taken at generation so no crossing is ever recorded for such a process
        # rather than emitted and then mis-consulted at run time
        # (MultiProcess.generate_multi_amplitudes keeps it unfolded).
        if any(leg.get('polarization') for leg in process.get('legs')):
            return True
        # A bound state: MATRIX projects the constituents onto the Fock state
        # itself, and its templates (matrix_standalone_v4_onia*.inc) carry no
        # crossing machinery. Same decision, same place.
        if any(leg.get('onium') for leg in process.get('legs')):
            return True
        return any(ProcessExporterFortran.breaks_crossing_symmetry(decay)
                   for decay in process.get('decay_chains'))

    def crossing_table_all_requested(self):
        """--crossing_table=all on the output line: also give the standalone
        matrix element every applicable crossing (each choice of the base legs
        that start in the initial state), not only the recorded ones -- for a
        standalone user evaluating an arbitrary crossing through the extended
        flavor index, and for the crossing tests. The PDG-keyed entries
        (f77_smatrixhel, f77_density) are not widened: they still serve only
        the generated subprocesses and the recorded crossings
        (crossed_smatrixhel_prefixes), so that a PDG lookup never answers a
        process the user did not generate; the extra rows are reached by
        their extended index only (f77_smatrixhel_idx, GET_DENSITY_IDX)."""
        options = getattr(self, 'cmd_options', None) or {}
        return str(options.get('crossing_table', '')).lower() == 'all'

    def output_crossing_table(self, matrix_element):
        """The crossing table a standalone fortran output writes for this
        matrix element (physical flavor rows; plus every applicable crossing
        with --crossing_table=all). Every consumer of one output -- matrix.f,
        crossed_flavors.dat, the check_sa demo -- must read this same table,
        or the row numbers K would not agree."""
        return self.get_crossing_table(
            matrix_element, 'rows',
            all_applicable=self.crossing_table_all_requested())

    def fill_crossing_replace_dict(self, matrix_element, replace_dict,
                                   use_crossing):
        """Fill the crossing-machinery holes of matrix_standalone_v4.inc.

        The extended FLAV_IDX (a flavor *and* a crossing) and everything
        decoding it are only written out when the process was generated with
        --use_crossing=True (the default) *and* the process definition pins no
        specific s-channel (see breaks_crossing_symmetry). Otherwise the
        crossed subprocesses are generated as separate matrix elements instead,
        so the crossing machinery would be dead code: the tables, the
        APPLY_CROSSING/GET_CROSS_PERM/GET_SPINCOL_CROSS/GET_IDENT_CROSS routines
        are not emitted at all and each hole below gets the plain code path
        (FLAV_IDX is then a bare flavor index in [1,NFLAV]).

        Requires proc_prefix, nflav and den_factor_line to be set already.
        """
        prefix = replace_dict['proc_prefix']

        if not use_crossing:
            replace_dict.update({
                'smatrixhel_userhel': '      USERHEL=HEL',
                'helreset_cross': '',
                # the initial helicity average a single helicity code or a
                # polarised beam undoes (the split-orders template shares
                # these two holes)
                'helavg_user': 'HELAVGFACTOR',
                'helavg_beam': 'BEAMS_HELAVGFACTOR(J)',
                # C-parity scan of the plain flavors only
                'csym_doc_ntry':
                    'C     NTRY_CSYM counts only the uncrossed (cross 0) calls: CSYM\n'
                    'C     is built and applied for the base process only, because a\n'
                    'C     crossing permutes/sign-flips the helicities so FLIP (a\n'
                    'C     base-row negation) is no longer the crossed C-parity\n'
                    'C     partner. Crossed flavours therefore keep the full helicity\n'
                    'C     sum.',
                'csym_doc_dedup':
                    'C     C-parity de-duplication is only safe for the plain\n'
                    'C     unpolarized helicity sum of the uncrossed process\n'
                    'C     (FLAV_IDX in [1,NFLAV]) and only once its own scan has\n'
                    'C     settled (NTRY_CSYM>=20).',
                'csym_ntry': 'NTRY_CSYM(FLAV_USE)',
                'csym_gate_a': '.AND.FLAV_IDX.LE.NFLAV',
                'csym_gate_b': ' .AND. FLAV_IDX.LE.NFLAV',
                'csym_gate_c': 'FLAV_IDX.LE.NFLAV.AND.',
                'crossing_routines': '',
                'iden_cross_lines': '',
                'smatrix_cross_decl':
                    'C     Generated without crossing symmetry: FLAV_IDX is a plain'
                    '\nC     flavor index, there is no crossing to decode.',
                'smatrix_cross_decode': '',
                'smatrix_cross_apply': '',
                'smatrix_goodhel_gate':
                    '                IF (GOODHEL(IHEL,FLAV_USE) .OR. NTRY(FLAV_USE)'
                    ' .LT. 20.OR.USERHEL.NE.-1) THEN',
                'smatrix_goodhel_train':
                    '                    IF (T .NE. 0D0 .AND. .NOT.    '
                    'GOODHEL(IHEL,FLAV_USE)) THEN\n'
                    '                        GOODHEL(IHEL,FLAV_USE)=.TRUE.\n'
                    '                    ENDIF',
                'smatrix_matrix_call':
                    '                    T=%sMATRIX(P ,NHEL(1,IHEL),JC(1),FLAV_USE)'
                    % prefix,
                'smatrix_iden_line':
                    'C     IDEN carries the identical-particle factor of the\n'
                    'C     representative flavor; BROKEN_SYM corrects it for the\n'
                    'C     actual one.\n'
                    '      ANS=ANS/DBLE(IDEN)*%sBROKEN_SYM(FLAVOR)' % prefix,
                'inter_rescale_decl': '',
                'inter_rescale_body':
                    'C     The static IDEN GET_INTER divides by carries the\n'
                    'C     identical-particle factor of the representative flavor, so\n'
                    'C     BROKEN_SYM must correct it for the actual one, exactly as\n'
                    'C     SMATRIX does with ANS/IDEN*BROKEN_SYM.\n'
                    '      RESCALE = DBLE(%sBROKEN_SYM(FLAVOR))' % prefix,
                'density_cross_apply': self.CROSS_PASSTHROUGH % {
                    'nhel_copy': 'NHELUSE(:,:) = NHEL(:,:)'},
                'allinter_cross_apply': '      IC(:)=1\n' + self.CROSS_PASSTHROUGH % {
                    'nhel_copy': 'NHELUSE(:) = NHEL(:)'},
                'pdg_cross_snippets': self.PDG_CROSS_SNIPPETS_OFF,
                'nhel_idx_decl':
                    'C     Generated without crossing symmetry: FLAV_IDX_IN is a\n'
                    'C     plain flavor index, so only BROKEN_SYM can move the\n'
                    'C     denominator.',
                'nhel_idx_body':
                    'C     Mirrors SMATRIX exactly: ANS=ANS/IDEN*BROKEN_SYM means the\n'
                    'C     effective denominator is IDEN/BROKEN_SYM. The division is\n'
                    'C     exact -- BROKEN_SYM is the ratio of the representative to\n'
                    'C     the actual identical-particle count, and IDEN carries the\n'
                    'C     representative one as a factor.\n'
                    '      IDEN_STAR = IDEN_STAR / %sBROKEN_SYM(FLAVOR)' % prefix,
            })
            return

        replace_dict['iden_cross_lines'] = \
            self.get_iden_cross_lines(matrix_element)
        replace_dict['ident_resonance'] = \
            self.compute_crossing_tables(matrix_element)['ident_resonance']
        ncross = len(self.output_crossing_table(matrix_element))
        replace_dict.update(dict(
            (key, value % {'proc_prefix': prefix, 'ncross': ncross,
                           'den_factor_line': replace_dict['den_factor_line']})
            for key, value in self.CROSSING_SNIPPETS.items()))
        # A crossed process has its own initial helicity average (a Z
        # moved into the initial state has three states, a gluon two): the
        # (shared with split orders) holes read it per crossing.
        replace_dict['helavg_user'] = '%sGET_HELAVG_CROSS(CROSSUSE,0)' % prefix
        replace_dict['helavg_beam'] = '%sGET_HELAVG_CROSS(CROSSUSE,J)' % prefix
        # the per-index try and C-parity scan counters are reset with the
        # shared filter and verdict
        replace_dict['helreset_cross'] = \
            '\n   NTRYX(:) = 0\n   NTRY_CSYMX(:) = 0'
        # C-parity: every extended index scans the shared verdict CSYM over
        # its own first calls (see smatrix_cross_decl), and de-duplicates
        replace_dict.update({
            'csym_doc_ntry':
                "C     NTRY_CSYM is the plain flavors' counter; the scan runs per\n"
                'C     extended index (NTRY_CSYMX): a crossed call evaluates the\n'
                'C     base rows (APPLY_CROSSING_ROWS), so FLIP is its C-parity\n'
                'C     partner too, and each crossing scans the shared verdict\n'
                'C     CSYM over its own first calls.',
            'csym_doc_dedup':
                'C     C-parity de-duplication is only safe for the plain\n'
                'C     unpolarized helicity sum, and only once the scan of this\n'
                'C     extended index has settled (>=20).',
            'csym_ntry': 'NTRY_CSYMX(FLAV_IDX)',
                             'csym_gate_a': '', 'csym_gate_b': '',
                             'csym_gate_c': ''})
        # SMATRIXHEL takes the requested process's OWN helicity code; SMATRIX
        # compares it with the base rows, so translate it once (CROSS_HELCODE).
        replace_dict['smatrixhel_userhel'] = (
            '      CALL %(p)sCROSS_HELCODE(FLAV_IDX, HEL, USERHEL)' % {'p': prefix})
        # CROSS_HELCODE (in the crossing routines below) needs the per-leg
        # STATES/NHSTATE the encoder uses (in get_helicity_matrix()'s default
        # allow_reverse=True order, the order the NHEL table is emitted in).
        hel_data = self._helstate_data(matrix_element)
        replace_dict['maxhel'] = hel_data['maxhel']
        replace_dict['nhstate_data'] = hel_data['nhstate_data']
        replace_dict['states_data'] = hel_data['states_data']
        replace_dict['flip_data'] = hel_data['flip_data']
        # The crossing table of this matrix element (the recorded crossings,
        # plus every applicable one with --crossing_table=all): its rows are
        # what FLAV_IDX = K*NFLAV + FLAV selects.
        replace_dict.update(self.crossing_table_replace_dict(
            matrix_element, self.output_crossing_table(matrix_element)))
        replace_dict['pdg_cross_snippets'] = tuple(
            snippet % {'proc_prefix': prefix}
            for snippet in self.PDG_CROSS_SNIPPETS_ON)
        replace_dict['nhel_idx_decl'] = (
            '      INTEGER %(prefix)sGET_SPINCOL_CROSS\n'
            '      INTEGER %(prefix)sGET_IDENT_CROSS' % {'prefix': prefix})
        replace_dict['nhel_idx_body'] = (
            'C     Mirrors SMATRIX branch for branch: IDEN/BROKEN_SYM\n'
            'C     uncrossed, GET_SPINCOL_CROSS*GET_IDENT_CROSS crossed.\n'
            'C     Keeping the CROSS=0 branch on the old path (rather than\n'
            'C     letting the crossed formula cover it) is what guarantees\n'
            'C     no change for existing callers.\n'
            '      IF (NHI_CROSS .EQ. 0) THEN\n'
            '        IDEN_STAR = IDEN_STAR / %(prefix)sBROKEN_SYM(FLAVOR)\n'
            '      ELSE\n'
            '        IDEN_STAR = %(prefix)sGET_SPINCOL_CROSS(NHI_CROSS)\n'
            '     &   * %(prefix)sGET_IDENT_CROSS(NHI_CROSS, FLAVOR)\n'
            'C       SMATRIXHEL takes the crossed process\'s own code\n'
            'C       (CROSS_HELCODE): report that process\'s own table.\n'
            '        CALL %(prefix)sCROSS_NHEL_TABLE(FLAV_IDX_IN, NCOMB,\n'
            '     &   NHEL_STAR)\n'
            '      ENDIF' % {'prefix': prefix})
        crossing_template = pjoin(_file_path, 'iolibs', 'template_files',
                                  'matrix_standalone_crossing_v4.inc')
        replace_dict['crossing_routines'] = \
            open(crossing_template).read() % replace_dict

    def fill_crossing_replace_dict_so(self, matrix_element, replace_dict,
                                      use_crossing):
        """Fill the crossing holes of matrix_standalone_splitOrders_v4.inc.

        Same job as fill_crossing_replace_dict, against a SMATRIX that differs
        structurally: ANS and T are vectors over the squared split orders, and
        MATRIX is a subroutine rather than a function. So the split-orders
        template gets its own hole set rather than sharing the default one --
        the shapes do not line up, and pretending they do is how a template
        ends up with a hole it cannot fill.

        With crossing OFF every hole reproduces the code that was written
        before any of this existed, byte for byte, which is what keeps the FKS
        and MadLoop borns (written from this same template, and always
        uncrossed -- a perturbative process breaks crossing symmetry) exactly
        as they were.

        Requires proc_prefix, nflav and den_factor_line to be set already.
        """
        prefix = replace_dict['proc_prefix']

        if not use_crossing:
            replace_dict.update({
                'smatrixhel_userhel': '      USERHEL=HEL',
                'helreset_cross': '',
                'so_cross_decl': '',
                'so_entry_guard':
                    '      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) THEN\n'
                    '        ANS(:) = 0d0\n'
                    '        RETURN\n'
                    '      ENDIF',
                'so_cross_decode': '',
                'so_cross_apply': '',
                'so_csym_decl': '',
                'so_csym_reset': '',
                'so_csym_incr': '',
                # No crossing -> every call is uncrossed, so the plain NTRY is
                # the C-parity scan counter and no call has to be excluded.
                'so_csym_ntry': 'NTRY(FLAV_USE)',
                'so_dedup_cross': '',
                'so_goodhel_gate':
                    '           IF (GOODHEL(IHEL,FLAV_USE) .OR. NTRY(FLAV_USE)'
                    ' .LT. 20 .OR.USERHEL.NE.-1) THEN',
                'so_matrix_call':
                    '              CALL %sMATRIX(P ,NHEL(1,IHEL),JC(1),'
                    'FLAV_USE, T)' % prefix,
                'so_goodhel_train':
                    '              IF (BUFF .NE. 0D0 .AND. .NOT.    '
                    'GOODHEL(IHEL,FLAV_USE)) THEN\n'
                    '                GOODHEL(IHEL,FLAV_USE)=.TRUE.\n'
                    '              ENDIF',
                'so_iden_line':
                    'C     IDEN carries the identical-particle factor of the\n'
                    'C     representative flavor; BROKEN_SYM corrects it for the\n'
                    'C     actual one.\n'
                    '      DO I=1,NSQAMPSO\n'
                    '        ANS(I)=ANS(I)/DBLE(IDEN)*%sBROKEN_SYM(FLAVOR)\n'
                    '      ENDDO' % prefix,
                'so_getamp_guard': '',
                'so_crossing_routines': '',
                'so_pdg_function': '',
            })
            return

        replace_dict.update({
            'so_cross_decl':
                'C     CROSSUSE is the crossing carried by FLAV_IDX and IDENUSE\n'
                'C     the initial state spin*color average of the process it\n'
                'C     crosses into. PUSE/NHELUSE/ICUSE are the crossed momenta,\n'
                'C     helicity table and NSF flags, built once per call.\n'
                '      INTEGER IDENUSE, CROSSUSE\n'
                '      INTEGER %(p)sGET_SPINCOL_CROSS\n'
                '      INTEGER %(p)sGET_IDENT_CROSS\n'
                '      INTEGER %(p)sGET_HELAVG_CROSS\n'
                '      REAL*8 PUSE(0:3,NEXTERNAL)\n'
                '      INTEGER NHELUSE(NEXTERNAL,NCOMB)\n'
                '      INTEGER ICUSE(NEXTERNAL)\n'
                '      INTEGER DUMFLAV'
                % {'p': prefix},
            # An extended index is legal here; only the lower bound is fixed.
            'so_entry_guard':
                '      IF (FLAV_IDX.LT.1) THEN\n'
                '        ANS(:) = 0d0\n'
                '        RETURN\n'
                '      ENDIF',
            'so_cross_decode':
                'C     CROSS = (FLAV_IDX-1)/NFLAV is the crossing to apply.\n'
                'C     IDENUSE is 0 for a crossing that cannot be applied, whose\n'
                'C     matrix element is identically zero.\n'
                '      CROSSUSE = (FLAV_IDX-1) / NFLAV\n'
                '      IDENUSE = %(p)sGET_SPINCOL_CROSS(CROSSUSE)\n'
                '      IF (IDENUSE.EQ.0) THEN\n'
                '        ANS(:) = 0d0\n'
                '        RETURN\n'
                '      ENDIF' % {'p': prefix},
            'so_cross_apply':
                'C     Apply the crossing ONCE, here, rather than once per\n'
                'C     helicity: it is a fixed slot permutation, identical for\n'
                'C     every row, so the whole NHEL table goes through in one\n'
                'C     sweep together with the momenta and the NSF flags.\n'
                '      IF(USERHEL.EQ.-1) NTRYX(FLAV_IDX)=NTRYX(FLAV_IDX)+1\n'
                '      IF (CROSSUSE.NE.0) THEN\n'
                '        CALL %(p)sAPPLY_CROSSING_ROWS(FLAV_IDX, NCOMB, P, NHEL,\n'
                '     &   JC, PUSE, NHELUSE, ICUSE, DUMFLAV)\n'
                '      ENDIF' % {'p': prefix},
            # C-parity: the verdict CSYM(FLAV_USE) is shared by every
            # crossing (each evaluates the base rows, so FLIP is its partner
            # too); every extended index scans it over its own first calls.
            # NTRY_CSYMX is declared with NFLAVX below and reset with it.
            'so_csym_decl': '',
            'so_csym_reset': '',
            'so_csym_incr':
                '      IF(USERHEL.EQ.-1)\n'
                '     &   NTRY_CSYMX(FLAV_IDX)=NTRY_CSYMX(FLAV_IDX)+1',
            'so_csym_ntry': 'NTRY_CSYMX(FLAV_IDX)',
            'so_dedup_cross': '',
            'so_goodhel_gate':
                'C     The shared filter, open to every row while this extended\n'
                'C     index trains.\n'
                '           IF (GOODHEL(IHEL,FLAV_USE) .OR. NTRYX(FLAV_IDX) .LT. 20 .OR.USERHEL.NE.-1) THEN',
            'so_matrix_call':
                '              IF (CROSSUSE.EQ.0) THEN\n'
                '                CALL %(p)sMATRIX(P ,NHEL(1,IHEL),JC(1),'
                'FLAV_USE, T)\n'
                '              ELSE\n'
                '                CALL %(p)sMATRIX(PUSE,NHELUSE(1,IHEL),'
                'ICUSE(1), FLAV_USE, T)\n'
                '              ENDIF' % {'p': prefix},
            'so_goodhel_train':
                '              IF (BUFF .NE. 0D0 .AND. .NOT.'
                'GOODHEL(IHEL,FLAV_USE)) THEN\n'
                '                GOODHEL(IHEL,FLAV_USE)=.TRUE.\n'
                '              ENDIF',
            'so_iden_line':
                'C     Uncrossed: IDEN carries the representative\n'
                'C     identical-particle factor and BROKEN_SYM corrects it per\n'
                "C     flavor. Crossed: BROKEN_SYM's tables describe the\n"
                'C     uncrossed final state, so rebuild the denominator as\n'
                'C     initial state spin*color (per crossing) times the\n'
                'C     identical final state factor of the actual crossed\n'
                'C     flavors.\n'
                '      IF (CROSSUSE.EQ.0) THEN\n'
                '        DO I=1,NSQAMPSO\n'
                '          ANS(I)=ANS(I)/DBLE(IDEN)*%(p)sBROKEN_SYM(FLAVOR)\n'
                '        ENDDO\n'
                '      ELSE\n'
                '        DO I=1,NSQAMPSO\n'
                '          ANS(I)=ANS(I)/DBLE(IDENUSE*%(p)sGET_IDENT_CROSS(\n'
                '     &     CROSSUSE, FLAVOR))\n'
                '        ENDDO\n'
                '      ENDIF' % {'p': prefix},
            'so_getamp_guard':
                'C     Contract guard: an extended FLAV_IDX (one carrying a\n'
                'C     crossing) reaching this routine would be silently\n'
                'C     truncated to its flavor part and give the uncrossed\n'
                'C     amplitude. Fail loudly and return zero instead.\n'
                '      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) THEN\n'
                "        WRITE(*,*) 'ERROR: GET_AMP got FLAV_IDX', FLAV_IDX\n"
                "        WRITE(*,*) 'GET_AMP needs a reduced index and crossed P/NHEL/IC.'\n"
                '        DO AMP_I = 1, NGRAPHS\n'
                '          AMP(AMP_I) = (0D0, 0D0)\n'
                '        ENDDO\n'
                '        RETURN\n'
                '      ENDIF',
        })
        # Both blocks are already built, by fill_crossing_replace_dict and by
        # the GET_PDG_FOR_FLAVOR writer: this template just opts into them.
        # They are reached through holes of their own rather than the default
        # template's names so that a split-orders file written WITHOUT crossing
        # gets neither -- GET_PDG_FOR_FLAVOR only exists to decode a crossing.
        replace_dict['so_crossing_routines'] = replace_dict['crossing_routines']
        # The density stack of this template takes the FLAVOR array, which
        # cannot carry a crossing: the f2py PDG dispatch reaches a folded
        # crossed subprocess through these crossing-aware twins
        # (GET_DENSITY_IDX, GET_ALL_INTER_SUMSO_IDX) instead. Only this
        # template can take them (they need its split-order sizes).
        get_template = getattr(self, 'get_matrix_template', None)
        if get_template and get_template(matrix_element) == \
                'matrix_standalone_splitOrders_v4.inc':
            so_density = open(pjoin(_file_path, 'iolibs', 'template_files',
                    'matrix_standalone_splitOrders_crossing_v4.inc')).read()
            replace_dict['so_crossing_routines'] += \
                '\n\n' + so_density % replace_dict
        replace_dict['so_pdg_function'] = replace_dict['flavor_pdg_function']
        # One filter shared by every crossing, a try counter per extended
        # index (see CROSSING_SNIPPETS smatrix_cross_decl).
        replace_dict['so_cross_decl'] += '\n' + (
            'C     GOODHEL(.,FLAV_USE) serves every crossing (they evaluate\n'
            'C     the same helicity configurations, see\n'
            'C     APPLY_CROSSING_ROWS); each extended index still trains it\n'
            'C     for itself (massive legs).\n'
            '      INTEGER NFLAVX\n'
            '      PARAMETER (NFLAVX=NFLAV*%d)\n'
            '      INTEGER NTRYX(NFLAVX), NTRY_CSYMX(NFLAVX)\n'
            '      DATA NTRYX/NFLAVX*0/\n'
            '      DATA NTRY_CSYMX/NFLAVX*0/'
            % len(self.output_crossing_table(matrix_element)))

    def fill_crossing_replace_dict_me(self, matrix_element, replace_dict,
                                      use_crossing, proc_id, xgrow_map=None):
        """Fill the crossing holes of matrix_madevent_group_v4.inc.

        The madevent group SMATRIX differs structurally from the standalone one
        (runtime IFLAV, GOODHEL/NTRY carry a flavor dimension, IVEC, and the NSF
        flags are baked into the helas calls rather than read from an IC array),
        so it gets its own holes and OFF fills. With crossing off every hole
        reproduces the historical madevent code, so a non-crossing output is
        unchanged; the extended-FLAV_IDX decode / APPLY_CROSSING path is only
        written out when use_crossing is True (added in the ON slice).

        ``xgrow_map`` (Track-A bases only) is ``{cross: (dep_proc_id, cmap)}``
        for every within-group router flavor routed here: which subprocess the
        crossed call is FOR, and that subprocess's diagram -> this module's
        diagram map under the crossing. It drives the multi-channel row; see
        the ``me_confsub_j`` fill below.
        """
        pid = str(proc_id)
        if not use_crossing:
            replace_dict.update({
                'smatrix_me_cross_decl':
                    'C     Generated without crossing symmetry: IFLAV is a plain'
                    '\nC     flavor index, there is no crossing to decode.',
                'smatrix_me_cross_decode': '',
                'me_flav_key': 'IFLAV',
                'me_goodhel_test': 'GOODHEL(I,IFLAV,%s)' % pid,
                'me_goodhel_ntry': 'NTRY(IM,IFLAV,%s)' % pid,
                'me_goodhel_set':
                    '                 GOODHEL(I,IFLAV,%s)=.TRUE.' % pid,
                'me_matrix_args': 'P ,NHEL(1,I),IFLAV,I,AMP2, JAMP2, IVEC',
                'me_amp2_cut': '',
                'smatrix_me_iden_line':
                    '    ANS=ANS/DBLE(IDEN)*BROKEN_SYM%s(FLAVOR_FOR_SYM)' % pid,
                'crossing_routines_me': '',
                'me_matrix_ic_param': '',
                'me_matrix_ic_decl': '',
                # Multi-channel row: without crossing this matrix element is
                # only ever called for its own subprocess, so its own CONFSUB
                # row is the right one and AMP2 is already in its numbering.
                'me_confsub_j': 'CONFSUB(%s, I)' % pid,
                # helicity-recycling template variant (matrix<i>_hel):
                'smatrix_hel_cross_decl':
                    'C     Generated without crossing symmetry: IFLAV is a plain'
                    '\nC     flavor index, there is no crossing to decode.',
                'smatrix_hel_cross_decode': '',
                'hel_matrix_call_args': 'P ,IFLAV, TS, AMP2, JAMP2, IVEC',
                'hel_matrix_ic_param': '',
                # No crossing: every call is the uncrossed base process, so the
                # C-parity de-duplication is always applicable.
                'me_csym_cross_ok': '.TRUE.',
                'hel_csym_cross_ok': '.TRUE.',
                'me_csym_nscan': 'NCSCAN(IFLAV,%s)' % pid,
                'me_csym_nscan_incr':
                    '        NCSCAN(IFLAV,%(p)s)=NCSCAN(IFLAV,%(p)s)+1'
                    % {'p': pid},
                'me_csym_bad_report': '',
            })
            return

        # ON path. The crossing routines must not collide across the matrix<i>.f
        # files linked into one group executable, so they are named with a
        # per-proc_id qualifier (GET_CROSS_PERM stays prefix-less in standalone).
        #
        # NFLAV must be the count that the madevent GET_FLAVOR table is sized by,
        # i.e. get_external_flavors_with_iden() (== replace_dict 'max_flavor',
        # what MAXFLAVPERPROC/FLAVOR(NEXTERNAL,max_flavor) use), NOT the standalone
        # _build_flav_table_flat() (compute_flavor_masks): for a merged group ME
        # the two differ (e.g. Q Q~ > g g: iden 1 vs masks 4), and the extended
        # FLAV_IDX decode CROSS=(IFLAV-1)/NFLAV, FLAV=mod(IFLAV-1,NFLAV)+1 must
        # land FLAV in [1, max_flavor]. This also matches compute_crossing_pdg_
        # entries (used by partition_crossing_classes), so the routed FLAV_IDX
        # decodes the same way here.
        nflav = len(matrix_element.get_external_flavors_with_iden())
        cp = 'CR%s_' % pid
        crossing_template = pjoin(_file_path, 'iolibs', 'template_files',
                                  'matrix_standalone_crossing_v4.inc')
        hel_data = self._helstate_data(matrix_element)
        # The rows the crossing routing allocated in this matrix element's
        # table (identity only when nothing is routed here).
        table = self.madevent_crossing_table(matrix_element)
        routines_dict = {
            'proc_prefix': cp,
            'nflav': nflav,
            'iden_cross_lines': self.get_iden_cross_lines(matrix_element),
            'ident_resonance':
                self.compute_crossing_tables(matrix_element)['ident_resonance'],
            'maxhel': hel_data['maxhel'],
            'nhstate_data': hel_data['nhstate_data'],
            'states_data': hel_data['states_data'],
            'flip_data': hel_data['flip_data']}
        routines_dict.update(self.crossing_table_replace_dict(
            matrix_element, table))
        crossing_routines = open(crossing_template).read() % routines_dict
        # ---- multi-channel row for calls routed here by a within-group router.
        # CHANNEL and AMP2 are both in THIS module's diagram numbering (the
        # router already translated CHANNEL through the crossing), but the loop
        # that builds XTOT must enumerate the configs of the subprocess the call
        # is FOR: GET_CHANNEL_CUT(P, I) is evaluated on the DEPENDENT's momenta,
        # so I has to be a config of the dependent's row, and the AMP2 slot
        # paired with it is the dependent's diagram sent through the crossing.
        # Walking our own row instead pairs each amplitude with a different
        # config's cut -- a bijective relabel, so the weights still sum to 1 and
        # the cross section is unchanged, but the importance sampling is
        # mis-paired. Both lookups are resolved from CROSSUSE through baked
        # tables rather than a common block set by the router: madevent runs
        # vectorised (IVEC/warps) and mutable shared state would race.
        #
        # Safe to key on the crossing code alone: a base that serves a
        # within-group router is never also a cross-group (Track B) base --
        # compute_crossgroup_routing skips any group that has within-group
        # routing -- so no foreign crossing can reach these tables.
        ngraphs_me = len(matrix_element.get('diagrams'))
        nxc = len(table) - 1
        xg_rows, xg_cols = {}, {}
        xg_cfg = [list(range(0, ngraphs_me + 1))]   # column 1 = identity
        for cross in sorted(xgrow_map or {}):
            dep_pid, cmap = xgrow_map[cross]
            # Only a clean permutation of our own diagrams is usable: anything
            # else (a fallback map, or a dependent with a different diagram
            # count) keeps our own row, i.e. the historical behaviour.
            if not 1 <= cross <= nxc or \
                    sorted(cmap) != list(range(1, ngraphs_me + 1)):
                continue
            col = [0] + list(cmap)
            if col not in xg_cfg:
                xg_cfg.append(col)
            xg_rows[cross] = dep_pid
            xg_cols[cross] = xg_cfg.index(col) + 1
        if xg_rows:
            def _data2d(name, icol, values, per_line=10):
                out = []
                for s in range(0, len(values), per_line):
                    chunk = values[s:s + per_line]
                    out.append('      DATA (%s(I,%d),I=%d,%d) /%s/'
                               % (name, icol, s, s + len(chunk) - 1,
                                  ','.join(str(v) for v in chunk)))
                return out
            xg_lines = ['      INTEGER IXROW, IXR',
                        '      INTEGER XGROWT(0:%d), XGCOLT(0:%d)' % (nxc, nxc),
                        self.format_integer_data_lines(
                            'XGROWT', [xg_rows.get(c, int(pid))
                                       for c in range(nxc + 1)]),
                        self.format_integer_data_lines(
                            'XGCOLT', [xg_cols.get(c, 1)
                                       for c in range(nxc + 1)]),
                        '      INTEGER XGCFG(0:%d,%d)'
                        % (ngraphs_me, len(xg_cfg))]
            for icol, col in enumerate(xg_cfg):
                xg_lines += _data2d('XGCFG', icol + 1, col)
            xg_decl = '\n' + '\n'.join(xg_lines)
            xg_decode = ('\n      IXROW = XGROWT(CROSSUSE)'
                         '\n      IXR = XGCOLT(CROSSUSE)')
            # Slot 0 of every XGCFG column is 0, so a config this subprocess has
            # no diagram for still reads back as 0 and is skipped as before.
            confsub_j = 'XGCFG(CONFSUB(IXROW, I), IXR)'
        elif id(matrix_element) in getattr(self, '_crossgroup_base_mes', ()):
            # Cross-group (Track B) base: same defect, but this object is
            # SYMLINKED into the dependent P directories (write_crossgroup_mk),
            # so one binary serves them all and the row cannot be baked here --
            # a dependent's configs live in ITS directory's config_subproc_map,
            # and GET_CHANNEL_CUT already resolves to the dependent's genps.o.
            # Take the row from XGROW<pid>, which every directory defines for
            # itself in its own auto_dsig.f (see write_xgrow_routines): the
            # identity (our own CONFSUB row) where we are generated, the routed
            # subprocess's row composed with the crossing map in a dependent's.
            # LMAXCONFIGS is a single global maximum (Source/maxconfigs.inc,
            # symlinked), so the loop bound is the same in every directory.
            xg_decl = '\n      INTEGER XGJROW(LMAXCONFIGS)'
            xg_decode = '\n      CALL XGROW%s(CROSSUSE, XGJROW)' % pid
            confsub_j = 'XGJROW(I)'
        else:
            xg_decl, xg_decode = '', ''
            confsub_j = 'CONFSUB(%s, I)' % pid
        # ---- multi-channel weights of a matrix element that serves crossings.
        # GOODHEL is the union of the good rows of every caller, so for the
        # caller at hand some rows are rounding zeros of diagrams that cancel
        # (p p > w+ j: two rows of g u > w+ d vanish that g d~ > w+ u~ needs).
        # Their diagrams are not small, and summed into AMP2 they would skew the
        # single-diagram channel weights away from those of the uncrossed
        # output, which never evaluates such rows. Each row's AMP2 is therefore
        # kept apart (AMP2H) and only the rows above the good-helicity cut of
        # this point join AMP2, the test GOODHEL itself is trained on. With MC
        # over helicities no row sum exists (TS stays 0): the picked row counts.
        # MATRIX fills AMP2H only under SDE_STRAT 1 (its amp2_lines), so that
        # is when it is reset, every call, multi-channel or not: it no longer
        # accumulates without bound when MULTI_CHANNEL is off. Only
        # MULTI_CHANNEL with SDE_STRAT 1 reads AMP2 as accumulated (any other
        # SDE_STRAT overwrites it with GET_CHANNEL_CUT, and without
        # MULTI_CHANNEL it is not read), so the rows join AMP2 then only.
        if len(table) > 1:
            cut_decl = '\n      DOUBLE PRECISION AMP2H(MAXAMPS,NCOMB), TSSUM'
            cut_init = ('\n      IF (SDE_STRAT.EQ.1)'
                        ' AMP2H(1:NDIAGS,:) = 0D0')
            cut_amp2 = 'AMP2H(1,I)'
            cut_pass = '\n'.join([
                'C     A row dead for this caller cancels between non-small',
                'C     diagrams: keep it out of the channel weights.',
                '      IF (MULTI_CHANNEL.AND.SDE_STRAT.EQ.1) THEN',
                '        TSSUM = 0D0',
                '        DO I=1,NCOMB',
                '          TSSUM = TSSUM + DABS(TS(I))',
                '        ENDDO',
                '        DO I=1,NCOMB',
                '          IF (TSSUM.EQ.0D0.OR.'
                'DABS(TS(I)).GT.TSSUM*LIMHEL/NCOMB) THEN',
                '            DO J=1,NDIAGS',
                '              AMP2(J) = AMP2(J) + AMP2H(J,I)',
                '            ENDDO',
                '          ENDIF',
                '        ENDDO',
                '      ENDIF',
                ''])
        else:
            cut_decl, cut_init, cut_amp2, cut_pass = '', '', 'AMP2', ''
        replace_dict.update({
            'me_confsub_j': confsub_j,
            'smatrix_me_cross_decl': (
                '      INTEGER NFLAV\n'
                '      PARAMETER (NFLAV=%(nflav)d)\n'
                '      INTEGER FLAV_USE, CROSSUSE, IDENUSE, XKCR\n'
                '      INTEGER IC(NEXTERNAL), IC0(NEXTERNAL)\n'
                '      REAL*8 PUSE(0:3,NEXTERNAL)\n'
                '      INTEGER NHELUSE(NEXTERNAL,NCOMB)\n'
                '      INTEGER %(cp)sGET_SPINCOL_CROSS\n'
                '      INTEGER %(cp)sGET_IDENT_CROSS\n'
                # GOODHEL(.,FLAV_USE) is the one filter of every crossing: a
                # crossed call evaluates the same helicity configurations
                # (APPLY_CROSSING_ROWS). Each crossed index still trains it
                # over its own first MAXTRIES calls (NTRYX, rescanned by each
                # job): a massive leg's helicity zeros depend on the frame.
                # XGX is the crossed index, 0 for the base's own flavors.
                # Like NTRY, NTRYX is kept per beam orientation IM (each
                # orientation runs its own MAXTRIES scan; in vector mode the
                # first events can all share one).
                '      INTEGER NXFLAV, XGX\n'
                '      PARAMETER (NXFLAV=%(nx)d)\n'
                '      INTEGER NTRYX(2,NXFLAV)\n'
                '      DATA NTRYX/%(nx2)d*0/\n'
                # Likewise the C-parity verdict CSYMBAD is shared, and each
                # crossed index runs its own first 20 scans of it (NCSCANX).
                '      INTEGER NCSCANX(NXFLAV)\n'
                '      DATA NCSCANX/NXFLAV*0/'
                '%(xg_decl)s%(cut_decl)s'
                ) % {'nflav': nflav, 'cp': cp, 'xg_decl': xg_decl,
                     'nx': max(1, nflav * (len(table) - 1)),
                     'nx2': 2 * max(1, nflav * (len(table) - 1)),
                     'cut_decl': cut_decl},
            # Decode the crossing and build the crossed P/NHEL/IC once, before the
            # helicity loop. An unusable crossing (spin*color = 0) has a zero ME.
            'smatrix_me_cross_decode': (
                '      CROSSUSE = (IFLAV-1) / NFLAV\n'
                '      IDENUSE = %(cp)sGET_SPINCOL_CROSS(CROSSUSE)\n'
                '      IF (IDENUSE.EQ.0) THEN\n'
                '        ANS = 0D0\n'
                '        IHEL = 1\n'
                '        ICOL = 1\n'
                '        RETURN\n'
                '      ENDIF\n'
                '      DO XKCR=1,NEXTERNAL\n'
                '        IC0(XKCR) = 1\n'
                '      ENDDO\n'
                '      CALL %(cp)sAPPLY_CROSSING_ROWS(IFLAV, NCOMB, P, NHEL,\n'
                '     &   IC0, PUSE, NHELUSE, IC, FLAV_USE)\n'
                '      XGX = 0\n'
                '      IF (CROSSUSE.NE.0) THEN\n'
                '        XGX = IFLAV - NFLAV\n'
                '        NTRYX(IM,XGX) = NTRYX(IM,XGX) + 1\n'
                '      ENDIF'
                '%(xg_decode)s%(cut_init)s'
                ) % {'cp': cp, 'xg_decode': xg_decode, 'cut_init': cut_init},
            'me_flav_key': 'FLAV_USE',
            # One filter for the base and every crossing of it; the try
            # counter is the crossed index's own (MERGE picks this call's).
            'me_goodhel_test': 'GOODHEL(I,FLAV_USE,%s)' % pid,
            'me_goodhel_ntry':
                'MERGE(NTRYX(IM,MAX(XGX,1)),NTRY(IM,FLAV_USE,%s),XGX.GT.0)'
                % pid,
            'me_goodhel_set':
                '                 GOODHEL(I,FLAV_USE,%s)=.TRUE.' % pid,
            'me_matrix_args':
                'PUSE ,NHELUSE(1,I),IC,FLAV_USE,I,%s, JAMP2, IVEC' % cut_amp2,
            'me_amp2_cut': cut_pass,
            # Uncrossed keeps IDEN/BROKEN_SYM; crossed rebuilds the denominator
            # as initial spin*color (per crossing) times the identical-final
            # factor of the actual flavors (per flavor).
            'smatrix_me_iden_line': (
                'C     A crossed call is returned UNNORMALISED: it comes from the\n'
                'C     subprocess the crossing serves (a router, or the DSIG of a\n'
                'C     cross-group dependent), which divides by its own\n'
                'C     denominator for its own event row (XG_DEN). IPSEL counts\n'
                'C     the rows of THAT subprocess, so FLAVOR_ROW(:,IPSEL) above\n'
                'C     names no event row of the crossed process.\n'
                '      IF (CROSSUSE.EQ.0) THEN\n'
                '        ANS=ANS/DBLE(IDEN)*BROKEN_SYM%(pid)s(FLAVOR_FOR_SYM)\n'
                '      ENDIF'
                ) % {'pid': pid},
            'crossing_routines_me': crossing_routines,
            'me_matrix_ic_param': 'IC,',
            'me_matrix_ic_decl': '    INTEGER IC(NEXTERNAL)',
            # Helicity-recycling variant (matrix<i>_hel -> matrix<i>_optim). The
            # recycled MATRIX bakes its helicity set, each value multiplied by
            # IC like the NSF flag (hel_recycle): feeding it the crossed momenta
            # PUSE and IC evaluates the same configurations as
            # APPLY_CROSSING_ROWS gives the full MATRIX, which is exactly the
            # crossed ME -- no NHEL table (nor a helicity remap) is needed here.
            # The set must cover the rows of every crossing that enters it,
            # which gen_ximprove takes from their own helicity surveys (see
            # write_crossgroup_shared): the same rows up to the frame-dependent
            # ones of a massive leg.
            'smatrix_hel_cross_decl': (
                '      INTEGER NFLAV\n'
                '      PARAMETER (NFLAV=%(nflav)d)\n'
                '      INTEGER FLAV_USE, CROSSUSE, IDENUSE, XKCR\n'
                '      INTEGER PERM(NEXTERNAL), SGN(NEXTERNAL), IC(NEXTERNAL)\n'
                '      REAL*8 PUSE(0:3,NEXTERNAL)\n'
                '      INTEGER %(cp)sGET_SPINCOL_CROSS\n'
                '      INTEGER %(cp)sGET_IDENT_CROSS'
                '%(xg_decl)s'
                ) % {'nflav': nflav, 'cp': cp, 'xg_decl': xg_decl},
            'smatrix_hel_cross_decode': (
                '      CROSSUSE = (IFLAV-1) / NFLAV\n'
                '      IDENUSE = %(cp)sGET_SPINCOL_CROSS(CROSSUSE)\n'
                '      IF (IDENUSE.EQ.0) THEN\n'
                '        ANS = 0D0\n'
                '        IHEL = 1\n'
                '        ICOL = 1\n'
                '        RETURN\n'
                '      ENDIF\n'
                '      CALL %(cp)sGET_CROSS_PERM(IFLAV, PERM, SGN, FLAV_USE)\n'
                '      DO XKCR=1,NEXTERNAL\n'
                '        PUSE(0,XKCR) = P(0,PERM(XKCR))\n'
                '        PUSE(1,XKCR) = P(1,PERM(XKCR))\n'
                '        PUSE(2,XKCR) = P(2,PERM(XKCR))\n'
                '        PUSE(3,XKCR) = P(3,PERM(XKCR))\n'
                '        IC(XKCR) = SGN(XKCR)\n'
                '      ENDDO'
                '%(xg_decode)s'
                ) % {'cp': cp, 'xg_decode': xg_decode},
            'hel_matrix_call_args': 'PUSE ,IC, FLAV_USE, TS, AMP2, JAMP2, IVEC',
            'hel_matrix_ic_param': 'IC,',
            # C-parity de-duplication for every caller: a crossed call
            # evaluates the base rows (APPLY_CROSSING_ROWS), so the base FLIP
            # is its C-parity partner too. The verdict CSYMBAD is shared, each
            # crossed index scans it over its own first calls (NCSCANX), and a
            # mismatch found by any caller is reported to gen_ximprove (CSYM
            # BAD), which then keeps the full sum in a shared recycled optim.
            'me_csym_cross_ok': '.TRUE.',
            'hel_csym_cross_ok': '.TRUE.',
            'me_csym_nscan':
                'MERGE(NCSCANX(MAX(XGX,1)),NCSCAN(FLAV_USE,%s),XGX.GT.0)' % pid,
            'me_csym_nscan_incr': (
                '        IF (XGX.GT.0) THEN\n'
                '          NCSCANX(XGX)=NCSCANX(XGX)+1\n'
                '        ELSE\n'
                '          NCSCAN(FLAV_USE,%(p)s)=NCSCAN(FLAV_USE,%(p)s)+1\n'
                '        ENDIF' % {'p': pid}),
            'me_csym_bad_report':
                "\n              IF (init_mode) PRINT *, 'CSYM BAD: %s '" % pid,
        })

    # (decl, decode, apply) for GET_PDG_FOR_FLAVOR without crossing: FLAV_IDX_IN
    # is a bare flavor index, so there is nothing to permute or conjugate.
    PDG_CROSS_SNIPPETS_OFF = (
        'C     Generated without crossing symmetry: FLAV_IDX_IN is a\n'
        'C     plain flavor index, so the PDGs are read straight off the\n'
        'C     table.',
        '      FP_FLAV = FLAV_IDX_IN',
        """      DO FP_I = 1, NEXTERNAL
        PDGS(FP_I) = FP_PDG_TABLE(FP_I, FP_FLAV)
      ENDDO""")

    # The same three holes with crossing on. The crossing table is read in its
    # input-slot view (GET_CROSS_PINV), so the PDGs reported can never
    # disagree with the legs the matrix element actually evaluates: PERM(K) is
    # the base leg sitting in input slot K and SGN(K)=-1 marks exactly the
    # legs that swapped between the initial and the final state, which are the
    # ones the crossed process sees as their own antiparticle.
    PDG_CROSS_SNIPPETS_ON = (
        """      INTEGER FP_PERM(NEXTERNAL), FP_SGN(NEXTERNAL)
      INTEGER FP_CROSS
      INTEGER %(proc_prefix)sGET_SPINCOL_CROSS""",
        '      CALL %(proc_prefix)sGET_CROSS_PINV(FLAV_IDX_IN, FP_PERM, FP_SGN,\n'
        '     & FP_FLAV)',
        """C     A crossing with a null spin*color entry is one SMATRIX
C     itself maps to a zero matrix element (out of range, or not
C     applicable). Report no PDGs for it rather than a signature
C     that cannot be evaluated.
      FP_CROSS = (FLAV_IDX_IN-1) / NFLAV
      IF (%(proc_prefix)sGET_SPINCOL_CROSS(FP_CROSS) .EQ. 0) THEN
        RETURN
      ENDIF
      DO FP_I = 1, NEXTERNAL
        IF (FP_SGN(FP_I) .EQ. 1) THEN
          PDGS(FP_I) = FP_PDG_TABLE(FP_PERM(FP_I), FP_FLAV)
        ELSE
          PDGS(FP_I) = FP_ANTI_TABLE(FP_PERM(FP_I), FP_FLAV)
        ENDIF
      ENDDO""")

    # f2py access to one row of the crossing table (emitted with the crossing
    # routines only: GET_CROSS_PINV does not exist without them).
    F2PY_CROSSING_WRAPPER = """      SUBROUTINE PY_%(proc_prefix)sGET_CROSSING(FLAV_IDX, PINV, SGNI,
     &     FLAV_OUT)
C     The crossing FLAV_IDX selects, in the input-slot view: the
C     crossed process sees base leg PINV(K) (charge conjugated
C     when SGNI(K)=-1) in its slot K; FLAV_OUT is the base
C     flavor (0 for an index naming no crossing). See
C     GET_CROSS_PINV.
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
CF2PY INTENT(IN) :: FLAV_IDX
CF2PY INTENT(OUT) :: PINV
CF2PY INTENT(OUT) :: SGNI
CF2PY INTENT(OUT) :: FLAV_OUT
      INTEGER FLAV_IDX, FLAV_OUT
      INTEGER PINV(NEXTERNAL), SGNI(NEXTERNAL)
      CALL %(proc_prefix)sGET_CROSS_PINV(FLAV_IDX, PINV, SGNI, FLAV_OUT)
      RETURN
      END

"""

    # Copy the arguments through unchanged: same shape as the crossing block it
    # replaces, so its (single) caller does not have to know which is which.
    CROSS_PASSTHROUGH = """C     No crossing to apply: the arguments go through unchanged.
      PUSE(:,:) = P(:,:)
      %(nhel_copy)s
      ICUSE(:) = IC(:)
      DO IPART=1,N_CHANGING
        CPOS(IPART) = POS(IPART)
      ENDDO"""

    # The crossing-aware variants of the same holes. Kept here rather than in
    # the template because the template can only hold one variant per hole.
    CROSSING_SNIPPETS = {
        'smatrix_cross_decl': """C     CROSSUSE is the crossing carried by FLAV_IDX and IDENUSE
C     the initial state spin*color average of the process it
C     crosses into.
      INTEGER IDENUSE, CROSSUSE
      INTEGER %(proc_prefix)sGET_SPINCOL_CROSS
      INTEGER %(proc_prefix)sGET_IDENT_CROSS
      INTEGER %(proc_prefix)sGET_HELAVG_CROSS
C     Crossed copies of the arguments, built ONCE per SMATRIX
C     call (see the BEGIN CODE section). They are only touched
C     when a crossing is actually requested, so the uncrossed
C     path pays nothing for them.
      REAL*8 PUSE(0:3,NEXTERNAL)
      INTEGER NHELUSE(NEXTERNAL,NCOMB)
      INTEGER ICUSE(NEXTERNAL)
      INTEGER DUMFLAV
C     ONE good-helicity filter, GOODHEL(.,FLAV_USE), serves
C     every crossing: SMATRIX evaluates the same all-outgoing
C     helicity configuration of row IHEL for each of them
C     (APPLY_CROSSING_ROWS), so they share their zero rows. Each
C     extended index keeps its own try counter NTRYX and adds
C     the rows it finds while it is below it: a massive leg's
C     helicity depends on the frame, and every crossing is
C     evaluated in its own.
      INTEGER NFLAVX
      PARAMETER (NFLAVX=NFLAV*%(ncross)d)
      INTEGER NTRYX(NFLAVX)
      DATA NTRYX/NFLAVX*0/
C     Likewise the C-parity verdict CSYM(FLAV_USE) is shared: a
C     crossed call evaluates the base rows, so FLIP is its
C     partner too. Each extended index scans it over its own
C     first calls (NTRY_CSYMX).
      INTEGER NTRY_CSYMX(NFLAVX)
      DATA NTRY_CSYMX/NFLAVX*0/""",

        'smatrix_cross_decode': """C     CROSS = (FLAV_IDX-1)/NFLAV is the crossing to apply.
C     IDENUSE is 0 for a crossing that cannot be applied, whose
C     matrix element is identically zero.
      CROSSUSE = (FLAV_IDX-1) / NFLAV
      IDENUSE = %(proc_prefix)sGET_SPINCOL_CROSS(CROSSUSE)
      IF (IDENUSE.EQ.0) THEN
        ANS = 0D0
        RETURN
      ENDIF""",

        'smatrix_cross_apply': """      IF(USERHEL.EQ.-1) NTRYX(FLAV_IDX)=NTRYX(FLAV_IDX)+1
C     Apply the crossing ONCE, here, rather than once per
C     helicity: the momenta and the NSF/NSV flags move into the
C     base slots in one go (the crossing-table row is a fixed
C     slot permutation, identical for every helicity row; the
C     side-changing legs of every row are negated). When
C     CROSSUSE is 0 nothing is copied at all and the loop below
C     passes the original arrays straight through, exactly as it
C     did before crossings existed.
      IF (CROSSUSE.NE.0) THEN
        CALL %(proc_prefix)sAPPLY_CROSSING_ROWS(FLAV_IDX, NCOMB, P, NHEL,
     &   JC, PUSE, NHELUSE, ICUSE, DUMFLAV)
      ENDIF""",

        'smatrix_goodhel_gate': """C     The shared filter, open to every row while this extended
C     index trains.
                IF (GOODHEL(IHEL,FLAV_USE) .OR. NTRYX(FLAV_IDX).LT.20 .OR. USERHEL.NE.-1) THEN""",

        'smatrix_goodhel_train': """                    IF (T .NE. 0D0 .AND. .NOT.GOODHEL(IHEL,FLAV_USE)) THEN
                        GOODHEL(IHEL,FLAV_USE)=.TRUE.
                    ENDIF""",

        'smatrix_matrix_call': """                    IF (CROSSUSE.EQ.0) THEN
                      T=%(proc_prefix)sMATRIX(P ,NHEL(1,IHEL),JC(1),FLAV_USE)
                    ELSE
                      T=%(proc_prefix)sMATRIX(PUSE,NHELUSE(1,IHEL),ICUSE(1)
     &                 ,FLAV_USE)
                    ENDIF""",

        'smatrix_iden_line': """C     Uncrossed: keep the historical path untouched (IDEN
C     carries the representative's identical factor and
C     BROKEN_SYM corrects it per flavor). Crossed: BROKEN_SYM's
C     tables describe the uncrossed final state and cannot
C     express the crossed one, so rebuild the denominator
C     instead as initial state spin*color (per crossing) times
C     the identical final state factor of the actual crossed
C     flavors (per flavor).
      IF (CROSSUSE.EQ.0) THEN
        ANS=ANS/DBLE(IDEN)*%(proc_prefix)sBROKEN_SYM(FLAVOR)
      ELSE
        ANS=ANS/DBLE(IDENUSE*%(proc_prefix)sGET_IDENT_CROSS(CROSSUSE,
     &   FLAVOR))
      ENDIF""",

        'inter_rescale_decl': """      INTEGER CROSS, DCROSS, IDEN
      INTEGER %(proc_prefix)sGET_SPINCOL_CROSS
      INTEGER %(proc_prefix)sGET_IDENT_CROSS
      %(den_factor_line)s""",

        'inter_rescale_body': """      CROSS = (FLAV_IDX-1)/NFLAV
      IF (CROSS.EQ.0) THEN
C     Uncrossed: the static IDEN carries the identical-particle
C     factor of the representative flavor, so BROKEN_SYM must
C     correct it for the actual one, exactly as SMATRIX does
C     with ANS/IDEN*BROKEN_SYM.
        RESCALE = DBLE(%(proc_prefix)sBROKEN_SYM(FLAVOR))
      ELSE
C     Crossed: BROKEN_SYM's tables describe the uncrossed final
C     state and are useless here; rebuild the whole denominator
C     instead (see SMATRIX) and undo the IDEN that GET_INTER
C     divided by.
        DCROSS = %(proc_prefix)sGET_SPINCOL_CROSS(CROSS)
     &   * %(proc_prefix)sGET_IDENT_CROSS(CROSS, FLAVOR)
        IF (DCROSS.EQ.0) THEN
          RESCALE = 0D0
        ELSE
          RESCALE = DBLE(IDEN)/DBLE(DCROSS)
        ENDIF
      ENDIF""",

        'density_cross_apply': """      CALL %(proc_prefix)sAPPLY_CROSSING_TABLE(FLAV_IDX, NB_NHEL, P, NHEL,
     & IC, PUSE, NHELUSE, ICUSE, DUMFLAV)
C     POS is given in the caller's (crossed) slots while the
C     matrix element runs over the base slots; PERM(K) is the
C     caller slot sitting in base slot K (GET_CROSS_PERM), so
C     the base slot of POS is the K with PERM(K)=POS.
      CALL %(proc_prefix)sGET_CROSS_PERM(FLAV_IDX, PERM, SGN, DUMFLAV)
      DO IPART=1,N_CHANGING
        DO I=1,NEXTERNAL
          IF (PERM(I).EQ.POS(IPART)) CPOS(IPART) = I
        ENDDO
      ENDDO""",

        'allinter_cross_apply': """C     IC starts at +1 everywhere; APPLY_CROSSING flips it for
C     the legs that the crossing carried by FLAV_IDX moves
C     across.
      IC(:)=1
      CALL %(proc_prefix)sAPPLY_CROSSING(FLAV_IDX, P, NHEL, IC, PUSE,
     & NHELUSE, ICUSE, DUMFLAV)
      CALL %(proc_prefix)sGET_CROSS_PERM(FLAV_IDX, PERM, SGN, DUMFLAV)
C     NHEL follows the caller's legs, like P and POS. Base slot
C     I is caller leg PERM(I), so it takes NHEL(PERM(I)), with
C     no sign: NHEL is the physical helicity of the crossed
C     process's own leg, the view APPLY_CROSSING_TABLE takes.
      DO I = 1, NEXTERNAL
        NHELUSE(I) = NHEL(PERM(I))
      ENDDO
      DO IPART = 1, N_CHANGING
        DO I = 1, NEXTERNAL
          IF (PERM(I).EQ.POS(IPART)) CPOS(IPART) = I
        ENDDO
      ENDDO""",
    }

    def get_iden_cross_lines(self, matrix_element):
        """Return the DATA lines backing the crossing-dependent denominator.

        SMATRIX must divide by the averaging/symmetry factor of the *crossed*
        process. That factor splits in two, and the two halves must be handled
        differently:

        - the initial state spin*color average changes with the crossing (a
          gluon pulled into the initial state takes the color average from 3 to
          8) but NOT with the flavor, since every particle of a flavor group
          shares its spin and color. It is tabulated per row of the crossing
          table (XSPINCOL, see crossing_table_replace_dict).
        - the identical final state factor changes with the FLAVOR: e.g.
          d d~ > g u u~ crossed gives d g > d u u~ (nothing identical) while
          d d~ > g d d~ crossed gives d g > d d d~ (two identical d). It cannot
          be tabulated on the row alone, and the existing BROKEN_SYM cannot
          help: its tables describe the *uncrossed* final state. It is
          therefore computed at runtime by GET_IDENT_CROSS, from the
          per-particle tables below.

        The per-slot representative PDG and FLAVOR source slot GET_IDENT_CROSS
        needs follow from the row's input-slot view (GET_CROSS_PINV) applied to
        two NEXTERNAL-long base tables: IDS_BASE, the base process PDG of each
        leg, and ANTIPID_BASE, its charge conjugate (for a leg that changes
        side). Slot k then reads leg D(k), conjugated when it changed side,
        and looks up FLAVOR(D(k)); two crossed final legs are identical iff
        they share both. COUNTABLE marks the decay-block leaves this count
        skips.
        """
        tables = self.compute_crossing_tables(matrix_element)

        return '\n'.join([
            self.format_integer_data_lines('IDS_BASE', tables['ids_base']),
            self.format_integer_data_lines('ANTIPID_BASE', tables['antipid_base']),
            self.format_integer_data_lines('COUNTABLE', tables['countable'])])

    @staticmethod
    def _leaf_block_sizes(process):
        """Per core leg, the number of decay leaves it expands to.

        A decay chain's matrix element runs over the decay *leaves*, but a
        crossing acts at the *production* level: it may only permute whole
        production legs, and a decaying production leg carries its whole decay
        block (all its leaves) as one unit. This returns a list parallel to
        ``process.get('legs')`` giving each core leg's leaf count -- 1 for a
        non-decaying leg (a single leaf that a crossing may move), >1 for a
        decaying resonance (a block a crossing must never split or pull into the
        initial state). Non-decay processes get all 1s, so every downstream use
        is a no-op for them. Mirrors base_objects.get_legs_with_decays exactly:
        decays are matched to final legs in leg order, first id-match wins.
        """
        decays = list(process.get('decay_chains'))
        sizes = []
        for leg in process.get('legs'):
            if not leg.get('state') or not decays:
                sizes.append(1)
                continue
            ids = [d.get('legs')[0].get('id') for d in decays]
            if leg.get('id') in ids:
                decay = decays.pop(ids.index(leg.get('id')))
                sizes.append(len(decay.get_legs_with_decays()) - 1)
            else:
                sizes.append(1)
        return sizes

    def compute_crossing_tables(self, matrix_element):
        """The per-leg data the crossing routines of every backend rebuild a
        crossed denominator from (model-agnostic python int lists):

          'spincol_part' : per base leg, its spin*color (helicity states times
                           the size of its colour representation; conjugation
                           invariant). A crossing-table row's initial-state
                           average is the product over the legs it puts in the
                           initial slots (crossing_table.CrossingTable.spincol);
          'hel_part'     : per base leg, its number of helicity states alone
                           (crossing_table.CrossingTable.beam_helicities);
          'ids_base'     : per base leg, its PDG (merged labels as they are);
          'antipid_base' : the charge conjugate of that PDG;
          'countable'    : 1 for a single external leg, 0 for a decay-block
                           leaf, whose symmetry is resonance-level;
          'ident_resonance' : the part of the identical-final factor no
                           crossing touches;
          'nexternal', 'ninitial'.

        The fortran (get_iden_cross_lines), madmatrix (ProcessTables.h) and
        standalone_cpp exporters all read these -- countable and
        ident_resonance included -- so the backends can never disagree about
        a crossed denominator."""
        process = matrix_element.get('processes')[0]
        model = process.get('model')
        # For a decay chain the crossing acts at the production level but the
        # matrix element (and its NEXTERNAL) is over the decay *leaves*, so the
        # tables must span the leaves too: the two z of e+ e- > z z look like an
        # identical pair on the core legs, yet z > mu+ mu- and z > e+ e- make the
        # real final state non-identical (denominator 4, not 8).
        # get_legs_with_decays() is the plain legs for a non-decay process.
        legs = process.get_legs_with_decays() \
            if hasattr(process, 'get_legs_with_decays') else process.get('legs')
        nexternal = len(legs)
        leg_ids = [leg.get('id') for leg in legs]
        # polarization restricts the number of helicity states of a leg; it is
        # attached to the leg, and a crossing moves legs around, so carry it.
        polarizations = [leg.get('polarization') for leg in legs]

        # Per LEAF: the size of the production block it belongs to. A crossing
        # permutes production legs and never moves a decay-block leaf (see
        # crossing_table_inputs), so a block leaf never counts toward the
        # identical-final factor at the leaf level (that factor is resonance
        # level, see ident_resonance below), while a single leaf does.
        # Referenced through the class, not self: the C++/mg7 exporters call
        # compute_crossing_tables unbound with a non-Fortran self.
        block_size = []
        for size in ProcessExporterFortran._leaf_block_sizes(process):
            block_size.extend([size] * size)
        assert len(block_size) == nexternal, \
            'leaf block sizes %s do not span NEXTERNAL %d' % (block_size,
                                                              nexternal)
        countable = [1 if size == 1 else 0 for size in block_size]

        def particle(pdg):
            return model.get('particle_dict')[pdg]

        ninitial = len([leg for leg in legs if not leg.get('state')])

        spincol_part = []
        hel_part = []
        for slot in range(nexternal):
            pol = polarizations[slot]
            nspin = len(pol) if pol else \
                len(particle(leg_ids[slot]).get_helicity_states())
            hel_part.append(nspin)
            spincol_part.append(nspin * abs(particle(leg_ids[slot]).get('color')))
        ids_base = list(leg_ids)
        antipid_base = [particle(pid).get_anti_pdg_code() for pid in leg_ids]

        # ident_resonance: the part of the identical-final factor a crossing
        # leaves untouched. A crossing only ever permutes the single-leaf
        # (countable) legs -- decay blocks stay put -- so the crossed identical
        # factor is (n! over the crossed countable final legs) times this
        # constant. It collects everything a leaf-level count over the crossed
        # legs cannot see: identical resonances decaying identically, and the
        # identical particles locked inside each decay block. base_non_chain is
        # the identical factor of the base's own countable final legs, so
        # dividing it out of the resonance-level identical_particle_factor leaves
        # exactly that constant. For a non-decay process every final leg is
        # countable and there are no resonances, so base_non_chain equals the
        # whole identical factor and ident_resonance is 1 -- GET_IDENT_CROSS then
        # reduces to the historical plain leaf count.
        final_countable = collections.defaultdict(int)
        for slot in range(ninitial, nexternal):
            if countable[slot]:
                final_countable[(leg_ids[slot],
                                 tuple(polarizations[slot] or []))] += 1
        base_non_chain = 1
        for count in final_countable.values():
            base_non_chain *= math.factorial(count)
        identical = matrix_element.get('identical_particle_factor')
        assert identical % base_non_chain == 0, \
            'Countable identical factor %d does not divide the identical-' \
            'particle factor %d' % (base_non_chain, identical)
        ident_resonance = identical // base_non_chain

        # Sanity: for the identity, spin*color times the identical factor must
        # rebuild the static IDEN, else this and get_denominator_factor have
        # drifted apart. A decay chain's identical factor is resonance-level
        # (two z decaying the same way count once, differently not at all), so
        # it is checked through identical_particle_factor rather than a leaf
        # count; the initial spin*color (which may carry a sign from an
        # antiparticle beam in get_denominator_factor but not in the abs-based
        # spincol_part) is only required to divide IDEN.
        spincol0 = 1
        for slot in range(ninitial):
            spincol0 *= spincol_part[slot]
        if process.get('decay_chains'):
            assert matrix_element.get_denominator_factor() % spincol0 == 0, \
                'Crossing initial spin*color does not divide IDEN: ' \
                '%s vs %s' % (spincol0, matrix_element.get_denominator_factor())
        else:
            assert spincol0 * identical == \
                matrix_element.get_denominator_factor(), \
                'Crossing denominator disagrees with get_denominator_factor: ' \
                '%s*%s vs %s' % (spincol0, identical,
                                 matrix_element.get_denominator_factor())

        return {'spincol_part': spincol_part, 'hel_part': hel_part,
                'ids_base': ids_base, 'antipid_base': antipid_base,
                'countable': countable, 'ident_resonance': ident_resonance,
                'nexternal': nexternal, 'ninitial': ninitial}

    # ------------------------------------------------------------------
    # Crossing table (madgraph/iolibs/crossing_table.py): the extended flavor
    # index is K*NFLAV + FLAV, K a row of a table generated per matrix
    # element. These helpers are referenced through the class, so the C++ /
    # madmatrix exporters reuse them unbound with a non-Fortran self.
    # ------------------------------------------------------------------
    def crossing_table_inputs(self, matrix_element):
        """What a crossing table of `matrix_element` is built from: the base
        legs (decay leaves, merged labels allowed), the slots no crossing
        moves (decay-block leaves), and the recorded crossed processes as
        (process, leaf ids in their own order, diagram pairing D or None, None,
        flavors of each leaf), see crossing_table.build_table."""
        process = matrix_element.get('processes')[0]
        model = process.get('model')
        legs = process.get_legs_with_decays() \
            if hasattr(process, 'get_legs_with_decays') else process.get('legs')
        labels = tuple(leg.get('id') for leg in legs)
        nexternal = len(labels)
        ninitial = len([leg for leg in legs if not leg.get('state')])
        block_size = []
        for size in ProcessExporterFortran._leaf_block_sizes(process):
            block_size.extend([size] * size)
        fixed = tuple(slot for slot, size in enumerate(block_size) if size > 1)

        # A decay-chain base records its crossings at the PRODUCTION level,
        # but the matrix element runs over the decay leaves: re-attach the
        # base decays (they never cross) to get the crossed leaf ids.
        base_decays = process.get('decay_chains')

        def crossed_legs(proc):
            if not base_decays:
                return proc.get('legs')
            expanded = copy.copy(proc)
            expanded.set('decay_chains', base_decays)
            expanded.set('legs_with_decays', base_objects.LegList())
            return expanded.get_legs_with_decays()

        # The ids do not tell the flavors that a restricted multiparticle
        # leaves to a merged leg (bb = b b~). The legs of the decays do not
        # cross: the flavors of the base are the right ones.
        def leg_flavors(slot, leg):
            flavor = leg.get('flavor') if 'flavor' in leg else None
            if not flavor or slot in fixed:
                return None
            return frozenset(abs(f) for f in flavor)

        records = []
        crossed = matrix_element.get('crossed_processes') \
            if 'crossed_processes' in matrix_element else []
        for (proc, base_perm, crossed_perm) in crossed or []:
            dep_legs = crossed_legs(proc)
            dep = tuple(leg.get('id') for leg in dep_legs)
            seed = None
            if not base_decays:
                seed = crossing_table.pairing_from_record(base_perm,
                                                          crossed_perm)
            records.append((proc, dep, seed, None,
                            [leg_flavors(slot, leg)
                             for slot, leg in enumerate(dep_legs)]))
        return {'nexternal': nexternal, 'ninitial': ninitial,
                'labels': labels, 'fixed': fixed, 'records': records,
                'model': model}

    def crossing_base_entries(self, matrix_element, convention):
        """Every physical base row as (flav, signed PDG tuple): `flav` is the
        0-based flavor index evaluating it -- the physical flavor row for the
        standalone fortran ('rows', NFLAV from compute_flavor_masks), the
        coupling class for madevent / C++ / mg7 ('classes',
        get_external_flavors_with_iden)."""
        if convention == 'rows':
            n, pdg_flat, _anti = ProcessExporterFortran._build_flav_pdg_tables(
                self, matrix_element)
            nx = len(pdg_flat) // n if n else 0
            return [(f, tuple(pdg_flat[f * nx:(f + 1) * nx]))
                    for f in range(n)]
        _classes, class_pdgs = \
            matrix_element.get_external_flavors_with_iden(return_pdgs=True)
        return [(c, tuple(pdg)) for c, members in enumerate(list(class_pdgs))
                for pdg in members]

    def get_crossing_table(self, matrix_element, convention='rows',
                           all_applicable=False):
        """The crossing table of a FOLDING output (cached on the matrix
        element): the recorded crossed processes, every physical row served
        once, plus every applicable crossing when `all_applicable`."""
        key = (convention, bool(all_applicable),
               getattr(matrix_element, '_flavor_epoch', 0))
        cache = getattr(matrix_element, '_crossing_tables', None)
        if cache is None:
            cache = matrix_element._crossing_tables = {}
        if key not in cache:
            inputs = ProcessExporterFortran.crossing_table_inputs(
                self, matrix_element)
            cache[key] = crossing_table.build_table(
                inputs['nexternal'], inputs['ninitial'], inputs['labels'],
                ProcessExporterFortran.crossing_base_entries(
                    self, matrix_element, convention),
                inputs['records'], inputs['model'], fixed=inputs['fixed'],
                all_applicable=all_applicable)
        return cache[key]

    def madevent_crossing_table(self, matrix_element):
        """The crossing table of a madevent matrix element (coupling-class
        convention): the rows the crossing routing allocated for the
        subprocesses routed to it (partition_crossing_classes, committed
        before any matrix file is written), the identity alone when nothing is
        routed to it. Held by the exporter -- one per output -- rather than by
        the matrix element, which a later output of the same generation
        reuses and must find unchanged."""
        table = getattr(self, '_madevent_tables', {}).get(id(matrix_element))
        if table is None:
            nexternal, ninitial = matrix_element.get_nexternal_ninitial()
            table = crossing_table.CrossingTable(nexternal, ninitial)
        return table

    def crossing_table_replace_dict(self, matrix_element, table,
                                    spincol=None):
        """The matrix_standalone_crossing_v4.inc holes carrying `table`."""
        fmt = ProcessExporterFortran.format_integer_data_lines
        tables = ProcessExporterFortran.compute_crossing_tables(
            self, matrix_element)
        if spincol is None:
            spincol = table.spincol(tables['spincol_part'])
        beamhel = table.beam_helicities(tables['hel_part'])
        # Row 0 is the identity: it must give back the uncrossed
        # HELAVGFACTOR, which the crossed accessor replaces.
        assert beamhel[0] * beamhel[1] == matrix_element.get_hel_avg_factor(), \
            'Crossing helicity average disagrees with get_hel_avg_factor: ' \
            '%s vs %s' % (beamhel[:2], matrix_element.get_hel_avg_factor())
        return {
            'ncross': len(table),
            'xperm_data': fmt('XPERM', table.flat('B', 1)),
            'xsgn_data': fmt('XSGN', table.flat('SB')),
            'xpinv_data': fmt('XPINV', table.flat('D', 1)),
            'xsgni_data': fmt('XSGNI', table.flat('SD')),
            'xvalid_data': fmt('XVALID', [1 if table.valid(K) else 0
                                          for K in range(len(table))]),
            'xspincol_data': fmt('XSPINCOL', spincol),
            'xbeamhel_data': fmt('XBEAMHEL', beamhel),
        }

    def _diagram_topology_signature(self, me):
        """Per diagram number, the set of its internal propagators as
        (canonical external-leg subset, |PDG|) -- a crossing-covariant topology
        signature. A propagator is identified by the external legs whose momenta
        flow through it (a subset and its complement are the same propagator,
        hence the canonical choice of the two) TOGETHER WITH the particle running
        in it. get_s_and_t_channels numbers the propagators negative,
        external-inward; the final t-channel 'propagator' is a single external
        leg and is dropped (canonical length 1).

        The leg subsets alone are not a fine enough invariant: two diagrams can
        route the same momenta through different particles, and then they share a
        signature, the base lookup loses one of them and _crossgroup_configmap
        degrades to the identity. g g > t t~ u u~ is the standing example -- the
        gluon-exchange diagram and the one carrying the four-gluon vertex through
        its auxiliary field have identical leg subsets and differ only here.

        |PDG| and not PDG: crossing a leg between the initial and the final state
        reverses the momentum flow through every propagator on its path, which
        conjugates them. The magnitude is what is invariant under the relabelling
        -- and staying invariant is the whole point, since this signature is what
        matches a diagram to its counterpart in the crossed process.

        Returns (dict diagram_number -> frozenset of (subset, |PDG|), nexternal).
        """
        nx, nini = me.get_nexternal_ninitial()
        model = me.get('processes')[0].get('model')
        npdg = model.get_first_non_pdg()
        allset = frozenset(range(1, nx + 1))
        canon = lambda s: min(s, allset - s, key=lambda x: (len(x), sorted(x)))
        out = {}
        for diag in me.get('diagrams'):
            sch, tch = diag.get('amplitudes')[0].get_s_and_t_channels(
                nini, model, npdg)
            ext = {i: frozenset([i]) for i in range(1, nx + 1)}
            props = set()
            for vert in list(sch) + list(tch):
                legs = vert.get('legs')
                daughters = [l.get('number') for l in legs[:-1]]
                s = frozenset().union(*[ext.get(d, frozenset([d]))
                                        for d in daughters]) if daughters \
                    else frozenset()
                ext[legs[-1].get('number')] = s
                if 2 <= len(canon(s)):
                    props.add((canon(s), abs(legs[-1].get('id'))))
            out[diag.get('number')] = frozenset(props)
        return out, nx

    def _crossing_configmap(self, dep_me, base_me, D, signatures=None):
        """(cmap, None) with cmap the 1-based dependent diagram -> base diagram
        map of the same topology when the dependent's legs are fed to the base
        slots D (D[k] = base slot of dependent leg k), or (None, why) when the
        diagrams cannot be matched one to one (see _crossgroup_configmap).
        `signatures` caches _diagram_topology_signature by id(me)."""
        def signature(me):
            if signatures is None:
                return ProcessExporterFortran._diagram_topology_signature(
                    self, me)
            if id(me) not in signatures:
                signatures[id(me)] = \
                    ProcessExporterFortran._diagram_topology_signature(self, me)
            return signatures[id(me)]
        bsub, nx = signature(base_me)
        dsub, _ = signature(dep_me)
        ngraphs = len(dep_me.get('diagrams'))
        if len(base_me.get('diagrams')) != ngraphs:
            return None, ('%d diagrams against the base\'s %d'
                          % (ngraphs, len(base_me.get('diagrams'))))
        bsig = {v: k for k, v in bsub.items()}
        d2b = {k + 1: D[k] + 1 for k in range(nx)}   # dep leg -> base leg
        allset = frozenset(range(1, nx + 1))
        canon = lambda s: min(s, allset - s, key=lambda x: (len(x), sorted(x)))
        if len(bsig) != len(bsub):
            return None, ("%d of the base's %d diagrams share a topology "
                          "signature with another"
                          % (len(bsub) - len(bsig), len(bsub)))
        cmap = list(range(1, ngraphs + 1))
        for dd, ds in dsub.items():
            if not 1 <= dd <= ngraphs:
                return None, ('diagram number %d is outside 1..%d'
                              % (dd, ngraphs))
            sig = frozenset((canon(frozenset(d2b[l] for l in sub)), pdg)
                            for (sub, pdg) in ds)
            if sig in bsig:
                cmap[dd - 1] = bsig[sig]
            else:
                return None, 'diagram %d has no counterpart in the base' % dd
        if sorted(cmap) != list(range(1, ngraphs + 1)):
            return None, 'the matching is not a bijection'
        return cmap, None

    def partition_crossing_classes(self, matrix_elements, commit=False):
        """Route each subprocess *flavor* to a base matrix element via crossing.

        The crossing relates whole flavor combinations, not whole modules: a
        flavor-merged matrix element bundles flavors that cross to *different*
        bases (e.g. within a group ``u u~ > u u~`` is a crossing of ``u u > u u``
        while its module-mate ``d d~ > u u~`` is not). So the sharing that lets
        one matrix<i>.f serve several subprocesses is decided per flavor: a
        module can drop its own matrix<i>.f only when EVERY one of its flavors is
        a genuine crossing (a leg moved across) of some *base* module's flavor;
        otherwise it stays a base and keeps its own matrix<i>.f.

        Each flavor class is matched by its representative's signature, slot by
        slot: the dependent module passes its momenta in its OWN leg order, so
        the crossing must deliver exactly that order (crossing_table.solve_row
        -- any permutation, final legs reordered or not, which is what lets the
        flavour-changing ``q q~ > q' q~'`` of ``Q Q~ > Q Q~`` route off
        ``Q Q > Q Q``: a 3-cycle no I*(NEXTERNAL+1)+J code could name). The
        permutation becomes a row K of the BASE's crossing table
        (madevent_crossing_table), rows already there being preferred.

        Bases are chosen greedily in order. Returns ``(bases, routing)``:

        * ``bases``   -- the matrix_element indices that keep their own
          matrix<i>.f (their SMATRIX, driven by an extended FLAV_IDX, also serves
          the flavors routed to them).
        * ``routing`` -- a list parallel to ``matrix_elements``; ``routing[i]``
          has one ``(base_index, iflav)`` per flavor of member ``i`` (in flavor
          order), naming the base module whose ``SMATRIX`` evaluates that flavor
          and the 1-based extended ``FLAV_IDX = K*NFLAV + FLAV`` to call it
          with. A base routes each of its own flavors to itself (K = 0).

        A row is only taken when the dependent's diagrams map one to one onto
        the base's under it (_crossing_configmap): the routed call's
        multi-channel weight reads the base's AMP2 through that map, so a
        module no row maps cleanly -- a class-bundled module whose classes
        cover different diagram sets, or one with more diagrams than the base
        -- keeps its own matrix element rather than integrating mis-paired.
        Among identical legs this also picks the assignment that pairs the
        diagrams (a gluon exchange and the four-gluon auxiliary share their
        leg subsets).

        With ``commit`` the rows are stored in the bases' tables (the matrix
        files written afterwards carry them); without it nothing is changed,
        which is what a caller merely asking whether a group would route wants.
        """
        n = len(matrix_elements)
        reps, entries, inputs = [], [], []
        for me in matrix_elements:
            ent = ProcessExporterFortran.crossing_base_entries(
                self, me, 'classes')
            rep = []
            for flav0, pdg in ent:
                if flav0 == len(rep):
                    rep.append(pdg)
            reps.append(rep)
            entries.append(ent)
            inputs.append(
                ProcessExporterFortran.crossing_table_inputs(self, me))
        tables = {}

        def table_of(b):
            if b not in tables:
                tables[b] = ProcessExporterFortran.madevent_crossing_table(
                    self, matrix_elements[b]).copy()
            return tables[b]

        signatures = {}

        def accept(i, b):
            def check(perm):
                return -1 in perm.SD and ProcessExporterFortran.\
                    _crossing_configmap(self, matrix_elements[i],
                                        matrix_elements[b], perm.D,
                                        signatures)[0] is not None
            return check

        bases = []
        routing = [None] * n
        for i in range(n):
            hits = []
            coverable = bool(bases)   # nothing to route to before the first base
            for sig in reps[i]:
                hit = None
                for b in bases:
                    inp = inputs[b]
                    if len(sig) != inp['nexternal']:
                        continue
                    found = crossing_table.solve_row(
                        sig, inp['labels'], entries[b], inp['ninitial'],
                        inp['model'], fixed=inp['fixed'],
                        prefer=[row.D for row in table_of(b).rows[1:]],
                        accept=accept(i, b))
                    if found is not None:
                        hit = (b, found[0], found[1])
                        break
                if hit is None:
                    coverable = False
                    break
                hits.append(hit)
            if coverable:
                # drop i's matrix.f; route each flavor through its base's row
                routing[i] = [(b, table_of(b).add(perm) * len(reps[b])
                               + flav0 + 1) for (b, perm, flav0) in hits]
            else:
                bases.append(i)               # i keeps its own matrix.f (a base)
                routing[i] = [(i, flav0 + 1) for flav0 in range(len(reps[i]))]
        if commit:
            held = getattr(self, '_madevent_tables', None)
            if held is None:
                held = self._madevent_tables = {}
            for b, table in tables.items():
                held[id(matrix_elements[b])] = table
        return bases, routing

    def compute_crossgroup_routing(self, subproc_groups):
        """Cross-group crossing (Track B): find whole subprocess GROUPS whose
        matrix element is a crossing of another group's, so the dependent group
        can REUSE (symlink) the base group's compiled matrix element instead of
        generating and compiling its own. Used for e.g. lepton/photon beams where
        each initial state lands in its own single-process P directory and the
        crossings relate different P directories (partition_crossing_classes is
        group-agnostic -- it clusters by crossed-PDG signature -- so it is fed the
        flat list of every group's matrix elements).

        Returns a dict keyed by ``(group_enum_idx, me_idx)`` for the DEPENDENT
        members only; each value carries the base group's directory, the base
        SMATRIX's proc_id, the base matrix_element (for the COLMAP/CONFIGMAP
        remaps) and the crossed 1-based FLAV_IDX per flavor. Bases are absent
        (they keep their own matrix element). Only a dependent whose EVERY flavor
        crosses to a SINGLE base matrix element is routed; anything else keeps its
        own matrix element (so the sharing is always a clean whole-ME reuse).
        """
        if not self.opt.get('use_crossing', True):
            return {}
        # Consider only groups whose every member is a within-group BASE (no
        # router). A group that ALREADY has within-group crossing routing (the
        # hadronic p p groups where several crossings co-locate under a `j`
        # multiparticle) is left to Track A -- mixing its base(s) with those
        # routers is fragile, so it is excluded here. The lepton/photon single-
        # process groups are all bases; a p p run additionally exposes the cross-
        # P-directory crossings that within-group routing cannot reach (e.g.
        # g g > q q~ vs q q~ > g g, in their own P directories).
        flat = []                       # (group_enum_idx, me_idx, matrix_element)
        for gi, group in enumerate(subproc_groups):
            mes_g = group.get('matrix_elements')
            # A group that breaks crossing (pinned s-channel, or a perturbative
            # / loop-induced matrix element) has no crossing tables -- skip it
            # before partition_crossing_classes, which would index past the end.
            if any(self.breaks_crossing_symmetry(proc)
                   for me in mes_g for proc in me.get('processes')):
                continue
            g_bases, _ = self.partition_crossing_classes(mes_g)
            if len(g_bases) < len(mes_g):
                continue                # within-group routing -> leave to Track A
            for mi, me in enumerate(mes_g):
                flat.append((gi, mi, me))
        if not flat:
            return {}
        # A pinned s-channel does not survive crossing (see breaks_crossing_
        # symmetry): fall back to independent matrix elements.
        if any(self.breaks_crossing_symmetry(proc)
               for (_, _, me) in flat for proc in me.get('processes')):
            return {}
        mes = [me for (_, _, me) in flat]
        bases, routing = self.partition_crossing_classes(mes, commit=True)
        result = {}
        for flat_i, (gi, mi, me) in enumerate(flat):
            if flat_i in bases:
                continue
            route = routing[flat_i]                 # per flavor: (base_flat, iflav)
            base_flats = set(bflat for (bflat, _) in route)
            if len(base_flats) != 1:
                # flavors cross to different bases (a merged group): no single ME
                # to symlink, keep this member's own matrix element.
                continue
            base_gi, base_mi, base_me = flat[base_flats.pop()]
            base_group = subproc_groups[base_gi]
            result[(gi, mi)] = {
                'base_dir': 'P%d_%s' % (base_group.get('number'),
                                        base_group.get('name')),
                'base_proc_id': base_mi + 1,
                'base_me': base_me,
                'flav_idx': [iflav for (_, iflav) in route],
            }
        return result

    @staticmethod
    def format_integer_data_lines(name, values, per_line=10):
        """Emit 'DATA (name(I),I=a,b) /.../' lines for a 0-based table."""
        lines = []
        for start in range(0, len(values), per_line):
            chunk = values[start:start + per_line]
            lines.append('      DATA (%s(I),I=%d,%d) /%s/' %
                         (name, start, start + len(chunk) - 1,
                          ','.join(str(value) for value in chunk)))
        return '\n'.join(lines)

    def get_icolamp_lines(self, mapconfigs, matrix_element, num_matrix_element):
        """Return the ICOLAMP matrix, showing which JAMPs contribute to
        which configs (diagrams)."""

        ret_list = []

        booldict = {False: ".false.", True: ".true."}

        if not matrix_element.get('color_basis'):
            # No color, so only one color factor. Simply write a ".true." 
            # for each config (i.e., each diagram with only 3 particle
            # vertices
            configs = len(mapconfigs)
            ret_list.append("DATA(icolamp(1,i,%d),i=1,%d)/%s/" % \
                            (num_matrix_element, configs,
                             ','.join([".true." for i in range(configs)])))
            return ret_list


        # There is a color basis - create a list showing which JAMPs have
        # contributions to which configs

        # Only want to include leading color flows, so find max_Nc. This is
        # about color flows, so always the trace basis
        color_basis = matrix_element.get('color_basis').get_flow_basis()

        # We don't want to include the power of Nc's which come from the potential
        # loop color trace (i.e. in the case of a closed fermion loop for example)
        # so we subtract it here when computing max_Nc
        max_Nc = max(sum([[(v[4]-v[5]) for v in val] for val in
                                                      color_basis.values()],[]))

        # Crate dictionary between diagram number and JAMP number
        diag_jamp = {}
        for ijamp, col_basis_elem in \
                enumerate(sorted(color_basis.keys())):
            for diag_tuple in color_basis[col_basis_elem]:
                # Only use color flows with Nc == max_Nc. However, notice that
                # we don't want to include the Nc power coming from the loop
                # in this counting.
                if (diag_tuple[4]-diag_tuple[5]) == max_Nc:
                    diag_num = diag_tuple[0] + 1
                    # Add this JAMP number to this diag_num
                    diag_jamp[diag_num] = diag_jamp.setdefault(diag_num, []) + \
                                          [ijamp+1]
                else:
                    self.proc_characteristic['single_color'] = False

        colamps = ijamp + 1
        for iconfig, num_diag in enumerate(mapconfigs):        
            if num_diag == 0:
                continue

            # List of True or False 
            try:
                bool_list = [(i + 1 in diag_jamp[num_diag]) for i in range(colamps)]
            except:
                bool_list = [False] * colamps
            # Add line
            ret_list.append("DATA(icolamp(i,%d,%d),i=1,%d)/%s/" % \
                                (iconfig+1, num_matrix_element, colamps,
                                 ','.join(["%s" % booldict[b] for b in \
                                           bool_list])))

        return ret_list

    @staticmethod
    def get_multi_channel_dictionary(diagrams, config_map): 
        """diagrams should be from matrix_element.get('diagrams')"""


        config_to_diag_dict = {}
        if config_map:
            # In this case, we need to sum up all amplitudes that have
            # identical topologies, as given by the config_map (which
            # gives the topology/config for each of the diagrams
            # Combine the diagrams with identical topologies
            for idiag, diag in enumerate(diagrams):
                if config_map[idiag] == 0:
                    continue
                try:
                    config_to_diag_dict[config_map[idiag]].append(idiag)
                except KeyError:
                    config_to_diag_dict[config_map[idiag]] = [idiag]
        else:
            # Get minimum legs in a vertex
            vert_list = [max(diag.get_vertex_leg_numbers()) for diag in \
                diagrams if diag.get_vertex_leg_numbers()!=[]]
            minvert = min(vert_list) if vert_list!=[] else 0

            for idiag, diag in enumerate(diagrams):
                # Ignore any diagrams with 4-particle vertices.
                if diag.get_vertex_leg_numbers()!=[] and max(diag.get_vertex_leg_numbers()) > minvert:
                    continue
                config_to_diag_dict[config_map[idiag]] = [idiag]

        return  config_to_diag_dict


    @staticmethod
    def get_amplitude_slot_map(matrix_element):
        """{amplitude number: AMP entry} when the AMP array is recycled, else
        None. See HelasMatrixElement.get_amplitude_slots -- the writer emits
        each amplitude into its entry, so everything reading AMP afterwards
        has to go through the same map."""

        if not isinstance(matrix_element, helas_objects.HelasMatrixElement):
            return None
        if not matrix_element.get_quartic_amplitude_merges():
            return None
        return matrix_element.get_amplitude_slots()[0]

    @classmethod
    def map_color_amplitudes(cls, matrix_element, color_amplitudes):
        """The colour amplitudes with the amplitude numbers replaced by the
        AMP entries they were written into."""

        slots = cls.get_amplitude_slot_map(matrix_element)
        if slots is None:
            return color_amplitudes
        return [[(coeff, slots[number]) for coeff, number in col_amp]
                for col_amp in color_amplitudes]

    def get_amp2_lines(self, matrix_element, config_map = [], replace_dict=None):
        """Return the amp2(i) = sum(amp for diag(i))^2 lines"""

        nexternal, ninitial = matrix_element.get_nexternal_ninitial()
        # Get minimum legs in a vertex
        vert_list = [max(diag.get_vertex_leg_numbers()) for diag in \
                     matrix_element.get('diagrams') if diag.get_vertex_leg_numbers()!=[]]
        minvert = min(vert_list) if vert_list!=[] else 0

        ret_lines = []
        if config_map:
            # In this case, we need to sum up all amplitudes that have
            # identical topologies, as given by the config_map (which
            # gives the topology/config for each of the diagrams
            diagrams = matrix_element.get('diagrams')
            config_to_diag_dict = self.get_multi_channel_dictionary(diagrams, config_map)
            # Write out the AMP2s summing squares of amplitudes belonging
            # to eiher the same diagram or different diagrams with
            # identical propagator properties.  Note that we need to use
            # AMP2 number corresponding to the first diagram number used
            # for that AMP2.
            
            for config in sorted(config_to_diag_dict.keys()):

                line = "AMP2(%(num)d)=AMP2(%(num)d)+" % \
                       {"num": (config_to_diag_dict[config][0] + 1)}

                slots = self.get_amplitude_slot_map(matrix_element)
                # a P-wave bound state: the amplitude is a dual number and
                # only its top component is the physical one
                amp_addon = "%COMP(2**NPWAVE-1)" if aloha.dual_mode else ""
                amp = "+".join(["AMP(%(num)d)%(addon)s" %
                                {"num": slots[a.get('number')] if slots
                                 else a.get('number'),
                                 "addon": amp_addon} for a in \
                                  sum([diagrams[idiag].get('amplitudes') for \
                                       idiag in config_to_diag_dict[config]], [])])
                
                # Not using \sum |M|^2 anymore since this creates troubles
                # when ckm is not diagonal due to the JIM mechanism.
                if '+' in amp:
                    amp = "(%s)*dconjg(%s)" % (amp, amp)
                else:
                    amp = "%s*dconjg(%s)" % (amp, amp)
                
                line =  line + "%s" % (amp)
                #line += " * get_channel_cut(p, %s) " % (config)
                ret_lines.append(line)
        else:
            for idiag, diag in enumerate(matrix_element.get('diagrams')):
                # Ignore any diagrams with 4-particle vertices.
                if diag.get_vertex_leg_numbers()!=[] and max(diag.get_vertex_leg_numbers()) > minvert:
                    continue
                # Now write out the expression for AMP2, meaning the sum of
                # squared amplitudes belonging to the same diagram
                line = "AMP2(%(num)d)=AMP2(%(num)d)+" % {"num": (idiag + 1)}
                line += "+".join(["AMP(%(num)d)*dconjg(AMP(%(num)d))" % \
                                  {"num": a.get('number')} for a in \
                                  diag.get('amplitudes')])
                ret_lines.append(line)

        return ret_lines

    #===========================================================================
    # Returns the data statements initializing the coeffictients for the JAMP
    # decomposition. It is used when the JAMP initialization is decided to be 
    # done through big arrays containing the projection coefficients.
    #===========================================================================    
    def get_JAMP_coefs(self, color_amplitudes, color_basis=None, tag_letter="",\
                       n=50, Nc_value=3):
        """This functions return the lines defining the DATA statement setting
        the coefficients building the JAMPS out of the AMPS. Split rows in
        bunches of size n.
        One can specify the color_basis from which the color amplitudes originates
        so that there are commentaries telling what color structure each JAMP
        corresponds to."""
        
        if(not isinstance(color_amplitudes,list) or 
           not (color_amplitudes and isinstance(color_amplitudes[0],list))):
                raise MadGraph5Error("Incorrect col_amps argument passed to get_JAMP_coefs")

        res_list = []
        my_cs = color.ColorString()
        for index, coeff_list in enumerate(color_amplitudes):
            # Create the list of the complete numerical coefficient.
            coefs_list=[coefficient[0][0]*coefficient[0][1]*\
                        (fractions.Fraction(Nc_value)**coefficient[0][3]) for \
                        coefficient in coeff_list]
            # Create the list of the numbers of the contributing amplitudes.
            # Multiply by -1 for those which have an imaginary coefficient.
            ampnumbers_list=[coefficient[1]*(-1 if coefficient[0][2] else 1) \
                              for coefficient in coeff_list]
            # Find the common denominator.  
            commondenom=abs(reduce(math.gcd, coefs_list).denominator)
            num_list=[(coefficient*commondenom).numerator \
                      for coefficient in coefs_list]
            res_list.append("DATA NCONTRIBAMPS%s(%i)/%i/"%(tag_letter,\
                                                         index+1,len(num_list)))
            res_list.append("DATA DENOMCCOEF%s(%i)/%i/"%(tag_letter,\
                                                         index+1,commondenom))
            if color_basis:
                my_cs.from_immutable(sorted(color_basis.keys())[index])
                res_list.append("C %s" % repr(my_cs))
            for k in range(0, len(num_list), n):
                res_list.append("DATA (NUMCCOEF%s(%3r,i),i=%6r,%6r) /%s/" % \
                    (tag_letter,index + 1, k + 1, min(k + n, len(num_list)),
                                 ','.join(["%6r" % i for i in num_list[k:k + n]])))
                res_list.append("DATA (AMPNUMBERS%s(%3r,i),i=%6r,%6r) /%s/" % \
                    (tag_letter,index + 1, k + 1, min(k + n, len(num_list)),
                                 ','.join(["%6r" % i for i in ampnumbers_list[k:k + n]])))
                pass
        return res_list


    def get_JAMP_lines_split_order(self, col_amps, split_order_amps, 
          split_order_names=None, JAMP_format="JAMP(%s,{0})", AMP_format="AMP(%s)",
          orbit=False, proc_prefix='', AMP_format_addon=""):
        """Return the JAMP = sum(fermionfactor * AMP(i)) lines from col_amps 
        defined as a matrix element or directly as a color_amplitudes dictionary.
        The split_order_amps specifies the group of amplitudes sharing the same
        amplitude orders which should be put in together in a given set of JAMPS.
        The split_order_amps is supposed to have the format of the second output 
        of the function get_split_orders_mapping function in helas_objects.py.
        The split_order_names is optional (it should correspond to the process
        'split_orders' attribute) and only present to provide comments in the
        JAMP definitions in the code."""

        # Let the user call get_JAMP_lines_split_order directly from a 
        error_msg="Malformed '%s' argument passed to the "+\
                 "get_JAMP_lines_split_order function: %s"%str(split_order_amps)
        if(isinstance(col_amps,helas_objects.HelasMatrixElement)):
            color_amplitudes=self.map_color_amplitudes(
                col_amps, col_amps.get_color_amplitudes())
        elif(isinstance(col_amps,list)):
            if(col_amps and isinstance(col_amps[0],list)):
                color_amplitudes=col_amps
            else:
                raise MadGraph5Error(error_msg%'col_amps')
        else:
            raise MadGraph5Error(error_msg%'col_amps')
        
        # Verify the sanity of the split_order_amps and split_order_names args
        if isinstance(split_order_amps,list):
            for elem in split_order_amps:
                if len(elem)!=2:
                    raise MadGraph5Error(error_msg%'split_order_amps')
                # Check the first element of the two lists to make sure they are
                # integers, although in principle they should all be integers.
                if not isinstance(elem[0],tuple) or \
                   not isinstance(elem[1],tuple) or \
                   not isinstance(elem[0][0],int) or \
                   not isinstance(elem[1][0],int):
                    raise MadGraph5Error(error_msg%'split_order_amps')
        else:
            raise MadGraph5Error(error_msg%'split_order_amps')
        
        if not split_order_names is None:
            if isinstance(split_order_names,list):
                # Should specify the same number of names as there are elements
                # in the key of the split_order_amps.
                if len(split_order_names)!=len(split_order_amps[0][0]):
                    raise MadGraph5Error(error_msg%'split_order_names')
                # Check the first element of the list to be a string
                if not isinstance(split_order_names[0],str):
                    raise MadGraph5Error(error_msg%'split_order_names')                    
            else:
                raise MadGraph5Error(error_msg%'split_order_names')                
        
        # Now scan all contributing orders to be individually computed and 
        # construct the list of color_amplitudes for JAMP to be constructed
        # accordingly.
        res_list=[]
        max_tmp = 0
        for i, amp_order in enumerate(split_order_amps):
            col_amps_order = []
            for jamp in color_amplitudes:
                col_amps_order.append([col_amp for col_amp in jamp if col_amp[1] in amp_order[1]])
            if split_order_names:
                res_list.append('C JAMPs contributing to orders '+' '.join(
                              ['%s=%i'%order for order in zip(split_order_names,
                                                                amp_order[0])]))
            if self.opt['export_format'] in ['madloop_matchbox']:
                res_list.extend(self.get_JAMP_lines(col_amps_order,
                                   JAMP_format=JAMP_format.format(str(i+1)),
                                   AMP_format=AMP_format+AMP_format_addon,
                                   JAMP_formatLC="LN"+JAMP_format.format(str(i+1)))[0])
            else:
                # Only one set of definitions fits in the arrays the
                # template declares, so the orbit version is only used when
                # there is a single order to compute.
                toadd, nb_tmp = self.get_JAMP_lines(col_amps_order,
                                   JAMP_format=JAMP_format.format(str(i+1)),
                                   AMP_format=AMP_format+AMP_format_addon,
                                   orbit=orbit and len(split_order_amps) == 1,
                                   proc_prefix=proc_prefix,
                                   symmetry_source=col_amps if isinstance(
                                       col_amps,
                                       helas_objects.HelasMatrixElement) else None)
                res_list.extend(toadd)
                max_tmp = max(max_tmp, nb_tmp)         

        return res_list, max_tmp


    def get_JAMP_lines(self, col_amps, JAMP_format="JAMP(%s)", AMP_format="AMP(%s)",
                       split=-1, orbit=False, proc_prefix='',
                       symmetry_source=None):
        """Return the JAMP = sum(fermionfactor * AMP(i)) lines from col_amps
        defined as a matrix element or directly as a color_amplitudes dictionary,
        Jamp_formatLC should be define to allow to add LeadingColor computation
        (useful for MatchBox)
        The split argument defines how the JAMP lines should be split in order
        not to be too long.
        With orbit on, the common sub-expressions are looked for in a way which
        respects the permutations leaving the color basis invariant, so that
        they can be written as one recipe per orbit (see optimise_jamp)."""

        # Let the user call get_JAMP_lines directly from a MatrixElement or from
        # the color amplitudes lists.
        if(isinstance(col_amps,helas_objects.HelasMatrixElement)):
            color_amplitudes=self.map_color_amplitudes(
                col_amps, col_amps.get_color_amplitudes())
        elif(isinstance(col_amps,list)):
            if(col_amps and isinstance(col_amps[0],list)):
                color_amplitudes=col_amps
            else:
                raise MadGraph5Error("Incorrect col_amps argument passed to get_JAMP_lines")
        else:
            raise MadGraph5Error("Incorrect col_amps argument passed to get_JAMP_lines")

        # the coefficient matrix the optimisation below works on, built once
        # from the same color amplitudes the expanded lines are written from
        all_element = self.jamp_matrix(color_amplitudes)
        res_list = []
        for i, coeff_list in enumerate(color_amplitudes):
            # It might happen that coeff_list is empty if this function was
            # called from get_JAMP_lines_split_order (i.e. if some color flow
            # does not contribute at all for a given order).
            # In this case we simply set it to 0.
            if coeff_list==[]:
                res_list.append(((JAMP_format+"=0D0") % str(i + 1)))
                continue
            # Break the JAMP definition into 'n=split' pieces to avoid having
            # arbitrarily long lines.
            first=True
            n = (len(coeff_list)+1 if split<=0 else split) 
            while coeff_list!=[]:
                coefs=coeff_list[:n]
                coeff_list=coeff_list[n:]
                res = ((JAMP_format+"=") % str(i + 1)) + \
                      ((JAMP_format % str(i + 1)) if not first and split>0 else '')

                first=False
                # Optimization: if all contributions to that color basis element have
                # the same coefficient (up to a sign), put it in front
                list_fracs = [abs(coefficient[0][1]) for coefficient in coefs]
                common_factor = False
                diff_fracs = misc.make_unique(list_fracs)
                if len(diff_fracs) == 1 and abs(diff_fracs[0]) != 1:
                    common_factor = True
                    global_factor = diff_fracs[0]
                    res = res + '%s(' % self.coeff(1, global_factor, False, 0)
                
                # loop for JAMP
                for (coefficient, amp_number) in coefs:
                    if not coefficient:
                        continue
                    if common_factor:
                        res = res + ("%s" + AMP_format) % \
                                                   (self.coeff(coefficient[0],
                                                   coefficient[1] / abs(coefficient[1]),
                                                   coefficient[2],
                                                   coefficient[3]),
                                                   str(amp_number))
                    else:
                        res = res + ("%s" + AMP_format) % (self.coeff(coefficient[0],
                                                   coefficient[1],
                                                   coefficient[2],
                                                   coefficient[3]),
                                                   str(amp_number))
    
                if common_factor:
                    res = res + ')'
                res_list.append(res)
        
        if not self.jamp_optim_enabled():
            return res_list, 0
        else:
            saved = list(res_list)

        if len(all_element) > 1000:
            logger.info("Computing Color-Flow optimization [%s term]", len(all_element))
            start_time = time.time()
        else:
            start_time = 0

        res_list = []

        self.myjamp_count = 0
        # The optimisation itself is language neutral (see jamp_optimiser); it
        # is run one step at a time here rather than through
        # optimise_jamp_matrix because the color basis symmetry has to be read
        # off the matrix once the phase has been taken out of it.
        phase = self.jamp_walk_integers(all_element)
        self.jamp_orbits = None
        # the color basis is read from the matrix element, which is not always
        # what is passed here: the split order version hands over one list of
        # color amplitudes per order and says where they came from
        symmetry = self.get_jamp_symmetry(
                        col_amps if symmetry_source is None else symmetry_source,
                        all_element) if orbit and self.jamp_orbit else None
        new_mat, defs = self.optimise_jamp(all_element, symmetry=symmetry)
        self.jamp_apply_phase(new_mat, phase)
        if start_time:
            logger.info("Color-Flow passed to %s term in %ss. Introduce %i contraction", len(new_mat), int(time.time()-start_time), len(defs))

        
        #misc.sprint("number of iteration", self.myjamp_count)
        def format(frac):
            if isinstance(frac, fractions.Fraction):
                if frac.denominator == 1:
                    return str(frac.numerator)
                else:
                    return "%id0/%id0" % (frac.numerator, frac.denominator)
            elif frac.real == frac:
                #misc.sprint(frac.real, frac)
                # +0.0 drops the sign of negative zeros, which depends on the python version
                return ('%.15e' % (frac.real + 0.0)).replace('e','d')
                #str(float(frac.real)).replace('e','d')
            else:
                return ('(%.15e,%.15e)' % (frac.real + 0.0, frac.imag + 0.0)).replace('e','d')
                #str(frac).replace('e','d').replace('j','*imag1')
                
        
        
        # One recipe per orbit rather than one line per definition, when the
        # symmetry allows it and there are enough definitions for the routine
        # rebuilding them to be worth its own code.
        recipes = None
        if symmetry and len(defs) >= self.jamp_orbit_min_def \
                    and self.jamp_tables_allowed():
            nb_amp = (col_amps if symmetry_source is None
                      else symmetry_source).get_number_of_amplitudes()
            if self.jamp_emit == 'tables':
                recipes = self.jamp_orbit_tables(defs, nb_amp)
            else:
                recipes = self.jamp_orbit_recipes(defs, nb_amp)
        self.jamp_recipes = recipes

        if recipes:
            buffer = self.jamp_buffer()
            tmp_name = lambda k: "%s(NGRAPHS+%d)" % (buffer, k)
            defs = recipes['defs']
            res_list.append("C     The definitions below come in orbits of the")
            res_list.append("C     permutations leaving the color basis")
            res_list.append("C     invariant: all of an orbit are the same")
            res_list.append("C     recipe with the amplitudes permuted, so")
            res_list.append("C     only their operands differ. INIT_JAMP works")
            res_list.append("C     those out once, from one recipe per orbit.")
            if recipes.get('recipes'):
                res_list.append(" CALL %sINIT_JAMP()" % proc_prefix)
                res_list.append(" DO ITMP = 1, NB_TMP_JAMP")
                res_list.append("   AMP(NGRAPHS+ITMP) = AMP(TMP_JAMP_A(ITMP))"
                                " + TMP_JAMP_F(ITMP)*AMP(TMP_JAMP_B(ITMP))")
                res_list.append(" ENDDO")
            else:
                if self.jamp_gather:
                    res_list.append("C     the amplitudes of this helicity are")
                    res_list.append("C     read into one array first, so that")
                    res_list.append("C     the definitions below take both")
                    res_list.append("C     their operands from the same place")
                    res_list.append(" DO ITMP = 1, NGRAPHS")
                    res_list.append("   %s(ITMP) = AMP(ITMP)" % buffer)
                    res_list.append(" ENDDO")
                res_list.append("C     the definitions of one level use none")
                res_list.append("C     of each other, so they are sorted by")
                res_list.append("C     the factor in front of the second")
                res_list.append("C     operand and only the last group of")
                res_list.append("C     each level has to multiply")
                res_list.append(" DO ILEV = 1, NB_LEVEL")
                res_list.append("   DO ITMP = TMP_JAMP_L(5*ILEV-4),"
                                " TMP_JAMP_L(5*ILEV-3)")
                res_list.append("     %s(NGRAPHS+ITMP) = %s(TMP_JAMP_A(ITMP))"
                                " + %s(TMP_JAMP_B(ITMP))"
                                % (buffer, buffer, buffer))
                res_list.append("   ENDDO")
                res_list.append("   DO ITMP = TMP_JAMP_L(5*ILEV-3)+1,"
                                " TMP_JAMP_L(5*ILEV-2)")
                res_list.append("     %s(NGRAPHS+ITMP) = %s(TMP_JAMP_A(ITMP))"
                                " - %s(TMP_JAMP_B(ITMP))"
                                % (buffer, buffer, buffer))
                res_list.append("   ENDDO")
                res_list.append("   DO ITMP = TMP_JAMP_L(5*ILEV-2)+1,"
                                " TMP_JAMP_L(5*ILEV-1)")
                res_list.append("     %s(NGRAPHS+ITMP) = %s(TMP_JAMP_A(ITMP))"
                                " + TMP_JAMP_F(TMP_JAMP_L(5*ILEV)+ITMP"
                                "-TMP_JAMP_L(5*ILEV-2))"
                                "*%s(TMP_JAMP_B(ITMP))"
                                % (buffer, buffer, buffer))
                res_list.append("   ENDDO")
                res_list.append(" ENDDO")
        else:
            tmp_name = lambda k: "TMP_JAMP(%d)" % k
            for i, amp1, amp2, frac, nb in defs:
                if amp1 > 0:
                    amp1 = AMP_format % amp1
                else:
                    amp1 = tmp_name(-amp1)
                if amp2 > 0:
                    amp2 = AMP_format % amp2
                else:
                    amp2 = tmp_name(-amp2)

                if frac not in  [1., -1]:
                    res_list.append(' TMP_JAMP(%d) = %s + (%s) * %s ! used %d times' % (i,amp1, format(frac), amp2, nb))
                elif frac == 1.:
                    res_list.append(' TMP_JAMP(%d) = %s +  %s ! used %d times' % (i,amp1, amp2, nb))
                else:
                    res_list.append(' TMP_JAMP(%d) = %s - %s ! used %d times' % (i,amp1, amp2, nb))

        jamp_res = collections.defaultdict(list)
        max_jamp=0
        for (jamp, var), factor in new_mat.items():
            if var > 0:
                name = ("%s(%%s)" % self.jamp_buffer()) % var \
                       if (recipes and self.jamp_gather) else AMP_format % var
            else:
                if recipes and recipes.get('factor_of'):
                    # the definitions were renumbered, and one of them can be
                    # the opposite of the one the optimisation had
                    where, scale = recipes['factor_of'][-var]
                    factor, var = factor * scale, -where
                name = tmp_name(-var)
            if factor not in [1.]:
                jamp_res[jamp].append("(%s)*%s" % (format(factor), name))
            elif factor ==1:
                jamp_res[jamp].append("%s" % (name))
            max_jamp = max(max_jamp, jamp)
        
        
        for i in range(1,max_jamp+1):
            name = JAMP_format % i
            if not jamp_res[i]:
                res_list.append(" %s = 0d0" %(name))
            else:
                res_list.append(" %s = %s" %(name, '+'.join(jamp_res[i])))

        return res_list, len(defs)


    def jamp_orbit_recipes(self, defs, nb_amp):
        """Describe the definitions by one recipe per orbit: the amplitude
        permutations, the first definition of every orbit, and the definitions
        renumbered so that walking each orbit breadth first from its recipe,
        with those permutations in that order, hands them out in that very
        order. The generated code walks them the same way, so it only needs
        the recipes.

        Returns None when the definitions cannot be described this way, and
        the caller then writes them out one by one as before."""

        orbits = self.jamp_orbits
        if not orbits or not defs:
            return None
        actions = orbits['actions']
        nb_orbit = orbits['nb_orbit']

        # Every factor has to be a power of i. They then form a group of four
        # elements, so the walk can carry them as an exponent modulo four and
        # stays integer arithmetic whatever the process.
        for one_def in defs:
            if self.jamp_i_power(one_def[3]) is None:
                return None
        for action in actions:
            for column, (_image, factor) in action.items():
                if column < 0 and self.jamp_i_power(factor) is None:
                    return None

        # first definition of every orbit
        first = [0] * nb_orbit
        for (orbit, parent, _permutation), one_def in zip(orbits['tree'], defs):
            if not parent:
                first[orbit] = one_def[0]

        # the permutations which are really needed to reach every definition
        # of every orbit: each of them costs one table of amplitude indices
        chosen = []
        rest = list(range(len(actions)))
        while self.jamp_orbit_reach(actions, chosen, first) < len(defs):
            best, best_gain = None, -1
            for position in rest:
                gain = self.jamp_orbit_reach(actions, chosen + [position],
                                             first)
                if gain > best_gain:
                    best, best_gain = position, gain
            if best is None:
                return None
            chosen.append(best)
            rest.remove(best)

        replay = self.jamp_orbit_replay(defs, first, chosen)
        while replay is None and rest:
            # the permutations kept do not reach every definition after all
            chosen.append(rest.pop(0))
            replay = self.jamp_orbit_replay(defs, first, chosen)
        if replay is None:
            return None
        new_defs, recipes, factor_of = replay

        permutations = []
        for permutation in chosen:
            action = orbits['symmetry']['actions'][permutation]
            row = [0] * nb_amp
            for amp, (image, sign) in action.items():
                row[amp - 1] = image if sign > 0 else -image
            if any(value == 0 for value in row):
                return None
            permutations.append(row)

        # an odd power of i anywhere means the factor in front of the second
        # operand is not real, and the array holding it has to be complex
        complex_factor = any(recipe[2] % 2 for recipe in recipes) or \
                         any(self.jamp_i_power(one[3]) % 2 for one in new_defs)
        return {'permutations': permutations, 'recipes': recipes,
                'defs': new_defs, 'nb_amp': nb_amp, 'factor_of': factor_of,
                'complex_factor': complex_factor}

    @staticmethod
    def jamp_hash_size(nb_def):
        """A prime comfortably larger than twice the number of definitions:
        the routine which rebuilds them looks the operand pairs up in a table
        of that size with linear probing."""

        candidate = 2 * nb_def + 101
        while True:
            candidate += 1
            for divisor in range(2, int(candidate ** 0.5) + 1):
                if candidate % divisor == 0:
                    break
            else:
                return candidate

    def jamp_orbit_tables(self, defs, nb_amp):
        """Describe the definitions by the plain list of their operands, to be
        written out as DATA. This is the same loop as the recipes drive, only
        with the table read from the source instead of rebuilt, so no factor is
        out of reach.

        The definitions introduced together carry no dependency, so inside each
        of those groups they are sorted by the factor in front of the second
        operand: the ones adding it, then the ones subtracting it, then the
        rest. The loop then runs over each group with the factor built in and
        only the last one has to multiply."""

        if not defs:
            return None
        by_index = dict((one[0], one) for one in defs)
        levels = self.jamp_definition_levels(defs)
        order, bounds, nb_general = [], [], 0
        for level in levels:
            group = [[], [], []]
            for index in level:
                ratio = complex(by_index[index][3])
                group[0 if ratio == 1 else 1 if ratio == -1 else 2]\
                                                             .append(index)
            start = len(order)
            order += group[0] + group[1] + group[2]
            # first, last of the adding group, last of the subtracting group,
            # last of the rest, and where the factors of that rest start
            bounds.append((start + 1, start + len(group[0]),
                           start + len(group[0]) + len(group[1]), len(order),
                           nb_general))
            nb_general += len(group[2])
        renumber = dict((old, new + 1) for new, old in enumerate(order))

        new_defs = []
        for old in order:
            _k, left, right, ratio, count = by_index[old]
            left = -renumber[-left] if left < 0 else left
            right = -renumber[-right] if right < 0 else right
            new_defs.append((renumber[old], left, right, ratio, count))

        # only the definitions of the third group ever read the factor array
        general = [one for level in bounds
                   for one in range(level[2] + 1, level[3] + 1)]
        return {'defs': new_defs, 'nb_amp': nb_amp, 'recipes': [],
                'bounds': bounds, 'general': general,
                'factor_of': dict((old, (new, 1))
                                  for old, new in renumber.items()),
                'complex_factor': any(complex(new_defs[one - 1][3]).imag
                                      for one in general)}

    @staticmethod
    def jamp_number_data_lines(name, values, per_line, var='IJMP'):
        """DATA statements filling one array with the given constants."""

        lines = []
        for start in range(0, len(values), per_line):
            chunk = values[start:start + per_line]
            lines.append("      DATA (%s(%s),%s=%d,%d) /%s/" %
                         (name, var, var, start + 1, start + len(chunk),
                          ','.join(chunk)))
        return lines

    def get_jamp_table_lines(self, recipes, proc_prefix):
        """Declarations and DATA for the operand tables."""

        nb_def = len(recipes['defs'])
        nb_amp = recipes['nb_amp']

        def where(column):
            return column if column > 0 else nb_amp - column

        left = [where(one[1]) for one in recipes['defs']]
        right = [where(one[2]) for one in recipes['defs']]
        general = recipes['general']
        if recipes['complex_factor']:
            factor = ['(%s,%s)' %
                      (self.jamp_number(complex(recipes['defs'][one-1][3]).real),
                       self.jamp_number(complex(recipes['defs'][one-1][3]).imag))
                      for one in general]
        else:
            factor = [self.jamp_number(complex(recipes['defs'][one-1][3]).real)
                      for one in general]

        bounds = recipes['bounds']
        lines = [
            "      INTEGER ITMP, ILEV",
            "C     IJMP is the loop variable of the DATA statements below",
            "      INTEGER IJMP",
            "      INTEGER NB_TMP_JAMP, NB_LEVEL, NB_GENERAL",
            "      PARAMETER (NB_TMP_JAMP=%d)" % nb_def,
            "      PARAMETER (NB_LEVEL=%d)" % len(bounds),
            "      PARAMETER (NB_GENERAL=%d)" % max(1, len(general)),
            "      INTEGER TMP_JAMP_A(NB_TMP_JAMP), TMP_JAMP_B(NB_TMP_JAMP)",
            "      INTEGER TMP_JAMP_L(5*NB_LEVEL)",
            "      %s TMP_JAMP_F(NB_GENERAL)" % self.jamp_factor_type(recipes),
        ]
        if self.jamp_gather:
            lines.append("      COMPLEX*16 AMPBUF(%d+NB_TMP_JAMP)" % nb_amp)
        lines += self.get_int_data_lines("TMP_JAMP_A", left,
                                         var="IJMP")
        lines += self.get_int_data_lines("TMP_JAMP_B", right,
                                         var="IJMP")
        lines += self.get_int_data_lines("TMP_JAMP_L",
                                         sum((list(b) for b in bounds), []),
                                         var="IJMP")
        assert len(bounds[0]) == 5
        if general:
            lines += self.jamp_number_data_lines("TMP_JAMP_F", factor,
                                             32 if recipes['complex_factor']
                                             else 64)
        else:
            lines.append("      DATA TMP_JAMP_F/%s/" %
                         ("(0D0,0D0)" if recipes['complex_factor'] else "0D0"))
        return lines

    @staticmethod
    def jamp_number(value):
        """Shortest exact way of writing one of the factors."""

        if value == int(value) and abs(value) < 1e15:
            return "%dD0" % int(value)
        return ("%.15e" % value).replace('e', 'd')

    def jamp_buffer(self):
        """Array the definitions and their operands are read from."""

        return 'AMPBUF' if self.jamp_gather else 'AMP'

    @staticmethod
    def jamp_power_data(recipes):
        """DATA statement for the four powers of i, real when none of them is
        actually needed."""

        if recipes['complex_factor']:
            return "      DATA IPOW/(1D0,0D0),(0D0,1D0),(-1D0,0D0)," \
                   "(0D0,-1D0)/"
        return "      DATA IPOW/1D0,0D0,-1D0,0D0/"

    @staticmethod
    def jamp_factor_type(recipes):
        """The factor in front of the second operand is a power of i, so it is
        only complex when one of those powers is odd."""

        return "COMPLEX*16" if recipes['complex_factor'] \
                            else "DOUBLE PRECISION"

    def get_jamp_decl_lines(self, recipes, proc_prefix):
        """The declarations GET_JAMP needs to run the definitions."""

        if not recipes:
            return []
        if not recipes.get('recipes'):
            return self.get_jamp_table_lines(recipes, proc_prefix)
        return [
            "      INTEGER ITMP",
            "      INTEGER NB_TMP_JAMP",
            "      PARAMETER (NB_TMP_JAMP=%d)" % len(recipes['defs']),
            "      INTEGER TMP_JAMP_A(NB_TMP_JAMP), TMP_JAMP_B(NB_TMP_JAMP)",
            "      %s TMP_JAMP_F(NB_TMP_JAMP)" % self.jamp_factor_type(recipes),
            "      COMMON /%sjamp_recipe/ TMP_JAMP_A,TMP_JAMP_B,TMP_JAMP_F" % \
                                                                  proc_prefix,
        ]

    def get_jamp_init_routine(self, recipes, proc_prefix):
        """Fortran source rebuilding the operands of every color flow
        definition from one recipe per orbit, or nothing when the definitions
        are written out."""

        if not recipes or not recipes.get('recipes'):
            return []
        nb_def = len(recipes['defs'])
        nb_amp = recipes['nb_amp']
        nb_orbit = len(recipes['recipes'])
        nb_perm = len(recipes['permutations'])
        nb_hash = self.jamp_hash_size(nb_def)

        common = [
            "      INTEGER NGRAPHS, NB_TMP_JAMP, NB_HASH",
            "      PARAMETER (NGRAPHS=%d)" % nb_amp,
            "      PARAMETER (NB_TMP_JAMP=%d)" % nb_def,
            "      PARAMETER (NB_HASH=%d)" % nb_hash,
            "      INTEGER TMP_JAMP_A(NB_TMP_JAMP), TMP_JAMP_B(NB_TMP_JAMP)",
            "      %s TMP_JAMP_F(NB_TMP_JAMP)" % self.jamp_factor_type(recipes),
            "      COMMON /%sjamp_recipe/ TMP_JAMP_A,TMP_JAMP_B,TMP_JAMP_F" % \
                                                                  proc_prefix,
            "      INTEGER NUSED",
            "      INTEGER TMP_JAMP_E(NB_TMP_JAMP)",
            "      INTEGER HVAL(NB_HASH)",
            "      INTEGER*8 HKEY(NB_HASH)",
            "      COMMON /%sjamp_build/ NUSED,TMP_JAMP_E,HVAL,HKEY" % \
                                                                  proc_prefix,
        ]

        add = [
            "      SUBROUTINE %sJAMP_ADD(A,B,F,M,SWAP)" % proc_prefix,
            "C     The definition A + i**F*B, added if it is not there yet.",
            "C     Its two operands the other way round, with the inverse",
            "C     factor, give the very same column times i**F, so that one",
            "C     is looked for too; SWAP is the exponent relating what was",
            "C     asked for to what was found.",
            "      IMPLICIT NONE",
            "      INTEGER A,B,F,M,SWAP",
        ] + common + [
            "      INTEGER H, FREE, SHIFT",
            "      INTEGER*8 KEY, OTHER, BASE",
            "      SHIFT = NB_TMP_JAMP + 1",
            "      BASE = NGRAPHS + NB_TMP_JAMP + 2",
            "      KEY = ((A+SHIFT)*BASE+(B+SHIFT))*4+F+1",
            "      OTHER = ((B+SHIFT)*BASE+(A+SHIFT))*4+MOD(4-F,4)+1",
            "      SWAP = 0",
            "      H = INT(MOD(KEY,INT(NB_HASH,8)))+1",
            "      DO WHILE (HKEY(H) .NE. 0)",
            "        IF (HKEY(H) .EQ. KEY) THEN",
            "          M = HVAL(H)",
            "          RETURN",
            "        ENDIF",
            "        H = H+1",
            "        IF (H .GT. NB_HASH) H = 1",
            "      ENDDO",
            "      FREE = H",
            "      H = INT(MOD(OTHER,INT(NB_HASH,8)))+1",
            "      DO WHILE (HKEY(H) .NE. 0)",
            "        IF (HKEY(H) .EQ. OTHER) THEN",
            "          M = HVAL(H)",
            "          SWAP = F",
            "          RETURN",
            "        ENDIF",
            "        H = H+1",
            "        IF (H .GT. NB_HASH) H = 1",
            "      ENDDO",
            "      NUSED = NUSED+1",
            "      M = NUSED",
            "      TMP_JAMP_A(M) = A",
            "      TMP_JAMP_B(M) = B",
            "      TMP_JAMP_E(M) = F",
            "      HKEY(FREE) = KEY",
            "      HVAL(FREE) = M",
            "      END",
            "",
        ]

        body = [
            "      SUBROUTINE %sINIT_JAMP()" % proc_prefix,
            "C     Work out the operands of every color flow definition,",
            "C     starting from one recipe per orbit of the permutations",
            "C     leaving the color basis invariant and walking each orbit",
            "C     with those permutations. Done once, on the first call.",
            "      IMPLICIT NONE",
            "      INTEGER NB_ORBIT, NB_PERM",
            "      PARAMETER (NB_ORBIT=%d)" % nb_orbit,
            "      PARAMETER (NB_PERM=%d)" % nb_perm,
        ] + common + [
            "      INTEGER JPERM(NGRAPHS*NB_PERM)",
            "      INTEGER JREC(3*NB_ORBIT)",
            "      INTEGER JIMG(NB_TMP_JAMP*NB_PERM)",
            "      INTEGER JIMGE(NB_TMP_JAMP*NB_PERM)",
            "      INTEGER I,J,P,A,B,T,EA,EB,M,SWAP,BEGIN",
            "      %s IPOW(0:3)" % self.jamp_factor_type(recipes),
            self.jamp_power_data(recipes),
            "      LOGICAL JAMP_DONE",
            "      DATA JAMP_DONE/.FALSE./",
            "      SAVE JAMP_DONE, JIMG, JIMGE",
        ]
        body += self.get_int_data_lines("JPERM",
                                        sum(recipes['permutations'], []))
        body += self.get_int_data_lines("JREC",
                                        sum((list(one)
                                             for one in recipes['recipes']),
                                            []))
        body += [
            "      IF (JAMP_DONE) RETURN",
            "      JAMP_DONE = .TRUE.",
            "      DO I = 1, NB_HASH",
            "        HKEY(I) = 0",
            "      ENDDO",
            "      NUSED = 0",
            "      DO I = 1, NB_ORBIT",
            "        BEGIN = NUSED",
            "        CALL %sJAMP_ADD(JREC(3*I-2),JREC(3*I-1),JREC(3*I),M,SWAP)"
                                                              % proc_prefix,
            "        J = BEGIN",
            "        DO WHILE (J .LT. NUSED)",
            "          J = J+1",
            "          DO P = 1, NB_PERM",
            "C           an amplitude is permuted with a sign, which is the",
            "C           exponent 0 or 2; a definition brings its own exponent",
            "            A = TMP_JAMP_A(J)",
            "            IF (A .GT. 0) THEN",
            "              T = JPERM((P-1)*NGRAPHS+A)",
            "              A = ABS(T)",
            "              EA = (1-ISIGN(1,T))",
            "            ELSE",
            "              A = -JIMG((-A-1)*NB_PERM+P)",
            "              EA = JIMGE((-TMP_JAMP_A(J)-1)*NB_PERM+P)",
            "            ENDIF",
            "            B = TMP_JAMP_B(J)",
            "            IF (B .GT. 0) THEN",
            "              T = JPERM((P-1)*NGRAPHS+B)",
            "              B = ABS(T)",
            "              EB = (1-ISIGN(1,T))",
            "            ELSE",
            "              B = -JIMG((-B-1)*NB_PERM+P)",
            "              EB = JIMGE((-TMP_JAMP_B(J)-1)*NB_PERM+P)",
            "            ENDIF",
            "C           the image is A' + i**(e+eb-ea)*B', and the column it",
            "C           defines is i**ea times the image of this one",
            "            T = MOD(TMP_JAMP_E(J)+EB-EA+8,4)",
            "            CALL %sJAMP_ADD(A,B,T,M,SWAP)" % proc_prefix,
            "            JIMG((J-1)*NB_PERM+P) = M",
            "            JIMGE((J-1)*NB_PERM+P) = MOD(EA+SWAP,4)",
            "          ENDDO",
            "        ENDDO",
            "      ENDDO",
            "      IF (NUSED .NE. NB_TMP_JAMP) THEN",
            "        WRITE(*,*) 'ERROR: color flow recipes gave',NUSED,",
            "     $             ' definitions instead of',NB_TMP_JAMP",
            "        STOP 1",
            "      ENDIF",
            "C     the operands are read from one array holding the",
            "C     amplitudes first and the definitions after them",
            "      DO I = 1, NB_TMP_JAMP",
            "        IF (TMP_JAMP_A(I) .LT. 0) TMP_JAMP_A(I) = NGRAPHS"
                                                     "-TMP_JAMP_A(I)",
            "        IF (TMP_JAMP_B(I) .LT. 0) TMP_JAMP_B(I) = NGRAPHS"
                                                     "-TMP_JAMP_B(I)",
            "        TMP_JAMP_F(I) = IPOW(TMP_JAMP_E(I))",
            "      ENDDO",
            "      END",
        ]
        return add + body

    def jamp_tables_allowed(self):
        """Whether the definitions may be read from a table rather than written
        out. Both the standalone and the madevent templates declare what that
        needs; madevent reads the amplitudes of the current helicity into a
        buffer first, see jamp_gather."""

        return True

    def jamp_greedy_tail_enabled(self):
        """The tail of the plain scan is only within reach of the emission
        which writes the operands out: the definitions it adds are not orbits
        of anything, so INIT_JAMP could not rebuild them from the recipes."""

        return self.jamp_greedy_tail and self.jamp_emit == 'tables'

    def jamp_orbit_allowed(self, matrix_element):
        """Whether the orbit equivariant optimisation is used here: only the
        templates which know how to write the definitions it produces."""

        if not super().jamp_orbit_allowed(matrix_element):
            return False

        # the onium templates run GET_JAMP inside the projector loop on plain
        # (or dual) JAMP definitions
        if matrix_element.get_nonia():
            return False

        if isinstance(self, ProcessExporterFortranME):
            return self.matrix_file in ('matrix_madevent_v4.inc',
                                        'matrix_madevent_group_v4.inc')

        # matchbox and the loop exporters derive from the standalone one but
        # write their own templates
        if type(self) is not ProcessExporterFortranSA:
            return False
        if self.matrix_template != 'matrix_standalone_v4.inc':
            return False
        if self.opt.get('export_format') in ('standalone_msP',
                                             'standalone_msF', 'matchbox',
                                             'madloop_matchbox'):
            return False
        return not matrix_element.get('processes')[0].get('split_orders')

    def jamp_orbit_replay(self, defs, first, chosen):
        """Walk every orbit from its first definition with the given
        permutations, exactly as the generated routine does, and hand out the
        definition numbers in that order. Returns the definitions in the new
        numbering, the recipe of every orbit, and for each old definition the
        new one it became with the factor between the two. None if the walk
        does not reach every definition."""

        amp_action = [self.jamp_orbits['symmetry']['actions'][position]
                      for position in chosen]
        nb_perm = len(chosen)
        by_index = dict((one_def[0], one_def) for one_def in defs)
        # old definition -> (new definition, factor between the two columns)
        factor_of = {}
        left_of, right_of, ratio_of = [], [], []
        image_of, power_of = [], []
        known = {}
        recipes = []

        def store(left, right, ratio):
            """The definition with those operands, added if it is new. The two
            operands can also be the other way round, and the column is then
            the same one up to the ratio, hence the second look up."""

            found = known.get((left, right, ratio))
            if found is not None:
                return found, 1
            # the two operands the other way round with the inverse ratio give
            # the same column times the ratio
            found = known.get((right, left, 1 / ratio))
            if found is not None:
                return found, ratio
            left_of.append(left)
            right_of.append(right)
            ratio_of.append(ratio)
            image_of.extend([0] * nb_perm)
            power_of.extend([0] * nb_perm)
            known[(left, right, ratio)] = len(left_of)
            return len(left_of), 1

        def act(place, column):
            """image of a column and the factor that goes with it"""

            if column > 0:
                return amp_action[place][column]
            where = (-column - 1) * nb_perm + place
            return (-image_of[where],
                    (1, 1j, -1, -1j)[power_of[where]])

        # the same walk is followed on the definitions of the optimisation, so
        # that each of them is matched with the one the generated code builds
        actions = self.jamp_orbits['actions']
        origin_of = []

        for start in first:
            _k, left, right, ratio = by_index[start][:4]
            scale = 1
            if left < 0:
                if -left not in factor_of:
                    return None
                new, factor = factor_of[-left]
                left, scale = -new, factor
            if right < 0:
                if -right not in factor_of:
                    return None
                new, factor = factor_of[-right]
                right, ratio = -new, ratio * factor
            ratio = ratio / scale
            if self.jamp_i_power(ratio) is None:
                return None
            begin = len(left_of)
            new, factor = store(left, right, ratio)
            if new != begin + 1:
                # the first definition of an orbit has to be a new one
                return None
            origin_of.append(start)
            factor_of[start] = (new, scale * factor)
            recipes.append((left, right, self.jamp_i_power(ratio)))

            current = begin
            while current < len(left_of):
                current += 1
                previous = origin_of[current - 1]
                for place in range(nb_perm):
                    image_left, sign_left = act(place, left_of[current - 1])
                    image_right, sign_right = act(place, right_of[current - 1])
                    image_ratio = ratio_of[current - 1] * sign_right / sign_left
                    if self.jamp_i_power(image_ratio) is None:
                        return None
                    where, swap = store(image_left, image_right, image_ratio)
                    sign = sign_left * swap
                    image_of[(current - 1) * nb_perm + place] = where
                    power_of[(current - 1) * nb_perm + place] = \
                        self.jamp_i_power(sign)
                    if where > len(origin_of):
                        origin_of.append(None)
                    # follow the same step on the definitions of the
                    # optimisation to know which one this is
                    image, factor = actions[chosen[place]][-previous]
                    image = -image
                    if origin_of[where - 1] is None:
                        origin_of[where - 1] = image
                    if image not in factor_of:
                        factor_of[image] = (where,
                                            factor_of[previous][1] * sign
                                            / factor)

        if len(factor_of) != len(defs):
            return None

        new_defs = [(i + 1, left_of[i], right_of[i], ratio_of[i], 0)
                    for i in range(len(left_of))]
        return new_defs, recipes, factor_of

    @staticmethod
    def jamp_orbit_reach(actions, chosen, first):
        """How many definitions the given permutations reach from the first
        definition of every orbit."""

        seen = set(first)
        queue = collections.deque(first)
        while queue:
            current = queue.popleft()
            for permutation in chosen:
                image = -actions[permutation][-current][0]
                if image not in seen:
                    seen.add(image)
                    queue.append(image)
        return len(seen)



    @staticmethod
    def get_pdf_lines_vec_flavor_loop(processes, all_flv, pdf_product):
        """Fortran lines filling ALL_PD for the vector DSIG: for each warp,
        only the rows of the flavor IFLAV_VEC(CURR_WARP) are filled (as
        PD in the scalar code), NB_PSEL_WARP(CURR_WARP) is their number.
        pdf_product(proc, one_flv) returns the lines setting
        ALL_PD(IPROC,IVEC); an empty list means 1d0 (decays)."""

        lines = ["ALL_PD(:,:) = 0d0",
                 "DO CURR_WARP=1, NB_WARP_USED",
                 "IFLAV = IFLAV_VEC(CURR_WARP)",
                 "DO IWARP=1, WARP_SIZE",
                 "IVEC = (CURR_WARP-1)*WARP_SIZE+IWARP",
                 "IPROC = 0"]
        for proc in processes:
            process_line = proc.base_string()
            for nb_flavor, grp in enumerate(all_flv):
                lines.append("IF (IFLAV.EQ.%d) THEN" % (nb_flavor + 1))
                for one_flv in grp:
                    lines.append("IPROC=IPROC+1 ! " + process_line)
                    lines += pdf_product(proc, one_flv) or \
                        ["ALL_PD(IPROC,IVEC)=1d0"]
                    lines.append("ALL_PD(0,IVEC)=ALL_PD(0,IVEC)+DABS(ALL_PD(IPROC,IVEC))")
                lines.append("ENDIF")
        lines += ["ENDDO ! IWARP LOOP",
                  "NB_PSEL_WARP(CURR_WARP) = IPROC",
                  "ENDDO ! CURRWARP LOOP"]
        return "\n".join(lines) + "\n"

    def get_pdf_lines(self, matrix_element, ninitial, subproc_group = False, vector=False):
        """Generate the PDF lines for the auto_dsig.f file"""

        # processes combined in with another flavor restriction only add
        # flavor rows, covered by the ones written for processes[0]
        processes = matrix_element.get_flavor_row_processes()
        model = processes[0].get('model')

        pdf_definition_lines = ""
        ee_pdf_definition_lines = ""
        pdf_data_lines = ""
        pdf_lines = ""

        if vector:
            pdf_definition_lines_vec = ""
            pdf_data_lines_vec = ""
            pdf_lines = """ NB_WARP_USED = VECSIZE_USED / WARP_SIZE
        IF( NB_WARP_USED * WARP_SIZE .NE. VECSIZE_USED ) THEN
        WRITE(*,*) 'ERROR: NB_WARP_USED * WARP_SIZE .NE. VECSIZE_USED',
     &    NB_WARP_USED, WARP_SIZE, VECSIZE_USED
        STOP
        ENDIF

        DO CURR_WARP=1, NB_WARP_USED
        IF(IMIRROR_VEC(CURR_WARP).EQ.1)THEN
          IB(1) = 1
          IB(2) = 2
        ELSE
          IB(1) = 2
          IB(2) = 1
        ENDIF
        DO IWARP=1, warp_SIZE
          IVEC = (CURR_WARP-1)*WARP_SIZE+IWARP
c         the dressed-lepton densities read 1-x from OMX_EE, not from x
          OMX_EE(:) = ALL_OMX_EE(:,IVEC)
          """



        if ninitial == 1:
            all_flv = list(matrix_element.get_external_flavors_with_iden())
            if vector:
                # Close the vector loops opened above (no PDFs to fetch for decays)
                pdf_lines += "ENDDO ! IWARP LOOP\n"
                pdf_lines += "ENDDO ! CURRWARP LOOP\n"
                # Same rows as the scalar code: only those of the flavor of
                # the warp, IPSEL then selects one of them
                pdf_lines += self.get_pdf_lines_vec_flavor_loop(
                    processes, all_flv, lambda proc, one_flv: [])
            else:
                pdf_lines = "PD(0) = 0d0\nIPROC = 0\n"
                for i, proc in enumerate(processes):
                    process_line = proc.base_string()
                    for nb_flavor in range(len(all_flv)):
                        pdf_lines += 'if(iflav.eq.%d) then\n' % (nb_flavor + 1)
                        for one_flv in all_flv[nb_flavor]:
                            pdf_lines = pdf_lines + "IPROC=IPROC+1 ! " + process_line
                            pdf_lines = pdf_lines + "\nPD(IPROC)=1d0\n"
                            pdf_lines = pdf_lines + "\nPD(0)=PD(0)+PD(IPROC)\n"
                        pdf_lines += ' endif\n'
        else:
            # Pick out all initial state particles for the two beams
            initial_states = [sorted(list(set([p.get_initial_pdg(1) for \
                                               p in processes]))),
                              sorted(list(set([p.get_initial_pdg(2) for \
                                               p in processes])))]

            for one_initial_state in initial_states:
                for i,pdg in enumerate(list(one_initial_state)):
                    if hasattr(self.model, 'merged_particles'):
                        if pdg in self.model['merged_particles']:
                            one_initial_state.remove(pdg)
                            one_initial_state += self.model['merged_particles'][pdg]
                        elif -pdg in self.model['merged_particles']:
                            one_initial_state.remove(pdg)
                            one_initial_state += [-i for i in self.model['merged_particles'][-pdg]]


            # With pdlabel='dressed' a lepton density is not one number but
            # n_ee components which have to be contracted beam by beam
            # (ee_comp_prod), so the two beams may take that path only if
            # every one of their initial states has such components. Testing
            # tuple(initial_states) against a list of pdg pairs used to stand
            # in for that, but the loop just above expands the merged
            # particles of the model into initial_states: with
            # apply_flavor_grouping on, 'e+ e- > mu+ mu-' gives
            # ([-11,-13],[11,13]), which no list of pairs covers, and the
            # components were silently dropped (leaving only the first one,
            # i.e. no beamstrahlung, 13% low at FCC-ee).
            dressed_lep = all(is_dressed_lepton_beam(one_initial_state)
                              for one_initial_state in initial_states)

            if not dressed_lep and all(any(abs(pdg) in DRESSED_LEPTON_PDGS
                                           for pdg in one_initial_state)
                                       for one_initial_state in initial_states):
                # Both beams are (partly) leptonic but one of them also holds
                # something with no lepton density -- a tau, say. Contracting
                # the components is then only half right and multiplying the
                # plain PDG2PDF values is not right at all, so refuse at run
                # time, where pdlabel is known: it is a card entry, so
                # generation cannot tell whether this directory will ever see
                # 'dressed'. A beam with no lepton at all (a quark or a photon
                # facing a lepton beam) does not come here: that subprocess is
                # simply absent from the density, and pdg2pdf answers 0 for
                # it, which is the right answer and not a mis-sum.
                pdf_lines += "IF (PDLABEL.EQ.'dressed') THEN\n" + \
                    "WRITE(*,*) 'ERROR: dressed lepton densities are not " + \
                    "supported for this subprocess:'\n" + \
                    "WRITE(*,*) '       its initial states are not all " + \
                    "electrons/muons, so the'\n" + \
                    "WRITE(*,*) '       luminosity components cannot be " + \
                    "combined.'\n" + \
                    "STOP 1\n" + \
                    "ENDIF\n"

            ee_pdf_definition_lines += "DOUBLE PRECISION dummy_components(n_ee)\n"

   
            # Prepare all variable names
            pdf_codes = dict([(p, model.get_particle(p).get_name()) for p in \
                              sum(initial_states,[])])
            for key,val in pdf_codes.items():
                pdf_codes[key] = val.replace('~','x').replace('+','p').replace('-','m')

            # Set conversion from PDG code to number used in PDF calls
            pdgtopdf = {21: 0, 22: 7}

            # Fill in missing entries of pdgtopdf
            for pdg in sum(initial_states,[]):
                if not pdg in pdgtopdf and not pdg in list(pdgtopdf.values()):
                    pdgtopdf[pdg] = pdg
                elif pdg not in pdgtopdf and pdg in list(pdgtopdf.values()):
                    # If any particle has pdg code 7, we need to use something else
                    pdgtopdf[pdg] = 6000000 + pdg
                    
            # Get PDF variable declarations for all initial states
            if vector:
                vector_ext1 = '(VECSIZE_MEMMAX)' # pass to an array from a double
                vector_ext2 = ', VECSIZE_MEMMAX' # add a dimension
            else:
                vector_ext1, vector_ext2 = '',''

            for i in [0,1]:
                pdf_definition_lines += "DOUBLE PRECISION " + \
                                       ",".join(["%s%d%s" % (pdf_codes[pdg],i+1, vector_ext1) \
                                                 for pdg in \
                                                 initial_states[i]]) + \
                                                 "\n"
                
                ee_pdf_definition_lines += "DOUBLE PRECISION " + \
                                       ",".join(["%s%d_components(n_ee %s)" % (pdf_codes[pdg],i+1, vector_ext2) \
                                                 for pdg in \
                                                 initial_states[i] if abs(pdg) in DRESSED_LEPTON_PDGS]) + \
                                                 "\n"
                

            # Get PDF data lines for all initial states
            for i in [0,1]:
                pdf_data_lines += "DATA " + \
                                       ",".join(["%s%d" % (pdf_codes[pdg],i+1) \
                                                 for pdg in initial_states[i]]) + \
                                                 "/%d*1D0/" % len(initial_states[i]) + \
                                                 "\n"
                if vector:
                    pdf_data_lines_vec += "DATA " + \
                                       ",".join(["%s%d" % (pdf_codes[pdg],i+1) \
                                                 for pdg in initial_states[i]]) + \
                                                 "/%s/" % ','.join(['VECSIZE_MEMMAX*1D0']* len(initial_states[i])) + \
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

            # Get PDF lines for all different initial states
            for i, init_states in enumerate(initial_states):
                if subproc_group:
                    pdf_lines = pdf_lines + \
                           "IF (ABS(LPP(IB(%d))).GE.1) THEN\n!LP=SIGN(1,LPP(IB(%d)))\n" \
                                 % (i + 1, i + 1)
                    if not vector:
                        if i == 0:
                            pdf_lines = pdf_lines + \
                                "if (DSQRT(Q2FACT(IB(1))).eq.0d0) then\n" +\
                                "  qscale=0d0\n"+\
                                "    do i=3,nexternal\n"+\
                                "      Qscale=Qscale+dsqrt(max(0d0,(PP(0,i)+PP(3,i))*(PP(0,i)-PP(3,i))))\n"+\
                                "    enddo\n"+\
                                "   qscale=qscale/2d0\n"+\
                                "else\n"+\
                                "   qscale=DSQRT(Q2FACT(1))\n"+\
                                "endif\n"
                        else:
                            pdf_lines = pdf_lines + \
                                "if (DSQRT(Q2FACT(IB(2))).ne.0d0) then\n" +\
                                "   qscale=DSQRT(Q2FACT(2))\n" +\
                                "endif\n"
                else:
                    pdf_lines = pdf_lines + \
                           "IF (ABS(LPP(%d)) .GE. 1) THEN\n!LP=SIGN(1,LPP(%d))\n" \
                                 % (i + 1, i + 1)
                    
                for nbi,initial_state in enumerate(init_states):
                    if initial_state in list(pdf_codes.keys()):

                        data = {'part':pdf_codes[initial_state],
                                'beam' : i+1,
                                'pdg': pdgtopdf[initial_state],
                                'vecid': ''
                            }
                        if vector:
                            data['vecid'] = ', IVEC'

                        if vector and subproc_group:
                            template  = "%(part)s%(beam)d(IVEC)=PDG2PDF(LPP(IB(%(beam)d)),%(pdg)d, IB(%(beam)d)," + \
                                         "ALL_XBK(IB(%(beam)d),IVEC),DSQRT(ALL_Q2FACT(%(beam)d, IVEC)))\n"
                            #if dressed_lep and self.opt['vector_size']:
                            #    logger.warning("vector code for lepton pdf not implemented. We removed the option to run dressed lepton")
                            #    self.proc_characteristic['limitations'].append('dressed_ee')
                            #    dressed_lep = False
                        elif subproc_group:
                            template = "%(part)s%(beam)d=PDG2PDF(LPP(IB(%(beam)d)),%(pdg)d, IB(%(beam)d)," + \
                                         "XBK(IB(%(beam)d)), QSCALE)\n"
                        elif vector:
                            template = "%(part)s%(beam)d(IVEC)=PDG2PDF(LPP(%(beam)d),%(pdg)d, %(beam)d," + \
                                         "ALL_XBK(%(beam)d,IVEC),DSQRT(ALL_Q2FACT(%(beam)d,IVEC)))\n"
                            #if dressed_lep:
                            #    raise Exception("vector code for lepton pdf not implemented")
                        else:
                            template = "%(part)s%(beam)d=PDG2PDF(LPP(%(beam)d),%(pdg)d, %(beam)d," + \
                                         "XBK(%(beam)d),DSQRT(Q2FACT(%(beam)d)))\n"
                        if dressed_lep:
                            template += "IF (PDLABEL.EQ.'dressed') %(part)s%(beam)d_components(1:4 %(vecid)s) = ee_components(1:4)\n"

                        pdf_lines = pdf_lines + template % data

                pdf_lines = pdf_lines + "ENDIF\n"

            if 22 in initial_states[0] and 22 in initial_states[1]:
                pdf_lines = pdf_lines + "ENDIF\n"

            if not vector:
                # Add up PDFs for the different initial state particles

                pdf_lines = pdf_lines + "PD(0) = 0d0\nIPROC = 0\n"
                for proc in processes:
                    all_flv = list(matrix_element.get_external_flavors_with_iden())
                    for nb_flavor in range(len(all_flv)):
                        process_line = proc.base_string()
                        pdf_lines += 'if(iflav.eq.%d) then\n' % (nb_flavor+1)
                        for one_flv in all_flv[nb_flavor]:
                            pdf_lines = pdf_lines + "IPROC=IPROC+1 ! " + process_line
                            pdf_lines = pdf_lines + "\nPD(IPROC)="
                            comp_list = []
                            for ibeam in [1, 2]:
                                initial_state = proc.get_initial_pdg(ibeam)
                                if abs(initial_state) in model.get('merged_particles'):
                                    # the flavor row fixes the beam flavor
                                    # (it honours the leg restriction; a
                                    # union row may not be processes[0]'s)
                                    sign = 1 if initial_state > 0 else -1
                                    initial_state = sign * one_flv[ibeam-1]
                                
                                if initial_state in list(pdf_codes.keys()):
                                    pdf_lines = pdf_lines + "%s%d*" % \
                                                (pdf_codes[initial_state], ibeam)
                                    comp_list.append("%s%d" % (pdf_codes[initial_state], ibeam))
                                else:
                                    pdf_lines = pdf_lines + "1d0*"
                                    comp_list.append("DUMMY")
                            
                            # Remove last "*" from pdf_lines
                            pdf_lines = pdf_lines[:-1] + "\n"
                            # this is for the lepton collisions with electron
                            # luminosity: the dressed value replaces the
                            # product just built, so it has to be applied
                            # before PD(0) sums this flavour row (summing
                            # again after the loop counts the row twice)
                            if dressed_lep:
                                pdf_lines += "if (pdlabel.eq.'dressed')" + \
                                    "PD(IPROC)=ee_comp_prod(%s_components,%s_components)\n" % \
                                    tuple(comp_list)
                            pdf_lines += 'PD(0)=PD(0)+DABS(PD(IPROC))\n'
                        pdf_lines += ' endif\n'

                        if not dressed_lep:
                            ee_pdf_definition_lines = ""
            else:
                # Add up PDFs for the different initial state particles
                pdf_lines += "ENDDO ! IWARP LOOP\n"
                pdf_lines += "ENDDO ! CURRWARP LOOP\n"

                def pdf_product(proc, one_flv):
                    """lines setting ALL_PD(IPROC,IVEC) for this flavor row"""
                    comp_list = []
                    line = "ALL_PD(IPROC,IVEC)="
                    for ibeam in [1, 2]:
                        initial_state = proc.get_initial_pdg(ibeam)
                        if abs(initial_state) in model.get('merged_particles'):
                            # the flavor row fixes the beam flavor (it
                            # honours the leg restriction; a union row
                            # may not be processes[0]'s)
                            sign = 1 if initial_state > 0 else -1
                            initial_state = sign * one_flv[ibeam-1]

                        if initial_state in list(pdf_codes.keys()):
                            line += "%s%d(IVEC)*" % (pdf_codes[initial_state], ibeam)
                            comp_list.append("%s%d" % (pdf_codes[initial_state], ibeam))
                        else:
                            line += "1d0*"
                            comp_list.append("DUMMY")
                    # Remove last "*"
                    lines = [line[:-1]]
                    # this is for the lepton collisions with electron luminosity
                    if dressed_lep:
                        lines.append("if (pdlabel.eq.'dressed')" + \
                            "ALL_PD(IPROC,IVEC)=ee_comp_prod(%s_components(1,IVEC),%s_components(1,IVEC))" % \
                            tuple(comp_list))
                    return lines

                # Same rows as the scalar code: only those of the flavor of
                # the warp, in leshouche order, IPSEL then selects one of them
                all_flv = list(matrix_element.get_external_flavors_with_iden())
                pdf_lines += self.get_pdf_lines_vec_flavor_loop(
                    processes, all_flv, pdf_product)
                if not dressed_lep:
                    ee_pdf_definition_lines = ""

        # Remove last line break from the return variables                
        if vector:
            return pdf_definition_lines[:-1], pdf_data_lines_vec[:-1], pdf_lines[:-1], ee_pdf_definition_lines
        else:
            return pdf_definition_lines[:-1], pdf_data_lines[:-1], pdf_lines[:-1], ee_pdf_definition_lines

    #===========================================================================
    # write_props_file
    #===========================================================================
    def write_props_file(self, writer, matrix_element, s_and_t_channels):
        """Write the props.inc file for MadEvent. Needs input from
        write_configs_file."""

        lines = []

        particle_dict = matrix_element.get('processes')[0].get('model').\
                        get('particle_dict')

        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nonia = matrix_element.get_nonia()
        npwave = matrix_element.get_npwave()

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

                if (nonia == 0) or (-leg.get('number') <= nexternal):
                    lines.append("prmass(%d,%d)  = %s" % \
                                 (leg.get('number'), iconf + 1, mass))
                    lines.append("prwidth(%d,%d) = %s" % \
                                 (leg.get('number'), iconf + 1, width))
                    lines.append("pow(%d,%d) = %d" % \
                                 (leg.get('number'), iconf + 1, pow_part))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_configs_file
    #===========================================================================
    def write_configs_file(self, writer, matrix_element):
        """Write the configs.inc file for MadEvent"""

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        configs = [(i+1, d) for i,d in enumerate(matrix_element.get('diagrams'))]
        mapconfigs = [c[0] for c in configs]
        model = matrix_element.get('processes')[0].get('model')
        return mapconfigs, self.write_configs_file_from_diagrams(writer,
                                                            [[c[1]] for c in configs],
                                                            mapconfigs,
                                                            nexternal, ninitial,
                                                            model)

    #===========================================================================
    # write_configs_file_from_diagrams
    #===========================================================================
    def write_configs_file_from_diagrams(self, writer, configs, mapconfigs,
                                         nexternal, ninitial, model):
        """Write the actual configs.inc file.
        
        configs is the diagrams corresponding to configs (each
        diagrams is a list of corresponding diagrams for all
        subprocesses, with None if there is no corresponding diagrams
        for a given process).
        mapconfigs gives the diagram number for each config.

        For s-channels, we need to output one PDG for each subprocess in
        the subprocess group, in order to be able to pick the right
        one for multiprocesses."""

        lines = []

        s_and_t_channels = []

        vert_list = [max([d for d in config if d][0].get_vertex_leg_numbers()) \
            for config in configs if [d for d in config if d][0].\
                                             get_vertex_leg_numbers()!=[]]
        minvert = min(vert_list) if vert_list!=[] else 0

        # Number of subprocesses
        nsubprocs = len(configs[0])

        nconfigs = 0

        new_pdg = model.get_first_non_pdg()

        for iconfig, helas_diags in enumerate(configs):
            if any(vert > minvert for vert in [d for d in helas_diags if d]\
              [0].get_vertex_leg_numbers()) :
                # Only 3-vertices allowed in configs.inc except for vertices
                # which originate from a shrunk loop.
                continue
            nconfigs += 1

            # Need s- and t-channels for all subprocesses, including
            # those that don't contribute to this config
            empty_verts = []
            stchannels = []
            for h in helas_diags:
                if h:
                    # get_s_and_t_channels gives vertices starting from
                    # final state external particles and working inwards
                    stchannels.append(h.get('amplitudes')[0].\
                                      get_s_and_t_channels(ninitial, model, new_pdg))
                else:
                    stchannels.append((empty_verts, None))

            # For t-channels, just need the first non-empty one
            tchannels = [t for s,t in stchannels if t != None][0]

            # For s_and_t_channels (to be used later) use only first config
            s_and_t_channels.append([[s for s,t in stchannels if t != None][0],
                                     tchannels])

            # Make sure empty_verts is same length as real vertices
            if any([s for s,t in stchannels]):
                empty_verts[:] = [None]*max([len(s) for s,t in stchannels])

                # Reorganize s-channel vertices to get a list of all
                # subprocesses for each vertex
                schannels = list(zip(*[s for s,t in stchannels]))
            else:
                schannels = []

            allchannels = schannels
            if len(tchannels) > 1:
                # Write out tchannels only if there are any non-trivial ones
                allchannels = schannels + tchannels

            # Write out propagators for s-channel and t-channel vertices

            lines.append("# Diagram %d" % (mapconfigs[iconfig]))
            # Correspondence between the config and the diagram = amp2
            lines.append("data mapconfig(%d)/%d/" % (nconfigs,
                                                     mapconfigs[iconfig]))

            for verts in allchannels:
                if verts in schannels:
                    vert = [v for v in verts if v][0]
                else:
                    vert = verts
                daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                last_leg = vert.get('legs')[-1]
                lines.append("data (iforest(i,%d,%d),i=1,%d)/%s/" % \
                             (last_leg.get('number'), nconfigs, len(daughters),
                              ",".join([str(d) for d in daughters])))
                if verts in schannels:
                    pdgs = []
                    for v in verts:
                        if v:
                            pdgs.append(v.get('legs')[-1].get('id'))
                        else:
                            pdgs.append(0)
                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
                                 (last_leg.get('number'), nconfigs, nsubprocs,
                                  ",".join([str(d) for d in pdgs])))
                    lines.append("data tprid(%d,%d)/0/" % \
                                 (last_leg.get('number'), nconfigs))
                elif verts in tchannels:
                    lines.append("data tprid(%d,%d)/%d/" % \
                                 (last_leg.get('number'), nconfigs,
                                  abs(last_leg.get('id'))))
                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
                                 (last_leg.get('number'), nconfigs, nsubprocs,
                                  ",".join(['0'] * nsubprocs)))

        # Write out number of configs
        lines.append("# Number of configs")
        lines.append("data mapconfig(0)/%d/" % nconfigs)

        # Write the file
        writer.writelines(lines)

        return s_and_t_channels

    #===========================================================================
    # export the onia files
    #===========================================================================
    def export_onia_files(self, matrix_elements):
        """Configure the files/link of the process according to the model"""

        contains_onia = False
        if isinstance(matrix_elements, group_subprocs.SubProcessGroupList):
            for matrix_element in matrix_elements:
                for me in matrix_element.get('matrix_elements'):
                    if me.get_nonia() > 0:
                        contains_onia = True
                        break
                if contains_onia:
                    break

        if contains_onia:

            (onia_info, onia_ids) = self.get_onia_info(matrix_elements)

            self.create_onia_card(onia_info)

            filename = pjoin(self.dir_path, 'Source', 'MODEL', 'ldme.inc')
            self.write_ldme_file(writers.FortranWriter(filename),
                         onia_ids)

            filename = pjoin(self.dir_path, 'Source', 'MODEL', 'onia_read.inc')
            self.write_onia_read(writers.FortranWriter(filename),
                         onia_ids)

            filename = pjoin(self.dir_path, 'Cards', 'ident_card.dat')
            self.extend_ident_card(filename, onia_ids)


        else:
            filename = pjoin(self.dir_path, 'Source', 'MODEL', 'ldme.inc')
            self.write_ldme_file(writers.FortranWriter(filename),
                         [])

            filename = pjoin(self.dir_path, 'Source', 'MODEL', 'onia_read.inc')
            self.write_onia_read(writers.FortranWriter(filename),
                         [])

        # ldme.inc is included unconditionally by the templates (setcuts.f,
        # driver.f, ...), so the (possibly empty) file has to be reachable from
        # both Source and SubProcesses for onia and non-onia processes alike.
        model_path = self.dir_path + '/Source/MODEL/'
        ln(model_path + '/ldme.inc', self.dir_path + '/Source')
        ln(model_path + '/ldme.inc', self.dir_path + '/SubProcesses')



    def create_onia_card(self, onia_info):
        """ """

        shutil.copy(pjoin(self.mgme_dir, 'Template/Common/Cards/onia_card.dat'),
                               pjoin(self.dir_path,'Cards'))

        # create onia_card
        for card in ['onia_card']:
            if os.path.isfile(pjoin(self.dir_path, 'Cards',card + '.dat')):
                try:
                    with open(pjoin(self.dir_path, 'Cards',card + '_default.dat'), 'w') as f:
                        with open(pjoin(self.dir_path, 'Cards',card + '.dat'),'r') as source:
                            shutil.copyfileobj(source, f)
                        f.write('#*********************************************************************\n')
                        f.write('# Long distance matrix elements (LDME)                               *\n')
                        f.write('#*********************************************************************\n')
                        f.write('Block ldme\n')
                        for onium_info in onia_info:
                            f.write('   {id:7}  {value:.16f}   # LDME for {name}\n'.format(id=onium_info[0],name=onium_info[1],value=onium_info[3]))
                        f.write('#*********************************************************************\n')
                        f.write('# Masses                                                             *\n')
                        f.write('#*********************************************************************\n')
                        f.write('Block onium_mass\n')
                        for onium_info in onia_info:
                            f.write('   {id:7}  {value:.16f}   # mass for {name}\n'.format(id=onium_info[0],name=onium_info[1],value=onium_info[2]))
                    shutil.copy(pjoin(self.dir_path, 'Cards',card + '_default.dat'),
                                   pjoin(self.dir_path, 'Cards', card + '.dat'))
                except IOError:
                    logger.warning("Failed to copy " + card + ".dat to default")



    def get_onia_info(self, matrix_elements):

        info = []
        for matrix_element in matrix_elements:
            for me in matrix_element.get('matrix_elements'):
                for proc in me.get('processes'):
                    for leg in proc.get('legs'):
                        if leg.get('onium'):
                            info += [[abs(leg.get('onium').get('id')),leg.get('onium').get('name').replace('+','').replace('-',''),leg.get('onium').get('mass'),leg.get('onium').get('ldme')]]

        info = sorted(info, key=lambda x: (x[0]))
        for i in reversed(range(1,len(info))):
            if info[i]==info[i-1]:
                del info[i]

        ids = [x[0] for x in info]

        return info, ids



    def write_ldme_file(self, writer, onia_ids):
        """ write ldme.inc """

        ldmes = ["LDME_%i"%(onium_id) for onium_id in onia_ids]
        masses = ["mdl_M%i"%(onium_id) for onium_id in onia_ids]

        lines = []
        if onia_ids:
            lines.append("DOUBLE PRECISION %s"% \
                            (",".join(str(x) for x in ldmes)))
            lines.append("DOUBLE PRECISION %s"% \
                            (",".join(str(x) for x in masses)))
            lines.append("COMMON/LDME/ %s"% \
                            (",".join(str(x) for x in ldmes)))
            lines.append("COMMON/ONIUM_MASS/ %s"% \
                            (",".join(str(x) for x in masses)))

        # Write the file
        writer.writelines(lines)



    def write_onia_read(self, writer, onia_ids):
        """write onia_read.inc"""

        lines = []
        for onium_id in onia_ids:
            lines.append("CALL LHA_GET_REAL(NONIA,ONIA,VALUE,'LDME_{id}',LDME_{id},1D0)".format(id=onium_id))

        for onium_id in onia_ids:
            lines.append("CALL LHA_GET_REAL(NONIA,ONIA,VALUE,'mdl_M{id}',mdl_M{id},-1D0)".format(id=onium_id))

        # Write the file
        writer.writelines(lines)



    def extend_ident_card(self, card, onia_ids):
        """append ldmes to ident_card.dat"""

        if os.path.isfile(card):
            with open(card, 'a') as f:
                for onium_id in onia_ids:
                    f.write("\nldme {id} LDME_{id}\n".format(id=onium_id))

                for onium_id in onia_ids:
                    f.write("\nonium_mass {id} mdl_M{id}\n".format(id=onium_id))

        else:
            raise MadGraph5Error("LDMEs cannot be added to 'ident_card.dat'")



    #===========================================================================
    # Onia helper methods
    #===========================================================================

    def get_ldme_product(self, matrix_element):

        onia = []
        ldmes = []
        for proc in matrix_element.get('processes'):
            for leg in proc.get('legs'):
                if leg.get('onium'):
                    if leg.get('onium').get('index') not in onia:
                        onia += [leg.get('onium').get('index')]
                        ldmes += ['LDME_{id}'.format(id=abs(leg.get('onium').get('id')))]

        ldme_product = '*'.join(ldmes)

        return ldme_product


    def get_ldme_perturbative(self, matrix_element):

        ldmes = []
        for proc in matrix_element.get('processes'):
            onia = {}
            for leg in proc.get('legs'):
                if leg.get('onium'):
                    # dileptionia have perturbative LDMEs
                    if abs(leg.get('id')) in [11,13,15]:
                        try:
                            if onia[leg.get('onium').get('index')]:
                                state = ''
                                if (leg.get('onium').get('S')==0 and \
                                    leg.get('onium').get('L')==0 and \
                                    leg.get('onium').get('J')==0):
                                    state = '1S0'
                                elif (leg.get('onium').get('S')==1 and \
                                    leg.get('onium').get('L')==0 and \
                                    leg.get('onium').get('J')==1):
                                    state = '3S1'
                                elif (leg.get('onium').get('S')==0 and \
                                    leg.get('onium').get('L')==1 and \
                                    leg.get('onium').get('J')==1):
                                    state = '1P1'
                                elif (leg.get('onium').get('S')==1 and \
                                    leg.get('onium').get('L')==1 and \
                                    leg.get('onium').get('J')==0):
                                    state = '3P0'
                                elif (leg.get('onium').get('S')==1 and \
                                    leg.get('onium').get('L')==1 and \
                                    leg.get('onium').get('J')==1):
                                    state = '3P1'
                                elif (leg.get('onium').get('S')==1 and \
                                    leg.get('onium').get('L')==1 and \
                                    leg.get('onium').get('J')==2):
                                    state = '3P2'
                                id = abs((leg.get('onium').get('id')))
                                particles = [onia[leg.get('onium').get('index')],abs(leg.get('id'))]
                                ldmes.append((id,min(particles),max(particles),state,leg.get('onium').get('N')))
                        except:
                            onia[leg.get('onium').get('index')] = abs(leg.get('id'))

        ldmes = sorted(list(set(ldmes)))
        ldme_perturbative = ''
        for ldme in ldmes:
            alpha = 'ABS(GC_3)**2/16D0/ATAN(1D0)'
            if ldme[1]==11:
                mass1 = 'MDL_ME'
            elif ldme[1]==13:
                mass1 = 'MDL_MM'
            elif ldme[1]==15:
                mass1 = 'MDL_MTA'
            if ldme[2]==11:
                mass2 = 'MDL_ME'
            elif ldme[2]==13:
                mass2 = 'MDL_MM'
            elif ldme[2]==15:
                mass2 = 'MDL_MTA'

            # dileptonia
            # The perturbative LDME is multiplied by a factor Nc*N[C]=3*6 to undo the color normalization
            # of the color projection of the quarkonium color-singelt projector.
            if ldme[3]=='1S0':
                ldme_perturbative += 'LDME_{id} = 9D0*({alpha})**3/2D0/ATAN(1D0)*({mass1}*{mass2}/({mass1}+{mass2}))**3'.format(alpha=alpha,id=ldme[0],mass1=mass1,mass2=mass2)
            elif ldme[3]=='3S1':
                ldme_perturbative += 'LDME_{id} = 27D0*({alpha})**3/2D0/ATAN(1D0)*({mass1}*{mass2}/({mass1}+{mass2}))**3'.format(alpha=alpha,id=ldme[0],mass1=mass1,mass2=mass2)
            elif (ldme[3]=='1P1' or ldme[3]=='3P1'):
                ldme_perturbative += 'LDME_{id} = 9D0*({alpha})**5/2D0/ATAN(1D0)*({mass1}*{mass2}/({mass1}+{mass2}))**5'.format(alpha=alpha,id=ldme[0],mass1=mass1,mass2=mass2)
            elif ldme[3]=='3P0':
                ldme_perturbative += 'LDME_{id} = 3D0*({alpha})**5/2D0/ATAN(1D0)*({mass1}*{mass2}/({mass1}+{mass2}))**5'.format(alpha=alpha,id=ldme[0],mass1=mass1,mass2=mass2)
            elif ldme[3]=='3P2':
                ldme_perturbative += 'LDME_{id} = 15D0*({alpha})**5/2D0/ATAN(1D0)*({mass1}*{mass2}/({mass1}+{mass2}))**5'.format(alpha=alpha,id=ldme[0],mass1=mass1,mass2=mass2)

            if ('S' in ldme[3] and ldme[4]>1):
                ldme_perturbative += '/{n}D0\n'.format(n=ldme[4]**3)
            elif ('P' in ldme[3] and ldme[4]>1):
                ldme_perturbative += '*{num}D0/{den}D0\n'.format(num=ldme[4]**2-1,den=ldme[4]**5)
            else:
                ldme_perturbative += '\n'

        return ldme_perturbative



    #===========================================================================
    # Global helper methods
    #===========================================================================

    def coeff(self, ff_number, frac, is_imaginary, Nc_power, Nc_value=3):
        """Returns a nicely formatted string for the coefficients in JAMP lines"""

        total_coeff = ff_number * frac * fractions.Fraction(Nc_value) ** Nc_power

        if total_coeff == 1:
            if is_imaginary:
                return '+imag1*'
            else:
                return '+'
        elif total_coeff == -1:
            if is_imaginary:
                return '-imag1*'
            else:
                return '-'

        res_str = '%+iD0' % total_coeff.numerator

        if total_coeff.denominator != 1:
            # Check if total_coeff is an integer
            res_str = res_str + '/%iD0' % total_coeff.denominator

        if is_imaginary:
            res_str = res_str + '*imag1'

        return res_str + '*'


    def set_fortran_compiler(self, default_compiler, force=False):
        """Set compiler based on what's available on the system"""
               
        # Check for compiler
        if default_compiler['fortran'] and misc.which(default_compiler['fortran']):
            f77_compiler = default_compiler['fortran']
        elif misc.which('gfortran'):
            f77_compiler = 'gfortran'
        elif misc.which('g77'):
            f77_compiler = 'g77'
        elif misc.which('f77'):
            f77_compiler = 'f77'
        elif default_compiler['fortran']:
            logger.warning('No Fortran Compiler detected! Please install one')
            f77_compiler = default_compiler['fortran'] # maybe misc fail so try with it
        else:
            raise MadGraph5Error('No Fortran Compiler detected! Please install one')
        logger.info('Use Fortran compiler ' + f77_compiler)
        
        
        # Check for compiler. 1. set default.
        if default_compiler['f2py']:
            f2py_compiler = default_compiler['f2py']
        else:
            f2py_compiler = ''
        # Try to find the correct one.
        if default_compiler['f2py'] and misc.which(default_compiler['f2py']):
            f2py_compiler = default_compiler['f2py']
        elif misc.default_f2py():
            # this Python's own f2py first: f2py3 on the PATH may build
            # modules for another Python
            f2py_compiler = misc.default_f2py()


        to_replace = {'fortran': f77_compiler, 'f2py': f2py_compiler}
        
        
        self.replace_make_opt_f_compiler(to_replace)
        # Replace also for Template but not for cluster
        if 'MADGRAPH_DATA' not in os.environ and ReadWrite:
            self.replace_make_opt_f_compiler(to_replace, pjoin(MG5DIR, 'Template', 'LO'))
        
        return f77_compiler

    # an alias for backward compatibility
    set_compiler = set_fortran_compiler


    def set_cpp_compiler(self, default_compiler, force=False):
        """Set compiler based on what's available on the system"""
                
        # Check for compiler
        if default_compiler and misc.which(default_compiler):
            compiler = default_compiler
        elif misc.which('g++'):
            #check if clang version
            p = misc.Popen(['g++', '--version'], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE) 
            out, _ = p.communicate()
            out = out.decode(errors='ignore')
            if 'clang' in str(out) and  misc.which('clang'):
                compiler = 'clang'
            else:
                compiler = 'g++'
        elif misc.which('c++'):
            compiler = 'c++'
        elif misc.which('clang'):
            compiler = 'clang'
        elif default_compiler:
            logger.warning('No c++ Compiler detected! Please install one')
            compiler = default_compiler # maybe misc fail so try with it
        else:
            raise MadGraph5Error('No c++ Compiler detected! Please install one')
        logger.info('Use c++ compiler ' + compiler)
        self.replace_make_opt_c_compiler(compiler)
        # Replace also for Template but not for cluster
        if 'MADGRAPH_DATA' not in os.environ and ReadWrite and \
           not __debug__ and not os.path.exists(pjoin(MG5DIR,'bin','create_release.py')):
            self.replace_make_opt_c_compiler(compiler, pjoin(MG5DIR, 'Template', 'LO'))
        
        return compiler


    def replace_make_opt_f_compiler(self, compilers, root_dir = ""):
        """Set FC=compiler in Source/make_opts"""

        assert isinstance(compilers, dict)
        
        mod = False #avoid to rewrite the file if not needed
        if not root_dir:
            root_dir = self.dir_path
            
        compiler= compilers['fortran']
        f2py_compiler = compilers['f2py']
        if not f2py_compiler:
            f2py_compiler = 'f2py'
        for_update= {'DEFAULT_F_COMPILER':compiler,
                     'DEFAULT_F2PY_COMPILER':f2py_compiler}
        make_opts = pjoin(root_dir, 'Source', 'make_opts')

        try:
            common_run_interface.CommonRunCmd.update_make_opts_full(
                            make_opts, for_update)
        except (IOError, OSError) as error:
            if root_dir == self.dir_path:
                # Do NOT continue: without DEFAULT_F_COMPILER make falls back to
                # its builtin $(FC) (f77) and drops $(libext) and
                # -ffixed-line-length-132 as well, so the build fails much later
                # with column-72 errors in unrelated Fortran files.
                raise MadGraph5Error(
                    'Fail to set the fortran compiler in %s: %s' % (make_opts, error))
            # For MG5DIR/Template this is only an optimisation, and a shared
            # install is legitimately read-only.
            logger.info('Fail to set compiler in %s. Trying to continue anyway.'
                        % make_opts)

    def replace_make_opt_c_compiler(self, compiler, root_dir = ""):
        """Set CXX=compiler in Source/make_opts.
        The version is also checked, in order to set some extra flags
        if the compiler is clang (on MACOS)"""
       
        is_clang = misc.detect_if_cpp_compiler_is_clang(compiler)
        is_lc    = misc.detect_cpp_std_lib_dependence(compiler) == '-lc++'


        # list of the variable to set in the make_opts file
        for_update= {'DEFAULT_CPP_COMPILER':compiler,
                     'MACFLAG':'-mmacosx-version-min=10.7' if is_clang and is_lc else '',
                     'STDLIB': '-lc++' if is_lc else '-lstdc++',
                     'STDLIB_FLAG': '-stdlib=libc++' if is_lc and is_clang else ''
                     }

        # for MOJAVE remove the MACFLAG:
        if is_clang:
            import platform
            version, _, _ = platform.mac_ver()
            if not version:# not linux 
                majversion = 14 # set version to remove MACFLAG
            else:
                majversion, version = [int(x) for x in version.split('.',3)[:2]]

            if majversion >= 11 or (majversion ==10 and version >= 14):
                for_update['MACFLAG'] = '-mmacosx-version-min=10.8' if is_lc else ''

        if not root_dir:
            root_dir = self.dir_path
        make_opts = pjoin(root_dir, 'Source', 'make_opts')

        try:
            common_run_interface.CommonRunCmd.update_make_opts_full(
                            make_opts, for_update)
        except (IOError, OSError) as error:
            if root_dir == self.dir_path:
                # see replace_make_opt_f_compiler: silently keeping make's
                # defaults only moves the failure somewhere unrecognisable.
                raise MadGraph5Error(
                    'Fail to set the c++ compiler in %s: %s' % (make_opts, error))
            logger.info('Fail to set compiler in %s. Trying to continue anyway.'
                        % make_opts)
    
        return

#===============================================================================
# ProcessExporterFortranSA
#===============================================================================
class ProcessExporterFortranSA(ProcessExporterFortran):
    """Class to take care of exporting a set of matrix elements to
    MadGraph v4 StandAlone format."""

    matrix_template = "matrix_standalone_v4.inc"
    f2py_template = "matrix_standalone_f2py.inc"
    f2py_wrapper_all ="f2py_wrapper_all.inc"
    f2py_matrix_splitter = "f2py_splitter.py"
    jamp_optim = True
    jamp_orbit = True
    # The only exporter implementing the extended FLAV_IDX decoding. The
    # per-matrix-element cases it still cannot cross (msP/msF, matchbox)
    # are handled by the use_crossing_ic gate in write_matrix_element_v4,
    # which falls back to the uncrossed code. Split orders do cross, through
    # the split-orders template's own holes (fill_crossing_replace_dict_so).
    supports_crossing = True
    default_vector_size = 0
    # standalone only squares the amplitude, so it can use the DDM basis. It
    # still carries the Kleiss-Kuijf reconstruction of the trace JAMPs, because
    # this is the mode used to time the matrix element and madevent pays it.
    ddm_color_basis = 'auto'
    ddm_needs_flow_basis = True
    # When True, emit per-call IAND(WF_FLAVOR_MASK/AMP_FLAVOR_MASK,
    # CURRENT_FLAV_BIT) guards in MATRIX so that wavefunctions and amplitudes
    # which contribute zero for the current input flavor are skipped at
    # runtime. Set to False to revert to the unconditional emission.
    use_flavor_mask = True
    # When True, write the per-subprocess f2py wrapper (and the makefile rules
    # building matrix2py from it). It is written against the entry points of
    # the default matrix template, so an exporter whose template carries a
    # different API has to turn it off rather than ship a file that cannot be
    # compiled.
    write_f2py_interface = True

    def __init__(self, *args,**opts):
        """add the format information compare to standard init"""

        if 'format' in opts:
            self.format = opts['format']
            del opts['format']
        else:
            self.format = 'standalone_fortran'

        self.prefix_info = {}
        # The other matrix elements written for a key of prefix_info, {key:
        # [info]}. With flavor grouping several matrix elements can have the
        # same (merged) codes, each for its own flavors: g q > z q g $$ b has
        # other diagrams for q = b.
        self.same_pdg_info = {}
        # proc_prefix -> (recorded crossing-table rows, complete flag, {K: D}),
        # filled per subprocess directory and written out by
        # write_crossing_records; see recorded_crossing_codes.
        self.crossing_records = {}
        # {proc_prefix: {K: [1-based flavors]}}, see recorded_crossing_flavors
        self.crossing_flavors = {}
        # proc_prefix of the matrix elements written from the split-orders
        # template: their GET_ALL_INTER returns one INTER per squared split
        # order, so the f2py dispatch calls GET_ALL_INTER_SUMSO instead.
        self.split_order_prefixes = set()
        # proc_prefix of the matrix elements given an EIK_HOOK (--color_links)
        self.eikonal_prefixes = set()
        ProcessExporterFortran.__init__(self, *args, **opts)
        if self.color_link_multiplicities() is not None:
            # the colour-link matrices are written in the trace basis
            # (fks_common.born_basis_link_matrices), so the JAMPs have to be
            # in it too
            self.ddm_color_basis = 'never'

    def color_link_multiplicities(self):
        """The output option --color_links (asked by the NLO reweighting):
        None without it, 'all' for --color_links=True, else the set of the
        numbers of external legs of the matrix elements to give the
        colour-linked Borns to (the Borns of the NLO processes; their real
        emissions do not need them), e.g. --color_links=4,5."""
        option = (self.cmd_options or {}).get('color_links') \
            if isinstance(self.cmd_options, dict) else None
        if option is None or option is False or \
           str(option).strip().lower() in ('false', 'none', '0', ''):
            return None
        if option is True or str(option).strip().lower() == 'true':
            return 'all'
        return set(int(n) for n in str(option).split(',') if n.strip())

    def get_eikonal_link_routine(self, matrix_element, replace_dict,
                                 split_orders):
        """(hook, routine) giving this matrix element the eikonal sum of its
        colour-linked Borns, or None when it gets none (no --color_links for
        its multiplicity, or fewer than two coloured legs).

        The NLO reweighting (calculate_nlo_weight) rescales the FKS soft
        counterterms with the ratio of
            S = sum_l E_l B_l,   E_l = p_m.p_n / ((p_m.k)(p_n.k)),
        over the colour links l = (m, n) of fks_common.find_color_links
        (pairs of coloured legs once, the self-link of a massive one
        included), the very links and colour-linked Borns B_l of sborn_sf.
        These differ from E_l of eikonal_reduced by the factor 1 - y_ij,
        which is common to all the links. k is the direction of the soft
        parton, set from python with the f2py entry SET_EIKONAL
        (/RW_EIKONAL/, see write_f2py_splitter).

        B_l is the Born with the colour matrix of the link, in the colour
        basis of the Born (fks_common.born_basis_link_matrices), so EIK_HOOK
        only needs the JAMPs of MATRIX: called right after GET_MATRIX, it
        replaces the |M|^2 of the helicity by S when SET_EIKONAL switched it
        on, and returns at once otherwise. SMATRIX then sums the helicities,
        selects the squared orders and normalises S as it does the Born."""
        import madgraph.fks.fks_common as fks_common
        import madgraph.iolibs.export_fks as export_fks

        wanted = self.color_link_multiplicities()
        nexternal = len(matrix_element.get('processes')[0].get('legs'))
        if wanted is None or (wanted != 'all' and nexternal not in wanted):
            return None
        col_basis = matrix_element.get('color_basis')
        if not col_basis:
            return None
        process = matrix_element.get('processes')[0]
        links_info = fks_common.find_color_links(
            fks_common.to_fks_legs(process.get('legs'), process.get('model')),
            symm=True, pert='QCD')
        if not links_info:
            return None
        links = fks_common.born_basis_link_matrices(col_basis, links_info)
        ncolor = replace_dict['ncolor']
        if links[0]['ncolor'] != ncolor:
            raise MadGraph5Error('colour-link matrices of %s in a basis of %d '
                                 'elements for %d JAMPs' % (
                                 process.nice_string(), links[0]['ncolor'],
                                 ncolor))
        prefix = replace_dict['proc_prefix']
        nlinks = len(links)
        data = export_fks.ProcessExporterFortranFKS.get_color_link_data_lines(
            [l['matrix'] for l in links], ncolor)
        data += ['DATA (LINK_M(I),I=0,%d) /%s/' % (nlinks - 1,
                 ','.join(str(l['link'][0]) for l in links)),
                 'DATA (LINK_N(I),I=0,%d) /%s/' % (nlinks - 1,
                 ','.join(str(l['link'][1]) for l in links))]

        if split_orders:
            jamp_decl = ['      INTEGER NAMPSO, NSQAMPSO',
                         '      PARAMETER (NAMPSO=%d, NSQAMPSO=%d)' % (
                             replace_dict['nAmpSplitOrders'],
                             replace_dict['nSqAmpSplitOrders']),
                         '      COMPLEX*16 JAMP(NCOLOR,NAMPSO)',
                         '      REAL*8 RES(NSQAMPSO)',
                         '      INTEGER M, N',
                         '      INTEGER %sSQSOINDEX' % prefix]
            contract = [
                '      RES(:)=0D0',
                '      DO M=1,NAMPSO',
                '        CF_INDEX=0',
                '        DO I=1,NCOLOR',
                '          ZTEMP=(0D0,0D0)',
                '          DO J=I,NCOLOR',
                '            CF_INDEX=CF_INDEX+1',
                '            ZTEMP=ZTEMP+W(CF_INDEX)*JAMP(J,M)',
                '          ENDDO',
                '          DO N=1,NAMPSO',
                '            RES(%(p)sSQSOINDEX(M,N))=RES(%(p)sSQSOINDEX(M,N))'
                '+DBLE(ZTEMP*DCONJG(JAMP(I,N)))' % {'p': prefix},
                '          ENDDO',
                '        ENDDO',
                '      ENDDO']
            hook = '\n       CALL %sEIK_HOOK(P,JAMP,RES)' % prefix
        else:
            jamp_decl = ['      COMPLEX*16 JAMP(NCOLOR)',
                         '      REAL*8 RES']
            contract = [
                '      RES=0D0',
                '      CF_INDEX=0',
                '      DO I=1,NCOLOR',
                '        ZTEMP=(0D0,0D0)',
                '        DO J=I,NCOLOR',
                '          CF_INDEX=CF_INDEX+1',
                '          ZTEMP=ZTEMP+W(CF_INDEX)*JAMP(J)',
                '        ENDDO',
                '        RES=RES+DBLE(ZTEMP*DCONJG(JAMP(I)))',
                '      ENDDO']
            hook = '\n      CALL %sEIK_HOOK(P,JAMP,%sMATRIX)' % (prefix, prefix)

        routine = [
            '',
            '      SUBROUTINE %sEIK_HOOK(P, JAMP, RES)' % prefix,
            'C     The eikonal sum of the colour-linked Borns of this',
            'C     helicity in place of RES, when /RW_EIKONAL/ is on: see',
            'C     ProcessExporterFortranSA.get_eikonal_link_routine.',
            '      IMPLICIT NONE',
            '      INTEGER NEXTERNAL, NCOLOR, NLINKS, NCOLTRI',
            '      PARAMETER (NEXTERNAL=%d, NCOLOR=%d, NLINKS=%d)' % (
                nexternal, ncolor, nlinks),
            '      PARAMETER (NCOLTRI=NCOLOR*(NCOLOR+1)/2)',
            '      REAL*8 P(0:3,NEXTERNAL)'] + jamp_decl + [
            '      DOUBLE PRECISION RW_EIK_K(0:3)',
            '      INTEGER RW_EIK_ON, RW_EIK_NCALL',
            '      COMMON/RW_EIKONAL/RW_EIK_K, RW_EIK_ON, RW_EIK_NCALL',
            '      INTEGER CF(NCOLTRI,0:NLINKS-1), DENOM(0:NLINKS-1)',
            '      INTEGER LINK_M(0:NLINKS-1), LINK_N(0:NLINKS-1)',
            '      DOUBLE PRECISION W(NCOLTRI), E, PMN, PMK, PNK',
            '      COMPLEX*16 ZTEMP',
            '      INTEGER I, J, L, LM, LN, CF_INDEX'] + data + [
            '      IF (RW_EIK_ON.EQ.0) RETURN',
            '      DO I=1,NCOLTRI',
            '        W(I)=0D0',
            '      ENDDO',
            '      DO L=0,NLINKS-1',
            '        LM=LINK_M(L)',
            '        LN=LINK_N(L)',
            '        PMN=P(0,LM)*P(0,LN)-P(1,LM)*P(1,LN)-P(2,LM)*P(2,LN)'
            '-P(3,LM)*P(3,LN)',
            '        PMK=P(0,LM)*RW_EIK_K(0)-P(1,LM)*RW_EIK_K(1)'
            '-P(2,LM)*RW_EIK_K(2)-P(3,LM)*RW_EIK_K(3)',
            '        PNK=P(0,LN)*RW_EIK_K(0)-P(1,LN)*RW_EIK_K(1)'
            '-P(2,LN)*RW_EIK_K(2)-P(3,LN)*RW_EIK_K(3)',
            '        E=PMN/(PMK*PNK)/DENOM(L)',
            '        DO I=1,NCOLTRI',
            '          W(I)=W(I)+E*CF(I,L)',
            '        ENDDO',
            '      ENDDO'] + contract + [
            '      RW_EIK_NCALL=RW_EIK_NCALL+1',
            '      END',
            '']
        self.eikonal_prefixes.add(prefix)
        return hook, '\n'.join(routine)

    def get_proc_prefix(self, matrix_element, default=''):
        """The prefix the entry points of this matrix element carry.

        The drivers written next to matrix.f (check_sa.f,
        check_sa_born_splitOrders.f) call those entry points by name, so they
        have to be given the very prefix write_matrix_element_v4 used --
        which is *not* always the one the caller passed in (matchbox derives
        its own). Both go through here so they cannot drift apart.
        """
        return default

    def get_matrix_template(self, matrix_element):
        """The template write_matrix_element_v4 writes this matrix element from.

        Also asked by the drivers, which have to know which entry points the
        file they link against actually contains: only the default template
        carries the full standalone API, and the msP/msF, split-orders and
        matchbox variants each carry a subset (see matrix_template_provides).

        For the split-orders variant the dividing line is the crossing. It
        always carries the parts of the default template that mean something
        without one (the canonical helicity encoder/decoder feeding
        PROCESS_NHEL, the C-parity de-duplication, the flavor-aware
        denominator accessor GET_NHEL_IDX). Everything that exists only to
        decode an extended FLAV_IDX comes through holes of its own, which
        fill_crossing_replace_dict_so leaves empty without crossing -- so an
        uncrossed FKS/MadLoop born gets none of it -- and fills with crossing:
        so_cross_decode/so_cross_apply decode and apply the crossing in
        SMATRIX, so_pdg_function opts into GET_PDG_FOR_FLAVOR, and
        so_crossing_routines opts into the default template's crossing
        routines plus the split-order density twins of
        matrix_standalone_splitOrders_crossing_v4.inc (GET_DENSITY_IDX,
        GET_ALL_INTER_SUMSO_IDX, GET_ALL_INTER_SO_CROSSED, GET_INTER_RESCALE).
        Its own FLAVOR-array density stack stays uncrossed. use_crossing_ic
        threads IC through this template like the default one. The one
        further difference is the external helicity label: the row number
        here, the canonical code there, because MadLoop passes a row.
        test_splitorders_template_carries_the_standalone_api pins all of it.

        --hel_recycling is deliberately not special-cased: it rewrites
        SMATRIX/MATRIX but appends every other routine verbatim from
        self.matrix_template, so the answer is the same.

        A bound state (onium) replaces the default template by its onium
        variant, which carries none of the crossing or density entry points.
        No other template has an onium variant, so any other choice is refused.
        """
        if self.opt['export_format'] == 'standalone_msP':
            template = 'matrix_standalone_msP_v4.inc'
        elif self.opt['export_format'] == 'standalone_msF':
            template = 'matrix_standalone_msF_v4.inc'
        elif matrix_element.get('processes')[0].get('split_orders'):
            if self.opt['export_format'] in ('madloop_matchbox', 'matchbox'):
                template = 'matrix_standalone_matchbox_splitOrders_v4.inc'
            else:
                template = 'matrix_standalone_splitOrders_v4.inc'
        else:
            template = self.matrix_template

        if matrix_element.get_nonia() > 0:
            # MATRIX projects the constituents itself, so the HELAS calls run
            # on P_ONIA / NHEL_ONIA / IC_ONIA / FLAVOR_ONIA, which only the
            # onium templates declare (MadSpin's msP/msF, matchbox and split
            # orders have none).
            if template != 'matrix_standalone_v4.inc':
                raise MadGraph5Error(
                    "Bound states (onia) are only supported by the plain "
                    "standalone matrix element, but this process selected "
                    "'%s'. Split orders and the MadSpin/matchbox outputs "
                    "have no onium template." % template)
            if matrix_element.get_npwave() == 0:
                return 'matrix_standalone_v4_onia.inc'
            return 'matrix_standalone_v4_onia_pwave.inc'
        return template

    def matrix_template_provides(self, matrix_element, marker):
        """True when the matrix element file carries the routine named by
        *marker*, i.e. when the template it is written from mentions it.

        Nothing but the linker knows this for sure, and it only says so once
        the driver is already broken -- and it never gets the chance, because
        this exporter's `make` never compiles what it writes. Reading the
        template is the next best thing, and it is the same string the writer
        substitutes into.

        It is a plain substring search, so a template comment that names a
        routine it does NOT define makes this answer True for it. Templates
        therefore describe a deliberately omitted entry point rather than
        naming it.
        """
        template = self.get_matrix_template(matrix_element)
        if template not in self._matrix_template_cache:
            self._matrix_template_cache[template] = open(
                pjoin(_file_path, 'iolibs', 'template_files', template)).read()
        return marker in self._matrix_template_cache[template]

    def matrix_template_has_pdg_decoder(self, matrix_element):
        """True when the matrix element file defines GET_PDG_FOR_FLAVOR.

        Two templates emit it, through holes of their own: the default one
        always (%(flavor_pdg_function)s), the split-orders one only when the
        crossing machinery is written (%(so_pdg_function)s -- without a
        crossing there is nothing for it to decode). Asking for one hole name
        would answer 'no' for the other template even though the routine is
        right there, which is how the crossing demonstration went missing from
        a folded split-orders output that could perfectly well run it.
        """
        return any(self.matrix_template_provides(matrix_element, marker)
                   for marker in ('%(flavor_pdg_function)s',
                                  '%(so_pdg_function)s'))

    # template name -> text, so the lookup above costs one read per output
    _matrix_template_cache = {}

    def zero_tchannel_width(self):
        """True if the t-channel widths are set to zero (zerowidth_tchannel)
        as in madevent: by default for the reweighting (standalone_rw) and
        MadSpin (standalone_msP/msF) outputs, not for standalone. The output
        option --zerowidth_tchannel=True/False overrides it (used by MadSpin
        for its standalone outputs). Never for the loop outputs."""

        export_format = self.opt['export_format']
        if export_format not in ['standalone_fortran', 'standalone_rw',
                                 'standalone_msP', 'standalone_msF']:
            return False
        output_options = self.opt.get('output_options') or {}
        if 'zerowidth_tchannel' in output_options:
            return banner_mod.ConfigFile.format_variable(
                output_options['zerowidth_tchannel'], bool, 'zerowidth_tchannel')
        return export_format != 'standalone_fortran'

    # helper function for customise helas writer
    def custom_helas_call(self, call, arg):
        """Tag the propagator width with fk_ as madevent does, such that the
        HelasCallWriter sets the t-channel widths to zero like in the generated
        sample. The remaining tags are removed in write_matrix_element_v4."""

        if arg['mass'] == '%(M)s,%(W)s,' and self.zero_tchannel_width():
            arg['mass'] = '%(M)s,fk_%(W)s,'
        return call, arg

    def copy_template(self, model):
        """Additional actions needed for setup of Template
        """

        self.model = model
        #First copy the full template tree if dir_path doesn't exit
        if os.path.isdir(self.dir_path):
            return
        
        logger.info('initialize a new standalone directory: %s' % \
                        os.path.basename(self.dir_path))
        temp_dir = pjoin(self.mgme_dir, 'Template/LO')
        
        # Create the directory structure
        os.mkdir(self.dir_path)
        os.mkdir(pjoin(self.dir_path, 'Source'))
        os.mkdir(pjoin(self.dir_path, 'Source', 'MODEL'))
        os.mkdir(pjoin(self.dir_path, 'Source', 'DHELAS'))
        os.mkdir(pjoin(self.dir_path, 'SubProcesses'))
        os.mkdir(pjoin(self.dir_path, 'bin'))
        os.mkdir(pjoin(self.dir_path, 'bin', 'internal'))
        os.mkdir(pjoin(self.dir_path, 'lib'))
        os.mkdir(pjoin(self.dir_path, 'Cards'))
        
        # Information at top-level
        #Write version info
        shutil.copy(pjoin(temp_dir, 'TemplateVersion.txt'), self.dir_path)
        try:
            shutil.copy(pjoin(self.mgme_dir, 'MGMEVersion.txt'), self.dir_path)
        except IOError:
            MG5_version = misc.get_pkg_info()
            open(pjoin(self.dir_path, 'MGMEVersion.txt'), 'w').write( \
                "5." + MG5_version['version'])
        
        
       

        if model['running_elements']:
            fsock = open( pjoin(self.mgme_dir, 'madgraph', 'iolibs', 'template_files', 'makefile_sa_f_sp'), 'r')
            text = fsock.read()
            fsock.close()
            fsock = open(pjoin(self.dir_path, 'SubProcesses', 'makefileP'),'w')
            text = text.replace('LINKLIBS =  -L../../lib/', 'LINKLIBS =  -L../../lib/ -lrunning')
            text = text.replace('LIBS =', 'LIBS = $(LIBDIR)/librunning.$(libext)')
            fsock.write(text)
            fsock.close()
        else:
            # Add file in SubProcesses
            shutil.copy(pjoin(self.mgme_dir, 'madgraph', 'iolibs', 'template_files', 'makefile_sa_f_sp'), 
                    pjoin(self.dir_path, 'SubProcesses', 'makefileP'))
        

                        
        # Add file in Source
        # atomic_copy, not shutil.copy: the source is MG5DIR/Template/LO's
        # make_opts, a file shared by every MadGraph7 process using this
        # installation and rewritten in place by each of them
        # (set_fortran_compiler / set_cpp_compiler), so a plain read of it can
        # come back empty. The destination is then compiled against. This is how
        # a MadSpin decay-ME directory ends up with an empty
        # madspin_me/Source/make_opts and a build that silently falls back to
        # make's builtins.
        misc.atomic_copy(pjoin(temp_dir, 'Source', 'make_opts'), 
                         pjoin(self.dir_path, 'Source'))   

        # add the makefile 
        filename = pjoin(self.dir_path,'Source','makefile')
        self.write_source_makefile(writers.FileWriter(filename),model)          

        # add default vector.inc for SA code
        #filename = pjoin(self.dir_path, 'Source', 'vector.inc')
        #self.write_vector_inc_for_sa(writers.FileWriter(filename), model)

    #===========================================================================
    # handling vector.inc (needed by the model) for SA (assuming no batch)
    #===========================================================================     
    #def write_vector_inc_for_sa(self, writer, model):
    #    """ """
#
#        text="""
#        INTEGER WARP_SIZE
#       PARAMETER (WARP_SIZE=1)
#       INTEGER NB_WARP
#       PARAMETER (NB_WARP=1)
#       INTEGER VECSIZE_MEMMAX
#       PARAMETER (VECSIZE_MEMMAX=1)
#
#"""
#        writer.write(text)
#        return


    #===========================================================================
    # export model files
    #===========================================================================
    def export_model_files(self, model_path):
        """export the model dependent files for V4 model"""

        super(ProcessExporterFortranSA,self).export_model_files(model_path)
        # Add the routine update_as_param in v4 model 
        # This is a function created in the UFO  
        text="""
        subroutine update_as_param()
          call setpara('param_card.dat',.false.)
          return
        end
        """
        ff = open(os.path.join(self.dir_path, 'Source', 'MODEL', 'couplings.f'),'a')
        ff.write(text)
        ff.close()        
        
        text = open(pjoin(self.dir_path,'SubProcesses','check_sa.f')).read()
        text = text.replace('call setpara(\'param_card.dat\')', 'call setpara(\'param_card.dat\', .true.)')
        fsock = open(pjoin(self.dir_path,'SubProcesses','check_sa.f'), 'w')
        fsock.write(text)
        fsock.close()
        
        self.make_model_symbolic_link()

    #===========================================================================
    # write a procdef_mg5 (an equivalent of the MG4 proc_card.dat)
    #===========================================================================
    def write_procdef_mg5(self, file_pos, modelname, process_str):
        """ write an equivalent of the MG4 proc_card in order that all the Madevent
        Perl script of MadEvent4 are still working properly for pure MG5 run.
        Not needed for StandAlone so just return
        """
        
        return


    #===========================================================================
    # Make the Helas and Model directories for Standalone directory
    #===========================================================================
    def make(self):
        """Run make in the DHELAS and MODEL directories, to set up
        everything for running standalone
        """

        source_dir = pjoin(self.dir_path, "Source")
        logger.info("Running make for Source directory")
        try:
            misc.compile(cwd=source_dir, mode='fortran')
        except Exception as error:
            logger.warning(
                "Running 'make' in %s failed; falling back to building "
                "libdhelas and libmodel individually. This normally indicates "
                "a problem in Source/makefile and should be reported. The "
                "failure was:\n%s", source_dir, error)
            # Build through the libext-agnostic phony targets that both
            # Source/makefile templates provide, not '../lib/libXXX.a':
            # the latter is only a real target when the makefile was
            # configured with the default static libext. With 'dynamic' set
            # (make_opts) libext is 'so'/'dylib', the makefile then only
            # knows '../lib/libdhelas.$(libext)', and make stops with
            #     No rule to make target `../lib/libdhelas.a'
            # -- which is what ends up reported to the user instead of the
            # real failure logged just above.
            try:
                misc.compile(arg=['libdhelas'], cwd=source_dir, mode='fortran')
                misc.compile(arg=['libmodel'], cwd=source_dir, mode='fortran')
            except Exception:
                # The per-library build is only a work-around; the useful
                # diagnostic is why the plain 'make' failed, so report that.
                raise error

    #===========================================================================
    # Create proc_card_mg5.dat for Standalone directory
    #===========================================================================
    def finalize(self, matrix_elements, history, mg5options, flaglist, second_exporter=None):
        """Finalize Standalone MG4 directory by 
           generation proc_card_mg5.dat
           generate a global makefile
           """
            
        compiler =  {'fortran': mg5options['fortran_compiler'],
                     'cpp': mg5options['cpp_compiler'],
                     'f2py': mg5options['f2py_compiler']}

        self.compiler_choice(compiler)
        self.make()

        # Standalone helicity recycling: now that libdhelas/libmodel are built,
        # run the good-helicity / zero-amplitude warm-up probes and re-optimize
        # each matrix.f (no-op unless --hel_recycling was requested).
        self._run_hel_recycling_warmups(compiler.get('fortran'))

        # Write command history as proc_card_mg5
        if history and os.path.isdir(pjoin(self.dir_path, 'Cards')):
            output_file = pjoin(self.dir_path, 'Cards', 'proc_card_mg5.dat')
            history.write(output_file)
        ProcessExporterFortran.finalize(self, matrix_elements, 
                                             history, mg5options, flaglist)
        open(pjoin(self.dir_path,'__init__.py'),'w')
        open(pjoin(self.dir_path,'SubProcesses','__init__.py'),'w')

        if False:#'mode' in self.opt and self.opt['mode'] == "reweight":
            #add the module to handle the NLO weight
            files.copytree(pjoin(MG5DIR, 'Template', 'RWGTNLO'),
                          pjoin(self.dir_path, 'Source'))
            files.copytree(pjoin(MG5DIR, 'Template', 'NLO', 'Source', 'PDF'),
                           pjoin(self.dir_path, 'Source', 'PDF'))
            self.write_pdf_opendata()
            
        if not self.write_f2py_interface:
            # no f2py_matrix_wrapper.f was written, so there is nothing for the
            # matrix2py rules below to build
            pass
        elif self.prefix_info:
            self.write_f2py_splitter()
            self.write_f2py_makefile(self.model)
            self.write_f2py_check_sa(matrix_elements,
                            pjoin(self.dir_path,'SubProcesses','check_sa.py'))
        else:
            # create a single makefile to compile all the subprocesses
            text = '''\n# For python linking (require f2py part of numpy)\nifeq ($(origin MENUM),undefined)\n  MENUM=2\nendif\n'''
            deppython = ''
            rules = ''
            for Pdir in os.listdir(pjoin(self.dir_path,'SubProcesses')):
                if os.path.isdir(pjoin(self.dir_path, 'SubProcesses', Pdir)):
                    rules += '%(0)s/matrix$(MENUM)py.so:\n\tcd %(0)s;make matrix$(MENUM)py.so\n'% {'0': Pdir}
                    deppython += ' %(0)s/matrix$(MENUM)py.so ' % {'0': Pdir}
            # 'all' must be the first rule: it is the default goal of a plain
            # 'make', which would otherwise build only the first P directory.
            text += 'all: %s\n\techo \'done\'\n' % deppython
            text += rules

            ff = open(pjoin(self.dir_path, 'SubProcesses', 'makefile'),'a')
            ff.write(text)
            ff.close()


    def write_f2py_splitter(self):
        """write a function to call the correct matrix element"""

        template = open(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', self.f2py_matrix_splitter)).read()
        template2 = open(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', self.f2py_wrapper_all)).read()

        allids = list(self.prefix_info.keys())
        allprefix = [self.prefix_info[key][0] for key in allids]
        allncomb = [self.prefix_info[key][2] for key in allids]
        alliden = [self.prefix_info[key][3] for key in allids] 
        min_nexternal = min([len(ids[0]) for ids in allids])
        max_nexternal = max([len(ids[0]) for ids in allids])
        max_ncomb = max(info[2] for _, info in self._all_prefix_info())

        info = []
        for (key, pid), value in self.prefix_info.items():
            prefix, tag = value[0], value[1]
            info.append('#PY %s : %s # %s %s' % (tag, key, prefix, pid))

        # The merged-code rewrite and the dispatch below work on LPDGS, a local
        # copy of the caller's PDGS: f2py hands an int32 numpy array straight
        # through for intent(in), so rewriting PDGS itself turned a reused
        # [2,-2,-11,11] into [81,-81,-82,82] and the next call silently
        # answered for d d~. Legs beyond npdg stay 0, which matches no process.
        flavor_text= "  flavor(:) = 1\n"
        flavor_text += "  lpdgs(:) = 0\n"
        flavor_text += " do i =1, min(npdg, %i)\n" % max_nexternal
        flavor_text += " lpdgs(i) = pdgs(i)\n"
        nb = 0
        for pdg, pids in self.model['merged_particles'].items():
            for group_pos, pid in enumerate(pids, 1):
                if nb !=0:
                    flavor_text += ' else'
                else:
                    flavor_text += ' '
                nb += 1
                # flavor(i) is the 1-based position of the actual PDG within
                # the merged-particle group; lpdgs(i) is rewritten to carry
                # the merged-particle ID (with the original sign).
                flavor_text += 'if (abs(lpdgs(i)).eq.%i)then\n flavor(i) = %i\n lpdgs(i) = Sign(%i, lpdgs(i))\n' % (pid, group_pos, pdg)
        if nb>0:
            flavor_text += 'endif\n'
        flavor_text += " enddo\n"

        # `text` dispatches to the raw per-process routines (GET_ALL_INTER /
        # GET_DENSITY), which still take the FLAVOR(NEXTERNAL) array and resolve
        # the flavor index internally. `smtext` is the smatrixhel dispatch: the
        # raw SMATRIXHEL now takes the resolved FLAV_IDX (not the FLAVOR array),
        # so we resolve FLAVOR->FLAV_IDX inline with the per-process
        # GET_FLAVOR_INDEX (which is part of matrix.f, hence linked into this
        # all_matrix module) before calling SMATRIXHEL.
        #
        # With merged particles a caller can legitimately hand us a leg ordering
        # the generated FLAV_TABLE does not tabulate (`u d > z u d` on a table
        # that only holds `d u > z d u`), for which GET_FLAVOR_INDEX answers the
        # 0 sentinel and the matrix element is 0.  FLAVOR_ORDER_REPAIR (below)
        # absorbs that here, once, for every python caller -- MadSpin's density
        # and reweighting's smatrixhel alike -- so no caller has to know about
        # the table's ordering convention.  It is only emitted for a model with
        # merged particles; without them every ME has a single all-ones flavor
        # and the generated file is unchanged.  (A prefix_info filled by another
        # exporter in the short, pre-repair form keeps the old wrapper rather
        # than crashing on the missing ninitial/nflav entries.)
        use_repair = nb > 0 and all(len(v) > 5
                                    for v in self.prefix_info.values())
        momenta = 'pfix' if use_repair else 'p'
        helicities = 'hfix' if use_repair else 'lnhel'
        positions = 'POSFIX' if use_repair else 'POS'
        text = []
        smtext = []
        smatrixhel_prefixes = set()
        other_order = False
        # The matrix elements a crossed subprocess is folded into (see
        # crossed_smatrixhel_routine): their PDG chains get an `else` branch
        # trying the folded crossings before giving up on the PDG codes.
        crossed_next = self.crossed_smatrixhel_nexternal()

        for n_ext in range(min_nexternal, max_nexternal+1):
            current_id = [ids[0] for ids in allids if len(ids[0])==n_ext]
            current_pid = [ids[1] for ids in allids if len(ids[0])==n_ext]
            if not current_id:
                continue
            # The multiplicity guard is written even for a single
            # multiplicity: LPDGS only copies the first MIN(NPDG, maxpart)
            # codes, so without it a PDGS array of the wrong length matched
            # on its leading codes, while the crossed fallback
            # (F77_CROSSED_SMATRIXHEL/DENSITY) refuses it with NPDG.EQ.N.
            if n_ext == min_nexternal:
                line = '       if (npdg.eq.%i)then' % n_ext
            else:
                line = '       else if (npdg.eq.%i)then' % n_ext
            text.append(line)
            smtext.append(line)

            # several matrix elements can serve the same codes, for different
            # flavors (see same_pdg_info): the next one is tried (i_me > 0) if
            # the flavor asked for is not in the table of the previous one
            # me_pdgs: the codes of the matrix element if in another order
            slots = []
            for ii, key in enumerate(zip(current_id, current_pid)):
                infos = [(self.prefix_info[key], None)]
                if use_repair:
                    infos += [(info_me, None) for info_me in
                              self.same_pdg_info.get(key, [])]
                    infos += self._other_order_info(key)
                slots += [(ii, i_me, info_me, me_pdgs) for i_me,
                          (info_me, me_pdgs) in enumerate(infos)]
            for ii, i_me, info_me, me_pdgs in slots:
                pdgs, pid = current_id[ii], current_pid[ii]
                condition = '.and.'.join(['%i.eq.lpdgs(%i)' %(pdg, i+1) for i, pdg in enumerate(pdgs)])
                if i_me:
                    line = ' if (.not.found) then\n found = .true.'
                elif ii==0:
                    line = ' if(%s.and.(procid.le.0.or.procid.eq.%d)) then ! %i' % (condition, pid, ii)
                else:
                    line = ' else if(%s.and.(procid.le.0.or.procid.eq.%d)) then ! %i' % (condition,pid,ii)
                text.append(line)
                smtext.append(line)
                prefix = info_me[0]
                smatrixhel_prefixes.add(prefix)
                if use_repair:
                    repair = (' call flavor_order_repair(%sget_flavor_index,'
                              ' %sget_flavor, %i, %i, %i, .true., flavor,'
                              ' lpdgs, p, pfix, legof)' % (
                                  prefix, prefix, n_ext, info_me[4],
                                  info_me[5]))
                    miss = '%sget_flavor_index(flavor).eq.0' % prefix
                    if me_pdgs:
                        other_order = True
                        repair = (' call flavor_other_order(%sget_flavor_index,'
                                  ' %sget_flavor, %i, %i, %i, (/%s/), flavor,'
                                  ' lpdgs, p, pfix, legof, found)' % (
                                      prefix, prefix, n_ext, info_me[4],
                                      info_me[5], ','.join(map(str, me_pdgs))))
                        miss = '.not.found'
                    text.append(repair)
                    # GET_ALL_INTER fixes the helicity of every other leg from
                    # NHEL, by leg position: the helicities move with their
                    # legs (HFIX), so the repair stays a pure relabelling.
                    text.append('%(helperm)s')
                    # POS names the legs whose helicity is an open index of
                    # the density: each follows its leg too (POSFIX), in the
                    # same order, so rho keeps the caller's rows and columns.
                    # Frozen in place, they left an ordering that needs one
                    # of them moved (u~ d~ > u~ d~, POS = 1 2, on a table
                    # holding d~ u~ > d~ u~) at a silent 0.
                    text.append(self._f2py_pos_follow_legs)
                    # an ordering the table still does not hold is a miss:
                    # the crossed fallback, then NaN (FOUND, below)
                    text.append(' if (%s) then' % miss)
                    text.append(' found = .false.')
                    text.append(' else')
                    # a request for one helicity code names the helicity of
                    # each leg in the caller's order: re-key it through the
                    # same permutation (FLAVOR_ORDER_HEL), so that each leg
                    # keeps its helicity (left unrepaired, it answered 0).
                    smtext.append(repair)
                    # as for the density: an ordering the repair could not
                    # resolve is a miss (crossed fallback, then NaN), not a
                    # SMATRIXHEL call with the 0 flavor index
                    smtext.append(' if (%s) then' % miss)
                    smtext.append(' found = .false.')
                    smtext.append(' else')
                    smtext.append(' nhelfix = nhel')
                    smtext.append(' if (nhel.ge.1) then')
                    smtext.append(' call %sget_nhel_idx(%sget_flavor_index('
                                  'flavor), frden, frtab)' % (prefix, prefix))
                    if me_pdgs:
                        # the code is one of the table in the caller's order
                        smtext.append(' call %sget_nhel_idx(1, frden, frtab2)'
                                      % self.prefix_info[(pdgs, pid)][0])
                        smtext.append(' call flavor_other_hel(nhel, %i, %i, '
                                      'frtab2, frtab, legof, nhelfix)' %
                                      (n_ext, info_me[2]))
                    else:
                        smtext.append(' call flavor_order_hel(nhel, %i, %i, '
                                      'frtab, legof, nhelfix)' %
                                      (n_ext, info_me[2]))
                    smtext.append(' endif')
                # a split-order GET_ALL_INTER fills INTER(NSQAMPSO,*): the
                # f2py buffer holds one split-order sum, see
                # GET_ALL_INTER_SUMSO (GET_DENSITY sums them itself)
                if prefix in getattr(self, 'split_order_prefixes', ()):
                    text.append(' call %s%%(fct_name_so)s' % prefix)
                else:
                    text.append(' call %s%%(fct_name)s' % prefix)
                if use_repair:
                    text.append(' endif')
                smtext.append(' call %ssmatrixhel(%s, %s, %sget_flavor_index('
                              'flavor), ans)' % (prefix, momenta, 'nhelfix'
                                                 if use_repair else 'nhel',
                                                 prefix))
                if use_repair:
                    smtext.append(' endif')
                if i_me:
                    text.append(' endif')
                    smtext.append(' endif')
            # No PDG branch matched: try the folded crossings, and otherwise
            # report the miss (FOUND, see the template): every entry point
            # answers NaN with an ERROR line for a process it does not serve.
            # Every entry point also tries them after a branch whose
            # ordering did not resolve: a folded crossing may serve a
            # flavor combination the matched matrix element does not hold.
            for lines in (text, smtext):
                lines.append(' else')
                lines.append(' found = .false.')
                lines.append(' endif')
            if n_ext in crossed_next:
                text.append(' if (.not.found) call %(fct_cross)s')
                smtext.append(' if (.not.found) call %(f2py_prefix)s'
                              'f77_crossed_smatrixhel(pdgs, lpdgs, procid,'
                              ' npdg, p, nhel, ans, found)')
        #close the function: any other NPDG is not served
        for lines in (text, smtext):
            lines.append(' else')
            lines.append(' found = .false.')
            lines.append('endif')

        # INTEGER declarations for the per-process GET_FLAVOR_INDEX functions
        # used inline by the smatrixhel dispatch (their name does not start with
        # i-n, so they default to REAL without an explicit declaration).
        # With the ordering repair on, the same two per-process routines are
        # also *passed* to FLAVOR_ORDER_REPAIR, hence the EXTERNAL statements,
        # and every wrapper needs the repaired-momenta scratch array (PFIX)
        # and the leg map (LEGOF).
        flavor_index_decl = '\n'.join('  integer %sget_flavor_index' % prefix
                                      for prefix in sorted(smatrixhel_prefixes))
        if use_repair:
            flavor_index_decl += '\n' + '\n'.join(
                '  external %sget_flavor_index\n  external %sget_flavor'
                % (prefix, prefix) for prefix in sorted(smatrixhel_prefixes))
            flavor_index_decl += ('\n  double precision pfix(0:3,%i)'
                                  '\n  integer legof(%i)'
                                  % (max_nexternal, max_nexternal))
            # the density's and get_all_inter's open legs, moved with
            # their legs (_f2py_pos_follow_legs)
            density_decl = '  integer posfix(n_changing), j'
            # f77_smatrixhel's helicity table (GET_NHEL_IDX, up to MAXPART x
            # the largest NCOMB) and code for FLAVOR_ORDER_HEL
            smatrixhel_decl = ('  integer frtab(%i), frden, nhelfix'
                               % (max_nexternal * max_ncomb))
            flavor_repair_function = open(pjoin(MG5DIR, 'madgraph', 'iolibs',
                    'template_files', 'f2py_flavor_order_repair.inc')).read()
            flavor_repair_function %= {'maxpart': max_nexternal}
            if other_order:
                smatrixhel_decl += '\n  integer frtab2(%i)' % (
                                                    max_nexternal * max_ncomb)
                flavor_repair_function += '\n\n' + open(pjoin(MG5DIR,
                    'madgraph', 'iolibs', 'template_files',
                    'f2py_flavor_other_order.inc')).read() % {
                                                    'maxpart': max_nexternal}
        else:
            flavor_repair_function = ''
            smatrixhel_decl = ''
            density_decl = ''

        # smatrixhel_idx: the same dispatch keyed on the 1-based matrix-element
        # slot (the get_pdg_order / get_prefix index) instead of on the PDG
        # codes, taking the extended FLAV_IDX as given. A FOLDED crossed
        # subprocess has no PDG branch of its own -- that is the whole point of
        # folding -- so the PDG dispatch finds it only by scanning the crossings
        # (f77_crossed_smatrixhel); a caller that resolved the crossing itself
        # (through GET_PDG_FOR_FLAVOR) holds a slot and an extended index
        # instead and comes in here. It shares f77_smatrixhel's alphas/scale2
        # handling so that a crossed and an uncrossed evaluation of the same
        # event use the exact same running couplings.
        idxtext = []
        for i, prefix in enumerate(allprefix, 1):
            keyword = 'if' if i == 1 else 'else if'
            idxtext.append(' %s (procindex.eq.%i) then' % (keyword, i))
            idxtext.append(' call %ssmatrixhel(p, nhel, flav_idx, ans)' % prefix)
        if idxtext:
            idxtext.append(' endif')

        all_prefix = set([k[0] for k in self.prefix_info.values()])
        setpara_for_each_matrix = ''
        for prefix in all_prefix:
            setpara_for_each_matrix += " CALL %sINITIALISEMODEL(PATH)\n" % prefix


        params = self.get_model_parameter(self.model)
        parameter_setup =[]
        for key, var in params.items():
            if not key or not var:
                continue
            parameter_setup.append('        CASE ("%s")\n          %s = value' 
                                   % (key, var))

        # part for the resetting of the helicity
        helreset_def = []
        helreset_setup = []
        for prefix in misc.make_unique(info[0] for _, info in
                                       self._all_prefix_info()):
            helreset_setup.append(' %shelreset = .true. ' % prefix)
            helreset_def.append(' logical %shelreset \n common /%shelreset/ %shelreset' % (prefix, prefix, prefix))
        
        #nhel
        all_nhel_f2py = ' '
        all_nhel = ''
        all_iden = ''
        nhel_template_f2py = """
        subroutine %(f2py_prefix)s%(prefix)sget_nhel_entry()
        integer %(prefix)snhel(%(next)s,%(ncombs)s)
        common/%(f2py_prefix)s%(prefix)sPROCESS_NHEL/%(prefix)sNHEL
        call %(f2py_prefix)sf77_%(prefix)sget_nhel_entry(%(prefix)sNHEL)

        return
        end 
"""
        nhel_template = """subroutine %(f2py_prefix)sf77_%(prefix)sget_nhel_entry(NHEL)
        integer NHEL(%(next)s,%(ncombs)s)
        integer idendummy
C       Fill NHEL through GET_NHEL rather than reading the
C       PROCESS_NHEL common directly. With the canonical helicity
C       encoder/decoder the table is materialized at runtime
C       (GET_NHEL calls FILL_NHEL), so an early caller -- e.g.
C       reweighting building its per-config helicity map at init,
C       before any matrix-element evaluation -- would otherwise
C       read a table of zeros. Every standalone matrix.f defines
C       GET_NHEL (materializing or DATA-backed), so this also
C       stays correct for split-order processes.
        call %(prefix)sget_nhel(idendummy, NHEL)
        return
        end
"""

        f2py_prefix = ''
        if self.opt['output_options'] and 'prefixf2py' in self.opt['output_options']:
            f2py_prefix = 'f%s_' % self.opt['output_options']['prefixf2py']

        done_prefix = set()
        for prefix, ids, ncomb, iden in zip(allprefix, allids, allncomb, alliden):
            if prefix in done_prefix:
                continue
            done_prefix.add(prefix)
            all_nhel += nhel_template % {'prefix': prefix, 
                                         'next': len(ids[0]), 
                                         'ncombs': ncomb,
                                         'f2py_prefix': f2py_prefix}
            all_nhel_f2py += nhel_template_f2py % {'prefix': prefix, 
                                                   'next': len(ids[0]), 
                                                   'ncombs': ncomb, 
                                                   'f2py_prefix': f2py_prefix}
        # Build IDENS entries ONCE per ME slot (must align 1-to-1 with get_pdg_order / allids).
        all_iden = ''
        for i, iden in enumerate(alliden, start=1):
            all_iden += ' idens(%s) = %s \n' % (i, iden)
        #misc.sprint(all_iden)


        # the crossed fallback reads the caller's PDGS: it is never rewritten
        # (the merged codes live in LPDGS), so no copy is needed. The density
        # and get_all_inter dispatches fall back the same way (their `else`
        # branch above), get_all_inter with the caller's LNHEL copy.
        if crossed_next:
            crossed_routine = self.crossed_smatrixhel_routine(
                f2py_prefix, max_nexternal,
                max_ncomb if use_repair else None) \
                + '\n' + self.crossed_order_routine(f2py_prefix, max_nexternal)
            crossed_density = self.crossed_density_routine(f2py_prefix,
                                                           max_nexternal)
            crossed_inter = self.crossed_get_all_inter_routine(f2py_prefix,
                                                               max_nexternal)
        else:
            crossed_routine = crossed_density = crossed_inter = ''
        formatting = {'python_information':'\n'.join(info), 
                          'smatrixhel': '\n'.join(smtext) % {'f2py_prefix': f2py_prefix},
                          'crossed_smatrixhel': crossed_routine,
                          'crossed_density': crossed_density,
                          'crossed_get_all_inter': crossed_inter,
                          'smatrixhel_idx': '\n'.join(idxtext),
                          'flavor_index_decl': flavor_index_decl,
                          'smatrixhel_decl': smatrixhel_decl,
                          'density_decl': density_decl,
                          'maxpart': max_nexternal,
                          'nb_me': len(allids),
                          'pdgs': ','.join(str(pdg[i]) if i<len(pdg) else '0' 
                                           for i in range(max_nexternal) for (pdg,pid) in allids),
                          'prefix':'\',\''.join(allprefix),
                          'pids': ','.join(str(pid) for (pdg,pid) in allids),
                          'inter_splitter': '\n'.join(text) % {'fct_name': 'GET_ALL_INTER(%s, %s, %s, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, INTER)' % (momenta, helicities, positions),
                                                               'fct_name_so': 'GET_ALL_INTER_SUMSO(%s, %s, %s, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, INTER)' % (momenta, helicities, positions),
                                                               'fct_cross': '%sf77_crossed_get_all_inter(pdgs, lpdgs, procid, npdg, p, lnhel, pos, n_changing, allow_hel, n_comb, inter, found)' % f2py_prefix,
                                                               'helperm': ' do i = 1, npdg\n hfix(i) = lnhel(legof(i))\n enddo'},
                          'flavor_repair_function': flavor_repair_function,
                          'parameter_setup': '\n'.join(parameter_setup),
                          'helreset_def' : '\n'.join(helreset_def),
                          'helreset_setup' : '\n'.join(helreset_setup),
                          'flavormapping': flavor_text,
                          'setpara_for_each_matrix':setpara_for_each_matrix,
                          'nhel': all_nhel,
                          'f2py_prefix': f2py_prefix,
                          'idens_value': all_iden,
                          'density_splitter': '\n'.join(text) % {'fct_name': 'GET_DENSITY(%s, %s, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, ALPHAS, SCALE2, INTER)' % (momenta, positions),
                                                                 'fct_name_so': 'GET_DENSITY(%s, %s, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, ALPHAS, SCALE2, INTER)' % (momenta, positions),
                                                                 'fct_cross': '%sf77_crossed_density(pdgs, lpdgs, procid, npdg, p, pos, n_changing, allow_hel, n_comb, alphas, scale2, inter, found)' % f2py_prefix,
                                                                 'helperm': ''},
                          
                          }

        formatting['lenprefix'] = len(formatting['prefix'])
        text = template % formatting
        fsock = writers.FortranWriter(pjoin(self.dir_path, 'SubProcesses', 'all_matrix.f'),'w')
        fsock.writelines(text)
        fsock.close()
        formatting['nhel'] = all_nhel_f2py
        text = template2 % formatting
        f2py_wrapper_path = pjoin(self.dir_path, 'SubProcesses', 'f2py_wrapper.f')
        fsock = writers.FortranWriter(f2py_wrapper_path,'w')
        fsock.writelines(text)
        fsock.close()

        # Expose the per-process crossing-aware f2py entry points
        # (PY_<prefix>GET_PDG_FOR_FLAVOR / GET_FLAVOR_LAYOUT / GET_NHEL_IDX /
        # GET_DENSITY_IDX, etc.) in the COMBINED all_matrix module.  They live in
        # each subprocess' self-contained f2py_matrix_wrapper.f and call the
        # M<n>_* routines already linked into liball...me; the combined
        # wrapper's PDG entries reach a folded crossed subprocess only by its
        # PDG codes (f77_crossed_*), so a python caller holding an extended
        # index needs these.
        # Concatenate rather than add the files to the f2py command line: f2py's
        # multi-file build leaves the extra wrappers' symbols undefined at
        # dlopen on some platforms, whereas a single scanned source links them.
        # --f2py_per_process=False leaves them out: f2py's code generation
        # grows faster than linearly with the routines of one module (about 14
        # per matrix element), so a 300-subprocess MadSpin output spent over an
        # hour in f2py for entry points MadSpin never calls -- it only uses the
        # dispatching ones above, which reach a folded crossing by its PDG
        # codes (f77_crossed_*).
        wrappers = sorted(glob.glob(pjoin(self.dir_path, 'SubProcesses',
                                          '*', 'f2py_matrix_wrapper.f')))
        per_process = (self.opt['output_options'] or {}).get(
            'f2py_per_process', True)
        if wrappers and str(per_process).lower() not in ('false', '0', 'no'):
            with open(f2py_wrapper_path, 'a') as fsock:
                for wpath in wrappers:
                    fsock.write('\nC     crossing-aware f2py wrappers from %s\n'
                                % os.path.relpath(wpath,
                                    pjoin(self.dir_path, 'SubProcesses')))
                    fsock.write(open(wpath).read())

        if self.eikonal_prefixes:
            # the routines touching /RW_EIKONAL/ go in all_matrix.f, which is
            # linked into the library of the matrix elements: in the f2py
            # wrapper the common block would be another copy (as for
            # f77_set_beampol)
            with open(pjoin(self.dir_path, 'SubProcesses', 'all_matrix.f'),
                      'a') as fsock:
                fsock.write(self.F77_EIKONAL_ROUTINES % {
                    'f2py_prefix': f2py_prefix})
            with open(f2py_wrapper_path, 'a') as fsock:
                fsock.write(self.F2PY_EIKONAL_WRAPPER % {
                    'f2py_prefix': f2py_prefix})

        self.write_crossing_records()

    # The switch of the EIK_HOOK of the matrix elements (--color_links, see
    # get_eikonal_link_routine): SET_EIKONAL(K, 1) makes every smatrixhel call
    # return the eikonal sum of the colour-linked Borns for the soft direction
    # K (in the frame of the momenta handed to smatrixhel), SET_EIKONAL(K, 0)
    # the Born again. GET_EIKONAL_NCALL counts the helicities EIK_HOOK replaced,
    # so that the caller can tell a matrix element without one (whose call
    # returned the Born).
    F77_EIKONAL_ROUTINES = """
      SUBROUTINE %(f2py_prefix)sF77_SET_EIKONAL(K, ON)
      IMPLICIT NONE
      DOUBLE PRECISION K(0:3)
      INTEGER ON, I
      DOUBLE PRECISION RW_EIK_K(0:3)
      INTEGER RW_EIK_ON, RW_EIK_NCALL
      COMMON/RW_EIKONAL/RW_EIK_K, RW_EIK_ON, RW_EIK_NCALL
      DO I=0,3
        RW_EIK_K(I)=K(I)
      ENDDO
      RW_EIK_ON=ON
      RETURN
      END

      SUBROUTINE %(f2py_prefix)sF77_GET_EIKONAL_NCALL(NCALL)
      IMPLICIT NONE
      INTEGER NCALL
      DOUBLE PRECISION RW_EIK_K(0:3)
      INTEGER RW_EIK_ON, RW_EIK_NCALL
      COMMON/RW_EIKONAL/RW_EIK_K, RW_EIK_ON, RW_EIK_NCALL
      NCALL=RW_EIK_NCALL
      RETURN
      END
"""
    F2PY_EIKONAL_WRAPPER = """
      SUBROUTINE %(f2py_prefix)sSET_EIKONAL(K, ON)
CF2PY double precision, intent(in), dimension(0:3) :: K
CF2PY integer, intent(in) :: ON
      IMPLICIT NONE
      DOUBLE PRECISION K(0:3)
      INTEGER ON
      CALL %(f2py_prefix)sF77_SET_EIKONAL(K, ON)
      RETURN
      END

      SUBROUTINE %(f2py_prefix)sGET_EIKONAL_NCALL(NCALL)
CF2PY integer, intent(out) :: NCALL
      IMPLICIT NONE
      INTEGER NCALL
      CALL %(f2py_prefix)sF77_GET_EIKONAL_NCALL(NCALL)
      RETURN
      END
"""

    def crossed_smatrixhel_prefixes(self):
        """{proc_prefix: (nexternal, nflav, recorded rows K, process ids,
        ninitial)} of the matrix elements a crossed subprocess was folded
        into."""
        out = {}
        for (pdgs, pid), info in self._all_prefix_info():
            rows = self.crossing_records.get(info[0], ((), True, {}))[0]
            if not rows or len(info) < 6:
                continue
            entry = out.setdefault(info[0], (len(pdgs), info[5], list(rows),
                                             set(), info[4]))
            entry[3].add(pid)
        return out

    def crossed_smatrixhel_nexternal(self):
        return set(v[0] for v in self.crossed_smatrixhel_prefixes().values())

    def crossed_smatrixhel_routine(self, f2py_prefix, maxpart,
                                   max_ncomb=None):
        """F77_CROSSED_SMATRIXHEL: the PDG entry of a FOLDED crossed subprocess.

        A crossed subprocess folded onto its base (merge_crossing='record') has
        no PDG branch of its own in f77_smatrixhel -- that is what folding
        means -- so a caller selecting it by its PDG codes used to get the
        unset ANS (0 through f2py). It is evaluated by its base at an extended
        FLAV_IDX = K*NFLAV + FLAV, K one of the crossing-table rows the
        generation recorded (crossing_records); GET_PDG_FOR_FLAVOR names the
        process of each such index in its own slot order, so the one asked
        for is found by comparing the signed PDG codes. Legs in another order
        inside the initial or the final state are moved to GET_PDG_FOR_FLAVOR's
        order (F77_CROSSED_ORDER), as the base entries do with
        FLAVOR_ORDER_REPAIR, and a helicity code NHEL .GE. 1 is re-keyed with
        them (FLAVOR_ORDER_HEL, through the crossed process's own table
        GET_NHEL_IDX), so that the folded and the expanded output give the
        same per-helicity value. That needs the repair routines, emitted with
        merged particles only (MAX_NCOMB, the largest NCOMB, is None without
        them: then no two legs of one merged code can differ and nothing
        moves anyway). A call no crossing serves leaves FOUND false (the
        dispatch then answers NaN, F77_NO_PROCESS_ANS).
        The beam swap of a folded crossing is found as well (see
        _crossed_dispatch_routine), a PDG order the expanded output lacks."""
        return self._crossed_dispatch_routine(
            ['      subroutine %sf77_crossed_smatrixhel(pdgs, lpdgs, procid,'
             ' npdg, p, nhel, ans, found)' % f2py_prefix,
             '      implicit none',
             '      integer npdg, procid, nhel',
             '      integer pdgs(npdg), lpdgs(npdg)',
             '      double precision p(0:3,npdg), ans',
             '      logical found'] + (
             ['      integer xtab(%i), xden, nhelfix' % (maxpart * max_ncomb)]
             if max_ncomb else []),
            '      ans = 0d0\n      found = .false.',
            lambda prefix: ([
                '              nhelfix = nhel',
                '              if (nhel.ge.1) then',
                '                call %sget_nhel_idx(idx, xden, xtab)' % prefix,
                '                call flavor_order_hel(nhel, npdg, %i, xtab,'
                ' legof, nhelfix)' % self._prefix_ncomb(prefix),
                '              endif',
                '              call %ssmatrixhel(pfix, nhelfix, idx, ans)'
                % prefix] if max_ncomb else [
                '              call %ssmatrixhel(pfix, nhel, idx, ans)'
                % prefix]) + ['              found = .true.'],
            maxpart, f2py_prefix, '.true.' if max_ncomb else 'nhel.lt.1')

    def _prefix_ncomb(self, prefix):
        """NCOMB of the matrix element written with proc_prefix `prefix`."""
        return max(info[2] for _, info in self._all_prefix_info()
                   if info[0] == prefix)

    def _all_prefix_info(self):
        """The (key, info) of prefix_info and of same_pdg_info"""
        return list(self.prefix_info.items()) + [
            (key, info) for key, infos in self.same_pdg_info.items()
            for info in infos]

    def _other_order_info(self, key):
        """[(info, codes)] of the matrix elements with the (merged) codes of key
        in another order inside the initial and the final state, and which are
        not listed for key. With flavor grouping they can have flavors that the
        ones listed do not have: u u~ > z d d~ and b~ b > z d d~ have different
        diagrams for the request / b (without mirrored beams)."""

        def block_sorted(codes, ninitial):
            return sorted(codes[:ninitial]), sorted(codes[ninitial:])

        (pdgs, pid), info = key, self.prefix_info[key]
        if not any(abs(pdg) in self.model['merged_particles'] for pdg in pdgs):
            return []
        used = [info[0]] + [i[0] for i in self.same_pdg_info.get(key, [])]
        res = []
        for (other, other_pid), other_info in self._all_prefix_info():
            if other_pid == pid and other != pdgs and \
                    other_info[0] not in used and \
                    other_info[2] == info[2] and other_info[4] == info[4] and \
                    block_sorted(other, info[4]) == block_sorted(pdgs, info[4]):
                used.append(other_info[0])
                res.append((other_info, other))
        return res

    # The open legs POS of a density follow their legs through a repaired
    # order (LEGOF(J), the caller's leg in slot J): POSFIX(K) is the slot of
    # the caller's leg POS(K), in the same order K, so the open index K of rho
    # still names that leg and the result is a pure relabelling.
    _f2py_pos_follow_legs = '\n'.join([
        ' do i = 1, n_changing',
        ' posfix(i) = pos(i)',
        ' do j = 1, npdg',
        ' if (legof(j).eq.pos(i)) posfix(i) = j',
        ' enddo',
        ' enddo'])

    def crossed_density_routine(self, f2py_prefix, maxpart):
        """F77_CROSSED_DENSITY: f77_density's twin of F77_CROSSED_SMATRIXHEL.

        The folded crossed subprocess named by the caller's PDGS is found the
        same way, and its density matrix is GET_DENSITY_IDX of the base at that
        extended index, P and POS in the caller's leg order. The legs may be put
        in GET_PDG_FOR_FLAVOR's order, as FLAVOR_ORDER_REPAIR does for the base
        entries, the open legs POS following theirs (_f2py_pos_follow_legs).
        FOUND tells the dispatch whether any process matched."""
        return self._crossed_dispatch_routine(
            ['      subroutine %sf77_crossed_density(pdgs, lpdgs, procid, npdg,'
             ' p, pos, n_changing, allow_hel, n_comb, alphas, scale2, inter,'
             ' found)' % f2py_prefix,
             '      implicit none',
             '      integer npdg, procid, n_changing, n_comb',
             '      integer pdgs(npdg), lpdgs(npdg), pos(n_changing)',
             '      integer allow_hel(n_changing*n_comb)',
             '      double precision p(0:3,npdg), alphas, scale2',
             '      double complex inter(n_comb*(n_comb+1)/2)',
             '      integer posfix(n_changing), i, j',
             '      logical found'],
            '      found = .false.',
            lambda prefix: [self._f2py_pos_follow_legs,
                '              call %sget_density_idx(pfix, posfix, n_changing,'
                ' allow_hel, n_comb, idx, alphas, scale2, inter)' % prefix,
                '              found = .true.'],
            maxpart, f2py_prefix, '.true.')

    def crossed_get_all_inter_routine(self, f2py_prefix, maxpart):
        """F77_CROSSED_GET_ALL_INTER: f77_get_all_inter's twin of
        F77_CROSSED_SMATRIXHEL, calling GET_ALL_INTER_IDX of the base (its
        split-order sum GET_ALL_INTER_SUMSO_IDX for a split-order matrix
        element) at the extended index. P, POS and NHEL all follow the
        caller's legs; NHEL is the caller's copy (LNHEL) and is not written
        to. The legs may be put in GET_PDG_FOR_FLAVOR's order, as for the
        density; NHEL fixes their helicities by position, so it is moved with
        them (HFIX), as POS is (POSFIX), and the result is a pure
        relabelling. FOUND tells the dispatch whether any process matched."""
        so = getattr(self, 'split_order_prefixes', ())
        return self._crossed_dispatch_routine(
            ['      subroutine %sf77_crossed_get_all_inter(pdgs, lpdgs, procid,'
             ' npdg, p, nhel, pos, n_changing, allow_hel, n_comb, inter, found)'
             % f2py_prefix,
             '      implicit none',
             '      integer npdg, procid, n_changing, n_comb',
             '      integer pdgs(npdg), lpdgs(npdg), nhel(npdg), pos(n_changing)',
             '      integer allow_hel(n_changing*n_comb)',
             '      double precision p(0:3,npdg)',
             '      double complex inter(n_comb*(n_comb+1)/2)',
             '      integer hfix(%i), posfix(n_changing), i, j' % maxpart,
             '      logical found'],
            '      found = .false.',
            lambda prefix: [
                '              do i = 1, npdg',
                '                hfix(i) = nhel(legof(i))',
                '              enddo', self._f2py_pos_follow_legs,
                '              call %s%s(pfix, hfix, posfix, n_changing,'
                ' allow_hel, n_comb, idx, inter)' % (
                    prefix, 'get_all_inter_sumso_idx' if prefix in so else
                    'get_all_inter_idx'),
                '              found = .true.'],
            maxpart, f2py_prefix, '.true.')

    def _crossed_dispatch_routine(self, head, init, call, maxpart,
                                  f2py_prefix, repair):
        """The scan shared by the F77_CROSSED_* routines: for each matrix
        element a crossed subprocess was folded into (crossed_smatrixhel_prefixes)
        and each recorded crossing row K and flavor (those of
        recorded_crossing_flavors, table XUSE, if some are not to be used),
        compare GET_PDG_FOR_FLAVOR of the extended index with the caller's PDGS
        and run call(prefix) (the lines evaluating it at IDX, with the momenta
        PFIX) on the first match.
        `head` is the subroutine line and its declarations, `init` the
        statement run first (the no-match answer).

        GET_PDG_FOR_FLAVOR gives one leg order per crossed process, and a
        caller may hand the same process with legs exchanged inside the
        initial or the final state (`u~ d~ > u~ d~` for a row serving
        `u~ d~ > d~ u~`). LPDGS, the caller's merged codes, keeps that to
        legs of one merged code, as for the uncrossed entries. `repair` (a
        Fortran condition) allows that, as FLAVOR_ORDER_REPAIR does for the
        uncrossed entries: when no row matches exactly and the condition
        holds, a second pass accepts a row whose legs only differ by such an
        exchange (F77_CROSSED_ORDER); `call` moves the per-leg data along
        (LEGOF). None keeps the exact match only.

        The recorded rows also hold the beam-swapped partner of a folded
        crossing (its mirror), so this dispatch answers e.g. `u~ u > e+ e- g`
        of p p > e+ e- j too, which the --use_crossing=False output -- one
        PDG branch per generated leg order, mirrors merged -- leaves at NaN.
        That value is exact: the crossed |M|^2 with the two beams (codes,
        momenta and helicities) exchanged. Only beam swaps recorded as a
        crossing row are reached: with grouped subprocesses the base's own
        (a mirror of the base, not a row) stays NaN in both outputs. The rows
        are needed by madevent and the python consumers
        (recorded_crossing_codes), so this superset is kept, not filtered."""
        lines = head + ['      integer xpdgs(%i), legof(%i), ik, f, idx,'
                        ' ipass, npass' % (maxpart, maxpart),
                        '      double precision pfix(0:3,%i)' % maxpart,
                        '      logical same']
        cond = repair or '.false.'
        data, body = [], []
        for prefix, (nexternal, nflav, rows, pids, ninitial) in \
                sorted(self.crossed_smatrixhel_prefixes().items()):
            lines.append('      integer %sxrows(%i)' % (prefix, len(rows)))
            data.append('      data %sxrows /%s/' % (
                prefix, ','.join('%i' % K for K in rows)))
            restricted = self.crossing_flavors.get(prefix)
            if restricted:
                if '      integer iuse' not in lines:
                    lines.append('      integer iuse')
                lines.append('      integer %sxuse(%i)' % (
                    prefix, len(rows) * nflav))
                use = [1 if K not in restricted or f in restricted[K] else 0
                       for K in rows for f in range(1, nflav + 1)]
                data += ['      data (%sxuse(iuse), iuse=%i,%i) /%s/' % (
                             prefix, i + 1, min(i + 20, len(use)),
                             ','.join('%i' % u for u in use[i:i + 20]))
                         for i in range(0, len(use), 20)]
            procs = ''.join('.or.procid.eq.%i' % pid for pid in sorted(pids))
            body += [
                '      if (npdg.eq.%i.and.(procid.le.0%s)) then' % (nexternal,
                                                                    procs),
                '        do ik = 1, %i' % len(rows),
                '          do f = 1, %i' % nflav] + ([
                '            if (%sxuse((ik-1)*%i + f).eq.0) cycle' % (
                    prefix, nflav)] if restricted else []) + [
                '            idx = %sxrows(ik)*%i + f' % (prefix, nflav),
                '            call %sget_pdg_for_flavor(idx, xpdgs)' % prefix,
                '            call %sf77_crossed_order(npdg, %i, xpdgs, pdgs,'
                ' lpdgs, ipass.eq.2, p, pfix, legof, same)' % (
                    f2py_prefix, ninitial),
                '            if (same) then'] + call(prefix) + [
                '              return',
                '            endif',
                '          enddo',
                '        enddo',
                '      endif']
        return '\n'.join(lines + data + [init,
                          '      npass = 1',
                          '      if (%s) npass = 2' % cond,
                          '      do ipass = 1, npass'] + body +
                         ['      enddo', '      return', '      end'])

    def crossed_order_routine(self, f2py_prefix, maxpart):
        """F77_CROSSED_ORDER: does the caller's leg order PDGS read XPDGS,
        the order a crossing row serves? With MOVE, legs of the same merged
        code (LPDGS) may be exchanged inside the initial or inside the final
        state; PFIX gets the momenta in XPDGS's order, and LEGOF(J) is the
        caller's leg now in slot J (a density's open legs follow it)."""
        return '''      subroutine %(fp)sf77_crossed_order(next, nini, xpdgs, pdgs, lpdgs, move, p, pfix, legof, ok)
C     Exchanging two legs of one merged code inside the
C     initial or the final state only renames external
C     lines, so |M|^2 and the density matrix are unchanged
C     (the open legs of a density move with their legs).
      implicit none
      integer next, nini
      integer xpdgs(next), pdgs(next), lpdgs(next)
      integer legof(next)
      logical move, ok
      double precision p(0:3,next), pfix(0:3,next)
      integer perm(%(maxpart)i), i, j, k, lo, hi
      logical taken(%(maxpart)i)
      do j = 1, next
        perm(j) = 0
        taken(j) = .false.
      enddo
C     fixed points first, so only the legs that must move do
      do j = 1, next
        if (pdgs(j).eq.xpdgs(j)) then
          perm(j) = j
          taken(j) = .true.
        endif
      enddo
      ok = .false.
      do j = 1, next
        if (perm(j).ne.0) cycle
        if (.not.move) return
        if (j.le.nini) then
          lo = 1
          hi = nini
        else
          lo = nini + 1
          hi = next
        endif
        do i = lo, hi
          if (taken(i)) cycle
          if (pdgs(i).ne.xpdgs(j).or.lpdgs(i).ne.lpdgs(j)) cycle
          perm(j) = i
          taken(i) = .true.
          exit
        enddo
        if (perm(j).eq.0) return
      enddo
      ok = .true.
      do j = 1, next
        legof(j) = perm(j)
        do k = 0, 3
          pfix(k, j) = p(k, perm(j))
        enddo
      enddo
      return
      end
''' % {'fp': f2py_prefix, 'maxpart': maxpart}

    def write_crossing_records(self):
        """List the folded crossed subprocesses for the python consumers of the
        combined f2py module (see recorded_crossing_codes).

        GET_PDG_FOR_FLAVOR tells a caller what process an extended FLAV_IDX
        evaluates, but not which rows serve a subprocess the generation folded
        (with --crossing_table=all the table also holds merely applicable
        crossings). Only generation knows the difference, so it is recorded
        here, one line per matrix element,

            <proc_prefix> <complete> <crossing row K> ...
            perm <proc_prefix> <K> <base leg in input slot 1> ...
            flav <proc_prefix> <K> <FLAV> ...

        with <complete> 0 when a recorded crossed process could not be matched
        to a runtime crossing, or when get_prefix does not name the matrix
        element because another one has the same codes (same_pdg_info) -- the
        consumer must then not trust the list to
        cover every folded subprocess. The file is always written (empty lists
        included) so that its absence means "produced before this existed", and
        a consumer can tell that apart from "nothing was folded".

        The codes are rows K of the matrix element's crossing table
        (FLAV_IDX = K*NFLAV + FLAV); a 'perm' line gives, for each row, the
        base leg sitting in each input slot, so the consumer never has to
        re-derive the permutation. A 'flav' line is only there for a row that
        must not be used with every flavor, and lists the ones to use: the
        others give processes that were not generated
        (recorded_crossing_flavors)."""
        path = pjoin(self.dir_path, 'SubProcesses', 'crossed_flavors.dat')
        named = [info[0] for info in self.prefix_info.values()]
        with open(path, 'w') as fsock:
            fsock.write('# folded crossed subprocesses, written by MadGraph7\n')
            fsock.write('# <proc_prefix> <complete> <crossing row K> ...\n')
            fsock.write('# perm <proc_prefix> <K> <base leg in input slot 1> '
                        '... (1-based)\n')
            fsock.write('# flav <proc_prefix> <K> <flavor> ... (1-based, the '
                        'only ones to use with this row)\n')
            for prefix in sorted(self.crossing_records):
                codes, complete, perms = self.crossing_records[prefix]
                complete = complete and (prefix in named or not codes)
                fsock.write('%s %d%s\n' % (prefix, 1 if complete else 0,
                                           ''.join(' %d' % c for c in codes)))
                for K in codes:
                    fsock.write('perm %s %d%s\n' % (
                        prefix, K, ''.join(' %d' % (d + 1) for d in perms[K])))
                for K, flavors in sorted(
                        self.crossing_flavors.get(prefix, {}).items()):
                    fsock.write('flav %s %d%s\n' % (
                        prefix, K, ''.join(' %d' % flav for flav in flavors)))

    def get_model_parameter(self, model):
        """ returns all the model parameter
        """
        params = {}
        for p in model.get('parameters')[('external',)]:
            name = p.name
            nopref = name[4:] if name.startswith('mdl_') else name
            params[nopref] = name
            
            block = p.lhablock
            lha = '_'.join([str(i) for i in p.lhacode])
            params['%s_%s' % (block.upper(), lha)] = name

        if model['running_elements']:
            for block in self.model.get_running_blocks():
                params['%s__scale' % (block.upper())] = 'mdl__%s__scale' % (block.upper())
                params['mdl__%s__scale' % (block.upper())] = 'mdl__%s__scale' % (block.upper())

        return params                      
                                        
    def write_f2py_matrix_wrapper(self, writer, replace_dict):
        """ Write the f2py wrapper for matrix element."""

        path =pjoin(_file_path, 'iolibs', 'template_files', self.f2py_template)
        template = open(path).read()
        writer.write(template % replace_dict)

    def write_f2py_check_sa(self, matrix_element, writer):
        """ Write the general check_sa.py in SubProcesses that calls all processes successively."""
        # To be implemented. It is just an example file, i.e. not crucial.
        return
    
    def write_f2py_makefile(self, model):
        """ """
        template = pjoin(self.mgme_dir, 'madgraph', 'iolibs', 'template_files', 'makefile_sa_f2py')
        destination = pjoin(self.dir_path, 'SubProcesses', 'makefile')

        # Add file in SubProcesses
        if model['running_elements']:
            text = open(template,'r').read()
            text = text.replace('LINKLIBS_ME =  -L../lib/', 'LINKLIBS_ME =  -L../lib/ -lrunning ')
            text = text.replace('LINKLIBS_ALL =  -L../lib/', 'LINKLIBS_ALL =  -L../lib/ -lrunning ')
            open(destination, 'w').write(text)
        else:
             shutil.copy(template, destination)

    def create_MA5_cards(self,*args,**opts):
        """ Overload the function of the mother so as to bypass this in StandAlone."""
        pass

    def compiler_choice(self, compiler):
        """ Different daughter classes might want different compilers.
        So this function is meant to be overloaded if desired."""
        
        self.set_compiler(compiler)

    #===========================================================================
    # generate_subprocess_directory
    #===========================================================================
    def generate_subprocess_directory(self, matrix_element,
                                         fortran_model, number, **opt):
        """Generate the Pxxxxx directory for a subprocess in MG4 standalone,
        including the necessary matrix.f and nexternal.inc files"""

        # Helper
        def compute_iden_from_pdgs(ids, ninitial, model):
            """
            Helper function to compute denominator factor
            """
            def nhel_from_particle(p):
                spin = int(p.get('spin'))
                # for massless vectors use 2 helicities not 3
                mass = p.get('mass')
                if spin == 3 and (mass == 'ZERO' or str(mass).upper() == 'ZERO'):
                    return 2
                return spin

            def color_dim_from_particle(p):
                # In UFO, color is typically 1, 3, -3, 8, ...
                return abs(int(p.get('color')))

            incoming = ids[:ninitial]
            iden = 1
            for pid in incoming:
                p = model.get_particle(pid)
                iden *= nhel_from_particle(p) * color_dim_from_particle(p)
            return int(iden)
        
        cwd = os.getcwd()
        # Create the directory PN_xx_xxxxx in the specified path
        dirpath = pjoin(self.dir_path, 'SubProcesses', \
                       "P%s" % matrix_element.get('processes')[0].shell_string())

        if self.opt['sa_symmetry']:
            # avoid symmetric output
            for i,proc in enumerate(matrix_element.get('processes')):
                   
                tag = proc.get_tag()     
                legs = proc.get('legs')[:]
                leg0 = proc.get('legs')[0]
                leg1 = proc.get('legs')[1]
                if not leg1.get('state'):
                    proc.get('legs')[0] = leg1
                    proc.get('legs')[1] = leg0
                    flegs = proc.get('legs')[2:]
                    for perm in itertools.permutations(flegs):
                        for i,p in enumerate(perm):
                            proc.get('legs')[i+2] = p
                        dirpath2 =  pjoin(self.dir_path, 'SubProcesses', \
                               "P%s" % proc.shell_string())
                        #restore original order
                        proc.get('legs')[2:] = legs[2:]              
                        if os.path.exists(dirpath2):
                            proc.get('legs')[:] = legs
                            return 0
                proc.get('legs')[:] = legs

        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        #try:
        #    os.chdir(dirpath)
        #except os.error:
        #    logger.error('Could not cd to directory %s' % dirpath)
        #    return 0

        logger.info('Creating files in directory %s' % dirpath)




        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        # Create the matrix.f file and the nexternal.inc file
        if self.opt['export_format']=='standalone_msP':
            filename = pjoin(dirpath, 'matrix_prod.f')
        else:
            filename = pjoin(dirpath, 'matrix.f')
            
        proc_prefix = ''
        if 'prefix' in self.cmd_options:
            if self.cmd_options['prefix'] == 'int':
                proc_prefix = 'M%s_' % number
            elif self.cmd_options['prefix'] == 'proc':
                proc_prefix = matrix_element.get('processes')[0].shell_string().split('_',1)[1]
            else:
                raise Exception('--prefix options supports only \'int\' and \'proc\'')
            ncomb = matrix_element.get_helicity_combinations()
            # nexternal/ninitial/nflav describe the flavor table of this ME and
            # are what all_matrix.f needs to repair a leg ordering that
            # GET_FLAVOR_INDEX does not tabulate (see write_f2py_splitter).
            nflav = self._build_flav_table_flat(matrix_element)[0]
            #iden = matrix_element.get_denominator_factor()
            for proc in matrix_element.get('processes'):
                ids = [l.get('id') for l in proc.get('legs_with_decays')]
                iden = compute_iden_from_pdgs(ids, ninitial, self.model)
                key = (tuple(ids), proc.get('id'))
                if key in self.prefix_info and \
                                   self.prefix_info[key][0] != proc_prefix:
                    self.same_pdg_info.setdefault(key, []).insert(
                                                    0, self.prefix_info[key])
                self.prefix_info[key] = [proc_prefix,
                        proc.get_tag(), ncomb, iden, ninitial, nflav]
            # Which CROSS codes of this matrix element name a crossed subprocess
            # this generation actually requested. Only a python caller holding
            # them can walk the folded crossings without also evaluating the
            # merely-applicable ones; write_f2py_splitter exports them.
            self.crossing_records[proc_prefix] = \
                self.recorded_crossing_codes(matrix_element)
            self.crossing_flavors[proc_prefix] = \
                self.recorded_crossing_flavors(matrix_element)
            if self.get_matrix_template(matrix_element) == \
                                    'matrix_standalone_splitOrders_v4.inc':
                self.split_order_prefixes.add(proc_prefix)

        template = open(pjoin(self.mgme_dir, 'madgraph', 'iolibs', 'template_files', 'makefile_sa_f_sp'),'r')
        text = template.read()
        template.close()
        fsock = open(pjoin(self.dir_path, 'SubProcesses', 'makefileP'),'w')
        fsock.write(text)
        fsock.close()

        # The drivers call the matrix element by name, so they need the prefix
        # write_matrix_element_v4 will actually use -- which for matchbox is
        # not the one passed in here.
        driver_prefix = self.get_proc_prefix(matrix_element, proc_prefix)

        #important to put that first
        if self.format == 'standalone_fortran':
            filename2 = pjoin(dirpath, 'check_sa.f')
            self.write_check_sa(writers.FortranWriter(filename2), matrix_element, driver_prefix)


        replace_dict = self.write_matrix_element_v4(
            writers.FortranWriter(filename),
            matrix_element,
            fortran_model,
            proc_prefix=proc_prefix,
            return_replace_dict=True)
        calls = replace_dict.get('return_value', 0)

        if self.write_f2py_interface:
            self.write_f2py_matrix_wrapper(
                writers.FortranWriter(pjoin(dirpath, 'f2py_matrix_wrapper.f')),
                                      replace_dict=replace_dict)

            # Python convenience wrapper letting callers pass either a FLAVOR
            # array or a single flavor index to the f2py matrix2py module
            # (dispatches to the array or *_idx Fortran entry point). Static
            # helper, copied as-is.
            shutil.copy(pjoin(_file_path, 'iolibs', 'template_files',
                              'f2py_flavor_dispatch.py'),
                        pjoin(dirpath, 'flavor_dispatch.py'))


        if self.opt['export_format'] == 'standalone_msP':
            filename =  pjoin(dirpath,'configs_production.inc')
            mapconfigs, s_and_t_channels = self.write_configs_file(\
                writers.FortranWriter(filename),
                matrix_element)

            filename =  pjoin(dirpath,'props_production.inc')
            self.write_props_file(writers.FortranWriter(filename),
                             matrix_element,
                             s_and_t_channels)

            filename =  pjoin(dirpath,'nexternal_prod.inc')
            self.write_nexternal_madspin(writers.FortranWriter(filename),
                             nexternal, ninitial)

        if self.opt['export_format']=='standalone_msF':
            filename = pjoin(dirpath, 'helamp.inc')
            ncomb=matrix_element.get_helicity_combinations()
            self.write_helamp_madspin(writers.FortranWriter(filename),
                             ncomb)
            
        filename = pjoin(dirpath, 'nexternal.inc')
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        if matrix_element.get_nonia()>0:
            filename = pjoin(dirpath, 'onia.inc')
            self.write_onia_file(writers.FortranWriter(filename),
                         matrix_element)

            npwave = matrix_element.get_npwave()
            if npwave>0:
                helas_dir = pjoin(self.dir_path, 'Source', 'DHELAS')
                try:
                    helas_dir_copy = pjoin(self.dir_path, 'Source', 'DHELAS%s'%(npwave))
                    # copy once: a copy onto an existing directory nests into it
                    if not os.path.isdir(helas_dir_copy):
                        cp(helas_dir,helas_dir_copy)
                    filename = pjoin(helas_dir_copy, 'dual_opts.inc')
                    self.write_dual_opts_file(writers.FortranWriter(filename),
                                matrix_element)
                except FileExistsError:
                    pass

            filename = pjoin(dirpath, 'pmassonia.inc')
            self.write_pmassonia_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = pjoin(dirpath, 'pmass.inc')
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = pjoin(dirpath, 'ngraphs.inc')
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           len(matrix_element.get_all_amplitudes()))
        


        # Generate diagrams
        if not 'noeps' in self.opt['output_options'] or self.opt['output_options']['noeps'] != 'True':
            filename = pjoin(dirpath, "matrix.ps")
            plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                                 get('diagrams'),
                                              filename,
                                              model=matrix_element.get('processes')[0].\
                                                 get('model'),
                                              amplitude=True)
            logger.info("Generating Feynman diagrams for " + \
                         matrix_element.get('processes')[0].nice_string())
            plot.draw()

        linkfiles = ['check_sa.f', 'coupl.inc', 'coupl.f90']
        if self.format == 'standalone_fortran':
            linkfiles = ['coupl.inc', 'coupl.f90']


        filename = pjoin(dirpath, 'check_sa.f')
        self.write_check_sa(writers.FortranWriter(filename),
                           matrix_element,
                           proc_prefix=driver_prefix)


        linkfiles = ['coupl.inc', 'coupl.f90']
        if matrix_element.get_nonia()>0:
            linkfiles += ['ldme.inc']
        for file in linkfiles:
            ln('../%s' % file, cwd=dirpath)
        directory, library = self.helas_suffixes(matrix_element)
        self.record_gauge_of_dir(matrix_element, dirpath)
        if directory:
            path1 = pjoin(dirpath,'../makefileP')
            path2 = pjoin(dirpath,'makefile')
            with open(path1, "r") as f:
                content = f.readlines()
            with open(path2, "w") as f:
                for line in content:
                    l = line.replace('dhelas','dhelas'+library).replace('DHELAS','DHELAS'+directory)
                    f.write(l)
                    if 'make_opts' in line:
                        f.write('FFLAGS += -I../../Source/DHELAS%s\n'%directory)
        else:
            ln('../makefileP', name='makefile', cwd=dirpath)
        # Return to original PWD
        #os.chdir(cwd)

        if not calls:
            calls = 0
        return calls


    #===========================================================================
    # write_source_makefile
    #===========================================================================
    def write_source_makefile(self, writer, model):
        """Write the nexternal.inc file for MG4"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_makefile_source')
        set_of_lib = '$(LIBDIR)libdhelas.$(libext) $(LIBDIR)libmodel.$(libext)'
        dual_libs, dhelas_dual = self.helas_library_rules()
        model_line='''$(LIBDIR)libmodel.$(libext): MODEL\n\t cd MODEL; make\n'''

        if model['running_elements']:
            running_line = '''$(LIBDIR)librunning.$(libext): RUNNING\n\t cd RUNNING; make\n'''
            set_of_lib += ' $(LIBDIR)librunning.$(libext) '
        else:
            running_line  = '' 

        replace_dict= {'libraries': set_of_lib, 
                       'model':model_line,
                       'additional_dsample': '',
                       'additional_dependencies':'',
                       'additional_clean':'',
                       'running': running_line,
                       'dual_libs': dual_libs,
                       'dhelas_dual': dhelas_dual}

        text = open(path).read() % replace_dict
        
        if writer:
            writer.write(text)
        
        return replace_dict

    def _format_flavor_rebuild_only(self, n_flavors, flav_table_flat):
        """Decl/setup blocks for the case where FLAVOR must be rebuilt from the
        threaded FLAV_IDX but there is *no* per-call masking (single flavor,
        non-merged, or trivial all-ones mask). Only the FLAV_TABLE and the
        rebuild loop are emitted; the HELAS calls run unguarded so AMP needs no
        zero-init. Returns a 2-tuple (decl_block, setup_block) of strings, each
        a block of Fortran source lines (the declaration block and the
        BEGIN-CODE rebuild block respectively)."""
        items = ', '.join(str(v) for v in flav_table_flat)
        decl = '\n'.join([
            'C     Flavor table for the FLAV_IDX -> FLAVOR rebuild.',
            '      INTEGER NMASK_FLAV',
            '      PARAMETER (NMASK_FLAV=%d)' % n_flavors,
            '      INTEGER MASK_J',
            '      INTEGER FLAV_TABLE(NEXTERNAL, NMASK_FLAV)',
            '      DATA FLAV_TABLE / %s /' % items,
        ])
        setup = '\n'.join([
            'C     Rebuild FLAVOR(NEXTERNAL) from the resolved flavor index.',
            '      IF (FLAV_IDX .GE. 1 .AND. FLAV_IDX .LE. NMASK_FLAV) THEN',
            '        DO MASK_J = 1, NEXTERNAL',
            '          FLAVOR(MASK_J) = FLAV_TABLE(MASK_J, FLAV_IDX)',
            '        ENDDO',
            '      ELSE',
            '        DO MASK_J = 1, NEXTERNAL',
            '          FLAVOR(MASK_J) = FLAV_TABLE(MASK_J, 1)',
            '        ENDDO',
            '      ENDIF',
        ])
        return (decl, setup)

    def _get_flavor_mask_blocks(self, matrix_element, append_amp_init=True):
        """Build the Fortran declaration / setup blocks injected into GET_AMP
        (or the monolithic MATRIX) for the always-on flavor machinery.

        append_amp_init controls whether the setup block emits its own
        rank-1 AMP zero-initialisation. The default standalone template relies
        on it; the --hel_recycling templates zero AMP themselves (the recycled
        driver's AMP is 2-D), so they pass append_amp_init=False.

        The blocks *always* rebuild FLAVOR(NEXTERNAL) from the threaded FLAV_IDX
        via FLAV_TABLE, giving a uniform API (every matrix function takes
        FLAV_IDX). When the ME has merged flavors that select different diagrams
        (non-trivial mask), the per-call IAND mask machinery is emitted on top of
        the rebuild; otherwise only the rebuild is emitted.

        Returns (decl_block, setup_block, n_mask, active_flavor_mask) where
        n_mask is non-zero only for the non-trivial-mask case (it drives
        use_flavor_mask / the HELAS IAND guards). NFLAV for the rebuild itself
        comes from _build_flav_table_flat and is always >= 1.
        """

        n_table, flav_table_flat = self._build_flav_table_flat(matrix_element)

        allowed_flavors = matrix_element.compute_flavor_masks()
        non_trivial = (getattr(self, 'use_flavor_mask', False)
                       and len(allowed_flavors) > 0
                       and not matrix_element.flavor_mask_is_trivial())

        if not non_trivial:
            decl_block, setup_block = self._format_flavor_rebuild_only(
                n_table, flav_table_flat)
            return (decl_block, setup_block, 0, 0)

        n_flavors = len(allowed_flavors)
        all_amps = matrix_element.get_all_amplitudes()
        all_wfs = matrix_element.get_all_wavefunctions()
        n_amps = len(all_amps)
        n_wfs = len(all_wfs)

        # Mask values are indexed by the object's 'number' attribute (1-based,
        # contiguous).
        wf_masks = [0] * n_wfs
        for wf in all_wfs:
            idx = wf.get('number') - 1
            if 0 <= idx < n_wfs:
                wf_masks[idx] = wf['flavor_mask'] if 'flavor_mask' in wf else 0
        amp_masks = [0] * n_amps
        for amp in all_amps:
            idx = amp.get('number') - 1
            if 0 <= idx < n_amps:
                amp_masks[idx] = amp['flavor_mask'] if 'flavor_mask' in amp else 0
        active_flavor_mask = 0
        for amp_mask in amp_masks:
            active_flavor_mask |= amp_mask

        nwords_wf = (n_wfs + 63) // 64
        nwords_amp = (n_amps + 63) // 64

        wf_index_masks, active_wf_index_masks = self._build_flavor_index_masks(
            wf_masks, n_flavors, nwords_wf)
        amp_index_masks, active_amp_index_masks = self._build_flavor_index_masks(
            amp_masks, n_flavors, nwords_amp)

        # FLAV_TABLE holds group positions (built once by _build_flav_table_flat,
        # shared with GET_FLAVOR_INDEX). When the mask is non-trivial the table
        # has one column per allowed flavor, so n_table == n_flavors here.
        decl_block = self._format_flavor_mask_decl(
            n_flavors, n_wfs, n_amps, nwords_wf, nwords_amp,
            wf_index_masks, amp_index_masks,
            active_wf_index_masks, active_amp_index_masks, flav_table_flat,
            thread_flav_idx=True)
        setup_block = self._format_flavor_mask_setup(
            leading_comment='C     Rebuild FLAVOR and select the per-flavor masks.',
            append_amp_init=append_amp_init, thread_flav_idx=True)

        return (decl_block, setup_block, n_flavors, active_flavor_mask)

    def color_data_prefix(self, replace_dict):
        """The prefix the CF / DENOM DATA statements are written with. It has
        to name the same variables the template declares, which for the
        standalone templates are prefixed one per subprocess."""

        return replace_dict['proc_prefix']

    #===========================================================================
    # write_matrix_element_v4
    #===========================================================================
    def write_matrix_element_v4(self, writer, matrix_element, fortran_model,
                                write=True, proc_prefix='', return_replace_dict=False):
        """Export a matrix element to a matrix.f file in MG4 standalone format
        if write is on False, just return the replace_dict and not write anything."""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        if writer:
            if not isinstance(writer, writers.FortranWriter):
                raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter but %s" % type(writer))
            # Set lowercase/uppercase Fortran code
            writers.FortranWriter.downcase = False

        if 'sa_symmetry' not in self.opt:
            self.opt['sa_symmetry']=False
        # --use_crossing of the generate command (default on, see
        # MadGraphCmd._use_crossing); see fill_crossing_replace_dict.
        if 'use_crossing' not in self.opt:
            self.opt['use_crossing']=True

        # Helicity-recycling standalone (--hel_recycling): reuse the madevent
        # DAG rewriter. The helas_calls / jamp_lines are produced in the
        # *standard* (scalar, aloha-object) format that hel_recycle.py parses,
        # so no special writer is needed here; the recycled matrix.f is produced
        # at write time by _write_hel_recycling_matrix from the orig + driver
        # templates.
        hel_recycling = str(self.cmd_options.get('hel_recycling', False)).lower() \
                       in ('true', '1', 'yes')

        # ... and gated off per matrix element for processes whose definition
        # pins a specific s-channel, which no crossing of them preserves. This
        # is decided here rather than in the interface so that one constrained
        # `add process` does not disable crossing for the unconstrained ones.
        use_crossing = self.opt['use_crossing'] and \
            not any(self.breaks_crossing_symmetry(proc)
                    for proc in matrix_element.get('processes'))


        # The proc_id is for MadEvent grouping which is never used in SA.
        replace_dict = {'global_variable':'', 'amp2_lines':'',
                                       'proc_prefix':proc_prefix, 'proc_id':'',
                                       'flavor_mask_decl':'',
                                       'flavor_mask_setup':'',
                                       # the call of EIK_HOOK, appended to the
                                       # GET_MATRIX line of MATRIX (empty
                                       # without --color_links)
                                       'eik_hook':''}

        # Always-on flavor machinery: every matrix function takes FLAV_IDX and
        # rebuilds FLAVOR internally (consistent API). NFLAV is >= 1 (an ME with
        # no merged variants is a single flavor with an all-ones table row).
        n_table, flav_table_flat = self._build_flav_table_flat(matrix_element)
        replace_dict['nflav'] = n_table

        # Build the FLAVOR-rebuild block (always) plus, for merged flavors that
        # select different diagrams, the per-call IAND mask machinery. n_mask is
        # non-zero only in that latter case and drives use_flavor_mask / the
        # HELAS IAND guards. The try/finally ensures we never leak the writer
        # state into the next matrix element.
        mask_decl, mask_setup, n_mask, active_flavor_mask = \
                self._get_flavor_mask_blocks(matrix_element,
                                             append_amp_init=not hel_recycling)
        replace_dict['flavor_mask_decl'] = mask_decl
        replace_dict['flavor_mask_setup'] = mask_setup
        # Word counts of the per-call masks, needed by anything that has to
        # redeclare CURRENT_*_MASK outside the matrix element routine (the
        # --hel_recycling chunk subroutines). 0 when there is no mask.
        if n_mask > 0:
            replace_dict['nwords_wf'] = \
                (len(matrix_element.get_all_wavefunctions()) + 63) // 64
            replace_dict['nwords_amp'] = \
                (len(matrix_element.get_all_amplitudes()) + 63) // 64
        else:
            replace_dict['nwords_wf'] = 0
            replace_dict['nwords_amp'] = 0

        fortran_model.use_flavor_mask = (n_mask > 0)
        fortran_model.me_n_flavors = n_mask
        fortran_model.me_active_flavor_mask = active_flavor_mask
        # Only matrix_standalone_v4.inc hands GET_AMP the crossed IC built by
        # APPLY_CROSSING, so it is the only one whose NSF/NSV flags may go
        # through IC. The other variants selected below (msP, msF, matchbox,
        # splitOrders) have no IC to read and must keep the bare flag. Mirror
        # the template choice made further down; split_orders is only fetched
        # again here, which is side-effect free.
        # --hel_recycling writes its own templates, whose MATRIX also takes the
        # crossed IC built by APPLY_CROSSING, so it threads IC just the same.
        fortran_model.use_crossing_ic = (
            use_crossing
            and (hel_recycling
                 or self.get_matrix_template(matrix_element) in (
                     'matrix_standalone_v4.inc',
                     'matrix_standalone_splitOrders_v4.inc'))
            and self.opt['export_format'] not in ('standalone_msP',
                                                  'standalone_msF',
                                                  'matchbox',
                                                  'madloop_matchbox'))
        fortran_model.axial_gauge = helas_call_writers.axial_gauge_requested(
                                                                   self.opt)
        fortran_model.axial_gauge_refs = \
            helas_call_writers.get_output_axial_gauge_refs(matrix_element,
                                                           self.cmd_options)
        # the propagators of the --zerowidth_decay particles of this matrix
        # element, if any, are written with a zero width. Not with
        # misc.TMP_variable: the writer is a dict, which it addresses by key.
        fortran_model.zerowidth_pdgs = self.get_zerowidth_pdgs(matrix_element)
        try:
            # Extract helas calls
            helas_calls = fortran_model.get_matrix_element_calls(\
                        matrix_element)
        finally:
            fortran_model.zerowidth_pdgs = frozenset()
            fortran_model.use_flavor_mask = False
            fortran_model.me_n_flavors = 0
            fortran_model.axial_gauge_refs = {}
            fortran_model.me_active_flavor_mask = None
            fortran_model.use_crossing_ic = False
        if self.zero_tchannel_width():
            # the fk_ tag only flagged the t-channel widths (the notice): the
            # width itself is dropped at runtime by the ALOHA propagator, for
            # spacelike momenta only, which also holds for every crossing of
            # this matrix element (aloha.t_channel_width, set at output from
            # the zerowidth_tchannel option or --zerowidth_tchannel).
            # Standalone has no fake width variable.
            helas_calls = [call.replace(',fk_', ',') for call in helas_calls]

        replace_dict['helas_calls'] = "\n".join(helas_calls)

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        replace_dict['nexternal'] = nexternal
        replace_dict['nincoming'] = ninitial

        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb

        # Extract helicity lines. helicity_lines (the explicit NHEL config DATA
        # table) is still consumed by the msP/msF/splitOrders standalone
        # templates; matrix_standalone_v4.inc instead uses the canonical
        # encoder/decoder tables below (NHSTATE/STATES/HELALLOW) and
        # materializes PROCESS_NHEL at runtime via FILL_NHEL.
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines
        hel_data = self._helstate_data(matrix_element)
        replace_dict['maxhel'] = hel_data['maxhel']
        replace_dict['nhstate_data'] = hel_data['nhstate_data']
        replace_dict['states_data'] = hel_data['states_data']
        replace_dict['flip_data'] = hel_data['flip_data']
        replace_dict['hel_allow_data'] = hel_data['hel_allow_data']

        # Extract overall denominator
        # Averaging initial state color, spin, and identical FS particles
        replace_dict['den_factor_line'] = self.get_den_factor_line(matrix_element)

        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        # NGRAPHS only dimensions AMP, and AMP is recycled
        slots = self.get_amplitude_slot_map(matrix_element)
        replace_dict['ngraphs'] = \
            matrix_element.get_amplitude_slots()[1] if slots else ngraphs

        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs

        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor
        # the color matrix is symmetric, only its upper triangle is written
        replace_dict['ncolortriang'] = ncolor * (ncolor + 1) // 2

        replace_dict['hel_avg_factor'] = matrix_element.get_hel_avg_factor()
        replace_dict['beamone_helavgfactor'], replace_dict['beamtwo_helavgfactor'] =\
                                       matrix_element.get_beams_hel_avg_factor()

        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % \
                            {'proc_prefix': self.color_data_prefix(replace_dict)}
        replace_dict['color_init_routine'] = "\n".join(
                self.get_color_init_routine(matrix_element,
                                            replace_dict['proc_prefix']))

        if self.opt['export_format']=='standalone_msP':
        # For MadSpin need to return the AMP2
            amp2_lines = self.get_amp2_lines(matrix_element, [] )
            replace_dict['amp2_lines'] = '\n'.join(amp2_lines)
            replace_dict['global_variable'] = \
         "       Double Precision amp2(NGRAPHS)\n       common/to_amps/  amp2\n"

        # JAMP definition, depends on the number of independent split orders
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        self.jamp_recipes = None

        if len(split_orders)==0:
            replace_dict['nSplitOrders']=''
            # Extract JAMP lines
            jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element,
                        orbit=self.jamp_orbit_allowed(matrix_element),
                        proc_prefix=replace_dict['proc_prefix'])
            # Consider the output of a dummy order 'ALL_ORDERS' for which we
            # set all amplitude order to weight 1 and only one squared order
            # contribution which is of course ALL_ORDERS=2.
            squared_orders = [(2,),]
            amp_orders = [((1,),tuple(range(1,ngraphs+1)))]
            replace_dict['chosen_so_configs'] = '.TRUE.'
            replace_dict['nSqAmpSplitOrders']=1
            replace_dict['split_order_str_list']=''
            replace_dict['nb_temp_jamp'] = nb_tmp_jamp

        else:
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['nAmpSplitOrders']=len(amp_orders)
            replace_dict['nSqAmpSplitOrders']=len(squared_orders)
            replace_dict['nSplitOrders']=len(split_orders)
            replace_dict['split_order_str_list']=str(split_orders)
            amp_so = self.get_split_orders_lines(
                    [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
            sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
            replace_dict['ampsplitorders']='\n'.join(amp_so)
            replace_dict['sqsplitorders']='\n'.join(sqamp_so)           
            # standalone_msP/msF templates declare JAMP as a 1D array and cannot
            # handle split-order JAMP; fall back to the non-split-order generator.
            if self.opt['export_format'] in ['standalone_msP', 'standalone_msF']:
                jamp_lines, nb_tmp_jamp = self.get_JAMP_lines(matrix_element)
            else:
                jamp_lines, nb_tmp_jamp = self.get_JAMP_lines_split_order(\
                           matrix_element,amp_orders,split_order_names=split_orders)
            replace_dict['nb_temp_jamp'] = nb_tmp_jamp
            # Now setup the array specifying what squared split order is chosen
            replace_dict['chosen_so_configs']=self.set_chosen_SO_index(
                              matrix_element.get('processes')[0],squared_orders)

            # For convenience we also write the driver check_sa_splitOrders.f
            # that explicitly writes out the contribution from each squared order.
            # The original driver still works and is compiled with 'make' while
            # the splitOrders one is compiled with 'make check_sa_born_splitOrders'
            # It goes next to the matrix element file: the standalone output
            # does not chdir to the process directory.
            if write and writer and \
               self.opt['export_format'] not in ['standalone_msP', 'standalone_msF']:
                check_sa_writer=writers.FortranWriter(pjoin(
                    os.path.dirname(os.path.abspath(writer.name)),
                    'check_sa_born_splitOrders.f'))
                self.write_check_sa_splitOrders(squared_orders,split_orders,
                  nexternal,ninitial,
                  self.get_proc_prefix(matrix_element, proc_prefix),
                  check_sa_writer)

        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)

        # The color flow JAMPs, rebuilt from the ones entering the color sum.
        # Standalone does not need a color flow, but it is the mode used to
        # time the matrix element, so it carries the same work as madevent.
        self.set_color_flow_lines_sa(matrix_element, replace_dict, ncolor)

        # The definitions written as one recipe per orbit are held in one
        # array together with the amplitudes, so that the loop running them
        # reads its two operands from the same place.
        recipes = getattr(self, 'jamp_recipes', None)
        replace_dict['jamp_decl'] = '\n'.join(
                self.get_jamp_decl_lines(recipes, replace_dict['proc_prefix']))
        replace_dict['jamp_init_routine'] = '\n'.join(
            self.get_jamp_init_routine(recipes, replace_dict['proc_prefix']))
        if recipes:
            replace_dict['namp_dim'] = 'NGRAPHS+%d' % replace_dict['nb_temp_jamp']
            replace_dict['jamp_tmp_decl'] = ''
        else:
            replace_dict['namp_dim'] = 'NGRAPHS'
            replace_dict['jamp_tmp_decl'] = \
                "      COMPLEX*16 TMP_JAMP(%i)" % replace_dict['nb_temp_jamp']


        matrix_template = self.get_matrix_template(matrix_element)
        if self.opt['export_format']=='matchbox':
            replace_dict["proc_prefix"] = self.get_proc_prefix(matrix_element,
                                                               proc_prefix)
            replace_dict["color_information"] = self.get_color_string_lines(matrix_element)

        if len(split_orders)>0:
            if self.opt['export_format'] in ['standalone_msP', 'standalone_msF']:
                logger.debug("Warning: The export format %s is not "+\
                  " available for individual ME evaluation of given coupl. orders."+\
                  " Only the total ME will be computed.", self.opt['export_format'])
            elif  self.opt['export_format'] in ['madloop_matchbox', 'matchbox']:
                replace_dict["color_information"] = self.get_color_string_lines(matrix_element)

        if matrix_element.get_nonia() > 0:
            # A bound state: MATRIX projects its constituents itself, so the
            # HELAS calls run on the constituent kinematics/helicities (the
            # onium template was chosen by get_matrix_template).
            for old, new in [('P(0', 'P_ONIA(0'), ('NHEL(', 'NHEL_ONIA('),
                             ('IC(', 'IC_ONIA('), ('FLAVOR(', 'FLAVOR_ONIA(')]:
                replace_dict['helas_calls'] = replace_dict['helas_calls'].replace(old, new)
            replace_dict['ldme_perturbative'] = self.get_ldme_perturbative(matrix_element)
            replace_dict['ldme_product'] = self.get_ldme_product(matrix_element)

        process = matrix_element.get('processes')[0]
        sym_data = self._get_broken_symmetry_data(process, ninitial)
        self._fill_broken_sym_replace_dict(replace_dict, sym_data)
        if matrix_template == 'matrix_standalone_msP_v4.inc':
            bs_func_name = 'BROKEN_SYM_PROD'
            bs_nexternal = replace_dict['nexternal']
        elif matrix_template == 'matrix_standalone_msF_v4.inc':
            bs_func_name = 'BROKEN_SYM'
            bs_nexternal = 'include'
        else:
            bs_func_name = replace_dict['proc_prefix'] + 'BROKEN_SYM'
            bs_nexternal = 'include'
        replace_dict['broken_sym_function'] = \
            self._make_broken_sym_fortran_function(bs_func_name, sym_data, bs_nexternal)

        # GET_FLAVOR_INDEX (FLAVOR->idx) and GET_FLAVOR (idx->FLAVOR) helpers,
        # always emitted. Their names follow the same per-template convention as
        # BROKEN_SYM so msP/msF can be linked in the same MadSpin executable. The
        # templates call the matching names.
        if matrix_template == 'matrix_standalone_msP_v4.inc':
            fi_func_name = 'GET_FLAVOR_INDEX_PROD'
            fa_func_name = 'GET_FLAVOR_PROD'
        elif matrix_template == 'matrix_standalone_msF_v4.inc':
            fi_func_name = 'GET_FLAVOR_INDEX'
            fa_func_name = 'GET_FLAVOR'
        else:
            fi_func_name = replace_dict['proc_prefix'] + 'GET_FLAVOR_INDEX'
            fa_func_name = replace_dict['proc_prefix'] + 'GET_FLAVOR'
        fi_lookup_flat, fi_index_map = self._build_flav_index_lookup(
            matrix_element, n_table, flav_table_flat)
        replace_dict['flavor_index_function'] = \
            self._make_flavor_index_fortran_function(
                fi_func_name, n_table, flav_table_flat,
                nexternal_decl=bs_nexternal,
                lookup_flat=fi_lookup_flat, index_map=fi_index_map)
        replace_dict['flavor_array_function'] = \
            self._make_flavor_array_fortran_function(
                fa_func_name, n_table, flav_table_flat,
                nexternal_decl=bs_nexternal)

        # Per-crossing denominator and the routines decoding an extended
        # FLAV_IDX. Only matrix_standalone_v4.inc has these holes, and they are
        # left empty when the process was generated with --use_crossing=False.
        self.fill_crossing_replace_dict(matrix_element, replace_dict,
                                        use_crossing)
        # The recycled driver has its own (smaller) set of crossing holes.
        self.fill_crossing_replace_dict_hr(replace_dict, use_crossing)

        # GET_PDG_FOR_FLAVOR (extended FLAV_IDX -> per-leg PDG). Must come after
        # fill_crossing_replace_dict, which decides whether it decodes a
        # crossing or just reads the table. Only matrix_standalone_v4.inc has
        # the hole; the key is set unconditionally since an unused replace_dict
        # entry is harmless and the other templates then stay byte-identical.
        n_pdg_flav, pdg_flat, antipdg_flat = \
            self._build_flav_pdg_tables(matrix_element)
        replace_dict['flavor_pdg_function'] = \
            self._make_flavor_pdg_fortran_function(
                replace_dict['proc_prefix'] + 'GET_PDG_FOR_FLAVOR',
                n_pdg_flav, pdg_flat, antipdg_flat,
                replace_dict['pdg_cross_snippets'],
                nexternal_decl=bs_nexternal)

        # ... and the split-orders template's own crossing holes, which need
        # both of the blocks above, so this comes last.
        self.fill_crossing_replace_dict_so(matrix_element, replace_dict,
                                           use_crossing)

        # f2py entry points taking an extended FLAV_IDX (the way a python
        # caller holding the index requests a crossing, and reaches
        # GET_DENSITY_IDX /
        # GET_ALL_INTER_IDX / GET_NHEL_IDX / GET_PDG_FOR_FLAVOR). Those routines
        # only exist in matrix_standalone_v4.inc, so the wrappers are emitted
        # only there; the other standalone templates get an empty hole (the
        # placeholder lives in the shared matrix_standalone_f2py.inc). The
        # snippet is pre-formatted here because the outer '% replace_dict' pass
        # does not re-scan an inserted value for further %(...)s.
        if matrix_template == 'matrix_standalone_v4.inc':
            flav_idx_tmpl = open(pjoin(_file_path, 'iolibs', 'template_files',
                                       'matrix_standalone_f2py_flav_idx.inc')).read()
            nexternal_val = int(replace_dict['nexternal'])
            replace_dict['f2py_flav_idx_wrappers'] = flav_idx_tmpl % {
                'proc_prefix': replace_dict['proc_prefix'],
                'nexternal': nexternal_val,
                'nflav': replace_dict['nflav'],
                'ncomb': replace_dict['ncomb'],
                # the crossing table size (1: no crossing, only the identity)
                'ncross': replace_dict.get('ncross', 1),
                'crossing_wrapper': self.F2PY_CROSSING_WRAPPER % {
                    'proc_prefix': replace_dict['proc_prefix'],
                    'nexternal': nexternal_val} if use_crossing else '',
            }
        else:
            replace_dict['f2py_flav_idx_wrappers'] = ''

        replace_dict['template_file'] = pjoin(_file_path, 'iolibs', 'template_files', matrix_template)
        replace_dict['template_file2'] = pjoin(_file_path, \
                                   'iolibs/template_files/split_orders_helping_functions.inc')
        # the colour-linked Borns of the NLO reweighting (--color_links): only
        # the plain and split-orders templates carry the hook, and the
        # helicity-recycled MATRIX does not
        eikonal = None
        if not hel_recycling and matrix_template in (
                'matrix_standalone_v4.inc',
                'matrix_standalone_splitOrders_v4.inc') and \
                matrix_element.get_nonia() == 0:
            eikonal = self.get_eikonal_link_routine(matrix_element,
                                                    replace_dict, split_orders)
        if eikonal:
            replace_dict['eik_hook'] = eikonal[0]
        if write and writer and hel_recycling:
            # Standalone helicity recycling: produce matrix.f via the madevent
            # DAG rewriter instead of a single template substitution.
            self._write_hel_recycling_matrix(writer, replace_dict, matrix_element)
            if return_replace_dict:
                replace_dict['return_value'] = len([call for call in helas_calls if call.find('#') != 0])
                return replace_dict
            else:
                return len([call for call in helas_calls if call.find('#') != 0])
        if write and writer:
            path = replace_dict['template_file']
            content = open(path).read()
            content = content % replace_dict
            # Write the file
            writer.writelines(content)
            # Add the helper functions.
            if len(split_orders)>0:
                content = '\n' + open(replace_dict['template_file2'])\
                                   .read()%replace_dict
                writer.writelines(content)
            if eikonal:
                writer.writelines(eikonal[1])
            if return_replace_dict:
                replace_dict['return_value'] = len([call for call in helas_calls if call.find('#') != 0])
                return replace_dict
            else:
                return len([call for call in helas_calls if call.find('#') != 0])
        else:
            replace_dict['return_value'] = len([call for call in helas_calls if call.find('#') != 0])
            return replace_dict # for subclass update

    def get_zerowidth_pdgs(self, matrix_element):
        """The |pdg| whose propagators are written with a zero width in this
        matrix element, from the output option --zerowidth_decay=, which is
        either True/False or a list <pdg>,<pdg>,...

        A particle is zeroed in a process where it is an external leg: in a
        2 > N process where it is in the final state, and in a 1 > N process
        (a decay) where it is the decaying particle -- and only then, so that
        the decay of one particle keeps the width of any other particle it
        propagates (the W of t > e+ ve b). True takes every such particle (in
        a decay: the decaying particle), a list only those listed, False or
        an empty list none. This is what MadSpin's pole approximation needs
        for its production (list) and decay (True) density matrices; the
        param_card, and hence every other use of the width, is untouched.
        """
        option = self.cmd_options.get('zerowidth_decay')
        if option is True or str(option).strip().lower() == 'true':
            asked = None
        elif not option or str(option).strip().lower() == 'false':
            return frozenset()
        else:
            asked = set(abs(int(pid)) for pid in str(option).split(',')
                        if pid.strip())
        active = set()
        for proc in matrix_element.get('processes'):
            legs = proc.get('legs')
            if proc.get_ninitial() == 1:
                active.add(abs(legs[0].get('id')))
            else:
                active.update(abs(leg.get('id')) for leg in legs
                              if leg.get('state'))
        return frozenset(active if asked is None else active & asked)

    #===========================================================================
    # helicity recycling (--hel_recycling)
    #===========================================================================
    def fill_crossing_replace_dict_hr(self, replace_dict, use_crossing):
        """Fill the crossing holes of matrix_standalone_hel_v4.inc.

        The recycled driver cannot reuse the standard SMATRIX snippets: it has
        no NHEL(NEXTERNAL,NCOMB) table to permute (its helicity rows are baked
        into the HELAS calls, each multiplied by IC like the NSF flag, so a
        crossed call evaluates the same configurations as APPLY_CROSSING_ROWS
        gives SMATRIX), so it only needs the crossed momenta and NSF flags.
        The union over crossings of the good rows is what makes that valid, and
        it is the warm-up that measures it.

        Requires proc_prefix and nflav to be set already.
        """
        prefix = replace_dict['proc_prefix']
        if not use_crossing:
            replace_dict.update({
                'hr_cross_decl':
                    'C     Generated without crossing symmetry: FLAV_IDX is a plain\n'
                    'C     flavor index.',
                'hr_cross_decode':
                    '      FLAV_USE = FLAV_IDX\n'
                    '      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) RETURN',
                'hr_cross_apply': '',
                'hr_matrix_call':
                    '      CALL %sMATRIX(P, JC, FLAV_USE, TS)' % prefix,
                'hr_iden_line':
                    '      ANS=ANS/DBLE(IDEN)*%sBROKEN_SYM(FLAVOR)' % prefix,
                'hr_helcheck':
                    '      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) RETURN',
                'hr_helavg_beam': 'BEAMS_HELAVGFACTOR(L)',
                'hr_helsel_decl': '',
                'hr_warmup_ncross': '1',
                'hr_warmup_cross_decl': '',
                'hr_warmup_cross_skip': '',
                'hr_warmup_cross_apply': '',
                'hr_warmup_cross_mass': '',
            })
            return

        replace_dict.update({
            'hr_cross_decl':
                'C     CROSSUSE is the crossing carried by FLAV_IDX and IDENUSE\n'
                'C     the initial state spin*color average of the process it\n'
                'C     crosses into. PUSE/ICUSE are the crossed momenta and NSF\n'
                'C     flags, built once per SMATRIX call.\n'
                '      INTEGER IDENUSE, CROSSUSE\n'
                '      INTEGER %(p)sGET_SPINCOL_CROSS\n'
                '      INTEGER %(p)sGET_IDENT_CROSS\n'
                '      INTEGER %(p)sGET_HELAVG_CROSS\n'
                '      REAL*8 PUSE(0:3,NEXTERNAL)\n'
                '      INTEGER ICUSE(NEXTERNAL)\n'
                'C     APPLY_CROSSING permutes a helicity row together with the\n'
                'C     momenta; the recycled driver has no row to permute, so it\n'
                'C     feeds a dummy one.\n'
                '      INTEGER NHELDUM(NEXTERNAL), NHELOUT(NEXTERNAL)\n'
                '      INTEGER DUMFLAV' % {'p': prefix},
            'hr_cross_decode':
                'C     CROSS = (FLAV_IDX-1)/NFLAV is the crossing to apply.\n'
                'C     IDENUSE is 0 for a crossing that cannot be applied, whose\n'
                'C     matrix element is identically zero.\n'
                '      CROSSUSE = (FLAV_IDX-1) / NFLAV\n'
                '      FLAV_USE = MOD(FLAV_IDX-1, NFLAV) + 1\n'
                '      IF (FLAV_IDX.LT.1) RETURN\n'
                '      IDENUSE = %(p)sGET_SPINCOL_CROSS(CROSSUSE)\n'
                '      IF (IDENUSE.EQ.0) RETURN' % {'p': prefix},
            'hr_cross_apply':
                '      IF (CROSSUSE.NE.0) THEN\n'
                '        NHELDUM(:) = 0\n'
                '        CALL %(p)sAPPLY_CROSSING(FLAV_IDX, P, NHELDUM, JC,\n'
                '     &   PUSE, NHELOUT, ICUSE, DUMFLAV)\n'
                '      ENDIF' % {'p': prefix},
            'hr_matrix_call':
                '      IF (CROSSUSE.EQ.0) THEN\n'
                '        CALL %(p)sMATRIX(P, JC, FLAV_USE, TS)\n'
                '      ELSE\n'
                '        CALL %(p)sMATRIX(PUSE, ICUSE, FLAV_USE, TS)\n'
                '      ENDIF' % {'p': prefix},
            'hr_iden_line':
                'C     Uncrossed: IDEN carries the representative\n'
                'C     identical-particle factor and BROKEN_SYM corrects it per\n'
                'C     flavor. Crossed: rebuild the denominator as initial state\n'
                'C     spin*color (per crossing) times the identical final state\n'
                'C     factor of the actual crossed flavors.\n'
                '      IF (CROSSUSE.EQ.0) THEN\n'
                '        ANS=ANS/DBLE(IDEN)*%(p)sBROKEN_SYM(FLAVOR)\n'
                '      ELSE\n'
                '        ANS=ANS/DBLE(IDENUSE*%(p)sGET_IDENT_CROSS(CROSSUSE,\n'
                '     &   FLAVOR))\n'
                '      ENDIF' % {'p': prefix},
            'hr_helavg_beam': '%sGET_HELAVG_CROSS(CROSSUSE,L)' % prefix,
            'hr_helsel_decl':
                '\n      INTEGER CROSSUSE, FLAV_USE, IDENUSE, BHEL, DUMFLAV\n'
                '      INTEGER %(p)sGET_SPINCOL_CROSS, %(p)sGET_IDENT_CROSS\n'
                '      INTEGER %(p)sGET_HELAVG_CROSS\n'
                '      REAL*8 PUSE(0:3,NEXTERNAL)\n'
                '      INTEGER ICUSE(NEXTERNAL), NHELDUM(NEXTERNAL)\n'
                '      INTEGER NHELOUT(NEXTERNAL)' % {'p': prefix},
            'hr_helcheck':
                'C     A crossed FLAV_IDX evaluates the baked BASE rows (each\n'
                'C     helicity times IC, as APPLY_CROSSING_ROWS feeds SMATRIX),\n'
                "C     so the crossed process's own code HEL selects the base row\n"
                'C     CROSS_HELCODE names.\n'
                '      IF (FLAV_IDX.LT.1) RETURN\n'
                '      IF (FLAV_IDX.GT.NFLAV) THEN\n'
                '        CROSSUSE = (FLAV_IDX-1) / NFLAV\n'
                '        FLAV_USE = MOD(FLAV_IDX-1, NFLAV) + 1\n'
                '        IDENUSE = %(p)sGET_SPINCOL_CROSS(CROSSUSE)\n'
                '        IF (IDENUSE.EQ.0) RETURN\n'
                '        CALL %(p)sCROSS_HELCODE(FLAV_IDX, HEL, BHEL)\n'
                '        DO K = 1, NEXTERNAL\n'
                '          JC(K) = +1\n'
                '          NHELDUM(K) = 0\n'
                '        ENDDO\n'
                '        CALL %(p)sAPPLY_CROSSING(FLAV_IDX, P, NHELDUM, JC,\n'
                '     &   PUSE, NHELOUT, ICUSE, DUMFLAV)\n'
                '        CALL %(p)sGET_FLAVOR(FLAV_USE, FLAVOR)\n'
                '        CALL %(p)sMATRIX(PUSE, ICUSE, FLAV_USE, TS)\n'
                '        DO K = 1, NCOMB\n'
                '          IF (HELALLOW(NHEL(0,K)).EQ.BHEL) ANS = ANS + TS(K)\n'
                '        ENDDO\n'
                '        ANS = ANS / DBLE(IDENUSE*%(p)sGET_IDENT_CROSS(CROSSUSE,\n'
                '     &   FLAVOR))\n'
                'C       The crossed process has its own initial helicity average.\n'
                '        ANS = ANS * %(p)sGET_HELAVG_CROSS(CROSSUSE, 0)\n'
                '        RETURN\n'
                '      ENDIF' % {'p': prefix},
            'hr_warmup_ncross': str(replace_dict.get(
                'ncross', 1)),
            'hr_warmup_cross_decl':
                '      INTEGER %(p)sGET_SPINCOL_CROSS\n'
                '      EXTERNAL %(p)sGET_SPINCOL_CROSS\n'
                '      INTEGER XPINV(NEXTERNAL), XSGNI(NEXTERNAL)' % {'p': prefix},
            'hr_warmup_cross_skip':
                'C         Skip a crossing that cannot be applied: its matrix element\n'
                'C         is identically zero, so it needs no helicity row.\n'
                '          IF (CROSS.NE.0) THEN\n'
                '            IF (%(p)sGET_SPINCOL_CROSS(CROSS).EQ.0) CYCLE\n'
                '          ENDIF' % {'p': prefix},
            'hr_warmup_cross_mass':
                'C         A crossing is scanned at points of the process it crosses\n'
                'C         into, in its own slot order and frame (the momenta are\n'
                'C         then crossed into the base slots as SMATRIX does): the\n'
                'C         helicity zeros of a massive leg depend on the frame, and\n'
                'C         the leg moved by the crossing must stay on shell.\n'
                '          IF (CROSS.NE.0) THEN\n'
                '            CALL %(p)sGET_CROSS_PINV(FLAV_EXT, XPINV, XSGNI, DUMFLAV)\n'
                '            DO I=1, NEXTERNAL\n'
                '              PMASSX(I) = PMASS(XPINV(I))\n'
                '            ENDDO\n'
                '          ENDIF' % {'p': prefix},
            'hr_warmup_cross_apply':
                'C           Cross the momenta and the NSF flags exactly as SMATRIX\n'
                'C           does.\n'
                '            IF (CROSS.NE.0) THEN\n'
                '              NHELDUM(:) = 0\n'
                '              CALL %(p)sAPPLY_CROSSING(FLAV_EXT, P, NHELDUM, JC,\n'
                '     &         PUSE, NHELOUT, ICUSE, DUMFLAV)\n'
                '            ENDIF' % {'p': prefix},
        })

    @staticmethod
    def _hel_recycling_csym(csym_pairs, good_hels, bad_amps_perhel, nb_amp):
        """Fold the measured C-parity pairs into the recycler inputs.

        For each surviving (representative, partner) pair BOTH rows stay in the
        helicity table -- so the |M|^2 sum, the polarization filter and
        SMATRIXHEL keep a value per row -- but every amplitude of the partner is
        added to bad_amps_perhel, so its HELAS calls are never generated, and
        its |M|^2 is copied back from the representative by the csym_reuse
        block. The reuse indices are the OPTIM's positions (helicities are
        renumbered 1..len(good_hels) in the recycled file).

        Returns (bad_amps_perhel, csym_reuse_text, csym_dead_text). The second
        text marks the partner rows as dead so the color stage skips them: their
        AMP row is all zeros, and summing colors over zeros is half the work at
        a process where every row is paired.
        """
        if not csym_pairs:
            return bad_amps_perhel, '', ''
        good_set = set(int(h) for h in good_hels)
        opt_index = dict((h, i + 1) for i, h in enumerate(sorted(good_set)))
        bad_set = set(bad_amps_perhel)
        reuse = []
        for rep, flip in csym_pairs:
            if rep not in good_set or flip not in good_set:
                continue
            for amp in range(1, nb_amp + 1):
                bad_set.add((flip, amp))
            reuse.append((opt_index[rep], opt_index[flip]))
        if not reuse:
            return bad_amps_perhel, '', ''
        text = '\n'.join('      TS(%d) = TS(%d)' % (flip, rep)
                         for rep, flip in sorted(reuse)) + '\n'
        dead = '\n'.join('        HRDEAD(%d) = .TRUE.' % flip
                         for _rep, flip in sorted(reuse)) + '\n'
        return sorted(bad_set), text, dead

    # How many helicity rows the color stage of the recycled MATRIX gathers at
    # a time. AMP is helicity major, so the rows of one amplitude are adjacent
    # and eight complex*16 are one 128 byte cache line: gathering a row on its
    # own fetches one line per amplitude and uses 16 bytes of it, gathering
    # eight fetches the same line once and uses all of it. Measured here, color
    # stage of g g > 5g against the block size, 1/2/4/8/16/32/64 ->
    # 3.2/2.8/2.4/2.3/2.3/2.7/2.5 ms. Kept in step with hel_recycle.GATHER_BLOCK,
    # which madevent's own color stage uses.
    hel_recycling_gather_block = 8

    def _hel_recycling_color_blocks(self, rd):
        """The color stage of the recycled MATRIX: (declarations, body).

        The amplitudes are gathered out of the helicity-major AMP into
        contiguous per-row buffers and handed to the SHARED GET_JAMP -- the very
        routine the standard output calls. The gather is what makes that
        possible at all: read in place, every amplitude of a row sits NCOMB
        entries from the next, and the color flows then cost a cache line per
        amplitude read instead of a cache line per row.

        The color sum goes through the shared GET_MATRIX, one gathered row at a
        time, so the recycled build carries no color sum of its own and inherits
        whatever the color side gains. (It used to have a batched BLAS-3 path and
        a folded color matrix; main dropped both -- b2b6d13ef/bfc5a0814 and
        9f8b1b334 -- so this is the only path.)
        """
        prefix = rd['proc_prefix']
        decl = [
            "      INTEGER NHRBLK",
            "      PARAMETER (NHRBLK=%d)" % self.hel_recycling_gather_block,
            "      INTEGER HRL, HRNL",
            # Dimensioned like the standard GET_JAMP's AMP: when the color flow
            # definitions are emitted as operand tables, their temporaries are
            # written past NGRAPHS into this same buffer. One lane per gathered
            # row, and a lane is contiguous (fortran is column major).
            "      COMPLEX*16 AMPK(%s,NHRBLK)" % rd['namp_dim'],
            "      COMPLEX*16 JAMP(NCOLOR)",
            "      SAVE AMPK"]
        gather = [
            "      DO KK = 1, NHRROW, NHRBLK",
            "        HRNL = MIN(NHRBLK, NHRROW-KK+1)",
            "        DO I = 1, NGRAPHS",
            "          DO HRL = 1, HRNL",
            "            AMPK(I,HRL) = AMP(HRROW(KK+HRL-1),I)",
            "          ENDDO",
            "        ENDDO",
            "        DO HRL = 1, HRNL",
            "          CALL %sGET_JAMP(AMPK(1,HRL), JAMP)" % prefix]
        clear = ["      DO K = 1, NCOMB",
                 "        TS(K) = 0D0",
                 "      ENDDO"]
        return '\n'.join(decl), '\n'.join(clear + gather + [
            "          CALL %sGET_MATRIX(JAMP, TS(HRROW(KK+HRL-1)))" % prefix,
            "        ENDDO",
            "      ENDDO"])

    # Statements per chunk when the recycled helas block is split out of MATRIX
    # (see HelicityRecycler.split_helas_block). Also the threshold below which
    # the block is left in MATRIX: a small block optimizes perfectly as one
    # unit and splitting it costs runtime. Overridable per output with
    # --hel_recycling_chunk=<n> (0 disables the split entirely).
    hel_recycling_chunk_stmts = 1500

    def _hel_recycling_chunk_size(self):
        """Statements per chunk, from --hel_recycling_chunk if given."""
        try:
            return int(self.cmd_options.get('hel_recycling_chunk',
                                            self.hel_recycling_chunk_stmts))
        except (TypeError, ValueError):
            logger.warning('--hel_recycling_chunk must be an integer; using %s',
                           self.hel_recycling_chunk_stmts)
            return self.hel_recycling_chunk_stmts

    def _hel_recycling_chunk_files(self):
        """How many source files to spread the chunk subroutines over.

        Defaults to the core count, so that `make -j` builds them all at once:
        the chunks are independent, and left in one file they are one
        translation unit that one gfortran process compiles on one core with a
        heap that grows with the whole file. Override with
        --hel_recycling_files=<n>; 1 restores the single-file behaviour."""

        default = os.cpu_count() or 1
        try:
            return max(1, int(self.cmd_options.get('hel_recycling_files',
                                                   default)))
        except (TypeError, ValueError):
            logger.warning('--hel_recycling_files must be an integer; using %s',
                           default)
            return default

    def _hel_recycling_chunk_spec(self, replace_dict, out_path):
        """Describe how to split the recycled helas block of the standalone
        MATRIX into chunk subroutines: the file to write them to, the shared
        state they take by reference, and their declaration preamble.

        NWAVEFUNCS/NCOMB are the RECYCLED counts, which only the rewriter knows,
        so they are left as ${...} for it to substitute. The rewriter picks the
        arguments from the candidates the block actually references."""
        prologue = (
            '      use model_object\n'
            '      use aloha_object\n'
            '      IMPLICIT NONE\n'
            '      INTEGER    NEXTERNAL\n'
            '      PARAMETER (NEXTERNAL=%(nexternal)s)\n'
            '      INTEGER    NWAVEFUNCS, NCOMB, NGRAPHS\n'
            '      PARAMETER (NWAVEFUNCS=${nwavefuncs}, NCOMB=${ncomb},\n'
            '     & NGRAPHS=%(ngraphs)s)\n'
            '      REAL*8     ZERO\n'
            '      PARAMETER (ZERO=0D0)\n'
            '      COMPLEX*16 IMAG1\n'
            '      PARAMETER (IMAG1=(0D0,1D0))'
            ) % {'nexternal': replace_dict['nexternal'],
                 'ngraphs': replace_dict['ngraphs']}
        candidates = [
            ('P', '      REAL*8 P(0:3,NEXTERNAL)'),
            ('IC', '      INTEGER IC(NEXTERNAL)'),
            ('FLAVOR', '      INTEGER FLAVOR(NEXTERNAL)'),
            ('W', '      type(aloha) W(NWAVEFUNCS)'),
            ('AMP', '      COMPLEX*16 AMP(NCOMB,NGRAPHS)'),
        ]
        if replace_dict.get('nwords_wf'):
            # the word counts go in the prologue: either mask may be the only
            # one the block references, and both declarations need them.
            prologue += ('\n      INTEGER NWORDS_WF, NWORDS_AMP\n'
                         '      PARAMETER (NWORDS_WF=%(nwords_wf)d,'
                         ' NWORDS_AMP=%(nwords_amp)d)' % replace_dict)
            candidates += [
                ('CURRENT_WF_MASK',
                 '      INTEGER*8 CURRENT_WF_MASK(NWORDS_WF)'),
                ('CURRENT_AMP_MASK',
                 '      INTEGER*8 CURRENT_AMP_MASK(NWORDS_AMP)'),
            ]
        locals_ = (
            '      COMPLEX*16 TMP(%(wavefunctionsize)s)\n'
            '      COMPLEX*16 DUM0,DUM1\n'
            '      DATA DUM0, DUM1/(0D0, 0D0), (1D0, 0D0)/\n'
            '      double precision bwcutoff'
            ) % {'wavefunctionsize': replace_dict['wavefunctionsize']}
        epilogue = "      include 'coupl.inc'\n      bwcutoff=15"
        base = out_path[:-2] if out_path.endswith('.f') else out_path
        # proc_prefix keeps the chunk names distinct when several subprocess
        # libraries end up in one f2py module (write_f2py_splitter).
        return {'file': '%s_getamp.f' % base,
                'stmts': self._hel_recycling_chunk_size(),
                'nfiles': self._hel_recycling_chunk_files(),
                'spec': {'name': '%sGET_AMP_CH' % replace_dict['proc_prefix'],
                         'prologue': prologue,
                         'candidates': candidates, 'locals': locals_,
                         'epilogue': epilogue}}

    def _run_hel_recycle(self, orig_path, driver_path, out_path,
                         good_hels, bad_amps, bad_amps_perhel, gauge,
                         csym_reuse='', csym_dead='', chunk=None):
        """Run the madevent DAG rewriter to turn matrix_orig.f + template_matrix.f
        into the recycled matrix.f at out_path. good_hels/bad_amps/bad_amps_perhel
        are string lists in the gen_ximprove format; all empty bad_* + good_hels =
        1..NCOMB reproduces the compute-all (exact) matrix element."""
        import madgraph.madevent.hel_recycle as hel_recycle
        recycler = hel_recycle.HelicityRecycler(good_hels, bad_amps,
                                                bad_amps_perhel, gauge=gauge)
        if csym_reuse:
            recycler.template_dict['csym_reuse'] = csym_reuse
        if csym_dead:
            recycler.template_dict['csym_dead'] = csym_dead
        if chunk:
            recycler.chunk_file = chunk['file']
            recycler.chunk_stmts = chunk['stmts']
            recycler.chunk_nfiles = chunk.get('nfiles', 1)
            recycler.chunk_spec = chunk['spec']
        recycler.hel_filt = True     # drop helicity combinations not in good_hels
        recycler.amp_splt = True     # P1N amplitude split (the speed-up)
        recycler.amp_filt = bool(bad_amps) or bool(bad_amps_perhel)
        recycler.set_input(orig_path)
        recycler.set_output(out_path)
        recycler.set_template(driver_path)
        recycler.generate_output_file()

    def _write_hel_recycling_matrix(self, writer, replace_dict, matrix_element):
        """Standalone helicity recycling (--hel_recycling): write matrix_orig.f
        (the madevent single-MATRIX layout), template_matrix.f (the standalone
        SMATRIX/MATRIX driver with ${...} slots) and hel_warmup.f (the good-hel /
        zero-amp probe), then run the madevent DAG rewriter (hel_recycle) to
        produce a first, compute-all matrix.f in place.

        This first pass keeps every helicity combination (good_elements =
        1..NCOMB), so the directory is already valid + correct. finalize() (once
        the Source libraries are built) compiles + runs hel_warmup.f and re-runs
        the rewriter with the measured good-helicity / zero-amplitude lists to
        drop the dead work -- matching what madevent does at run time.
        """
        tmpl_dir = pjoin(_file_path, 'iolibs', 'template_files')
        orig_tmpl = pjoin(tmpl_dir, 'matrix_standalone_hel_orig_v4.inc')
        driver_tmpl = pjoin(tmpl_dir, 'matrix_standalone_hel_v4.inc')
        warmup_tmpl = pjoin(tmpl_dir, 'hel_warmup_v4.inc')

        rd = dict(replace_dict)
        # Raw storage for the recycled P1N current wavefunction: the split
        # amplitude calls hand TMP to CombineAmp as a type(aloha) scratch.
        rd.setdefault('wavefunctionsize', 18)
        rd['hr_color_decl'], rd['hr_color_sum'] = \
            self._hel_recycling_color_blocks(rd)

        out_path = writer.name
        dirpath = os.path.dirname(out_path)
        orig_path = pjoin(dirpath, 'matrix_orig.f')
        driver_path = pjoin(dirpath, 'template_matrix.f')
        warmup_path = pjoin(dirpath, 'hel_warmup.f')

        # matrix_orig.f is routed through FortranWriter so long DATA/JAMP/helas
        # lines get the fixed-form continuations hel_recycle reads back verbatim.
        writers.FortranWriter(orig_path).writelines(open(orig_tmpl).read() % rd)
        # The recycled driver only replaces SMATRIX/SMATRIXHEL/MATRIX. Every
        # other entry point (the per-helicity GET_AMP/GET_JAMP, the density and
        # interference stack, GET_value, the encoder/decoder, the crossing
        # routines, BROKEN_SYM and the flavor helpers) is appended verbatim
        # from the standard template, so the recycled output exposes the same
        # API and the two cannot drift apart. The density path keeps using the
        # plain GET_AMP: it evaluates arbitrary helicity configurations, which
        # the recycled table -- baked at generation time, dead rows dropped --
        # cannot serve.
        shared_anchor = ('      SUBROUTINE %(proc_prefix)sGET_NHEL('
                         'IDEN_STAR,NHEL_STAR)' % replace_dict)
        standard = open(pjoin(tmpl_dir, self.matrix_template)).read()
        # The appended GET_AMP has a rank-1 AMP and nothing else zeroes it:
        # its flavor setup must carry the AMP zero-initialisation that the
        # recycled templates (which zero their own AMP) were built without,
        # or a diagram masked off for this flavor leaves stack data in JAMP.
        rd_standard = dict(rd)
        rd_standard['flavor_mask_setup'] = \
            self._get_flavor_mask_blocks(matrix_element,
                                         append_amp_init=True)[1]
        rendered = standard % rd_standard
        if shared_anchor not in rendered:
            raise MadGraph5Error(
                'hel_recycling: cannot find the shared-routine anchor in %s'
                % self.matrix_template)
        tail = rendered[rendered.index(shared_anchor):]

        # template_matrix.f: %()s keys filled now; ${...} slots left to hel_recycle.
        # FortranWriter is still used (to split long color DATA lines), but it
        # upper-cases everything, including the ${...} slot names -- hel_recycle's
        # string.Template keys are lower-case, so restore their case afterwards.
        writers.FortranWriter(driver_path).writelines(
            (open(driver_tmpl).read() % rd) + '\n\n\n' + tail)
        driver_txt = open(driver_path).read()
        driver_txt = re.sub(r'\$\{(\w+)\}',
                            lambda m: '${%s}' % m.group(1).lower(), driver_txt)
        open(driver_path, 'w').write(driver_txt)
        # hel_warmup.f: standalone probe program (compiled + run in finalize).
        # Written raw (not via FortranWriter) -- it is hand-authored fixed-form
        # with numbered/shared DO labels and IMPLICIT typing that the MG line
        # formatter would mangle; it is compiled with -ffixed-line-length-132.
        rd['hr_warmup_hmv_data'] = self._hel_recycling_hmv_data(
            self.frame_dependent_helicity_legs(matrix_element))
        open(warmup_path, 'w').write(open(warmup_tmpl).read() % rd)

        # The gauge this matrix element is written in: its own in an output
        # that mixes gauges, else the session's. proc_characteristic only
        # learns the gauge in finalize (madevent), after this point; reading it
        # here gave 'U' to an FD output, whose P1N contractions then dropped
        # the fifth (Goldstone) component of a vector (CombineAmp instead of
        # CombineAmpFD).
        gauge = self.gauge_of(matrix_element) or \
            ('FD' if aloha.unitary_gauge == aloha.GAUGE_VALUES['FD'] else 'U')

        # Release the (empty) matrix.f handle the caller opened before overwriting.
        try:
            writer.close()
        except Exception:
            pass

        # How to split the recycled helas block out of MATRIX (no-op for a
        # block below the threshold); shared by both rewriter passes.
        chunk = self._hel_recycling_chunk_spec(rd, out_path)

        # First pass: keep every helicity combination (compute-all, exact).
        ncomb = matrix_element.get_helicity_combinations()
        good_hels = [str(i) for i in range(1, ncomb + 1)]
        self._run_hel_recycle(orig_path, driver_path, out_path,
                              good_hels, [], [], gauge, chunk=chunk)

        # Register for the finalize() warm-up + re-optimization pass.
        if not hasattr(self, '_hr_warmup'):
            self._hr_warmup = []
        self._hr_warmup.append({'dirpath': dirpath, 'orig_path': orig_path,
                                'driver_path': driver_path, 'out_path': out_path,
                                'ncomb': ncomb, 'gauge': gauge, 'chunk': chunk,
                                'ngraphs': matrix_element.get_number_of_amplitudes()})

    @staticmethod
    def frame_dependent_helicity_legs(matrix_element):
        """Per column of the helicity table (get_helicity_matrix order): True
        for a leg whose helicity states mix under a Lorentz boost, so that a
        row zero in one frame need not be zero in another -- a massive leg with
        spin, and a massless spin-2 one (its +-1 states are not helicities of
        the massless particle). Only the sum over such a leg's helicities, the
        other legs' helicities fixed, is frame invariant. A massless spin
        1/2, 1 or 3/2 leg keeps its helicity in every frame."""
        model = matrix_element.get('processes')[0].get('model')
        legs = []
        for wf in matrix_element.get_external_wavefunctions():
            part = model.get('particle_dict')[wf.get('pdg_code')]
            nstates = len(wf.get('polarization')) if wf.get('polarization') \
                else len(part.get_helicity_states())
            legs.append(nstates > 1 and (
                str(part.get('mass')).lower() != 'zero'
                or part.get('spin') not in (2, 3, 4)))
        # An onium takes the helicity column of its first constituent (a
        # massive bound state of spin J) and drops the second one, as in
        # get_helicity_matrix.
        if matrix_element.get_nonia() > 0:
            wfs = matrix_element.get_external_wavefunctions()
            constituent = []
            for first, second in matrix_element.get_onia_pairs():
                legs[first - 1] = wfs[first - 1].get('onium').get('J') > 0
                constituent.append(second)
            for i in sorted(constituent, reverse=True):
                del legs[i - 1]
        return legs

    @staticmethod
    def _hel_recycling_hmv_data(legs, per_line=8):
        """The warm-up's 'DATA HMV /.../' statement (fixed form, wrapped)."""
        vals = ['.TRUE.' if leg else '.FALSE.' for leg in legs]
        lines = ['      DATA HMV /']
        for i in range(0, len(vals), per_line):
            last = i + per_line >= len(vals)
            lines.append('     & %s%s' % (','.join(vals[i:i + per_line]),
                                          '/' if last else ','))
        return '\n'.join(lines)

    @staticmethod
    def _parse_hel_warmup(stdout):
        """Parse the hel_warmup stdout into (good_hels, bad_amps,
        bad_amps_perhel, csym_pairs) using the same rules as gen_ximprove.py."""
        all_hel = set()
        all_zamp = set()
        all_zampperhel = set()
        all_csym = set()
        for line in stdout.splitlines():
            if "=" not in line and ":" not in line:
                continue
            if 'Matrix Element/Good Helicity:' in line:
                all_hel.add(tuple(line.split()[3:5]))
            if 'CSYM PAIR:' in line:
                # (me_index, representative_hel, dropped_partner_hel)
                all_csym.add(tuple(line.split()[2:5]))
            if 'Amplitude/ZEROAMP:' in line:
                all_zamp.add(tuple(line.split()[1:3]))
            if 'HEL/ZEROAMP:' in line:
                nb_mat, nb_hel, nb_amp = line.split()[1:4]
                if (nb_mat, nb_hel) not in all_hel:
                    continue
                if (nb_mat, nb_amp) in all_zamp:
                    continue
                all_zampperhel.add(tuple(line.split()[1:4]))
        good_hels = [str(x) for x in sorted(int(h) for _, h in all_hel)]
        bad_amps = [str(x) for x in sorted(int(a) for _, a in all_zamp)]
        bad_amps_perhel = sorted((int(h), int(a)) for _, h, a in all_zampperhel)
        csym_pairs = sorted((int(rep), int(flip)) for _, rep, flip in all_csym)
        return good_hels, bad_amps, bad_amps_perhel, csym_pairs

    def _run_hel_recycling_warmups(self, fortran_compiler=None):
        """After the Source libraries are built, compile + run each hel_warmup.f
        probe and re-run the DAG rewriter with the measured good-helicity /
        zero-amplitude lists, so the final matrix.f only computes the helicities
        that contribute (the same information madevent gathers at run time).

        On any failure the compute-all matrix.f written at generation time is
        left in place, so the output stays valid + correct regardless."""
        warmups = getattr(self, '_hr_warmup', None)
        if not warmups:
            return
        fc = fortran_compiler or 'gfortran'
        source = pjoin(self.dir_path, 'Source')
        libdir = pjoin(self.dir_path, 'lib')
        inc = ['-I%s' % pjoin(source, 'DHELAS'), '-I%s' % pjoin(source, 'MODEL')]

        # Make sure the two libraries the probe links against are present. The
        # default Source make target is model-dependent and does not always build
        # them, so build them explicitly here (idempotent).
        for lib in ('libdhelas.a', 'libmodel.a'):
            if not os.path.exists(pjoin(libdir, lib)):
                try:
                    misc.compile(arg=[pjoin('..', 'lib', lib)], cwd=source,
                                 mode='fortran')
                except Exception:
                    pass
        for info in warmups:
            dirpath = info['dirpath']
            exe = pjoin(dirpath, 'hel_warmup')
            cmd = [fc, '-w', '-fPIC', '-ffixed-line-length-132'] + inc + \
                  ['-I%s' % dirpath, '-o', exe,
                   pjoin(dirpath, 'matrix_orig.f'), pjoin(dirpath, 'hel_warmup.f'),
                   '-L%s' % libdir, '-ldhelas', '-lmodel']
            try:
                p = subprocess.run(cmd, cwd=dirpath, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
                if p.returncode != 0:
                    logger.warning('hel_recycling warm-up compile failed in %s; '
                        'keeping the compute-all matrix.f.\n%s', dirpath,
                        p.stdout.decode(errors='replace')[-1500:])
                    continue
                r = subprocess.run([exe], cwd=dirpath, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT)
                stdout = r.stdout.decode(errors='replace')
                if r.returncode != 0:
                    logger.warning('hel_recycling warm-up run failed in %s; '
                        'keeping the compute-all matrix.f.', dirpath)
                    continue
            except Exception as err:
                logger.warning('hel_recycling warm-up error in %s (%s); keeping '
                    'the compute-all matrix.f.', dirpath, err)
                continue

            good_hels, bad_amps, bad_amps_perhel, csym_pairs = \
                self._parse_hel_warmup(stdout)
            if not good_hels:
                # A Fortran STOP (e.g. RAMBO below threshold) exits with
                # status 0, so an empty measurement is the only sign of it.
                logger.warning('hel_recycling warm-up found no good helicity '
                    'in %s; keeping the compute-all matrix.f.\n%s', dirpath,
                    stdout[-1500:])
                continue

            bad_amps_perhel, csym_reuse, csym_dead = self._hel_recycling_csym(
                csym_pairs, good_hels, bad_amps_perhel, info['ngraphs'])

            self._run_hel_recycle(info['orig_path'], info['driver_path'],
                                  info['out_path'], good_hels, bad_amps,
                                  bad_amps_perhel, info['gauge'],
                                  csym_reuse=csym_reuse, csym_dead=csym_dead,
                                  chunk=info.get('chunk'))
            logger.info('hel_recycling: %s/%s good helicities, %s dead amplitudes'
                ', %s C-parity pairs reused in %s', len(good_hels),
                info['ncomb'], len(bad_amps),
                len(csym_reuse.splitlines()) if csym_reuse else 0,
                os.path.basename(dirpath))
            # tidy up the probe binary + intermediate objects.
            for f in ('hel_warmup', 'matrix_orig.o', 'hel_warmup.o'):
                try:
                    os.remove(pjoin(dirpath, f))
                except OSError:
                    pass

    #===========================================================================
    # write_check_sa
    #===========================================================================
    def recorded_crossing_codes(self, matrix_element):
        """(rows, complete, perms) of the crossed subprocesses folded into this
        matrix element (merge_crossing='record'): the crossing-table rows K > 0
        serving them (the K half of every extended FLAV_IDX = K*NFLAV + FLAV
        that names a crossing this generation requested), whether every
        recorded process got a row, and {K: D} the input-slot view of each row
        (D[k] = the 0-based base leg in input slot k).

        This is what a python consumer needs to walk the folded crossings: it
        can enumerate GET_PDG_FOR_FLAVOR over ``K*NFLAV + flav`` (getting the
        exact per-flavor signature) knowing the permutation of each row. The
        table only holds rows some record needs, so there is no merely
        applicable crossing left to skip (see crossing_table.build_table)."""
        table = self.output_crossing_table(matrix_element)
        rows = table.recorded_rows()
        return rows, table.complete(), dict((K, table[K].D) for K in rows)

    def recorded_crossing_flavors(self, matrix_element):
        """{K: [FLAV, ...]} (1-based) of the recorded crossing rows that have
        flavors which no recorded crossed process asked for (see
        CrossingTable.recorded_flavors): the flavors to use with these rows.
        The other rows of recorded_crossing_codes take every flavor."""
        table = self.output_crossing_table(matrix_element)
        if not table.recorded_rows():
            return {}
        entries = self.crossing_base_entries(matrix_element, 'rows')
        nflav = len(set(flav for flav, _ in entries))
        flavors = table.recorded_flavors(
            entries, matrix_element.get('processes')[0].get('model'))
        return dict((K, [flav + 1 for flav in flavs])
                    for K, flavs in flavors.items() if len(flavs) < nflav)

    def _crossed_demo_ids(self, matrix_element):
        """The extended FLAV_IDX (1-based, standalone NFLAV) the check_sa demo
        shows: one per recorded crossed process -- its first physical row --
        the beam-swapped partner of one already shown being skipped."""
        n_table, _ = self._build_flav_table_flat(matrix_element)
        return self.output_crossing_table(matrix_element).demo_ids(
            n_table, one_based=True)

    def _get_check_sa_crossing_example(self, matrix_element, proc_prefix):
        """Fortran block for check_sa.f demonstrating the crossed matrix elements.

        Returns '' when crossing is not active for this matrix element (flag
        off, or an s-channel constraint disables it) AND when no crossed
        subprocess was folded into it, so the driver is unchanged and no dead
        block is produced. Otherwise it evaluates, for each crossed subprocess
        folded into this matrix element (merge_crossing='record'), its first
        physical row -- an extended FLAV_IDX = K*NFLAV + FLAV with K a row of
        the matrix element's crossing table -- and prints the momenta actually
        used next to their signed PDGs (GET_PDG_FOR_FLAVOR). Beam-swapped
        partners are shown once.
        """
        use_crossing = self.opt.get('use_crossing', True) and \
            not any(self.breaks_crossing_symmetry(proc)
                    for proc in matrix_element.get('processes'))
        if not use_crossing:
            return ''
        # GET_PDG_FOR_FLAVOR is what turns a FLAV_IDX back into a process, and
        # only the default template has a hole for it -- the split-orders and
        # matchbox variants carry no crossing machinery at all. Emitting the
        # block against those leaves the driver unlinkable (or, when the block
        # happens to be gated off, relying on the compiler to drop a call to a
        # symbol that does not exist).
        if not self.matrix_template_has_pdg_decoder(matrix_element):
            return ''

        # Gate the demo on the recorded crossings, not on the flag: the block
        # is only worth running for the crossings actually FOLDED into this
        # matrix element -- those partonic contributions have no directory of
        # their own, so this driver is the only place they are exercised.
        crossed = matrix_element.get('crossed_processes') \
            if 'crossed_processes' in matrix_element else None
        if not crossed:
            return ''
        ids = self._crossed_demo_ids(matrix_element)
        if not ids:
            return ''

        sep = ('            write (*,*) "-------------------------------------'
               '----------------------------------------"')

        # For the FLAV_IDX set: print the crossed process -- its per-leg PDG
        # next to the momenta used to evaluate it. Each crossed process gets a
        # RAMBO point of its own: its legs carry the masses of the base legs
        # they are fed from (GET_CROSS_PINV), which is not the base's pattern
        # once a massive leg moves (g t > g t off g g > t t~), and a decay's
        # energy is its own initial mass.
        demo_one = [
            '            CALL %sGET_CROSS_PINV(FLAV_IDX, XPINV, XSGNI, XDUM)'
            % proc_prefix,
            '            DO XCK=1,NEXTERNAL',
            '              XPMASS(XCK) = PMASS(XPINV(XCK))',
            '            ENDDO',
            '            XSQRTS = SQRTS',
            '            IF (NINCOMING.EQ.1) XSQRTS = XPMASS(1)',
            '            CALL GET_MOMENTA(XSQRTS, XPMASS, XP)',
            '            CALL %sGET_PDG_FOR_FLAVOR(FLAV_IDX, XPDG)' % proc_prefix,
            '            CALL %sSMATRIX(XP, FLAV_IDX, MATELEM)' % proc_prefix,
            "            write (*,*) 'FLAV_IDX', FLAV_IDX",
            "            write (*,*) '   PDG            E              px"
            "              py              pz'",
            '            DO XCK=1,NEXTERNAL',
            "              write (*,'(1X,I6,4(1X,E15.7))') XPDG(XCK),",
            '     &          XP(0,XCK), XP(1,XCK), XP(2,XCK), XP(3,XCK)',
            '            ENDDO',
            '            write (*,*) "Matrix element = ", MATELEM,'
            ' " GeV^",-(2*nexternal-8)',
            sep,
        ]

        lines = [
            '      if(.true.) then',
            '      write (*,*)',
            '      write (*,*) " Crossed processes (folded into this matrix'
            ' element):"',
            '      write (*,*)',
        ]
        for flav_idx in ids:
            lines.append('            FLAV_IDX = %d' % flav_idx)
            lines.extend(demo_one)
        lines.append('      endif')
        return '\n'.join(lines)

    def write_check_sa(self, writer, matrix_element, proc_prefix=''):

        if self.format != 'standalone_fortran':
            return

        # Density-mode defaults (overridden if 'density' is in cmd_options).
        # The template uses both %(prefix)s and %(proc_prefix)s; supply both
        # with the same value so the merged flavor-grouping + density paths
        # share a single key set.
        replace_dict = {'prefix': proc_prefix,
                        'proc_prefix': proc_prefix,
                        'use_density': '.false.',
                        'dens_nchanging': 1,
                        'dens_ncomb': 2,
                    'dens_pos': 'if(nincoming.eq.2) then \n       POS(1) = 3 \n        else \n       POS(1) =1 \n        endif',
                        'dens_allow_hel': 'ALLOW_HEL(1) = +1 \n       ALLOW_HEL(2) = -1'}

        # GET_DENSITY only exists in the templates that write one. Where it does
        # not, the driver still compiles get_density_matrix (it is a routine of
        # this file, not of matrix.f), so the call has to go -- an undefined
        # symbol there is enough to stop the whole driver from linking.
        has_density = self.matrix_template_provides(matrix_element,
                                                    'GET_DENSITY')
        if has_density:
            replace_dict['density_call'] = (
                '       call %sGET_DENSITY(P,  POS, N_CHANGING, ALLOW_HEL,'
                ' N_COMB, FLAVOR, 0d0, 0d0, INTER)' % proc_prefix)
        else:
            replace_dict['density_call'] = (
                "       WRITE(*,*) 'no density matrix in this output'\n"
                '       INTER = (0d0, 0d0)')

        if 'density' in self.cmd_options and not has_density:
            logger.warning('--density is not available for the %s output: its '
                           'matrix element has no GET_DENSITY entry point.',
                           self.opt.get('export_format', 'current'))
        elif 'density' in self.cmd_options:
            replace_dict['use_density'] = '.true.'
            changing = [int(i) for i in self.cmd_options['density'].split(',')]
            replace_dict['dens_nchanging'] = len(changing)
            replace_dict['dens_pos'] = '\n        '.join(
                   ['POS(%s) = %i' % (i+1, pos) for i,pos in enumerate(changing)])
            get_helicity_per_particle = matrix_element.get_helicity_per_particle()
            changing_hels = [get_helicity_per_particle[pos-1] for pos in changing]
            replace_dict['dens_ncomb'] = math.prod([len(hel) for hel in changing_hels])

            i = 0
            replace_dict['dens_allow_hel'] = ''
            for comb in  itertools.product(*changing_hels):
                for h in comb:
                    i += 1
                    replace_dict['dens_allow_hel'] += ' ALLOW_HEL(%i) = %i\n       ' % (i, h)

        # Flavor-grouping (HEAD path): compute MAXFLAVOR + FLAVOR/PDG_FOR_FLAVOR
        # initialiser code. Required by the merged check_sa.f template even when
        # the model has no merged particles (we emit a trivial single entry).
        all_flavors = matrix_element.get_external_flavors(all_perm=False)
        # Use legs_with_decays so that the PDG list covers all external particles
        # of the combined process (including decay products), matching the length
        # of each flavor tuple returned by get_external_flavors.
        all_pdgs = [l.get('id') for l in matrix_element.get('processes')[0].get('legs_with_decays')]
        map_all_flv = {}
        for flv1 in all_flavors:
            coup = matrix_element.get_coupling_for_flv(flv1, self.model)
            if coup in map_all_flv:
                map_all_flv[coup].append(flv1)
            else:
                map_all_flv[coup] = [flv1]

        pdg_to_flv_index = {}
        for _, opts in self.model.merged_particles.items():
            for j, pdg in enumerate(opts):
                pdg_to_flv_index[pdg] = j + 1

        all_flavors = [flv[0] for flv in map_all_flv.values()]
        maxflavor = max(1, len(all_flavors))
        flavor_text = ['        FLAVOR(:,:) =1']
        for i in range(1, len(all_flavors) + 1):
            for j in range(1, 1 + len(all_flavors[i-1])):
                if all_flavors[i-1][j-1] != 1:
                    pdg = all_flavors[i-1][j-1] * all_pdgs[j-1] // abs(all_pdgs[j-1])
                    flavor_text.append('FLAVOR(%d,%d) = %d ! PDG = %d' % (j, i, pdg_to_flv_index[all_flavors[i-1][j-1]], all_flavors[i-1][j-1]))
                    flavor_text.append('PDG_FOR_FLAVOR(%d,%d) = %d' % (j, i, pdg))
                elif abs(all_pdgs[j-1]) in self.model.get('merged_particles'):
                    pdg = all_flavors[i-1][j-1] * all_pdgs[j-1] // abs(all_pdgs[j-1])
                    flavor_text.append('PDG_FOR_FLAVOR(%d,%d) = %d' % (j, i, pdg))
                else:
                    flavor_text.append('PDG_FOR_FLAVOR(%d,%d) = %d' % (j, i, all_pdgs[j-1]))
        replace_dict['maxflavor'] = maxflavor
        replace_dict['flavor_def'] = '\n        '.join(flavor_text)

        # Crossing-symmetry demonstration: when crossing is active for this
        # matrix element, evaluate one genuinely crossed process (the first
        # valid non-identity crossing) at the same phase-space point and print
        # its per-leg PDG (via GET_PDG_FOR_FLAVOR) and matrix element, so that
        # `make check` visibly exercises the crossing machinery.
        replace_dict['crossing_example'] = \
            self._get_check_sa_crossing_example(matrix_element, proc_prefix)

        # An onium process needs its own driver: its SMATRIX takes the
        # reshuffled momenta as an extra argument, and the driver has to pull in
        # the LDME/onium-mass common blocks (ldme.inc) that pmass.inc refers to.
        template = 'check_sa.f'
        if matrix_element.get_nonia() > 0:
            template = 'check_sa_onia.f'
            # no flavour grouping, and the two constituents of a bound state
            # are one external particle (with the PDG code of the bound state)
            pdgs = []
            onium = False
            for leg in matrix_element.get('processes')[0].get('legs'):
                if leg.get('onium'):
                    onium = not onium
                    if onium:
                        pdgs.append(leg.get('onium').get('id'))
                else:
                    pdgs.append(leg.get('id'))
            replace_dict['maxflavor'] = 1
            replace_dict['flavor_def'] = '\n        '.join(['FLAVOR(:,:) =1'] +
                        ['PDG_FOR_FLAVOR(%d,1) = %d' % (i+1, pdg)
                         for i, pdg in enumerate(pdgs)])

        fsock =  open(pjoin(self.mgme_dir, 'madgraph', 'iolibs', 'template_files', template), 'r')
        text = fsock.read()
        fsock.close()
        text = text % replace_dict
        writer.write(text)
        writer.close()



    #===========================================================================
    # write_check_sa_splitOrders
    #===========================================================================
    def write_check_sa_splitOrders(self,squared_orders, split_orders, nexternal,
                                                nincoming, proc_prefix, writer):
        """ Write out a more advanced version of the check_sa drivers that
        individually returns the matrix element for each contributing squared
        order."""
        
        check_sa_content = open(pjoin(self.mgme_dir, 'madgraph', 'iolibs', \
                             'template_files', 'check_sa_splitOrders.f')).read()
        printout_sq_orders=[]
        for i, squared_order in enumerate(squared_orders):
            sq_orders=[]
            for j, sqo in enumerate(squared_order):
                sq_orders.append('%s=%d'%(split_orders[j],sqo))
            printout_sq_orders.append(\
                    "write(*,*) '%d) Matrix element for (%s) = ',MATELEMS(%d)"\
                                                 %(i+1,' '.join(sq_orders),i+1))
        printout_sq_orders='\n'.join(printout_sq_orders)
        replace_dict = {'printout_sqorders':printout_sq_orders, 
                        'nSplitOrders':len(squared_orders),
                        'nexternal':nexternal,
                        'nincoming':nincoming,
                        'proc_prefix':proc_prefix}
        
        if writer:
            writer.writelines(check_sa_content % replace_dict)
        else:
            return replace_dict

class ProcessExporterFortranMatchBox(ProcessExporterFortranSA):
    """class to take care of exporting a set of matrix element for the Matchbox
    code in the case of Born only routine"""

    default_opt = {'clean': False, 'complex_mass':False,
                        'export_format':'matchbox', 'mp': False,
                        'sa_symmetry': True,
                        # dropped when this dict was written out in full rather
                        # than derived from the mother's; without it the class
                        # cannot even be constructed without explicit options
                        'output_options':{}}

    #specific template of the born
           

    matrix_template = "matrix_standalone_matchbox.inc"
    # matchbox needs the color flow information, and only reads trace-basis
    # color strings (get_color_string_lines)
    ddm_color_basis = 'never'
    

    # Inherits from the standalone exporter but writes its own template, which
    # has no crossing machinery: the capability does not carry over.
    supports_crossing = False

    # The matchbox templates carry neither the f2py entry points (GET_value,
    # IS_BORN_HEL_SELECTED) nor the density stack the generated wrapper calls,
    # and Herwig links the Fortran directly, so no python interface is written.
    write_f2py_interface = False

    def get_proc_prefix(self, matrix_element, default=''):
        """Matchbox names every routine after the process id, ignoring the
        --prefix the caller may have passed; write_matrix_element_v4 does the
        same, and the drivers must agree with it. madloop_matchbox is exempt:
        it supplies its own prefix from the MadLoop rep_dict."""

        if self.opt['export_format'] != 'matchbox':
            return default
        return 'MG5_%i_' % matrix_element.get('processes')[0].get('id')

    def color_data_prefix(self, replace_dict):
        """CF and DENOM are plain locals of each routine in the matchbox
        templates rather than one prefixed set per subprocess, so the DATA
        statements filling them must not carry the prefix either. Only
        madloop_matchbox sees the difference: plain matchbox reaches here
        before its own proc_prefix is set."""

        return ''

    @staticmethod
    def get_color_string_lines(matrix_element):
        """Return the color matrix definition lines for this matrix element. Split
        rows in chunks of size n."""

        if not matrix_element.get('color_matrix'):
            return "\n".join(["out = 1"])
        
        #start the real work
        color_denominators = matrix_element.get('color_matrix').\
                                                         get_line_denominators()
        matrix_strings = []
        my_cs = color.ColorString()
        for i_color in range(len(color_denominators)):
            # Then write the numerators for the matrix elements
            my_cs.from_immutable(sorted(matrix_element.get('color_basis').keys())[i_color])
            t_str=repr(my_cs)
            t_match=re.compile(r"(\w+)\(([\s\d+\,]*)\)")
            # from '1 T(2,4,1) Tr(4,5,6) Epsilon(5,3,2,1) T(1,2)' returns with findall:
            # [('T', '2,4,1'), ('Tr', '4,5,6'), ('Epsilon', '5,3,2,1'), ('T', '1,2')]
            all_matches = t_match.findall(t_str)
            output = {}
            arg=[]
            for match in all_matches:
                ctype, tmparg = match[0], [m.strip() for m in match[1].split(',')]
                if ctype in ['ColorOne' ]:
                    continue
                if ctype not in ['T', 'Tr' ]:
                    raise MadGraph5Error('Color Structure not handled by Matchbox: %s'  % ctype)
                tmparg += ['0']
                arg +=tmparg
            for j, v in enumerate(arg):
                    output[(i_color,j)] = v

            for key in output:
                if matrix_strings == []:
                    #first entry
                    matrix_strings.append(""" 
                    if (in1.eq.%s.and.in2.eq.%s)then
                    out = %s
                    """  % (key[0], key[1], output[key]))
                else:
                    #not first entry
                    matrix_strings.append(""" 
                    elseif (in1.eq.%s.and.in2.eq.%s)then
                    out = %s
                    """  % (key[0], key[1], output[key]))
        if len(matrix_strings):                
            matrix_strings.append(" else \n out = - 1 \n endif")
        else: 
            return "\n out = - 1 \n "
        return "\n".join(matrix_strings)
    
    def make(self,*args,**opts):
        pass

    def finalize(self, matrix_elements, history, mg5options, flaglist, second_exporter=None):

        try:
            misc.compile(cwd=pjoin(self.dir_path,'Source','MODEL'))
        except OSError:
            pass
        return super().finalize(matrix_elements, history, mg5options, flaglist)
    

    def get_JAMP_lines(self, col_amps, JAMP_format="JAMP(%s)", AMP_format="AMP(%s)", split=-1,
                       JAMP_formatLC=None, orbit=False, proc_prefix='',
                       symmetry_source=None):

        """Adding leading color part of the colorflow. The leading color part
        needs the definitions written out, so the orbit recipes are not used
        here: orbit and the symmetry_source it reads the color basis symmetry
        from are taken to keep the signature of the base class and go no
        further (jamp_orbit_allowed already says no for this template, which
        declares neither the tables nor INIT_JAMP). proc_prefix does reach the
        base, since it names what is written out rather than how."""

        if not JAMP_formatLC:
            JAMP_formatLC= "LN%s" % JAMP_format

        error_msg="Malformed '%s' argument passed to the get_JAMP_lines"
        if(isinstance(col_amps,helas_objects.HelasMatrixElement)):
            col_amps=self.map_color_amplitudes(
                col_amps, col_amps.get_color_amplitudes())
        elif(isinstance(col_amps,list)):
            if(col_amps and isinstance(col_amps[0],list)):
                col_amps=col_amps
            else:
                raise MadGraph5Error(error_msg % 'col_amps')
        else:
            raise MadGraph5Error(error_msg % 'col_amps')

        text, nb = super(ProcessExporterFortranMatchBox, self).get_JAMP_lines(col_amps,
                                            JAMP_format=JAMP_format,
                                            AMP_format=AMP_format,
                                            split=-1,
                                            proc_prefix=proc_prefix)
        
        
        # Filter the col_ampls to generate only those without any 1/NC terms
        
        LC_col_amps = []
        for coeff_list in col_amps:
            to_add = []
            for (coefficient, amp_number) in coeff_list:
                if coefficient[3]==0:
                    to_add.append( (coefficient, amp_number) )
            LC_col_amps.append(to_add)
           
        text2, nb2 = super(ProcessExporterFortranMatchBox, self).get_JAMP_lines(LC_col_amps,
                                            JAMP_format=JAMP_formatLC,
                                            AMP_format=AMP_format,
                                            split=-1,
                                            proc_prefix=proc_prefix)
        text += text2 
        
        return text, max(nb,nb2)




#===============================================================================
# ProcessExporterFortranMW
#===============================================================================
class ProcessExporterFortranMW(ProcessExporterFortran):
    """Class to take care of exporting a set of matrix elements to
    MadGraph v4 - MadWeight format."""

    matrix_file="matrix_standalone_v4.inc"
    jamp_optim = False

    def copy_template(self, model):
        """Additional actions needed for setup of Template
        """

        super(ProcessExporterFortranMW, self).copy_template(model)        

        # Add the MW specific file
        misc.copytree(pjoin(MG5DIR,'Template','MadWeight'),
                               pjoin(self.dir_path, 'Source','MadWeight'), True)        
        misc.copytree(pjoin(MG5DIR,'madgraph','madweight'),
                        pjoin(self.dir_path, 'bin','internal','madweight'), True) 
        files.mv(pjoin(self.dir_path, 'Source','MadWeight','src','setrun.f'),
                                      pjoin(self.dir_path, 'Source','setrun.f'))
        files.mv(pjoin(self.dir_path, 'Source','MadWeight','src','run.inc'),
                                      pjoin(self.dir_path, 'Source','run.inc'))
        # File created from Template (Different in some child class)
        filename = os.path.join(self.dir_path,'Source','run_config.inc')
        self.write_run_config_file(writers.FortranWriter(filename))

        self.handle_cuts_inc()

        try:
            subprocess.call([os.path.join(self.dir_path, 'Source','MadWeight','bin','internal','pass_to_madweight')],
                            stdout = os.open(os.devnull, os.O_RDWR),
                            stderr = os.open(os.devnull, os.O_RDWR),
                            cwd=self.dir_path)
        except OSError:
            # Probably madweight already called
            pass
        
        ln(pjoin(self.dir_path, 'Source','PDF','eepdf.inc'),pjoin(self.dir_path, 'Source'))

        # Copy the different python file in the Template
        self.copy_python_file()
        # create the appropriate cuts.f
        self.get_mw_cuts_version()

        # add the makefile in Source directory 
        filename = os.path.join(self.dir_path,'Source','makefile')
        self.write_source_makefile(writers.FortranWriter(filename), self.model)



    def handle_cuts_inc(self):

        text = open(pjoin(self.dir_path, 'Source', 'cuts.inc'),'r').read()
        text = text.replace('maxjetflavor','dummy_maxjetflavor')

        fsock = open(pjoin(self.dir_path, 'Source', 'cuts.inc'),'w')
        fsock.write(text)

        fsock.write('''            
                logical fixed_extra_scale
                integer maxjetflavor
                double precision mue_over_ref
                double precision mue_ref_fixed
                common/model_setup_running/maxjetflavor,fixed_extra_scale,mue_over_ref,mue_ref_fixed
                ''')
        fsock.close()

        
    #===========================================================================
    # convert_model
    #===========================================================================    
    def convert_model(self, model, wanted_lorentz = [], 
                             wanted_couplings = [], **opts):
         
        super(ProcessExporterFortranMW,self).convert_model(model, 
                                               wanted_lorentz, wanted_couplings, **opts)
         
        IGNORE_PATTERNS = ('*.pyc','*.dat','*.py~')
        try:
            shutil.rmtree(pjoin(self.dir_path,'bin','internal','ufomodel'))
        except OSError as error:
            pass
        model_path = model.get('modelpath')
        # This is not safe if there is a '##' or '-' in the path.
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

    #===========================================================================
    # generate_subprocess_directory 
    #===========================================================================        
    def copy_python_file(self):
        """copy the python file require for the Template"""

        # madevent interface
        cp(_file_path+'/interface/madweight_interface.py',
                            self.dir_path+'/bin/internal/madweight_interface.py')
        cp(_file_path+'/interface/extended_cmd.py',
                                  self.dir_path+'/bin/internal/extended_cmd.py')
        cp(_file_path+'/interface/common_run_interface.py',
                            self.dir_path+'/bin/internal/common_run_interface.py')
        cp(_file_path+'/various/misc.py', self.dir_path+'/bin/internal/misc.py')        
        cp(_file_path+'/iolibs/files.py', self.dir_path+'/bin/internal/files.py')
        cp(_file_path+'/iolibs/save_load_object.py', 
                              self.dir_path+'/bin/internal/save_load_object.py') 
        cp(_file_path+'/madevent/gen_crossxhtml.py', 
                              self.dir_path+'/bin/internal/gen_crossxhtml.py')
        cp(_file_path+'/madevent/sum_html.py', 
                              self.dir_path+'/bin/internal/sum_html.py')
        cp(_file_path+'/various/FO_analyse_card.py', 
                              self.dir_path+'/bin/internal/FO_analyse_card.py')                 
        cp(_file_path+'/iolibs/file_writers.py', 
                              self.dir_path+'/bin/internal/file_writers.py')
        #model file                        
        cp(_file_path+'models/check_param_card.py', 
                              self.dir_path+'/bin/internal/check_param_card.py')   
                
        #madevent file
        cp(_file_path+'/__init__.py', self.dir_path+'/bin/internal/__init__.py')
        cp(_file_path+'/various/lhe_parser.py', 
                                self.dir_path+'/bin/internal/lhe_parser.py')
        # needed to pick the beamstrahlung-aware Pythia8 main when the event
        # file carries the beamstrahlung fractions
        cp(_file_path+'/various/py8_bstrahl.py',
                                self.dir_path+'/bin/internal/py8_bstrahl.py')         

        cp(_file_path+'/various/banner.py', 
                                   self.dir_path+'/bin/internal/banner.py')
        cp(_file_path+'/various/shower_card.py', 
                                   self.dir_path+'/bin/internal/shower_card.py')
        cp(_file_path+'/various/cluster.py',
                                       self.dir_path+'/bin/internal/cluster.py')
        # citation tracking (module + bibliography database)
        cp(_file_path+'/various/citation.py',
                                      self.dir_path+'/bin/internal/citation.py')
        cp(_file_path+'/various/citations.bib',
                                     self.dir_path+'/bin/internal/citations.bib')

        # logging configuration
        cp(_file_path+'/interface/.mg5_logging.conf',
                                 self.dir_path+'/bin/internal/me5_logging.conf')
        cp(_file_path+'/interface/coloring_logging.py',
                                 self.dir_path+'/bin/internal/coloring_logging.py')


    #===========================================================================
    # Change the version of cuts.f to the one compatible with MW
    #===========================================================================    
    def get_mw_cuts_version(self, outpath=None):
        """create the appropriate cuts.f
        This is based on the one associated to ME output but:
        1) No clustering (=> remove initcluster/setclscales)
        2) Adding the definition of cut_bw at the file.
        """
        
        template = open(pjoin(MG5DIR,'Template','LO','SubProcesses','cuts.f'))
        
        text = StringIO()
        #1) remove all dependencies in ickkw >1:
        nb_if = 0
        for line in template:
            if 'if(xqcut.gt.0d0' in line:
                nb_if = 1
            if nb_if == 0:
                text.write(line)
                continue
            if re.search(r'if\(.*\)\s*then', line):
                nb_if += 1
            elif 'endif' in line:
                nb_if -= 1
            
        #2) add fake cut_bw (have to put the true one later)
        text.write("""
      logical function cut_bw(p)
      include 'madweight_param.inc'
      double precision p(*)
      if (bw_cut) then
          cut_bw = .true.
      else
          stop 1
      endif
      return
      end
        """)
            
        final = text.getvalue()
        #3) remove the call to initcluster:
        template = final.replace('call initcluster', '! Remove for MW!call initcluster')
        template = template.replace('genps.inc', 'maxparticles.inc')
        #Now we can write it
        if not outpath:
            fsock =  open(pjoin(self.dir_path, 'SubProcesses', 'cuts.f'), 'w')
        elif isinstance(outpath, str):
            fsock = open(outpath, 'w')
        else:
            fsock = outpath
        fsock.write(template)
        
        
        
    #===========================================================================
    # Make the Helas and Model directories for Standalone directory
    #===========================================================================
    def make(self):
        """Run make in the DHELAS, MODEL, PDF and CERNLIB directories, to set up
        everything for running madweight
        """

        source_dir = os.path.join(self.dir_path, "Source")
        logger.info("Running make for Helas")
        misc.compile(arg=['../lib/libdhelas.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for Model")
        misc.compile(arg=['../lib/libmodel.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for PDF")
        misc.compile(arg=['../lib/libpdf.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for gammaUPC")
        misc.compile(arg=['../lib/libgammaUPC.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for CERNLIB")
        misc.compile(arg=['../lib/libcernlib.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for GENERIC")
        misc.compile(arg=['../lib/libgeneric.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for blocks")
        misc.compile(arg=['../lib/libblocks.a'], cwd=source_dir, mode='fortran')
        logger.info("Running make for tools")
        misc.compile(arg=['../lib/libtools.a'], cwd=source_dir, mode='fortran')

    #===========================================================================
    # Create proc_card_mg5.dat for MadWeight directory
    #===========================================================================
    def finalize(self, matrix_elements, history, mg5options, flaglist, second_exporter=None):
        """Finalize Standalone MG4 directory by generation proc_card_mg5.dat"""
            
        compiler =  {'fortran': mg5options['fortran_compiler'],
                     'cpp': mg5options['cpp_compiler'],
                     'f2py': mg5options['f2py_compiler']}



        #proc_charac
        if hasattr(self, "nlo_mixed_expansion"):
            self.proc_characteristics['nlo_mixed_expansion'] = mg5options['nlo_mixed_expansion']
        self.create_proc_charac()

        # Write maxparticles.inc based on max of ME's/subprocess groups
        filename = pjoin(self.dir_path,'Source','maxparticles.inc')
        self.write_maxparticles_file(writers.FortranWriter(filename),
                                     matrix_elements)
        ln(pjoin(self.dir_path, 'Source', 'maxparticles.inc'),
           pjoin(self.dir_path, 'Source','MadWeight','blocks'))
        ln(pjoin(self.dir_path, 'Source', 'maxparticles.inc'),
           pjoin(self.dir_path, 'Source','MadWeight','tools'))
        
        self.set_compiler(compiler)
        self.make()
        
        # Write command history as proc_card_mg5
        if os.path.isdir(os.path.join(self.dir_path, 'Cards')):
            output_file = os.path.join(self.dir_path, 'Cards', 'proc_card_mg5.dat')
            history.write(output_file)

        ProcessExporterFortran.finalize(self, matrix_elements,
                                             history, mg5options, flaglist)



    #===========================================================================
    # create the run_card for MW
    #=========================================================================== 
    def create_run_card(self, matrix_elements, history):
        """ """
 
        run_card = banner_mod.RunCard()
    
        # pass to default for MW
        run_card["run_tag"] = "\'not_use\'"
        run_card["fixed_ren_scale"] = "T"
        run_card["fixed_fac_scale"] = "T"
        run_card.remove_all_cut()
                  
        run_card.write(pjoin(self.dir_path, 'Cards', 'run_card_default.dat'),
                       template=pjoin(MG5DIR, 'Template', 'MadWeight', 'Cards', 'run_card.dat'),
                       python_template=True)
        run_card.write(pjoin(self.dir_path, 'Cards', 'run_card.dat'),
                       template=pjoin(MG5DIR, 'Template', 'MadWeight', 'Cards', 'run_card.dat'),
                       python_template=True)

    #===========================================================================
    # export model files
    #=========================================================================== 
    def export_model_files(self, model_path):
        """export the model dependent files for V4 model"""
        
        super(ProcessExporterFortranMW,self).export_model_files(model_path)
        # Add the routine update_as_param in v4 model 
        # This is a function created in the UFO  
        text="""
        subroutine update_as_param()
          call setpara('param_card.dat',.false.)
          return
        end
        """
        ff = open(os.path.join(self.dir_path, 'Source', 'MODEL', 'couplings.f'),'a')
        ff.write(text)
        ff.close()

        # Modify setrun.f
        text = open(os.path.join(self.dir_path,'Source','setrun.f')).read()
        text = text.replace('call setpara(param_card_name)', 'call setpara(param_card_name, .true.)')
        fsock = open(os.path.join(self.dir_path,'Source','setrun.f'), 'w')
        fsock.write(text)
        fsock.close()

        # Modify initialization.f
        text = open(os.path.join(self.dir_path,'SubProcesses','initialization.f')).read()
        text = text.replace('call setpara(param_name)', 'call setpara(param_name, .true.)')
        fsock = open(os.path.join(self.dir_path,'SubProcesses','initialization.f'), 'w')
        fsock.write(text)
        fsock.close()
                
                
        self.make_model_symbolic_link()

    #===========================================================================
    # generate_subprocess_directory
    #===========================================================================
    def generate_subprocess_directory(self, matrix_element,
                                         fortran_model,number, **opt):
        """Generate the Pxxxxx directory for a subprocess in MG4 MadWeight format,
        including the necessary matrix.f and nexternal.inc files"""

        cwd = os.getcwd()
        # Create the directory PN_xx_xxxxx in the specified path
        dirpath = os.path.join(self.dir_path, 'SubProcesses', \
                       "P%s" % matrix_element.get('processes')[0].shell_string())

        try:
            os.mkdir(dirpath)
        except os.error as error:
            logger.warning(error.strerror + " " + dirpath)

        #try:
        #    os.chdir(dirpath)
        #except os.error:
        #    logger.error('Could not cd to directory %s' % dirpath)
        #    return 0


        logger.info('Creating files in directory %s' % dirpath)

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        # Create the matrix.f file and the nexternal.inc file
        filename = pjoin(dirpath,'matrix.f')
        calls,ncolor = self.write_matrix_element_v4(
            writers.FortranWriter(filename),
            matrix_element,
            fortran_model)

        filename = pjoin(dirpath, 'auto_dsig.f')
        self.write_auto_dsig_file(writers.FortranWriter(filename),
                             matrix_element)

        filename = pjoin(dirpath, 'configs.inc')
        mapconfigs, s_and_t_channels = self.write_configs_file(\
            writers.FortranWriter(filename),
            matrix_element)

        filename = pjoin(dirpath, 'nexternal.inc')
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = pjoin(dirpath, 'leshouche.inc')
        self.write_leshouche_file(writers.FortranWriter(filename),
                             matrix_element)

        filename = pjoin(dirpath, 'props.inc')
        self.write_props_file(writers.FortranWriter(filename),
                         matrix_element,
                         s_and_t_channels)

        filename = pjoin(dirpath, 'pmass.inc')
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = pjoin(dirpath, 'ngraphs.inc')
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           len(matrix_element.get_all_amplitudes()))

        filename = pjoin(dirpath, 'maxamps.inc')
        self.write_maxamps_file(writers.FortranWriter(filename),
                           len(matrix_element.get('diagrams')),
                           ncolor,
                           len(matrix_element.get('processes')),
                           1)

        filename = pjoin(dirpath, 'phasespace.inc')
        self.write_phasespace_file(writers.FortranWriter(filename),
                           len(matrix_element.get('diagrams')),
                           )

        # Generate diagrams
        if not 'noeps' in self.opt['output_options'] or self.opt['output_options']['noeps'] != 'True':
            filename = pjoin(dirpath, "matrix.ps")
            plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                                 get('diagrams'),
                                              filename,
                                              model=matrix_element.get('processes')[0].\
                                                 get('model'),
                                              amplitude='')
            logger.info("Generating Feynman diagrams for " + \
                         matrix_element.get('processes')[0].nice_string())
            plot.draw()

        #import genps.inc and maxconfigs.inc into Subprocesses
        ln(self.dir_path + '/Source/genps.inc', self.dir_path + '/SubProcesses', log=False)
        #ln(self.dir_path + '/Source/maxconfigs.inc', self.dir_path + '/SubProcesses', log=False)

        linkfiles = ['driver.f', 'cuts.f', 'initialization.f','gen_ps.f',
                     'makefile', 'coupl.inc', 'coupl.f90',
                     'madweight_param.inc', 'run.inc', 'setscales.f',
                     'genps.inc']
        if matrix_element.get_nonia()>0:
            linkfiles += ['ldme.inc']

        for file in linkfiles:
            ln('../%s' % file, starting_dir=cwd)
            
        ln('nexternal.inc', '../../Source', log=False, cwd=dirpath)
        ln('leshouche.inc', '../../Source', log=False, cwd=dirpath)
        ln('maxamps.inc', '../../Source', log=False, cwd=dirpath)
        ln('phasespace.inc', '../', log=True, cwd=dirpath)
        ln('../../Source/vector.inc', log=True, cwd=dirpath)
        # Return to original PWD
        #os.chdir(cwd)

        if not calls:
            calls = 0
        return calls

    #===========================================================================
    # write_matrix_element_v4
    #===========================================================================
    def write_matrix_element_v4(self, writer, matrix_element, fortran_model,proc_id = "", config_map = []):
        """Export a matrix element to a matrix.f file in MG4 MadWeight format"""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        if writer:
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

        # Set proc_id
        replace_dict['proc_id'] = proc_id

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        replace_dict['nexternal'] = nexternal
        replace_dict['nincoming'] = ninitial

        # Extract ncomb
        ncomb = matrix_element.get_helicity_combinations()
        replace_dict['ncomb'] = ncomb

        # Extract helicity lines
        helicity_lines = self.get_helicity_lines(matrix_element)
        replace_dict['helicity_lines'] = helicity_lines

        # Extract overall denominator
        # Averaging initial state color, spin, and identical FS particles
        den_factor_line = self.get_den_factor_line(matrix_element)
        replace_dict['den_factor_line'] = den_factor_line

        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        # NGRAPHS only dimensions AMP, and AMP is recycled
        slots = self.get_amplitude_slot_map(matrix_element)
        replace_dict['ngraphs'] = \
            matrix_element.get_amplitude_slots()[1] if slots else ngraphs

        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs

        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor
        replace_dict['proc_prefix'] = '' # Not used in MW

        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': replace_dict['proc_prefix']}

        mask_decl, mask_setup, n_flavors, active_flavor_mask = \
                self._get_flavor_mask_blocks(matrix_element)
        replace_dict['flavor_mask_decl'] = mask_decl
        replace_dict['flavor_mask_setup'] = mask_setup

        fortran_model.use_flavor_mask = (n_flavors > 0)
        fortran_model.me_n_flavors = n_flavors
        fortran_model.me_active_flavor_mask = active_flavor_mask
        try:
            helas_calls = fortran_model.get_matrix_element_calls(matrix_element)
        finally:
            fortran_model.use_flavor_mask = False
            fortran_model.me_n_flavors = 0
            fortran_model.me_active_flavor_mask = None

        replace_dict['helas_calls'] = "\n".join(helas_calls)

        # Extract JAMP lines
        jamp_lines, nb = self.get_JAMP_lines(matrix_element)
        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)

        process = matrix_element.get('processes')[0]
        sym_data = self._get_broken_symmetry_data(process, ninitial)
        self._fill_broken_sym_replace_dict(replace_dict, sym_data)
        if 'group' in self.matrix_file:
            bs_func_name = 'BROKEN_SYM' + str(replace_dict['proc_id'])
        else:
            bs_func_name = replace_dict.get('proc_prefix', '') + 'BROKEN_SYM'
        replace_dict['broken_sym_function'] = \
            self._make_broken_sym_fortran_function(bs_func_name, sym_data)
        
        # C-parity partner row of every helicity config: generated data, so
        # the matrix element does not rediscover it with an
        # O(NCOMB^2 * NEXTERNAL) search over NHEL at run time.
        replace_dict['flip_data'] = \
            self._helstate_data(matrix_element)['flip_data']
        replace_dict['template_file'] =  os.path.join(_file_path, \
                          'iolibs/template_files/%s' % self.matrix_file)
        replace_dict['template_file2'] = ''
        
        if writer:
            file = open(replace_dict['template_file']).read()
            file = misc.apply_template(file, replace_dict)
            # Write the file
            writer.writelines(file)
            return len([call for call in helas_calls if call.find('#') != 0]),ncolor
        else:
            replace_dict['return_value'] = (len([call for call in helas_calls if call.find('#') != 0]),ncolor)
            
    #===========================================================================
    # write_source_makefile
    #===========================================================================
    def write_source_makefile(self, writer, model):
        """Write the nexternal.inc file for madweight"""


        path = os.path.join(_file_path,'iolibs','template_files','madweight_makefile_source')
        set_of_lib = '$(LIBRARIES) $(LIBDIR)libdhelas.$(libext) $(LIBDIR)libpdf.$(libext) $(LIBDIR)libgammaUPC.$(libext) $(LIBDIR)libmodel.$(libext) $(LIBDIR)libcernlib.$(libext) $(LIBDIR)libtf.$(libext)'
        text = open(path).read() % {'libraries': set_of_lib}
        writer.write(text)

        return True

    def write_phasespace_file(self, writer, nb_diag):
        """ """
        
        template = """      include 'maxparticles.inc' 
      integer max_branches
      parameter (max_branches=max_particles-1)
      integer max_configs
      parameter (max_configs=%(nb_diag)s)

c     channel position
      integer config_pos,perm_pos
      common /to_config/config_pos,perm_pos
        
        """

        writer.write(template % {'nb_diag': nb_diag})
        

    #===========================================================================
    # write_auto_dsig_file
    #===========================================================================
    def write_auto_dsig_file(self, writer, matrix_element, proc_id = ""):
        """Write the auto_dsig.f file for the differential cross section
        calculation, includes pdf call information (MadWeight format)"""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        nexternal, ninitial = matrix_element.get_nexternal_ninitial()

        if ninitial not in [1,2]:
            raise writers.FortranWriter.FortranWriterError("""Need ninitial = 1 or 2 to write auto_dsig file""")

        replace_dict = {}

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines

        # Set proc_id
        replace_dict['proc_id'] = proc_id
        replace_dict['numproc'] = 1

        # Flavor lookup + SMATRIX call default to this subprocess's own matrix
        # element; a cross-group dependent (Track B) overrides them below to route
        # to a base group's symlinked crossing-aware SMATRIX.
        replace_dict['dsig_xg_decl'] = ''
        replace_dict['dsig_xg_decl_vec'] = ''
        replace_dict['dsig_xg_decl_multi'] = ''
        replace_dict['dsig_xg_helper'] = ''
        replace_dict['dsig_getflavor'] = \
            '      CALL GET_FLAVOR%s(IFLAV, FLAVOR)' % proc_id
        replace_dict['dsig_smatrix_call'] = (
            '     CALL SMATRIX%s(P1, IFLAV, RHEL, RCOL,channel,1, DSIGUU,'
            ' selected_hel(1), selected_col(1))' % proc_id)
        # ... and the same for the vectorised (SMATRIX_MULTI) path.
        replace_dict['dsig_getflavor_vec'] = \
            '       CALL GET_FLAVOR%s(IFLAV, FLAVOR)' % proc_id
        replace_dict['dsig_smatrix_vec_name'] = 'SMATRIX%s' % proc_id
        replace_dict['dsig_smatrix_vec_flav'] = 'IFLAV_VEC(IVEC)'
        replace_dict['dsig_smatrix_vec_chan'] = 'channels(IVEC)'
        replace_dict['dsig_smatrix_vec_post'] = ''

        # Set dsig_line
        if ninitial == 1:
            # No conversion, since result of decay should be given in GeV
            dsig_line = "pd(0)*dsiguu"
        else:
            # Convert result (in GeV) to pb
            dsig_line = "pd(0)*conv*dsiguu"

        replace_dict['dsig_line'] = dsig_line

        # Extract pdf lines
        pdf_vars, pdf_data, pdf_lines, eepdf_vars = \
                  self.get_pdf_lines(matrix_element, ninitial, proc_id != "")
        replace_dict['pdf_vars'] = pdf_vars
        replace_dict['pdf_data'] = pdf_data
        replace_dict['pdf_lines'] = pdf_lines
        replace_dict['ee_comp_vars'] = eepdf_vars



        # Lines that differ between subprocess group and regular
        if proc_id:
            replace_dict['numproc'] = int(proc_id)
            replace_dict['passcuts_begin'] = "" 
            replace_dict['passcuts_end'] = "" 
            # Set lines for subprocess group version
            # Set define_iconfigs_lines
            replace_dict['define_subdiag_lines'] = \
                 """\nINTEGER SUBDIAG(MAXSPROC),IB(2)
                 COMMON/TO_SUB_DIAG/SUBDIAG,IB"""    
        else:
            replace_dict['passcuts_begin'] = "IF (PASSCUTS(PP)) THEN"
            replace_dict['passcuts_end'] = "ENDIF"
            replace_dict['define_subdiag_lines'] = "" 

        if writer:
            file = open(os.path.join(_file_path, \
                          'iolibs/template_files/auto_dsig_mw.inc')).read()
        
            file = file % replace_dict
            # Write the file
            writer.writelines(file)
        else:
            return replace_dict
    #===========================================================================
    # write_configs_file
    #===========================================================================
    def write_configs_file(self, writer, matrix_element):
        """Write the configs.inc file for MadEvent"""

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        configs = [(i+1, d) for i,d in enumerate(matrix_element.get('diagrams'))]
        mapconfigs = [c[0] for c in configs]
        model = matrix_element.get('processes')[0].get('model')
        return mapconfigs, self.write_configs_file_from_diagrams(writer,
                                                            [[c[1]] for c in configs],
                                                            mapconfigs,
                                                            nexternal, ninitial,matrix_element, model)

    #===========================================================================
    # write_run_configs_file
    #===========================================================================
    def write_run_config_file(self, writer):
        """Write the run_configs.inc file for MadWeight"""

        path = os.path.join(_file_path,'iolibs','template_files','madweight_run_config.inc')
        text = open(path).read() % {'chanperjob':'5'}
        writer.write(text)
        return True

    #===========================================================================
    # write_configs_file_from_diagrams
    #===========================================================================
    def write_configs_file_from_diagrams(self, writer, configs, mapconfigs,
                                         nexternal, ninitial, matrix_element, model):
        """Write the actual configs.inc file.
        
        configs is the diagrams corresponding to configs (each
        diagrams is a list of corresponding diagrams for all
        subprocesses, with None if there is no corresponding diagrams
        for a given process).
        mapconfigs gives the diagram number for each config.

        For s-channels, we need to output one PDG for each subprocess in
        the subprocess group, in order to be able to pick the right
        one for multiprocesses."""

        lines = []

        particle_dict = matrix_element.get('processes')[0].get('model').\
                        get('particle_dict')

        s_and_t_channels = []

        vert_list = [max([d for d in config if d][0].get_vertex_leg_numbers()) \
                       for config in configs if [d for d in config if d][0].\
                                                  get_vertex_leg_numbers()!=[]]
        
        minvert = min(vert_list) if vert_list!=[] else 0
        # Number of subprocesses
        nsubprocs = len(configs[0])

        nconfigs = 0

        new_pdg = model.get_first_non_pdg()

        for iconfig, helas_diags in enumerate(configs):
            if any([vert > minvert for vert in
                    [d for d in helas_diags if d][0].get_vertex_leg_numbers()]):
                # Only 3-vertices allowed in configs.inc
                continue
            nconfigs += 1

            # Need s- and t-channels for all subprocesses, including
            # those that don't contribute to this config
            empty_verts = []
            stchannels = []
            for h in helas_diags:
                if h:
                    # get_s_and_t_channels gives vertices starting from
                    # final state external particles and working inwards
                    stchannels.append(h.get('amplitudes')[0].\
                                      get_s_and_t_channels(ninitial,model,new_pdg))
                else:
                    stchannels.append((empty_verts, None))

            # For t-channels, just need the first non-empty one
            tchannels = [t for s,t in stchannels if t != None][0]

            # For s_and_t_channels (to be used later) use only first config
            s_and_t_channels.append([[s for s,t in stchannels if t != None][0],
                                     tchannels])

            # Make sure empty_verts is same length as real vertices
            if any([s for s,t in stchannels]):
                empty_verts[:] = [None]*max([len(s) for s,t in stchannels])

                # Reorganize s-channel vertices to get a list of all
                # subprocesses for each vertex
                schannels = list(zip(*[s for s,t in stchannels]))
            else:
                schannels = []

            allchannels = schannels
            if len(tchannels) > 1:
                # Write out tchannels only if there are any non-trivial ones
                allchannels = schannels + tchannels

            # Write out propagators for s-channel and t-channel vertices

            #lines.append("# Diagram %d" % (mapconfigs[iconfig]))
            # Correspondence between the config and the diagram = amp2
            lines.append("*     %d       %d " % (nconfigs,
                                                     mapconfigs[iconfig]))

            for verts in allchannels:
                if verts in schannels:
                    vert = [v for v in verts if v][0]
                else:
                    vert = verts
                daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                last_leg = vert.get('legs')[-1]
                line=str(last_leg.get('number'))+" "+str(daughters[0])+"  "+str(daughters[1])
#                lines.append("data (iforest(i,%d,%d),i=1,%d)/%s/" % \
#                             (last_leg.get('number'), nconfigs, len(daughters),
#                              ",".join([str(d) for d in daughters])))

                if last_leg.get('id') == 21 and 21 not in particle_dict:
                    # Fake propagator used in multiparticle vertices
                    mass = 'zero'
                    width = 'zero'
                    pow_part = 0
                else:
                    if (last_leg.get('id')!=self.model.get_first_non_pdg()):
                      particle = particle_dict[last_leg.get('id')]
                      # Get mass
                      mass = particle.get('mass')
                      # Get width
                      width = particle.get('width')
                    else : # fake propagator used in multiparticle vertices
                      mass= 'zero'
                      width= 'zero'

                line=line+"   "+mass+"  "+width+"   "

                if verts in schannels:
                    pdgs = []
                    for v in verts:
                        if v:
                            pdgs.append(v.get('legs')[-1].get('id'))
                        else:
                            pdgs.append(0)
                    lines.append(line+" S "+str(last_leg.get('id')))
#                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
#                                 (last_leg.get('number'), nconfigs, nsubprocs,
#                                  ",".join([str(d) for d in pdgs])))
#                    lines.append("data tprid(%d,%d)/0/" % \
#                                 (last_leg.get('number'), nconfigs))
                elif verts in tchannels:
                    lines.append(line+" T "+str(last_leg.get('id')))
#		    lines.append("data tprid(%d,%d)/%d/" % \
#                                 (last_leg.get('number'), nconfigs,
#                                  abs(last_leg.get('id'))))
#                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
#                                 (last_leg.get('number'), nconfigs, nsubprocs,
#                                  ",".join(['0'] * nsubprocs)))

        # Write out number of configs
#        lines.append("# Number of configs")
#        lines.append("data mapconfig(0)/%d/" % nconfigs)
        lines.append(" *    ")  # a line with just a star indicates this is the end of file
        # Write the file
        writer.writelines(lines)

        return s_and_t_channels



#===============================================================================
# ProcessExporterFortranME
#===============================================================================
class ProcessExporterFortranME(ProcessExporterFortran):
    """Class to take care of exporting a set of matrix elements to
    MadEvent format."""

    matrix_file = "matrix_madevent_v4.inc"
    jamp_orbit = True
    # The color sum runs on the DDM basis for a fully adjoint process; the color
    # flow written into the events still needs the trace one, rebuilt from the
    # DDM JAMPs through the Kleiss-Kuijf relations.
    ddm_color_basis = 'auto'
    ddm_needs_flow_basis = True
    # AMP is indexed by helicity once the matrix element is rewritten for
    # helicity recycling, so the definitions cannot sit at the end of it
    jamp_gather = True
    done_warning_tchannel = False
    
    default_opt = {'clean': False, 'complex_mass':False,
                        'export_format':'madevent', 'mp': False,
                        'v5_model': True,
                        'output_options':{},
                        'hel_recycling': False,
                        'axial_gauge': False
                        }
    jamp_optim = True
    default_vector_size = 1
    

    def __new__(cls, *args, **opts):
        """wrapper needed for some plugin"""

        return super(ProcessExporterFortranME, cls).__new__(cls)


    def __init__(self,  dir_path = "", opt=None):
        
        super(ProcessExporterFortranME, self).__init__(dir_path, opt)
        
        # check and format the hel_recycling options as it should if provided 
        if opt and isinstance(opt['output_options'], dict) and \
                                       'hel_recycling' in opt['output_options']:
            self.opt['hel_recycling'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['hel_recycling'], bool, 'hel_recycling')

        if opt and isinstance(opt['output_options'], dict) and \
                                       'axial_gauge' in opt['output_options']:
            self.opt['axial_gauge'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['axial_gauge'], bool, 'axial_gauge')
            # False if the FD gauge drops it (ProcessExporterFortran.__init__
            # already said so)
            if helas_call_writers.axial_gauge_requested(self.opt):
                # AMP2 -- the single diagram enhancement weight of
                # sde_strategy 1 -- is gauge dependent: the axial gauge moves
                # amplitude between diagrams, so |AMP_i|^2 stops following the
                # propagator structure of diagram i and the multichannel
                # weights stop matching the peaks of the integrand.  Measured
                # on g g > g g g g: 2m37s with sde_strategy 1 against 1m33s
                # with sde_strategy 2, for the same cross section.
                logger.warning("axial_gauge makes the per diagram AMP2 gauge "
                    "dependent, which badly degrades the default single "
                    "diagram enhancement. Set 'sde_strategy = 2' in the run "
                    "card, otherwise the integration can be several times "
                    "slower than without the optimisation.")

        if opt and isinstance(opt['output_options'], dict) and \
                                       't_strategy' in opt['output_options']:
            self.opt['t_strategy'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['t_strategy'], int, 't_strategy')

        if opt and isinstance(opt['output_options'], dict) and \
                                       'vector_size' in opt['output_options']:
            self.opt['vector_size'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['vector_size'], int, 'vector_size')
        else:
            self.opt['vector_size'] = 1

        if opt and isinstance(opt['output_options'], dict) and \
                                       'nb_warp' in opt['output_options']:
            self.opt['nb_warp'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['nb_warp'], int, 'nb_warp')
        else:
            self.opt['nb_warp'] = 1

        if opt and isinstance(opt['output_options'], dict) and \
                                       'amp_chunk_size' in opt['output_options']:
            self.opt['amp_chunk_size'] = banner_mod.ConfigFile.format_variable(
                  opt['output_options']['amp_chunk_size'], int, 'amp_chunk_size')
        else:
            self.opt['amp_chunk_size'] = AMP_CHUNK_SIZE_DEFAULT

    def write_amp_chunk_files(self, replace_dict, proc_id):
        """Move the HELAS call sequence of matrix<proc_id>_orig.f out of
        MATRIX<proc_id> and into matrix<proc_id>_origamp<k>.f, one subroutine
        per amp_chunk_size statements, and leave the calls to them behind.

        Returns the number of chunk files written (0 when the sequence is short
        enough to stay inline, which leaves replace_dict untouched and the
        generated file byte-identical to the unchunked output).
        """

        chunk_size = self.opt.get('amp_chunk_size', AMP_CHUNK_SIZE_DEFAULT)
        calls = replace_dict['helas_calls'].split('\n')
        # a re-output into the same directory (output -noclean) with a bigger
        # chunk size, or none, must not leave live orphans behind: the makefile
        # globs these and would compile and link whatever it finds
        for stale in glob.glob('matrix%s_origamp*.f' % proc_id):
            os.remove(stale)
        if chunk_size <= 0 or len(calls) <= chunk_size:
            return 0

        chunks = chunk_fortran_statements(calls, chunk_size, fixed_form=False)
        if len(chunks) < 2:
            return 0

        self.set_amp_chunk_replace_keys(replace_dict)
        template = open(pjoin(_file_path,
            'iolibs/template_files/matrix_madevent_ampchunk_v4.inc')).read()
        # the crossing's NSF flags: MATRIX only has them (and the HELAS calls
        # only read them) when the matrix element carries the crossing
        # machinery -- passing IC without it left an undeclared IC in MATRIX
        # and the matrix element did not compile (--use_crossing=False)
        with_ic = bool(replace_dict.get('me_matrix_ic_param'))
        replace_dict['chunk_ic_arg'] = 'IC,' if with_ic else ''
        replace_dict['chunk_ic_decl'] = \
            '      INTEGER IC(NEXTERNAL)\n' if with_ic else ''
        args = ('P,NHEL,%sIVEC,FLAVOR,W,AMP%s' %
                (replace_dict['chunk_ic_arg'],
                 replace_dict['amp_chunk_mask_arg']))
        driver = ['C     The HELAS call sequence lives in matrix%s_origamp<k>.f,\n'
                  'C     one'
                  % proc_id,
                  'C     subroutine per %d statements, so that the amplitudes can\n'
                  'C     be'
                  % chunk_size,
                  'C     compiled apart from the JAMP and colour blocks below.']
        for i, chunk in enumerate(chunks):
            chunk_dict = dict(replace_dict)
            chunk_dict['chunk_id'] = str(i + 1)
            chunk_dict['helas_calls'] = '\n'.join(chunk)
            writer = writers.FortranWriter(
                'matrix%s_origamp%d.f' % (proc_id, i + 1))
            writer.writelines(misc.apply_template(template, chunk_dict))
            driver.append('CALL ORIGAMP%s_%d(%s)' % (proc_id, i + 1, args))
        replace_dict['helas_calls'] = '\n'.join(driver)
        return len(chunks)

    def write_amp_chunk_template(self, replace_dict, ime):
        """Write template_matrix<ime>_ampchunk.f, the per-chunk counterpart of
        template_matrix<ime>.f: hel_recycle renders it once per slice of the
        unrolled call sequence into matrix<ime>_optimamp<k>.f. Skipped when the
        chunk size is 0, in which case hel_recycle keeps the sequence inline."""

        if self.opt.get('amp_chunk_size', AMP_CHUNK_SIZE_DEFAULT) <= 0:
            return
        self.set_amp_chunk_replace_keys(replace_dict)
        tfile = open(pjoin(_file_path,
            'iolibs/template_files/matrix_madevent_ampchunk_v4_hel.inc')).read()
        writer = writers.FortranWriter('template_matrix%d_ampchunk.f' % ime)
        writer.uniformcase = False
        writer.writelines(misc.apply_template(tfile, replace_dict))

    def set_amp_chunk_replace_keys(self, replace_dict):
        """Fill the replace_dict holes that only the amplitude-chunk files use:
        the flavor-mask arrays they have to be handed. Their DATA tables stay
        in the matrix element, so the dummies are declared assumed-size.

        Nothing the matrix element itself writes is touched here -- the chunks
        recompute the fake widths from coupl.inc instead of reading them out of
        the matrix element's SAVEd locals -- so a process whose call sequence is
        short enough to stay inline comes out byte-identical."""

        if replace_dict.get('flavor_mask_decl'):
            replace_dict['amp_chunk_mask_arg'] = \
                ',CURRENT_WF_MASK,CURRENT_AMP_MASK'
            replace_dict['amp_chunk_mask_decl'] = (
                'C     Flavor masks of the calling matrix element; the DATA\n'
                'C     tables they are copied from stay there.\n'
                '      INTEGER*8 CURRENT_WF_MASK(*)\n'
                '      INTEGER*8 CURRENT_AMP_MASK(*)')
        else:
            replace_dict['amp_chunk_mask_arg'] = ''
            replace_dict['amp_chunk_mask_decl'] = ''

    # helper function for customise helas writer
    @staticmethod
    def custom_helas_call(call, arg):
        if arg['mass'] == '%(M)s,%(W)s,':
            arg['mass'] = '%(M)s, fk_%(W)s,'
        elif '%(W)s' in arg['mass']:
            raise Exception

        arg['coup'] = re.sub(r'coup(\d+)\)s',r'coup\g<1>)s%(vec\g<1>)s', arg['coup'])

        return call, arg
    
    def copy_template(self, model):
        """Additional actions needed for setup of Template
        """

        super(ProcessExporterFortranME, self).copy_template(model)
        
        # File created from Template (Different in some child class)
        filename = pjoin(self.dir_path,'Source','run_config.inc')
        self.write_run_config_file(writers.FortranWriter(filename))
        
        # The next file are model dependent (due to SLAH convention)
        self.model_name = model.get('name')
        # Add the symmetry.f 
        filename = pjoin(self.dir_path,'SubProcesses','symmetry.f')
        self.write_symmetry(writers.FortranWriter(filename))
        #
        filename = pjoin(self.dir_path,'SubProcesses','addmothers.f')
        self.write_addmothers(writers.FortranWriter(filename))
        # Copy the different python file in the Template
        self.copy_python_file()

        if model["running_elements"]:
            if not os.path.exists(pjoin(MG5DIR, 'Template',"Running")):
                raise Exception("Library for the running have not been installed. To install them please run \"install RunningCoupling\"")
            misc.copytree(pjoin(MG5DIR, 'Template',"Running"), 
                            pjoin(self.dir_path,'Source','RUNNING'))
        
        

    


    #===========================================================================
    # generate_subprocess_directory 
    #===========================================================================        
    def copy_python_file(self):
        """copy the python file require for the Template"""

        # madevent interface
        cp(_file_path+'/interface/madevent_interface.py',
                            self.dir_path+'/bin/internal/madevent_interface.py')
        cp(_file_path+'/interface/extended_cmd.py',
                                  self.dir_path+'/bin/internal/extended_cmd.py')
        cp(_file_path+'/interface/common_run_interface.py',
                            self.dir_path+'/bin/internal/common_run_interface.py')
        cp(_file_path+'/various/misc.py', self.dir_path+'/bin/internal/misc.py')        
        cp(_file_path+'/iolibs/files.py', self.dir_path+'/bin/internal/files.py')
        cp(_file_path+'/iolibs/save_load_object.py', 
                              self.dir_path+'/bin/internal/save_load_object.py') 
        cp(_file_path+'/iolibs/file_writers.py', 
                              self.dir_path+'/bin/internal/file_writers.py')
        #model file                        
        cp(_file_path+'models/check_param_card.py', 
                              self.dir_path+'/bin/internal/check_param_card.py')   
        
        #copy all the file present in madevent directory
        for name in os.listdir(pjoin(_file_path, 'madevent')):
            if name not in ['__init__.py'] and name.endswith('.py'):
                cp(_file_path+'/madevent/'+name, self.dir_path+'/bin/internal/')
        
        #madevent file
        cp(_file_path+'/__init__.py', self.dir_path+'/bin/internal/__init__.py')
        cp(_file_path+'/various/lhe_parser.py', 
                                self.dir_path+'/bin/internal/lhe_parser.py')
        # needed to pick the beamstrahlung-aware Pythia8 main when the event
        # file carries the beamstrahlung fractions
        cp(_file_path+'/various/py8_bstrahl.py',
                                self.dir_path+'/bin/internal/py8_bstrahl.py')                        
        cp(_file_path+'/various/banner.py', 
                                   self.dir_path+'/bin/internal/banner.py')
        cp(_file_path+'/various/histograms.py', 
                                   self.dir_path+'/bin/internal/histograms.py')
        cp(_file_path+'/various/plot_djrs.py', 
                                   self.dir_path+'/bin/internal/plot_djrs.py')
        cp(_file_path+'/various/systematics.py', self.dir_path+'/bin/internal/systematics.py')        

        cp(_file_path+'/various/cluster.py',
                                       self.dir_path+'/bin/internal/cluster.py')
        # citation tracking (module + bibliography database)
        cp(_file_path+'/various/citation.py',
                                      self.dir_path+'/bin/internal/citation.py')
        cp(_file_path+'/various/citations.bib',
                                     self.dir_path+'/bin/internal/citations.bib')
        cp(_file_path+'/madevent/combine_runs.py',
                                       self.dir_path+'/bin/internal/combine_runs.py')
        # logging configuration
        cp(_file_path+'/interface/.mg5_logging.conf', 
                                 self.dir_path+'/bin/internal/me5_logging.conf') 
        cp(_file_path+'/interface/coloring_logging.py', 
                                 self.dir_path+'/bin/internal/coloring_logging.py')
        # shower card and FO_analyse_card. 
        #  Although not needed, it is imported by banner.py
        cp(_file_path+'/various/shower_card.py', 
                                 self.dir_path+'/bin/internal/shower_card.py') 
        cp(_file_path+'/various/FO_analyse_card.py', 
                                 self.dir_path+'/bin/internal/FO_analyse_card.py') 
 
 
    def convert_model(self, model, wanted_lorentz = [], 
                            wanted_couplings = [], **opts):
         
        super(ProcessExporterFortranME,self).convert_model(model, 
                                               wanted_lorentz, wanted_couplings, **opts)
         
        IGNORE_PATTERNS = ('*.pyc','*.dat','*.py~')
        try:
            shutil.rmtree(pjoin(self.dir_path,'bin','internal','ufomodel'))
        except OSError as error:
            pass
        model_path = model.get('modelpath')
        # This is not safe if there is a '##' or '-' in the path.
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
                
    #===========================================================================
    # export model files
    #=========================================================================== 
    def export_model_files(self, model_path):
        """export the model dependent files"""

        super(ProcessExporterFortranME,self).export_model_files(model_path)
        
        # Add the routine update_as_param in v4 model 
        # This is a function created in the UFO 
        text="""
        subroutine update_as_param()
          call setpara('param_card.dat',.false.)
          return
        end
        """
        ff = open(pjoin(self.dir_path, 'Source', 'MODEL', 'couplings.f'),'a')
        ff.write(text)
        ff.close()
                
        # Add the symmetry.f 
        filename = pjoin(self.dir_path,'SubProcesses','symmetry.f')
        self.write_symmetry(writers.FortranWriter(filename), v5=False)
        
        # Modify setrun.f
        text = open(pjoin(self.dir_path,'Source','setrun.f')).read()
        text = text.replace('call setpara(param_card_name)', 'call setpara(param_card_name, .true.)')
        fsock = open(pjoin(self.dir_path,'Source','setrun.f'), 'w')
        fsock.write(text)
        fsock.close()
        
        self.make_model_symbolic_link()

    #===========================================================================
    # generate_subprocess_directory 
    #===========================================================================
    def generate_subprocess_directory(self, matrix_element,
                                         fortran_model,
                                         me_number, **opt):
        """Generate the Pxxxxx directory for a subprocess in MG4 madevent,
        including the necessary matrix.f and various helper files"""

        cwd = os.getcwd()
        path = pjoin(self.dir_path, 'SubProcesses')


        if not self.model:
            self.model = matrix_element.get('processes')[0].get('model')

        #os.chdir(path)
        # Create the directory PN_xx_xxxxx in the specified path
        subprocdir = "P%s" % matrix_element.get('processes')[0].shell_string()
        try:
            os.mkdir(pjoin(path,subprocdir))
        except os.error as error:
            logger.warning(error.strerror + " " + subprocdir)

        #try:
        #    os.chdir(subprocdir)
        #except os.error:
        #    logger.error('Could not cd to directory %s' % subprocdir)
        #    return 0

        logger.info('Creating files in directory %s' % subprocdir)
        Ppath = pjoin(path, subprocdir)
        
        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nonia = matrix_element.get_nonia()

        # Add the driver.f 
        ncomb = matrix_element.get_helicity_combinations()
        filename = pjoin(Ppath,'driver.f')
        self.write_driver(writers.FortranWriter(filename),ncomb,n_grouped_proc=1,
                          v5=self.opt['v5_model'])


        # Create the matrix.f file, auto_dsig.f file and all inc files
        if 'hel_recycling' in self.opt and self.opt['hel_recycling']:
            filename = pjoin(Ppath, 'matrix_orig.f')
        else:
            filename = pjoin(Ppath, 'matrix.f')
        calls, ncolor = \
               self.write_matrix_element_v4(writers.FortranWriter(filename),
                      matrix_element, fortran_model, subproc_number = me_number)

        filename = pjoin(Ppath, 'auto_dsig.f')
        self.write_auto_dsig_file(writers.FortranWriter(filename),
                             matrix_element)

        filename = pjoin(Ppath, 'configs.inc')
        mapconfigs, (s_and_t_channels, nqcd_list) = self.write_configs_file(\
            writers.FortranWriter(filename),
            matrix_element)

        filename = pjoin(Ppath, 'config_nqcd.inc')
        self.write_config_nqcd_file(writers.FortranWriter(filename),
                               nqcd_list)

        filename = pjoin(Ppath, 'config_subproc_map.inc')
        self.write_config_subproc_map_file(writers.FortranWriter(filename),
                                           s_and_t_channels)

        filename = pjoin(Ppath, 'coloramps.inc')
        self.write_coloramps_file(writers.FortranWriter(filename),
                             mapconfigs,
                             matrix_element)

        filename = pjoin(Ppath, 'decayBW.inc')
        self.write_decayBW_file(writers.FortranWriter(filename),
                           s_and_t_channels,nexternal,nonia)

        filename = pjoin(Ppath, 'dname.mg')
        self.write_dname_file(writers.FileWriter(filename),
                         "P"+matrix_element.get('processes')[0].shell_string())

        filename = pjoin(Ppath, 'iproc.dat')
        self.write_iproc_file(writers.FortranWriter(filename),
                         me_number)

        filename = pjoin(Ppath, 'leshouche.inc')
        self.write_leshouche_file(writers.FortranWriter(filename),
                             matrix_element)

        filename = pjoin(Ppath, 'colorflow.inc')
        self.write_colorflow_file(writers.FortranWriter(filename),
                             matrix_element)

        filename = pjoin(Ppath, 'maxamps.inc')
        nb_flavor_per_proc = matrix_element.get_nb_flavors()
        # Compute actual MAXPROC: for merged processes each flavor combination
        # generates a separate IDUP row, so MAXPROC must cover all of them.
        nb_idup_rows = 0
        for proc in matrix_element.get_flavor_row_processes():
            legs = proc.get_legs_with_decays()
            ids = [l.get('id') for l in legs]
            if self.model and 'merged_particles' in self.model and \
                    any(abs(id) in self.model['merged_particles'] for id in ids):
                nb_idup_rows += len(list(sum(
                    matrix_element.get_external_flavors_with_iden(), [])))
            else:
                nb_idup_rows += 1
        self.write_maxamps_file(writers.FortranWriter(filename),
                           len(matrix_element.get('diagrams')),
                           ncolor,
                           nb_flavor_per_proc,
                           max(1, nb_idup_rows),
                           1)

        filename = pjoin(Ppath, 'mg.sym')
        self.write_mg_sym_file(writers.FortranWriter(filename),
                          matrix_element)

        filename = pjoin(Ppath, 'ncombs.inc')
        self.write_ncombs_file(writers.FortranWriter(filename),
                          nexternal)

        filename = pjoin(Ppath, 'nexternal.inc')
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = pjoin(Ppath, 'ngraphs.inc')
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           len(mapconfigs))


        filename = pjoin(Ppath, 'pmass.inc')
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = pjoin(Ppath, 'props.inc')
        self.write_props_file(writers.FortranWriter(filename),
                         matrix_element,
                         s_and_t_channels)

        # Find config symmetries and permutations
        symmetry, perms, ident_perms = \
                  diagram_symmetry.find_symmetry(matrix_element,
                                                 check_flavor_rows=True)

        filename = pjoin(Ppath, 'symswap.inc')
        self.write_symswap_file(writers.FortranWriter(filename),
                                ident_perms)

        filename = pjoin(Ppath, 'symfact_orig.dat')
        self.write_symfact_file(open(filename, 'w'), symmetry)

        # Generate diagrams
        if not 'noeps' in self.opt['output_options'] or self.opt['output_options']['noeps'] != 'True':
            filename = pjoin(Ppath, "matrix.ps")
            plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                                 get('diagrams'),
                                              filename,
                                              model=matrix_element.get('processes')[0].\
                                                 get('model'),
                                              amplitude=True)
            logger.info("Generating Feynman diagrams for " + \
                         matrix_element.get('processes')[0].nice_string())
            plot.draw()

        directory, library = self.helas_suffixes(matrix_element)
        self.record_gauge_of_dir(matrix_element, Ppath)
        if directory:
            # the HELAS library of its gauge (helas_suffixes)
            with open(pjoin(Ppath, '..', 'makefile')) as f:
                content = f.readlines()
            with open(pjoin(Ppath, 'makefile'), 'w') as f:
                for line in content:
                    f.write(line.replace('dhelas', 'dhelas' + library).replace(
                                         'DHELAS', 'DHELAS' + directory))
                    if 'make_opts' in line:
                        f.write('MATRIX_FLAG += -I../../Source/DHELAS%s\n' % directory)
            self.link_files_in_SubProcess(Ppath, False)
        else:
            self.link_files_in_SubProcess(Ppath)

        #import nexternal/leshouche in Source
        ln(pjoin(Ppath,'nexternal.inc'), pjoin(self.dir_path,'Source'), log=False)
        ln(pjoin(Ppath,'leshouche.inc'),  pjoin(self.dir_path,'Source'), log=False)
        ln(pjoin(Ppath,'maxamps.inc'),  pjoin(self.dir_path,'Source'), log=False)
        # Return to SubProcesses dir
        #os.chdir(os.path.pardir)

        # Add subprocess to subproc.mg
        filename = pjoin(path, 'subproc.mg')
        files.append_to_file(filename,
                             self.write_subproc,
                             subprocdir)

        # Return to original dir
        #os.chdir(cwd)

        # Generate info page
        gen_infohtml.make_info_html(self.dir_path)


        if not calls:
            calls = 0
        return calls

    link_Sub_files = ['addmothers.f',
                     'cluster.f',
                     'cluster.inc',
                     'coupl.inc',
                     'cuts.f',
                     'cuts.inc',
                     'genps.f',
                     'genps.inc',
                     'idenparts.f',
                     'initcluster.f',
                     'makefile',
                     'message.inc',
                     'myamp.f',
                     'reweight.f',
                     'run.inc',
                     'maxconfigs.inc',
                     'maxparticles.inc',
                     'run_config.inc',
                     'lhe_event_infos.inc',
                     'setcuts.f',
                     'setscales.f',
                     'sudakov.inc',
                     'symmetry.f',
                     'unwgt.f',
                     'dummy_fct.f',
                     'ldme.inc'
                     ]

    def link_files_in_SubProcess(self, Ppath, create_makefile = True):
        """ Create the necessary links in the P* directory path Ppath"""
        
        #import genps.inc and maxconfigs.inc into Subprocesses
        ln(self.dir_path + '/Source/genps.inc', 
                                     self.dir_path + '/SubProcesses', log=False)
        ln(self.dir_path + '/Source/maxconfigs.inc',
                                     self.dir_path + '/SubProcesses', log=False)

        linkfiles = self.link_Sub_files

        for file in linkfiles:
            if 'makefile' in file and not create_makefile:
                continue
            ln('../' + file , cwd=Ppath)    


    def finalize(self, matrix_elements, history, mg5options, flaglist, second_exporter=None):
        """Finalize ME v4 directory by creating jpeg diagrams, html
        pages,proc_card_mg5.dat and madevent.tar.gz."""

        if second_exporter:
            self.has_second_exporter = second_exporter

        if 'nojpeg' in flaglist:
            makejpg = False
        else:
            makejpg = True
        if 'online' in flaglist:
            online = True
        else:
            online = False
            
        compiler =  {'fortran': mg5options['fortran_compiler'],
                     'cpp': mg5options['cpp_compiler'],
                     'f2py': mg5options['f2py_compiler']}

        # indicate that the output type is not grouped
        if  not isinstance(self, ProcessExporterFortranMEGroup):
            self.proc_characteristic['grouped_matrix'] = False
        self.proc_characteristic['nlo_mixed_expansion'] = mg5options['nlo_mixed_expansion']
        
        self.proc_characteristic['complex_mass_scheme'] = mg5options['complex_mass_scheme']
        self.proc_characteristic['gauge'] = mg5options['gauge']
        self.proc_characteristic['gauge_of_dirs'] = list(
                                            getattr(self, 'gauge_of_dirs', []))

        # set limitation linked to the model
    
        
        # indicate the PDG of all initial particle
        try:
            pdgs1 = [p.get_initial_pdg(1) for me in matrix_elements for m in me.get('matrix_elements') for p in m.get('processes') if p.get_initial_pdg(1)]
            pdgs2 = [p.get_initial_pdg(2) for me in matrix_elements for m in me.get('matrix_elements') for p in m.get('processes') if p.get_initial_pdg(2)]
        except AttributeError:
            pdgs1 = [p.get_initial_pdg(1) for m in matrix_elements.get('matrix_elements') for p in m.get('processes') if p.get_initial_pdg(1)]
            pdgs2 = [p.get_initial_pdg(2) for m in matrix_elements.get('matrix_elements') for p in m.get('processes') if p.get_initial_pdg(2)]
        self.proc_characteristic['pdg_initial1'] = pdgs1
        self.proc_characteristic['pdg_initial2'] = pdgs2
        
        
        modelname = self.opt['model']
        if modelname == 'mssm' or modelname.startswith('mssm-'):
            param_card = pjoin(self.dir_path, 'Cards','param_card.dat')
            mg5_param = pjoin(self.dir_path, 'Source', 'MODEL', 'MG5_param.dat')
            check_param_card.convert_to_mg5card(param_card, mg5_param)
            check_param_card.check_valid_param_card(mg5_param)

        # Add the combine_events.f modify param_card path/number of @X
        filename = pjoin(self.dir_path,'Source','combine_events.f')
        try:
            nb_proc =[p.get('id') for me in matrix_elements for m in me.get('matrix_elements') for p in m.get('processes')]
        except AttributeError:
            nb_proc =[p.get('id') for m in matrix_elements.get('matrix_elements') for p in m.get('processes')]
        nb_proc = len(set(nb_proc))
        self.write_combine_events(writers.FortranWriter(filename), nb_proc) # already formatted
        # Write maxconfigs.inc based on max of ME's/subprocess groups
        filename = pjoin(self.dir_path,'Source','maxconfigs.inc')
        self.write_maxconfigs_file(writers.FortranWriter(filename),
                                   matrix_elements)
        
        # Write maxparticles.inc based on max of ME's/subprocess groups
        filename = pjoin(self.dir_path,'Source','maxparticles.inc')
        self.write_maxparticles_file(writers.FortranWriter(filename),
                                     matrix_elements)
        
        # Touch "done" file
        os.system('touch %s/done' % pjoin(self.dir_path,'SubProcesses'))

        # Check for compiler
        self.set_compiler(compiler)
        self.set_cpp_compiler(compiler['cpp'])
        

        old_pos = os.getcwd()
        subpath = pjoin(self.dir_path, 'SubProcesses')

        P_dir_list = [proc for proc in os.listdir(subpath) 
                      if os.path.isdir(pjoin(subpath,proc)) and proc[0] == 'P']

        devnull = os.open(os.devnull, os.O_RDWR)
        # Convert the poscript in jpg files (if authorize)
        if makejpg:
            try:
                os.remove(pjoin(self.dir_path,'HTML','card.jpg'))
            except Exception as error:
                pass
            
            if misc.which('gs'):
                logger.info("Generate jpeg diagrams")
                for Pdir in P_dir_list:
                    misc.call([pjoin(self.dir_path, 'bin', 'internal', 'gen_jpeg-pl')],
                                stdout = devnull, cwd=pjoin(subpath, Pdir))

        logger.info("Generate web pages")
        # Create the WebPage using perl script

        misc.call([pjoin(self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')], \
                                      stdout = devnull,cwd=pjoin(self.dir_path))

        #os.chdir(os.path.pardir)

        obj = gen_infohtml.make_info_html(self.dir_path)
              
        if online:
            nb_channel = obj.rep_rule['nb_gen_diag']
            open(pjoin(self.dir_path, 'Online'),'w').write(str(nb_channel))
        #add the information to proc_charac
        self.proc_characteristic['nb_channel'] = obj.rep_rule['nb_gen_diag']
        
        # Write command history as proc_card_mg5
        if os.path.isdir(pjoin(self.dir_path,'Cards')):
            output_file = pjoin(self.dir_path,'Cards', 'proc_card_mg5.dat')
            history.write(output_file)

        misc.call([pjoin(self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')],
                        stdout = devnull)

        #crate the proc_characteristic file 
        self.create_proc_charac(matrix_elements, history)

        # create the run_card
        ProcessExporterFortran.finalize(self, matrix_elements, history, mg5options, flaglist)

        # Run "make" to generate madevent.tar.gz file
        if os.path.exists(pjoin(self.dir_path,'SubProcesses', 'subproc.mg')):
            if os.path.exists(pjoin(self.dir_path,'madevent.tar.gz')):
                os.remove(pjoin(self.dir_path,'madevent.tar.gz'))
            misc.call([os.path.join(self.dir_path, 'bin', 'internal', 'make_madevent_tar')],
                        stdout = devnull, cwd=self.dir_path)

        misc.call([pjoin(self.dir_path, 'bin', 'internal', 'gen_cardhtml-pl')],
                        stdout = devnull, cwd=self.dir_path)


        if second_exporter:
            second_exporter.finalize(matrix_elements, history, mg5options, flaglist)



        #return to the initial dir
        #os.chdir(old_pos)               

    #===========================================================================

    # write_matrix_element_v4
    #===========================================================================
    def write_matrix_element_v4(self, writer, matrix_element, fortran_model,
                           proc_id = "", config_map = [], subproc_number = "",
                           xgrow_map = None):
        """Export a matrix element to a matrix.f file in MG4 madevent format"""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        if writer: 
            if not isinstance(writer, writers.FortranWriter):
                raise writers.FortranWriter.FortranWriterError(\
                "writer not FortranWriter")
            # Set lowercase/uppercase Fortran code
            writers.FortranWriter.downcase = False

        # check if MLM/.../ is supported for this matrix-element and update associate flag
        if self.model and 'MLM' in self.model["limitations"]:
            if 'MLM' not in self.proc_characteristic["limitations"]:
                used_couplings = matrix_element.get_used_couplings(output="set") 
                for vertex in self.model.get('interactions'):
                    particles = [p for p in vertex.get('particles')]
                    if 21 in [p.get('pdg_code') for p in particles]:
                        colors = [par.get('color') for par in particles]
                        if 1 in colors:
                            continue
                        elif 'QCD' not in vertex.get('orders'):
                            for bad_coup in vertex.get('couplings').values():
                                if bad_coup in used_couplings:
                                    self.proc_characteristic["limitations"].append('MLM')
                                    break

        # The proc prefix is not used for MadEvent output so it can safely be set
        # to an empty string.
        replace_dict = {'proc_prefix':'',
                        'set_amp2_line': 'ANS=ANS*AMP2(MAPCONFIG(ICONFIG))/XTOT',
                        'flavor_mask_decl':'',
                        'flavor_mask_setup':''}

        # Crossing colour selection: an ME that serves as a base for a crossed
        # dependent publishes its per-flow JAMP2 (in its own flow order) so the
        # dependent can reselect colour natively instead of relabelling the base's
        # own selection -- which was masked with the BASE's ICOLAMP row and can
        # name a flow the dependent's own SELECT_COLOR would never pick. Both
        # crossing paths need it: the cross-group dependent (Track B,
        # _dsig_crossgroup_fills) and the within-group router (Track A,
        # write_matrix_router_file), each calling XG_SELCOL with its OWN IPROC.
        # Emitted only for those bases -- every other madevent ME keeps both holes
        # empty and is byte-identical.
        if (id(matrix_element) in getattr(self, '_crossgroup_base_mes', set())
                or id(matrix_element) in getattr(self, '_router_base_mes', set())):
            replace_dict['xg_jamp2_decl'] = (
                "C     Crossing base: publish this ME's per-flow JAMP2 so a\n"
                'C     crossed dependent can reselect colour in its own flow\n'
                'C     space.\n'
                '      DOUBLE PRECISION XG_JAMP2(0:MAXFLOW,VECSIZE_MEMMAX)\n'
                '      COMMON/TO_XG_JAMP2/XG_JAMP2')
            replace_dict['xg_jamp2_pub'] = (
                '      DO I=0,INT(JAMP2(0))'
                '\n        XG_JAMP2(I,IVEC) = JAMP2(I)'
                '\n      ENDDO')
        else:
            replace_dict['xg_jamp2_decl'] = ''
            replace_dict['xg_jamp2_pub'] = ''

        # Crossing holes of matrix_madevent_group_v4.inc: the group SMATRIX
        # decodes the extended FLAV_IDX and evaluates the crossed process through
        # a runtime IC. Only that template carries the holes (the single-process
        # matrix_madevent_v4.inc does not), and a process whose definition pins a
        # specific s-channel has its crossings generated separately, so it stays
        # on the plain path. When off the fills reproduce the historical code.
        # So does an ME that serves no crossing: the routing (committed before
        # any matrix file is written) left its table at the identity row and
        # no router or cross-group dependent calls it with a crossed FLAV_IDX,
        # so the decode would only ever see CROSSUSE = 0.
        me_use_crossing = (
            self.opt.get('use_crossing', True)
            and self.matrix_file == 'matrix_madevent_group_v4.inc'
            and not any(self.breaks_crossing_symmetry(proc)
                        for proc in matrix_element.get('processes'))
            and (len(self.madevent_crossing_table(matrix_element)) > 1
                 or id(matrix_element) in getattr(
                     self, '_crossgroup_base_mes', set())
                 or id(matrix_element) in getattr(
                     self, '_router_base_mes', set())))
        self.fill_crossing_replace_dict_me(matrix_element, replace_dict,
                                           me_use_crossing, proc_id,
                                           xgrow_map=xgrow_map)

 
        mask_decl, mask_setup, n_flavors, active_flavor_mask = \
                self._get_flavor_mask_blocks(matrix_element)
        replace_dict['flavor_mask_decl'] = mask_decl
        replace_dict['flavor_mask_setup'] = mask_setup

        fortran_model.use_flavor_mask = (n_flavors > 0)
        fortran_model.me_n_flavors = n_flavors
        fortran_model.me_active_flavor_mask = active_flavor_mask
        # With crossing on, the external wavefunction NSF/NSV flag is multiplied
        # by IC(i) so a leg crossed between the initial and final state flips
        # (the crossed P/NHEL/IC are built by APPLY_CROSSING in SMATRIX).
        fortran_model.use_crossing_ic = me_use_crossing
        fortran_model.axial_gauge = helas_call_writers.axial_gauge_requested(
                                                                   self.opt)
        fortran_model.axial_gauge_refs = \
            helas_call_writers.get_output_axial_gauge_refs(matrix_element,
                                                           self.cmd_options)
        try:
            helas_calls = fortran_model.get_matrix_element_calls(matrix_element)
        finally:
            fortran_model.use_flavor_mask = False
            fortran_model.me_n_flavors = 0
            fortran_model.me_active_flavor_mask = None
            fortran_model.use_crossing_ic = False
            fortran_model.axial_gauge_refs = {}
        if fortran_model.width_tchannel_set_tozero and not ProcessExporterFortranME.done_warning_tchannel:
            logger.info("Some T-channel width have been set to zero [new since 2.8.0]\n if you want to keep this width please set \"zerowidth_tchannel\" to False", '$MG:BOLD')
            ProcessExporterFortranME.done_warning_tchannel = True

        replace_dict['helas_calls'] = "\n".join(helas_calls)

        if matrix_element.get_nonia()>0:
            # the HELAS calls run on the constituents of the bound states
            for old, new in [('P(0', 'P_ONIA(0'), ('NHEL(', 'NHEL_ONIA('),
                             ('IC(', 'IC_ONIA('), ('FLAVOR(', 'FLAVOR_ONIA(')]:
                replace_dict['helas_calls'] = replace_dict['helas_calls'].replace(old, new)
            ldme_perturbative = self.get_ldme_perturbative(matrix_element)
            ldme_product = self.get_ldme_product(matrix_element)
            replace_dict['ldme_perturbative'] = ldme_perturbative
            replace_dict['ldme_product'] = ldme_product


        #adding the support for the fake width (forbidding too small width)
        mass_width = matrix_element.get_all_mass_widths()
        mass_width = sorted(list(mass_width))
        width_list = set([e[1] for e in mass_width])
        
        replace_dict['fake_width_declaration'] = \
            ('  double precision fk_%s \n' * len(width_list)) % tuple(width_list)
        replace_dict['fake_width_declaration'] += \
            ('  save fk_%s \n' * len(width_list)) % tuple(width_list)
        fk_w_defs = []
        one_def = ' IF(%(w)s.ne.0d0) then \nfk_%(w)s = SIGN(MAX(ABS(%(w)s), ABS(%(m)s*small_width_treatment)), %(w)s) \n else \n fk_%(w)s = 0d0\n endif\n'     
        for m, w in mass_width:
            if w.lower() == 'zero':
                if ' fk_zero = 0d0' not in fk_w_defs: 
                    fk_w_defs.append(' fk_zero = 0d0')
                continue    
            fk_w_defs.append(one_def %{'m':m, 'w':w})
        replace_dict['fake_width_definitions'] = '\n'.join(fk_w_defs)

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines

        # Set proc_id
        replace_dict['proc_id'] = proc_id
        nexternal, ninitial = matrix_element.get_nexternal_ninitial()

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
        den_factor_line = self.get_den_factor_line(matrix_element)
        replace_dict['den_factor_line'] = den_factor_line

        # Extract ngraphs
        ngraphs = matrix_element.get_number_of_amplitudes()
        # NGRAPHS only dimensions AMP, and AMP is recycled
        slots = self.get_amplitude_slot_map(matrix_element)
        replace_dict['ngraphs'] = \
            matrix_element.get_amplitude_slots()[1] if slots else ngraphs

        # Extract ndiags
        ndiags = len(matrix_element.get('diagrams'))
        replace_dict['ndiags'] = ndiags

        # Set define_iconfigs_lines
        replace_dict['define_iconfigs_lines'] = \
             """INTEGER MAPCONFIG(0:LMAXCONFIGS), ICONFIG
             COMMON/TO_MCONFIGS/MAPCONFIG, ICONFIG"""

        # if proc_id:
        #     # Set lines for subprocess group version
        #     # Set define_iconfigs_lines
        #     replace_dict['define_iconfigs_lines'] += \
        #          """\nINTEGER SUBDIAG(MAXSPROC),IB(2)
        #          COMMON/TO_SUB_DIAG/SUBDIAG,IB"""    
        #     # Set set_amp2_line
        #     replace_dict['set_amp2_line'] = "ANS=ANS*AMP2(SUBDIAG(%s))/XTOT" % \
        #                                     proc_id
        # else:
        #     # Standard running
        #     # Set set_amp2_line
        #     replace_dict['set_amp2_line'] = "ANS=ANS*AMP2(MAPCONFIG(ICONFIG))/XTOT"

        # Extract nwavefuncs
        nwavefuncs = matrix_element.get_number_of_wavefunctions()
        replace_dict['nwavefuncs'] = nwavefuncs

        # Extract ncolor
        ncolor = max(1, len(matrix_element.get('color_basis')))
        replace_dict['ncolor'] = ncolor

        # Extract color data lines
        color_data_lines = self.get_color_data_lines(matrix_element)
        replace_dict['color_data_lines'] = "\n".join(color_data_lines) % {'proc_prefix': replace_dict['proc_prefix']}
        # A compressed color matrix is rebuilt at run time, into the common
        # block the matrix element reads it from.
        replace_dict['color_init_routine'] = "\n".join(
                self.get_color_init_routine(matrix_element,
                                            replace_dict['proc_prefix'],
                                            suffix=str(replace_dict['proc_id'])))


        # Set the size of Wavefunction
        if not self.model or any([p.get('spin') in [4,5] for p in self.model.get('particles') if p]):
            replace_dict['wavefunctionsize'] = 18
        else:
            replace_dict['wavefunctionsize'] = 6
            me_model = matrix_element.get('processes')[0].get('model')
            if getattr(me_model, '_curr_gauge', None) == 'FD':
                replace_dict['wavefunctionsize'] = 7
            if aloha.dual_mode:
                replace_dict['wavefunctionsize'] = 8

        # Extract amp2 lines
        amp2_lines = self.get_amp2_lines(matrix_element, config_map, replace_dict)
        replace_dict['amp2_lines'] = '\n'.join(amp2_lines)

        # The JAMP definition depends on the splitting order
        split_orders=matrix_element.get('processes')[0].get('split_orders')
        if len(split_orders)>0:
            squared_orders, amp_orders = matrix_element.get_split_orders_mapping()
            replace_dict['chosen_so_configs']=self.set_chosen_SO_index(
                              matrix_element.get('processes')[0],squared_orders)
            replace_dict['select_configs_if'] = '          IF (CHOSEN_SO_CONFIGS(SQSOINDEX%(proc_id)s(M,N))) THEN' % replace_dict
            replace_dict['select_configs_endif'] = ' endif'
        else:
            # Consider the output of a dummy order 'ALL_ORDERS' for which we
            # set all amplitude order to weight 1 and only one squared order
            # contribution which is of course ALL_ORDERS=2.
            squared_orders = [(2,),]
            amp_orders = [((1,),tuple(range(1,ngraphs+1)))]
            replace_dict['chosen_so_configs'] = '.TRUE.'
            # additionally set the function to NOT be called
            replace_dict['select_configs_if'] = ''
            replace_dict['select_configs_endif'] = ''
            
        replace_dict['nAmpSplitOrders']=len(amp_orders)
        replace_dict['nSqAmpSplitOrders']=len(squared_orders)
        replace_dict['split_order_str_list']=str(split_orders)
        replace_dict['nSplitOrders']=max(len(split_orders),1)
        amp_so = self.get_split_orders_lines(
                [amp_order[0] for amp_order in amp_orders],'AMPSPLITORDERS')
        sqamp_so = self.get_split_orders_lines(squared_orders,'SQSPLITORDERS')
        replace_dict['ampsplitorders']='\n'.join(amp_so)
        replace_dict['sqsplitorders']='\n'.join(sqamp_so)
        

        # Extract JAMP lines
        # If no split_orders then artificiall add one entry called 'ALL_ORDERS'
        self.jamp_recipes = None
        jamp_lines, nb_temp = self.get_JAMP_lines_split_order(\
                             matrix_element,amp_orders,split_order_names=
                        split_orders if len(split_orders)>0 else ['ALL_ORDERS'],
                        orbit=self.jamp_orbit_allowed(matrix_element),
                        AMP_format_addon="%%COMP(2**NPWAVE-1)" if aloha.dual_mode else "")
        replace_dict['jamp_lines'] = '\n'.join(jamp_lines)
        replace_dict['nb_temp_jamp'] = nb_temp
        recipes = getattr(self, 'jamp_recipes', None)
        replace_dict['jamp_decl'] = '\n'.join(
                                self.get_jamp_decl_lines(recipes, ''))
        replace_dict['jamp_tmp_decl'] = '' if recipes else \
                            "    COMPLEX*16 TMP_JAMP(%i)" % nb_temp

        # The color sum can run on the (n-2)! DDM basis while the color flow
        # probabilities keep using the (n-1)! trace one
        ncolor = self.set_color_flow_lines(matrix_element, replace_dict, ncolor)

        # POL(B) is the polarisation of beam B. In a grouped output, a mirror
        # process (IMIRROR=2, IM=2) evaluates leg 1 on the parton of beam 2
        # and leg 2 on the one of beam 1, so leg JJ takes POL(JB), JB the beam
        # it comes from. A non-grouped output has no mirror process.
        if isinstance(self, ProcessExporterFortranMEGroup):
            beam_of_leg = """
               JB = %(leg)s
               IF (IM.EQ.2) JB = 3-%(leg)s"""
            pol = 'JB'
        else:
            beam_of_leg = ''
            pol = '%(leg)s'
        if self.beam_polarization == [True, True]:
            leg = 'JJ'
            replace_dict['beam_polarization'] = ("""
                         DO JJ=1,nincoming"""+ beam_of_leg + """
c NB_SPIN_STATE_IN/2 avoids a double counting
c of an explicit polarisation in the process
               IF(POL(%(pol)s).NE.1d0.AND.NHEL(%(leg)s,I).EQ.INT(SIGN(1d0,POL(%(pol)s)))) THEN
                 T=T*ABS(POL(%(pol)s))*NB_SPIN_STATE_IN(%(leg)s)/2d0
               ELSE IF(POL(%(pol)s).NE.1d0)THEN
                 T=T*(2d0-ABS(POL(%(pol)s)))*NB_SPIN_STATE_IN(%(leg)s)/2d0
               ENDIF
             ENDDO
            """) % {'leg': leg, 'pol': pol % {'leg': leg}}
        else:
            replace_dict['beam_polarization'] = ""
            for i in [0,1]:
                if self.beam_polarization[i]:
                    leg = '%i' % (i+1)
                    replace_dict['beam_polarization'] = ("""
                                   ! handling only one beam polarization here. Second beam can be handle via the pdf."""
                                   + beam_of_leg + """
c NB_SPIN_STATE_IN/2 avoids a double counting
c of an explicit polarisation in the process
                                   IF(POL(%(pol)s).NE.1d0.AND.NHEL(%(leg)s,I).EQ.INT(SIGN(1d0,POL(%(pol)s)))) THEN
                 T=T*ABS(POL(%(pol)s))*NB_SPIN_STATE_IN(%(leg)s)/2d0
               ELSE IF(POL(%(pol)s).NE.1d0)THEN
                 T=T*(2d0-ABS(POL(%(pol)s)))*NB_SPIN_STATE_IN(%(leg)s)/2d0
               ENDIF """) % {'leg': leg, 'pol': pol % {'leg': leg}}

        if matrix_element.get_nonia() > 0:
            tmpl = self.matrix_file.replace('.inc', '_onia_pwave.inc'
                              if matrix_element.get_npwave() else '_onia.inc')
        else:
            tmpl = self.matrix_file

        # C-parity partner row of every helicity config (generated data --
        # see the note at the other write_matrix_element_v4).
        replace_dict['flip_data'] = \
            self._helstate_data(matrix_element)['flip_data']
        replace_dict['template_file'] = pjoin(_file_path, \
                          'iolibs/template_files/%s' % tmpl)
        replace_dict['template_file2'] = pjoin(_file_path, \
                          'iolibs/template_files/split_orders_helping_functions.inc')      
        
        s1,s2 = matrix_element.get_spin_state_initial()
        replace_dict['nb_spin_state1'] = s1
        replace_dict['nb_spin_state2'] = s2


        # handling of the flavor:
        all_flav = matrix_element.get_external_flavors_with_iden()
        replace_dict['max_flavor'] = len(all_flav)
        replace_dict['get_flavor_matrix'] = ''

        # The Python flavor tuples store raw PDG codes (needed for check_flavor),
        # but the Fortran FLV_COUPLING % PARTNER array is indexed by 1-based
        # position within the merged particle group.  Build a mapping so that
        # each PDG code is converted to its group position before being written
        # into the DATA statement.
        model = matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = self._build_flavor_group_lookup(model)

        for i, flav in enumerate(all_flav):
            flav_positions = [str(self._map_flavor_to_group_pos(
                              f, pdg_to_group_pos, max_group_size))
                              for f in flav[0]]
            replace_dict['get_flavor_matrix'] += ' DATA (FLAVOR(i,  %d),i=  1, NEXTERNAL) /%s/\n' % (i+1, ', '.join(flav_positions))

        # In addition to the IFLAV-indexed FLAVOR table above (one row per
        # coupling-equivalence group), emit a second table indexed by the
        # global IPSEL (leshouche row).  BROKEN_SYM needs row-level flavor
        # information to distinguish same-flavor vs different-flavor decay
        # configurations within a single coupling group — without this, the
        # identical-particle factor is never cancelled when it should be.
        all_flav_flat = [flav_tuple for group in all_flav for flav_tuple in group]
        replace_dict['max_flavor_row'] = len(all_flav_flat)
        replace_dict['get_flavor_row_matrix'] = ''
        for i, flav_tuple in enumerate(all_flav_flat):
            flav_positions = [str(self._map_flavor_to_group_pos(
                              f, pdg_to_group_pos, max_group_size))
                              for f in flav_tuple]
            replace_dict['get_flavor_row_matrix'] += ' DATA (FLAVOR_ROW(i,  %d),i=  1, NEXTERNAL) /%s/\n' % (i+1, ', '.join(flav_positions))
        if matrix_element.get_nonia():
            self._set_onia_flavor_tables(matrix_element, replace_dict)
        
        # information for computing the correct symmetry factor for each flavor
        process = matrix_element.get('processes')[0]
        sym_data = self._get_broken_symmetry_data(process, ninitial)
        self._fill_broken_sym_replace_dict(replace_dict, sym_data)
        replace_dict['broken_sym_function'] = \
            self._make_broken_sym_fortran_function(
                'BROKEN_SYM' + str(proc_id), sym_data)



        if writer:
            file = open(replace_dict['template_file']).read()
            file = misc.apply_template(file, replace_dict)
            # Add the split orders helper functions.
            file = file + '\n' + misc.apply_template(
                open(replace_dict['template_file2']).read(), replace_dict)
            # Write the file
            writer.writelines(file)
            return len([call for call in helas_calls if call.find('#') != 0]), ncolor
        else:
            replace_dict['return_value'] = (len([call for call in helas_calls if call.find('#') != 0]), ncolor)
            return replace_dict
        
    #===========================================================================
    # _crossgroup_base_files
    #===========================================================================
    def _crossgroup_base_files(self, base_proc_id):
        """Base-group matrix-element source files a cross-group dependent symlinks
        into its own P directory so the makefile compiles the shared crossing-
        aware SMATRIX there too. Correctness-first: the source is reused (symlink)
        but each directory still compiles its own object; sharing the compiled .o
        is a later build step. With helicity recycling the base keeps
        matrix<b>_orig.f plus the template for the run-time optimised copy,
        otherwise a single matrix<b>.f."""
        if self.opt.get('hel_recycling'):
            return ['matrix%d_orig.f' % base_proc_id,
                    'template_matrix%d.f' % base_proc_id]
        return ['matrix%d.f' % base_proc_id]

    def write_crossgroup_mk(self, base_dir, base_proc_id):
        """Write crossgroup.mk in the current (dependent) P directory. Included by
        the shared makefile (`-include crossgroup.mk`), it makes the base group's
        matrix<b> object file be SYMLINKED from the base directory rather than
        recompiled from the symlinked source -- the whole point of the reuse. It is
        built in the base directory first (the specific rule overrides the
        makefile's %.o:%.f pattern; the recursive rule is the standalone ordering
        fallback -- the top-level parallel makefile also orders base before
        dependents).

        With helicity recycling BOTH matrix<b>_orig.o (the full matrix element) and
        matrix<b>_optim.o are shared: gen_ximprove bakes the base optim over the
        rows every member's own helicity survey found (see
        write_crossgroup_shared), so it covers every member. Without recycling the single matrix<b>.o is
        the full, shareable object."""
        objs = ['matrix%d.o' % base_proc_id]
        if self.opt.get('hel_recycling'):
            objs = ['matrix%d_orig.o' % base_proc_id,
                    'matrix%d_optim.o' % base_proc_id]
        lines = ['# Track B cross-group crossing: reuse the base group\'s compiled',
                 '# matrix element (%s) instead of recompiling the symlinked source.'
                 % base_dir]
        for o in objs:
            base_o = pjoin('..', base_dir, o)
            lines.append('%s: %s' % (o, base_o))
            lines.append('\tln -sf %s %s' % (base_o, o))
            lines.append('%s:' % base_o)
            lines.append('\t+$(MAKE) -C %s %s' % (pjoin('..', base_dir), o))
        if self.opt.get('amp_chunk_size', AMP_CHUNK_SIZE_DEFAULT) > 0:
            # ... and, when the base's HELAS call sequence was split out into
            # amplitude files of its own, those objects too. They are globbed
            # in the base directory at make time rather than listed here: the
            # optim ones do not exist until gen_ximprove has recycled the base,
            # which is well after this file is written. The pattern rules below
            # override the shared makefile's %.o: %.f (it is included last), and
            # the extra prerequisites get them built before either binary links.
            base = pjoin('..', base_dir)
            for kind in ('origamp', 'optimamp'):
                var = 'XG_%s' % kind.upper()
                lines.append('%s := $(notdir $(patsubst %%.f,%%.o,'
                             '$(wildcard %s/matrix%d_%s*.f)))'
                             % (var, base, base_proc_id, kind))
                lines.append('matrix%d_%s%%.o:' % (base_proc_id, kind))
                lines.append('\t+$(MAKE) -C %s $@' % base)
                lines.append('\tln -sf %s/$@ $@' % base)
            lines.append('MATRIX += $(XG_ORIGAMP) $(XG_OPTIMAMP)')
            lines.append('MATRIX_HEL += $(XG_ORIGAMP)')
            lines.append('madevent_forhel: $(XG_ORIGAMP)')
            lines.append('madevent: $(XG_ORIGAMP) $(XG_OPTIMAMP)')
        open('crossgroup.mk', 'w').write('\n'.join(lines) + '\n')

    def write_crossgroup_shared(self, subproc_path):
        """Write crossgroup_shared.dat in each directory holding a matrix
        element shared by a crossing: one line `<base_proc_id> [dirs...]` per
        such base, listing the P directories of the other groups that route
        through it (none for a within-group router, which calls the base in
        the base's own directory).

        gen_ximprove reads it. With helicity recycling, a shared base's
        matrix<b>_optim.f bakes its helicity rows and is entered with each
        crossing's momenta and NSF flags, so it must cover the rows of every
        caller: the base's own good rows, plus those the surveys of the listed
        directories found. Every crossing evaluates the same rows (the legs
        that changed side negated, APPLY_CROSSING_ROWS), so these mostly agree;
        each is still scanned at its own kinematics because the helicity zeros
        of a massive leg depend on the frame. It also turns the C-parity
        de-duplication off for that base, and gates AMP2/JAMP2 on |M|^2 != 0
        (rows dead for the caller)."""
        for base_dir, per_proc in self._crossgroup_shared.items():
            lines = ['%d%s' % (pid, ''.join(' ' + d for d in sorted(dirs)))
                     for pid, dirs in sorted(per_proc.items())]
            if lines:
                with open(pjoin(subproc_path, base_dir,
                                'crossgroup_shared.dat'), 'w') as f:
                    f.write('\n'.join(lines) + '\n')

    def write_crossgroup_parallel_makefile(self, subproc_path):
        """Write SubProcesses/makefile_madevent so every P directory builds with a
        single `make -f makefile_madevent -jN` (madevent binaries) or `... forhel`.
        Cross-group dependents (Track B) are ordered AFTER their base directory so
        the base's shared objects exist to be symlinked in; make's dependency graph
        then gives both the ordering and full parallelism. Each target just
        delegates to that directory's own makefile."""
        lines = [
            '# Generated (Track B): build every P directory in one parallel call:',
            '#     make -f makefile_madevent -j           # the madevent binaries',
            '#     make -f makefile_madevent -j forhel    # the madevent_forhel ones',
            '# Cross-group dependents are ordered after their base directory.',
            'PDIRS := $(shell cat subproc.mg 2>/dev/null | tr -d " \\t")',
            'MADEVENT := $(addsuffix /madevent,$(PDIRS))',
            'FORHEL := $(addsuffix /madevent_forhel,$(PDIRS))',
            '',
            '.PHONY: all forhel $(MADEVENT) $(FORHEL)',
            'all: $(MADEVENT)',
            'forhel: $(FORHEL)',
            '',
            '$(MADEVENT) $(FORHEL):',
            '\t+$(MAKE) -C $(@D) $(@F)',
            '',
            '# cross-group ordering (dependent directory waits for its base):',
        ]
        for dep, base in self._crossgroup_dirs:
            lines.append('%s/madevent: %s/madevent' % (dep, base))
            lines.append('%s/madevent_forhel: %s/madevent_forhel' % (dep, base))
        open(pjoin(subproc_path, 'makefile_madevent'), 'w').write(
            '\n'.join(lines) + '\n')

    #===========================================================================
    # _dsig_crossgroup_fills
    #===========================================================================
    def _crossgroup_configmap(self, dep_me, base_me, cross):
        """1-based map from a dependent diagram number to the base diagram number
        of the same topology under crossing-table row `cross` of the base. The
        dependent's genps samples its own config's poles, but the base SMATRIX
        enhances AMP2(channel), so channel must name the matching BASE diagram;
        otherwise the importance sampling is mis-paired (this only affects the
        variance, never the result -- summing the channels gives the full
        integral for any bijective pairing). Returns the identity if the
        diagrams cannot be cleanly matched -- with a warning, because that
        fallback is otherwise invisible: it is indistinguishable from the
        common and legitimate case of a crossing-covariant numbering, every
        matrix element still agrees to the last digit, and the only symptom is
        a cross section that integrates slowly and unstably behind an error
        estimate that no longer means anything. (The routing only picks rows
        whose map is clean, see partition_crossing_classes; the fallback is
        for a caller handing an arbitrary pair.)"""
        ngraphs = len(dep_me.get('diagrams'))
        cmap, why = self._crossing_configmap(
            dep_me, base_me, self.madevent_crossing_table(base_me)[cross].D)
        if cmap is not None:
            return cmap
        logger.warning(
            'crossing: could not match the diagrams of %s onto %s '
            '(crossing %d): %s. Falling back to the identity config map -- '
            'the cross section stays correct, but the multi-channel '
            'importance sampling of the routed subprocess is mis-paired and '
            'will integrate slowly, with an unreliable error estimate.',
            dep_me.get('processes')[0].shell_string(),
            base_me.get('processes')[0].shell_string(), cross, why)
        return list(range(1, ngraphs + 1))

    def _helicity_state_table(self, matrix_element, name):
        """(maxhel, lines): DATA for NAME(MAXHEL, NEXTERNAL), the helicity
        values of each leg in the canonical-code digit order (the lists
        GET_NHEL decodes with, see _helstate_data: allow_reverse=True, a
        polarization restriction included -- though a polarized process never
        crosses), and N<NAME>(NEXTERNAL) their counts."""
        states = [list(s) for s in matrix_element.get_helicity_per_particle()]
        maxhel = max(len(s) for s in states) if states else 1
        flat = [s[i] if i < len(s) else 0 for s in states
                for i in range(maxhel)]
        return maxhel, [
            '      INTEGER %s(%d,NEXTERNAL), N%s(NEXTERNAL)'
            % (name, maxhel, name),
            '      DATA %s /%s/' % (name, ','.join(str(v) for v in flat)),
            '      DATA N%s /%s/' % (name, ','.join(str(len(s))
                                                   for s in states))]

    def _crossed_helicity_relabel(self, base_proc_id, flav_expr, hel_var):
        """Fortran relabelling the base's selected helicity code `hel_var`
        into this (crossed) subprocess's canonical code: slot k takes the
        helicity VALUE of the base leg D(k) it is fed to (GET_CROSS_PINV),
        negated when that leg changed side (XSGNI) -- the crossed call
        evaluates the base row with those legs negated (APPLY_CROSSING_ROWS),
        and the NSF flip keeps the fed value physical -- looked up in this
        subprocess's own state order. Copying the digit instead flips every
        leg whose state order is reversed by the crossing (a fermion or W
        changing between particle and antiparticle). The base drew `hel_var`
        from its own CDF in base-row order (C-parity representative = lower
        base row), so a folded run has the helicity distribution of
        --use_crossing=False but, for the same seed, not necessarily the same
        helicity on each event. Needs XBST<b>/NXBST<b> (base states), XDST/NXDST
        (this subprocess's) and the XPINV/XSGNI/XDUMF/XBDIG/XHR/XHK/XHV/XHD/XHJ
        temporaries declared."""
        return '\n'.join([
            '        CALL CR%s_GET_CROSS_PINV(%s, XPINV, XSGNI, XDUMF)'
            % (base_proc_id, flav_expr),
            '        IF (%s.GE.1) THEN' % hel_var,
            '          XHR = %s - 1' % hel_var,
            '          DO XHK=NEXTERNAL,1,-1',
            '            XBDIG(XHK) = MOD(XHR, NXBST%s(XHK))' % base_proc_id,
            '            XHR = XHR / NXBST%s(XHK)' % base_proc_id,
            '          ENDDO',
            '          %s = 0' % hel_var,
            '          DO XHK=1,NEXTERNAL',
            '            XHV = XSGNI(XHK)*XBST%s(XBDIG(XPINV(XHK))+1,'
            ' XPINV(XHK))' % base_proc_id,
            '            XHD = 0',
            '            DO XHJ=1,NXDST(XHK)',
            '              IF (XDST(XHJ,XHK).EQ.XHV) XHD = XHJ-1',
            '            ENDDO',
            '            %s = %s * NXDST(XHK) + XHD' % (hel_var, hel_var),
            '          ENDDO',
            '          %s = %s + 1' % (hel_var, hel_var),
            '        ENDIF'])

    def _crossed_caller_denominator(self, matrix_element, proc_id):
        """Fortran of XG_DEN<proc_id>(IFLAV): the denominator the uncrossed
        SMATRIX of `matrix_element` would divide by for the current event --
        IDEN over its BROKEN_SYM of the event's flavor row IPSEL (the
        leshouche row its own DSIG selected), exactly as
        matrix_madevent_group_v4.inc does -- for a subprocess whose matrix
        element is evaluated by a crossed base. The base returns such a call
        unnormalised, since its own FLAVOR_ROW is not indexed like this
        subprocess's leshouche rows (see fill_crossing_replace_dict_me).
        BROKEN_SYM is emitted under its own name (XGBROKEN_SYM<proc_id>): a
        cross-group dependent shares its P directory with the symlinked base
        matrix file, whose BROKEN_SYM<n> may carry the same number."""
        model = matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = \
            self._build_flavor_group_lookup(model)

        def positions(flav_tuple):
            return ', '.join(str(self._map_flavor_to_group_pos(
                f, pdg_to_group_pos, max_group_size)) for f in flav_tuple)
        all_flav = matrix_element.get_external_flavors_with_iden()
        rows = [flav_tuple for group in all_flav for flav_tuple in group]
        process = matrix_element.get('processes')[0]
        ninitial = matrix_element.get_nexternal_ninitial()[1]
        lines = [
            '      DOUBLE PRECISION FUNCTION XG_DEN%s(IFLAV)' % proc_id,
            'C     Denominator of this subprocess for the current event (IDEN',
            'C     over BROKEN_SYM of its flavor row IPSEL), for a matrix\n'
            'C     element',
            'C     evaluated by a crossed base, which leaves it unnormalised.',
            '      IMPLICIT NONE',
            "      INCLUDE 'nexternal.inc'",
            '      INTEGER IFLAV',
            '      INTEGER IPSEL',
            '      COMMON /SUBPROC/ IPSEL',
            '      INTEGER IDEN',
            '      DATA IDEN/%d/' % matrix_element.get_denominator_factor(),
            '      INTEGER I',
            '      INTEGER FLAVOR_ROW(NEXTERNAL,%d)' % len(rows),
            '      INTEGER FLAVOR(NEXTERNAL,%d)' % len(all_flav),
            '      INTEGER FLAVOR_FOR_SYM(NEXTERNAL)',
            '      INTEGER XGBROKEN_SYM%s' % proc_id]
        for i, flav_tuple in enumerate(rows):
            lines.append('      DATA (FLAVOR_ROW(I,%d),I=1,NEXTERNAL) /%s/'
                         % (i + 1, positions(flav_tuple)))
        for i, flav in enumerate(all_flav):
            lines.append('      DATA (FLAVOR(I,%d),I=1,NEXTERNAL) /%s/'
                         % (i + 1, positions(flav[0])))
        lines += [
            '      IF (IPSEL.GE.1.AND.IPSEL.LE.%d) THEN' % len(rows),
            '        FLAVOR_FOR_SYM(:) = FLAVOR_ROW(:, IPSEL)',
            '      ELSE',
            '        FLAVOR_FOR_SYM(:) = FLAVOR(:, IFLAV)',
            '      ENDIF',
            '      XG_DEN%s = DBLE(IDEN) / DBLE(XGBROKEN_SYM%s(FLAVOR_FOR_SYM))'
            % (proc_id, proc_id),
            '      END',
            '']
        broken_sym = self._make_broken_sym_fortran_function(
            'XGBROKEN_SYM%s' % proc_id,
            self._get_broken_symmetry_data(process, ninitial))
        return '\n'.join(lines) + '\n' + broken_sym

    def _crossgroup_flavor_data(self, matrix_element, name):
        """Declaration + DATA lines of the FLAVOR table (group-position coded,
        exactly as this subprocess's own GET_FLAVOR would return it) of a
        cross-group dependent, under the Fortran array name *name*.

        The dependent links the base's matrix object, whose GET_FLAVOR<b>
        returns the BASE leg order; every caller in the dependent's directory
        (PDF in auto_dsig<n>.f, the GET_FLAVOR dispatch of auto_dsig.f feeding
        setclscales/cluster) must read this table instead.
        """
        all_flv = matrix_element.get_external_flavors_with_iden()
        model = self.model or matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = self._build_flavor_group_lookup(model)
        # Column-major flat DATA (leg fastest, then flavor) -- avoids an implied-
        # do index variable, which need not be declared in every program unit.
        positions = [str(self._map_flavor_to_group_pos(
                         f, pdg_to_group_pos, max_group_size))
                     for flav in all_flv for f in flav[0]]
        return ['      INTEGER %s(NEXTERNAL,%d)' % (name, len(all_flv)),
                '      DATA %s /%s/' % (name, ','.join(positions))]

    def _dsig_crossgroup_fills(self, matrix_element, proc_id, crossgroup):
        """Fill the cross-group (Track B) holes of auto_dsig_v4.inc for a
        dependent subprocess that has no matrix element of its own and routes to
        a base group's symlinked crossing-aware SMATRIX.

        * beams -- the dependent cannot define its own GET_FLAVOR (it would clash
          with the symlinked base's), so its FLAVOR table (group-position coded,
          exactly as GET_FLAVOR would return) is inlined as DSIG_XGFLAV and
          indexed by IFLAV for the PDF.
        * SMATRIX -- dispatch to the base SMATRIX with the crossed FLAV_IDX
          (DSIG_XGROUTE(IFLAV)) instead of IFLAV; the base crosses the momenta and
          rebuilds the crossed denominator internally so ANS is this subprocess's
          matrix element. Momenta/PDF/phase space stay this subprocess's own.
        * event helicity/colour -- the base returns selected_hel/selected_col in
          ITS enumeration; the event is written through this subprocess's own
          get_helicities / ICOLUP, so remap the index base -> dependent per flavor
          (DSIG_XGHEL / DSIG_XGCOL). Colour is the identity for colourless.
        * multi-channel -- the base enhances AMP2(channel) in its diagram
          numbering; translate this subprocess's channel to the matching base
          diagram (DSIG_XGCONFIG) so importance sampling stays paired.
        All four maps are emitted only when non-identity.
        """
        base_proc_id = crossgroup['base_proc_id']
        flav_idx = crossgroup['flav_idx']       # per dep flavor -> base FLAV_IDX
        base_me = crossgroup['base_me']
        nflav_base = len(base_me.get_external_flavors_with_iden())
        all_flv = matrix_element.get_external_flavors_with_iden()
        decl = self._crossgroup_flavor_data(matrix_element, 'DSIG_XGFLAV')
        decl += ['      INTEGER DSIG_XGROUTE(%d)' % len(all_flv),
                 '      DATA DSIG_XGROUTE /%s/'
                 % ','.join(str(x) for x in flav_idx)]

        # Per-flavor colour map (base flow -> dependent flow).
        colmap = [self._router_colmap(matrix_element, base_me,
                                      (iflav - 1) // nflav_base)
                  for iflav in flav_idx]
        ncol = len(colmap[0]) if colmap else 0
        # Event helicity: relabel the base's selected helicity code into this
        # (crossed) subprocess's canonical code, decoded directly by this
        # subprocess's get_nhel: slot k takes the helicity VALUE of the base
        # leg it is fed to (_crossed_helicity_relabel). Replaces the explicit
        # base->dep helicity map. GET_CROSS_PINV takes the extended base index
        # (DSIG_XGROUTE(flav)).
        _bmax, bst_lines = self._helicity_state_table(
            base_me, 'XBST%s' % base_proc_id)
        _dmax, dst_lines = self._helicity_state_table(matrix_element, 'XDST')
        decl += ['      INTEGER XPINV(NEXTERNAL), XSGNI(NEXTERNAL), XDUMF',
                 '      INTEGER XBDIG(NEXTERNAL), XHR, XHK, XHV, XHD, XHJ'] \
            + bst_lines + dst_lines
        hel_post = '\n' + self._crossed_helicity_relabel(
            base_proc_id, 'DSIG_XGROUTE({flav})', 'selected_hel{idx}')
        # Colour: unlike helicity, a base->dep index relabel of selected_col is
        # NOT sufficient. The base SMATRIX picked its flow with select_color,
        # which masks the base-order JAMP2 with THIS (dependent) binary's ICOLAMP
        # + ICONFIG -- mismatched in flow order AND config space -- so the picked
        # flow can be incompatible with the sampled config and addmothers fails
        # to reduce its ICOLUP. Reselect natively instead: permute the base's
        # published per-flow JAMP2 (COMMON/TO_XG_JAMP2) into this subprocess's
        # flow order (DSIG_XGCOL) and run this subprocess's own SELECT_COLOR
        # (its own ICOLAMP + ICONFIG), via the XG_SELCOL helper below. Bit-for-bit
        # a native colour selection. Only needed when colmap is non-identity
        # (identity/colourless: the base's selection is already in this order).
        identity_col = list(range(1, ncol + 1))
        col_active = ncol > 0 and any(cm != identity_col for cm in colmap)
        dsig_xg_helper = ''
        col_scalar_call, col_vec_call = '', ''
        if col_active:
            col_flat = ','.join(str(x) for col in colmap for x in col)
            dsig_xg_helper = self._crossgroup_colsel_helper(
                proc_id, ncol, len(colmap), col_flat)
            col_scalar_call = ('\n      CALL XG_SELCOL%s(RCOL, IFLAV, 1,'
                               ' SELECTED_COL(1))' % proc_id)
            col_vec_call = ('\n        CALL XG_SELCOL%s(COL_RAND(IVEC),'
                            ' IFLAV_VEC(IVEC), IVEC, SELECTED_COL(IVEC))'
                            % proc_id)

        # Multi-channel config remap: the base SMATRIX enhances AMP2(channel) in
        # ITS diagram numbering, but this subprocess's genps samples its own
        # config's poles, so translate the channel to the matching base diagram.
        ngraphs = len(base_me.get('diagrams'))
        configmap = [self._crossgroup_configmap(matrix_element, base_me,
                                                (iflav - 1) // nflav_base)
                     for iflav in flav_idx]
        chan_scalar, chan_vec = 'channel', 'channels(IVEC)'
        if any(cm != list(range(1, ngraphs + 1)) for cm in configmap):
            decl.append('      INTEGER DSIG_XGCONFIG(%d,%d)'
                        % (ngraphs, len(configmap)))
            decl.append('      DATA DSIG_XGCONFIG /%s/'
                        % ','.join(str(x) for col in configmap for x in col))
            chan_scalar = 'DSIG_XGCONFIG(channel, IFLAV)'
            chan_vec = 'DSIG_XGCONFIG(channels(IVEC), IFLAV_VEC(IVEC))'

        # The base returns the crossed call unnormalised: divide by this
        # subprocess's own denominator for its event row (XG_DEN).
        decl.append('      DOUBLE PRECISION XG_DEN%s' % proc_id)
        dsig_xg_helper = (dsig_xg_helper + '\n' +
                          self._crossed_caller_denominator(matrix_element,
                                                           proc_id))

        # DSIG_XG* are used from three separate program units (DSIG, DSIG_VEC,
        # SMATRIX_MULTI); declare them in each.
        decl_block = '\n'.join(decl) + '\n'

        return {
            'dsig_xg_decl': decl_block,
            'dsig_xg_decl_vec': decl_block,
            'dsig_xg_decl_multi': decl_block,
            'dsig_xg_helper': dsig_xg_helper,
            'dsig_getflavor': '      FLAVOR(:) = DSIG_XGFLAV(:, IFLAV)',
            'dsig_smatrix_call': (
                '     CALL SMATRIX%d(P1, DSIG_XGROUTE(IFLAV), RHEL, RCOL, %s,'
                ' 1, DSIGUU, selected_hel(1), selected_col(1))'
                % (base_proc_id, chan_scalar)
                + hel_post.format(idx='(1)', flav='IFLAV')
                + col_scalar_call
                + '\n      DSIGUU = DSIGUU / XG_DEN%s(IFLAV)' % proc_id),
            # vectorised (SMATRIX_MULTI) path: same routing. The MULTI wrapper
            # itself keeps this subprocess's own name (it is defined in this
            # auto_dsig); only the inner base-SMATRIX call + flavor are routed.
            'dsig_getflavor_vec':
                '       FLAVOR(:) = DSIG_XGFLAV(:, IFLAV)',
            'dsig_smatrix_vec_name': 'SMATRIX%d' % base_proc_id,
            'dsig_smatrix_vec_flav': 'DSIG_XGROUTE(IFLAV_VEC(IVEC))',
            'dsig_smatrix_vec_chan': chan_vec,
            'dsig_smatrix_vec_post': (
                hel_post.format(idx='(IVEC)', flav='IFLAV_VEC(IVEC)')
                + col_vec_call
                + '\n        OUT(IVEC) = OUT(IVEC) / XG_DEN%s(IFLAV_VEC(IVEC))'
                % proc_id),
        }

    def _crossgroup_colsel_helper(self, proc_id, ncol, nflav, col_flat,
                                  iproc=1):
        """Emit XG_SELCOL<proc_id>, the crossing colour-selection helper for a
        subprocess that gets its matrix element from a crossed base. It permutes
        the base ME's published per-flow JAMP2 (COMMON/TO_XG_JAMP2, base flow
        order) into this subprocess's flow order via DSIG_XGCOL (base flow ->
        dep flow) and runs this subprocess's own SELECT_COLOR (its ICOLAMP row +
        the live ICONFIG), so the returned flow is native to this subprocess --
        consistent with its ICOLUP and its sampled config, unlike a bare
        base->dep index relabel of the base's own (mismatched) selection. The
        DATA is column-major (flow fastest, then flavor); the writer wraps the
        long line.

        ``iproc`` is SELECT_COLOR's matrix-element index, i.e. the ICOLAMP row to
        mask with, and must be THIS subprocess's own. A cross-group dependent
        (Track B) is alone in its P directory and is always 1; a within-group
        router (Track A) shares the directory with its base and passes its own
        proc_id -- the base's row is a different subprocess's and generally
        allows a different set of flows at the same ICONFIG.
        """
        return '\n'.join([
            '      SUBROUTINE XG_SELCOL%s(RCOL, IFLAV, IVEC, ICOL)' % proc_id,
            '      IMPLICIT NONE',
            "      INCLUDE 'genps.inc'",
            "      INCLUDE 'nexternal.inc'",
            "      INCLUDE 'maxconfigs.inc'",
            "      INCLUDE 'maxamps.inc'",
            "      INCLUDE '../../Source/vector.inc'",
            '      DOUBLE PRECISION RCOL',
            '      INTEGER IFLAV, IVEC, ICOL',
            '      INTEGER I',
            '      INTEGER MAPCONFIG(0:LMAXCONFIGS), ICONFIG',
            '      COMMON/TO_MCONFIGS/MAPCONFIG, ICONFIG',
            '      DOUBLE PRECISION XG_JAMP2(0:MAXFLOW,VECSIZE_MEMMAX)',
            '      COMMON/TO_XG_JAMP2/XG_JAMP2',
            '      DOUBLE PRECISION JD(0:MAXFLOW)',
            '      INTEGER DSIG_XGCOL(%d,%d)' % (ncol, nflav),
            '      DATA DSIG_XGCOL /%s/' % col_flat,
            # DSIG_XGCOL is normally a bijection onto 1..ncol, so every slot
            # below JD(0) is written; zero first anyway, so a map that misses a
            # flow degrades to "that flow has no weight" rather than feeding
            # SELECT_COLOR an uninitialised one.
            '      DO I=1,%d' % ncol,
            '        JD(I) = 0D0',
            '      ENDDO',
            '      JD(0) = XG_JAMP2(0,IVEC)',
            '      DO I=1,%d' % ncol,
            '        JD(DSIG_XGCOL(I,IFLAV)) = XG_JAMP2(I,IVEC)',
            '      ENDDO',
            '      CALL SELECT_COLOR(RCOL, JD, ICONFIG, %s, ICOL, IVEC)' % iproc,
            '      END',
        ])

    #===========================================================================
    # write_auto_dsig_file
    #===========================================================================
    def write_auto_dsig_file(self, writer, matrix_element, proc_id = "",
                             crossgroup=None):
        """Write the auto_dsig.f file for the differential cross section
        calculation, includes pdf call information.

        When ``crossgroup`` is given (Track B, cross-group crossing) this
        subprocess has no matrix element of its own: it symlinks a base group's
        crossing-aware SMATRIX and routes to it. The flavor lookup and the
        SMATRIX call are then filled with the routed variants (see
        _dsig_crossgroup_fills); everything else (PDFs, cuts, phase space) stays
        this subprocess's own."""

        if not matrix_element.get('processes') or \
               not matrix_element.get('diagrams'):
            return 0

        nexternal, ninitial = matrix_element.get_nexternal_ninitial()
        self.proc_characteristic['ninitial'] = ninitial
        self.proc_characteristic['nexternal'] = max(self.proc_characteristic['nexternal'], nexternal)

        # Add information relevant for MLM matching:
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
        self.proc_characteristic['max_n_matched_jets'] = max(
                               self.proc_characteristic['max_n_matched_jets'],
                                   min(max_qcd_order,max_n_light_final_partons))

        # List of default pdgs to be considered for the CKKWl merging cut
        self.proc_characteristic['colored_pdgs'] = \
          sorted(list(set([abs(p.get('pdg_code')) for p in
            matrix_element.get('processes')[0].get('model').get('particles') if
                                                           p.get('color')>1])))

        if ninitial < 1 or ninitial > 2:
            raise writers.FortranWriter.FortranWriterError("""Need ninitial = 1 or 2 to write auto_dsig file""")

        replace_dict = {}
        replace_dict['additional_header'] = ''
        replace_dict['OMP_LIB'] = " USE OMP_LIB"
        replace_dict['OMP_PREFIX'] = "!$OMP PARALLEL\n!$OMP DO"
        replace_dict['OMP_POSTFIX'] = "!$OMP END DO\n!$OMP END PARALLEL"


        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        # Extract process info lines
        process_lines = self.get_process_info_lines(matrix_element)
        replace_dict['process_lines'] = process_lines

        # Set proc_id
        replace_dict['proc_id'] = proc_id
        replace_dict['numproc'] = 1

        # Flavor lookup + SMATRIX call default to this subprocess's own matrix
        # element; a cross-group dependent (Track B) overrides them below to route
        # to a base group's symlinked crossing-aware SMATRIX.
        replace_dict['dsig_xg_decl'] = ''
        replace_dict['dsig_xg_decl_vec'] = ''
        replace_dict['dsig_xg_decl_multi'] = ''
        replace_dict['dsig_xg_helper'] = ''
        replace_dict['dsig_getflavor'] = \
            '      CALL GET_FLAVOR%s(IFLAV, FLAVOR)' % proc_id
        replace_dict['dsig_smatrix_call'] = (
            '     CALL SMATRIX%s(P1, IFLAV, RHEL, RCOL,channel,1, DSIGUU,'
            ' selected_hel(1), selected_col(1))' % proc_id)
        # ... and the same for the vectorised (SMATRIX_MULTI) path.
        replace_dict['dsig_getflavor_vec'] = \
            '       CALL GET_FLAVOR%s(IFLAV, FLAVOR)' % proc_id
        replace_dict['dsig_smatrix_vec_name'] = 'SMATRIX%s' % proc_id
        replace_dict['dsig_smatrix_vec_flav'] = 'IFLAV_VEC(IVEC)'
        replace_dict['dsig_smatrix_vec_chan'] = 'channels(IVEC)'
        replace_dict['dsig_smatrix_vec_post'] = ''

        # Set dsig_line
        if ninitial == 1:
            # No conversion, since result of decay should be given in GeV
            dsig_line = "pd(0)*dsiguu"
            conv_factor=""
        else:
            # Convert result (in GeV) to pb
            dsig_line = "pd(0)*conv*dsiguu"
            conv_factor="conv*"

        replace_dict['dsig_line'] = dsig_line
        replace_dict['conv'] = conv_factor
        # Extract pdf lines
        pdf_vars, pdf_data, pdf_lines, eepdf_vars = \
                  self.get_pdf_lines(matrix_element, ninitial, proc_id != "")
        replace_dict['pdf_vars'] = pdf_vars
        replace_dict['pdf_data'] = pdf_data
        replace_dict['pdf_lines'] = pdf_lines
        replace_dict['ee_comp_vars'] = eepdf_vars

        # Extract pdf lines vectorised code
        pdf_vars, pdf_data, pdf_lines, eepdf_vars = \
                self.get_pdf_lines(matrix_element, ninitial, proc_id != "", 
                                   vector=max(1,int(self.opt['vector_size'])))
        replace_dict['pdf_vars_vec'] = pdf_vars
        replace_dict['pdf_data_vec'] = pdf_data
        replace_dict['ee_comp_vars_vec'] = eepdf_vars
        replace_dict['pdf_lines_vec'] = pdf_lines


        all_flv = matrix_element.get_external_flavors_with_iden()

        # Lines that differ between subprocess group and regular
        if proc_id:
            replace_dict['numproc'] = int(proc_id)
            replace_dict['passcuts_begin'] = ""
            replace_dict['passcuts_end'] = ""
            # Set lines for subprocess group version
            # Set define_iconfigs_lines
            replace_dict['define_subdiag_lines'] = \
                 """\nINTEGER SUBDIAG(MAXSPROC),IB(2)
                 COMMON/TO_SUB_DIAG/SUBDIAG,IB"""    
            replace_dict['cutsdone'] = ""
            replace_dict['get_channel'] = "SUBDIAG(%s)" % proc_id
            replace_dict['get_channel_vec'] = """
            CHANNELS(IVEC) = CONFSUB(%s,SYMCONF(ICONF_VEC(CURR_WARP)))
            SUBDIAG(%s) = CHANNELS(IVEC) ! only valid if a single process
            channel = SUBDIAG(%s)""" % (proc_id,proc_id, proc_id)
            #SUBDIAG(%s)" % proc_id
            replace_dict['ADDITIONAL_FCT'] = ''
        else:
            replace_dict['passcuts_begin'] = ""#IF (PASSCUTS(PP)) THEN"
            replace_dict['passcuts_end'] = ""#ENDIF"
            replace_dict['define_subdiag_lines'] = "INTEGER IB(2)"
            replace_dict['cutsdone'] = "      cutsdone=.false.\n       cutspassed=.false."
            replace_dict['get_channel'] = "MAPCONFIG(ICONFIG)"
            replace_dict['get_channel_vec'] = " channel  = MAPCONFIG(ICONFIG)"
            # need to extract get_helicities/select color from the group template file
            text = open(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'super_auto_dsig_group_v4.inc')).read()
            color_hel_text = writers.FortranWriter.get_routine(text, ['select_color', 'get_helicities'])
            #misc.sprint(color_hel_text)
            get_nhel, get_helicity = [],[]
            get_nhel.append("   integer get_nhel" )
            get_helicity.append("   do i=1,nexternal")
            get_helicity.append(
                    "        nhel(i) = get_nhel(ihel,i)")
            get_helicity.append("enddo")
            get_helicity += self.get_unknown_helicity_lines(matrix_element)
            replace_dict['call_to_local_get_helicities'] = "\n".join(get_helicity)
            replace_dict['definition_of_local_get_nhel'] = "\n".join(get_nhel)


            #raise Exception
            replace_dict['ADDITIONAL_FCT'] = self.get_dummy_grouping()+ '\n'.join(color_hel_text) % replace_dict
        # extract and replace ncombinations, helicity lines
        ncomb=matrix_element.get_helicity_combinations()
        replace_dict['ncomb']= ncomb
        helicity_lines = self.get_helicity_lines(matrix_element, add_nb_comb=True)
        replace_dict['helicity_lines'] = helicity_lines
        # Canonical helicity decoder tables for GET_NHEL: the per-event helicity
        # label is the mixed-radix code, so GET_NHEL decodes it (per-leg states)
        # rather than indexing an NHEL config table.
        hel_data = self._helstate_data(matrix_element)
        replace_dict['maxhel'] = hel_data['maxhel']
        replace_dict['nhstate_data'] = hel_data['nhstate_data']
        replace_dict['states_data'] = hel_data['states_data']
        replace_dict['flip_data'] = hel_data['flip_data']

        context = {'read_write_good_hel':True}
        if not isinstance(self, ProcessExporterFortranMEGroup):            
            replace_dict['read_write_good_hel'] = self.read_write_good_hel(ncomb)
            context['nogrouping'] = True
        else:
            replace_dict['read_write_good_hel'] = ""
            context['nogrouping'] = False


        # extract which flavor to specify
        replace_dict['get_flavor'] = '\nC Not used anymore, just passed the flavor id instead'
        for i,flv in enumerate(all_flv):
            replace_dict['get_flavor'] += 'C %sIF (IFLAV.eq.%d) THEN\n' % ('ELSE' if i != 0 else '',i+1)
            replace_dict['get_flavor'] += 'C    FLAVOR = %s \n' % list(flv[0])
        replace_dict['get_flavor'] += 'C ENDIF\n'
        
        replace_dict['start_ipsel_for_IFLAV'] = '\nC set minimum ipsel for this IFLAV\n'
        ipsel = 0
        for i, flv in enumerate(all_flv):
            replace_dict['start_ipsel_for_IFLAV'] += ' %sIF (IFLAV.eq.%d) THEN\n' % ('ELSE' if i != 0 else '',i+1)
            replace_dict['start_ipsel_for_IFLAV'] += '    ipsel_shift = %d\n' % ipsel
            ipsel += len(flv)
        replace_dict['start_ipsel_for_IFLAV'] += ' ENDIF\n'
        replace_dict['maxflavor'] = len(all_flv)
        replace_dict['get_flavor_matrix'] = ''
        model = self.model or matrix_element.get('processes')[0].get('model')
        pdg_to_group_pos, max_group_size = self._build_flavor_group_lookup(model)
        for i, flav in enumerate(all_flv):
            flav_positions = [str(self._map_flavor_to_group_pos(
                              f, pdg_to_group_pos, max_group_size))
                              for f in flav[0]]
            replace_dict['get_flavor_matrix'] += ' DATA (FLAVOR(i,  %d),i=  1, NEXTERNAL) /%s/\n' % (i+1, ', '.join(flav_positions))
        if matrix_element.get_nonia():
            self._set_onia_flavor_tables(matrix_element, replace_dict)
            replace_dict['maxflavor'] = 1
        


        # Cross-group dependent (Track B): override the flavor lookup + SMATRIX
        # call to route to the symlinked base group's crossing-aware SMATRIX.
        if crossgroup is not None:
            replace_dict.update(
                self._dsig_crossgroup_fills(matrix_element, proc_id, crossgroup))

        if writer:
            file = open(pjoin(_file_path, \
                          'iolibs/template_files/auto_dsig_v4.inc')).read()
            file = file % replace_dict

            # Write the file
            writer.writelines(file, context=context)
        else:
            return replace_dict, context

            
    #===========================================================================
    # get_dummy_grouping
    #===========================================================================
    def get_dummy_grouping(self):
        """ return dummy function for 
        prepare_grouping
        select_grouping
        for situation where they are no grouping
        """

        return """
        
        subroutine PREPARE_GROUPING_CHOICE(PP, WGT, INIT)
        double precision PP(*)
        double precision WGT
        logical INIT
        return
        end

        SUBROUTINE SELECT_GROUPING(IMIRROR, IPROC, ICONF, WGT, IWARP)
        Integer imirror
        integer iproc
        integer iconf
        double precision WGT
        integer iwarp
        return 
        end

        SUBROUTINE STORE_GROUPING_CHOICE(IWARP)
        integer iwarp
        return
        end

        SUBROUTINE SELECT_GROUPING_VEC(IMIRROR_VEC, IPROC, ICONF_VEC, WGT, VECSIZE_USED)
        integer imirror_vec(*)
        integer iproc
        integer iconf_vec(*)
        double precision WGT(*)
        integer VECSIZE_USED
        return
        end
        
        
        """


    #===========================================================================
    # write_coloramps_file
    #===========================================================================
    def write_coloramps_file(self, writer, mapconfigs, matrix_element):
        """Write the coloramps.inc file for MadEvent"""

        lines = self.get_icolamp_lines(mapconfigs, matrix_element, 1)
        # ICOLAMP is indexed on color flows, so it must be sized on the flow
        # basis: on the DDM basis that is not the one the color sum runs on.
        color_basis = matrix_element.get('color_basis')
        nflow = len(list(color_basis.get_flow_basis().keys())) if color_basis \
                else 0
        lines.insert(0, "logical icolamp(%d,%d,1)" % \
                        (max(nflow, 1), len(mapconfigs)))


        # Write the file
        writer.writelines(lines)

        return True



    #===========================================================================
    # write_colors_file
    #===========================================================================
    def write_colors_file(self, writer, matrix_elements):
        """Write the get_color.f file for MadEvent, which returns color
        for all particles used in the matrix element."""

        if isinstance(matrix_elements, helas_objects.HelasMatrixElement):
            matrix_elements = [matrix_elements]

        model = matrix_elements[0].get('processes')[0].get('model')

        # We need the both particle and antiparticle wf_ids, since the identity
        # depends on the direction of the wf.
        wf_ids = set(sum([sum([sum([[wf.get_pdg_code(),wf.get_anti_pdg_code()] \
                                    for wf in d.get('wavefunctions')],[]) \
                               for d in me.get('diagrams')], []) \
                          for me in matrix_elements], []))

        leg_ids = set(sum([sum([sum([[l.get('id'), 
                          model.get_particle(l.get('id')).get_anti_pdg_code()] \
                                  for l in p.get_legs_with_decays()], []) \
                                for p in me.get('processes')], []) \
                           for me in matrix_elements], []))
        particle_ids = sorted(list(wf_ids.union(leg_ids)))

        onium_legs = []
        for me in matrix_elements:
            for proc in me.get('processes'):
                for leg in proc.get('legs'):
                    if leg.get('onium'):
                        onium_legs.append((leg.get('onium').get('id'),leg.get('onium').get('C')))
        onium_legs = sorted(list(set(onium_legs)))

        lines = """function get_color(ipdg)
        implicit none
        integer get_color, ipdg
        """ 
        for i, part_id in enumerate(particle_ids[:]):
            lines += """%s if(ipdg.eq.%d)then
            get_color=%d
            return
            """ % ('else' if i else '', part_id, model.get_particle(part_id).get_color())
            if abs(part_id) in model['merged_particles']:
                for pdg in model['merged_particles'][abs(part_id)]:
                   lines += """else if(ipdg.eq.%(sign)s%(pdg)d)then
                        get_color=%(sign)s%(color)d
                        return
                        """ % {'sign': '-' if part_id < 0 else '',
                               'pdg': pdg,
                               'color': model.get_particle(part_id).get_color()}   
                  

        for (part_id,part_color) in onium_legs:
            lines += """else if(ipdg.eq.%d)then
            get_color=%d
            return
            """ % (part_id, part_color)
        # Dummy particle for multiparticle vertices with pdg given by
        # first code not in the model
        lines += """else if(ipdg.eq.%d)then
c           This is dummy particle used in multiparticle vertices
            get_color=2
            return
            """ % model.get_first_non_pdg()
        lines += """else
        write(*,*)'Error: No color given for pdg ',ipdg
        get_color=0        
        return
        endif
        end
        """
        
        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_config_nqcd_file
    #===========================================================================
    def write_config_nqcd_file(self, writer, nqcd_list):
        """Write the config_nqcd.inc with the number of QCD couplings
        for each config"""

        lines = []
        for iconf, n in enumerate(nqcd_list):
            lines.append("data nqcd(%d)/%d/" % (iconf+1, n))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_maxconfigs_file
    #===========================================================================
    def write_maxconfigs_file(self, writer, matrix_elements):
        """Write the maxconfigs.inc file for MadEvent"""

        if isinstance(matrix_elements, helas_objects.HelasMultiProcess):
            maxconfigs = max([me.get_num_configs() for me in \
                              matrix_elements.get('matrix_elements')])
        else:
            maxconfigs = max([me.get_num_configs() for me in matrix_elements])

        lines = "integer lmaxconfigs\n"
        lines += "parameter(lmaxconfigs=%d)" % maxconfigs

        # Write the file
        writer.writelines(lines)

        return True
    
    #===========================================================================
    # read_write_good_hel
    #===========================================================================
    def read_write_good_hel(self, ncomb):
        """return the code to read/write the good_hel common_block"""    

        convert = {'ncomb' : ncomb}
        text = open(pjoin(_file_path, 'iolibs/template_files/matrix_goodhel_helper.inc')).read()
        output = text %   convert
        
        return output
                                
    #===========================================================================
    # write_config_subproc_map_file
    #===========================================================================
    def write_config_subproc_map_file(self, writer, s_and_t_channels):
        """Write a dummy config_subproc.inc file for MadEvent"""

        lines = []

        for iconfig in range(len(s_and_t_channels)):
            lines.append("DATA CONFSUB(1,%d)/1/" % \
                         (iconfig + 1))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_configs_file
    #===========================================================================
    def write_configs_file(self, writer, matrix_element):
        """Write the configs.inc file for MadEvent"""

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        model = matrix_element.get('processes')[0].get('model')
        configs = [(i+1, d) for (i, d) in \
                       enumerate(matrix_element.get('diagrams'))]
        mapconfigs = [c[0] for c in configs]
        return mapconfigs, self.write_configs_file_from_diagrams(writer,
                                                            [[c[1]] for c in configs],
                                                            mapconfigs,
                                                            nexternal, ninitial,
                                                            model,
                    alpha_s_powers=interference_alpha_s_powers([matrix_element]))

    #===========================================================================
    # write_run_configs_file
    #===========================================================================
    def write_run_config_file(self, writer):
        """Write the run_configs.inc file for MadEvent"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_run_config.inc')
        
        if self.proc_characteristic['loop_induced']:
            job_per_chan = 1
        else: 
           job_per_chan = 5
        
        if writer:
            text = open(path).read() % {'chanperjob': job_per_chan} 
            writer.write(text)
            return True
        else:
            return {'chanperjob': job_per_chan} 

    #===========================================================================
    # write_configs_file_from_diagrams
    #===========================================================================
    def write_configs_file_from_diagrams(self, writer, configs, mapconfigs,
                                         nexternal, ninitial, model,
                                         alpha_s_powers=None):
        """Write the actual configs.inc file.
        
        configs is the diagrams corresponding to configs (each
        diagrams is a list of corresponding diagrams for all
        subprocesses, with None if there is no corresponding diagrams
        for a given process).
        mapconfigs gives the diagram number for each config.

        For s-channels, we need to output one PDG for each subprocess in
        the subprocess group, in order to be able to pick the right
        one for multiprocesses."""
        
        lines = []

        s_and_t_channels = []

        nqcd_list = []

        vert_list = [max([d for d in config if d][0].get_vertex_leg_numbers()) \
                       for config in configs if [d for d in config if d][0].\
                                                  get_vertex_leg_numbers()!=[]]
        minvert = min(vert_list) if vert_list!=[] else 0

        # Number of subprocesses
        nsubprocs = len(configs[0])

        nconfigs = 0

        new_pdg = model.get_first_non_pdg()

        for iconfig, helas_diags in enumerate(configs):
            if any([vert > minvert for vert in
                    [d for d in helas_diags if d][0].get_vertex_leg_numbers()]):
                # Only 3-vertices allowed in configs.inc
                continue
            nconfigs += 1

            # Need s- and t-channels for all subprocesses, including
            # those that don't contribute to this config
            empty_verts = []
            stchannels = []
            for h in helas_diags:
                if h:
                    # get_s_and_t_channels gives vertices starting from
                    # final state external particles and working inwards
                    stchannels.append(h.get('amplitudes')[0].\
                                      get_s_and_t_channels(ninitial, model,
                                                           new_pdg))
                else:
                    stchannels.append((empty_verts, None))


            # For t-channels, just need the first non-empty one
            tchannels = [t for s,t in stchannels if t != None][0]
                 
            # pass to ping-pong strategy for t-channel for 3 ore more T-channel
            #  this is directly related to change in genps.f
            tstrat = self.opt.get('t_strategy', 0)
            if isinstance(self, madgraph.loop.loop_exporters.LoopInducedExporterMEGroup):
                tstrat = 2
            tchannels, tchannels_strategy = ProcessExporterFortranME.reorder_tchannels(tchannels, tstrat, self.model)
            
            # For s_and_t_channels (to be used later) use only first config
            s_and_t_channels.append([[s for s,t in stchannels if t != None][0],
                                     tchannels, tchannels_strategy])

            # Make sure empty_verts is same length as real vertices
            if any([s for s,t in stchannels]):
                empty_verts[:] = [None]*max([len(s) for s,t in stchannels])

                # Reorganize s-channel vertices to get a list of all
                # subprocesses for each vertex
                schannels = list(zip(*[s for s,t in stchannels]))
            else:
                schannels = []

            allchannels = schannels
            if len(tchannels) > 1:
                # Write out tchannels only if there are any non-trivial ones
                allchannels = schannels + tchannels

            # Write out propagators for s-channel and t-channel vertices

            lines.append("# Diagram %d" % (mapconfigs[iconfig]))
            # Correspondence between the config and the diagram = amp2
            lines.append("data mapconfig(%d)/%d/" % (nconfigs,
                                                     mapconfigs[iconfig]))
            lines.append("data tstrategy(%d)/%d/" % (nconfigs, tchannels_strategy))
            # Number of QCD couplings in this diagram, i.e. the power of
            # alpha_s of the events of this channel; for an interference
            # process the power of the left x right product instead, given
            # per subprocess in alpha_s_powers (see
            # interference_alpha_s_power)
            nqcd = 0
            for isub, h in enumerate(helas_diags):
                if h:
                    power = alpha_s_powers[isub] if alpha_s_powers else None
                    if power is not None:
                        nqcd = power
                    else:
                        try:
                            nqcd = h.calculate_orders()['QCD']
                        except KeyError:
                            pass
                    break
                else:
                    continue

            nqcd_list.append(nqcd)

            for verts in allchannels:
                if verts in schannels:
                    vert = [v for v in verts if v][0]
                else:
                    vert = verts
                daughters = [leg.get('number') for leg in vert.get('legs')[:-1]]
                last_leg = vert.get('legs')[-1]
                lines.append("data (iforest(i,%d,%d),i=1,%d)/%s/" % \
                             (last_leg.get('number'), nconfigs, len(daughters),
                              ",".join([str(d) for d in daughters])))
                if verts in schannels:
                    pdgs = []
                    for v in verts:
                        if v:
                            pdgs.append(v.get('legs')[-1].get('id'))
                        else:
                            pdgs.append(0)
                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
                                 (last_leg.get('number'), nconfigs, nsubprocs,
                                  ",".join([str(d) for d in pdgs])))
                    lines.append("data tprid(%d,%d)/0/" % \
                                 (last_leg.get('number'), nconfigs))
                elif verts in tchannels:
                    lines.append("data tprid(%d,%d)/%d/" % \
                                 (last_leg.get('number'), nconfigs,
                                  abs(last_leg.get('id'))))
                    lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
                                 (last_leg.get('number'), nconfigs, nsubprocs,
                                  ",".join(['0'] * nsubprocs)))

        # Write out number of configs
        lines.append("# Number of configs")
        lines.append("data mapconfig(0)/%d/" % nconfigs)

        lines.append("#used fake id")
        lines.append("data fake_id/%d/" %new_pdg)

        # Write the file
        writer.writelines(lines)

        return s_and_t_channels, nqcd_list



    #===========================================================================
    # write_configs_file_from_diagrams
    #===========================================================================
    def write_configs_file_from_onia_diagrams(self, writer, configs, mapconfigs,
                                         nexternal, ninitial, model,
                                         onia_pairs=None, alpha_s_powers=None):
        """Write the actual configs.inc file.

        configs is the diagrams corresponding to configs (each
        diagrams is a list of corresponding diagrams for all
        subprocesses, with None if there is no corresponding diagrams
        for a given process).
        mapconfigs gives the diagram number for each config.

        For s-channels, we need to output one PDG for each subprocess in
        the subprocess group, in order to be able to pick the right
        one for multiprocesses."""

        lines = []

        s_and_t_channels = []

        nqcd_list = []

        vert_list = [max([d for d in config if d][0].get_vertex_leg_numbers()) \
                       for config in configs if [d for d in config if d][0].\
                                                  get_vertex_leg_numbers()!=[]]
        minvert = min(vert_list) if vert_list!=[] else 0

        # Number of subprocesses
        nsubprocs = len(configs[0])

        nconfigs = 0

        new_pdg = model.get_first_non_pdg()

        for iconfig, helas_diags in enumerate(configs):
            if any([vert > minvert for vert in
                    [d for d in helas_diags if d][0].get_vertex_leg_numbers()]):
                # Only 3-vertices allowed in configs.inc
                continue
            nconfigs += 1

            # Need s- and t-channels for all subprocesses, including
            # those that don't contribute to this config
            empty_verts = []
            stchannels = []
            for h in helas_diags:
                if h:
                    # get_s_and_t_channels gives vertices starting from
                    # final state external particles and working inwards
                    stchannels.append(h.get('amplitudes')[0].\
                                      get_s_and_t_channels(ninitial, model,
                                                           new_pdg))
                else:
                    stchannels.append((empty_verts, None))


            # For t-channels, just need the first non-empty one
            tchannels = [t for s,t in stchannels if t != None][0]

            # pass to ping-pong strategy for t-channel for 3 ore more T-channel
            #  this is directly related to change in genps.f
            tstrat = self.opt.get('t_strategy', 0)
            if isinstance(self, madgraph.loop.loop_exporters.LoopInducedExporterMEGroup):
                tstrat = 2
            tchannels, tchannels_strategy = ProcessExporterFortranME.reorder_tchannels(tchannels, tstrat, self.model)

            # For s_and_t_channels (to be used later) use only first config
            s_and_t_channels.append([[s for s,t in stchannels if t != None][0],
                                     tchannels, tchannels_strategy])

            # Make sure empty_verts is same length as real vertices
            if any([s for s,t in stchannels]):
                empty_verts[:] = [None]*max([len(s) for s,t in stchannels])

                # Reorganize s-channel vertices to get a list of all
                # subprocesses for each vertex
                schannels = list(zip(*[s for s,t in stchannels]))
            else:
                schannels = []

            allchannels = schannels
            if len(tchannels) > 1:
                # Write out tchannels only if there are any non-trivial ones
                allchannels = schannels + tchannels

            # Write out propagators for s-channel and t-channel vertices

            lines.append("# Diagram %d" % (mapconfigs[iconfig]))
            # Correspondence between the config and the diagram = amp2
            lines.append("data mapconfig(%d)/%d/" % (nconfigs,
                                                     mapconfigs[iconfig]))
            lines.append("data tstrategy(%d)/%d/" % (nconfigs, tchannels_strategy))
            # Number of QCD couplings in this diagram, i.e. the power of
            # alpha_s of the events of this channel; for an interference
            # process the power of the left x right product instead, given
            # per subprocess in alpha_s_powers (see
            # interference_alpha_s_power)
            nqcd = 0
            for isub, h in enumerate(helas_diags):
                if h:
                    power = alpha_s_powers[isub] if alpha_s_powers else None
                    if power is not None:
                        nqcd = power
                    else:
                        try:
                            nqcd = h.calculate_orders()['QCD']
                        except KeyError:
                            pass
                    break
                else:
                    continue

            nqcd_list.append(nqcd)

            leg1 = nexternal
            leg2 = nexternal-1
            for i in range(1,nexternal-2):
                lines.append("data (iforest(i,%d,%d),i=1,%d)/%s/" % \
                             (-i, nconfigs, 2,
                              ",".join([str(leg1),str(leg2)])))
                lines.append("data (sprop(i,%d,%d),i=1,%d)/%s/" % \
                              (-i, nconfigs, 1,
                              ",".join([str(d) for d in [21]])))
                lines.append("data tprid(%d,%d)/0/" % \
                              (-i, nconfigs))
                leg2 = leg2-1
                leg1 = -i

        # Write out number of configs
        lines.append("# Number of configs")
        lines.append("data mapconfig(0)/%d/" % nconfigs)

        # Write the file
        writer.writelines(lines)

        return s_and_t_channels, nqcd_list
    


    #===========================================================================
    # reorder t-channels
    #===========================================================================
    
    #ordering = 0    
    @staticmethod
    def reorder_tchannels(tchannels, tstrat, model):
        # no need to modified anything if 1 or less T-Channel
        #Note that this counts the number of vertex (one more vertex compare to T)
        #ProcessExporterFortranME.ordering +=1

        if len(tchannels) < 3 or tstrat == 2 or not model:
            return tchannels, 2
        elif tstrat == 1:
            return ProcessExporterFortranME.reorder_tchannels_flipside(tchannels), 1
        elif tstrat == -2:
            return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels), -2
        elif tstrat == -1:
            return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels, 1), -1        
        elif len(tchannels) < 4:
            #
            first = tchannels[0]['legs'][1]['number']
            t1 =  tchannels[0]['legs'][-1]['id']
            last = tchannels[-1]['legs'][1]['number']
            t2 = tchannels[-1]['legs'][0]['id']
            m1  = model.get_particle(t1).get('mass') == 'ZERO'
            m2  = model.get_particle(t2).get('mass') == 'ZERO'
            if m2 and not m1:
                return ProcessExporterFortranME.reorder_tchannels_flipside(tchannels), 1
            elif m1 and not m2:
                return tchannels, 2
            elif first < last:
                return ProcessExporterFortranME.reorder_tchannels_flipside(tchannels), 1
            else:
                return tchannels, 2 
        else:
            first = tchannels[0]['legs'][1]['number']
            t1 =  tchannels[0]['legs'][-1]['id']
            last = tchannels[-1]['legs'][1]['number']
            t2 = tchannels[-1]['legs'][0]['id']
            m1  = model.get_particle(t1).get('mass') == 'ZERO'
            m2  = model.get_particle(t2).get('mass') == 'ZERO'
            
            t12 =  tchannels[1]['legs'][-1]['id']
            m12 = model.get_particle(t12).get('mass') == 'ZERO'
            t22 = tchannels[-2]['legs'][0]['id']
            m22 = model.get_particle(t22).get('mass') == 'ZERO'
            if m2 and not m1:
                if m22:
                    return ProcessExporterFortranME.reorder_tchannels_flipside(tchannels), 1
                else:
                    return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels), -2
            elif m1 and not m2:
                if m12:
                    return tchannels, 2
                else:
                    return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels), -2
            elif m1 and m2 and  len(tchannels) == 4 and not m12: # 3 T propa
                return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels), -2
                # this case seems quite sensitive we tested method 2 specifically and this was not helping in general 
            elif not m1 and not m2 and  len(tchannels) == 4 and m12:
                if first < last:
                    return ProcessExporterFortranME.reorder_tchannels_flipside(tchannels), 1
                return tchannels, 2
            else:
                return ProcessExporterFortranME.reorder_tchannels_pingpong(tchannels), -2


                

    @staticmethod
    def reorder_tchannels_flipside(tchannels):
        """change the tchannel ordering to pass to a ping-pong strategy.
           assume ninitial == 2
        
        We assume that we receive something like this
        
        1 ----- X ------- -2
                |
                | (-X) 
                |
                X -------- 4
                | 
                | (-X-1)
                |
                X --------- -1

                X----------  3
                | 
                | (-N+2)
                |                
                X --------- L
                |
                | (-N+1) 
                |                
        -N ----- X ------- P        
        
        coded as 
        (1 -2 > -X) (-X 4 > -X-1) (-X-1 -1 > -X-2) ...
        ((-N+3) 3 > (-N+2)) ((-n+2) L > (-n+1)) ((-n+1) P > -N)
        
        we want to convert this as:
        -N ----- X ------- -2
                |
                | (-N+1) 
                |
                X -------- 4
                | 
                | (-N+2)
                |
                X --------- -1

                X----------  3
                | 
                | (-X-1)
                |                
                X --------- L
                |
                | (-X) 
                |                
        2 ----- X ------- P          
        
        coded as 
        ( 2 P > -X) (-X L > -X-1) (-X-1 3 > -X-2)... (-X-L -2 > -N)
        """
        
        # no need to modified anything if 1 or less T-Channel
        #Note that this counts the number of vertex (one more vertex compare to T)
        if len(tchannels) < 2:
            return tchannels

        out = []
        oldid2new = {}
        
        # initialisation
        # id of the first T-channel (-X)
        propa_id = tchannels[0]['legs'][-1]['number'] 
        #
        # Setup the last vertex to reference the second id beam
        # -N (need to setup it to 2.
        initialid = tchannels[-1]['legs'][-1]['number']       
        oldid2new[initialid] = 2
        oldid2new[1] = initialid
            
        i = 0 
        while tchannels:
            old_vert = tchannels.pop()
                
            #copy the vertex /leglist to avoid side effects
            new_vert = copy.copy(old_vert)
            new_vert['legs'] = base_objects.LegList([base_objects.Leg(l) for l in old_vert['legs']])
            # vertex taken from the bottom we have 
            # (-N+1 X > -N) we need to flip to pass to 
            # -N X > -N+1 (and then relabel -N and -N+1  
            legs = new_vert['legs'] # shortcut
            id1 = legs[0]['number']
            id2 = legs[1]['number']
            id3 = legs[2]['number']
            # to be secure  we also support (X -N+1 > -N)
            if id3 == id2 -1 and id1 !=1:
                legs[0], legs[1] = legs[1], legs[0]
            #flipping side
            legs[0], legs[2] = legs[2], legs[0]

            # the only new relabelling is the last element of the list
            # always thanks to the above flipping
            old_propa_id = new_vert['legs'][-1]['number'] 
            oldid2new[old_propa_id] = propa_id

            
            #pass to new convention for leg numbering:
            for l in new_vert['legs']:
                if l['number'] in  oldid2new:
                    l['number'] = oldid2new[l['number']]  
                    
            # new_vert is now ready
            out.append(new_vert)
            # prepare next iteration
            propa_id -=1
            i +=1

        return out
    
    @staticmethod
    def reorder_tchannels_pingpong(tchannels, id=2):
        """change the tchannel ordering to pass to a ping-pong strategy.
           assume ninitial == 2
        
        We assume that we receive something like this
        
        1 ----- X ------- -2
                |
                | (-X) 
                |
                X -------- 4
                | 
                | (-X-1)
                |
                X --------- -1

                X----------  3
                | 
                | (-N+2)
                |                
                X --------- L
                |
                | (-N+1) 
                |                
        -N ----- X ------- P        
        
        coded as 
        (1 -2 > -X) (-X 4 > -X-1) (-X-1 -1 > -X-2) ...
        ((-N+3) 3 > (-N+2)) ((-n+2) L > (-n+1)) ((-n+1) P > -N)
        
        we want to convert this as:
        1 ----- X ------- -2
                |
                | (-X) 
                |
                X -------- 4
                | 
                | (-X-2)
                |
                X --------- -1

                X----------  3
                | 
                | (-X-3)
                |                
                X --------- L
                |
                | (-X-1) 
                |                
        2 ----- X ------- P          
        
        coded as 
        (1 -2 > -X) (2 P > -X-1) (-X 4 > -X-2) (-X-1 L > -X-3) ...
        """

        # no need to modified anything if 1 or less T-Channel
        #Note that this counts the number of vertex (one more vertex compare to T)
        if len(tchannels) < 2:
            return tchannels

        out = []
        oldid2new = {}
        
        # initialisation
        # id of the first T-channel (-X)
        propa_id = tchannels[0]['legs'][-1]['number'] 
        #
        # Setup the last vertex to reference the second id beam
        # -N (need to setup it to 2.
        initialid = tchannels[-1]['legs'][-1]['number']       
        oldid2new[initialid] = id


        
        i = 0 
        while tchannels:
            #ping pong by taking first/last element in aternance
            if id ==2:
                if i % 2 == 0:
                    old_vert = tchannels.pop(0)
                else:
                    old_vert = tchannels.pop()
            else:
                if i % 2 != 0:
                    old_vert = tchannels.pop(0)
                else:
                    old_vert = tchannels.pop()
                    
            #copy the vertex /leglist to avoid side effects
            new_vert = base_objects.Vertex(old_vert)
            new_vert['legs'] = base_objects.LegList([base_objects.Leg(l) for l in old_vert['legs']])
            # if vertex taken from the bottom we have 
            # (-N+1 X > -N) we need to flip to pass to 
            # -N X > -N+1 (and then relabel -N and -N+1
            # to be secure  we also support (X -N+1 > -N)
            if (i % 2 ==1 and id ==2) or (i %2 == 0 and id ==1): 
                legs = new_vert['legs'] # shortcut
                id1 = legs[0]['number']
                id2 = legs[1]['number'] 
                if id1 > id2:
                    legs[0], legs[1] = legs[1], legs[0]
                else:
                    legs[0], legs[2] = legs[2], legs[0]
            
            # the only new relabelling is the last element of the list
            # always thanks to the above flipping
            old_propa_id = new_vert['legs'][-1]['number'] 
            oldid2new[old_propa_id] = propa_id

            if i==0 and id==1:
                legs[0]['number'] = 2
            
            #pass to new convention for leg numbering:
            for l in new_vert['legs']:
                if l['number'] in  oldid2new:
                    l['number'] = oldid2new[l['number']]    
            
            # new_vert is now ready
            out.append(new_vert)
            # prepare next iteration
            propa_id -=1
            i +=1

        return out

            
        
        
    
    #===========================================================================
    # write_decayBW_file
    #===========================================================================
    def write_decayBW_file(self, writer, s_and_t_channels, nexternal, nonia):
        """Write the decayBW.inc file for MadEvent"""

        lines = []

        booldict = {None: "0", True: "1", False: "2"}

        for iconf, config in enumerate(s_and_t_channels):
            schannels = config[0]
            for vertex in schannels:
                # For the resulting leg, pick out whether it comes from
                # decay or not, as given by the onshell flag
                leg = vertex.get('legs')[-1]
                if (nonia == 0) or (-leg.get('number') < (nexternal-nonia)):
                    lines.append("data gForceBW(%d,%d)/%s/" % \
                                 (leg.get('number'), iconf + 1,
                                  booldict[leg.get('onshell')]))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_dname_file
    #===========================================================================
    def write_dname_file(self, writer, dir_name):
        """Write the dname.mg file for MG4"""

        line = "DIRNAME=%s" % dir_name

        # Write the file
        writer.write(line + "\n")

        return True

    #===========================================================================
    # write_driver
    #===========================================================================
    def write_driver(self, writer, ncomb, n_grouped_proc, v5=True, onia=False):
        """Write the SubProcess/driver.f file for MG4"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_driver.f')
        
        if self.model_name == 'mssm' or self.model_name.startswith('mssm-'):
            param_card = 'Source/MODEL/MG5_param.dat'
        else:
            param_card = 'param_card.dat'
        if onia:
            load_onia_card = 'call setonia("onia_card.dat")'
        else:
            load_onia_card = ''
        # Requiring each helicity configuration to be probed by 10 points for 
        # matrix element before using the resulting grid for MC over helicity
        # sampling.
        # We multiply this by 2 because each grouped subprocess is called at most
        # twice for each IMIRROR.
        replace_dict = {'param_card_name':param_card,
                        'load_onia_card':load_onia_card,
                        'ncomb':ncomb,
                        'hel_init_points':n_grouped_proc*10*2}
        if not v5:
            replace_dict['secondparam']=',.true.'
        else:
            replace_dict['secondparam']=''            

        replace_dict['DRIVER_EXTRA_HEADER'] = ""
        replace_dict['DRIVER_EXTRA_INITIALISE'] = ""
        replace_dict['DRIVER_EXTRA_FINALISE'] = ""

        if writer:
            text = open(path).read() % replace_dict
            writer.write(text)
            return True
        else:
            return replace_dict

    def _module_color_flows(self, matrix_element):
        """Return the colour-flow decomposition (leshouche ICOLUP) of an ME as a
        list, one entry per flow, of (colour, anticolour) per leg in leg order.
        None if the ME has no colour basis, or carries a bound state: the flows
        then run through the Fock state's colour, one slot per constituent pair
        (get_leshouche_lines writes those), not one per leg."""
        if not matrix_element.get('color_basis') or matrix_element.get_nonia():
            return None
        proc = matrix_element.get('processes')[0]
        legs = proc.get_legs_with_decays()
        ninitial = matrix_element.get_nexternal_ninitial()[1]
        repr_dict = {l.get('number'):
                     proc.get('model').get_particle(l.get('id')).get_color()
                     * (-1) ** (1 + l.get('state')) for l in legs}
        # get_flow_basis(): with the DDM color basis the basis elements are
        # products of f's and have no single flow each, so the flows -- and the
        # ICOLUP rows built from them -- come from the trace basis carried
        # alongside, which is also what the JAMP array is indexed by. Without
        # DDM it returns the basis itself.
        flows = matrix_element.get('color_basis').get_flow_basis().\
            color_flow_decomposition(repr_dict, ninitial)
        return [[tuple(cf[l.get('number')]) for l in legs] for cf in flows]

    @staticmethod
    def _color_flow_canon(flow, states):
        """Label-independent canonical form of one colour flow: the set of
        (colour-leg, anticolour-leg) connections, with INITIAL-state legs
        swapping the two roles so that every colour index connects to an
        anticolour index (the LHE convention runs initial-state colour lines
        'through', so without this swap a label can sit in the same slot on two
        legs and the flow is not a bijection). Shared by _router_colmap
        (topology matching) and _color_flow_code."""
        col, anti = {}, {}
        for leg, (c, a) in enumerate(flow):
            if states[leg] is False:
                c, a = a, c
            if c:
                col.setdefault(c, []).append(leg)
            if a:
                anti.setdefault(a, []).append(leg)
        conns = set()
        for lbl in set(list(col) + list(anti)):
            for cc, aa in zip(sorted(col.get(lbl, [])),
                              sorted(anti.get(lbl, []))):
                conns.add((cc, aa))
        return frozenset(conns)

    @staticmethod
    def _color_flow_code(conns):
        """Canonical integer code of a colour flow from its canonical
        connections (see _color_flow_canon).

        Order the colour slots and the anticolour slots by leg -- a gluon holds
        one slot of each kind, a sextet two -- then digit i is the index of the
        anticolour slot that colour slot i connects to, and

            code = sum_i digit_i * N^i          (N = number of anticolour slots)

        This is the colour analogue of the canonical helicity code. It is
        injective over a process's colour basis, and crossing-covariant:
        relabelling the legs with the crossing permutation carries the base
        code onto the crossed process's own code (the initial-state flip is
        what makes the connectivity invariant under a crossing, exactly as the
        conjugate+state flip cancellation does for the helicity). Note the code
        space is N^N while only the basis flows are realised, so -- like the
        helicity allowed-list -- the codes are a sparse subset."""
        ordered = sorted(conns)
        acol = sorted(a for _c, a in conns)
        nslot = len(acol)
        code = 0
        used = set()
        for i, (_c, a) in enumerate(ordered):
            slot = -1
            for j, aa in enumerate(acol):
                if aa == a and j not in used:
                    slot = j
                    break
            if slot < 0:
                return None
            used.add(slot)
            code += slot * (nslot ** i)
        return code

    @staticmethod
    def _color_flow_slots(conns):
        """(colour-slot legs, anticolour-slot legs) of a process, each ordered by
        leg, read off one canonical flow.

        This is FLOW-INDEPENDENT process data -- which legs carry a colour resp.
        anticolour index is fixed by the colour representations (after the
        initial-state flip), not by which flow is picked -- so it is the colour
        analogue of the per-leg helicity-state counts, and it is all a decoder
        needs besides the code itself."""
        return ([c for c, _a in sorted(conns)],
                sorted(a for _c, a in conns))

    @staticmethod
    def _color_flow_decode(code, colslots, acolslots):
        """Inverse of _color_flow_code: rebuild a flow's canonical connections
        from its code and the process's slot structure (see _color_flow_slots).

        digit_i = (code // N^i) %% N is the anticolour slot that colour slot i
        connects to. NOTE: for a leg carrying two slots of the same kind (a
        sextet) encode/decode must agree on the tie-break between its slots;
        that case is untested."""
        nslot = len(acolslots)
        if nslot == 0:
            return frozenset()
        conns = set()
        for i, cleg in enumerate(colslots):
            digit = (code // (nslot ** i)) % nslot
            conns.add((cleg, acolslots[digit]))
        return frozenset(conns)

    def _color_flow_codes(self, matrix_element):
        """Canonical colour-flow codes of an ME, one per colour-basis flow in
        basis order. None if the ME has no colour basis or a flow is not a clean
        colour<->anticolour bijection."""
        flows = self._module_color_flows(matrix_element)
        if not flows:
            return None
        states = [l.get('state') for l in
                  matrix_element.get('processes')[0].get_legs_with_decays()]
        codes = []
        for fl in flows:
            code = self._color_flow_code(self._color_flow_canon(fl, states))
            if code is None:
                return None
            codes.append(code)
        return codes

    def _color_code_tables(self, matrix_element):
        """Per-ME colour tables for the generated fortran, or None if the ME has
        no usable colour code: (codes, colour-slot legs, anticolour-slot legs),
        the two slot lists 1-based so they index the fortran leg arrays.

        This is ALL the colour data an ME needs, and it is per-ME rather than
        per-(base, crossing) pair: the slot structure is flow-independent (see
        _color_flow_slots) and the codes are label-independent, so any crossing
        of this ME reuses the same three arrays."""
        flows = self._module_color_flows(matrix_element)
        if not flows:
            return None
        # A negative tag marks a colour SEXTET (color_flow_decomposition stores
        # it in the opposite slot, so one leg carries two slots of the same
        # kind). The code has no room for that sign, and a decoder rebuilding
        # the tags could not restore it, so leave those to the ICOLUP table.
        if any(c < 0 or a < 0 for fl in flows for c, a in fl):
            return None
        states = [l.get('state') for l in
                  matrix_element.get('processes')[0].get_legs_with_decays()]
        conns = [self._color_flow_canon(fl, states) for fl in flows]
        codes = [self._color_flow_code(c) for c in conns]
        if any(c is None for c in codes) or len(set(codes)) != len(codes):
            return None
        colslots, acolslots = self._color_flow_slots(conns[0])
        if not acolslots:
            return None
        # flow-independence is what lets a single table serve every crossing
        for c in conns[1:]:
            if self._color_flow_slots(c) != (colslots, acolslots):
                return None
        return (codes, [l + 1 for l in colslots], [l + 1 for l in acolslots])

    #===========================================================================
    # get_colorflow_lines / write_colorflow_file
    #===========================================================================
    def get_colorflow_lines(self, matrix_element, numproc):
        """DATA lines of colorflow.inc for one subprocess: the canonical
        colour-flow CODE of each flow plus the slot structure needed to decode
        it (see _color_flow_code / _color_flow_decode).

        addmothers rebuilds the event's colour tags from these instead of
        reading the ICOLUP table, which is why leshouche.inc can drop ICOLUP
        whenever this is emitted. NCOLSLOT is 0 when the ME has no usable code
        (no colour, a sextet, or an epsilon structure); addmothers then falls
        back to ICOLUP, which get_leshouche_lines still writes in that case."""
        tables = self._color_code_tables(matrix_element)
        if not tables:
            return ["DATA NCOLSLOT(%d)/0/" % (numproc + 1)]
        codes, colslots, acolslots = tables
        return [
            "DATA NCOLSLOT(%d)/%d/" % (numproc + 1, len(colslots)),
            "DATA (ICOLCSL(i,%d),i=1,%d)/%s/" % (
                numproc + 1, len(colslots),
                ",".join(str(l) for l in colslots)),
            "DATA (ICOLASL(i,%d),i=1,%d)/%s/" % (
                numproc + 1, len(acolslots),
                ",".join(str(l) for l in acolslots)),
            "DATA (ICOLCODE(i,%d),i=1,%d)/%s/" % (
                numproc + 1, len(codes),
                ",".join(str(c) for c in codes)),
        ]

    def write_colorflow_file(self, writer, matrix_element):
        """Write colorflow.inc for a single (non-grouped) subprocess."""
        writer.writelines(self.get_colorflow_lines(matrix_element, 0))
        return True

    def write_leshouche_file(self, writer, matrix_element):
        """Write leshouche.inc, without the ICOLUP table when the colour code
        can supply the tags (see get_colorflow_lines)."""
        writer.writelines(self.get_leshouche_lines(matrix_element, 0,
                                                   drop_icolup=True))
        return True

    #===========================================================================
    # write_addmothers
    #===========================================================================
    def write_addmothers(self, writer):
        """Write the SubProcess/addmothers.f"""

        path = pjoin(_file_path,'iolibs','template_files','addmothers.f')

        text = open(path).read() % {'iconfig': 'diag_number'}
        writer.write(text)
        
        return True


    #===========================================================================
    # write_combine_events
    #===========================================================================
    def write_combine_events(self, writer, nb_proc=100):
        """Write the SubProcess/driver.f file for MG4"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_combine_events.f')
        
        if self.model_name == 'mssm' or self.model_name.startswith('mssm-'):
            card = 'Source/MODEL/MG5_param.dat'
        else:
            card = 'param_card.dat' 
        
        #set maxpup (number of @X in the process card)
            
        text = misc.apply_template(open(path).read(),
                                   {'param_card_name':card, 'maxpup':nb_proc+1})
        #the +1 is just a security. This is not needed but I feel(OM) safer with it.
        writer.write(text)

        return True


    #===========================================================================
    # write_symmetry
    #===========================================================================
    def write_symmetry(self, writer, v5=True):
        """Write the SubProcess/driver.f file for ME"""

        
        path = pjoin(_file_path,'iolibs','template_files','madevent_symmetry.f')

        if self.model_name == 'mssm' or self.model_name.startswith('mssm-'):
            card = 'Source/MODEL/MG5_param.dat'
        else:
            card = 'param_card.dat' 
        
        if v5:
            replace_dict = {'param_card_name':card, 'setparasecondarg':''}      
        else:
            replace_dict= {'param_card_name':card, 'setparasecondarg':',.true.'} 
        
        if writer:
            text = open(path).read() 
            text = text % replace_dict
            writer.write(text)
            return True
        else:
            return replace_dict



    #===========================================================================
    # write_iproc_file
    #===========================================================================
    def write_iproc_file(self, writer, me_number):
        """Write the iproc.dat file for MG4"""
        line = "%d" % (me_number + 1)

        # Write the file
        for line_to_write in writer.write_line(line):
            writer.write(line_to_write)
        return True

    #===========================================================================
    # write_mg_sym_file
    #===========================================================================
    def write_mg_sym_file(self, writer, matrix_element):
        """Write the mg.sym file for MadEvent."""

        lines = []

        # Extract process with all decays included
        final_legs = [leg for leg in matrix_element.get('processes')[0].get_legs_with_decays() if leg.get('state') == True]

        ninitial = len([leg for leg in matrix_element.get('processes')[0].get('legs') if leg.get('state') == False])

        identical_indices = {}

        # Extract identical particle info
        for i, leg in enumerate(final_legs):
            if leg.get('id') in identical_indices:
                identical_indices[leg.get('id')].append(\
                                    i + ninitial + 1)
            else:
                identical_indices[leg.get('id')] = [i + ninitial + 1]

        # Remove keys which have only one particle
        for key in list(identical_indices.keys()):
            if len(identical_indices[key]) < 2:
                del identical_indices[key]

        # Write mg.sym file
        lines.append(str(len(list(identical_indices.keys()))))
        for key in identical_indices.keys():
            lines.append(str(len(identical_indices[key])))
            for number in identical_indices[key]:
                lines.append(str(number))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_mg_sym_file
    #===========================================================================
    def write_default_mg_sym_file(self, writer):
        """Write the mg.sym file for MadEvent."""

        lines = "0"

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_ncombs_file
    #===========================================================================
    def write_ncombs_file(self, writer, nexternal):
        """Write the ncombs.inc file for MadEvent."""

        # ncomb (used for clustering) is 2^nexternal
        file = "       integer    n_max_cl\n"
        file = file + "parameter (n_max_cl=%d)" % (2 ** nexternal)

        # Write the file
        writer.writelines(file)

        return True

    #===========================================================================
    # write_processes_file
    #===========================================================================
    def write_processes_file(self, writer, subproc_group):
        """Write the processes.dat file with info about the subprocesses
        in this group."""

        lines = []

        for ime, me in \
            enumerate(subproc_group.get('matrix_elements')):
            lines.append("%s %s" % (str(ime+1) + " " * (7-len(str(ime+1))),
                                    ",".join(p.base_string() for p in \
                                             me.get('processes'))))
            if me.get('has_mirror_process'):
                mirror_procs = [copy.copy(p) for p in me.get('processes')]
                for proc in mirror_procs:
                    legs = copy.copy(proc.get('legs_with_decays'))
                    legs.insert(0, legs.pop(1))
                    proc.set("legs_with_decays", legs)
                lines.append("mirror  %s" % ",".join(p.base_string() for p in \
                                                     mirror_procs))
            else:
                lines.append("mirror  none")

        # Write the file
        writer.write("\n".join(lines))

        return True

    #===========================================================================
    # write_symswap_file
    #===========================================================================
    def write_symswap_file(self, writer, ident_perms):
        """Write the file symswap.inc for MG4 by comparing diagrams using
        the internal matrix element value functionality."""

        lines = []

        # Write out lines for symswap.inc file (used to permute the
        # external leg momenta
        for iperm, perm in enumerate(ident_perms):
            lines.append("data (isym(i,%d),i=1,nexternal)/%s/" % \
                         (iperm+1, ",".join([str(i+1) for i in perm])))
        lines.append("data nsym/%d/" % len(ident_perms))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_symfact_file
    #===========================================================================
    def write_symfact_file(self, writer, symmetry):
        """Write the files symfact.dat for MG4 by comparing diagrams using
        the internal matrix element value functionality."""

        pos = max(2, int(math.ceil(math.log10(len(symmetry)))))
        form = "%"+str(pos)+"r %"+str(pos+1)+"r"
        # Write out lines for symswap.inc file (used to permute the
        # external leg momenta
        lines = [ form %(i+1, s) for i,s in enumerate(symmetry) if s != 0] 
        # Write the file
        writer.write('\n'.join(lines))
        writer.write('\n')

        return True

    #===========================================================================
    # write_symperms_file
    #===========================================================================
    def write_symperms_file(self, writer, perms):
        """Write the symperms.inc file for subprocess group, used for
        symmetric configurations"""

        lines = []
        for iperm, perm in enumerate(perms):
            lines.append("data (perms(i,%d),i=1,nexternal)/%s/" % \
                         (iperm+1, ",".join([str(i+1) for i in perm])))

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

#===============================================================================
# ProcessExporterFortranMEGroup
#===============================================================================
class ProcessExporterFortranMEGroup(ProcessExporterFortranME):
    """Class to take care of exporting a set of matrix elements to
    MadEvent subprocess group format."""


    # the color sum uses the DDM basis, the color flows the trace one
    ddm_color_basis = 'auto'
    ddm_needs_flow_basis = True

    matrix_file = "matrix_madevent_group_v4.inc"
    # dimensions of GOODHEL(NCOMB, ...) (flavour, subprocess) and of NTRY
    # (beam orientation, flavour, subprocess) in the BLOCK_GOODHEL common of
    # matrix_file
    goodhel_dims = 'MAXFLAVPERPROC, MAXSPROC'
    ntry_dims = '2, MAXFLAVPERPROC, MAXSPROC'
    grouped_mode = 'madevent'
    # The group SMATRIX decodes an extended FLAV_IDX (M0) and the router lets
    # crossed subprocesses share a base's matrix element, so this exporter can
    # honour --use_crossing (the _check_crossing_support gate lets it through).
    supports_crossing = True
    default_opt = {'clean': False, 'complex_mass':False,
                        'export_format':'madevent', 'mp': False,
                        'v5_model': True,
                        'output_options':{},
                        'hel_recycling': True,
                        'axial_gauge': False
                        }


    #===========================================================================
    # write_matrix_router_file
    #===========================================================================
    def _router_colmap(self, router_me, base_me, cross):
        """Map each base colour-flow index to this subprocess's flow index.

        The base picks a colour flow in its own basis and events are written
        through this subprocess's ICOLUP, whose flow ORDER can differ (the
        crossed colour reps decompose the shared colour basis in another order).
        Crossing a base flow (slot j <- base flow leg D[j], the base leg the
        crossing-table row feeds slot j; colour <-> anticolour when that leg
        changes side) gives the physical flow; it is matched to the local flow
        of the same topology (label independent). Returns a 1-based list
        indexed by the base flow; identity if unmatchable.
        """
        bflows = self._module_color_flows(base_me)
        rflows = self._module_color_flows(router_me)
        if not bflows or not rflows or len(bflows) != len(rflows):
            return list(range(1, len(rflows or []) + 1))
        nx = router_me.get_nexternal_ninitial()[0]
        rstates = [l.get('state') for l in
                   router_me.get('processes')[0].get_legs_with_decays()]
        row = self.madevent_crossing_table(base_me)[cross]

        def canon(flow):
            # Topology (label independent), shared with the colour-flow code.
            return self._color_flow_canon(flow, rstates)

        rindex = {}
        for j, fl in enumerate(rflows):
            rindex.setdefault(canon(fl), j + 1)
        colmap = []
        for icol, bf in enumerate(bflows):
            crossed = []
            for j in range(nx):
                c, a = bf[row.D[j]]
                if row.SD[j] == -1:
                    c, a = a, c
                crossed.append((c, a))
            colmap.append(rindex.get(canon(crossed), icol + 1))
        return colmap

    def write_matrix_router_file(self, writer, matrix_element, fortran_model,
                                 proc_id="", config_map=[], subproc_number="",
                                 routing=None, matrix_elements=None):
        """Write a light matrix<i>.f for a crossed subprocess that shares a base
        subprocess's matrix element. It keeps only GET_FLAVOR<i> (for the PDF)
        and a router SMATRIX<i> that, per flavor, calls the base SMATRIX with the
        crossed FLAV_IDX from partition_crossing_classes; the heavy MATRIX<i> is
        not emitted. get_nhel<i> lives in auto_dsig<i>.f, so it is unaffected.

        Colour is NOT taken from the base's own selection. The base SMATRIX picks
        its flow with SELECT_COLOR masked by the BASE's ICOLAMP row -- a different
        subprocess's row, which at the live ICONFIG generally allows a different
        set of flows -- so relabelling that index into this subprocess's flow
        order (whatever the relabel) can hand the event a topology this
        subprocess's own SELECT_COLOR would never pick, and the crossing-off
        build never produces. Reselect natively instead, exactly as the
        cross-group path does: permute the base's published per-flow JAMP2
        (COMMON/TO_XG_JAMP2, base flow order -- crossing-covariant, so these are
        this subprocess's own per-flow weights) into this subprocess's flow order
        and run SELECT_COLOR with THIS subprocess's proc_id as IPROC
        (_crossgroup_colsel_helper, emitted into this file as XG_SELCOL<i>).

        The base flow -> this subprocess's flow permutation is _router_colmap;
        when it is not a usable bijection the reselect is skipped and the old
        index relabel through the canonical colour-flow CODE is kept (decode the
        base's code, relabel the legs with the crossing permutation, re-encode
        and look it up in this subprocess's own code table, see _color_flow_code),
        with the explicit COLMAP array as the last resort.

        Momenta, PDGs and the helicity index already come out in this
        subprocess's own convention."""
        # Reuse the full builder (writer=None) to get the flavor table and the
        # info/process/nexternal/max_flavor holes; nothing heavy is written.
        replace_dict = self.write_matrix_element_v4(
            None, matrix_element, fortran_model, proc_id=proc_id,
            config_map=config_map, subproc_number=subproc_number)
        dispatch = []
        decl = []
        # Shared temporaries for the runtime helicity encode below. The base
        # returns its selected helicity as ITS canonical code; the event is
        # written through THIS module's get_nhel<i>, which decodes THIS
        # (crossed) module's code -- so relabel: slot k takes the helicity
        # value of the base leg D[k] it is fed to (GET_CROSS_PINV), encoded in
        # this module's own state order (_crossed_helicity_relabel).
        encode_used = False
        col_used = False
        baked_nhs = {}   # base_index -> baked base-NHSTATE array name
        baked_col = {}   # base_index -> baked base colour table names
        dep_col = self._color_code_tables(matrix_element)
        # Multi-channel config remap. CHANNEL arrives as THIS subprocess's AMP2
        # slot (SUBDIAG = CONFSUB(<this proc>, iconf), a diagram number in this
        # module's numbering), but the base SMATRIX enhances AMP2(CHANNEL) in
        # ITS numbering: AMP2 is filled by the BASE's diagrams evaluated at the
        # CROSSED momenta, so the slot holding |this subprocess's diagram m|^2 is
        # the base diagram carrying m's topology *under the crossing*. Translate
        # the slot with the same map the cross-group path uses for DSIG_XGCONFIG
        # -- and for the same reason; walking the base's own CONFSUB row instead
        # would name the base diagram that shares the topology with legs left in
        # place, which is not the one the crossed momenta filled. Per flavor,
        # since each routes to its own base/crossing. Emitted only when some
        # flavor is non-identity (it usually is not, the diagram numbering being
        # largely crossing-covariant), so most routers are unchanged.
        #
        # The base applies the same map to its multi-channel row (xgrow_map in
        # fill_crossing_replace_dict_me) and accepts it only as a permutation of
        # ITS diagrams, so a base with a different diagram count is left alone on
        # both sides -- crossing partners always have the same count, this only
        # keeps the two ends from disagreeing.
        ngraphs = len(matrix_element.get('diagrams'))
        ident_cfg = list(range(1, ngraphs + 1))
        cfg_cache = {}   # (base_index, cross) -> map; flavors often share one
        configmap = []
        for (b, iflav) in routing:
            key = (b, (iflav - 1) // len(matrix_elements[b]
                                         .get_external_flavors_with_iden()))
            if key not in cfg_cache:
                cmap = self._crossgroup_configmap(
                    matrix_element, matrix_elements[b], key[1])
                if len(matrix_elements[b].get('diagrams')) != ngraphs:
                    cmap = ident_cfg
                cfg_cache[key] = cmap
            configmap.append(cfg_cache[key])
        chan_name = None
        if any(cm != ident_cfg for cm in configmap):
            chan_name = 'XGCONF_%s' % proc_id
            decl.append('      INTEGER XCHAN')
            decl.append('      INTEGER %s(%d,%d)'
                        % (chan_name, ngraphs, len(configmap)))
            decl.append('      DATA %s /%s/' % (
                chan_name, ','.join(str(x) for col in configmap for x in col)))
        # Per-flavor base-flow -> this-subprocess-flow permutation, and whether it
        # supports the native colour reselect (see the docstring). It does when
        # every flavor's map is a bijection of the shared colour basis, which also
        # says the two flow spaces have the same size -- so the base's published
        # JAMP2 fills this subprocess's JD exactly. Anything else (a flow that is
        # not a clean colour<->anticolour bijection, an unmatchable topology, a
        # colourless ME with no flows at all) keeps the historical index relabel.
        ncol_dep = max(1, len(matrix_element.get('color_basis')))
        colmaps = []
        col_native = bool(routing)
        for (base_index, iflav) in routing:
            base_me = matrix_elements[base_index]
            cm = self._router_colmap(
                matrix_element, base_me,
                (iflav - 1) // len(base_me.get_external_flavors_with_iden()))
            colmaps.append(cm)
            if len(cm) != ncol_dep \
                    or ncol_dep != max(1, len(base_me.get('color_basis'))) \
                    or sorted(cm) != list(range(1, ncol_dep + 1)):
                col_native = False
        if col_native:
            # One helper for the whole router; the DATA is column-major (base flow
            # fastest, then flavor), matching _crossgroup_colsel_helper.
            replace_dict['smatrix_router_helper'] = self._crossgroup_colsel_helper(
                proc_id, ncol_dep, len(colmaps),
                ','.join(str(x) for cm in colmaps for x in cm),
                iproc=proc_id)
        for flav0, (base_index, iflav) in enumerate(routing):
            base_me = matrix_elements[base_index]
            nflav_base = len(base_me.get_external_flavors_with_iden())
            cross = (iflav - 1) // nflav_base
            colmap = colmaps[flav0]
            kw = 'IF' if flav0 == 0 else 'ELSE IF'
            dispatch.append('      %s (IFLAV.EQ.%d) THEN' % (kw, flav0 + 1))
            chan = 'channel'
            if chan_name:
                # A config this subprocess has no diagram for gives CHANNEL=0;
                # leave it alone (the base's own multi-channel block already
                # handles what it gets) rather than indexing outside the table.
                chan = 'XCHAN'
                dispatch += [
                    '        XCHAN = channel',
                    '        IF (channel.GE.1.AND.channel.LE.%d) XCHAN ='
                    ' %s(channel,%d)' % (ngraphs, chan_name, flav0 + 1)]
            dispatch.append(
                '        CALL SMATRIX%d(P, %d, RHEL, RCOL, %s, IVEC, ANS,'
                ' IHEL, ICOL)' % (base_index + 1, iflav, chan))
            perm_called = False
            # Encode the crossed helicity code (skip cross 0 = identity).
            if cross != 0:
                encode_used = True
                perm_called = True
                if base_index not in baked_nhs:
                    _bmax, bst_lines = self._helicity_state_table(
                        base_me, 'XBST%d' % (base_index + 1))
                    decl.extend(bst_lines)
                    baked_nhs[base_index] = True
                dispatch.append(self._crossed_helicity_relabel(
                    base_index + 1, str(iflav), 'IHEL'))
            if col_native:
                # Discard the base's ICOL entirely and reselect in this
                # subprocess's own flow space, with its own ICOLAMP row -- the
                # base's pick was masked with the base's row and can name a flow
                # this subprocess would never emit. Unconditional: an identity
                # colmap only says the two flow ORDERS agree, it says nothing
                # about the two masks, and it is precisely the identity-colmap
                # routers whose masks were found to disagree.
                dispatch.append('        CALL XG_SELCOL%s(RCOL, %d, IVEC, ICOL)'
                                % (proc_id, flav0 + 1))
                continue
            # Fallback: no usable per-flavor bijection, so keep the historical
            # index relabel of the base's own selection. Skip it when the orders
            # already agree (identity map).
            if not (colmap and colmap != list(range(1, len(colmap) + 1))):
                continue
            base_col = self._color_code_tables(base_me)
            if (dep_col and base_col
                    and len(base_col[1]) == len(dep_col[1])
                    and len(base_col[2]) == len(dep_col[2])):
                # Canonical route: translate through the colour-flow CODE.
                # Decode the base's code into its connections, relabel the legs
                # with the crossing-table row -- a slot of this subprocess to
                # the base leg it is fed to (XPINV, D), a base leg back to its
                # slot here (XPERM, B = D^-1) -- re-encode in this subprocess's
                # slot order and look the result up in its own code table. The
                # tables are per-ME (shared by every crossing of the same base),
                # where COLMAP was one array per base-flavor pair.
                col_used = True
                if base_index not in baked_col:
                    bcode, bcs, bas = base_col
                    names = ('XCCD%d' % (base_index + 1),
                             'XCCS%d' % (base_index + 1),
                             'XCAS%d' % (base_index + 1))
                    for nm, vals in zip(names, (bcode, bcs, bas)):
                        decl.append('      INTEGER %s(%d)' % (nm, len(vals)))
                        decl.append('      DATA %s /%s/' % (
                            nm, ','.join(str(x) for x in vals)))
                    baked_col[base_index] = names
                cdn, csn, asn = baked_col[base_index]
                ns = len(dep_col[1])
                if not perm_called:
                    dispatch.append(
                        '        CALL CR%d_GET_CROSS_PINV(%d, XPINV, XSGNI,'
                        ' XDUMF)' % (base_index + 1, iflav))
                    encode_used = True
                dispatch.append(
                    '        CALL CR%d_GET_CROSS_PERM(%d, XPERM, XSGN, XDUMF)'
                    % (base_index + 1, iflav))
                dispatch += [
                    '        IF (ICOL.GE.1.AND.ICOL.LE.%d) THEN' % len(colmap),
                    '          XCBAS = %s(ICOL)' % cdn,
                    '          XCNEW = 0',
                    '          DO XCI=1,%d' % ns,
                    '            XCL = XPINV(XDCS(XCI))',
                    '            XCJ = 1',
                    '            DO XCK=1,%d' % ns,
                    '              IF (%s(XCK).EQ.XCL) XCJ = XCK' % csn,
                    '            ENDDO',
                    '            XCD = MOD(XCBAS / %d**(XCJ-1), %d)' % (ns, ns),
                    '            XCL = XPERM(%s(XCD+1))' % asn,
                    '            DO XCK=1,%d' % ns,
                    '              IF (XDAS(XCK).EQ.XCL) XCD = XCK-1',
                    '            ENDDO',
                    '            XCNEW = XCNEW + XCD * %d**(XCI-1)' % ns,
                    '          ENDDO',
                    '          DO XCK=1,%d' % len(dep_col[0]),
                    '            IF (XDCD(XCK).EQ.XCNEW) ICOL = XCK',
                    '          ENDDO',
                    '        ENDIF',
                ]
            else:
                # No usable code (no colour basis, or a flow that is not a
                # clean colour<->anticolour bijection): keep the explicit map.
                cname = 'COLMAP_%s_%d' % (proc_id, flav0 + 1)
                decl.append('      INTEGER %s(%d)' % (cname, len(colmap)))
                decl.append('      DATA %s /%s/' % (
                    cname, ','.join(str(x) for x in colmap)))
                dispatch.append('        IF (ICOL.GE.1.AND.ICOL.LE.%d)'
                                ' ICOL = %s(ICOL)' % (len(colmap), cname))
        if dispatch:
            dispatch.append('      ENDIF')
            # every router flavor is a crossed call, which the base returns
            # unnormalised: divide by this subprocess's own denominator for
            # its event row (XG_DEN)
            dispatch.append('      ANS = ANS / XG_DEN%s(IFLAV)' % proc_id)
            decl.append('      DOUBLE PRECISION XG_DEN%s' % proc_id)
        if col_used:
            dcode, dcs, das = dep_col
            for nm, vals in (('XDCD', dcode), ('XDCS', dcs), ('XDAS', das)):
                decl = ['      INTEGER %s(%d)' % (nm, len(vals)),
                        '      DATA %s /%s/' % (
                            nm, ','.join(str(x) for x in vals))] + decl
            decl = ['      INTEGER XCI, XCJ, XCK, XCD, XCL, XCNEW, XCBAS'] \
                + decl
        if encode_used:
            _dmax, dst_lines = self._helicity_state_table(matrix_element,
                                                          'XDST')
            decl = ['      INTEGER XPERM(NEXTERNAL), XSGN(NEXTERNAL), XDUMF',
                    '      INTEGER XPINV(NEXTERNAL), XSGNI(NEXTERNAL)',
                    '      INTEGER XBDIG(NEXTERNAL), XHR, XHK, XHV, XHD, XHJ'] \
                + dst_lines + decl
        replace_dict['smatrix_router_decl'] = '\n'.join(decl)
        replace_dict['smatrix_router_dispatch'] = '\n'.join(dispatch)
        replace_dict.setdefault('smatrix_router_helper', '')
        if dispatch:
            replace_dict['smatrix_router_helper'] += '\n' + \
                self._crossed_caller_denominator(matrix_element, proc_id)
        tpl = open(pjoin(_file_path, 'iolibs', 'template_files',
                         'matrix_madevent_group_router_v4.inc')).read()
        writer.writelines(misc.apply_template(tpl, replace_dict))
        # Router adds no new matrix-element calls; report the module's own color
        # count so the group's maxflow sizing stays an upper bound.
        calls, ncolor = replace_dict['return_value']
        return 0, ncolor

    #===========================================================================
    # generate_subprocess_directory
    #===========================================================================
    def generate_subprocess_directory(self, subproc_group,
                                         fortran_model,
                                         group_number,
                                         second_exporter=None,
                                         second_helas=None):
        """Generate the Pn directory for a subprocess group in MadEvent,
        including the necessary matrix_N.f files, configs.inc and various
        other helper files."""

        assert isinstance(subproc_group, group_subprocs.SubProcessGroup), \
                                      "subproc_group object not SubProcessGroup"
        

        if not self.model:
            self.model = subproc_group.get('matrix_elements')[0].\
                         get('processes')[0].get('model')


        cwd = os.getcwd()
        path = pjoin(self.dir_path, 'SubProcesses')
        
        os.chdir(path)
        pathdir = os.getcwd()

        # Create the directory PN in the specified path
        subprocdir = "P%d_%s" % (subproc_group.get('number'),
                                 subproc_group.get('name'))
        try:
            os.mkdir(subprocdir)
        except os.error as error:
            logger.warning(error.strerror + " " + subprocdir)

        try:
            os.chdir(subprocdir)
        except os.error:
            logger.error('Could not cd to directory %s' % subprocdir)
            return 0
        logger.info('Creating files in directory %s' % subprocdir)

        # Create the matrix.f files, auto_dsig.f files and all inc files
        # for all subprocesses in the group

        maxamps = 0
        maxflows = 0
        tot_calls = 0

        matrix_elements = subproc_group.get('matrix_elements')

        # A group of bound-state processes: every ME of the group has the same
        # number of (P-wave) bound states, which fixes the HELAS library and
        # the template (see write_matrix_element_v4). Set for every group, so
        # that nothing is inherited from the group written before.
        contains_onia = matrix_elements[0].get_nonia() > 0
        aloha.dual_mode = matrix_elements[0].get_npwave() if contains_onia else 0
        if contains_onia:
            self.opt['hel_recycling'] = False

        # Add the driver.f, all grouped ME's must share the same number of 
        # helicity configuration
        ncomb = matrix_elements[0].get_helicity_combinations()
        for me in matrix_elements[1:]:
            if ncomb!=me.get_helicity_combinations():
                raise MadGraph5Error("All grouped processes must share the "+\
                                       "same number of helicity configurations.")                

        filename = 'driver.f'
        self.write_driver(writers.FortranWriter(filename),ncomb,
                                  n_grouped_proc=len(matrix_elements), v5=self.opt['v5_model'], onia=contains_onia)

        try:
            self.proc_characteristic['hel_recycling'] = self.opt['hel_recycling']
        except KeyError:
            self.proc_characteristic['hel_recycling'] = False
            self.opt['hel_recycling'] = False

        # Crossing merge: partition the group's matrix elements so that a base
        # subprocess keeps its own (crossing-aware) matrix element and the others
        # -- whose every flavor is a crossing of a base flavor -- get only a
        # light router matrix<i>.f that dispatches to the base SMATRIX with the
        # crossed FLAV_IDX (see partition_crossing_classes / the router template).
        group_use_crossing = (
            self.opt.get('use_crossing', True)
            and not any(self.breaks_crossing_symmetry(proc)
                        for me in matrix_elements
                        for proc in me.get('processes')))
        if group_use_crossing:
            crossing_bases, crossing_routing = \
                self.partition_crossing_classes(matrix_elements, commit=True)
            crossing_bases = set(crossing_bases)
            # A base that actually serves a router must publish its per-flow JAMP2
            # (COMMON/TO_XG_JAMP2), so the router can reselect colour with its OWN
            # ICOLAMP row instead of relabelling the base's masked pick -- see the
            # XG_SELCOL call in write_matrix_router_file. Recorded before the write
            # loop below, since a base can be written before or after its routers.
            # Deliberately NOT merged into _crossgroup_base_mes: that set also
            # drives the Track-B-only XGROW multi-channel row, which a within-group
            # base must not get.
            router_bases = getattr(self, '_router_base_mes', None)
            if router_bases is None:
                router_bases = self._router_base_mes = set()
            for idep, route in enumerate(crossing_routing or []):
                if route is None or idep in crossing_bases:
                    continue
                for (base_index, _iflav) in route:
                    router_bases.add(id(matrix_elements[base_index]))
            # Flag the run interface that this output relies on crossing: a shared
            # matrix element is reused across physically distinct (crossed) initial
            # states. That is fine for the unpolarised proton PDFs, but it is NOT
            # compatible with per-beam polarisation or the EVA luminosity, which
            # depend on the actual beam particle. Tag the limitation only when
            # crossing is materially applied (a router, or a base that evaluates a
            # cross>0 flavor), so ordinary polarised runs are not blocked for
            # nothing. check_card_consistency turns this into a clear error.
            crossing_applied = len(crossing_bases) < len(matrix_elements) or any(
                (iflav - 1) // len(matrix_elements[base_index]
                                   .get_external_flavors_with_iden()) > 0
                for route in crossing_routing if route is not None
                for (base_index, iflav) in route)
            if crossing_applied and \
               'crossing' not in self.proc_characteristic['limitations']:
                self.proc_characteristic['limitations'].append('crossing')
            # Mark each base a router sends calls to as shared by a crossing
            # (crossgroup_shared.dat): with helicity recycling the call enters
            # the base's matrix<b>_optim.f, whose helicity rows are baked, so they
            # must cover the router's rows too. Those come from the scan itself:
            # the router calls the base inside this directory's own helicity
            # survey, which reports the rows it evaluates under the base's index.
            for idep, route in enumerate(crossing_routing or []):
                if route is None or idep in crossing_bases:
                    continue
                for (base_index, iflav) in route:
                    self._crossgroup_shared.setdefault(
                        subprocdir, {}).setdefault(base_index + 1, set())
        else:
            crossing_bases, crossing_routing = None, None
        # Per base: {crossing -> (dependent proc_id, dep-diagram -> base-diagram
        # map)}. The base's multi-channel loop needs both to weight a routed call
        # correctly -- the row says which configs to enumerate (they pair with
        # GET_CHANNEL_CUT on the dependent's momenta), the map turns each of that
        # subprocess's diagrams into the AMP2 slot the crossed evaluation filled.
        # See fill_crossing_replace_dict_me.
        base_xgrow = {}
        if crossing_routing is not None:
            cfg_cache = {}
            for idep, route in enumerate(crossing_routing):
                if route is None or idep in crossing_bases:
                    continue
                for (base_index, iflav) in route:
                    base_me = matrix_elements[base_index]
                    cross = (iflav - 1) // len(
                        base_me.get_external_flavors_with_iden())
                    if not cross:
                        continue
                    key = (idep, base_index, cross)
                    if key not in cfg_cache:
                        cfg_cache[key] = self._crossgroup_configmap(
                            matrix_elements[idep], base_me, cross)
                    base_xgrow.setdefault(base_index, {})[cross] = (
                        idep + 1, cfg_cache[key])

        def _xgrow_kw(ime):
            """Crossing kwargs for this subprocess, or nothing at all.

            Only a Track-A base that actually has a crossed subprocess routed to
            it needs the multi-channel row map. Everything else goes through an
            exporter whose write_matrix_element_v4 does not take the crossing
            kwargs -- notably the loop-induced one, and a loop-induced matrix
            element never crosses anyway (see the perturbative gate in
            generate_matrix_elements) -- so handing it the kwarg is a TypeError.
            """
            xg = base_xgrow.get(ime)
            return {'xgrow_map': xg} if xg else {}

        for ime, matrix_element in \
                enumerate(matrix_elements):
            crossgroup = self._crossgroup.get((group_number, ime))
            if crossgroup is not None:
                # Cross-group dependent (Track B): this subprocess's matrix
                # element is a crossing of a base group's, in another P directory.
                # It generates NO matrix element of its own -- it symlinks the
                # base group's compiled crossing-aware SMATRIX (built once there)
                # and its auto_dsig routes to it with the crossed FLAV_IDX. Only
                # the flavor table (for the PDF) and phase space stay local.
                for fname in self._crossgroup_base_files(crossgroup['base_proc_id']):
                    ln(pjoin('..', crossgroup['base_dir'], fname), log=False)
                # Reuse the base group's COMPILED objects (do not recompile the
                # symlinked source): crossgroup.mk (included by the shared makefile)
                # symlinks matrix<b>_{orig,optim}.o from the base dir, building them
                # there first. Also record the dir pair for the parallel top-level
                # makefile written at finalize.
                self.write_crossgroup_mk(crossgroup['base_dir'],
                                         crossgroup['base_proc_id'])
                self._crossgroup_dirs.append((subprocdir, crossgroup['base_dir']))
                # Record that this directory routes through the base: its own
                # helicity survey (which calls the base's matrix element at the
                # crossed kinematics) gives the rows the base's recycled optim
                # must also cover (crossgroup_shared.dat, read by gen_ximprove).
                self._crossgroup_shared.setdefault(
                    crossgroup['base_dir'], {}).setdefault(
                    crossgroup['base_proc_id'], set()).add(subprocdir)
                # ncolor for maxflow sizing: crossing preserves the colour basis,
                # so the dependent's own count is the base's. writer=None writes
                # nothing, it only returns the flavor/colour bookkeeping.
                rd = self.write_matrix_element_v4(
                    None, matrix_element, fortran_model, proc_id=str(ime+1),
                    config_map=subproc_group.get('diagram_maps')[ime],
                    subproc_number=group_number)
                calls, ncolor = 0, rd['return_value'][1]
            elif crossing_routing is not None and ime not in crossing_bases:
                # A router shares a base's matrix element and holds no helicities
                # to recycle. Name it matrix<i>_router.f so the makefile globs it
                # into both build targets while gen_ximprove (which recycles
                # matrix*_orig.f) leaves it alone.
                filename = 'matrix%d_router.f' % (ime+1)
                calls, ncolor = self.write_matrix_router_file(
                    writers.FortranWriter(filename), matrix_element,
                    fortran_model, proc_id=str(ime+1),
                    config_map=subproc_group.get('diagram_maps')[ime],
                    subproc_number=group_number,
                    routing=crossing_routing[ime],
                    matrix_elements=matrix_elements)
            elif self.opt['hel_recycling']:
                filename = 'matrix%d_orig.f' % (ime+1)
                replace_dict = self.write_matrix_element_v4(None,
                                matrix_element,
                                fortran_model,
                                proc_id=str(ime+1),
                                config_map=subproc_group.get('diagram_maps')[ime],
                                subproc_number=group_number,
                                **_xgrow_kw(ime))
                calls,ncolor = replace_dict['return_value']
                # Emit the HELAS call sequence as matrix<i>_origamp<k>.f, one
                # subroutine per amp_chunk_size statements, and leave the calls
                # to them in MATRIX<i>. Short sequences stay inline, so nothing
                # below the high-multiplicity threshold changes at all.
                self.write_amp_chunk_files(replace_dict, str(ime+1))
                tfile = open(replace_dict['template_file']).read()
                file = misc.apply_template(tfile, replace_dict)
                # Add the split orders helper functions.
                file = file + '\n' + misc.apply_template(
                    open(replace_dict['template_file2']).read(), replace_dict)
                # Write the file
                writer = writers.FortranWriter(filename)
                writer.writelines(file)

                #
                # write the dedicated template for helicity recycling
                #
                tfile = open(replace_dict['template_file'].replace('.inc',"_hel.inc")).read()
                file = misc.apply_template(tfile, replace_dict)
                # Add the split orders helper functions.
                file = file + '\n' + misc.apply_template(
                    open(replace_dict['template_file2']).read(), replace_dict)
                # Write the file
                writer = writers.FortranWriter('template_matrix%d.f' % (ime+1))
                writer.uniformcase = False
                writer.writelines(file)

                # ... and the template hel_recycle renders the unrolled call
                # sequence into, one file per chunk, the same way.
                self.write_amp_chunk_template(replace_dict, ime+1)

                
                
                
            else:
                filename = 'matrix%d.f' % (ime+1)
                calls, ncolor = \
                   self.write_matrix_element_v4(writers.FortranWriter(filename),
                                matrix_element,
                                fortran_model,
                                proc_id=str(ime+1),
                                config_map=subproc_group.get('diagram_maps')[ime],
                                subproc_number=group_number,
                                **_xgrow_kw(ime))

            if second_exporter:
                process_exporter_cpp = second_exporter.oneprocessclass(matrix_element,second_helas, prefix=ime)
                dirpath = '.'
                with misc.chdir(dirpath):
                    logger.info('Creating files in directory %s' % dirpath)
                    process_exporter_cpp.path = dirpath
                    # Create the process .h and .cc files
                    process_exporter_cpp.generate_process_files_madevent(proc_id=str(ime+1),
                                        config_map=subproc_group.get('diagram_maps')[ime], 
                                        subproc_number=group_number)
                    for file in second_exporter.to_link_in_P:
                        ln('../%s' % file)    
                # second_exporter.write_matrix_element_madevent(ime,
                #                 matrix_element,
                #                 second_helas,
                #                 proc_id=str(ime+1),
                #                 config_map=subproc_group.get('diagram_maps')[ime],
                #                 subproc_number=group_number
                # )


            filename = 'auto_dsig%d.f' % (ime+1)
            self.write_auto_dsig_file(writers.FortranWriter(filename),
                                 matrix_element,
                                 str(ime+1),
                                 crossgroup=crossgroup)

            # Keep track of needed quantities
            tot_calls += int(calls)
            maxflows = max(maxflows, ncolor)
            maxamps = max(maxamps, len(matrix_element.get('diagrams')))

            # Draw diagrams
            if not 'noeps' in self.opt['output_options'] or self.opt['output_options']['noeps'] != 'True':
                filename = "matrix%d.ps" % (ime+1)
                plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                                                        get('diagrams'),
                                                  filename,
                                                  model = \
                                                    matrix_element.get('processes')[0].\
                                                                           get('model'),
                                                  amplitude=True)
                logger.info("Generating Feynman diagrams for " + \
                             matrix_element.get('processes')[0].nice_string())
                plot.draw()

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()
        nonia = matrix_element.get_nonia()

        # Generate a list of diagrams corresponding to each configuration
        # [[d1, d2, ...,dn],...] where 1,2,...,n is the subprocess number
        # If a subprocess has no diagrams for this config, the number is 0
        subproc_diagrams_for_config = subproc_group.get('diagrams_for_configs')

        filename = 'auto_dsig.f'
        self.write_super_auto_dsig_file(writers.FortranWriter(filename),
                                   subproc_group, group_number)

        filename = 'coloramps.inc'
        self.write_coloramps_file(writers.FortranWriter(filename),
                                   subproc_diagrams_for_config,
                                   maxflows,
                                   matrix_elements)

        filename = 'config_subproc_map.inc'
        self.write_config_subproc_map_file(writers.FortranWriter(filename),
                                           subproc_diagrams_for_config)

        filename = 'configs.inc'
        nconfigs, (s_and_t_channels, nqcd_list) = self.write_configs_file(\
            writers.FortranWriter(filename),
            subproc_group,
            subproc_diagrams_for_config)

        filename = 'config_nqcd.inc'
        self.write_config_nqcd_file(writers.FortranWriter(filename),
                                    nqcd_list)

        filename = 'decayBW.inc'
        self.write_decayBW_file(writers.FortranWriter(filename),
                           s_and_t_channels,nexternal,nonia)

        filename = 'dname.mg'
        self.write_dname_file(writers.FortranWriter(filename),
                         subprocdir)

        filename = 'iproc.dat'
        self.write_iproc_file(writers.FortranWriter(filename),
                         group_number)

        filename = 'leshouche.inc'
        self.write_leshouche_file(writers.FortranWriter(filename),
                                   subproc_group)

        filename = 'colorflow.inc'
        self.write_colorflow_file(writers.FortranWriter(filename),
                                   subproc_group)

        filename = 'maxamps.inc'
        # get number of non identical flavor for each matrix element file
        #for me in matrix_elements:
            #misc.sprint(me.get_external_flavors_with_iden())
            #misc.sprint(me.get_nb_flavors())
        #misc.sprint([me.get_nb_flavors() for me in matrix_elements])

        nb_flavor_per_proc = [me.get_nb_flavors() for me in matrix_elements]
        #misc.sprint(os.getcwd(), nb_flavor_per_proc)
        self.write_maxamps_file(writers.FortranWriter(filename),
                           maxamps,
                           maxflows,
                           max(nb_flavor_per_proc),
                           max([me.get_nb_flavors() for me in \
                                matrix_elements]), # THis is max(flavor*process) 
                           len(matrix_elements))

        # Note that mg.sym is not relevant for this case
        filename = 'mg.sym'
        self.write_default_mg_sym_file(writers.FortranWriter(filename))

        filename = 'mirrorprocs.inc'
        self.write_mirrorprocs(writers.FortranWriter(filename),
                          subproc_group)

        filename = 'ncombs.inc'
        self.write_ncombs_file(writers.FortranWriter(filename),
                          nexternal)

        filename = 'nexternal.inc'
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = 'ngraphs.inc'
        self.write_ngraphs_file(writers.FortranWriter(filename),
                           nconfigs)

        filename = 'pmass.inc'
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        if matrix_element.get_nonia()>0:
            filename = 'onia.inc'
            self.write_onia_file(writers.FortranWriter(filename),
                             matrix_element)

            npwave = matrix_element.get_npwave()
            if npwave>0:
                helas_dir = pjoin(self.dir_path, 'Source', 'DHELAS')
                try:
                    helas_dir_copy = pjoin(self.dir_path, 'Source', 'DHELAS%s'%(npwave))
                    # copy once: a copy onto an existing directory nests into it
                    if not os.path.isdir(helas_dir_copy):
                        cp(helas_dir,helas_dir_copy)
                    filename = pjoin(helas_dir_copy, 'dual_opts.inc')
                    self.write_dual_opts_file(writers.FortranWriter(filename),
                                matrix_element)
                except FileExistsError:
                    pass

            filename = 'pmassonia.inc'
            self.write_pmassonia_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = 'props.inc'
        self.write_props_file(writers.FortranWriter(filename),
                         matrix_element,
                         s_and_t_channels)

        filename = 'processes.dat'
        files.write_to_file(filename,
                            self.write_processes_file,
                            subproc_group)

        # Find config symmetries and permutations
        symmetry, perms, ident_perms = \
                  diagram_symmetry.find_symmetry(subproc_group)

        filename = 'symswap.inc'
        self.write_symswap_file(writers.FortranWriter(filename),
                                ident_perms)

        filename = 'symfact_orig.dat'
        self.write_symfact_file(open(filename, 'w'), symmetry)
        
        # check consistency
        for i, sym_fact in enumerate(symmetry):
            
            if sym_fact >= 0:
                continue
            if nqcd_list[i] != nqcd_list[abs(sym_fact)-1]:
                misc.sprint(i, sym_fact, nqcd_list[i], nqcd_list[abs(sym_fact)])
                raise Exception("identical diagram with different QCD powwer")
        

        filename = 'symperms.inc'
        self.write_symperms_file(writers.FortranWriter(filename),
                           perms)

        # Generate jpgs -> pass in make_html
        #os.system(pjoin('..', '..', 'bin', 'gen_jpeg-pl'))


        directory, library = self.helas_suffixes(matrix_element)
        self.record_gauge_of_dir(matrix_element, pjoin(pathdir, subprocdir))
        if directory:
            path1 = pjoin(pathdir,'makefile')
            path2 = pjoin(pathdir,subprocdir,'makefile')
            with open(path1, "r") as f:
                content = f.readlines()
            with open(path2, "w") as f:
                for line in content:
                    l = line.replace('dhelas','dhelas'+library).replace('DHELAS','DHELAS'+directory)
                    f.write(l)
                    if 'make_opts' in line:
                        f.write('MATRIX_FLAG += -I../../Source/DHELAS%s\n'%directory)
            self.link_files_in_SubProcess(pjoin(pathdir,subprocdir), False)
        else:
            self.link_files_in_SubProcess(pjoin(pathdir,subprocdir))

        #import nexternal/leshouch in Source
        ln('nexternal.inc', '../../Source', log=False)
        ln('leshouche.inc', '../../Source', log=False)
        ln('maxamps.inc', '../../Source', log=False)

        if second_exporter:
            tmp = locals()
            del tmp['self']
            process_exporter_cpp.generate_subprocess_directory_end(**tmp) 

        # Return to SubProcesses dir)
        os.chdir(pathdir)

        # Add subprocess to subproc.mg
        filename = 'subproc.mg'
        files.append_to_file(filename,
                             self.write_subproc,
                             subprocdir)

        # Return to original dir
        os.chdir(cwd)

        if not tot_calls:
            tot_calls = 0
        return tot_calls

    #===========================================================================
    # write_super_auto_dsig_file
    #===========================================================================
    def write_super_auto_dsig_file(self, writer, subproc_group,
                                   group_number=None):
        """Write the auto_dsig.f file selecting between the subprocesses
        in subprocess group mode"""

        replace_dict = {}

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        matrix_elements = subproc_group.get('matrix_elements')

        # Extract process info lines
        process_lines = '\n'.join([self.get_process_info_lines(me) for me in \
                                   matrix_elements])
        replace_dict['process_lines'] = process_lines

        nexternal, ninitial = matrix_elements[0].get_nexternal_ninitial()
        replace_dict['nexternal'] = nexternal

        replace_dict['nsprocs'] = 2*len(matrix_elements)

        # Generate dsig definition line
        dsig_def_line = "DOUBLE PRECISION " + \
                        ",".join(["DSIG%d" % (iproc + 1) for iproc in \
                                  range(len(matrix_elements))])
        replace_dict["dsig_def_line"] = dsig_def_line

        # Generate dsig process lines
        call_dsig_proc_lines = []
        call_dsig_proc_lines_vec = []
        for iproc in range(len(matrix_elements)):
            data = {"num": iproc + 1,
                 "proc": matrix_elements[iproc].get('processes')[0].base_string()}
            call_dsig_proc_lines.append(\
                "IF(IPROC.EQ.%(num)d) DSIGPROC=DSIG%(num)d(P1,IFLAV,WGT,IMODE) ! %(proc)s" % data
                )
            call_dsig_proc_lines_vec.append(\
                "IF(IPROC.EQ.%(num)d) CALL DSIG%(num)d_VEC(ALL_P1,ALL_XBK,ALL_Q2FACT,ALL_CM_RAP,ALL_WGT,IMODE,ALL_OUT,SYMCONF, CONFSUB,ICONF_VEC,IMIRROR_VEC,IFLAV_VEC,VECSIZE_USED) ! %(proc)s" % data
                )

        replace_dict['call_dsig_proc_lines'] = "\n".join(call_dsig_proc_lines)
        replace_dict['call_dsig_proc_lines_vec'] = "\n".join(call_dsig_proc_lines_vec)

        ncomb=matrix_elements[0].get_helicity_combinations()
        replace_dict['read_write_good_hel'] = self.read_write_good_hel(ncomb)

        s1,s2 = matrix_elements[0].get_spin_state_initial()
        replace_dict['nb_spin_state1'] = s1
        replace_dict['nb_spin_state2'] = s2
        
        printzeroamp = []
        for iproc in range(len(matrix_elements)):
            printzeroamp.append(\
                # PRINT_ZERO_AMP_<n> is the reporter defined by the matrix
                # template; PRINT_ZERO_AMP<n> (no underscore) is the empty stub
                # auto_dsig_v4.inc emits.  Calling the stub silently disabled
                # the whole hel_zeroamp optimisation.
                "        call print_zero_amp_%i()" % ( iproc + 1))
        replace_dict['print_zero_amp'] = "\n".join(printzeroamp)
        
        
        get_nhel = []
        for iproc in range(len(matrix_elements)):
            get_nhel.append("   integer get_nhel%i   " %(iproc+1) )
            if iproc == 0:
                get_helicity = [' if(iproc.eq.1)then']
            else: 
                get_helicity.append(' elseif(iproc.eq.%s)then' % (iproc+1))
            get_helicity.append("   do i=1,nexternal")
            get_helicity.append(
                "        nhel(i) = get_nhel%i(ihel,i)" % ( iproc + 1))
            get_helicity.append("enddo")
            get_helicity += self.get_unknown_helicity_lines(
                                                      matrix_elements[iproc])
        get_helicity.append(" endif" ) 

        replace_dict['call_to_local_get_helicities'] = "\n".join(get_helicity)
        replace_dict['definition_of_local_get_nhel'] = "\n".join(get_nhel)

        # Generate get_flavor dispatch for the grouped case
        # Each subprocess has its own GET_FLAVOR<N> subroutine (from matrix element template)
        # The wrapper get_flavor(iflav, iproc, flavor) dispatches based on iproc
        # A cross-group dependent (Track B) links the base's matrix object, so
        # its GET_FLAVOR<n> is the base's (base leg order): the clustering scale
        # (setclscales/cluster) then pairs the wrong legs and every config with
        # a gluon joining two final-state gluons fails. Read the dependent's own
        # table instead (the DSIG_XGFLAV its auto_dsig<n>.f uses for the PDF).
        get_flavor_decl = []
        get_flavor_call = []
        crossgroup = getattr(self, '_crossgroup', None) or {}
        for iproc in range(len(matrix_elements)):
            routed = group_number is not None and \
                     (group_number, iproc) in crossgroup
            if routed:
                get_flavor_decl.extend(self._crossgroup_flavor_data(
                    matrix_elements[iproc], 'XGFLAV%i' % (iproc + 1)))
            else:
                get_flavor_decl.append("   external get_flavor%i" % (iproc + 1))
            if iproc == 0:
                get_flavor_call.append(' if(iproc.eq.1)then')
            else:
                get_flavor_call.append(' elseif(iproc.eq.%d)then' % (iproc + 1))
            if routed:
                get_flavor_call.append("   flavor(:) = xgflav%i(:, iflav)"
                                       % (iproc + 1))
            else:
                get_flavor_call.append("   call get_flavor%i(iflav, flavor)"
                                       % (iproc + 1))
        get_flavor_call.append(' endif')

        replace_dict['call_to_local_get_flavor'] = "\n".join(get_flavor_call)
        replace_dict['definition_of_local_get_flavor'] = "\n".join(get_flavor_decl)

        if writer:
            file = open(pjoin(_file_path, \
                       'iolibs/template_files/super_auto_dsig_group_v4.inc')).read()
            file = file % replace_dict
            file += self.write_xgrow_routines(subproc_group, group_number)

            # Write the file
            writer.writelines(file)
        else:
            return replace_dict

    def write_xgrow_routines(self, subproc_group, group_number):
        """Per-directory bodies of the XGROW<b> helpers a cross-group (Track B)
        base SMATRIX calls for its multi-channel row (see the me_confsub_j fill).

        The base's compiled matrix<b> object is symlinked into every dependent P
        directory, so it cannot carry the row itself: the row belongs to the
        subprocess the call is FOR, and that subprocess's CONFSUB lives in ITS
        directory. Each directory therefore links its own XGROW<b>, resolved by
        the linker exactly like genps.o (which is why GET_CHANNEL_CUT(P, I) in
        the shared object already means the *dependent's* config I).

        * where the base is generated -- the identity: our own CONFSUB row. Only
          cross 0 ever reaches it (a Track-B base group has no within-group
          router, so its own auto_dsig calls it with a plain FLAV_IDX).
        * in a dependent's directory -- the routed subprocess's own CONFSUB row,
          each of its diagrams mapped to the base AMP2 slot the crossed
          evaluation filled (_crossgroup_configmap, the same map its auto_dsig
          uses for DSIG_XGCONFIG).

        Emitted here because auto_dsig.f is the one file written exactly once per
        P directory, so a base serving several dependents in one directory still
        gets a single definition.
        """
        if group_number is None or not getattr(self, '_crossgroup', None):
            return ''
        mes = subproc_group.get('matrix_elements')
        routines, seen = [], {}
        # Bases generated in this directory: identity row.
        base_ids = getattr(self, '_crossgroup_base_mes', set())
        for ime, me in enumerate(mes):
            if id(me) in base_ids:
                seen[ime + 1] = 'base'
                routines.append(
                    '\n      SUBROUTINE XGROW%(b)d(CROSS, XGJ)\n'
                    'C     Multi-channel row of SMATRIX%(b)d in the directory it\n'
                    'C     is generated in: its own. CROSS is always 0 here.\n'
                    '      IMPLICIT NONE\n'
                    "      INCLUDE 'maxamps.inc'\n"
                    "      INCLUDE 'maxconfigs.inc'\n"
                    '      INTEGER CROSS, XGJ(LMAXCONFIGS), I\n'
                    '      INTEGER CONFSUB(MAXSPROC,LMAXCONFIGS)\n'
                    "      INCLUDE 'config_subproc_map.inc'\n"
                    '      DO I=1,LMAXCONFIGS\n'
                    '        XGJ(I) = CONFSUB(%(b)d, I)\n'
                    '      ENDDO\n'
                    '      RETURN\n'
                    '      END\n' % {'b': ime + 1})
        # Dependents routed out of this directory: their own row, remapped.
        by_base = {}
        for ime, me in enumerate(mes):
            cg = self._crossgroup.get((group_number, ime))
            if cg is None:
                continue
            base_me = cg['base_me']
            nflav_base = len(base_me.get_external_flavors_with_iden())
            ngraphs_b = len(base_me.get('diagrams'))
            nxc = len(self.madevent_crossing_table(base_me)) - 1
            for iflav in cg['flav_idx']:
                cross = (iflav - 1) // nflav_base
                if not 1 <= cross <= nxc:
                    continue
                cmap = self._crossgroup_configmap(me, base_me, cross)
                if sorted(cmap) != list(range(1, ngraphs_b + 1)):
                    continue          # unusable map: leave the historical row
                slot = by_base.setdefault(
                    cg['base_proc_id'],
                    {'nxc': nxc, 'ng': ngraphs_b, 'cols': [], 'cross': {}})
                col = (ime + 1, tuple(cmap))
                if col not in slot['cols']:
                    slot['cols'].append(col)
                # Two subprocesses claiming the same crossing would be the same
                # crossed process; keep the first and leave the rest alone.
                slot['cross'].setdefault(cross, slot['cols'].index(col) + 2)
        for b in sorted(by_base):
            if b in seen:
                # This directory both generates SMATRIX<b> and routes to another
                # directory's SMATRIX<b>: one name, two bodies. That collision
                # already exists for SMATRIX<b> itself, so leave it alone.
                logger.warning('Cross-group crossing: SMATRIX%d is both local '
                               'and routed in one directory; keeping the '
                               'historical multi-channel row.' % b)
                continue
            s = by_base[b]
            # Column 1 is the fallback for a crossing this directory does not
            # route (unreachable in practice): the first routed subprocess's own
            # row, unmapped.
            rows = [s['cols'][0][0]] + [c[0] for c in s['cols']]
            cfgs = [list(range(0, s['ng'] + 1))]
            cfgs += [[0] + list(c[1]) for c in s['cols']]
            lines = [
                '\n      SUBROUTINE XGROW%d(CROSS, XGJ)' % b,
                'C     Multi-channel row of the symlinked SMATRIX%d for a call' % b,
                'C     routed out of THIS directory: the routed subprocess own',
                'C     CONFSUB row, each diagram mapped to the AMP2 slot the',
                'C     crossed evaluation filled.',
                '      IMPLICIT NONE',
                "      INCLUDE 'maxamps.inc'",
                "      INCLUDE 'maxconfigs.inc'",
                '      INTEGER CROSS, XGJ(LMAXCONFIGS), I, IXR',
                '      INTEGER CONFSUB(MAXSPROC,LMAXCONFIGS)',
                "      INCLUDE 'config_subproc_map.inc'",
                '      INTEGER XGCOL(0:%d)' % s['nxc'],
                self.format_integer_data_lines(
                    'XGCOL', [s['cross'].get(c, 1)
                              for c in range(s['nxc'] + 1)]),
                '      INTEGER XGROWP(%d)' % len(rows),
                '      DATA XGROWP /%s/' % ','.join(str(x) for x in rows),
                '      INTEGER XGCFG(0:%d,%d)' % (s['ng'], len(cfgs))]
            for icol, col in enumerate(cfgs):
                for st in range(0, len(col), 10):
                    chunk = col[st:st + 10]
                    lines.append('      DATA (XGCFG(I,%d),I=%d,%d) /%s/'
                                 % (icol + 1, st, st + len(chunk) - 1,
                                    ','.join(str(v) for v in chunk)))
            lines += ['      IXR = 1',
                      '      IF (CROSS.GE.0.AND.CROSS.LE.%d) IXR = XGCOL(CROSS)'
                      % s['nxc'],
                      '      DO I=1,LMAXCONFIGS',
                      '        XGJ(I) = XGCFG(CONFSUB(XGROWP(IXR), I), IXR)',
                      '      ENDDO',
                      '      RETURN',
                      '      END']
            routines.append('\n'.join(lines) + '\n')
        return ''.join(routines)
        
    #===========================================================================
    # write_mirrorprocs
    #===========================================================================
    def write_mirrorprocs(self, writer, subproc_group):
        """Write the mirrorprocs.inc file determining which processes have
        IS mirror process in subprocess group mode."""

        lines = []
        bool_dict = {True: '.true.', False: '.false.'}
        matrix_elements = subproc_group.get('matrix_elements')
        for i, me in enumerate(matrix_elements):
            flavors = me.get_external_flavors_with_iden()
            process = me.get('processes')[0]

            # shared with the mg7 exporter (see Process.has_same_initial_multiparticle)
            same_initial_multiparticle = process.has_same_initial_multiparticle()
            if me.get('has_mirror_process'):
                lines.append("DATA (MIRRORPROCS(%i,I),I=1,%d)/%s/" % \
                            (i+1, len(flavors),
                      ",".join(['.true.' for flv in flavors])))
            elif same_initial_multiparticle:
                # If the two initial legs come from the same multiparticle
                # definition, only mixed concrete flavors need mirror calls.
                lines.append("DATA (MIRRORPROCS(%i,I),I=1,%d)/%s/" % \
                            (i+1, len(flavors),
                      ",".join([bool_dict[(flv[0][0] != flv[0][1])] for flv in flavors])))
            else:
                lines.append("DATA (MIRRORPROCS(%i,I),I=1,%d)/%s/" % \
                        (i+1, len(flavors),
                      ",".join(['.false.' for flv in flavors]))) 
                

        lines.append("DATA NB_FLAV /%s/" % (
                      ",".join([str(len(me.get_external_flavors_with_iden())) for \
                                me in matrix_elements])))
        # Write number of individual (identical-coupling) flavors per group per subprocess.
        # N_INDIV_FLAV(K,I) is the number of leshouche rows belonging to coupling group K
        # of matrix element I.  This is used to correctly split the per-group cross section
        # among the individual flavor entries when reporting decay widths.
        max_flav_per_proc = max(len(list(me.get_external_flavors_with_iden()))
                                for me in matrix_elements)
        for i, me in enumerate(matrix_elements):
            groups = list(me.get_external_flavors_with_iden())
            n_per_group = [len(list(g)) for g in groups]
            # Pad to max_flav_per_proc with zeros
            n_per_group += [0] * (max_flav_per_proc - len(n_per_group))
            lines.append("DATA (N_INDIV_FLAV(K,%d),K=1,%d)/%s/" % (
                i + 1, max_flav_per_proc, ",".join(str(n) for n in n_per_group)))
        # Write the file
        writer.writelines(lines)

    #===========================================================================
    # write_maxamps_file
    #===========================================================================
    def write_maxamps_file(self, writer, maxamps, maxflows, max_flav_per_proc,
                           maxproc,maxsproc):
        """Write the maxamps.inc file for MG4."""

        file = "       integer    maxamps, maxflow, maxproc, maxsproc, maxflavperproc\n"
        file = file + "parameter (maxamps=%d, maxflow=%d)\n" % \
               (maxamps, maxflows)
        file = file + "parameter (maxproc=%d, maxsproc=%d)\n" % \
               (maxproc, maxsproc)
        file += "parameter (maxflavperproc=%d)" % max_flav_per_proc

        # Write the file
        writer.writelines(file)

        return True


    #===========================================================================
    # write_addmothers
    #===========================================================================
    def write_addmothers(self, writer):
        """Write the SubProcess/addmothers.f"""

        path = pjoin(_file_path,'iolibs','template_files','addmothers.f')

        text = open(path).read() % {'iconfig': 'lconfig'}
        writer.write(text)
        
        return True


    #===========================================================================
    # write_coloramps_file
    #===========================================================================
    def write_coloramps_file(self, writer, diagrams_for_config, maxflows,
                                   matrix_elements):
        """Write the coloramps.inc file for MadEvent in Subprocess group mode"""

        # Create a map from subprocess (matrix element) to a list of
        # the diagrams corresponding to each config
        subproc_to_confdiag = self.get_confdiag_from_group_mapconfig(diagrams_for_config)
        lines = []

        for subproc in sorted(subproc_to_confdiag.keys()):
            lines.extend(self.get_icolamp_lines(subproc_to_confdiag[subproc],
                                           matrix_elements[subproc],
                                           subproc + 1))

        lines.insert(0, "logical icolamp(%d,%d,%d)" % \
                        (maxflows,
                         len(diagrams_for_config),
                         len(matrix_elements)))

        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # write_config_subproc_map_file
    #===========================================================================
    def write_config_subproc_map_file(self, writer, config_subproc_map):
        """Write the config_subproc_map.inc file for subprocess groups"""

        lines = []
        # Output only configs that have some corresponding diagrams
        iconfig = 0
        for config in config_subproc_map:
            if set(config) == set([0]):
                continue
            lines.append("DATA (CONFSUB(i,%d),i=1,%d)/%s/" % \
                         (iconfig + 1, len(config),
                          ",".join([str(i) for i in config])))
            iconfig += 1
        # Write the file
        writer.writelines(lines)

        return True

    #===========================================================================
    # read_write_good_hel
    #===========================================================================
    def read_write_good_hel(self, ncomb):
        """return the code to read/write the good_hel common_block"""    

        convert = {'ncomb' : ncomb, 'dims': self.goodhel_dims,
                   'ntry_dims': self.ntry_dims}

        output = """
        subroutine write_good_hel(stream_id)
        implicit none
        include 'maxamps.inc'
        integer stream_id
        INTEGER                 NCOMB
        PARAMETER (             NCOMB=%(ncomb)d)
        LOGICAL GOODHEL(NCOMB, %(dims)s)
        INTEGER NTRY(%(ntry_dims)s)
        common/BLOCK_GOODHEL/NTRY,GOODHEL
        write(stream_id,*) GOODHEL
        return
        end
        
        
        subroutine read_good_hel(stream_id)
        implicit none
        include 'genps.inc'
        include 'maxamps.inc'
        integer stream_id
        INTEGER                 NCOMB
        PARAMETER (             NCOMB=%(ncomb)d)
        LOGICAL GOODHEL(NCOMB, %(dims)s)
        INTEGER NTRY(%(ntry_dims)s)
        common/BLOCK_GOODHEL/NTRY,GOODHEL
        read(stream_id,*) GOODHEL
        NTRY = MAXTRIES + 1
        return
        end
        
        subroutine init_good_hel()
        implicit none
        include 'maxamps.inc'
        INTEGER                 NCOMB
        PARAMETER (             NCOMB=%(ncomb)d)
        LOGICAL GOODHEL(NCOMB, %(dims)s)
        INTEGER NTRY(%(ntry_dims)s)
        INTEGER I,J

        GOODHEL = .false.
        NTRY = 0
        end
        
        integer function get_maxsproc()
        implicit none
        include 'maxamps.inc'
        
        get_maxsproc = maxsproc
        return 
        end
                
        """ % convert
        
        return output
                           

    #===========================================================================
    # write_configs_file
    #===========================================================================
    @staticmethod
    def get_confdiag_from_group_mapconfig(config_subproc_map, subprocid=None):
            """ This is converting the  mapconfigs generated from the 
                    subproc_group.get('diagrams_for_configs')
                and convert it to a datastructure like expected from the 
                get_icolamp_lines (which does not handle grouping) 
                
                if subproc is None it returns the full output as a dictionary
                with subproc_id as key.
                if provided it returned the associated list for that subproc id.

                Static method since need to be used from cpp case as well.
            """

            subproc_to_confdiag = {}
            for config in config_subproc_map:
                for subproc, diag in enumerate(config):
                    try:
                        subproc_to_confdiag[subproc].append(diag)
                    except KeyError:
                        subproc_to_confdiag[subproc] = [diag]
                        
            if subprocid is None:
                return subproc_to_confdiag
            else:
                return subproc_to_confdiag[subprocid]

    #===========================================================================
    # write_configs_file
    #===========================================================================
    def write_configs_file(self, writer, subproc_group, diagrams_for_config):
        """Write the configs.inc file with topology information for a
        subprocess group. Use the first subprocess with a diagram for each
        configuration."""

        matrix_elements = subproc_group.get('matrix_elements')
        model = matrix_elements[0].get('processes')[0].get('model')

        diagrams = []
        config_numbers = []
        for iconfig, config in enumerate(diagrams_for_config):
            # Check if any diagrams correspond to this config
            if set(config) == set([0]):
                continue
            subproc_diags = []
            for s,d in enumerate(config):
                if d:
                    subproc_diags.append(matrix_elements[s].\
                                         get('diagrams')[d-1])
                else:
                    subproc_diags.append(None)
            diagrams.append(subproc_diags)
            config_numbers.append(iconfig + 1)

        # Extract number of external particles
        (nexternal, ninitial) = subproc_group.get_nexternal_ninitial()
        onia_pairs = matrix_elements[0].get_onia_pairs()

        # power of alpha_s per subprocess for the interference processes
        alpha_s_powers = interference_alpha_s_powers(matrix_elements)
        if len(set(p for p in alpha_s_powers if p is not None)) > 1:
            logger.warning("The interference subprocesses of %s have different "
                           "powers of alpha_s, but share the integration "
                           "channels: each channel takes the power of its first "
                           "subprocess, so the scale variations of the "
                           "systematics (off by default) would be approximate. "
                           "Generate these subprocesses with separate 'add "
                           "process' lines to avoid it."
                           % subproc_group.get('name'))
        if onia_pairs:
            return len(diagrams), \
               self.write_configs_file_from_onia_diagrams(writer, diagrams,
                                                config_numbers,
                                                nexternal, ninitial,
                                                     model,onia_pairs,
                                                alpha_s_powers=alpha_s_powers)
        else:
            return len(diagrams), \
               self.write_configs_file_from_diagrams(writer, diagrams,
                                                config_numbers,
                                                nexternal, ninitial,
                                                     model,
                                                alpha_s_powers=alpha_s_powers)




    #===========================================================================
    # write_run_configs_file
    #===========================================================================
    def write_run_config_file(self, writer):
        """Write the run_configs.inc file for MadEvent"""

        path = pjoin(_file_path,'iolibs','template_files','madevent_run_config.inc')
        if self.proc_characteristic['loop_induced']:
            job_per_chan = 1
        else: 
            job_per_chan = 2
        text = open(path).read() % {'chanperjob':job_per_chan} 
        writer.write(text)
        return True


    #===========================================================================
    # write_leshouche_file
    #===========================================================================
    def write_leshouche_file(self, writer, subproc_group):
        """Write the leshouche.inc file for MG4"""

        all_lines = []

        for iproc, matrix_element in \
            enumerate(subproc_group.get('matrix_elements')):
            all_lines.extend(self.get_leshouche_lines(matrix_element,
                                                 iproc, drop_icolup=True))
        # Write the file
        writer.writelines(all_lines)
        return True

    def write_colorflow_file(self, writer, subproc_group):
        """Write colorflow.inc for a subprocess group (one entry per ME)."""

        all_lines = []
        for iproc, matrix_element in \
            enumerate(subproc_group.get('matrix_elements')):
            all_lines.extend(self.get_colorflow_lines(matrix_element, iproc))
        writer.writelines(all_lines)
        return True


    def finalize(self,*args, second_exporter=None, **opts):

        if second_exporter:
            self.has_second_exporter = second_exporter
        super(ProcessExporterFortranMEGroup, self).finalize(*args, second_exporter=None, **opts)
        #ensure that the grouping information is on the correct value
        self.proc_characteristic['grouped_matrix'] = True

        filename = pjoin(self.dir_path,'Source','makefile')
        if not second_exporter:
            self.write_source_makefile(writers.FileWriter(filename), model=self.model)
        else:
           replace_dict = self.write_source_makefile(None)
           second_exporter.write_source_makefile(writers.FileWriter(filename), model=self.model, default=replace_dict)  

        if second_exporter:
            second_exporter.finalize(*args, **opts)

        
#===============================================================================
# UFO_model_to_mg4
#===============================================================================

python_to_fortran = lambda x: parsers.UFOExpressionParserFortran().parse(x)

class UFO_model_to_mg4(object):
    """ A converter of the UFO-MG5 Model to the MG4 format """

    # The list below shows the only variables the user is allowed to change by
    # himself for each PS point. If he changes any other, then calling 
    # UPDATE_AS_PARAM() (or equivalently MP_UPDATE_AS_PARAM()) will not
    # correctly account for the change.
    PS_dependent_key = ['aS','MU_R']
    mp_complex_format = 'complex*32'
    mp_real_format = 'real*16'
    # Warning, it is crucial none of the couplings/parameters of the model
    # starts with this prefix. I should add a check for this.
    # You can change it as the global variable to check_param_card.ParamCard
    mp_prefix = check_param_card.ParamCard.mp_prefix
    
    def __init__(self, model, output_path, opt=None):
        """ initialization of the objects """

        self.model = model
        self.model_name = model['name']
        self.dir_path = output_path
        
        self.opt = {'complex_mass': False, 'export_format': 'madevent', 'mp':True,
                        'loop_induced': False, 'onia': False, 'boundstates': []}
        if opt:
            self.opt.update(opt)
            
        self.coups_dep = []    # (name, expression, type)
        self.coups_indep_noloop = []  # (name, expression, type)
        self.coups_indep_loop = []  # (name, expression, type)
        self.coups_flv_dep = []    # (name, object, [couplings])
        self.coups_flv_indep = []  # (name, object, [couplings])  
        self.params_dep = []   # (name, expression, type)
        self.params_indep = [] # (name, expression, type)
        self.params_ext = []   # external parameter
        self.p_to_f = parsers.UFOExpressionParserFortran(self.model)
        self.mp_p_to_f = parsers.UFOExpressionParserMPFortran(self.model)   
        try:
            vector_size = self.opt['output_options']['vector_size']
            self.vector_size = banner_mod.ConfigFile.format_variable(vector_size, int, 'vector_size')
        except KeyError as error:
            self.vector_size = 0

        try:
            nb_warp = self.opt['output_options']['nb_warp']
        except KeyError:
            nb_warp = 1
        self.nb_warp = max(1, banner_mod.ConfigFile.format_variable(nb_warp, int, 'nb_warp'))
        if self.opt['mp']:
            assert self.vector_size in [0,1]
            self.nb_warp = 1
        self.scales = []
        self.MUE = None # extra parameter loop #2 which is running
        
        if self.model.get('running_elements'):
            all_elements = set()
            for runs in self.model.get('running_elements'):
                for line_run in runs.run_objects:
                    for one_element in line_run:
                        all_elements.add(one_element.name)
            all_elements.update(set(self.PS_dependent_key))
            self.PS_dependent_key = list(all_elements)
            MUE = [p for p in self.model.get('parameters')[('external',)] if p.lhablock.lower() == 'loop' and tuple(p.lhacode) == (2,)]
            
            if MUE:
                self.MUE = MUE[0]
                self.PS_dependent_key.append(MUE[0].name)
                # the keys under which the parameters and couplings are
                # stored use the name of the UFO model, without the prefix
                if MUE[0].name.startswith('mdl_'):
                    self.PS_dependent_key.append(MUE[0].name[4:])
            
            self.scales = self.model.get_running_blocks()

    
    def pass_parameter_to_case_insensitive(self):
        """modify the parameter if some of them are identical up to the case"""
    
        lower_dict={}
        duplicate = set()
        keys = list(self.model['parameters'].keys())
        keys.sort()
        for key in keys:
            for param in self.model['parameters'][key]:
                lower_name = param.name.lower()
                if not lower_name:
                    continue
                try:
                    lower_dict[lower_name].append(param)
                except KeyError as error:
                    lower_dict[lower_name] = [param]
                else:
                    duplicate.add(lower_name)
                    logger.debug('%s is define both as lower case and upper case.' 
                                 % lower_name)
        if not duplicate:
            return
        
        re_expr = r'''\b(%s)\b'''
        to_change = []
        change={}
        for value in duplicate:
            for i, var in enumerate(lower_dict[value]):
                to_change.append(var.name)
                new_name = '%s%s' % (var.name.lower(), 
                                                  ('__%d'%(i+1) if i>0 else ''))
                change[var.name] = new_name
                var.name = new_name
    
        # Apply the modification to the map_CTcoup_CTparam of the model
        # if it has one (giving for each coupling the CT parameters which
        # are necessary and which should be exported to the model.
        if hasattr(self.model,'map_CTcoup_CTparam'):
            for coup, ctparams in self.model.map_CTcoup_CTparam:
                for i, ctparam in enumerate(ctparams):
                    try:
                        self.model.map_CTcoup_CTparam[coup][i] = change[ctparam]
                    except KeyError:
                        pass

        replace = lambda match_pattern: change[match_pattern.groups()[0]]
        rep_pattern = re.compile(re_expr % '|'.join(to_change))
        
        # change parameters
        for key in keys:
            if key == ('external',):
                continue
            for param in self.model['parameters'][key]: 
                param.expr = rep_pattern.sub(replace, param.expr)
            
        # change couplings
        for key in self.model['couplings'].keys():
            for coup in self.model['couplings'][key]:
                coup.expr = rep_pattern.sub(replace, coup.expr)
                
        # change mass/width
        for part in self.model['particles']:
            if str(part.get('mass')) in to_change:
                part.set('mass', rep_pattern.sub(replace, str(part.get('mass'))))
            if str(part.get('width')) in to_change:
                part.set('width', rep_pattern.sub(replace, str(part.get('width'))))                
                
    def refactorize(self, wanted_couplings = []):    
        """modify the couplings to fit with MG4 convention """
            
        # Keep only separation in alphaS + running one        
        keys = list(self.model['parameters'].keys())
        keys.sort(key=len)

        for key in keys:
            to_add = [o for o in self.model['parameters'][key] if o.name]

            if key == ('external',):
                self.params_ext += to_add
            elif any([(k in key) for k in self.PS_dependent_key]):
                self.params_dep += to_add
            else:
                self.params_indep += to_add
                
        # same for couplings + tracking which running happens
        keys = list(self.model['couplings'].keys())
        keys.sort(key=len)
        used_running_key = set()
        for key, coup_list in self.model['couplings'].items():
            if any([(k in key) for k in self.PS_dependent_key]):
                to_add = [c for c in coup_list if
                                   (not wanted_couplings or c.name in \
                                    wanted_couplings)]
                if to_add:
                    self.coups_dep += to_add
                    used_running_key.update(set(key))
            else:
                self.coups_indep_noloop += [c for c in coup_list if
                                     (not wanted_couplings \
                                      or c.name in wanted_couplings \
                                      or f"-{c.name}" in wanted_couplings) and \
                                      not any([tag in c.name.lower() for tag in ['uv', 'r2']])]
                self.coups_indep_loop += [c for c in coup_list if
                                     (not wanted_couplings \
                                      or c.name in wanted_couplings \
                                      or f"-{c.name}" in wanted_couplings) and \
                                      any([tag in c.name.lower() for tag in ['uv', 'r2']])]

        # keep track of all couplings (for backward compatibility and/or tests
        self.coups_indep = self.coups_indep_noloop + self.coups_indep_loop
               
        #store the running parameter that are used
        self.used_running_key = used_running_key     
        # MG4 use G and not aS as it basic object for alphas related computation
        #Pass G in the  independent list
        if 'G' in self.params_dep:
            index = self.params_dep.index('G')
            G = self.params_dep.pop(index)
        #    G.expr = '2*cmath.sqrt(as*pi)'
        #    self.params_indep.insert(0, self.params_dep.pop(index))
        # No need to add it if not defined   

        if 'aS' not in self.params_ext and 'aS' not in self.params_indep:
            logger.critical('aS not define as external parameter adding it!')
            #self.model['parameters']['aS'] = base_objects.ParamCardVariable('aS', 0.138,'DUMMY',(1,))
            self.params_indep.append( base_objects. ModelVariable('aS', '0.138','real'))
            self.params_indep.append( base_objects. ModelVariable('G', '4.1643','real'))

        # Handle flavor couplings
        # strategy picke one of the actual coupling and check if this is a running one or not
        flavor_couplings = [c for c in wanted_couplings if isinstance(c, base_objects.FLV_Coupling)]
        deps = [c.name for c in self.coups_dep]
        for one_flv in flavor_couplings:
            # PARTNER / PARTNER2 / VAL of flavor_couplings.f hold one entry
            # per flavor: refuse a coupling they cannot hold rather than
            # write one that silently drops flavors
            one_flv.assert_table_representable()
            one_coupling = one_flv.get_one_coupling()
            if one_coupling in deps:
                self.coups_flv_dep.append( one_flv)
            else:
                self.coups_flv_indep.append(one_flv)

            
    def build(self, wanted_couplings = [], full=True):
        """modify the couplings to fit with MG4 convention and creates all the 
        different files"""
        
        self.pass_parameter_to_case_insensitive() 
        self.refactorize(wanted_couplings)

        # write the files
        if full:
            if wanted_couplings:
                # extract the wanted ct parameters
                self.extract_needed_CTparam(wanted_couplings=wanted_couplings)
            self.write_all()
            

    def open(self, name, comment='c', format='default'):
        """ Open the file name in the correct directory and with a valid
        header."""
        
        file_path = pjoin(self.dir_path, name)
        
        if format == 'fortran':
            fsock = writers.FortranWriter(file_path, 'w')
            write_class = io.FileIO
            
            write_class.writelines(fsock, comment * 77 + '\n')
            write_class.writelines(fsock, '%(comment)s written by the UFO converter\n' % \
                               {'comment': comment + (6 - len(comment)) *  ' '})
            write_class.writelines(fsock, comment * 77 + '\n\n')
        else:
            fsock = open(file_path, 'w')  
            fsock.writelines(comment * 77 + '\n')
            fsock.writelines('%(comment)s written by the UFO converter\n' % \
                                   {'comment': comment + (6 - len(comment)) *  ' '})
            fsock.writelines(comment * 77 + '\n\n')
        return fsock       

    
    def write_all(self):
        """ write all the files """
        #write the part related to the external parameter
        self.create_ident_card()
        self.create_param_read()
        
        #write the definition of the parameter
        self.create_input()
        self.intparam_loop_files = []
        self.create_intparam_def(dp=True,mp=False)
        if self.opt['mp']:
            self.create_intparam_def(dp=False,mp=True)
        self.create_ewa()
        
        # definition of the coupling.
        self.create_couplings_flavor_merged()
        self.create_actualize_mp_ext_param_inc()
        self.create_coupl_inc()
        self.create_mod_coupl()
        self.create_write_couplings()
        self.create_couplings()
        self.create_printout()
        
        # the makefile
        self.create_makeinc()
        self.create_param_write()

        # The model functions
        self.create_model_functions_inc()
        self.create_model_functions_def()
        
        # The param_card.dat        
        self.create_param_card()
        
        # The get_color/get_spin functions
        self.create_get_color()

        # All the standard files
        self.copy_standard_file()

    ############################################################################
    ##  ROUTINE CREATING THE FILES  ############################################
    ############################################################################

    def copy_standard_file(self):
        """Copy the standard files for the fortran model."""
        
        #copy the library files
        file_to_link = ['formats.inc', 'rw_para.f', 'testprog.f']
    
        for filename in file_to_link:
            cp( MG5DIR + '/madgraph/models/template_files/fortran/' + filename, \
                                                                self.dir_path)
            
        file = open(os.path.join(MG5DIR,\
                              'madgraph/models/template_files/fortran/rw_para.f')).read()

        if self.vector_size:
            includes=["include \'../vector.inc\'"]
        else:
            includes = []
        
        includes +=["include \'coupl.inc\'",
                  "include \'input.inc\'",
                  "include \'model_functions.inc\'"]
        if self.opt['mp']:
            includes.extend(["include \'mp_coupl.inc\'","include \'mp_input.inc\'"])
        # In standalone and madloop we do no use the compiled param card but
        # still parse the .dat one so we must load it.
        if self.opt['loop_induced']:
            #loop induced follow MadEvent way to handle the card.
            load_card = ''
            lha_read_filename='lha_read.f' 
            updateloop_default = '.true.'           
        elif self.opt['export_format'] in ['madloop','madloop_optimized', 'madloop_matchbox']:
            load_card = 'call LHA_loadcard(param_name,npara,param,value)'
            lha_read_filename='lha_read_mp.f'
            updateloop_default = '.true.'
        elif self.opt['export_format'].startswith('standalone') \
            or self.opt['export_format'] in ['madweight', 'plugin']\
            or self.opt['export_format'].startswith('matchbox'):
            load_card = 'call LHA_loadcard(param_name,npara,param,value)'
            lha_read_filename='lha_read.f'
            updateloop_default = '.true.'
        else:
            load_card = ''
            lha_read_filename='lha_read.f'
            updateloop_default = '.false.'

        if self.opt['onia']:
            cp( MG5DIR + '/madgraph/models/template_files/fortran/rw_onia.f', \
                                       os.path.join(self.dir_path,'rw_onia.f'))
            
        cp( MG5DIR + '/madgraph/models/template_files/fortran/' + lha_read_filename, \
                                       os.path.join(self.dir_path,'lha_read.f'))
        
        file=file%{'includes':'\n      '.join(includes),
                   'load_card':load_card,
                   'updateloop_default': updateloop_default}
        writer=open(os.path.join(self.dir_path,'rw_para.f'),'w')
        writer.writelines(file)
        writer.close()

        if self.opt['export_format'] in ['madevent', 'FKS5_default', 'FKS5_optimized'] \
            or self.opt['loop_induced']:
            cp( MG5DIR + '/madgraph/models/template_files/fortran/makefile_madevent', 
                self.dir_path + '/makefile')
            if self.opt['export_format'] in ['FKS5_default', 'FKS5_optimized']:
                path = pjoin(self.dir_path, 'makefile')
                text = open(path).read()
                text = text.replace('madevent','aMCatNLO').replace('../vector.inc', '')
                open(path, 'w').writelines(text)
        elif self.opt['export_format'] in ['standalone_fortran', 'standalone_msP','standalone_msF',
                                  'madloop','madloop_optimized', 'standalone_rw', 
                                  'madweight','matchbox','madloop_matchbox', 'plugin']:
            cp( MG5DIR + '/madgraph/models/template_files/fortran/makefile_standalone', 
                self.dir_path + '/makefile')
        else:
            raise MadGraph5Error('Unknown format')

        if self.opt['export_format'].startswith('standalone') or \
                                                self.running_in_model_library():
            cp( MG5DIR + '/Template/LO/Source/alfas_functions.f',
                self.dir_path)
            cp( MG5DIR + '/Template/LO/Source/alfas.inc',
                self.dir_path)

            fsock = open(pjoin(self.dir_path, '..', 'cuts.inc'),'w')
            fsock.write('''            
            logical fixed_extra_scale
            integer maxjetflavor
            double precision mue_over_ref
            double precision mue_ref_fixed
            common/model_setup_running/maxjetflavor,fixed_extra_scale,mue_over_ref,mue_ref_fixed
            ''')

            if self.model['running_elements']:
                cp( MG5DIR + '/Template/Running',  pjoin(self.dir_path, '..', 'RUNNING'))

        if self.running_in_model_library():
            # the evolution routines go into the model library itself (see
            # create_makeinc): the shared libraries of these formats link
            # Source/MODEL/*.o or libmodel, never librunning
            for name in self.running_sources:
                cp(pjoin(MG5DIR, 'Template', 'Running', name), self.dir_path)

    running_sources = ['matrix_exponential.f', 'c8lib.f', 'r8lib.f']

    def running_in_model_library(self):
        """True for a model with running parameters (running.py) exported
        with makefile_standalone (standalone, MadLoop, reweighting, ...)"""
        return bool(self.model['running_elements']) and not (
            self.opt['export_format'] in ['madevent', 'FKS5_default', 'FKS5_optimized']
            or self.opt['loop_induced'])

    def create_coupl_inc(self):
        """ write coupling.inc """
        
        fsock = self.open('coupl.inc', format='fortran')
        if self.opt['mp']:
            mp_fsock = self.open('mp_coupl.inc', format='fortran')
            mp_fsock_same_name = self.open('mp_coupl_same_name.inc',\
                                            format='fortran')

        # Write header
        header = """C
C NB: VECSIZE_MEMMAX is defined in vector.inc
C NB: vector.inc must be included before coupl.inc
C

                double precision G, all_G%(vec)s
                common/strong/ G, all_G
                 
                double complex gal(2)
                common/weak/ gal
                
                double precision MU_R, all_mu_r%(vec)s
                common/rscale/ MU_R, all_mu_r

                """   % {'vec': ('' if not self.vector_size else '(VECSIZE_MEMMAX)')}
                # NB: always VECSIZE_MEMMAX (as for the coupling arrays) since the
                #     vector_size can be changed at run time (run_card) after the output
                ###   % {'vec': ("(VECSIZE_MEMMAX)" if self.vector_size else '')}
                ###   % {'vec': ("(%i)" % max(1,self.vector_size) if self.vector_size else '')}

        # Nf is the number of light quark flavours
        header = header+"""double precision Nf
                parameter(Nf=%dd0)
                """ % self.model.get_nflav()
        #Nl is the number of massless leptons
        header = header+"""double precision Nl
                parameter(Nl=%dd0)
                """ % self.model.get_nleps()
                
        fsock.writelines(header)
        
        if self.opt['mp']:
            header = """%(real_mp_format)s %(mp_prefix)sG
                    common/MP_strong/ %(mp_prefix)sG
                     
                    %(complex_mp_format)s %(mp_prefix)sgal(2)
                    common/MP_weak/ %(mp_prefix)sgal
                    
                    %(real_mp_format)s %(mp_prefix)sMU_R
                    common/MP_rscale/ %(mp_prefix)sMU_R

                """




            mp_fsock.writelines(header%{'real_mp_format':self.mp_real_format,
                                  'complex_mp_format':self.mp_complex_format,
                                  'mp_prefix':self.mp_prefix,
                                  'vector_size': '(1)' if self.vector_size else ''})
            mp_fsock_same_name.writelines(header%{'real_mp_format':self.mp_real_format,
                                  'complex_mp_format':self.mp_complex_format,
                                  'mp_prefix':'',
                                  'vector_size': '' if self.vector_size else ''})

        # Write the Mass definition/ common block
        masses = set()
        widths = set()
        if self.opt['complex_mass']:
            complex_mass = set()
            
        for particle in self.model.get('particles'):
            #find masses
            one_mass = particle.get('mass')
            if one_mass.lower() != 'zero':
                masses.add(one_mass)
                
            # find width
            one_width = particle.get('width')
            if one_width.lower() != 'zero':
                widths.add(one_width)
                if self.opt['complex_mass'] and one_mass.lower() != 'zero':
                    complex_mass.add('CMASS_%s' % one_mass)
            
        if masses:
            masses = sorted(list(masses))
            fsock.writelines('double precision '+','.join(masses)+'\n')
            fsock.writelines('common/masses/ '+','.join(masses)+'\n\n')
            if self.opt['mp']:
                mp_fsock_same_name.writelines(self.mp_real_format+' '+\
                                                          ','.join(masses)+'\n')
                mp_fsock_same_name.writelines('common/MP_masses/ '+\
                                                        ','.join(masses)+'\n\n')                
                mp_fsock.writelines(self.mp_real_format+' '+','.join([\
                                        self.mp_prefix+m for m in masses])+'\n')
                mp_fsock.writelines('common/MP_masses/ '+\
                            ','.join([self.mp_prefix+m for m in masses])+'\n\n')                

        if widths:
            widths = sorted(list(widths))
            fsock.writelines('double precision '+','.join(widths)+'\n')
            fsock.writelines('common/widths/ '+','.join(widths)+'\n\n')
            if self.opt['mp']:
                mp_fsock_same_name.writelines(self.mp_real_format+' '+\
                                                          ','.join(widths)+'\n')
                mp_fsock_same_name.writelines('common/MP_widths/ '+\
                                                        ','.join(widths)+'\n\n')                
                mp_fsock.writelines(self.mp_real_format+' '+','.join([\
                                        self.mp_prefix+w for w in widths])+'\n')
                mp_fsock.writelines('common/MP_widths/ '+\
                            ','.join([self.mp_prefix+w for w in widths])+'\n\n')
        
        # Write the Couplings
        if self.coups_indep:
            c_list = [coupl.name for coupl in self.coups_indep_noloop + self.coups_indep_loop]  
            if c_list:
                fsock.writelines('double complex, target :: '+', '.join(c_list)+'\n') 

        # Write the dependent coupling 
        if self.vector_size and not self.opt['loop_induced']:
            c_list = ['%s(%s)' %(coupl.name, "VECSIZE_MEMMAX") for coupl in self.coups_dep]
        else:
            c_list = [coupl.name for coupl in self.coups_dep] 
        
        if c_list:
            fsock.writelines('double complex, target :: '+', '.join(c_list)+'\n')  

        if self.coups_flv_dep and self.opt['loop_induced']:
            raise Exception(
                'Flavor coupling are not supported for loop induced process '
                'for the moment')

        # FLV_COUPLING instances are module variables owned by MODEL_OBJECT.
        # Keeping them out of coupl.inc prevents every generic source routine
        # that merely needs masses or scalar couplings from having to USE the
        # derived-type module.  Matrix/ALOHA routines already USE MODEL_OBJECT.
        coupling_list = [coupl.name for coupl in
                         self.coups_dep + self.coups_indep_noloop +
                         self.coups_indep_loop]

        fsock.writelines('common/couplings/ '+', '.join(coupling_list)+'\n')
        if self.opt['mp']:
            c_list = [coupl.name for coupl in self.coups_indep] 
            if c_list: 
                mp_fsock_same_name.writelines(self.mp_complex_format+' '+\
                                                   ','.join(c_list)+'\n')
                mp_fsock.writelines(self.mp_complex_format+' '+','.join([\
                                 self.mp_prefix+c for c in c_list])+'\n')
            if False: #no vector handling in quadruple for the moment
                c_list = ['%s(%s)' %(coupl.name, "VECSIZE_MEMMAX") for coupl in self.coups_dep]
            else:
                c_list = [coupl.name for coupl in self.coups_dep] 
            if c_list: 
                mp_fsock_same_name.writelines(self.mp_complex_format+' '+\
                                                   ','.join(c_list)+'\n')
                mp_fsock.writelines(self.mp_complex_format+' '+','.join([\
                                 self.mp_prefix+c for c in c_list])+'\n')
            mp_fsock_same_name.writelines('common/MP_couplings/ '+\
                                                 ','.join(coupling_list)+'\n\n')                

            mp_fsock.writelines('common/MP_couplings/ '+\
                     ','.join([self.mp_prefix+c for c in coupling_list])+'\n\n')            
        
        # Write complex mass for complex mass scheme (if activated)
        if self.opt['complex_mass'] and complex_mass:
            fsock.writelines('double complex '+', '.join(complex_mass)+'\n')
            fsock.writelines('common/complex_mass/ '+', '.join(complex_mass)+'\n')
            if self.opt['mp']:
                mp_fsock_same_name.writelines(self.mp_complex_format+' '+\
                                                    ','.join(complex_mass)+'\n')
                mp_fsock_same_name.writelines('common/MP_complex_mass/ '+\
                                                  ','.join(complex_mass)+'\n\n')                
                mp_fsock.writelines(self.mp_complex_format+' '+','.join([\
                                self.mp_prefix+cm for cm in complex_mass])+'\n')
                mp_fsock.writelines('common/MP_complex_mass/ '+\
                    ','.join([self.mp_prefix+cm for cm in complex_mass])+'\n\n')                       
        
    def create_mod_coupl(self):
        """ write coupling.f90 """
        
        fsock = self.open('coupl.f90', comment='!', format='fortran')

        # Write header
        header = """module couplings
                implicit none
                logical, public :: couplings_is_allocated = .false.
                double precision, allocatable :: G_vec(:)
                double precision, allocatable :: MU_R_vec(:)
                """
            # contains
            #     subroutine allocate_couplings(vector_size)
            #         implicit none
            #         integer, intent(in) :: vector_size
            #         allocate(G(vector_size))
            #         allocate(MU_R(vector_size))
            #     """
            #     end subroutine allocate_couplings
            #     subroutine reset_strong()
            #         implicit none
            #         G(:) = 0.d0
            #     end subroutine reset_strong
            #     subroutine deallocate_strong()
            #         implicit none
            #         if(allocated(G)) deallocate(G)
            #     end subroutine deallocate_strong
            # contains
            #     subroutine allocate_rscale(vector_size)
            #         implicit none
            #         integer, intent(in) :: vector_size
            #     end subroutine allocate_rscale
            #     subroutine reset_rscale()
            #         implicit none
            #         MU_R(:) = 0.d0
            #     end subroutine reset_rscale
            #     subroutine deallocate_rscale()
            #         implicit none
            #         if(allocated(MU_R)) deallocate(MU_R)
            #     end subroutine deallocate_rscale
            #     """        
        fsock.writelines(header)
        
        # Write the Couplings (for now all of them and not just running ones)
        coupling_list1 = [coupl.name+'_vec(:)' for coupl in self.coups_dep]
        coupling_list2 = [coupl.name+'_vec' for coupl in self.coups_dep]
        # A process without running couplings (e+ e- > e+ e-, t > w+ b, ...)
        # has none to declare, and an empty entity list after '::' does not
        # compile.
        if coupling_list1:
            fsock.writelines('double complex, allocatable :: '+', '.join(coupling_list1)+'')
        fsock.writelines('contains')
        fsock.writelines('subroutine allocate_couplings(vector_size)')
        fsock.writelines('implicit none')
        fsock.writelines('integer, intent(in) :: vector_size')
        fsock.writelines('allocate(G_vec(vector_size))')
        fsock.writelines('allocate(MU_R_vec(vector_size))')
        for coupl in coupling_list2:
            fsock.writelines('allocate(%s(vector_size))' % coupl)
        fsock.writelines('couplings_is_allocated = .true.')
        fsock.writelines('end subroutine allocate_couplings')
        fsock.writelines('subroutine reset_couplings()')
        fsock.writelines('implicit none')
        fsock.writelines('G_vec(:) = 0.d0')
        fsock.writelines('MU_R_vec(:) = 0.d0')
        for coupl in coupling_list1:
            fsock.writelines('%s = (0.d0,0.d0)' % coupl)
        fsock.writelines('end subroutine reset_couplings')
        fsock.writelines('subroutine deallocate_couplings()')
        fsock.writelines('implicit none')
        fsock.writelines('couplings_is_allocated = .false.')
        fsock.writelines('if(allocated(G_vec)) deallocate(G_vec)')
        fsock.writelines('if(allocated(MU_R_vec)) deallocate(MU_R_vec)')
        for coupl in coupling_list2:
            fsock.writelines('if(allocated(%s)) deallocate(%s)' % (coupl, coupl))
        fsock.writelines('end subroutine deallocate_couplings')
        fsock.writelines('end module couplings\n')
        
    def create_write_couplings(self):
        """ write the file coupl_write.inc """
        
        fsock = self.open('coupl_write.inc', format='fortran')
        
        fsock.writelines("""write(*,*)  ' Couplings of %s'  
                            write(*,*)  ' ---------------------------------'
                            write(*,*)  ' '""" % self.model_name)
        def format(coupl):
            return 'write(*,2) \'%(name)s = \', %(name)s' % {'name': coupl.name}
        
        # Write the Couplings
        lines = [format(coupl) for coupl in self.coups_dep + self.coups_indep_noloop + self.coups_indep_loop]       
        fsock.writelines('\n'.join(lines))
        
        
    def create_input(self):
        """create input.inc containing the definition of the parameters"""
        
        fsock = self.open('input.inc', format='fortran')
        if self.opt['mp']:
            mp_fsock = self.open('mp_input.inc', format='fortran')
                    
        #find mass/ width since they are already define
        already_def = set()
        for particle in self.model.get('particles'):
            already_def.add(particle.get('mass').lower())
            already_def.add(particle.get('width').lower())
            if self.opt['complex_mass']:
                already_def.add('cmass_%s' % particle.get('mass').lower())
        
        is_valid = lambda name: name.lower() not in ['g', 'mu_r', 'zero'] and \
                                                 name.lower() not in already_def
        
        real_parameters = [param.name for param in self.params_dep + 
                            self.params_indep if param.type == 'real'
                            and is_valid(param.name)]

        real_parameters += [param.name for param in self.params_ext 
                            if param.type == 'real'and 
                               is_valid(param.name)]
        
        # check the parameter is a CT parameter or not
        # if yes, just use the needed ones        
        real_parameters = [param for param in real_parameters \
                                           if self.check_needed_param(param)]

        real_parameters += ['mdl__%s__scale' % s for s in self.scales]
        
        fsock.writelines('double precision '+','.join(real_parameters)+'\n')
        fsock.writelines('common/params_R/ '+','.join(real_parameters)+'\n\n')
        if self.opt['mp']:
            mp_fsock.writelines(self.mp_real_format+' '+','.join([\
                              self.mp_prefix+p for p in real_parameters])+'\n')
            mp_fsock.writelines('common/MP_T_params_R/ '+','.join([\
                            self.mp_prefix+p for p in real_parameters])+'\n\n')        
        
        complex_parameters = [param.name for param in self.params_dep + 
                            self.params_indep if param.type == 'complex' and
                            is_valid(param.name)]

        # check the parameter is a CT parameter or not
        # if yes, just use the needed ones        
        complex_parameters = [param for param in complex_parameters \
                             if self.check_needed_param(param)]

        if complex_parameters:
            fsock.writelines('double complex '+','.join(complex_parameters)+'\n')
            fsock.writelines('common/params_C/ '+','.join(complex_parameters)+'\n\n')
            if self.opt['mp']:
                mp_fsock.writelines(self.mp_complex_format+' '+','.join([\
                            self.mp_prefix+p for p in complex_parameters])+'\n')
                mp_fsock.writelines('common/MP_params_C/ '+','.join([\
                          self.mp_prefix+p for p in complex_parameters])+'\n\n')

    def check_needed_param(self, param):
        """ Returns whether the parameter in argument is needed for this 
        specific computation or not."""
    
        # If this is a leading order model or if there was no CT parameter
        # employed in this NLO model, one can directly return that the 
        # parameter is needed since only CTParameters are filtered.
        if not hasattr(self, 'allCTparameters') or \
               self.allCTparameters is None or self.usedCTparameters is None or \
               len(self.allCTparameters)==0:
            return True
         
        # We must allow the conjugate shorthand for the complex parameter as
        # well so we check whether either the parameter name or its name with
        # 'conjg__' substituted with '' is present in the list.
        # This is acceptable even if some parameter had an original name 
        # including 'conjg__' in it, because at worst we export a parameter 
        # was not needed.
        param = param.lower()
        cjg_param = param.replace('conjg__','',1)
                
        # First make sure it is a CTparameter
        if param not in self.allCTparameters and \
                                          cjg_param not in self.allCTparameters:
            if hasattr(self.model, "notused_ct_params"):
                if param.endswith(('_fin_','_1eps_','_2eps_')):
                    limit = -2
                elif param.endswith(('_1eps','_2eps')):
                    limit =-1
                else:
                    limit = 0
                base = '_'.join(param.split('_')[1:limit])
                if base in self.model.notused_ct_params:
                    return False
            return True
        
        # Now check if it is in the list of CTparameters actually used
        return (param in self.usedCTparameters or \
                                             cjg_param in self.usedCTparameters)
                
    def extract_needed_CTparam(self,wanted_couplings=[]):
        """ Extract what are the needed CT parameters given the wanted_couplings"""
        
        if not hasattr(self.model,'map_CTcoup_CTparam') or not wanted_couplings:
            # Setting these lists to none will disable the filtering in
            # check_needed_param
            self.allCTparameters  = None
            self.usedCTparameters = None
            return
        
        # All CTparameters appearing in all CT couplings
        allCTparameters=list(self.model.map_CTcoup_CTparam.values())
        # Define in this class the list of all CT parameters
        self.allCTparameters=list(\
                            set(itertools.chain.from_iterable(allCTparameters)))

        # All used CT couplings. Flavor-indexed couplings carry concrete UFO
        # coupling names for each physical row; expand those names before
        # applying the ordinary CT-parameter filter.
        w_coupls = []
        for coupl in wanted_couplings:
            if isinstance(coupl, str):
                w_coupls.append(coupl.lower())
            elif hasattr(coupl, 'get_all_couplings'):
                w_coupls.extend(
                    name.lower() for name in coupl.get_all_couplings()
                    if isinstance(name, str))
            else:
                logger.warning(
                    'Cannot identify counterterm parameters for coupling %r; '
                    'ignoring that coupling in the CT filter.', coupl)
        allUsedCTCouplings = [coupl for coupl in 
              self.model.map_CTcoup_CTparam.keys() if coupl.lower() in w_coupls]
        
        # Now define the list of all CT parameters that are actually used
        self.usedCTparameters=list(\
          set(itertools.chain.from_iterable([
            self.model.map_CTcoup_CTparam[coupl] for coupl in allUsedCTCouplings
                                                                            ])))       
        
        # Now at last, make these list case insensitive
        self.allCTparameters = [ct.lower() for ct in self.allCTparameters]
        self.usedCTparameters = [ct.lower() for ct in self.usedCTparameters]
        

    def create_printout(self):
        """create printout.f"""

        replace_dict = {'include_vector': "include '../vector.inc' ! VECSIZE_MEMMAX (needed by coupl.inc)"}

        if not self.vector_size:
            replace_dict['include_vector'] = ''

        fsock = self.open('printout.f', format='fortran')
        text = open(pjoin(MG5DIR, 'madgraph', 'models', 'template_files','fortran', 'printout.f')).read()
        text = text % replace_dict
        fsock.write(text)


    def create_ewa(self):
        """create electroweakFlux.inc 
           this file only need the correct name for the mass for the W and Z
        """

        try:
            fsock = self.open(pjoin(self.dir_path,'../PDF/ElectroweakFlux.inc'), format='fortran')
        except:
            logger.debug('No PDF directory do not cfeate ElectroweakFlux.inc')
            return

        masses = {'MZ': '0d0', 'MW': '0d0'}
        count = 0
        for particle in self.model['particles']:
            if particle.get('pdg_code') == 24:
                masses['MW'] = particle.get('mass')
                count += 1
            elif particle.get('pdg_code') == 23:
                masses['MZ'] =  particle.get('mass')
                count += 1
            if count == 2:
                break

        template = open(pjoin(MG5DIR,'madgraph/iolibs/template_files/madevent_electroweakFlux.inc')).read()
        fsock.write(template % masses)                 
        fsock.close()

    # maximal size (in characters of the Fortran expressions) of the
    # CT-parameter definitions put in one subroutine (and one file), see
    # create_intparam_loop
    intparam_loop_size = 20000

    def create_intparam_loop(self, defs, mp=False):
        """ create [mp_]intparam_loop.f, with the subroutine [mp_]intparam_loop
        which computes the CT parameters (the parameters updated for the
        loops) from their definitions defs (Fortran assignments), and
        [mp_]intparam_loop<n>.f with the subroutines that it calls, each one
        with at most intparam_loop_size characters of expressions. Several small files compile much faster than the same
        expressions inlined in the routines of couplings.f, and they can be
        compiled in parallel. The object files are added to makeinc.inc."""

        prefix = 'mp_' if mp else ''
        chunks = [[]]
        size = 0
        for line in defs:
            if chunks[-1] and size + len(line) > self.intparam_loop_size:
                chunks.append([])
                size = 0
            chunks[-1].append(line)
            size += len(line)

        # coupl.inc declares arrays of size VECSIZE_MEMMAX when the output is
        # vectorised (e.g. loop-induced, vector_size=1): include vector.inc
        # before it, as in create_couplings_part
        header = """subroutine %(name)s()
          use model_object
          implicit none
          include \'model_functions.inc\'
          """
        if self.vector_size:
            header += """include \'../vector.inc\'
          """
        header += """double precision PI, ZERO
          parameter  (PI=3.141592653589793d0)
          parameter  (ZERO=0d0)
          include \'input.inc\'
          include \'coupl.inc\'
          """
        if mp:
            header += """%s MP__PI, MP__ZERO
                         parameter (MP__PI=3.1415926535897932384626433832795e0_16)
                         parameter (MP__ZERO=0e0_16)
                         include \'mp_input.inc\'
                         include \'mp_coupl.inc\'
                         """ % self.mp_real_format

        names = ['%sintparam_loop%d' % (prefix, i + 1) for i in range(len(chunks))]
        fsock = self.open('%sintparam_loop.f' % prefix, format='fortran')
        fsock.writelines("""subroutine %sintparam_loop()
          implicit none
          """ % prefix)
        for name in names:
            fsock.writelines('call %s()\n' % name)
        fsock.writelines('end\n')
        fsock.close()
        for name, chunk in zip(names, chunks):
            fsock = self.open('%s.f' % name, format='fortran')
            fsock.writelines(header % {'name': name})
            for line in chunk:
                fsock.writelines(line)
            fsock.writelines('end\n')
            fsock.close()

        if not hasattr(self, 'intparam_loop_files'):
            self.intparam_loop_files = []
        self.intparam_loop_files += ['%s.o' % n for n in ['%sintparam_loop' % prefix] + names]

    def create_intparam_def(self, dp=True, mp=False):
        """ create intparam_definition.inc setting the internal parameters.
        Output the double precision and/or the multiple precision parameters
        depending on the parameters dp and mp. If mp only, then the file names
        get the 'mp_' prefix.
         """

        fsock = self.open('%sintparam_definition.inc'%
                             ('mp_' if mp and not dp else ''), format='fortran')
        
        fsock.write_comments(\
                "Parameters that should not be recomputed event by event.\n")
        fsock.writelines("if(readlha) then\n")
        if dp:        
            fsock.writelines("G = 2 * DSQRT(AS*PI) ! for the first init\n")
        if mp:
            fsock.writelines("MP__G = 2 * SQRT(MP__AS*MP__PI) ! for the first init\n")
            
        for param in self.params_indep:
            if param.name == 'ZERO':
                continue
            # check whether the parameter is a CT parameter
            # if yes,just used the needed ones
            if not self.check_needed_param(param.name):
                continue
            if dp:
                fsock.writelines("%s = %s\n" % (param.name,
                                            self.p_to_f.parse(param.expr)))
            if mp:
                fsock.writelines("%s%s = %s\n" % (self.mp_prefix,param.name,
                                            self.mp_p_to_f.parse(param.expr)))    

        fsock.writelines('endif')
        
        fsock.write_comments('\nParameters that should be recomputed at an event by even basis.\n')
        if dp:        
            fsock.writelines("aS = G**2/4/pi\n")
        if mp:
            fsock.writelines("MP__aS = MP__G**2/4/MP__PI\n")

        # these are the parameters needed for the loops
        if hasattr(self, 'allCTparameters') and self.allCTparameters:
            ct_params = [param for param in self.params_dep \
                if self.check_needed_param(param.name) and \
                   param.name.lower() in self.allCTparameters]
        else:
            ct_params = []
        
        for param in self.params_dep:
            # skip the CT parameters, which have already been done before
            if not self.check_needed_param(param.name) or param in ct_params:
                continue
            if dp:
                fsock.writelines("%s = %s\n" % (param.name,
                                            self.p_to_f.parse(param.expr)))
            elif mp:
                fsock.writelines("%s%s = %s\n" % (self.mp_prefix,param.name,
                                            self.mp_p_to_f.parse(param.expr)))

        fsock.write_comments('\nParameters that should be updated for the loops.\n')

        # do not skip the evaluation of these parameters in MP
        if not mp and ct_params: fsock.writelines('if (updateloop) then')
        ct_defs = []
        for param in ct_params:
            if dp:
                ct_defs.append("%s = %s\n" % (param.name,
                                            self.p_to_f.parse(param.expr)))
            elif mp:
                ct_defs.append("%s%s = %s\n" % (self.mp_prefix,param.name,
                                            self.mp_p_to_f.parse(param.expr)))
        # This file is included in several routines of couplings.f. Long CT
        # expressions (e.g. the UV counterterms of the EW loop models) are
        # computed in separate subroutines instead (see create_intparam_loop),
        # otherwise compiling them in each of those routines takes most of the
        # compilation time.
        if sum(len(d) for d in ct_defs) > self.intparam_loop_size:
            fsock.writelines('call %sintparam_loop()\n' % ('mp_' if mp and not dp else ''))
            self.create_intparam_loop(ct_defs, mp=mp and not dp)
        else:
            for d in ct_defs:
                fsock.writelines(d)
        if not mp and ct_params: fsock.writelines('endif')

        fsock.write_comments("\nDefinition of the EW coupling used in the write out of aqed\n")

        # Let us not necessarily investigate the presence of alpha_EW^-1 of Gf as an external parameter, but also just as a parameter
        if ('aEWM1',) in self.model['parameters'] or \
           any( ('aEWM1'.lower() in [p.name.lower() for p in p_list]) for p_list in self.model['parameters'].values() ):
            if dp:
                fsock.writelines(""" gal(1) = 3.5449077018110318d0 / DSQRT(ABS(aEWM1))
                                 gal(2) = 1d0
                         """)
            elif mp:
                fsock.writelines(""" %(mp_prefix)sgal(1) = 2 * SQRT(MP__PI/ABS(MP__aEWM1))
                                 %(mp_prefix)sgal(2) = 1d0 
                                 """ %{'mp_prefix':self.mp_prefix})
                pass
        # in Gmu scheme, aEWM1 is not external but Gf is an exteranl variable
        elif ('Gf',) in self.model['parameters']:
            # Make sure to consider complex masses if the complex mass scheme is activated
            if self.opt['complex_mass']:
                mass_prefix = 'CMASS_MDL_'
            else:
                mass_prefix = 'MDL_'

            if dp:
                if self.opt['complex_mass']:
                    fsock.writelines(""" gal(1) = ABS(2.378414230005442133435d0*%(mass_prefix)sMW*SQRT(DCMPLX(1.0D0,0.0d0)-%(mass_prefix)sMW**2/%(mass_prefix)sMZ**2)*DSQRT(MDL_Gf))
                                 gal(2) = 1d0
                         """%{'mass_prefix':mass_prefix})
                else:
                    fsock.writelines(""" gal(1) = 2.378414230005442133435d0*%(mass_prefix)sMW*DSQRT(1D0-%(mass_prefix)sMW**2/%(mass_prefix)sMZ**2)*DSQRT(MDL_Gf)
                                 gal(2) = 1d0
                         """%{'mass_prefix':mass_prefix})
            elif mp:
                if self.opt['complex_mass']:
                    fsock.writelines(""" %(mp_prefix)sgal(1) = ABS(2*%(mp_prefix)s%(mass_prefix)sMW*SQRT(CMPLX(1e0_16,0.0e0_16,KIND=16)-%(mp_prefix)s%(mass_prefix)sMW**2/%(mp_prefix)s%(mass_prefix)sMZ**2)*SQRT(SQRT(2e0_16)*%(mp_prefix)sMDL_Gf))
                                 %(mp_prefix)sgal(2) = 1e0_16
                                 """ %{'mp_prefix':self.mp_prefix,'mass_prefix':mass_prefix})
                else:
                    fsock.writelines(""" %(mp_prefix)sgal(1) = 2*%(mp_prefix)s%(mass_prefix)sMW*SQRT(1e0_16-%(mp_prefix)s%(mass_prefix)sMW**2/%(mp_prefix)s%(mass_prefix)sMZ**2)*SQRT(SQRT(2e0_16)*%(mp_prefix)sMDL_Gf)
                                 %(mp_prefix)sgal(2) = 1e0_16
                                 """ %{'mp_prefix':self.mp_prefix,'mass_prefix':mass_prefix})

                pass
        else:
            if dp:
                logger.warning('$RED aEWM1 and Gf not define in MODEL. AQED will not be written correctly in LHE FILE')
                fsock.writelines(""" gal(1) = 1d0
                                 gal(2) = 1d0
                             """)
            elif mp:
                fsock.writelines(""" %(mp_prefix)sgal(1) = 1e0_16
                                 %(mp_prefix)sgal(2) = 1e0_16
                             """%{'mp_prefix':self.mp_prefix})

    nb_def_by_file = 50
    def create_couplings(self):
        """ create couplings.f and all couplingsX.f """
        
        nb_def_by_file = self.nb_def_by_file
        
        self.create_couplings_main(nb_def_by_file)
        nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // nb_def_by_file
        nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // nb_def_by_file
        nb_coup_dep = 1 + len(self.coups_dep) // nb_def_by_file 
        
        # For flavor merged couplings, (only dp so far) we need to add the new datastructure
        # and initialise those correctly.
        self.create_couplings_flavor_merged()

        for i in range(nb_coup_indep_noloop):            
            ##### For the independent couplings, we compute the double and multiple
            ##### precision ones together
            # For the EW sudakov approximation, because of the numerical derivatives
            # we need to separate MP vs DP also here
            data = self.coups_indep_noloop[nb_def_by_file * i: 
                             min(len(self.coups_indep_noloop), nb_def_by_file * (i+1))]
            self.create_couplings_part(i + 1, data, dp=True, mp=False)
            # self.create_couplings_part_vec(i + 1, data, dp=True, mp=False)

            if self.opt['mp']:
                self.create_couplings_part( i + 1, data, dp=False,mp=True)

        for i in range(nb_coup_indep_loop):
            ##### For the independent couplings, we compute the double and multiple
            ##### precision ones together
            # For the EW sudakov approximation, because of the numerical derivatives
            # we need to separate MP vs DP also here
            data = self.coups_indep_loop[nb_def_by_file * i: 
                             min(len(self.coups_indep_loop), nb_def_by_file * (i+1))]
            self.create_couplings_part(i + 1 + nb_coup_indep_noloop, data, dp=True, mp=False)
            # self.create_couplings_part_vec(i + 1 + nb_coup_indep_noloop, data, dp=True, mp=False)

            if self.opt['mp']:
                self.create_couplings_part( i + 1 + nb_coup_indep_noloop, data, dp=False,mp=True)
            
        for i in range(nb_coup_dep):
            # For the dependent couplings, we compute the double and multiple
            # precision ones in separate subroutines.
            nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
            data = self.coups_dep[nb_def_by_file * i: 
                               min(len(self.coups_dep), nb_def_by_file * (i+1))]
            self.create_couplings_part( i + 1 + nb_coup_indep , data, 
                                        dp=True, mp=False, vec=self.vector_size*self.nb_warp)
            self.create_couplings_part_vec( i + 1 + nb_coup_indep , data, 
                                        dp=True, mp=False)
            if self.opt['mp']:
                self.create_couplings_part( i + 1 + nb_coup_indep , data, 
                                           dp=False, mp=True, vec=self.vector_size*self.nb_warp)
        
    
    def create_couplings_flavor_merged(self):
        """ create the flavor merged couplings """

        template = """
       MODULE MODEL_OBJECT
       type coupptr ! needed to have an array of pointer
           SEQUENCE
           double complex, pointer :: p
       end type coupptr

       TYPE FLV_COUPLING
         SEQUENCE
         INTEGER :: PARTNER(%(max_flavor)i)
         INTEGER :: PARTNER2(%(max_flavor)i)
         TYPE(COUPPTR) :: VAL(%(max_flavor)i)
         END TYPE FLV_COUPLING
         %(module_include_vector)s
         %(flv_decl)s
         END MODULE MODEL_OBJECT


         subroutine init_flv_couplings()
            use model_object
            implicit none
            %(include_vector)s
            include 'coupl.inc'
            %(loop_decl)s

            %(def_flv)s
        end subroutine init_flv_couplings
            """

        # Single source of truth for the (k1, k2) PARTNER/PARTNER2 indices,
        # shared with the C++/Python backends (see FLV_Coupling docstring).
        _get_k1_k2 = base_objects.FLV_Coupling.get_partner_indices

        def_flv = []
        for coupl in self.coups_flv_indep:
            for key, c in coupl.flavors.items():
                k1, k2 = _get_k1_k2(key)
                def_flv.append(misc.apply_template('%(name)s % PARTNER(%(in)i) = %(out)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                def_flv.append(misc.apply_template('%(name)s % PARTNER2(%(out)i) = %(in)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                def_flv.append(misc.apply_template('%(name)s % VAL(%(in)i) %p  =>  %(coupl)s', {'name': coupl.name, 'in': k1, 'coupl': c}))

        # For alpha_s-dependent flavor couplings the underlying coupling and the
        # FLV_COUPLING itself are both declared as arrays of size VECSIZE_MEMMAX.
        # A scalar pointer cannot be associated to the whole array, so we use a
        # do-loop to point each FLV_COUPLING(j) % VAL(k) % p to its corresponding
        # coupling array element.
        if self.coups_flv_dep:
            if self.vector_size:
                loop_lines = []
                for coupl in self.coups_flv_dep:
                    for key, c in coupl.flavors.items():
                        k1, k2 = _get_k1_k2(key)
                        loop_lines.append(misc.apply_template('%(name)s(j_flv_init) % PARTNER(%(in)i) = %(out)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                        loop_lines.append(misc.apply_template('%(name)s(j_flv_init) % PARTNER2(%(out)i) = %(in)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                        loop_lines.append(misc.apply_template('%(name)s(j_flv_init) % VAL(%(in)i) %p  =>  %(coupl)s(j_flv_init)', {'name': coupl.name, 'in': k1, 'coupl': c}))
                def_flv.append('do j_flv_init = 1, VECSIZE_MEMMAX')
                def_flv.extend(['  ' + l for l in loop_lines])
                def_flv.append('end do')
            else:
                # Non-vectorized dep couplings: same scalar pointer assignment as indep
                for coupl in self.coups_flv_dep:
                    for key, c in coupl.flavors.items():
                        k1, k2 = _get_k1_k2(key)
                        def_flv.append(misc.apply_template('%(name)s % PARTNER(%(in)i) = %(out)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                        def_flv.append(misc.apply_template('%(name)s % PARTNER2(%(out)i) = %(in)i', {'name': coupl.name, 'in': k1, 'out': k2}))
                        def_flv.append(misc.apply_template('%(name)s % VAL(%(in)i) %p  =>  %(coupl)s', {'name': coupl.name, 'in': k1, 'coupl': c}))

        # max size needed for the couplings
        max_flavor = max([len(ids) for ids in self.model['merged_particles'].values()], default=0)

        flv_decl = []
        if self.coups_flv_indep:
            flv_decl.append('TYPE(FLV_COUPLING) :: %s' % ', '.join(
                coupl.name for coupl in self.coups_flv_indep))
        if self.coups_flv_dep:
            if self.vector_size:
                flv_decl.append('TYPE(FLV_COUPLING) :: %s' % ', '.join(
                    '%s(VECSIZE_MEMMAX)' % coupl.name
                    for coupl in self.coups_flv_dep))
            else:
                flv_decl.append('TYPE(FLV_COUPLING) :: %s' % ', '.join(
                    coupl.name for coupl in self.coups_flv_dep))

        if self.vector_size:
            include_vector = "include \'../vector.inc\'\n"
            # The public flavour arrays need these extents, but callers already
            # include vector.inc themselves. Do not export its constants into
            # those scopes through USE MODEL_OBJECT.
            module_include_vector = (include_vector +
                'private :: WARP_SIZE,NB_WARP,VECSIZE_MEMMAX\n') \
                if self.coups_flv_dep else ''
            loop_decl = 'integer j_flv_init' if self.coups_flv_dep else ''
        else:
            include_vector = ''
            module_include_vector = ''
            loop_decl = ''
        replace = {'max_flavor': max_flavor,
                   'include_vector': include_vector,
                   'module_include_vector': module_include_vector,
                   'flv_decl': '\n'.join(flv_decl),
                   'loop_decl': loop_decl,
                   'def_flv': '\n'.join(def_flv)}
        fsock = self.open('flavor_couplings.f', format='fortran')
        fsock.writelines(template % replace)

        fsock.close()

        # get the list of matrix couplings
        #for interactions in self.model['interactions']:
            # is it too late?




    def create_couplings_main(self, nb_def_by_file=25):
        """ create couplings.f """

        fsock = self.open('couplings.f', format='fortran')
        
        fsock.writelines("""subroutine coup()
                            use model_object
                            implicit none
                            double precision PI, ZERO
                            logical READLHA
                            parameter  (PI=3.141592653589793d0)
                            parameter  (ZERO=0d0)
                            include \'model_functions.inc\'""")
        if self.vector_size:
            fsock.writelines("include \'../vector.inc\'\n")
        if self.opt['mp']:
            fsock.writelines("""%s MP__PI, MP__ZERO
                                parameter (MP__PI=3.1415926535897932384626433832795e0_16)
                                parameter (MP__ZERO=0e0_16)
                                include \'mp_input.inc\'
                                include \'mp_coupl.inc\'
                        """%self.mp_real_format) 
            
        fsock.writelines("""logical updateloop
                            common /to_updateloop/updateloop
                            include \'input.inc\'
                         """)

        fsock.writelines("""    
                            include \'coupl.inc\'
                            READLHA = .true.
                            include \'intparam_definition.inc\'""")
        if self.opt['mp']:
            fsock.writelines("if (updateloop) then\n")
            fsock.writelines("""include \'mp_intparam_definition.inc\'\n""")
            fsock.writelines("endif\n")
        
        nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // nb_def_by_file 
        nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // nb_def_by_file 
        nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
        nb_coup_dep = 1 + len(self.coups_dep) // nb_def_by_file 
        


        fsock.writelines('\n'.join(\
                    ['call coup%s()' %  (i + 1) for i in range(nb_coup_indep_noloop)]))

        fsock.writelines('if (updateloop) then\n')
        fsock.writelines('\n'.join(\
                    ['call coup%s()' %  (i + 1 + nb_coup_indep_noloop) for i in range(nb_coup_indep_loop)]))
        fsock.writelines('\nendif\n')
        
        fsock.write_comments('\ncouplings needed to be evaluated points by points\n')

        fsock.writelines('\n'.join(\
                    ['call coup%(i)s(%(args)s)' %  {'i': nb_coup_indep + i + 1,
                                                    'args':'1' if self.vector_size  else ''} \
                      for i in range(nb_coup_dep)]))

        # the MP-version is there also for those couplings which do not depend 
        #  on the PSP
        if self.opt['mp']:
            fsock.write_comments('\ncouplings in multiple precision\n')

            fsock.writelines('if (updateloop) then\n')

            fsock.writelines('\n'.join(\
                    ['call mp_coup%s()' %  (i + 1) for i in range(nb_coup_indep)]))
        
            fsock.write_comments('\ncouplings needed to be evaluated points by points\n')

            fsock.writelines('\n'.join(\
                    ['call mp_coup%s()' %  (nb_coup_indep + i + 1) \
                      for i in range(nb_coup_dep)]))

            fsock.writelines('\nendif\n')

        if self.coups_flv_dep or self.coups_flv_indep:
            fsock.writelines('call init_flv_couplings()\n')

        fsock.writelines('''\n return \n end\n''')

        fsock.writelines("""subroutine update_as_param(%(args)s)
                            use model_object
                            implicit none
                            %(args_dep)s
                            double precision PI, ZERO
                            logical READLHA, FIRST
                            data first /.true./
                            save first
                            parameter  (PI=3.141592653589793d0)            
                            parameter  (ZERO=0d0)
                            logical updateloop
                            common /to_updateloop/updateloop
                            include \'model_functions.inc\'
                            double precision Gother
                            
                            double precision model_scale
                            common /model_scale/model_scale
                            """ % \
                            {'args': 'vecid' if (self.vector_size) else '',
                            'args_dep': ' integer vecid' if self.vector_size  else ''}
                         )
        if self.model['running_elements'] and self.opt['mp']:
            # coupling used for the evolution of the running parameters in
            # update_as_param, shared with the multiple precision version
            fsock.writelines("""
                            double precision gother_mp
                            common /to_gother_mp/ gother_mp
                            """)


        if self.opt['export_format'] in ['madevent']:
            fsock.writelines("""
                            include \'../maxparticles.inc\'
                            include \'../cuts.inc\'
                             """)
            if self.vector_size:
                fsock.writelines("""
                            include \'../vector.inc\'
                                 """)
            fsock.writelines("""            
                            include \'../run.inc\'""")        
        elif self.opt['export_format'] in  ['madloop_optimized']:
            if self.vector_size:
                fsock.writelines("""
                            include \'../vector.inc\'
                                 """)
            fsock.writelines("""
                            include \'../maxparticles.inc\'
                            include \'../cuts.inc\'
                            include \'../run.inc\'""")
        else:
            fsock.writelines("""
                            include \'../cuts.inc\'
                            data maxjetflavor,fixed_extra_scale,mue_over_ref,mue_ref_fixed /5,.false.,1d0,91.188/
                            include \'../run.inc\'""")
        fsock.writelines("""
                            double precision alphas 
                            external alphas
                            """)

        fsock.writelines("""include \'input.inc\'
                            include \'coupl.inc\'
                            READLHA = .false.""")
        if self.model['running_elements'] and self.MUE:
            # the parameters depending on the extra scale (muprime**2) are
            # evaluated in intparam_definition.inc: set the scale before
            fsock.writelines(""" if (fixed_extra_scale) then
                                  %s = mue_ref_fixed
                                 else
                                  %s = mue_over_ref*model_scale
                                 endif""" % (self.MUE.name, self.MUE.name))
        fsock.writelines("""    
                            include \'intparam_definition.inc\'\n
                            
                         """)
        
        if self.model['running_elements']:
            running_block = self.model.get_running(self.used_running_key) 
            if running_block:
                MUE = [p for p in self.model.get('parameters')[('external',)] if p.lhablock.lower() == 'loop' and tuple(p.lhacode) == (2,)]

                
                
                fsock.write_comments('calculate the running parameter')
                fsock.writelines(' if(fixed_extra_scale.and.first) then')
                if self.MUE:
                    fsock.writelines(' %s = mue_ref_fixed' % self.MUE.name)
                fsock.writelines(' Gother = SQRT(4.0D0*PI*ALPHAS(mue_ref_fixed))') 
                if self.opt['mp']:
                    fsock.writelines(' gother_mp = Gother')
                fsock.writelines(' first = .false.') 
                for i in range(len(running_block)):
                    fsock.writelines(" call C_RUNNING_%s(Gother) ! %s \n" % (i+1,list(running_block[i])))   
                fsock.writelines(' elseif(.not.fixed_extra_scale) then')
                fsock.writelines(' Gother = G')
                
                if self.MUE:
                    fsock.writelines(' %s = mue_over_ref*model_scale' % self.MUE.name)
                else:
                    misc.sprint('NO MUE')
                    #raise Exception
                
                fsock.writelines(' if(mue_over_ref.ne.1d0)then')
                fsock.writelines('  Gother = SQRT(4.0D0*PI*ALPHAS(mue_over_ref*model_scale))')
                fsock.writelines(' endif')
                if self.opt['mp']:
                    fsock.writelines(' gother_mp = Gother')
                
                for i in range(len(running_block)):
                    fsock.writelines(" call C_RUNNING_%s(Gother) ! %s \n" % (i+1,list(running_block[i])))   
                fsock.writelines('endif')

        nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // nb_def_by_file 
        nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // nb_def_by_file 
        nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
        nb_coup_dep = 1 + len(self.coups_dep) // nb_def_by_file 
                
        fsock.write_comments('\ncouplings needed to be evaluated points by points\n')

        if self.vector_size:
            fsock.writelines("""     ALL_G(VECID) = G   """)

        fsock.writelines('\n'.join(\
                    ['call coup%(i)s(%(args)s)' %  {"i": nb_coup_indep + i + 1, "args": 'vecid' if self.vector_size  else ''} \
                      for i in range(nb_coup_dep)]))
        fsock.writelines('''\n return \n end\n''')



        fsock.writelines("""subroutine update_as_param_vec(%(args)s)

                            implicit none
                            %(args_dep)s
                            double precision PI, ZERO
                            logical READLHA, FIRST
                            data first /.true./
                            save first
                            parameter  (PI=3.141592653589793d0)            
                            parameter  (ZERO=0d0)
                            logical updateloop
                            common /to_updateloop/updateloop
                            include \'model_functions.inc\'
                            double precision Gother
                            
                            double precision model_scale
                            common /model_scale/model_scale
                            """ % \
                            {'args': 'vecid' ,
                            'args_dep': ' integer vecid'}
                         )


        if self.opt['export_format'] in ['madevent']:
            fsock.writelines("""
                            include \'../maxparticles.inc\'
                            include \'../cuts.inc\'
                             """)
            if self.vector_size:
                fsock.writelines("""
                            include \'../vector.inc\'
                                 """)
            fsock.writelines("""            
                            include \'../run.inc\'""")        
        elif self.opt['export_format'] in  ['madloop_optimized']:
            if self.vector_size:
                fsock.writelines("""
                            include \'../vector.inc\'
                                 """)
            fsock.writelines("""
                            include \'../maxparticles.inc\'
                            include \'../cuts.inc\'
                            include \'../run.inc\'""")
        else:
            fsock.writelines("""
                            include \'../cuts.inc\'
                            data maxjetflavor,fixed_extra_scale,mue_over_ref,mue_ref_fixed /5,.false.,1d0,91.188/
                            include \'../run.inc\'""")
        fsock.writelines("""
                            double precision alphas 
                            external alphas
                            """)

        fsock.writelines("""include \'input.inc\'
                            include \'coupl.inc\'
                            READLHA = .false.""")
        fsock.writelines("""    
                            include \'intparam_definition.inc\'\n
                            
                         """)
        
        if self.model['running_elements']:
            running_block = self.model.get_running(self.used_running_key) 
            if running_block:
                MUE = [p for p in self.model.get('parameters')[('external',)] if p.lhablock.lower() == 'loop' and tuple(p.lhacode) == (2,)]

                
                
                fsock.write_comments('calculate the running parameter')
                fsock.writelines(' if(fixed_extra_scale.and.first) then')
                if self.MUE:
                    fsock.writelines(' %s = mue_ref_fixed' % self.MUE.name)
                fsock.writelines(' Gother = SQRT(4.0D0*PI*ALPHAS(mue_ref_fixed))') 
                fsock.writelines(' first = .false.') 
                for i in range(len(running_block)):
                    fsock.writelines(" call C_RUNNING_%s(Gother) ! %s \n" % (i+1,list(running_block[i])))   
                fsock.writelines(' elseif(.not.fixed_extra_scale) then')
                fsock.writelines(' Gother = G')
                
                if self.MUE:
                    fsock.writelines(' %s = mue_over_ref*model_scale' % self.MUE.name)
                else:
                    misc.sprint('NO MUE')
                    #raise Exception
                
                fsock.writelines(' if(mue_over_ref.ne.1d0)then')
                fsock.writelines('  Gother = SQRT(4.0D0*PI*ALPHAS(mue_over_ref*model_scale))')
                fsock.writelines(' endif')
                
                for i in range(len(running_block)):
                    fsock.writelines(" call C_RUNNING_%s(Gother) ! %s \n" % (i+1,list(running_block[i])))   
                fsock.writelines('endif')

        nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // nb_def_by_file 
        nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // nb_def_by_file 
        nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
        nb_coup_dep = 1 + len(self.coups_dep) // nb_def_by_file 
                
        fsock.write_comments('\ncouplings needed to be evaluated points by points\n')

        if self.vector_size:
            fsock.writelines("""     ALL_G(VECID) = G   """)

        fsock.writelines('\n'.join(\
                    ['call coup_vec%(i)s(%(args)s)' %  {"i": nb_coup_indep + i + 1, "args": 'vecid'} \
                      for i in range(nb_coup_dep)]))
        fsock.writelines('''\n return \n end\n''')


        fsock.writelines("""subroutine update_as_param2(mu_r2,as2 %(args)s)

                            use model_object
                            implicit none
                            
                            double precision PI
                            parameter  (PI=3.141592653589793d0)
                            double precision mu_r2, as2
                            %(args_dep)s
                            include \'model_functions.inc\'"""%
                            {'args': ',vecid' if self.vector_size else '',
                            'args_dep': ' integer vecid' if self.vector_size else ''
                            })
        fsock.writelines("""include \'input.inc\'
                         """)
        if self.vector_size:
            fsock.writelines("       include \'../vector.inc\'\n")
        fsock.writelines("""include \'coupl.inc\'
                            double precision model_scale
                            common /model_scale/model_scale
                            """)
        fsock.writelines("""
                            if (mu_r2.gt.0d0) MU_R = DSQRT(mu_r2)
                            model_scale = DSQRT(mu_r2)
                            G = SQRT(4.0d0*PI*AS2) 
                            AS = as2

                            CALL UPDATE_AS_PARAM(%(args)s)
                         """%
                            {'args': 'vecid' if self.vector_size  else '',
                            'args_dep': ' integer vecid' if self.vector_size else ''
                            }
                            )
                         
                         
        fsock.writelines('''\n return \n end\n''')

        # fsock.writelines("""subroutine update_model_to_scale(scale)
        #                     ! scale in GeV
        #                     implicit none
        #                     double precision scale
        #                     double precision PI
        #                     double precision alphas
        #                     external alphas
        #                     parameter  (PI=3.141592653589793d0)
        #                     double precision mu_r2, as2
        #                     include \'model_functions.inc\'""")
        # fsock.writelines("""include \'input.inc\'
        #                     include \'../vector.inc\'
        #                     include \'coupl.inc\'
        #                     """)
        # fsock.writelines("""
        #                     AS = ALPHAS(scale)
        #                     AS2 = AS*AS
        #                     call update_as_param2(scale**2, AS2)
        #                  """)
        # fsock.writelines('''\n return \n end\n''')




        if self.opt['mp']:
            fsock.writelines("""subroutine mp_update_as_param()
    
                                implicit none
                                logical READLHA
                                include \'model_functions.inc\'""")
            if self.vector_size:
                fsock.writelines("""include \'../vector.inc\'\n""")
            fsock.writelines("""%s MP__PI, MP__ZERO
                                    parameter (MP__PI=3.1415926535897932384626433832795e0_16)
                                    parameter (MP__ZERO=0e0_16)
                                    include \'mp_input.inc\'
                                    include \'mp_coupl.inc\'
                            """%self.mp_real_format)
            fsock.writelines("""include \'input.inc\'""")

            fsock.writelines("""include \'coupl.inc\'""")
            if self.model['running_elements']:
                fsock.writelines("""
                                double precision gother_mp, gother_eff
                                common /to_gother_mp/ gother_mp
                                """)
            fsock.writelines("""include \'actualize_mp_ext_params.inc\'
                                READLHA = .false.
                                include \'mp_intparam_definition.inc\'\n
                             """)
            
            nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // nb_def_by_file 
            nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // nb_def_by_file 
            nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
            nb_coup_dep = 1 + len(self.coups_dep) // nb_def_by_file 

            if self.model['running_elements']:
                #running_block = self.model.get_running(self.used_running_key) 
                if running_block:
                    fsock.write_comments('calculate the running parameter')
                    # same coupling as the double precision version (fixed
                    # or dynamical extra scale); G if it was not called
                    fsock.writelines(" gother_eff = gother_mp")
                    fsock.writelines(" if (gother_eff.le.0d0) gother_eff = G")
                    for i in range(len(running_block)):
                        fsock.writelines(" call MP_C_RUNNING_%s(gother_eff) ! %s \n" % (i+1,list(running_block[i])))   
            
                    
            fsock.write_comments('\ncouplings needed to be evaluated points by points\n')
    
            fsock.writelines('\n'.join(\
                        ['call mp_coup%s()' %  (nb_coup_indep + i + 1) \
                          for i in range(nb_coup_dep)]))
            fsock.writelines('''\n return \n end\n''')
            
        if self.model['running_elements'] and running_block:
            self.write_running_blocks(fsock, running_block)
    
    def write_running_blocks(self, fsock, running_block):
        
        for block_nb, runparams in enumerate(running_block):
            text = self.write_one_running_block(block_nb, runparams)
            fsock.writelines(text)
            
    
    template_running_gs_gs2 = """
                  SUBROUTINE %(mp)sC_RUNNING_%(block_nb)i(GMU)

      IMPLICIT NONE
      DOUBLE PRECISION PI
      PARAMETER  (PI=3.141592653589793D0)

      include 'input.inc'
      %(mpinput)s

      include '../cuts.inc'
      %(include_vector)s
      INCLUDE 'coupl.inc'
      double precision GMU


      double complex mat1(%(size)i,%(size)i), mat2(%(size)i,%(size)i), fullmat(%(size)i,%(size)i), matexp(%(size)i,%(size)i)
      data mat2 /%(mat2)s/
      data mat1 /%(mat1)s/
      double precision C0(%(size)i),Cout(%(size)i)
      data C0 /%(size)i * 0d0/
      logical first
      data first /.true./
      integer i,j,k
      double precision G0,beta0, alphas
      external alphas
      data G0 /0d0/
      double precision r1,r2
      if (first) then
         %(initc0)s
         G0 = SQRT(4.0D0*PI*ALPHAS(mdl__%(scale)s__scale))
         %(check_scale)s
         first = .false.
      endif
      beta0 = 11. - 2./3. * maxjetflavor
      r1 = (1/GMU -1/G0)/ beta0
      r2 = DLOG(G0/GMU)/beta0
      do j=1,%(size)i
         do i=1,%(size)i
            fullmat(j,i) = mat1(j,i) *r1 + mat2(j,i)*r2
         enddo
      enddo
      call c8mat_expm1( %(size)i, fullmat, matexp)
      do j=1,%(size)i
         Cout(j) = 0d0
      enddo

      do i=1,%(size)i
         do j=1,%(size)i
            Cout(j) = Cout(j) + matexp(j,i) * c0(i)
         enddo
      enddo

      %(assignc)s

      return
      end
            """
            
    template_running_gs2 = """
                  SUBROUTINE %(mp)sC_RUNNING_%(block_nb)i(GMU)

      IMPLICIT NONE
      DOUBLE PRECISION PI
      PARAMETER  (PI=3.141592653589793D0)

      include '../cuts.inc'
      %(include_vector)s
      INCLUDE 'input.inc'
      %(mpinput)s
      INCLUDE 'coupl.inc'
      double precision GMU

      double complex mat2(%(size)i,%(size)i), fullmat(%(size)i,%(size)i), matexp(%(size)i,%(size)i)
      data mat2 /%(mat2)s/
      double precision C0(%(size)i),Cout(%(size)i)
      data C0 /%(size)i * 0d0/
      logical first
      data first /.true./
      integer i,j,k
      double precision G0,beta0, alphas
      external alphas
      data G0 /0d0/
      double precision r1,r2
      if (first) then
         %(initc0)s
         G0 = SQRT(4.0D0*PI*ALPHAS(mdl__%(scale)s__scale))
         %(check_scale)s
         first = .false.
      endif
      beta0 = 11. - 2./3. * maxjetflavor
      r2 = DLOG(G0/GMU) / beta0 
      do j=1,%(size)i
         do i=1,%(size)i
            fullmat(j,i) = mat2(j,i)*r2
         enddo
      enddo
      call c8mat_expm1( %(size)i, fullmat, matexp)
      do j=1,%(size)i
         Cout(j) = 0d0
      enddo

      do i=1,%(size)i
         do j=1,%(size)i
            Cout(j) = Cout(j) + matexp(j,i) * c0(i)
         enddo
      enddo

      %(assignc)s

      return
      end
            """
            
    template_running_x3 = """
    SUBROUTINE %(mp)sC_RUNNING_%(block_nb)i(GMU)

      IMPLICIT NONE
      DOUBLE PRECISION PI
      PARAMETER  (PI=3.141592653589793D0)

       include '../cuts.inc'
       %(include_vector)s
      INCLUDE 'input.inc'
      %(mpinput)s
      INCLUDE 'coupl.inc'
      double precision GMU

      double complex mat3
      data mat3 /%(mat3)s/
      double precision C0
      data C0 /0d0/
      logical first
      data first /.true./
      integer i,j,k
      if (first) then
         C0 = %(mp)s%(initc0)s
         first = .false.
         %(check_scale)s
      endif
      
      %(mp)s%(assignc)s =  1/DSQRT( 1/C0/C0 - 2*mat3 *DLOG(MU_R/mdl__%(scale)s__scale))
      
      return
      end
      """
    
    def get_scales(self):

        scales = set()
        
        for elements in self.model["running_elements"]:
            for params in elements.run_objects:
                sparams = [str(p) for p in params]
                if not any(param in runparams for param in sparams):
                    continue
                if 'aS' in sparams or sparams.count('G') == 2:
                    to_update = mat2
                    prefact = 4*math.pi
                    try:
                        sparams.remove('aS')
                    except:
                        sparams.remove('G')
                        sparams.remove('G')
                else:
                    to_update = mat1
                    sparams.remove('G')
                    prefact = 16*math.pi**2
                    
                if len(sparams) == 3:
                    if len(set(sparams)) !=1:
                        raise Exception( "Not supported type of running")
                    mat3 = eval(elements.value)
                    continue
                elif len(sparams) !=2:
                    raise Exception("Not supported type of running")
                id1 = runparams.index(sparams[0])
                id2 = runparams.index(sparams[1])
                assert to_update[id1][id2] == 0
                to_update[id1][id2] = eval(elements.value)*prefact
                for param in params:
                    scales.add(param.lhablock)

        try:
            scales.remove('SMINPUTS')
        except Exception:
            pass

        return scales


    def write_one_running_block(self, block_nb, runparams):
               
        runparams = list(runparams)
        
        size = len(runparams) 
        mat1=[[0]*size for _ in range(size)]
        mat2=[[0]*size for _ in range(size)]
        mat3=0
        scales = set()
        
        for elements in self.model["running_elements"]:
            for params in elements.run_objects:
                sparams = [str(p) for p in params]
                if not any(param in runparams for param in sparams):
                    continue
                if 'aS' in sparams or sparams.count('G') == 2:
                    to_update = mat2
                    prefact = 4*math.pi
                    try:
                        sparams.remove('aS')
                    except:
                        sparams.remove('G')
                        sparams.remove('G')
                else:
                    to_update = mat1
                    sparams.remove('G')
                    prefact = 16*math.pi**2
                    
                if len(sparams) == 3:
                    if len(set(sparams)) !=1:
                        raise Exception( "Not supported type of running")
                    mat3 = eval(elements.value)
                    continue
                elif len(sparams) !=2:
                    raise Exception("Not supported type of running")
                id1 = runparams.index(sparams[0])
                id2 = runparams.index(sparams[1])
                assert to_update[id1][id2] == 0
                try:
                    to_update[id1][id2] = eval(elements.value)*prefact
                except Exception:
                    to_update[id1][id2] = '%s *( %s)' % (prefact, elements.value) 

                for param in params:
                    scales.add(param.lhablock)

        try:
            scales.remove('SMINPUTS')
        except Exception:
            pass
        
        data = {}
        data['block_nb'] = block_nb+1
        data['size'] = size
        data['mp'] = ''
        if mat3:
            template = self.template_running_x3
            data['mat3']
            data['initc0'] = "MDL_%s" % runparams[0]
            data['assignc'] = "MDL_%s" % runparams[0]
            text = template % data
            if self.opt['mp']:
                data['mp'] = 'MP_'
                data['initc0'] = "MP__MDL_%s" % runparams[0]
                data['assignc'] = "MP__MDL_%s" % runparams[0]
                text += template % data 
            return text
        
        data['initc0'] = "\n".join(["c0(%i) = MDL_%s" % (i+1, name)
                                    for i, name in enumerate(runparams)])
        data['assignc'] = "\n".join(["MDL_%s = COUT(%i)" % (name,i+1)
                                    for i, name in enumerate(runparams)])
        data['mp'] = ''
        data['check_scale'] = ''
        
        if len(scales) == 1:
            data['scale'] = scales.pop()
        else:
            one_scale = scales.pop()
            data['scale'] = one_scale
            for scale in scales:
                check_scale = """ if (MDL__%(1)s__SCALE.ne.MDL__%(2)s__SCALE) then
                write(*,*) 'ERROR scale %(1)s and %(2)s need to be equal for the running'
                stop 5
                endif
                """
                data['check_scale'] += check_scale % {'1': one_scale, '2': scale}           

        # need to compute the matrices
        # careful: some components are proportional to aS
        # need to convert those to G^2
        # need to be careful with prefactor included (none yet)

        
        
        
        
        data['mat1'] = ",".join(["%e" % mat1[j][i] if not isinstance(mat1[j][i], str) else "%e" %0  for i in range(data['size']) for j in range(data['size'])])
        data['mat2'] = ",".join(["%e" % mat2[j][i] if not isinstance(mat2[j][i], str) else "%e" %0 for i in range(data['size']) for j in range(data['size'])])
        
        # add initialization for parameter that have coupling parameter
        for i in range(data['size']):
            for j in range(data['size']):
                if isinstance(mat1[i][j], str):
                    towrite = mat1[i][j].replace('cmath.pi', 'pi')
                    towrite = towrite.replace('cmath.sqrt(', 'SQRT(1d0*')
                    towrite = towrite.replace('math.pi', 'pi')
                    towrite = towrite.replace('math.sqrt(', 'SQRT(1d0*')
                    data['initc0'] += "\n   MAT1(%i,%i) = %s" % (i+1, j+1, towrite)
                if isinstance(mat2[i][j], str):
                    towrite = mat2[i][j].replace('cmath.pi', 'pi')
                    towrite = towrite.replace('cmath.sqrt(', 'SQRT(1d0*')
                    towrite = towrite.replace('math.pi', 'pi')
                    towrite = towrite.replace('math.sqrt(', 'SQRT(1d0*')
                    data['initc0'] += "\n   MAT2(%i,%i) = %s" % (i+1, j+1, towrite)

        data['mpinput'] =''
        # vector.inc only exists in the madevent output (not in aMC@NLO)
        data['include_vector'] = "include '../vector.inc'" if self.vector_size else ''
        if any(mat1[i][j] for i,j in zip(range(size),range(size))):
            template = self.template_running_gs_gs2
        else:
            template = self.template_running_gs2
        
        text = template % data
        if self.opt['mp']:
            data['mp'] = 'MP_'
            data['mpinput']="INCLUDE 'mp_input.inc'"
            data['initc0'] = "\n".join(["c0(%i) = MP__MDL_%s" % (i+1, name)
                                    for i, name in enumerate(runparams)])
            # add initialization for parameter that have coupling parameter
            for i in range(data['size']):
                for j in range(data['size']):
                    if isinstance(mat1[i][j], str):
                        towrite = mat1[i][j].replace('cmath.pi', 'MP__pi')
                        towrite = towrite.replace('cmath.sqrt(', 'SQRT((1_E16*')
                        towrite = towrite.replace('math.pi', 'MP__pi')
                        towrite = towrite.replace('math.sqrt(', 'SQRT(1_E16*')
                        data['initc0'] += "\n   MAT1(%i,%i) = %s" % (i+1, j+1, mat1[i][j].replace('MDL_', 'MP__MDL_'))
                    if isinstance(mat2[i][j], str):
                        towrite = mat2[i][j].replace('cmath.pi', 'MP__pi')
                        towrite = towrite.replace('cmath.sqrt(', 'SQRT((1_E16*')
                        towrite = towrite.replace('math.pi', 'MP__pi')
                        towrite = towrite.replace('math.sqrt(', 'SQRT(1_E16*')
                        data['initc0'] += "\n   MAT2(%i,%i) = %s" % (i+1, j+1, mat2[i][j].replace('MDL_', 'MP__MDL_'))

            data['assignc'] = "\n".join(["MP__MDL_%s = COUT(%i)" % (name,i+1)
                                    for i, name in enumerate(runparams)])
            text += template % data   
            
        return text

    def create_couplings_part(self, nb_file, data, dp=True, mp=False, vec=False):
        """ create couplings[nb_file].f containing information coming from data.
        Outputs the computation of the double precision and/or the multiple
        precision couplings depending on the parameters dp and mp.
        If mp is True and dp is False, then the prefix 'MP_' is appended to the
        filename and subroutine name.
        """

        if self.opt['loop_induced']:
            vec = False
        
        fsock = self.open('%scouplings%s.f' %('mp_' if mp and not dp else '',
                                                     nb_file), format='fortran')
        fsock.writelines("""subroutine %(mp)scoup%(nb_file)s( %(args)s)
          use model_object
          implicit none
          %(def_args)s
          include \'model_functions.inc\'"""% {'mp': 'mp_' if mp and not dp else '',
                                               'nb_file': nb_file,
                                               'args': 'vecid' if (vec and not mp) else '',
                                               'def_args': '  integer vecid' if vec else ''})

        if self.vector_size:
            fsock.writelines("""include '../vector.inc'\n""")

        if dp:
            fsock.writelines("""
              double precision PI, ZERO
              parameter  (PI=3.141592653589793d0)
              parameter  (ZERO=0d0)
              include 'input.inc'""")
            fsock.writelines("""include 'coupl.inc'""")
        if mp:
            fsock.writelines("""%s MP__PI, MP__ZERO
                                parameter (MP__PI=3.1415926535897932384626433832795e0_16)
                                parameter (MP__ZERO=0e0_16)
                                include \'mp_input.inc\'
                                include \'mp_coupl.inc\'
                        """%self.mp_real_format) 

        for coupling in data:
            if dp:  

                fsock.writelines('%(name)s%(index)s = %(expr)s' % {'name': coupling.name,
                                          'index': '(vecid)' if vec else '',
                                          'expr': self.p_to_f.parse(coupling.expr)})
            if mp:
                fsock.writelines('%(mp)s%(name)s%(index)s = %(expr)s' % {'mp': self.mp_prefix,
                                          'name': coupling.name,
                                          'index': '', #no vectorization in quadruple
                                          'expr': self.mp_p_to_f.parse(coupling.expr)})
        fsock.writelines('end')
        
        
    def create_couplings_part_vec(self, nb_file, data, dp=True, mp=False, vec=True):
        """ create couplings[nb_file].f containing information coming from data.
        Outputs the computation of the double precision and/or the multiple
        precision couplings depending on the parameters dp and mp.
        If mp is True and dp is False, then the prefix 'MP_' is appended to the
        filename and subroutine name.
        """
        
        fsock = self.open('%scouplings_vec%s.f' %('mp_' if mp and not dp else '',
                                                     nb_file), format='fortran')
        fsock.writelines("""subroutine %(mp)scoup_vec%(nb_file)s( %(args)s)
          use couplings        
          implicit none
          %(def_args)s
          include \'model_functions.inc\'"""% {'mp': 'mp_' if mp and not dp else '',
                                               'nb_file': nb_file,
                                               'args': 'vecid' ,
                                               'def_args': '  integer vecid'})

        if self.vector_size:
            fsock.writelines("""include '../vector.inc'\n""")

        if dp:
            fsock.writelines("""
              double precision PI, ZERO
              parameter  (PI=3.141592653589793d0)
              parameter  (ZERO=0d0)
              include 'input.inc'""")
            fsock.writelines("""include 'coupl.inc'""")
        if mp:
            fsock.writelines("""%s MP__PI, MP__ZERO
                                parameter (MP__PI=3.1415926535897932384626433832795e0_16)
                                parameter (MP__ZERO=0e0_16)
                                include \'mp_input.inc\'
                                include \'mp_coupl.inc\'
                        """%self.mp_real_format) 

        for coupling in data:
            if dp:  
                fsock.writelines('%(name)s%(index)s = %(expr)s' % {'name': coupling.name+'_vec',
                                          'index': '(vecid)',
                                          'expr': self.p_to_f.parse(coupling.expr)})
            if mp:
                fsock.writelines('%(mp)s%(name)s%(index)s = %(expr)s' % {'mp': self.mp_prefix,
                                          'name': coupling.name,
                                          'index': '', #no vectorization in quadruple
                                          'expr': self.mp_p_to_f.parse(coupling.expr)})
        fsock.writelines('end')

    def create_model_functions_inc(self):
        """ Create model_functions.inc which contains the various declarations
        of auxiliary functions which might be used in the couplings expressions
        """

        additional_fct = []
        # check for functions define in the UFO model
        ufo_fct = self.model.get('functions')
        if ufo_fct:
            for fct in ufo_fct:
                # already handle by default
                if str(fct.name) not in ["complexconjugate", "re", "im", "sec", 
                       "csc", "asec", "acsc", "theta_function", "cond", 
                       "condif", "reglogp", "reglogm", "reglog", "recms", "arg",
                                    "grreglog","regsqrt","B0F","b0f","sqrt_trajectory",
                                    "log_trajectory"]:
                    additional_fct.append(fct.name)
        # put in lower case and remove duplicate
        additional_fct = list({f.lower():'' for f in additional_fct if f.lower() not in ['condif', 'reglog', 'reglogp', 'reglogm', 'recms', 'arg', 'grreglog', 'regsqrt']}) 
        fsock = self.open('model_functions.inc', format='fortran')
        fsock.writelines("""double complex cond
          double complex condif
          double complex reglog
          double complex reglogp
          double complex reglogm
          double complex regsqrt
          double complex grreglog
          double complex recms
          double complex arg
          double complex B0F
          double complex sqrt_trajectory
          double complex log_trajectory
          %s
          """ % "\n".join(["          double complex %s" % i for i in additional_fct]))

        
        if self.opt['mp']:
            fsock.writelines("""%(complex_mp_format)s mp_cond
          %(complex_mp_format)s mp_condif
          %(complex_mp_format)s mp_reglog
          %(complex_mp_format)s mp_reglogp
          %(complex_mp_format)s mp_reglogm
          %(complex_mp_format)s mp_regsqrt
          %(complex_mp_format)s mp_grreglog
          %(complex_mp_format)s mp_recms
          %(complex_mp_format)s mp_arg
          %(complex_mp_format)s mp_B0F
          %(complex_mp_format)s mp_sqrt_trajectory
          %(complex_mp_format)s mp_log_trajectory
          %(additional)s
          """ %\
          {"additional": "\n".join(["          %s mp_%s" % (self.mp_complex_format, i) for i in additional_fct]),
           'complex_mp_format':self.mp_complex_format
           }) 

    def create_model_functions_def(self):
        """ Create model_functions.f which contains the various definitions
        of auxiliary functions which might be used in the couplings expressions
        Add the functions.f functions for formfactors support
        """

        fsock = self.open('model_functions.f', format='fortran')
        fsock.writelines(r"""double complex function cond(condition,truecase,falsecase)
          implicit none
          double complex condition,truecase,falsecase
          if(condition.eq.(0.0d0,0.0d0)) then
             cond=truecase
          else
             cond=falsecase
          endif
          end
          
          double complex function condif(condition,truecase,falsecase)
          implicit none
          logical condition
          double complex truecase,falsecase
          if(condition) then
             condif=truecase
          else
             condif=falsecase
          endif
          end

          double complex function recms(condition,expr)
          implicit none
          logical condition
          double complex expr
          if(condition)then
             recms=expr
          else
             recms=dcmplx(dble(expr))
          endif
          end

          double complex function reglog(arg_in)
          implicit none
          double complex TWOPII
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double complex arg_in
          double complex arg
          arg=arg_in
          if(dabs(dimag(arg)).eq.0.0d0)then
             arg=dcmplx(dble(arg),0.0d0)
          endif
          if(dabs(dble(arg)).eq.0.0d0)then
             arg=dcmplx(0.0d0,dimag(arg))
          endif
          if(arg.eq.(0.0d0,0.0d0)) then
             reglog=(0.0d0,0.0d0)
          else
             reglog=log(arg)
          endif
          end

          double complex function reglogp(arg_in)
          implicit none
          double complex TWOPII
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double complex arg_in
          double complex arg
          arg=arg_in
          if(dabs(dimag(arg)).eq.0.0d0)then
             arg=dcmplx(dble(arg),0.0d0)
          endif
          if(dabs(dble(arg)).eq.0.0d0)then
             arg=dcmplx(0.0d0,dimag(arg))
          endif
          if(arg.eq.(0.0d0,0.0d0))then
             reglogp=(0.0d0,0.0d0)
          else
             if(dble(arg).lt.0.0d0.and.dimag(arg).lt.0.0d0)then
                reglogp=log(arg) + TWOPII
             else
                reglogp=log(arg)
             endif
          endif
          end

          double complex function reglogm(arg_in)
          implicit none
          double complex TWOPII
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double complex arg_in
          double complex arg
          arg=arg_in
          if(dabs(dimag(arg)).eq.0.0d0)then
             arg=dcmplx(dble(arg),0.0d0)
          endif
          if(dabs(dble(arg)).eq.0.0d0)then
             arg=dcmplx(0.0d0,dimag(arg))
          endif
          if(arg.eq.(0.0d0,0.0d0))then
             reglogm=(0.0d0,0.0d0)
          else
             if(dble(arg).lt.0.0d0.and.dimag(arg).gt.0.0d0)then
                reglogm=log(arg) - TWOPII
             else
                reglogm=log(arg)
             endif
          endif
          end

          double complex function regsqrt(arg_in)
          implicit none
          double complex arg_in
          double complex arg
          arg=arg_in
          if(dabs(dimag(arg)).eq.0.0d0)then
             arg=dcmplx(dble(arg),0.0d0)
          endif
          if(dabs(dble(arg)).eq.0.0d0)then
             arg=dcmplx(0.0d0,dimag(arg))
          endif
          regsqrt=sqrt(arg)
          end

          double complex function grreglog(logsw,expr1_in,expr2_in)
          implicit none
          double complex TWOPII
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double complex expr1_in,expr2_in
          double complex expr1,expr2
          double precision logsw
          double precision imagexpr
          logical firstsheet
          expr1=expr1_in
          expr2=expr2_in
          if(dabs(dimag(expr1)).eq.0.0d0)then
             expr1=dcmplx(dble(expr1),0.0d0)
          endif
          if(dabs(dble(expr1)).eq.0.0d0)then
             expr1=dcmplx(0.0d0,dimag(expr1))
          endif
          if(dabs(dimag(expr2)).eq.0.0d0)then
             expr2=dcmplx(dble(expr2),0.0d0)
          endif
          if(dabs(dble(expr2)).eq.0.0d0)then
             expr2=dcmplx(0.0d0,dimag(expr2))
          endif
          if(expr1.eq.(0.0d0,0.0d0))then
             grreglog=(0.0d0,0.0d0)
          else
             imagexpr=dimag(expr1)*dimag(expr2)
             firstsheet=imagexpr.ge.0.0d0
             firstsheet=firstsheet.or.dble(expr1).ge.0.0d0
             firstsheet=firstsheet.or.dble(expr2).ge.0.0d0
             if(firstsheet)then
                grreglog=log(expr1)
             else
                if(dimag(expr1).gt.0.0d0)then
                   grreglog=log(expr1) - logsw*TWOPII
                else
                   grreglog=log(expr1) + logsw*TWOPII
                endif
             endif
          endif
          end

          module b0f_caching

          type b0f_node
          double complex p2,m12,m22
          double complex value
          type(b0f_node),pointer::parent
          type(b0f_node),pointer::left
          type(b0f_node),pointer::right
          end type b0f_node

          contains

          subroutine b0f_search(item, head, find)
          implicit none
          type(b0f_node),pointer,intent(inout)::head,item
          logical,intent(out)::find
          type(b0f_node),pointer::item1
          integer::icomp
          find=.false.
          nullify(item%parent)
          nullify(item%left)
          nullify(item%right)
          if(.not.associated(head))then
             head => item
             return
          endif
          item1 => head
          do
             icomp=b0f_node_compare(item,item1)
             if(icomp.lt.0)then
                if(.not.associated(item1%left))then
                   item1%left => item
                   item%parent => item1
                   exit
                else
                   item1 => item1%left
                endif
             elseif(icomp.gt.0)then
                if(.not.associated(item1%right))then
                   item1%right => item
                   item%parent => item1
                   exit
                else
                   item1 => item1%right
                endif
             else
                find=.true.
                item%value=item1%value
                exit
             endif
          enddo
          return
          end

          integer function b0f_node_compare(item1,item2) result(res)
          implicit none
          type(b0f_node),pointer,intent(in)::item1,item2
          res=complex_compare(item1%p2,item2%p2)
          if(res.ne.0)return
          res=complex_compare(item1%m22,item2%m22)
          if(res.ne.0)return
          res=complex_compare(item1%m12,item2%m12)
          return
          end

          integer function real_compare(r1,r2) result(res)
          implicit none
          double precision r1,r2
          double precision maxr,diff
          double precision tiny
          parameter (tiny=-1d-14)
          maxr=max(abs(r1),abs(r2))
          diff=r1-r2
          if(maxr.le.1d-99.or.abs(diff)/max(maxr,1d-99).le.abs(tiny))then
             res=0
             return
          endif
          if(diff.gt.0d0)then
             res=1
             return
          else
             res=-1
             return
          endif
          end

          integer function complex_compare(c1,c2) result(res)
          implicit none
          double complex c1,c2
          double precision r1,r2
          r1=dble(c1)
          r2=dble(c2)
          res=real_compare(r1,r2)
          if(res.ne.0)return
          r1=dimag(c1)
          r2=dimag(c2)
          res=real_compare(r1,r2)
          return
          end

          end module b0f_caching

          double complex function B0F(p2,m12,m22)
          use b0f_caching
          implicit none
          double complex p2,m12,m22
          double complex zero,TWOPII
          parameter (zero=(0.0d0,0.0d0))
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double precision M,M2,Ga,Ga2
          double precision tiny
          parameter (tiny=-1d-14)
          double complex logterms
          double complex log_trajectory
          logical use_caching
          parameter (use_caching=.true.)
          type(b0f_node),pointer::item
          type(b0f_node),pointer,save::b0f_bt
          integer init
          save init
          data init /0/
          logical find
          IF(m12.eq.zero)THEN
c           it is a special case
c           refer to Eq.(5.48) in arXiv:1804.10017
            M=DBLE(p2) ! M^2
            M2=DBLE(m22) ! M2^2
            IF(M.LT.tiny.OR.M2.LT.tiny)THEN
            WRITE(*,*)'ERROR:B0F is not well defined when M^2,M2^2<0'
            STOP
            ENDIF
            M=DSQRT(DABS(M))
            M2=DSQRT(DABS(M2))
            IF(M.EQ.0d0)THEN
               Ga=0d0
            ELSE
               Ga=-DIMAG(p2)/M
            ENDIF
            IF(M2.EQ.0d0)THEN
               Ga2=0d0
            ELSE
               Ga2=-DIMAG(m22)/M2
            ENDIF
            IF(p2.ne.m22.and.p2.ne.zero.and.m22.ne.zero)THEN
               b0f=(m22-p2)/p2*LOG((m22-p2)/m22)
               IF(M.GT.M2.and.Ga*M2.GT.Ga2*M)THEN
                  b0f=b0f-TWOPII
               ENDIF
               RETURN
            ELSE
                WRITE(*,*)'ERROR:B0F is not supported for a simple form'
                STOP
            ENDIF
          ENDIF
c         the general case
c         trajectory method as advocated in arXiv:1804.10017 (Eq.(E.47))
          if(use_caching)then
             if(init.eq.0)then
                nullify(b0f_bt)
                init=1
             endif
             allocate(item)
             item%p2=p2
             item%m12=m12
             item%m22=m22
             find=.false.
             call b0f_search(item,b0f_bt,find)
             if(find)then
                b0f=item%value
                deallocate(item)
                return
             else
                logterms=log_trajectory(100,p2,m12,m22)
                b0f=-LOG(p2/m22)+logterms
                item%value=b0f
                return
             endif
          else
             logterms=log_trajectory(100,p2,m12,m22)
             b0f=-LOG(p2/m22)+logterms
          endif
          RETURN
          end

          double complex function sqrt_trajectory(n_seg,p2,m12,m22)
c         only needed when p2*m12*m22=\=0
          implicit none
          integer n_seg ! number of segments
          double complex p2,m12,m22
          double complex zero,one
          parameter (zero=(0.0d0,0.0d0),one=(1.0d0,0.0d0))
          double complex gamma0,gamma1
          double precision M,Ga,dGa,Ga_start
          double precision Gai,intersection
          double complex argim1,argi,p2i
          double complex gamma0i,gamma1i
          double precision tiny
          parameter (tiny=-1d-24)
          integer i
          double precision prefactor
          IF(ABS(p2*m12*m22).EQ.0d0)THEN
            WRITE(*,*)'ERROR:sqrt_trajectory works when p2*m12*m22/=0'
            STOP
          ENDIF
          M=DBLE(p2) ! M^2
          M=DSQRT(DABS(M))
          IF(M.EQ.0d0)THEN
             Ga=0d0
          ELSE
             Ga=-DIMAG(p2)/M
          ENDIF
c         Eq.(5.37) in arXiv:1804.10017
          gamma0=one+m12/p2-m22/p2
          gamma1=m12/p2-dcmplx(0d0,1d0)*ABS(tiny)/p2
          IF(ABS(Ga).EQ.0d0)THEN
             sqrt_trajectory=SQRT(gamma0**2-4d0*gamma1)
             RETURN
          ENDIF
c         segments from -DABS(tiny*Ga) to Ga
          Ga_start=-DABS(tiny*Ga)
          dGa=(Ga-Ga_start)/n_seg
          prefactor=1d0
          Gai=Ga_start
          p2i=dcmplx(M**2,-Gai*M)
          gamma0i=one+m12/p2i-m22/p2i
          gamma1i=m12/p2i-dcmplx(0d0,1d0)*ABS(tiny)/p2i
          argim1=gamma0i**2-4d0*gamma1i
          DO i=1,n_seg
             Gai=dGa*i+Ga_start
             p2i=dcmplx(M**2,-Gai*M)
             gamma0i=one+m12/p2i-m22/p2i
             gamma1i=m12/p2i-dcmplx(0d0,1d0)*ABS(tiny)/p2i
             argi=gamma0i**2-4d0*gamma1i
             IF(DIMAG(argi)*DIMAG(argim1).LT.0d0)THEN
                intersection=DIMAG(argim1)*(DBLE(argi)-DBLE(argim1))
                intersection=intersection/(DIMAG(argi)-DIMAG(argim1))
                intersection=intersection-DBLE(argim1)
                IF(intersection.GT.0d0)THEN
                   prefactor=-prefactor
                ENDIF
             ENDIF
             argim1=argi
          ENDDO
          sqrt_trajectory=SQRT(gamma0**2-4d0*gamma1)*prefactor
          RETURN
          end

          double complex function log_trajectory(n_seg,p2,m12,m22)
c         sum of log terms appearing in Eq.(5.35) of arXiv:1804.10017
c         only needed when p2*m12*m22=\=0
          implicit none
c         4 possible logarithms appearing in Eq.(5.35) of arXiv:1804.10017
c         log(arg(i)) with arg(i) for i=1 to 4
c         i=1: (ga_{+}-1)
c         i=2: (ga_{-}-1)
c         i=3: (ga_{+}-1)/ga_{+}
c         i=4: (ga_{-}-1)/ga_{-}
          integer n_seg ! number of segments
          double complex p2,m12,m22
          double complex zero,one,half,TWOPII
          parameter (zero=(0.0d0,0.0d0),one=(1.0d0,0.0d0))
          parameter (half=(0.5d0,0.0d0))
          parameter (TWOPII=2.0d0*3.1415926535897932d0*(0.0d0,1.0d0))
          double complex gamma0,gammap,gammam,sqrtterm
          double precision M,Ga,dGa,Ga_start
          double precision Gai,intersection
          double complex argim1(4),argi(4),p2i,sqrttermi
          double complex gamma0i,gammapi,gammami
          double precision tiny
          parameter (tiny=-1d-14)
          integer i,j
          double complex addfactor(4)
          double complex sqrt_trajectory
          IF(ABS(p2*m12*m22).EQ.0d0)THEN
            WRITE(*,*)'ERROR:log_trajectory works when p2*m12*m22/=0'
            STOP
          ENDIF
          M=DBLE(p2) ! M^2
          M=DSQRT(DABS(M))
          IF(M.EQ.0d0)THEN
             Ga=0d0
          ELSE
             Ga=-DIMAG(p2)/M
          ENDIF
c         Eq.(5.36-5.38) in arXiv:1804.10017
          sqrtterm=sqrt_trajectory(n_seg,p2,m12,m22)
          gamma0=one+m12/p2-m22/p2
          gammap=half*(gamma0+sqrtterm)
          gammam=half*(gamma0-sqrtterm)
          IF(ABS(Ga).EQ.0d0)THEN
             log_trajectory=-LOG(gammap-one)-LOG(gammam-one)+gammap*LOG((gammap-one)/gammap)+gammam*LOG((gammam-one)/gammam)
             RETURN
          ENDIF
c         segments from -DABS(tiny*Ga) to Ga
          Ga_start=-DABS(tiny*Ga)
          dGa=(Ga-Ga_start)/n_seg
          addfactor(1:4)=zero
          Gai=Ga_start
          p2i=dcmplx(M**2,-Gai*M)
          sqrttermi=sqrt_trajectory(n_seg,p2i,m12,m22)
          gamma0i=one+m12/p2i-m22/p2i
          gammapi=half*(gamma0i+sqrttermi)
          gammami=half*(gamma0i-sqrttermi)
          argim1(1)=gammapi-one
          argim1(2)=gammami-one
          argim1(3)=(gammapi-one)/gammapi
          argim1(4)=(gammami-one)/gammami
          DO i=1,n_seg
             Gai=dGa*i+Ga_start
             p2i=dcmplx(M**2,-Gai*M)
             sqrttermi=sqrt_trajectory(n_seg,p2i,m12,m22)
             gamma0i=one+m12/p2i-m22/p2i
             gammapi=half*(gamma0i+sqrttermi)
             gammami=half*(gamma0i-sqrttermi)
             argi(1)=gammapi-one
             argi(2)=gammami-one
             argi(3)=(gammapi-one)/gammapi
             argi(4)=(gammami-one)/gammami
             DO j=1,4
                IF(DIMAG(argi(j))*DIMAG(argim1(j)).LT.0d0)THEN
                   intersection=DIMAG(argim1(j))*(DBLE(argi(j))-DBLE(argim1(j)))
                   intersection=intersection/(DIMAG(argi(j))-DIMAG(argim1(j)))
                   intersection=intersection-DBLE(argim1(j))
                   IF(intersection.GT.0d0)THEN
                      IF(DIMAG(argim1(j)).LT.0)THEN
                         addfactor(j)=addfactor(j)-TWOPII
                      ELSE
                         addfactor(j)=addfactor(j)+TWOPII
                      ENDIF
                   ENDIF
                ENDIF
                argim1(j)=argi(j)
              ENDDO
          ENDDO
          log_trajectory=-(LOG(gammap-one)+addfactor(1))-(LOG(gammam-one)+addfactor(2))
          log_trajectory=log_trajectory+gammap*(LOG((gammap-one)/gammap)+addfactor(3))
          log_trajectory=log_trajectory+gammam*(LOG((gammam-one)/gammam)+addfactor(4))
          RETURN
          end
          
          double complex function arg(comnum)
          implicit none
          double complex comnum
          double complex iim 
          iim = (0.0d0,1.0d0)
          if(comnum.eq.(0.0d0,0.0d0)) then
             arg=(0.0d0,0.0d0)
          else
             arg=log(comnum/abs(comnum))/iim
          endif
          end""")
        if self.opt['mp']:
            fsock.writelines(misc.apply_template("""

              %(complex_mp_format)s function mp_cond(condition,truecase,falsecase)
              implicit none
              %(complex_mp_format)s condition,truecase,falsecase
              if(condition.eq.(0.0e0_16,0.0e0_16)) then
                 mp_cond=truecase
              else
                 mp_cond=falsecase
              endif
              end
              
              %(complex_mp_format)s function mp_condif(condition,truecase,falsecase)
              implicit none
              logical condition
              %(complex_mp_format)s truecase,falsecase
              if(condition) then
                 mp_condif=truecase
              else
                 mp_condif=falsecase
              endif
              end

              %(complex_mp_format)s function mp_recms(condition,expr)
              implicit none
              logical condition
              %(complex_mp_format)s expr
              if(condition)then
                 mp_recms=expr
              else
                 mp_recms=cmplx(real(expr,kind=16),kind=16)
              endif
              end

              
              %(complex_mp_format)s function mp_reglog(arg_in)
              implicit none
              %(complex_mp_format)s TWOPII
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(complex_mp_format)s arg_in
              %(complex_mp_format)s arg
              arg=arg_in
              if(abs(imagpart(arg)).eq.0.0e0_16)then
                 arg=cmplx(real(arg,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(arg,kind=16)).eq.0.0e0_16)then
                 arg=cmplx(0.0e0_16,imagpart(arg),kind=16)
              endif
              if(arg.eq.(0.0e0_16,0.0e0_16)) then
                 mp_reglog=(0.0e0_16,0.0e0_16)
              else
                 mp_reglog=log(arg)
              endif
              end

              %(complex_mp_format)s function mp_reglogp(arg_in)
              implicit none
              %(complex_mp_format)s TWOPII
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(complex_mp_format)s arg_in
              %(complex_mp_format)s arg
              arg=arg_in
              if(abs(imagpart(arg)).eq.0.0e0_16)then
                 arg=cmplx(real(arg,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(arg,kind=16)).eq.0.0e0_16)then
                 arg=cmplx(0.0e0_16,imagpart(arg),kind=16)
              endif
              if(arg.eq.(0.0e0_16,0.0e0_16))then
                 mp_reglogp=(0.0e0_16,0.0e0_16)
              else
                 if(real(arg,kind=16).lt.0.0e0_16.and.imagpart(arg).lt.0.0e0_16)then
                    mp_reglogp=log(arg) + TWOPII
                 else
                    mp_reglogp=log(arg)
                 endif
              endif
              end
              
              %(complex_mp_format)s function mp_reglogm(arg_in)
              implicit none
              %(complex_mp_format)s TWOPII
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(complex_mp_format)s arg_in
              %(complex_mp_format)s arg
              arg=arg_in
              if(abs(imagpart(arg)).eq.0.0e0_16)then
                 arg=cmplx(real(arg,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(arg,kind=16)).eq.0.0e0_16)then
                 arg=cmplx(0.0e0_16,imagpart(arg),kind=16)
              endif
              if(arg.eq.(0.0e0_16,0.0e0_16))then
                 mp_reglogm=(0.0e0_16,0.0e0_16)
              else
                 if(real(arg,kind=16).lt.0.0e0_16.and.imagpart(arg).gt.0.0e0_16)then
                    mp_reglogm=log(arg) - TWOPII
                 else
                    mp_reglogm=log(arg)
                 endif 
              endif
              end

              %(complex_mp_format)s function mp_regsqrt(arg_in)
              implicit none
              %(complex_mp_format)s arg_in
              %(complex_mp_format)s arg
              arg=arg_in
              if(abs(imagpart(arg)).eq.0.0e0_16)then
                 arg=cmplx(real(arg,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(arg,kind=16)).eq.0.0e0_16)then
                 arg=cmplx(0.0e0_16,imagpart(arg),kind=16)
              endif
              mp_regsqrt=sqrt(arg)
              end

              %(complex_mp_format)s function mp_grreglog(logsw,expr1_in,expr2_in)
              implicit none
              %(complex_mp_format)s TWOPII
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(complex_mp_format)s expr1_in,expr2_in
              %(complex_mp_format)s expr1,expr2
              %(real_mp_format)s logsw
              %(real_mp_format)s imagexpr
              logical firstsheet
              expr1=expr1_in
              expr2=expr2_in
              if(abs(imagpart(expr1)).eq.0.0e0_16)then
                 expr1=cmplx(real(expr1,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(expr1,kind=16)).eq.0.0e0_16)then
                 expr1=cmplx(0.0e0_16,imagpart(expr1),kind=16)
              endif
              if(abs(imagpart(expr2)).eq.0.0e0_16)then
                 expr2=cmplx(real(expr2,kind=16),0.0e0_16,kind=16)
              endif
              if(abs(real(expr2,kind=16)).eq.0.0e0_16)then
                 expr2=cmplx(0.0e0_16,imagpart(expr2),kind=16)
              endif
              if(expr1.eq.(0.0e0_16,0.0e0_16))then
                 mp_grreglog=(0.0e0_16,0.0e0_16)
              else
                 imagexpr=imagpart(expr1)*imagpart(expr2)
                 firstsheet=imagexpr.ge.0.0e0_16
                 firstsheet=firstsheet.or.real(expr1,kind=16).ge.0.0e0_16
                 firstsheet=firstsheet.or.real(expr2,kind=16).ge.0.0e0_16
                 if(firstsheet)then
                    mp_grreglog=log(expr1)
                 else
                    if(imagpart(expr1).gt.0.0e0_16)then
                       mp_grreglog=log(expr1) - logsw*TWOPII
                    else
                       mp_grreglog=log(expr1) + logsw*TWOPII
                    endif
                 endif
              endif
              end

              module mp_b0f_caching

              type mp_b0f_node
              %(complex_mp_format)s p2,m12,m22
              %(complex_mp_format)s value
              type(mp_b0f_node),pointer::parent
              type(mp_b0f_node),pointer::left
              type(mp_b0f_node),pointer::right
              end type mp_b0f_node

              contains

              subroutine mp_b0f_search(item, head, find)
              implicit none
              type(mp_b0f_node),pointer,intent(inout)::head,item
              logical,intent(out)::find
              type(mp_b0f_node),pointer::item1
              integer::icomp
              find=.false.
              nullify(item%parent)
              nullify(item%left)
              nullify(item%right)
              if(.not.associated(head))then
                 head => item
                 return
              endif
              item1 => head
              do
                 icomp=mp_b0f_node_compare(item,item1)
                 if(icomp.lt.0)then
                    if(.not.associated(item1%left))then
                       item1%left => item
                       item%parent => item1
                       exit
                    else
                       item1 => item1%left
                    endif
                 elseif(icomp.gt.0)then
                    if(.not.associated(item1%right))then
                       item1%right => item
                       item%parent => item1
                       exit
                     else
                       item1 => item1%right
                     endif
                 else
                     find=.true.
                     item%value=item1%value
                     exit
                 endif
              enddo
              return
              end

              integer function mp_b0f_node_compare(item1,item2) result(res)
              implicit none
              type(mp_b0f_node),pointer,intent(in)::item1,item2
              res=mp_complex_compare(item1%p2,item2%p2)
              if(res.ne.0)return
              res=mp_complex_compare(item1%m22,item2%m22)
              if(res.ne.0)return
              res=mp_complex_compare(item1%m12,item2%m12)
              return
              end

              integer function mp_real_compare(r1,r2) result(res)
              implicit none
              %(real_mp_format)s r1,r2
              %(real_mp_format)s maxr,diff
              %(real_mp_format)s tiny
              parameter (tiny=-1.0e-14_16)
              maxr=max(abs(r1),abs(r2))
              diff=r1-r2
              if(maxr.le.1.0e-99_16.or.abs(diff)/max(maxr,1.0e-99_16).le.abs(tiny))then
                 res=0
                 return
              endif
              if(diff.gt.0.0e0_16)then
                 res=1
                 return
              else
                 res=-1
                 return
              endif
              end

              integer function mp_complex_compare(c1,c2) result(res)
              implicit none
              %(complex_mp_format)s c1,c2
              %(real_mp_format)s r1,r2
              r1=real(c1,kind=16)
              r2=real(c2,kind=16)
              res=mp_real_compare(r1,r2)
              if(res.ne.0)return
              r1=imagpart(c1)
              r2=imagpart(c2)
              res=mp_real_compare(r1,r2)
              return
              end

              end module mp_b0f_caching

              %(complex_mp_format)s function mp_b0f(p2,m12,m22)
              use mp_b0f_caching
              implicit none
              %(complex_mp_format)s p2,m12,m22
              %(complex_mp_format)s zero,TWOPII
              parameter (zero=(0.0e0_16,0.0e0_16))
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(real_mp_format)s M,M2,Ga,Ga2
              %(real_mp_format)s tiny
              parameter (tiny=-1.0e-14_16)
              %(complex_mp_format)s logterms
              %(complex_mp_format)s mp_log_trajectory
              logical use_caching
              parameter (use_caching=.true.)
              type(mp_b0f_node),pointer::item
              type(mp_b0f_node),pointer,save::b0f_bt
              integer init
              save init
              data init /0/
              logical find
              IF(m12.eq.zero)THEN
                 M=real(p2,kind=16)
                 M2=real(m22,kind=16)
                 IF(M.LT.tiny.OR.M2.LT.tiny)THEN
                 WRITE(*,*)'ERROR:MP_B0F is not well defined when M^2,M2^2<0'
                 STOP
                 ENDIF
                 M=sqrt(abs(M))
                 M2=sqrt(abs(M2))
                 IF(M.EQ.0.0e0_16)THEN
                    Ga=0.0e0_16
                 ELSE
                    Ga=-imagpart(p2)/M
                 ENDIF
                 IF(M2.EQ.0.0e0_16)THEN
                    Ga2=0.0e0_16
                 ELSE
                    Ga2=-imagpart(m22)/M2
                 ENDIF
                 IF(p2.NE.m22.AND.p2.NE.zero.AND.m22.NE.zero)THEN
                    mp_b0f=(m22-p2)/p2*log((m22-p2)/m22)
                    IF(M.GT.M2.AND.Ga*M2.GT.Ga2*M)THEN
                       mp_b0f=mp_b0f-TWOPII
                    ENDIF
                    RETURN
                 ELSE
                    WRITE(*,*)'ERROR:MP_B0F is not supported for a simple form'
                    STOP
                 ENDIF
              ENDIF
              if(use_caching)then
                 if(init.eq.0)then
                    nullify(b0f_bt)
                    init=1
                 endif
                 allocate(item)
                 item%p2=p2
                 item%m12=m12
                 item%m22=m22
                 find=.false.
                 call mp_b0f_search(item, b0f_bt, find)
                 if(find)then
                    mp_b0f=item%value
                    deallocate(item)
                    return
                 else
                    logterms=mp_log_trajectory(100,p2,m12,m22)
                    mp_b0f=-LOG(p2/m22)+logterms
                    item%value=mp_b0f
                    return
                 endif
              else
                 logterms=mp_log_trajectory(100,p2,m12,m22)
                 mp_b0f=-LOG(p2/m22)+logterms
              endif
              RETURN
              end

              %(complex_mp_format)s function mp_sqrt_trajectory(n_seg,p2,m12,m22)
              implicit none
              integer n_seg
              %(complex_mp_format)s p2,m12,m22
              %(complex_mp_format)s zero,one
              parameter (zero=(0.0e0_16,0.0e0_16),one=(1.0e0_16,0.0e0_16))
              %(complex_mp_format)s gamma0,gamma1
              %(real_mp_format)s M,Ga,dGa,Ga_start
              %(real_mp_format)s Gai,intersection
              %(complex_mp_format)s argim1,argi,p2i
              %(complex_mp_format)s gamma0i,gamma1i
              %(real_mp_format)s tiny
              parameter (tiny=-1.0e-24_16)
              integer i
              %(real_mp_format)s prefactor
              IF(ABS(p2*m12*m22).EQ.0.0e0_16)THEN
              WRITE(*,*)'ERROR:mp_sqrt_trajectory works when p2*m12*m22/=0'
              STOP
              ENDIF
              M=real(p2,kind=16)
              M=sqrt(abs(M))
              IF(M.EQ.0.0e0_16)THEN
                 Ga=0.0e0_16
              ELSE
                 Ga=-imagpart(p2)/M
              ENDIF
              gamma0=one+m12/p2-m22/p2
              gamma1=m12/p2-cmplx(0.0e0_16,1.0e0_16,kind=16)*abs(tiny)/p2
              IF(abs(Ga).EQ.0.0e0_16)THEN
                mp_sqrt_trajectory=sqrt(gamma0**2-4.0e0_16*gamma1)
                RETURN
              ENDIF
              Ga_start=-abs(tiny*Ga)
              dGa=(Ga-Ga_start)/n_seg
              prefactor=1.0e0_16
              Gai=Ga_start
              p2i=cmplx(M**2,-Gai*M,kind=16)
              gamma0i=one+m12/p2i-m22/p2i
              gamma1i=m12/p2i-cmplx(0.0e0_16,1.0e0_16,kind=16)*abs(tiny)/p2i
              argim1=gamma0i**2-4.0e0_16*gamma1i
              DO i=1,n_seg
                 Gai=dGa*i+Ga_start
                 p2i=cmplx(M**2,-Gai*M,kind=16)
                 gamma0i=one+m12/p2i-m22/p2i
                 gamma1i=m12/p2i-cmplx(0.0e0_16,1.0e0_16,kind=16)*abs(tiny)/p2i
                 argi=gamma0i**2-4.0e0_16*gamma1i
                 IF(imagpart(argi)*imagpart(argim1).LT.0.0e0_16)THEN
                   intersection=imagpart(argim1)*(real(argi,kind=16)-real(argim1,kind=16))
                   intersection=intersection/(imagpart(argi)-imagpart(argim1))
                   intersection=intersection-real(argim1,kind=16)
                   IF(intersection.GT.0.0e0_16)THEN
                      prefactor=-prefactor
                   ENDIF
                 ENDIF
                 argim1=argi
              ENDDO
              mp_sqrt_trajectory=sqrt(gamma0**2-4.0e0_16*gamma1)*prefactor
              RETURN
              end

              %(complex_mp_format)s function mp_log_trajectory(n_seg,p2,m12,m22)
              implicit none
              integer n_seg
              %(complex_mp_format)s p2,m12,m22
              %(complex_mp_format)s zero,one,half,TWOPII
              parameter (zero=(0.0e0_16,0.0e0_16),one=(1.0e0_16,0.0e0_16))
              parameter (half=(0.5e0_16,0.0e0_16))
              parameter (TWOPII=2.0e0_16*3.141592653589793238462643383279502884197e0_16*(0.0e0_16,1.0e0_16))
              %(complex_mp_format)s gamma0,gammap,gammam,sqrtterm
              %(real_mp_format)s M,Ga,dGa,Ga_start
              %(real_mp_format)s Gai,intersection
              %(complex_mp_format)s argim1(4),argi(4),p2i,sqrttermi
              %(complex_mp_format)s gamma0i,gammapi,gammami
              %(real_mp_format)s tiny
              parameter (tiny=-1.0e-14_16)
              integer i,j
              %(complex_mp_format)s addfactor(4)
              %(complex_mp_format)s mp_sqrt_trajectory
              IF(abs(p2*m12*m22).eq.0.0e0_16)THEN
              WRITE(*,*)'ERROR:mp_log_trajectory works when p2*m12*m22/=0'
              STOP
              ENDIF
              M=real(p2,kind=16)
              M=sqrt(abs(M))
              IF(M.eq.0.0e0_16)THEN
                 Ga=0.0e0_16
              ELSE
                 Ga=-imagpart(p2)/M
              ENDIF
              sqrtterm=mp_sqrt_trajectory(n_seg,p2,m12,m22)
              gamma0=one+m12/p2-m22/p2
              gammap=half*(gamma0+sqrtterm)
              gammam=half*(gamma0-sqrtterm)
              IF(abs(Ga).EQ.0.0e0_16)THEN
                 mp_log_trajectory=-LOG(gammap-one)-LOG(gammam-one)+gammap*LOG((gammap-one)/gammap)+gammam*LOG((gammam-one)/gammam)
                 RETURN
              ENDIF
              Ga_start=-abs(tiny*Ga)
              dGa=(Ga-Ga_start)/n_seg
              addfactor(1:4)=zero
              Gai=Ga_start
              p2i=cmplx(M**2,-Gai*M,kind=16)
              sqrttermi=mp_sqrt_trajectory(n_seg,p2i,m12,m22)
              gamma0i=one+m12/p2i-m22/p2i
              gammapi=half*(gamma0i+sqrttermi)
              gammami=half*(gamma0i-sqrttermi)
              argim1(1)=gammapi-one
              argim1(2)=gammami-one
              argim1(3)=(gammapi-one)/gammapi
              argim1(4)=(gammami-one)/gammami
              DO i=1,n_seg
                 Gai=dGa*i+Ga_start
                 p2i=cmplx(M**2,-Gai*M,kind=16)
                 sqrttermi=mp_sqrt_trajectory(n_seg,p2i,m12,m22)
                 gamma0i=one+m12/p2i-m22/p2i
                 gammapi=half*(gamma0i+sqrttermi)
                 gammami=half*(gamma0i-sqrttermi)
                 argi(1)=gammapi-one
                 argi(2)=gammami-one
                 argi(3)=(gammapi-one)/gammapi
                 argi(4)=(gammami-one)/gammami
                 DO j=1,4
                    IF(imagpart(argi(j))*imagpart(argim1(j)).LT.0.0e0_16)THEN
                       intersection=imagpart(argim1(j))*(real(argi(j),kind=16)-real(argim1(j),kind=16))
                       intersection=intersection/(imagpart(argi(j))-imagpart(argim1(j)))
                       intersection=intersection-real(argim1(j),kind=16)
                       IF(intersection.GT.0.0e0_16)THEN
                          IF(imagpart(argim1(j)).LT.0.0e0_16)THEN
                             addfactor(j)=addfactor(j)-TWOPII
                          ELSE
                             addfactor(j)=addfactor(j)+TWOPII
                          ENDIF
                       ENDIF
                    ENDIF
                    argim1(j)=argi(j)
                 ENDDO
              ENDDO
              mp_log_trajectory=-(LOG(gammap-one)+addfactor(1))-(LOG(gammam-one)+addfactor(2))
              mp_log_trajectory=mp_log_trajectory+gammap*(LOG((gammap-one)/gammap)+addfactor(3))
              mp_log_trajectory=mp_log_trajectory+gammam*(LOG((gammam-one)/gammam)+addfactor(4))
              RETURN
              end
              
              %(complex_mp_format)s function mp_arg(comnum)
              implicit none
              %(complex_mp_format)s comnum
              %(complex_mp_format)s imm
              imm = (0.0e0_16,1.0e0_16)
              if(comnum.eq.(0.0e0_16,0.0e0_16)) then
                 mp_arg=(0.0e0_16,0.0e0_16)
              else
                 mp_arg=log(comnum/abs(comnum))/imm
              endif
              end""", {'complex_mp_format':self.mp_complex_format,'real_mp_format':self.mp_real_format}))


        #check for the file functions.f
        model_path = self.model.get('modelpath')
        if os.path.exists(pjoin(model_path,'Fortran','functions.f')):
            fsock.write_comment_line(' USER DEFINE FUNCTIONS ')
            input = pjoin(model_path,'Fortran','functions.f')
            fsock.writelines(open(input).read())
            fsock.write_comment_line(' END USER DEFINE FUNCTIONS ')
            
        # check for functions define in the UFO model
        ufo_fct = self.model.get('functions')
        if ufo_fct:
            fsock.write_comment_line(' START UFO DEFINE FUNCTIONS ')
            done = []
            for fct in ufo_fct:
                # already handle by default
                if str(fct.name.lower()) not in ["complexconjugate", "re", "im", "sec", "csc", "asec", "acsc", "condif",
                                    "theta_function", "cond", "reglog", "reglogp", "reglogm", "recms","arg",
                                    "grreglog","regsqrt","B0F","b0f","sqrt_trajectory","log_trajectory"]:

                    ufo_fct_template = """
          double complex function %(name)s(%(args)s)
          implicit none
          double complex %(args)s
          %(definitions)s
          %(name)s = %(fct)s

          return
          end
          """
                    str_fct = self.p_to_f.parse(fct.expr)
                    if not self.p_to_f.to_define:
                        definitions = []
                    else:
                        definitions=[]
                        for d in self.p_to_f.to_define:
                            if d == 'pi':
                                definitions.append(' double precision pi')
                                definitions.append(' data pi /3.1415926535897932d0/')
                            else:
                                definitions.append(' double complex %s' % d)
                                
                    text = ufo_fct_template % {
                                'name': fct.name,
                                'args': ", ".join(fct.arguments),                
                                'fct': str_fct,
                                'definitions': '\n'.join(definitions)
                                 }

                    fsock.writelines(text)
            if self.opt['mp']:
                fsock.write_comment_line(' START UFO DEFINE FUNCTIONS FOR MP')
                for fct in ufo_fct:
                    # already handle by default
                    if fct.name not in ["complexconjugate", "re", "im", "sec", "csc", "asec", "acsc","condif",
                                        "theta_function", "cond", "reglog", "reglogp","reglogm", "recms","arg",
                                        "grreglog","regsqrt","B0F","b0f","sqrt_trajectory","log_trajectory"]:

                        ufo_fct_template = """
          %(complex_mp_format)s function mp_%(name)s(mp__%(args)s)
          implicit none
          %(complex_mp_format)s mp__%(args)s
          %(definitions)s
          mp_%(name)s = %(fct)s

          return
          end
          """
                        str_fct = self.mp_p_to_f.parse(fct.expr)
                        if not self.mp_p_to_f.to_define:
                            definitions = []
                        else:
                            definitions=[]
                            for d in self.mp_p_to_f.to_define:
                                if d == 'pi': 
                                    definitions.append(' %s mp__pi' % self.mp_real_format)
                                    definitions.append(' data mp__pi /3.141592653589793238462643383279502884197e+00_16/')
                                else:   
                                    definitions.append(' %s mp_%s' % (self.mp_complex_format,d))
                        text = ufo_fct_template % {
                                'name': fct.name,
                                'args': ", mp__".join(fct.arguments),                
                                'fct': str_fct,
                                'definitions': '\n'.join(definitions),
                                'complex_mp_format': self.mp_complex_format
                                 }
                        fsock.writelines(text)


                    
            fsock.write_comment_line(' STOP UFO DEFINE FUNCTIONS ')                    

        

    def create_makeinc(self):
        """create makeinc.inc containing the file to compile """
        
        fsock = self.open('makeinc.inc', comment='#')
        text = 'MODEL = flavor_couplings.o couplings.o lha_read.o printout.o rw_para.o'
        if self.opt['onia']:
            text += ' rw_onia.o'
        text += ' coupl.o model_functions.o get_color.o '
        
        if self.opt['export_format'].startswith('standalone') or \
                                                self.running_in_model_library():
            text += ' alfas_functions.o '
        if self.running_in_model_library():
            text += ' '.join(f.replace('.f', '.o') for f in self.running_sources) + ' '

        nb_coup_indep_noloop = 1 + len(self.coups_indep_noloop) // self.nb_def_by_file 
        nb_coup_indep_loop = 1 + len(self.coups_indep_loop) // self.nb_def_by_file
        nb_coup_indep = nb_coup_indep_noloop + nb_coup_indep_loop
        nb_coup_dep = 1 + len(self.coups_dep) // self.nb_def_by_file
        couplings_files=['couplings%s.o' % (i+1) \
                                for i in range(nb_coup_dep + nb_coup_indep) ]
        for i in range(nb_coup_indep + 1, nb_coup_indep + nb_coup_dep + 1):
            couplings_files.append('couplings_vec%s.o' % i)
        if self.opt['mp']:
            # this part changed to include also the couplings which do not 
            # depend on the PSP
            couplings_files+=['mp_couplings%s.o' % (i+1) \
                                for i in range(nb_coup_dep + nb_coup_indep) ]
        text += ' '.join(couplings_files)
        # CT parameters, see create_intparam_loop
        if getattr(self, 'intparam_loop_files', None):
            text += ' ' + ' '.join(self.intparam_loop_files)
        fsock.writelines(text)
        
    def create_param_write(self):
        """ create param_write """

        fsock = self.open('param_write.inc', format='fortran')
        
        fsock.writelines("""write(*,*)  ' External Params'
                            write(*,*)  ' ---------------------------------'
                            write(*,*)  ' '""")
        def format(name):
            return 'write(*,*) \'%(name)s = \', %(name)s' % {'name': name}
        
        # Write the external parameter
        # order them in a smart way
        self.params_ext.sort(key=models.write_param_card.cmp_to_key(models.write_param_card.ParamCardWriter.order_param))

        lines = [format(param.name) for param in self.params_ext]       
        fsock.writelines('\n'.join(lines))        
        
        fsock.writelines("""write(*,*)  ' Internal Params'
                            write(*,*)  ' ---------------------------------'
                            write(*,*)  ' '""")        
        lines = [format(data.name) for data in self.params_indep 
                  if data.name != 'ZERO' and self.check_needed_param(data.name)]
        fsock.writelines('\n'.join(lines))
        fsock.writelines("""write(*,*)  ' Internal Params evaluated point by point'
                            write(*,*)  ' ----------------------------------------'
                            write(*,*)  ' '""")         
        lines = [format(data.name) for data in self.params_dep \
                 if self.check_needed_param(data.name)]
        
        fsock.writelines('\n'.join(lines))                
        
 
    def create_get_color(self):
        """Create get_color.f in Source/MODEL with get_color and get_spin
        functions covering all particles in the model, using select case."""

        fsock = self.open('get_color.f', format='fortran')

        particle_dict = self.model.get('particle_dict')
        particle_ids = sorted(particle_dict.keys())
        dummy_pdg = self.model.get_first_non_pdg()

        # bound states are written to the event record with their own PDG
        # code, which is not a particle of the model
        boundstates = [(pdg, color, spin) for pdg, color, spin
                       in self.opt.get('boundstates', [])
                       if pdg not in particle_dict]

        lines = "function get_color(ipdg)\n"
        lines += "implicit none\n"
        lines += "integer get_color, ipdg\n"
        lines += "select case (ipdg)\n"
        for pdg in particle_ids:
            lines += "case(%d)\n" % pdg
            lines += "get_color=%d\n" % particle_dict[pdg].get_color()
        for pdg, color, _ in boundstates:
            lines += "case(%d)\n" % pdg
            lines += "get_color=%d\n" % color
        lines += "case(%d)\n" % dummy_pdg
        lines += "c This is dummy particle used in multiparticle vertices\n"
        lines += "get_color=2\n"
        lines += "case default\n"
        lines += "write(*,*)'Error: No color given for pdg ',ipdg\n"
        lines += "stop 1\n"
        lines += "end select\n"
        lines += "end\n"

        lines += "\n"
        lines += "function get_spin(ipdg)\n"
        lines += "implicit none\n"
        lines += "integer get_spin, ipdg\n"
        lines += "select case (ipdg)\n"
        for pdg in particle_ids:
            lines += "case(%d)\n" % pdg
            lines += "get_spin=%d\n" % particle_dict[pdg].get('spin')
        for pdg, _, spin in boundstates:
            lines += "case(%d)\n" % pdg
            lines += "get_spin=%d\n" % spin
        lines += "case(%d)\n" % dummy_pdg
        lines += "c This is dummy particle used in multiparticle vertices\n"
        lines += "get_spin=-2\n"
        lines += "case default\n"
        lines += "write(*,*)'Error: No spin given for pdg ',ipdg\n"
        lines += "stop 1\n"
        lines += "end select\n"
        lines += "end\n"

        fsock.writelines(lines)

    def create_ident_card(self):
        """ create the ident_card.dat """
    
        def format(parameter):
            """return the line for the ident_card corresponding to this parameter"""
            colum = [parameter.lhablock.lower()] + \
                    [str(value) for value in parameter.lhacode] + \
                    [parameter.name]
            if not parameter.name:
                return ''
            return ' '.join(colum)+'\n'
    
        fsock = self.open('ident_card.dat')
     
        external_param = [format(param) for param in self.params_ext]
        if self.model['running_elements']:
            #entry should be a parameter ... not a string
            for b in self.model.get_running_blocks():
                param = base_objects.ParamCardVariable(
                    'mdl__%s__scale' % b.lower(),
                     91.188, b, [0])
                external_param.append(format(param))

        fsock.writelines('\n'.join(external_param))

    def create_actualize_mp_ext_param_inc(self):
        """ create the actualize_mp_ext_params.inc code """
        
        # In principle one should actualize all external, but for now, it is
        # hardcoded that only AS and MU_R can by dynamically changed by the user
        # so that we only update those ones.
        # Of course, to be on the safe side, one could decide to update all
        # external parameters.
        update_params_list=[p for p in self.params_ext if p.name in 
                                                          self.PS_dependent_key]
        
        res_strings = ["%(mp_prefix)s%(name)s=%(name)s"\
                        %{'mp_prefix':self.mp_prefix,'name':param.name}\
                                                for param in update_params_list]
        # When read_lha is false, it is G which is taken in input and not AS, so
        # this is what should be reset here too.
        if 'aS' in [param.name for param in update_params_list]:
            res_strings.append("%(mp_prefix)sG=G"%{'mp_prefix':self.mp_prefix})
            
        fsock = self.open('actualize_mp_ext_params.inc', format='fortran')
        fsock.writelines('\n'.join(res_strings))

    def create_param_read(self):    
        """create param_read"""
        
        if self.opt['export_format'] in ['madevent', 'FKS5_default', 'FKS5_optimized'] \
            or self.opt['loop_induced']:
            fsock = self.open('param_read.inc', format='fortran')
            fsock.writelines(' include \'../param_card.inc\'')
            return
    
        def format_line(parameter):
            """return the line for the ident_card corresponding to this 
            parameter"""
            template = \
            """ call LHA_get_real(npara,param,value,'%(name)s',%(name)s,%(value)s)""" \
                % {'name': parameter.name,
                   'value': self.p_to_f.parse(str(parameter.value.real))}
            if self.opt['mp']:
                template = template+ \
                ("\n call MP_LHA_get_real(npara,param,value,'%(name)s',"+
                 "%(mp_prefix)s%(name)s,%(value)s)") \
                % {'name': parameter.name,'mp_prefix': self.mp_prefix,
                   'value': self.mp_p_to_f.parse(str(parameter.value.real))}

            if parameter.lhablock.lower() == 'loop':
                template = template.replace('LHA_get_real', 'LHA_get_real_silent') 
                
            return template        
    
        fsock = self.open('param_read.inc', format='fortran')
        res_strings = [format_line(param) \
                          for param in self.params_ext]
        
        if self.model['running_elements']:
            #entry should be a parameter ... not a string
            for b in self.model.get_running_blocks():
                param = base_objects.ParamCardVariable(
                    'mdl__%s__scale' % b,
                     91.188, b, 0)
                res_strings.append(format_line(param))
        
        # Correct width sign for Majorana particles (where the width
        # and mass need to have the same sign)        
        for particle in self.model.get('particles'):
            if particle.is_fermion() and particle.get('self_antipart') and \
                   particle.get('width').lower() != 'zero':
                
                res_strings.append('%(width)s = sign(%(width)s,%(mass)s)' % \
                 {'width': particle.get('width'), 'mass': particle.get('mass')})
                if self.opt['mp']:
                    res_strings.append(\
                      ('%(mp_pref)s%(width)s = sign(%(mp_pref)s%(width)s,'+\
                       '%(mp_pref)s%(mass)s)')%{'width': particle.get('width'),\
                       'mass': particle.get('mass'),'mp_pref':self.mp_prefix})

        fsock.writelines('\n'.join(res_strings))


    @staticmethod
    def create_param_card_static(model, output_path, rule_card_path=False,
                                 mssm_convert=True, write_special=True):
        """ create the param_card.dat for a givent model --static method-- """
        #1. Check if a default param_card is present:
        done = False
        if hasattr(model, 'restrict_card') and isinstance(model.restrict_card, str):
            restrict_name = os.path.basename(model.restrict_card)[9:-4]
            model_path = model.get('modelpath')
            if os.path.exists(pjoin(model_path,'paramcard_%s.dat' % restrict_name)):
                done = True
                files.cp(pjoin(model_path,'paramcard_%s.dat' % restrict_name),
                         output_path)
        if not done:
            param_writer.ParamCardWriter(model, output_path, write_special=write_special)
         
        if rule_card_path:   
            if hasattr(model, 'rule_card'):
                model.rule_card.write_file(rule_card_path)
        
        if mssm_convert:
            model_name = model.get('name')
            # IF MSSM convert the card to SLAH1
            if model_name == 'mssm' or model_name.startswith('mssm-'):
                import madgraph.models.check_param_card as translator    
                # Check the format of the param_card for Pythia and make it correct
                if rule_card_path:
                    translator.make_valid_param_card(output_path, rule_card_path)
                translator.convert_to_slha1(output_path)        
    
    def create_param_card(self, write_special=True):
        """ create the param_card.dat """

        rule_card = pjoin(self.dir_path, 'param_card_rule.dat')
        if not hasattr(self.model, 'rule_card'):
            rule_card=False
        write_special = True
        if 'exporter' in self.opt:
            import madgraph.loop.loop_exporters as loop_exporters
            import madgraph.iolibs.export_fks as export_fks
            write_special = False
            if  issubclass(self.opt['exporter'], loop_exporters.LoopProcessExporterFortranSA):
                write_special = True
                if issubclass(self.opt['exporter'],(loop_exporters.LoopInducedExporterME,export_fks.ProcessExporterFortranFKS)):
                     write_special = False
                        
        self.create_param_card_static(self.model, 
                                      output_path=pjoin(self.dir_path, 'param_card.dat'), 
                                      rule_card_path=rule_card, 
                                      mssm_convert=True,
                                      write_special=write_special)

# Output formats with a loop backend for a loop-induced ([noborn=]) process
# coming through the tree-level do_output. Test membership EXACTLY: it is the
# Fortran standalone that has the MadLoop backend, and 'standalone' -- which
# now names the MadMatrix (C++) output -- is a prefix of it, as it is of
# standalone_msP / _msF / _rw. None of those has a loop backend.
LOOP_INDUCED_FORMATS = ['madevent', 'plugin', 'standalone_fortran']

def interference_alpha_s_power(matrix_elements):
    """The power of alpha_s of the events of an interference process
    ('left [LIxtree=QCD] right' or 'left [treextree] right').

    madevent gives each event the QCD order of the diagram of its integration
    channel (config_nqcd.inc), which is the power of alpha_s of |A|^2 for an
    ordinary process. For an interference the quantity computed is
    2 Re(A_left A_right^*): its power is half the QCD order of the products of
    one left-hand and one right-hand amplitude passing the squared-order
    constraints, whatever the channel. Returns:
      False  for an ordinary process (keep the per-channel values),
      n      when all those products share the power n,
      None   when they do not, or when it is not an integer (the scale
             variations of the systematics are then ill-defined).
    """

    import madgraph.loop.loop_helas_objects as loop_helas_objects
    powers = set()
    for me in matrix_elements:
        process = me.get('processes')[0]
        if not process.get_interference_mode():
            return False
        hierarchy = process.get('model').get('order_hierarchy')
        if isinstance(me, loop_helas_objects.LoopHelasMatrixElement):
            amplitude = me.get('base_amplitude')
            orders = [d.get('orders') for d in amplitude.get('loop_diagrams') +
                      amplitude.get('loop_UVCT_diagrams')]
        else:
            orders = [d.calculate_orders() for d in me.get('diagrams')]
        # one diagram per distinct set of orders, on each side
        sides = {0: [], 1: []}
        for signature in set(tuple(sorted((k, v) for k, v in o.items()
                                          if k != 'WEIGHTED')) for o in orders):
            diagram_orders = dict(signature)
            diagram_orders['WEIGHTED'] = sum(hierarchy.get(k, 0) * v
                                             for k, v in signature)
            side = diagram_orders.get(base_objects.INTERFERENCE_ORDER, 0)
            if side in sides:
                sides[side].append(base_objects.Diagram({'orders': diagram_orders}))
        squared_orders = process.get('squared_orders')
        types = dict((order, process.get_squared_order_type(order))
                     for order in squared_orders)
        for left in sides[0]:
            for right in sides[1]:
                if left.pass_squared_order_constraints(right, squared_orders,
                                                       types):
                    powers.add(left.get_order('QCD') + right.get_order('QCD'))
    if len(powers) == 1:
        power = powers.pop()
        if power % 2 == 0:
            return power // 2
    return None

def interference_alpha_s_powers(matrix_elements):
    """The power of alpha_s to give the events of each matrix element in
    config_nqcd.inc (see interference_alpha_s_power): the power of the left x
    right products for an interference process, None for an ordinary one,
    whose events keep the QCD order of the diagram of their channel. Kept
    per matrix element, so that a subprocess group mixing interference and
    ordinary processes gets the right value for each channel."""

    powers = []
    for me in matrix_elements:
        power = interference_alpha_s_power([me])
        if power is None:
            logger.warning("The power of alpha_s of the interference %s is not "
                           "unique: the scale variations of the systematics "
                           "(off by default for interference processes) would "
                           "be wrong. Constrain the QCD order of the "
                           "interference (e.g. QCD^2==n after ']') to make it "
                           "unique." % me.get('processes')[0].nice_string(
                                                                 prefix=False))
        # 'is False': a power of 0 is a valid one
        powers.append(None if power is False else power)
    return powers

def loop_induced_not_supported_msg(format, process=None):
    """Refusal text for a format that cannot write a LoopHelasMatrixElement."""

    orders = (' '.join(process.get('perturbation_couplings')) if process
              else '') or 'QCD'

    return """The '%(format)s' output format does not support loop-induced processes.
Generate the process with [sqrvirt=%(orders)s] rather than [noborn=%(orders)s] to obtain the
same matrix element as a standalone MadLoop output, or use 'output madevent'
to integrate it.""" % {'format': format, 'orders': orders}

def ExportV4Factory(cmd, noclean, output_type='default', group_subprocesses=True, cmd_options={}):
    """ Determine which Export_v4 class is required. cmd is the command 
        interface containing all potential useful information.
        The output_type argument specifies from which context the output
        is called. It is 'madloop' for MadLoop5, 'amcatnlo' for FKS5 output
        and 'default' for tree-level outputs."""

    opt = dict(cmd.options)
    opt['output_options'] = cmd_options

    # ==========================================================================
    # First check whether Ninja must be installed.
    # Ninja would only be required if:
    #  a) Loop optimized output is selected
    #  b) the process gathered from the amplitude generated use loops

    if len(cmd._curr_amps)>0:
        try:
            curr_proc = cmd._curr_amps[0].get('process')
        except base_objects.PhysicsObject.PhysicsObjectError:
            curr_proc = None
    elif hasattr(cmd,'_fks_multi_proc') and \
                          len(cmd._fks_multi_proc.get('process_definitions'))>0:
        curr_proc = cmd._fks_multi_proc.get('process_definitions')[0]
    else:
        curr_proc = None

    requires_reduction_tool = opt['loop_optimized_output'] and \
                (not curr_proc is None) and \
                (curr_proc.get('perturbation_couplings') != [] and \
                not curr_proc.get('NLO_mode') in [None,'real','tree','LO','LOonly'])

    # An installation is required then, but only if the specified path is the
    # default local one and that the Ninja library appears missing.
    if requires_reduction_tool:
        cmd.install_reduction_library()
        
    # ==========================================================================
    # First treat the MadLoop5 standalone case       
    MadLoop_SA_options = {'clean': not noclean, 
      'complex_mass':cmd.options['complex_mass_scheme'],
      'export_format':'madloop', 
      'mp':True,
      'loop_dir': os.path.join(cmd._mgme_dir,'Template','loop_material'),
      'cuttools_dir': cmd._cuttools_dir,
      'iregi_dir':cmd._iregi_dir,
      'golem_dir':cmd.options['golem'],
      'samurai_dir':cmd.options['samurai'],
      'ninja_dir':cmd.options['ninja'],
      'ninjars_dir':cmd.options.get('ninjars'),
      'tirust_dir':cmd.options.get('tirust'),
      'collier_dir':cmd.options['collier'],
      'fortran_compiler':cmd.options['fortran_compiler'],
      'f2py_compiler':cmd.options['f2py_compiler'],
      'output_dependencies':cmd.options['output_dependencies'],
      'SubProc_prefix':'P',
      'compute_color_flows':cmd.options['loop_color_flows'],
      'loop_optimized_tensor_ops':cmd.options.get('loop_optimized_tensor_ops', True),
      'mode': 'reweight' if cmd._export_format == "standalone_rw" else '',
      'cluster_local_path': cmd.options['cluster_local_path'],
      'cvmfs_lhapdf_path': cmd.options.get('cvmfs_lhapdf_path',
                                           misc.CVMFS_LHAPDF_PATH),
      'output_options': cmd_options
      }

    if output_type.startswith('madloop'):        
        import madgraph.loop.loop_exporters as loop_exporters
        if os.path.isdir(os.path.join(cmd._mgme_dir, 'Template/loop_material')):
            ExporterClass=None
            if not cmd.options['loop_optimized_output']:
                ExporterClass=loop_exporters.LoopProcessExporterFortranSA
            else:
                if output_type == "madloop":
                    ExporterClass=loop_exporters.LoopProcessOptimizedExporterFortranSA
                    MadLoop_SA_options['export_format'] = 'madloop_optimized'
                elif output_type == "madloop_matchbox":
                    ExporterClass=loop_exporters.LoopProcessExporterFortranMatchBox
                    MadLoop_SA_options['export_format'] = 'madloop_matchbox'
                else:
                    raise Exception("output_type not recognize %s" % output_type)
            return ExporterClass(cmd._export_dir, MadLoop_SA_options)
        else:
            raise MadGraph5Error('MadGraph7 cannot find the \'loop_material\' directory'+\
                                 ' in %s'%str(cmd._mgme_dir))

    # Then treat the aMC@NLO output     
    elif output_type=='amcatnlo':
        import madgraph.iolibs.export_fks as export_fks
        ExporterClass=None
        amcatnlo_options = dict(opt)
        amcatnlo_options.update(MadLoop_SA_options)
        amcatnlo_options['running'] = cmd._curr_model.get('running_elements')
        amcatnlo_options['mp'] = len(cmd._fks_multi_proc.get_virt_amplitudes()) > 0
        if not cmd.options['loop_optimized_output']:
            logger.info("Writing out the aMC@NLO code")
            ExporterClass = export_fks.ProcessExporterFortranFKS
            amcatnlo_options['export_format']='FKS5_default'
        else:
            logger.info("Writing out the aMC@NLO code, using optimized Loops")
            ExporterClass = export_fks.ProcessOptimizedExporterFortranFKS
            amcatnlo_options['export_format']='FKS5_optimized'
        return ExporterClass(cmd._export_dir, amcatnlo_options)

    # FKS Born building-block output (output standalone_fortran --fks)
    elif output_type=='amcatnlo_sa':
        import madgraph.iolibs.export_fks as export_fks
        amcatnlo_options = dict(opt)
        amcatnlo_options.update(MadLoop_SA_options)
        amcatnlo_options['running'] = cmd._curr_model.get('running_elements')
        amcatnlo_options['mp'] = len(cmd._fks_multi_proc.get_virt_amplitudes()) > 0
        amcatnlo_options['fks_limits'] = getattr(cmd, '_fks_limits', False)
        logger.info("Writing out the FKS Born building blocks in a standalone format")
        if cmd.options['loop_optimized_output']:
            ExporterClass = export_fks.ProcessExporterFortranFKS_SA
            amcatnlo_options['export_format'] = 'FKS5_optimized'
        else:
            ExporterClass = export_fks.ProcessExporterFortranFKS_SA_Default
            amcatnlo_options['export_format'] = 'FKS5_default'
        return ExporterClass(cmd._export_dir, amcatnlo_options)

    # Then treat the EW sudakov Standalone output
    elif output_type=='ewsudsa':
        import madgraph.iolibs.export_fks as export_fks
        ExporterClass=None
        amcatnlo_options = dict(opt)
        amcatnlo_options.update(MadLoop_SA_options)
        amcatnlo_options['mp'] = False
        logger.info("Writing out the EW Sudakov approximation in a standalone format")
        ExporterClass = export_fks.ProcessExporterEWSudakovSA
        amcatnlo_options['export_format']='FKS5_optimized'
        return ExporterClass(cmd._export_dir, amcatnlo_options)


    # Then the default tree-level output
    elif output_type=='default':
        assert group_subprocesses in [True, False]
        
        opt = dict(opt)
        opt.update({'clean': not noclean,
               'complex_mass': cmd.options['complex_mass_scheme'],
               'export_format':cmd._export_format,
               'mp': False,
               'sa_symmetry':False,
               # --use_crossing of the generate/add process command, and of the
               # output command for this output: when off, the standalone
               # matrix.f is written without any crossing machinery (see
               # ProcessExporterFortranSA.write_matrix_element_v4). The
               # interface folds the recorded crossings on the same answer
               # (MadGraphCmd.output_uses_crossing).
               'use_crossing': cmd.output_uses_crossing()
                               if hasattr(cmd, 'output_uses_crossing') else
                               (getattr(cmd, '_use_crossing', True)
                                and getattr(cmd, '_output_use_crossing', True)),
               'model': cmd._curr_model.get('name'),
               'v5_model': False if cmd._model_v4_path else True,
               'running': cmd._curr_model.get('running_elements'),
                })

        format = cmd._export_format #shortcut

        if format in ['standalone_msP', 'standalone_msF', 'standalone_rw']:
            opt['sa_symmetry'] = True      
        elif format == 'plugin':
            opt['sa_symmetry'] = cmd._export_plugin.sa_symmetry
    
        loop_induced_opt = dict(opt)
        loop_induced_opt.update(MadLoop_SA_options)
        loop_induced_opt['export_format'] = 'madloop_optimized'
        loop_induced_opt['SubProc_prefix'] = 'PV'
        # For loop_induced output with MadEvent, we must have access to the 
        # color flows.
        loop_induced_opt['compute_color_flows'] = True
        for key in opt:
            if key not in loop_induced_opt:
                loop_induced_opt[key] = opt[key]
    
        # Madevent output supports MadAnalysis5
        if format in ['madevent']:
            opt['madanalysis5'] = cmd.options['madanalysis5_path']
            
        # Every standalone_* format that reaches the *v4* factory is
        # Fortran-family (standalone_fortran, standalone_msP/msF/rw). The plain
        # `standalone` (MadMatrix) is declared with exporter 'cpp' in
        # MadGraphCmd.do_output and goes to ExportCPPFactory instead, so it
        # never gets here despite matching the prefix.
        if format == 'matrix' or format.startswith('standalone'):
            if cmd._curr_amps and isinstance(
                    cmd._curr_amps[0], loop_diagram_generation.LoopAmplitude):
                # of the formats sharing this branch only 'standalone_fortran'
                # has a MadLoop backend; ProcessExporterFortranSA has none
                if format not in LOOP_INDUCED_FORMATS:
                    raise InvalidCmd(
                        loop_induced_not_supported_msg(format, curr_proc))
                import madgraph.loop.loop_exporters as loop_exporters
                if not os.path.isdir(os.path.join(cmd._mgme_dir,
                                                  'Template/loop_material')):
                    raise MadGraph5Error(
                        'MadGraph7 cannot find the \'loop_material\' directory'
                        ' in %s' % str(cmd._mgme_dir))
                if cmd.options['loop_optimized_output']:
                    MadLoop_SA_options['export_format'] = 'madloop_optimized'
                    ExporterClass = \
                        loop_exporters.LoopProcessOptimizedExporterFortranSA
                else:
                    ExporterClass = loop_exporters.LoopProcessExporterFortranSA
                return ExporterClass(cmd._export_dir, MadLoop_SA_options)
            return ProcessExporterFortranSA(cmd._export_dir, opt, format=format)

        elif format in ['madevent'] and group_subprocesses:
            if isinstance(cmd._curr_amps[0], 
                                         loop_diagram_generation.LoopAmplitude):
                import madgraph.loop.loop_exporters as loop_exporters
                return  loop_exporters.LoopInducedExporterMEGroup( 
                                               cmd._export_dir,loop_induced_opt)
            elif cmd._export_plugin:
                return cmd._export_plugin(cmd._export_dir,opt) 
            else:
                return  ProcessExporterFortranMEGroup(cmd._export_dir,opt)                
        elif format in ['madevent']:
            if isinstance(cmd._curr_amps[0], 
                                         loop_diagram_generation.LoopAmplitude):
                import madgraph.loop.loop_exporters as loop_exporters
                return  loop_exporters.LoopInducedExporterMENoGroup( 
                                               cmd._export_dir,loop_induced_opt)
            else:
                return  ProcessExporterFortranME(cmd._export_dir,opt)
        elif format in ['matchbox']:
            # no loop-induced backstop needed: do_output refuses 'matchbox'
            # before any factory runs, and loop_interface never comes here
            return ProcessExporterFortranMatchBox(cmd._export_dir,opt)
        elif cmd._export_format in ['madweight'] and group_subprocesses:

            return ProcessExporterFortranMWGroup(cmd._export_dir, opt)
        elif cmd._export_format in ['madweight']:
            return ProcessExporterFortranMW(cmd._export_dir, opt)
        elif format == 'plugin':
            if isinstance(cmd._curr_amps[0], 
                                         loop_diagram_generation.LoopAmplitude):
                return cmd._export_plugin(cmd._export_dir, loop_induced_opt)
            else:
                return cmd._export_plugin(cmd._export_dir, opt)

        else:
            raise Exception('Wrong export_v4 format')
    else:
        raise MadGraph5Error('Output type %s not reckognized in ExportV4Factory.')
    
            


#===============================================================================
# ProcessExporterFortranMWGroup
#===============================================================================
class ProcessExporterFortranMWGroup(ProcessExporterFortranMW):
    """Class to take care of exporting a set of matrix elements to
    MadEvent subprocess group format."""

    matrix_file = "matrix_madweight_group_v4.inc"
    grouped_mode = 'madweight'
    #===========================================================================
    # generate_subprocess_directory
    #===========================================================================
    def generate_subprocess_directory(self, subproc_group,
                                         fortran_model,
                                         group_number, **opt):
        """Generate the Pn directory for a subprocess group in MadEvent,
        including the necessary matrix_N.f files, configs.inc and various
        other helper files."""

        if not isinstance(subproc_group, group_subprocs.SubProcessGroup):
            raise base_objects.PhysicsObject.PhysicsObjectError("subproc_group object not SubProcessGroup")

        if not self.model:
            self.model = subproc_group.get('matrix_elements')[0].\
                         get('processes')[0].get('model')

        pathdir = os.path.join(self.dir_path, 'SubProcesses')

        # Create the directory PN in the specified path
        subprocdir = "P%d_%s" % (subproc_group.get('number'),
                                 subproc_group.get('name'))
        try:
            os.mkdir(pjoin(pathdir, subprocdir))
        except os.error as error:
            logger.warning(error.strerror + " " + subprocdir)

        logger.info('Creating files in directory %s' % subprocdir)
        Ppath = pjoin(pathdir, subprocdir)

        # Create the matrix.f files, auto_dsig.f files and all inc files
        # for all subprocesses in the group

        maxamps = 0
        maxflows = 0
        tot_calls = 0

        matrix_elements = subproc_group.get('matrix_elements')

        for ime, matrix_element in \
                enumerate(matrix_elements):
            filename = pjoin(Ppath, 'matrix%d.f' % (ime+1))
            calls, ncolor = \
               self.write_matrix_element_v4(writers.FortranWriter(filename), 
                                                matrix_element,
                                                fortran_model,
                                                str(ime+1),
                                                subproc_group.get('diagram_maps')[\
                                                                              ime])

            filename = pjoin(Ppath, 'auto_dsig%d.f' % (ime+1))
            self.write_auto_dsig_file(writers.FortranWriter(filename),
                                 matrix_element,
                                 str(ime+1))

            # Keep track of needed quantities
            tot_calls += int(calls)
            maxflows = max(maxflows, ncolor)
            maxamps = max(maxamps, len(matrix_element.get('diagrams')))

            # Draw diagrams
            filename = pjoin(Ppath, "matrix%d.ps" % (ime+1))
            plot = draw.MultiEpsDiagramDrawer(matrix_element.get('base_amplitude').\
                                                                    get('diagrams'),
                                              filename,
                                              model = \
                                                matrix_element.get('processes')[0].\
                                                                       get('model'),
                                              amplitude=True)
            logger.info("Generating Feynman diagrams for " + \
                         matrix_element.get('processes')[0].nice_string())
            plot.draw()

        # Extract number of external particles
        (nexternal, ninitial) = matrix_element.get_nexternal_ninitial()

        # Generate a list of diagrams corresponding to each configuration
        # [[d1, d2, ...,dn],...] where 1,2,...,n is the subprocess number
        # If a subprocess has no diagrams for this config, the number is 0

        subproc_diagrams_for_config = subproc_group.get('diagrams_for_configs')

        filename = pjoin(Ppath, 'auto_dsig.f')
        self.write_super_auto_dsig_file(writers.FortranWriter(filename),
                                   subproc_group)

        filename = pjoin(Ppath,'configs.inc')
        nconfigs, s_and_t_channels = self.write_configs_file(\
            writers.FortranWriter(filename),
            subproc_group,
            subproc_diagrams_for_config)

        filename = pjoin(Ppath, 'leshouche.inc')
        self.write_leshouche_file(writers.FortranWriter(filename),
                                   subproc_group)

        filename = pjoin(Ppath, 'phasespace.inc')
        self.write_phasespace_file(writers.FortranWriter(filename),
                           nconfigs)
                           
        nb_flavor_per_proc = matrix_elements.get_nb_flavors()
        self.write_maxamps_file(writers.FortranWriter(filename),
                           maxamps,
                           maxflows,
                           nb_flavor_per_proc,
                           nb_flavor_per_proc, # THis is max(flavor*process) 
                           len(matrix_elements))
        
        #filename = pjoin(Ppath, 'maxamps.inc')
        #self.write_maxamps_file(writers.FortranWriter(filename),
        #                   maxamps,
        #                   maxflows,
        #                   max([len(me.get('processes')) for me in \
        #                        matrix_elements]),
        #                   len(matrix_elements))

        filename = pjoin(Ppath, 'mirrorprocs.inc')
        self.write_mirrorprocs(writers.FortranWriter(filename),
                          subproc_group)

        filename = pjoin(Ppath, 'nexternal.inc')
        self.write_nexternal_file(writers.FortranWriter(filename),
                             nexternal, ninitial)

        filename = pjoin(Ppath, 'pmass.inc')
        self.write_pmass_file(writers.FortranWriter(filename),
                         matrix_element)

        filename = pjoin(Ppath, 'props.inc')
        self.write_props_file(writers.FortranWriter(filename),
                         matrix_element,
                         s_and_t_channels)

#        filename = pjoin(Ppath, 'processes.dat')
#        files.write_to_file(filename,
#                            self.write_processes_file,
#                            subproc_group)

        # Generate jpgs -> pass in make_html
        #os.system(os.path.join('..', '..', 'bin', 'gen_jpeg-pl'))

        linkfiles = ['driver.f', 'cuts.f', 'initialization.f','gen_ps.f', 'makefile', 'coupl.inc','madweight_param.inc', 'run.inc', 'setscales.f', 'dummy_fct.f']
        if matrix_element.get_nonia()>0:
            linkfiles += ['ldme.inc']

        for file in linkfiles:
            ln('../%s' % file, cwd=Ppath)

        ln('nexternal.inc', '../../Source', cwd=Ppath, log=False)
        ln('leshouche.inc', '../../Source', cwd=Ppath, log=False)
        ln('maxamps.inc', '../../Source', cwd=Ppath, log=False)
        ln('../../Source/vector.inc', cwd=Ppath, log=False)
        ln('../../Source/maxparticles.inc', '.', log=True, cwd=Ppath)
        ln('../../Source/maxparticles.inc', '.', name='genps.inc', log=True, cwd=Ppath)
        ln('phasespace.inc', '../', log=True, cwd=Ppath)
        if not tot_calls:
            tot_calls = 0
        return tot_calls

    #===========================================================================
    # Helper functions
    #===========================================================================
    def modify_grouping(self, matrix_element):
        """allow to modify the grouping (if grouping is in place)
            return two value:
            - True/False if the matrix_element was modified
            - the new(or old) matrix element"""
            
        return True, matrix_element.split_lepton_grouping()
    
    #===========================================================================
    # write_super_auto_dsig_file
    #===========================================================================
    def write_super_auto_dsig_file(self, writer, subproc_group):
        """Write the auto_dsig.f file selecting between the subprocesses
        in subprocess group mode"""

        replace_dict = {}

        # Extract version number and date from VERSION file
        info_lines = self.get_mg5_info_lines()
        replace_dict['info_lines'] = info_lines

        matrix_elements = subproc_group.get('matrix_elements')

        # Extract process info lines
        process_lines = '\n'.join([self.get_process_info_lines(me) for me in \
                                   matrix_elements])
        replace_dict['process_lines'] = process_lines

        nexternal, ninitial = matrix_elements[0].get_nexternal_ninitial()
        replace_dict['nexternal'] = nexternal

        replace_dict['nsprocs'] = 2*len(matrix_elements)

        # Generate dsig definition line
        dsig_def_line = "DOUBLE PRECISION " + \
                        ",".join(["DSIG%d" % (iproc + 1) for iproc in \
                                  range(len(matrix_elements))])
        replace_dict["dsig_def_line"] = dsig_def_line

        # Generate dsig process lines
        call_dsig_proc_lines = []
        for iproc in range(len(matrix_elements)):
            call_dsig_proc_lines.append(\
                "IF(IPROC.EQ.%(num)d) DSIGPROC=DSIG%(num)d(P1,WGT,IMODE) ! %(proc)s" % \
                {"num": iproc + 1,
                 "proc": matrix_elements[iproc].get('processes')[0].base_string()})
        replace_dict['call_dsig_proc_lines'] = "\n".join(call_dsig_proc_lines)

        if writer:
            file = open(os.path.join(_file_path, \
                       'iolibs/template_files/super_auto_dsig_mw_group_v4.inc')).read()
            file = file % replace_dict
            # Write the file
            writer.writelines(file)
        else:
            return replace_dict
        
    #===========================================================================
    # write_mirrorprocs
    #===========================================================================
    def write_mirrorprocs(self, writer, subproc_group):
        """Write the mirrorprocs.inc file determining which processes have
        IS mirror process in subprocess group mode."""

        lines = []
        bool_dict = {True: '.true.', False: '.false.'}
        matrix_elements = subproc_group.get('matrix_elements')
        lines.append("DATA (MIRRORPROCS(I),I=1,%d)/%s/" % \
                     (len(matrix_elements),
                      ",".join([bool_dict[me.get('has_mirror_process')] for \
                                me in matrix_elements])))
        # Write the file
        writer.writelines(lines)

    #===========================================================================
    # write_configs_file
    #===========================================================================
    def write_configs_file(self, writer, subproc_group, diagrams_for_config):
        """Write the configs.inc file with topology information for a
        subprocess group. Use the first subprocess with a diagram for each
        configuration."""

        matrix_elements = subproc_group.get('matrix_elements')
        model = matrix_elements[0].get('processes')[0].get('model')

        diagrams = []
        config_numbers = []
        for iconfig, config in enumerate(diagrams_for_config):
            # Check if any diagrams correspond to this config
            if set(config) == set([0]):
                continue
            subproc_diags = []
            for s,d in enumerate(config):
                if d:
                    subproc_diags.append(matrix_elements[s].\
                                         get('diagrams')[d-1])
                else:
                    subproc_diags.append(None)
            diagrams.append(subproc_diags)
            config_numbers.append(iconfig + 1)

        # Extract number of external particles
        (nexternal, ninitial) = subproc_group.get_nexternal_ninitial()

        return len(diagrams), \
               self.write_configs_file_from_diagrams(writer, diagrams,
                                                config_numbers,
                                                nexternal, ninitial,
                                                matrix_elements[0],model)

    #===========================================================================
    # write_run_configs_file
    #===========================================================================
    def write_run_config_file(self, writer):
        """Write the run_configs.inc file for MadEvent"""

        path = os.path.join(_file_path,'iolibs','template_files','madweight_run_config.inc') 
        text = open(path).read() % {'chanperjob':'2'} 
        writer.write(text)
        return True


    #===========================================================================
    # write_leshouche_file
    #===========================================================================
    def write_leshouche_file(self, writer, subproc_group):
        """Write the leshouche.inc file for MG4"""

        all_lines = []

        for iproc, matrix_element in \
            enumerate(subproc_group.get('matrix_elements')):
            all_lines.extend(self.get_leshouche_lines(matrix_element,
                                                 iproc))

        # Write the file
        writer.writelines(all_lines)

        return True
