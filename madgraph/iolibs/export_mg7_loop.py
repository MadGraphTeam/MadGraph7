"""The loop-induced ([noborn=...]) processes of `output mg7`: their channels are
those of the loop diagrams with the loop shrunk to a point, their matrix
element comes from a loop provider instead of madmatrix."""

import logging
import os
from collections import defaultdict

from madgraph import InvalidCmd, MadGraph5Error
from madgraph.core import base_objects
from madgraph.iolibs import drawing_svg as draw_svg
from madgraph.iolibs import export_mg7
from madgraph.iolibs.export_v4 import chosen_squared_orders
from madgraph.loop import loop_base_objects, loop_helas_objects
from madgraph.various import misc
from madmatrix.output import ProcessExporterMadMatrix

logger = logging.getLogger('madgraph.export_mg7')
pjoin = os.path.join

# the loop providers of --loop_provider and the "backend" of their entries
LOOP_PROVIDERS = {'madloop': 'madloop'}


def check_loop_induced_output(amplitudes, cmd_options):
    """Raise InvalidCmd for what `output mg7` cannot write; called before the
    output directory is cleaned."""
    provider = cmd_options.get('loop_provider', 'madloop')
    if provider not in LOOP_PROVIDERS:
        raise InvalidCmd('--loop_provider=%s: choose one of %s' % (
            provider, ', '.join(sorted(LOOP_PROVIDERS))))
    # the tree diagrams of the interference would have no channels
    if any(amplitude.get('process').get_interference_mode() == 'LIxtree'
           for amplitude in amplitudes):
        raise InvalidCmd("'output mg7' does not support the interference of a "
                         "loop-induced and a tree-level process "
                         "([LIxtree=...]): use 'output madevent'.")


class LoopInducedMetadataMG7(export_mg7.SubprocessMetadataMG7):
    """The subprocesses.json metadata of a loop-induced matrix element.

    A configuration is the set of propagators outside the loop. A channel has
    one entry per configuration, not per loop diagram: the diagrams of one
    configuration share their phase space, and MadLoop gives them one |A|^2,
    at the first of them."""

    def init_subprocess_metadata(self, matrix_element, merge_same_topologies=True):
        if not isinstance(matrix_element, loop_helas_objects.LoopHelasMatrixElement):
            raise MadGraph5Error('a loop-induced matrix element is expected')
        # madevent restricts the loops and t-channels taken as channels
        # through these class attributes, mg7 takes all of them
        with misc.TMP_variable(base_objects.Vertex,
                               ['max_n_loop_for_multichanneling', 'max_tpropa'],
                               [99, 99]):
            super().init_subprocess_metadata(matrix_element, merge_same_topologies)

    def get_diagrams(self):
        """The loop diagrams with their loop shrunk to a point, in the order
        of get_helas_diagrams (no counterterms)."""
        structures = loop_base_objects.FDStructureList([])
        return base_objects.DiagramList([
            diagram.get_contracted_loop_diagram(self.model, structures)
            for diagram in self.amplitude.get('loop_diagrams')
            if diagram.get('type') > 0])

    def get_helas_diagrams(self):
        return self.matrix_element.get_loop_diagrams()

    def is_interference(self):
        squared_orders, amp_orders = self.matrix_element.get_split_orders_mapping()
        return len(amp_orders['loop_amp_orders']) > 1 and not all(
            chosen_squared_orders(self.matrix_element.get('processes')[0],
                                  [orders for orders, _ in squared_orders]))

    def get_diagram_jamps(self):
        # the colour basis counts the counterterm diagrams as well
        position = {}
        for index, diagram in enumerate(self.amplitude.get('loop_diagrams')):
            if diagram.get('type') > 0:
                position[index] = len(position)
        return defaultdict(list, {
            position[index]: jamps
            for index, jamps in super().get_diagram_jamps().items()
            if index in position})

    def set_channels_colors_map(self):
        """Keep the first diagram of each configuration, with the flavors and
        colour flows of all of them."""
        signatures = self.diagram_signatures()
        configurations = defaultdict(list)
        for index, diagram in enumerate(self.diagrams):
            # a two-point vertex is a loop on a propagator: no channel
            if self.sym_indices[index] != 0 and all(
                    len(vertex.get('legs')) > 2 for vertex in diagram.get('vertices')):
                configurations[signatures[index]].append(index)
        if not configurations:
            raise MadGraph5Error('no loop diagram of %s gives a channel' % self.name)

        self.configurations = sorted(configurations.values())
        first = {members[0]: members for members in self.configurations}
        for index, sym_index in enumerate(self.sym_indices):
            if index not in first:
                if sym_index > 1:
                    raise MadGraph5Error(
                        'the first diagram of a symmetry class of %s is not the '
                        'first of its configuration' % self.name)
                self.sym_indices[index] = 0
                continue
            members = first[index]
            self.active_flavors[index] = sorted(set().union(
                *(self.active_flavors[member] for member in members)))
        super().set_channels_colors_map()
        if not self.color_basis:
            return
        jamps = self.diag_jamps
        for channel in self.channels:
            for entry in channel['diagrams']:
                entry['active_colors'] = sorted(set().union(
                    *(jamps[member] for member in first[entry['diagram']])))


class ProcessExporterMG7LoopInduced(ProcessExporterMadMatrix):
    """`output mg7` of loop-induced processes: the cards, the launcher and the
    metadata of the mg7 output, without any madmatrix code."""

    supports_crossing = False

    def __init__(self, dir_path, opt):
        provider = opt.get('output_options', {}).get('loop_provider', 'madloop')
        self.loop_backend = LOOP_PROVIDERS[provider]
        super().__init__(dir_path, opt)
        self.me_lib_format = pjoin('SubProcesses', '{process_id}',
                                   'lib%s_umami.so' % provider)

    def pass_information_from_cmd(self, cmd):
        super().pass_information_from_cmd(cmd)
        if self.amplicol_defs:
            raise InvalidCmd('loop-induced and [amplicol] processes cannot be '
                             'in the same output')
        self.has_madmatrix = False

    def crossing_foldable(self, amplitude, record):
        return False

    def generate_subprocess_directory(self, matrix_element, helas_call_writer,
                                      proc_number=None):
        metadata = LoopInducedMetadataMG7(
            matrix_element,
            merge_same_topologies=self.opt.get('merge_same_topologies', True))
        proc_dir = pjoin('SubProcesses', metadata.name)
        os.makedirs(pjoin(self.dir_path, proc_dir), exist_ok=True)

        if self.opt.get('output_options', {}).get('noeps') != 'True':
            draw_svg.MultiSVGDiagramDrawer(
                metadata.amplitude.get('loop_diagrams'),
                pjoin(self.dir_path, proc_dir, 'diagrams'),
                model=metadata.model, amplitude=True).draw()

        info, tags, subproc_class = metadata.get_subprocess_info(
            proc_dir, self.me_lib_format.format(process_id=metadata.name))
        info['backend'] = self.loop_backend
        self.merged_subprocesses[subproc_class].append((len(self.process_info), tags))
        self.process_info.append(info)

    def create_proc_characteristics(self, matrix_elements):
        self.proc_characteristic['loop_induced'] = True
        super().create_proc_characteristics(matrix_elements)
