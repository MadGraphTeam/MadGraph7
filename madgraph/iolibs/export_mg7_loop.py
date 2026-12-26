"""The loop-induced ([noborn=...]) processes of `output mg7`: their channels are
those of the loop diagrams with the loop shrunk to a point, their matrix
element comes from a loop provider instead of madmatrix.

The provider MadLoop is written to MadLoop/, a standalone MadLoop output with a
worker executable and the UMAMI library driving it in each P* directory (see
template_files/loop_worker/loop_worker.h). The provider pyAmpliCol is an artifact
and the UMAMI library calling its runtime in each directory of SubProcesses/ (see
template_files/loop_pyamplicol)."""

import logging
import os
import sys
from collections import defaultdict

import madgraph.models as ufomodels
from madgraph import MG5DIR, InvalidCmd, MadGraph5Error
from madgraph.core import base_objects
from madgraph.iolibs import drawing_svg as draw_svg
from madgraph.iolibs import export_amplicol, export_mg7, file_writers, files, helas_call_writers
from madgraph.iolibs.export_v4 import chosen_squared_orders
from madgraph.loop import loop_base_objects, loop_exporters, loop_helas_objects
from madgraph.various import banner as banner_mod
from madgraph.various import misc
from madmatrix.output import ProcessExporterMadMatrix

logger = logging.getLogger('madgraph.export_mg7')
pjoin = os.path.join

# the loop providers of --loop_provider and the "backend" of their entries
LOOP_PROVIDERS = {'madloop': 'madloop', 'pyamplicol': 'pyamplicol_loop'}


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
    if provider == 'pyamplicol':
        for amplitude in amplitudes:
            check_pyamplicol_process(amplitude.get('process'))


def check_pyamplicol_process(process):
    """Raise InvalidCmd for a loop-induced process pyAmpliCol cannot provide."""
    name = process.nice_string().replace('Process: ', '')
    advice = ': use --loop_provider=madloop'
    model = process.get('model')
    colors = sorted(abs(model.get_particle(leg.get('id')).get_color())
                    for leg in process.get('legs'))
    # (with more coloured legs there are several color flows)
    if [color for color in colors if color != 1] not in (
            [], [3, 3], [8, 8], [3, 3, 8]):
        raise InvalidCmd('pyAmpliCol gives no color flows of loop-induced '
                         'processes, and %s has several of them%s' % (name, advice))
    if process.get('squared_orders') or process.get('decay_chains') or any(
            process.get(key) for key in (
                'required_s_channels', 'forbidden_s_channels',
                'forbidden_onsh_s_channels')) or any(
            leg.get('polarization') for leg in process.get('legs')):
        raise InvalidCmd('pyAmpliCol supports no squared orders, decay chains, '
                         'polarisations, required or forbidden s-channels of '
                         'loop-induced processes, as in %s%s' % (name, advice))


def has_t_channel_contact(diagram):
    """Whether the t-channel of the diagram goes through a vertex with more than
    three lines, for which madspace has no phase-space mapping."""
    vertices = [[leg.get('number') for leg in vertex.get('legs')]
                for vertex in diagram.get('vertices')]
    # the external legs behind each line; the last leg of a vertex is the line it
    # creates, named after one of the others, except in the closing vertex
    behind = {}
    contents = []
    for numbers in vertices[:-1]:
        lines = [behind.get(number, {number}) for number in numbers[:-1]]
        contents.append(lines)
        behind[numbers[-1]] = set().union(*lines)
    contents.append([behind.get(number, {number}) for number in vertices[-1]])
    external = set().union(*contents[-1])
    for lines in contents:
        # the line towards the closing vertex has all the other legs behind it
        lines = lines + [external - set().union(*lines)]
        lines = [line for line in lines if line]
        beams = [line for line in lines if line & {1, 2}]
        if len(lines) > 3 and len(beams) == 2 and any(len(line) > 1 for line in beams):
            return True
    return False


def configuration_tag(tag_class):
    """The tag made the same for all loop diagrams of one configuration: it
    ignores the QCD order of the vertices, which a loop shrunk to a point does
    not have, and the order in which the vertices are listed."""

    class LoopTag(tag_class):
        @staticmethod
        def vertex_id_from_vertex(*args):
            vertex = tag_class.vertex_id_from_vertex(*args)
            if vertex == (0,):
                return vertex
            # (..., mass, width, QCD, onshell)
            return (vertex[0][:-2] + vertex[0][-1:],)

        @staticmethod
        def flip_vertex(new_vertex, old_vertex, links):
            # the propagator stays the same seen from its other end
            return old_vertex

    return LoopTag


class LoopInducedMetadataMG7(export_mg7.SubprocessMetadataMG7):
    """The subprocesses.json metadata of a loop-induced matrix element.

    A configuration is the set of propagators outside the loop. A channel has
    one entry per configuration, not per loop diagram: the diagrams of one
    configuration share their phase space, and MadLoop gives them one |A|^2,
    at the first of them."""

    topology_tag = configuration_tag(export_mg7.IdentifySGTopologyTag)
    config_tag = configuration_tag(export_mg7.IdentifySGConfigTag)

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

    def get_config_map(self):
        """The number of the configuration of each diagram, 0 without one."""
        numbers = {member: number
                   for number, members in enumerate(self.configurations, start=1)
                   for member in members}
        return [numbers.get(index, 0) for index in range(len(self.diagrams))]

    def get_config_propagators(self):
        """Per configuration, the index of its first diagram and the particles
        outside the loop as (external legs, |pdg|), the legs as a bit mask."""
        result = []
        for members in self.configurations:
            behind = {}
            propagators = []
            for vertex in self.diagrams[members[0]].get('vertices')[:-1]:
                legs = vertex.get('legs')
                behind[legs[-1].get('number')] = mask = sum(
                    behind.get(leg.get('number'), 1 << (leg.get('number') - 1))
                    for leg in legs[:-1])
                propagators.append((mask, abs(legs[-1].get('id'))))
            result.append((members[0], propagators))
        return result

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
        # (the other channels cover the phase space of those left out)
        configurations = {
            signature: members for signature, members in configurations.items()
            if not has_t_channel_contact(self.diagrams[members[0]])}
        if not configurations:
            raise MadGraph5Error('no loop diagram of %s gives a channel' % self.name)

        self.configurations = sorted(configurations.values())
        first = {members[0]: members for members in self.configurations}
        for index, sym_index in enumerate(self.sym_indices):
            if index not in first:
                if sym_index > 1 and any(
                        index in members for members in self.configurations):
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


WORKER_TEMPLATES = pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'loop_worker')


def write_worker_sources(subprocesses_dir):
    """The files of the loop workers shared by all P* directories."""
    for name in ('loop_worker.h', 'loop_worker.c', 'loop_umami.cpp',
                 'worker_process.h', 'worker_process.hpp',
                 'makefile_worker', 'makefile_workers'):
        files.cp(pjoin(WORKER_TEMPLATES, name), subprocesses_dir)
    files.cp(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                   'umami.h'), subprocesses_dir)


def write_worker_process(proc_dir, matrix_element, context, channels=()):
    """The files of the loop worker of one P* directory of MadLoop, with the
    channels of a loop-induced process. rep_dict is the one MadLoop left in the
    matrix element."""
    replace_dict = matrix_element.rep_dict
    if replace_dict.get('nvirtual_flavors', 1) != 1:
        raise MadGraph5Error('the loop worker evaluates only one flavor of a '
                             'matrix element: %s has several' % proc_dir)
    nexternal, ninitial = matrix_element.get_nexternal_ninitial()
    defines = {'LOOP_INDUCED': int(context['LoopInduced']),
               'NEXTERNAL': nexternal, 'NINITIAL': ninitial,
               'NCOMB': replace_dict['ncomb']}
    tables = ''
    if context['LoopInduced']:
        n_diagrams, n_flows = replace_dict['nloopdiags'], replace_dict['nLoopFlows']
        flows = {entry['diagram']: entry['active_colors']
                 for channel in channels for entry in channel['diagrams']}
        defines.update({
            'NDIAGRAMS': n_diagrams, 'NFLOWS': n_flows, 'NCHANNELS': len(flows),
            'HELICITY_AVERAGE': matrix_element.get_hel_avg_factor()})
        tables = (
            '\n/* whether a diagram carries the weight of a channel, and the color'
            '\n * flows that can be chosen with it */'
            '\nstatic const int worker_diagram_has_channel[WORKER_NDIAGRAMS] = { %s };'
            '\nstatic const int worker_diagram_has_flow[WORKER_NDIAGRAMS]'
            '[WORKER_NFLOWS] = {\n%s };\n' % (
                ', '.join(str(int(i in flows)) for i in range(n_diagrams)),
                ',\n'.join('  { %s }' % ', '.join(
                    str(int(flow in flows.get(i, ()))) for flow in range(n_flows))
                    for i in range(n_diagrams))))
    with open(pjoin(proc_dir, 'loop_worker_process.h'), 'w') as header:
        header.write('#ifndef LOOP_WORKER_PROCESS_H\n#define LOOP_WORKER_PROCESS_H 1\n\n')
        header.writelines('#define WORKER_%s %d\n' % item for item in defines.items())
        # the C worker does not use the tables
        if tables:
            header.write('\n#ifdef __cplusplus%s#endif\n' % tables)
        header.write('\n#endif\n')
    with open(pjoin(WORKER_TEMPLATES, 'loop_worker_interface.inc')) as template:
        # (a virtual has no color flows, nor the code using them)
        text = misc.apply_template(
            template.read(), dict({'nLoopFlows': 0, 'nloopdiags': 0}, **replace_dict))
    writer = file_writers.FortranWriter(pjoin(proc_dir, 'loop_worker_interface.f'))
    writer.writelines(text, context=context)
    writer.close()
    for name in ('loop_worker.h', 'loop_worker.c', 'loop_umami.cpp', 'umami.h',
                 'worker_process.h', 'worker_process.hpp', 'makefile_worker'):
        files.ln(pjoin('..', name), cwd=proc_dir)


class MadLoopExporterMG7(loop_exporters.LoopProcessOptimizedExporterFortranSA):
    """The MadLoop/ directory of `output mg7`: a standalone MadLoop output
    which also computes the weights of the channels and color flows, as the
    one of madevent."""

    library = pjoin('MadLoop', 'SubProcesses', '{process_id}', 'libmadloop_umami.so')

    write_tir_cache_size_include = \
        loop_exporters.LoopInducedExporterME.write_tir_cache_size_include
    get_amp2_lines = loop_exporters.LoopInducedExporterMEGroup.get_amp2_lines

    def get_context(self, *args, **opts):
        context = super().get_context(*args, **opts)
        context['MadEventOutput'] = True
        return context

    def get_SubProc_folder_name(self, process, group_number=None, proc_id=None):
        return self.proc_dir_name

    def make(self):
        """The libraries are built at the launch, with the workers."""

    def copy_template(self, model):
        super().copy_template(model)
        write_worker_sources(pjoin(self.dir_path, 'SubProcesses'))

    def generate_matrix_element(self, matrix_element, metadata):
        """The P* directory of a matrix element, with the channels of its
        LoopInducedMetadataMG7."""
        self.proc_dir_name = metadata.name
        self.unique_id += 1
        model = matrix_element.get('processes')[0].get('model')
        # (the numbers make the prefix of the routines and data files unique)
        self.generate_loop_subprocess(
            matrix_element, helas_call_writers.FortranUFOHelasCallWriter(model),
            group_number=1, proc_id=self.unique_id,
            config_map=metadata.get_config_map(), unique_id=self.unique_id)
        sizes = [matrix_element.rep_dict[key] for key in ('nloopdiags', 'nLoopFlows')]
        if sizes != [len(metadata.diagrams), max(len(metadata.color_basis), 1)]:
            raise MadGraph5Error('the diagrams or color flows of %s differ from '
                                 'those of MadLoop' % metadata.name)
        write_worker_process(
            pjoin(self.dir_path, 'SubProcesses', metadata.name), matrix_element,
            self.get_context(matrix_element), metadata.channels)

    def finalize(self, *args):
        super().finalize(*args)
        # Ninja and CutTools can be wrong by orders of magnitude at small pT
        # while passing MadLoop's accuracy test, also in quadruple precision:
        # they must not replace a result of COLLIER that fails the test
        has_collier = bool(self.tir_available_dict.get('collier'))
        if not has_collier:
            logger.warning('COLLIER is not available: the loop matrix elements can '
                           'be wrong at small transverse momenta. Install it '
                           'with "install collier" and repeat the output.')
        # the library chooses the helicities itself (probe_helicities)
        for name in ('MadLoopParams_default.dat', 'MadLoopParams.dat'):
            path = pjoin(self.dir_path, 'Cards', name)
            card = banner_mod.MadLoopParam(path)
            card.set('HelicityFilterLevel', 0, user=True)
            card.set('WriteOutFilters', False, user=True)
            if has_collier:
                card.set('MLReductionLib', '7', user=True)
            card.write(path)


PYAMPLICOL_TEMPLATES = pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files',
                             'loop_pyamplicol')


class PyAmplicolExporterMG7:
    """The loop-induced matrix elements of pyAmpliCol in SubProcesses/P*/: an
    artifact, and the header with which its UMAMI library is built."""

    library = pjoin('SubProcesses', '{process_id}', 'libpyamplicol_umami.so')
    artifact = 'pyamplicol'

    def __init__(self, dir_path):
        self.subprocesses_dir = pjoin(dir_path, 'SubProcesses')
        self.install_options = {}
        self.pyamplicol = None

    def copy_template(self, model):
        for name in ('loop_umami_pyamplicol.cpp', 'makefile_pyamplicol'):
            files.cp(pjoin(PYAMPLICOL_TEMPLATES, name), self.subprocesses_dir)
        files.cp(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                       'umami.h'), self.subprocesses_dir)

    def convert_model(self, *args):
        """The artifacts hold the model."""

    def finalize(self, *args):
        """Nothing is shared between the matrix elements."""

    def generate_matrix_element(self, matrix_element, metadata):
        if len(metadata.all_flavors_same_initial) != 1:
            raise InvalidCmd('pyAmpliCol evaluates only one flavor of a loop-induced '
                             'matrix element: %s has several' % metadata.name)
        if len(metadata.color_basis) > 1:
            raise InvalidCmd('%s has several color flows: use '
                             '--loop_provider=madloop' % metadata.name)
        process = matrix_element.get('processes')[0]
        # (the diagrams of a process have the orders MG selected for it)
        orders = [dict(diagram.get('orders'))
                  for diagram in metadata.amplitude.get('loop_diagrams')
                  if diagram.get('type') > 0]
        pdgs = metadata.all_flavors_same_initial[0][1][0]
        incoming, outgoing = pdgs[:metadata.n_initial], pdgs[metadata.n_initial:]
        path = pjoin(self.subprocesses_dir, metadata.name)
        logger.info('Generating the loop-induced matrix element of %s with '
                    'pyAmpliCol' % metadata.name)
        # pyamplicol/install is on sys.path only while this runs, see
        # export_amplicol.export_amplicol_processes
        saved = list(sys.path)
        try:
            if self.pyamplicol is None:
                self.pyamplicol = export_amplicol.check_pyamplicol(**self.install_options)
                export_amplicol.write_rusticol_config(self.subprocesses_dir, self.pyamplicol)
            from madgraph.iolibs import amplicol_generation
            artifact = amplicol_generation.generate_loop_induced({
                'incoming': incoming, 'outgoing': outgoing,
                'veto': process.get('forbidden_particles'),
                'orders': {order: max(entry.get(order, 0) for entry in orders)
                           for order in set().union(*orders) - {'WEIGHTED'}},
                'names': ufo_particle_names(metadata.model),
                'model': metadata.model.get('modelpath'),
                'restriction': export_amplicol.model_restriction(metadata.model),
            }, pjoin(path, self.artifact))
        except Exception as error:
            raise InvalidCmd('pyAmpliCol failed to generate the loop-induced matrix '
                             'element of %s: %s' % (metadata.name, error))
        finally:
            sys.path[:] = saved
        # (there can be fewer orders in the diagrams than below their maxima)
        expected = {
            tuple(sorted((order, a.get(order, 0) + b.get(order, 0))
                         for order in set(a) | set(b) if order != 'WEIGHTED'))
            for a in orders for b in orders}
        found = {tuple(sorted(order.items())) for order in artifact['squared_orders']}
        if found != expected:
            raise InvalidCmd('the squared orders of pyAmpliCol for %s, %s, differ from '
                             'those of MadGraph, %s' % (
                                 metadata.name, sorted(found), sorted(expected)))
        self.write_header(pjoin(path, 'loop_pyamplicol_process.h'), matrix_element,
                          metadata, artifact)

    def write_header(self, path, matrix_element, metadata, artifact):
        nexternal, ninitial = matrix_element.get_nexternal_ninitial()
        helicities = [tuple(row) for row in matrix_element.get_helicity_matrix()]
        configurations = metadata.get_config_propagators()
        propagators = [(number,) + propagator
                       for number, (_, entries) in enumerate(configurations)
                       for propagator in entries]
        parameters = []
        external = {parameter.name.lower(): parameter for parameter
                    in metadata.model.get('parameters').get(('external',), [])}
        for name, value in sorted(artifact['parameters'].items()):
            if name in (artifact['alpha_s'], artifact['scale']):
                continue
            parameter = external.get(('mdl_' + name).lower(), external.get(name.lower()))
            if parameter is None:
                # MG removes the parameters a restriction sets to 0 or 1
                if value not in (0, 1):
                    raise InvalidCmd('the parameter %s of pyAmpliCol is not in the '
                                     'param card' % name)
                continue
            parameters.append((name, ' '.join(
                [parameter.lhablock.lower()] + [str(code) for code in parameter.lhacode])))
        defines = [
            ('ARTIFACT', '"%s"' % self.artifact), ('PROCESS_ID', '"%s"' % artifact['process_id']),
            ('ALPHA_S_PARAMETER', '"%s"' % artifact['alpha_s']),
            ('NEXTERNAL', nexternal), ('NINCOMING', ninitial), ('NCOMB', len(helicities)),
            ('NROWS', len(artifact['helicities'])), ('NORDERS', len(artifact['squared_orders'])),
            ('NDIAGRAMS', len(metadata.diagrams)), ('NCONFIGS', len(configurations)),
            ('NPROPAGATORS', len(propagators))]
        with open(path, 'w') as header:
            header.write('#ifndef LOOP_PYAMPLICOL_PROCESS_H\n#define LOOP_PYAMPLICOL_PROCESS_H 1\n\n')
            header.writelines('#define LOOP_%s %s\n' % item for item in defines)
            header.write('\n// the index in MadGraph\'s order of each helicity of the artifact\n')
            header.write('static const int loop_row_helicities[] = { %s };\n' % ', '.join(
                str(helicities.index(tuple(row))) for row in artifact['helicities']))
            header.write('// the power of alpha_s of each squared order\n')
            header.write('static const double loop_alpha_s_powers[] = { %s };\n' % ', '.join(
                str(order.get('QCD', 0) / 2) for order in artifact['squared_orders']))
            header.write('// the parameters of the artifact and their entries in the param card\n')
            header.write('static const struct { const char *name, *entry; } loop_parameters[] = {\n%s };\n' % ',\n'.join(
                '  { "%s", "%s" }' % item for item in parameters))
            header.write('// the first diagram of each configuration\n')
            header.write('static const int loop_diagrams[] = { %s };\n' % ', '.join(
                str(index) for index, _ in configurations))
            header.write('// the propagators outside the loops: configuration, external legs, particle\n')
            header.write('static const struct { int configuration, legs, pdg; } loop_propagators[] = {\n%s };\n' % ',\n'.join(
                '  { %d, %d, %d }' % item for item in propagators or [(0, 0, 0)]))
            header.write('\n#endif\n')


def ufo_particle_names(model):
    """The names in the UFO model of the particles, which MG renames."""
    return {particle.pdg_code: particle.name for particle
            in ufomodels.load_model(model.get('modelpath')).all_particles}


class ProcessExporterMG7LoopInduced(ProcessExporterMadMatrix):
    """`output mg7` of loop-induced processes: the cards, the launcher and the
    metadata of the mg7 output without any madmatrix code, and the files of the loop
    provider."""

    supports_crossing = False

    def __init__(self, dir_path, opt):
        provider = opt.get('output_options', {}).get('loop_provider', 'madloop')
        self.loop_backend = LOOP_PROVIDERS[provider]
        super().__init__(dir_path, opt)
        if provider == 'pyamplicol':
            self.provider = PyAmplicolExporterMG7(dir_path)
        else:
            # the color flows are needed for the event record
            self.provider = MadLoopExporterMG7(pjoin(dir_path, 'MadLoop'), dict(
                opt['madloop_options'], export_format='madloop_optimized',
                compute_color_flows=True))
        self.me_lib_format = self.provider.library

    def copy_template(self, model):
        super().copy_template(model)
        self.provider.copy_template(model)

    def convert_model(self, model, wanted_lorentz=[], wanted_couplings=[], **opts):
        self.provider.convert_model(model, wanted_lorentz, wanted_couplings)

    def pass_information_from_cmd(self, cmd):
        super().pass_information_from_cmd(cmd)
        if self.amplicol_defs:
            raise InvalidCmd('loop-induced and [amplicol] processes cannot be '
                             'in the same output')
        self.has_madmatrix = False
        self.provider.install_options = self.amplicol_install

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
        self.provider.generate_matrix_element(matrix_element, metadata)

    def finalize(self, matrix_elements, history, mg5options, flaglist, **opts):
        # before the history is cleaned in the parent
        self.provider.finalize(matrix_elements, '', mg5options, flaglist)
        super().finalize(matrix_elements, history, mg5options, flaglist, **opts)

    def create_proc_characteristics(self, matrix_elements):
        self.proc_characteristic['loop_induced'] = True
        super().create_proc_characteristics(matrix_elements)
