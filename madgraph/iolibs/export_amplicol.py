################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""mg7 output of the processes computed by AmpliCol ('[amplicol]').

pyamplicol generates the colour-ordered matrix elements of a process definition
in SubProcesses/A<n>_<name>: a leading-colour artifact (lc), a full-colour one
(full), the sources of the UMAMI library returning their ratio (reweight), and,
unless the selector-only full-colour artifact gives the leading colour of the
denominator of that ratio itself, a leading-colour artifact with the layout that
evaluates all colour flows at one helicity at once (lc_all_flows).
Its makefile builds the libraries into lib/. Every UMAMI channel of every
provider becomes one entry of subprocesses.json: the colour orderings sampled
by one colour-ordered phase-space channel, each weighted by its density over
those of its partners (where the colour singlets attach, the s-channel
resonances followed), which sample copies of it in their own subprocesses.
Subprocesses related by a flavour
relabelling that is a symmetry of the allowed vertices are generated once
(pyamplicol's strict flavour-blind grouping) and evaluated through their
representative.
"""

import gzip
import hashlib
import json
import logging
import os
import re
import shlex
import sys

import madgraph

logger = logging.getLogger('madgraph.export_amplicol')
pjoin = os.path.join

MODEL_FILE = 'amplicol_model.pyamplicol-model'
# JIT optimisation level of the evaluators of the compiled model
MODEL_JIT_OPTIMIZATION = 2
# directory of the compiled models shared by all outputs, 'off' to disable it
MODEL_CACHE_ENV = 'MG7_AMPLICOL_MODEL_CACHE'
# the pyamplicol that generated the output, checked before compiling
PYAMPLICOL_RECORD = 'amplicol_pyamplicol.json'

MAKEFILE = """\
# Builds the AmpliCol matrix elements of this process directly into ../../lib.
RUSTICOL_CONFIG ?= $(CURDIR)/../rusticol-config
LIBDIR := $(CURDIR)/../../lib

all:
\t$(CURDIR)/../check-pyamplicol
\t$(MAKE) -C lc/API/umami shared UMAMI_LIBRARY_DIR=$(LIBDIR) \\
\t  UMAMI_LIBRARY_NAME=%(library)s RUSTICOL_CONFIG=$(RUSTICOL_CONFIG)
\t$(MAKE) -C reweight shared UMAMI_LIBRARY_DIR=$(LIBDIR) \\
\t  UMAMI_LIBRARY_NAME=%(ratio_library)s RUSTICOL_CONFIG=$(RUSTICOL_CONFIG)

clean:
\trm -f %(libraries)s
"""


def library_names(name):
    """The UMAMI_LIBRARY_NAME of the leading-colour and the ratio libraries of
    a process directory (% is the provider id), as subprocesses.json names them."""
    return 'libamplicol_%s_%%.so' % name, 'libamplicol_%s_%%_ratio.so' % name


# rusticol-config of the pyamplicol in pyamplicol/install, for the makefiles
RUSTICOL_CONFIG = """\
#!/bin/sh
PYTHONPATH=%(install)s${PYTHONPATH:+:$PYTHONPATH} exec %(python)s -m rusticol_config "$@"
"""

# fails unless that pyamplicol is the one recorded in PYAMPLICOL_RECORD
CHECK_PYAMPLICOL = """\
#!/bin/sh
PYTHONPATH=%(install)s${PYTHONPATH:+:$PYTHONPATH} exec %(python)s -c \\
  'import sys; sys.path.insert(0, sys.argv[1]); from madgraph.mg7.bootstrap import check_pyamplicol_build; check_pyamplicol_build(sys.argv[2])' \\
  %(mg_root)s "$(dirname "$0")/%(record)s"
"""


def check_pyamplicol(interactive=None, jobs=None):
    """Install pyamplicol in pyamplicol/install if needed and put it first on
    sys.path, for the generation in this process and for the builds.
    Returns its version and source hash."""
    from madgraph.mg7 import bootstrap
    try:
        bootstrap.ensure_pyamplicol(interactive=interactive, jobs=jobs)
        return bootstrap.check_pyamplicol_source_hash()
    except RuntimeError as error:
        raise madgraph.InvalidCmd('The [amplicol] processes need pyamplicol: %s' % error)


def write_rusticol_config(subproc_dir, pyamplicol):
    """SubProcesses/rusticol-config, the RUSTICOL_CONFIG of the makefiles, and
    check-pyamplicol with the pyamplicol it has to be."""
    from madgraph.mg7 import bootstrap
    values = {'install': shlex.quote(str(bootstrap.PYAMPLICOL_INSTALL_DIR)),
              'python': shlex.quote(sys.executable),
              'mg_root': shlex.quote(str(bootstrap.MG_ROOT)),
              'record': PYAMPLICOL_RECORD}
    for name, template in (('rusticol-config', RUSTICOL_CONFIG),
                           ('check-pyamplicol', CHECK_PYAMPLICOL)):
        path = pjoin(subproc_dir, name)
        with open(path, 'w') as stream:
            stream.write(template % values)
        os.chmod(path, 0o755)
    with open(pjoin(subproc_dir, PYAMPLICOL_RECORD), 'w') as stream:
        json.dump(pyamplicol, stream, indent=2)


def read_metadata_file(path):
    """One UMAMI metadata file, gunzipped when it is named *.gz."""
    with (gzip.open if path.endswith('.gz') else open)(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def load_metadata(artifact):
    """The UMAMI metadata documents of an artifact, one per provider: the
    document is metadata.json.gz, or metadata.json (an index with several
    providers, or a document of an older or uncompressed artifact)."""
    root = os.path.realpath(pjoin(artifact, 'API', 'umami'))
    path = pjoin(root, 'metadata.json.gz')
    data = read_metadata_file(path if os.path.isfile(path) else pjoin(root, 'metadata.json'))
    if data.get('kind') != 'pyamplicol-umami-provider-index':
        return [data]
    documents = []
    for provider in data['providers']:
        path = os.path.realpath(pjoin(root, provider['metadata']))
        if os.path.commonpath([root, path]) != root:
            raise ValueError('UMAMI metadata path %r leaves %s' % (provider['metadata'], root))
        documents.append(read_metadata_file(path))
    return documents


def leg_pdgs(leg, model):
    """The pdg ids of a leg: its ids with the group ids replaced by the
    flavours MG merged into them, or by all members of the group."""
    merged = model.get('merged_particles')
    if leg.get('flavor'):
        # the flavour list only holds the group's flavours, not the other ids
        ids = leg.get('ids') if 'ids' in leg else [leg.get('id')]
        return [pid for pid in ids if abs(pid) not in merged] + list(leg.get('flavor'))
    pdgs = []
    for pid in leg.get('ids'):
        members = merged.get(abs(pid), [abs(pid)])
        pdgs.extend(member if pid > 0 else -member for member in members)
    return pdgs


def leg_sets(process, model):
    """(initial, final): the sets of pdg ids of the legs of a process definition
    or of a process, which has one id per leg."""
    initial, final = [], []
    for leg in process.get('legs'):
        if 'ids' in leg or leg.get('flavor'):
            pdgs = set(leg_pdgs(leg, model))
        else:
            # one id, which may stand for the flavours MG merged into it
            pid = leg.get('id')
            members = model.get('merged_particles').get(abs(pid), [abs(pid)])
            pdgs = {member if pid > 0 else -member for member in members}
        (final if leg.get('state') else initial).append(pdgs)
    return initial, final


def overlapping(first, second, model):
    """Whether two process definitions (or processes) have a process in common:
    the initial legs in order, the final ones in any order."""
    initial1, final1 = leg_sets(first, model)
    initial2, final2 = leg_sets(second, model)
    if len(initial1) != len(initial2) or len(final1) != len(final2) or \
            any(not (one & two) for one, two in zip(initial1, initial2)):
        return False

    def match(index, free):
        if index == len(final1):
            return True
        return any(final1[index] & final2[other] and
                   match(index + 1, free - {other}) for other in free)

    return match(0, frozenset(range(len(final2))))


def process_name(procdef, model, multiparticles):
    """A directory name for a process definition, e.g. 'pp_jjj', with the
    multiparticle labels of the interface."""
    particles = model.get('particle_dict')
    labels = []
    for leg in procdef.get('legs'):
        pdgs = leg_pdgs(leg, model)
        matches = [label for label, ids in multiparticles.items()
                   if sorted(ids) == sorted(pdgs)]
        preferred = 'j' if leg.get('state') else 'p'
        label = preferred if preferred in matches else next(iter(matches), None)
        if label is None:
            label = ''.join(particles[pid].get_name() for pid in pdgs)
        labels.append((leg.get('state'), label))
    name = ''.join(l for state, l in labels if not state) + '_' + \
        ''.join(l for state, l in labels if state)
    return re.sub(r'[^A-Za-z0-9_]', '',
                  name.replace('~', 'x').replace('+', 'p').replace('-', 'm'))


def process_expression(procdef, model):
    """The process in pyamplicol syntax, and its multiparticle definitions."""
    particles = model.get('particle_dict')
    multiparticles = {}
    labels = []
    for leg in procdef.get('legs'):
        names = [particles[pid].get_name() for pid in leg_pdgs(leg, model)]
        if len(names) == 1:
            labels.append(names[0])
            continue
        label = next((key for key, value in multiparticles.items()
                      if value == names), None)
        if label is None:
            label = 'mp%d' % len(multiparticles)
            multiparticles[label] = names
        labels.append(label)
    initial = [label for leg, label in zip(procdef.get('legs'), labels)
               if not leg.get('state')]
    final = [label for leg, label in zip(procdef.get('legs'), labels)
             if leg.get('state')]
    return '%s > %s' % (' '.join(initial), ' '.join(final)), multiparticles


def coupling_orders(procdef, model):
    """The largest orders of the couplings above the lowest hierarchy, as MG
    selects them by default: the minimal WEIGHTED order of the definition,
    with n - 2 vertices at tree level."""
    import madgraph.core.diagram_generation as diagram_generation
    weighted = diagram_generation.MultiProcess.find_optimal_process_orders(
        procdef)['WEIGHTED']
    # a hierarchy 0 is a hidden order (INTERF, from the [treextree] processes),
    # not a coupling: as in find_optimal_process_orders, it does not count
    hierarchy = {order: weight for order, weight
                 in model.get('order_hierarchy').items() if weight}
    lowest = min(hierarchy.values())
    vertices = len(procdef.get('legs')) - 2
    return {order: max((weighted - vertices * lowest) // (weight - lowest), 0)
            for order, weight in hierarchy.items() if weight > lowest}


def amplitude_qcd_power(procdef, orders):
    """The power of g_s of the amplitude, -1 if not unique: every vertex carries
    one coupling, the rest are powers of g_s."""
    if len(orders) != 1:
        return -1
    return len(procdef.get('legs')) - 2 - sum(orders.values())


def max_matched_jets(proc_defs, model):
    """The number of jets an MLM / CKKW-L shower has to match for the [amplicol]
    processes, as export_v4.write_auto_dsig_file counts it: light coloured
    final-state partons, at most the QCD order of the amplitude."""
    def is_light_parton(pdg):
        particle = model.get_particle(pdg)
        return (particle is not None and particle.get('mass') == 'ZERO'
                and particle.get('color') > 1)

    count = 0
    for procdef in proc_defs:
        partons = max((len([1 for pdg in proc.get_final_ids() if is_light_parton(pdg)])
                       for proc in representative_processes([procdef], model)),
                      default=0)
        qcd_power = amplitude_qcd_power(procdef, coupling_orders(procdef, model))
        count = max(count, partons if qcd_power < 0 else min(qcd_power, partons))
    return count


def model_job(model, cache_path, pyamplicol=None):
    """The UFO model of the output with its restriction, compiled for
    pyamplicol once per model, restriction, pyamplicol and compile settings:
    shared by the outputs through the cache of model_cache_dir and copied into
    the output, whose sidecar json file records the key."""
    import platform
    path = model.get('modelpath')
    reference = model.get('name')
    # the suffix after the UFO directory name, which may itself contain '-'
    suffix = model.get('restrict_name')
    if not suffix:
        restriction = 'default'
    elif suffix == 'full':
        restriction = 'none'
    else:
        restriction = pjoin(path, 'restrict_%s.dat' % suffix)
    sources = {'model': os.path.realpath(path), 'restriction': restriction,
               'restriction_card': file_hash(pjoin(path, 'restrict_default.dat')
                                             if restriction == 'default' else restriction),
               'model_files': ufo_hash(path),
               'jit_optimization_level': MODEL_JIT_OPTIMIZATION,
               'platform': '%s-%s' % (sys.platform, platform.machine()),
               'pyamplicol': pyamplicol}
    key = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    key_file = os.path.splitext(cache_path)[0] + '.json'
    shared = model_cache_dir()
    if not (os.path.exists(cache_path) and cached_model_key(key_file) == key) and \
            not (shared and shared_model(shared, key)):
        logger.info('Compiling the model %s for AmpliCol' % reference)
    return {'path': path, 'restriction': restriction, 'cache': cache_path,
            'key': key, 'key_file': key_file, 'sources': sources,
            'shared_cache': shared,
            'jit_optimization_level': MODEL_JIT_OPTIMIZATION}


def model_cache_dir():
    """The directory of the compiled models shared by the outputs:
    $MG7_AMPLICOL_MODEL_CACHE, None if that is 'off', by default mg7_models in
    the cache of pyamplicol ($PYAMPLICOL_CACHE_DIR or the user cache directory)."""
    configured = os.environ.get(MODEL_CACHE_ENV)
    if configured:
        if configured.strip().lower() in ('off', 'none', 'no', 'false', '0'):
            return None
        return os.path.abspath(os.path.expanduser(configured))
    root = os.environ.get('PYAMPLICOL_CACHE_DIR')
    if root:
        root = os.path.expanduser(root)
    else:
        try:
            from platformdirs import user_cache_path
            root = str(user_cache_path('pyamplicol'))
        except ImportError:
            root = os.path.join(os.path.expanduser('~'), '.cache', 'pyamplicol')
    return os.path.abspath(pjoin(root, 'mg7_models'))


def shared_model(cache_dir, key):
    """The compiled model of ``key`` in the shared cache, None unless its
    sidecar json file records that key and the size of the model file."""
    path = pjoin(cache_dir, key + '.pyamplicol-model')
    try:
        with open(pjoin(cache_dir, key + '.json')) as stream:
            record = json.load(stream)
        if record.get('key') == key and os.path.getsize(path) == record.get('size'):
            return path
    except (OSError, ValueError, AttributeError):
        pass
    return None


def ufo_hash(path):
    """The sha256 of the python files of a UFO model."""
    digest = hashlib.sha256()
    try:
        names = sorted(name for name in os.listdir(path) if name.endswith('.py'))
    except OSError:
        return None
    for name in names:
        with open(pjoin(path, name), 'rb') as stream:
            digest.update(name.encode() + b'\0' + stream.read() + b'\0')
    return digest.hexdigest()


def file_hash(path):
    if not os.path.isfile(path):
        return None
    with open(path, 'rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def cached_model_key(key_file):
    """The key of the cached model, see amplicol_generation.model_source."""
    try:
        with open(key_file) as stream:
            return json.load(stream).get('key')
    except (OSError, ValueError, AttributeError):
        return None


def representative_processes(proc_defs, model):
    """Processes standing for the [amplicol] definitions where the output needs
    MG processes (run card defaults, proc_characteristics): every initial state
    with the first particle of each final-state leg, and every particle of each
    final-state leg once, so that the default histograms see the whole group
    (a jet, not a gluon)."""
    import itertools
    import madgraph.core.base_objects as base_objects
    processes = []
    for procdef in proc_defs:
        legs = procdef.get('legs')
        initial = [leg_pdgs(leg, model) for leg in legs if not leg.get('state')]
        finals = [leg_pdgs(leg, model) for leg in legs if leg.get('state')]
        first = [pdgs[0] for pdgs in finals]
        states = [list(ids) + first for ids in itertools.product(*initial)]
        states += [[pdgs[0] for pdgs in initial] + first[:i] + [pdg] + first[i + 1:]
                   for i, options in enumerate(finals) for pdg in options[1:]]
        for pdgs in states:
            ids = pdgs[:len(initial)]
            processes.append(base_objects.Process({
                'legs': base_objects.LegList([
                    base_objects.Leg({'id': pdg, 'number': number + 1,
                                      'state': number >= len(ids)})
                    for number, pdg in enumerate(pdgs)]),
                'model': model,
                'id': procdef.get('id'),
            }))
    return processes


def color_types(model, pdgs):
    types = {}
    for pdg in pdgs:
        particle = model.get_particle(pdg)
        types[pdg] = particle.get_color()
        types[-pdg] = model.get_particle(particle.get_anti_pdg_code()).get_color()
    return types


def mirrored(pdgs, incoming, initial_legs, exported):
    """Whether the process with swapped beams is requested but not exported:
    pyamplicol keeps one process per unordered initial state."""
    if incoming != 2 or pdgs[0] == pdgs[1]:
        return False
    swapped = ((pdgs[1], pdgs[0]), tuple(sorted(pdgs[2:])))
    return (pdgs[1] in initial_legs[0] and pdgs[0] in initial_legs[1]
            and swapped not in exported)


def resonance_pdg(model, pdg, decay_pdgs):
    """The resonance of the given species carrying the charge of its outgoing
    decay products: W+ or W-, say, for the rows of one selector."""
    particle = model.get_particle(abs(pdg))
    if particle.get('self_antipart'):
        return abs(pdg)
    charge = sum(model.get_particle(p).get_charge() for p in decay_pdgs)
    return abs(pdg) if abs(particle.get_charge() - charge) < 1e-6 else -abs(pdg)


def switch_resonance_pdg(model, pdg, decay_pdgs):
    """resonance_pdg for the legs of a flavour-switch target, 0 if the resonance
    cannot decay to them (it is then not written)."""
    particle = model.get_particle(abs(pdg))
    charge = sum(model.get_particle(p).get_charge() for p in decay_pdgs)
    if particle.get('self_antipart'):
        return abs(pdg) if abs(charge) < 1e-6 else 0
    if abs(abs(particle.get_charge()) - abs(charge)) > 1e-6:
        return 0
    return resonance_pdg(model, pdg, decay_pdgs)


SWITCH_LINES = 3


def switch_lines(procdef, model):
    """The quark lines from which the flavours are only reached by the flavour
    switch of the full-colour pass, None if it does not apply (no two incoming
    partons)."""
    initial = [leg_pdgs(leg, model) for leg in procdef.get('legs') if not leg.get('state')]
    partons = all(pdg == 21 or 0 < abs(pdg) <= 6 for pdgs in initial for pdg in pdgs)
    return SWITCH_LINES if len(initial) == 2 and partons else None


class SwitchTargets(object):
    """The targets of a flavour-switch sidecar (hundreds of MB at 7j), read only
    when iterated: whether it has any is read from the first bytes of the file,
    which json.dumps writes as {"switch_lines": ..., "targets": [...], ...}."""

    def __init__(self, path):
        self.path = path
        self.loaded = None

    def __bool__(self):
        if self.loaded is not None:
            return bool(self.loaded)
        with open(self.path) as stream:
            head = stream.read(256)
        match = re.match(r'\{"switch_lines": [^,]*, "targets": \[(.)', head)
        if match is None:
            return bool(list(self))
        return match.group(1) != ']'

    __nonzero__ = __bool__

    def __iter__(self):
        if self.loaded is None:
            with open(self.path) as stream:
                self.loaded = json.load(stream)['targets']
        return iter(self.loaded)


def subprocess_entries(metadata, model, rel_dir, me_path, ratio_path, qcd_power,
                       initial_legs, switch=None):
    """One subprocesses.json entry per channel of a UMAMI provider; initial_legs
    are the pdg ids allowed for each initial leg; switch is (path, sidecar) of
    the flavour switch of the provider, if any."""
    pdg_ids = metadata['pdg_ids']
    provider = metadata['provider']
    incoming = provider['incoming_count']
    exported = {(tuple(pdgs[:incoming]), tuple(sorted(pdgs[incoming:])))
                for pdgs in pdg_ids}
    entries = []
    for channel_index, channel in enumerate(metadata['channels']):
        phasespace = channel['phasespace_channels']
        flavors = []
        for flavor_index, process in enumerate(channel['processes']):
            # the rows of a selector share its evaluation and incoming legs: one
            # flavour per mirror flag and resonance charges, its options written
            # in proportion to factor
            by_kind = {}
            for term in process['matrix_elements']:
                pdgs = pdg_ids[term['pdg_ids']]
                mirror = mirrored(pdgs, incoming, initial_legs, exported)
                resonances = [
                    [resonance_pdg(model, r['pdg'], [pdgs[leg] for leg in r['legs']])
                     for r in phasespace[index]['resonances']]
                    for index in process['multichannels']]
                flavor = by_kind.setdefault((mirror, str(resonances)), {
                    'index': flavor_index, 'options': [], 'weights': [],
                    'factor': 0, 'mirror': mirror,
                    'color_index': process['color_flows'] or 0,
                    'channels': process['multichannels'],
                    'resonance_pdgs': resonances})
                flavor['options'].append(pdgs)
                flavor['weights'].append(term['factor'])
                flavor['factor'] += term['factor']
            flavors.extend(by_kind.values())
        first = flavors[0]['options'][0]
        switch_entry = {}
        if switch is not None and switch[1]['targets']:
            switch_entry['flavor_switch'] = switch[0]
            if any(ps['resonances'] for ps in phasespace):
                # the resonance charges of every target in each phase-space channel
                switch_entry['switch_resonance_pdgs'] = [
                    [[switch_resonance_pdg(model, r['pdg'], [pdgs[leg] for leg in r['legs']])
                      for r in ps['resonances']] for ps in phasespace]
                    for pdgs in switch[1]['targets']]
        entries.append({
            'backend': 'amplicol',
            'incoming': first[:incoming],
            'outgoing': first[incoming:],
            'channels': [],
            'path': rel_dir,
            'me_path': me_path,
            'ratio_path': ratio_path,
            'artifact': pjoin(rel_dir, 'lc'),
            'ratio_artifact': pjoin(rel_dir, 'reweight'),
            'umami_channel': channel_index,
            'phasespace_channels': [
                {'order': ps['phasespace_order'], 'resonances': ps['resonances']}
                for ps in phasespace],
            'colored_resonances': channel.get('colored_resonances', []),
            'masses': provider['masses'],
            'supports_alpha_s': provider['supports_alpha_s'],
            'flavors': flavors,
            'qcd_power': qcd_power,
            'color_flows': metadata['color_flows'],
            'pdg_color_types': color_types(
                model, {abs(pdg) for pdgs in pdg_ids for pdg in pdgs}),
            'helicities': metadata['helicities'],
            'diagram_count': 0,
            'interference': False,
            'parameters': parameter_references(metadata),
            **switch_entry,
        })
    return entries


def share_color_flows(entries):
    """The subprocesses.json entries with each [amplicol] colour table written
    once: an entry with the table (the same object) of an earlier one refers to
    that entry by its index, "color_flows_of", see resolve_color_flows."""
    holders = {}
    shared = []
    for index, entry in enumerate(entries):
        flows = entry.get('color_flows')
        if entry.get('backend') == 'amplicol' and flows:
            if id(flows) in holders:
                entry = {key: value for key, value in entry.items() if key != 'color_flows'}
                entry['color_flows_of'] = holders[id(flows)]
            else:
                holders[id(flows)] = index
        shared.append(entry)
    return shared


def resolve_color_flows(entries):
    """The subprocesses.json entries as read, with the colour tables written once
    by share_color_flows put back in every entry (shared, not copied)."""
    for entry in entries:
        if 'color_flows_of' in entry:
            entry['color_flows'] = entries[entry.pop('color_flows_of')]['color_flows']
    return entries


def clustering_model(model):
    """The particles and 3-point vertices of the model without its flavour
    grouping, for the MLM clustering of [amplicol] events
    (madgraph.mg7.amplicol_clustering), and the particles of its vertices with
    more legs, which the clustering checks are made of 3-point vertices."""
    merged = set(model.get('merged_particles'))

    def physical(pdgs):
        return not any(abs(pdg) in merged for pdg in pdgs)

    particles = {}
    for particle in model.get('particles'):
        pdg = particle.get_pdg_code()
        if not physical([pdg]):
            continue
        for code in (pdg, particle.get_anti_pdg_code()):
            part = model.get_particle(code)
            particles[code] = {'anti': part.get_anti_pdg_code(),
                               'color': part.get_color(),
                               'mass': part.get('mass'),
                               'width': part.get('width')}
    vertices, contact_vertices = [], []
    interactions = list(model.get('interactions'))
    if merged:
        interactions += list(model['unmerged_interactions'])
    for interaction in interactions:
        pdgs = [p.get_pdg_code() for p in interaction.get('particles')]
        if not physical(pdgs) or not all(p in particles for p in pdgs):
            continue
        if len(pdgs) == 3:
            vertices.append([pdgs, dict(interaction.get('orders'))])
        elif len(pdgs) > 3:
            contact_vertices.append(pdgs)
    return {'particles': particles, 'vertices': vertices,
            'contact_vertices': contact_vertices}


def parameter_references(metadata):
    """The parameter card entry of every mutable runtime parameter."""
    references = {}
    for process in metadata['runtime_processes']:
        for parameter in process['parameters']:
            if parameter.get('mutable') and parameter.get('lhablock'):
                references[parameter['name']] = [parameter['lhablock'],
                                                 parameter['lhacode']]
    return references


def export_amplicol_processes(*args, **kwargs):
    """Write SubProcesses/A<n>_<name> for every '[amplicol]' process definition
    and return the subprocesses.json entries; see _export_amplicol_processes.

    pyamplicol/install, which holds pinned dependencies (numpy, ...) too, is on
    sys.path only while this runs, so that it does not shadow the packages of the
    rest of the MG5 session (what pyamplicol imports stays loaded)."""
    saved = list(sys.path)
    try:
        return _export_amplicol_processes(*args, **kwargs)
    finally:
        sys.path[:] = saved


def _export_amplicol_processes(dir_path, proc_defs, model, multiparticles=None,
                               interactive=None, jobs=None, flavor_unions=True,
                               flavor_union_crossing=False,
                               selector_only_full_colour=False):
    """The body of export_amplicol_processes. ``interactive`` and ``jobs`` are
    those of the pyamplicol installation, see bootstrap.ensure_pyamplicol;
    ``flavor_unions`` generates the LC and full-colour artifacts with flavour-union
    templates (option amplicol_flavor_unions); ``flavor_union_crossing`` also joins
    crossed flavours in the LC artifact, and in the full-colour one when it is
    selector-only (option amplicol_flavor_union_crossing, which needs the unions);
    ``selector_only_full_colour`` generates the full-colour artifact with only its
    one-helicity-per-point programs (option amplicol_selector_only_full_colour).
    The keyword defaults of the crossing and selector-only options are off; the MG
    defaults are in MadGraphCmd.options_madgraph, which ProcessExporterMG7 passes."""
    if flavor_union_crossing and not flavor_unions:
        # debug: the crossing default makes this the usual unions-off case
        logger.debug('amplicol_flavor_union_crossing has no effect without '
                    'amplicol_flavor_unions')
        flavor_union_crossing = False
    pyamplicol = check_pyamplicol(interactive, jobs)
    subproc_dir = pjoin(dir_path, 'SubProcesses')
    write_rusticol_config(subproc_dir, pyamplicol)
    processes = []
    for number, procdef in enumerate(proc_defs, start=1):
        name = 'A%d_%s' % (number, process_name(procdef, model, multiparticles or {}))
        path = pjoin(subproc_dir, name)
        expression, process_multiparticles = process_expression(procdef, model)
        os.makedirs(path, exist_ok=True)
        logger.info('Generating the AmpliCol matrix elements of %s in %s' %
                    (procdef.nice_string(prefix=False), path))
        processes.append({'name': name, 'path': path, 'expression': expression,
                          'multiparticles': process_multiparticles,
                          'orders': coupling_orders(procdef, model),
                          'switch_lines': switch_lines(procdef, model),
                          'initial_legs': [
                              sorted(leg_pdgs(leg, model))
                              for leg in procdef.get('legs') if not leg.get('state')]})
    from madgraph.iolibs import amplicol_generation
    job = {'model': model_job(model, pjoin(subproc_dir, MODEL_FILE), pyamplicol),
           'processes': processes,
           'flavor_unions': bool(flavor_unions)}
    # only when set, so that jobs without crossing keep their keys
    if flavor_union_crossing:
        job['flavor_union_crossing'] = True
    if selector_only_full_colour:
        job['selector_only_full_colour'] = True
    try:
        providers = amplicol_generation.generate(job)
    except Exception as error:
        logger.error('pyamplicol failed to generate the [amplicol] matrix elements')
        raise madgraph.InvalidCmd('pyamplicol failed to generate the [amplicol] '
                                  'matrix elements: %s' % error)
    from madgraph.mg7.amplicol_clustering import CLUSTERING_MODEL
    with open(pjoin(subproc_dir, CLUSTERING_MODEL), 'w') as stream:
        json.dump(clustering_model(model), stream)
    entries = []
    for procdef, process, provider_ids in zip(proc_defs, processes, providers):
        name, path, orders = process['name'], process['path'], process['orders']
        rel_dir = pjoin('SubProcesses', name)
        qcd_power = amplitude_qcd_power(procdef, orders)
        initial_legs = [set(leg_pdgs(leg, model))
                        for leg in procdef.get('legs') if not leg.get('state')]
        library, ratio_library = library_names(name)
        libraries = []
        for provider_id, metadata in zip(provider_ids, load_metadata(pjoin(path, 'lc'))):
            me_path = pjoin('lib', library.replace('%', provider_id))
            ratio_path = pjoin('lib', ratio_library.replace('%', provider_id))
            libraries += ['$(LIBDIR)/' + os.path.basename(p) for p in (me_path, ratio_path)]
            switch_file = 'flavor_switch_%s.json' % provider_id
            switch = None
            if os.path.isfile(pjoin(path, 'reweight', switch_file)):
                switch = (pjoin(rel_dir, 'reweight', switch_file),
                          {'targets': SwitchTargets(pjoin(path, 'reweight', switch_file))})
            entries.extend(subprocess_entries(metadata, model, rel_dir, me_path,
                                              ratio_path, qcd_power, initial_legs,
                                              switch))
        with open(pjoin(path, 'makefile'), 'w') as stream:
            stream.write(MAKEFILE % {'library': library, 'ratio_library': ratio_library,
                                     'libraries': ' '.join(libraries)})
        with open(pjoin(path, 'process.json'), 'w') as stream:
            json.dump({'process': procdef.nice_string(prefix=False),
                       'expression': process['expression'],
                       'multiparticles': process['multiparticles'],
                       'max_coupling_orders': orders}, stream, indent=2)
    return entries
