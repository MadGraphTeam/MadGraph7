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
"""Generation of the '[amplicol]' artifacts with pyamplicol, run in the process
of export_amplicol. pyamplicol (and Symbolica) are imported here, after
bootstrap.ensure_pyamplicol put them on sys.path."""

import json
import logging
import time

# the leading-colour artifact of the denominator of the reweighting to full colour
LC_ALL_FLOWS = 'lc_all_flows'
# the artifacts of every process, all read at run time (and copied to gridpacks)
ARTIFACTS = ('lc', 'full', LC_ALL_FLOWS)

logger = logging.getLogger('madgraph.amplicol')


def model_source(pyamplicol, model):
    """The model compiled for pyamplicol, cached in the output and compiled
    again unless the key of the cache is model['key']."""
    import os
    import shutil
    try:
        with open(model['key_file']) as stream:
            cached = json.load(stream).get('key')
    except (OSError, ValueError, AttributeError):
        cached = None
    if cached != model['key'] or not os.path.exists(model['cache']):
        from pyamplicol.config import EvaluatorConfig, JITConfig
        if os.path.exists(model['key_file']):
            os.remove(model['key_file'])
        if os.path.isdir(model['cache']):
            shutil.rmtree(model['cache'])
        elif os.path.exists(model['cache']):
            os.remove(model['cache'])
        source = pyamplicol.ModelSource.from_path(model['path'],
                                                  restriction=model['restriction'])
        source.compile(prepared_output=model['cache'],
                       evaluator=EvaluatorConfig(jit=JITConfig(optimization_level=2)))
        with open(model['key_file'], 'w') as stream:
            json.dump({'key': model['key'], 'sources': model['sources']}, stream,
                      indent=2)
    return pyamplicol.ModelSource.from_path(model['cache'])


def generate_artifact(pyamplicol, artifact, accuracy, process, model,
                      lc_flow_layout=None):
    from pyamplicol.config import resolve_config
    color = {'accuracy': accuracy}
    if lc_flow_layout is not None:
        color['lc_flow_layout'] = lc_flow_layout
    # workers and cores are left to pyamplicol, which clamps them without a license
    config = resolve_config({
        'schema_version': 1,
        'action': 'generate',
        'color': color,
        'process': {'multiparticles': process['multiparticles'],
                    'flavor_blind_strict': True,
                    'coupling_order_policy': 'explicit',
                    'max_coupling_orders': process['orders']},
        # pack_payloads: one payloads.pacbin instead of files per process
        # no numerical check of the generated artifact: its cost grows with the
        # number of colour orderings (hours for p p > 7j)
        'generation': {'emit_api_bundle': True, 'pack_payloads': True,
                       'relation_discovery': {'mode': 'off'},
                       'validation': {'enabled': False}},
        'evaluator': {'backend': 'jit', 'execution_mode': 'recurrence',
                      'jit': {'optimization_level': 2}},
    })
    pyamplicol.Generator(config).generate(process['expression'], artifact,
                                          model=model, mode='replace')


def generate(job):
    """Generate the artifacts of the processes of a job (see
    export_amplicol.export_amplicol_processes) and return the reweight providers
    of each of them."""
    import os
    import pyamplicol
    from pyamplicol.artifacts import umami_reweight
    from pyamplicol.licensing import detect_symbolica_license
    if not detect_symbolica_license(suggest=False).licensed:
        logger.warning(
            'Symbolica does not accept the license key of pyamplicol (%s): '
            'generating in its restricted mode', pyamplicol.__file__)
    model = model_source(pyamplicol, job['model'])
    providers = []
    for process in job['processes']:
        path = process['path']
        for accuracy in ('lc', 'full'):
            generate_artifact(pyamplicol, os.path.join(path, accuracy), accuracy,
                              process, model)
        # The denominator of the ratio to full colour, the leading colour summed
        # over all colour flows at the helicity of the event, in the layout that
        # evaluates the flows at once (lc replays them one by one, the fastest
        # for the one flow summed over the helicities of the generation).
        # Temporary until the denominator comes from the FC/LC computation (#514);
        # generated even for lc runs, which never load the ratio library.
        start = time.perf_counter()
        generate_artifact(pyamplicol, os.path.join(path, LC_ALL_FLOWS), 'lc', process,
                          model, lc_flow_layout='all-flow-union')
        logger.info('%s: %s (denominator of the ratio to full colour) generated '
                    'in %.1f s', os.path.basename(path), LC_ALL_FLOWS,
                    time.perf_counter() - start)
        # the flavour switch of lc_flavors = two_lines_resample
        providers.append(umami_reweight.write_reweight_provider(
            os.path.join(path, 'lc'), os.path.join(path, 'full'),
            os.path.join(path, 'reweight'),
            switch_lines=process.get('switch_lines'),
            initial_legs=process.get('initial_legs'),
            denominator_artifact=os.path.join(path, LC_ALL_FLOWS)))
    return providers


def generate_loop_induced(job, artifact):
    """Generate the artifact of a loop-induced process (see
    export_mg7_loop.PyAmplicolExporterMG7) and return what its UMAMI library and
    the param card have to agree with."""
    import os
    import pyamplicol
    from pyamplicol.config import resolve_config

    def name(pdg):
        names = job['names']
        return names[pdg] if pdg in names else names[-pdg]

    model = pyamplicol.ModelSource.from_path(job['model'],
                                             restriction=job['restriction'])
    config = resolve_config({
        'schema_version': 1,
        'action': 'generate',
        'process': {'loop_coupling_orders': ['QCD'], 'loop_induced': 'only',
                    'coupling_order_policy': 'explicit',
                    'max_coupling_orders': {order: value for order, value
                                            in job['orders'].items() if order != 'QCD'}},
        'generation': {'emit_api_bundle': False,
                       'particle_veto': [name(pdg) for pdg in job['veto']],
                       'validation': {'enabled': False}},
    })
    expression = '%s > %s' % (' '.join(name(pdg) for pdg in job['incoming']),
                              ' '.join(name(pdg) for pdg in job['outgoing']))
    pyamplicol.Generator(config).generate(expression, artifact, model=model,
                                          mode='replace')

    def load(*path):
        with open(os.path.join(artifact, *path)) as stream:
            return json.load(stream)

    (process,) = load('artifact.json')['processes']
    physics = load(process['physics_path'])
    if list(physics['external_pdgs']) != list(job['incoming']) + list(job['outgoing']):
        raise ValueError('the particles of the artifact are in another order')
    return {'process_id': process['id'], 'helicities': physics['helicities'],
            'squared_orders': [dict(sector['order'])
                               for sector in physics['metadata']['sectors']],
            'parameters': {key: value[0] for key, value
                           in load('model', 'parameters.json')['parameters'].items()},
            'alpha_s': 'aS', 'scale': 'MU_R'}
