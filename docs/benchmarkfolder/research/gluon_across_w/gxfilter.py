"""MadLoop's filter of [virt=QCD] loops, replaced in memory (the repository is
only read) by the same filter that can keep the loops with an electroweak
boson, and that records what it drops.

  GXW_KEEP   pdg codes of the bosons also allowed in the loop, e.g.
             24,-24,251,-251 (W and its Goldstone), or cross:24,-24,...: only
             the loops that have a gluon next to the boson, i.e. that connect
             two quark lines (no electroweak correction of one line).
             Empty: MadLoop's own filter.
  GXW_LOG    file, one JSON line per amplitude.

LoopAmplitude.filter_loop_for_perturbative_orders is called unchanged for the
decision of the default filter; its source is not copied."""
import json, os
import madgraph.loop.loop_diagram_generation as ldg
from madgraph.core import base_objects

CLS = ldg.LoopAmplitude
ORIGINAL = CLS.filter_loop_for_perturbative_orders
EW = {22: 'a', 23: 'z', 24: 'w', 25: 'h', 250: 'g0', 251: 'g+'}
RECORDS = []


def kind(diag, model):
    """('cross' or 'line', the electroweak bosons of the loop)."""
    types = set(abs(p) for p in diag.get_loop_line_types())
    ew = '+'.join(EW[p] for p in sorted(types) if p in EW)
    return ('cross' if 21 in types else 'line'), ew


def one_coloured_leg(self, diag):
    m = self['process'].get('model')
    return len([c for c in [m.get_particle(pdg).get('color') for pdg in diag.get_pdgs_attached_to_loop(
        self['structure_repository'])] if c != 1]) == 1


def new_filter(self):
    spec = os.environ.get('GXW_KEEP', '')
    cross_only = spec.startswith('cross:')
    keep = [int(x) for x in spec.split(':')[-1].split(',') if x]
    model = self['process']['model']
    before = list(self['loop_diagrams'])
    ORIGINAL(self)
    default = set(id(d) for d in self['loop_diagrams'])
    rec = dict(process=self['process'].nice_string().replace('Process: ', ''), before=len(before),
               default=len(default), dropped={}, one_coloured_leg=0, kept_back={}, born=len(self['born_diagrams']))
    out = base_objects.DiagramList()
    perturbed = set(self['process']['perturbation_couplings'])
    allowed = set(p.get_pdg_code() for p in model['particles'] if
                  any(p.is_perturbating(o, model) for o in perturbed))
    for d in before:
        if id(d) in default:
            out.append(d)
            continue
        types = set(d.get_loop_line_types())
        qcd = perturbed.intersection(d.get_loop_orders(model).keys())
        k, ew = kind(d, model)
        if types <= allowed and qcd:
            rec['one_coloured_leg'] += 1      # dropped silently: vanishes by colour
            continue
        label = '%s %s%s%s' % (k, ew or 'other', '' if qcd else ' (no QCD vertex)',
                               ' (one coloured leg)' if one_coloured_leg(self, d) else '')
        rec['dropped'][label] = rec['dropped'].get(label, 0) + 1
        if keep and qcd and types <= (allowed | set(keep)) and not (cross_only and k != 'cross') \
                and not one_coloured_leg(self, d):
            out.append(d)
            rec['kept_back'][label] = rec['kept_back'].get(label, 0) + 1
    self['loop_diagrams'] = out
    rec['dropped_total'] = sum(rec['dropped'].values())
    RECORDS.append(rec)
    if os.environ.get('GXW_LOG'):
        with open(os.environ['GXW_LOG'], 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print('GXW', json.dumps(rec), flush=True)


CLS.filter_loop_for_perturbative_orders = new_filter
