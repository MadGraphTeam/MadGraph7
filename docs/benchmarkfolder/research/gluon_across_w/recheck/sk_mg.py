"""bin/madgraph with a filter written from scratch (skeptic's check).
SK_KEEP: 'none' | 'gluon' (a dropped loop is kept if it has a gluon and a
colourless particle and more than one coloured attached leg) | 'gluon:24'
(same, only for these |pdg| of the colourless particles)."""
import os, runpy, sys
ROOT = os.environ.get('SK_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 5)))
sys.path.insert(0, ROOT)
from madgraph.loop import loop_diagram_generation as L
from madgraph.core.base_objects import DiagramList
old = L.LoopAmplitude.filter_loop_for_perturbative_orders
mode = os.environ['SK_KEEP']
only = set(int(x) for x in mode.split(':')[1].split(',')) if ':' in mode else None


def new(self):
    everything = list(self['loop_diagrams'])
    old(self)
    survivors = set(map(id, self['loop_diagrams']))
    n_def = len(survivors)
    if mode != 'none':
        mod = self['process']['model']
        res = []
        for dg in everything:
            inloop = set(abs(l['id']) for v in dg['vertices'] for l in v['legs'] if l['loop_line'])
            neutral = set(p for p in inloop if mod.get_particle(p)['color'] == 1)
            ncol = sum(1 for p in dg.get_pdgs_attached_to_loop(self['structure_repository']) if mod.get_particle(p)['color'] != 1)
            if id(dg) in survivors or (21 in inloop and neutral and ncol != 1 and (only is None or neutral <= only)):
                res.append(dg)
        self['loop_diagrams'] = DiagramList(res)
    print('SKFILTER %s before %d default %d now %d' % (mode, len(everything), n_def, len(self['loop_diagrams'])), flush=True)


L.LoopAmplitude.filter_loop_for_perturbative_orders = new
p = os.path.join(ROOT, 'bin', 'madgraph')
sys.argv = [p] + sys.argv[1:]
runpy.run_path(p, run_name='__main__')
