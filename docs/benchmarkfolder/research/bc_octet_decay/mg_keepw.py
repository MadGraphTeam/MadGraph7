"""bin/madgraph with one change made in memory (the repository is not edited):
MadLoop's filter of [virt=QCD] loops keeps the loops with a W
(LoopAmplitude.filter_loop_for_perturbative_orders discards them as 'not pure
(QCD)-perturbation'): W and g exchanged between the c b~ and u d~ lines, at the
coupling orders of the other loops."""
import inspect, os, runpy, sys, textwrap
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, ROOT)
import madgraph.loop.loop_diagram_generation as ldg
cls = ldg.LoopAmplitude
src = textwrap.dedent(inspect.getsource(cls.filter_loop_for_perturbative_orders))
assert src.count('allowedpart=[]') == 1
src = src.replace('allowedpart=[]', 'allowedpart=[24, -24]')
ns = {}
exec(compile(src, 'mg_keepw', 'exec'), ldg.__dict__, ns)
cls.filter_loop_for_perturbative_orders = ns['filter_loop_for_perturbative_orders']
print('mg_keepw: loops with a W kept', flush=True)
path = os.path.join(ROOT, 'bin', 'madgraph')
sys.argv = [path] + sys.argv[1:]
runpy.run_path(path, run_name='__main__')
