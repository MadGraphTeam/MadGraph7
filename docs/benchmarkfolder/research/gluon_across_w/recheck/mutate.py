"""Is the new unit test sensitive? Run it as it is and with mutations in memory."""
import os, sys, unittest, io, types
root = os.path.realpath(sys.argv[1]); sys.path.insert(0, root); os.chdir(root)
import madgraph.loop.loop_onia as lo, madgraph.loop.loop_diagram_generation as ldg
import tests.unit_tests.loop.test_loop_onia as t
import logging
good = lo.gluon_across_boson_warning
def every(process, types_):          # counts every discarded loop
    return good(process, [set(x) | {21} for x in types_])
def noonium(process, types_):        # warns for ordinary processes too
    class P:
        def get(self, k): return [dict(onium=1)] if k == 'legs' else process.get(k)
        nice_string = process.nice_string
    return good(P(), types_)
muts = {'as committed': good, 'never warns': lambda *a: None, 'counts the loops without a gluon': every, 'also for ordinary processes': noonium}
for name, f in muts.items():
    lo.gluon_across_boson_warning = f
    buf = io.StringIO()
    r = unittest.TextTestRunner(stream=buf).run(unittest.TestSuite([t.TestLoopOniaGeneration('test_gluon_across_boson_warning')]))
    print('MUT %-36s run %d fail %d err %d  %s' % (name, r.testsRun, len(r.failures), len(r.errors), (r.failures + r.errors)[0][1].strip().splitlines()[-1][:150] if r.failures + r.errors else 'OK'), flush=True)
lo.gluon_across_boson_warning = good
