"""bin/madgraph of $MGREPO whose processes get only a dummy split order that no vertex has: all coupling orders
are summed (`output` refuses a Born with several squared split orders)."""
import os, runpy, sys
R = os.environ['MGREPO']; sys.path.insert(0, R)
import madgraph.interface.madgraph_interface as mi
old = mi.MadGraphCmd.extract_process
def extract(self, *a, **k):
    p = old(self, *a, **k)
    if p and p.get('perturbation_couplings'):
        p.get('model').get('order_hierarchy')['DUM'] = 1
        p.set('split_orders', ['DUM'])
    return p
mi.MadGraphCmd.extract_process = extract
path = R + '/bin/madgraph'; sys.argv = [path] + sys.argv[1:]
runpy.run_path(path, run_name='__main__')
