"""bin/madgraph with the loop filter of gxfilter.py (GXW_KEEP, GXW_LOG)."""
import os, runpy, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, HERE]
import gxfilter
path = os.path.join(ROOT, 'bin', 'madgraph')
sys.argv = [path] + sys.argv[1:]
runpy.run_path(path, run_name='__main__')
