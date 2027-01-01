"""Run a campaign script (a research script or tools/onia_loop_validate.py)
unchanged, with two scratch-side adjustments made before it starts:

- tools/onia_loop_check.make compiles with `make -j $ML_MAKE_JOBS` (default 2)
  instead of -j 8, so that the campaign stays within its share of the
  shared host;
- with ML_MIN_TIMEOUT set (seconds), the timeouts the scripts give
  onia_loop_check.run_points are raised to at least that (the host is
  loaded; a timeout changes no value, it only stops a run);
- with ML_SIDE_SP set, research/mg255_swave/ml_side.SP (the deleted scratchpad
  of 2026-11-27, from which pol_jpsi.py reads SP/swj/pts_gg_jpsig.json) is
  replaced by that folder.

    limrun.py SCRIPT [ARGS ...]

The scripts import onia_loop_check (and ml_side) by name, so they get the
adjusted modules from sys.modules. No tracked file is changed.
"""
import os
import runpy
import shutil
import subprocess
import sys

R = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(R, 'tools'))
import onia_loop_check as olc  # noqa: E402

NJ = os.environ.get('ML_MAKE_JOBS', '2')


def make(pdir, target, makefile=None):
    cmd = ['make', '-j', NJ, 'SHELL=%s' % shutil.which('bash')]
    if makefile:
        cmd += ['-f', makefile]
    cmd.append(target)
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        status = subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT)
    if status:
        raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = make

if os.environ.get('ML_MIN_TIMEOUT'):
    # a floor for the timeouts of run_points (pw_check.py 600 s, ml_side/pol_jpsi.py
    # 3600 s): the host is loaded; the values do not depend on it
    _run_points = olc.run_points
    _floor = float(os.environ['ML_MIN_TIMEOUT'])

    def run_points(*args, **kw):
        if kw.get('timeout') is not None:
            kw['timeout'] = max(kw['timeout'], _floor)
        return _run_points(*args, **kw)
    olc.run_points = run_points

if os.environ.get('ML_SIDE_SP'):
    sys.path.insert(0, os.path.join(R, 'docs', 'benchmarkfolder', 'research', 'mg255_swave'))
    import ml_side  # noqa: E402
    ml_side.SP = os.environ['ML_SIDE_SP']

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
