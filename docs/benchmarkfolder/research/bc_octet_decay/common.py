"""Shared by the scripts of bc_octet_decay: the cases, generation and build.
Outputs go to $BCW (scratch); the repository is only read."""
import os, sys, shutil, subprocess
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc
W = os.path.abspath(os.environ['BCW'])
MODEL = os.path.join(W, 'models', 'loop_sm_onia-c_mass_vcb')
TIRUST = os.path.join(REPO, 'HEPTools', 'tirust', 'lib')
PHYS = {4: 1.55, 5: 4.7}        # m_c, m_b
HEAVY = {4: 30.0, 5: 90.0}      # M = 120 > m_W: an on-shell W in the decay
CASES = {  # name: (process, masses)
    '1p18_wg_dec': ('Bc+(1|1P18) > w+ g', HEAVY),
    '1p18_wg_prod': ('w+ g > Bc+(1|1P18)', HEAVY),
    '3p08_wg_dec': ('B*c+(1|3P08) > w+ g', HEAVY),
    '3p08_wg_prod': ('w+ g > B*c+(1|3P08)', HEAVY),
    '3p18_wg_dec': ('B*c+(1|3P18) > w+ g', HEAVY),
    '3p18_wg_prod': ('w+ g > B*c+(1|3P18)', HEAVY),
    '3p28_wg_dec': ('B*c+(1|3P28) > w+ g', HEAVY),
    '3p28_wg_prod': ('w+ g > B*c+(1|3P28)', HEAVY),
    '1p18_evg_dec': ('Bc+(1|1P18) > e+ ve g', PHYS),
    '1p18_wuu_dec': ('Bc+(1|1P18) > w+ u u~', HEAVY),
    '1p18_udg_dec': ('Bc+(1|1P18) > u d~ g', PHYS),
    '3p18_udg_dec': ('B*c+(1|3P18) > u d~ g', PHYS),
    '3p28_udg_dec': ('B*c+(1|3P28) > u d~ g', PHYS),
    '3p11_udg_dec': ('Bc1H+(1|3P11) > u d~ g', PHYS),     # a colour singlet
}
EXCLUDE = ' / t t~'


def make(pdir, target, makefile=None):
    """olc.make with 2 jobs (the CPU share of the host is full)."""
    cmd = ['make', '-j', '2', 'SHELL=%s' % shutil.which('bash')]
    cmd += (['-f', makefile] if makefile else []) + [target]
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        if subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT):
            raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = make


def run_keepw(commands, log):
    """olc.run_madgraph through mg_keepw.py (loops with a W kept)."""
    open(log + '.mg', 'w').write('\n'.join(commands) + '\n')
    with open(log, 'w') as out:
        status = subprocess.call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mg_keepw.py'),
                                  log + '.mg'], stdout=out, stderr=subprocess.STDOUT, cwd=REPO)
    text = open(log).read()
    if status or 'Error detected' in text or 'Traceback' in text:
        raise RuntimeError('MadGraph failed, see %s' % log)


RUN_MADGRAPH = olc.run_madgraph


def build(name):
    """NAME, or NAME_keepw: the same process generated with mg_keepw.py."""
    keepw = name.endswith('_keepw')
    olc.run_madgraph = run_keepw if keepw else RUN_MADGRAPH
    proc, masses = CASES[name[:-6] if keepw else name]
    d = os.path.join(W, name)
    try:
        ok = os.path.isfile(os.path.join(olc.subprocess_dir(d), 'ml_points_driver'))
    except Exception:
        ok = False
    if not ok:
        olc.output_process(MODEL, proc + EXCLUDE + ' [virt=QCD]', d,
                           extra=['set tirust %s --no_save' % TIRUST], regenerate=True)
        olc.set_masses(d, masses)
        olc.build_driver(olc.subprocess_dir(d))
    olc.set_reduction(d, [9])
    return d, olc.subprocess_dir(d)


if __name__ == '__main__':
    import time
    for n in sys.argv[1:]:
        t = time.time()
        d, p = build(n)
        print(n, p, olc.driver_masses(p), '%.0f s' % (time.time() - t), flush=True)
