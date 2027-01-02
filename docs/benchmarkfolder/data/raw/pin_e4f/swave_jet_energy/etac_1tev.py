"""S wave + jet at high energy on e4f03f1: how many points TIRust refuses in double precision, and what MadLoop's
default mode (with the quadruple-precision rescue) makes of them. Points: the first N of setup A of the stability
profiles (pT >= 50 GeV), and the same selection at other energies.   etac_1tev.py WORK OUT.json CASE [N]"""
import json, os, sys, statistics
from concurrent.futures import ThreadPoolExecutor
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'docs', 'benchmarkfolder', 'research', 'stability'))
import stability as st
olc = st.olc
CASES = {'gg_etacg': 'g g > etac(1|1S01) g [virt=QCD]', 'uux_etacg': 'u u~ > etac(1|1S01) g [virt=QCD]',
         'gu_etacu': 'g u > etac(1|1S01) u [virt=QCD]', 'gg_jpsig': 'g g > Jpsi(1|3S11) g [virt=QCD]'}
work, outjson, case = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 48
out = olc.output_process('loop_sm_onia-c_mass', CASES[case], os.path.join(work, case))
pdir = olc.subprocess_dir(out); olc.build_driver(pdir); masses = olc.driver_masses(pdir)
res = {'case': case, 'process': CASES[case], 'n': n, 'runs': {}}
def run(points, workers=4):
    chunks = [points[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda c: olc.run_points(pdir, c, None, warmup=3), chunks))
    return [parts[i % workers][i // workers] for i in range(len(points))]
pts = {e: st.make_points(masses, n, float(e), 50.) for e in (200, 300, 500, 1000, 2000, 5000)}
olc.run_points(pdir, pts[1000][:1], None, warmup=10)
K = ('born', 'finite_norm', 'single_norm', 'predicted_single_norm', 'accuracy', 'ret_code', 'time')
def record(tag, rows):
    res['runs'][tag] = [{k: r[k] for k in K} for r in rows]
    codes = {}
    for r in rows: codes[r['ret_code']] = codes.get(r['ret_code'], 0) + 1
    worst = max([abs(r['single_norm'] - r['predicted_single_norm']) for r in rows if r['ret_code'] // 100 != 4] or [0])
    print('%-10s %-22s codes %s  worst pole of the served points %.1e  median t %.2f s' % (case, tag, codes, worst, statistics.median(r['time'] for r in rows)), flush=True)
    json.dump(res, open(outjson, 'w'), indent=1)
olc.set_reduction(out, ['9'], {'CTModeRun': '-1', 'MLStabThres': '1.0d99', 'NRotations_DP': '1', 'NRotations_QP': '0'})
for e in pts: record('DP %d GeV' % e, run(pts[e]))
olc.set_reduction(out, ['9'], {'CTModeRun': '-1', 'MLStabThres': '1.0d-3', 'NRotations_DP': '0', 'NRotations_QP': '0'})
for e in (500, 1000, 5000): record('default %d GeV' % e, run(pts[e]))
olc.set_reduction(out, ['9'], {'CTModeRun': '4'})
record('QP 1000 GeV', run(pts[1000][:16]))
