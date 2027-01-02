"""g g > etat(1|3S18) g at low pT and 2.2 to 3.4 TeV on e4f03f1 (reported by onia_fks): return codes in the default mode
and the refused TIRust calls. WORK/models/loop_sm_onia: the model of origin/onia_fks
(git archive origin/onia_fks models/loop_sm_onia); onia_loop's has no toponium.   etat.py WORK SHIM.so OUTDIR"""
import glob, json, math, os, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
work, shim, R = sys.argv[1:4]
out = olc.output_process(os.path.join(work, 'models', 'loop_sm_onia-no_b_mass'), 'g g > etat(1|3S18) g [virt=QCD]', os.path.join(work, 'etat'),
                         regenerate=not os.path.isdir(os.path.join(work, 'etat')))
pdir = olc.subprocess_dir(out); olc.build_driver(pdir); m = olc.driver_masses(pdir); print('masses', m, flush=True)
def point(rs, pt, sign=-1.):
    e = (rs*rs + m[2]**2) / (2*rs); k = math.sqrt(e*e - m[2]**2); pz = sign * math.sqrt(k*k - pt*pt)
    return [[rs/2, 0, 0, rs/2], [rs/2, 0, 0, -rs/2], [e, pt, 0, pz], [rs - e, -pt, 0, -pz]]
given = [(2286.923, 5.5909, 0.1438654), (3035.436, 2.9806, 0.1577502), (3063.487, 0.9700, -0.6641483)]
rnd = random.Random(7)
spec = [g[:2] for g in given] + [(rnd.uniform(2200, 3400), rnd.uniform(0.5, 10)) for _ in range(45)]
pts = [point(*s) for s in spec]
res = {'points': [dict(sqrts=a, pt=b) for a, b in spec], 'masses': m}
def run(mode):
    olc.set_reduction(out, ['9'], {'CTModeRun': mode, 'MLStabThres': '1.0d-3', 'NRotations_DP': '0', 'NRotations_QP': '0'})
    def part(i):
        return [(j, olc.run_points(pdir, [pts[j]], None)[0]) for j in range(i, len(pts), 6)]
    with ThreadPoolExecutor(6) as pool: rows = dict(x for p in pool.map(part, range(6)) for x in p)
    return [rows[j] for j in range(len(pts))]
for mode in ('-1',):
    rows = run(mode); res[mode] = [{k: r[k] for k in ('born', 'finite_norm', 'single_norm', 'predicted_single_norm', 'accuracy', 'ret_code', 'time')} for r in rows]
    codes = {}
    for r in rows: codes[r['ret_code']] = codes.get(r['ret_code'], 0) + 1
    print('CTModeRun', mode, 'codes', codes, flush=True)
    for (a, b, ref), r in zip(given, rows): print('  sqrt(s) %.3f pT %.4f: finite %.7f code %d (onia_fks: 6ba4b53 %.7f)' % (a, b, r['finite_norm'], r['ret_code'], ref), flush=True)
json.dump(res, open(os.path.join(R, 'records', 'etat.json'), 'w'), indent=1)
olc.set_reduction(out, ['9'], {'CTModeRun': '-1', 'MLStabThres': '1.0d-3', 'NRotations_DP': '0', 'NRotations_QP': '0'})
bad = [0, 1, 2] + [i for i, r in enumerate(res['-1']) if r['ret_code'] // 100 == 4 and i > 2][:3]
stem = os.path.join(R, 'traces', 'etat')
json.dump({i: pts[i] for i in bad}, open(stem + '_points.json', 'w'), indent=1)
env = dict(os.environ, LD_PRELOAD=shim, TIRUST_SUMMARY=stem + '.shim', TIRUST_TRACE=stem + '.failed', TIRUST_TRACE_FAILED_ONLY='1', TIRUST_TRACE_INPUTS='1', TIRUST_TRACE_MP_INPUTS='1')
text = [str(len(bad))]
for i in bad: text.append('-1.0'); text.extend(' '.join('%.17e' % x for x in v) for v in pts[i])
r = subprocess.run([os.path.join(pdir, 'ml_points_driver')], cwd=pdir, env=env, text=True, capture_output=True, input='\n'.join(text) + '\n')
open(stem + '.driver.log', 'w').write(r.stdout + r.stderr)
print('traced', bad, [l.split()[7] for l in r.stdout.splitlines() if l.startswith('RESULT')], [' '.join(open(f).read().split()) for f in glob.glob(stem + '.shim*')])
for f in glob.glob(stem + '.failed*'): os.rename(f, stem + '.failed.bin')
for f in glob.glob(stem + '.shim*'): os.remove(f)
