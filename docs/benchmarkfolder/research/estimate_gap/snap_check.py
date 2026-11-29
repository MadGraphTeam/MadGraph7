"""snap_check.py WORK TAG PROCESS: generate (if needed) into WORK/TAG and
evaluate a 3S1[8] + jet process at six points at sqrt(s) = 203.1 GeV (seed 11):
the double-precision error of the finite part against quadruple precision
(CTModeRun -1 against 4), MadLoop's estimate (MLStabThres 1e99, no rescue)
and the two loop directions; WORK/TAG.json. Run on the code before and after
the threshold snap (TIRUST_SNAP_THRESHOLDS) of bound-state outputs; the
records are in data/snap_3s18.json."""
import json, os, sys
REPO = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc
here, tag, proc = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
out = os.path.join(here, tag)
if not os.path.isdir(out):
    olc.output_process('loop_sm_onia-c_mass', proc, out,
                       extra=['set tirust %s --no_save' % os.path.join(REPO, 'HEPTools', 'tirust', 'lib')],
                       regenerate=True)
p = olc.subprocess_dir(out)
olc.build_driver(p)
m = olc.driver_masses(p)
pts = [q['momenta'] for q in olc.points_lib.generate_points(m[2:], count=6, energy=203.1, seed=11,
                                                              incoming_masses=tuple(m[:2]))]
res = {}
for mode, extra in (('4', {}), ('-1', {'MLStabThres': '1.0d99'}), ('1', {}), ('2', {})):
    olc.set_reduction(out, [9], dict(CTModeRun=mode, **extra))
    res[mode] = olc.run_points(p, pts, mu=11.0, warmup=1)
olc.set_reduction(out, [9], {'CTModeRun': '-1', 'MLStabThres': '1.0d-3'})
rows = []
for k in range(len(pts)):
    q = res['4'][k]['finite_norm']
    r = dict(point=k, qp=q, err=abs(res['-1'][k]['finite_norm'] / q - 1), acc=res['-1'][k]['accuracy'],
             code=res['-1'][k]['ret_code'], d12=abs(res['1'][k]['finite_norm'] / res['2'][k]['finite_norm'] - 1))
    rows.append(r)
    print('%s pt %d: QP %.12e  DP err %.2e  estimate %.2e  (1 vs 2 %.1e) code %d' % (
        tag, k, q, r['err'], r['acc'], r['d12'], r['code']), flush=True)
json.dump(dict(points=pts, rows=rows), open(os.path.join(here, tag + '.json'), 'w'), indent=1)
