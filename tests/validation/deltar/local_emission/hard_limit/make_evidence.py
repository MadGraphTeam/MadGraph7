#!/usr/bin/env python3
"""Build the hard-limit evidence (CSV + checks) from the instrumented MINT runs.

usage: make_evidence.py WORK [--lhe-top F --lhe-dy F]

WORK holds the private copies WORK/{top,dy} with run lists HL_<tag>.files
written by campaign.sh. Run tags:
  A*  HL_PROBNE=one   main measurement (all seeds pooled)
  B*  HL_PROBNE=ind   lambda->0 code path (probne -> 1(probne>0))
  C*  HL_PROBNE=native  probne**(1/16), the unmodified level-4 export
  D*  HL_PROBNE=one with G_soft=G_coll=1 (no G replacement), diagnostic
  E*  HL_PROBNE=one, probe v2 (M with Born-scale PDFs), diagnostic
All values are coefficients: the lambda=1/16 sums divided by lambda^(b+1).
Writes summary.csv, channels.csv, checks.csv, report_compare.csv here.
"""
import argparse, csv, gzip, json, math, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hl_analyse as hla

LAM = 1 / 16
POW = {'top': 3, 'dy': 1}          # b+1
QCDPOW = {'top': 6, 'dy': 2}       # power of g_s in every H line
CUTS = hla.CUTS
CI = {c: i for i, c in enumerate(hla.CATS)}
SKIP = 2


def runset(work, proc, prefix):
    files = []
    for f in sorted((work / proc).glob(f'HL_{prefix}*.files')):
        for line in f.read_text().split():
            key, path = line.split('=', 1)
            if Path(path).is_file():
                files.append((key, path))
    return files


def measure(work, proc, prefix):
    files = runset(work, proc, prefix)
    if not files:
        return None
    m, ev, es, info = hla.combine(files, SKIP, LAM ** -POW[proc])
    return dict(m=m, ev=ev, es=es, err=np.fmax(ev, np.nan_to_num(es)), info=info, files=files)


def block_diff(files, ca, cb, scale):
    """Blockwise (per kept iteration) difference of two categories: value and
    scatter error, channels summed."""
    from collections import defaultdict
    bych = defaultdict(list)
    for key, p in files:
        bych[key].append(p)
    tot = 0.; var = 0.
    for key, paths in bych.items():
        B = []
        for p in paths:
            _, _, _, _, I = hla.job_estimate(hla.read(p), SKIP)
            B.extend(list(I[:, CI[ca]] - I[:, CI[cb]]))
        B = np.array(B)
        tot = tot + B.mean(0)
        var = var + B.var(0, ddof=1) / len(B)
    return tot * scale, np.sqrt(var) * scale


def lhe_H(path, proc):
    pid = 6 if proc == 'top' else 11
    ws, pts = [], []
    with gzip.open(path, 'rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            head = next(f).split()
            nup, w = int(head[0]), float(head[2])
            px = py = 0.
            for _ in range(nup):
                x = next(f).split()
                if int(x[1]) == 1 and abs(int(x[0])) == pid:
                    px += float(x[6]); py += float(x[7])
            tag = 0
            for l2 in f:
                if l2.startswith(b'#aMCatNLO'):
                    tag = int(l2.split()[1])
                if l2.strip() == b'</event>':
                    break
            ws.append(w if tag == 2 else 0.); pts.append(math.hypot(px, py))
    w = np.array(ws); pt = np.array(pts); n = len(w)
    unit = LAM ** POW[proc]
    out = {}
    for c in CUTS:
        y = w * (pt > c) / unit if c > 0 else w / unit
        out[c] = (y.mean(), y.std() / n ** .5)
    return out, n


def mint_closure(paths):
    """Max |I_mine - I_MINT|/|I_MINT| over all iterations (H total, cut 0)."""
    worst, n = 0., 0
    for p in paths:
        its = hla.read(p)
        log = Path(p).with_name('log.txt').read_text()
        mint = [float(x) for x in re.findall(r'^Integral\s*=\s*(\S+)', log, re.M)]
        for it, Im in zip(its, mint):
            N = it['ncalls'] * it['kp']
            I = it['s1'][CI['H'], 2, 4, 0] / N
            # MINT prints 4 significant digits
            worst = max(worst, abs(I - Im) / max(abs(Im), 1e-300)); n += 1
        if len(mint) != len(its):
            worst = float('inf')
    return worst, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--lhe-top', type=Path)
    ap.add_argument('--lhe-dy', type=Path)
    ap.add_argument('--procs', default='top,dy')
    a = ap.parse_args()
    rc = {(r['proc'], int(r['cut_GeV'])): (float(r['sigma_fixed_pb']), float(r['err_pb']))
          for r in csv.DictReader(open(HERE.parent / 'real_control' / 'results_prod.csv'))}
    bk = list(csv.DictReader(open(HERE / 'inputs' / 'bk_ref_limit.csv')))
    lhe_cache = HERE / 'inputs' / 'lhe_d4_H.csv'
    lhe = {}
    if lhe_cache.exists():
        for r in csv.DictReader(open(lhe_cache)):
            lhe[(r['proc'], int(r['cut']))] = (float(r['H']), float(r['err']))
    S, CH, CK, RC = [], [], [], []

    def chk(proc, name, value, expect, ok):
        CK.append(dict(proc=proc, check=name, value=value, expectation=expect, ok='PASS' if ok else 'FAIL'))

    for proc in a.procs.split(','):
        lp = getattr(a, f'lhe_{proc}')
        if lp is not None:
            vals, n = lhe_H(lp, proc)
            for c, (v, e) in vals.items():
                lhe[(proc, c)] = (v, e)
        A = measure(a.work, proc, 'A')
        if A is None:
            continue
        runs = {k: measure(a.work, proc, k) for k in 'BCDE'}
        dmu = None
        if runs['E'] and runs['E']['m'].shape[0] > CI.get('M_muB', 99):
            dmu = block_diff(runs['E']['files'], 'M_muB', 'M', LAM ** -POW[proc])

        def q(R, cat, z=2, ch=4, k=None):
            return R['m'][CI[cat], z, ch, k], R['err'][CI[cat], z, ch, k]

        def add(cut, name, v, e, note=''):
            S.append(dict(proc=proc, cut=cut, quantity=name, value=f'{v:.6g}', err=f'{e:.3g}', note=note))

        for k, cut in enumerate(CUTS):
            r0 = rc.get((proc, cut))
            if r0:
                add(cut, 'R_indep', *r0, 'real_control (stock MG5 MEs, own VEGAS)')
            for cat, note in (('R', 'type 1, all histories'), ('M', '-(13+8+9+10)'),
                              ('MC', 'MC counterterm alone, positive'), ('MG', 'G replacement (FKS terms), positive'),
                              ('H', 'H1 = R - M, all histories')):
                v, e = q(A, cat, k=k)
                if cat == 'MC':
                    v = -v
                add(cut, cat, v, e, note)
            add(cut, 'H1_sup', *q(A, 'H', 0, k=k), 'H1 on the support raw probne > 0 (lambda->0 of probne^lambda)')
            add(cut, 'H1_zero', *q(A, 'H', 1, k=k), 'H1 from histories with raw probne = 0')
            add(cut, 'R_zero', *q(A, 'R', 1, k=k), 'R from histories with raw probne = 0')
            for l in ('1/16', '1/8', '1/4', '1/2', '1'):
                add(cut, f'H_lam{l}', *q(A, f'H_l{l}', k=k), 'integral of probne^lambda (R-M), per lambda^(b+1)')
            if r0:
                Mv, Me = q(A, 'M', k=k)
                add(cut, 'H1_hybrid', r0[0] - Mv, math.hypot(r0[1], Me), 'R_indep - M')
            if runs['B']:
                add(cut, 'H_ind_run', *q(runs['B'], 'H', k=k), 'separate run, HL_PROBNE=ind')
            if runs['C']:
                add(cut, 'H_native_run', *q(runs['C'], 'H', k=k), 'separate run, unmodified probne^(1/16)')
            if runs['D']:
                add(cut, 'M_noG', *q(runs['D'], 'M', k=k), 'G_soft=G_coll=1: pure MC counterterm')
                add(cut, 'H1_noG', *q(runs['D'], 'H', k=k), 'R - M_noG')
                add(cut, 'R_noGrun', *q(runs['D'], 'R', k=k), 'R from the no-G runs')
            if runs['E'] and runs['E']['m'].shape[0] > CI.get('M_muB', 99):
                add(cut, 'M_muB', *q(runs['E'], 'M_muB', k=k), 'M with Born-state mu_F PDFs (frozen-shower scale)')
                add(cut, 'M_Erun', *q(runs['E'], 'M', k=k), 'M of the same runs (native mu_F)')
                add(cut, 'M_muB_minus_M', dmu[0][2, 4, k], dmu[1][2, 4, k], 'correlated blockwise difference')
            if (proc, cut) in lhe:
                add(cut, 'H_LHE_d4', *lhe[(proc, cut)], 'H events of the production level-4 LHE')
            for ich, chn in enumerate(hla.CHS):
                for cat in ('R', 'M', 'H'):
                    v, e = q(A, cat, ch=ich, k=k)
                    CH.append(dict(proc=proc, cut=cut, channel=chn, quantity=cat, value=f'{v:.6g}', err=f'{e:.3g}'))
            # comparison with the ref_limit report (B.K from Pythia, their M = R - H_LHE)
            for r in bk:
                if r['proc'] != proc or int(float(r['cut'])) != cut:
                    continue
                chmap = {'all': 4, 'gg': 0, 'qg': 2, 'qq': None}
                ich = chmap[r['channel']]
                if ich is None:
                    Mv = A['m'][CI['M'], 2, 1, k] + A['m'][CI['M'], 2, 3, k]
                    Me = math.hypot(A['err'][CI['M'], 2, 1, k], A['err'][CI['M'], 2, 3, k])
                    Hv = A['m'][CI['H'], 2, 1, k] + A['m'][CI['H'], 2, 3, k]
                    He = math.hypot(A['err'][CI['H'], 2, 1, k], A['err'][CI['H'], 2, 3, k])
                else:
                    Mv, Me = q(A, 'M', ch=ich, k=k); Hv, He = q(A, 'H', ch=ich, k=k)
                Rr = float(r['R_report']); B = float(r['BK']); Bs = float(r['BK_se'])
                Mold = float(r['M_report'])
                RC.append(dict(proc=proc, cut=cut, channel=r['channel'], config=r['config'], R=f'{Rr:.4f}', BK=f'{B:.4f}', BK_se=f'{Bs:.3g}',
                               M_report=f'{Mold:.4f}', M_direct=f'{Mv:.6g}', M_direct_err=f'{Me:.3g}',
                               H1_direct=f'{Hv:.6g}', H1_direct_err=f'{He:.3g}',
                               old_BKmM_over_R_pct=f'{100*(B-Mold)/Rr:.3f}',
                               new_BKmM_over_R_pct=f'{100*(B-Mv)/Rr:.3f}',
                               new_hybrid_BKmM_over_R_pct=f'{100*(B-(Rr-Hv))/Rr:.3f}',
                               new_err_pct=f'{100*math.hypot(Bs, Me)/Rr:.3f}',
                               new_hybrid_err_pct=f'{100*math.hypot(Bs, He)/Rr:.3f}',
                               limit_over_R_new=f'{(Hv+B)/Rr:.5f}',
                               muB_shift_over_R_pct=f'{100*dmu[0][2,ich,k]/Rr:.3f}' if dmu is not None and ich is not None else '',
                               scale_matched_BKmM_over_R_pct=f'{100*(B-Mv-dmu[0][2,ich,k])/Rr:.3f}' if dmu is not None and ich is not None else '',
                               scale_matched_err_pct=f'{100*math.sqrt(Bs**2+Me**2+dmu[1][2,ich,k]**2)/Rr:.3f}' if dmu is not None and ich is not None else ''))
        # ---- checks
        allpaths = [p for R in [A] + [runs[x] for x in 'BCDE' if runs[x]] for _, p in R['files']]
        worst, n = mint_closure(allpaths)
        chk(proc, 'per-iteration H total equals MINT "Integral =" (4 digits)', f'{worst:.2e} over {n} iterations', '< 6e-4', worst < 6e-4)
        info = {}
        for R in [A] + [runs[x] for x in 'BCDE' if runs[x]]:
            info.update({k: v for k, v in R['info'].items() if k.endswith('hl_iter.dat')})
        nmis = sum(v['nmis'] for v in info.values())
        nother = sum(v['nother'] for v in info.values())
        chk(proc, 'points where sum of probe lines != f(2)', nmis, '0', nmis == 0)
        chk(proc, 'lines of a non-H type seen by the probe', nother, '0 (H-type selection)', nother == 0)
        asx = [v['alphas_pow_nlog'] for v in info.values() if v.get('alphas_pow_nlog')]
        amin = min(x[0] for x in asx); amax = max(x[1] for x in asx)
        pset = {x[2] for x in asx} | {x[3] for x in asx}; nlog = sum(x[4] for x in asx)
        chk(proc, 'alpha_s on every H line (min,max)', f'{amin:.12g},{amax:.12g}', '0.007375 exactly', abs(amin - .007375) < 1e-12 and abs(amax - .007375) < 1e-12)
        chk(proc, 'g_s power on every H line', sorted(pset), str([QCDPOW[proc]]), pset == {QCDPOW[proc]})
        chk(proc, 'H lines with mu_R/mu_F log coefficients', nlog, '0 (so H is exactly proportional to alpha_s^(b+1))', nlog == 0)
        rej = 0
        for p in allpaths:
            for mm in re.findall(r'Rejecting phase-space point: nonfinite weight\s*; count =\s*(\d+)', Path(p).with_name('log.txt').read_text()):
                rej = max(rej, int(mm))
        chk(proc, 'rejected nonfinite points (max count in any job)', rej, 'reported', True)
        for k, cut in enumerate(CUTS):
            if cut < 10 or (proc, cut) not in rc:
                continue
            r0 = rc[(proc, cut)]
            v, e = q(A, 'R', k=k)
            pull = (v - r0[0]) / math.hypot(e, r0[1])
            chk(proc, f'R(MG7 integrand) vs independent R, pT>{cut}', f'{v:.4f}+-{e:.3g} vs {r0[0]:.4f}+-{r0[1]:.3g} (pull {pull:+.2f}, {100*(v/r0[0]-1):+.3f}%)', '|pull|<3', abs(pull) < 3)
            z, ze = q(A, 'H', 1, k=k)
            chk(proc, f'H1 of probne=0 histories, pT>{cut}', f'{z:.3g}+-{ze:.2g}', '|value| < 1e-3 of R', abs(z) < 1e-3 * r0[0])
            for tag, cat, z_, lab in (('B', 'H', 2, 'ind run H vs H1_sup'), ('C', 'H', 2, 'native run H vs H_lam1/16')):
                if runs[tag]:
                    v1, e1 = q(runs[tag], cat, z_, k=k)
                    v2, e2 = q(A, 'H', 0, k=k) if tag == 'B' else q(A, 'H_l1/16', k=k)
                    pull = (v1 - v2) / math.hypot(e1, e2)
                    chk(proc, f'{lab}, pT>{cut}', f'{v1:.4f}+-{e1:.3g} vs {v2:.4f}+-{e2:.3g} (pull {pull:+.2f})', '|pull|<3', abs(pull) < 3)
            if (proc, cut) in lhe:
                v1, e1 = lhe[(proc, cut)]; v2, e2 = q(A, 'H_l1/16', k=k)
                pull = (v1 - v2) / math.hypot(e1, e2)
                chk(proc, f'LHE H(level 4) vs integrand H_lam1/16, pT>{cut}', f'{v1:.3f}+-{e1:.3g} vs {v2:.3f}+-{e2:.3g} (pull {pull:+.2f})', '|pull|<3', abs(pull) < 3)
            ev = A['ev'][CI['H'], 2, 4, k]; es = A['es'][CI['H'], 2, 4, k]
            chk(proc, f'block scatter / within-iteration error for H1, pT>{cut}', f'{es/ev:.3f}', '<1.6 (quoted error = max of both)', es / ev < 1.6)
            chsum = sum(A['m'][CI['H'], 2, i, k] for i in range(4))
            chk(proc, f'sum over flavour channels = all (H1), pT>{cut}', f'{chsum - A["m"][CI["H"], 2, 4, k]:.2e}', '0', abs(chsum - A['m'][CI['H'], 2, 4, k]) < 1e-9 * max(1, abs(chsum)))
        nblocks = {k: v['n_blocks'] for k, v in A['info'].items() if 'n_blocks' in v}
        chk(proc, 'blocks per channel (A runs)', json.dumps(nblocks), 'kept iterations x seeds', True)
    if lhe:
        with open(lhe_cache, 'w') as f:
            f.write('proc,cut,H,err\n')
            for (p, c), (v, e) in sorted(lhe.items()):
                f.write(f'{p},{c},{v:.6g},{e:.4g}\n')
    for name, rows in (('summary.csv', S), ('channels.csv', CH), ('checks.csv', CK), ('report_compare.csv', RC)):
        if rows:
            with open(HERE / name, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader(); w.writerows(rows)
    bad = [c for c in CK if c['ok'] == 'FAIL']
    print(f'{len(S)} summary rows, {len(CK)} checks, {len(bad)} FAIL')
    for c in bad:
        print('FAIL', c)


if __name__ == '__main__':
    main()
