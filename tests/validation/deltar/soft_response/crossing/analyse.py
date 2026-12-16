#!/usr/bin/env python3
"""Analyse the private S/H crossing replay written by crossing.py.

  python3 -I analyse.py WORK [--out DIR]

Reads WORK/export/SubProcesses/P0_*/XC_*/{xcross,xgate}.dat and writes
DIR (default WORK/out): categories.csv (one row per check), missing.csv
(each S line without an owner-H line and vice versa) and summary.txt.

S(a) is the outer S map of sector a, H(a) the inner KL history
MC_HIST_OWN(a), i.e. sector a again through the inverse map, at the same
shared real point (epoch, fold).
"""
import argparse
import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import SPECIES, code_inputs, lboost, rap, reference  # noqa: E402

GATE_C = ('z', 'damp', 'max0', 'mdip2', 'mdipg2', 'cap', 'qmc', 'e0sq', 'start', 'smin', 'smax')
TOL = 1e-9


def owners(pdir):
    t = (pdir/'mc_histories.inc').read_text()
    return {int(a): int(o) for a, f, l, o in re.findall(
        r'MC_HIST_FIRST\((\d+)\),MC_HIST_LAST\(\d+\),MC_HIST_OWN\(\d+\)\s*/(\d+),(\d+),(\d+)/', t)}


def parse_f(path):
    for line in open(path):
        a, b = line[2:].split(' R ')
        iv = [int(x) for x in a.split()]
        rv = np.array([float(x) for x in b.split()])
        nb = iv[15]
        d = dict(nat=iv[0], epoch=iv[3], hist=iv[4], nfks=iv[5], iem=iv[6], jsis=iv[7],
                 pdg=iv[8], n12=iv[10], n13=iv[11], flow=iv[12], fold=iv[13], nb=nb,
                 idup=iv[16:20], lead=iv[20:20+nb],
                 icol=np.array(iv[20+nb:20+9*nb]).reshape(nb, 4, 2))
        k = 0
        for name, n in [('f', 1), ('ratio', 1), ('sq', 1), ('kt', 1), ('elcf', 1), ('den', 1),
                        ('s12', 1), ('s13', 1), ('xbk', 2), ('xcnt', 2), ('p', 20),
                        ('born', 16), ('fl', nb)]:
            d[name] = rv[k] if n == 1 else rv[k:k+n]
            k += n
        d['p'], d['born'] = d['p'].reshape(5, 4), d['born'].reshape(4, 4)
        d['kind'] = 'S' if d['nat'] == 0 else 'H'
        yield d


def parse_g(path):
    for line in open(path):
        a, b = line[2:].split(' R ')
        iv = [int(x) for x in a.split()]
        rv = [float(x) for x in b.split()]
        d = dict(zip('nat sonly honly epoch hist nfks ifks jsis fold imode exit nconn n12 n13 flow'
                     .split(), iv[:15]))
        d.update(zip('sevs sevh fmcs fmch probne xi y s12 s13 hard'.split(), rv[:10]))
        d['conn'] = []
        for k in range(d['nconn']):
            c = dict(zip(('partner', 'inzone', 'why'), iv[15+6*k:18+6*k]))
            c.update(zip(GATE_C, rv[10+11*k:21+11*k]))
            d['conn'].append(c)
        d['kind'] = 'S' if d['nat'] == 0 else 'H'
        yield d


def relmom(a, b):
    return float(np.max(np.abs(a-b))/max(np.max(np.abs(a[..., 0])), 1e-300))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    sub = a.work.resolve()/'export'/'SubProcesses'
    out = a.out or a.work/'out'
    out.mkdir(parents=True, exist_ok=True)
    cut = float(re.search(r'parameter :: cutoff=([0-9.]+)d0', (sub/'fks_singular.f').read_text())[1])

    mx = collections.defaultdict(float)     # maximum deviations
    cnt = collections.Counter()
    wsum = collections.defaultdict(float)   # |raw line| sums for relevance
    missing = []
    for job in sorted(sub.glob('P0_*/XC_*')):
        pdir = job.parent.name
        if pdir not in SPECIES:
            sys.exit(f'unsupported process {pdir}')
        own = owners(job.parent)
        # ---- multiplier: independent reference and S/H pairs ------------------
        fcalls = collections.defaultdict(list)
        emitted = {}                         # sector -> PDG of i_fks
        for d in parse_f(job/'xcross.dat'):
            fcalls[(d['epoch'], d['fold'])].append(d)
            emitted[d['nfks']] = d['pdg']
            if d['pdg'] != 21:
                cnt['quark', d['kind']] += 1
                mx['quark F-1'] = max(mx['quark F-1'], abs(d['f']-1))
                continue
            r = reference(d, pdir, cut)
            sq, kg, bj = code_inputs(d)
            L = np.array(d['lead'], bool) & (d['fl'] > 0)
            k = d['kind']
            cnt['ref', k] += 1
            for name, v in [('F', abs(d['f']-r['F'])), ('born', relmom(bj, r['born'])),
                            ('dir', float(np.max(np.abs(kg[1:]/np.linalg.norm(kg[1:])-r['dirn'])))),
                            ('MB', abs(sq/r['sq']-1)), ('kT', abs(d['kt']/r['kt']-1)),
                            ('flow', float(np.max(np.abs(d['fl'][L]/d['fl'][L].sum()
                                                         - r['flows'][L]/r['flows'][L].sum())))),
                            ('species', float(list(d['idup']) != r['pid']))]:
                mx['ref '+name, k] = max(mx['ref '+name, k], v)
            w = abs(d['s12'] if k == 'S' else d['s13'])
            wsum['all', k] += w
            wsum['corr', k] += w*(1-d['f'])
            cnt['F<1', k] += d['f'] < 1
        for key, ds in fcalls.items():
            H = {d['hist']: d for d in ds if d['kind'] == 'H' and d['pdg'] == 21}
            for s in (d for d in ds if d['kind'] == 'S' and d['pdg'] == 21):
                h = H.get(own[s['nfks']])
                if h is None:
                    continue
                cnt['pairs'] += 1
                _, kgs, bjs = code_inputs(s)
                _, kgh, bjh = code_inputs(h)
                for name, v in [('F', abs(s['f']-h['f'])), ('born', relmom(bjs, bjh)),
                                ('dir', float(np.max(np.abs(kgs[1:]/np.linalg.norm(kgs[1:])
                                                            - kgh[1:]/np.linalg.norm(kgh[1:]))))),
                                ('flow', float(np.max(np.abs(s['fl']/s['fl'].sum()-h['fl']/h['fl'].sum())))),
                                ('labels', float(list(s['idup']) != list(h['idup'])
                                                 or not np.array_equal(s['icol'], h['icol'])))]:
                    mx['pair '+name] = max(mx['pair '+name], v)
        fmap = {(d['epoch'], d['fold'], d['kind'], d['nfks'] if d['kind'] == 'S' else d['hist']): d
                for ds in fcalls.values() for d in ds}
        # ---- the native support gate at the same points -----------------------
        gates = collections.defaultdict(list)
        for d in parse_g(job/'xgate.dat'):
            gates[(d['epoch'], d['fold'])].append(d)
        for (ep, fo), ds in gates.items():
            H = {d['hist']: d for d in ds if d['kind'] == 'H'}
            caps = collections.defaultdict(set)
            for d in ds:
                for c in d['conn']:
                    caps[(d['nfks'], c['partner'])].add(c['cap'])
                    # start scale of the colour dipole = min(drawn scale, dipole ceiling)
                    if d['jsis'] > 2 and c['mdip2'] > 0:
                        mx['start rule'] = max(mx['start rule'],
                                               abs(c['start']-min(d['hard'], c['mdip2']))/c['start'])
            for v in caps.values():
                mx['cap determinism'] = max(mx['cap determinism'], (max(v)-min(v))/max(v))
            for s in (d for d in ds if d['kind'] == 'S'):
                h = H.get(own[s['nfks']])
                if h is None or s['exit'] or h['exit']:
                    cnt['gate unpaired' if h is None else 'gate early exit'] += 1
                    continue
                if emitted.get(s['nfks']) != 21:
                    continue        # quark emission (F = 1) or never emitted
                same = s['flow'] == h['flow']
                ls, lh = s['n12'] > 0, h['n13'] > 0
                cnt['gate', pdir, s['jsis'] > 2, same, ls, lh] += 1
                if same:
                    cnt['same-flow pairs'] += 1
                    cnt['same-flow draw differs'] += abs(s['hard']-h['hard']) > TOL*s['hard']
                    cnt['same-flow support differs'] += ls != lh
                    for cs, ch in zip(s['conn'], h['conn']):
                        mx['same-flow cap'] = max(mx['same-flow cap'], abs(cs['cap']/ch['cap']-1))
                    if ls and lh:
                        ks = s['s12']/(s['fmcs']*s['probne'])
                        kh = -h['s13']/(h['fmch']*h['probne'])
                        mx['same-flow kernel'] = max(mx['same-flow kernel'], abs(ks/kh-1))
                        cnt['same-flow kernel >1e-10'] += abs(ks/kh-1) > 1e-10
                        cnt['same-flow probne differs'] += abs(s['probne']-h['probne']) > TOL
                        cnt['same-flow kernel pairs'] += 1
                if ls == lh:
                    continue
                have, miss = (s, h) if ls else (h, s)
                f = fmap[(ep, fo, have['kind'], have['nfks'] if have['kind'] == 'S' else have['hist'])]
                cp, cm = have['conn'][0], miss['conn'][0]
                flow_partner = (not same and len(have['conn']) == len(miss['conn']) == 1
                                and cp['partner'] != cm['partner'] and cm['why'] == 3 and cp['why'] == 0
                                and cm['cap'] < cm['qmc'] <= cp['cap'])
                cnt['missing', miss['kind'], flow_partner] += 1
                wsum['miss', have['kind']] += abs(have['s12'] if have['kind'] == 'S' else have['s13'])
                wsum['miss corr', have['kind']] += abs(have['s12'] if have['kind'] == 'S' else have['s13'])*(1-f['f'])
                missing.append(dict(
                    process=pdir, job=job.name, epoch=ep, fold=fo, sector=s['nfks'], j_fks=s['jsis'],
                    missing_in=miss['kind'], flow_S=s['flow'], flow_H=h['flow'],
                    partner_present=cp['partner'], partner_missing=cm['partner'],
                    qMC=f"{cp['qmc']:.4f}", cap_present=f"{cp['cap']:.4f}", cap_missing=f"{cm['cap']:.4f}",
                    shower_max=f"{cp['max0']:.4f}", mdip_half_present=f"{cp['mdip2']:.4f}",
                    mdip_half_missing=f"{cm['mdip2']:.4f}", why_missing=cm['why'],
                    start_S=f"{s['hard']:.4f}", start_H=f"{h['hard']:.4f}",
                    F_present=f"{f['f']:.6f}", explained_by_flow_partner=int(flow_partner)))

    rows = []

    def row(category, n, quantity, value, criterion, ok, note=''):
        rows.append(dict(category=category, n=n, quantity=quantity, value=value,
                         criterion=criterion, status='pass' if ok else 'FAIL', note=note))
    tol_f = 1e-10
    for k in 'SH':
        row(f'multiplier_vs_reference_{k}', cnt['ref', k], 'max |F - F_ref|', f"{mx['ref F', k]:.2e}",
            f'< {tol_f:g}', mx['ref F', k] < tol_f,
            f"F<1 in {cnt['F<1', k]}; every history b in H")
        dev = max(mx['ref born', k], mx['ref dir', k], mx['ref MB', k], mx['ref kT', k], mx['ref flow', k])
        row(f'map_reference_{k}', cnt['ref', k], 'max dev Born/dir/M_B/kT/flow',
            f'{dev:.2e}', '< 1e-9 and same species', dev < 1e-9 and mx['ref species', k] == 0,
            f"Born {mx['ref born', k]:.1e} dir {mx['ref dir', k]:.1e} flow {mx['ref flow', k]:.1e}")
    pdev = max(mx['pair born'], mx['pair dir'], mx['pair flow'])
    row('pairs_S_vs_ownerH', cnt['pairs'], 'max |F_S - F_H|', f"{mx['pair F']:.2e}", f'< {tol_f:g}',
        mx['pair F'] < tol_f and pdev < 1e-9 and mx['pair labels'] == 0,
        f'inputs max dev {pdev:.1e}; idup, ICOLUP identical')
    row('quark_emission', cnt['quark', 'S']+cnt['quark', 'H'], 'max |F - 1|', f"{mx['quark F-1']:.1e}",
        '= 0', mx['quark F-1'] == 0)
    nm = {k: sum(v for kk, v in cnt.items() if kk[:2] == ('missing', k)) for k in 'SH'}
    for k, other in (('H', 'S'), ('S', 'H')):
        good = cnt['missing', k, True]
        row(f'only_{other}_line', nm[k], 'explained by flow-dependent partner cap', good,
            f'= {nm[k]}', good == nm[k],
            f"|raw line| share {wsum['miss', other]/wsum['all', other]:.1e}, "
            f"share of sum|w|(1-F) {wsum['miss corr', other]/wsum['corr', other]:.1e}")
    row('same_flow_support', cnt['same-flow pairs'], 'S/H support disagreements',
        cnt['same-flow support differs'], '= 0', cnt['same-flow support differs'] == 0,
        f"start-scale draw differs in {cnt['same-flow draw differs']}; max rel cap diff {mx['same-flow cap']:.1e}")
    row('cap_determinism', '', 'max rel spread of cap per (point, sector, partner)',
        f"{mx['cap determinism']:.1e}", '< 1e-9', mx['cap determinism'] < 1e-9,
        'cap = min(shower max, mdip/2, mdip_g/2) for FSR; no random input')
    row('start_scale_rule', '', 'max rel |start - min(drawn, mdip/2)| (FSR)', f"{mx['start rule']:.1e}",
        '< 1e-9', mx['start rule'] < 1e-9, 'drawn start scale enters P(no emission), not support')
    row('same_flow_kernel', cnt['same-flow kernel pairs'], 'max |K_S/K_H - 1|, K = line/(f_MC P)',
        f"{mx['same-flow kernel']:.1e}", '< 1e-7', mx['same-flow kernel'] < 1e-7,
        f"{cnt['same-flow kernel >1e-10']} above 1e-10; P(no emission) differs in "
        f"{cnt['same-flow probne differs']} (own start-scale draw)")
    with open(out/'categories.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    if missing:
        with open(out/'missing.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(missing[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(missing)
    lines = [f'angular cutoff {cut}']
    lines += [f"{r['status']:4} {r['category']:28} n={r['n']!s:7} {r['quantity']}: {r['value']}  {r['note']}"
              for r in rows]
    lines.append('\n# native support pairs: (process, FSR, same flow, S line, H line) count')
    lines += [f'{k[1:]} {v}' for k, v in sorted(cnt.items(), key=str) if k[0] == 'gate']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return 0 if all(r['status'] == 'pass' for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
