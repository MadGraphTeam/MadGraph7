"""The points of the MG5 2.5.5 comparison (research/mg255_swave) on a given
TIRust, in double precision with MadLoop's stability checks and in forced
quadruple precision (rebuilt 2026-12-09 from the records of
docs/benchmarkfolder/data/raw/v16all and pin6ba/campaign; the helper of that
name was in a deleted scratchpad).

    mg255_v16.py LIB WORK CASE SETUP [--label L] [--modes -1,4] [--npoints N]
    mg255_v16.py --points-only WORK

The points are those of research/mg255_swave/compare.py: the reference's
PS*.input (deduplicated; for gg_jpsig those of gg_etacg) and three random
points at each of three energies (seed 20261121), rebuilt here with
compare.ref_points/random_points and checked against the tags and sqrt(s)
of research/mg255_swave/data/cmp_<case>.json, which also gives the 2.5.5
reference (calcoption 3, 'ref'['3']) and the committed MadLoop record ('ml'; at
the time of this run the pin 6ba4b53, git e88930756f; since then these e4f03f1
results). The references are not re-evaluated (their V0 builds were
in the deleted scratchpad and do not depend on TIRust). mu_R = 11 GeV,
MLReductionLib 9, MLStabThres 1.0d-3, ImprovePSPoint 2, as ml_side.py.

SETUP
  excl  b and t excluded from the loops (ml_side.CASES, the setup of
        Tables 3 and 4): WORK/mg255excl_<case>.json ({process, tirust,
        rows: [{tag, sqrts, dp, qp}]}, the format of v16all) and
        WORK/results/cmp_v16_<case>.json (the format of
        pin6ba/campaign/results: tag, sqrts, ml = dp, qp, old_ml = the
        committed 6ba4b53 record, ref)
  1e4   b and t at 1e4 GeV (ml_side.CASES_1E4, the setup before
        2026-11-27): WORK/mg255_<case>.json ([{tag, sqrts, dp, ref, qp}],
        the format of v16all); for gg_etabg also WORK/etab_ps_mt.json (the
        PS.input point with m_t = 1e4 and 1e5 GeV in CTModeRun 4, with
        ImprovePSPoint -1, and in CTModeRun 5, 1 and 2, as v16all)

--points-only writes WORK/swj/pts_<case>.json (constituent momenta, the
input of pol_jpsi.py through ML_SIDE_SP=WORK, see limrun.py) for every case
and checks them against the records.
"""
import argparse
import json
import math
import os
import sys
import time

R = '/shared/external/madloop_onia/madgraph7_madloop_onia'
MG = os.path.join(R, 'docs', 'benchmarkfolder', 'research', 'mg255_swave')
sys.path.insert(0, os.path.join(R, 'tools'))
sys.path.insert(0, MG)
import onia_loop_check as olc  # noqa: E402
import ml_side  # noqa: E402
import compare  # noqa: E402

MU = 11.0
TIMEOUT = 6 * 3600
ETAB_REF = -468.446486757  # 2.5.5 V0_gg_bbxg at PS.input, direct (v16all/etab_ps_mt.json)


def sqrts(rows):
    s = (rows[0][0] + rows[1][0]) ** 2 - sum((rows[0][j] + rows[1][j]) ** 2 for j in (1, 2, 3))
    return math.sqrt(s)


def points(case):
    src, _, mq, _, _, _, energies = compare.CASES[case]
    pts = compare.ref_points(compare.POINTS_FROM.get(case, src)) + compare.random_points(mq, energies)
    rec = json.load(open(os.path.join(MG, 'data', 'cmp_%s.json' % case)))
    if [t for t, _ in pts] != [r['tag'] for r in rec]:
        raise RuntimeError('%s: points %s differ from the record %s' % (
            case, [t for t, _ in pts], [r['tag'] for r in rec]))
    for (tag, rows), r in zip(pts, rec):
        if abs(sqrts(rows) - r['sqrts']) > 1e-9 * r['sqrts']:
            raise RuntimeError('%s %s: sqrt(s) %r, record %r' % (case, tag, sqrts(rows), r['sqrts']))
    return pts, rec


def conv(r):
    return dict(born=r['born'], fin=r['finite_norm'], c1=r['single_norm'], c2=r['double_norm'],
                code=r['ret_code'], accuracy=r['accuracy'], time=r['time'])


def run(outdir, pdir, phys, mode, improve='2'):
    olc.set_reduction(outdir, ['9'], extra={'CTModeRun': mode, 'MLStabThres': '1.0d-3',
                                            'ImprovePSPoint': improve})
    t0 = time.time()
    res = olc.run_points(pdir, phys, MU, timeout=TIMEOUT)
    print('  CTModeRun %s ImprovePSPoint %s: %d points, %.0f s, codes %s' % (
        mode, improve, len(res), time.time() - t0, sorted(set(r['ret_code'] for r in res))), flush=True)
    return res


def main():
    if sys.argv[1:2] == ['--points-only']:
        work = os.path.abspath(sys.argv[2])
        os.makedirs(os.path.join(work, 'swj'), exist_ok=True)
        for case in sorted(ml_side.CASES):
            pts, rec = points(case)
            json.dump([r for _, r in pts], open(os.path.join(work, 'swj', 'pts_%s.json' % case), 'w'))
            print('%-10s %2d points, tags and sqrt(s) = record' % (case, len(pts)))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('lib')
    ap.add_argument('work')
    ap.add_argument('case', choices=sorted(ml_side.CASES))
    ap.add_argument('setup', choices=('excl', '1e4'))
    ap.add_argument('--label', default='')
    ap.add_argument('--modes', default='-1,4')
    ap.add_argument('--npoints', type=int, default=0, help='first N points only (smoke test)')
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(os.path.join(work, 'swj'), exist_ok=True)
    case, setup = a.case, a.setup
    pts, rec = points(case)
    if a.npoints:
        pts, rec = pts[:a.npoints], rec[:a.npoints]
    phys = [[p[0], p[1], [x + y for x, y in zip(p[2], p[3])], p[4]] for _, p in pts]
    model, process, masses = (ml_side.CASES if setup == 'excl' else ml_side.CASES_1E4)[case]
    print('%s %s: %s (%s), masses %s, TIRust %s' % (case, setup, process, model, masses, a.lib), flush=True)
    outdir = olc.output_process(model, process, os.path.join(work, 'mg255', setup, case),
                                extra=['set tirust %s --no_save' % a.lib], regenerate=True)
    pdir = olc.subprocess_dir(outdir)
    if masses:
        olc.set_masses(outdir, masses)
    olc.build_driver(pdir)
    modes = a.modes.split(',')
    res = dict((m, run(outdir, pdir, phys, m)) for m in modes)
    dp, qp = res.get('-1'), res.get('4')
    rows = []
    for i, ((tag, rows_), r) in enumerate(zip(pts, rec)):
        e = dict(tag=tag, sqrts=r['sqrts'])
        if dp:
            e['dp'] = conv(dp[i])
        if qp:
            e['qp'] = conv(qp[i])
        rows.append(e)
    suffix = '' if not a.npoints else '_smoke'
    if setup == 'excl':
        json.dump(dict(process=process, tirust=a.label, rows=rows),
                  open(os.path.join(work, 'mg255excl_%s%s.json' % (case, suffix)), 'w'), indent=1)
        os.makedirs(os.path.join(work, 'results'), exist_ok=True)
        cmp_rows = []
        for e, r in zip(rows, rec):
            c = dict(tag=e['tag'], sqrts=e['sqrts'])
            if 'dp' in e:
                c['ml'] = e['dp']
            if 'qp' in e:
                c['qp'] = e['qp']
            c['old_ml'] = r['ml']
            c['ref'] = r['ref']['3']
            cmp_rows.append(c)
        json.dump(cmp_rows, open(os.path.join(work, 'results', 'cmp_v16_%s%s.json' % (case, suffix)), 'w'),
                  indent=1)
    else:
        for e, r in zip(rows, rec):
            e['ref'] = r['ref']['3']
        json.dump(rows, open(os.path.join(work, 'mg255_%s%s.json' % (case, suffix)), 'w'), indent=1)
    # summary against the 2.5.5 reference and the committed 6ba4b53 record
    for e, r in zip(rows, rec):
        ref = r['ref']['3']
        line = '%-10s %8.4f' % (e['tag'], e['sqrts'])
        for k in ('dp', 'qp'):
            if k in e:
                line += ' | %s %3d fin %.15g (ref %.1e)' % (k, e[k]['code'], e[k]['fin'],
                                                          abs(e[k]['fin'] - ref['fin']) / abs(ref['fin']))
        if 'dp' in e and setup == 'excl':
            line += ' | 6ba4b53 %3d moved %.1e' % (r['ml']['code'], abs(e['dp']['fin'] - r['ml']['fin'])
                                                    / abs(r['ml']['fin']))
        print(line, flush=True)
    if setup == '1e4' and case == 'gg_etabg' and not a.npoints:
        # PS.input (p_T 0.9 MeV): the M^2-enhanced counterterm rounding of the 1e4 GeV t
        k = [t for t, _ in pts].index('PS.input')
        p = [phys[k]]
        runs = {}
        for mt, mode, improve, name in ((1e4, '4', '2', 'mt1e4 mode4'), (1e5, '4', '2', 'mt1e5 mode4'),
                                        (1e4, '4', '-1', 'mt1e4 mode4 noimprove'),
                                        (1e4, '5', '2', 'mt1e4 mode5'), (1e4, '1', '2', 'mt1e4 mode1'),
                                        (1e4, '2', '2', 'mt1e4 mode2')):
            olc.set_masses(outdir, {6: mt})
            runs[name] = run(outdir, pdir, p, mode, improve)[0]
        olc.set_masses(outdir, {6: 1e4})
        json.dump(dict(note='g g > etab(1|1S01) g [virt=QCD] (b 4.75, t 1e4 GeV in the loops) at PS.input of '
                            'the 2.5.5 V0_gg_bbxg folder (sqrt(s) = 11.1552 GeV, a 1.5 GeV gluon with p_T = '
                            '0.9 MeV), in CTModeRun 4 (also with m_t = 1e5 GeV and with ImprovePSPoint -1), '
                            '5, 1 and 2; the 2.5.5 reference is -468.446486757 (direct; its grid '
                            '-468.446486758). TIRust %s.' % a.label,
                       reference=ETAB_REF, runs=runs),
                  open(os.path.join(work, 'etab_ps_mt.json'), 'w'), indent=1)
        for name, r in runs.items():
            print('etab PS.input %-22s code %3d fin %.12f (ref %.1e)' % (
                name, r['ret_code'], r['finite_norm'], abs(r['finite_norm'] - ETAB_REF) / abs(ETAB_REF)))
    olc.set_reduction(outdir, ['9'], extra={'CTModeRun': '-1', 'MLStabThres': '1.0d-3',
                                            'ImprovePSPoint': '2'})
    print('done %s %s' % (case, setup), flush=True)


if __name__ == '__main__':
    main()
