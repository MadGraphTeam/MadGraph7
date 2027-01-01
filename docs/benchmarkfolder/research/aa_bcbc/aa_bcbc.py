#!/usr/bin/env python3
"""a a > Bc+ B*c- [virt=QCD] against the analytic amplitudes of arXiv:2005.07317.

    aa_bcbc.py --work WORKDIR [--json data/aa_bcbc.json]

m_b = 4.8, m_c = 1.5 GeV, mu_R = sqrt(s), three light flavours (b and c decoupled), t excluded.
A point is (rm, rz) = (M/E, k_z/E), with M = m_b + m_c and E = sqrt(s)/2; the B_c is in the y-z plane.
Every point is evaluated in double precision with the stability test (CTModeRun -1), boosted
(tools/onia_loop_check.py, DECAY_BOOST), at 2 mu_R, and in forced quadruple precision (CTModeRun 4).

REFERENCE holds numbers of the onia_fks session (2027-01-01): V/B per alpha_s from the ancillary amplitudes
of the paper (n_f = 5, MS-bar), evaluated with OneLOop 3.6 in quadruple precision, and its own MadLoop
results. The paper's files are not part of this repository.
V/B = 2 Re(M1 M0*)/|M0|^2, and for alpha_s^2 in the Born,
  V/B(n_f = 5) = V/B(n_f = 3) - (1/3) (alpha_s/pi) [ln mu^2/m_b^2 + ln mu^2/m_c^2].
"""
import argparse
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc  # noqa: E402
import onia_loop_validate as olv  # noqa: E402

MB, MC = 4.8, 1.5
MODEL = 'loop_sm_onia-c_mass'
PROCESS = 'a a > Bc+(1|1S01) B*c-(1|3S11) / t t~ QED=2 QCD=2 [virt=QCD]'
# rm, rz, finite/(Born alpha_s/2pi) of onia_fks, V/B per alpha_s of the paper (n_f = 5)
REFERENCE = [
    (0.4, 0.3, 13.303711756290122, 1.0720443012082366),
    (0.4, 0.0, 69.24037594065675, 9.974640906291661),
    (0.4, 0.7, 18.140209565450256, 1.8417968348091),
    (0.7, 0.2, 11.283758183355681, 0.9880670222947738),
    (0.2, 0.5, 15.804940257808095, 1.175946380829014),
    (0.6, -0.5, 13.500682531374803, 1.275477910276446),
]
BETA0 = 11. - 2. / 3. * 3


def momenta(rm, rz):
    m = MB + MC
    e = m / rm
    kz = rz * e
    ky = math.sqrt(e * e - m * m - kz * kz)
    return 2. * e, [[e, 0., 0., e], [e, 0., 0., -e], [e, 0., ky, kz], [e, 0., -ky, -kz]]


def to_nf5(finite_norm, mu):
    """V/B per alpha_s with five flavours from finite/(Born alpha_s/2pi) with three."""
    return finite_norm / (2. * math.pi) - (math.log(mu**2 / MB**2) + math.log(mu**2 / MC**2)) / (3. * math.pi)


def tirust_revision():
    path = os.path.join(REPO, 'HEPTools', 'tirust', 'Cargo.toml')
    found = re.search(r'rev = "([0-9a-f]+)"', open(path).read()) if os.path.isfile(path) else None
    return found.group(1) if found else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', required=True, help='where the MadGraph output goes')
    parser.add_argument('--json')
    args = parser.parse_args()
    out = olc.output_process(MODEL, PROCESS, os.path.join(os.path.abspath(args.work), 'aa_bcbc'))
    pdir = olc.subprocess_dir(out)
    olc.set_masses(out, {5: MB, 4: MC})
    olc.build_driver(pdir)
    masses = olc.driver_masses(pdir)
    assert all(abs(a - b) < 1e-12 for a, b in zip(masses, [0., 0., MB + MC, MB + MC])), masses
    keep = ('born', 'finite_norm', 'single_norm', 'double_norm', 'accuracy', 'ret_code')
    cases = [(rm, rz, fks, paper) + momenta(rm, rz) for rm, rz, fks, paper in REFERENCE]

    def evaluate(job):
        p, mu = job
        result = olc.run_points(pdir, [p], mu=mu)[0]
        return {x: result[x] for x in keep}

    def run(mode, jobs):
        """One process per evaluation, four at a time; the first one alone (it writes the filter files)."""
        olc.set_reduction(out, ['9'], {'CTModeRun': mode})
        first = evaluate(jobs[0])
        with ThreadPoolExecutor(4) as pool:
            return [first] + list(pool.map(evaluate, jobs[1:]))

    dp = run('-1', [(p, rs) for _, _, _, _, rs, p in cases]
             + [([olc.boost_vector(v, olc.DECAY_BOOST) for v in p], rs) for _, _, _, _, rs, p in cases]
             + [(p, 2. * rs) for _, _, _, _, rs, p in cases])
    qp = run('4', [(p, rs) for _, _, _, _, rs, p in cases])
    n = len(cases)
    rows = [dict(rm=rm, rz=rz, sqrts=rs, momenta=p, mu=rs, dp=dp[k], boosted=dp[n + k], twice_mu=dp[2 * n + k],
                 qp=qp[k], onia_fks_finite_norm=fks, paper_nf5=paper, nf5=to_nf5(dp[k]['finite_norm'], rs))
            for k, (rm, rz, fks, paper, rs, p) in enumerate(cases)]
    olc.set_reduction(out, ['9'], {'CTModeRun': '-1'})
    for r in rows:
        f = r['dp']['finite_norm']
        r['rel_paper'] = r['nf5'] / r['paper_nf5'] - 1.
        r['rel_onia_fks'] = f / r['onia_fks_finite_norm'] - 1.
        r['rel_boost'] = r['boosted']['finite_norm'] / f - 1.
        r['rel_mu'] = (r['twice_mu']['finite_norm'] - f) / (BETA0 * math.log(4.)) - 1.
        r['rel_qp'] = r['qp']['finite_norm'] / f - 1.
        print('%4.1f %5.1f  %19.15f  %20.16f  paper %8.1e  onia_fks %8.1e  boost %8.1e  mu %8.1e  poles %7.1e %7.1e'
              '  dp %d  qp %d %8.1e' % (r['rm'], r['rz'], f, r['nf5'], r['rel_paper'], r['rel_onia_fks'],
                                        r['rel_boost'], r['rel_mu'], r['dp']['single_norm'], r['dp']['double_norm'],
                                        r['dp']['ret_code'], r['qp']['ret_code'], r['rel_qp']))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w') as f:
            json.dump(dict(model=MODEL, process=PROCESS, mb=MB, mc=MC, revision=olv.git_revision(),
                           tirust=tirust_revision(),
                           rows=rows), f, indent=1)
            f.write('\n')


if __name__ == '__main__':
    main()
