"""g g > Jpsi Upsilon [sqrvirt=QCD] against HELAC-Onia's loop-induced
pp_psiY_SPS (the colour-singlet one-loop amplitude, analytic helicity
coefficients with LoopTools integrals; README.md).

    python3 -I helac_psiY.py helac CHECK POINTS.json        HELAC-Onia at the points
    python3 -I helac_psiY.py madloop OUTDIR POINTS.json OUT.json

`helac`: CHECK is the check program of addon/pp_psiY_SPS/src (makefile_check)
with the change of README.md (it reads its gluon mass squared mg2psiY from
mg2.input). Each point is evaluated with mg2 = 1e-10 (HELAC-Onia's default)
and mg2 = 0 (a massless gluon: LoopTools' exact massless integrals), in a
directory of its own (the program reads PS.input). POINTS.json maps names to
{'momenta': [[E, px, py, pz] x 4]} (g g Jpsi Upsilon, M = 2 m_c and 2 m_b);
the results are added to it.

`madloop`: OUTDIR is a MadLoop standalone output of
'g g > Jpsi(1|3S11) Upsilon(1|3S11) QED=0 / t t~ [sqrvirt=QCD]'
(loop_sm_onia-c_mass) with its driver (tools/onia_loop_check.py). Its cards
get HELAC-Onia's inputs: m_c = 1.548, m_b = 4.73015, the LDMEs
2 Nc (2J+1) |R(0)|^2/(4 pi) of |R_Jpsi(0)|^2 = 1.01 GeV^3 and |R_Y(0)|^2 =
9 GeV^3; |M|^2 is rescaled from MadLoop's alpha_s to HELAC-Onia's 0.2 (the
amplitude is O(g_s^6)). Both average over the initial helicities and colours.
"""
import json, math, os, re, subprocess, sys
REPO = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc

MC, MB, RJ2, RU2, ALPHAS_HELAC = 1.548, 4.73015, 1.01, 9.0, 0.2


def helac(check, path):
    pts = json.load(open(path))
    base = os.path.join(os.path.dirname(os.path.abspath(path)), 'helac_points')
    for name, r in pts.items():
        d = os.path.join(base, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'PS.input'), 'w') as f:
            f.writelines('%.17e %.17e %.17e %.17e\n' % tuple(v) for v in r['momenta'])
        for key, mg2 in (('helac_mg1e10', '1d-10'), ('helac_mg0', '0d0')):
            with open(os.path.join(d, 'mg2.input'), 'w') as f:
                f.write(mg2 + '\n')
            out = subprocess.run([os.path.abspath(check)], cwd=d, capture_output=True,
                                 text=True, timeout=600).stdout
            r[key] = float(out.split()[-1])
        print('%-10s HELAC-Onia mg2=0 %.15e  mg2=1e-10 %.15e' % (name, r['helac_mg0'],
                                                                 r['helac_mg1e10']), flush=True)
    json.dump(pts, open(path, 'w'), indent=1)


def madloop(outdir, path, out):
    pts = json.load(open(path))
    pdir = olc.subprocess_dir(outdir)
    olc.set_masses(outdir, {4: MC, 5: MB})
    card = os.path.join(outdir, 'Cards', 'onia_card.dat')
    ldme = {'443': 18 * RJ2 / (4 * math.pi), '553': 18 * RU2 / (4 * math.pi)}
    text = re.sub(r'(?m)^(\s*)(443|553)(\s+)\S+(\s+# LDME)', lambda m: '%s%s%s%.16f%s' % (
        m.group(1), m.group(2), m.group(3), ldme[m.group(2)], m.group(4)), open(card).read())
    open(card, 'w').write(text)
    names = list(pts)
    olc.set_reduction(outdir, [9], {'CTModeRun': -1})
    rows = {}
    for n, r in zip(names, olc.run_points(pdir, [pts[n]['momenta'] for n in names], mu=10.)):
        me = r['finite'] * (ALPHAS_HELAC / (2 * math.pi * r['ao2pi'])) ** 6
        p = pts[n]['momenta']
        rs = math.sqrt((p[0][0] + p[1][0]) ** 2 - sum((p[0][i] + p[1][i]) ** 2 for i in (1, 2, 3)))
        rows[n] = dict(pts[n], sqrt_s=rs, madloop=me, accuracy=r['accuracy'],
                       ret_code=r['ret_code'], single_rel=r['single'] / r['finite'])
        print('%-10s sqrt(s) %8.3f  MadLoop %.15e  / HELAC(mg2=0) - 1 %+.2e  acc %.1e  code %d'
              % (n, rs, me, me / pts[n]['helac_mg0'] - 1, r['accuracy'], r['ret_code']),
              flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'helac':
        helac(sys.argv[2], sys.argv[3])
    else:
        madloop(sys.argv[2], sys.argv[3], sys.argv[4])
