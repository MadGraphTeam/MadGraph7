"""Task 3: the large-log check of the kept loops, independent of MadLoop.

For M_W much larger than all other scales the loops with a gluon across the W
become the operator (cbar T^a gamma_L b)(dbar T^a gamma_L u) with the known
coefficient C_8 = -6 (alpha_s/4 pi) ln M_W^2 (one-loop anomalous dimensions
gamma_+ = 4, gamma_- = -8 of the weak current-current operators). Hence, in units
of Born alpha_s/(2 pi),
   d(finite, kept - default) / d ln M_W^2 = -6 * (colour) * r,
   r = Re sum A1* A8 / sum |A1|^2,
with A1 the Born amplitude of u d~ > B*c+(1|3S11) g (the gluon from the u d~
line), A8 the one with T^a x T^a (the gluon from the c b~ line), and the colour
ratio [Tr(T^a T^b) T^a]/[Tr(1) T^b] = 1/6. A1 and A8 are computed here with
explicit Dirac matrices.

  heavyw.py            uses the outputs 3s11_prod_def, 3s11_prod_keep; data/heavyw.json"""
import json, math, os
import numpy as np
from common import olc, build, points, HERE

s0 = np.eye(2); sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1.])
Z = np.zeros((2, 2))
G = [np.block([[Z, s0], [s0, Z]])] + [np.block([[Z, s], [-s, Z]]) for s in (sx, sy, sz)]
g5 = np.diag([-1., -1., 1., 1.]).astype(complex)
PL = (np.eye(4) - g5) / 2
MET = np.diag([1., -1., -1., -1.])
ONE = np.eye(4)
sl = lambda p: sum(MET[m, m] * p[m] * G[m] for m in range(4))
dot = lambda a, b: a[0] * b[0] - a[1:] @ b[1:]


def ratio(pu, pd, P, k, mc, mb):
    """Re sum A1* A8 / sum |A1|^2 over all polarisations (traces for the massless
    quarks, -g for the gluon, -g + PP/M^2 for the bound state)."""
    M = mc + mb
    pc, pb = P * mc / M, P * mb / M
    A1, A8 = [], []
    for al in range(4):             # index of the bound state's polarisation
        Pi = (sl(P) - M * ONE) @ G[al]
        for be in range(4):         # of the gluon
            a1 = a8 = 0
            for m in range(4):
                v = MET[m, m] * G[m] @ PL
                lin = (G[m] @ PL @ sl(pu - k) @ G[be] / (-2 * dot(pu, k))
                       + G[be] @ sl(k - pd) @ G[m] @ PL / (-2 * dot(pd, k)))
                a1 = a1 + np.trace(v @ Pi) * lin
                heavy = (G[be] @ (sl(pc + k) + mc * ONE) @ v / (2 * dot(pc, k))
                         + v @ (-sl(pb + k) + mb * ONE) @ G[be] / (2 * dot(pb, k)))
                a8 = a8 + np.trace(heavy @ Pi) * (G[m] @ PL)
            A1.append(a1), A8.append(a8)
    low = lambda v: MET @ v
    Pl = low(P)
    def pol(al, al2):
        return -MET[al, al2] + Pl[al] * Pl[al2] / M ** 2
    num = den = 0
    for al in range(4):
        for al2 in range(4):
            for be in range(4):
                w = pol(al, al2) * (-MET[be, be])
                bar = lambda X: G[0] @ X.conj().T @ G[0]
                x, y = A1[4 * al + be], A1[4 * al2 + be]
                z = A8[4 * al2 + be]
                den += w * np.trace(sl(pd) @ y @ sl(pu) @ bar(x))
                num += w * np.trace(sl(pd) @ z @ sl(pu) @ bar(x))
    return (num / den).real


def main():
    res = {}
    mz = (500., 1000., 2000., 4000.)
    runs = {}
    for v in ('def', 'keep'):
        d, p = build('3s11_prod', v)
        card = os.path.join(d, 'Cards', 'param_card.dat')
        saved = open(card).read()
        try:
            olc.set_widths(d, {23: 0., 24: 0., 25: 0.})
            olc.set_reduction(d, [9], {'CTModeRun': 4, 'MLStabThres': '1.0d-3'})
            masses = olc.driver_masses(p)
            pts, tags = points('3s11_prod', masses)
            pts, tags = pts[:2], tags[:2]           # 20 GeV
            for m in mz:
                olc.set_masses(d, {23: m})
                runs[v, m] = [r['finite_norm'] for q in pts for r in olc.run_points(p, [q], mu=20.)]
        finally:
            open(card, 'w').write(saved)
    aew, gf = 1 / 132.507, 1.16639e-5
    mw2 = lambda m: m * m / 2 + math.sqrt(m ** 4 / 4 - aew * math.pi * m * m / (gf * math.sqrt(2)))
    out = []
    for i, (q, t) in enumerate(zip(pts, tags)):
        q = [np.array(x) for x in q]
        # the order of the output: u d~ > bound state, g
        r = ratio(q[0], q[1], q[2], q[3], 1.55, 4.7)
        diff = [runs['keep', m][i] - runs['def', m][i] for m in mz]
        slopes = [(diff[j + 1] - diff[j]) / math.log(mw2(mz[j + 1]) / mw2(mz[j])) for j in range(len(mz) - 1)]
        out.append(dict(tag=t, M_W=[math.sqrt(mw2(m)) for m in mz], difference=diff, slopes=slopes, r=r, predicted_slope=-6 * r / 6))
        print(t, 'r = %.10f predicted slope %.8f' % (r, -r), 'slopes', ' '.join('%.8f' % s for s in slopes), 'difference', diff, flush=True)
    json.dump(out, open(os.path.join(HERE, 'data', 'heavyw.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
