"""Independent reference for the angular multiplier F_b at one real point.

Uses only the real momenta, the real-level Bjorken x and the history's
(i_fks, j_fks). Never the code's p_born, xbjrk_cnt, idup or jamp2.
Restricted to the stable-top test: gg, uu~ or u~u -> t t~, FKSISRMapping = 0.
"""
import math
import numpy as np

SPECIES = {'P0_gg_ttx': (21, 21), 'P0_uux_ttx': (2, -2), 'P0_uxu_ttx': (-2, 2)}


def lboost(a, dy):
    b = a.copy()
    b[..., 0] = math.cosh(dy)*a[..., 0]+math.sinh(dy)*a[..., 3]
    b[..., 3] = math.sinh(dy)*a[..., 0]+math.cosh(dy)*a[..., 3]
    return b


def rap(v):
    return .5*math.log((v[0]+v[3])/(v[0]-v[3]))


def casimir(pid):
    return 3. if pid == 21 else (4/3 if 1 <= abs(pid) <= 6 else 0.)


def angular_F(v, mass2, cas, ci, dirn, sq, kt, flows, icol, lead, cut):
    """F from the README definition (strict soft K, E_conn over leading flows)."""
    u = 1-v @ dirn
    if np.any(u <= 0):
        return 1., float('nan')
    den = 2*(cas[0]/u[0]+cas[1]/u[1])
    for i in (2, 3):
        beta = math.sqrt(max(0., 1-mass2[i]))
        z = 1-mass2[i]/(2*u[i])
        den += cas[i]*beta*(1+z*z)/u[i]
    el = fs = 0.
    for ic in range(len(flows)):
        if not lead[ic] or flows[ic] <= 0:
            continue
        fs += flows[ic]
        for i in range(4):
            for j in range(i+1, 4):
                mult = sum(1 for m in range(2) for n in range(2)
                           if icol[ic, i, m] != 0 and icol[ic, i, m] == icol[ic, j, n])
                if not mult:
                    continue
                dot = 1-v[i] @ v[j]
                w1 = 2*dot/(u[i]*(u[i]+u[j]))-mass2[i]/u[i]**2
                w2 = 2*dot/(u[j]*(u[i]+u[j]))-mass2[j]/u[j]**2
                el += flows[ic]*mult*(ci[i]*w1+ci[j]*w2)
    ratio = el/fs/den
    x = kt/sq
    if not 0 < x < 1:
        return 1., ratio
    alpha = .118/(1+.118*23/(6*math.pi)*math.log(sq/91.1876))
    rad = alpha*(cas[0]+cas[1])/math.pi*math.log(x)**2
    h = x**2/(x**2+cut**2)*(1-math.exp(-rad))
    return 1-h*(1-max(0., min(1., ratio))), ratio


def code_inputs(d):
    """The code's own Born (in its CM), gluon (boosted there) and M_B."""
    p, born = d['p'], d['born']
    pb = born[0]+born[1]
    sq = math.sqrt((pb[0]+pb[3])*(pb[0]-pb[3]))
    dy = .5*math.log(d['xbk'][0]/d['xbk'][1]) - rap(p[0]+p[1]) \
        - .5*math.log(d['xcnt'][0]/d['xcnt'][1])
    return sq, lboost(p[d['iem']-1], dy), lboost(born, -rap(pb))


def reference(d, pdir, cut):
    p, jsis, iem = d['p'], d['jsis'], d['iem']-1
    if jsis in (1, 2):
        # Asymmetric ISR map: xbar_j = z x_j, spectator x kept, Born rapidity
        # ycm + idir log(z)/2, then the inverse light-cone recoil preserving
        # the spectator null ray, K'^+ = a M and K'_T = b M.
        idir = 3-2*jsis
        ylab = .5*math.log(d['xbk'][0]/d['xbk'][1])
        plab = lboost(p, ylab-rap(p[0]+p[1]))
        P = plab[0]+plab[1]
        K = plab[2]+plab[3]
        M2 = K[0]**2-K[1:]@K[1:]
        M = math.sqrt(M2)
        yb = ylab+idir*math.log(M2/(P[0]**2-P[1:]@P[1:]))/2
        Kp, ty = lboost(K, -yb), lboost(plab[2:4], -yb)
        a_, b_ = (Kp[0]+idir*Kp[3])/M, Kp[1:3]/M
        tb = np.zeros((2, 4))
        for k in range(2):
            m2 = ty[k][0]**2-ty[k][1:]@ty[k][1:]
            pp = (ty[k][0]+idir*ty[k][3])/a_
            T = ty[k][1:3]-b_*pp
            pm = (m2+T@T)/pp
            tb[k] = [(pp+pm)/2, T[0], T[1], idir*(pp-pm)/2]
        kg = lboost(plab[iem], -yb)
    else:
        # FSR: Born emitter along k_i + k_j in the real CM, E = sqrt(s)/2.
        pc = lboost(p, -rap(p[0]+p[1]))
        M = pc[0][0]+pc[1][0]
        j = jsis-1
        n = pc[iem][1:]+pc[j][1:]
        n = n/np.linalg.norm(n)
        mt2 = pc[2][0]**2-pc[2][1:]@pc[2][1:]
        E = M/2
        pm = math.sqrt(E*E-mt2)
        tb = np.zeros((2, 4))
        tb[j-2] = [E, *(pm*n)]
        tb[3-j] = [E, *(-pm*n)]
        kg = pc[iem]
    born = np.vstack([[M/2, 0, 0, M/2], [M/2, 0, 0, -M/2], tb])
    kt = math.hypot(kg[1], kg[2])
    dirn = kg[1:]/np.linalg.norm(kg[1:])
    v = born[:, 1:]/born[:, :1]
    mass2 = np.maximum(0, 1-np.sum(v*v, axis=1))
    mass2[:2] = 0
    ini = SPECIES[pdir]
    pid = [ini[0], ini[1], 6, -6]
    cas = [casimir(x) for x in pid]
    ci = [1.5 if x == 21 else casimir(x) for x in pid]
    # Leading-colour law: gg -> QQbar |A(Q,g_a,g_b,Qbar)|^2 ∝ tau_b/tau_a with
    # tau_k = p_k.p_Q. One leading flow for q qbar.
    if pdir == 'P0_gg_ttx':
        def dot4(a, b):
            return a[0]*b[0]-a[1:]@b[1:]
        t1, t2 = dot4(born[0], born[2]), dot4(born[1], born[2])
        flows = np.array([t2/t1 if d['icol'][ic, 2, 0] in d['icol'][ic, 0] else t1/t2
                          for ic in range(d['nb'])])
    else:
        flows = np.array([1. if l else 0. for l in d['lead']])
    F, ratio = angular_F(v, mass2, cas, ci, dirn, M, kt, flows, d['icol'], d['lead'], cut)
    return dict(F=F, ratio=ratio, sq=M, kt=kt, dirn=dirn, born=born, flows=flows, pid=pid)
