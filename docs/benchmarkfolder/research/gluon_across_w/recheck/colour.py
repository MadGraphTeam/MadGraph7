"""Colour of the Born and of every attachment of a gluon across the boson, by
explicit matrices. Interference sum over colours of Born* x loop, per attachment,
in units of |Born|^2 (the Born colour structures separately)."""
import numpy as np, itertools
l = np.zeros((8, 3, 3), complex)
l[0][0, 1] = l[0][1, 0] = 1; l[1][0, 1] = -1j; l[1][1, 0] = 1j; l[2][0, 0] = 1; l[2][1, 1] = -1
l[3][0, 2] = l[3][2, 0] = 1; l[4][0, 2] = -1j; l[4][2, 0] = 1j; l[5][1, 2] = l[5][2, 1] = 1
l[6][1, 2] = -1j; l[6][2, 1] = 1j; l[7] = np.diag([1, 1, -2]) / np.sqrt(3)
T = l / 2; I = np.eye(3)
f = np.real(-2j * np.einsum('abij,cji->abc', np.einsum('aij,bjk->abik', T, T) - np.einsum('bij,ajk->abik', T, T), T))
ip = lambda x, y: np.round(np.vdot(x, y), 12)
H1 = I / np.sqrt(3); H8 = np.sqrt(2) * T            # projectors: matrix, [c] matrix
print('no other gluon: light_ij x heavy')
print('  singlet  Born', np.trace(H1).real, ' cross Tr(T^b H1)', abs(np.einsum('bij,ji->b', T, H1)).max())
print('  octet    Born Tr(H8)', abs(np.einsum('cii->c', H8)).max(), ' cross amplitude^2', np.sum(abs(np.einsum('bij,cji,bkl->ckl', T, H8, T)) ** 2).round(6))
print('one real gluon a, light line tensor [a,i,j], heavy projected')
for name, H in (('singlet', H1[None]), ('octet', H8)):
    bL = np.einsum('aij,cll->caij', T, H)            # real gluon from the light line
    bH = np.einsum('alm,cml,ij->caij', T, H, I)      # from the heavy line
    print(' ', name, '|Born|^2: from light', ip(bL, bL), 'from heavy', ip(bH, bH))
    born = bL if name == 'singlet' else bH
    LL = {'real on light, T^aT^b': np.einsum('aij,bjk->abik', T, T), 'real on light, T^bT^a': np.einsum('bij,ajk->abik', T, T)}
    HH = {'real on heavy, T^aT^b': np.einsum('aij,bjk->abik', T, T), 'real on heavy, T^bT^a': np.einsum('bij,ajk->abik', T, T)}
    n = ip(born, born).real
    for k, v in LL.items():
        x = np.einsum('blm,cml,abij->caij', T, H, v); print('    %-26s interference/|Born|^2 %8.4f  |loop colour|^2 %.4f' % (k, ip(born, x).real / n, ip(x, x).real))
    for k, v in HH.items():
        x = np.einsum('ablm,cml,bij->caij', v, H, T); print('    %-26s interference/|Born|^2 %8.4f  |loop colour|^2 %.4f' % (k, ip(born, x).real / n, ip(x, x).real))
    x = np.einsum('abd,blm,cml,dij->caij', f, T, H, T); print('    %-26s interference/|Born|^2 %8.4f  |loop colour|^2 %.4f' % ('three-gluon vertex', abs(ip(born, x)) / n, ip(x, x).real))
print('Jpsi c s~ / Bc d b: light_ij, open heavy line k..l through the projector')
b1 = np.einsum('ij,akm,aml->ijkl', I, T, T) / np.sqrt(3); b8 = np.einsum('aij,akl->ijkl', T, T) / np.sqrt(3)
print('  Born: g* from heavy line', ip(b1, b1).real.round(4), ' from light line', ip(b8, b8).real.round(4), ' interference', ip(b1, b8).real)
# gluon b across W: T^b on light; on the heavy line: W - T^b ... with g* T^a
for nm, lt, hv in (('g* light', 'aij,bjm->abim', 'bkm,aml->abkl'), ('g* heavy', None, None)):
    if lt:
        x = np.einsum('abij,abkl->ijkl', np.einsum(lt, T, T), np.einsum(hv, T, T)) / np.sqrt(3)
    else:
        x = np.einsum('bij,bkm,amn,anl->ijkl', T, T, T, T) / np.sqrt(3)
    print('   across,', nm, ' with Born(g* heavy)', ip(b1, x).real.round(4), ' with Born(g* light)', ip(b8, x).real.round(4))
print('z > Bc+ Bc-: one trace. Born Tr(H1 H1) =', np.trace(H1 @ H1).real.round(4), ' gluon across: Tr(H1 T^b H1 T^b)/Born =', (sum(np.trace(H1 @ t @ H1 @ t) for t in T) / np.trace(H1 @ H1)).real.round(4))
# Bc+ > etac u d~: the Born has an internal gluon a; heavy trace Tr(H1 .. H1 ..)
h0 = sum(np.trace(H1 @ t @ H1 @ t) for t in T) ; lt0 = 3
x = sum(np.trace(T[a] @ T[b]) * np.trace(H1 @ T[a] @ H1 @ T[b]) for a in range(8) for b in range(8))
print('Bc+ > etac u d~: Born colour (light 1) x Tr(H1 T^a H1 T^a) =', h0.real.round(4), '; both gluons on the light line, Tr(T^a T^b) Tr(H1 T^a H1 T^b) / (3 x Born) =', (x / (3 * h0)).real.round(4))
