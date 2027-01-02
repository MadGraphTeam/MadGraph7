"""Ward identity of the two amplitudes of heavyw.py (gluon polarisation -> its momentum)."""
import json, os, numpy as np
S = os.environ['SK_OUT']
src = open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), 'heavyw.py')).read()
body = src[src.index('s0 = np.eye(2)'):src.index('def main():')]
ns = {}
exec('import numpy as np, math\n' + body.replace('return (num / den).real', 'return A1, A8').replace('def ratio', 'def parts'), ns)
for x in json.load(open(S + '/res/A_Udef.json'))['res'][:3]:
    pu, pd, P, k = [np.array(v) for v in x['q']]
    A1, A8 = ns['parts'](pu, pd, P, k, 1.55, 4.7); g = ns['MET']; M = 6.25; Pl = g @ P; kl = g @ k
    out = []
    for A in (A1, A8):
        B = np.array([ns['sl'](pd) @ a @ ns['sl'](pu) for a in A]).reshape(4, 4, 4, 4)      # between the spinors of d~ and u
        B = B - np.einsum('a,bcij,b->acij', P, B, Pl) / M ** 2                             # transverse polarisations of the bound state
        out.append('%.1e' % (abs(np.einsum('acij,c->aij', B, kl)).max() / (abs(B).max() * k[0])))
    print(x['tag'], 'k.A1', out[0], ' k.A8', out[1])
