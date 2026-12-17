#!/usr/bin/env python3
"""Compare the partonic channel lists of the stock-MG5 madevent export
(p p > e+ e- j j QCD=2 QED=2) and the MG7 FKS real-emission matrices of an
aMC@NLO export (p p > e+ e- j [QCD]).  Usage: jr_procs.py ME_EXPORT MG7_EXPORT"""
import re, sys, glob, os
from collections import Counter

def mg5_set(exp):
    out = set()
    for d in glob.glob(os.path.join(exp, 'SubProcesses', 'P*')):
        for line in open(os.path.join(d, 'processes.dat')):
            parts = line.split(None, 1)
            if len(parts) < 2 or parts[1].strip() == 'none':
                continue
            for pr in parts[1].strip().split(','):
                ini, fin = pr.split('>')
                out.add((tuple(tok(t) for t in ini.split()),
                         tuple(sorted(tok(t) for t in fin.split()))))
    return out

NAME = {'d': 1, 'u': 2, 's': 3, 'c': 4, 'b': 5, 'g': 21, 'e-': 11, 'e+': -11}
def tok(t):
    if t.endswith('~'):
        return -NAME[t[:-1]]
    return NAME[t]

def mg7_set(exp):
    out = set()
    for f in glob.glob(os.path.join(exp, 'SubProcesses', 'P0_*', 'matrix_*.f')):
        for line in open(f):
            m = re.match(r'C\s+Process:\s+(.*?)>(.*?)\[', line)
            if m:
                ini = tuple(tok(t) for t in m.group(1).split())
                fin = tuple(sorted(tok(t) for t in m.group(2).split()))
                out.add((ini, fin))
    return out

a, b = mg5_set(sys.argv[1]), mg7_set(sys.argv[2])
print('madevent channels:', len(a), ' MG7 real channels:', len(b))
print('only madevent:', sorted(a - b)[:20], len(a - b))
print('only MG7     :', sorted(b - a)[:20], len(b - a))
kinds = Counter(('g' if i[0] == 21 else 'q') + ('g' if i[1] == 21 else 'q') for i, f in a)
print('initial-state kinds (madevent):', dict(kinds))
