#!/usr/bin/env python3
"""Private lambda = 2^-8 edits of copied d4 exports (same edits as
MadGraph7/tests/validation/deltar/joint_scan/generate.py deform(), applied to
the already level-4-deformed copies)."""
import sys
from pathlib import Path
lam = 2. ** -8
for root in map(Path, sys.argv[1:]):
    def edit(name, old, new):
        p = root / name
        s = p.read_text()
        assert s.count(old) == 1, (name, old)
        p.write_text(s.replace(old, new))
    edit('Source/alfas_functions.f', '      ALPHAS=0.0073750000000000d0 ! fixed coupling test',
         f'      ALPHAS={.118*lam:.16f}d0 ! fixed coupling test (born_response d8)')
    edit('SubProcesses/montecarlocounter.f', '     $   probne=probne**0.062500000d0',
         f'     $   probne=probne**{lam:.9f}d0')
    print('deformed', root)
