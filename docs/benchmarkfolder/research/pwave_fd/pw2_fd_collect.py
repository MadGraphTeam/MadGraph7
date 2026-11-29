"""Collect the runs of pw2_fd_driver (two P-wave states, the mixed dual
derivative against mixed central differences, see README.md) into a JSON
record, one entry per process, appended to OUT (data/raw/two_pwave/
fd2_mixed.json):

    python3 -I pw2_fd_collect.py OUT.json NAME 'PROCESS' 'TIRUST' 'INPUT' H=LOG [H=LOG ...]

INPUT is the driver's input line (SQRTS Q01 Q02 H MUR; its H is replaced by
each run's), LOG the driver's output at step H (GeV)."""
import json
import os
import re
import sys


def parse(log):
    out = dict(unstable=0)
    for line in open(log):
        f = line.split()
        if not f:
            continue
        if f[0] in ('DUAL', 'DUAL2'):
            out[f[0].lower()] = [float(x) for x in f[1:4]]
            out[f[0].lower() + '_code'] = int(f[4])
        elif f[0] in ('FD_H', 'FD_H2', 'FD'):
            out[f[0].lower()] = [float(x) for x in f[1:4]]
        elif f[0] == 'RELDIFF':
            out.setdefault('reldiff', [None, None, None])[int(f[1]) - 1] = float(f[2])
        elif 'is unstable' in line:
            out['unstable'] += 1
    return out


def main():
    out, name, process, tirust, inp = sys.argv[1:6]
    v = [float(x.replace('d', 'e').replace('D', 'e')) for x in inp.split()]
    runs = []
    for arg in sys.argv[6:]:
        h, log = arg.split('=', 1)
        r = parse(log)
        r['h'] = float(h.replace('d', 'e').replace('D', 'e'))
        runs.append(r)
    runs.sort(key=lambda r: -r['h'])
    data = json.load(open(out)) if os.path.exists(out) else {}
    data[name] = dict(process=process, tirust=tirust, sqrts=v[0], q01=v[1:4], q02=v[4:7], mur=v[8],
                      runs=runs)
    with open(out, 'w') as f:
        json.dump(data, f, indent=1)
    print('%s: %d runs' % (name, len(runs)))


if __name__ == '__main__':
    main()
