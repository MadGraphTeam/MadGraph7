#!/usr/bin/env python3
"""Write the uncompressed LHE inputs of the Pythia passes for one probe sample.

Usage: python3 make_lhe.py <data/proc_run> <workdir>

  <workdir>/ref.lhe         the probe events as generated: native MC@NLO-Delta
                            reference S scales (SCALUP and scalup_i_j).
  <workdir>/cont_min.lhe    the SAME Born events with the mode-3 empty-event
                            (S0) continuation of write_event.f, deltar_dipoles
                            = True: SCALUP = q0 = deltar_ceiling(ib) and every
                            directed scale replaced by min(scalup_i_j, q0).
  <workdir>/cont_common.lhe deltar_dipoles = False ("common ceiling"):
                            SCALUP = q0 and every POSITIVE scalup_i_j = q0.

q0 is read from the paired probe record of each event (npz, same order).
Only the SCALUP field and the <scales> attributes are rewritten (same
fixed-point formats as MG7); momenta, colours and comments are untouched.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np


def fmt_scale(x):
    # MG7 writes scalup attributes as '0.12345678E+02'
    m, e = ('%.8E' % x).split('E')
    v = float(m) / 10.0
    ex = int(e) + 1
    if x == 0:
        return '0.00000000E+00'
    return '%.8fE%+03d' % (v, ex)


def main():
    base, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    d = np.load(base + '.npz')
    q0 = d['q0']
    ids = d['ids']
    outs = {'ref': open(work / 'ref.lhe', 'w'), 'cont_min': open(work / 'cont_min.lhe', 'w'),
            'cont_common': open(work / 'cont_common.lhe', 'w')}
    iev = -1
    head_next = False
    with gzip.open(base + '.lhe.gz', 'rt') as f:
        for line in f:
            s = line.strip()
            if s.startswith('<event'):
                iev += 1
                head_next = True
                for o in outs.values():
                    o.write(line)
                continue
            if head_next:
                head_next = False
                x = line.split()
                q = q0[iev]
                outs['ref'].write(line)
                x[3] = fmt_scale(q)
                cont = ' ' + ' '.join(x) + '\n'
                outs['cont_min'].write(cont)
                outs['cont_common'].write(cont)
                continue
            if iev >= 0 and s.startswith('#aMCatNLO'):
                tag = s.split(' DRP ')[1].split()[0]
                if tag != ids[iev]:
                    raise SystemExit('event order differs from the npz at %d' % iev)
            if iev >= 0 and s.startswith('<scales'):
                q = q0[iev]

                def rep(m, mode):
                    v = float(m.group(2))
                    if mode == 'min':
                        nv = min(v, q)
                    else:
                        nv = q if v > 0 else v
                    return "%s='%s'" % (m.group(1), fmt_scale(nv))
                outs['ref'].write(line)
                outs['cont_min'].write(re.sub(r"(scalup_\d+_\d+)='([^']*)'",
                                              lambda m: rep(m, 'min'), line))
                outs['cont_common'].write(re.sub(r"(scalup_\d+_\d+)='([^']*)'",
                                                 lambda m: rep(m, 'common'), line))
                continue
            for o in outs.values():
                o.write(line)
    for o in outs.values():
        o.close()
    if iev + 1 != len(q0):
        raise SystemExit('event count mismatch %d vs %d' % (iev + 1, len(q0)))
    print('wrote', iev + 1, 'events to', work)


if __name__ == '__main__':
    main()
