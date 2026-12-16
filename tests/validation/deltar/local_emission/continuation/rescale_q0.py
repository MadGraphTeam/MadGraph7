#!/usr/bin/env python3
"""Write a copy of a deltar_mode 3 LHE file with a larger technical scale q0.

Testing aid only: the input is read, never written. The copy is what MG7
would have written for the same events with deltar_qcut = q0' >= q0, as
far as the shower interface is concerned (weights and the S0/W/F
populations are not regenerated):

  header    deltar_qcut -> q0'
  events    ceiling Q -> Q' = max(q0', Q) for S0, W and F: q0 -> q0' for
            S0, an S0 ceiling at the heavy-quark floor sqrt(2) m_Q stays
            if above q0', W/F ceilings max(q0, q) -> max(q0', q); SCALUP
            likewise; the directed scales min(emsca, Q) become
            min(emsca, Q'): a value equal to Q (8 digits) becomes Q', a
            tighter value is kept

Use it to check that the harness and its checks do not depend on the
numerical value of q0, e.g. q0' = 7 GeV, above sqrt(2) m_b.
"""

import argparse
import gzip
import re
import sys
from pathlib import Path

DR3 = re.compile(r'( DR3 +)(\d)( +)(\S+)')
SCALE = re.compile(r"(scalup_\d+_\d+\s*=\s*['\"])([^'\"]+)(['\"])")
QCUT = re.compile(r'^(\s*)(\S+)(\s*=\s*deltar_qcut\b)')
REL = 2e-8   # 8 significant digits in the event file


def fdouble(text):
    return float(text.replace('D', 'E').replace('d', 'e'))


def open_text(path):
    with open(path, 'rb') as f:
        gz = f.read(2) == b'\x1f\x8b'
    return gzip.open(path, 'rt') if gz else open(path, 'r')


def rescale(src, dst, q0new):
    stats = dict(events=0, s0=0, raised=0, kept=0, scales_raised=0, scales_kept=0)
    q0old = None
    out = []
    with open_text(src) as f:
        lines = f.readlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m = QCUT.match(line)
        if m and q0old is None:
            q0old = fdouble(m.group(2))
            if q0new < q0old:
                sys.exit('rescale_q0: q0 %g is below the file value %g' % (q0new, q0old))
            out.append(QCUT.sub(lambda m: '%s%s%s' % (m.group(1), repr(float(q0new)), m.group(3)),
                                line, count=1))
            i += 1
            continue
        if line.strip().startswith('<event'):
            j = i
            while not lines[j].strip().startswith('</event'):
                j += 1
            out.extend(event(lines[i:j + 1], q0new, stats))
            stats['events'] += 1
            i = j + 1
            continue
        out.append(line)
        i += 1
    if q0old is None:
        sys.exit('rescale_q0: no deltar_qcut in the header')
    opener = gzip.open if str(dst).endswith('.gz') else open
    with opener(dst, 'wt') as f:
        f.writelines(out)
    stats['q0_old'] = q0old
    return stats


def event(ev, q0new, stats):
    tag = [k for k, l in enumerate(ev) if l.lstrip().startswith('#aMCatNLO')]
    if not tag or not DR3.search(ev[tag[0]]):
        return ev
    m = DR3.search(ev[tag[0]])
    kind, qold = int(m.group(2)), fdouble(m.group(4))
    qnew = max(q0new, qold)
    if kind == 0:
        stats['s0'] += 1
    elif qnew > qold:
        stats['raised'] += 1
    else:
        stats['kept'] += 1
    if qnew == qold:
        return ev
    ev = list(ev)
    ev[tag[0]] = DR3.sub(lambda m: '%s%s%s%.14E' % (m.group(1), m.group(2), m.group(3), qnew),
                         ev[tag[0]], count=1)
    h = ev[1].split()
    if abs(fdouble(h[3]) / qold - 1.) <= 10 * REL:
        h[3] = '%.8E' % qnew
        ev[1] = ' ' + ' '.join(h) + '\n'

    def scale(m):
        v = fdouble(m.group(2))
        if abs(v / qold - 1.) <= 10 * REL:
            stats['scales_raised'] += 1
            return '%s%.8E%s' % (m.group(1), qnew, m.group(3))
        stats['scales_kept'] += 1
        return m.group(0)
    for k, l in enumerate(ev):
        if l.lstrip().startswith('<scales'):
            ev[k] = SCALE.sub(scale, l)
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lhe')
    ap.add_argument('out', help='output file (.lhe or .lhe.gz); must differ from the input')
    ap.add_argument('--q0', type=float, required=True)
    a = ap.parse_args()
    if Path(a.out).resolve() == Path(a.lhe).resolve():
        sys.exit('rescale_q0: refusing to overwrite the input')
    st = rescale(a.lhe, a.out, a.q0)
    print('RESCALE_Q0 %s -> %s q0 %g -> %g events %d S0 %d W/F raised %d kept %d '
          'scales raised %d kept %d' % (a.lhe, a.out, st['q0_old'], a.q0, st['events'], st['s0'],
                                        st['raised'], st['kept'], st['scales_raised'],
                                        st['scales_kept']))


if __name__ == '__main__':
    main()
