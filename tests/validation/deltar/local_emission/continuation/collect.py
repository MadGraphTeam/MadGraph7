#!/usr/bin/env python3
"""Tabulate run.py reports (<dir>/*.report.json) by run and event class.

    python3 -I collect.py WORK/observables [--out table.md]

One row per run and class with the signed cross section, the event counts,
the ceiling audit and the shower statistics; the last column lists the
failed checks of the run (empty if all passed).
"""

import argparse
import json
from pathlib import Path


def fmt(x, p=4):
    if x is None:
        return '-'
    if isinstance(x, float):
        return ('%.' + str(p) + 'g') % x
    return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    head = ['run', 'mode', 'q0', 'class', 'n', 'sigma [pb]', 'n_neg', 'failed+lost',
            'viol. events', 'max t/q', 'start>q', 'max FSR MG-kT/q', 'FSR vetoed',
            '1st FSR global', 'frozen legs (ISR)', 'thr. legs (1st forced)', 'retried',
            'failed checks']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for path in sorted(a.dir.glob('*.report.json')):
        r = json.loads(path.read_text())
        name = path.name[:-len('.report.json')]
        bad = [c['check'] for c in r['checks'] if not c['ok']]
        norm = r['norm_factor']
        mode = '3' if r['mode3'] else '0'
        q0 = r['lhe_meta'].get('q0')
        for cls, d in sorted(r['shower_classes'].items()):
            acc = r['accounting'].get(cls, {})
            hl = r.get('heavy_legs', {}).get(cls, {})
            row = [name, mode, fmt(q0), cls, d['n'], fmt(acc.get('sum_w', 0.) * norm, 6),
                   acc.get('n_neg', '-'), d['failed'] + d['lost'],
                   d.get('violating_events'), fmt(d.get('max_tmax_over_q'), 7),
                   d.get('start_above_q_events'), fmt(d.get('max_fsr_mgkt_over_q')),
                   d.get('fsr_vetoed', '-'),
                   '%s/%s' % (d.get('first_fsr_global'), d.get('first_fsr')),
                   '%s (%s)' % (d.get('heavy_legs_frozen'), d.get('frozen_leg_isr')),
                   '%s (%s)' % (hl.get('threshold_legs', 0), hl.get('first_forced', 0)),
                   d.get('retried'), '; '.join(bad)]
            lines.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    text = '\n'.join(lines) + '\n'
    if a.out:
        a.out.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
