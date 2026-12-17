#!/usr/bin/env python3
"""Recount the front page from unweighted LHE records and accepted MINT hits.

The order is part of the comparison. Check the flags in the event file
rather than inferring them from the tag or treating W and F separately
when computing the complete radiative fraction. Virtual events are absent
here by construction and the hit stream is checked independently.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'continuation'))
from lhe_audit import parse_header


PROCESSES = ('dy', 'higgs', 'top', 'jet')
METHODS = ('MC@NLO', 'Delta', 'Delta_fold', 'DeltaR', 'DeltaR_fold')
DEFAULT = {
    'dy':    ('dy_nlo', 'dy_base', 'dy_match', 'dy_dr', 'dy_anchor'),
    'higgs': ('higgs_standard', 'higgs_base', 'higgs_match', 'higgs_dr', 'higgs_anchor'),
    'top':   ('top_standard', 'top_base', 'top_match', 'top_dr', 'top_anchor'),
    'jet':   ('jet_nlo', 'jet_base', 'jet_match', 'jet_dr', 'jet_anchor'),
}
CLASSES = ('H', 'S', 'V', 'W', 'F', 'all')
FOLD = (1, 1, 1)
FOLDED = (2, 2, 1)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fraction(negative, count):
    return 100 * negative / count if count else None


def settings(header, fks, process, method):
    card, contract, _ = parse_header(header)
    local = method.startswith('DeltaR')
    delta = method != 'MC@NLO'
    folding = tuple(map(int, card['folding'].replace(',', ' ').split()))
    check(folding == (FOLDED if method.endswith('_fold') else FOLD), 'unexpected folding')
    check(int(card['deltar_mode']) == (3 if local else 0), 'wrong deltar_mode')
    check(card['mcatnlo_delta'].lower() == str(delta).lower(), 'wrong Delta switch')
    check(contract['mcatnlo_delta'] == ('T' if delta else 'F'), 'Delta contract mismatch')
    check(card['event_norm'].lower() == 'average' and int(card['ickkw']) == 0, 'normalization or merging')
    check(card['pdlabel'].lower() == 'nn23nlo' and card['parton_shower'].upper() == 'PYTHIA8',
          'different PDF or shower')
    check(all(float(card[k]) == 6500 for k in ('ebeam1', 'ebeam2')), 'beam energy')
    check(float(card.get('shower_scale_factor', 1)) == 1, 'shower scale change')
    check(card['born_spreading'].lower() == 'false', 'Born spreading is on')
    if process in ('dy', 'jet'):
        check(float(card['mll_sf']) == 60, 'unexpected dilepton cut')
    if process == 'jet':
        check((float(card['ptj']), float(card['jetradius']), float(card['jetalgo'])) == (30., .7, 1.),
              'unexpected jet cut or algorithm')
    if local:
        # The first benchmark was generated before these optional controls
        # were added. Their defaults recover that same prescription.
        check(all(float(card[k]) == v for k, v in
                  [('deltar_qcut', 1.), ('deltar_density', 1.), ('deltar_kernel', 1), ('deltar_ratio', 1.5)]),
              'unexpected local kernel or scales')
        for k, v in [('deltar_running', 'true'), ('deltar_sudakov_remnant', 'true'), ('deltar_run_hard', 'false')]:
            check(card[k].lower() == v, f'wrong value of {k}')
        for k, v in [('deltar_screen', '1'), ('deltar_ordering', '0'), ('deltar_dipoles', 'true'),
                     ('deltar_project', 'false'), ('deltar_pdf', 'true'), ('deltar_isr_cover', 'false'),
                     ('deltar_isr_restore', 'false'), ('deltar_hf_guard', 'false'),
                     ('deltar_born_scales', 'false'), ('deltar_evolution', '0'), ('deltar_isr_shape', '0')]:
            check(card.get(k, v).lower() == v, f'non-default {k}')
        for k in ('deltar_pt0', 'deltar_shared', 'deltar_fsr_ptmin'):
            check(float(card.get(k, 0.)) == 0, f'non-default {k}')
        check(card.get('deltar_ordered', 'false').lower() == 'false', 'ordered debit is on')
    check(contract['fks_params_md5'] == hashlib.md5(fks).hexdigest(), 'FKS card changed after generation')
    for k, v in [('MCVirtualInS', '.true.'), ('MCSumVirtualHelicities', '.true.'),
                 ('MCExplicitKLSum', '.false.'), ('FKSExplicitSum', '.true.'),
                 ('MCSubtractionAtFixedFlow', '.true.'), ('MCSFoldCopies', '1')]:
        m = re.search(r'(?mi)^#' + k + r'\s+(\S+)', fks.decode())
        check(m and m[1].lower() == v, f'unexpected {k}')
    return int(card['iseed']), int(card['nevents']), ' '.join(map(str, folding))


def tally(lines, local):
    counts = Counter()
    neg = Counter()
    total = 0
    weight = None
    for line in lines:
        if line.strip() != b'<event>':
            continue
        meta = next(lines, b'').split()
        check(len(meta) >= 3, 'truncated event header')
        w = float(meta[2].replace(b'D', b'E'))
        if weight is None:
            weight = abs(w)
        check(w != 0 and math.isfinite(w) and math.isclose(abs(w), weight, rel_tol=2e-7),
              'expected nonzero unweighted events')
        mark = None
        for record in lines:
            if record.lstrip().startswith(b'#aMCatNLO '):
                check(mark is None, 'duplicate event label')
                mark = record.split()
            if record.strip() == b'</event>':
                break
        else:
            raise ValueError('truncated event')
        check(mark and len(mark) > 1 and mark[1] in (b'1', b'2'), 'missing event class')
        check(mark.count(b'DR3') == int(local) and b'DR1' not in mark, 'mismatched matching label')
        label = 'S' if mark[1] == b'1' else 'H'
        parts = ['all', label]
        if local:
            pos = mark.index(b'DR3')
            check(pos + 2 < len(mark), 'truncated DR3 label')
            kind = int(mark[pos + 1])
            scale = float(mark[pos + 2].replace(b'D', b'E'))
            check(math.isfinite(scale) and scale > 0, 'invalid DR3 scale')
            check(kind in (0, 1, 2) and (kind == 0) == (label == 'S'), 'inconsistent DR3 class')
            if kind:
                parts.append('W' if kind == 1 else 'F')
        for c in parts:
            counts[c] += 1
            neg[c] += (w < 0)
        total += 1
    check(total > 0 and counts['H'] + counts['S'] == total, 'incomplete event count')
    if local:
        check(all(m['H'] == m['W'] + m['F'] for m in (neg, counts)), 'radiative labels do not close')
    return counts, neg


def check_hits(folder, total, merged_neg=None):
    """Match each accepted bound ratio with its sign in generation order.

    MINT accepts with min(1,y) for y = |f|/U. Weighting an accepted
    event by max(1,y) restores y, conditional on its integration channel.
    This diagnostic leaves channel allocations and the LHE untouched.
    """
    hits = nneg = nover = nneg_over = 0
    sums = [0., 0.]
    squares = [0., 0.]
    for line in (folder/'nevents_unweighted').read_text().splitlines():
        name, n, *_ = line.split()
        if not int(n):
            continue
        stream = folder / Path(name).parent / 'mint_audit.dat'
        with stream.open('rb') as src:
            rows = [x.split() for x in src]
        ids = Counter(r[0] for r in rows)
        check(ids == {b'2': int(n)}, f'{name}: residual stream or wrong hit count {ids}')
        with (folder / name).open('rb') as src:
            headers = (next(src, b'').split() for record in src if record.strip() == b'<event>')
            for meta, row in zip(headers, rows, strict=True):
                check(len(meta) >= 3 and len(row) == 2, f'{name}: malformed event or audit row')
                w, y = (float(value.replace(b'D', b'E')) for value in (meta[2], row[1]))
                check(w != 0 and math.isfinite(w) and y > 0 and math.isfinite(y),
                      f'{name}: invalid sign or bound ratio')
                a, neg = max(1., y), int(w < 0)
                sums[neg] += a
                squares[neg] += a*a
                hits += 1
                nneg += neg
                nover += y > 1
                nneg_over += neg and y > 1
    check(hits == total and hits > 0, f'found {hits} MINT hits for {total} events')
    check(merged_neg is None or nneg == merged_neg, 'negative count differs after merging')
    norm = sum(sums)
    p = sums[1]/norm
    var = squares[0]*p*p + squares[1]*(1-p)**2
    se = math.sqrt(var*total/(total-1))/norm if total > 1 else None
    return dict(above_bound=nover, above_bound_neg=nneg_over,
                lost_abs_pct=100*(norm-total)/norm,
                lost_neg_pct=100*(sums[1]-nneg)/norm,
                corrected_rate_pct=100*p, corrected_se_pct=100*se if se is not None else None)


def rate_integrals(run):
    """Total absolute and signed integrals before drawing unweighted events."""
    text = (run / 'res_1.txt').read_text().split('Total:')[-1]
    entries = re.findall(r'([+\-0-9.eE]+)\s+\+-\s+([+\-0-9.eE]+)', text)
    check(len(entries) == 2, 'expected the absolute and signed integrals')
    (j, dj), (i, di) = (tuple(map(float, entry)) for entry in entries)
    check(all(math.isfinite(x) for x in (j, dj, i, di)) and j > 0 and abs(i) <= j
          and min(dj, di) >= 0, 'invalid signed or absolute integral')
    return dict(I_pb=i, dI_pb=di, J_pb=j, dJ_pb=dj, step1_rate_pct=50 * (j - i) / j)


def recount(folder, process, method):
    path, = (folder/'Events').glob('*/events.lhe.gz')
    with gzip.open(path, 'rb') as src:
        head = []
        for item in src:
            head.append(item)
            if b'</header>' in item:
                break
        seed, n, folds = settings(b''.join(head).decode(), (folder/'Cards/FKS_params.dat').read_bytes(),
                                  process, method)
        counts, neg = tally(src, method.startswith('DeltaR'))
    check(n == counts['all'], f'{folder}: expected {n}, found {counts["all"]}')
    bounds = check_hits(folder/'SubProcesses', n, neg['all'])
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    row = dict(process=process, method=method, tag=folder.name, seed=seed, folding=folds, sha256=digest)
    row.update(rate_integrals(path.parent))
    row.update(bounds)
    for c in CLASSES:
        row[c+'_events'] = counts[c]
        row[c+'_neg'] = neg[c]
        row[c+'_share_pct'] = 100 * counts[c] / n
        row[c+'_rate_pct'] = fraction(neg[c], counts[c])
        row[c+'_negative_share_pct'] = fraction(neg[c], n)
    return row


def contrasts(rows):
    by_name = {(r['process'], r['method']): r for r in rows}
    check(len(rows) == len(by_name), 'duplicate process and method')
    for row in rows:
        i = METHODS.index(row['method'])
        prev = by_name.get((row['process'], METHODS[i-1])) if i else None
        ref = by_name.get((row['process'], METHODS[2 if i == 4 else 1])) if i >= 3 else None
        # An adjacent row difference mixes the effects of removing folding
        # and introducing local radiation on the fourth line. Keep it in
        # the CSV only. The report labels the baseline used for each change.
        base = ref if i == 3 else prev
        row['change_baseline'] = base['method'] if base else None
        for c in ('H', 'S', 'V', 'all'):
            for name, source in (('step_pp', prev), ('vs_equally_folded_Delta_pp', ref),
                                 ('change_pp', base)):
                k = c+'_rate_pct'
                row[c+'_'+name] = (row[k] - source[k] if source and source[k] is not None
                                   and row[k] is not None else None)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--tags', nargs='+', help='check a subset of the campaign')
    args = p.parse_args()
    rows = []
    for process in PROCESSES:
        for method, tag in zip(METHODS, DEFAULT[process], strict=True):
            if args.tags and tag not in args.tags:
                continue
            try:
                row = recount(args.runs/tag, process, method)
            except Exception as e:
                raise RuntimeError(f'failed to count {tag}') from e
            rows.append(row)
            print(tag, row['all_neg'], '/', row['all_events'], flush=True)
    check(len(rows) == (len(set(args.tags)) if args.tags else 20), 'unknown tag or incomplete comparison')
    check(len(rows) == len(set(r['seed'] for r in rows)), 'repeated benchmark seed')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    contrasts(rows)
    with args.out.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
