"""Compare the records of this campaign (the v16all campaign on TIRust e4f03f1,
the onia_loop pin, at ed74bfada9; launcher.sh) with
  pin6ba  docs/benchmarkfolder/data/raw/pin6ba/campaign (TIRust 6ba4b53 + bridge)
  v16all  docs/benchmarkfolder/data/raw/v16all (TIRust da7902b + bridge v16)

    compare_v16.py [--ref pin6ba|v16all|both] [--work DIR]

Adapted from pin6ba/campaign/compare_v16.py. Per file: the largest relative
change of Born and finite parts (all leaves, and the quadruple-precision
leaves alone), the largest absolute change of the poles in units of Born
alpha_s/(2 pi) (single_norm, c1, c2, double_norm, and the predictions of
ONIA_IR_POLES), the changed return codes, and the tally of stable return
codes (1xx-3xx) now and in the record. Differences from the original:
- files are paired with the file of the same name and format in each
  reference folder (the original paired results/cmp_v16_<case>.json, a list,
  with v16all/mg255excl_<case>.json, a dict, which compared nothing, and
  validate_v16.json with validate_tirustda7902b.json, one case, by index);
- lists of named cases (the validation) are matched by name;
- a leaf inside a list keeps the name of its parent key (so the 'codes'
  lists of psi_chic are compared);
- keys are skipped by exact name (the original skipped every key containing
  'lib', which left the whole validation record, under 'libs', uncompared);
  'old_ml' (the committed record before each campaign's pin) is skipped;
- after the files, the 2.5.5 comparison per case against its reference, now
  and in the 6ba4b53 and da7902b records, and the validation per case.

Copy of the campaign's script (compare.txt is its output). One change: the 6ba4b53 column of
the 2.5.5 summary comes from pin6ba/campaign/results, because research/mg255_swave/data, where
the campaign's script read the same records, holds the e4f03f1 ones since 2027-01-01.
"""
import argparse
import glob
import json
import os
import re

RAW = '/shared/external/madloop_onia/madgraph7_madloop_onia/docs/benchmarkfolder/data/raw'
REFS = dict(pin6ba=os.path.join(RAW, 'pin6ba', 'campaign'), v16all=os.path.join(RAW, 'v16all'))
REL = ('born', 'finite', 'finite_norm', 'fin', 'c0', 'c0_madloop', 'c0_qp_sum', 'ans', 'qp_sum')
ABS = ('single_norm', 'c1', 'c2', 'double_norm', 'predicted', 'predicted_c2', 'predicted_single_norm',
       'predicted_double_norm', 'no_self')
SKIP = ('time', 'work', 'path', 'label', 'tirust', 'lib', 'date', 'seconds', 'elapsed', 'old_ml', 'note',
        'revision', 'momenta', 'ms_per_point')
QP = re.compile(r'^(qp|4|5|ctmode4|ctmode5|.*_4|.*_5)$')


def ok(code):
    return isinstance(code, int) and code // 100 in (1, 2, 3)


def named(x):
    return isinstance(x, list) and x and all(isinstance(e, dict) and 'name' in e for e in x)


def walk(a, b, path, key, qp, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b and k.lower() not in SKIP:
                walk(a[k], b[k], path + [k], k, qp or bool(QP.match(k)), out)
    elif named(a) and named(b):
        bb = dict((e['name'], e) for e in b)
        for e in a:
            if e['name'] in bb:
                walk(e, bb[e['name']], path + [e['name']], key, qp, out)
            else:
                out['len'].append('/'.join(map(str, path + [e['name']])))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out['len'].append('/'.join(map(str, path)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + [i], key, qp, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and key is not None:
        where = '/'.join(map(str, path))
        if 'code' in key.lower():
            out['tally'][0] += ok(a)
            out['tally'][1] += ok(b)
            out['tally'][2] += 1
            if a != b:
                out['codes'].append((where, b, a))
        elif key in REL:
            d = abs(a - b) / abs(b) if b else abs(a)
            for t in ('rel',) + (('qrel',) if qp else ()):
                if d > out[t][0]:
                    out[t] = (d, where, b, a)
        elif key in ABS:
            d = abs(a - b)
            if d > out['abs'][0]:
                out['abs'] = (d, where, b, a)


def pairs(work, ref):
    R = REFS[ref]
    for f in sorted(glob.glob(os.path.join(work, 'results', 'cmp_v16_*.json'))):
        if not f.endswith('_smoke.json'):
            yield f, os.path.join(R, 'results', os.path.basename(f)) if ref == 'pin6ba' else None
    for f in sorted(glob.glob(os.path.join(work, 'results', 'pw_check_*.json'))):
        yield f, os.path.join(R, 'results' if ref == 'pin6ba' else '', os.path.basename(f))
    yield os.path.join(work, 'pol_v16.json'), os.path.join(R, 'pol_v16.json' if ref == 'pin6ba' else 'pol.json')
    yield (os.path.join(work, 'validate_v16.json'),
           os.path.join(R, 'validate_v16.json' if ref == 'pin6ba' else 'validate.json'))
    for f in sorted(glob.glob(os.path.join(work, '*.json'))):
        b = os.path.basename(f)
        if b in ('pol_v16.json', 'validate_v16.json') or b.endswith('_smoke.json'):
            continue
        g = os.path.join(R, b)
        yield f, g if os.path.isfile(g) or ref == 'v16all' or not b.startswith(('mg255', 'etab')) else None


def compare_files(work, ref):
    print('=== against %s (%s)' % (ref, REFS[ref]))
    print('    rel: Born/finite, largest relative change (QP: quadruple-precision leaves); abs: poles and '
          'predictions; stable: codes 1xx-3xx now/record of all compared codes')
    for f, g in pairs(work, ref):
        rel = os.path.relpath(f, work)
        if g is None:
            print('%-30s no record in %s' % (rel, ref))
            continue
        if not os.path.isfile(f):
            print('%-30s MISSING (not produced; see logs/)' % rel)
            continue
        if not os.path.isfile(g):
            print('%-30s no record %s' % (rel, os.path.relpath(g, RAW)))
            continue
        a, b = json.load(open(f)), json.load(open(g))
        out = dict(rel=(0.0, '', None, None), qrel=(0.0, '', None, None), abs=(0.0, '', None, None),
                   codes=[], len=[], tally=[0, 0, 0])
        walk(a, b, [], None, rel.endswith('_qp.json'), out)
        print('%-30s rel %.1e%s | QP %.1e | abs %.1e%s | stable %d/%d of %d | %d code changes%s' % (
            rel, out['rel'][0], (' at %s' % out['rel'][1]) if out['rel'][0] > 1e-9 else '',
            out['qrel'][0], out['abs'][0], (' at %s' % out['abs'][1]) if out['abs'][0] > 1e-7 else '',
            out['tally'][0], out['tally'][1], out['tally'][2], len(out['codes']),
            ('' if not out['len'] else '; lengths/cases differ at %s' % out['len'][:3])))
        for c in out['codes'][:8]:
            print('      code %s: %s -> %s' % c)
        if len(out['codes']) > 8:
            print('      ... %d more' % (len(out['codes']) - 8))


def relerr(a, b):
    return abs(a - b) / abs(b) if b else abs(a)


def mg255_summary(work):
    print('=== 2.5.5 comparison, b and t excluded (Table 3 setup): finite part against the 2.5.5 reference '
          '(calcoption 3)')
    print('%-10s %3s | %-17s | %-27s | %-27s | %s' % (
        'case', 'pts', 'stable e4f/6ba/da7', 'DP vs ref e4f / 6ba / da7', 'QP vs ref e4f / da7',
        'DP-QP e4f, est<err'))
    for f in sorted(glob.glob(os.path.join(work, 'results', 'cmp_v16_*.json'))):
        if f.endswith('_smoke.json'):
            continue
        case = os.path.basename(f)[8:-5]
        new = json.load(open(f))
        v16 = os.path.join(REFS['v16all'], 'mg255excl_%s.json' % case)
        da = json.load(open(v16))['rows'] if os.path.isfile(v16) else [{}] * len(new)
        p6 = json.load(open(os.path.join(REFS['pin6ba'], 'results', 'cmp_v16_%s.json' % case)))

        def mx(vals):
            vals = [v for v in vals if v is not None]
            return '%.1e' % max(vals) if vals else '-'
        dp_e = [relerr(r['ml']['fin'], r['ref']['fin']) if ok(r['ml']['code']) else None for r in new]
        dp_6 = [relerr(o['ml']['fin'], o['ref']['fin']) if ok(o['ml']['code']) else None for o in p6]
        dp_d = [relerr(d['dp']['fin'], r['ref']['fin']) if d and ok(d['dp']['code']) else None
                for r, d in zip(new, da)]
        qp_e = [relerr(r['qp']['fin'], r['ref']['fin']) if 'qp' in r else None for r in new]
        qp_d = [relerr(d['qp']['fin'], r['ref']['fin']) if d and 'qp' in d else None for r, d in zip(new, da)]
        dq = [relerr(r['ml']['fin'], r['qp']['fin']) if 'qp' in r else None for r in new]
        below = sum(1 for r, e in zip(new, dq) if e is not None and e > r['ml']['accuracy'])
        print('%-10s %3d | %5d/%5d/%5d | %8s / %8s / %8s | %8s / %8s | %8s, %d' % (
            case, len(new), sum(ok(r['ml']['code']) for r in new), sum(ok(o['ml']['code']) for o in p6),
            sum(ok(d['dp']['code']) for d in da if d), mx(dp_e), mx(dp_6), mx(dp_d), mx(qp_e), mx(qp_d),
            mx(dq), below))
        for r, o in zip(new, p6):
            if r['ml']['code'] != o['ml']['code']:
                print('      %s (sqrt(s) %.4f): code %s (6ba4b53) -> %s' % (r['tag'], r['sqrts'], o['ml']['code'],
                                                                         r['ml']['code']))
    files = sorted(glob.glob(os.path.join(work, 'mg255_*.json')))
    if files:
        print('=== 2.5.5 comparison, b and t at 1e4 GeV (the setup before 2026-11-27)')
        for f in files:
            if f.endswith('_smoke.json'):
                continue
            case = os.path.basename(f)[6:-5]
            new = json.load(open(f))
            v16 = os.path.join(REFS['v16all'], 'mg255_%s.json' % case)
            da = json.load(open(v16)) if os.path.isfile(v16) else [{}] * len(new)
            print('%-10s %3d | stable e4f %2d da7 %2d | DP vs ref e4f %.1e da7 %.1e | QP vs ref e4f %.1e da7 %.1e'
                  % (case, len(new), sum(ok(r['dp']['code']) for r in new),
                     sum(ok(d['dp']['code']) for d in da if d),
                     max(relerr(r['dp']['fin'], r['ref']['fin']) for r in new if ok(r['dp']['code'])),
                     max([relerr(d['dp']['fin'], d['ref']['fin']) for d in da if d and ok(d['dp']['code'])]
                         or [0.]),
                     max(relerr(r['qp']['fin'], r['ref']['fin']) for r in new),
                     max([relerr(d['qp']['fin'], d['ref']['fin']) for d in da if d] or [0.])))


def validate_summary(work):
    f = os.path.join(work, 'validate_v16.json')
    if not os.path.isfile(f):
        return
    recs = [('e4f03f1', json.load(open(f))),
            ('6ba4b53', json.load(open(os.path.join(REFS['pin6ba'], 'validate_v16.json')))),
            ('da7902b', json.load(open(os.path.join(REFS['v16all'], 'validate.json'))))]
    by = [dict((c['name'], c['libs']['9']) for c in r) for _, r in recs]
    print('=== validation (TIRust, 10 points): stable points, max_deviation, max_pole_deviation per record')
    print('%-12s ' % 'case' + ' | '.join('%-30s' % n for n, _ in recs))
    for name in [c['name'] for c in recs[0][1]]:
        cells = []
        for d in by:
            l = d.get(name)
            cells.append('-' if l is None else '%2s %-6s %8s %8s' % (
                l.get('stable_points'), l.get('status'),
                '%.1e' % l['max_deviation'] if l.get('max_deviation') is not None else '-',
                '%.1e' % l['max_pole_deviation'] if l.get('max_pole_deviation') is not None else '-'))
        print('%-12s ' % name + ' | '.join('%-30s' % c for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='both', choices=('pin6ba', 'v16all', 'both'))
    ap.add_argument('--work', default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    for ref in (('pin6ba', 'v16all') if a.ref == 'both' else (a.ref,)):
        compare_files(a.work, ref)
    mg255_summary(a.work)
    validate_summary(a.work)


if __name__ == '__main__':
    main()
