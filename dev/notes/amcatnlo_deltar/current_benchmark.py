"""Seal checks and compact tables for the current tagged benchmark release.

campaign_snapshot.py calls this module. A release is accepted only when its
digests match pins given in SEALS or on the command line. The 21 processes that
precede the dijets are bound to one fixed set of inputs. A release that changes
any of them is refused, so a partial replacement cannot enter unnoticed.
"""
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import re

TAGS = ('mc', 'd', 'df', 'r', 'rf', 'rb', 'rho')
MERGED = ('mc', 'df', 'rb', 'rho')
NAMES = dict(mc='MC@NLO', d='Δ', df='Δ folded', r='Δr', rf='Δr folded', rb='Δr best', rho='Δρ')
SCALES = ('20', '30', '45')
NOMINAL = '30'
FROZEN = 'wwbb'
DIJET = 'jj'
SEALS = {
    'ee7578e3f447ab1ab7': dict(
        tag='w105',
        files='58700d27d8693452d1ba90b6fad0d23a91608c6eebc0cb2a8aa1bd152781b0ea',
        proof='629d27897cd5e9497bb56c4f345aeb58b0532bae62cff2554be510c87c398b57',
        approval='5a2600f9a0dc0c1a77fffea63d5784740b26eb6a24f1fc9dd32fa67a51e6a8d4'),
}
# One input model. Changing a digest means reviewing the text of the report too.
MODEL = dict(
    processes='334559b32c561bdd1640903a1a1913bb338035a99e5a4f18d9ae1450edbcd9bf',
    frozen='f0ebc1ad84227db17028d1a897cb9cc71376797992dff82bb4f16a04ab143a7d',
    frozen_files='5ddd35830153f772d23850d5f103bf35093c676a93dd259db3d1a48a2e5919bf',
    receipt='b12cfa052674862737',
    receipt_sha256='44f74d59d2873aadf9cbab1698b7ea6276c69693e1c979d70371ea53fe2aa4e6',
    fixed_order='53be606bc57ce61c6a83ffe225d90f90f11ec9fa11882a50760723d64457bae6',
    dijet_fo='267c860b019e37682142c084393f8971496072e4becd0a48e9e920149d6b1c16',
    dijet_grid='e1ad3115d9bc36f4cdf43268138ab6c2efb9a4803bff376f493c85260181213e',
    w_merged='0ce7f97672498b0f462a2c905763a52ffe16bb99bf7ef110c193868ed25c5e8e',
)
FIELDS = ('key', 'born_jets', 'fiducial', 'aliases', 'rows', 'fo', 'fo_metadata', 'generation')
UNITS = {'μb': 1e6, 'nb': 1e3, 'pb': 1., 'fb': 1e-3}
UNIT = dict(bb='μb', jj='μb', wwz='fb', zzz='fb', ttz='fb',
            **dict.fromkeys(('wp', 'z', 'wpj', 'zj', 'zjj', 'wpjj'), 'nb'))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def close(a, b, rel=1e-9, floor=1e-9):
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=floor)


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def number(v, n=0):
    return f'{float(v):,.{n}f}'.replace('-', '−')


def places(e, digits=2):
    return max(0, digits - 1 - math.floor(math.log10(e))) if e > 0 else 2


def pm(v, e, scale=1.):
    """Value and error, with two significant digits on the error."""
    v, e = float(v) / scale, float(e) / scale
    check(math.isfinite(v) and math.isfinite(e) and e >= 0, 'Invalid estimate')
    n = places(e)
    return number(v, n) + ' ± ' + number(e, n)


def signed(v, e, scale=1.):
    text = pm(v, e, scale)
    return text if text[0] == '−' or not float(v) else '+' + text


def small_pct(v, e):
    """Percentages. A zero count has no symmetric counting error."""
    return '0' if not v and not e else pm(v, e)


# Seals and provenance

def locate(stage):
    """Return the manifests and state of a registered tag or an unregistered stage."""
    check(stage.is_dir() and not stage.is_symlink(), 'Missing release directory')
    if stage.name == 'web':
        snap, registered = stage.parent / 'snap', False
    else:
        snap, registered = stage.parent.parent / 'manifests' / stage.name, True
    check(snap.is_dir(), 'Missing manifest directory')
    return snap, registered


def listing(path):
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        check(re.fullmatch('[0-9a-f]{64}  [^/].*', line), 'Malformed digest list')
        name = line[66:].removeprefix('./')
        check('..' not in Path(name).parts and name not in result, 'Unsafe or repeated path')
        result[name] = line[:64]
    return result


def verify_tree(root, expected, label):
    seen = set()
    for path in root.rglob('*'):
        check(not path.is_symlink(), label + ' contains a link')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            check(expected.get(name) == digest(path.read_bytes()), f'{label} digest: {name}')
            seen.add(name)
    check(seen == set(expected), label + ' is incomplete')


def seal(stage, revision, pins):
    """Compare a release with exact pins. Nothing is inferred from the release itself."""
    snap, registered = locate(stage)
    known = SEALS.get(revision, {})
    pins = {k: v for k, v in pins.items() if v}
    for k, v in pins.items():
        check(k not in known or known[k] == v, f'Pin {k} contradicts the recorded seal')
    pins = {**pins, **known}
    check({'files', 'proof'} <= set(pins) and (known or pins.get('revision') == revision),
          'Unlisted release. Supply its revision, file-list and proof digests.')
    raw = (snap / 'files.sha256').read_bytes()
    check(digest(raw) == pins['files'], 'File-list seal')
    verify_tree(stage, listing(snap / 'files.sha256'), 'Release')
    proof_raw = (snap / 'jj-proof.json').read_bytes()
    check(digest(proof_raw) == pins['proof'], 'Proof seal')
    proof = json.loads(proof_raw)
    check(proof['revision'] == revision and proof['files'] == pins['files']
          and proof['pdf'] == digest((stage / 'deltar_benchmark.pdf').read_bytes())
          and proof['server'] == digest((snap / 'server.sha256').read_bytes()), 'Proof does not describe this release')
    state = 'unsigned'
    tag = stage.name if registered else stage.parent.name
    if registered:
        check('tag' not in known or known['tag'] == tag, 'Seal belongs to another tag')
    approval = snap / 'jj-approval.sha256'
    if registered and pins.get('approval'):
        check(digest(approval.read_bytes()) == pins['approval'], 'Approval seal')
        verify_tree(snap / 'jj-approval', listing(approval), 'Approval')
        record = read(snap / 'jj-approval/authorization.json')
        check(record['tag'] == tag and record['proof'] == pins['proof'], 'Approval of another release')
        state = 'approved'
    return snap, proof, dict(tag=tag, state=state, files=pins['files'], proof=pins['proof'],
                             approval=pins['approval'] if state == 'approved' else None)


def lineage(snap, proof, cache):
    """Follow the sealed chain back to the receipt of the unmerged samples."""
    update, wfx = read(snap / 'update-proof.json'), read(snap / 'wfx-proof.json')
    check(proof['base'] == update['revision'] and update['base'] == wfx['revision']
          and wfx['base'] == MODEL['receipt'], 'Release ancestry')
    raw = (cache / (MODEL['receipt'] + '.json')).read_bytes()
    check(digest(raw) == MODEL['receipt_sha256'], 'Sample receipt')
    receipt = json.loads(raw)
    check(receipt['release'] == MODEL['receipt'], 'Wrong sample receipt')
    check((snap / 'fo-snapshot.sha256').read_text().strip() == MODEL['fixed_order'], 'Fixed-order input model')
    return receipt


def content(processes, keys):
    data = {k: {f: processes[k].get(f) for f in FIELDS} for k in keys}
    return digest(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(',', ':')).encode())


def input_model(stage, meta):
    processes = meta['processes']
    older = [k for k in processes if k != DIJET]
    check(DIJET in processes and len(older) == 21, 'Process set')
    check(content(processes, older) == MODEL['processes'], 'Unmerged input model changed')
    check(content(processes, [FROZEN]) == MODEL['frozen'], 'Frozen W⁺W⁻bb̄ results changed')
    files = sorted([*stage.glob('tables/wwbb-*.csv'), *stage.glob('hwu/wwbb-*.HwU'), stage / 'panels/wwbb.json'],
                   key=lambda f: f.relative_to(stage).as_posix())
    lines = ''.join(f'{digest(f.read_bytes())}  {f.relative_to(stage).as_posix()}\n' for f in files)
    check(digest(lines.encode()) == MODEL['frozen_files'], 'Frozen W⁺W⁻bb̄ tables changed')
    jj = processes[DIJET]
    fid = jj['fiducial']
    check(fid['algorithm'] == 'kt' and fid['radius'] == .7 and fid['rank'] == 2 and fid['strict'] is True
          and fid['rapidity'] is None and (fid['lead'], fid['second']) == (100, 75), 'Dijet selection')
    check(not jj['aliases'] and jj['fo']['aggregate_sha256'] == MODEL['dijet_fo'], 'Dijet reference')
    check(set(jj['rows']) | set(jj['pending']) == set(TAGS) and not set(jj['rows']) & set(jj['pending']),
          'Dijet availability')
    for m, r in jj['rows'].items():
        setup = meta['shower_setup']['unmerged']['rows']['jj_' + m]
        check(r['inner'] == 40 and r['outer'] == (50 if m == 'rho' else None), 'Dijet generation cut')
        check(setup['provider']['grid'] == MODEL['dijet_grid'] and setup['provider']['flavours'] == 5
              and setup['events'] == r['all_events'], 'Dijet shower inputs')
        check(counted(r), 'Dijet rate normalization')
    check(meta['unique'] == 135 + len(jj['rows']) and meta['fo_ready'] == 22, 'Sample count')
    check(meta['events'] == sum(r['all_events'] for p in processes.values() for m, r in p['rows'].items()
                                if m not in p['aliases']), 'Event count')


def counted(r):
    """Signed rate and its error from the written and selected counts."""
    n, s, neg = r['all_events'], r['selected'], r['selected_neg']
    net = s - 2 * neg
    if not 0 <= neg <= s <= n:
        return False
    error = math.hypot(r['J_pb'] * math.sqrt((s - net ** 2 / n) / (n * (n - 1))), r['dJ_pb'] * net / n)
    return close(r['fiducial_pb'], r['J_pb'] * net / n) and close(r['fiducial_se_pb'], error, 1e-6)


# Tables

def state_of(p, m):
    if m in p['aliases']:
        return 'shared'
    return 'yes' if m in p['rows'] else 'pending'


def selection(p):
    f = p['fiducial']
    if not f:
        return 'inclusive'
    if p['key'] == DIJET:
        return f"> {f['lead']:.0f}, > {f['second']:.0f}"
    check(f == dict(rank=p['born_jets'], threshold=20, algorithm='kt', radius=.7), 'Jet selection')
    return ('j₁' if f['rank'] == 1 else 'j₂') + f" ≥ {f['threshold']}"


def cell(p, m, func):
    kind = state_of(p, m)
    return dict(kind=kind, text=func(p['rows'][m]) if kind == 'yes' else '= Δr best' if kind == 'shared' else 'pending')


def benchmark(meta):
    processes = meta['processes']
    order = [k for g in meta['groups'] for k in g if k != DIJET] + [DIJET]
    check(set(order) == set(processes) and len(order) == len(processes), 'Process order')
    rows = []
    for k in order:
        p = processes[k]
        unit = UNIT.get(k, 'pb')
        s = UNITS[unit]
        counts = {r['all_events'] for r in p['rows'].values()}
        check(len(counts) == 1, k + ' event counts differ between methods')
        for m, r in p['rows'].items():
            check(m in p['aliases'] or counted(r), k + ' rate normalization')
        f = p['fo']
        group = 'dijet' if k == DIJET else 'frozen' if k == FROZEN else 'jet' if p['fiducial'] else 'inclusive'
        rows.append(dict(
            key=k, label=p['label'], unit=unit, group=group, events=number(counts.pop()), selection=selection(p),
            fo=pm(f['fiducial_pb'], f['fiducial_se_pb'], s),
            scale=f"{number(f['scale_low_pb'] / s, places(f['fiducial_se_pb'] / s))} to "
                  f"{number(f['scale_high_pb'] / s, places(f['fiducial_se_pb'] / s))}",
            fo_cpu=hours(f['cpu_s']),
            rate=[cell(p, m, lambda r: pm(r['fiducial_pb'], r['fiducial_se_pb'], s)) for m in TAGS],
            file=[cell(p, m, lambda r: number(100 * r['all_neg'] / r['all_events'], 3)) for m in TAGS],
            selected=[cell(p, m, lambda r: number(100 * r['selected_neg'] / r['selected'], 2)) for m in TAGS],
            cpu=[cell(p, m, lambda r: hours(r['cpu_s'])) for m in TAGS],
            cost=[cell(p, m, lambda r: sig(r['cpu_per_effective_s'])) for m in TAGS]))
        for m, r in p['rows'].items():
            stages = math.fsum(r[x] for x in ('grid_cpu_s', 'integrate_cpu_s', 'generate_cpu_s', 'shower_cpu_s'))
            net = r['selected'] - 2 * r['selected_neg']
            check(close(stages, r['cpu_s'], 1e-6) and close(r['cpu_per_effective_s'], r['cpu_s'] * r['selected'] / net ** 2, 1e-6),
                  k + ' CPU accounting')
    return rows


def sig(v, n=3):
    """Three significant digits without scientific notation."""
    v = float(v)
    return number(v, max(0, n - 1 - math.floor(math.log10(v)))) if v > 0 else '0'


def hours(seconds):
    return sig(seconds / 3600)


def detail(r):
    """Selected sign fraction with its exact 68.3% binomial interval."""
    return dict(counts=number(r['selected_neg']) + ' / ' + number(r['selected']),
                interval=f"{number(100 * r['selected_neg'] / r['selected'], 2)} "
                         f"[{number(r['selected_neg_low_pct'], 2)}, {number(r['selected_neg_high_pct'], 2)}]")


def spread(rows):
    values = sorted(100 * r['fiducial_se_pb'] / r['fiducial_pb'] for r in rows)
    low, high = number(values[0]), number(values[-1])
    return low if low == high else low + '–' + high


def dijets(folder, meta):
    p = meta['processes'][DIJET]
    s = 1e6
    lines = table(folder / 'tables/jj-thresholds.csv')

    def window(arm, kind, low, high=''):
        r, = [r for r in lines if r['arm'] == arm and r['rank'] == '2' and r['kind'] == kind
              and float(r['lower_exclusive']) == low and r['upper_inclusive'] == high]
        return r
    spans = [('below', 75, '100.0'), ('above', 100, ''), ('above', 75, '')]
    first = [window('jj_mc', *x) for x in spans]
    check(close(first[2]['fo_pb'], p['fo']['fiducial_pb']), 'Dijet reference rate')
    check(close(float(first[0]['fo_pb']) + float(first[1]['fo_pb']), first[2]['fo_pb']), 'Fixed-order interval sum')
    windows = [['Fixed order'] + [pm(r['fo_pb'], r['fo_se_pb'], s) for r in first],
               ['Scale range'] + [number(float(r['fo_scale_min_pb']) / s, 3) + ' to ' + number(float(r['fo_scale_max_pb']) / s, 3)
                                  for r in first]]
    rates = []
    for m in TAGS:
        cuts = '40 → 50' if m == 'rho' else '40'
        if m not in p['rows']:
            windows.append([NAMES[m]] + ['pending'] * 3)
            rates.append([NAMES[m], cuts] + ['pending'] * 4)
            continue
        r = p['rows'][m]
        found = [window('jj_' + m, *x) for x in spans]
        check(close(found[2]['matched_pb'], r['fiducial_pb']) and int(found[2]['events']) == r['selected']
              and close(float(found[0]['matched_pb']) + float(found[1]['matched_pb']), r['fiducial_pb']), 'Dijet intervals')
        windows.append([NAMES[m]] + [pm(x['matched_pb'], x['matched_se_pb'], s) for x in found])
        d = detail(r)
        rates.append([NAMES[m], cuts, pm(r['fiducial_pb'], r['fiducial_se_pb'], s), d['counts'], d['interval'],
                      number(100 * r['H_events'] / r['all_events'], 2)])
    ctl, nominal = window('jj_df_c30h0', 'above', 75), window('jj_df', 'above', 75)
    path = folder / 'tables/jj-seed-check.csv'   # absent before w105
    seeds = {r['role']: r for r in table(path)} if path.exists() else {}
    return dict(rates=rates, windows=windows, pending=[NAMES[m] for m in TAGS if m not in p['rows']],
                ready=len(p['rows']), relative=spread(p['rows'].values()), events=number(next(iter(p['rows'].values()))['all_events']),
                born=pm(p['fo']['born_fiducial_pb'], p['fo']['born_fiducial_se_pb'], s),
                control=[pm(nominal['matched_pb'], nominal['matched_se_pb'], s), pm(ctl['matched_pb'], ctl['matched_se_pb'], s)],
                fo_control=[pm(nominal['fo_pb'], nominal['fo_se_pb'], s), pm(ctl['control_pb'], ctl['control_se_pb'], s)],
                seed=[number(100 * int(seeds[x]['neg']) / int(seeds[x]['N']), 2) for x in ('production', 'control')] if seeds else [])


def moments(unit, unit_error, n, first, second):
    """Estimate, event variance and normalization variance of a signed sum.

    Each hard event contributes unit = J/N times its mean acceptance over the
    shower repeats. first and second sum these means and their squares.
    """
    value = unit * first
    return value, unit ** 2 * n / (n - 1) * (second - first ** 2 / n), (unit_error * first) ** 2


def combine(parts):
    return tuple(math.fsum(p[i] for p in parts) for i in range(3))


def error(m):
    return math.sqrt(m[1] + m[2])


def contrast(a, b, shared):
    """Difference and ratio a/b of two merged rates given per multiplicity.

    shared lists the multiplicities for which both use the same hard events and
    showers. That part cancels in the difference. In the ratio its derivative
    is (1 - R)/B. The ratio error is a first-order expansion.
    """
    ta, tb = combine(a), combine(b)
    var = lambda m: m[1] + m[2]
    ratio = ta[0] / tb[0]
    own = [i for i in range(len(a)) if i not in shared]
    diff = math.fsum(var(a[i]) + var(b[i]) for i in own)
    rel = math.fsum(var(a[i]) + ratio ** 2 * var(b[i]) for i in own) + math.fsum(
        (1 - ratio) ** 2 * var(a[i]) for i in shared)
    return ta[0] - tb[0], math.sqrt(diff), ratio, math.sqrt(rel) / abs(tb[0])


def merged_table(views, unit, labels, available):
    """views[q][method] holds moments, counts and published values per multiplicity."""
    rows, parts, contrasts, cost = [], [], [], []
    for q in SCALES:
        for m in MERGED:
            if m not in available:
                rows.append([NAMES[m], q] + ['pending'] * 5)
                continue
            v = views[q][m]
            t = combine(v['parts'])
            check(close(t[0], v['published'][0]) and close(math.sqrt(t[1]), v['published'][1], 1e-6)
                  and close(math.sqrt(t[2]), v['published'][2], 1e-6), 'Merged rate')
            counts = 100 * v['negative'] / v['accepted']
            check(close(counts, v['count'][0], 1e-7), 'Merged count fraction')
            effective = t[0] ** 2 / math.fsum(v['squares'])
            rows.append([NAMES[m], q, pm(t[0], error(t), unit), small_pct(v['mass'][0], math.hypot(*v['mass'][1:])),
                         small_pct(v['count'][0], v['count'][1]), number(v['h_share'], 2), number(effective)])
    pairs = [('df', 'mc'), ('rb', 'mc'), ('rho', 'mc'), ('rb', 'df'), ('rho', 'df'), ('rho', 'rb')]
    for a, b in pairs:
        if a not in available or b not in available:
            contrasts.append([NAMES[a] + ' − ' + NAMES[b], 'pending', 'pending', '—'])
            continue
        va, vb = views[NOMINAL][a], views[NOMINAL][b]
        shared = [0] if (a, b) == ('rho', 'rb') else []
        for i in shared:
            check(va['ids'][i] == vb['ids'][i] and va['parts'][i] == vb['parts'][i], 'Shared zero-jet sample')
        for i in range(len(va['ids'])):
            check(i in shared or va['ids'][i] != vb['ids'][i], 'Unexpected shared sample')
        d, se, r, sr = contrast(va['parts'], vb['parts'], shared)
        contrasts.append([NAMES[a] + ' − ' + NAMES[b], signed(d, se, unit), pm(r, sr), 'shared' if shared else 'independent'])
    for m in MERGED:
        if m not in available:
            parts.append([NAMES[m]] + ['pending'] * len(labels))
            cost.append([NAMES[m]] + ['pending'] * 5)
            continue
        v = views[NOMINAL][m]
        parts.append([NAMES[m]] + [pm(x[0], error(x), unit) for x in v['parts']])
        c = v['cpu']
        cost.append([NAMES[m]] + [hours(c[x]) for x in ('grid', 'integrate', 'generate', 'shower')] + [hours(math.fsum(c.values()))])
    events = [[NAMES[m]] + ([number(n) for n in views[NOMINAL][m]['events']] if m in available else ['pending'] * len(labels))
              for m in MERGED]
    return dict(rows=rows, parts=parts, contrasts=contrasts, cpu=cost, events=events, labels=labels,
                pending=[NAMES[m] for m in MERGED if m not in available])


def merged_w(folder, meta):
    page = meta['fxfx']['wfx']
    over = meta['merged_process']
    check(over['matching'] == 'ordinary' and over['state'] == 'complete' and not over['private_partial']
          and page['copies']['ordinary']['manifest_sha256'] == MODEL['w_merged']
          and over['diagnostic']['matching'] == 'native', 'W⁺ matching copy')
    raw = {(r['method'], int(r['njets']), r['cut_GeV']): r for r in table(folder / 'tables/wfx-ordinary-rates.csv')}
    check(len(raw) == 36, 'W⁺ merged roster')
    views = {q: {} for q in SCALES}
    for q in SCALES:
        for m in MERGED:
            rs = [raw[m, n, q] for n in range(3)]
            parts, squares = [], []
            for r in rs:
                n = int(r['events'])
                f = {k: float(r[k]) for k in ('J_pb', 'dJ_pb', 'acc_pos_s1', 'acc_neg_s1', 'acc_pos_s2', 'acc_neg_s2')}
                check(int(r['repeats']) == 4 and int(r['lost']) == 0, 'W⁺ shower repeats')
                x = moments(f['J_pb'] / n, f['dJ_pb'] / n, n, f['acc_pos_s1'] - f['acc_neg_s1'], f['acc_pos_s2'] + f['acc_neg_s2'])
                for a, b in zip(x, ('post_est_pb', 'post_event_var_pb2', 'post_norm_var_pb2')):
                    check(close(a, r[b], 1e-6), 'W⁺ rate moments')
                parts.append(x)
                squares.append((f['J_pb'] / n) ** 2 * (f['acc_pos_s2'] + f['acc_neg_s2']))
            row = over['rows'][q][m]
            weights = [(float(r['J_pb']) / int(r['events']), float(r['acc_pos_s1']), float(r['acc_neg_s1'])) for r in rs]
            mass = 100 * math.fsum(w * b for w, a, b in weights) / math.fsum(w * (a + b) for w, a, b in weights)
            accepted = sum(int(r['accepted']) for r in rs)
            negative = 4 * math.fsum(float(r['acc_neg_s1']) for r in rs)
            h = 4 * math.fsum(float(r['h_acc_pos_s1']) + float(r['h_acc_neg_s1']) for r in rs)
            check(close(mass, row['mass'][0], 1e-7) and accepted == row['accepted'] and close(negative, row['negative']), 'W⁺ signs')
            hard = [r['sha256'] for r in rs]
            views[q][m] = dict(parts=parts, squares=squares, published=row['signed'], negative=row['negative'], accepted=accepted,
                               count=row['count'], mass=row['mass'], h_share=100 * h / accepted, ids=hard,
                               events=[int(r['events']) for r in rs],
                               cpu={x: math.fsum(p['cpu_s'][x] for p in row['parts']) for x in ('grid', 'integrate', 'generate', 'shower')})
    return merged_table(views, 1e3, ['0 jets', '1 jet', '2 jets'], MERGED)


def merged_top(folder, meta, snap):
    receipt = read(snap / 'ttfx-receipt.json')
    for name, h in receipt['files'].items():
        check(digest((folder / name).read_bytes()) == h, 'Top-pair payload ' + name)
    doc = read(folder / 'ttfx.json')
    summary = meta['ttfx_summary']
    check(not doc['fixture'] and not summary['fixture'] and doc['matching'] == 'ordinary'
          and doc['bundle']['manifest_sha256'] == summary['manifest_sha256'] == receipt['manifest']
          and doc['bundle']['receipt_sha256'] == receipt['verification'], 'Top-pair matching copy')
    available = doc['methods']
    check(set(available) <= set(MERGED) and available == summary['methods'], 'Top-pair methods')
    raw = {(r['method'], r['njets'], r['cut_GeV']): r for r in table(folder / 'tables/ttfx-rates.csv')}
    views = {q: {} for q in SCALES}
    for q in SCALES:
        for m in available:
            parts, squares, accepted, negative, h = [], [], 0, 0., 0
            both = raw[m, '0+1', q]
            for n in ('0', '1'):
                r, sample = doc['rates'][q][m][n], doc['samples'][m][n]
                check(sample['R'] == 4 and r['lost'] == 0, 'Top-pair shower repeats')
                size = sample['N']
                pos, neg, pos2, neg2 = r['signs']
                x = moments(sample['J'] / size, sample['dJ'] / size, size, pos - neg, pos2 + neg2)
                check(all(close(a, b, 1e-6) for a, b in zip(x, r['post'])), 'Top-pair rate moments')
                parts.append(x)
                squares.append((sample['J'] / size) ** 2 * (pos2 + neg2))
                accepted += r['accepted']
                negative += 4 * neg
                h += r['h']['post'][0]
            check(accepted == int(both['accepted']) and h == int(both['h_post']), 'Top-pair counts')
            row = lambda a: [float(both[a + '_pct']), float(both[a + '_se_pct'])]
            views[q][m] = dict(parts=parts, squares=squares, negative=negative, accepted=accepted,
                               published=[float(both[k]) for k in ('post_pb', 'post_event_se_pb', 'post_norm_se_pb')],
                               count=row('neg_event'), mass=row('neg_abs_weight'), h_share=100 * h / accepted,
                               ids=[doc['samples'][m][n]['parent'] for n in ('0', '1')],
                               events=[doc['samples'][m][n]['N'] for n in ('0', '1')],
                               cpu=dict(shower=math.fsum(doc['cpu'][m][n]['shower'][q] for n in ('0', '1')),
                                        **{x: math.fsum(doc['cpu'][m][n][x] for n in ('0', '1')) for x in ('grid', 'integrate', 'generate')}))
    return dict(merged_table(views, 1., ['0 jets', '1 jet'], available), manifest=receipt['manifest'])


SPECTRA = ('sqrt_d01', 'sqrt_d12')


def spectra(folder, meta):
    """Signed bin integrals of the two kT resolutions at the nominal merging scale."""
    out = []
    wfx = [r for r in table(folder / 'tables/wfx-ordinary-histograms.csv')
           if r['cut_GeV'] == NOMINAL and r['observable'] in SPECTRA and r['arm'] == 'official' and r['flow'] == 'bin']
    groups = {}
    for r in wfx:
        groups.setdefault((r['observable'], r['method'], int(r['bin'])), []).append(r)
    for (obs, m, b), rs in groups.items():
        check(sorted(r['njets'] for r in rs) == ['0', '1', '2'] and len({(r['low'], r['high']) for r in rs}) == 1, 'W⁺ spectrum')
        out.append(dict(process='w', observable=obs, method=m, bin=b, low=rs[0]['low'], high=rs[0]['high'],
                        pb=math.fsum(float(r['est_pb']) for r in rs),
                        event_se_pb=math.sqrt(math.fsum(float(r['event_var_pb2']) for r in rs)),
                        norm_se_pb=math.sqrt(math.fsum(float(r['norm_var_pb2']) for r in rs))))
    for r in table(folder / 'tables/ttfx-histograms.csv'):
        if r['njets'] == '0+1' and r['cut_GeV'] == NOMINAL and r['observable'] in SPECTRA and r['flow'] == 'bin':
            out.append(dict(process='tt', observable=r['observable'], method=r['method'], bin=int(r['bin']), low=r['low'],
                            high=r['high'], pb=float(r['est_pb']), event_se_pb=float(r['event_se_pb']),
                            norm_se_pb=float(r['norm_se_pb'])))
    rank = {m: i for i, m in enumerate(MERGED)}
    out.sort(key=lambda r: (r['process'] == 'tt', r['observable'], rank[r['method']], r['bin']))
    check(out and all(math.isfinite(r['pb']) for r in out), 'Resolution spectra')
    return out


def recoil(folder):
    """Paired effect of the shower inputs on low boson recoil, a limitation of the unmerged set."""
    rows = {(r['process'], r['method']): r for r in table(folder / 'tables/beam-continuation-recoil.csv')
            if r['id'].endswith('-01-1') and float(r['low']) == 0 and float(r['high']) == 2}
    return [[dict(wp='W⁺', z='Z', h='H')[k]] + [signed(rows[k, m]['relative_pct'], rows[k, m]['relative_se_pp'])
            for m in ('mc', 'df', 'rb')] for k in ('wp', 'z', 'h')]


def current(folder, meta, snap, status):
    rows = benchmark(meta)
    jj = meta['processes'][DIJET]
    return dict(seal=status, rows=rows, matched=meta['unique'], expected=135 + len(TAGS), aliases=12,
                fixed_order=meta['fo_ready'], events=number(meta['events']), dijet=dijets(folder, meta),
                pending=len(jj['pending']), w=merged_w(folder, meta), top=merged_top(folder, meta, snap),
                recoil=recoil(folder), method_names=[NAMES[m] for m in TAGS])
