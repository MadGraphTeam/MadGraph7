#!/usr/bin/env python3
"""Shower one MG7 MC@NLO-Delta(-r) LHE file with the validation driver and
write a per-class audit report.

Steps (the input file is only read; its SHA-256 is checked before and after):
  1. decompress a .lhe.gz into <out>.work/ (the driver reads plain LHE);
  2. LHE audit (lhe_audit.py): tags, SCALUP/DR3, directed scales, colour,
     momentum, MG7 resolution, incoming c/b regimes, by class;
  3. shower with tests/validation/deltar/shower.cc and the locked MG7
     Pythia8 configuration. deltar_mode 3 files (DR3 field present) get
     --ceiling clamp --h-global-recoil off; other files (reference) get the
     production configuration plus the non-perturbing --ceiling audit;
  4. per-class report <out>.report.md / .json with PASS/FAIL checks.

Exit status: 0 all checks passed, 1 set-up error, 4 a check failed.

Example (from the repository root, after `source env.sh`):
  python3 -I MadGraph7/tests/validation/deltar/local_emission/continuation/run.py \\
      local_radiation/runs/dy/Events/first/events.lhe.gz --out OUT/dy_mode3 \\
      --build-dir OUT/build
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lhe_audit  # noqa: E402

DELTAR = HERE.parents[1]
DRIVER_SRC = DELTAR / 'shower.cc'
FJ = DELTAR.parents[2] / 'Template/NLO/Source/FJCORE'
LHE_FLAGS = ('tag', 'mult', 'scalup', 'q0', 'scales', 'proc_scale', 'colour', 'momentum',
             'resol', 'noscales', 'scales_nonpositive', 'beam')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build(build_dir):
    """Compile shower.cc into build_dir/shower_deltar when stale.

    The source is copied first, so the binary matches the recorded hash even
    if shower.cc changes during the compilation; files are replaced
    atomically, so concurrent runs can share build_dir.
    """
    build_dir.mkdir(parents=True, exist_ok=True)
    exe, stamp = build_dir / 'shower_deltar', build_dir / 'shower_deltar.sha256'
    src_hash = sha256(DRIVER_SRC)
    if exe.exists() and stamp.exists() and stamp.read_text().strip() == src_hash:
        return exe
    py = Path(os.environ['PYTHIA8'])
    tag = '.tmp%d' % os.getpid()
    fjo = build_dir / 'fjcore.o'
    if not fjo.exists():
        subprocess.run(['g++', '-O2', '-std=c++17', '-I' + str(FJ), '-c', str(FJ / 'fjcore.cc'),
                        '-o', str(fjo) + tag], check=True)
        os.replace(str(fjo) + tag, fjo)
    src = build_dir / ('shower%s.cc' % tag)
    shutil.copyfile(DRIVER_SRC, src)
    src_hash = sha256(src)
    try:
        subprocess.run(['g++', '-O2', '-std=c++17', '-Wall', '-I' + str(FJ),
                        '-I' + str(py / 'include'), str(src), str(fjo),
                        '-L' + str(py / 'lib'), '-Wl,-rpath,' + str(py / 'lib'), '-lpythia8',
                        '-ldl', '-o', str(exe) + tag], check=True)
    finally:
        src.unlink()
    os.replace(str(exe) + tag, exe)
    Path(str(stamp) + tag).write_text(src_hash + '\n')
    os.replace(str(stamp) + tag, stamp)
    return exe


def auto_seed(digest):
    """Reproducible Pythia seed in [1, 900000000] from the input sha256."""
    return 1 + int(digest[:12], 16) % 900000000


def read_summary(path):
    out, classes, messages, lines = {}, {}, [], path.read_text().splitlines()
    for l in lines:
        if l.startswith('optin_class '):
            parts = l.split()
            d = {}
            for kv in parts[2:]:
                k, v = kv.split('=', 1)
                try:
                    d[k] = int(v)
                except ValueError:
                    d[k] = float(v)
            classes[parts[1]] = d
        elif l.startswith('optin_message '):
            _, cls, n, msg = l.split(' ', 3)
            messages.append((cls, int(n), msg))
        elif ' = ' in l and not l.startswith(' '):
            k, v = l.split(' = ', 1)
            out[k.strip()] = v.strip()
    return out, classes, messages


def per_class_weights(csv_path, ceil_path):
    """Signed accounting per class from the driver rows (status & 3 == 0)."""
    cls = {}
    if ceil_path.exists():
        with ceil_path.open() as f:
            for r in csv.DictReader(f):
                cls[int(r['ievt'])] = r['cls']
    acc = {}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            c = cls.get(int(r['ievt']), r['sh'])
            a = acc.setdefault(c, dict(rows=0, showered=0, sum_w=0., sum_abs_w=0., n_neg=0,
                                       sum_w_neg=0., status_bits={}))
            st, w = int(r['status']), float(r['w_lhe'])
            a['rows'] += 1
            a['status_bits'][st] = a['status_bits'].get(st, 0) + 1
            if st & 3:
                continue
            a['showered'] += 1
            a['sum_w'] += w
            a['sum_abs_w'] += abs(w)
            if w < 0:
                a['n_neg'] += 1
                a['sum_w_neg'] += w
    return acc


def ceiling_stats(ceil_path):
    """Quantiles of the audited ratios by class (showered events only)."""
    keys = ('tmax_over_q', 'isr_ptkin_over_q', 'fsr_kt_over_q', 'q')
    vals = {}
    with ceil_path.open() as f:
        for r in csv.DictReader(f):
            if int(r['status']) & 3:
                continue
            d = vals.setdefault(r['cls'], {k: [] for k in keys})
            for k in keys:
                x = float(r[k])
                if x == x and (k != 'fsr_kt_over_q' or int(r['n_fsr']) > 0):
                    d[k].append(x)
    out = {}
    for c, d in vals.items():
        out[c] = {k: lhe_audit.quantiles(v, (0., .5, .9, .99, 1.)) for k, v in d.items()}
    return out


def heavy_legs(lhe_rows, ceil_path):
    """Incoming c/b legs by class: LHE-audit regime versus the shower.

    Shower codes (ceiling.csv heavy1/heavy2 for beam sides a/b): 10|id| + 1
    regular, 2 compressed, 3 frozen. A leg at the MG7 floor t = sqrt(2) m is
    'compressed' or 'regular' in the shower depending on the 8-digit rounding
    of t; Pythia forces g -> QQbar in either case.
    """
    allowed = {'regular': {1}, 'compressed': {2}, 'frozen': {3}, 'floor': {1, 2}}
    lhe = {r['ievt']: r for r in lhe_rows}
    out = {}
    with ceil_path.open() as f:
        for c in csv.DictReader(f):
            if int(c['status']) & 3:
                continue
            r = lhe.get(int(c['ievt']))
            if r is None:
                continue
            d = out.setdefault(c['cls'], dict(legs={}, mismatch=0, threshold_legs=0,
                                              first_forced=0, no_isr=0, first_unforced=0))
            for side, col in (('a', 'heavy1'), ('b', 'heavy2')):
                leg = r.get('heavy_' + side)
                code = int(c[col])
                if not leg:
                    if code:
                        d['mismatch'] += 1
                    continue
                reg = leg.split(':')[1]
                d['legs'][leg] = d['legs'].get(leg, 0) + 1
                if code % 10 not in allowed[reg] or code // 10 != {'c': 4, 'b': 5}[leg[0]]:
                    d['mismatch'] += 1
                if reg in ('floor', 'compressed'):
                    d['threshold_legs'] += 1
                    if int(c['isr_' + side]) == 0:
                        d['no_isr'] += 1
                    elif int(c['forced1_' + side]):
                        d['first_forced'] += 1
                    else:
                        d['first_unforced'] += 1
    return out


def fmt(x, p=4):
    if isinstance(x, float):
        if x != x:
            return 'nan'
        return ('%.' + str(p) + 'g') % x
    return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lhe', type=Path, help='events.lhe or events.lhe.gz (read only)')
    ap.add_argument('--out', type=Path, required=True, help='output prefix')
    ap.add_argument('--driver', type=Path, help='prebuilt shower_deltar')
    ap.add_argument('--build-dir', type=Path, help='compile shower.cc here when stale')
    ap.add_argument('--seed', type=int,
                    help='Pythia seed (default: derived from the input sha256, so runs on '
                         'different files are independent and reruns reproducible)')
    ap.add_argument('--event-seeds', action='store_true', help='per-event seeds (paired replays)')
    ap.add_argument('--mass-replay', type=Path, help='selected.csv from mass_replay.py')
    ap.add_argument('--nevents', type=int)
    ap.add_argument('--h-global-recoil', choices=['auto', 'on', 'off'], default='auto',
                    help='auto: off for deltar_mode 3 files, on (production) otherwise')
    ap.add_argument('--ceiling', choices=['auto', 'audit', 'clamp', 'veto'], default='auto',
                    help='auto: clamp for deltar_mode 3 files, audit otherwise; veto also '
                         'vetoes FSR emissions resolved above q in MG7\'s variable '
                         '(systematic study, not the production shower)')
    ap.add_argument('--max-fail-fraction', type=float, default=1e-3,
                    help='check: failed+lost events per class at most this fraction')
    ap.add_argument('--keep-lhe', action='store_true')
    ap.add_argument('driver_args', nargs='*', help='after --: extra shower.cc arguments')
    a = ap.parse_args()

    if not a.lhe.is_file():
        sys.exit('error: no input %s' % a.lhe)
    if bool(a.driver) == bool(a.build_dir):
        sys.exit('error: give exactly one of --driver or --build-dir')
    exe = a.driver.resolve() if a.driver else build(a.build_dir.resolve())
    if a.driver:
        drv_hash = 'prebuilt; shower.cc now ' + sha256(DRIVER_SRC)
    else:
        drv_hash = (a.build_dir.resolve() / 'shower_deltar.sha256').read_text().strip()
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    src_hash = sha256(a.lhe)
    if a.seed is None:
        a.seed = auto_seed(src_hash)
    work = Path(str(out) + '.work')
    work.mkdir(exist_ok=True)

    # 1. Plain LHE for the driver.
    with open(a.lhe, 'rb') as f:
        gz = f.read(2) == b'\x1f\x8b'
    if gz:
        plain = work / 'events.lhe'
        with gzip.open(a.lhe, 'rb') as fi, plain.open('wb') as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
    else:
        plain = a.lhe.resolve()

    # 2. LHE audit.
    meta, rows = lhe_audit.audit(plain, limit=a.nevents, mass_replay=a.mass_replay)
    with open(str(out) + '.lhe_audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, lhe_audit.COLUMNS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    lsum = lhe_audit.summarise(meta, rows)
    Path(str(out) + '.lhe_audit.json').write_text(json.dumps(lsum, indent=1, default=str))
    mode3 = any(r['dr3'] >= 0 for r in rows)

    # 3. Shower.
    ceiling = a.ceiling if a.ceiling != 'auto' else ('clamp' if mode3 else 'audit')
    hrec = a.h_global_recoil if a.h_global_recoil != 'auto' else ('off' if mode3 else 'on')
    cmd = [str(exe), '--lhe', str(plain), '--out', str(out), '--seed', str(a.seed),
           '--ceiling', ceiling, '--h-global-recoil', hrec]
    nb_note = 'driver default (contract)'
    cb = meta.get('contract_born_coloured_partons')
    if (cb is None or int(cb) < 0) and meta.get('n_born') is not None:
        cmd += ['--n-born', str(meta['n_born'])]
        nb_note = '%s, passed as --n-born (contract says %s)' % (meta['n_born_source'], cb)
    if a.event_seeds:
        cmd.append('--event-seeds')
    if a.nevents:
        cmd += ['--nevents', str(a.nevents)]
    cmd += a.driver_args
    with open(str(out) + '.log', 'w') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if gz and not a.keep_lhe:
        plain.unlink()
    try:
        work.rmdir()
    except OSError:
        pass
    if rc not in (0, 2):
        sys.exit('error: driver exit status %d, see %s.log' % (rc, out))

    # 4. Report.
    summ, classes, messages = read_summary(Path(str(out) + '.summary.txt'))
    ceil_csv = Path(str(out) + '.ceiling.csv')
    acc = per_class_weights(Path(str(out) + '.csv'), ceil_csv)
    qstats = ceiling_stats(ceil_csv)
    hlegs = heavy_legs(rows, ceil_csv)
    norm = float(summ['norm_factor'])
    checks = []

    def check(name, ok, detail):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))

    check('input unchanged', sha256(a.lhe) == src_hash, 'sha256 ' + src_hash[:16])
    check('driver exit status 0', rc == 0, 'exit %d' % rc)
    nfl = {f: sum(c['flags'].get(f, 0) for c in lsum['classes'].values()) for f in LHE_FLAGS}
    check('LHE audit: no flagged event', not any(nfl.values()),
          ', '.join('%s=%d' % kv for kv in nfl.items() if kv[1]) or 'none')
    if mode3:
        check('mode 3: q0 known', meta['q0'] is not None, 'q0=%s (%s)' % (meta['q0'], meta['q0_source']))
    tot_rows = sum(c['rows'] for c in acc.values())
    check('one row per event', tot_rows == int(summ['events_read']),
          '%d rows, %s read' % (tot_rows, summ['events_read']))
    sig_cls = sum(c['sum_w'] for c in acc.values()) * norm
    sig_drv = float(summ['sigma_showered_pb'].split()[0])
    check('class sums reproduce sigma', abs(sig_cls - sig_drv) <= 1e-6 * max(1., abs(sig_drv)),
          '%.6g vs %.6g pb' % (sig_cls, sig_drv))
    check('no Pythia/LHE weight sign mismatch', summ['events_weight_sign_mismatch'] == '0',
          summ['events_weight_sign_mismatch'])
    check('no bad observables (momentum, finiteness)', summ['events_bad_observables'] == '0',
          summ['events_bad_observables'])
    for c, d in sorted(classes.items()):
        check('%s: no ceiling violation' % c, d.get('violating_events', 0) == 0,
              'events=%s emissions=%s max t/q=%s' % (d.get('violating_events'),
                                                     d.get('violating_emissions'),
                                                     fmt(d.get('max_tmax_over_q', float('nan')), 7)))
        if mode3:
            check('%s: no start scale above q' % c, d.get('start_above_q_events', 0) == 0,
                  'above=%s rounding-only=%s max excess=%s' % (
                      d.get('start_above_q_events'), d.get('start_rounding_events'),
                      fmt(d.get('max_start_excess', 0.), 3)))
        bad = d['failed'] + d['lost']
        check('%s: failed+lost <= %g' % (c, a.max_fail_fraction),
              bad <= a.max_fail_fraction * d['n'],
              'failed=%d lost=%d retried=%d of %d' % (d['failed'], d['lost'], d['retried'], d['n']))
        check('%s: frozen c/b legs never radiate' % c, d.get('frozen_leg_isr', 0) == 0,
              'frozen legs=%s, their ISR=%s' % (d.get('heavy_legs_frozen'), d.get('frozen_leg_isr')))
        h = hlegs.get(c)
        if h and h['legs']:
            check('%s: c/b leg regimes, LHE audit = shower' % c, h['mismatch'] == 0,
                  'legs %s, mismatches %d' % (h['legs'], h['mismatch']))
            if h['threshold_legs']:
                check('%s: c/b legs at/below sqrt(2) m: first ISR on the leg is the forced g->QQbar' % c,
                      h['first_unforced'] == 0,
                      'legs=%d first forced=%d unforced=%d no ISR=%d' % (
                          h['threshold_legs'], h['first_forced'], h['first_unforced'], h['no_isr']))
        if ceiling == 'veto':
            check('%s: FSR resolved below q in MG7\'s variable (veto)' % c,
                  d.get('max_fsr_mgkt_over_q', 0.) <= 1. + 1e-7,
                  'max=%s vetoed=%s' % (fmt(d.get('max_fsr_mgkt_over_q', float('nan')), 7),
                                        d.get('fsr_vetoed')))
        if hrec == 'off' and c in ('W', 'F', 'H'):
            check('%s: local recoil only' % c, d.get('global_recoil_fsr', 0) == 0,
                  'global-recoil FSR=%s' % d.get('global_recoil_fsr'))

    report = dict(input=str(a.lhe), input_sha256=src_hash, driver=str(exe),
                  driver_source_sha256=drv_hash, command=cmd, n_born=nb_note,
                  mode3=mode3, ceiling=ceiling, h_global_recoil=hrec, lhe_meta=meta,
                  lhe_classes=lsum['classes'], shower_classes=classes, accounting=acc,
                  ratios=qstats, heavy_legs=hlegs, messages=messages, norm_factor=norm, checks=checks,
                  summary={k: summ.get(k) for k in ('mode_used', 'header_delta_flags',
                                                    'events_read', 'events_ok', 'events_failed',
                                                    'events_skipped_by_pythia',
                                                    'sigma_showered_pb', 'sigma_lhe_read_pb',
                                                    'optin_h_instance_seed', 'seed',
                                                    'n_born_coloured', 'pythia_version')})
    Path(str(out) + '.report.json').write_text(json.dumps(report, indent=1, default=str))

    L = ['# Shower continuation audit: %s' % a.lhe, '',
         '- input sha256 `%s`, %s events read, mode used `%s`, deltar_mode 3: %s' % (
             src_hash, summ['events_read'], summ['mode_used'], mode3),
         '- q0 = %s (%s); n_born = %s' % (meta['q0'], meta['q0_source'], nb_note),
         '- shower: `--ceiling %s --h-global-recoil %s`, seed %s%s; driver source sha256 `%s`' % (
             ceiling, hrec, a.seed, ' (event seeds)' if a.event_seeds else '',
             report['driver_source_sha256'][:40]),
         '- command: `%s`' % ' '.join(cmd), '',
         '## Checks', '', '| check | result | detail |', '|---|---|---|']
    L += ['| %s | %s | %s |' % (c['check'], 'PASS' if c['ok'] else '**FAIL**', c['detail'])
          for c in checks]
    L += ['', '## Signed accounting by class (showered rows, w_lhe)', '',
          '| class | rows | showered | sigma [pb] | sigma_abs [pb] | n_neg | neg frac (count) | neg frac (abs w) |',
          '|---|---|---|---|---|---|---|---|']
    for c, d in sorted(acc.items()):
        L.append('| %s | %d | %d | %s | %s | %d | %s | %s |' % (
            c, d['rows'], d['showered'], fmt(d['sum_w'] * norm, 6), fmt(d['sum_abs_w'] * norm, 6),
            d['n_neg'], fmt(d['n_neg'] / max(1, d['showered'])),
            fmt(abs(d['sum_w_neg']) / max(1e-300, d['sum_abs_w']))))
    tot = {k: sum(d[k] for d in acc.values()) for k in ('showered', 'sum_w', 'sum_abs_w', 'n_neg', 'sum_w_neg')}
    L.append('| all | %d | %d | %s | %s | %d | %s | %s |' % (
        tot_rows, tot['showered'], fmt(tot['sum_w'] * norm, 6), fmt(tot['sum_abs_w'] * norm, 6),
        tot['n_neg'], fmt(tot['n_neg'] / max(1, tot['showered'])),
        fmt(abs(tot['sum_w_neg']) / max(1e-300, tot['sum_abs_w']))))
    L += ['', '## Shower audit by class', '',
          '| class | n | empty | ISR | FSR | 1st FSR global | forced c/b | frozen legs (ISR on them) | compressed legs (1st ISR forced) | retried | max t/q | max ISR kT/q | max FSR MG-kT/q |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c, d in sorted(classes.items()):
        L.append('| %s | %d | %s | %s | %s | %s/%s | %s | %s (%s) | %s (%s) | %s | %s | %s | %s |' % (
            c, d['n'], d.get('empty'), d.get('isr'), d.get('fsr'), d.get('first_fsr_global'),
            d.get('first_fsr'), d.get('forced_heavy'), d.get('heavy_legs_frozen'),
            d.get('frozen_leg_isr'), d.get('heavy_legs_compressed'),
            d.get('compressed_first_forced'), d['retried'],
            fmt(d.get('max_tmax_over_q', float('nan')), 6),
            fmt(d.get('max_isr_ptkin_over_q', float('nan'))),
            fmt(d.get('max_fsr_mgkt_over_q', float('nan')))))
    L += ['', 'Quantiles (min, 50%, 90%, 99%, max) over showered events:', '',
          '| class | q [GeV] | t_max/q | ISR pT_kin/q | FSR MG-kT/q |', '|---|---|---|---|---|']
    for c, d in sorted(qstats.items()):
        L.append('| %s | %s | %s | %s | %s |' % (c, *[', '.join(fmt(x, 3) for x in d[k]) for k in
                                                  ('q', 'tmax_over_q', 'isr_ptkin_over_q', 'fsr_kt_over_q')]))
    L += ['', '## LHE audit by class', '',
          '| class | n | n_neg | q quantiles (min,50,90,99,max) | S0 ceiling rule | heavy incoming legs | MG7 resolution match | ISR pTevol(LHE emission)/q | events with tighter directed scales |',
          '|---|---|---|---|---|---|---|---|---|']
    for c, d in lsum['classes'].items():
        L.append('| %s | %d | %d | %s | %s | %s | %s | %s | %d |' % (
            c, d['n'], d['n_neg'], ', '.join(fmt(x, 3) for x in d['q_quantiles']),
            d.get('s0_rules') or '-', d['heavy_legs'] or '-', d['resol_kinds'],
            ', '.join(fmt(x, 3) for x in d['isr_ptevol_over_q']) or '-', d['n_with_tight_directed']))
    if messages:
        L += ['', '## Pythia messages by class', '']
        L += ['- %s: %d x %s' % m for m in messages]
    L += ['', 'Files: `%s.csv` (one row per event, shower.cc format), `%s.ceiling.csv` (audit per '
          'event), `%s.lhe_audit.csv`, `%s.summary.txt`, `%s.log`.' % ((out.name,) * 5)]
    Path(str(out) + '.report.md').write_text('\n'.join(L) + '\n')
    nfail = sum(not c['ok'] for c in checks)
    print('CONTINUATION_RUN %s checks=%d failed=%d report=%s.report.md' % (
        a.lhe, len(checks), nfail, out))
    sys.exit(4 if nfail else 0)


if __name__ == '__main__':
    main()
