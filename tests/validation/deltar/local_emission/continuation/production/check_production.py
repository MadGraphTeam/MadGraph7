#!/usr/bin/env python3
"""Production Pythia8 settings of MG7 for deltar_mode = 3 versus the tested
two-instance continuation.

The tested continuation (../run.py) showers S0 events with the production
settings and W/F events in a second Pythia8 instance with
TimeShower:globalRecoil = off. Production MG7 (mcatnlo_shower.pythia8_settings)
uses one instance: globalRecoil = off for a colour-singlet Born, and
TimeShower:nPartonsInBorn = n for a coloured Born, so that Pythia8 itself
gives W/F events (n + 1 coloured partons) local recoil.

For each event file (read only):
  1. contracts: the one recorded in the header, read as production reads it
     (MatchingContract.from_banner), and the one the current code derives
     from the events (contract_from_generation, scanning every event);
  2. the production settings of pythia8_settings for the derived contract;
     their locked values are compared with those the driver verified;
  3. showers with the validation driver shower.cc, all with --event-seeds
     and the same seed:
       ref    the tested continuation: --ceiling clamp --h-global-recoil off
       prod   one instance, default loop (no hooks), production globalRecoil
              and nPartonsInBorn
       audit  prod with the non-perturbing --ceiling audit, for the per-event
              emission record (.ceiling.csv)
       old    control: one instance with the settings before deltar_mode was
              recorded (globalRecoil on, nPartonsInBorn of the header)
  4. byte comparison of the event rows (prod, old vs ref) and of the emission
     records (audit vs ref, all columns except the instance), by class.

Exit status 0 if prod and audit reproduce ref exactly for every file, 4
otherwise, 1 on a set-up error.

Example (from the workspace root, after `source env.sh`):
  python3 MadGraph7/tests/validation/deltar/local_emission/continuation/production/check_production.py \\
      --driver BUILD/shower_deltar --out OUT \\
      local_radiation/runs/dy_anchor/Events/first/events.lhe.gz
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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MG7 = HERE.parents[5]
sys.path.insert(0, str(MG7))
import madgraph.various.banner as banner_mod  # noqa: E402
import madgraph.various.mcatnlo_shower as mcatnlo_shower  # noqa: E402
from madgraph.various.shower_card import ShowerCard  # noqa: E402

KINDS = {0: 'S0', 1: 'W', 2: 'F'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def classes(path):
    """Class (S0, W, F, S, H or ?) of every event of a plain LHE file."""
    out, block = [], None
    with open(path, errors='replace') as f:
        for line in f:
            s = line.lstrip()
            if s.startswith('<event'):
                block = None
            elif s.startswith('#aMCatNLO'):
                d = s.split()
                if 'DR3' in d:
                    block = KINDS.get(int(d[d.index('DR3') + 1]), '?')
                else:
                    block = {'1': 'S', '2': 'H'}.get(d[1], '?')
            elif s.startswith('</event'):
                out.append(block or '?')
    return out


def production_settings(lhe, banner):
    """(recorded contract, derived contract, pythia8_settings, scan)."""
    recorded = mcatnlo_shower.MatchingContract.from_banner(banner)
    run_card = banner.charge_card('run_card')
    derived = mcatnlo_shower.contract_from_generation(
        None, run_card, None, [str(lhe)], fks_params='')
    scan = mcatnlo_shower.scan_events(str(lhe), max_per_file=10**9)
    full = scan.continuation_born_multiplicity()
    mc_masses = {}
    for line in (dict.get(banner, 'montecarlomasses', '') or '').split('\n'):
        if line.split():
            pdg, mass = line.split()[:2]
            mc_masses[int(pdg)] = float(mass.lower().replace('d', 'e'))
    masses = {}
    for pdg in (6, 23, 24, 25):
        try:
            masses[pdg] = float(banner.get_detail('param_card', 'mass', pdg).value)
        except Exception:
            pass
    run = {'nevents': 1, 'nevents_total': 1, 'event_norm': 'average',
           'mc_masses': mc_masses, 'masses': masses, 'widths': {},
           'pdf': ('internal', None, False), 'seed': 1}
    installation = mcatnlo_shower.Pythia8Installation(os.environ['PYTHIA8'])
    settings = mcatnlo_shower.pythia8_settings(derived, ShowerCard(), run,
                                               installation)
    return recorded, derived, settings, scan, full


def verified(summary):
    """{key: actual value} of the locked settings verified by the driver."""
    out, on = {}, False
    for line in Path(summary).read_text().splitlines():
        if line.startswith('locked_settings'):
            on = True
            continue
        if on and not line.startswith('  '):
            on = False
        if on and '=' in line and '(' in line:
            key = line.split('=', 1)[0].strip()
            out[key] = line[line.index('(') + 1:line.index(')')]
    return out


def rows(path, drop=()):
    with open(path) as f:
        r = list(csv.reader(f))
    keep = [i for i, c in enumerate(r[0]) if c not in drop]
    return r[0], [[x[i] for i in keep] for x in r[1:]]


def compare(a, b, cls, drop=()):
    ha, ra = rows(a, drop)
    hb, rb = rows(b, drop)
    diff = Counter()
    for i in range(max(len(ra), len(rb))):
        if i >= len(ra) or i >= len(rb) or ra[i] != rb[i]:
            diff[cls[i] if i < len(cls) else '?'] += 1
    return {'identical_rows': ha == hb and not diff and len(ra) == len(rb),
            'rows': [len(ra), len(rb)], 'differing_rows': dict(diff)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lhe', nargs='+', type=Path, help='mode-3 events.lhe(.gz)')
    ap.add_argument('--driver', type=Path, required=True,
                    help='shower_deltar built from tests/validation/deltar/shower.cc')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--nevents', type=int)
    ap.add_argument('--seed', type=int, default=20261216)
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--keep-lhe', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report, ok = {'driver': str(a.driver), 'driver_sha256': sha256(a.driver),
                  'seed': a.seed, 'nevents': a.nevents, 'files': {}}, True

    for lhe in a.lhe:
        tag = lhe.parts[-4] if len(lhe.parts) >= 4 else lhe.stem
        before = sha256(lhe)
        work = a.out / tag
        work.mkdir(exist_ok=True)
        plain = work / 'events.lhe'
        if lhe.suffix == '.gz':
            with gzip.open(lhe, 'rb') as fi, plain.open('wb') as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
        else:
            shutil.copyfile(lhe, plain)
        banner = banner_mod.Banner(str(plain))
        entry = {'input': str(lhe), 'sha256': before}
        try:
            recorded, derived, settings, scan, full = production_settings(plain, banner)
        except mcatnlo_shower.ShowerInterfaceError as error:
            entry['refused'] = str(error)
            report['files'][tag] = entry
            ok = False
            continue
        locked = dict((s.key, s.value) for s in settings.locked())
        n_born = int(locked['TimeShower:nPartonsInBorn'])
        recoil = locked['TimeShower:globalRecoil']
        old_n = recorded['born_coloured_partons']
        entry.update(
            recorded_contract={k: recorded[k] for k in (
                'deltar_mode', 'born_coloured_partons', 'scanned_events')},
            derived_contract={k: derived[k] for k in (
                'deltar_mode', 'born_coloured_partons', 'scanned_events')},
            full_scan={'events': scan.nevents, 'born': full[0],
                       'problems': full[1],
                       'labels': sorted([list(x) for x in scan.labels], key=str)},
            production={'TimeShower:globalRecoil': recoil,
                        'TimeShower:nPartonsInBorn': n_born,
                        'comments': [s.comment for s in settings.locked()
                                     if s.key in ('TimeShower:globalRecoil',
                                                  'TimeShower:nPartonsInBorn')]})
        cls = classes(plain)
        if a.nevents:
            cls = cls[:a.nevents]
        entry['classes'] = dict(Counter(cls))
        base = [str(a.driver), '--lhe', str(plain), '--seed', str(a.seed),
                '--event-seeds'] + (['--nevents', str(a.nevents)] if a.nevents else [])
        prod = ['--n-born', str(n_born)] + (
            ['--set', 'TimeShower:globalRecoil = off', '--allow-unsafe']
            if recoil == 'off' else [])
        runs = {'ref': ['--n-born', str(n_born), '--ceiling', 'clamp',
                        '--h-global-recoil', 'off'],
                'prod': prod,
                'audit': prod + ['--ceiling', 'audit'],
                'old': ['--n-born', str(old_n)]}

        def shower(name):
            out = work / name
            with open(str(out) + '.log', 'w') as log:
                rc = subprocess.run(base + ['--out', str(out)] + runs[name],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            return name, rc

        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            status = dict(pool.map(shower, runs))
        entry['commands'] = {k: ' '.join(base[3:] + v) for k, v in runs.items()}
        entry['exit'] = status
        if any(status.values()):
            ok = False
            report['files'][tag] = entry
            continue
        # Locked production values against the values the driver verified.
        actual = verified(work / 'prod.summary.txt')
        entry['settings_mismatch'] = {
            k: [v, actual[k]] for k, v in locked.items() if k in actual
            and not mcatnlo_shower._same_value(v, actual[k])}
        entry['settings_not_in_driver'] = sorted(k for k in locked if k not in actual)
        ref = str(work / 'ref')
        entry['prod_vs_ref'] = compare(ref + '.csv', str(work / 'prod.csv'), cls)
        entry['old_vs_ref'] = compare(ref + '.csv', str(work / 'old.csv'), cls)
        entry['audit_vs_ref_csv'] = compare(ref + '.csv', str(work / 'audit.csv'), cls)
        # n_clamp counts start scales that clamp lowered (audit never lowers
        # them); the scales above q are compared through 'excess'.
        entry['audit_vs_ref_emissions'] = compare(
            ref + '.ceiling.csv', str(work / 'audit.ceiling.csv'), cls,
            drop=('inst', 'n_clamp'))
        entry['csv_sha256'] = {k: sha256(str(work / k) + '.csv') for k in runs}
        # Global-recoil first FSR per class in the tested continuation.
        glob = Counter()
        with open(ref + '.ceiling.csv') as f:
            for r in csv.DictReader(f):
                if r['global1'] == '1':
                    glob[r['cls']] += 1
        entry['ref_global_first_fsr'] = dict(glob)
        with open(str(work / 'audit.ceiling.csv')) as f:
            entry['audit_global_first_fsr'] = dict(Counter(
                r['cls'] for r in csv.DictReader(f) if r['global1'] == '1'))
        good = (entry['prod_vs_ref']['identical_rows']
                and entry['audit_vs_ref_csv']['identical_rows']
                and entry['audit_vs_ref_emissions']['identical_rows']
                and not entry['settings_mismatch'])
        entry['pass'] = good
        ok = ok and good
        if sha256(lhe) != before:
            entry['input_changed'] = True
            ok = False
        if not a.keep_lhe:
            plain.unlink()
        report['files'][tag] = entry
        print('%-14s n_born=%d globalRecoil=%s prod==ref:%s audit==ref:%s '
              'old differs:%s' % (
                  tag, n_born, recoil, entry['prod_vs_ref']['identical_rows'],
                  entry['audit_vs_ref_emissions']['identical_rows'],
                  entry['old_vs_ref']['differing_rows'] or 'none'), flush=True)

    (a.out / 'report.json').write_text(json.dumps(report, indent=1, default=str))
    print('PASS' if ok else 'FAIL', a.out / 'report.json')
    return 0 if ok else 4


if __name__ == '__main__':
    sys.exit(main())
