#!/usr/bin/env python3
"""Compile the signed tables in the note from completed spectra and sign analyses.

Input is a validation directory (runs/, measurements/, spectra/, obs/).
Each independently generated sample must appear once per spectra group.
Reused reference rows are checked before deduplicating them. Nothing is
inferred from the number of negative events about the absolute integral.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TABLES = dict(summary=('tag',), classes=('tag', 'cls'), bins=('tag', 'stage', 'var', 'bin'),
              resolved=('tag', 'stage', 'var', 'pt'), shifts=('reference', 'tag', 'stage', 'var', 'bin'),
              comparisons=('reference', 'tag', 'stage', 'var'), signs=('export',), inputs=('tag',),
              diagnostics=('export', 'quantity'), proposals=('export', 'cls', 'quantity'))
KNOBS = ('process', 'mode', 'seed', 'events', 'split', 'folds', 'envelope', 'start', 'ptj',
         'cut', 'ratio', 'density', 'kernel', 'sudakov_remnant', 'fixed_hard', 'fixed_scales', 'kl', 'level',
         'screen', 'pt0', 'project', 'common_ceiling', 'no_pdf', 'ordering', 'standard', 'separate_loop',
         'shared', 'ordered', 'fsr_ptmin', 'isr_cover', 'isr_restore', 'hf_guard', 'born_scales', 'evolution',
         'isr_shape')


def verify_restored(tag, cfg, settings):
    """Refuse an archived configuration different from the run-time cards."""
    if int(cfg.get("evolution") or 0) != int(settings.get("deltar_evolution", "0")):
        raise ValueError(f"{tag}: inconsistent deltar_evolution")
    shape = int(cfg.get('isr_shape') or 0)
    if (shape not in (0, 1, 2) or shape != int(settings.get('deltar_isr_shape', '0'))
            or (shape and not cfg.get('isr_restore'))):
        raise ValueError(f'{tag}: inconsistent deltar_isr_shape')
    if not cfg.get("isr_restore") and settings.get("deltar_isr_restore") != "True":
        return
    expected = {"deltar_" + key: cfg[key] for key in
                ("mode", "kernel", "pt0", "sudakov_remnant", "ratio", "density",
                 "project", "screen", "ordering", "shared", "ordered", "fsr_ptmin",
                 "isr_cover", "isr_restore", "hf_guard", "born_scales")}
    expected.update(deltar_qcut=cfg["cut"], deltar_dipoles=not cfg["common_ceiling"],
                    deltar_run_hard=not cfg["fixed_hard"], deltar_pdf=not cfg["no_pdf"],
                    deltar_running=not cfg["fixed_scales"] and cfg["level"] is None,
                    mcatnlo_delta=True, parton_shower="PYTHIA8", pdlabel="nn23nlo",
                    folding=f'{cfg["folds"]} {cfg["folds"]} 1', nevents=cfg["events"],
                    shower_scale_factor=cfg["start"], settings_source="RunMaterial")
    if cfg["process"] == "jet":
        expected["ptj"] = cfg["ptj"]
    for key, target in expected.items():
        val = settings.get(key)
        if (val is None or (str(target) != val if isinstance(target, (bool, str))
                            else float(val) != target)):
            raise ValueError(f"{tag}: recorded {key}={val} differs from {target}")


def fetch(path):
    with path.open() as src:
        yield from csv.DictReader(src)


def columns(rows):
    # A pure reference output has no per-list diagnostics. Keep the
    # additional columns when a mode-3 sample is appended later.
    return list(dict.fromkeys(k for row in rows for k in row))


def archive(root, out, name, spectra, signs):
    rows = {t: {} for t in TABLES}

    def add(t, rec):
        key = tuple(rec[k] for k in TABLES[t])
        if key in rows[t] and rows[t][key] != rec:
            raise ValueError(f'{t}: conflicting rows for {key}')
        rows[t][key] = rec

    for group in spectra:
        directory = root/'spectra'/group
        samples = list(fetch(directory/'summary.csv'))
        # A single sample has no reference pair. This is used in the
        # weak-coupling scan at its smallest coupling.
        tables = ('summary', 'classes', 'bins', 'resolved')
        if len(samples) > 1:
            tables += ('shifts', 'comparisons')
        for t in tables:
            for rec in samples if t == 'summary' else fetch(directory/f'{t}.csv'):
                add(t, rec)
    stamped = {}
    for group in signs:
        cards = root/'measurements'/group/'settings.csv'
        if cards.exists():
            for r in fetch(cards):
                values = stamped.setdefault(r['export'], {})
                if values.setdefault(r['key'], r['value']) != r['value']:
                    raise ValueError(f'{group}: conflicting run settings')
        for rec in fetch(root/'measurements'/group/'compare.csv'):
            rec.setdefault('zero_count_upper95', '')
            add('signs', {k: v for k, v in rec.items() if not k.startswith(('ref_', 'negfrac_ratio_', 'dnegfrac_ratio_', 'cost_ratio_'))})
        for source, dest in [('diagnostics', 'diagnostics'), ('classes', 'proposals')]:
            path = root / 'measurements' / group / (source + '.csv')
            if path.exists():
                for rec in fetch(path):
                    if rec['scope'] == 'total' and rec['mixture'] == 'fixed':
                        add(dest, rec)
    if not rows['summary'] or set(rows['summary']) != set(rows['signs']):
        raise ValueError('spectra and sign tables must include exactly the same samples')
    for (tag,), rec in rows['summary'].items():
        sg = rows['signs'][tag,]
        cfg = json.loads((root/'runs'/f'{tag}_run.json').read_text())
        verify_restored(tag, cfg, stamped.get(tag, {}))
        report = json.loads((root/'observables'/f'{tag}.report.json').read_text())
        bad = [r['check'] for r in report['checks'] if not r['ok']]
        if bad:
            raise ValueError(f'{tag}: unresolved checks {bad}')
        sample = next((root/'runs'/tag/'Events').glob('*/events.lhe.gz'))
        with sample.open('rb') as data:
            source = hashlib.file_digest(data, 'sha256').hexdigest()
        if source != report['input_sha256']:
            raise ValueError(f'{tag}: showered a different file')
        # Before v7 the only available input evolution was native.
        cfg.setdefault('evolution', 0)
        # Before v8 the restoration had no endpoint profile.
        cfg.setdefault('isr_shape', 0)
        add('inputs', dict(tag=tag, lhe=source, driver=report['driver_source_sha256'],
                           **{k: cfg.get(k) for k in KNOBS}))
        parts = [v for (label, c), v in rows['classes'].items() if label == tag]
        expected = {'S', 'H'} if cfg['mode'] == 0 else {'S0', 'W', 'F'}
        if cfg['mode'] == 3:
            # For the same channel mixture, all disjoint negative masses
            # must add to (J-I)/(2J), including any signed complement.
            audit = rows['diagnostics']
            sign = float(audit[tag, 'signed_over_abs']['value'])
            parts_neg = sum(float(rows['proposals'][tag, c, 'neg_share']['value']) for c in expected)
            if (not math.isclose(parts_neg, float(sg['negfrac_step2_fixed']), abs_tol=1e-9)
                    or not math.isclose(1 - 2*parts_neg, sign, abs_tol=1e-9)
                    or abs(float(audit[tag, 'sum_rule_residual']['value'])) > 1e-9):
                raise ValueError(f'{tag}: inconsistent proposal weights or projected sum')
        n = int(rec['n'])
        neg = int(rec['negS']) + int(rec['negH'])
        if ({r['cls'] for r in parts} != expected or sum(int(r['n']) for r in parts) != n or
                sum(int(r['neg']) for r in parts) != neg or cfg['events'] != n or
                int(sg['events']) != n or abs(float(sg['negfrac_lhe'])-neg/n) > 1e-8 or
                not math.isclose(float(sg['signed']), float(rec['I']), rel_tol=1e-7) or
                not math.isclose(float(sg['abs']), float(rec['J']), rel_tol=1e-7)):
            raise ValueError(f'{tag}: inconsistent sign, class or normalization tables')
        for stage, var in {(stage, var) for label, stage, var, _ in rows['bins'] if label == tag}:
            total = sum(float(r['pb']) for (label, st, v, _), r in rows['bins'].items()
                        if (label, st, v) == (tag, stage, var))
            if not math.isclose(total, float(rec['shower_pb']), abs_tol=1e-5, rel_tol=1e-6):
                raise ValueError(f'{tag}: {stage} {var} {total} vs {rec["shower_pb"]}')
    out.mkdir(parents=True, exist_ok=True)
    for t, d in rows.items():
        if not d:
            continue
        with (out/f'{name}_{t}.csv').open('w', newline='') as dest:
            w = csv.DictWriter(dest, fieldnames=columns(d.values()), lineterminator='\n')
            w.writeheader()
            w.writerows(d.values())
        print(t, len(d))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--name', default='first')
    parser.add_argument('--spectra', nargs='+', required=True)
    parser.add_argument('--signs', nargs='+', required=True)
    args = parser.parse_args()
    archive(args.root, args.out, args.name, args.spectra, args.signs)
