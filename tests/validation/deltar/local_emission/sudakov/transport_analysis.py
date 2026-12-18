#!/usr/bin/env python3
"""Compare the PDF evolution of the ISR kernel at identical Born events.

The scale on the horizontal axis is a minimum. Each event is tested at
max(minimum, q0(B)), on both sides. No continuation is included here.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from competition import shower
from response_analysis import read_replay
from survival import average, read_trials, selections, sha, validate
from transport_probe import NAMES

# All the changes below are of the MG law. Keep the Pythia target fixed.
STEPS = dict(coupling=("unbound", "one_loop"),
             grid15=("one_loop", "transport15"),
             pdf13=("transport15", "transport13"),
             pdf_scale=("floor13", "transport13"),
             use13=("one_loop", "transport13"),
             hard13=("transport13", "direct13"),
             hard15=("transport15", "direct15"),
             born=("direct13", "born13"))


def thresholds(q0, x):
    if q0.ndim != 1 or np.any(q0 <= 0) or not np.all(np.isfinite(q0)):
        raise ValueError("invalid cutoffs")
    if x.ndim != 1 or np.any(x < 0) or np.any(np.diff(x) <= 0) or not np.all(np.isfinite(x)):
        raise ValueError("invalid scale grid")
    return np.maximum(x, q0[:, None])


def verify_resolution(table, cuts, q0):
    # The same first-emission ceiling must act on all variants.
    stop = thresholds(q0, cuts)
    if np.any(np.abs(np.diff(table, axis=2)).max(axis=(1, 3))[np.diff(stop, axis=1) == 0] > 1.e-12):
        raise ValueError("a radiating site is below the cutoff")
    return stop


def statistics(table, py):
    """Estimate survival and the variation of the competing ISR and FSR laws."""
    if table.shape[1] != len(NAMES) or table.shape[-1] != 4:
        raise ValueError("wrong number of laws or components")
    results = {}
    for j, k in enumerate(NAMES):
        # The alternate profile uses the positive native MC kernel after screening.
        isr, fsr, iisr, ifsr = np.moveaxis(table[:, j], -1, 0)
        results[k] = dict(sv=1-isr-fsr, isr=isr, fsr=fsr, iisr=iisr, ifsr=ifsr)
    for key, value in py.items():
        isr, fsr = np.moveaxis(value, -1, 0)
        results[key] = dict(sv=1-isr-fsr, isr=isr, fsr=fsr)
    for src, ref in list(zip(NAMES, ['py13']*len(NAMES))) + [
            ('transport15', 'py15'), ('direct15', 'py15'), ('unbound', 'py15nlo')]:
        results[src+'_'+ref] = {k: results[src][k]-v for k, v in results[ref].items()}
    for key, (before, after) in STEPS.items():
        results[key] = {k: v-results[before][k] for k, v in results[after].items()}
    for k in results['coupling']:
        total = sum(results[s][k] for s in ('coupling', 'grid15', 'pdf13', 'hard13', 'born'))
        if not np.allclose(total, results['born13'][k]-results['unbound'][k], rtol=0, atol=2.e-13):
            raise ValueError("changes do not close")
    for key, r in results.items():
        expected = float(key in NAMES or key in py)
        if np.any(np.abs(r['sv']+r['isr']+r['fsr']-expected) > 1.e-12):
            raise ValueError("probabilities do not close")
    return results


def summary(process, sample, mask, grid, results):
    n = int(mask.sum())
    if n < 2:
        return
    for test, item in results.items():
        data = {k: average(v[mask]) for k, v in item.items()}
        for j, t in enumerate(grid):
            row = dict(process=process, sample=sample, n=n, test=test, t=t)
            for key in ('sv', 'isr', 'fsr', 'iisr', 'ifsr'):
                row[key] = data[key][0][j] if key in data else ''
                row[key+'_se'] = data[key][1][j] if key in data else ''
            yield row



def check_mass_sources(before, after, cutoff=.5):
    """Allow only the exact mass projection inserted by the instrument."""
    from transport_probe import MASS
    mark = MASS.replace("@CUT@", f"{cutoff:.17e}".replace("e", "d"))
    if after.count(mark) != 1 or before != after.replace(mark, ""):
        raise ValueError("wrong cutoff or additional source change")


def mass_displacements(initial, cut):
    """Pair at the Born state. The same Pythia estimate cancels exactly."""
    if initial.shape != cut.shape or not np.array_equal(initial[:, :3], cut[:, :3]):
        raise ValueError("baseline mismatch in mass test")
    if not np.array_equal(initial[:, :, :, 2], cut[:, :, :, 2]):
        raise ValueError("mass cut changed the ISR intensity")
    displacements = {}
    for i, name in enumerate(NAMES[3:], start=3):
        isr, fsr, iisr, ifsr = np.moveaxis(cut[:, i]-initial[:, i], -1, 0)
        displacements['mass_'+name] = dict(sv=-isr-fsr, isr=isr, fsr=fsr, iisr=iisr, ifsr=ifsr)
    return displacements


def by_rapidity(y, fl, cuts, stats, proc):
    """Conditional no-emission fractions on a common sample of Born events.

    Each object in a mean is an independent underlying event. The Pythia
    replications and the two MG lists stay together when forming each
    difference. The extra light-flavour selection excludes raised floors.
    """
    y = np.abs(y)
    py = stats["py13"]["sv"]
    if (not np.isfinite(y).all() or y.shape != (len(fl),)
            or np.shape(cuts) != (py.shape[1],) or len(py) != len(y)):
        raise ValueError("invalid rapidity data")
    light = ~np.isin(np.abs(fl), (4, 5)).any(axis=1)
    for subset, selected in (("all", np.ones_like(light)), ("light", light), ("heavy", ~light)):
        for i in range(8):
            mask = selected & (np.minimum(np.floor(2*y), 7) == i)
            if mask.sum() < 2:
                continue
            choices = [(key, "py13") for key in
                       ("unbound", "one_loop", "transport13", "direct13", "born13")]
            choices += [("unbound", "py15nlo"), ("one_loop", "py15"),
                        ("transport15", "py15"), ("direct15", "py15")]
            for which, ref_key in choices:
                actual = stats[which]["sv"][mask]
                ref = stats[ref_key]["sv"][mask]
                if (not np.isfinite([actual, ref]).all() or min(actual.min(), ref.min()) < -1.e-10
                        or max(actual.max(), ref.max()) > 1.+1.e-10):
                    raise ValueError("invalid survival probability")
                data = {key: average(v) for key, v in {
                    "ref": ref, "mg": actual, "gap": actual-ref,
                    "vs_hard": actual-stats["unbound"]["sv"][mask],
                    "vs_one_loop": actual-stats["one_loop"]["sv"][mask]}.items()}
                for j, cut in enumerate(cuts):
                    row = dict(process=proc, reference=ref_key, subset=subset, low=i/2, high=(i+1)/2 if i < 7 else "",
                               choice=which, n=int(mask.sum()), t=cut)
                    for key, (x, se) in data.items():
                        row[key], row[key+"_se"] = float(x[j]), float(se[j])
                    yield row


def analyse(root, proc, replay, nref, ncontrol, partial=False, baseline=None, rapidity=None):
    tag = proc+'_probe'
    base = root/'data'/tag
    checks = json.loads(base.with_name(tag+'_checks.json').read_text())
    with np.load(base.with_suffix('.npz')) as z:
        grid, sv, q0, ids, fl, ex = [z[k] for k in ('tgrid', 'SV', 'q0', 'ids', 'idin', 'EX')]
        validate(checks, sv, q0, z['empty'], grid, ids)
        if rapidity is not None:
            y = z["yx"]
    use = grid <= 300
    x = grid[use]
    table, used, info = read_replay(replay, ids, grid, use, False, sv, ex, partial)
    table = table[used]
    inputs = json.loads((replay/'profile.json').read_text())
    if (inputs["deltar_local.f"] != sha(replay/"SubProcesses/deltar_local.f") or
            inputs["transport_pdf.cc"] != sha(Path(__file__).with_name("transport_pdf.cc"))):
        raise ValueError("probe source changed")
    info.update(process=proc, nref=nref, ncontrol=ncontrol, sample=sha(base.with_suffix('.npz')),
                profile=inputs)
    stop = verify_resolution(table, x, q0[used])
    py = {}
    for key, name, seed in [('ref', 'py13', 1001), ('pdf15', 'py15', 4001), ('nlo', 'py15nlo', 5001)]:
        n = nref if key == 'ref' else ncontrol
        t, _, _, info[key], kinds = read_trials(root/'work'/tag/'py', key, len(ids), seed, n,
                                                with_kind=True)
        py[name] = shower(t[used], kinds[used], stop)
    stats = statistics(table, py)
    if baseline is not None:
        initial, keep, ref_log = read_replay(baseline, ids, grid, use, False, sv, ex, partial)
        if not np.array_equal(keep, used):
            raise ValueError("different mass samples")
        ref_profile = json.loads((baseline/'profile.json').read_text())
        source = Path('SubProcesses/deltar_local.f')
        if (ref_profile['deltar_local.f'] != sha(baseline/source)
                or dict(ref_profile, **{'deltar_local.f': inputs['deltar_local.f']}) != inputs):
            raise ValueError("inconsistent Pythia profiles")
        check_mass_sources((baseline/source).read_text(), (replay/source).read_text())
        stats.update(mass_displacements(initial[keep], table))
        info.update(baseline=ref_log, baseline_profile=ref_profile)
    out = []
    for label, mask in selections(proc, fl[used]):
        out.extend(summary(proc, label, mask, x, stats))
    if rapidity is not None:
        rapidity.extend(by_rapidity(y[used], fl[used], x, stats, proc))
    return out, info


def main(args):
    base = args.dest
    base.mkdir(parents=True, exist_ok=True)
    data, logs = [], []
    rapidity = [] if args.rapidity else None
    for proc in args.processes:
        sub, info = analyse(args.root, proc, args.source/proc, args.nref, args.controls,
                            baseline=args.compare_mass/proc if args.compare_mass else None, rapidity=rapidity)
        data.extend(sub)
        logs.append(info)
        print(proc, info['events'], 'maximum deviation of stored probabilities and rates',
              info['prob_error'], info['rate_error'], flush=True)
    if any(x['profile'] != logs[0]['profile'] for x in logs):
        raise ValueError("inconsistent sources or PDF grids")
    if rapidity:
        with (base/'first_rapidity_survival.csv').open("w", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=rapidity[0].keys(), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rapidity)
    with (base/'first_transport.csv').open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=data[0].keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(data)
    (base/'first_transport.json').write_text(json.dumps(logs, indent=2)+"\n")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'source', 'dest'):
        p.add_argument(key, type=Path)
    p.add_argument('processes', nargs='+', choices=('dy', 'higgs', 'top', 'jet'))
    p.add_argument('--nref', type=int, default=120)
    p.add_argument('--controls', type=int, default=48)
    p.add_argument("--rapidity", action="store_true", help="condition on absolute Born rapidity")
    p.add_argument("--compare-mass", type=Path, help="corresponding uncut source for the 0.5 GeV test")
    main(p.parse_args())
