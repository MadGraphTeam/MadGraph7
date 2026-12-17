#!/usr/bin/env python3
"""Cross two independent lists to bound the effect of a finite proposal density."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import average, selections, sha


def crossing(rates):
    """Last three axes are independent list, threshold, components.

    At fixed Born point let Pi_D be survival when the envelope is D*g.
    Pi_1 >= Pi_D >= Pi_inf. The deficit from D to infinity is bounded by
    Pi_1 times the integrated unscreened hazard above the D*g envelope.
    Use the *other* list to estimate this second factor without bias.
    """
    if (rates.ndim != 4 or rates.shape[1] != 2 or rates.shape[3] != 5 or
            not np.isfinite(rates).all() or (rates < 0.).any()):
        raise ValueError("invalid per-list measurements")
    sv, full, d1, d2, d4 = rates.transpose(3, 0, 1, 2)
    if (np.any(sv > 1.) or (np.diff(sv, axis=2) < -1.e-12).any()
            or np.any(np.diff(rates[..., 1:], axis=2) > 1.e-11)
            or np.any(np.diff(rates[..., 1:], axis=3) > 1.e-11)):
        raise ValueError("inconsistent survival or missing intensity")
    partner = sv[:, ::-1, :]
    parts = dict(survival=sv, full=full, capped=full-d1,
                 d1=d1, d2=d2, d4=d4, limit1=partner*d1, limit2=partner*d2,
                 limit4=partner*d4, one_to_two=partner*(d1-d2), two_to_four=partner*(d2-d4))
    return {k: w.mean(axis=1) for k, w in parts.items()}


def parse(src, grid, events):
    """Each group is a bit-identical replay, with newly generated process ids."""
    controls = json.loads((src/"checks.json").read_text())
    ids = {s: i for i, s in enumerate(events)}
    if len(ids) != len(events):
        raise ValueError("duplicate input ids")
    cuts = grid <= 300.
    out = np.full((len(ids), 2, 2, int(sum(cuts)), 5), np.nan)
    used = set()
    for g in controls:
        path = src/"SubProcesses"/g["group"]
        raw = path/g["name"]
        if sha(raw) != g["drp"] or sha(path/"events.lhe") != g['events']:
            raise ValueError("probe file changed")
        new = dict(zip(g["local"], g["ids"], strict=True))
        if len(new) != len(g["local"]):
            raise ValueError("duplicate probe ids")
        current = None
        has_grid = False
        with raw.open() as f:
            for row in f:
                if row.startswith("TGRID "):
                    if has_grid or not np.array_equal(grid, np.fromstring(row[6:], sep=" ")):
                        raise ValueError("threshold grid mismatch")
                    has_grid = True
                elif row.startswith("EV "):
                    _, label, *_ = row.split()
                    if current is not None or not has_grid or new[label] in used:
                        raise ValueError("misaligned event")
                    current = ids[new[label]]
                    used.add(new[label])
                elif row.startswith("DS "):
                    _, law, half, data = row.split(None, 3)
                    if current is None or law not in ('1', '2') or half not in ('1', '2'):
                        raise ValueError("invalid density record")
                    target = out[current, int(law)-1, int(half)-1]
                    if not np.isnan(target).all():
                        raise ValueError("duplicate list")
                    target[:] = np.fromstring(data, sep=" ").reshape(len(grid), 5)[cuts]
                elif row.startswith("END"):
                    if current is None or not np.isfinite(out[current]).all():
                        raise ValueError("incomplete record")
                    current = None
        if current is not None:
            raise ValueError("truncated group")
    if set(ids) != used or not np.isfinite(out).all():
        raise ValueError("incomplete coverage")
    return out


def analyse(work, source, proc):
    base = work/'data'/(proc+'_probe.npz')
    src = source/proc
    with np.load(base) as z:
        grid, sv, ex, ids, fl = [z[k] for k in ('tgrid', 'SV', 'EX', 'ids', 'idin')]
    table = parse(src, grid, ids)
    use = grid <= 300.
    delta = table[:, 0, ..., 1]-table[:, 0, ..., 2]
    np.testing.assert_allclose(table[:, 0, ..., 0], sv[:, 2][..., use], rtol=2.e-12, atol=1.e-12)
    np.testing.assert_allclose(delta, ex[:, 2][..., use], rtol=2.e-12, atol=1.e-11)
    results = []
    for j in range(2):
        values = crossing(table[:, j])
        for label, keep in selections(proc, fl):
            if keep.sum() < 2:
                continue
            stats = {k: average(x[keep]) for k, x in values.items()}
            for i, t in enumerate(grid[use]):
                row = dict(process=proc, sample=label, kernel=j+1, n=keep.sum(), cut=t)
                for key, (mu, se) in stats.items():
                    row[key], row[key+'_se'] = mu[i], se[i]
                results.append(row)
    info = dict(process=proc, events=len(ids), input=sha(base),
                replay=sha(src/'checks.json'), code=sha(src/'SubProcesses/deltar_local.f'),
                max_survival=float(abs(table[:, 0, ..., 0]-sv[:, 2][..., use]).max()),
                max_intensity=float(abs(delta-ex[:, 2][..., use]).max()))
    return results, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("processes", nargs="+", choices=("dy", "higgs", "top", "jet"))
    a = parser.parse_args()
    rows, checks = [], []
    if len(a.processes) != len(set(a.processes)):
        parser.error("each process once")
    for proc in a.processes:
        obs, info = analyse(a.work, a.source, proc)
        rows.extend(obs)
        checks.append(info)
        print(proc, info['events'], info['max_survival'], info['max_intensity'], flush=True)
    a.dest.mkdir(parents=True, exist_ok=True)
    with (a.dest/'first_density.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (a.dest/'first_density.json').write_text(json.dumps(checks, indent=2)+'\n')
