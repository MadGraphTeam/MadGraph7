#!/usr/bin/env python3
"""Independent repeat of the sparse high-recoil massive-FSR projection test."""
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_analysis import read_source, report, write


def validate(a, b):
    if (a['instrumented'] != b['instrumented'] or a['groups'] != b['groups']
            or a['source'] != b['source']):
        raise ValueError("incompatible generator")
    for rel in ('Cards/run_card.dat', 'Cards/param_card.dat', 'Source/alfas_functions.f'):
        if a['hashes'][rel] != b['hashes'][rel]:
            raise ValueError("different inputs")
    def seeds(info):
        return set(range(info['seed'], info['seed'] + len(info['groups'])))
    if seeds(a) & seeds(b) or set(a['moments'].values()) & set(b['moments'].values()):
        raise ValueError("overlapping seeds or duplicated estimates")


def process(root, out):
    a, first = read_source(root/'projection_top', 'top', True)
    b, second = read_source(root/'projection_top_2', 'top', True)
    validate(first, second)
    rows, tests = [], []
    for run, obs in enumerate([a, b], 1):
        data, checks = report('top', obs)
        for saved, items in ((rows, data), (tests, checks)):
            saved.extend(dict(run=run, **v) for v in items)
        row = next(v for v in data if v['cumulative'] and v['low'] == 30)
        print(obs.n, *(f"{k}={row[k]:.5g}" for k in (
            "mass", "mass_se", "mass_pct", "mass_pct_se", "sample_test", "sample_test_se")))
    out.mkdir(exist_ok=True, parents=True)
    write(out/'first_repeat_mass.csv', rows)
    write(out/'first_repeat_mass_tests.csv', tests)
    (out/'first_repeat_mass.json').write_text(json.dumps([first, second], indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    process(a.root, a.out)
