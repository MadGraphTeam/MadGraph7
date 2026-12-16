#!/usr/bin/env python3
"""Unit tests: the block estimator of jet_response.py reproduces analyse_proposals.py,
and the gated factor stays bounded. Run with pytest or directly."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
import analyse_proposals as ap      # noqa: E402
import jet_response as jr           # noqa: E402
import jet_soft as js               # noqa: E402


def proposals(rng, n, vn):
    """Synthetic sign_proposals.dat rows of one stratum (bound = 1) ending in a hit."""
    r = rng.uniform(0, 1.6, n)
    hit = rng.uniform(size=n) < np.minimum(r, 1)
    hit[-1], r[-1] = True, max(r[-1], .1)
    mass = np.zeros((n, 5))
    neg = r * rng.uniform(0, .3, n) * (rng.uniform(size=n) < .4)
    mass[np.arange(n), 4 if vn == 1 else rng.integers(0, 4, n)] = neg
    a = np.column_stack([np.full(n, vn), hit, r, r - 2 * neg, r, mass, mass])
    return a, neg


def test_block_estimator_matches_analyse_proposals():
    rng = np.random.default_rng(3)
    pieces, strata = [], []
    for k, (n, vn) in enumerate([(400, 2), (150, 2), (60, 1), (1, 2)]):
        a, neg = proposals(rng, n, vn)
        pieces.append(ap.blocks(a, np.array([np.inf])))
        Y = np.zeros((n, jr.K))
        Y[:, jr.QUANT.index('S_neg')], Y[:, jr.QUANT.index('S_abs')] = neg, a[:, 2]
        starts = np.r_[0, np.flatnonzero(a[:, 1])[:-1] + 1]
        strata.append(jr.Stratum(f'job{k}', vn, np.add.reduceat(Y, starts, 0), np.add.reduceat(a[:, 2], starts), 1.))
    ref = next(ap.estimates(pieces))
    M = jr.Mix(strata, 'hits')
    f, g = M.ratio(jr.vec(0, *jr.NEG), jr.vec(0, *jr.ABS))
    assert abs(f - ref['neg']) < 1e-12
    assert abs(M.err(g, guard=False) / ref['error'] - 1) < 1e-10
    assert M.err(g) > M.err(g, guard=False)          # the single-block stratum is guarded


def test_gate_bounded():
    x = np.geomspace(1e-6, 3, 200)
    rho = np.linspace(-1, 3, 200)
    f = js.gate_factor(rho, x, 3 + 4 / 3, np.full(200, 50.), np.ones(200, bool), .05)
    assert np.all((f > 0) & (f <= 1)) and np.all(f[(x >= 1) | (rho >= 1)] == 1)


if __name__ == '__main__':
    test_block_estimator_matches_analyse_proposals()
    test_gate_bounded()
    print('ok')
