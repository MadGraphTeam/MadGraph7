"""Check jet generation-cut and post-shower selection conventions."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_boundary as study
from sources import boundary_cases


def test_boundaries():
    checks = 'jets = anti-kT R=0.4 pTmin=10 |y|<5\n'
    for case in boundary_cases():
        header = f'{case.generation_pt} = ptj\n {case.generation_radius} = jetradius\n 1d0 = jetalgo\n'
        study.check_cuts(header, checks, case)
        for key in ['jetalgo', 'jetradius', 'ptj']:
            with pytest.raises(ValueError, match=key):
                study.check_cuts(header.replace(key, 'missing'), checks, case)
        with pytest.raises(ValueError, match='analysis jets'):
            study.check_cuts(header, checks.replace('=0.4', '=0.7'), case)


def test_shapes_are_absolute_signed_rates():
    rows = list(study.selections(
        np.array([np.nan, 30., 29., 60.]), np.array([4., -4., -4., 4.]),
        np.array([1., .5, 1., .5]), np.array([False, True, True, False]),
        np.array([0, 0, 1, 1]), np.ones(4), .03))
    incl, low, middle, high = [next(x for x in rows if x['output_ptmin'] == e)
                               for e in [0, 10, 30, 50]]
    assert (incl['n'], incl['neg'], incl['signed_pb']) == (4, 2, 0.)
    assert (low['n'], low['negative_cut_H'], low['signed_pb']) == (3, 2, -1.)
    assert (middle['n'], middle['negative_cut_H'], middle['signed_pb']) == (2, 1, 0.)
    assert (high['signed_pb'], high['paired_pb'], high['shift_pb']) == (1., .5, -.5)
    assert all(x['mint_estimate_pb'] == x['mint_error_pb'] == 0 for x in rows)


def test_repeated_selection_retains_the_hard_sample_size():
    pt = np.array([[30., 10., np.nan], [35., 40., np.nan]])
    reference = np.array([[30., 10., np.nan], [35., 20., np.nan]])
    w = np.array([3., -3., 3.])
    def query(k, repeat):
        rows = study.repeated_selections(np.tile(pt, (repeat, 1)),
                                         np.tile(reference, (repeat, 1)), w, k, w < 0,
                                         np.zeros(3), np.ones(3), 0.)
        return next(r for r in rows if r['output_ptmin'] == 30)

    keep = np.array([.5, 1., 1.])
    row = query(keep, 1)
    assert row['n_mean'] == 1.5 and row['neg_mean'] == row['cut_H_neg_mean'] == .5
    assert row['signed_pb'] == .5 and row['paired_pb'] == 0
    assert row['shower_delta_pb'] == row['shift_pb'] == -.5
    assert row['error_pb'] == pytest.approx(query(keep, 10)['error_pb'])
    direct = query(None, 1)
    assert direct['signed_pb'] == .5 and direct['paired_pb'] == direct['shift_pb'] == ''

def test_transfer_and_selected_fraction_keep_channel_normalization():
    # A large accepted event in one channel cannot change the mixture.
    w = np.array([1., -1., 1., 1.])
    bound = np.array([1., 3., 1., 1.])
    group = np.array([1, 1, 2, 2])
    keep = np.array([.5, .5, 1., 1.])
    pt = np.array([[20., 40., 45., 25.]])
    from analyse_boundary import repeated_selections
    row = next(r for r in repeated_selections(pt, pt, w, keep, w < 0, group, bound, 0.)
               if r['output_ptmin'] == 30.)
    assert row['signed_pb'] == 0
    assert row['mint_estimate_pb'] == pytest.approx(-.125)
    assert row['mint_transfer_pb'] == pytest.approx(.0625)
    assert row['mint_unclipped_fraction'] == pytest.approx(1.5/2.5)
