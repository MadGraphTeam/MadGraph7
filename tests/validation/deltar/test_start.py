"""Check the contract for full matching-scale variations."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import campaign
from analyse_start import independent_ratio, start_value
from sources import confirmation_cases, start_cases


def test_start_cards():
    baseline = confirmation_cases()[0]
    template = dict(campaign.commands('top', Path('out'), 2, None))['full']
    cases = start_cases()
    assert cases[0] == baseline and len({c.seed for c in cases}) == 3
    for case, factor in zip(cases, [1., .5, 2.], strict=True):
        assert replace(case, name=baseline.name, seed=baseline.seed, start_factor=1.) == baseline
        assert case.start_factor == factor
        commands = [x for x in case.commands(template) if 'shower_scale_factor' in x]
        assert commands == ([] if factor == 1. else [f'set run_card shower_scale_factor {factor}'])


def test_header_start(tmp_path):
    path = tmp_path/'events.lhe'
    path.write_text('<header>\n  0.5d0 = shower_scale_factor ! test\n</header>\n1 = shower_scale_factor\n')
    assert start_value(path) == .5
    path.write_text('<header>\n# 2 = shower_scale_factor\n</header>\n')
    with pytest.raises(ValueError):
        start_value(path)


def test_independent_scale_ratio():
    change, err = independent_ratio((np.array([3.]), np.array([[.09]])),
                                    (np.array([2.]), np.array([[.04]])))
    assert change[0] == pytest.approx(50.)
    assert err[0] == pytest.approx(15*np.sqrt(2.))
    with pytest.raises(ValueError, match='empty'):
        independent_ratio((np.ones(1), np.eye(1)), (np.zeros(1), np.eye(1)))
