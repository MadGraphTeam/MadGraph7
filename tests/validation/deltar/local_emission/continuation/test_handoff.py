"""Negative controls for fixed-input shower comparisons and extended replays."""
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff as hf
import jet_details
import lhe_audit
from test_continuation import event, real_event


def example(q=32., pt=21.):
    scales = {'scalup_1_2': q, 'scalup_2_1': 10., 'scalup_1_5': -1.}
    lines = event(real_event(pt), 2, q, 2, scales=scales).splitlines(True)[1:-1]
    pairs = lhe_audit.resolution_candidates(lhe_audit.parse_event(lines), 1)
    row = dict(ievt='0', flags='', cls='F', q=q, n_scales=3, n_tight=1,
               resol_kind='isr', resol_q=max(c[3] for c in pairs))
    return lines, row


def test_beam_cap_and_line_release():
    lines, row = example()
    body, change = hf.change(lines, row, 'beam', 1.)
    assert change and float(body[0].split()[3]) == pytest.approx(21.)
    assert float(hf.TAG.search(''.join(body))[2]) == pytest.approx(21.)
    assert [float(m[2]) for m in hf.LINE.finditer(''.join(body))] == pytest.approx([21, 10, -1])
    assert body[1:6] == lines[1:6]
    release, change = hf.change(lines, row, 'lines', 1.)
    assert change and release[0] == lines[0]
    assert [float(m[2]) for m in hf.LINE.finditer(''.join(release))] == [32., 32., -1.]
    for cls in ('W', 'F'):
        assert not hf.change(lines, dict(row, cls=cls, resol_kind='fsr'), 'beam', 1.)[1]
    assert hf.change(lines, dict(row, cls='S0'), 'beam', 1.) == (lines, False)
    assert hf.change(lines, dict(row, cls='H'), 'recoil', 1.) == (lines, True)
    assert not hf.change(lines, dict(row, cls='S'), 'recoil', 1.)[1]


def test_floor_and_reconstruction():
    lines, row = example(pt=.45)
    assert hf.capped_scale(lines, row, 1.) == 1.
    assert not hf.change(lines, dict(row,q=.5), 'beam', 1.)[1]
    with pytest.raises(ValueError, match='reconstruct'):
        hf.capped_scale(lines, dict(row,resol_q=100.), 1.)
    with pytest.raises(ValueError, match='wrong number'):
        hf.change(lines, dict(row,n_scales=1), 'beam', 1.)
    with pytest.raises(ValueError, match='failed LHE'):
        hf.change(lines, dict(row,flags='mass'), 'identity', 1.)


def test_rewrite_pairing(tmp_path):
    src, out, audit = (tmp_path/x for x in ['a.gz', 'b.lhe', 'a.csv'])
    lines, row = example()
    full = 'preamble\n<event>\n' + ''.join(lines) + '</event>\nend\n'
    with gzip.open(src, 'wt') as f:
        f.write(full)
    for idx in ('0', '1'):
        with audit.open('w') as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerow(dict(row,ievt=idx))
        if idx=='0':
            assert not hf.rewrite(src, out, audit, 'identity', 1.).any()
            assert out.read_text()==full
        else:
            with pytest.raises(ValueError, match='misaligned'):
                hf.rewrite(src, out, audit, 'identity', 1.)


def test_catch_unpaired_or_violating_shower(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    for f in (a,b):
        f.with_suffix('.csv').write_text('ievt,nj\n0,0\n1,1\n')
        f.with_suffix('.ceiling.csv').write_text('ievt,status,cls,n_viol\n0,0,S0,0\n1,0,F,0\n')
    b.with_suffix('.csv').write_text('ievt,nj\n0,0\n1,2\n')
    mask = np.array([False,True])
    np.testing.assert_equal(hf.verify(a, b, mask, 3), ['S0','F'])
    with pytest.raises(ValueError, match='unchanged event'):
        hf.verify(a, b, ~mask, 3)
    b.with_suffix('.ceiling.csv').write_text('ievt,status,cls,n_viol\n0,0,S0,0\n1,0,F,1\n')
    with pytest.raises(ValueError, match='invalid shower'):
        hf.verify(a, b, mask, 3)


@pytest.mark.parametrize('key,value', [('llj1_pt',36.), ('llj1_dphi',.7), ('j2_pt',40.),
                                       ('nj30',1.), ('nj100',1.), ('nj',2.5),
                                       ('j3_pt',41.), ('jet_ht',51.), ('status',1.)])
def test_replay_identities(key,value):
    d = {k: np.array([x]) for k,x in
         dict(ievt=0., status=0., nj=3., j1_pt=39., j2_pt=35., j3_pt=22.,
              nj20=3., nj30=2., nj50=0., nj100=0., jet_ht=96., ll_pt=11.,
              llj1_dphi=np.pi, llj1_pt=28.).items()}
    jet_details.check_data(d)
    d[key][0] = value
    with pytest.raises(ValueError):
        jet_details.check_data(d)
