"""Small checks of paired Δr diagnostics. No generator or shower needed."""
import csv
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import campaign
import replay


def event(tag, kind=1):
    return f"""<event>
  3 0 -2.0 15.0 0.007 0.118
#aMCatNLO {kind} 0 0 0 {tag}
<scales muf='60' mur='40' scalup_1_2='20' scalup_2_1='3D0' scalup_2_3='-1'>
</scales>
</event>
"""


def test_only_lower_positive_scales():
    original = event('DR1 0.7 7.0')
    unchanged = event('DR1 0.0 0', 2) + event('')
    out, weights = io.StringIO(), io.StringIO()
    assert replay.replay(io.StringIO(original + unchanged), out, weights) == (3, 2, 1)
    rows = list(csv.DictReader(io.StringIO(weights.getvalue())))
    assert [(float(row['keep']), float(row['cap'])) for row in rows] == [
        (.7, 7), (0, 0), (1, 0)]
    assert out.getvalue().endswith(unchanged)
    assert out.getvalue().splitlines()[1].split()[2:4] == ['-2.0', '7.0000000E+00']
    assert "muf='60' mur='40' scalup_1_2='7.0000000E+00' scalup_2_1='3D0' scalup_2_3='-1'" in out.getvalue()


@pytest.mark.parametrize('tag,kind', [('DR1 2 1', 1), ('DR1 -1 2', 1),
                                     ('DR1 nan 0', 1), ('DR1 1 inf', 1),
                                     ('DR1 1 2', 2), ('', 1)])
def test_invalid_coefficients(tag, kind):
    with pytest.raises(ValueError):
        replay.replay(io.StringIO(event(tag, kind)), io.StringIO(), io.StringIO())


def test_paired_covariance_and_flow():
    data = dict(w=np.array([1., -1., 1., 0.]), pt=np.array([np.nan, 11., 500., np.nan]))
    values = analyse.matrix(data, 'pt', [-1, 10, 50])
    mean, cov = analyse.moments(values, 0.)
    np.testing.assert_allclose(mean, [.25, -.25, .25])
    np.testing.assert_allclose(cov, np.cov(values, rowvar=False)/len(values))
    assert not np.any(analyse.moments(values-values, .1)[1])


@pytest.mark.parametrize('process', campaign.PROCESSES)
def test_process_independent_settings(process):
    items = dict(campaign.commands(process, Path('example'), 2, 20))
    if process == 'dyfold':
        ref, full = 'foldref', 'foldnew'
    else:
        ref, full = 'reference', 'full'
    def common(lines):
        return [row for row in lines if not row.startswith(('launch ', 'set run_card iseed',
                                                           'set run_card deltar_mode'))]
    assert common(items[ref]) == common(items[full])
    assert 'set run_card deltar_mode 2' in items[full]
    assert 'set run_card deltar_qfactor 1.0' in items[full]
