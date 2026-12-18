"""Integrate out fair assignments and compare every output with dense enumeration."""
from pathlib import Path
import shutil
import subprocess
import pytest

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[3] / 'Template' / 'NLO' / 'SubProcesses' / 'deltar_first.f90'


def test_label_average(tmp_path):
    compiler = shutil.which('gfortran')
    if not compiler:
        pytest.skip('gfortran required for the Fortran label enumeration')
    executable = tmp_path / 'labels'
    subprocess.run([compiler, '-O2', '-fcheck=all', '-ffpe-trap=invalid,zero,overflow',
                    str(CORE), str(HERE / 'label_average.f90'), '-o', str(executable)],
                   cwd=tmp_path, check=True)
    result = subprocess.run([str(executable)], text=True, stdout=subprocess.PIPE, cwd=tmp_path)
    assert result.returncode == 0, result.stdout
    assert 'cases   4000' in result.stdout
