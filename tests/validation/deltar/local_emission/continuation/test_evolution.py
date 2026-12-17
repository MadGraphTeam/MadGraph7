"""Query the first-step inputs through the same C and Fortran entry points as MINT."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess

import pytest

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[4]/"Template/NLO/SubProcesses"


def test_absent_shower(tmp_path):
    fc = shutil.which('gfortran')
    if not fc:
        pytest.skip('requires gfortran')
    lib = tmp_path/'stub.so'
    subprocess.run([fc, '-shared', '-fPIC', SUB/'deltar_off.f90', '-o', lib], check=True)
    stub = ct.CDLL(str(lib))
    masses = (ct.c_double*2)(1.5, 4.8)
    beams = (ct.c_double*2)(6500., 6500.)
    scales = (ct.c_double*5)()
    a = ct.c_double(1.)
    assert stub.mg7_deltar_init_inputs_v1(beams, masses, scales) == -1
    assert stub.mg7_deltar_alpha_v1(1, ct.c_double(2.), ct.byref(a)) == -1
    assert stub.mg7_deltar_pdf_v1(2, 21, ct.c_double(.1), ct.c_double(2.), ct.byref(a)) == -1


@pytest.mark.parametrize('source,interface', [('test_evolution.cc', False),
                                               ('test_inputs.cc', True)])
def test_shower_inputs(tmp_path, source, interface):
    install = os.environ.get('DELTAR_PYTHIA8')
    if not install:
        pytest.skip('set DELTAR_PYTHIA8 to exercise the nominal shower backend')
    root = Path(install).resolve()
    if not (root/'include/Pythia8Plugins/DeltaREvolution.h').is_file():
        pytest.skip('Pythia build predates DeltaREvolution')
    exe = tmp_path/"test_inputs"
    files = [HERE/source]
    if interface:
        files.append(SUB/'deltar_shower.cc')
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O1',
                    '-I'+str(root/'include'), *files, '-L'+str(root/'lib'),
                    '-Wl,-rpath,'+str(root/'lib'), '-lpythia8', '-ldl', '-o', exe],
                   check=True, cwd=tmp_path)
    env = os.environ.copy()
    env.setdefault("PYTHIA8DATA", str(root/"share/Pythia8/xmldoc"))
    subprocess.run([exe], check=True, env=env, cwd=tmp_path, timeout=120)
