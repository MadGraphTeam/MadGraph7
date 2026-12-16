"""Contract test for the native-history outer flavour map used by DeltaR.

Compiles the real ``event_flavour`` from weight_lines.f against a stub
``native_ids`` and checks the H -> outer-Born row association that
deltar_apply (deltar_mint.f) and pick_unweight_contr (fks_singular.f) share:
``eto(event_flavour(i, j, history_flavours), event_owner(i)) == js``.

Run:  python -m pytest -q MadGraph7/tests/validation/deltar/test_history_map.py
Set DELTAR_MAP_BUILD to keep the build outside a temporary directory.
"""

import os
import re
import shutil
import subprocess
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'Template', 'NLO', 'SubProcesses',
                   'weight_lines.f')

DRIVER = """\
      program t
      use stub
      implicit none
      integer hf(3,3),eto(3,2),i,j,js,outer
      allocate(native_ids(3,2))
! Histories: 1 identity, 2 swaps outer rows 1<->2 (outer row -> native row),
! 3 only has outer row 3, carried by native row 1.
      hf(:,1)=[1,2,3]
      hf(:,2)=[2,1,3]
      hf(:,3)=[0,0,1]
! Outer sector 2 maps its local rows to combined Born rows 3,1,2.
      eto(:,1)=[1,2,3]
      eto(:,2)=[3,1,2]
      do i=0,3
         native_ids(3,1)=i
         do j=1,3
            if (i.eq.3.and.j.ne.1) cycle
            outer=event_flavour(1,j,hf)
            js=eto(outer,2)
            write(*,'(4i3)') i,j,outer,js
         enddo
      enddo
      end
"""


def extract():
    text = open(SRC).read()
    m = re.search(r'^ +integer function event_flavour.*?end function event_flavour\n',
                  text, re.S | re.M)
    assert m, 'event_flavour not found in weight_lines.f'
    return m.group(0)


@pytest.fixture(scope='module')
def run():
    if not shutil.which('gfortran'):
        pytest.skip('gfortran not available')
    keep = os.environ.get('DELTAR_MAP_BUILD')
    d = keep or tempfile.mkdtemp()
    os.makedirs(d, exist_ok=True)
    try:
        with open(os.path.join(d, 'stub.f'), 'w') as f:
            f.write('      module stub\n      integer, allocatable :: native_ids(:,:)\n'
                    '      contains\n' + extract() + '      end module\n')
        with open(os.path.join(d, 't.f'), 'w') as f:
            f.write(DRIVER)
        subprocess.run(['gfortran', '-ffixed-line-length-132', '-fcheck=all',
                        'stub.f', 't.f', '-o', 't'], cwd=d, check=True)
        out = subprocess.run([os.path.join(d, 't')], cwd=d, check=True,
                             capture_output=True, text=True).stdout
        return {tuple(map(int, l.split()[:2])): tuple(map(int, l.split()[2:]))
                for l in out.splitlines()}
    finally:
        if not keep:
            shutil.rmtree(d, ignore_errors=True)


def test_no_history_is_identity(run):
    assert [run[(0, j)][0] for j in (1, 2, 3)] == [1, 2, 3]


def test_identity_history(run):
    assert [run[(1, j)][0] for j in (1, 2, 3)] == [1, 2, 3]


def test_permuted_history_returns_outer_row(run):
    # history_flavours(outer,hist)=native, so the native row is inverted.
    assert [run[(2, j)][0] for j in (1, 2, 3)] == [2, 1, 3]


def test_partial_history_and_eto(run):
    assert run[(3, 1)] == (3, 2)
    # The S row the H line pairs with follows the outer sector's eto.
    assert [run[(2, j)][1] for j in (1, 2, 3)] == [1, 3, 2]
