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


def test_combine_only_equal_written_states(tmp_path):
    """Exercise actual leader, scale and permutation code with bounds checking."""
    if not shutil.which('gfortran'):
        pytest.skip('gfortran not available')
    text = open(SRC).read()
    procedures = text[text.index('         integer function event_owner'):
                      text.index('         subroutine allocate_born_spread_lines')]
    stub = """\
      module stub
      implicit none
      integer icontr,icontr_picked,native_ids(3,3),nFKS(3),event_nFKS(3),ifold_cnt(3)
      integer group_size(3),group_start(3),group_cursor(3),group_members(3),group_owner(3)
      integer niproc(3),parton_pdg(3,3,3),need_match(3,3),itype(3)
      integer history_matches,history_opposite
      logical H_event(3)
      double precision momenta(0:3,3,3),unwgt(3,3),g_strong(3),y_bst(3)
      contains
"""
    program = """\
      end module
      program match
      use stub
      implicit none
      integer t,hf(3,2)
      double precision save(3,3)
      icontr=3
      group_size=0
      call add_group_member(1,1)
      call add_group_member(1,2)
      call add_group_member(3,3)
      call pack_contribution_groups()
      itype=[8,13,1]
      H_event=.true.
      icontr_picked=1
      if (picked_scale_contr().ne.2) error stop 1
      do t=0,10
         history_matches=0
         history_opposite=0
         H_event=.true.
         nFKS=[1,1,2]
         event_nFKS=1
         ifold_cnt=1
         y_bst=0d0
         momenta=0d0
         need_match=0
         g_strong=[1d0,2d0,2d0]
         native_ids=0
         native_ids(3,:)=[1,1,2]
         hf(:,1)=[2,1,0]
         hf(:,2)=[1,0,3]
         niproc=[2,2,3]
         parton_pdg=0
         parton_pdg(:,2,1)=[2,21,2]
         parton_pdg(:,1,3)=[2,21,2]
         unwgt=0d0
         unwgt(:,1)=[1d0,-2d0,0d0]
         unwgt(:,3)=[3d0,0d0,-1d0]
         select case(t)
         case(1)
            event_nFKS(3)=2
         case(2)
            ifold_cnt(3)=2
         case(3)
            g_strong(2)=1d0
         case(4)
            y_bst(3)=1d0
         case(5)
            need_match(3,3)=1
         case(6)
            momenta(1,3,3)=1d0
         case(7)
            parton_pdg(2,1,3)=1
         case(8)
            H_event(1)=.false.
         case(9)
            hf(1,1)=0
         case(10)
            hf(1,1)=3
         end select
         save=unwgt
         call combine_history_rows(3,hf)
         if (sum(unwgt).ne.sum(save)) error stop 2
         if (t.eq.0) then
            if (unwgt(2,1).ne.1d0.or.unwgt(1,3).ne.0d0.or.unwgt(3,3).ne.-1d0) error stop 3
            if (history_matches.ne.1.or.history_opposite.ne.1) error stop 4
            if (sum(abs(unwgt)).ne.sum(abs(save))-4d0) error stop 5
         else
            if (any(unwgt.ne.save).or.history_matches.ne.0) error stop 6
         endif
      enddo
      end
"""
    (tmp_path / 'match.f').write_text(stub + procedures + program)
    subprocess.run(['gfortran', '-ffixed-line-length-132', '-fcheck=all', 'match.f',
                    '-o', 'match'], cwd=tmp_path, check=True)
    subprocess.run(['./match'], cwd=tmp_path, check=True)
