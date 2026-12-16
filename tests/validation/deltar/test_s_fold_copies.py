"""Check the actual Fortran conditional sum against an independent joint law."""
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse_copies import intervals, pooled
from sources import copy_cases

STUBS = """
module FKSParams
  integer MCSFoldCopies
end module
module mint_module
  integer,parameter :: ndim=3
  integer ifold(ndim), imode
  real(8) :: draw, observed(4)
contains
  subroutine record_s_copy_norms(a,b,c,d)
    real(8),intent(in) :: a,b,c,d
    observed=[a,b,c,d]
  end subroutine
end module
real(8) function ran2()
  use mint_module
  ran2=draw
end function
module mc_point_state
  type native_fold_sample
     real(8),allocatable :: s_uniform(:,:)
  end type
end module
module scale_module
  real(8) emsca_S(3,64,2,2),emsca_S_hard(3,64),saved
contains
  subroutine compute_shower_scale_nbody(p,flow,mass,u)
    integer flow
    real(8) p(0:3,*),mass
    real(8),optional :: u
    saved=-1d0
    if (present(u)) saved=u
  end subroutine
end module
module weight_lines
  integer,parameter :: n=1024
  integer icontr,niproc(n),group_size(n),group_member(n,1),itype(n),ifold_cnt(n),nFKS(n)
  integer deltar_scale_owner(2)
  logical H_event(n)
  real(8) unwgt(2,n),wgts(1,n),parton_iproc(2,n)
end module
"""

MAIN = """
program probe
  use weight_lines
  use scale_module
  use mint_module
  use FKSParams
  use mc_point_state
  use s_fold_copies
  implicit none
  integer count(3),eto(2,3),etoi(2,3),nr,granny(3),i,j,r,f,s,bad,ntest
  logical write_granny(3)
  common/cproc_combination/count,eto,etoi,nr
  common/write_granny_resonance/granny,write_granny
  real(8) collapsed(2),absolute,p(0:3,2)
  type(native_fold_sample) sample
  read(*,*) MCSFoldCopies,imode,ifold,bad,icontr,ntest
  call reset_copy_scales(sample,3)
  ! Three sectors, two resonance classes, two flavour permutations.
  count=2
  eto=reshape([1,2,2,1,1,2],[2,3])
  granny=[1,2,1]
  write_granny=.true.
  niproc=2
  group_size=0
  group_size(1)=icontr
  H_event=.false.
  collapsed=0d0
  p=0d0
  do i=1,icontr
     read(*,*) f,s,itype(i),parton_iproc(:,i)
     group_member(i,1)=i
     nFKS(i)=s
     ifold_cnt(i)=f
     wgts(1,i)=sum(parton_iproc(:,i))
     if (imode==1.and.itype(i)==14) cycle
     do j=1,2
        r=eto(j,s)
        collapsed(r)=collapsed(r)+parton_iproc(j,i)
     enddo
     draw=(100*s+f)/500d0
     call copy_scale(sample,s,f,p,s,1d0)
     emsca_S_hard(s,f)=saved
     emsca_S(s,f,:,:)=saved
  enddo
  if (bad==1) emsca_S(:,1,1,2)=0d0
  unwgt(:,1)=collapsed
  absolute=3d0+sum(abs(collapsed))
  call project_s_copies(absolute)
  write(*,*) absolute,observed
  do i=1,ntest
     read(*,*) draw
     unwgt(:,1)=collapsed
     call project_s_copies(granny=r)
     s=deltar_scale_owner(1)
     f=deltar_scale_owner(2)
     write(*,*) maxloc(abs(unwgt(:,1)),1),s,emsca_S_hard(s,f),granny(r),sum(unwgt(:,1))
  enddo
end program
"""


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    if not shutil.which('gfortran'):
        pytest.skip('requires gfortran')
    tmp = tmp_path_factory.mktemp('s_projection')
    for name, text in [('nexternal.inc', ''), ('genps.inc', '      integer, parameter :: maxproc=2'),
                       ('nFKSconfigs.inc', '      integer, parameter :: fks_configs=3'),
                       ('driver.f90', MAIN), ('stubs.f90', STUBS)]:
        (tmp/name).write_text(text+'\n')
    src = HERE.parents[2]/'Template/NLO/SubProcesses/s_fold_copies.f'
    shutil.copyfile(src, tmp/src.name)
    subprocess.run(['gfortran', '-std=f2008', '-ffixed-line-length-132', '-fcheck=all',
                    'stubs.f90', src.name, 'driver.f90', '-o', 'probe'], check=True, cwd=tmp)
    return tmp/'probe'


def example(k, step, corrupt=False, virtual=False):
    # Generate E,Y,P explicitly. The first ordinary slot has no radiation.
    # Each independently normalized copy includes rows of opposite signs.
    history = []
    joint = defaultdict(float)
    all_rows = []
    for c in range(k):
        rows = np.zeros(2)
        sectors = np.zeros(3)
        slots = {}
        for e, y, phi in np.ndindex(2, 2, 2):
            first = 1 + 4*e*k + 2*y + phi
            f = first + 4*c
            rad = np.zeros(3)
            base = np.zeros(3)
            for s in range(3):
                for typ in ([14] if virtual else [2, 5, 15] + [14]*(step == 1)):
                    if typ == 5 and first == 1:
                        continue
                    w = np.array([(c+1)*(-1)**c, -2*(-1)**c+.5])*(s+1)/(1+y+2*phi+e)
                    if typ == 5:
                        w *= [.5, -2.]
                    if typ == 14 and step == 1:
                        w *= 100.
                    history.append((f,s+1,typ,*w))
                    if step == 1 and typ == 14:
                        continue
                    rows += w if s != 1 else w[::-1]
                    sectors[s] += w.sum()
                    (rad if typ == 5 else base)[s] += w.sum()
            p = abs(rad) if rad.any() else abs(base)
            slots[first] = abs(sum(rad+base))*p/p.sum()
        all_rows.append(rows)
        parents = np.array([abs(sectors[0])+abs(sectors[2]), abs(sectors[1])])
        for g, gp in enumerate(parents/parents.sum()):
            for slot, probs in slots.items():
                for s, ps in enumerate(probs/sum(x.sum() for x in slots.values())):
                    for j, v in enumerate(rows):
                        joint[g+1,slot,s+1,j+1] += gp*ps*v
    before = np.abs(all_rows).sum()
    total = sum(abs(value) for value in joint.values())
    collapsed = abs(np.sum(all_rows, axis=0)).sum()
    expected, draws, cdf = [], [], 0.
    for (g,slot,s,j), value in sorted(joint.items()):
        if abs(value) < 1e-12:
            continue
        draws.append((cdf+abs(value)*.5)/total)
        cdf += abs(value)
        expected.append([j,s,(100*s+slot)/500.,g,np.sign(value)*total])
    lines = [f'{k} {step} {2*k} 2 2 {int(corrupt)} {len(history)} {len(draws)}']
    lines.extend(' '.join(map(str,x)) for x in history)
    lines.extend(map(str,draws))
    return '\n'.join(lines)+'\n', [3+total, before, total, collapsed, np.sum(all_rows)], expected


@pytest.mark.parametrize('k,step,virtual', [(2,1,False),(2,2,False),(4,2,False),(2,2,True)])
def test_joint_law(probe, k, step, virtual):
    text, masses, cdf = example(k, step, virtual=virtual)
    ans = subprocess.run([probe], input=text, text=True, check=True, capture_output=True)
    lines = ans.stdout.splitlines()
    np.testing.assert_allclose(np.fromstring(lines[0], sep=' '), masses, atol=2e-12)
    np.testing.assert_allclose(np.loadtxt(lines[1:], ndmin=2), cdf, atol=2e-12)
    assert masses[1] >= masses[2] - 2e-12 and masses[2] >= masses[3] - 2e-12
    if k == 2 and not virtual:
        # This example loses cancellation if the two scale outcomes
        # are resolved. An implementation collapsing them would fail.
        assert masses[1] > masses[2] > masses[3]


def test_no_combination_at_unequal_scales(probe):
    text, _, _ = example(2, 2, corrupt=True)
    ans = subprocess.run([probe], input=text, text=True, capture_output=True)
    assert ans.returncode and 'different starting scales' in ans.stderr


def test_all_proposals_and_fixed_mixture():
    # An accepted-only audit would see no gain. Include the virtual block
    # in the input to ensure that it is kept out of the ordinary estimate.
    rows = np.array([[2,0,.25,.25,.5,.25,.25,.25], [2,1,.75,.5,.5,.5,.5,.5],
                     [1,1,4.,-4.,4.,4.,4.,-4.], [2,1,1.,.75,.5,.5,.5,.5]])
    accepted = rows[rows[:,1] == 1][:,[0,2]]
    x = intervals(rows, accepted)
    np.testing.assert_allclose(x, [[1.,.75,.25,0.,0.],[1.,.75,0.,0.,0.]])
    stats = pooled([x])
    assert stats['before'] == pytest.approx((1-.75/1.125)/2)
    assert stats['after'] == .125
    v = intervals(rows, accepted, stream=1)
    np.testing.assert_allclose(v, [[4., -4., 0., 0., 4.]])
    # Two ordinary blocks and one virtual block. The negative virtual
    # event contributes one third, irrespective of its overshoot ratio.
    full = pooled([x, v])
    assert full['n_blocks'] == 3 and full['singletons'] == 1
    assert full['after'] == pytest.approx((2*.125 + 1)/3)
    assert full['before'] == pytest.approx((1-(2*.75-1)/(2*1.125+1))/2)
    assert full['negS_after'] == pytest.approx(1/3)
    assert stats['drop'] == pytest.approx(stats['before']-.125)
    with pytest.raises(ValueError):
        intervals(rows, accepted[::-1])
    with pytest.raises(ValueError):
        intervals(rows[[0,2,1,3]], accepted[[1,0,2]])
    with pytest.raises(ValueError):
        pooled([x[:1]])


def test_copy_study_settings():
    cases = copy_cases('dy')
    assert [c.s_copies for c in cases] == [1,2,4,1,1]
    assert [c.xi_folds*c.s_copies for c in cases] == [2,4,8,4,8]
    for c in cases:
        assert c.mode == 0 and c.fold and c.kl and not c.spread
