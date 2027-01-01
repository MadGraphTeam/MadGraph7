"""The S function that fks_Sij keeps between two calls.

The MC subtraction and the real emission need the same S function of the
event.  fks_Sij keeps the last one.  The draws of a cohort take turns, so the
kept value must be used only if nothing it depends on has changed.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from madgraph import MG5DIR
from tests.unit_tests.fks.test_momentum_maps import fortran_routine

TEMPLATE = Path(MG5DIR) / 'Template/NLO'

DRIVER = '''program check_kept_sij
use fks_phase_space_data, only: shat,sqrtshat,ybst_til_tocm,p_i_fks_cnt
implicit none
include 'nexternal.inc'
integer, parameter :: ndraw=8,nround=4000
integer :: partners(nexternal,0:nexternal),types(nexternal),pdgs(nexternal),ifks,jfks
common/c_fks_inc/partners,types,pdgs
common/fks_indices/ifks,jfks
logical :: radiation(nexternal)
common/c_is_aorg/radiation
double precision :: pmass(nexternal)
common/to_mass/pmass
integer :: ncall
common/c_ncall/ncall
type draw
  integer :: sector=1
  double precision :: p(0:3,nexternal),xi,y,root,boost
end type
type(draw) :: draws(ndraw),other
double precision :: value,again,fresh
double precision, external :: fks_Sij,fks_Sij_fresh
integer :: i,round,kind,wrong,repeated,changed(8),seed(64)
seed=[(53*i,i=1,64)]
call random_seed(put=seed)
wrong=0
repeated=0
changed=0
do i=1,ndraw
  call new_draw(draws(i))
enddo
do round=1,nround
  i=1+int(ndraw*flat())
  call new_draw(draws(1+int(ndraw*flat())))
  call activate(draws(i))
! As in a history: MC term, soft and collinear counterterms, real emission.
  value=fks_Sij(draws(i)%p,ifks,jfks,draws(i)%xi,draws(i)%y)
  fresh=fks_Sij_fresh(draws(i)%p,ifks,jfks,draws(i)%xi,draws(i)%y)
  call compare(value,fresh)
  call compare(fks_Sij(draws(i)%p,ifks,jfks,0d0,draws(i)%y), &
       fks_Sij_fresh(draws(i)%p,ifks,jfks,0d0,draws(i)%y))
  call compare(fks_Sij(draws(i)%p,ifks,jfks,draws(i)%xi,1d0), &
       fks_Sij_fresh(draws(i)%p,ifks,jfks,draws(i)%xi,1d0))
  ncall=0
  again=fks_Sij(draws(i)%p,ifks,jfks,draws(i)%xi,draws(i)%y)
  call compare(again,fresh)
  repeated=repeated+ncall
! Change one thing at a time.
  do kind=1,8
    other=draws(i)
    call activate(other)
    select case(kind)
    case(1)
      other%p(:,nexternal-1)=other%p(:,nexternal-1)*1.5d0
    case(2)
      other%xi=0.9d0*other%xi
    case(3)
      other%y=0.9d0*other%y
    case(4)   ! same momenta, FKS pairs of another real process
      other%sector=3-other%sector
      call activate(other)
    case(5)
      ybst_til_tocm=0d0
    case(6)
      pmass(3)=pmass(3)*0.5d0
    case(7)
      jfks=3-jfks
    case(8)
      sqrtshat=1.0000001d0*sqrtshat
    end select
    again=fks_Sij(other%p,ifks,jfks,other%xi,other%y)
    fresh=fks_Sij_fresh(other%p,ifks,jfks,other%xi,other%y)
    call compare(again,fresh)
    if (fresh.ne.value) changed(kind)=changed(kind)+1
    call activate(draws(i))
    call compare(fks_Sij(draws(i)%p,ifks,jfks,draws(i)%xi,draws(i)%y),value)
  enddo
enddo
write(*,*) 'RESULT',wrong,repeated,changed
contains
 double precision function flat()
  call random_number(flat)
 end function
 subroutine compare(a,b)
  double precision, intent(in) :: a,b
  if (a.ne.b.or.a.ne.a) wrong=wrong+1
 end subroutine
 subroutine new_draw(d)
  type(draw), intent(out) :: d
  double precision :: c,s,angle,e,mass
  integer :: k
  d%sector=1+int(2*flat())
  d%root=200d0+800d0*flat()
! Without a boost the velocity of a massive leg enters the angle.
  d%boost=0d0
  if (flat().lt.0.5d0) d%boost=0.2d0*(flat()-0.5d0)
  d%xi=0.01d0+0.9d0*flat()
  d%y=2d0*flat()-1d0
  d%p(:,1)=d%root/2d0*[1d0,0d0,0d0,1d0]
  d%p(:,2)=d%root/2d0*[1d0,0d0,0d0,-1d0]
  do k=3,nexternal
    mass=merge(173d0,0d0,k.eq.3)
    e=5d0+90d0*flat()
    c=2d0*flat()-1d0
    s=sqrt(1d0-c**2)
    angle=6.283185307179586d0*flat()
    d%p(1:3,k)=e*[s*cos(angle),s*sin(angle),c]
    d%p(0,k)=sqrt(e**2+mass**2)
  enddo
 end subroutine
 subroutine activate(d)
  type(draw), intent(in) :: d
  pmass=[0d0,0d0,173d0,0d0,0d0]
  pdgs=[21,21,6,21,21]
  types=[8,8,3,8,8]
  radiation=[.true.,.true.,.false.,.true.,.true.]
  partners=0
  ifks=nexternal
  jfks=2
  partners(5,0:4)=[4,1,2,3,4]
! The gluons are listed in both orders; the quark of the other sector is not.
  partners(4,0:4)=[4,1,2,3,5]
  if (d%sector.eq.2) then
    partners(4,:)=0
    types(4)=3
    radiation(4)=.false.
  endif
  sqrtshat=d%root
  shat=d%root**2
  ybst_til_tocm=d%boost
  p_i_fks_cnt=0d0
  p_i_fks_cnt(:,0)=d%p(:,nexternal)/d%p(0,nexternal)*d%root/2d0
  p_i_fks_cnt(:,2)=p_i_fks_cnt(:,0)
 end subroutine
end program
'''


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestKeptSFunction(unittest.TestCase):

    def test_kept_value_is_the_fresh_one(self):
        source = ''.join(fortran_routine(TEMPLATE / 'SubProcesses/fks_Sij.f', name) for name in
                         ('fks_Sij', 'get_dkl_Sij', 'get_cms_energy',
                          'get_cms_costh_fks', 'costh_fks', 'h_damp'))
        fresh = fortran_routine(TEMPLATE / 'SubProcesses/fks_Sij.f', 'fks_Sij')
        self.assertEqual(fresh.count('kept=.true.'), 1)
        fresh = fresh.replace('kept=.true.', 'kept=.false.').replace('fks_Sij', 'fks_Sij_fresh')
        start = '      setsijzero=.false.\n      dkl_Sij=0.d0\n'
        self.assertEqual(source.count(start), 1)
        source = source.replace(start, start + '      call count_dkl()\n')
        # Only other helpers of fks_phase_space_helpers need the legacy dot.
        source += fortran_routine(TEMPLATE / 'Source/kin_functions.f', 'dot')
        count = '''      subroutine count_dkl()
      integer ncall
      common/c_ncall/ncall
      ncall=ncall+1
      end
'''
        with tempfile.TemporaryDirectory(prefix='mg-sij-') as name:
            path = Path(name)
            for include, lines in {
                    'nexternal.inc': ['integer nexternal,nincoming',
                                      'parameter(nexternal=5,nincoming=2)'],
                    'coupl.inc': [], 'pmass.inc': ['common/to_mass/pmass']}.items():
                (path / include).write_text(''.join('      %s\n' % line for line in lines))
            shutil.copy(TEMPLATE / 'SubProcesses/fks_powers.inc', path)
            (path / 'sij.f').write_text(source + fresh + count)
            (path / 'driver.f90').write_text(DRIVER)
            build = subprocess.run(
                ['gfortran', '-O', '-fcheck=all', '-ffixed-line-length-none', '-ffree-line-length-none',
                 '-I', '.', str(TEMPLATE / 'SubProcesses/fks_phase_space_data.f'),
                 str(TEMPLATE / 'SubProcesses/genps_fks_helpers.f'),
                 str(Path(MG5DIR) / 'HELAS/boostx.F'), str(Path(MG5DIR) / 'HELAS/rotxxx.F'),
                 'sij.f', 'driver.f90', '-o', 'check'], cwd=path, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            result = subprocess.run(['./check'], cwd=path, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        wrong, repeated, *changed = [int(word) for word in result.stdout.split('RESULT')[1].split()]
        self.assertEqual(wrong, 0, result.stdout)
        # The second call for the event computes nothing.
        self.assertEqual(repeated, 0, result.stdout)
        # Every change but that of xi and y (part of the key, not of the
        # value) gives another S function: a stale value would show.
        for kind in (0, 3, 4, 5, 6, 7):
            self.assertGreater(changed[kind], 100, result.stdout)


if __name__ == '__main__':
    unittest.main()
