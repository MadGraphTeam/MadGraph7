"""Hard remainder summed over the shower histories (hard_law=1 of DeltaR mode 3)."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE

DRIVER = '''
module mint_module
  integer, parameter :: max_fold=2
  integer(8) :: hard_counts(3)=0
  double precision :: hard_norms(2,2,2,4)=0d0
end module mint_module

double precision function alphas(q)
  double precision, intent(in) :: q
  alphas=0.12d0/(1d0+0.09d0*log(q/91.2d0))
end function alphas

double precision function uniform()
  double precision :: value
  common /test_uniform/ value
  uniform=value
end function uniform

program check
  use deltar_hard
  use mint_module, only: hard_counts
  implicit none
  integer, parameter :: labels=3
  double precision, parameter :: q(labels)=[40d0,90d0,25d0], q0(labels)=[1d0,1d0,30d0]
  double precision, parameter :: rho(labels)=[.8d0,.3d0,.9d0], m(labels)=[3d0,1.5d0,2d0]
  double precision, external :: uniform
  integer :: law,phi,k,a
  double precision :: value
  common /test_uniform/ value
  hard_active=.true.
  hard_restore=.true.
  do law=0,2
     do phi=0,2
        do k=1,3
           hard_u=law
           hard_phi=phi
           ! Label 3 is below its limit, unless its Born fails the cuts.
           call point([.5d0,.3d0,.2d0],[.true.,k.ne.2,k.ne.3])
        enddo
     enddo
  enddo
  ! The exported label follows the weights of the other histories (.3, .2).
  hard_u=0
  hard_phi=1
  call fill(1,[.5d0,.3d0,.2d0],[.true.,.false.,.false.])
  allocate(real_weight(maxproc,1))
  real_weight=6d0
  value=.55d0
  call hard_label(1,1,uniform,a,k)
  if (rows(a)%ihist.ne.2.or.k.ne.2) error stop 'exported label'
  value=.65d0
  call hard_label(1,1,uniform,a,k)
  if (rows(a)%ihist.ne.3) error stop 'second exported label'
  ! An invalid history removes the transport of the point.
  call fill(1,[.5d0,.3d0,.2d0],[.true.,.true.,.true.])
  k=hard_invalidate(1,1)
  if (cells(1)%valid.or.hard_counts(2).ne.1) error stop 'invalid history'
  write(*,'(a)') 'PASS'
contains
  subroutine fill(own,s,born)
    integer, intent(in) :: own
    double precision, intent(in) :: s(labels)
    logical, intent(in) :: born(labels)
    type(hard_row) :: y
    integer :: b
    call hard_reset()
    call hard_open(own,1,own)
    do b=1,labels
       y%ihist=b
       y%i=5
       y%j=b
       y%flow=1
       y%colours=0
       y%isr=b.eq.1
       y%born=born(b)
       y%endpoint=.true.
       y%s=s(b)/s(own)
       y%q=q(b)
       y%start=0d0
       y%rho=rho(b)
       y%u=reference_survival(q(b),500d0,2,1)
       y%exists=.true.
       y%positive=.true.
       y%open=.true.
       y%q0=q0(b)
       y%psi=.7d0
       y%m=0d0
       call hard_append(y,b.eq.own)
       call hard_counterterm(own,1,b,1,m(b)*s(b))
    enddo
  end subroutine fill

  subroutine point(s,born)
    ! Owners of one real point: the shared terms cancel in the sum.
    double precision, intent(in) :: s(labels)
    logical, intent(in) :: born(labels)
    double precision, parameter :: r=12d0
    double precision :: w(3),test,total,size,own
    type(hard_unit) :: x
    integer :: a,part
    total=0d0
    size=0d0
    own=0d0
    do a=1,labels
       if (born(a).and.q(a).le.q0(a)) cycle
       call fill(a,s,born)
       do part=0,1
          ! part 0 starts from q, part 1 from the hard start
          x%cell=1
          x%flavour=1
          x%mark=part
          x%r=s(a)*r
          x%m=m(a)*s(a)
          x%q=q(a)
          x%q0=q0(a)
          x%psi=.7d0
          x%cf=1d0
          x%born=born(a)
          x%open=.true.
          x%phi=start_share(x%r,x%m,x%born,x%q,x%q0,rho(a),x%open)
          if (x%phi.lt.0d0.or.x%phi.gt.1d0) error stop 'start share'
          x%once=.4d0*x%r
          x%twice=.1d0*x%r
          x%e1=.6d0
          x%e2=.5d0
          call hard_transport(x,w,test)
          if (abs(sum(w)-test).gt.1d-12*r) error stop 'identity of one label'
          total=total+sum(w)
          size=size+sum(abs(w))
       enddo
    enddo
    if (.not.size.gt.0d0) error stop 'nothing shared'
    if (abs(total).gt.1d-12*size) error stop 'total rate changed'
  end subroutine point
end program check
'''


LAW = '''
program check
  use FKSParams
  implicit none
  integer :: mode
  read(*,*) mode
  call FKSParamReader('card.dat',.false.,.true.)
  call set_hard_law(mode.eq.3)
  write(*,'(a,3(1x,i0))') 'law',hard_law,hard_law_survival,hard_law_start
end program check
'''


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestHardSum(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory(prefix='mg5_hard_sum_')
        self.addCleanup(tempdir.cleanup)
        self.work = Path(tempdir.name)
        includes = {
            'nexternal.inc': 'integer nexternal,nincoming\nparameter(nexternal=5,nincoming=2)',
            'nFKSconfigs.inc': 'integer fks_configs,fks_integrated\n'
                               'parameter(fks_configs=3,fks_integrated=3)',
            'genps.inc': 'integer maxproc\nparameter(maxproc=1)',
            'orders.inc': 'integer nsplitorders\nparameter(nsplitorders=1)'}
        for name, source in includes.items():
            (self.work / name).write_text(''.join('      ' + line + '\n' for line in source.splitlines()))

    def build(self, *sources):
        build = subprocess.run(
            ['gfortran', '-O1', '-fcheck=all', '-ffixed-line-length-132', '-I', '.',
             str(TEMPLATE / 'FKSParams.f90'), *map(str, sources), '-o', 'check'],
            cwd=self.work, capture_output=True, text=True)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)

    def run_check(self, text=''):
        return subprocess.run(['./check'], cwd=self.work, input=text, capture_output=True,
                              text=True, timeout=30)

    def test_shared_terms_cancel_at_every_real_point(self):
        head, program = DRIVER.split('program check', 1)
        (self.work / 'modules.f90').write_text(head)
        (self.work / 'check.f90').write_text('program check' + program)
        self.build('modules.f90', TEMPLATE / 'deltar_hard.f', 'check.f90')
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS', result.stdout)

    def test_the_sum_alone_selects_the_law(self):
        (self.work / 'check.f90').write_text(LAW)
        self.build('check.f90')
        card = self.work / 'card.dat'
        template = (TEMPLATE.parent / 'Cards/FKS_params.dat').read_text()
        self.assertNotIn('#hard_law\n', template)
        summed = template.replace('#MCExplicitKLSum\n.false.', '#MCExplicitKLSum\n.true.')
        for text, mode, law in ((template, 3, 0), (template, 0, 0), (summed, 3, 1), (summed, 0, 0)):
            card.write_text(text)
            result = self.run_check('%d\n' % mode)
            self.assertEqual(result.stdout.split(), ['law', str(law), '0', '0'], result.stderr)
            # An older card states the law. It must agree.
            for old in (0, 1):
                card.write_text(text + '#hard_law\n%d\n' % old)
                result = self.run_check('%d\n' % mode)
                if old == law:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('hard_law contradicts MCExplicitKLSum', result.stderr)
