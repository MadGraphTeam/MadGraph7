"""Exercise the generated Fortran packing ABI at its real C call boundary."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from madgraph import MG5DIR
from madgraph.iolibs import export_fks, file_writers
from madmatrix.output import ProcessExporterMadMatrixNLOReal


@unittest.skipUnless(shutil.which('gfortran') and shutil.which('cc'), 'requires Fortran and C')
class TestProviderPacking(unittest.TestCase):
    def run_probe(self, probe, scalar_me2=True, born_prefetch=False):
        """Build the generated offload module against a fake provider and run
        probe. Without scalar_me2, no backend may evaluate real ME 2. With
        born_prefetch, the routing also drives the NLO Born prefetch of a fake
        mc_born_support, which logs its stages in born_stages."""
        # rows 7 and 8 are two flavours of real ME 1, which share its order
        # map; row 9 is real ME 2
        manifest = dict(real_matrix_elements=[dict(id=1, library_process_id='PMM_R',
            local_squared_orders=[[2], [3], [4]], backend_capabilities=dict(cuda=True, hip=True)),
            dict(id=2, library_process_id='PMM_S', local_squared_orders=[[2]],
                 backend_capabilities=dict(cuda=True, hip=True))],
            fks_rows=[dict(fks_row=7, real_me_id=1, fortran_flavour_index=2, local_to_global=[3,1,4]),
                      dict(fks_row=8, real_me_id=1, fortran_flavour_index=3, local_to_global=[3,1,4]),
                      dict(fks_row=9, real_me_id=2, fortran_flavour_index=1, local_to_global=[1])])
        if not scalar_me2:
            manifest['real_matrix_elements'][1]['backend_capabilities']['scalar'] = False
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with file_writers.FortranWriter(str(root/'real_me_chooser.f')) as chooser, \
                    file_writers.FortranWriter(str(root/'lum.f')) as lum:
                export_fks.ProcessExporterFortranFKS.write_real_wrappers(
                    None, chooser, lum, SimpleNamespace(real_processes=[]), None, None)
            exporter = object.__new__(ProcessExporterMadMatrixNLOReal)
            exporter._write_fortran_routing(manifest, name, born_prefetch=born_prefetch)
            (root/'nexternal.inc').write_text('integer, parameter :: nexternal=2\n')
            (root/'orders.inc').write_text('integer, parameter :: amp_split_size=4, nsplitorders=1, nlo_orders(1)=[3]\n')
            (root/'nlo_real_backend.inc').write_text('character(*), parameter :: default_backend="scalar"\n')
            (root/'provider.c').write_text("""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
static int calls = 0;
int call_count(void) { return calls; }
int mg7_nlo_real_initialize(void **ctx, const char *p, const char *d, const char *b) {
    *ctx = (void *)&calls;
    return 0;
}
void mg7_nlo_real_set_trace(void *ctx, void *input, void *output) {}
const char *mg7_nlo_real_last_error(void *ctx) { return ""; }
int mg7_nlo_real_available(void *ctx, int id) { return ctx && id == 1; }
int mg7_nlo_real_evaluate_ew(void *ctx, int row, size_t n, const double *p,
    const double *g, double e, const int32_t *f, double *res) {
    if (row != 1 || !n) abort();
    ++calls;
    for (size_t i = 0; i < n; ++i) {
        int lane = (int)g[i];
        if ((f[i] != 1 && f[i] != 2) || lane <= 0) abort();
        for (int mu = 0; mu < 4; ++mu)
            for (int leg = 0; leg < 2; ++leg)
                if (p[n*(2*mu+leg)+i] != 100*lane+10*mu+leg) abort();
        /* the flavour of the event shows in its first order */
        res[i] = g[i] + e + 100*(f[i]-1);
        res[n+i] = -g[i]/4;
        res[2*n+i] = 2*g[i];
    }
    return 0;
}
/* Real ME 1 has three diagrams; weight d of an event is 1000*lane + d. */
static int diagram_calls = 0;
int diagram_call_count(void) { return diagram_calls; }
int mg7_nlo_real_diagram_count(void *ctx, int id) { return id == 1 ? 3 : 0; }
int mg7_nlo_real_evaluate_ew_diagrams(void *ctx, int row, size_t n, const double *p,
    const double *g, double e, const int32_t *f, double *res, double *w) {
    if (!w) abort();
    ++diagram_calls;
    --calls;
    if (mg7_nlo_real_evaluate_ew(ctx, row, n, p, g, e, f, res)) abort();
    for (size_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d)
            w[d*n+i] = 1000*g[i] + d;
    return 0;
}
""")
            (root/'probe.f90').write_text(probe + """
subroutine amp_split_pos_to_orders(position, orders)
 integer position,orders(*)
 orders(1)=position
end subroutine
""")
            born = []
            if born_prefetch:
                born = ['born.f90']
                (root/'born.f90').write_text("""
module mc_born_support
  implicit none
  character(len=64) :: born_stages = ''
contains
  subroutine born_prefetch_begin()
    born_stages = trim(born_stages)//'b'
  end subroutine
  subroutine born_prefetch_recording(on)
    logical, intent(in) :: on
    born_stages = trim(born_stages)//merge('r','s',on)
  end subroutine
  subroutine born_prefetch_dispatch()
    born_stages = trim(born_stages)//'d'
  end subroutine
  subroutine born_prefetch_report()
    born_stages = trim(born_stages)//'p'
  end subroutine
end module
""")
            trace = Path(MG5DIR)/'Template/NLO/SubProcesses/mc_batch_trace.f90'
            env = {k: v for k, v in os.environ.items() if not k.startswith('MG7_')}
            for cmd in (['cc','-c','provider.c'],
                        ['gfortran','-fcheck=all','-ffree-line-length-none',trace,*born,
                         'nlo_real_offload.f90','probe.f90','provider.o','-o','probe'],
                        ['./probe']):
                result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            return result.stdout

    def test_explicit_ew_masks_order_strides_and_physical_flavour(self):
        self.run_probe("""
program probe
  use iso_c_binding
  implicit none
  integer :: i,j,k,n,stage,rows(9),flavs(9)
  real(8) :: p(0:3,2,9), g(9), ew, weights(9), amplitudes(4,9)
  logical :: mask(9),ok
  logical, external :: mc_provider_can_batch
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
  end interface
  if (mc_provider_can_batch(0,2).or.mc_provider_can_batch(7,1)) stop 1
  if (.not.mc_provider_can_batch(7,2).or..not.mc_provider_can_batch(8,3)) stop 2
  rows=7
  flavs=2
  do i=1,9
    g(i)=i
    do j=0,3
      do k=1,2
        p(j,k,i)=100*i+10*j+k-1
      enddo
    enddo
  enddo
  ! A caller flavour that is not the row's keeps the Fortran matrix element.
  mask=.true.
  flavs(4)=1
  call mg7_nlo_real_try_batch(p,g,2d0,amplitudes,weights,mask,9,rows,flavs,ok)
  if (ok.or.calls()/=0) stop 9
  flavs=2
  call mg7_nlo_real_try(p(:,:,1),amplitudes(:,1),weights(1),7,1,g(1),ok)
  if (ok.or.calls()/=0) stop 10
  mask=.false.
  call mg7_nlo_real_try_batch(p,g,2d0,amplitudes,weights,mask,9,rows,flavs,ok)
  if (.not.ok.or.calls()/=0.or.any(weights/=0).or.any(amplitudes/=0)) stop 3
  ! Two real matrix elements in one batch keep the Fortran matrix element.
  mask=.true.
  rows(5)=9
  flavs(5)=1
  call mg7_nlo_real_try_batch(p,g,2d0,amplitudes,weights,mask,9,rows,flavs,ok)
  if (ok.or.calls()/=0) stop 11
  rows=7
  flavs=2
  do stage=1,4
    n=9
    ew=5*stage
    select case(stage)
    case(1,3)
      mask=.false.
      mask(2:8:3)=.true.
    case(2)
      mask=.true.
    case(4)
      mask=.false.
      mask(1)=.true.
    end select
    call mg7_nlo_real_try_batch(p,g,ew,amplitudes,weights,mask,n,rows,flavs,ok)
    if (.not.ok.or.calls()/=stage) stop 4
    do i=1,n
      if(mask(i))then
        if(any(amplitudes(:,i)/=[-g(i)/4,0d0,g(i)+ew,0d0])) stop 5
        if(weights(i)/=0.75d0*g(i)+ew) stop 6
      else
        if(any(amplitudes(:,i)/=0).or.weights(i)/=0) stop 7
      endif
    enddo
  enddo
  call mc_evaluate_provider_batch(p,g,0.125d0,rows,flavs,5,weights,amplitudes,ok)
  if (.not.ok.or.calls()/=5.or.any(weights(:5)/=0.75d0*g(:5)+0.125d0)) stop 8
  ! Two flavours of one real matrix element in one batch, each event its own.
  rows(2:9:2)=8
  flavs(2:9:2)=3
  call mc_evaluate_provider_batch(p,g,0.5d0,rows,flavs,9,weights,amplitudes,ok)
  if (.not.ok.or.calls()/=6) stop 12
  do i=1,9
    if(any(amplitudes(:,i)/=[-g(i)/4,0d0,g(i)+0.5d0+100*(flavs(i)-2),0d0])) stop 13
    if(weights(i)/=0.75d0*g(i)+0.5d0+100*(flavs(i)-2)) stop 14
  enddo
end program
""")

    def test_fixed_order_prefetch_matches_single_events(self):
        """A cohort's recorded requests are evaluated in one call, and each
        integrand gets the bits of its own width-1 evaluation (Phase 3b)."""
        out = self.run_probe("""
program probe
  use iso_c_binding
  implicit none
  integer :: i,j,k,rows(4),flavs(4)
  real(8) :: p(0:3,2,4), g(4), amp(4), wgt, single(4), single_amp(4,4)
  logical :: ok
  complex(8) :: gal(2)
  common /weak/ gal
  integer, external :: mg7_fo_real_prefetch_mode
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
  end interface
  gal=(2d0,0d0)
  ! rows 7 and 8: two flavours of real ME 1; row 9: real ME 2, which no
  ! backend may evaluate
  rows=[7,8,9,7]
  flavs=[2,3,1,2]
  do i=1,4
    g(i)=i
    do j=0,3
      do k=1,2
        p(j,k,i)=100*i+10*j+k-1
      enddo
    enddo
  enddo
  if (mg7_fo_real_prefetch_mode()/=2) stop 1
  ! Width-1 results, outside any cohort.
  do i=1,4
    call mg7_nlo_real_try(p(:,:,i),single_amp(:,i),single(i),rows(i),flavs(i),g(i),ok)
    if (ok.neqv.(i/=3)) stop 2
  enddo
  if (calls()/=3) stop 3
  ! The prefetch pass of lanes 1..4 evaluates nothing and returns zero; the
  ! request of the unavailable real ME is not recorded.
  call mg7_fo_real_prefetch_begin()
  do i=1,4
    call mg7_fo_real_prefetch_record(i)
    call mg7_nlo_real_try(p(:,:,i),amp,wgt,rows(i),flavs(i),g(i),ok)
    if (.not.ok.or.wgt/=0d0.or.any(amp/=0d0)) stop 4
  enddo
  call mg7_fo_real_prefetch_record(0)
  if (calls()/=3) stop 5
  ! Rows 7 and 8 and both flavours go in one call.
  call mg7_fo_real_prefetch_dispatch()
  if (calls()/=4) stop 6
  ! Each lane finds its own result, in a different order.
  do i=4,1,-1
    call mg7_fo_real_prefetch_consume(i)
    call mg7_nlo_real_try(p(:,:,i),amp,wgt,rows(i),flavs(i),g(i),ok)
    if (ok.neqv.(i/=3)) stop 7
    if (i/=3) then
      if (wgt/=single(i).or.any(amp/=single_amp(:,i))) stop 8
    endif
  enddo
  if (calls()/=4) stop 9
  ! A request that was not recorded (lane 1 asking for lane 2's point) is
  ! evaluated alone.
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try(p(:,:,2),amp,wgt,rows(2),flavs(2),g(2),ok)
  if (.not.ok.or.wgt/=single(2).or.calls()/=5) stop 10
  call mg7_fo_real_prefetch_consume(0)
  ! A recorded request nobody consumes is counted as unused.
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,rows(1),flavs(1),g(1),ok)
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()
  if (calls()/=6) stop 11
  call mg7_fo_real_prefetch_report()
end program
""", scalar_me2=False)
        self.assertIn('MG7 FO real prefetch: mode=2, requests=4, batches=2, hits=3, '
                      'misses=1, unused=1, failed=0', out)

    def test_fixed_order_prefetch_diagram_weights(self):
        """Real-channel requests also return the diagram weights: they are
        batched apart from the plain requests, each lane gets the bits of its
        width-1 result, and a caller with too few slots keeps Fortran."""
        out = self.run_probe("""
program probe
  use iso_c_binding
  implicit none
  integer :: i,j,k
  real(8) :: p(0:3,2,3), g(3), amp(4), wgt, w(4), single(3), single_amp(4,3)
  real(8) :: single_w(4,3), plain
  logical :: ok
  complex(8) :: gal(2)
  common /weak/ gal
  integer, external :: mg7_fo_real_prefetch_mode
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
    integer(c_int) function diagram_calls() bind(C,name='diagram_call_count')
      import c_int
    end function
  end interface
  gal=(2d0,0d0)
  do i=1,3
    g(i)=i
    do j=0,3
      do k=1,2
        p(j,k,i)=100*i+10*j+k-1
      enddo
    enddo
  enddo
  if (mg7_fo_real_prefetch_mode()/=2) stop 1
  ! Width 1: rows 7 and 8 (two flavours of real ME 1).
  do i=1,2
    w=-1d0
    call mg7_nlo_real_try_diagrams(p(:,:,i),single_amp(:,i),single(i),6+i,1+i,g(i),w,4,ok)
    if (.not.ok) stop 2
    if (any(w/=[1000d0*i,1000d0*i+1,1000d0*i+2,0d0])) stop 3
    single_w(:,i)=w
  enddo
  call mg7_nlo_real_try(p(:,:,1),amp,plain,7,2,g(1),ok)
  if (diagram_calls()/=2.or.calls()/=1) stop 4
  ! Real ME 2 (row 9) has no library: Fortran, even for diagram weights.
  call mg7_nlo_real_try_diagrams(p(:,:,3),amp,wgt,9,1,g(3),w,4,ok)
  if (ok.or.any(w/=0d0)) stop 5
  ! A cohort: lane 1 asks for the plain and the diagram result of one
  ! point, lane 2 for a diagram result.
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,1),amp,wgt,7,2,g(1),w,4,ok)
  if (.not.ok.or.wgt/=0d0.or.any(w/=0d0)) stop 6
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,7,2,g(1),ok)
  call mg7_fo_real_prefetch_record(2)
  call mg7_nlo_real_try_diagrams(p(:,:,2),amp,wgt,8,3,g(2),w,4,ok)
  call mg7_fo_real_prefetch_record(0)
  ! One call for the two diagram requests, one for the plain one.
  call mg7_fo_real_prefetch_dispatch()
  if (diagram_calls()/=3.or.calls()/=2) stop 7
  call mg7_fo_real_prefetch_consume(2)
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,2),amp,wgt,8,3,g(2),w,4,ok)
  if (.not.ok.or.wgt/=single(2).or.any(amp/=single_amp(:,2))) stop 8
  if (any(w/=single_w(:,2))) stop 9
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,7,2,g(1),ok)
  if (.not.ok.or.wgt/=plain) stop 10
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,1),amp,wgt,7,2,g(1),w,4,ok)
  if (.not.ok.or.wgt/=single(1).or.any(w/=single_w(:,1))) stop 11
  if (diagram_calls()/=3.or.calls()/=2) stop 12
  call mg7_fo_real_prefetch_consume(0)
  call mg7_fo_real_prefetch_report()
end program
""", scalar_me2=False)
        self.assertIn('MG7 FO real prefetch: mode=2, requests=3, batches=2, hits=3, '
                      'misses=0, unused=0, failed=0', out)

    def test_diagram_refusal_keeps_fortran_for_diagram_requests(self):
        """A real ME whose weights do not fit (or that the library cannot
        give) keeps Fortran for its diagram requests from its first one on,
        in and out of a cohort; its plain requests stay offloaded."""
        out = self.run_probe("""
program probe
  use iso_c_binding
  implicit none
  integer :: j,k
  real(8) :: p(0:3,2), amp(4), wgt, w(2)
  logical :: ok
  complex(8) :: gal(2)
  common /weak/ gal
  integer, external :: mg7_fo_real_prefetch_mode
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
    integer(c_int) function diagram_calls() bind(C,name='diagram_call_count')
      import c_int
    end function
  end interface
  gal=(2d0,0d0)
  do j=0,3
    do k=1,2
      p(j,k)=100+10*j+k-1
    enddo
  enddo
  if (mg7_fo_real_prefetch_mode()/=2) stop 1
  ! Real ME 1 has three diagrams, the caller two slots.
  call mg7_nlo_real_try_diagrams(p,amp,wgt,7,2,1d0,w,2,ok)
  if (ok.or.any(w/=0d0)) stop 2
  call mg7_nlo_real_try_diagrams(p,amp,wgt,7,2,1d0,w,2,ok)
  if (ok) stop 3
  call mg7_nlo_real_try(p,amp,wgt,7,2,1d0,ok)
  if (.not.ok) stop 4
  ! In a cohort the diagram request is not recorded: zero in the prefetch
  ! pass, Fortran in the integrand.
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  call mg7_nlo_real_try_diagrams(p,amp,wgt,7,2,1d0,w,2,ok)
  if (.not.ok.or.wgt/=0d0) stop 5
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try_diagrams(p,amp,wgt,7,2,1d0,w,2,ok)
  if (ok) stop 6
  call mg7_fo_real_prefetch_consume(0)
  if (diagram_calls()/=0.or.calls()/=1) stop 7
  call mg7_fo_real_prefetch_report()
end program
""")
        self.assertEqual(out.count('diagram weights from the Fortran matrix element'), 1, out)
        self.assertIn('MG7 FO real prefetch: mode=2, requests=0, batches=0, hits=0, '
                      'misses=0, unused=0, failed=0', out)

    def test_fixed_order_prefetch_drives_the_born_stages(self):
        """The cohort stages begin, record, dispatch and report the Born
        prefetch of mc_born_support too (Phase 3c), each after the real
        prefetch has set its own state."""
        out = self.run_probe("""
program probe
  use mc_born_support, only: born_stages
  implicit none
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  call mg7_fo_real_prefetch_record(2)
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()
  call mg7_fo_real_prefetch_consume(1)
  call mg7_fo_real_prefetch_consume(0)
  call mg7_fo_real_prefetch_report()
  print '(2a)', 'stages=', trim(born_stages)
end program
""", born_prefetch=True)
        self.assertIn('stages=brrsdbp', out)

    def test_born_prefetch_build_uses_the_born_modules(self):
        manifest = dict(real_matrix_elements=[dict(id=1, library_process_id='PMM_R')])
        exporter = object.__new__(ProcessExporterMadMatrixNLOReal)
        with tempfile.TemporaryDirectory() as name:
            rules = {}
            for prefetch in (False, True):
                exporter._write_nlo_build_fragment(manifest, name, born_prefetch=prefetch)
                text = (Path(name)/'nlo_real_offload.mk').read_text()
                rules[prefetch] = text[text.index('nlo_real_offload.o:'):].split('\n\n')[0]
            self.assertNotIn('mc_born_support', rules[False])
            self.assertNotIn('$(LIBDIR)', rules[False])
            self.assertIn('$(LIBDIR)mc_born_support.mod', rules[True].splitlines()[0])
            self.assertIn('-I$(LIBDIR) $<', rules[True])
