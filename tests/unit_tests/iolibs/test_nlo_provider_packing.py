"""Exercise the generated Fortran packing ABI at its real C call boundary."""
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from madgraph import MG5DIR
from madgraph.iolibs import export_fks, file_writers
from madmatrix.output import ProcessExporterMadMatrixNLOReal


@unittest.skipUnless(shutil.which('gfortran') and shutil.which('cc'), 'requires Fortran and C')
class TestProviderPacking(unittest.TestCase):
    def run_probe(self, probe, backend='scalar', capabilities=None, stops=None,
                  running=0, blocks=('dim64f',), journal=None, born_prefetch=False):
        """Build the generated offload module against a fake provider and run
        probe. capabilities updates the backend_capabilities of the real MEs
        by id. Real ME running (none for 0) uses parameters that running.py
        evolves, of the param_card blocks in blocks. With stops, the probe must
        stop the run with that message (an mg7 output has no Fortran real
        matrix element to fall back to). With journal, the probe writes the
        ME journal at that path. With born_prefetch, the routing also drives
        the NLO Born prefetch of a fake mc_born_support, which logs its stages
        in born_stages."""
        # rows 7 and 8 are two flavours of real ME 1, which share its order
        # map; row 9 is real ME 2
        manifest = dict(real_matrix_elements=[dict(id=1, library_process_id='PMM_R',
            local_squared_orders=[[2], [3], [4]], backend_capabilities=dict(cuda=True, hip=True),
            diagram_count=3),
            dict(id=2, library_process_id='PMM_S', local_squared_orders=[[2]],
                 backend_capabilities=dict(cuda=True, hip=True), diagram_count=1)],
            fks_rows=[dict(fks_row=7, real_me_id=1, fortran_flavour_index=2, local_to_global=[3,1,4]),
                      dict(fks_row=8, real_me_id=1, fortran_flavour_index=3, local_to_global=[3,1,4]),
                      dict(fks_row=9, real_me_id=2, fortran_flavour_index=1, local_to_global=[1])])
        for real in manifest['real_matrix_elements']:
            real['backend_capabilities'].update((capabilities or {}).get(real['id'], {}))
            real['running'] = [dict(block=block, scale='mdl__%s__scale' % block)
                               for block in blocks] if real['id'] == running else None
        with tempfile.TemporaryDirectory() as name:
            # a P directory, under the model's ../../Source/MODEL
            root = Path(name)/'SubProcesses'/'P0'
            root.mkdir(parents=True)
            # writes real_me_chooser.f from scratch
            exporter = object.__new__(ProcessExporterMadMatrixNLOReal)
            exporter._write_fortran_routing(manifest, str(root), born_prefetch=born_prefetch)
            (root/'nexternal.inc').write_text('      integer, parameter :: nexternal=2,nincoming=2\n')
            (root/'orders.inc').write_text(
                '      integer, parameter :: amp_split_size=4, nsplitorders=1, nlo_orders(1)=[3]\n')
            (root/'nlo_real_backend.inc').write_text(
                'character(*), parameter :: default_backend="%s"\n' % backend)
            (root/'provider.c').write_text("""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int calls = 0;
int call_count(void) { return calls; }
int mg7_nlo_real_initialize(void **ctx, const char *p, const char *d, const char *b) {
    *ctx = (void *)&calls;
    return strcmp(b, "broken") == 0;
}
void mg7_nlo_real_set_trace(void *ctx, void *input, void *output) {}
const char *mg7_nlo_real_last_error(void *ctx) { return "fake provider error"; }
/* Real ME RUNNING_ME (none for 0) uses parameters that running.py evolves,
 * of BLOCKS param_card blocks: the constants of their evolution are nf and
 * g0 of each (here that of the first). */
static double running[2] = {-1, -1};
double running_constant(int i) { return running[i]; }
int mg7_nlo_real_set_running(void *ctx, double flavours, int blocks, const double *g0) {
    if (!RUNNING_ME || blocks != BLOCKS) abort();
    running[0] = flavours;
    running[1] = g0[0];
    return 0;
}
/* Real ME 1 has three local orders, real ME 2 one; a negative coupling
 * makes the evaluation fail. The running real ME is evaluated after its
 * constants are set, and its first order shows the extra scale of each
 * event; the others ignore it. */
int mg7_nlo_real_evaluate_ew(void *ctx, int row, size_t n, const double *p,
    const double *g, const double *gx, double e, const int32_t *f, double *res) {
    if ((row != 1 && row != 2) || !n || (row == RUNNING_ME && running[0] < 0)) abort();
    ++calls;
    for (size_t i = 0; i < n; ++i) {
        int lane = (int)g[i];
        double extra = row == RUNNING_ME ? 1000*gx[i] : 0;
        if (g[i] < 0) return 1;
        if (f[i] < 0 || f[i] > 2 || lane <= 0) abort();
        for (int mu = 0; mu < 4; ++mu)
            for (int leg = 0; leg < 2; ++leg)
                if (p[n*(2*mu+leg)+i] != 100*lane+10*mu+leg) abort();
        if (row == 2) {
            res[i] = 10*g[i] + e + extra;
            continue;
        }
        /* the flavour of the event shows in its first order */
        res[i] = g[i] + e + 100*(f[i]-1) + extra;
        res[n+i] = -g[i]/4;
        res[2*n+i] = 2*g[i];
    }
    return 0;
}
/* Real ME 1 has three diagrams; weight d of an event is 1000*lane + d.
 * Real ME 2 does not say. */
static int diagram_calls = 0;
int diagram_call_count(void) { return diagram_calls; }
int mg7_nlo_real_diagram_count(void *ctx, int id) { return id == 1 ? 3 : 0; }
int mg7_nlo_real_evaluate_ew_diagrams(void *ctx, int row, size_t n, const double *p,
    const double *g, const double *gx, double e, const int32_t *f, double *res, double *w) {
    if (!w || row != 1) abort();
    ++diagram_calls;
    --calls;
    if (mg7_nlo_real_evaluate_ew(ctx, row, n, p, g, gx, e, f, res)) return 1;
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

double precision function alphas(q)
 double precision q
 alphas=q/1d4
end function
""")
            templates = Path(MG5DIR)/'Template/NLO/SubProcesses'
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
            sources = [templates/'mc_batch_trace.f90', templates/'me_journal.f90',
                       templates/'mc_point_state.f',
                       *born, 'nlo_real_offload.f90', 'probe.f90', 'provider.o']
            if running:
                # the extra scale of the events, the scales of the param_card
                # blocks and the number of flavours, as the model sets them
                (root/'couplings.f90').write_text(
                    'module couplings\n double precision :: gother=0d0\n'
                    ' double precision, allocatable :: gother_vec(:)\nend module\n')
                (root/'cuts.inc').write_text(
                    '      INTEGER MAXJETFLAVOR\n      COMMON/TO_MIN_MAX_CUTS/MAXJETFLAVOR\n')
                model = Path(name)/'Source'/'MODEL'
                model.mkdir(parents=True)
                scales = ','.join('MDL__%s__SCALE' % block.upper() for block in blocks)
                (model/'input.inc').write_text(
                    '      DOUBLE PRECISION %s\n      COMMON/PARAMS_R/%s\n' % (scales, scales))
                sources = ['couplings.f90'] + sources + ['nlo_real_running.f']
            env = {k: v for k, v in os.environ.items() if not k.startswith('MG7_')}
            for cmd in (['cc','-c','-DRUNNING_ME=%d' % running,
                         '-DBLOCKS=%d' % len(blocks),'provider.c'],
                        ['gfortran','-I.','-fcheck=all','-ffree-line-length-none','-ffixed-line-length-132',
                         *sources,'-o','probe']):
                result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            if journal:
                env['MG7_ME_JOURNAL'] = journal
            result = subprocess.run(['./probe'], cwd=root, capture_output=True,
                                    text=True, env=env)
            output = result.stdout + result.stderr
            if stops is None:
                self.assertEqual(result.returncode, 0, output)
            else:
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(stops, output)
            return output

    def test_explicit_ew_masks_order_strides_and_physical_flavour(self):
        self.run_probe("""
program probe
  use iso_c_binding
  use mc_point_state, only: real_component_possible
  implicit none
  integer :: i,j,k,n,stage,rows(9),flavs(9)
  real(8) :: p(0:3,2,9), g(9), gx(9), ew, weights(9), amplitudes(4,9)
  logical :: mask(9),ok
  logical, external :: mc_provider_can_batch
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
  end interface
  if (.not.mc_provider_can_batch(7,2).or..not.mc_provider_can_batch(8,3)) stop 2
  ! A row that has not come to the bridge yet can have every component
  if (.not.all([(real_component_possible(i,9),i=1,4)])) stop 17
  if (.not.mc_provider_can_batch(9,1)) stop 15
  ! Position 2 is not in the order map, position 4 is above the NLO orders
  do j=7,8
    if (any([(real_component_possible(i,j),i=1,4)].neqv.[.true.,.false.,.true.,.false.])) stop 18
  enddo
  if (any([(real_component_possible(i,9),i=1,4)].neqv.[.true.,.false.,.false.,.false.])) stop 19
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
  gx=0d0
  mask=.false.
  call mg7_nlo_real_try_batch(p,g,gx,2d0,amplitudes,weights,mask,9,rows,flavs)
  if (calls()/=0.or.any(weights/=0).or.any(amplitudes/=0)) stop 3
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
    call mg7_nlo_real_try_batch(p,g,gx,ew,amplitudes,weights,mask,n,rows,flavs)
    if (calls()/=stage) stop 4
    do i=1,n
      if(mask(i))then
        if(any(amplitudes(:,i)/=[-g(i)/4,0d0,g(i)+ew,0d0])) stop 5
        if(weights(i)/=0.75d0*g(i)+ew) stop 6
      else
        if(any(amplitudes(:,i)/=0).or.weights(i)/=0) stop 7
      endif
    enddo
  enddo
  call mc_evaluate_provider_batch(p,g,gx,0.125d0,rows,flavs,5,weights,amplitudes,ok)
  if (.not.ok.or.calls()/=5.or.any(weights(:5)/=0.75d0*g(:5)+0.125d0)) stop 8
  ! Two flavours of one real matrix element in one batch, each event its own.
  rows(2:9:2)=8
  flavs(2:9:2)=3
  call mc_evaluate_provider_batch(p,g,gx,0.5d0,rows,flavs,9,weights,amplitudes,ok)
  if (.not.ok.or.calls()/=6) stop 12
  do i=1,9
    if(any(amplitudes(:,i)/=[-g(i)/4,0d0,g(i)+0.5d0+100*(flavs(i)-2),0d0])) stop 13
    if(weights(i)/=0.75d0*g(i)+0.5d0+100*(flavs(i)-2)) stop 14
  enddo
end program
""")

    def test_fixed_order_prefetch_matches_single_events(self):
        """A cohort's recorded requests are evaluated in one call per real
        ME, and each integrand gets the bits of its own width-1 evaluation
        (Phase 3b)."""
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
  ! rows 7 and 8: two flavours of real ME 1; row 9: real ME 2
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
    call mg7_nlo_real_try(p(:,:,i),single_amp(:,i),single(i),rows(i),flavs(i),g(i))
      enddo
  if (calls()/=4) stop 3
  ! The prefetch pass of lanes 1..4 evaluates nothing and returns zero.
  call mg7_fo_real_prefetch_begin()
  do i=1,4
    call mg7_fo_real_prefetch_record(i)
    call mg7_nlo_real_try(p(:,:,i),amp,wgt,rows(i),flavs(i),g(i))
    if (wgt/=0d0.or.any(amp/=0d0)) stop 4
  enddo
  call mg7_fo_real_prefetch_record(0)
  if (calls()/=4) stop 5
  ! Rows 7 and 8 and both flavours go in one call, row 9 in another.
  call mg7_fo_real_prefetch_dispatch()
  if (calls()/=6) stop 6
  ! Each lane finds its own result, in a different order.
  do i=4,1,-1
    call mg7_fo_real_prefetch_consume(i)
    call mg7_nlo_real_try(p(:,:,i),amp,wgt,rows(i),flavs(i),g(i))
    if (wgt/=single(i).or.any(amp/=single_amp(:,i))) stop 8
  enddo
  if (calls()/=6) stop 9
  ! A request that was not recorded (lane 1 asking for lane 2's point) is
  ! evaluated alone.
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try(p(:,:,2),amp,wgt,rows(2),flavs(2),g(2))
  if (wgt/=single(2).or.calls()/=7) stop 10
  call mg7_fo_real_prefetch_consume(0)
  ! A recorded request nobody consumes is counted as unused.
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,rows(1),flavs(1),g(1))
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()
  if (calls()/=8) stop 11
  call mg7_fo_real_prefetch_report()
end program
""")
        self.assertIn('MG7 FO real prefetch: mode=2, requests=5, batches=3, hits=4, '
                      'misses=1, unused=1', out)

    def test_fixed_order_prefetch_diagram_weights(self):
        """Real-channel requests also return the diagram weights: they are
        batched apart from the plain requests, and each lane gets the bits
        of its width-1 result."""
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
    call mg7_nlo_real_try_diagrams(p(:,:,i),single_amp(:,i),single(i),6+i,1+i,g(i),w,4)
        if (any(w/=[1000d0*i,1000d0*i+1,1000d0*i+2,0d0])) stop 3
    single_w(:,i)=w
  enddo
  call mg7_nlo_real_try(p(:,:,1),amp,plain,7,2,g(1))
  if (diagram_calls()/=2.or.calls()/=1) stop 4
  ! A cohort: lane 1 asks for the plain and the diagram result of one
  ! point, lane 2 for a diagram result.
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,1),amp,wgt,7,2,g(1),w,4)
  if (wgt/=0d0.or.any(w/=0d0)) stop 6
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,7,2,g(1))
  call mg7_fo_real_prefetch_record(2)
  call mg7_nlo_real_try_diagrams(p(:,:,2),amp,wgt,8,3,g(2),w,4)
  call mg7_fo_real_prefetch_record(0)
  ! One call for the two diagram requests, one for the plain one.
  call mg7_fo_real_prefetch_dispatch()
  if (diagram_calls()/=3.or.calls()/=2) stop 7
  call mg7_fo_real_prefetch_consume(2)
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,2),amp,wgt,8,3,g(2),w,4)
  if (wgt/=single(2).or.any(amp/=single_amp(:,2))) stop 8
  if (any(w/=single_w(:,2))) stop 9
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try(p(:,:,1),amp,wgt,7,2,g(1))
  if (wgt/=plain) stop 10
  w=-1d0
  call mg7_nlo_real_try_diagrams(p(:,:,1),amp,wgt,7,2,g(1),w,4)
  if (wgt/=single(1).or.any(w/=single_w(:,1))) stop 11
  if (diagram_calls()/=3.or.calls()/=2) stop 12
  call mg7_fo_real_prefetch_consume(0)
  call mg7_fo_real_prefetch_report()
end program
""")
        self.assertIn('MG7 FO real prefetch: mode=2, requests=3, batches=2, hits=3, '
                      'misses=0, unused=0', out)

    def test_running_real(self):
        """A real ME that uses parameters that running.py evolves gets the
        constants of their evolution when the bridge starts, and, with the
        physical G of each event, the strong coupling at its extra scale,
        which the model sets. Two fixed-order requests that differ only in
        it are evaluated apart. The ME journal records the constants under
        their UMAMI names."""
        journal = os.path.join(tempfile.mkdtemp(), 'journal.txt')
        self.addCleanup(shutil.rmtree, os.path.dirname(journal))
        out = self.run_probe("""
program probe
  use iso_c_binding
  use couplings, only: gother, gother_vec
  implicit none
  integer :: i,j,k,rows(3),flavs(3),maxjetflavor
  real(8) :: p(0:3,2,3), g(3), gx(3), amp(4,3), wgt(3), mdl__dim64f__scale
  logical :: ok, mask(3)
  complex(8) :: gal(2)
  common /weak/ gal
  common /to_min_max_cuts/ maxjetflavor
  common /params_r/ mdl__dim64f__scale
  logical, external :: mc_provider_can_batch
  double precision, external :: mg7_nlo_real_extra_scale_g
  integer, external :: mg7_fo_real_prefetch_mode
  interface
    integer(c_int) function calls() bind(C,name='call_count')
      import c_int
    end function
    real(c_double) function constant(i) bind(C,name='running_constant')
      import c_int, c_double
      integer(c_int), value :: i
    end function
  end interface
  gal=(2d0,0d0)
  rows=9
  flavs=1
  do i=1,3
    g(i)=i
    gx(i)=0.25d0*i
    do j=0,3
      do k=1,2
        p(j,k,i)=100*i+10*j+k-1
      enddo
    enddo
  enddo
  ! The model: 5 flavours, alpha_s = 0.04 at the scale of block dim64f, and
  ! the extra scale of the event (slot 0) and of coupling slot 4.
  maxjetflavor=5
  mdl__dim64f__scale=400d0
  allocate(gother_vec(8))
  gother_vec=0d0
  gother_vec(4)=0.75d0
  gother=0.125d0
  if (mg7_nlo_real_extra_scale_g(0)/=0.125d0) stop 1
  if (mg7_nlo_real_extra_scale_g(4)/=0.75d0) stop 2
  if (.not.mc_provider_can_batch(9,1)) stop 3
  if (constant(0)/=5d0.or.constant(1)/=sqrt(4d0*3.141592653589793d0*0.04d0)) stop 4
  ! 0 until the model sets an extra scale: the bridge then keeps the
  ! param card values
  gother=0d0
  if (mg7_nlo_real_extra_scale_g(0)/=0d0) stop 12
  if (mg7_nlo_real_extra_scale_g(3)/=0d0) stop 13
  gother=0.125d0
  mask=.true.
  call mg7_nlo_real_try_batch(p,g,gx,2d0,amp,wgt,mask,3,rows,flavs)
  if (calls()/=1.or.any(wgt/=10*g+2d0+1000*gx)) stop 5
  call mc_evaluate_provider_batch(p,g,gx,0.5d0,rows,flavs,3,wgt,amp,ok)
  if (.not.ok.or.calls()/=2.or.any(wgt/=10*g+0.5d0+1000*gx)) stop 6
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),9,1,g(1))
  if (calls()/=3.or.wgt(1)/=10d0+2d0+125d0) stop 7
  ! One point twice in the cohort of lane 1, at two extra scales: one
  ! call, and each request finds its own result.
  if (mg7_fo_real_prefetch_mode()/=2) stop 8
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  gother=0.25d0
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),9,1,g(1))
  gother=0.5d0
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),9,1,g(1))
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()
  if (calls()/=4) stop 9
  call mg7_fo_real_prefetch_consume(1)
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),9,1,g(1))
  if (wgt(1)/=10d0+2d0+500d0) stop 10
  gother=0.25d0
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),9,1,g(1))
  if (wgt(1)/=10d0+2d0+250d0.or.calls()/=4) stop 11
  call mg7_fo_real_prefetch_consume(0)
  call mg7_fo_real_prefetch_report()
end program
""", running=2, journal=journal)
        self.assertIn('MG7 FO real prefetch: mode=2, requests=2, batches=1, hits=2, '
                      'misses=0, unused=0', out)
        with open(journal) as stream:
            parameters = dict(line.split()[1:] for line in stream if line.startswith('PARAM '))
        self.assertEqual(parameters, {
            'umami:running_flavours': struct.pack('>d', 5.).hex().upper(),
            'umami:running_g0:dim64f':
                struct.pack('>d', math.sqrt(4 * math.pi * 0.04)).hex().upper()})

    PROBE_HEAD = """
program probe
  use iso_c_binding
  implicit none
  integer :: j,k,rows(2),flavs(2)
  real(8) :: p(0:3,2,2), g(2), gx(2), amp(4,2), wgt(2), w(2)
  logical :: ok, mask(2)
  logical, external :: mc_provider_can_batch
  complex(8) :: gal(2)
  common /weak/ gal
  integer, external :: mg7_fo_real_prefetch_mode
  gal=(2d0,0d0)
  g=[1d0,2d0]
  gx=0d0
  do j=0,3
    do k=1,2
      p(j,k,1)=100+10*j+k-1
      p(j,k,2)=200+10*j+k-1
    enddo
  enddo
  mask=.true.
"""

    def stop_probe(self, body, stops, **options):
        return self.run_probe(self.PROBE_HEAD + body + '\nend program\n',
                              stops=stops, **options)

    def test_every_refusal_stops_the_run(self):
        """An mg7 output has no Fortran real matrix element: every request
        the bridge cannot answer stops the run with the reason."""
        # a row with another flavour than its sector's
        self.stop_probe('call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),7,1,g(1))',
                        'FKS row 7 with flavour 1 has no real matrix element')
        self.stop_probe('ok = mc_provider_can_batch(0,2)',
                        'FKS row 0 with flavour 2 has no real matrix element')
        # one batch, two real matrix elements
        self.stop_probe("""
  rows=[7,9]
  flavs=[2,1]
  call mg7_nlo_real_try_batch(p,g,gx,2d0,amp,wgt,mask,2,rows,flavs)""",
                        'MG7 NLO real batch of several real matrix elements')
        # diagram weights that do not fit, or that the library does not give
        self.stop_probe('call mg7_nlo_real_try_diagrams(p(:,:,1),amp(:,1),wgt(1),7,2,g(1),w,2)',
                        'MG7 NLO real diagram weights failed for real ME 1')
        self.stop_probe('call mg7_nlo_real_try_diagrams(p(:,:,1),amp(:,1),wgt(1),9,1,g(1),w,2)',
                        'MG7 NLO real diagram weights failed for real ME 2')
        # an evaluation that fails, alone or in a cohort
        self.stop_probe('call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),7,2,-1d0)',
                        'MG7 NLO real evaluation failed for real ME 1')
        self.stop_probe("""
  if (mg7_fo_real_prefetch_mode()/=2) stop 2
  call mg7_fo_real_prefetch_begin()
  call mg7_fo_real_prefetch_record(1)
  call mg7_nlo_real_try(p(:,:,1),amp(:,1),wgt(1),7,2,-1d0)
  call mg7_fo_real_prefetch_record(0)
  call mg7_fo_real_prefetch_dispatch()""",
                        'MG7 NLO real evaluation failed for real ME 1')
        # the bridge, the backend and the capabilities of the real MEs
        self.stop_probe('ok = mc_provider_can_batch(7,2)',
                        'MG7 NLO real bridge unavailable', backend='broken')
        self.stop_probe('ok = mc_provider_can_batch(7,2)',
                        'has no Fortran real matrix elements', backend='fortran')
        self.stop_probe('ok = mc_provider_can_batch(7,2)',
                        'MG7 NLO real MEs 1 have several squared orders, which '
                        'the cuda backend does not return',
                        backend='cuda', capabilities={1: dict(cuda=False)})
        self.stop_probe('ok = mc_provider_can_batch(7,2)',
                        'MG7 NLO real MEs 2 use parameters that running.py '
                        'evolves, which the hip backend does not evaluate',
                        backend='hip', capabilities={2: dict(cuda=False, hip=False)},
                        running=2)
        # the hip refusal leaves a cuda run alone
        self.run_probe(self.PROBE_HEAD + """
  if (.not.mc_provider_can_batch(7,2)) stop 3
end program
""", backend='cuda', capabilities={1: dict(hip=False)})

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
        manifest = dict(real_matrix_elements=[dict(id=1, library_process_id='PMM_R',
                                                    running=None)])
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
