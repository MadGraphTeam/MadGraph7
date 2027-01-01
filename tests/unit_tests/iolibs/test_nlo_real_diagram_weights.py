"""The real chooser of an mg7 output routes every request to the MadMatrix
bridge: diagram-weight requests, which fill the weights of the real-channel
partition itself, and batches, with the extra scale of each active event. It
has no Fortran real matrix element to fall back to
(dev/notes/nlo_mg7_fortran_free_phase3e.md, item 2b)."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from madmatrix.output import ProcessExporterMadMatrixNLOReal


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestNLORealDiagramRouting(unittest.TestCase):
    def test_chooser_routes_every_request_to_the_bridge(self):
        # REAL_AMP2 is sized for the largest real library
        manifest = dict(real_matrix_elements=[dict(id=1, diagram_count=2),
                                              dict(id=2, diagram_count=1)])
        includes = {
            'nexternal.inc': '      integer nexternal\n      parameter(nexternal=3)\n',
            'orders.inc': '      integer amp_split_size\n      parameter(amp_split_size=1)\n',
            'fks_info.inc': ('      integer REAL_FLAVOR_INDEX_D(2)\n'
                             '      parameter(REAL_FLAVOR_INDEX_D=(/4,5/))\n')}
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            ProcessExporterMadMatrixNLOReal._write_real_chooser(manifest, str(directory))
            chooser = (directory/'real_me_chooser.f').read_text()
            self.assertIn('REAL_AMP2(2)', (directory/'real_matrix_weights.inc').read_text())
            self.assertEqual(re.findall(r'(?im)^\s*call\s+(\w+)', chooser),
                             ['MG7_NLO_REAL_TRY_DIAGRAMS', 'MG7_NLO_REAL_TRY',
                              'MG7_NLO_REAL_TRY_BATCH'])
            for name, text in includes.items():
                (directory/name).write_text(text)
            (directory/'check.f90').write_text(DRIVER)
            result = subprocess.run(['gfortran', '-O0', '-fcheck=all',
                '-ffixed-line-length-132', 'real_me_chooser.f', 'check.f90', '-o', 'check'],
                cwd=directory, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            result = subprocess.run([str(directory/'check')], cwd=directory,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)


DRIVER = '''module route_state
integer :: plain_calls=0, diagram_calls=0, batch_calls=0
end module

program check_diagrams
use route_state
implicit none
real(8) real_amp2(2)
common /c_real_diagram_weights/real_amp2
logical get_real_diagram_weights
common /c_get_real_diagram_weights/get_real_diagram_weights
real(8) p(0:3,3),ret(1),wgt,g,all_g
real(8) pv(0:3,3,3),gv(3),retv(1,3),wgtv(3)
logical active(3)
integer coup_index(3)
complex(8) gal(2)
common /weak/gal
integer nfksprocess
common /c_nfksprocess/nfksprocess
common /strong/g,all_g
p=0d0
g=1.5d0
nfksprocess=2
! the BLOCK DATA leaves the weights off
if(get_real_diagram_weights) stop 1
real_amp2=-999d0
call smatrix_real(p,ret,wgt)
if(plain_calls/=1.or.diagram_calls/=0.or.wgt/=99d0) stop 2
if(any(real_amp2/=-999d0)) stop 3
! a request for the diagram weights: the bridge fills real_amp2 itself
get_real_diagram_weights=.true.
call smatrix_real(p,ret,wgt)
if(diagram_calls/=1.or.plain_calls/=1) stop 4
if(any(real_amp2/=[22d0,13d0]).or.wgt/=77d0.or.ret(1)/=77d0) stop 5
! a batch: one FKS row and flavour, the extra scale of the active events
gal=(0.25d0,0d0)
pv=0d0
gv=[1d0,2d0,3d0]
active=[.true.,.false.,.true.]
coup_index=[3,2,1]
call smatrix_real_vec_batch(pv,gv,retv,wgtv,active,coup_index,3,2,5)
if(batch_calls/=1.or.any(wgtv/=[1d0,0d0,3d0])) stop 6
end program

subroutine mg7_nlo_real_try_diagrams(p,ret,wgt,nfks,flavour,g,weights,nweights)
use route_state
implicit none
integer nfks,flavour,nweights
real(8) p(0:3,3),ret(1),wgt,g,weights(nweights)
diagram_calls=diagram_calls+1
if(nweights/=2.or.nfks/=2.or.flavour/=5.or.g/=1.5d0) stop 11
weights=[11d0*nfks,13d0]
ret=77d0
wgt=77d0
end subroutine

subroutine mg7_nlo_real_try(p,ret,wgt,nfks,flavour,g)
use route_state
implicit none
real(8) p(0:3,3),ret(1),wgt,g
integer nfks,flavour
plain_calls=plain_calls+1
if(nfks/=2.or.flavour/=5.or.g/=1.5d0) stop 12
ret=99d0
wgt=99d0
end subroutine

! the extra scale of running.py of a coupling slot
double precision function mg7_nlo_real_extra_scale_g(slot)
implicit none
integer slot
mg7_nlo_real_extra_scale_g=100d0*slot
end function

subroutine mg7_nlo_real_try_batch(p,g,g_extra,ew,ret,wgt,active,n,rows,flavs)
use route_state
implicit none
integer n,rows(n),flavs(n)
real(8) p(0:3,3,n),g(n),g_extra(n),ew,ret(1,n),wgt(n)
logical active(n)
batch_calls=batch_calls+1
if(any(rows/=2).or.any(flavs/=5).or.ew/=0.25d0) stop 13
! inactive events have no coupling slot of their own
if(any(g_extra/=[300d0,0d0,100d0])) stop 14
where(active)
 wgt=g
elsewhere
 wgt=0d0
end where
ret(1,:)=wgt
end subroutine
'''
