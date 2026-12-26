"""Which squared orders MadFKS adds to the cross section.

The Born keeps only the orders within BORN_ORDERS, and each term of the EW
Sudakov approximation is added at the orders of its own LO: an [LOonly] output
does not declare any other one.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from madgraph.iolibs import file_writers as writers
from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


BORN_TEMPLATE = ROOT / 'madgraph/iolibs/template_files/bornmatrix_splitorders_fks.inc'
# The (QCD, QED) squared orders of the Born of e.g. b b~ > t t~
BORN = ((4, 0), (2, 2), (0, 4))


def write_orders(work, orders, born_orders, nlo_orders):
    """orders.inc and amp_split_orders.inc, as the exporter writes them."""
    (work / 'orders.inc').write_text('''\
      INTEGER NSPLITORDERS
      PARAMETER (NSPLITORDERS=2)
      CHARACTER*3 ORDERNAMES(NSPLITORDERS)
      DATA ORDERNAMES / 'QCD', 'QED' /
      INTEGER BORN_ORDERS(NSPLITORDERS), NLO_ORDERS(NSPLITORDERS)
      DATA BORN_ORDERS / %d, %d /
      DATA NLO_ORDERS / %d, %d /
      INTEGER QCD_POS, QED_POS
      PARAMETER (QCD_POS = 1)
      PARAMETER (QED_POS = 2)
      INTEGER AMP_SPLIT_SIZE, AMP_SPLIT_SIZE_BORN
      PARAMETER (AMP_SPLIT_SIZE = %d)
      PARAMETER (AMP_SPLIT_SIZE_BORN = %d)
      DOUBLE PRECISION AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      COMMON /TO_AMP_SPLIT/AMP_SPLIT, AMP_SPLIT_CNT
''' % (*born_orders, *nlo_orders, len(orders), len(BORN)))
    (work / 'amp_split_orders.inc').write_text(
        '      INTEGER IASO, AMP_SPLIT_ORDERS(%d, NSPLITORDERS)\n' % len(orders) +
        ''.join('      DATA (AMP_SPLIT_ORDERS(%d, IASO), IASO=1,NSPLITORDERS) / %d, %d /\n'
                % (i, *order) for i, order in enumerate(orders, 1)))


def build(work, *sources):
    """Compile the sources in work with the order helpers of the template."""
    for name, text in (('nexternal.inc', 'integer nexternal\nparameter(nexternal=5)'),
                       ('born_nhel.inc', 'integer max_bhel\nparameter(max_bhel=1)'),
                       ('has_ewsudakov.inc',
                        'logical has_ewsudakov\nparameter(has_ewsudakov=.true.)')):
        (work / name).write_text(''.join('      %s\n' % line for line in text.splitlines()))
    executable = work / 'check'
    result = subprocess.run(
        [shutil.which('gfortran'), '-O0', '-g', '-fcheck=all', '-std=legacy',
         '-ffixed-line-length-132', '-ffree-line-length-none', '-I', str(work),
         '-I', str(TEMPLATE), '-o', str(executable), *sources,
         str(TEMPLATE / 'splitorders_stuff.f')],
        cwd=work, capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return executable


def run(executable, *arguments):
    """The rows printed by the program, by their first word. An order that is
    not declared stops the program with exit code 0: ask for its last line."""
    result = subprocess.run([str(executable), *arguments], capture_output=True, text=True)
    output = result.stdout + result.stderr
    if result.returncode or 'DONE' not in result.stdout:
        raise AssertionError(output)
    rows = {}
    for line in result.stdout.splitlines():
        words = line.split()
        if words and words[0].startswith('CHECK_'):
            rows.setdefault(words[0][6:], []).append([float(word) for word in words[1:]])
    return rows


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestSudakovOrders(unittest.TestCase):
    """compute_ewsudakov and compute_ewsudakov_buffered with the orders of
    b b~ > t t~ [LOonly=QCD QED] --ewsudakov: LO1, LO2, LO3 and LO1 x QED^2.
    There is no LO1 x QCD^2 = (6, 0) and no LO2 x QED^2 = (2, 4)."""

    ORDERS = BORN + ((4, 2),)

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix='mg5_sudakov_orders_')
        cls.addClassCleanup(directory.cleanup)
        work = Path(directory.name)
        write_orders(work, cls.ORDERS, (4, 0), (6, 2))
        (work / 'ewsudakov_haslo.inc').write_text(
            '      LOGICAL HAS_LO1, HAS_LO2\n'
            '      PARAMETER (HAS_LO1=.TRUE.)\n'
            '      PARAMETER (HAS_LO2=.TRUE.)\n'
            '      INTEGER LO1_POS, LO2_POS\n'
            '      PARAMETER (LO1_POS=1)\n'
            '      PARAMETER (LO2_POS=2)\n')
        (work / 'coupl.inc').write_text('      double precision g\n      common/strong/g\n')
        (work / 'genps.inc').write_text('      integer ngraphs,ncolor\n'
                                        '      parameter(ngraphs=1,ncolor=1)\n')
        (work / 'support.f90').write_text(SUDAKOV_SUPPORT)
        (work / 'check.f90').write_text(SUDAKOV_PROGRAM)
        (work / 'routines.f').write_text(
            '      subroutine timing_off\n'
            '      implicit none\n'
            "      include 'timing_variables.inc'\n"
            '      timing_sampled=.false.\n'
            '      end\n' +
            fortran_routine(TEMPLATE / 'fks_singular.f', 'compute_ewsudakov') +
            fortran_routine(TEMPLATE / 'fks_buffered.f', 'compute_ewsudakov_buffered'))
        cls.executable = build(work, 'support.f90', 'routines.f', 'check.f90')

    def check_routine(self, name):
        added = run(self.executable, name)['ADDED']
        expected = []
        for mode in (0, 1):
            # f_b / g^4 = 3 / 2^4, twice the sum of the terms (stubs below)
            for terms in (1 + 2 + 4 + 8, 16 + 32):
                expected.append([20 + mode, 4, 2, 2 * 3 / 16 * terms * (mode + 1)])
        self.assertEqual(added, expected)

    def test_event_generation(self):
        self.check_routine('compute_ewsudakov')

    def test_fixed_order(self):
        self.check_routine('compute_ewsudakov_buffered')


SUDAKOV_SUPPORT = '''
module fks_phase_space_data
double precision :: p_born(0:3,4)=0d0,xiimax_cnt(-2:2)=1d0,xi_i_hat_ev=0d0,xi_i_hat_cnt(-2:2)=0d0
end module

module extra_weights
integer :: qcd_power,orders_tag
integer :: cpower_pos=-1
double precision :: wgtcpower
end module

! As the wrapper of an output: the EW terms at LO1 only, the QCD ones at LO2 only
subroutine fill_sudakov_terms
implicit none
include 'orders.inc'
include 'ewsudakov_haslo.inc'
double complex lsc(amp_split_size),ssc(amp_split_size),xxc(amp_split_size)
double complex par(amp_split_size),qcd(amp_split_size),parqcd(amp_split_size)
common /to_amp_ewsud_lsc/lsc
common /to_amp_ewsud_ssc/ssc
common /to_amp_ewsud_xxc/xxc
common /to_amp_ewsud_par/par
common /to_amp_ewsud_qcd/qcd
common /to_amp_ewsud_parqcd/parqcd
integer sud_mod
common /to_sud_mod/sud_mod
lsc=0d0; ssc=0d0; xxc=0d0; par=0d0; qcd=0d0; parqcd=0d0
lsc(lo1_pos)=1d0*(sud_mod+1)
ssc(lo1_pos)=2d0*(sud_mod+1)
xxc(lo1_pos)=4d0*(sud_mod+1)
par(lo1_pos)=8d0*(sud_mod+1)
qcd(lo2_pos)=16d0*(sud_mod+1)
parqcd(lo2_pos)=32d0*(sud_mod+1)
end subroutine

subroutine sudakov_wrapper(p)
double precision p(*)
call fill_sudakov_terms
end subroutine

subroutine sudakov_wrapper_frame(p,saveamp)
double precision p(*)
double complex saveamp(*)
call fill_sudakov_terms
end subroutine

subroutine sborn_frame(p,wgt)
double precision p(*),wgt
wgt=0d0
end subroutine

subroutine sborn_amp_saved_frame(p,amp2,jamp2,split,split_cnt,wgt,ans_cnt,saveamp)
double precision p(*),amp2(*),jamp2(*),split(*),wgt
double complex split_cnt(*),ans_cnt(*),saveamp(*)
wgt=0d0
end subroutine

subroutine add_wgt(type,orders,wgt1,wgt2,wgt3)
integer type,orders(2)
double precision wgt1,wgt2,wgt3
write(*,'(a,3(1x,i0),1x,es24.16)') 'CHECK_ADDED',type,orders,wgt1
end subroutine

subroutine add_wgt_buffered(type,orders,wgt1,wgt2,wgt3,wgt_born,wgt_real)
integer type,orders(2)
double precision wgt1,wgt2,wgt3,wgt_born,wgt_real
call add_wgt(type,orders,wgt1,wgt2,wgt3)
end subroutine

subroutine timing_enter(category)
integer category
end subroutine

subroutine timing_leave(category)
integer category
end subroutine
'''


SUDAKOV_PROGRAM = '''
program check
use fks_phase_space_data, only: p_born
implicit none
include 'coupl.inc'
character(len=32) :: routine
double precision :: wgt_born=0d0
double complex :: saveamp(1,1)=0d0
double precision f_b,f_nb
common /factor_nbody/f_b,f_nb
double precision xiscut_used,xibsvcut_used
common /cxiscut_used/xiscut_used,xibsvcut_used
call timing_off
g=2d0
f_b=3d0
f_nb=0d0
xiscut_used=1d0
xibsvcut_used=1d0
call get_command_argument(1,routine)
if (routine.eq.'compute_ewsudakov') then
 call compute_ewsudakov
else
 call compute_ewsudakov_buffered(p_born,wgt_born,saveamp)
endif
write(*,*) 'DONE'
end program
'''


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestBornOrders(unittest.TestCase):
    """sborn, sborn_amp and sborn_amp_vec of a Born with LO1 = 1, LO2 = 10 and
    LO3 = 100: BORN_ORDERS selects what is integrated. The counterterms have
    their own selection, from NLO_ORDERS."""

    NLO = ((6, 0), (4, 2), (2, 4), (0, 6))

    def check_selection(self, born_orders, expected, expected_qcd, expected_qed):
        orders = BORN + tuple(order for order in self.NLO)
        with tempfile.TemporaryDirectory(prefix='mg5_born_orders_') as directory:
            work = Path(directory)
            write_orders(work, orders, born_orders, [power + 2 for power in born_orders])
            pieces = {piece.split('(')[0].strip(): piece for piece in
                      BORN_TEMPLATE.read_text().split('recursive subroutine ')[1:]}
            source = ''.join('      recursive subroutine ' + pieces[name] for name in (
                'SBORN', 'SBORN_AMP', 'SBORN_AMP_VEC', 'FIRSTTIME_SETUP'))
            writer = writers.FortranWriter(str(work / 'born.f'))
            writer.writelines(source % dict(info_lines='', process_lines='', skip_amp_cnt='',
                                            nAmpSplitOrders=2, nSqAmpSplitOrders=3,
                                            ngraphs=1, ncolor=1))
            writer.close()
            # the check that a Sudakov output has one Born combination is not at stake
            (work / 'check.f90').write_text(BORN_PROGRAM)
            rows = run(build(work, 'born.f', 'check.f90'))
        split = [expected.get(order, 0.) for order in orders]
        for name in ('SBORN', 'SBORN_AMP', 'SBORN_AMP_VEC'):
            with self.subTest(routine=name, born_orders=born_orders):
                self.assertEqual(rows[name], [[sum(split)] + split])
        for name, counterterm in (('QCD', expected_qcd), ('QED', expected_qed)):
            with self.subTest(counterterm=name, born_orders=born_orders):
                self.assertEqual(rows[name], [[counterterm.get(order, 0.) for order in orders]])

    def test_lowest_order_only(self):
        """[QCD QED] without other orders: LO2 enters its QCD counterterm, not the Born"""
        self.check_selection((4, 0), {(4, 0): 1.},
                             {(6, 0): 1., (4, 2): 10.}, {(4, 2): 1.})

    def test_two_orders(self):
        self.check_selection((4, 2), {(4, 0): 1., (2, 2): 10.},
                             {(6, 0): 1., (4, 2): 10., (2, 4): 100.},
                             {(4, 2): 1., (2, 4): 10.})

    def test_second_order_only(self):
        """QCD^2<=2 QED^2<=2: LO1 and LO3 are not integrated"""
        self.check_selection((2, 2), {(2, 2): 10.},
                             {(4, 2): 10., (2, 4): 100.}, {(4, 2): 1., (2, 4): 10.})

    def test_all_orders(self):
        self.check_selection((4, 4), {(4, 0): 1., (2, 2): 10., (0, 4): 100.},
                             {(6, 0): 1., (4, 2): 10., (2, 4): 100.},
                             {(4, 2): 1., (2, 4): 10., (0, 6): 100.})


BORN_PROGRAM = '''
subroutine sborn_splitorders(p,amp2,jamp2,ans,saveamp)
implicit none
double precision p(*),amp2(*),jamp2(*)
double complex ans(2,0:3),saveamp(*)
ans=0d0
ans(1,0:3)=[111d0,1d0,10d0,100d0]
end subroutine

subroutine sborn_splitorders_vec(p,amp2,jamp2,ans,saveamp,ivec,iind,ifks,flav_idx)
implicit none
double precision p(*),amp2(*),jamp2(*)
double complex ans(2,0:3),saveamp(*)
integer ivec,iind,ifks,flav_idx
call sborn_splitorders(p,amp2,jamp2,ans,saveamp)
end subroutine

integer function getordpowfromindex_b(iorder,indx)
implicit none
include 'orders.inc'
include 'amp_split_orders.inc'
integer iorder,indx
getordpowfromindex_b=amp_split_orders(indx,iorder)
end function

program check
implicit none
include 'orders.inc'
double precision :: p(0:3,4)=0d0,ans,amp2(1),jamp2(0:1),split(amp_split_size)
double complex split_cnt(amp_split_size,2,nsplitorders),ans_cnt(2,nsplitorders),saveamp(1,1)
logical split_type_used(nsplitorders)
common/to_split_type_used/split_type_used
split_type_used=.true.
call sborn(p,ans)
write(*,*) 'CHECK_SBORN',ans,amp_split
call sborn_amp(p,amp2,jamp2,split,split_cnt,ans,ans_cnt,saveamp)
write(*,*) 'CHECK_SBORN_AMP',ans,split
write(*,*) 'CHECK_QCD',dble(split_cnt(:,1,qcd_pos))
write(*,*) 'CHECK_QED',dble(split_cnt(:,1,qed_pos))
call sborn_amp_vec(p,amp2,jamp2,split,split_cnt,ans,ans_cnt,saveamp,1,1,1,1)
write(*,*) 'CHECK_SBORN_AMP_VEC',ans,split
write(*,*) 'DONE'
end program
'''


if __name__ == '__main__':
    unittest.main()
