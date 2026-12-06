"""Check MINT's iteration estimator and recovery after rejected iterations."""

import itertools
import math
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_mint_channels import SUPPORT
from tests.unit_tests.fks.mint_fixture import mint_runtime_modules


ROOT = pathlib.Path(__file__).resolve().parents[3]


def combine(means, errors):
    """Independent linear-coefficient oracle for the legacy central estimator."""
    weights = [1.]
    weight_error = errors[0]
    for error in errors[1:]:
        previous = error / (weight_error + error)
        current = weight_error / (weight_error + error)
        weights = [previous * weight for weight in weights] + [current]
        weight_error = 1. / math.sqrt(1. / weight_error**2 + 1. / error**2)
    return (sum(weight * mean for weight, mean in zip(weights, means)),
            math.sqrt(sum((weight * error)**2
                          for weight, error in zip(weights, errors))),
            weight_error, weights)


# Numbers of phase-space points of the iterations in the program below
# (doubling, as in MINT); they only matter where the grids are fixed.
POINTS = [100., 200., 400., 800., 1600.]


def combine_points(means, errors, points):
    """Oracle for MINT step 1 of (N)LO+PS runs: weights from the number of points."""
    total = sum(points)
    weights = [n / total for n in points]
    return (sum(w * m for w, m in zip(weights, means)),
            math.sqrt(sum((w * e)**2 for w, e in zip(weights, errors))),
            weights)


# Two equally likely outcomes per iteration with expectation 3: an upward
# fluctuation that comes with a larger error estimate, as for a skewed
# weight distribution. Must match the 'skewed' cases of the program.
SKEWED = ((5., 4.), (1., 1.))


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestMintUncertainty(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='mg5-mint-errors-')
        cls.path = pathlib.Path(cls.directory.name)
        source = (ROOT / 'Template/NLO/SubProcesses/mint_module.f90').read_text()
        (cls.path / 'mint_module.f90').write_text(source.replace('private', 'public'))
        (cls.path / 'support.f90').write_text(SUPPORT)
        (cls.path / 'check.f90').write_text(PROGRAM)
        result = subprocess.run(
            ['gfortran', '-O0', '-g', '-fcheck=all', '-ffpe-trap=zero,invalid',
             '-ffree-line-length-none',
             '-o', 'check', 'support.f90',
             str(ROOT / 'Template/NLO/SubProcesses/virtual_surrogate.f90'),
             *mint_runtime_modules(cls.path),
             'mint_module.f90', 'check.f90'],
            cwd=cls.path, capture_output=True, text=True)
        if result.returncode:
            cls.directory.cleanup()
            raise AssertionError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_case(self, case):
        result = subprocess.run([str(self.path / 'check'), case], cwd=self.path,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return {parts[1]: list(map(float, parts[2:]))
                for line in result.stdout.splitlines()
                if (parts := line.split()) and parts[0] == 'CHECK'}

    def assert_combined(self, result, means, errors):
        expected_mean, expected_error, harmonic, weights = combine(means, errors)
        self.assertAlmostEqual(result['TOTAL'][0], expected_mean, places=13)
        self.assertAlmostEqual(result['TOTAL'][1], expected_error, places=13)
        self.assertAlmostEqual(result['NORM'][0], harmonic, places=13)
        return weights

    def test_two_equal_errors_are_unchanged(self):
        result = self.run_case('equal2')
        self.assert_combined(result, [5., 9.], [2., 2.])
        self.assertAlmostEqual(result['TOTAL'][0], 7.)
        self.assertAlmostEqual(result['TOTAL'][1], math.sqrt(2.))

    def test_unequal_errors_follow_actual_mean_weights(self):
        result = self.run_case('unequal')
        self.assert_combined(result, [5., 9., -2., 4., 11.], [1., 4., 2., 3., 1.5])
        # The legacy harmonic number selects weights, but is not their error.
        self.assertGreater(result['TOTAL'][1], result['NORM'][0])
        # Histograms must receive the old harmonic selector, not the new error.
        self.assertAlmostEqual(result['HWU'][0], 1.5)
        self.assertAlmostEqual(result['HWU'][1], combine([5., 9., -2., 4.],
                                                       [1., 4., 2., 3.])[2])

    def test_equal_error_recursion_retains_late_iteration_weights(self):
        result = self.run_case('equal5')
        self.assert_combined(result, [5., 9., -2., 4., 11.], [2.] * 5)
        self.assertAlmostEqual(result['TOTAL'][1] / result['NORM'][0],
                               1.0769226076780012)

    def test_reported_variance_matches_exhaustive_independent_noise(self):
        # Enumerate every independent +/-sigma outcome for five iterations.
        # The population variance is exact and does not reuse the combiner.
        mean, population_variance, reported_variance = self.run_case('ensemble')['ENSEMBLE']
        self.assertAlmostEqual(mean, 3.)
        self.assertAlmostEqual(population_variance, reported_variance, places=13)

    def test_channels_use_total_weights_and_retain_zero_error_history(self):
        result = self.run_case('unequal')
        weights = combine([5., 9., -2., 4., 11.], [1., 4., 2., 3., 1.5])[3]
        channel_means = ([0., 3., 0., 1., -2.], [5., 6., -2., 3., 13.])
        channel_errors = ([0., 3.2, 0., 2.4, 1.2], [1., 3.6, 2., 2.7, 1.35])
        for key, means, errors in zip(('CHANNEL1', 'CHANNEL2'), channel_means,
                                      channel_errors):
            self.assertAlmostEqual(result[key][0], sum(w * x for w, x in zip(weights, means)))
            self.assertAlmostEqual(result[key][1], math.sqrt(sum((w * e)**2
                                                                 for w, e in zip(weights, errors))))
        self.assertAlmostEqual(result['TOTAL'][0], result['CHANNEL1'][0] + result['CHANNEL2'][0])
        self.assertGreater(result['CHANNEL1'][1], 0.)
        self.assertTrue(math.isfinite(result['CHANNEL1_CHI2'][0]))
        # A total second moment contains cross-channel covariance already.
        self.assertNotAlmostEqual(result['TOTAL'][1]**2,
                                  result['CHANNEL1'][1]**2 + result['CHANNEL2'][1]**2)

    def test_mc_and_automatic_callers_use_same_variance_rule(self):
        for mode in ('mc', 'adaptive'):
            with self.subTest(mode=mode):
                self.assert_combined(self.run_case(mode), [5., 9., -2., 4., 11.],
                                     [1., 4., 2., 3., 1.5])

    def test_last_three_window_and_signed_zero_or_negative_first_mean(self):
        for mode, first in (('unequal', -2.), ('lastzero', 0.), ('lastnegative', -7.)):
            with self.subTest(mode=mode):
                result = self.run_case(mode)
                mean, error, _, _ = combine([first, 4., 11.], [2., 3., 1.5])
                self.assertAlmostEqual(result['LAST3'][0], mean)
                self.assertAlmostEqual(result['LAST3'][1], error)

    def test_last_three_skips_optional_zero_error_entry(self):
        result = self.run_case('lastskip')
        mean, error, _, _ = combine([4., 11.], [3., 1.5])
        self.assertAlmostEqual(result['LAST3'][0], mean)
        self.assertAlmostEqual(result['LAST3'][1], error)

    def test_reset_clears_weight_state_and_accuracy_uses_propagated_error(self):
        result = self.run_case('accuracy')
        self.assertEqual(result['ACCURACY'], [0., 1.])
        self.assertEqual(result['RESET'], [0., 0., 0.])
        self.assertEqual(result['RESTART'], [3., 2., 2.])

    def test_large_fluctuations_rejected_only_on_adapting_grids(self):
        for mode, outliers in (('reject', (4,)), ('reject_fo', (4,)),
                               ('reject_twice', (4, 5)),
                               ('reject_separate', (4, 7))):
            with self.subTest(mode=mode):
                result = self.run_case(mode)
                if mode == 'reject_fo':
                    means = [10. * j for j in range(1, 11) if j not in outliers]
                    self.assertEqual(result['INCLUDED'], [len(means)])
                    self.assert_combined(result, means, [1.] * len(means))
                else:
                    # MINT step 1 of an MC@NLO run (fixed grids) keeps every
                    # iteration: dropping one for its large fluctuation selects
                    # on the values. Equal numbers of points: a plain average.
                    means = [1e6 if j in outliers else 10. * j for j in range(1, 11)]
                    errors = [4e5 if j in outliers else 1. for j in range(1, 11)]
                    self.assertEqual(result['INCLUDED'], [10.])
                    mean, error, _ = combine_points(means, errors, [1.] * 10)
                    self.assertAlmostEqual(result['TOTAL'][0] / mean, 1., places=12)
                    self.assertAlmostEqual(result['TOTAL'][1] / error, 1., places=12)

    def test_mint1_two_stage(self):
        # MINT step 1 of an MC@NLO run with a requested accuracy (1%): pilot
        # iterations (doubling from 80*ndim = 320 points, mean 10, variance
        # per point s^2) until the pilot's error is <= 2% after at least 3
        # iterations, then one final iteration (mean 20) whose size is
        # 1.3 (s/(mean accuracy))^2, at least 31*320 points with the pilot and
        # at most the points of itmax=12 doubling iterations. Only the final
        # iteration enters the result.
        first, pilot = 320, [320 * 2**k for k in range(11)]
        for mode, s, calls in (
                ('twostage', 9., pilot[:3] + [round(1.3 * (9. / 0.1)**2)]),
                ('twostage_floor', 2., pilot[:3] + [31 * first - sum(pilot[:3])]),
                ('twostage_cap', 1e3, pilot + [first * 4095 - sum(pilot)])):
            with self.subTest(mode=mode):
                result = self.run_case(mode)
                self.assertEqual(result['CALLS'], calls)
                self.assertEqual(result['INCLUDED'], [1.])
                self.assertAlmostEqual(result['TOTAL'][0], 20., places=12)
                self.assertAlmostEqual(result['TOTAL'][1], s / math.sqrt(calls[-1]), places=12)

    def test_mint_step1_weights_iterations_by_points(self):
        result = self.run_case('mint1')
        means, errors = [5., 9., -2., 4., 11.], [1., 4., 2., 3., 1.5]
        mean, error, weights = combine_points(means, errors, POINTS)
        self.assertAlmostEqual(result['TOTAL'][0], mean, places=13)
        self.assertAlmostEqual(result['TOTAL'][1], error, places=13)
        self.assertAlmostEqual(result['POINTS'][0], sum(POINTS))
        channel_means = ([0., 3., 0., 1., -2.], [5., 6., -2., 3., 13.])
        channel_errors = ([0., 3.2, 0., 2.4, 1.2], [1., 3.6, 2., 2.7, 1.35])
        for key, cmeans, cerrors in zip(('CHANNEL1', 'CHANNEL2'), channel_means,
                                        channel_errors):
            self.assertAlmostEqual(result[key][0], sum(w * x for w, x in zip(weights, cmeans)))
            self.assertAlmostEqual(result[key][1], math.sqrt(sum((w * e)**2
                                                                 for w, e in zip(weights, cerrors))))
        mean3, error3, _ = combine_points([-2., 4., 11.], [2., 3., 1.5], POINTS[2:])
        self.assertAlmostEqual(result['LAST3'][0], mean3)
        self.assertAlmostEqual(result['LAST3'][1], error3)

    def test_mint_step1_weight_does_not_depend_on_own_error(self):
        self.assertAlmostEqual(self.run_case('mint1')['TOTAL'][0],
                               self.run_case('mint1other')['TOTAL'][0], places=13)

    def test_mint_step1_unbiased_when_value_and_error_are_correlated(self):
        # All 2^5 outcomes of five iterations in which an upward fluctuation
        # comes with a larger error. With fixed grids the expectation of the
        # combination must be that of a single iteration.
        self.assertAlmostEqual(self.run_case('skewed_mint1')['SKEWED'][0], 3., places=13)
        # Grid set-up and fixed order keep the 1/error weights (adapting
        # grids), which are biased for such an ensemble.
        legacy = sum(combine([SKEWED[k][0] for k in pattern],
                             [SKEWED[k][1] for k in pattern])[0]
                     for pattern in itertools.product((0, 1), repeat=5)) / 32.
        self.assertAlmostEqual(self.run_case('skewed_fo')['SKEWED'][0], legacy, places=12)
        self.assertLess(legacy, 2.6)


PROGRAM = r'''
program check_mint_errors
use mint_module
implicit none
character(len=16) :: mode
integer :: j,count,pattern,calls(20)
logical :: done1,done2
double precision :: spread,value
double precision :: means(5),errors(5),first_channel(5),e1,e2,total,total_squared,noise
call get_command_argument(1,mode)
fixed_order=.true.
nlo_ps=.false.
nchans=2
imode=0
double_events=.false.
if(index(mode,'mint1').eq.1) then
 fixed_order=.false.
 imode=1
endif
if(mode.eq.'mc') fixed_order=.false.
if(mode.eq.'adaptive') double_events=.true.
if(index(mode,'reject').eq.1) then
 fixed_order=mode.eq.'reject_fo'
 nchans=1
 imode=1
 ndim=4
 n_ord_virt=0
 ifold=1
 ncalls0=100
 itmax=10
 accuracy=0d0
 iconfigs(1)=1
 ans=1d0
 virtual_fraction=1d0
 nhits=0
 nhits_in_grids=0
 regridded=.false.
 call setup_basic_mint
 call setup_imode_1
 call setup_common
 do j=1,10
  call start_iteration
  ntotcalls=ncalls
  iteration_points=dble(ncalls)
  vtot(1:2,0:1)=10d0*j
  etot(1:2,0:1)=1d0
  if(j.eq.4.or.(mode.eq.'reject_twice'.and.j.eq.5).or. &
       (mode.eq.'reject_separate'.and.j.eq.7)) then
   ! An unmistakable outlier triggers the production 30% rejection rule.
   vtot(1:2,0:1)=1d6
   etot(1:2,0:1)=4d5
  endif
  call update_accumulated_results
 enddo
 write(*,*) 'CHECK INCLUDED',nit_included
 write(*,*) 'CHECK TOTAL',ans(2,0),unc(2,0)
 write(*,*) 'CHECK NORM',iteration_weight_unc(2)
 stop
endif
if(index(mode,'twostage').eq.1) then
 fixed_order=.false.
 nchans=1
 imode=1
 ndim=4
 n_ord_virt=0
 ifold=1
 ncalls0=0
 itmax=12
 accuracy=0.01d0
 iconfigs(1)=1
 ans=1d0
 virtual_fraction=1d0
 nhits=0
 nhits_in_grids=0
 regridded=.false.
 spread=9d0
 if(mode.eq.'twostage_floor') spread=2d0
 if(mode.eq.'twostage_cap') spread=1d3
 call setup_basic_mint
 call setup_imode_1
 call setup_common
 count=0
 do while(nit.lt.itmax)
  call start_iteration
  count=count+1
  calls(count)=ncalls
  ntotcalls=ncalls
  iteration_points=dble(ncalls)
  value=10d0
  if(mint1_final) value=20d0
  vtot(1:2,0:1)=value
  etot(1:2,0:1)=spread/sqrt(dble(ncalls))
  call update_accumulated_results
 enddo
 write(*,*) 'CHECK CALLS',calls(1:count)
 write(*,*) 'CHECK TOTAL',ans(2,0),unc(2,0)
 write(*,*) 'CHECK INCLUDED',nit_included
 stop
endif
if(index(mode,'skewed').eq.1) then
 nchans=1
 if(mode.eq.'skewed_mint1') then
  fixed_order=.false.
  imode=1
 endif
 total=0d0
 do pattern=0,31
  call setup_common
  do j=1,5
   nit=j
   vtot=0d0
   etot=0d0
   if(btest(pattern,j-1)) then
    vtot(1:2,0:1)=1d0
    etot(1:2,0:1)=1d0
   else
    vtot(1:2,0:1)=5d0
    etot(1:2,0:1)=4d0
   endif
   iteration_points=100d0*2**(j-1)
   call combine_iterations
  enddo
  total=total+ans(2,0)
 enddo
 write(*,*) 'CHECK SKEWED',total/32d0
 stop
endif
if(mode.eq.'ensemble') then
 nchans=1
 errors=[1d0,4d0,2d0,3d0,1.5d0]
 total=0d0
 total_squared=0d0
 do pattern=0,31
  call setup_common
  do j=1,5
   nit=j
   noise=errors(j)
   if(btest(pattern,j-1)) noise=-noise
   vtot=0d0
   etot=0d0
   vtot(1:2,0)=3d0+noise
   vtot(1:2,1)=vtot(1:2,0)
   etot(1:2,0:1)=errors(j)
   call combine_iterations
  enddo
  total=total+ans(2,0)
  total_squared=total_squared+ans(2,0)**2
 enddo
 write(*,*) 'CHECK ENSEMBLE',total/32d0,total_squared/32d0-(total/32d0)**2,unc(2,0)**2
 stop
endif
call setup_common
count=5
means=[5d0,9d0,-2d0,4d0,11d0]
errors=[1d0,4d0,2d0,3d0,1.5d0]
first_channel=[0d0,3d0,0d0,1d0,-2d0]
if(mode.eq.'equal2') then
 count=2
 errors=2d0
elseif(mode.eq.'equal5') then
 errors=2d0
elseif(mode.eq.'lastzero') then
 means(3)=0d0
elseif(mode.eq.'lastnegative') then
 means(3)=-7d0
elseif(mode.eq.'mint1other') then
 errors=[3d0,1d0,5d0,0.5d0,2d0]
endif
do j=1,count
 nit=j
 vtot=0d0
 etot=0d0
 vtot(2,0)=means(j)
 vtot(2,1)=first_channel(j)
 vtot(2,2)=means(j)-first_channel(j)
 vtot(1,0:2)=abs(vtot(2,0:2))
 etot(1:2,0)=errors(j)
 e1=.8d0*errors(j)
 e2=.9d0*errors(j)
 if(j.eq.1.or.j.eq.3) then
  e1=0d0
  e2=errors(j)
 endif
 etot(1:2,1)=e1
 etot(1:2,2)=e2
 if(mode.eq.'lastskip'.and.j.eq.3) etot(2,0)=0d0
 iteration_points=100d0*2**(j-1)
 call combine_iterations
 call combine_final_three_iterations
enddo
write(*,*) 'CHECK TOTAL',ans(2,0),unc(2,0)
write(*,*) 'CHECK CHANNEL1',ans(2,1),unc(2,1)
write(*,*) 'CHECK CHANNEL2',ans(2,2),unc(2,2)
write(*,*) 'CHECK CHANNEL1_CHI2',chi2(2,1)
write(*,*) 'CHECK NORM',iteration_weight_unc(2)
write(*,*) 'CHECK HWU',HwU_values
write(*,*) 'CHECK LAST3',ans_l3(2),unc_l3(2)
write(*,*) 'CHECK POINTS',included_points(2)
if(mode.eq.'accuracy') then
 chi2=0d0
 min_it=0
 ! Disable the optional final-three stopping alternative for this check.
 ans_l3(1)=1d0
 unc_l3(1)=1d99
 accuracy=(iteration_weight_unc(1)+unc(1,0))/(2d0*ans(1,0))
 call check_desired_accuracy(done1)
 accuracy=2d0*unc(1,0)/ans(1,0)
 call check_desired_accuracy(done2)
 write(*,*) 'CHECK ACCURACY',merge(1,0,done1),merge(1,0,done2)
 call setup_common
 write(*,*) 'CHECK RESET',iteration_weight_unc(2),ans(2,0),unc(2,0)
 nit=1
 vtot(1:2,0)=3d0
 etot(1:2,0)=2d0
 call combine_iterations
 write(*,*) 'CHECK RESTART',ans(2,0),unc(2,0),iteration_weight_unc(2)
endif
end program
'''
