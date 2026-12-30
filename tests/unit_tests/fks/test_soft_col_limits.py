"""Numerical regressions for the MC/ME limit test and convergence checker.

Compile the actual test routines with controlled amplitudes and phase-space
weights. No generated process, PDFs or loop libraries are needed.
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import fortran_routine


ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "Template/NLO/SubProcesses"


@unittest.skipUnless(shutil.which("gfortran"), "requires gfortran")
class TestSoftColLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory(prefix="mg5_soft_col_limits_")
        cls.addClassCleanup(cls.tempdir.cleanup)
        cls.work = Path(cls.tempdir.name)
        (cls.work / "nexternal.inc").write_text(
            "      integer nexternal,nincoming\n"
            "      parameter (nexternal=5,nincoming=2)\n")
        (cls.work / "orders.inc").write_text(
            "      integer amp_split_size\n"
            "      parameter (amp_split_size=3)\n"
            "      double precision amp_split(amp_split_size)\n"
            "      common /test_amp_split/amp_split\n")
        (cls.work / "nFKSconfigs.inc").write_text(
            "      integer fks_integrated\n      parameter(fks_integrated=6)\n")
        (cls.work / "mint_module.f90").write_text(
            "module mint_module\n"
            "  integer :: ndim=5, iconfig=1\n"
            "end module mint_module\n")
        routines = [fortran_routine(TEMPLATE / "fks_singular.f", name)
                    for name in ("checkres", "xprintout")]
        routines += [fortran_routine(TEMPLATE / "test_soft_col_limits.f", name)
                     for name in ("compute_towards_limit", "compute_in_the_limit",
                                  "check_limits", "read_input_file")]
        (cls.work / "limits.f").write_text("\n".join(routines))
        cls.executable = cls.work / "check_limits"
        command = [shutil.which("gfortran"), "-O2", "-std=legacy",
                   "-ffixed-line-length-none", "-fcheck=bounds", "-I", str(cls.work),
                   str(TEMPLATE / "fks_phase_space_data.f"),
                   str(cls.work / "mint_module.f90"),
                   str(ROOT / "tests/input_files/check_soft_col_limits.f90"),
                   str(cls.work / "limits.f"),
                   "-o", str(cls.executable)]
        result = subprocess.run(command, cwd=cls.work, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout)

    def check_limits(self, case):
        result = subprocess.run([str(self.executable), case], cwd=self.work,
                                text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("PASS " + case, result.stdout)

    def test_roundoff_plateau(self):
        self.check_limits("roundoff")

    def test_convergence_and_finite_offsets(self):
        self.check_limits("convergence")

    def test_missing_mc_counterterms_fail(self):
        self.check_limits("missing_mc")

    def test_native_sector_and_order_normalization(self):
        self.check_limits("native_sector")

    def test_fixed_order_normalization(self):
        self.check_limits("fixed_order")

    def diagnostic_input(self, xi, y):
        return subprocess.run([str(self.executable), "read_input"], cwd=self.work,
                              input=f"1\n1 -0.1\n-1 -0.1\n{xi} {y}\n20 20\n0\n",
                              text=True, capture_output=True)

    def test_fixed_soft_collinear_overlap_input(self):
        result = self.diagnostic_input("0.0001", "0.9999")
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn("PASS read_input", result.stdout)

    def test_invalid_fixed_input(self):
        for xi, y, message in (("0", "0.5", "Fixed xi"),
                               ("0.5", "1", "Fixed y"),
                               ("NaN", "0.5", "Fixed xi")):
            with self.subTest(xi=xi, y=y):
                result = self.diagnostic_input(xi, y)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stdout)


@unittest.skipUnless(shutil.which("gfortran"), "requires gfortran")
class TestOrdinaryPointsBeforeLimits(unittest.TestCase):
    """A MadMatrix library drops the helicities that do not contribute to the
    first events it is called with. The limit test has to start with ordinary
    points: its own first events are steps towards the soft limit of two
    points, where helicities that matter elsewhere vanish
    (dev/notes/nlo_limit_test_helicity_choice.md)."""

    MADMATRIX = ROOT / "madgraph/iolibs/template_files/madmatrix/backend"

    @staticmethod
    def includes(work):
        """The generated files that the driver and the fixture include"""
        (work / "nexternal.inc").write_text(
            "      integer nexternal,nincoming\n"
            "      parameter (nexternal=5,nincoming=2)\n")
        (work / "orders.inc").write_text(
            "      integer amp_split_size\n"
            "      parameter (amp_split_size=3)\n"
            "      double precision amp_split(amp_split_size)\n"
            "      common /test_amp_split/amp_split\n")
        (work / "mint_module.f90").write_text(
            "module mint_module\n"
            "  integer :: ndim=5, iconfig=1\n"
            "  logical :: new_point=.false.\n"
            "end module mint_module\n")

    def run_driver(self, edit=lambda source: source):
        """The driver's program and its loops, compiled with the fixture.
        Returns the different points among the learning events of the real and
        of the Born, the random numbers drawn, the events of the real, those
        where the second helicity matters and those that lost it."""
        source = edit((TEMPLATE / "test_soft_col_limits.f").read_text())
        main = re.match(r"      program .*?\n      end\n", source, re.S).group(0)
        with tempfile.TemporaryDirectory(prefix="mg5_ordinary_points_") as name:
            work = Path(name)
            self.includes(work)
            driver = work / "driver.f"
            driver.write_text(source)
            driver.write_text(main + "\n".join(
                fortran_routine(driver, routine)
                for routine in ("test_limits", "evaluate_ordinary_points",
                                "compute_towards_limit", "compute_in_the_limit",
                                "generate_valid_momenta")))
            command = [shutil.which("gfortran"), "-O1", "-std=legacy",
                       "-fallow-argument-mismatch", "-ffixed-line-length-none",
                       "-I", str(work),
                       str(TEMPLATE / "fks_phase_space_data.f"),
                       str(work / "mint_module.f90"),
                       str(ROOT / "tests/input_files/check_ordinary_points.f90"),
                       str(driver), "-o", str(work / "driver")]
            result = subprocess.run(command, cwd=work, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
            result = subprocess.run([str(work / "driver"), str(self.scan_events())],
                                    cwd=work, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
        return [int(value) for value in
                re.search(r"RESULT(.*)", result.stdout).group(1).split()]

    def scan_events(self):
        """The number of events that a library chooses its helicities on
        (goodHelScanEvents, without the recycling probe's)"""
        numbers = set()
        for backend in ("cpu", "simd", "gpu"):
            header = (self.MADMATRIX / backend / "SigmaKin.h").read_text()
            numbers.add(int(re.search(
                r"constexpr int goodHelScanEvents = (?:\( neppV > \d+ \? neppV : )?(\d+)",
                header).group(1)))
        self.assertEqual(len(numbers), 1, numbers)
        return numbers.pop()

    def test_helicities_are_chosen_on_ordinary_points(self):
        nlearn = self.scan_events()
        real, born, _, events, full, lost = self.run_driver()
        self.assertEqual((real, born), (nlearn, nlearn))
        # 16 ordinary points, then 100 soft and 100 collinear tests of 10 steps
        self.assertEqual(events, nlearn + 2000)
        self.assertGreater(full, 0)
        self.assertEqual(lost, 0)

    def test_fixture_loses_a_helicity_without_them(self):
        """The defect: without these points the same test loses the helicity,
        and the points take no random number from the tests."""
        call = "            call evaluate_ordinary_points()\n"

        def without(source):
            self.assertEqual(source.count(call), 1)
            return source.replace(call, "")
        reference = self.run_driver()
        real, _, draws, _, full, lost = self.run_driver(without)
        self.assertEqual(real, 2)
        self.assertGreater(full, 0)
        self.assertEqual(lost, full)
        self.assertEqual(draws, reference[2])
