"""Independent kinematic and measure checks for PYTHIA local IF FKS recoil."""

import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import (
    ROOT, TEMPLATE, fks_test_module, fortran_routine,
)


# The little linear algebra these tests need, in plain Python: they have to
# run where numpy is not installed.

class Vector(tuple):
    """A real vector with elementwise arithmetic. A slice is a Vector."""

    def __new__(cls, values):
        return super().__new__(cls, (float(value) for value in values))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        return Vector(item) if isinstance(index, slice) else item

    def __add__(self, other):
        return Vector(a+b for a, b in zip(self, other, strict=True))

    __radd__ = __add__

    def __sub__(self, other):
        return Vector(a-b for a, b in zip(self, other, strict=True))

    def __rsub__(self, other):
        return Vector(b-a for a, b in zip(self, other, strict=True))

    def __mul__(self, factor):
        return Vector(a*factor for a in self)

    __rmul__ = __mul__

    def __truediv__(self, divisor):
        return Vector(a/divisor for a in self)

    def __neg__(self):
        return Vector(-a for a in self)


def numbers(text):
    """The whitespace-separated numbers of a program output."""
    return Vector(text.split())


def rows(values, length):
    """Consecutive vectors of the given length."""
    if len(values) % length:
        raise ValueError("%d values do not fill rows of %d" % (len(values), length))
    return [values[i:i+length] for i in range(0, len(values), length)]


def dot3(a, b):
    """Euclidean scalar product."""
    return sum(x*y for x, y in zip(a, b, strict=True))


def norm(a):
    return math.sqrt(dot3(a, a))


def cross(a, b):
    return Vector((a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]))


def det3(m):
    """Determinant of three vectors of three components."""
    if len(m) != 3 or any(len(row) != 3 for row in m):
        raise ValueError("det3 needs a 3x3 matrix")
    return dot3(m[0], cross(m[1], m[2]))


def assert_close(actual, desired, rtol=1e-7, atol=0.):
    """Componentwise |actual-desired| <= atol+rtol*|desired|, the criterion
    of numpy.testing.assert_allclose."""
    actual, desired = tuple(actual), tuple(desired)
    if len(actual) != len(desired):
        raise AssertionError("lengths differ: %d and %d" % (len(actual), len(desired)))
    wrong = ["%d: %.17g instead of %.17g" % (i, a, d)
             for i, (a, d) in enumerate(zip(actual, desired))
             if not abs(a-d) <= atol+rtol*abs(d)]
    if wrong:
        raise AssertionError("not equal within rtol=%g, atol=%g, at component %s"
                             % (rtol, atol, "; ".join(wrong)))


def gauss_legendre(n):
    """Nodes and weights of the n-point Gauss-Legendre rule on [-1,1], in
    increasing order of the nodes: the roots of the Legendre polynomial P_n
    by Newton's method, starting from their asymptotic positions."""
    def legendre(x):
        """P_n(x) and its derivative, from the three-term recurrence."""
        previous, value = 1., x
        for k in range(2, n+1):
            previous, value = value, ((2*k-1)*x*value-(k-1)*previous)/k
        return value, n*(x*value-previous)/(x*x-1)

    nodes, weights = [], []
    for i in range(n, 0, -1):
        x = math.cos(math.pi*(i-.25)/(n+.5))
        for _ in range(100):
            value, slope = legendre(x)
            x -= value/slope
            if abs(value/slope) <= 4e-16:
                break
        else:
            raise ArithmeticError("no convergence for a Gauss-Legendre node")
        slope = legendre(x)[1]
        nodes.append(x)
        weights.append(2/((1-x*x)*slope*slope))
    return nodes, weights


def dot(a, b):
    """Minkowski scalar product."""
    return a[0]*b[0] - dot3(a[1:], b[1:])


def boost(p, velocity):
    p, velocity = Vector(p), Vector(velocity)
    b2 = dot3(velocity, velocity)
    gamma = 1/math.sqrt(1-b2)
    bp = dot3(velocity, p[1:])
    return Vector((gamma*(p[0]+bp),) + tuple(
        p[1:] + ((gamma-1)*bp/b2 + gamma*p[0])*velocity))


class TestVectorHelpers(unittest.TestCase):
    """The plain Python linear algebra used below and in the matching tests."""

    def test_vector_arithmetic(self):
        a, b = Vector([1, 2, 3, 4]), Vector([.5, -1, 2, 0])
        self.assertEqual(a+b, (1.5, 1., 5., 4.))
        self.assertEqual(a-b, (.5, 3., 1., 4.))
        self.assertEqual(2*a, a*2)
        self.assertEqual(-a/2, (-.5, -1., -1.5, -2.))
        self.assertIsInstance(a[1:], Vector)
        self.assertEqual(a[1:]+b[1:], (1., 5., 4.))
        self.assertEqual(rows(numbers("1 2 3\n4 5 6"), 3), [(1., 2., 3.), (4., 5., 6.)])
        with self.assertRaises(ValueError):
            a+b[1:]
        self.assertEqual(dot(a, b), .5-(-2+6+0))
        self.assertEqual(cross((1, 0, 0), (0, 1, 0)), (0., 0., 1.))
        self.assertEqual(det3([(2, 0, 0), (1, 3, 0), (4, 5, -1)]), -6.)

    def test_boost_keeps_the_invariant_mass_and_is_inverted_by_the_opposite_boost(self):
        p, velocity = Vector([5., 1., -2., 3.]), Vector([.3, -.2, .5])
        moved = boost(p, velocity)
        self.assertAlmostEqual(dot(moved, moved), dot(p, p), delta=1e-13)
        assert_close(boost(moved, -velocity), p, rtol=1e-14)
        # at rest: energy gamma*m, momentum gamma*m*velocity
        gamma = 1/math.sqrt(1-dot3(velocity, velocity))
        assert_close(boost((2., 0., 0., 0.), velocity), (2*gamma,)+tuple(2*gamma*velocity),
                     rtol=1e-15)

    def test_assert_close_fails_outside_the_tolerance(self):
        assert_close((1., 2.), (1.+1e-9, 2.), rtol=1e-8)
        assert_close((0.,), (1e-10,), atol=1e-9)
        for actual, desired, options in (((1., 2.), (1.+1e-7, 2.), dict(rtol=1e-8)),
                                         ((0.,), (1e-8,), dict(atol=1e-9)),
                                         ((1.,), (1., 1.), {}),
                                         ((float("nan"),), (1.,), {})):
            with self.assertRaises(AssertionError):
                assert_close(actual, desired, **options)

    def test_gauss_legendre_rule_is_exact_for_polynomials(self):
        for n in (1, 2, 5, 56):
            nodes, weights = gauss_legendre(n)
            self.assertEqual(len(nodes), n)
            self.assertEqual(nodes, sorted(nodes))
            self.assertTrue(all(-1 < x < 1 for x in nodes))
            self.assertTrue(all(w > 0 for w in weights))
            # exact up to degree 2n-1: the monomials integrate to 2/(k+1) or 0
            for power in range(2*n):
                exact = 0. if power % 2 else 2/(power+1)
                value = math.fsum(w*x**power for x, w in zip(nodes, weights))
                self.assertAlmostEqual(value, exact, delta=5e-15)


@unittest.skipUnless(shutil.which("gfortran"), "requires gfortran")
class TestPythiaLocalRecoil(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory(prefix="mg5_pythia_local_")
        cls.addClassCleanup(cls.tempdir.cleanup)
        work = Path(cls.tempdir.name)
        for name in ("fks_powers.inc", "timing_variables.inc"):
            shutil.copyfile(TEMPLATE / name, work / name)
        (work / "nexternal.inc").write_text(
            "      integer nexternal,nincoming\n      parameter(nexternal=5,nincoming=2)\n")
        (work / "orders.inc").write_text(
            "      integer nsplitorders\n      parameter(nsplitorders=1)\n")
        (work / "genps.inc").write_text(
            "      integer max_branch,max_particles\n      parameter(max_branch=10,max_particles=10)\n")
        (work / "run.inc").write_text(
            "      double precision ebeam(2),xbk(2)\n      integer lpp(2)\n"
            "      common/test_run/ebeam,xbk,lpp\n")
        (work / "pmass.inc").write_text("      common/to_mass/pmass\n")
        (work / "coupl.inc").write_text("")
        (work / "native_context.f90").write_text(
            "module mc_native_context\nlogical::native_mapping=.true.\nend module\n")
        (work / "fks_phase_space.f").write_text(fks_test_module())
        routines = [fortran_routine(TEMPLATE / "fks_singular.f", name) for name in (
            "rotate_invar", "trp_rotate_invar", "phspncheck_nocms", "xlen4",
            "xmom_compare", "xmcompare", "xprintout",
            "compute_prefactors_n1body", "set_cms_stuff",
            "isr_bw_active", "isr_bw_factors", "isr_cdilog")]
        routines += [fortran_routine(ROOT / "Template/NLO/Source/kin_functions.f", name)
                     for name in ("dot", "rho", "threedot")]
        (work / "maps.f").write_text("\n".join(routines))
        cls.executable = work / "check_local"
        command = [shutil.which("gfortran"), "-O2", "-std=legacy", "-fcheck=all",
                   "-ffpe-trap=invalid,zero,overflow",
                   "-ffixed-line-length-none", "-ffunction-sections", "-fdata-sections",
                   "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections",
                   "-I", str(work), str(work / "native_context.f90")]
        command += [str(TEMPLATE / name) for name in (
            "fks_phase_space_data.f", "genps_fks_helpers.f", "FKSParams.f90",
            "genps_fks_radiation.f")]
        command += [str(work / "fks_phase_space.f"), str(work / "maps.f")]
        command += [str(TEMPLATE / name) for name in (
            "resonance_recoil.f", "initial_recoil.f", "boostwdir2.f")]
        command += [str(ROOT / name) for name in (
            "Template/NLO/Source/timing.f", "HELAS/boostx.F", "HELAS/rotxxx.F",
            "tests/input_files/check_pythia_local_recoil.f90")]
        command += ["-o", str(cls.executable)]
        result = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        (work / "selector_orders.inc").write_text(
            "      integer nsplitorders,qed_pos\n      parameter(nsplitorders=2,qed_pos=2)\n")
        selector = fortran_routine(TEMPLATE / "mc_native_runtime.f", "mc_select_pythia_pair")
        selector = selector.replace("'orders.inc'", "'selector_orders.inc'")
        # Born processes with four legs (two quark lines) and with five (a
        # colour singlet next to them, as in vector-boson fusion)
        cls.selector_executables = {}
        for nexternal in (5, 6):
            # the compiler first looks for include files next to the source
            include = work / ("selector%d" % nexternal)
            include.mkdir()
            (include / "selector.f").write_text(selector)
            shutil.copyfile(work / "run.inc", include / "run.inc")
            shutil.copyfile(work / "selector_orders.inc", include / "selector_orders.inc")
            (include / "nexternal.inc").write_text(
                "      integer nexternal,nincoming\n"
                "      parameter(nexternal=%d,nincoming=2)\n" % nexternal)
            cls.selector_executables[nexternal] = include / "check_selector"
            result = subprocess.run([
                shutil.which("gfortran"), "-O2", "-ffixed-line-length-none", "-fcheck=all",
                "-I", str(include), "-J", str(include),
                str(ROOT / "tests/input_files/check_pythia_local_selection.f90"),
                str(include / "selector.f"),
                "-o", str(cls.selector_executables[nexternal])],
                cwd=include, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)

    def run_map(self, beam=1, partner=3, mass=173., rad=(.6, .4, .3),
                mode="map", extra="", emitted=5):
        data = f"{beam} {partner} {mass} " + " ".join(map(str, rad)) + "\n" + extra
        result = subprocess.run([str(self.executable), mode, str(emitted)], input=data,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        if mode != "map":
            return result.stdout
        values = numbers(result.stdout)
        self.assertEqual(len(values), 48, result.stdout)
        return values[:8], rows(values[8:28], 4), rows(values[28:], 4)

    def test_pythia8318_branch_kinematics_and_projection(self):
        # Literal IF branch relations from SimpleSpaceShower::branch,
        # pythia8318. The reference uses the old dipole CM, whereas the
        # production chart uses the full real-process CM.
        for beam in (1, 2):
            for partner in (3, 4):
                for mass in (0., 173.):
                    for rad in ((.2, .1, .8), (.6, .4, .3), (.93, .85, .9)):
                        with self.subTest(beam=beam, partner=partner, mass=mass, rad=rad):
                            h, born, p = self.run_map(beam, partner, mass, rad)
                            a, f, k = p[beam-1], p[partner-1], p[4]
                            ba, bf = born[beam-1], born[partner-1]
                            z = 1-h[2]
                            self.assertAlmostEqual(1-dot(f, k)/dot(a, f+k), z, delta=1e-12)
                            assert_close(z*a, ba, rtol=1e-12, atol=1e-9)
                            assert_close(f+k-(1-z)*a, bf, rtol=1e-12, atol=1e-9)
                            for leg in range(4):
                                if leg not in (beam-1, partner-1):
                                    self.assertEqual(p[leg], born[leg])
                            assert_close(p[0]+p[1], p[2]+p[3]+p[4], atol=1e-9)
                            q = ba+bf
                            md2 = dot(q, q)
                            md = math.sqrt(md2)
                            mf2 = max(0., dot(bf, bf))
                            red = md2-mf2
                            baxis = boost(ba, -q[1:]/q[0])[1:]
                            baxis /= norm(baxis)
                            kc = boost(k, -q[1:]/q[0])
                            kz = dot3(kc[1:], baxis)
                            q2 = 2*dot(a, k)
                            energy = (1-z)*red/(2*z*md) + (z-.5)*q2/md
                            longitudinal = ((1-z)*red/(2*z*md)-q2/(2*md)
                                            -z*q2*mf2/(md*red))
                            pt2 = (1-z)*q2*(1-z*q2/red)-mf2*(z*q2/red)**2
                            self.assertAlmostEqual(kc[0], energy, delta=2e-8)
                            self.assertAlmostEqual(kz, longitudinal, delta=2e-8)
                            self.assertAlmostEqual(dot3(kc[1:], kc[1:])-kz*kz, pt2, delta=2e-5)

    def test_independent_hadronic_determinant(self):
        for beam in (1, 2):
            for partner in (3, 4):
                h, born, p = self.run_map(beam, partner)
                # Compute d^3k/(2E) directly in the sampled random coordinates.
                derivatives = []
                for axis in range(3):
                    up, down = [.6, .4, .3], [.6, .4, .3]
                    up[axis] += 1e-5
                    down[axis] -= 1e-5
                    kp = self.run_map(beam, partner, rad=up)[2][4][1:]
                    km = self.run_map(beam, partner, rad=down)[2][4][1:]
                    derivatives.append((kp-km)/2e-5)
                measure = abs(det3(derivatives))/(2*p[4][0]*(2*math.pi)**3)
                measure *= dot(born[beam-1], born[partner-1])/dot(born[beam-1], p[partner-1])
                expected = h[4]*h[1]*h[5]*(1-(.12 if beam == 1 else .20))*2*math.pi
                self.assertAlmostEqual(measure/expected, 1., delta=1e-6)

    def test_phase_space_volume(self):
        nodes, weights = gauss_legendre(56)
        extra = "56\n" + "".join(f"{(x+1)/2:.17g} {w/2:.17g}\n"
                                    for x, w in zip(nodes, weights))
        for beam in (1, 2):
            for partner in (3, 4):
                out = self.run_map(beam, partner, mode="volume", extra=extra)
                value, reference = numbers(out)
                self.assertAlmostEqual(value/reference, 1., delta=5e-4)

    def test_production_counterevents_native_inverse_and_state(self):
        for beam in (1, 2):
            for partner in (3, 4):
                self.assertIn("PASS production", self.run_map(beam, partner, mode="production"))

    def test_emitted_leg_permutations(self):
        for emitted in (3, 4):
            for beam in (1, 2):
                for partner in (3, 4):
                    self.assertIn("PASS production", self.run_map(
                        beam, partner, mode="production", emitted=emitted))

    def test_dimensional_soft_conversion_and_unchanged_pdf_prefactors(self):
        for beam in (1, 2):
            for partner in (3, 4):
                output = self.run_map(beam, partner, mode="endpoints")
                observed, scale = numbers(output)
                a = 1/scale
                epsilon = 1e-8
                # Finite difference between the two regulated soft integrals
                # after their common -1/(2 epsilon) pole cancels.
                finite = -math.expm1(-2*epsilon*math.log(a))/(2*epsilon)
                self.assertAlmostEqual(observed, finite, delta=2e-7)

    def test_soft_collinear_and_beam_endpoint_corners(self):
        for beam in (1, 2):
            for partner in (3, 4):
                for rad in ((1e-5, .4, .3), (.6, 1e-5, .3), (.999999, .8, .3)):
                    self.run_map(beam, partner, rad=rad)

    def test_turning_point_is_covered_without_a_singular_sample_weight(self):
        # At fixed physical xi the quadratic has two branches. Sampling the
        # incoming rescaling must traverse their merger and cover both sides.
        _, born, _ = self.run_map()
        f = born[2]
        y, phi = .8, .4
        fm, fp = f[0]-f[3], f[0]+f[3]
        v = fm*(1+y)+fp*(1-y)
        b = 2*(f[1]*math.cos(phi)+f[2]*math.sin(phi))*math.sqrt(1-y*y)
        q = (v+math.sqrt(v*v-b*b))/b
        w = 1-1/(q*q)
        self.assertLess(w, .88)
        x2, x3 = math.sqrt((1-y)/2), phi/(2*math.pi)
        centre = self.run_map(rad=(math.sqrt(w/.88), x2, x3))[0]
        for trial in (w-.02, w+.02):
            header = self.run_map(rad=(math.sqrt(trial/.88), x2, x3))[0]
            self.assertLess(header[1], centre[1])
        self.assertTrue(math.isfinite(centre[4]))

    def test_native_colour_pair_selection_and_scope(self):
        # nexternal=5: q q' > Q q'', with a heavy outgoing quark Q;
        # nexternal=6: q q' > h q q'. The partner may be massive or massless.
        accepted = {5: ("quark", "antiquark", "crossed", "propagators", "massless"),
                    6: ("quark", "antiquark", "crossed", "propagators",
                        "massive_quark")}
        refused = {5: ("flows", "gluon", "no_partner", "beam", "qed",
                       "coloured_extra", "resonance"),
                   6: ("flows", "gluon", "no_partner", "beam", "qed",
                       "coloured_extra", "resonance")}
        for nexternal, executable in self.selector_executables.items():
            for mode in accepted[nexternal] + refused[nexternal]:
                with self.subTest(nexternal=nexternal, mode=mode):
                    result = subprocess.run([str(executable), mode],
                                            capture_output=True, text=True)
                    if mode in accepted[nexternal]:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertIn("PASS selector", result.stdout)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("two initial-final quark lines", result.stdout)
                        self.assertIn("color_exchange=singlet", result.stdout)

    def test_invalid_momenta_and_beam_fraction_are_rejected(self):
        self.assertIn("PASS invalid", self.run_map(mode="invalid"))

    def test_native_soft_jet_with_hard_nearly_collinear_emission(self):
        # Captured from a matched run. A light Born partner's
        # roundoff mass used to turn a 10 keV real jet into a 38 MeV jet.
        p = [[76.8177389880016648, 0., 0., 76.8177389880016648],
             [117.981307376411678, 0., 0., -117.981307376411678],
             [174.220399736325419, -.0253216612150490676, -.0608140089019293881,
              -20.5850271983018018],
             [1.00079085213186498e-5, 6.15576511107626379e-9, 1.47837861887234288e-8,
              -1.00078957087532355e-5],
             [20.5786366180093658, .0253216550591598248, .060813994118144526,
              -20.5785311800426776]]
        extra = "".join(" ".join(format(x, ".17g") for x in q)+"\n" for q in p)
        for beam, partner in ((1, 3), (2, 4)):
            self.assertIn("PASS native point", self.run_map(
                beam, partner, mode="native_point", extra=extra))


if __name__ == "__main__":
    unittest.main()
