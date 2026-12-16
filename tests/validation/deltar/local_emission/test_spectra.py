"""Two-parton anti-kT limit used for the V+jet weak-coupling test."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import importlib.util
import math

spec = importlib.util.spec_from_file_location('dr3_spectra', Path(__file__).with_name('spectra.py'))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def p4(pt, y, phi, m=0.):
    mt = math.hypot(pt, m)
    return pt*math.cos(phi), pt*math.sin(phi), mt*math.sinh(y), mt*math.cosh(y)


class Jet(TestCase):
    def test_two_resolved(self):
        harder, softer = p4(90., 0., 0.), p4(34., 1., .2)
        for pair in ((harder, softer), (softer, harder)):
            self.assertAlmostEqual(analysis.two_parton_j2(pair), 34.)

    def test_seam_and_masses(self):
        pair = p4(41., 0., math.pi-.12), p4(35., 0., -math.pi+.12)
        self.assertLess(analysis.two_parton_j2(pair), 0)
        # A large mass distinguishes rapidity from pseudorapidity.
        pair = p4(41., 0., 0.), p4(35., .39, 0., 20.)
        self.assertLess(analysis.two_parton_j2(pair), 0)
        pair = p4(41., 0., 0.), p4(35., .41, 0., 20.)
        self.assertAlmostEqual(analysis.two_parton_j2(pair), 35.)

    def test_acceptance(self):
        good = p4(50., 0., 0.)
        for case in ([], [good]*3):
            with self.assertRaises(ValueError):
                analysis.two_parton_j2(case)
        self.assertLess(analysis.two_parton_j2([good]), 0)
        for other in (p4(42., -5.03, .1), p4(9., 3., .2), (0., 0., 1., 1.)):
            self.assertLess(analysis.two_parton_j2([other, good]), 0)

    def test_event_record(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.lhe"
            p.write_text("""<event>
7 0 -2.25 30 0 0.1
1 -1 0 0 0 0 0 0 100 100
-1 -1 0 0 0 0 0 0 -100 100
23 2 1 2 0 0 0 0 0 90
11 1 3 3 0 0 0 45 0 45
-11 1 3 3 0 0 0 -45 0 45
21 1 1 2 1 2 55 0 0 55
-4 1 1 2 2 3 -55 0 0 55
</event>
""")
            self.assertEqual(list(analysis.lhe_columns(p, "jet")), [(-2.25, .1, 0., 90., 0., 55.)])


class AuditMultiset(TestCase):
    """The merged LHE need only determine the quantities used by the audit."""

    def check(self, other=.35, second="GF1.0_2", row=1., merged="aba", total=3):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            sub = work / "SubProcesses"

            def events(order):
                return "".join(f"<event>\n{key}\n</event>\n" for key in order)

            for split, order, ratios, rows in (
                    ("GF1.0_1", "ab", "2 0.2\n2 1.3\n", "1 0\n2 0\n"),
                    (second, "a", f"2 {other}\n", f"{row} 0\n")):
                job = sub / split
                job.mkdir(parents=True)
                (job / "events.lhe").write_text(events(order))
                (job / "mint_grids").write_text("same")
                (job / "mint_audit.dat").write_text(ratios)
                (job / "row_audit.dat").write_text(rows)
            (sub / "nevents_unweighted").write_text(
                f"GF1.0_1/events.lhe 2\n{second}/events.lhe 1\n")
            (work / "all").write_text(events(merged))
            info = dict(n=total, over_virt=0, over_novi=1)
            return analysis.audit(work, work / "all", info, virtual=0,
                                  with_rows=True, with_stream=True)

    def test_identical_correction(self):
        g, r, v, row, flag = self.check(merged="baa")
        self.assertEqual(list(g), [0, 0, 0])
        self.assertEqual(list(r), [1.3, 1., 1.])
        self.assertEqual(list(v), [2, 2, 2])
        self.assertEqual(list(row), [2, 1, 1])
        self.assertFalse(flag.any())

    def test_ambiguous_correction(self):
        for changed in (dict(other=1.1), dict(row=2), dict(second="GF2.0_1")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "ambiguous"):
                self.check(**changed)

    def test_bad_multiplicity(self):
        for changed in (dict(merged="aa"), dict(merged="aabx"), dict(merged="abb"),
                        dict(merged="aaa"), dict(total=2)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.check(**changed)
