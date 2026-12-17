"""Check the finite-q rate, measure and independent-sample bookkeeping."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np


def load_module():
    spec = importlib.util.spec_from_file_location(
        "resolved_integrals", Path(__file__).with_name("resolved_integrals.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load_module()


def rows(seed):
    """Two Born flavours with 1:3 weights and a single resolved cell each."""
    a, b = probe.FLOOR_X, probe.FLOOR_Y
    result = []
    for f, born, pdg in [(1, 1., 2), (2, 3., 4)]:
        for ix, iy in np.ndindex(12, 10):
            x, y = a**((ix+.5)/12), b**((iy+.5)/10)
            jac = x*y*math.log(a)*math.log(b)/(
                480*math.sqrt((1-a)*(x-a)*(1-b)*(y-b)))
            rate = (seed+f) if (ix, iy) == (0, 0) else 0.
            head = [1, f, 1, pdg, 0, ix, iy, 0, born, x, y, jac, x,
                    1. if f == 1 else 2.12, 1., rate, 2.5 if rate else 0.]
            result.append(head+[0.]*8)
            if rate:
                # Two marks share the rate bound of one, never one each.
                for i in (1, 2):
                    mark = list(head)
                    mark[7] = i
                    result.append(mark+[rate, rate/2, rate/2, rate/2,
                                        .5, min(2., rate)/2, rate-.5, .2])
    return np.array(result)


class Resolved(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def save(self, seed=1, change=None, tag="", grid="grid"):
        d = Path(self.temp.name)/(tag+str(seed))/"dy_physical"
        d.mkdir(parents=True, exist_ok=True)
        a = rows(seed)
        if change:
            change(a)
        file = d/"limit.dat"
        np.savetxt(file, a)
        data = dict(profile="physical", sample=1, new_seed=seed, process="dy",
                    export="dy", channel="ch", mint_grids=grid,
                    raw=hashlib.sha256(file.read_bytes()).hexdigest())
        data.update({"deltar_local.f": "L", "deltar_first.f90": "F"})
        (d/"source.json").write_text(json.dumps(data))
        return d

    def test_weighted_screen_and_errors(self):
        out = probe.analyse([self.save(1), self.save(2)])
        overall = [r for r in out if r["leg"] == r["region"] == "all"]
        total = next(r for r in overall if r["low"] == 0)
        jac = rows(1)[0, 11]
        # Per-point free rates are 2.75 and 3.75. The sample error on
        # the mean of two independent values separated by one is 0.5.
        self.assertAlmostEqual(total["free"], jac*3.25)
        self.assertAlmostEqual(total["free_se"], jac*.5)
        self.assertAlmostEqual(total["bounded"], jac)
        self.assertAlmostEqual(total["lost"], 1-1/3.25)
        self.assertAlmostEqual(total["lost2"], 1-2/3.25)
        self.assertAlmostEqual(total["lost_se"], .5/3.25**2)
        self.assertEqual((total["points"], total["saturated"], total["nodes"]), (2, 4, 4))
        self.assertEqual([r["low"] for r in overall if r["high"] == 2.5], [2])
        self.assertFalse(any(r["low"] == 2.5 for r in overall))
        self.assertEqual(total["vs_soft"], "")
        ch = next(r for r in out if r["leg"] == "ISR charm"
                  and r["region"] == "all" and r["low"] == 0)
        self.assertAlmostEqual(ch["free"], .75*3.5*jac)

    def test_mixed_or_repeated_samples(self):
        a = self.save(1)
        for b in (self.save(2, grid="other"), self.save(1, tag="duplicate")):
            with self.assertRaisesRegex(ValueError, "mixed channels or repeated"):
                probe.analyse([a, b])

    def test_detection(self):
        for row, col, value, message in [
                (1, 16, .9, "unresolved"), (1, 16, 2.4, "scale within"),
                (1, 21, .9, "screen"), (1, 22, .9, "double intensity"),
                (1, 20, 4., "unscreened"), (0, 11, .5, "Jacobian"),
                (0, 5, 11, "rectangle"), (2, 7, -1, "indices"),
                (3, 9, .1, "ix"), (1, 24, .1, "coupling")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                probe.load(self.save(change=lambda a: a.__setitem__((row, col), value)))

    def test_checksums(self):
        d = self.save()
        with (d/"limit.dat").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            probe.load(d)

    def test_all_zero_and_perfectly_correlated(self):
        z, a = np.zeros(2), np.array([1., 2.])
        self.assertEqual(probe.ratio(a, z), ("", ""))
        self.assertEqual(probe.ratio(0.5*a, a), (.5, 0.))


if __name__ == "__main__":
    unittest.main()
