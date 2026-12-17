"""Analytic weak-coupling limits and failures of the archive contract."""
from pathlib import Path
from unittest import TestCase
import importlib.util
import math

spec = importlib.util.spec_from_file_location('dr3_limit', Path(__file__).with_name('weak_limit.py'))
limit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(limit)


class TestFit(TestCase):
    def test_known_intercept_and_error(self):
        r = limit.fit({.25: (2.75, .1), .5: (3.5, .1)}, 1.9, .1)
        self.assertAlmostEqual(r['intercept_pb'], 2)
        self.assertAlmostEqual(r['slope_pb'], 3)
        self.assertAlmostEqual(r['error_pb'], math.sqrt(5)*.1)
        self.assertAlmostEqual(r['pull'], 1/math.sqrt(6))

    def test_quadratic(self):
        points = {x: (3-x+2*x*x, .005*(1+x)) for x in (.5, .25, .125, .0625)}
        r = limit.fit(points, 3, .01, 2)
        self.assertEqual(r['dof'], 1)
        self.assertAlmostEqual(r['chi2'], 0)
        self.assertAlmostEqual(r['intercept_pb'], 3)
        self.assertGreater(abs(limit.fit(points, 3, .01)['pull']), 5)

    def test_invalid(self):
        for x in [0., math.nan, 2.]:
            with self.assertRaises(ValueError):
                limit.fit({x: (1., .1), .5: (2., .1)}, 1., .1)
        for err in [-1., 0., math.inf]:
            with self.assertRaises(ValueError):
                limit.fit({.1: (2., err), .5: (2., .1)}, 1., .1)
        with self.assertRaises(ValueError):
            limit.fit({.1: (1., .1)}, 1., .1)


class TestScan(TestCase):
    def setUp(self):
        self.c = []
        self.s = []
        self.r = []
        self.ref = [dict(proc='top', cut_GeV='30', lambda_power='3', sigma_fixed_pb=2, err_pb=.05)]
        for level in range(2, 6):
            x = 2.**-level
            tag = 'top_w'+str(level)
            self.c.append(dict(tag=tag, process='top', level=level, mode='3', kernel=1,
                               fixed_hard='True', sudakov_remnant='True', folds=2, cut=1,
                               seed=level, lhe='abc'+str(level)))
            self.s.append(dict(tag=tag, seed=level+500, level=level, mode='3'))
            for stage in ('LHE', 'PS'):
                self.r.append(dict(stage=stage, tag=tag, var='tt_pt', pt='30', level=level,
                                   pb=(2+x)*x**3, se_pb=.1*x**3, coefficient_pb=2+x,
                                   coefficient_se_pb=.1))

    def scan(self):
        return list(limit.compare(self.c, self.s, self.r, self.ref))

    def test_restored_settings_required(self):
        for row in self.c:
            row.update({k: str(v) for k, v in limit.PRESCRIPTIONS["restored"].items()})
        def read():
            return list(limit.compare(self.c, self.s, self.r, self.ref, "restored"))
        self.assertEqual(len(read()), 4)
        with self.assertRaisesRegex(ValueError, "unexpected matching"):
            self.scan()
        for key in limit.PRESCRIPTIONS["restored"]:
            old = self.c[0].pop(key)
            if key == "isr_shape":
                self.assertEqual(len(read()), 4)  # v7 had no profile
                self.c[0][key] = old
                continue
            with self.assertRaisesRegex(ValueError, "unexpected matching"):
                read()
            self.c[0][key] = old
        for shape in (1, 2):
            for row in self.c:
                row["isr_shape"] = str(shape)
            with self.assertRaisesRegex(ValueError, "unexpected matching"):
                read()
            self.assertEqual(len(list(limit.compare(self.c, self.s, self.r, self.ref, f"shape{shape}"))), 4)
        for row in self.c:
            row["isr_shape"] = "0"
        for value in (1, 2, 3):
            self.c[0]["evolution"] = str(value)
            with self.assertRaisesRegex(ValueError, "unexpected matching"):
                read()
        self.c[0]["evolution"] = "0"
        for key in ("isr_cover", "isr_restore", "hf_guard", "born_scales"):
            old = self.c[0][key]
            self.c[0][key] = str(old != "True")
            with self.assertRaisesRegex(ValueError, "unexpected matching"):
                read()
            self.c[0][key] = old

    def test_both_stages(self):
        fits = self.scan()
        self.assertEqual(len(fits), 4)
        for r in fits:
            self.assertAlmostEqual(r['pull'], 0.)

    def test_reference(self):
        for c in self.c+self.s:
            c['mode'] = '0'
        self.assertEqual([r['stage'] for r in self.scan()], ['PS', 'PS'])

    def test_wrong_power(self):
        self.ref[0]['lambda_power'] = 1
        with self.assertRaisesRegex(ValueError, 'wrong power'):
            self.scan()

    def test_repeated_sample(self):
        for rows, field in [(self.c, 'seed'), (self.s, 'seed'), (self.c, 'lhe')]:
            before = rows[1][field]
            rows[1][field] = rows[0][field]
            with self.assertRaisesRegex(ValueError, 'repeated'):
                self.scan()
            rows[1][field] = before

    def test_higgs_and_jet(self):
        for proc, variable, power in (('higgs', 'h_pt', 3), ('jet', 'j2_pt', 2)):
            with self.subTest(proc=proc):
                for c in self.c:
                    c.update(process=proc, ptj='30')
                self.ref[0].update(proc=proc, lambda_power=power)
                for r in self.r:
                    x = 2.**-r['level']
                    r.update(var=variable, pb=(2+x)*x**power, se_pb=.1*x**power)
                self.test_both_stages()
        self.c[1]['ptj'] = '20'
        with self.assertRaisesRegex(ValueError, 'generation cut'):
            self.scan()

    def test_duplicate_control(self):
        self.ref.extend(self.ref[:1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.scan()

    def test_configuration_changed(self):
        for field, bad in [('kernel', 0), ('folds', 1), ('cut', 3), ('pt0', 2),
                           ('screen', 0), ('ratio', 1.), ('density', 2),
                           ('project', 'True'), ('ordering', 1), ('common_ceiling', 'True'),
                           ('shared', 4), ('ordered', 'True'), ('fsr_ptmin', .5),
                           ('no_pdf', 'True'), ('start', 2), ('isr_cover', 'True'),
                           ('isr_restore', 'True'), ('hf_guard', 'True'),
                           ('born_scales', 'True'),
                           ('fixed_hard', 'False'), ('sudakov_remnant', 'False')]:
            before = self.c[0].get(field)
            self.c[0][field] = bad
            with self.assertRaisesRegex(ValueError, 'unexpected matching'):
                self.scan()
            self.c[0][field] = before
