"""Contract between mainDeltaRProfile and the local-emission card builder."""
from argparse import Namespace
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
RECORD = (HERE.parents[3]/"dev/notes/amcatnlo_deltar/data/first_profile.txt").read_bytes()
spec = spec_from_file_location("dr_ir_profile", HERE/"ir_profile.py")
profile = module_from_spec(spec)
spec.loader.exec_module(profile)


class Record(unittest.TestCase):
    def configure(self, data=RECORD, **overrides):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"profile.txt"
            path.write_bytes(data)
            args = Namespace(mode=3, ordering=1, ir_profile=path, project=False,
                             pt0=None, fsr_ptmin=None, common_ceiling=False)
            vars(args).update(overrides)
            profile.configure(args)
            return args

    def test_read_benchmark(self):
        args = self.configure()
        self.assertEqual((args.pt0, args.fsr_ptmin, args.ir_scales["isr_ptmin"]), (2., .5, .2))
        self.assertEqual(args.ir_scales["sha256"], hashlib.sha256(RECORD).hexdigest())
        self.assertFalse(args.project)
        self.assertFalse(args.common_ceiling)
        modified = RECORD.replace(b"isr.pT0 = 2\n", b"isr.pT0 = 1.82\n")
        # The effective value controls the run, even if pT0Ref differs.
        self.assertEqual(self.configure(modified).pt0, 1.82)

    def test_no_profile(self):
        args = self.configure(ir_profile=None, ordering=0, mode=0)
        self.assertEqual((args.pt0, args.fsr_ptmin), (0., 0.))
        self.assertNotIn("ir_scales", vars(args))
        self.assertEqual(self.configure(ir_profile=None, pt0=1.).pt0, 1.)

    def test_conflicts(self):
        for fields in (dict(pt0=0.), dict(fsr_ptmin=1.), dict(mode=0), dict(ordering=0)):
            with self.subTest(**fields), self.assertRaises(ValueError):
                self.configure(**fields)
        self.assertEqual(self.configure(pt0=2., fsr_ptmin=.5).fsr_ptmin, .5)

    def test_reject_malformed_or_unsupported(self):
        for data in (b"", RECORD[:-4], RECORD+b"end\n",
                     RECORD.replace(b"format = 1", b"format = 2"),
                     RECORD.replace(b"6500", b"6800"), RECORD.replace(b"idA = 2212", b"idA = 11"),
                     RECORD.replace(b"dipoleRecoil = 0", b"dipoleRecoil = 1"),
                     RECORD.replace(b"isr.pT0 = 2", b"isr.pT0 = nan"),
                     RECORD.replace(b"isr.mb =", b"isr.unknown ="),
                     RECORD.replace(b"forcedCharm = 2.", b"forcedCharm = 3."),
                     RECORD.replace(b"fsr.pTmin = 0.5", b"fsr.pTmin = -1"),
                     RECORD.replace(b"fsr.pTmin = 0.5", b"fsr.pTmin = inf"),
                     b"format = 1\n"+RECORD, b"invalid\n"+RECORD):
            with self.subTest(prefix=hashlib.sha256(data).hexdigest()[:10]), self.assertRaises(ValueError):
                profile.scales(data)


if __name__ == "__main__":
    unittest.main()
