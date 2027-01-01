"""Combine fixed-order fallback grids while retaining one native virtual fit."""

from pathlib import Path
import tempfile
import unittest

from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd, aMCatNLOError
import madgraph.various.banner as banner_mod


class TestSplitOrderGrids(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="mg5_split_grids_")
        self.addCleanup(self.tempdir.cleanup)
        self.work = Path(self.tempdir.name)
        self.base = self.work / "all_G1"
        self.base.mkdir()
        self.command = object.__new__(aMCatNLOCmd)
        self.command.stop_for_runweb = True
        self.jobs = []
        for split in (1, 2):
            directory = self.work / ("all_G1_%d" % split)
            directory.mkdir()
            self.jobs.append({"dirname": str(directory), "p_dir": "P0_test", "channel": "1"})
        self.mint_data = [
            b"AVE 1 3\nSUM 2 4\nMAX 7 5\nQSM 3 4\nIDE 2 3\nSPE 10 3 4\n"
            b"POL 2\nPOL 1.0 2.0\nPOL 3.0 4.0\n",
            b"AVE 3 5\nSUM 6 8\nMAX 2 9\nQSM 4 3\nIDE 2 3\nSPE 20 5 6\n"
            b"POL 2\nPOL 3.0 4.0\nPOL 5.0 6.0\n",
        ]
    def write_split_grids(self, blocks):
        for index, (job, block) in enumerate(zip(self.jobs, blocks)):
            directory = Path(job["dirname"])
            (directory / "mint_grids").write_bytes(self.mint_data[index] + block)
            (directory / "grid.MC_integer").write_bytes(
                b"AVE 2 4\nSUM 1 3\n" if index == 0
                else b"AVE 6 8\nSUM 5 7\n")

    def combine(self):
        self.command.combine_split_order_grids(self.jobs)

    def assert_combined_numbers(self, content):
        self.assertEqual(content, (
            b"AVE 2.0 4.0\nSUM 8.0 12.0\nMAX 7.0 9.0\nQSM 5.0 5.0\n"
            b"IDE 2 3\nSPE 15 8 5\nPOL 3\nPOL 1.0 2.0\nPOL 3.0 4.0\n"
            b"POL 5.0 6.0\n"))
        self.assertEqual((self.base / "grid.MC_integer").read_bytes(),
                         b"AVE 4.0 6.0\nSUM 6.0 10.0\n")

    def test_legacy_files_without_surrogate(self):
        self.write_split_grids([b"", b""])
        self.combine()
        self.assert_combined_numbers((self.base / "mint_grids").read_bytes())

    def test_keeps_one_surrogate_after_the_combined_polynomial_fallback(self):
        first = b'VSU 1 1 4 .25 -2 3 4\nVSU 0 1 4 5 6 7 8\n'
        second = b'VSU 0 1 4 20 30 40 50\nVSU 1 1 4 -1 -2 -3 -4\n'
        self.write_split_grids([first, second])
        self.combine()
        content = (self.base / 'mint_grids').read_bytes()
        self.assertTrue(content.endswith(first))
        self.assert_combined_numbers(content[:-len(first)])

    def test_invalid_mc_integer_grid_preserves_both_master_files(self):
        self.write_split_grids([b'', b''])
        (Path(self.jobs[1]['dirname']) / 'grid.MC_integer').write_bytes(
            b'AVE 6\nSUM 5 7\n')
        for name in ('mint_grids', 'grid.MC_integer'):
            (self.base / name).write_bytes(b'previous master\n')
        with self.assertRaisesRegex(aMCatNLOError, 'different numbers of values'):
            self.combine()
        for name in ('mint_grids', 'grid.MC_integer'):
            self.assertEqual((self.base / name).read_bytes(), b'previous master\n')

    def test_incomplete_sampling_record_is_rejected(self):
        self.mint_data[1] = self.mint_data[1].replace(b'SPE 20 5 6\n', b'SPE 20 5 6 8\n')
        self.write_split_grids([b'', b''])
        with self.assertRaisesRegex(aMCatNLOError, 'different numbers of values'):
            self.combine()


class TestEventGenerationSplit(unittest.TestCase):
    """nevt_job: events per job of the event generation and per process of the
    reweighting"""

    def setUp(self):
        self.cmd = aMCatNLOCmd.__new__(aMCatNLOCmd)
        self.cmd.stop_for_runweb = True
        self.cmd.options = {'nb_core': 10}
        self.cmd.run_card = banner_mod.RunCardNLO()

    def split(self, *nevents):
        jobs = [{'nevents': n, 'dirname': 'GF%i' % i} for i, n in enumerate(nevents)]
        return self.cmd.check_the_need_to_split(jobs, list(jobs))

    def test_default_splits_large_channels_only(self):
        self.assertEqual(self.cmd.run_card['nevt_job'], 5000)
        to_run, to_collect = self.split(5000, 0, 12001)
        self.assertEqual([(job['dirname'], job['nevents']) for job in to_run],
            [('GF0', 5000), ('GF2_1', 4001), ('GF2_2', 4000), ('GF2_3', 4000)])
        self.assertEqual(to_collect, to_run)

    def test_no_split(self):
        self.cmd.run_card['nevt_job'] = -1
        to_run, _ = self.split(5000, 0, 12001)
        self.assertEqual([job['dirname'] for job in to_run], ['GF0', 'GF2'])

    def test_reweighting_keeps_one_process_per_core(self):
        self.cmd.run_card['nevents'] = 1000000
        for nevt_job, expected in [(5000, 100000), (-1, 100000), (1000, 1000)]:
            self.cmd.run_card['nevt_job'] = nevt_job
            self.assertEqual(self.cmd.get_reweight_nevt_job(), expected)
        # a leading-order run_card has no nevt_job
        self.cmd.run_card = banner_mod.RunCardLO()
        self.cmd.run_card['nevents'] = 10000
        self.assertEqual(self.cmd.get_reweight_nevt_job(), 2500)
