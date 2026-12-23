"""Compile the LHE writer/readers and check preservation of FxFx matching data."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from madgraph import MG5DIR
from tests.unit_tests.fks.test_real_channels_phase_space import fortran_routine


SCALES = '<scales pt_clust_3="100.00000" pt_clust_4="99.99900"></scales>'
HISTORY = '<clustering type="born" iproc="0" step_1="1,3;80;mom=2"></clustering>'
REAL_HISTORY = '<clustering type="real" iproc="7" nFKS="7" step_1="2,4;90;mom=-2"></clustering>'
INFO = '#aMCatNLO 1 0 0 0 0 0.0 0.0 0 4 0 1.0 1.0 1.0 1.0 1.0'


def event(scales=SCALES, history=HISTORY, info=True, ordinary_scales=False):
    rows = [
        '<event>', '4 1 1.0 100.0 0.0 0.118',
        '2 -1 0 0 0 0 0.0 0.0 50.0 50.0 0.0 0.0 9.0',
        '-2 -1 0 0 0 0 0.0 0.0 -50.0 50.0 0.0 0.0 9.0',
        '21 1 1 2 0 0 50.0 0.0 0.0 50.0 0.0 0.0 9.0',
        '21 1 1 2 0 0 -50.0 0.0 0.0 50.0 0.0 0.0 9.0',
    ]
    if info:
        rows.append(INFO)
    if scales:
        rows.append(scales)
    if history:
        rows.append(history)
    if ordinary_scales:
        rows += ["<scales muf='-1' mur='-1' scalup_1_2='%14.8E'>" % 50., '</scales>']
    return '\n'.join(rows + ['</event>', ''])


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required for LHE I/O checks')
class TestFxFxLheIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='mg-fxfx-lhe-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.path = Path(cls.temporary.name)
        template = Path(MG5DIR) / 'Template/NLO'
        source = (template / 'SubProcesses/handling_lhe_events.f').read_text()
        # Compile the actual event routines; header generation needs process
        # cards and is independent of the event records exercised here.
        selected = source[source.index('      subroutine write_lhef_event('):
                          source.index('      subroutine copy_header(')]
        selected += fortran_routine(source, 'read_rwgt_line')
        (cls.path / 'event_io.f').write_text(selected)
        shutil.copyfile(template/'SubProcesses/mc_context_memory.f90', cls.path/'mc_context_memory.f90')
        shutil.copyfile(template/'SubProcesses/mc_event_records.f90', cls.path/'mc_event_records.f90')
        for name, directory in (('run.inc', 'Source'), ('extra_weights.f', 'Source')):
            shutil.copyfile(template / directory / name, cls.path / name)
        (cls.path / 'driver.f').write_text(DRIVER)
        result = subprocess.run(
            ['gfortran', '-O3', '-fno-fast-math', '-g', '-fcheck=all', '-ffixed-line-length-none',
             '-o', 'check', 'mc_context_memory.f90', 'mc_event_records.f90', 'extra_weights.f', 'event_io.f', 'driver.f'],
            cwd=cls.path, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def test_joint_fxfx_delta_contract(self):
        """The physical scalar, labels, directed starts and picked history survive I/O."""
        from xml.etree import ElementTree
        for n in range(3):
            for mode, typ, kind in ((0, 1, 0), (0, 2, 0),
                                    (3, 1, 0), (3, 2, 1), (3, 2, 2)):
                with self.subTest(mode=mode, n=n, typ=typ, kind=kind):
                    records = []
                    for scalar in (1., 80.987999, 80.988001, 9999.543219):
                        result, text = self.run_io(
                            'joint', joint=mode, extra_args=(n, typ, scalar, kind))
                        self.assert_success(result)
                        event_xml = ElementTree.fromstring(text)
                        self.assertEqual(int(event_xml.get('npNLO')), n)
                        self.assertEqual(int(event_xml.get('npLO')), -1)
                        self.assertEqual(len(event_xml.findall('scales')), 1)
                        self.assertEqual(len(event_xml.findall('clustering')), 1)
                        fields = event_xml.find('scales').attrib
                        ref = float(text.splitlines()[1].split()[3])
                        self.assertLess(ref, 10000.)
                        self.assertAlmostEqual(float(fields['pt_clust_3']), ref - .001, places=8)
                        self.assertEqual(sum(k.startswith('pt_clust_') for k in fields), n + typ)
                        self.assertEqual(sum(k.startswith('scalup_') for k in fields), 2 * (n + typ))
                        records.append(text)
                    text = ''.join(records)
                    for reader in ('normal', 'catch'):
                        result, output = self.run_io('queue', reader, text,
                                                     count=len(records), joint=mode)
                        self.assert_success(result)
                        self.assertEqual(output, text)
                        bad = records[0].replace('pt_clust_3', 'pt_clust_4')
                        result, _ = self.run_io('rewrite', reader, bad, joint=mode)
                        self.assertNotEqual(result.returncode, 0)
                        bad = records[0].replace('></scales>', '></scales>\n<scales></scales>')
                        result, _ = self.run_io('rewrite', reader, bad, joint=mode)
                        self.assertNotEqual(result.returncode, 0)

    def test_stable_top_pair_transfer(self):
        from xml.etree import ElementTree
        from madgraph.various import mcatnlo_shower as shower
        from tests.unit_tests.various.test_fxfx_delta_shower import contract, settings

        path = self.path / 'tops.lhe'
        self.assertNotIn('fxfx_heavy_coloured', shower.MatchingContract(fxfx_delta=True).to_text())
        for n in (0, 1):
            for mode, classes in [(0, [(1, 0), (2, 0)]), (3, [(1, 0), (2, 1), (2, 2)])]:
                events = []
                for typ, kind in classes:
                    result, text = self.run_io('tops', joint=mode, extra_args=(n, typ, 80.987999, kind))
                    self.assert_success(result)
                    events.append(text)
                    xml = ElementTree.fromstring(text)
                    fields = xml.find('scales').attrib
                    self.assertEqual(int(xml.get('npNLO')), n)
                    ref = float(text.splitlines()[1].split()[3])
                    self.assertEqual(sum(k.startswith('pt_clust_') for k in fields), n + typ + 1)
                    self.assertEqual(sum(k.startswith('scalup_') for k in fields), 2 * (n + typ + 2))
                    self.assertEqual(float(fields['scalup_1_3']), ref)
                    self.assertEqual(float(fields['scalup_3_1']), ref if mode else round(.4*80.987999, 6))
                    for leg in (3, 4):
                        self.assertAlmostEqual(float(fields[f'pt_clust_{leg}']), ref - .001, places=10)
                    for reader in ('normal', 'catch'):
                        result, output = self.run_io('queue', reader, text, joint=mode)
                        self.assert_success(result)
                        self.assertEqual(output, text)
                for content in (''.join(events), events[-1]):
                    path.write_text(content)
                    c = contract(path, n, mode, exported_max=n+1)
                    self.assertEqual(c['fxfx_heavy_coloured'], 2)
                    self.assertEqual(c['born_coloured_partons'], n+2)
                    cfg = settings(c, njmax=1)
                    self.assertEqual(cfg.get('TimeShower:nPartonsInBorn').value, str(n+2))
                    self.assertEqual(cfg.get('TimeShower:globalRecoil').value, 'on')
                    self.assertEqual(cfg.get('JetMatching:nJetMax').value, '1')
                    self.assertEqual(cfg.get('6:mayDecay').value, 'off')
                    self.assertEqual(cfg.get('ProcessLevel:resonanceDecays').value, 'off')
                    self.assertIn('6:mayDecay = off', cfg.render_locked())
                    for key in ('6:mayDecay', 'ProcessLevel:resonanceDecays'):
                        with self.assertRaises(shower.ShowerInterfaceError):
                            settings(c, njmax=1, pythia8_options={key: 'on'},
                                     allow_unsafe_shower_options=True)
                    for bad in (0, 2, -1):
                        with self.assertRaises(shower.ShowerInterfaceError):
                            settings(c, njmax=bad)
                    c['fxfx_heavy_coloured'] = 0
                    with self.assertRaises(shower.ShowerInterfaceError):
                        shower.MatchingContract.from_banner({'mcatnlomatching': c.to_text()}, path)

    def test_corrupt_stable_top_records(self):
        from madgraph.various import mcatnlo_shower as shower
        from tests.unit_tests.various.test_fxfx_delta_shower import record

        result, good = self.run_io('tops', joint=3, extra_args=(1, 1, 80., 0))
        self.assert_success(result)
        rows = good.splitlines()

        def particle(row, column, value):
            data = rows[1+row].split()
            data[column] = str(value)
            return good.replace(rows[1+row], ' '.join(data))

        import re
        malformed = [particle(1, 0, 6), particle(3, 0, 5), particle(4, 0, 6),
                     particle(4, 0, 24), particle(4, 1, 2), particle(3, 3, 1),
                     particle(3, 10, 0), particle(4, 10, 174), particle(4, 10, 'NaN'),
                     good.replace("npNLO=' 1", "npNLO=' 2"),
                     re.sub(r'pt_clust_3="[^"]+"', 'pt_clust_3="80"', good)]
        malformed.extend([particle(3, 4, 0), particle(4, 5, 501),
                          good.replace('scalup_3_1', 'scalup_1_3'),
                          re.sub(r'scalup_3_1="[^"]+"', 'scalup_3_1="79"', good)])
        path = self.path / 'tops.lhe'
        for bad in malformed + [record(1, '0', [35])]:
            self.assertNotEqual(bad, good)
            path.write_text(good + bad)
            with self.assertRaises(shower.ShowerInterfaceError):
                shower.scan_events(path, max_per_file=1, fxfx_delta_mode=3)
        for reader in ('normal', 'catch'):
            for bad in malformed:
                result, _ = self.run_io('rewrite', reader, bad, joint=3)
                self.assertNotEqual(result.returncode, 0, bad)
                self.assertIn('FxFx Delta:', result.stderr)

    def test_native_top_real_leg_requires_full_scan(self):
        from xml.etree import ElementTree
        from madgraph.various import mcatnlo_shower as shower
        from tests.unit_tests.various.test_fxfx_delta_shower import settings

        path = self.path / 'native.lhe'
        run = dict(parton_shower='PYTHIA8', mcatnlo_delta=False, ickkw=3, ptj=10.)
        for n in (0, 1):
            proc = dict(splitting_types=['QCD'], max_n_matched_jets=n+1)
            events = []
            for typ in (1, 2):
                result, text = self.run_io('native', extra_args=(n, typ, 80.987999, 0))
                self.assert_success(result)
                self.assertNotIn('scalup_', text)
                self.assertIn('pt_clust_3="80.98700"', text)
                ElementTree.fromstring(text)
                events.append(text)
            path.write_text(''.join(events))
            c = shower.contract_from_generation(self.path, run, proc, [path])
            self.assertEqual(c['fxfx_heavy_coloured'], 2)
            self.assertEqual(c['born_coloured_partons'], n+2)
            banner = {'mcatnlomatching': c.to_text()}
            self.assertEqual(shower.MatchingContract.from_banner(banner, path), c)
            cfg = settings(c, njmax=1)
            self.assertEqual(cfg.get('TimeShower:nPartonsInBorn').value, '-1')
            self.assertEqual(cfg.get('JetMatching:nJetMax').value, '1')
            self.assertIsNone(settings(c, njmax=-1).get('6:mayDecay'))
            if n:
                self.assertIn('6:mayDecay = off', cfg.render_locked())
                self.assertIn('ProcessLevel:resonanceDecays = off', cfg.render_locked())
                for key, value in [('6:mayDecay', 'on'), ('ProcessLevel:resonanceDecays', 'on'),
                                   ('JetMatching:nJetMax', '0'), ('JetMatching:qCut', 'nan')]:
                    with self.assertRaises(shower.ShowerInterfaceError):
                        settings(c, njmax=1, pythia8_options={key: value},
                                 allow_unsafe_shower_options=True)
            path.write_text(events[0] + events[1].replace('npNLO', 'bad'))
            with self.assertRaises(shower.ShowerInterfaceError):
                shower.MatchingContract.from_banner(banner, path)
            if n:
                with self.assertRaises(shower.ShowerInterfaceError):
                    settings(shower.contract_from_generation(self.path, run, proc, [path]), njmax=1)

    def run_io(self, action, reader='normal', text='', metadata=SCALES,
               ickkw=3, delta=False, count=1, info_line=INFO, joint=None, extra_args=()):
        with tempfile.TemporaryDirectory(dir=self.path) as temporary:
            root = Path(temporary)
            (root / 'input.lhe').write_text(text + '</LesHouchesEvents>\n')
            (root / 'metadata.txt').write_text(metadata + '\n')
            (root / 'info.txt').write_text(info_line + '\n')
            result = subprocess.run(
                [str(self.path / 'check'), action, reader, str(ickkw),
                 ('joint%d' % joint if joint is not None else 'delta' if delta else 'plain'),
                 str(count), *map(str, extra_args)],
                cwd=root, capture_output=True, text=True, timeout=10)
            output = (root / 'output.lhe').read_text()
        return result, output

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_matching_scales_and_clustering_survive_round_trip(self):
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, output = self.run_io('rewrite', reader, event())
                self.assert_success(result)
                self.assertIn(SCALES, output)
                self.assertIn('step_1="1,3;80;mom=2"', output)
                self.assertEqual(output.count('<clustering'), 1)
                again, _ = self.run_io('read', reader, output)
                self.assert_success(again)
                self.assertIn('PT:' + SCALES, again.stdout)
                self.assertIn('step_1="1,3;80;mom=2"', again.stdout)

    def test_queued_events_preserve_distinct_histories_and_weights(self):
        second = event(scales=SCALES.replace('100.00000', '63.01234'),
                       history=HISTORY.replace('80;', '41;')).replace('4 1 1.0', '4 9 -3.0')
        inputs = event(history=HISTORY + '\n' + REAL_HISTORY) + second
        native, expected = self.run_io('rewrite', text=inputs, count=2)
        delayed, actual = self.run_io('queue', text=inputs, count=2)
        self.assert_success(native)
        self.assert_success(delayed)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.count('</event>'), 2)
        self.assertIn('63.01234', actual)
        self.assertIn('41;', actual)

    def test_valid_info_comment_allows_multiple_clustering_records(self):
        history = HISTORY + '\n' + REAL_HISTORY
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, _ = self.run_io('read', reader, event(history=history))
                self.assert_success(result)
                self.assertIn('PT:' + SCALES, result.stdout.splitlines())
                self.assertIn('C0:' + HISTORY, result.stdout.splitlines())
                self.assertIn('C7:' + REAL_HISTORY, result.stdout.splitlines())

    def test_missing_info_comment_is_rejected_before_metadata(self):
        for reader in ('normal', 'catch'):
            for scales in ('', SCALES):
                for history in ('', HISTORY, HISTORY + '\n' + REAL_HISTORY):
                    with self.subTest(reader=reader, scales=bool(scales), history=bool(history)):
                        result, _ = self.run_io('read', reader,
                                                event(info=False, scales=scales, history=history))
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('missing the #aMCatNLO info line', result.stdout)
                        self.assertIn('AddInfoLHE', result.stdout)

    def test_missing_info_on_next_event_does_not_reuse_previous_event_type(self):
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, output = self.run_io('rewrite', reader,
                                            event() + event(info=False), count=2)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('missing the #aMCatNLO info line', result.stdout)
                self.assertEqual(output.count('<event>'), 1)
                self.assertEqual(output.count('</event>'), 1)

    def test_writer_requires_fxfx_info_before_writing_event(self):
        for info in ('', '#other 1 0 0 0 0 0 0 0 4 0 1 1 1 1 1'):
            with self.subTest(info=info):
                result, output = self.run_io('write', info_line=info)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('missing the #aMCatNLO info line', result.stdout)
                self.assertEqual(output, '')

    def test_absent_matching_line_does_not_consume_history_or_event_end(self):
        for reader in ('normal', 'catch'):
            for history in ('', HISTORY):
                with self.subTest(reader=reader, history=bool(history)):
                    result, _ = self.run_io('read', reader, event(scales='', history=history))
                    self.assert_success(result)
                    lines = result.stdout.splitlines()
                    self.assertIn('PT:', lines)
                    self.assertIn('C0:' + history, lines)

    def test_missing_metadata_is_cleared_between_events(self):
        text = event() + event(scales='')
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, _ = self.run_io('read', reader, text, count=2)
                self.assert_success(result)
                self.assertEqual([line for line in result.stdout.splitlines()
                                  if line.startswith('PT:')], ['PT:' + SCALES, 'PT:'])

    def test_ordinary_scales_block_is_preserved_with_or_without_matching_line(self):
        for reader in ('normal', 'catch'):
            for scales in ('', SCALES):
                for delta in (False, True):
                    with self.subTest(reader=reader, scales=bool(scales), delta=delta):
                        result, _ = self.run_io('read', reader,
                                                event(scales=scales, ordinary_scales=True), delta=delta)
                        self.assert_success(result)
                        self.assertIn('PT:' + scales, result.stdout.splitlines())
                        value = next(line[6:] for line in result.stdout.splitlines()
                                     if line.startswith('SCALE:'))
                        self.assertEqual(float(value), 50.)

    def test_writer_rejects_missing_or_invalid_metadata_before_writing_event(self):
        for metadata in ('', HISTORY, '<scales></scales>',
                         '<scales pt_clust_3="100">'):
            with self.subTest(metadata=metadata):
                result, output = self.run_io('write', metadata=metadata)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FxFx matching scales', result.stdout)
                self.assertEqual(output, '')

    def test_reading_missing_metadata_cannot_silently_rewrite_fxfx_event(self):
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, output = self.run_io('rewrite', reader, event() + event(scales=''), count=2)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FxFx matching scales', result.stdout)
                self.assertEqual(output.count('<event>'), 1)
                self.assertEqual(output.count('</event>'), 1)

    def test_matching_record_cannot_be_silently_truncated(self):
        # XML whitespace preserves the same physical scales while exceeding
        # the Fortran matching buffer, without exceeding the reader buffer.
        oversized = SCALES.replace(' pt_clust_4', ' ' * 1000 + 'pt_clust_4')
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, _ = self.run_io('read', reader, event(scales=oversized))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FxFx matching scales exceed', result.stdout)
        result, output = self.run_io('write', metadata=oversized)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FxFx matching scales', result.stdout)
        self.assertEqual(output, '')

    def test_non_fxfx_writer_and_readers_accept_absent_matching_metadata(self):
        result, output = self.run_io('write', metadata='', ickkw=0)
        self.assert_success(result)
        self.assertNotIn('pt_clust_', output)
        for reader in ('normal', 'catch'):
            for info in (False, True):
                with self.subTest(reader=reader, info=info):
                    text = output if info else event(scales='', history='', info=False,
                                                     ordinary_scales=True)
                    result, _ = self.run_io('read', reader, text, ickkw=0)
                    self.assert_success(result)
                    self.assertIn('PT:', result.stdout.splitlines())

    def test_non_fxfx_writer_retains_optional_info_comment(self):
        result, output = self.run_io('write', info_line='', metadata='', ickkw=0)
        self.assert_success(result)
        self.assertNotIn('#aMCatNLO', output)
        for reader in ('normal', 'catch'):
            with self.subTest(reader=reader):
                result, _ = self.run_io('read', reader, output, ickkw=0)
                self.assert_success(result)


DRIVER = '''\
      program check_lhe_io
      use mc_event_records
      use extra_weights
      implicit none
      include 'run.inc'
      integer MAXNUP
      parameter (MAXNUP=500)
      integer nup,idprup,idup(MAXNUP),istup(MAXNUP)
      integer mothup(2,MAXNUP),icolup(2,MAXNUP)
      double precision xwgtup,scalup,aqedup,aqcdup
      double precision pup(5,MAXNUP),vtimup(MAXNUP),spinup(MAXNUP)
      double precision scalup_a(MAXNUP,MAXNUP)
      character*1000 buff,ptclusstring
      common /c_ptclusstring/ ptclusstring
      character*2000 clusterstrings(0:512)
      common /c_clusterstrings/ clusterstrings
      integer mg_rwgt_count,nattr,npNLO,npLO,nFKSprocess
      common /rwgt_count/ mg_rwgt_count
      common /event_attributes/ nattr,npNLO,npLO
      common /c_nFKSprocess/ nFKSprocess
      integer count,i,j,jt,kind,match(500)
      logical fxfx_delta_connected
      type(native_event_record),allocatable :: records(:)
      integer event_unit
      character*16 action,reader,argument,number
      character*40 part
      call get_command_argument(1,action)
      call get_command_argument(2,reader)
      call get_command_argument(3,argument)
      read(argument,*) ickkw
      call get_command_argument(4,argument)
      mcatnlo_delta=argument.ne.'plain'
      fxfx_delta=argument(1:5).eq.'joint'
      deltar_mode=0
      if (argument.eq.'joint3') deltar_mode=3
      call get_command_argument(5,argument)
      read(argument,*) count
      do_rwgt_scale=.false.
      do_rwgt_pdf=.false.
      store_rwgt_info=.false.
      mg_rwgt_count=0
      nattr=0
      npNLO=-1
      npLO=-1
      nFKSprocess=0
      nup=4
      idprup=1
      xwgtup=1d0
      scalup=100d0
      aqedup=0d0
      aqcdup=.118d0
      idup(1:4)=(/2,-2,21,21/)
      istup(1:4)=(/-1,-1,1,1/)
      mothup=0
      icolup=0
      pup=0d0
      pup(4,1:4)=50d0
      pup(3,1)=50d0
      pup(3,2)=-50d0
      pup(1,3)=50d0
      pup(1,4)=-50d0
      vtimup=0d0
      spinup=9d0
      scalup_a=-999d0
      buff='#aMCatNLO 1 0 0 0 0 0.0 0.0 0 4 0 1 1 1 1 1'
      clusterstrings=' '
c Seed a valid old value to detect stale metadata when reading an event.
      ptclusstring='<scales pt_clust_3="123"></scales>'
      open(unit=12,file='input.lhe',status='old')
      open(unit=13,file='output.lhe',status='replace')
      if (action.eq.'joint'.or.action.eq.'tops'.or.action.eq.'native') then
         fxfx_delta=action.ne.'native'
         call get_command_argument(6,argument)
         read(argument,*) npNLO
         call get_command_argument(7,argument)
         read(argument,*) jt
         call get_command_argument(8,argument)
         read(argument,*) scalup
         call get_command_argument(9,argument)
         read(argument,*) kind
         nup=npNLO+2+jt
         nattr=2
         nFKSprocess=2
         idup(1:3)=[2,-1,24]
         idup(4:nup)=21
         istup(1:2)=-1
         istup(3:nup)=1
         mothup(:,1:2)=0
         mothup(1,3:nup)=1
         mothup(2,3:nup)=2
         icolup(1,1)=501
         icolup(2,2)=501+nup-3
         do j=4,nup
            icolup(1,j)=501+j-4
            icolup(2,j)=501+j-3
         enddo
         match=1
         match(3)=-1
         if (nup.ge.4) match(4)=-1
         if (action.ne.'joint') then
c g g -> t tbar and up to two gluons with a chain of colour lines.
            nup=nup+1
            match(3:4)=-1
            idup(1:4)=[21,21,6,-6]
            idup(5:nup)=21
            istup(nup)=1
            mothup(:,nup)=[1,2]
            icolup(:,1)=[501,600]
            icolup(:,2)=[600,502]
            icolup(:,3)=[501,0]
            icolup(:,4)=[0,502+nup-4]
            do j=5,nup
               icolup(:,j)=[502+j-4,501+j-4]
            enddo
            pup=0d0
            pup(5,3:4)=173d0
            pup(1,3:4)=[60d0,-60d0]
            if (nup.ge.5) pup(2,5)=35d0
            if (nup.ge.6) pup(2,6)=-20d0
            pup(2,3:4)=-.5d0*sum(pup(2,5:nup))
            do j=3,nup
               pup(4,j)=sqrt(pup(5,j)**2+sum(pup(1:3,j)**2))
            enddo
            pup(4,1:2)=.5d0*sum(pup(4,3:nup))
            pup(3,1)=pup(4,1)
            pup(3,2)=-pup(4,2)
         endif
         do i=1,nup
            do j=1,nup
               scalup_a(i,j)=12345678d0
               if (.not.fxfx_delta_connected(i,j,icolup)) cycle
               scalup_a(i,j)=scalup
               if (deltar_mode.eq.0.and.i.ne.1) scalup_a(i,j)=.4d0*scalup
            enddo
         enddo
         write(buff,'(a,i1,a)') '#aMCatNLO ',jt,' 0 0 0 0 0.0 0.0 0 0 0 1 1 1 1 1'
         if (deltar_mode.eq.3) write(buff(len_trim(buff)+1:),'(a,i1,1x,es22.14)') ' DR3 ',kind,scalup
         if (jt.eq.1) clusterstrings(0)='<clustering type="born" iproc="0" step_1="1,3;80;mom=2"></clustering>'
         if (jt.eq.2) clusterstrings(2)='<clustering type="real" iproc="2" step_1="1,3;80;mom=2"></clustering>'
         if (fxfx_delta) then
            if (deltar_mode.eq.0) scalup=-1d0
            call make_fxfx_delta_scales(nup,icolup,scalup,scalup_a,match,deltar_mode.eq.3)
         else
c Ordinary event metadata has F16.5 labels relative to the unrounded scale.
            ptclusstring='<scales'
            do i=3,nup
               write(number,'(f16.5)') scalup-merge(.001d0,0d0,match(i).eq.-1)
               write(part,'(a,i1,3a)') ' pt_clust_',i,'="',trim(adjustl(number)),'"'
               ptclusstring=trim(ptclusstring)//trim(part)
            enddo
            ptclusstring=trim(ptclusstring)//'></scales>'
         endif
         call write_lhef_event(13,nup,idprup,xwgtup,scalup,
     &        aqedup,aqcdup,idup,istup,mothup,icolup,pup,vtimup,
     &        spinup,buff,scalup_a)
      elseif(action.eq.'write')then
         open(unit=14,file='metadata.txt',status='old')
         read(14,'(a)') ptclusstring
         close(14)
         open(unit=14,file='info.txt',status='old')
         read(14,'(a)') buff
         close(14)
         call write_lhef_event(13,nup,idprup,xwgtup,scalup,
     &        aqedup,aqcdup,idup,istup,mothup,icolup,pup,vtimup,
     &        spinup,buff,scalup_a)
      else
         do i=1,count
            if(reader.eq.'catch')then
               call read_lhef_event_catch(12,nup,idprup,xwgtup,
     &              scalup,aqedup,aqcdup,idup,istup,mothup,icolup,
     &              pup,vtimup,spinup,buff,scalup_a)
            else
               call read_lhef_event(12,nup,idprup,xwgtup,
     &              scalup,aqedup,aqcdup,idup,istup,mothup,icolup,
     &              pup,vtimup,spinup,buff,scalup_a)
            endif
            write(*,'(a)') 'PT:'//trim(adjustl(ptclusstring))
            write(*,'(a)') 'C0:'//trim(adjustl(clusterstrings(0)))
            do j=1,512
               if(len_trim(clusterstrings(j)).ne.0) then
                  write(*,'(a,i0,a)') 'C',j,
     &                 ':'//trim(adjustl(clusterstrings(j)))
               endif
            enddo
            write(*,'(a,es24.16)') 'SCALE:',scalup_a(1,2)
            if(action.eq.'rewrite'.or.action.eq.'queue')then
               event_unit=13
               if(action.eq.'queue')then
                  if(.not.allocated(records)) allocate(records(count))
                  records(i)%draw_id=i
                  call begin_event_capture(records(i))
                  event_unit=event_capture_unit
               endif
               call write_lhef_event(event_unit,nup,idprup,xwgtup,
     &              scalup,aqedup,aqcdup,idup,istup,mothup,icolup,
     &              pup,vtimup,spinup,buff,scalup_a)
               if(action.eq.'queue') call end_event_capture(records(i))
            endif
         enddo
         if(action.eq.'queue')then
            do i=1,count
               if(records(i)%draw_id.ne.i) stop 11
               call write_event_record(records(i),13)
            enddo
         endif
         if(reader.eq.'catch')then
            call read_lhef_event_catch(12,nup,idprup,xwgtup,
     &           scalup,aqedup,aqcdup,idup,istup,mothup,icolup,
     &           pup,vtimup,spinup,buff,scalup_a)
            if(buff.ne.'endoffile') stop 10
         endif
      endif
      close(12)
      close(13)
      end
'''


if __name__ == '__main__':
    unittest.main()
