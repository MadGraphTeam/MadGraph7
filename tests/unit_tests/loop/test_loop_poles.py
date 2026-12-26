"""Bare-loop pole selection, legacy compatibility and cache invalidation."""
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from madgraph import MG5DIR
from madgraph.iolibs.file_writers import FortranWriter
from madgraph.various.banner import MadLoopParam

ROOT = Path(MG5DIR)
PARAMS = ROOT / 'Template/loop_material/StandAlone/SubProcesses'
TEMPLATES = ROOT / 'madgraph/iolibs/template_files/loop_optimized'


class LoopPoleCardTest(unittest.TestCase):
    def test_card_roundtrip_and_legacy_default(self):
        card = MadLoopParam()
        self.assertEqual(card['LoopPoleMode'], -1)
        for mode in (-1, 0, 1, 2, 3):
            with self.subTest(mode=mode):
                card['LoopPoleMode'] = mode
                stream = io.StringIO()
                card.write(stream)
                parsed = MadLoopParam(stream.getvalue())
                self.assertEqual(parsed['LoopPoleMode'], mode)
                self.assertTrue(parsed['COLLIERComputeUVpoles'])
                self.assertTrue(parsed['COLLIERComputeIRpoles'])


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class LoopPoleFortranTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='madloop-poles-')
        self.work = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def run_command(self, *args, success=True):
        result = subprocess.run(args, cwd=self.work, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout)
        return result

    def compile(self, *sources):
        self.run_command('gfortran', '-ffixed-line-length-132', '-fcheck=all',
                         '-I', str(PARAMS), *sources,
                         str(PARAMS / 'MadLoopParamReader.f'), '-o', 'check')

    def test_fortran_card_flags_and_rescue_chain_validation(self):
        (self.work / 'card.dat').write_text('#LoopPoleMode\n2\n#MLReductionLib\n9|8|7\n')
        (self.work / 'check.f').write_text('''
      PROGRAM CHECK
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INTEGER MODE,I,J,K
      LOGICAL UV,IR
      CHARACTER*1 ARG
      CHARACTER*512 FILENAME
      CALL DEFAULTPARAM()
      IF(LoopPoleMode.NE.-1) STOP 11
      FILENAME='card.dat'
      CALL MADLOOPPARAMREADER(FILENAME,.FALSE.)
      IF(LoopPoleMode.NE.2) STOP 12
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) MODE
      IF(MODE.EQ.1) THEN
        MLReductionLib(2)=6
        CALL ML_CHECK_LOOP_POLE_MODE()
        STOP 13
      ENDIF
      DO I=0,1
        DO J=0,1
          COLLIERComputeUVpoles=I.EQ.1
          COLLIERComputeIRpoles=J.EQ.1
          DO K=-1,3
            LoopPoleMode=K
            CALL ML_CHECK_LOOP_POLE_MODE()
            CALL ML_LOOP_POLE_FLAGS(UV,IR)
            IF(K.EQ.-1) THEN
              IF(UV.NEQV.(I.EQ.1)) STOP 14
              IF(IR.NEQV.(J.EQ.1)) STOP 15
            ELSE
              IF(UV.NEQV.(K.EQ.0.OR.K.EQ.1)) STOP 16
              IF(IR.NEQV.(K.EQ.0.OR.K.EQ.2)) STOP 17
            ENDIF
            IF(COLLIERComputeUVpoles.NEQV.(I.EQ.1)) STOP 18
            IF(COLLIERComputeIRpoles.NEQV.(J.EQ.1)) STOP 19
          ENDDO
        ENDDO
      ENDDO
      DO I=-1,0
        LoopPoleMode=I
        MLReductionLib(1:3)=(/6,7,1/)
        CALL ML_CHECK_LOOP_POLE_MODE()
      ENDDO
      WRITE(*,*) 'POLE SELECTOR PASSED'
      END
''')
        self.compile('check.f')
        result = self.run_command(str(self.work / 'check'), '0')
        self.assertIn('POLE SELECTOR PASSED', result.stdout)
        result = self.run_command(str(self.work / 'check'), '1', success=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Select only IDs 7, 8, 9', result.stdout)
        self.assertNotIn('POLE SELECTOR PASSED', result.stdout)

    def test_legacy_card_initializes_new_controls_without_defaultparam(self):
        (self.work / 'card.dat').write_text('#MLReductionLib\n6|7|1\n')
        (self.work / 'legacy.f').write_text("""
      PROGRAM LEGACY
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      CHARACTER*512 FILENAME
      FILENAME='card.dat'
      CALL MADLOOPPARAMREADER(FILENAME,.FALSE.)
      IF(.NOT.TIRustComputeFinite) STOP 1
      IF(.NOT.UseQPIntegrandForTIRust) STOP 2
      IF(TIRustGlobalCache.NE.-1) STOP 3
      IF(TIRustCacheMaxBytes.NE.268435456_8) STOP 4
      IF(ANY(MLReductionLib.NE.(/6,7,1,0,0,0,0,0,0,0/))) STOP 5
      END
""")
        self.compile('legacy.f')
        self.run_command(str(self.work / 'check'))

    def test_partial_tensor_request_fails_ordinary_amplitude_nonzero(self):
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        guard = source.split('CALL ML_CHECK_LOOP_POLE_MODE()', 1)[1]
        guard = guard[:guard.index('C Learned zero')]
        with FortranWriter(str(self.work / 'partial.f')) as writer:
            writer.writelines('''
      PROGRAM PARTIAL
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      CALL DEFAULTPARAM()
      TIRustComputeFinite=.FALSE.
''' + guard + '''
      STOP 99
      END
''')
        self.compile('partial.f')
        result = self.run_command(str(self.work / 'check'), success=False)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('TIRUST_TENSOR_DIAGNOSTIC', result.stdout)

    def test_partial_card_prints_effective_reduction_list(self):
        (self.work / 'card.dat').write_text('#LoopPoleMode\n2\n')
        (self.work / 'check.f').write_text('''
      PROGRAM CHECK
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INTEGER MODE,EXPECTED(10)
      CHARACTER*1 ARG
      CHARACTER*512 FILENAME
      CALL DEFAULTPARAM()
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) MODE
      IF(MODE.EQ.1) THEN
        MLReductionLib=0
        MLReductionLib(1:3)=(/9,8,7/)
      ENDIF
      EXPECTED=MLReductionLib
      IF(MODE.EQ.2) THEN
        EXPECTED=0
        EXPECTED(1:2)=(/7,8/)
      ENDIF
      FILENAME='card.dat'
      CALL MADLOOPPARAMREADER(FILENAME,.TRUE.)
      IF(ANY(MLReductionLib.NE.EXPECTED)) STOP 51
      WRITE(*,*) 'REDUCTION DIAGNOSTIC PASSED'
      END
''')
        self.compile('check.f')
        for mode, expected in ((0, '6|7|1'), (1, '9|8|7'), (2, '7|8')):
            if mode == 2:
                (self.work / 'card.dat').write_text(
                    '#LoopPoleMode\n2\n#MLReductionLib\n7|8\n')
            with self.subTest(mode=mode):
                result = self.run_command(str(self.work / 'check'), str(mode))
                displayed = next(line.split('=', 1)[1].strip()
                                 for line in result.stdout.splitlines()
                                 if '> MLReductionLib ' in line)
                self.assertEqual(displayed, expected)
                self.assertIn('REDUCTION DIAGNOSTIC PASSED', result.stdout)

    def write_collier_wrapper(self, source, nloop_groups=1, flavor_slots=1,
                              slot_declaration='', slot='1',
                              unique_id=1):
        """Render COLLIER_interface.inc source as TEST_ wrapper.f, with its includes.

        flavor_slots, slot_declaration, slot: the number of cache sets, and the
        declaration and expression of the set of the active virtual flavour row
        (by default those of an ungrouped virtual: one set).
        unique_id: the number of the virtual, the last one of the output."""
        replacements = {
            'proc_prefix': 'TEST_', 'info_lines': '', 'process_lines': '',
            'real_dp_format': 'REAL*8', 'complex_dp_format': 'COMPLEX*16',
            'mass_dp_format': 'COMPLEX*16', 'maxrank': 0,
            'nloop_groups': nloop_groups, 'include_vector': '',
            'ncollier_flavor_slots': flavor_slots,
            'collier_flavor_slot_decl': slot_declaration,
            'collier_flavor_slot': slot,
            'collier_coefmap': '\n'.join(
                '      DATA COEFMAP_%s/0/' % name
                for name in ('ZERO', 'ONE', 'TWO', 'THREE')),
        }
        with FortranWriter(str(self.work / 'wrapper.f')) as writer:
            writer.writelines(source % replacements,
                              context={'AmplitudeReduction': True})
        (self.work / 'loop_max_coefs.inc').write_text(
            '      INTEGER LOOPMAXCOEFS\n      PARAMETER(LOOPMAXCOEFS=1)\n')
        (self.work / 'coupl.inc').write_text(
            '      REAL*8 MU_R\n      COMMON/TEST_COUPL/MU_R\n')
        (self.work / 'unique_id.inc').write_text(
            '      INTEGER UNIQUE_ID\n      PARAMETER(UNIQUE_ID=%d)\n' % unique_id)
        (self.work / 'global_specs.inc').write_text(
            '      INTEGER NPROCS,MAXNEXTERNAL,MAXCOLLIERSLOTS\n'
            '      PARAMETER(NPROCS=%d,MAXNEXTERNAL=3,MAXCOLLIERSLOTS=%d)\n'
            % (unique_id, flavor_slots))

    def test_collier_projection_and_mode_changes_invalidate_cached_tensors(self):
        # Compile the production wrapper against a deterministic COLLIER double.
        # Real-library numerical comparisons are separate integration tests.
        template = (TEMPLATES / 'COLLIER_interface.inc').read_text()
        source = template.split(
            '      SUBROUTINE %(proc_prefix)sSET_COLLIER_GLOBAL_CACHE', 1)[0]
        # The cache-set selector, for an ungrouped virtual: one set.
        source += template[template.index(
            '      INTEGER FUNCTION %(proc_prefix)sCOLLIER_FLAVOR_SLOT()'):]
        self.write_collier_wrapper(source)
        module = '''module collier
implicit none
real(8) :: uv=0,ir1=0,ir2=0
integer :: calls=0,resets=0
interface TNten_cll
module procedure tensor,tadpole
end interface
contains
subroutine SetDeltaUV_cll(v)
real(8) :: v
uv=v
end subroutine
subroutine SetDeltaIR_cll(v,w)
real(8) :: v,w
ir1=v
ir2=w
end subroutine
subroutine tadpole(t,u,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
real(8) :: e(0:r)
t=10d0+2d0*uv+3d0*ir1+5d0*(ir2-acos(-1d0)**2/6d0)
u=2d0
e=0d0
calls=calls+1
end subroutine
subroutine tensor(t,u,p,s,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
complex(8) :: p(0:3,n-1),s(n*(n-1)/2)
real(8) :: e(0:r)
call tadpole(t,u,m,n,r,e)
end subroutine
subroutine INITCACHESYSTEM_CLL(n,r)
integer :: n,r
resets=resets+1
end subroutine
'''
        for name in ('SwitchOffCache_cll', 'SwitchOnCache_cll', 'InitEvent_cll'):
            module += ('subroutine %s(i)\ninteger,optional :: i\n'
                       'end subroutine\n') % name
        for name in ('SetMuUV2_cll', 'SetMuIR2_cll'):
            module += ('subroutine %s(v)\nreal(8) :: v\nend subroutine\n') % name
        module += ('subroutine SwitchOffCacheSystem_cll()\nend subroutine\n'
                   'end module\nsubroutine INITCOLLIER()\nend subroutine\n'
                   'subroutine cite(a,b)\ncharacter(*) :: a,b\nend subroutine\n'
                   'subroutine TEST_SWITCH_ORDER()\nend subroutine\n')
        (self.work / 'collier.f90').write_text(module)
        (self.work / 'driver.f').write_text('''
      PROGRAM CHECK
      USE COLLIER
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      REAL*8 MU_R,P(0:3,1),PDEN(0:3,0),EXPECTED(3,0:3)
      COMMON/TEST_COUPL/MU_R
      COMPLEX*16 M(1),T(0:0,3),E(0:0,3)
      INTEGER ID,R,I,J,PREVIOUS
      COMMON/TEST_LOOP/ID,R
      LOGICAL CTINIT,TIRINIT,GOLEMINIT,SAMURAIINIT,NINJAINIT,CLINIT
      COMMON/REDUCTIONCODEINIT/CTINIT,TIRINIT,GOLEMINIT,
     &SAMURAIINIT,NINJAINIT,CLINIT
      INTEGER ACTIVE,COUNTS(4),CALLS_IN_EVENT(4)
      LOGICAL INIT_EVENT
      COMMON/TEST_COLLIER_CACHE_STATUS/ACTIVE,COUNTS,CALLS_IN_EVENT,
     &INIT_EVENT
      CALL DEFAULTPARAM()
      MU_R=1D0
      P=0D0
      M=1D0
      ID=1
      R=0
      CLINIT=.FALSE.
      ACTIVE=1
      COUNTS=-1
      CALLS_IN_EVENT=0
      INIT_EVENT=.TRUE.
      COLLIERUseCacheForPoles=.TRUE.
      EXPECTED(:,0)=(/10D0,5D0,5D0/)
      EXPECTED(:,1)=(/10D0,2D0,0D0/)
      EXPECTED(:,2)=(/10D0,3D0,5D0/)
      EXPECTED(:,3)=(/10D0,0D0,0D0/)
C     Deliberately retain all caches between mode changes and CT modes.
      DO J=1,2
        DO I=0,3
          LoopPoleMode=I
          CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
          IF(ANY(ABS(T(0,:)-EXPECTED(:,I)).GT.1D-12)) STOP 21
          PREVIOUS=CALLS
          CALL TEST_COLLIERLOOP(2,1,0,P,PDEN,M,T,E)
          IF(ANY(ABS(T(0,:)-EXPECTED(:,I)).GT.1D-12)) STOP 22
          IF(CALLS.NE.PREVIOUS) STOP 23
        ENDDO
      ENDDO
      IF(RESETS.NE.7) STOP 24
C     Legacy choices remain active after returning from an explicit mode.
      LoopPoleMode=-1
      COLLIERComputeUVpoles=.FALSE.
      CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
      IF(ANY(ABS(T(0,:)-EXPECTED(:,2)).GT.1D-12)) STOP 25
      COLLIERComputeIRpoles=.FALSE.
      CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
      IF(ANY(ABS(T(0,:)-EXPECTED(:,3)).GT.1D-12)) STOP 26
      WRITE(*,*) 'COLLIER SELECTOR AND CACHE PASSED'
      END
''')
        self.compile('collier.f90', 'wrapper.f', 'driver.f')
        result = self.run_command(str(self.work / 'check'))
        self.assertIn('COLLIER SELECTOR AND CACHE PASSED', result.stdout)

    def collier_flavour_cache_sets(self, slot_expression):
        """Run two virtual flavour rows through the COLLIER wrapper.

        Return the driver result: it stops (31 to 38) when a row switches on
        or starts events in the caches of the other one.
        """
        self.write_collier_wrapper(
            (TEMPLATES / 'COLLIER_interface.inc').read_text(), flavor_slots=2,
            slot_declaration=(
                '      INTEGER ACTIVE_VIRTUAL_FLAVOR_INDEX\n'
                '      COMMON/TEST_VIRTUAL_FLAVOR_MASK/'
                'ACTIVE_VIRTUAL_FLAVOR_INDEX'),
            slot=slot_expression)
        module = """module collier
implicit none
integer :: nevents=0,events(8)=0
logical :: cache_on(8)=.false.
interface TNten_cll
module procedure tensor,tadpole
end interface
contains
subroutine tadpole(t,u,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
real(8) :: e(0:r)
t=1d0
u=0d0
e=0d0
end subroutine
subroutine tensor(t,u,p,s,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
complex(8) :: p(0:3,n-1),s(n*(n-1)/2)
real(8) :: e(0:r)
call tadpole(t,u,m,n,r,e)
end subroutine
subroutine InitEvent_cll(i)
integer,optional :: i
nevents=nevents+1
if (nevents.le.size(events)) events(nevents)=i
end subroutine
subroutine SwitchOnCache_cll(i)
integer :: i
cache_on(i)=.true.
end subroutine
subroutine SwitchOffCache_cll(i)
integer :: i
cache_on(i)=.false.
end subroutine
subroutine INITCACHESYSTEM_CLL(n,r)
integer :: n,r
end subroutine
subroutine SwitchOffCacheSystem_cll()
cache_on=.false.
end subroutine
"""
        for name in ('SetMuUV2_cll', 'SetMuIR2_cll', 'SetDeltaUV_cll'):
            module += 'subroutine %s(v)\nreal(8) :: v\nend subroutine\n' % name
        module += ('subroutine SetDeltaIR_cll(v,w)\nreal(8) :: v,w\n'
                   'end subroutine\nend module\n'
                   'subroutine INITCOLLIER()\nend subroutine\n'
                   'subroutine cite(a,b)\ncharacter(*) :: a,b\nend subroutine\n'
                   'subroutine TEST_SWITCH_ORDER()\nend subroutine\n')
        (self.work / 'collier.f90').write_text(module)
        (self.work / 'driver.f').write_text("""
      PROGRAM CHECK
      USE COLLIER
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      REAL*8 MU_R,P(0:3,1),PDEN(0:3,0)
      COMMON/TEST_COUPL/MU_R
      COMPLEX*16 M(1),T(0:0,3),E(0:0,3)
      INTEGER ID,R,FLAV,PASS
      COMMON/TEST_LOOP/ID,R
      INTEGER ACTIVE_VIRTUAL_FLAVOR_INDEX
      COMMON/TEST_VIRTUAL_FLAVOR_MASK/ACTIVE_VIRTUAL_FLAVOR_INDEX
      LOGICAL CTINIT,TIRINIT,GOLEMINIT,SAMURAIINIT,NINJAINIT,CLINIT
      COMMON/REDUCTIONCODEINIT/CTINIT,TIRINIT,GOLEMINIT,
     &SAMURAIINIT,NINJAINIT,CLINIT
      LOGICAL CHECKPHASE,HELDOUBLECHECKED
      COMMON/TEST_INIT/CHECKPHASE,HELDOUBLECHECKED
      INTEGER USERHEL,SQSO_TARGET
      COMMON/TEST_USERCHOICE/USERHEL
      COMMON/TEST_SOCHOICE/SQSO_TARGET
      CALL DEFAULTPARAM()
      MU_R=1D0
      P=0D0
      M=1D0
      ID=1
      R=0
      CLINIT=.FALSE.
      CHECKPHASE=.FALSE.
      USERHEL=-1
      SQSO_TARGET=-1
      COLLIERGlobalCache=-1
      COLLIERUseCacheForPoles=.TRUE.
      LoopPoleMode=0
C     Alternate the rows, as an NLO integration does from point to point:
C     each row must keep its own four caches (main, UV, two IR).
      DO PASS=1,2
        DO FLAV=1,2
          ACTIVE_VIRTUAL_FLAVOR_INDEX=FLAV
          CALL TEST_CLEAR_COLLIER_CACHE()
          CALL TEST_SET_COLLIER_GLOBAL_CACHE(.TRUE.)
          IF(.NOT.CACHE_ON(4*FLAV-3)) STOP 31
          IF(COUNT(CACHE_ON).NE.1) STOP 32
          NEVENTS=0
          CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
          IF(NEVENTS.NE.4) STOP 33
          IF(ANY(EVENTS(1:4).NE.(/1,2,3,4/)+4*(FLAV-1))) STOP 34
          IF(.NOT.CACHE_ON(4*FLAV-3).OR.COUNT(CACHE_ON).NE.1) STOP 35
          CALL TEST_SET_COLLIER_GLOBAL_CACHE(.FALSE.)
          IF(ANY(CACHE_ON)) STOP 36
C         With the cache off, as in a stability rescue.
          CALL TEST_CLEAR_COLLIER_CACHE()
          NEVENTS=0
          CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
          IF(NEVENTS.NE.1.OR.EVENTS(1).NE.4*FLAV-3) STOP 37
          IF(ANY(CACHE_ON)) STOP 38
        ENDDO
      ENDDO
      WRITE(*,*) 'COLLIER FLAVOUR CACHE SETS PASSED'
      END
""")
        self.compile('collier.f90', 'wrapper.f', 'driver.f')
        return self.run_command(str(self.work / 'check'), success=False)

    def test_collier_cache_sets_follow_the_virtual_flavour_row(self):
        # A grouped virtual switches loops on and off per flavour row, so the
        # rows cannot share COLLIER's global cache: it replays the calls of
        # its first event, and a different sequence corrupts its memory
        # (grouped qb qb > e+ e- qb qb [QCD] crashed in COLLIER).
        result = self.collier_flavour_cache_sets('ACTIVE_VIRTUAL_FLAVOR_INDEX')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('COLLIER FLAVOUR CACHE SETS PASSED', result.stdout)
        # Mutation: every row in the same cache set, as before the fix.
        shared = self.collier_flavour_cache_sets('1')
        self.assertNotEqual(shared.returncode, 0, shared.stdout)
        self.assertNotIn('PASSED', shared.stdout)

    def test_stability_rescue_switches_off_collier_global_cache(self):
        # Both ways of redoing an unstable PS point with a new reduction pass
        # change the COLLIER calls, so each must turn the global cache off
        # before jumping back.
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        for marker in ('I_LIB=I_LIB+1', 'NRS_RETRY_MODE=.TRUE.'):
            with self.subTest(marker=marker):
                self.assertEqual(source.count(marker), 1)
                rescue = source.split(marker, 1)[1]
                rescue = rescue[:rescue.lower().index('goto 200')]
                self.assertIn('## if(collier_available){\n', rescue)
                self.assertIn(
                    'CALL %(proc_prefix)sSET_COLLIER_GLOBAL_CACHE(.FALSE.)',
                    rescue)

    def test_collier_global_cache_is_off_during_stability_rescue(self):
        # COLLIER's global cache addresses each master call by its position in
        # the event, as recorded on the first cached events: one more call
        # reads past CachePoint (the SIGBUS of check_poles for p p > t t~
        # QCD^2=99 QED^2=99 [QCD] with loop_sm). The double below stops there.
        # Each subprocess of an output has its own cache, number UNIQUE_ID here.
        for unique_id in (1, 2):
            with self.subTest(unique_id=unique_id):
                self.check_collier_global_cache_during_rescue(unique_id)

    def check_collier_global_cache_during_rescue(self, unique_id):
        self.write_collier_wrapper(
            (TEMPLATES / 'COLLIER_interface.inc').read_text(), nloop_groups=8,
            unique_id=unique_id)
        # As in COLLIER, a switch of a cache that does not exist is ignored and
        # nothing is recorded before the first event.
        module = '''module collier
implicit none
integer,parameter :: mine=%d
logical :: cache_on(mine)=.false.
integer :: nevent=0,nmax=0,nmas=0,resets=0
interface TNten_cll
module procedure tensor,tadpole
end interface
contains
subroutine tadpole(t,u,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
real(8) :: e(0:r)
t=1d0
u=0d0
e=0d0
if(.not.cache_on(mine).or.nevent.eq.0) return
nmas=nmas+1
if(nevent.eq.1) then
  nmax=max(nmax,nmas)
else if(nmas.gt.nmax) then
  write(*,*) 'MASTER CALL BEYOND THE RECORDED CACHE'
  stop 31
end if
end subroutine
subroutine tensor(t,u,p,s,m,n,r,e)
integer :: n,r
complex(8) :: t(0:r,0:r,0:r,0:r),u(0:r,0:r,0:r,0:r),m(n)
complex(8) :: p(0:3,n-1),s(n*(n-1)/2)
real(8) :: e(0:r)
call tadpole(t,u,m,n,r,e)
end subroutine
subroutine InitEvent_cll(i)
integer,optional :: i
if(.not.present(i)) return
if(i.ne.mine) return
if(.not.cache_on(mine)) return
nevent=nevent+1
nmas=0
end subroutine
subroutine INITCACHESYSTEM_CLL(n,r)
integer :: n,r
resets=resets+1
nevent=0
nmax=0
end subroutine
subroutine SwitchOnCache_cll(i)
integer :: i
if(i.le.mine) cache_on(i)=.true.
end subroutine
subroutine SwitchOffCache_cll(i)
integer :: i
if(i.le.mine) cache_on(i)=.false.
end subroutine
subroutine SwitchOffCacheSystem_cll()
cache_on=.false.
end subroutine
subroutine SetDeltaUV_cll(v)
real(8) :: v
end subroutine
subroutine SetDeltaIR_cll(v,w)
real(8) :: v,w
end subroutine
''' % unique_id
        for name in ('SetMuUV2_cll', 'SetMuIR2_cll'):
            module += ('subroutine %s(v)\nreal(8) :: v\nend subroutine\n') % name
        module += ('end module\nsubroutine INITCOLLIER()\nend subroutine\n'
                   'subroutine cite(a,b)\ncharacter(*) :: a,b\nend subroutine\n'
                   'subroutine TEST_SWITCH_ORDER()\nend subroutine\n')
        (self.work / 'collier.f90').write_text(module)
        (self.work / 'driver.f').write_text('''
      PROGRAM CHECK
      USE COLLIER
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      REAL*8 MU_R,P(0:3,1),PDEN(0:3,0)
      COMMON/TEST_COUPL/MU_R
      COMPLEX*16 M(1),T(0:0,3),E(0:0,3)
      INTEGER ID,R,IPS,SWITCH_OFF
      COMMON/TEST_LOOP/ID,R
      LOGICAL CTINIT,TIRINIT,GOLEMINIT,SAMURAIINIT,NINJAINIT,CLINIT
      COMMON/REDUCTIONCODEINIT/CTINIT,TIRINIT,GOLEMINIT,
     &SAMURAIINIT,NINJAINIT,CLINIT
      LOGICAL CHECKPHASE,HELDOUBLECHECKED
      COMMON/TEST_INIT/CHECKPHASE,HELDOUBLECHECKED
      INTEGER USERHEL,SQSO_TARGET
      COMMON/TEST_USERCHOICE/USERHEL
      COMMON/TEST_SOCHOICE/SQSO_TARGET
      CHARACTER*1 ARG
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) SWITCH_OFF
      CALL DEFAULTPARAM()
      COLLIERUseCacheForPoles=.FALSE.
      MU_R=1D0
      P=0D0
      M=1D0
      R=0
      CLINIT=.FALSE.
      CHECKPHASE=.FALSE.
      USERHEL=-1
      SQSO_TARGET=-1
C     Like SLOOPMATRIX: the first library leaves loops 1-3 to COLLIER. PS
C     point 4 is unstable and redone with COLLIER for every loop, first on
C     the same and then on a rotated PS point (new COLLIER event).
      DO IPS=1,6
        CALL TEST_CLEAR_COLLIER_CACHE()
        CALL TEST_SET_COLLIER_GLOBAL_CACHE(.TRUE.)
        DO ID=1,3
          CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
        ENDDO
        IF(IPS.EQ.4) THEN
          IF(SWITCH_OFF.EQ.1) CALL TEST_SET_COLLIER_GLOBAL_CACHE(.FALSE.)
          DO ID=4,8
            CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
          ENDDO
          CALL TEST_CLEAR_COLLIER_CACHE()
          DO ID=1,8
            CALL TEST_COLLIERLOOP(1,1,0,P,PDEN,M,T,E)
          ENDDO
        ENDIF
        CALL TEST_CLEAR_COLLIER_CACHE()
        CALL TEST_SET_COLLIER_GLOBAL_CACHE(.FALSE.)
      ENDDO
C     The rescue neither entered the cache nor forced it to be rebuilt.
      IF(RESETS.NE.0) STOP 32
      IF(NEVENT.NE.6.OR.NMAX.NE.3) STOP 33
      WRITE(*,*) 'COLLIER GLOBAL CACHE RESCUE PASSED'
      END
''')
        self.compile('collier.f90', 'wrapper.f', 'driver.f')
        result = self.run_command(str(self.work / 'check'), '1')
        self.assertIn('COLLIER GLOBAL CACHE RESCUE PASSED', result.stdout)
        self.assertNotIn('WARNING', result.stdout)
        # Control: with the cache left on, the rescue overruns it.
        result = self.run_command(str(self.work / 'check'), '0', success=False)
        self.assertIn('MASTER CALL BEYOND THE RECORDED CACHE', result.stdout)

    def test_invalid_mode_rejected_by_card_and_public_setter(self):
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        source = source[source.index(
            '      SUBROUTINE %(proc_prefix)sSET_LOOP_POLE_MODE(MODE)'):]
        source = source[:source.index(
            '\t  SUBROUTINE %(proc_prefix)sCOLLIER_COMPUTE_UV_POLES')]
        with FortranWriter(str(self.work / 'setter.f')) as writer:
            writer.writelines(source % {'proc_prefix': 'TEST_'})
        (self.work / 'invalid.f').write_text('''
      PROGRAM CHECK
      IMPLICIT NONE
      INTEGER MODE
      CHARACTER*2 ARG
      CHARACTER*512 FILENAME
      CALL DEFAULTPARAM()
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) MODE
      IF(MODE.EQ.0) THEN
        FILENAME='card.dat'
        CALL MADLOOPPARAMREADER(FILENAME,.FALSE.)
      ELSE
        CALL TEST_SET_LOOP_POLE_MODE(MODE)
      ENDIF
      WRITE(*,*) 'INVALID MODE ACCEPTED'
      END
''')
        self.compile('setter.f', 'invalid.f')
        for mode in (-2, 4):
            for route in ('card', 'setter'):
                with self.subTest(mode=mode, route=route):
                    (self.work / 'card.dat').write_text(
                        '#LoopPoleMode\n%d\n' % mode)
                    result = self.run_command(str(self.work / 'check'),
                                              '0' if route == 'card' else str(mode),
                                              success=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('LoopPoleMode must be', result.stdout)
                    self.assertNotIn('INVALID MODE ACCEPTED', result.stdout)

    def test_two_subprocesses_share_pending_and_runtime_selector(self):
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        setter = source[source.index(
            '      SUBROUTINE %(proc_prefix)sSET_LOOP_POLE_MODE(MODE)'):]
        setter = setter[:setter.index(
            '\t  SUBROUTINE %(proc_prefix)sCOLLIER_COMPUTE_UV_POLES')]
        start = source.index('  CALL MADLOOPPARAMREADER(PARAMFN,.TRUE.)')
        first_read = source[start:source.index(
            '  IF (FORCED_CHOICE_OF_COLLIER_UV_POLE_COMPUTATION)', start)]
        # Compile two independently prefixed entry points using the production
        # setter and first-card-read path, linked to one shared parameter reader.
        for prefix in ('A_', 'B_'):
            with FortranWriter(str(self.work / (prefix + '.f'))) as writer:
                writer.writelines(setter % {'proc_prefix': prefix} + '''
      SUBROUTINE ''' + prefix + '''EVALUATE(SELECTED)
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INTEGER SELECTED,FILTER_FLAV_IDX
      PARAMETER(FILTER_FLAV_IDX=1)
      LOGICAL ML_INIT
      COMMON/ML_INIT/ML_INIT
      CHARACTER*512 PARAMFN
      IF(ML_INIT) THEN
        ML_INIT=.FALSE.
        PARAMFN='card.dat'
''' + first_read + '''
      ENDIF
      SELECTED=LoopPoleMode
      END
''')
        (self.work / 'card.dat').write_text('#LoopPoleMode\n2\n')
        (self.work / 'two_processes.f').write_text('''
      PROGRAM CHECK
      IMPLICIT NONE
      INTEGER SCENARIO,SELECTED,EXPECTED
      LOGICAL ML_INIT
      COMMON/ML_INIT/ML_INIT
      CHARACTER*1 ARG
      CALL DEFAULTPARAM()
      ML_INIT=.TRUE.
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) SCENARIO
      EXPECTED=2
      IF(SCENARIO.EQ.1) THEN
        CALL B_SET_LOOP_POLE_MODE(1)
        EXPECTED=1
      ELSEIF(SCENARIO.EQ.2) THEN
        CALL A_SET_LOOP_POLE_MODE(1)
        CALL B_SET_LOOP_POLE_MODE(2)
      ELSEIF(SCENARIO.EQ.3) THEN
        CALL B_SET_LOOP_POLE_MODE(-1)
        EXPECTED=-1
      ELSEIF(SCENARIO.EQ.4) THEN
        CALL B_SET_LOOP_POLE_MODE(0)
        EXPECTED=0
      ENDIF
      CALL A_EVALUATE(SELECTED)
      IF(SELECTED.NE.EXPECTED) STOP 41
      CALL B_EVALUATE(SELECTED)
      IF(SELECTED.NE.EXPECTED) STOP 42
C     Runtime changes share the same global scope and the latest call wins.
      CALL B_SET_LOOP_POLE_MODE(0)
      CALL A_EVALUATE(SELECTED)
      IF(SELECTED.NE.0) STOP 43
      CALL B_EVALUATE(SELECTED)
      IF(SELECTED.NE.0) STOP 44
      CALL A_SET_LOOP_POLE_MODE(-1)
      CALL B_EVALUATE(SELECTED)
      IF(SELECTED.NE.-1) STOP 45
      CALL A_EVALUATE(SELECTED)
      IF(SELECTED.NE.-1) STOP 46
      WRITE(*,*) 'SHARED POLE SELECTOR PASSED'
      END
''')
        self.compile('A_.f', 'B_.f', 'two_processes.f')
        for scenario in range(5):
            with self.subTest(scenario=scenario):
                result = self.run_command(str(self.work / 'check'), str(scenario))
                self.assertIn('SHARED POLE SELECTOR PASSED', result.stdout)

    def test_nonoptimized_output_rejects_selected_poles(self):
        source = (TEMPLATES.parent / 'loop/loop_matrix_standalone.inc').read_text()
        guard = source[source.index(
            'C The non-optimized output uses CutTools'):]
        guard = guard[:guard.index('IF (LOCAL_ML_INIT) THEN')]
        with FortranWriter(str(self.work / 'nonoptimized.f')) as writer:
            writer.writelines('''
      PROGRAM CHECK
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      CHARACTER*2 ARG
      CALL DEFAULTPARAM()
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) LoopPoleMode
''' + guard + '''
      WRITE(*,*) 'ACCEPTED'
      END
''')
        self.compile('nonoptimized.f')
        for mode in (-1, 0):
            self.assertIn('ACCEPTED', self.run_command(
                str(self.work / 'check'), str(mode)).stdout)
        for mode in (1, 2, 3):
            result = self.run_command(str(self.work / 'check'), str(mode),
                                      success=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('loop_optimized_output enabled', result.stdout)

    def filter_blocks(self):
        """Use the generated routine's actual filter lifecycle in a small driver."""
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        start = source.index('IF (BYPASS_FILTERS) THEN')
        bypass = source[start:source.index(
            'IF(CHECKPHASE.OR.(.NOT.HELDOUBLECHECKED)) THEN', start)]
        start = source.index('IF (BYPASS_FILTERS) THEN', start + 1)
        restore = source[start:source.index(
            'C Make sure that we finish by emptying caches', start)]
        start = source.index('IF (WriteOutFilters.AND.')
        write_filters = source[start:source.index(
            'IF (BYPASS_FILTERS) THEN', start)]
        start = source.index('BYPASS_FILTERS=')
        assignment = source[start:source.index('IF (LOCAL_ML_INIT)', start)]
        start = source.index('## if(LoopInduced) {\nC For loop-induced processes')
        count_training_points = source[start:source.index(
            'IF (USER_STAB_PREC.GT.0.0d0) THEN', start)]
        return assignment, count_training_points, write_filters, bypass, restore

    def test_diagnostic_modes_bypass_and_restore_learned_zero_filters(self):
        assignment, training, write_filters, bypass, restore = self.filter_blocks()
        # Represent a saved combined-pole zero: UV and IR separately survive.
        # Reading deliberately restrictive files reproduces the stale-filter
        # case, without relying on a numerical library to infer a zero.
        (self.work / 'saved_loops.dat').write_text('F\n')
        (self.work / 'saved_helicities.dat').write_text('0\n0\n')
        with FortranWriter(str(self.work / 'filters.f')) as writer:
            writer.writelines('''
      PROGRAM CHECK
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INTEGER NCOMB,NSQUAREDSO,NLOOPGROUPS
      PARAMETER(NCOMB=2,NSQUAREDSO=1,NLOOPGROUPS=1)
      LOGICAL GOODAMP(1,1),OLD_GOODAMP(1,1)
      INTEGER GOODHEL(2),OLD_GOODHEL(2),I,J,MODE,MODELIST(10),NTRY
      INTEGER NPSPOINTS,TRAINED,LEGACY
      LOGICAL CHECKPHASE,HELDOUBLECHECKED,BYPASS_CHECK,BYPASS_FILTERS
      LOGICAL OLD_CHECKPHASE,OLD_HELDOUBLECHECKED
      LOGICAL FOUNDHELFILTER,FOUNDLOOPFILTER,EXISTS
      CHARACTER*32 HelFilterFN,LoopFilterFN
      REAL*8 UV,IR
      CALL DEFAULTPARAM()
      USELOOPFILTER=.TRUE.
      WriteOutFilters=.FALSE.
      MLReductionLib=0
      MLReductionLib(1)=8
      HelFilterFN='new_helicities.dat'
      LoopFilterFN='new_loops.dat'
      OPEN(1,FILE='saved_loops.dat',STATUS='OLD')
      READ(1,*) GOODAMP
      CLOSE(1)
      OPEN(1,FILE='saved_helicities.dat',STATUS='OLD')
      READ(1,*) GOODHEL(1)
      READ(1,*) GOODHEL(2)
      CLOSE(1)
      MODELIST=(/1,2,0,3,-1,0,2,1,3,0/)
      NTRY=2
      TRAINED=NTRY
      NPSPOINTS=2
      BYPASS_CHECK=.FALSE.
      CHECKPHASE=.FALSE.
      HELDOUBLECHECKED=.TRUE.
      FOUNDHELFILTER=.FALSE.
      FOUNDLOOPFILTER=.FALSE.
      DO MODE=1,10
        LoopPoleMode=MODELIST(MODE)
''' + assignment + '\n' + training + write_filters + bypass + '''
        IF(LoopPoleMode.GT.0) THEN
          IF(.NOT.BYPASS_FILTERS) STOP 29
          IF(ANY(GOODHEL.NE.1).OR..NOT.ALL(GOODAMP)) STOP 31
        ELSE
          TRAINED=TRAINED+1
          IF(BYPASS_FILTERS) STOP 29
          IF(ANY(GOODHEL.NE.0).OR.ANY(GOODAMP)) STOP 31
        ENDIF
        IF(NTRY.NE.TRAINED) STOP 30
        IF(CHECKPHASE.OR..NOT.HELDOUBLECHECKED) STOP 32
        UV=0D0
        IF(GOODAMP(1,1)) THEN
          IF(GOODHEL(1).GT.0) UV=UV+3D0
          IF(GOODHEL(2).GT.0) UV=UV+5D0
        ENDIF
        IR=-UV
        IF(LoopPoleMode.GT.0) THEN
          IF(UV.NE.8D0.OR.IR.NE.-8D0) STOP 33
        ELSE
          IF(UV.NE.0D0.OR.IR.NE.0D0) STOP 33
        ENDIF
''' + restore + '''
        IF(ANY(GOODHEL.NE.0).OR.ANY(GOODAMP)) STOP 34
        IF(CHECKPHASE.OR..NOT.HELDOUBLECHECKED) STOP 35
        IF(BYPASS_CHECK) STOP 36
        INQUIRE(FILE=HelFilterFN,EXIST=EXISTS)
        IF(EXISTS) STOP 37
        INQUIRE(FILE=LoopFilterFN,EXIST=EXISTS)
        IF(EXISTS) STOP 38
      ENDDO
C     Returning to legacy mode restores the caller's learned filters.
      LoopPoleMode=-1
''' + assignment + '\n' + bypass + '''
      IF(BYPASS_FILTERS.OR.ANY(GOODHEL.NE.0).OR.ANY(GOODAMP)) STOP 39
C     A caller-requested bypass still applies to explicit combined poles.
      LoopPoleMode=0
      BYPASS_CHECK=.TRUE.
      WriteOutFilters=.TRUE.
''' + assignment + training + write_filters.replace('110', '210').replace('111', '211') + bypass + '''
      IF(.NOT.BYPASS_FILTERS.OR.NTRY.NE.TRAINED) STOP 40
      IF(ANY(GOODHEL.NE.1).OR..NOT.ALL(GOODAMP)) STOP 41
''' + restore + '''
      IF(ANY(GOODHEL.NE.0).OR.ANY(GOODAMP)) STOP 42
      BYPASS_CHECK=.FALSE.
C     Legacy COLLIER filters can be zero with poles disabled, although the
C     combined-pole result is nonzero. Do not reuse that convention for 0.
      MLReductionLib(1)=7
      DO LEGACY=1,3
        COLLIERComputeUVpoles=LEGACY.EQ.1
        COLLIERComputeIRpoles=LEGACY.EQ.2
        LoopPoleMode=-1
''' + assignment + '''
        IF(BYPASS_FILTERS) STOP 43
        LoopPoleMode=0
''' + assignment + training + write_filters.replace('110', '310').replace('111', '311') + bypass + '''
        IF(.NOT.BYPASS_FILTERS.OR.NTRY.NE.TRAINED) STOP 44
        IF(ANY(GOODHEL.NE.1).OR..NOT.ALL(GOODAMP)) STOP 45
''' + restore + '''
        IF(ANY(GOODHEL.NE.0).OR.ANY(GOODAMP)) STOP 46
        INQUIRE(FILE=HelFilterFN,EXIST=EXISTS)
        IF(EXISTS) STOP 47
        INQUIRE(FILE=LoopFilterFN,EXIST=EXISTS)
        IF(EXISTS) STOP 48
      ENDDO
C     Legacy COLLIER switches have no effect on a NinjaRS-only chain.
      MLReductionLib(1)=8
''' + assignment + '''
      IF(BYPASS_FILTERS) STOP 49
      WRITE(*,*) 'DIAGNOSTIC FILTER BYPASS PASSED'
      END
''', context={'LoopInduced': False})
        self.compile('filters.f')
        result = self.run_command(str(self.work / 'check'))
        self.assertIn('DIAGNOSTIC FILTER BYPASS PASSED', result.stdout)

    def test_combined_mode_trains_and_writes_filters_for_born_and_loop_induced(self):
        assignment, training, write_filters, bypass, restore = self.filter_blocks()
        source = (TEMPLATES / 'loop_matrix_standalone.inc').read_text()
        checkphase = next(line for line in source.splitlines()
                          if line.startswith('CHECKPHASE=(NTRY.LE.CHECKCYCLE)'))
        for loop_induced in (False, True):
            with FortranWriter(str(self.work / 'training.f')) as writer:
                writer.writelines('''
      PROGRAM CHECK
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INTEGER NCOMB,NSQUAREDSO,NLOOPGROUPS
      PARAMETER(NCOMB=2,NSQUAREDSO=1,NLOOPGROUPS=1)
      LOGICAL GOODAMP(1,1),OLD_GOODAMP(1,1),SAVEDAMP
      INTEGER GOODHEL(2),OLD_GOODHEL(2),SAVEDHEL(2)
      INTEGER I,J,NTRY,NPSPOINTS,NEVAL,EXPECTED
      LOGICAL CHECKPHASE,HELDOUBLECHECKED,BYPASS_CHECK,BYPASS_FILTERS
      LOGICAL OLD_CHECKPHASE,OLD_HELDOUBLECHECKED
      LOGICAL FOUNDHELFILTER,FOUNDLOOPFILTER,EXISTS,SHOULDWRITE
      CHARACTER*32 HelFilterFN,LoopFilterFN
      CHARACTER*2 ARG
      CALL DEFAULTPARAM()
      CALL GET_COMMAND_ARGUMENT(1,ARG)
      READ(ARG,*) LoopPoleMode
      MLReductionLib=0
      MLReductionLib(1)=8
      USELOOPFILTER=.TRUE.
      WriteOutFilters=.TRUE.
      GOODHEL=(/2,-10001/)
      GOODAMP=.FALSE.
      NTRY=CheckCycle-1
      EXPECTED=NTRY
      HELDOUBLECHECKED=.TRUE.
      BYPASS_CHECK=.FALSE.
      FOUNDHELFILTER=.FALSE.
      FOUNDLOOPFILTER=.FALSE.
      HelFilterFN='trained_helicities.dat'
      LoopFilterFN='trained_loops.dat'
      DO NEVAL=1,3
        NPSPOINTS=NEVAL-1
''' + assignment + training + checkphase + '\n' + write_filters + bypass + '''
## if(LoopInduced){
        IF(LoopPoleMode.LE.0.AND.NPSPOINTS.GE.1) EXPECTED=EXPECTED+1
## }else{
        IF(LoopPoleMode.LE.0) EXPECTED=EXPECTED+1
## }
        IF(NTRY.NE.EXPECTED) STOP 51
        SHOULDWRITE=LoopPoleMode.LE.0.AND.NTRY.GT.CheckCycle
        INQUIRE(FILE=HelFilterFN,EXIST=EXISTS)
        IF(EXISTS.NEQV.SHOULDWRITE) STOP 52
        INQUIRE(FILE=LoopFilterFN,EXIST=EXISTS)
        IF(EXISTS.NEQV.SHOULDWRITE) STOP 53
        IF(FOUNDHELFILTER.NEQV.SHOULDWRITE) STOP 54
        IF(FOUNDLOOPFILTER.NEQV.SHOULDWRITE) STOP 55
''' + restore + '''
        IF(ANY(GOODHEL.NE.(/2,-10001/)).OR.ANY(GOODAMP)) STOP 56
        IF(.NOT.HELDOUBLECHECKED) STOP 57
      ENDDO
      IF(LoopPoleMode.LE.0) THEN
        IF(.NOT.SHOULDWRITE) STOP 58
        OPEN(1,FILE=HelFilterFN,STATUS='OLD')
        READ(1,*) SAVEDHEL(1)
        READ(1,*) SAVEDHEL(2)
        CLOSE(1)
        OPEN(1,FILE=LoopFilterFN,STATUS='OLD')
        READ(1,*) SAVEDAMP
        CLOSE(1)
        IF(ANY(SAVEDHEL.NE.GOODHEL).OR.SAVEDAMP) STOP 59
      ENDIF
      WRITE(*,*) 'FILTER TRAINING AND PERSISTENCE PASSED'
      END
''', context={'LoopInduced': loop_induced})
            self.compile('training.f')
            for mode in (-1, 0, 1, 2, 3):
                with self.subTest(loop_induced=loop_induced, mode=mode):
                    for name in ('trained_helicities.dat', 'trained_loops.dat'):
                        path = self.work / name
                        if path.exists():
                            path.unlink()
                    result = self.run_command(str(self.work / 'check'), str(mode))
                    self.assertIn('FILTER TRAINING AND PERSISTENCE PASSED', result.stdout)
