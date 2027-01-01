C     Replay program of the ME journal of an mg7 NLO output.
C
C     Written by madgraph/various/me_journal.py into a work copy of a P
C     directory of a --me_exporter=fortran output (the reference), and
C     linked with its real-emission matrix elements (matrix_<n>.f),
C     splitorders_stuff.f, the model and the HELAS library. The same text
C     builds in double precision (the reference's flags) and in quadruple
C     precision (the same flags plus -freal-8-real-16); nothing here may
C     have an explicit kind 8 real, which the promotion would not follow.
C
C     Input, replay_in.txt: a first line "<number of requests> <fresh>
C     <flavours in beta0> <number of blocks>", then g_s at the scale of
C     each block of running parameters (one per line, in the order of
C     REPLAY_BLOCK_SCALES), then one request per line,
C       <sector> <has mu_R> <has ge> <g> <e> <mu_R> <ge> <E,px,py,pz of
C       each leg>
C     every real as the 16 hexadecimal digits of its binary64 bits, the
C     momenta already in the leg order of the reference process; ge is g_s
C     at the extra scale of the running parameters. fresh=1 learns the
C     helicity filter of the real again at every request (a full helicity
C     sum), fresh=0 keeps it while G and ge do not change, as the reference
C     does in a run.
C
C     Output, replay_out.txt: per request "R <index> <n> <nan>", then n
C     lines "<AMP_SPLIT position> <coupling powers> <value>", one per
C     nonzero component of RET_AMP_SPLIT, the value with 37 significant
C     digits (exact for a binary64 result; the quadruple-precision value
C     otherwise). nan=1 when the result is not a number (the threshold of
C     SMATRIX<n>_AMP then drops it from RET_AMP_SPLIT).
C
C     The FKS driver is not linked: the program sets what the real matrix
C     elements read (NFKSPROCESS, G and the couplings of UPDATE_AS_PARAM,
C     GAL(1), MU_R) and stands in for the Born-support routines they use
C     (module MC_BORN_TYPES and MC_CAPTURE_MODEL_STATE). For a model whose
C     parameters running.py evolves, it also stands in for ALPHAS, through
C     which UPDATE_AS_PARAM evolves them (module REPLAY_RUNNING).

      MODULE REPLAY_RUNNING
C     What ALPHAS gives the running parameters: g_s at the scale of each
C     param-card block that sets their values (BLOCK_G0, at BLOCK_SCALE,
C     from the journal), and at the extra scale they are evolved to (GE,
C     from the request). The program sets MUE_OVER_REF to EXTRA_RATIO and
C     MODEL_SCALE to EXTRA_SCALE/EXTRA_RATIO, so that UPDATE_AS_PARAM asks
C     for the extra scale at EXTRA_SCALE, a scale that no block has. The
C     model's C_RUNNING_<k> read g_s at the scale of their block once, at
C     their first call, which must therefore see BLOCK_G0: a request for
C     which the model set no extra scale (ge = 0 in the journal) keeps the
C     param-card values another way (REPLAY_RUNNING_CARD).
      IMPLICIT NONE
      DOUBLE PRECISION EXTRA_SCALE, EXTRA_RATIO
      PARAMETER (EXTRA_SCALE=2D12, EXTRA_RATIO=2D0)
      INTEGER, SAVE :: NBLOCK = 0
      DOUBLE PRECISION, ALLOCATABLE, SAVE :: BLOCK_SCALE(:), BLOCK_G0(:)
      DOUBLE PRECISION, SAVE :: GE = 0D0
      END MODULE REPLAY_RUNNING

      MODULE MC_BORN_TYPES
C     The part of the Born-support types that the helicity filter of a
C     real matrix element uses, in promotable kinds.
      IMPLICIT NONE
      TYPE BORNMODELSTATE
        DOUBLE PRECISION, ALLOCATABLE :: REAL_VALUES(:)
        DOUBLE COMPLEX, ALLOCATABLE :: COMPLEX_VALUES(:)
        INTEGER*8 :: CONFIGURATION_EPOCH = 0
      END TYPE
C     Raised by the replay for a fresh helicity filter.
      INTEGER*8, SAVE :: REPLAY_EPOCH = 1
      CONTAINS
      LOGICAL FUNCTION BORN_HELICITY_STATE_EQUAL(A, B, MODEL_CHANGED)
      TYPE(BORNMODELSTATE), INTENT(IN) :: A, B
      LOGICAL, INTENT(IN), OPTIONAL :: MODEL_CHANGED
      IF (PRESENT(MODEL_CHANGED)) THEN
        BORN_HELICITY_STATE_EQUAL = .NOT.MODEL_CHANGED
        RETURN
      ENDIF
      BORN_HELICITY_STATE_EQUAL = .FALSE.
      IF (A%CONFIGURATION_EPOCH.NE.B%CONFIGURATION_EPOCH) RETURN
      IF (.NOT.ALLOCATED(A%REAL_VALUES)) RETURN
      IF (.NOT.ALLOCATED(B%REAL_VALUES)) RETURN
      IF (.NOT.ALLOCATED(A%COMPLEX_VALUES)) RETURN
      IF (.NOT.ALLOCATED(B%COMPLEX_VALUES)) RETURN
      IF (SIZE(A%REAL_VALUES).NE.SIZE(B%REAL_VALUES)) RETURN
      IF (SIZE(A%COMPLEX_VALUES).NE.SIZE(B%COMPLEX_VALUES)) RETURN
      BORN_HELICITY_STATE_EQUAL =
     $  ALL(A%REAL_VALUES.EQ.B%REAL_VALUES) .AND.
     $  ALL(A%COMPLEX_VALUES.EQ.B%COMPLEX_VALUES)
      END FUNCTION
      END MODULE MC_BORN_TYPES


      SUBROUTINE MC_CAPTURE_MODEL_STATE(STATE)
C     The model state that keys the helicity filter: G, and GE, which sets
C     the running parameters, as in the reference, whose card does not
C     change during a replay.
      USE MC_BORN_TYPES
      USE REPLAY_RUNNING, ONLY: GE
      IMPLICIT NONE
      INCLUDE 'coupl.inc'
      TYPE(BORNMODELSTATE) STATE
      IF (.NOT.ALLOCATED(STATE%REAL_VALUES))
     $  ALLOCATE(STATE%REAL_VALUES(2))
      IF (.NOT.ALLOCATED(STATE%COMPLEX_VALUES))
     $  ALLOCATE(STATE%COMPLEX_VALUES(1))
      STATE%REAL_VALUES(1) = G
      STATE%REAL_VALUES(2) = GE
      STATE%COMPLEX_VALUES(1) = GAL(1)
      STATE%CONFIGURATION_EPOCH = REPLAY_EPOCH
      END


      DOUBLE PRECISION FUNCTION HEX_TO_REAL(HEX)
C     The binary64 number of 16 hexadecimal digits, exactly, in the
C     working precision (no TRANSFER: it would read half a quadruple).
      IMPLICIT NONE
      CHARACTER*16 HEX
      INTEGER*8 HIGH, LOW, MANTISSA
      INTEGER EXPONENT
      LOGICAL NEGATIVE
      READ(HEX(1:8),'(Z8)') HIGH
      READ(HEX(9:16),'(Z8)') LOW
      NEGATIVE = HIGH.GE.2147483648_8
      IF (NEGATIVE) HIGH = HIGH-2147483648_8
      EXPONENT = INT(HIGH/1048576_8)
      MANTISSA = MOD(HIGH,1048576_8)*4294967296_8+LOW
      IF (EXPONENT.EQ.2047) THEN
        WRITE(*,*) 'ME journal replay: not a finite number ', HEX
        STOP 1
      ELSEIF (EXPONENT.EQ.0) THEN
        HEX_TO_REAL = SCALE(REAL(MANTISSA,KIND(1D0)),-1074)
      ELSE
        HEX_TO_REAL = SCALE(REAL(MANTISSA+4503599627370496_8,
     $    KIND(1D0)),EXPONENT-1075)
      ENDIF
      IF (NEGATIVE) HEX_TO_REAL = -HEX_TO_REAL
      END


      DOUBLE PRECISION FUNCTION ALPHAS(Q)
C     alpha_s as the running parameters read it: from GE at the extra
C     scale, from BLOCK_G0 at the scale of a block. A journal without
C     running constants has no real that uses running parameters: GE (the
C     G of the request) then serves every scale.
      USE REPLAY_RUNNING
      IMPLICIT NONE
      DOUBLE PRECISION Q, PI
      PARAMETER (PI=3.141592653589793D0)
      INTEGER I
      ALPHAS = GE**2/(4D0*PI)
      IF (Q.EQ.EXTRA_SCALE .OR. NBLOCK.EQ.0) RETURN
      DO I = 1, NBLOCK
        IF (Q.EQ.BLOCK_SCALE(I)) THEN
          ALPHAS = BLOCK_G0(I)**2/(4D0*PI)
          RETURN
        ENDIF
      ENDDO
      WRITE(*,*) 'ME journal replay: alpha_s asked at an unknown scale ',
     $  Q
      STOP 1
      END


      SUBROUTINE REPLAY_BLOCK_SCALES()
C     The scale of each block of running parameters, as the model reads
C     it from the param card.
      USE REPLAY_RUNNING, ONLY: BLOCK_SCALE
      IMPLICIT NONE
      INCLUDE 'input.inc'
{{BLOCK_SCALES}}
      END


      SUBROUTINE REPLAY_RUNNING_CARD(SAVE_VALUES)
C     Saves (SAVE_VALUES) the param-card values of the parameters that
C     the model's C_RUNNING_<k> evolve, or restores them.
      IMPLICIT NONE
      LOGICAL SAVE_VALUES
      INCLUDE 'input.inc'
      INCLUDE 'coupl.inc'
{{RUNNING_CARD}}
      END


      SUBROUTINE REPLAY_EXTRA_SCALE_FIXED(FIXED)
C     FIXED: UPDATE_AS_PARAM evolves the running parameters to EXTRA_SCALE
C     at its first call, and leaves them as they are at the others. Not
C     FIXED: it evolves them to MUE_OVER_REF*MODEL_SCALE at every call.
      USE REPLAY_RUNNING, ONLY: EXTRA_SCALE
      IMPLICIT NONE
      LOGICAL FIXED
      INCLUDE 'run.inc'
      INCLUDE 'cuts.inc'
      FIXED_EXTRA_SCALE = FIXED
      MUE_REF_FIXED = EXTRA_SCALE
      END


      SUBROUTINE REPLAY_SET_RUNNING(NFLAV)
C     The run settings that the running parameters read: NFLAV flavours in
C     beta0, and the extra scale from MUE_OVER_REF*MODEL_SCALE (MODEL_SCALE
C     is set per request), never from a fixed extra scale.
      USE REPLAY_RUNNING, ONLY: EXTRA_RATIO
      IMPLICIT NONE
      INTEGER NFLAV
      INCLUDE 'run.inc'
      INCLUDE 'cuts.inc'
      MAXJETFLAVOR = NFLAV
      FIXED_EXTRA_SCALE = .FALSE.
      MUE_OVER_REF = EXTRA_RATIO
      END


      PROGRAM ME_JOURNAL_REPLAY
      USE MC_BORN_TYPES, ONLY: REPLAY_EPOCH
      USE REPLAY_RUNNING, ONLY: NBLOCK, BLOCK_SCALE, BLOCK_G0, GE,
     $  EXTRA_SCALE, EXTRA_RATIO
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'coupl.inc'
      INCLUDE 'orders.inc'
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      DOUBLE PRECISION MODEL_SCALE
      COMMON /MODEL_SCALE/MODEL_SCALE
      DOUBLE PRECISION P(0:3,NEXTERNAL), RET(AMP_SPLIT_SIZE), ANS
      DOUBLE PRECISION GIN, EIN, MURIN, GEIN
      CHARACTER*16 HEXV(4+4*NEXTERNAL)
      INTEGER NREQ, IREQ, SECTOR, HASMUR, HASGE, FRESH, NFLAV, I, J, MU,
     $  POS, NNZ, NAN
      INTEGER ORD(NSPLITORDERS)
      LOGICAL AT_CARD
      DOUBLE PRECISION HEX_TO_REAL
      EXTERNAL HEX_TO_REAL

      CALL SETPARA('param_card.dat')
      OPEN(UNIT=31,FILE='replay_in.txt',STATUS='OLD',ACTION='READ')
      OPEN(UNIT=32,FILE='replay_out.txt',STATUS='REPLACE',
     $  ACTION='WRITE')
      READ(31,*) NREQ, FRESH, NFLAV, NBLOCK
      ALLOCATE(BLOCK_SCALE(NBLOCK), BLOCK_G0(NBLOCK))
      DO I = 1, NBLOCK
        READ(31,'(A16)') HEXV(1)
        BLOCK_G0(I) = HEX_TO_REAL(HEXV(1))
      ENDDO
      CALL REPLAY_BLOCK_SCALES()
      IF (NBLOCK.GT.0) THEN
        CALL REPLAY_SET_RUNNING(NFLAV)
C       The first call of UPDATE_AS_PARAM with a fixed extra scale is the
C       only one that evolves at a fixed extra scale: made here, with the
C       card values restored after it, it leaves the others, for the
C       requests without an extra scale, evolving nothing. It is also the
C       first call of the C_RUNNING_<k>, which read the param-card values
C       and BLOCK_G0 then.
        CALL REPLAY_RUNNING_CARD(.TRUE.)
        G = BLOCK_G0(1)
        GE = BLOCK_G0(1)
        MODEL_SCALE = EXTRA_SCALE/EXTRA_RATIO
        CALL REPLAY_EXTRA_SCALE_FIXED(.TRUE.)
        CALL UPDATE_AS_PARAM()
        CALL REPLAY_RUNNING_CARD(.FALSE.)
      ENDIF
      DO IREQ = 1, NREQ
        READ(31,'(I8,1X,I1,1X,I1,999(1X,A16))') SECTOR, HASMUR, HASGE,
     $    (HEXV(I),I=1,4+4*NEXTERNAL)
        GIN = HEX_TO_REAL(HEXV(1))
        EIN = HEX_TO_REAL(HEXV(2))
        MURIN = HEX_TO_REAL(HEXV(3))
        GEIN = HEX_TO_REAL(HEXV(4))
        DO I = 1, NEXTERNAL
          DO MU = 0, 3
            P(MU,I) = HEX_TO_REAL(HEXV(4+4*(I-1)+MU+1))
          ENDDO
        ENDDO
        G = GIN
C       HASGE: 0 no ge in the journal, 1 ge, 2 ge = 0 (no extra scale)
        GE = GIN
        IF (HASGE.EQ.1) GE = GEIN
        AT_CARD = HASGE.EQ.2
        IF (HASMUR.EQ.1) THEN
          MU_R = MURIN
          MODEL_SCALE = MURIN
        ENDIF
        IF (NBLOCK.GT.0) THEN
          MODEL_SCALE = EXTRA_SCALE/EXTRA_RATIO
C         Without an extra scale: the param-card values, which
C         UPDATE_AS_PARAM then leaves as they are
          IF (AT_CARD) CALL REPLAY_RUNNING_CARD(.FALSE.)
          CALL REPLAY_EXTRA_SCALE_FIXED(AT_CARD)
        ENDIF
        CALL UPDATE_AS_PARAM()
        GAL(1) = DCMPLX(EIN,0D0)
        IF (FRESH.EQ.1) REPLAY_EPOCH = REPLAY_EPOCH+1
        NFKSPROCESS = SECTOR
        RET(:) = 0D0
        SELECT CASE (SECTOR)
{{DISPATCH}}
        CASE DEFAULT
          WRITE(*,*) 'ME journal replay: no real for sector ', SECTOR
          STOP 1
        END SELECT
        NNZ = 0
        NAN = 0
        DO POS = 1, AMP_SPLIT_SIZE
          IF (RET(POS).NE.0D0) NNZ = NNZ+1
          IF (RET(POS).NE.RET(POS)) NAN = 1
        ENDDO
        IF (ANS.NE.ANS) NAN = 1
        WRITE(32,'(A,I0,1X,I0,1X,I0)') 'R ', IREQ, NNZ, NAN
        DO POS = 1, AMP_SPLIT_SIZE
          IF (RET(POS).NE.0D0) THEN
            CALL AMP_SPLIT_POS_TO_ORDERS(POS, ORD)
            WRITE(32,'(I0,999(1X,I0))',ADVANCE='NO') POS,
     $        (ORD(J),J=1,NSPLITORDERS)
            WRITE(32,'(1X,ES52.36E4)') RET(POS)
          ENDIF
        ENDDO
      ENDDO
      CLOSE(31)
      CLOSE(32)
      END
