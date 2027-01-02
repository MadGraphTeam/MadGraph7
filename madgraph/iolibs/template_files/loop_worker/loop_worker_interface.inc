      SUBROUTINE LOOP_WORKER_INIT(PARAM_CARD, MASSES)
C     
C     Read the parameters and set up MadLoop (see loop_worker.c)
C     
      IMPLICIT NONE
      include 'nexternal.inc'
      CHARACTER*512 PARAM_CARD
      REAL*8 MASSES(NEXTERNAL)
      CHARACTER(512) PATH
      INTEGER I
      REAL*8 ZERO
      PARAMETER (ZERO=0.0D0)
      include 'coupl.inc'
      REAL*8 PMASS(NEXTERNAL)

      CALL SETPARA(PARAM_CARD)
      include 'pmass.inc'
      DO I=1,NEXTERNAL
        MASSES(I)=PMASS(I)
      ENDDO
      PATH='./MadLoop5_resources/'
      CALL SETMADLOOPPATH(PATH)
## if(LoopInduced) {
C     The poles of a loop-induced process vanish
      CALL %(proc_prefix)sCOLLIER_COMPUTE_UV_POLES(.FALSE.)
      CALL %(proc_prefix)sCOLLIER_COMPUTE_IR_POLES(.FALSE.)
C     The tensor integrals are reused for all helicities of a point
      CALL %(proc_prefix)sSET_AUTOMATIC_CACHE_CLEARING(.FALSE.)
## }
      CALL SET_FORBID_HEL_DOUBLECHECK(.TRUE.)
      CALL %(proc_prefix)sFORCE_STABILITY_CHECK(.TRUE.)
      END

      INTEGER FUNCTION LOOP_WORKER_STATUS(RET_CODE)
C     
C     The status of loop_worker.h from a MadLoop return code
C     
      IMPLICIT NONE
      INTEGER RET_CODE, H
      H = RET_CODE/100
      IF (H.EQ.2) THEN
        LOOP_WORKER_STATUS = 0
      ELSEIF (H.EQ.3) THEN
        LOOP_WORKER_STATUS = 1
      ELSEIF (H.EQ.4) THEN
        LOOP_WORKER_STATUS = 3
      ELSE
        LOOP_WORKER_STATUS = 2
      ENDIF
      END

      SUBROUTINE LOOP_WORKER_POINT(INPUT, HELICITY_MAP, OUTPUT)
C     
C     One point: the rows INPUT and OUTPUT are described in loop_worker.h
C     
      IMPLICIT NONE
      include 'nexternal.inc'
      %(get_nsqso_born)s
      INTEGER NCOMB, NSQUAREDSO, ANS_DIMENSION
      PARAMETER (NCOMB=%(ncomb)d, NSQUAREDSO=%(nSquaredSO)d)
      PARAMETER (ANS_DIMENSION=MAX(NSQSO_BORN,NSQUAREDSO))
      REAL*8 INPUT(4*NEXTERNAL+3), OUTPUT(*)
      INTEGER HELICITY_MAP(NCOMB)
      REAL*8 P(0:3,NEXTERNAL), PTOT(0:3), MU_R2
      REAL*8 ANS(0:3,0:ANS_DIMENSION), PREC_FOUND(0:NSQUAREDSO)
      INTEGER I, J, RET_CODE, STATUS
      INTEGER LOOP_WORKER_STATUS
      EXTERNAL LOOP_WORKER_STATUS
## if(LoopInduced) {
      INTEGER NLOOPDIAGRAMS, NLOOPFLOWS
      PARAMETER (NLOOPDIAGRAMS=%(nloopdiags)d, NLOOPFLOWS=%(nLoopFlows)d)
      REAL*8 TS(NCOMB), T, ACCURACY, ERROR, FAILED, TOTAL
      INTEGER IHEL, OFFSET, HEL_STATUS, GIVEN
      REAL*8 ML_JAMP2(NLOOPFLOWS)
      COMMON/%(proc_prefix)sJAMP2/ML_JAMP2
      REAL*8 ML_AMP2(NLOOPDIAGRAMS)
      COMMON/%(proc_prefix)sAMP2/ML_AMP2
C     A point fails if the helicities without a stable value could change
C     the sum by more than this fraction
      REAL*8 FAILED_THRES
      PARAMETER (FAILED_THRES=1.0D-2)
## }

      DO J=0,3
        PTOT(J)=0.0D0
      ENDDO
      DO I=1,NEXTERNAL
        DO J=0,3
          P(J,I)=INPUT(4*(I-1)+J+1)
          IF (I.LE.NINCOMING) PTOT(J)=PTOT(J)+P(J,I)
        ENDDO
      ENDDO
      MU_R2=INPUT(4*NEXTERNAL+2)**2
      IF (MU_R2.EQ.0.0D0) THEN
        MU_R2=ABS(PTOT(0)**2-PTOT(1)**2-PTOT(2)**2-PTOT(3)**2)
      ENDIF
      CALL UPDATE_AS_PARAM2(MU_R2, INPUT(4*NEXTERNAL+1), 1)

## if(LoopInduced) {
      CALL %(proc_prefix)sCLEAR_CACHES()
      OFFSET=2+NCOMB
      DO I=1,2+NCOMB+NLOOPDIAGRAMS+NLOOPFLOWS
        OUTPUT(I)=0.0D0
      ENDDO
      STATUS=0
      ERROR=0.0D0
      FAILED=0.0D0
      TOTAL=0.0D0
      GIVEN=NINT(INPUT(4*NEXTERNAL+3))
      DO IHEL=1,NCOMB
        TS(IHEL)=0.0D0
        IF (HELICITY_MAP(IHEL).NE.IHEL) CYCLE
        IF (GIVEN.GT.0) THEN
          IF (HELICITY_MAP(GIVEN).NE.IHEL) CYCLE
        ENDIF
        CALL %(proc_prefix)sSLOOPMATRIXHEL_THRES(P,IHEL,ANS,-1.0D0,PREC_FOUND,RET_CODE)
        T=ANS(1,0)
        IF (T.NE.T.OR.ABS(T).GT.HUGE(T)) THEN
          STATUS=3
          CYCLE
        ENDIF
C       Helicities equal to this one
        J=0
        DO I=IHEL,NCOMB
          IF (HELICITY_MAP(I).EQ.IHEL) J=J+1
        ENDDO
        IF (GIVEN.GT.0) J=1
        ACCURACY=PREC_FOUND(0)
        IF (ACCURACY.LT.0.0D0.OR.ACCURACY.NE.ACCURACY) ACCURACY=1.0D0
        HEL_STATUS=LOOP_WORKER_STATUS(RET_CODE)
        IF (HEL_STATUS.EQ.3) THEN
          FAILED=FAILED+J*ABS(T)*MAX(ACCURACY,1.0D-2)
          HEL_STATUS=2
        ENDIF
        STATUS=MAX(STATUS,HEL_STATUS)
        ERROR=ERROR+J*ABS(T)*ACCURACY
        TOTAL=TOTAL+J*ABS(T)
        TS(IHEL)=T
        DO I=1,NLOOPDIAGRAMS
          OUTPUT(OFFSET+I)=OUTPUT(OFFSET+I)+J*ML_AMP2(I)
        ENDDO
        DO I=1,NLOOPFLOWS
          OUTPUT(OFFSET+NLOOPDIAGRAMS+I)=OUTPUT(OFFSET+NLOOPDIAGRAMS+I)+J*ML_JAMP2(I)
        ENDDO
      ENDDO
      DO IHEL=1,NCOMB
        IF (GIVEN.GT.0.AND.IHEL.NE.GIVEN) CYCLE
        IF (HELICITY_MAP(IHEL).GT.0) OUTPUT(2+IHEL)=TS(HELICITY_MAP(IHEL))
      ENDDO
      IF (FAILED.GT.FAILED_THRES*TOTAL) STATUS=3
      OUTPUT(1)=STATUS
      IF (TOTAL.GT.0.0D0) OUTPUT(2)=ERROR/TOTAL
## } else {
      CALL %(proc_prefix)sSLOOPMATRIX_THRES(P,ANS,-1.0D0,PREC_FOUND,RET_CODE)
      STATUS=LOOP_WORKER_STATUS(RET_CODE)
      OUTPUT(2)=PREC_FOUND(0)
      DO I=0,3
        OUTPUT(3+I)=ANS(I,0)
        IF (ANS(I,0).NE.ANS(I,0).OR.ABS(ANS(I,0)).GT.HUGE(MU_R2)) STATUS=3
      ENDDO
      OUTPUT(1)=STATUS
## }
      END
