      PROGRAM PW_FD3_DRIVER
C     Scratch (2 -> n, momenta from input): the dual derivative of a P-wave
C     output with frozen weights (test mode 1) and the values with those
C     weights (test mode 2). Input: Q0(3) PART NREC; NREC = 0 writes the
C     test directions. Then per record: MODE D Q(3) MU and the momenta of
C     the physical legs. D < 0 in mode 1 drops the doubled-line integrals.
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=5)
      INCLUDE 'coupl.inc'
      REAL*8 P(0:3,NEXTERNAL), Q0(3), Q(3), MU, E(3,3)
      REAL*8, ALLOCATABLE :: ANS(:,:), PREC(:)
      INTEGER NDIM, NSO, RET, I, J, K, NREC, MODE, D, PART
      CALL SETPARA('param_card.dat')
      CALL SETONIA('onia_card.dat')
      CALL ML5_0_GET_ANSWER_DIMENSION(NDIM)
      CALL ML5_0_GET_NSQSO_LOOP(NSO)
      ALLOCATE(ANS(0:3,0:NDIM),PREC(0:NSO))
      READ(*,*) Q0(1),Q0(2),Q0(3),PART,NREC
      CALL ML5_0_PW_SET_PART(PART)
      CALL ML5_0_PW_SET_BASE(Q0)
      CALL ML5_0_PW_TEST_DIRS(E)
      IF (NREC.EQ.0) THEN
        DO I=1,3
          WRITE(*,'(A,I2,3ES26.17E3)') 'DIR',I,(E(J,I),J=1,3)
        ENDDO
        STOP
      ENDIF
      DO K=1,NREC
        READ(*,*) MODE,D,Q(1),Q(2),Q(3),MU
        DO I=1,NEXTERNAL
          READ(*,*) (P(J,I),J=0,3)
        ENDDO
        MU_R=MU
        CALL UPDATE_AS_PARAM()
        CALL ML5_0_PW_SET_NODOUBLE(D.LT.0)
        CALL ML5_0_PW_SET_TEST(MODE,MAX(D,0))
        CALL ML5_0_ONIA_SET_RELATIVE_MOMENTUM(Q)
        CALL ML5_0_SLOOPMATRIX_THRES(P,ANS,-1D0,PREC,RET)
        WRITE(*,'(A,3I5,4ES26.17E3)') 'REC',K,MODE,RET,
     &   ANS(0,0),ANS(1,0),ANS(2,0),ANS(3,0)
      ENDDO
      END
