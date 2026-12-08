      PROGRAM IMPROVE_PS_DENSITY_TTG
C     *****************************************************************
C     Feeds IMPROVE_PS_POINT_PRECISION a g g > t t~ g point prepared as
C     the density reweighting of t t~ does: c.m. point boosted to the
C     lab, written with the 11 significant digits of an LHE file,
C     boosted back to the partonic c.m. by p1+p2, boosted to the t t~
C     rest frame by p3+p4, then rotated into the helicity frame of the
C     top (ROTATIONP), where legs 3 and 4 have exactly zero p_T.
C
C     In that frame the beams have a p_T, so the V.H. method (tried
C     first for ImprovePSPoint=2) always fails and PSMC takes over: in
C     density mode this fallback must stay silent, and PSMC must not
C     rebuild the three-momentum of a density leg.
C
C     The density cases run first and the control (no density legs)
C     last, after the line CONTROL: the warnings are capped at 20 by
C     a saved counter, which the control would otherwise exhaust. In
C     the control the residual goes to the final-state leg with the
C     largest |p|, a top for this kinematics, and the fallback logs.
C     *****************************************************************
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=5)
      INTEGER NCASE,NPT
      PARAMETER (NCASE=4,NPT=10)
      DOUBLE PRECISION P(0:3,NEXTERNAL),PR(0:3,NEXTERNAL,NPT)
      DOUBLE PRECISION PW(0:3,NEXTERNAL),Q(0:3),PB(0:3)
      REAL*16 QW(0:3,NEXTERNAL)
      INTEGER I,J,MODE,ICASE,KCASE,IPT,ORDER(NCASE)
      INTEGER NPOS(NCASE),LPOS(2,NCASE)
      LOGICAL KEEP_OFFSHELL(NEXTERNAL)
      DOUBLE PRECISION MT,SQS,E5,ETT,MTT,PT,TH,PH,TH5,PH5,BETA,G,GB
      DOUBLE PRECISION EB,PZB,E,PZ,PP,CT,ST,CP,SP,X,Y,Z
      CHARACTER*40 BUFF
      INTEGER DENS_NPOS, DENS_POS(NEXTERNAL)
      COMMON/__PFX__DENSITY_POS/DENS_NPOS, DENS_POS
      INCLUDE 'MadLoopParams.inc'
      INCLUDE 'mp_coupl.inc'
C     density legs: none (control), {3,4}, {3}, {4}
      DATA NPOS/0,2,1,1/
      DATA LPOS/0,0, 3,4, 3,0, 4,0/
C     control last
      DATA ORDER/2,3,4,1/

      DO I=1,NEXTERNAL
        KEEP_OFFSHELL(I)=.FALSE.
      ENDDO

      MT = 1.73000000000000D+02
      MP__MDL_MT = 1.73000000000000E+02_16
      SQS = 1000D0
      E5 = 120D0
      ETT = SQS-E5
      MTT = SQRT(ETT**2-E5**2)
      PT = SQRT(MTT**2/4D0-MT**2)

      DO IPT=1,NPT
        TH = 0.3D0*IPT
        PH = 0.61D0*IPT
        TH5 = 0.27D0*IPT
        PH5 = 2.1D0+0.43D0*IPT
        BETA = -0.55D0+0.11D0*IPT
C       partonic c.m.: beams, gluon, and t t~ recoiling against it
        P(0,1)=SQS/2D0
        P(1,1)=0D0
        P(2,1)=0D0
        P(3,1)=SQS/2D0
        P(0,2)=SQS/2D0
        P(1,2)=0D0
        P(2,2)=0D0
        P(3,2)=-SQS/2D0
        P(0,5)=E5
        P(1,5)=E5*SIN(TH5)*COS(PH5)
        P(2,5)=E5*SIN(TH5)*SIN(PH5)
        P(3,5)=E5*COS(TH5)
        P(0,3)=MTT/2D0
        P(1,3)=PT*SIN(TH)*COS(PH)
        P(2,3)=PT*SIN(TH)*SIN(PH)
        P(3,3)=PT*COS(TH)
        P(0,4)=MTT/2D0
        DO J=1,3
          P(J,4)=-P(J,3)
        ENDDO
        Q(0)=ETT
        DO J=1,3
          Q(J)=-P(J,5)
        ENDDO
        CALL BOOST_FROM_REST(Q,P(0,3))
        CALL BOOST_FROM_REST(Q,P(0,4))
C       to the lab, with LHE precision
        G=1D0/SQRT(1D0-BETA**2)
        DO I=1,NEXTERNAL
          E=G*(P(0,I)+BETA*P(3,I))
          PZ=G*(P(3,I)+BETA*P(0,I))
          P(0,I)=E
          P(3,I)=PZ
          DO J=0,3
            WRITE(BUFF,'(E18.10)') P(J,I)
            READ(BUFF,*) P(J,I)
          ENDDO
        ENDDO
C       back to the partonic c.m. (lhe_parser zboost by p1+p2)
        EB=P(0,1)+P(0,2)
        PZB=P(3,1)+P(3,2)
        G=EB/SQRT(EB**2-PZB**2)
        GB=PZB/SQRT(EB**2-PZB**2)
        DO I=1,NEXTERNAL
          E=G*P(0,I)-GB*P(3,I)
          PZ=G*P(3,I)-GB*P(0,I)
          P(0,I)=E
          P(3,I)=PZ
        ENDDO
C       to the t t~ rest frame (boost by p3+p4)
        DO J=0,3
          Q(J)=P(J,3)+P(J,4)
        ENDDO
        DO I=1,NEXTERNAL
          DO J=0,3
            PB(J)=P(J,I)
          ENDDO
          CALL BOOST_TO_REST(Q,PB)
          DO J=0,3
            P(J,I)=PB(J)
          ENDDO
        ENDDO
C       helicity frame of leg 3 (ROTATIONP): leg 3 along +z, and the
C       components below 1e-6 |p| set to zero
        PP=SQRT(P(1,3)**2+P(2,3)**2+P(3,3)**2)
        CT=P(3,3)/PP
        ST=SQRT(P(1,3)**2+P(2,3)**2)/PP
        CP=P(1,3)/SQRT(P(1,3)**2+P(2,3)**2)
        SP=P(2,3)/SQRT(P(1,3)**2+P(2,3)**2)
        DO I=1,NEXTERNAL
          X=-SP*P(1,I)+CP*P(2,I)
          Y=-CP*CT*P(1,I)-SP*CT*P(2,I)+ST*P(3,I)
          Z=CP*ST*P(1,I)+SP*ST*P(2,I)+CT*P(3,I)
          PR(0,I,IPT)=P(0,I)
          PR(1,I,IPT)=X
          PR(2,I,IPT)=Y
          PR(3,I,IPT)=Z
          PP=SQRT(X**2+Y**2+Z**2)
          DO J=1,3
            IF (ABS(PR(J,I,IPT)).LT.1D-6*PP) PR(J,I,IPT)=0D0
          ENDDO
        ENDDO
C       the frame must be the one described above
        DO I=3,4
          IF (PR(1,I,IPT).NE.0D0.OR.PR(2,I,IPT).NE.0D0) THEN
            WRITE(*,*) 'BADFRAME ',IPT,I
          ENDIF
        ENDDO
      ENDDO

      DO KCASE=1,NCASE
        ICASE=ORDER(KCASE)
        IF (ICASE.EQ.1) WRITE(*,'(A)') 'CONTROL'
        DENS_NPOS=NPOS(ICASE)
        DO J=1,DENS_NPOS
          DENS_POS(J)=LPOS(J,ICASE)
        ENDDO
        DO IPT=1,NPT
          DO MODE=1,2
            IMPROVEPSPOINT = MODE
C           entry point 1: the double precision wrapper
            DO I=1,NEXTERNAL
              DO J=0,3
                PW(J,I)=PR(J,I,IPT)
              ENDDO
            ENDDO
            CALL __PFX__IMPROVE_PS_POINT_PRECISION(KEEP_OFFSHELL,PW)
            DO I=3,4
              WRITE(*,'(A,I3,I2,I2,I2,2E26.16)') 'RESULT DP ',IPT,
     &         ICASE,MODE,I,PW(1,I),PW(2,I)
            ENDDO
C           entry point 2: the quad routine of the stability rescue
            DO I=1,NEXTERNAL
              DO J=0,3
                QW(J,I)=PR(J,I,IPT)
              ENDDO
            ENDDO
            CALL __PFX__MP_IMPROVE_PS_POINT_PRECISION(KEEP_OFFSHELL,QW)
            DO I=3,4
              WRITE(*,'(A,I3,I2,I2,I2,2E26.16)') 'RESULT QP ',IPT,
     &         ICASE,MODE,I,DBLE(QW(1,I)),DBLE(QW(2,I))
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      DENS_NPOS=0
      END


      SUBROUTINE BOOST_TO_REST(Q,P)
C     P (in place) into the rest frame of Q
      IMPLICIT NONE
      DOUBLE PRECISION Q(0:3),P(0:3),M,QP,E
      INTEGER J
      M=SQRT(Q(0)**2-Q(1)**2-Q(2)**2-Q(3)**2)
      QP=Q(1)*P(1)+Q(2)*P(2)+Q(3)*P(3)
      E=(Q(0)*P(0)-QP)/M
      DO J=1,3
        P(J)=P(J)+Q(J)*(QP/(M*(Q(0)+M))-P(0)/M)
      ENDDO
      P(0)=E
      END


      SUBROUTINE BOOST_FROM_REST(Q,P)
C     P (in place) from the rest frame of Q to the frame where Q is
C     given
      IMPLICIT NONE
      DOUBLE PRECISION Q(0:3),P(0:3),M,QP,E
      INTEGER J
      M=SQRT(Q(0)**2-Q(1)**2-Q(2)**2-Q(3)**2)
      QP=Q(1)*P(1)+Q(2)*P(2)+Q(3)*P(3)
      E=(Q(0)*P(0)+QP)/M
      DO J=1,3
        P(J)=P(J)+Q(J)*(QP/(M*(Q(0)+M))+P(0)/M)
      ENDDO
      P(0)=E
      END
