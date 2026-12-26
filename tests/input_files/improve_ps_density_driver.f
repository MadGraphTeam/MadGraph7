      PROGRAM IMPROVE_PS_DENSITY
C     *****************************************************************
C     Feeds IMPROVE_PS_POINT_PRECISION a g g > z z point prepared as the
C     density reweighting does: c.m. point boosted to the lab, written
C     with the 11 significant digits of an LHE file, boosted back to the
C     partonic c.m. by p1+p2, then rotated into the helicity frame of
C     leg 3 (ROTATIONP), where legs 3 and 4 have exactly zero p_T.
C
C     The legs of the density matrix are passed through the common
C     block filled by GET_DENSITY. The momentum conservation residual
C     must not be absorbed by one of them: a ~1e-14 p_T on a leg along
C     z gets a random azimuth in HELAS and twists its spin frame.
C     Without density legs (control), the residual goes to the
C     final-state leg with the largest |p|, i.e. leg 3 or 4.
C     *****************************************************************
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=4)
      INTEGER NCASE
      PARAMETER (NCASE=4)
      DOUBLE PRECISION P(0:3,NEXTERNAL),PR(0:3,NEXTERNAL)
      DOUBLE PRECISION PW(0:3,NEXTERNAL)
      REAL*16 QW(0:3,NEXTERNAL)
      INTEGER I,J,MODE,ICASE,IPHI
      INTEGER NPOS(NCASE),LPOS(2,NCASE)
      LOGICAL KEEP_OFFSHELL(NEXTERNAL)
      DOUBLE PRECISION MZ,EE,PP,TH,PH,SQS,BETA,G,GB,EB,PZB,E,PZ
      DOUBLE PRECISION CT,ST,CP,SP,X,Y,Z
      CHARACTER*40 BUFF
      INTEGER DENS_NPOS, DENS_POS(NEXTERNAL)
      COMMON/__PFX__DENSITY_POS/DENS_NPOS, DENS_POS
      INCLUDE 'MadLoopParams.inc'
      INCLUDE 'mp_coupl.inc'
C     density legs: none (control), {3,4}, {3}, {4}
      DATA NPOS/0,2,1,1/
      DATA LPOS/0,0, 3,4, 3,0, 4,0/

      DO I=1,NEXTERNAL
        KEEP_OFFSHELL(I)=.FALSE.
      ENDDO

      MZ = 9.11880000000000D+01
      MP__MDL_MZ = 9.11880000000000E+01_16
      SQS = 600D0
      EE = SQS/2D0
      PP = SQRT(EE**2-MZ**2)
      TH = 1.2D0

      DO IPHI=1,10
        PH = 0.61D0*IPHI
        BETA = -0.55D0+0.11D0*IPHI
        P(0,1)=EE
        P(1,1)=0D0
        P(2,1)=0D0
        P(3,1)=EE
        P(0,2)=EE
        P(1,2)=0D0
        P(2,2)=0D0
        P(3,2)=-EE
        P(0,3)=EE
        P(1,3)=PP*SIN(TH)*COS(PH)
        P(2,3)=PP*SIN(TH)*SIN(PH)
        P(3,3)=PP*COS(TH)
        P(0,4)=EE
        P(1,4)=-P(1,3)
        P(2,4)=-P(2,3)
        P(3,4)=-P(3,3)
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
          PR(0,I)=P(0,I)
          PR(1,I)=X
          PR(2,I)=Y
          PR(3,I)=Z
          PP=SQRT(X**2+Y**2+Z**2)
          DO J=1,3
            IF (ABS(PR(J,I)).LT.1D-6*PP) PR(J,I)=0D0
          ENDDO
        ENDDO

        DO ICASE=1,NCASE
          DENS_NPOS=NPOS(ICASE)
          DO J=1,DENS_NPOS
            DENS_POS(J)=LPOS(J,ICASE)
          ENDDO
          DO MODE=1,2
            IMPROVEPSPOINT = MODE
C           entry point 1: the double precision wrapper
            DO I=1,NEXTERNAL
              DO J=0,3
                PW(J,I)=PR(J,I)
              ENDDO
            ENDDO
            CALL __PFX__IMPROVE_PS_POINT_PRECISION(KEEP_OFFSHELL,PW)
            DO I=3,4
              WRITE(*,'(A,I3,I2,I2,I2,2E26.16)') 'RESULT DP ',IPHI,
     &         ICASE,MODE,I,PW(1,I),PW(2,I)
            ENDDO
C           entry point 2: the quad routine of the stability rescue
            DO I=1,NEXTERNAL
              DO J=0,3
                QW(J,I)=PR(J,I)
              ENDDO
            ENDDO
            CALL __PFX__MP_IMPROVE_PS_POINT_PRECISION(KEEP_OFFSHELL,QW)
            DO I=3,4
              WRITE(*,'(A,I3,I2,I2,I2,2E26.16)') 'RESULT QP ',IPHI,
     &         ICASE,MODE,I,DBLE(QW(1,I)),DBLE(QW(2,I))
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      DENS_NPOS=0
      END
