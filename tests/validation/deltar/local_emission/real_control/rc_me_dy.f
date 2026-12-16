C     Real-emission luminosity-weighted |M|^2 for p p > e+ e- j, 5 flavours.
C     MG5 standalone (--prefix=int), external order (beam1, beam2, e+, e-, j):
C       M0: g U > e+ e- U   (U = u c)      M1: g D > e+ e- D  (D = d s b)
C       M2: g U~ > e+ e- U~                M3: g D~ > e+ e- D~
C       M4: U U~ > e+ e- g                 M5: D D~ > e+ e- g
C     Mirrored initial states use the same ME with swapped incoming momenta.
C     RES(0) total, 1 gg (zero), 2 qq~+q~q, 3 qg-type, 4 b-, 5 c-initiated
      SUBROUTINE RC_ME_LUMI(P, F1, F2, RES)
      IMPLICIT NONE
      DOUBLE PRECISION P(0:3,5), F1(-5:5), F2(-5:5), RES(0:5)
      DOUBLE PRECISION PM(0:3,5), GQ(2), QG(2), GQX(2), QXG(2)
      DOUBLE PRECISION QQX(2), XQQ(2), TQQ, TQG
      INTEGER I, IQ, K
      DO I=1,5
        PM(0:3,I)=P(0:3,I)
      ENDDO
      PM(0:3,1)=P(0:3,2)
      PM(0:3,2)=P(0:3,1)
C     index 1 = up type, 2 = down type
      CALL M0_SMATRIX(P, GQ(1))
      CALL M0_SMATRIX(PM, QG(1))
      CALL M1_SMATRIX(P, GQ(2))
      CALL M1_SMATRIX(PM, QG(2))
      CALL M2_SMATRIX(P, GQX(1))
      CALL M2_SMATRIX(PM, QXG(1))
      CALL M3_SMATRIX(P, GQX(2))
      CALL M3_SMATRIX(PM, QXG(2))
      CALL M4_SMATRIX(P, QQX(1))
      CALL M4_SMATRIX(PM, XQQ(1))
      CALL M5_SMATRIX(P, QQX(2))
      CALL M5_SMATRIX(PM, XQQ(2))
      DO I=0,5
        RES(I)=0D0
      ENDDO
      DO IQ=1,5
        K=2
        IF (IQ.EQ.2.OR.IQ.EQ.4) K=1
        TQQ=F1(IQ)*F2(-IQ)*QQX(K)+F1(-IQ)*F2(IQ)*XQQ(K)
        TQG=F1(0)*F2(IQ)*GQ(K)+F1(IQ)*F2(0)*QG(K)
     $     +F1(0)*F2(-IQ)*GQX(K)+F1(-IQ)*F2(0)*QXG(K)
        RES(2)=RES(2)+TQQ
        RES(3)=RES(3)+TQG
        IF (IQ.EQ.5) RES(4)=TQQ+TQG
        IF (IQ.EQ.4) RES(5)=TQQ+TQG
      ENDDO
      RES(0)=RES(1)+RES(2)+RES(3)
      END
