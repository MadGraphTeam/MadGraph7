C     Real-emission luminosity-weighted |M|^2 for p p > t t~ j, 5 flavours.
C     MG5 standalone (--prefix=int), external order (beam1, beam2, t, t~, j):
C       M0: g g > t t~ g          M1: g q > t t~ q
C       M2: g q~ > t t~ q~        M3: q q~ > t t~ g
C     Each Mi covers q = d u s c b (identical massless QCD MEs). Mirrored
C     initial states use the same ME with the two incoming momenta swapped.
C     RES(0) total, 1 gg, 2 qq~+q~q, 3 qg-type, 4 b-initiated, 5 c-initiated
      SUBROUTINE RC_ME_LUMI(P, F1, F2, RES)
      IMPLICIT NONE
      DOUBLE PRECISION P(0:3,5), F1(-5:5), F2(-5:5), RES(0:5)
      DOUBLE PRECISION PM(0:3,5), GG, QQX, XQQ, GQ, QG, GQX, QXG
      DOUBLE PRECISION TQQ, TQG
      INTEGER I, IQ
      DO I=1,5
        PM(0:3,I)=P(0:3,I)
      ENDDO
      PM(0:3,1)=P(0:3,2)
      PM(0:3,2)=P(0:3,1)
      CALL M0_SMATRIX(P, GG)
      CALL M3_SMATRIX(P, QQX)
      CALL M3_SMATRIX(PM, XQQ)
      CALL M1_SMATRIX(P, GQ)
      CALL M1_SMATRIX(PM, QG)
      CALL M2_SMATRIX(P, GQX)
      CALL M2_SMATRIX(PM, QXG)
      DO I=0,5
        RES(I)=0D0
      ENDDO
      RES(1)=F1(0)*F2(0)*GG
      DO IQ=1,5
        TQQ=F1(IQ)*F2(-IQ)*QQX+F1(-IQ)*F2(IQ)*XQQ
        TQG=F1(0)*F2(IQ)*GQ+F1(IQ)*F2(0)*QG
     $     +F1(0)*F2(-IQ)*GQX+F1(-IQ)*F2(0)*QXG
        RES(2)=RES(2)+TQQ
        RES(3)=RES(3)+TQG
        IF (IQ.EQ.5) RES(4)=TQQ+TQG
        IF (IQ.EQ.4) RES(5)=TQQ+TQG
      ENDDO
      RES(0)=RES(1)+RES(2)+RES(3)
      END
