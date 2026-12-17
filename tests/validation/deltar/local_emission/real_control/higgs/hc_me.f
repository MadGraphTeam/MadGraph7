C     Real-emission luminosity-weighted |M|^2 for the heavy-top Higgs EFT
C     p p > x0 j / t QNP=1 (HC_NLO_X0_UFO-heft), 5 massless flavours.
C     MG5 v3.7.0 standalone (--prefix=int), external order (b1, b2, x0, j):
C       M0: g g > x0 g      M1: g q > x0 q
C       M2: g q~ > x0 q~    M3: q q~ > x0 g
C     Each Mi covers q = d u s c b (identical massless MEs). Mirrored
C     initial states use the same ME with the incoming momenta swapped.
C     RES(0) total, 1 gg, 2 qq~+q~q, 3 qg-type (all four orderings),
C     4 b-initiated, 5 c-initiated.
C     NB: MG7's aMC@NLO export of p p > x0 [QCD] has NO q q~ > x0 g real
C     (no Born to attach it to); RES(1)+RES(3) is MG7's real channel set.
      SUBROUTINE HC_ME_INIT(CARD, ALPHA)
      IMPLICIT NONE
      CHARACTER*(*) CARD
      DOUBLE PRECISION ALPHA, PI
      PARAMETER (PI=3.141592653589793D0)
      INCLUDE 'coupl.inc'
      INCLUDE 'input.inc'
      CALL SETPARA(CARD)
      G = 2D0*DSQRT(ALPHA*PI)
      CALL UPDATE_AS_PARAM()
      WRITE(*,'(A,4ES18.10)') ' HC model MX0 vev cosa kHgg:',
     $ MDL_MX0, MDL_VEV, MDL_COSA, MDL_KHGG
      WRITE(*,'(A,4ES18.10)') ' HC model sina kAgg gHgg G^2/4pi:',
     $ MDL_SINA, MDL_KAGG, MDL_GHGG, G**2/(4D0*PI)
      END

      SUBROUTINE HC_ME_PARAMS(PAR)
C     PAR: 1 MX0, 2 vev, 3 cosa, 4 kHgg, 5 sina, 6 kAgg, 7 gHgg, 8 alpha_s
      IMPLICIT NONE
      DOUBLE PRECISION PAR(8), PI
      PARAMETER (PI=3.141592653589793D0)
      INCLUDE 'coupl.inc'
      INCLUDE 'input.inc'
      PAR(1)=MDL_MX0
      PAR(2)=MDL_VEV
      PAR(3)=MDL_COSA
      PAR(4)=MDL_KHGG
      PAR(5)=MDL_SINA
      PAR(6)=MDL_KAGG
      PAR(7)=MDL_GHGG
      PAR(8)=G**2/(4D0*PI)
      END

      SUBROUTINE HC_ME_RAW(P, ME)
C     Raw MG5 MEs (averaged, summed over final spins/colours):
C     ME(1) gg>x0g, ME(2) gq>x0q, ME(3) qg>x0q (mirror of 2),
C     ME(4) gq~>x0q~, ME(5) q~g (mirror), ME(6) qq~>x0g, ME(7) q~q (mirror)
      IMPLICIT NONE
      DOUBLE PRECISION P(0:3,4), ME(7), PM(0:3,4)
      INTEGER I
      DO I=1,4
        PM(0:3,I)=P(0:3,I)
      ENDDO
      PM(0:3,1)=P(0:3,2)
      PM(0:3,2)=P(0:3,1)
      CALL M0_SMATRIX(P, ME(1))
      CALL M1_SMATRIX(P, ME(2))
      CALL M1_SMATRIX(PM, ME(3))
      CALL M2_SMATRIX(P, ME(4))
      CALL M2_SMATRIX(PM, ME(5))
      CALL M3_SMATRIX(P, ME(6))
      CALL M3_SMATRIX(PM, ME(7))
      END

      SUBROUTINE HC_ME_LUMI(P, F1, F2, RES)
      IMPLICIT NONE
      DOUBLE PRECISION P(0:3,4), F1(-5:5), F2(-5:5), RES(0:5)
      DOUBLE PRECISION ME(7), TQQ, TQG
      INTEGER I, IQ
      CALL HC_ME_RAW(P, ME)
      DO I=0,5
        RES(I)=0D0
      ENDDO
      RES(1)=F1(0)*F2(0)*ME(1)
      DO IQ=1,5
        TQQ=F1(IQ)*F2(-IQ)*ME(6)+F1(-IQ)*F2(IQ)*ME(7)
        TQG=F1(0)*F2(IQ)*ME(2)+F1(IQ)*F2(0)*ME(3)
     $     +F1(0)*F2(-IQ)*ME(4)+F1(-IQ)*F2(0)*ME(5)
        RES(2)=RES(2)+TQQ
        RES(3)=RES(3)+TQG
        IF (IQ.EQ.5) RES(4)=TQQ+TQG
        IF (IQ.EQ.4) RES(5)=TQQ+TQG
      ENDDO
      RES(0)=RES(1)+RES(2)+RES(3)
      END
