C     Shared by the jet glue (copy of ../rc_me_common.f): model initialisation with a fixed
C     alpha_s, and a printout of the parameters actually in use.
      SUBROUTINE RC_ME_INIT(CARD, ALPHA)
      IMPLICIT NONE
      CHARACTER*(*) CARD
      DOUBLE PRECISION ALPHA, PI
      PARAMETER (PI=3.141592653589793D0)
      INCLUDE 'coupl.inc'
      CALL SETPARA(CARD)
      G = 2D0*DSQRT(ALPHA*PI)
      CALL UPDATE_AS_PARAM()
      WRITE(*,'(A,6ES16.8)') ' JR model MT WT MZ WZ MW G^2/4pi:',
     $ MDL_MT, MDL_WT, MDL_MZ, MDL_WZ, MDL_MW, G**2/(4D0*PI)
      END
