      SUBROUTINE FULL_FLAVOR_ORDER(IFLAV_MS, FLAV_IDX, LEGOF)
C     Where the matrix element has the flavors number IFLAV_MS of
C     MadSpin (flavor_ms.inc): its column FLAV_IDX (0: none), and the
C     leg of MadSpin LEGOF(J) that goes in its slot J.
C
C     MadSpin lists all the flavors of the decays and the matrix
C     element one order of those that differ by an exchange of legs:
C     (d d~)(u u~) and not (u u~)(d d~) for z z, z > q q~. The momenta
C     have to be exchanged with the flavors (FLAVOR_ORDER_REPAIR).
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INTEGER IFLAV_MS, FLAV_IDX, LEGOF(NEXTERNAL)
      INTEGER FLAVOR(NEXTERNAL)
      DOUBLE PRECISION P(0:3,NEXTERNAL), PFIX(0:3,NEXTERNAL)
%(leg_exchanges)s
      INTEGER GET_FLAVOR_INDEX
      EXTERNAL GET_FLAVOR_INDEX, GET_FLAVOR

      P(:,:) = 0D0
      CALL GET_FLAVOR_MS_FULL(IFLAV_MS, FLAVOR)
      CALL FLAVOR_ORDER_REPAIR(GET_FLAVOR_INDEX, GET_FLAVOR,
     &   NEXTERNAL, %(nflav)d, FLAVOR, LEGCLS, %(nblk)d, BLOCKS, P,
     &   PFIX, LEGOF)
      FLAV_IDX = GET_FLAVOR_INDEX(FLAVOR)
      RETURN
      END


      SUBROUTINE SMATRIX_FULL(P, FLAV_IDX, LEGOF, ANS)
C     SMATRIX for momenta in the order of MadSpin, FLAV_IDX and LEGOF
C     being those of FULL_FLAVOR_ORDER. The polarization of a beam
C     stays with its momentum.
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      DOUBLE PRECISION P(0:3,NEXTERNAL), ANS
      INTEGER FLAV_IDX, LEGOF(NEXTERNAL)
      DOUBLE PRECISION PFIX(0:3,NEXTERNAL), POL(2)
      INTEGER J
      DOUBLE PRECISION BEAMPOL(2)
      COMMON /TO_BEAMPOL/ BEAMPOL

      DO J = 1, NEXTERNAL
        PFIX(:,J) = P(:,LEGOF(J))
      ENDDO
      POL(:) = BEAMPOL(:)
      DO J = 1, MIN(NINCOMING, 2)
        BEAMPOL(J) = POL(LEGOF(J))
      ENDDO
      CALL SMATRIX(PFIX, FLAV_IDX, ANS)
      BEAMPOL(:) = POL(:)
      RETURN
      END

