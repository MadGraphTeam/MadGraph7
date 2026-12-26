      SUBROUTINE FLAVOR_OTHER_ORDER(GETIDX, GETFLV, NEXT, NFLAV,
     &   FLAVOR, LEGCLS, NBLK, BLOCKS, ORDER, P, PFIX, LEGOF, FOUND)
C     FLAVOR_ORDER_REPAIR for a matrix element whose legs are in another
C     order than the ones of the caller: slot J has the leg ORDER(J).
C     With flavor grouping 81 -81 > 23 81 -81 and -81 81 > 23 81 -81 can
C     be different matrix elements, each for its own flavors, and the
C     flavors asked for can be in the second one.
C
C     The legs move with their momentum and their flavor: a renaming of
C     the external lines, as in FLAVOR_ORDER_REPAIR. FLAVOR and PFIX are
C     given in the order of the matrix element, slot J has the leg
C     LEGOF(J) of the caller.
C     FOUND is .FALSE. when the matrix element does not have these flavors:
C     FLAVOR is unchanged and LEGOF the identity.
      IMPLICIT NONE
      INTEGER GETIDX
      EXTERNAL GETIDX
      EXTERNAL GETFLV
      INTEGER NEXT, NFLAV, NBLK
      INTEGER FLAVOR(NEXT), ORDER(NEXT), LEGOF(NEXT)
      INTEGER LEGCLS(NEXT), BLOCKS(NEXT, NBLK)
      DOUBLE PRECISION P(0:3,NEXT), PFIX(0:3,NEXT)
      LOGICAL FOUND

      INTEGER FO_J, FO_K
      INTEGER FTMP(NEXT)
      DOUBLE PRECISION PTMP(0:3,NEXT)

      DO FO_J = 1, NEXT
        FTMP(FO_J) = FLAVOR(ORDER(FO_J))
        DO FO_K = 0, 3
          PTMP(FO_K, FO_J) = P(FO_K, ORDER(FO_J))
        ENDDO
      ENDDO
      CALL FLAVOR_ORDER_REPAIR(GETIDX, GETFLV, NEXT, NFLAV, FTMP,
     &   LEGCLS, NBLK, BLOCKS, PTMP, PFIX, LEGOF)
      FOUND = GETIDX(FTMP).NE.0
      IF (.NOT. FOUND) THEN
        DO FO_J = 1, NEXT
          LEGOF(FO_J) = FO_J
        ENDDO
        RETURN
      ENDIF
      DO FO_J = 1, NEXT
        FLAVOR(FO_J) = FTMP(FO_J)
        LEGOF(FO_J) = ORDER(LEGOF(FO_J))
      ENDDO
      RETURN
      END


      SUBROUTINE FLAVOR_OTHER_HEL(NHEL, NEXT, NCOMB, TAB, METAB, LEGOF,
     &   NHELFIX)
C     FLAVOR_ORDER_HEL after FLAVOR_OTHER_ORDER: TAB is the helicity table
C     in the order of the caller and METAB the one of the matrix element.
      IMPLICIT NONE
      INTEGER NHEL, NEXT, NCOMB, NHELFIX
      INTEGER TAB(NEXT,*), METAB(NEXT,*), LEGOF(*)
      INTEGER FO_J, FO_C
      LOGICAL FO_SAME

      NHELFIX = NHEL
      IF (NHEL .LT. 1) RETURN
      NHELFIX = 0
      IF (NHEL .GT. NCOMB) RETURN
      DO FO_C = 1, NCOMB
        FO_SAME = .TRUE.
        DO FO_J = 1, NEXT
          IF (METAB(FO_J,FO_C) .NE. TAB(LEGOF(FO_J),NHEL)) THEN
            FO_SAME = .FALSE.
            EXIT
          ENDIF
        ENDDO
        IF (FO_SAME) THEN
          NHELFIX = FO_C
          RETURN
        ENDIF
      ENDDO
      RETURN
      END
