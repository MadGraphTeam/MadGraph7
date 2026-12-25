      SUBROUTINE FLAVOR_OTHER_ORDER(GETIDX, GETFLV, NEXT, NINI, NFLAV,
     &   MEPDGS, FLAVOR, PDGS, P, PFIX, LEGOF, FOUND)
C     FLAVOR_ORDER_REPAIR for a matrix element whose legs are in another
C     order than the ones of the caller: PDGS = 81 -81 23 81 -81 and
C     MEPDGS = -81 81 23 81 -81. With flavor grouping the two can be
C     different matrix elements, each for its own flavors, and the
C     flavors asked for can be in the second one.
C
C     The legs move inside the initial and inside the final state, with
C     their momentum and their flavor: a renaming of the external lines,
C     as in FLAVOR_ORDER_REPAIR. FLAVOR and PFIX are given in the order of
C     the matrix element, slot J has the leg LEGOF(J) of the caller.
C     FOUND is .FALSE. when the matrix element does not have these flavors:
C     FLAVOR is unchanged and LEGOF the identity.
      IMPLICIT NONE
      INTEGER MAXLEG
      PARAMETER (MAXLEG=%(maxpart)i)
      INTEGER GETIDX
      EXTERNAL GETIDX
      EXTERNAL GETFLV
      INTEGER NEXT, NINI, NFLAV
      INTEGER MEPDGS(*), FLAVOR(*), PDGS(*), LEGOF(*)
      DOUBLE PRECISION P(0:3,*), PFIX(0:3,*)

      INTEGER FO_I, FO_J, FO_K
      INTEGER PERM(MAXLEG), FTMP(MAXLEG)
      DOUBLE PRECISION PTMP(0:3,MAXLEG)
      LOGICAL TAKEN(MAXLEG), FOUND

      FOUND = .FALSE.
      DO FO_J = 1, NEXT
        LEGOF(FO_J) = FO_J
        TAKEN(FO_J) = .FALSE.
      ENDDO
      DO FO_J = 1, NEXT
        PERM(FO_J) = 0
        DO FO_I = 1, NEXT
          IF ((FO_I.LE.NINI) .NEQV. (FO_J.LE.NINI)) CYCLE
          IF (TAKEN(FO_I) .OR. PDGS(FO_I).NE.MEPDGS(FO_J)) CYCLE
          PERM(FO_J) = FO_I
          TAKEN(FO_I) = .TRUE.
          EXIT
        ENDDO
        IF (PERM(FO_J).EQ.0) RETURN
        FTMP(FO_J) = FLAVOR(PERM(FO_J))
        DO FO_K = 0, 3
          PTMP(FO_K, FO_J) = P(FO_K, PERM(FO_J))
        ENDDO
      ENDDO
      CALL FLAVOR_ORDER_REPAIR(GETIDX, GETFLV, NEXT, NINI, NFLAV,
     &   .TRUE., FTMP, MEPDGS, PTMP, PFIX, LEGOF)
      IF (GETIDX(FTMP).EQ.0) THEN
        DO FO_J = 1, NEXT
          LEGOF(FO_J) = FO_J
        ENDDO
        RETURN
      ENDIF
      FOUND = .TRUE.
      DO FO_J = 1, NEXT
        FLAVOR(FO_J) = FTMP(FO_J)
        LEGOF(FO_J) = PERM(LEGOF(FO_J))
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
