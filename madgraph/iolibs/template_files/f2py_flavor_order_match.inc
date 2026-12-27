      SUBROUTINE FLAVOR_ORDER_MATCH(NEXT, HAVE, WANT, LEGCLS, NBLK,
     &   BLOCKS, PERM, OK)
C     Find an exchange of external legs that turns the flavors
C     HAVE into WANT and only renames the legs: slot J takes the
C     leg PERM(J), HAVE(PERM(J)) = WANT(J).  OK is .FALSE.
C     (PERM undefined) if there is none.
C
C     Such exchanges are of two kinds (LegSymmetry in
C     madgraph/core/base_objects.py):
C       LEGCLS(J)   : two slots of the same class exchange their
C                     legs: same particle and polarization, both
C                     initial or both final, products of the same
C                     decay.  In z q q~, z > q q~ the two q are
C                     not of the same class.
C       BLOCKS(J,B) : the B-th exchange of decays with all their
C                     products (z z, z > q q~): slot J takes the
C                     leg BLOCKS(J,B).  The first one moves nothing.
      IMPLICIT NONE
      INTEGER NEXT, NBLK
      INTEGER HAVE(NEXT), WANT(NEXT), LEGCLS(NEXT)
      INTEGER BLOCKS(NEXT, NBLK), PERM(NEXT)
      LOGICAL OK
      INTEGER FM_B, FM_I, FM_J
      LOGICAL TAKEN(NEXT)

      DO FM_B = 1, NBLK
C       Fixed points first, so that only the legs that have to
C       move do.  Matching is on equal values inside one class,
C       so the greedy choice is never wrong.
        DO FM_J = 1, NEXT
          PERM(FM_J) = 0
          TAKEN(FM_J) = HAVE(BLOCKS(FM_J, FM_B)) .EQ. WANT(FM_J)
          IF (TAKEN(FM_J)) PERM(FM_J) = BLOCKS(FM_J, FM_B)
        ENDDO
        OK = .TRUE.
        DO FM_J = 1, NEXT
          IF (PERM(FM_J) .NE. 0) CYCLE
          DO FM_I = 1, NEXT
            IF (.NOT. TAKEN(FM_I)
     &         .AND. LEGCLS(FM_I) .EQ. LEGCLS(FM_J)
     &         .AND. HAVE(BLOCKS(FM_I, FM_B)) .EQ. WANT(FM_J)) THEN
              PERM(FM_J) = BLOCKS(FM_I, FM_B)
              TAKEN(FM_I) = .TRUE.
              EXIT
            ENDIF
          ENDDO
          IF (PERM(FM_J) .EQ. 0) THEN
            OK = .FALSE.
            EXIT
          ENDIF
        ENDDO
        IF (OK) RETURN
      ENDDO
      RETURN
      END

