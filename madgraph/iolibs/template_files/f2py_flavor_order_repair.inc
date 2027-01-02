      SUBROUTINE FLAVOR_ORDER_REPAIR(GETIDX, GETFLV, NEXT, NFLAV,
     &   FLAVOR, LEGCLS, NBLK, BLOCKS, P, PFIX, LEGOF)
C     Re-order the external legs to the order in which the matrix
C     element holds their flavor.
C
C     The generated FLAV_TABLE tabulates ONE leg ordering per flavor
C     combination: get_external_flavors keeps a single representative per
C     class of orderings that differ only by an exchange of identical legs,
C     so for `q q' > z q q'` the column (1,2,1,1,2) is there and (2,1,1,2,1)
C     is not.  GETIDX answers the 0 sentinel for such an ordering, and the
C     matrix element is then 0; for a decay chain it answers the column of
C     the representative, whose value is the one for its own leg order.
C     That is by design -- absorbing the ordering is the caller's job -- and
C     this is where it is done, once, for every python caller of the
C     all_matrix wrapper (MadSpin's density, reweighting's smatrixhel).
C
C     Moving two identical legs -- taking their momentum and their flavor
C     together -- is a pure renaming of external lines, so |M|^2 and every
C     entry of the density are unchanged (the fermionic sign of the exchange
C     is a phase on M and cancels in M M*).  Any ordering that resolves
C     therefore gives the same answer and the first one found is taken.
C
C     Per-leg helicities must move with their legs: GET_ALL_INTER's NHEL
C     array through LEGOF, a SMATRIXHEL helicity code through
C     FLAVOR_ORDER_HEL (below), and the open legs POS of a density too
C     (POS(K) -> the slot J with LEGOF(J) = POS(K), in the same order K):
C     the open index K of rho then still names the caller's leg POS(K), so
C     rho comes out unpermuted.
C
C     Arguments:
C       GETIDX  : the ME's GET_FLAVOR_INDEX (FLAVOR -> 1..NFLAV, 0 if absent)
C       GETFLV  : the ME's GET_FLAVOR (index -> the tabulated FLAVOR column)
C       NEXT    : number of external legs of this ME
C       NFLAV   : number of columns of the ME's flavor table
C       FLAVOR  : per-leg group positions, repaired in place
C       LEGCLS, NBLK, BLOCKS: the exchanges of identical legs, see
C                 FLAVOR_ORDER_MATCH
C       P       : input momenta
C       PFIX    : momenta to hand to the matrix element.  Always written --
C                 a copy of P when nothing had to move -- so that the caller
C                 has a single array to pass on and P is never modified.
C       LEGOF   : the input leg now in slot J is LEGOF(J)
C                 (the identity when nothing moved), for
C                 a caller moving more per-leg data along
C                 (GET_ALL_INTER's NHEL).
      IMPLICIT NONE
      INTEGER GETIDX
      EXTERNAL GETIDX
      EXTERNAL GETFLV
      INTEGER NEXT, NFLAV, NBLK
      INTEGER FLAVOR(NEXT), LEGOF(NEXT)
      INTEGER LEGCLS(NEXT), BLOCKS(NEXT, NBLK)
      DOUBLE PRECISION P(0:3,NEXT), PFIX(0:3,NEXT)

      INTEGER FR_J, FR_K, FR_IFLAV
      INTEGER CAND(NEXT), PERM(NEXT)
      LOGICAL FR_OK

      DO FR_J = 1, NEXT
        LEGOF(FR_J) = FR_J
        DO FR_K = 0, 3
          PFIX(FR_K, FR_J) = P(FR_K, FR_J)
        ENDDO
      ENDDO

C     the ordering we were given is tabulated: nothing to repair
      FR_IFLAV = GETIDX(FLAVOR)
      IF (FR_IFLAV .NE. 0) THEN
        CALL GETFLV(FR_IFLAV, CAND)
        IF (ALL(CAND .EQ. FLAVOR)) RETURN
      ENDIF

      DO FR_IFLAV = 1, NFLAV
        CALL GETFLV(FR_IFLAV, CAND)
        CALL FLAVOR_ORDER_MATCH(NEXT, FLAVOR, CAND, LEGCLS, NBLK,
     &     BLOCKS, PERM, FR_OK)
        IF (.NOT. FR_OK) CYCLE
        DO FR_J = 1, NEXT
          LEGOF(FR_J) = PERM(FR_J)
          FLAVOR(FR_J) = CAND(FR_J)
          DO FR_K = 0, 3
            PFIX(FR_K, FR_J) = P(FR_K, PERM(FR_J))
          ENDDO
        ENDDO
        RETURN
      ENDDO
C     No tabulated ordering matches: FLAVOR stays unresolved
C     (GETIDX = 0), which the density and get_all_inter
C     dispatch treat as a miss (crossed fallback, then NaN).
      RETURN
      END


      SUBROUTINE FLAVOR_ORDER_HEL(NHEL, NEXT, NCOMB, TAB, LEGOF,
     &   NHELFIX)
C     Re-key a SMATRIXHEL helicity code through the leg
C     permutation of FLAVOR_ORDER_REPAIR (or of the folded
C     crossing dispatch), so that every helicity stays with
C     its leg.
C
C     The caller names code NHEL in ITS leg order: leg I has
C     helicity TAB(I,NHEL), TAB being the table of the
C     process asked for (GET_NHEL_IDX), whose column C is the
C     code C.  Slot J now holds the caller's leg LEGOF(J), so
C     the code to hand on is the column C' with
C     TAB(J,C') = TAB(LEGOF(J),NHEL) for every J.  Only legs
C     of one merged code are exchanged, so both carry the
C     same helicity states and that column exists.
C
C     NHELFIX is NHEL for the helicity sum (NHEL .LT. 1) or
C     when nothing moved, and 0 (no helicity, |M|^2 = 0) when
C     NHEL names no column or no column matches.
      IMPLICIT NONE
      INTEGER NHEL, NEXT, NCOMB, NHELFIX
      INTEGER TAB(NEXT,*), LEGOF(*)
      INTEGER FH_J, FH_C
      LOGICAL FH_SAME

      NHELFIX = NHEL
      IF (NHEL .LT. 1) RETURN
      FH_SAME = .TRUE.
      DO FH_J = 1, NEXT
        IF (LEGOF(FH_J) .NE. FH_J) FH_SAME = .FALSE.
      ENDDO
      IF (FH_SAME) RETURN
      NHELFIX = 0
      IF (NHEL .GT. NCOMB) RETURN
      DO FH_C = 1, NCOMB
        FH_SAME = .TRUE.
        DO FH_J = 1, NEXT
          IF (TAB(FH_J,FH_C) .NE. TAB(LEGOF(FH_J),NHEL)) THEN
            FH_SAME = .FALSE.
            EXIT
          ENDIF
        ENDDO
        IF (FH_SAME) THEN
          NHELFIX = FH_C
          RETURN
        ENDIF
      ENDDO
      RETURN
      END
