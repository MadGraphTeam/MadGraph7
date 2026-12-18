      SUBROUTINE %(proc_prefix)sSMATRIXHEL(P,HEL, FLAV_IDX, ANS)
      IMPLICIT NONE
C
C CONSTANT
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER                 NCOMB
      PARAMETER (             NCOMB=%(ncomb)d)
CF2PY INTENT(OUT) :: ANS
CF2PY INTENT(IN) :: HEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: FLAV_IDX

C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER HEL
      INTEGER FLAV_IDX
C
C GLOBAL VARIABLES
C
      INTEGER USERHEL
      COMMON/%(proc_prefix)sHELUSERCHOICE/USERHEL
C ----------
C BEGIN CODE
C ----------
%(smatrixhel_userhel)s
      CALL %(proc_prefix)sSMATRIX(P,FLAV_IDX,ANS)
      USERHEL=-1

      END

      SUBROUTINE %(proc_prefix)sSMATRIX(P, FLAV_IDX, ANS)
C
%(info_lines)s
C
C MadGraph7 StandAlone Version
C
C Returns amplitude squared summed/avg over colors
c and helicities
c for the point in phase space P(0:3,NEXTERNAL)
C
%(process_lines)s
C
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    NINITIAL
      PARAMETER (NINITIAL=%(nincoming)d)
      INTEGER NPOLENTRIES
      PARAMETER (NPOLENTRIES=(NEXTERNAL+1)*6)
      INTEGER                 NCOMB
      PARAMETER (             NCOMB=%(ncomb)d)
      INTEGER HELAVGFACTOR
      PARAMETER (HELAVGFACTOR=%(hel_avg_factor)d)
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL),ANS
CF2PY INTENT(OUT) :: ANS
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: FLAV_IDX
C
C LOCAL VARIABLES
C
      INTEGER NHEL(NEXTERNAL,NCOMB)
C  put in common block to expose this variable to python interface
      COMMON/%(proc_prefix)sPROCESS_NHEL/NHEL
      REAL*8 T
      REAL*8 %(proc_prefix)sMATRIX
      INTEGER IHEL,IDEN, I, J, JJ
C     beam polarisation. Unpolarised unless something fills
C     /to_beampol/: PY_SET_BEAMPOL for the MadSpin density
C     modes, the driver's stdin for the v1 path. Convention as
C     in madevent's /to_polarization/: 1 is unpolarised,
C     |BEAMPOL| grows to 2 for a fully polarised beam and its
C     sign gives the favoured helicity.
      DOUBLE PRECISION BEAMPOL(2)
      COMMON/TO_BEAMPOL/BEAMPOL
C     For a 1>N process, them BEAMTWO_HELAVGFACTOR would be set to 1.
      INTEGER BEAMS_HELAVGFACTOR(2)
      DATA (BEAMS_HELAVGFACTOR(I),I=1,2)/%(beamone_helavgfactor)d,%(beamtwo_helavgfactor)d/
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER JC(NEXTERNAL)
      INTEGER NFLAV
      PARAMETER (NFLAV=%(nflav)d)
      INTEGER NNTRY_FLAV, NGOODHEL_FLAV
      PARAMETER (NNTRY_FLAV=NFLAV)
      PARAMETER (NGOODHEL_FLAV=NCOMB*NFLAV)
      INTEGER FLAV_IDX
      INTEGER %(proc_prefix)sGET_FLAVOR_INDEX
C     FLAV_USE is the flavor part of FLAV_IDX.
      INTEGER FLAV_USE
%(smatrix_cross_decl)s
      INTEGER NTRY(NFLAV)
      LOGICAL GOODHEL(NCOMB,NFLAV)
      DATA NTRY/NNTRY_FLAV*0/
      DATA GOODHEL/NGOODHEL_FLAV*.FALSE./
C     C-parity helicity de-duplication (see the SMATRIX loop):
C     FLIP(IHEL) is the row with every helicity negated (built
C     once, an involution); TSTORE caches the per-row |M|^2
C     within a scan point; DEDUP turns the reuse on in the fast
C     phase only. The reuse is ALL-OR-NOTHING per flavor:
C     CSYM(J) stays true only while EVERY row is in a genuine
C     matched pair -- a self-paired row (FLIP(IHEL)=IHEL) or a
C     single pair with |M(IHEL)|^2 != |M(FLIP)|^2 at any scan
C     point clears it for good. Halving the whole loop (rather
C     than an arbitrary subset of rows) is what keeps any
C     per-row accumulation done inside MATRIX uniformly scaled,
C     so the same rule is used by every backend.
%(csym_doc_ntry)s
      INTEGER FLIP(NCOMB), NTRY_CSYM(NFLAV)
      LOGICAL CSYM(NFLAV), DEDUP
      REAL*8 TSTORE(NCOMB)
      REAL*8 TSMAX
%(flip_data)s
      DATA CSYM/NNTRY_FLAV*.TRUE./
      DATA NTRY_CSYM/NNTRY_FLAV*0/

C
C GLOBAL VARIABLES
C
      INTEGER USERHEL
      COMMON/%(proc_prefix)sHELUSERCHOICE/USERHEL
      DATA USERHEL/-1/
      LOGICAL HELRESET
      common/%(proc_prefix)shelreset/HELRESET
      data HELRESET/.true./

C     Allowed canonical helicity codes (mixed-radix over the
C     per-leg states). Published by FILL_NHEL, which owns the
C     single DATA for this list and is called below before the
C     loop that reads it. Kept in a COMMON rather than given a
C     second DATA of its own: the table is NCOMB long and grows
C     with the multiplicity, and one definition cannot fall out
C     of step with itself.
      INTEGER HELCODE(NCOMB)
      COMMON/%(proc_prefix)sHELCODE/HELCODE
%(den_factor_line)s

      INTEGER POLARIZATIONS(0:NEXTERNAL,0:5)
      COMMON/%(proc_prefix)sBORN_BEAM_POL/POLARIZATIONS
      DATA ((POLARIZATIONS(I,J),I=0,NEXTERNAL),J=0,5)/NPOLENTRIES*-1/

C
C     FUNCTIONS
C
      LOGICAL %(proc_prefix)sIS_BORN_HEL_SELECTED
      INTEGER %(proc_prefix)sBROKEN_SYM
c----------
c   Check if helreset mode is on
c---------
if (HELRESET) then
   do i=1,NFLAV
      NTRY(i) = 0
      NTRY_CSYM(i) = 0
   enddo
   do j=1,NFLAV
      CSYM(j) = .true.
   enddo
   do i=1,NCOMB
      do j=1,NFLAV
         GOODHEL(I,j) = .false.
      enddo
   enddo
   HELRESET = .false.%(helreset_cross)s
endif

C ----------
C BEGIN CODE
C ----------
C     FLAV_USE = mod(FLAV_IDX-1, NFLAV) + 1 is the flavor used
C     for masking. FLAV_IDX<1 means GET_FLAVOR_INDEX could not
C     resolve the requested flavor: it is not an allowed
C     combination, so its matrix element is identically zero.
C     Short-circuit before touching the 1..NFLAV GOODHEL/NTRY
C     arrays.
      IF (FLAV_IDX.LT.1) THEN
        ANS = 0D0
        RETURN
      ENDIF
      FLAV_USE = MOD(FLAV_IDX-1, NFLAV) + 1
%(smatrix_cross_decode)s
C     The helicity filter is deliberately shared by every
C     crossing of a given flavor, so it is indexed by FLAV_USE
C     rather than by the full FLAV_IDX.
      CALL %(proc_prefix)sGET_FLAVOR(FLAV_USE, FLAVOR)
      CALL %(proc_prefix)sFILL_NHEL()
      IF(USERHEL.EQ.-1) NTRY(FLAV_USE)=NTRY(FLAV_USE)+1
      IF(USERHEL.EQ.-1%(csym_gate_a)s)
     &   %(csym_ntry)s=%(csym_ntry)s+1
      DO IHEL=1,NEXTERNAL
         JC(IHEL) = +1
      ENDDO
%(smatrix_cross_apply)s
C     When spin-2 particles are involved, the Helicity filtering is dangerous for the 2->1 topology.
C     This is because depending on the MC setup the initial PS points have back-to-back initial states
C     for which some of the spin-2 helicity configurations are zero. But they are no longer zero
C     if the point is boosted on the z-axis. Remember that HELAS helicity amplitudes are no longer
C     lorentz invariant with expternal spin-2 particles (only the helicity sum is).
C     For this reason, we simply remove the filtering when there is only three external particles.
      IF (NEXTERNAL.LE.3) THEN
        DO IHEL=1,NCOMB
          DO J=1,NFLAV
            GOODHEL(IHEL,J)=.TRUE.
          ENDDO
        ENDDO
      ENDIF
%(csym_doc_dedup)s
C     ... and never with a polarised beam: a row and its
C     C-parity flip carry OPPOSITE beam helicities, so once the
C     beam weight below is applied they no longer have equal
C     |M|^2 and doubling the representative is wrong.
      DEDUP = %(csym_ntry)s.GE.20 .AND. CSYM(FLAV_USE)
     &        .AND. USERHEL.EQ.-1
     &        .AND. POLARIZATIONS(0,0).EQ.-1%(csym_gate_b)s
     &        .AND. ABS(BEAMPOL(1)).LE.1D0 .AND. ABS(BEAMPOL(2)).LE.1D0
C     A polarised beam is only defined against the beam's own
C     leg, and a crossed flavor evaluates the BASE helicity
C     table (tau: the slots are not permuted, the sign rides on
C     IC), so NHEL(JJ,IHEL) below is not the crossed beam's
C     helicity. Refused rather than guessed -- the same decision
C     as for a polarised leg (breaks_crossing_symmetry) and for
C     beam polarisation in the run card (common_run_interface).
      IF (FLAV_IDX.GT.NFLAV.AND.NINITIAL.EQ.2.AND.
     &   (ABS(BEAMPOL(1)).GT.1D0.OR.ABS(BEAMPOL(2)).GT.1D0)) THEN
        WRITE(*,*) 'ERROR: beam polarisation is not supported for a',
     &    ' crossed flavor index (FLAV_IDX=',FLAV_IDX,')'
        STOP 1
      ENDIF
      ANS = 0D0
          DO IHEL=1,NCOMB
             IF (USERHEL.EQ.-1.OR.USERHEL.EQ.HELCODE(IHEL)) THEN
%(smatrix_goodhel_gate)s
                    IF(NTRY(FLAV_USE).GE.2.AND.POLARIZATIONS(0,0).ne.-1.and.(.not.%(proc_prefix)sIS_BORN_HEL_SELECTED(IHEL))) THEN
                        CYCLE
                    ENDIF
C                   Fast phase: a row whose fully flipped C-parity partner has
C                   an identical |M|^2 (CSYM) is computed once, at the lower
C                   index, and counted twice -- skip the higher-index partner
C                   here.
                    IF (DEDUP.AND.IHEL.GT.FLIP(IHEL)) CYCLE
C                   MATRIX/GET_AMP get already crossed arrays and the reduced
C                   flavor index: the crossing was applied once, above.
%(smatrix_matrix_call)s
C                   Scan phase (uncrossed only): cache |M|^2 to test the
C                   C-parity partner below. Cached BEFORE the
C                   beam-polarisation weight: the scan compares the bare |M|^2
C                   of a row and its flip, which beam polarisation would make
C                   differ by design.
                    IF (%(csym_gate_c)s%(csym_ntry)s.LT.20)
     &                  TSTORE(IHEL)=T
C                   Fast phase: the representative carries its skipped
C                   partner's identical contribution. DEDUP is off whenever a
C                   beam is polarised (see its definition), so this never
C                   doubles a row whose flip carries the opposite beam
C                   helicity.
                    IF (DEDUP.AND.IHEL.LT.FLIP(IHEL)) T=T+T
C Support for polarised beam. Same reweighting of the
C initial-state helicity sum as madevent's matrix.f and as
C the v1 MadSpin msP/msF templates. Inert (and skipped)
C unless /to_beampol/ has been filled: |BEAMPOL| runs from 1
C (unpolarised) to 2 (fully polarised), so anything at or
C below 1 -- including a zero-filled common block -- means
C "no polarisation". 1 -> N matrix elements are left alone:
C their leg 1 is a decaying resonance, not a beam.
C NHEL(JJ,IHEL) is the beam's own helicity only for an
C uncrossed flavor; a crossed one is refused before the
C helicity loop.
      IF (NINITIAL.EQ.2) THEN
        DO JJ=1,NINITIAL
          IF (ABS(BEAMPOL(JJ)).LE.1D0) CYCLE
          IF (NHEL(JJ,IHEL).EQ.INT(SIGN(1D0,BEAMPOL(JJ)))) THEN
            T=T*ABS(BEAMPOL(JJ))
          ELSE
            T=T*(2D0-ABS(BEAMPOL(JJ)))
          ENDIF
        ENDDO
      ENDIF
                    IF(POLARIZATIONS(0,0).eq.-1.or.%(proc_prefix)sIS_BORN_HEL_SELECTED(IHEL)) THEN
                        ANS=ANS+T
                    ENDIF
%(smatrix_goodhel_train)s
                ENDIF
             ENDIF
          ENDDO
C     Scan phase: drop the C-parity pairing of any row whose
C     fully flipped partner gave a different |M|^2 (parity/C
C     violation). One mismatch at any scan point permanently
C     invalidates the pair (robust, like the zero-filter).
      IF (USERHEL.EQ.-1%(csym_gate_a)s
     &    .AND.%(csym_ntry)s.LT.20
     &    .AND.POLARIZATIONS(0,0).EQ.-1) THEN
C     A pair of rows that are BOTH numerically zero differ only
C     by roundoff, and a purely RELATIVE test on that noise
C     fails at random -- one such pair then vetoes every real
C     pair, because the verdict is all-or-nothing. Measured on g
C     g > t t~: rows 1/16 and 4/13 sit at |M|^2 ~ 1e-30 while
C     the scan maximum is ~3e+02, and the de-duplication never
C     engaged. So also require the difference to be significant
C     against TSMAX, the largest |M|^2 of this scan point.
        TSMAX=0D0
        DO IHEL=1,NCOMB
          IF (ABS(TSTORE(IHEL)).GT.TSMAX) TSMAX=ABS(TSTORE(IHEL))
        ENDDO
        DO IHEL=1,NCOMB
          IF (FLIP(IHEL).EQ.IHEL) THEN
C           Self-paired row: no distinct partner, so the loop cannot
C           be halved uniformly -- refuse the reuse for this flavor.
            CSYM(FLAV_USE)=.FALSE.
          ELSE IF (FLIP(IHEL).GT.IHEL) THEN
            IF (ABS(TSTORE(IHEL)-TSTORE(FLIP(IHEL))).GT.
     &          1D-6*(ABS(TSTORE(IHEL))+ABS(TSTORE(FLIP(IHEL))))
     &          .AND.ABS(TSTORE(IHEL)-TSTORE(FLIP(IHEL))).GT.
     &          1D-12*TSMAX) THEN
              CSYM(FLAV_USE)=.FALSE.
            ENDIF
          ENDIF
        ENDDO
      ENDIF
%(smatrix_iden_line)s
      IF(USERHEL.NE.-1) THEN
          ANS=ANS*%(helavg_user)s
      ELSE
        DO J=1,NINITIAL
          IF (POLARIZATIONS(J,0).ne.-1) THEN
            ANS=ANS*%(helavg_beam)s
            ANS=ANS/POLARIZATIONS(J,0)
          ENDIF
        ENDDO
      ENDIF
      END


      REAL*8 FUNCTION %(proc_prefix)sMATRIX(P,NHEL,IC,FLAV_IDX)
      use model_object
C
%(info_lines)s
C
C Returns amplitude squared -- no average over initial state/symmetry factor
c for the point with external lines W(0:6,NEXTERNAL)
C
C CONTRACT: P, NHEL and IC must ALREADY be crossed and
C FLAV_IDX must ALREADY be reduced to [1,NFLAV] (see
C GET_AMP). SMATRIX applies the crossing once, before its
C helicity loop; this routine never decodes anything.
C
%(process_lines)s
C
      use aloha_object
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d)
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      INTEGER FLAV_IDX
C
C LOCAL VARIABLES
C
      INTEGER I,J
      COMPLEX*16 ZTEMP
      INTEGER CF_INDEX
      INTEGER %(proc_prefix)sCF(%(ncolortriang)d)
      INTEGER %(proc_prefix)sDENOM
      common /%(proc_prefix)scolor_matrix/ %(proc_prefix)sCF,%(proc_prefix)sDENOM
      COMPLEX*16 AMP(%(namp_dim)s), JAMP(NCOLOR)
%(jamp_tmp_decl)s
%(jampflow_decl)s
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 DUM0,DUM1
      DATA DUM0, DUM1/(0d0, 0d0), (1d0, 0d0)/
C
C GLOBAL VARIABLES
C
      include 'coupl.inc'
%(global_variable)s
C COLOR DATA
%(color_data_lines)s
C
C
C ----------
C BEGIN CODE
C ----------
      call %(proc_prefix)sGET_AMP(P,NHEL,IC,FLAV_IDX,AMP)
c      WRITE (*,*) '  -> AMP = ', AMP
      call %(proc_prefix)sGET_JAMP(AMP,JAMP)
c      WRITE (*,*) '  -> JAMP = ', JAMP
%(jampflow_call)s
      call %(proc_prefix)sGET_MATRIX(JAMP,%(proc_prefix)sMATRIX)%(eik_hook)s
c      write (*,*) "  -> col.ave. |M|^2 for HEL=[", NHEL ,"] = ", %(proc_prefix)sMATRIX

%(amp2_lines)s

      END

      SUBROUTINE %(proc_prefix)sGET_NHEL(IDEN_STAR,NHEL_STAR)
C CONSTANTS
C
CF2PY INTENT(OUT) :: NHEL_STAR
CF2PY INTENT(OUT) :: IDEN_STAR
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER                 NCOMB
      PARAMETER (             NCOMB=%(ncomb)d)

      INTEGER NHEL(NEXTERNAL,NCOMB)
      COMMON/%(proc_prefix)sPROCESS_NHEL/NHEL
      INTEGER NHEL_STAR(NEXTERNAL,NCOMB)
      INTEGER IDEN,IDEN_STAR
%(den_factor_line)s
      CALL %(proc_prefix)sFILL_NHEL()
      IDEN_STAR = IDEN
      NHEL_STAR = NHEL
      END

      SUBROUTINE %(proc_prefix)sGET_NHEL_IDX(FLAV_IDX_IN,IDEN_STAR,
     & NHEL_STAR)
C     Same as GET_NHEL, but reporting the denominator SMATRIX
C     ACTUALLY divides by for FLAV_IDX_IN, rather than the
C     static IDEN.
C
C     The static IDEN is the averaging/symmetry factor of the
C     uncrossed *representative* flavor. SMATRIX never uses it
C     bare: it applies IDEN/BROKEN_SYM(FLAVOR) uncrossed
C     (BROKEN_SYM correcting the identical-particle count of the
C     representative to that of the actual flavor) and
C     GET_SPINCOL_CROSS*GET_IDENT_CROSS when crossed. A caller
C     that reads GET_NHEL and multiplies ANS by it to recover
C     the raw helicity/color sum -- the natural thing to do, and
C     what makes two crossings comparable -- is therefore wrong
C     for every crossed flavor and for every non-representative
C     one.
C
C     NHEL_STAR is the helicity table of the process FLAV_IDX_IN
C     names, in its own leg order: column C is the code C that
C     SMATRIXHEL takes for it (the base table when uncrossed).
C
C     GET_NHEL is deliberately left alone: its signature and its
C     value are what existing uncrossed callers expect.
%(nhel_idx_decl)s
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER                 NCOMB
      PARAMETER (             NCOMB=%(ncomb)d)
      INTEGER    NFLAV
      PARAMETER (NFLAV=%(nflav)d)
CF2PY INTENT(IN) :: FLAV_IDX_IN
CF2PY INTENT(OUT) :: NHEL_STAR
CF2PY INTENT(OUT) :: IDEN_STAR
      INTEGER FLAV_IDX_IN
      INTEGER NHEL_STAR(NEXTERNAL,NCOMB)
      INTEGER IDEN_STAR
      INTEGER NHI_FLAV, NHI_CROSS
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER %(proc_prefix)sBROKEN_SYM

      CALL %(proc_prefix)sGET_NHEL(IDEN_STAR, NHEL_STAR)
C     An index naming no valid flavor gives a zero matrix
C     element; report a 0 denominator rather than a
C     plausible-looking one.
      IF (FLAV_IDX_IN .LT. 1) THEN
        IDEN_STAR = 0
        RETURN
      ENDIF
      NHI_FLAV = MOD(FLAV_IDX_IN-1, NFLAV) + 1
      NHI_CROSS = (FLAV_IDX_IN-1) / NFLAV
      CALL %(proc_prefix)sGET_FLAVOR(NHI_FLAV, FLAVOR)
%(nhel_idx_body)s
      RETURN
      END

      SUBROUTINE %(proc_prefix)sGET_AMP(P,NHEL,IC,FLAV_IDX,AMP)
      use model_object
C
%(process_lines)s
C
C     CONTRACT (this routine is pure: it decodes nothing).
C
C       P(0:3,NEXTERNAL) : momenta, ALREADY crossed.
C       NHEL(NEXTERNAL)  : helicities, ALREADY crossed (permuted,
C       NOT negated:
C                          helas uses nh=nhel*nsf, so the sign follows IC).
C       IC(NEXTERNAL)    : NSF/NSV flag per leg, ALREADY crossed
C       (-1 on a leg
C                          the crossing moved across).
C       FLAV_IDX         : flavor index ALREADY reduced to
C       [1,NFLAV]; it must
C                          NOT be an extended index carrying a crossing.
C
C     When the crossing machinery is written out (see
C     %(proc_prefix)sGET_CROSS_PERM below; it is left out when
C     the process was generated with --use_crossing=False, in
C     which case FLAV_IDX is never extended), the callers inside
C     this file (SMATRIX via MATRIX, GET_ALL_INTER_CROSSED)
C     apply the crossing ONCE per entry point with
C     %(proc_prefix)sAPPLY_CROSSING /
C     %(proc_prefix)sAPPLY_CROSSING_TABLE and then call this
C     routine in their inner loop. An external (f2py) caller
C     holding an extended FLAV_IDX must call the public
C     %(proc_prefix)sAPPLY_CROSSING itself first; passing the
C     extended index here would otherwise silently return the
C     UNCROSSED amplitude, so the range is checked below and
C     violations are reported and return AMP=0.
C
CF2PY INTENT(OUT) :: AMP
CF2PY INTENT(IN) :: NHEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: IC
CF2PY INTENT(IN) :: FLAV_IDX

      use aloha_object
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d)
      INTEGER    NFLAV
      PARAMETER (NFLAV=%(nflav)d)
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      INTEGER FLAV_IDX
      COMPLEX*16 AMP(NGRAPHS)
C
C LOCAL VARIABLES
C
C     FLAVOR is rebuilt from FLAV_IDX below and is NOT permuted
C     by any crossing: each slot keeps its own flavor-group
C     position, which is what the mask indexes.
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER AMP_I
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 DUM0,DUM1
      DATA DUM0, DUM1/(0d0, 0d0), (1d0, 0d0)/
      double precision bwcutoff
      double precision standalone_bwcutoff
      common/to_standalone_bwcutoff/standalone_bwcutoff
%(flavor_mask_decl)s
C
C GLOBAL VARIABLES
C
      include 'coupl.inc'
%(global_variable)s
C
C
C     $-syntax propagators veto |m-M| < bwcutoff*Gamma. That has to be the
C     window the events were generated with (run_card bwcutoff); a caller
C     such as MadSpin or the reweighting sets it through SET_BWCUTOFF.
C     Zero (nothing set it) keeps the historical default of 15.
      if (standalone_bwcutoff.gt.0d0) then
        bwcutoff = standalone_bwcutoff
      else
        bwcutoff = 15d0
      endif
C     Contract guard: an extended FLAV_IDX (one carrying a
C     crossing) reaching this routine would be silently
C     truncated to its flavor part and give the uncrossed
C     amplitude. Fail loudly and return zero instead.
      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) THEN
        WRITE(*,*) 'ERROR: GET_AMP got FLAV_IDX', FLAV_IDX, 'NFLAV', NFLAV
        WRITE(*,*) 'GET_AMP needs a reduced index and crossed P/NHEL/IC.'
        WRITE(*,*) 'Returning AMP=0.'
        DO AMP_I = 1, NGRAPHS
          AMP(AMP_I) = (0D0, 0D0)
        ENDDO
        RETURN
      ENDIF
%(flavor_mask_setup)s
%(helas_calls)s
%(amp2_lines)s
      END

      SUBROUTINE %(proc_prefix)sGET_JAMP(AMP,JAMP)
C
%(process_lines)s
C
CF2PY INTENT(OUT) :: JAMP
CF2PY INTENT(IN) :: AMP

      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER ( NCOLOR=%(ncolor)d)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
      COMPLEX*16 AMP(%(namp_dim)s), JAMP(NCOLOR)
%(jamp_tmp_decl)s
%(jamp_decl)s

%(jamp_lines)s
      END

%(jampflow_routine)s

      SUBROUTINE %(proc_prefix)sGET_MATRIX(JAMP,MATRIX)
C
%(process_lines)s
C
      IMPLICIT NONE
C
C CONSTANTS
C
CF2PY INTENT(OUT) :: MATRIX
CF2PY INTENT(IN) :: JAMP


      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8     ZERO,MATRIX
      PARAMETER (ZERO=0D0)
C

C LOCAL VARIABLES
C
      INTEGER I,J,NJ,NB
      COMPLEX*16 ZTEMP,Z1,Z2,Z3,Z4

      INTEGER CF_INDEX
      INTEGER %(proc_prefix)sCF(NCOLOR*(NCOLOR+1)/2)
      INTEGER %(proc_prefix)sDENOM
      common /%(proc_prefix)scolor_matrix/ %(proc_prefix)sCF,%(proc_prefix)sDENOM
      COMPLEX*16 JAMP(NCOLOR)
%(jamp_tmp_decl)s
      COMPLEX*16 DUM0,DUM1
      DATA DUM0, DUM1/(0d0, 0d0), (1d0, 0d0)/
C

C COLOR DATA
C
      CALL %(proc_prefix)sINIT_CF()

      MATRIX = 0.D0
      CF_INDEX = 0
C     Four accumulators, not one: with a single one every
C     term waits for the one before it to come out of the
C     adder, and that latency is what the loop spends its
C     time on. No compiler does this by itself, since it
C     changes the order the terms are summed in.
      DO I = 1, NCOLOR
        Z1 = (0.D0,0.D0)
        Z2 = (0.D0,0.D0)
        Z3 = (0.D0,0.D0)
        Z4 = (0.D0,0.D0)
        NJ = NCOLOR - I + 1
        NB = (NJ/4)*4
        DO J = 0, NB-4, 4
          Z1 = Z1 + %(proc_prefix)sCF(CF_INDEX+J+1)*JAMP(I+J)
          Z2 = Z2 + %(proc_prefix)sCF(CF_INDEX+J+2)*JAMP(I+J+1)
          Z3 = Z3 + %(proc_prefix)sCF(CF_INDEX+J+3)*JAMP(I+J+2)
          Z4 = Z4 + %(proc_prefix)sCF(CF_INDEX+J+4)*JAMP(I+J+3)
        ENDDO
        ZTEMP = (Z1+Z2)+(Z3+Z4)
        DO J = NB, NJ-1
          ZTEMP = ZTEMP + %(proc_prefix)sCF(CF_INDEX+J+1)*JAMP(I+J)
        ENDDO
        CF_INDEX = CF_INDEX + NJ
        MATRIX = MATRIX+ZTEMP*DCONJG(JAMP(I))/%(proc_prefix)sDENOM
      ENDDO
      END

%(color_init_routine)s

%(jamp_init_routine)s



      SUBROUTINE %(proc_prefix)sGET_INTER(JAMP_1,JAMP_2, INTER)

CF2PY INTENT(OUT) :: INTER
CF2PY INTENT(IN) :: JAMP_1
CF2PY INTENT(IN) :: JAMP_2

      INTEGER I,J
      INTEGER NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      INTEGER CF_INDEX
      INTEGER %(proc_prefix)sCF(NCOLOR*(NCOLOR+1)/2)
      INTEGER %(proc_prefix)sDENOM, IDEN
      %(den_factor_line)s
      common /%(proc_prefix)scolor_matrix/ %(proc_prefix)sCF,%(proc_prefix)sDENOM
      COMPLEX*16 JAMP_1(NCOLOR),JAMP_2(NCOLOR),INTER

C COLOR DATA
C
      CALL %(proc_prefix)sINIT_CF()

      INTER = (0.D0,0.D0)
      CF_INDEX = 0
      DO I = 1, NCOLOR
C        ZTEMP = DCONJG(JAMP_2(I))
         DO J=I, NCOLOR
          CF_INDEX = CF_INDEX +1
          INTER = INTER + %(proc_prefix)sCF(CF_INDEX) * (JAMP_1(J) * DCONJG(JAMP_2(I)) +JAMP_1(I) * DCONJG(JAMP_2(J)))
        ENDDO
      ENDDO
      INTER = INTER/ (2d0*%(proc_prefix)sDENOM*IDEN)

      END



      SUBROUTINE  %(proc_prefix)sGET_DENSITY(P, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, ALPHAS, SCALE2, INTER)
C     Entry point taking the full FLAVOR(NEXTERNAL) array
C     (back-compat): resolve it to FLAV_IDX and forward to
C     GET_DENSITY_IDX. A crossing can only be requested through
C     GET_DENSITY_IDX: an extended FLAV_IDX carries a crossing
C     code, which no FLAVOR array can express (GET_FLAVOR_INDEX
C     only ever returns 1..NFLAV).
      implicit none
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAVOR(%(nexternal)d)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: SCALE2
CF2PY INTENT(OUT) :: INTER(N_COMB*(N_COMB+1)/2)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAVOR(NEXTERNAL)
      DOUBLE PRECISION ALPHAS, SCALE2
      DOUBLE COMPLEX INTER(*)
      INTEGER %(proc_prefix)sGET_FLAVOR_INDEX

      CALL %(proc_prefix)sGET_DENSITY_IDX(P, POS, N_CHANGING, ALLOW_HEL,
     & N_COMB, %(proc_prefix)sGET_FLAVOR_INDEX(FLAVOR), ALPHAS, SCALE2,
     & INTER)
      RETURN
      END


      SUBROUTINE  %(proc_prefix)sGET_DENSITY_IDX(P, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAV_IDX, ALPHAS, SCALE2, INTER)
c     P momenta
c     NHEL base of helicity that are not changing
c     POS(N_CHNGING): position of the changing helicity
c     n_changing: number of changing helicity ALLOW_HEL(NCOMB,
c     N_CHANGING): combination of helicity to consider (all jamp
c     computed) INTER(NCOMB*(NCOMB+1)/2): all interference term
c     (not the symmetric one) FLAV_IDX may carry a crossing. It
c     is decoded and applied ONCE here (the whole NHEL table,
c     the momenta and the NSF flags in one go) and only crossed
c     arrays plus the reduced flavor index travel further down.
c     POS and the helicity labels refer to the UNCROSSED (source
c     process) leg ordering and are mapped through the crossing
c     permutation here. No helicity flip is needed on top: helas
c     folds it into nh=nhel*nsf when the NSF flag of a crossed
c     leg is flipped.
      use model_object
      implicit none
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAV_IDX
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: SCALE2
CF2PY INTENT(OUT) :: INTER(N_COMB*(N_COMB+1)/2)
C  SCALE2 is a dummy argument added to have the same syntax as in loop-induced
c
C
C ARGUMENTS
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER THISNHEL(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAV_IDX
      DOUBLE PRECISION ALPHAS, SCALE2
      DOUBLE COMPLEX INTER(*)
      INTEGER NINTER
      INTEGER NB_NHEL
      DOUBLE COMPLEX, ALLOCATABLE :: TMP_INTER(:)
      PARAMETER (NB_NHEL=%(ncomb)d)
      INTEGER    NINITIAL
      PARAMETER (NINITIAL=%(nincoming)d)
c LOCAL
      INTEGER I,IHEL,IPART,JJ
      DOUBLE PRECISION PI
C     Crossed copies, built once (see the crossing block below).
      REAL*8 PUSE(0:3,NEXTERNAL)
      INTEGER NHELUSE(NEXTERNAL,NB_NHEL)
      INTEGER IC(NEXTERNAL), ICUSE(NEXTERNAL)
      INTEGER PERM(NEXTERNAL), SGN(NEXTERNAL), CPOS(NEXTERNAL)
      INTEGER FLAV_USE, DUMFLAV
      DOUBLE PRECISION RESCALE
      DOUBLE PRECISION POLFACT
C
      INTEGER NHEL(NEXTERNAL,NB_NHEL)
C     put in common block to expose this variable to python interface
      COMMON/%(proc_prefix)sPROCESS_NHEL/NHEL
C     beam polarisation, filled from python through PY_SET_BEAMPOL.
C     Same common block and same convention as the v1 MadSpin path
C     (matrix_standalone_msP_v4.inc / msF): BEAMPOL = 1 is unpolarised
C     and |BEAMPOL| runs up to 2 for a fully polarised beam, its sign
C     giving the favoured helicity.
      DOUBLE PRECISION BEAMPOL(2)
      COMMON/TO_BEAMPOL/BEAMPOL
C
C     include coupling definition to update the value of alphas
C
      include 'coupl.inc'

      ninter = N_COMB*(N_COMB+1)/2
      allocate(TMP_INTER(NINTER))
      TMP_INTER(:) = (0d0, 0d0)

      DO I=1, N_COMB*(N_COMB+1)/2
        INTER(I) = 0
      enddo

      IF (ALPHAS.ne.0d0) then
          pi = 3.141592653589793d0
          G = 2* DSQRT(ALPHAS*pi)
          call UPDATE_AS_PARAM()
      ENDIF
C     Unresolved flavor (GET_FLAVOR_INDEX miss): the matrix
C     element and hence every interference term is identically
C     zero. Guarded after the alphas update so that side effect
C     is unchanged.
      IF (FLAV_IDX.LT.1) THEN
        return
      ENDIF
C     Decode and apply the crossing ONCE for the whole density
C     matrix: the permutation is the same for every helicity
C     row, so the NHEL table is permuted in one sweep. RESCALE
C     carries the flavor / crossing dependent part of the
C     normalisation (RESCALE=0 = impossible crossing).
      IC(:) = 1
      CALL %(proc_prefix)sGET_INTER_RESCALE(FLAV_IDX, FLAV_USE, RESCALE)
      IF (RESCALE.EQ.0D0) THEN
        return
      ENDIF
C     Crossed flavor (FLAV_USE differs from FLAV_IDX) with a
C     polarised beam: THISNHEL below is the base helicity table,
C     not the crossed beam's, so the beam weight would be read
C     off the wrong leg. Refused, as in SMATRIX.
      IF (FLAV_IDX.NE.FLAV_USE.AND.NINITIAL.EQ.2.AND.
     &   (ABS(BEAMPOL(1)).GT.1D0.OR.ABS(BEAMPOL(2)).GT.1D0)) THEN
        WRITE(*,*) 'ERROR: beam polarisation is not supported for a',
     &    ' crossed flavor index (FLAV_IDX=',FLAV_IDX,')'
        STOP 1
      ENDIF
      CALL %(proc_prefix)sFILL_NHEL()
%(density_cross_apply)s
      DO IHEL =1, NB_NHEL
        THISNHEL(:) = NHELUSE(:, IHEL)
        DO IPART=1,N_CHANGING
            if(THISNHEL(CPOS(IPART)).NE.ALLOW_HEL(IPART)) GOTO 10 !BYPASS COMPUTATION FOR HELICITY
        ENDDO
        TMP_INTER(:) = 0
        call  %(proc_prefix)sGET_ALL_INTER_CROSSED(PUSE, THISNHEL, ICUSE, CPOS, N_CHANGING, ALLOW_HEL, N_COMB, FLAV_USE, RESCALE, TMP_INTER)
C       Support for polarised beam: reweight the initial-state
C       helicity sum exactly as SMATRIX_PROD does in the v1 path.
C       Skipped unless the process has two incoming legs -- the
C       same shared library also holds the 1 -> N decay matrix
C       elements, whose leg 1 is the decaying resonance and not a
C       beam. THISNHEL(JJ) is the beam's own helicity only for an
C       uncrossed flavor; a crossed one is refused before this
C       loop (see the beam-polarisation guard above).
        POLFACT = 1D0
        IF (NINITIAL.EQ.2) THEN
          DO JJ=1,NINITIAL
C           |BEAMPOL| runs from 1 (unpolarised) to 2 (fully
C           polarised), so anything at or below 1 means "no
C           polarisation" -- including the zero-filled common
C           block of an output whose link line does not pull
C           in BLOCK DATA BEAMPOL_DEFAULT.
            IF (ABS(BEAMPOL(JJ)).LE.1D0) CYCLE
            IF (THISNHEL(JJ).EQ.INT(SIGN(1D0,BEAMPOL(JJ)))) THEN
              POLFACT = POLFACT*ABS(BEAMPOL(JJ))
            ELSE
              POLFACT = POLFACT*(2D0-ABS(BEAMPOL(JJ)))
            ENDIF
          ENDDO
        ENDIF
        do I = 1, N_COMB*(N_COMB+1)/2
           INTER(I) = INTER(I) + POLFACT*TMP_INTER(I)
        enddo
 10   enddo
      return 
      deallocate(TMP_INTER)
      end

      SUBROUTINE  %(proc_prefix)sGET_ALL_INTER(P, NHEL, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, INTER)
C     Entry point taking the full FLAVOR(NEXTERNAL) array
C     (back-compat); see GET_DENSITY. Use GET_ALL_INTER_IDX to
C     request a crossing.
      implicit none
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: NHEL(%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAVOR(%(nexternal)d)
CF2PY INTENT(OUT) :: INTER(NCOMB*(NCOMB+1)/2)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAVOR(NEXTERNAL)
      DOUBLE COMPLEX INTER(*)
      INTEGER %(proc_prefix)sGET_FLAVOR_INDEX

      CALL %(proc_prefix)sGET_ALL_INTER_IDX(P, NHEL, POS, N_CHANGING,
     & ALLOW_HEL, N_COMB, %(proc_prefix)sGET_FLAVOR_INDEX(FLAVOR), INTER)
      RETURN
      END


      SUBROUTINE  %(proc_prefix)sGET_ALL_INTER_IDX(P, NHEL, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAV_IDX, INTER)
c     P momenta
c     NHEL base of helicity that are not changing
c     POS(N_CHNGING): position of the changing helicity
c     n_changing: number of changing helicity ALLOW_HEL(NCOMB,
c     N_CHANGING): combination of helicity to consider (all jamp
c     computed) INTER((NCOMB*NCOMB+1)/2: all interference term
c     (not the symmetric one) FLAV_IDX may carry a crossing: it
c     is decoded and applied ONCE here, and
c     GET_ALL_INTER_CROSSED below then only sees crossed arrays.
c     P, POS and NHEL all follow the caller's legs (the slot
c     order of the process FLAV_IDX names, GET_PDG_FOR_FLAVOR)
c     and are mapped onto the base slots here: base slot XK
c     takes P(:,PERM(XK)) and NHEL(PERM(XK)) (GET_CROSS_PERM),
c     with no sign, NHEL(K) being the physical helicity of
c     caller leg K.
      implicit none
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: NHEL(%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAV_IDX
CF2PY INTENT(OUT) :: INTER(NCOMB*(NCOMB+1)/2)
c
C
C ARGUMENTS
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAV_IDX
      DOUBLE COMPLEX INTER(*)
c
c     LOCAL
c
      INTEGER I, IPART
      INTEGER IC(NEXTERNAL), ICUSE(NEXTERNAL)
      REAL*8 PUSE(0:3,NEXTERNAL)
      INTEGER NHELUSE(NEXTERNAL)
      INTEGER PERM(NEXTERNAL), SGN(NEXTERNAL), CPOS(NEXTERNAL)
      INTEGER FLAV_USE, DUMFLAV
      DOUBLE PRECISION RESCALE
C ----------
C BEGIN CODE
C ----------
C     Unresolved flavor (not an allowed combination): the matrix
C     element and therefore all interference terms are zero.
      IF (FLAV_IDX.LT.1) THEN
         DO I = 1, N_COMB*(N_COMB+1)/2
            INTER(I) = (0d0, 0d0)
         ENDDO
         RETURN
      ENDIF
C     RESCALE carries everything flavor / crossing dependent in
C     the normalisation; RESCALE=0 marks a crossing that cannot
C     be applied.
      CALL %(proc_prefix)sGET_INTER_RESCALE(FLAV_IDX, FLAV_USE, RESCALE)
      IF (RESCALE.EQ.0D0) THEN
         DO I = 1, N_COMB*(N_COMB+1)/2
            INTER(I) = (0d0, 0d0)
         ENDDO
         RETURN
      ENDIF
%(allinter_cross_apply)s
      CALL %(proc_prefix)sGET_ALL_INTER_CROSSED(PUSE, NHELUSE, ICUSE, CPOS,
     & N_CHANGING, ALLOW_HEL, N_COMB, FLAV_USE, RESCALE, INTER)
      RETURN
      END


      SUBROUTINE %(proc_prefix)sGET_INTER_RESCALE(FLAV_IDX, FLAV_USE,
     & RESCALE)
C     Split an extended FLAV_IDX and return the factor by which
C     GET_INTER's output must be multiplied.
C
C     GET_INTER only ever sees JAMPs, so it cannot know the
C     flavor: it normalises with the bare static IDEN and
C     everything flavor dependent has to be applied by its
C     caller. That is also what keeps the density matrix
C     consistent with SMATRIX. RESCALE=0 marks a crossing that
C     cannot be applied (zero matrix element).
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER NFLAV
      PARAMETER (NFLAV=%(nflav)d)
      INTEGER FLAV_IDX, FLAV_USE
      DOUBLE PRECISION RESCALE
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER %(proc_prefix)sBROKEN_SYM
%(inter_rescale_decl)s

      FLAV_USE = MOD(FLAV_IDX-1, NFLAV) + 1
      CALL %(proc_prefix)sGET_FLAVOR(FLAV_USE, FLAVOR)
%(inter_rescale_body)s

      RETURN
      END


      SUBROUTINE  %(proc_prefix)sGET_ALL_INTER_CROSSED(P, NHEL, IC, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAV_IDX, RESCALE, INTER)
c     Inner worker of the density machinery.
c
c     CONTRACT: P, NHEL and IC are ALREADY crossed, POS is
c     expressed in the CROSSED slot numbering, FLAV_IDX is
c     ALREADY reduced to [1,NFLAV] and RESCALE already accounts
c     for BROKEN_SYM / the crossed denominator. The callers
c     (GET_ALL_INTER_IDX, GET_DENSITY_IDX) decode and apply the
c     crossing once, so nothing is decoded per GET_AMP call
c     here. NHEL is overwritten at the POS slots.
      implicit none
C
C ARGUMENTS
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL)
      INTEGER IC(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAV_IDX
      DOUBLE PRECISION RESCALE
      DOUBLE COMPLEX INTER(*)
c
c     Intermediate array
c
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)

      DOUBLE COMPLEX AMP(%(namp_dim)s)
      DOUBLE COMPLEX, ALLOCATABLE, SAVE :: JAMP(:,:)
      INTEGER, SAVE :: S_NCOMB = 0
c
c     LOCAL
c
      INTEGER I,J,SOL,N

      if (allocated(jamp) .and. S_NCOMB.ne.N_COMB) then
           deallocate(jamp)
      endif

     if (.not.allocated(jamp)) then
        S_NCOMB=N_COMB
        allocate(jamp(ncolor, N_COMB))
      endif
C ----------
C BEGIN CODE
C ----------
      do I = 1, N_COMB
         do N = 1, N_CHANGING
            NHEL(POS(N)) = ALLOW_HEL((I-1)*N_CHANGING+N)
         enddo
         call %(proc_prefix)sGET_AMP(P,NHEL,IC,FLAV_IDX,AMP)
         call %(proc_prefix)sGET_JAMP(AMP,JAMP(1,I))
      enddo

    SOL = 0
    DO I = 1, N_COMB
       DO J= I, N_COMB
         SOL = SOL +1
         call %(proc_prefix)sGET_INTER(JAMP(1,I), JAMP(1,J), INTER(SOL))
         INTER(SOL) = INTER(SOL)*RESCALE
       ENDDO
    ENDDO


    RETURN
    END




      SUBROUTINE %(proc_prefix)sGET_value(P, ALPHAS, NHEL, FLAVOR ,ANS)
C     f2py interface accepting the full FLAVOR(NEXTERNAL) array (back-compat):
C     resolve it to FLAV_IDX and forward to GET_value_internal. Use
C     GET_value_idx below to pass the flavor index directly.
      use model_object
      IMPLICIT NONE
C
C CONSTANT
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER FLAV_IDX
      INTEGER %(proc_prefix)sGET_FLAVOR_INDEX
CF2PY INTENT(OUT) :: ANS
CF2PY INTENT(IN) :: NHEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: FLAVOR(NEXTERNAL)
C     ROUTINE FOR F2PY to read the benchmark point.

      FLAV_IDX = %(proc_prefix)sGET_FLAVOR_INDEX(FLAVOR)
      CALL  %(proc_prefix)sGET_value_internal(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
      RETURN
      END


      SUBROUTINE %(proc_prefix)sGET_value_idx(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
C     f2py interface accepting the flavor index directly.
      use model_object
      IMPLICIT NONE
C
C CONSTANT
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS
      INTEGER FLAV_IDX
CF2PY INTENT(OUT) :: ANS
CF2PY INTENT(IN) :: NHEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: FLAV_IDX

      CALL  %(proc_prefix)sGET_value_internal(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
      RETURN
      END


      SUBROUTINE %(proc_prefix)sGET_value_internal(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
      use model_object
C     This routine is the real value but can not be in the interface
C     due to f2py not knowing how to handle the couplings common block
      use model_object
      IMPLICIT NONE
C
C CONSTANT
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS
      real*8 pi
      INTEGER FLAV_IDX
C     ROUTINE FOR F2PY to read the benchmark point.
C     the include file with the values of the parameters and masses
      include "coupl.inc"

      pi = 3.141592653589793d0
      G = 2* DSQRT(ALPHAS*pi)
      call UPDATE_AS_PARAM()
      if (NHEL.ne.0) then
        CALL %(proc_prefix)sSMATRIXHEL(P, NHEL, FLAV_IDX, ANS)
      else
        CALL %(proc_prefix)sSMATRIX(P, FLAV_IDX, ANS)
      endif
      return
      end

      SUBROUTINE %(proc_prefix)sINITIALISEMODEL(PATH)
C     ROUTINE FOR F2PY to read the benchmark point.
      IMPLICIT NONE
      CHARACTER*512 PATH
CF2PY INTENT(IN) :: PATH
      call setpara(PATH)  !first call to set up the parameters
      return
      end

      LOGICAL FUNCTION %(proc_prefix)sIS_BORN_HEL_SELECTED(HELID)
      IMPLICIT NONE
C
C     CONSTANTS
C
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    NCOMB
      PARAMETER (NCOMB=%(ncomb)d)
C
C     ARGUMENTS
C
      INTEGER HELID
C
C     LOCALS
C
      INTEGER I,J
      LOGICAL FOUNDIT
C
C     GLOBALS
C
      INTEGER HELC(NEXTERNAL,NCOMB)
      COMMON/%(proc_prefix)sPROCESS_NHEL/HELC

      INTEGER POLARIZATIONS(0:NEXTERNAL,0:5)
      COMMON/%(proc_prefix)sBORN_BEAM_POL/POLARIZATIONS
C     ----------
C     BEGIN CODE
C     ----------

      %(proc_prefix)sIS_BORN_HEL_SELECTED = .True.
      if (POLARIZATIONS(0,0).eq.-1) THEN
        RETURN
      ENDIF

      DO I=1,NEXTERNAL
        IF (POLARIZATIONS(I,0).eq.-1) THEN
          CYCLE
        ENDIF
        FOUNDIT = .FALSE.
        DO J=1,POLARIZATIONS(I,0)
          IF (HELC(I,HELID).eq.POLARIZATIONS(I,J)) THEN
            FOUNDIT = .True.
            EXIT
          ENDIF
        ENDDO
        IF(.not.FOUNDIT) THEN
          %(proc_prefix)sIS_BORN_HEL_SELECTED = .False.
          RETURN
        ENDIF
      ENDDO

      RETURN
      END


      SUBROUTINE %(proc_prefix)sDECODE_HEL(CODE, THISNHEL)
C     Decode a canonical mixed-radix helicity CODE
C     (1..NCOMBFULL) into the per-leg helicity values
C     THISNHEL(NEXTERNAL). The last external leg is the
C     least-significant digit, matching the itertools.product
C     ordering used to build the allowed-code list HELALLOW.
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    MAXHEL
      PARAMETER (MAXHEL=%(maxhel)d)
      INTEGER CODE, THISNHEL(NEXTERNAL)
      INTEGER I, K, R, D
      INTEGER NHSTATE(NEXTERNAL), STATES(MAXHEL,NEXTERNAL)
%(nhstate_data)s
%(states_data)s
      R = CODE - 1
      DO K=NEXTERNAL,1,-1
        D = MOD(R, NHSTATE(K))
        THISNHEL(K) = STATES(D+1, K)
        R = R / NHSTATE(K)
      ENDDO
      RETURN
      END

      SUBROUTINE %(proc_prefix)sENCODE_HEL(THISNHEL, CODE)
C     Inverse of DECODE_HEL: encode per-leg helicity values
C     THISNHEL into the canonical mixed-radix code (used by the
C     crossing-aware routines).
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    MAXHEL
      PARAMETER (MAXHEL=%(maxhel)d)
      INTEGER THISNHEL(NEXTERNAL), CODE
      INTEGER I, K, D
      INTEGER NHSTATE(NEXTERNAL), STATES(MAXHEL,NEXTERNAL)
%(nhstate_data)s
%(states_data)s
      CODE = 0
      DO K=1,NEXTERNAL
        DO D=1,NHSTATE(K)
          IF (STATES(D,K).EQ.THISNHEL(K)) GOTO 5
        ENDDO
        D = 1
 5      CONTINUE
        CODE = CODE*NHSTATE(K) + (D-1)
      ENDDO
      CODE = CODE + 1
      RETURN
      END

      SUBROUTINE %(proc_prefix)sFILL_NHEL()
C     Materialize the PROCESS_NHEL config table by decoding the
C     list of allowed canonical helicity codes (HELALLOW). Runs
C     once; the table is a runtime cache of the encoder/decoder
C     representation, kept for the density-matrix and python
C     (f2py) interfaces.
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER                 NCOMB
      PARAMETER (             NCOMB=%(ncomb)d)
      INTEGER NHEL(NEXTERNAL,NCOMB)
      COMMON/%(proc_prefix)sPROCESS_NHEL/NHEL
      INTEGER HELALLOW(NCOMB)
C     The published copy. A DATA statement may not initialise a
C     COMMON outside a BLOCK DATA, so the list stays a local
C     DATA here and is copied out on the first call -- every
C     reader is ordered behind that call.
      INTEGER HELCODE(NCOMB)
      COMMON/%(proc_prefix)sHELCODE/HELCODE
      INTEGER I, K, THIS(NEXTERNAL)
      LOGICAL DONE
      SAVE DONE
%(hel_allow_data)s
      DATA DONE /.FALSE./
      IF (DONE) RETURN
      DO I=1,NCOMB
        HELCODE(I) = HELALLOW(I)
        CALL %(proc_prefix)sDECODE_HEL(HELALLOW(I), THIS)
        DO K=1,NEXTERNAL
          NHEL(K,I) = THIS(K)
        ENDDO
      ENDDO
      DONE = .TRUE.
      RETURN
      END


%(crossing_routines)s


%(broken_sym_function)s


%(flavor_index_function)s


%(flavor_array_function)s


%(flavor_pdg_function)s
