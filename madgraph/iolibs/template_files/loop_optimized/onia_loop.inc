C ======================================================================
C  Bound states (quarkonia, leptonia) in MadLoop
C ======================================================================
C
C  MadLoop computes the loop amplitudes of the constituent process, the
C  constituents of a bound state of momentum K and mass M = m1+m2 at zero
C  relative momentum, p_i = (m_i/M) K. The amplitudes are projected onto
C  the bound states as at tree level (arXiv:2510.26773): the colour
C  projector is in the colour factors, the spin projector is the sum over
C  the constituent helicities h weighted by PROJ(h,J_z) (ONIA_LOOP_PROJ).
C  The projected interference with the Born is MadLoop's ordinary one
C  with the Born amplitudes A(h) replaced by the effective Born
C     W(h) = F sum_{J_z} conj(PROJ(h,J_z)) B(J_z),
C     B(J_z) = sum_h' PROJ(h',J_z) A(h'),
C  where h' runs over the configurations with the helicities of h for
C  the other legs and F is the colour and LDME normalisation of the
C  tree-level output. The users of MadLoop see the physical process:
C  SLOOPMATRIX takes the momenta of the bound states, not of their
C  constituents.
C
%(process_lines)s

      SUBROUTINE %(proc_prefix)sSLOOPMATRIX(P_PHYS,ANS)
C     The loop matrix element for the physical momenta P_PHYS (a bound
C     state with mass m1+m2), computed from its constituent legs.
C     After SLOOPMATRIXHEL(P_PHYS,HEL,ANS) (USERHEL=HEL) it is that of the
C     physical helicity configuration HEL (1 to ONIA_PHYS_NCOMB): the
C     helicity of each elementary leg and the J_z of each bound state, in
C     the order of the helicity matrix of the physical process (as the
C     tree-level output and the FKS Born). The constituent helicities are
C     summed over; as in MadLoop, a configuration is not averaged over the
C     initial helicities, so the configurations add up to ONIA_HELAVG
C     times the unselected result.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), ANS(0:3,0:*)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER USERHEL
      COMMON/%(proc_prefix)sUSERCHOICE/USERHEL
      INCLUDE 'nsquaredSO.inc'
      INTEGER RET_CODE_H,RET_CODE_T,RET_CODE_U
      %(real_dp_format)s ACCURACY(0:NSQUAREDSO)
      COMMON/%(proc_prefix)sACC/ACCURACY,RET_CODE_H,RET_CODE_T,RET_CODE_U
      INTEGER ML_GET_RET_CODE_LIBRARY, SET_RET_CODE_U
      INTEGER LIB
      LOGICAL WARNED
      DATA WARNED/.FALSE./
      SAVE WARNED
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      LOGICAL FPE_IN_DP_REDUCTION, FPE_IN_QP_REDUCTION
      COMMON/%(proc_prefix)sFPE_IN_REDUCTION/FPE_IN_DP_REDUCTION,
     &  FPE_IN_QP_REDUCTION
      LOGICAL FAILED_WARNED
      DATA FAILED_WARNED/.FALSE./
      SAVE FAILED_WARNED
## if(LoopInduced){
      LOGICAL POLE_WARNED
      DATA POLE_WARNED/.FALSE./
      SAVE POLE_WARNED
## }
      INTEGER I
## if(OniaPwave){
      %(real_dp_format)s P_REST(0:3,NEXTERNAL_PHYS)
      LOGICAL PW_REFUSED, PW_WARNED
      COMMON/%(proc_prefix)sPW_REFUSED/PW_REFUSED
      DATA PW_WARNED/.FALSE./
      SAVE PW_WARNED
## }
## if(OniaNRQCD){
C     (OniaNRQCDCounterterm and OniaNRQCDScale: the NRQCD counterterm)
      INCLUDE 'MadLoopParams.inc'
      LOGICAL %(proc_prefix)sONIA_NRQCD_CT_SUSPENDED
      %(real_dp_format)s %(proc_prefix)sONIA_NRQCD_SCALE
## }
      INCLUDE 'onia_loop_data.inc'
C     A physical helicity configuration (SLOOPMATRIXHEL): the J_z of each
C     bound state (ONIA_SELECT_JZ) and the helicities of the other legs
C     (ONIA_OTHERS_SEL); a J_z selection of the user is kept aside
      INTEGER HEL_PHYS, IL, JZSEL(1), JZMASK_USER(ONIA_NONIA), NDIM_HEL
      HEL_PHYS=USERHEL
      IF (HEL_PHYS.NE.-1) THEN
        IF (HEL_PHYS.LT.1.OR.HEL_PHYS.GT.ONIA_PHYS_NCOMB) THEN
          WRITE(*,*) 'ERROR:: SLOOPMATRIXHEL: helicity configuration',
     &     HEL_PHYS,' out of range (1 to',ONIA_PHYS_NCOMB,')'
          STOP 1
        ENDIF
        CALL %(proc_prefix)sONIA_JZ_MASK(.FALSE.,JZMASK_USER)
        DO IL=1,ONIA_NPHYS
          IF (ONIA_PHYS_LEG(IL).LT.0) THEN
            JZSEL(1)=ONIA_PHYS_HEL(IL,HEL_PHYS)
            CALL %(proc_prefix)sONIA_SELECT_JZ(-ONIA_PHYS_LEG(IL),1,JZSEL)
          ENDIF
        ENDDO
        CALL %(proc_prefix)sONIA_OTHERS_SEL(.TRUE.,
     &   ONIA_PHYS_OTHERS(HEL_PHYS))
C       MadLoop sums over the selected constituent configurations
        USERHEL=-1
      ENDIF
## if(OniaPwave){
C     a P-wave bound state almost at rest put exactly at rest
      CALL %(proc_prefix)sONIA_PW_NEAR_REST(P_PHYS,P_REST)
      CALL %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_REST,P)
      PW_REFUSED=.FALSE.
## } else {
      CALL %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
## }
      CALL %(proc_prefix)sSLOOPMATRIX_CONSTITUENTS(P,ANS)
## if(LoopInduced){
## if(OniaPwave2){
C     Two P-wave bound states: the loop-induced amplitude A = a1/eps + a0
C     (each projected amplitude) has the infrared pole of the soft
C     dipole-dipole exchange between the two pairs (He, Kniehl, Wang,
C     arXiv:1809.07993; with S-wave colour-octet pairs, which NRQCD
C     absorbs). ANS(1) = |a0|^2 is the MS-bar subtracted |M|^2 at the NRQCD
C     scale mu_R, ANS(2) = 2 Re(a1 a0*) and ANS(3) = |a1|^2; at the NRQCD
C     scale mu_L, |a0 - a1 L|^2 = ANS(1) - L ANS(2) + L^2 ANS(3), L =
C     ln(mu_R^2/mu_L^2) (docs/onia_loop.md)
      IF (.NOT.POLE_WARNED.AND.ALL(QREST.EQ.0D0)) THEN
        WRITE(*,*) 'INFO:: bound states, loop-induced process with two',
     &   ' P-wave bound states: its amplitude has the infrared pole of',
     &   ' the dipole-dipole exchange; ANS(1) is the MS-bar subtracted',
     &   ' |M|^2 at the NRQCD scale mu_R, ANS(2:3) its poles (at mu_L:',
     &   ' ANS(1)-L*ANS(2)+L**2*ANS(3), L=ln(mu_R^2/mu_L^2)).'
        POLE_WARNED=.TRUE.
      ENDIF
## } else {
C     A loop-induced amplitude is finite at threshold: poles that do not
C     vanish (beyond the accuracy) come from a tree-level amplitude, whose
C     divergent one-loop amplitude [sqrvirt=QCD] then squares ([virt=QCD]
C     gives its virtual), or from a soft gluon that turns the P-wave state
C     into an S wave with a tree-level amplitude, e.g. u u~ > Jpsi(1|3P18)
C     through a Z boson. (With a relative momentum, a diagnostic, the
C     soft exchange of a P-wave pair with the other pairs has a pole.)
      IF ((ABS(ANS(2,0)).GT.1D-6*ABS(ANS(1,0)).OR.
     &  ABS(ANS(3,0)).GT.1D-6*ABS(ANS(1,0))).AND..NOT.POLE_WARNED
     &  .AND.ALL(QREST.EQ.0D0)) THEN
        WRITE(*,*) 'WARNING:: bound states, loop-induced process: the',
     &   ' poles of the result do not vanish (',ANS(2,0)/ANS(1,0),
     &   ANS(3,0)/ANS(1,0),' of the finite part): the process has a',
     &   ' tree-level amplitude (use [virt=QCD] for its virtual), or a',
     &   ' soft gluon turns its P-wave state into an S wave that has one.'
        POLE_WARNED=.TRUE.
      ENDIF
## }
## }
C     At threshold only TIRust (MLReductionLib=9) reduces the integrals
C     reliably. The other libraries can return wrong values that pass
C     MadLoop's stability tests (the Gram determinants vanish and the
C     Coulomb-exchange propagators are linearly dependent), so a result
C     they give is reported unstable (H=4, U=0) whatever its accuracy.
C     With a relative momentum (diagnostic) the integrals are ordinary ones,
C     and without coloured constituents (leptonia) no QCD loop holds both
C     constituents of a bound state.
## if(OniaPwave) {
C     A P wave: the other libraries also miss the integrals of its doubled
C     lines (ONIA_PW_DOUBLED, TIRust only) at any relative momentum.
      IF ((RET_CODE_H.EQ.2.OR.RET_CODE_H.EQ.3)
     &  .AND.ONIA_THRESHOLD_LOOPS) THEN
## } else {
      IF ((RET_CODE_H.EQ.2.OR.RET_CODE_H.EQ.3).AND.ALL(QREST.EQ.0D0)
     &  .AND.ONIA_THRESHOLD_LOOPS) THEN
## }
        LIB=ML_GET_RET_CODE_LIBRARY()
        IF (LIB.NE.9) THEN
          IF (.NOT.WARNED) THEN
            WRITE(*,*) 'WARNING:: bound states at threshold: only',
     &       ' TIRust (MLReductionLib=9) is reliable; the results of',
     &       ' library',LIB,' are reported unstable.'
            WARNED=.TRUE.
          ENDIF
          RET_CODE_H=4
          RET_CODE_U=SET_RET_CODE_U(LIB,.FALSE.,.FALSE.)
        ENDIF
      ENDIF
## if(OniaPwave){
C     An integral with a doubled line that TIRust refuses is missing from
C     the evaluation, which is then reported unstable whatever the mode
C     (CTModeRun). Each refusal also sets the flags of a failed reduction,
C     which MadLoop clears when it changes library or precision: a double
C     precision refusal says nothing on a result from quadruple precision.
      IF (PW_REFUSED.AND.(FPE_IN_DP_REDUCTION.OR.FPE_IN_QP_REDUCTION)) THEN
        IF (.NOT.PW_WARNED) THEN
          WRITE(*,*) 'WARNING:: P-wave bound state: TIRust refuses',
     &     ' some integrals with a doubled line at this point. Their',
     &     ' contribution is missing; the result is reported unstable.'
          PW_WARNED=.TRUE.
        ENDIF
        RET_CODE_H=4
        DO I=0,NSQUAREDSO
          ACCURACY(I)=1D0
        ENDDO
      ENDIF
## }
C     A failed reduction (an integral TIRust refuses, or a
C     floating-point exception) leaves its integrals out of the
C     result. MadLoop's stability tests (CTModeRun=-1) then try the
C     next library or quadruple precision, and report the point
C     unstable if none succeeds. The forced modes (CTModeRun=1 or 4)
C     and the initialisation points run no test: the incomplete result
C     is reported unstable here. The flags are those of the evaluation
C     returned (MadLoop clears them when it changes library or
C     precision).
      IF ((FPE_IN_DP_REDUCTION.OR.FPE_IN_QP_REDUCTION)
     &  .AND.RET_CODE_H.NE.4) THEN
        IF (.NOT.FAILED_WARNED) THEN
          WRITE(*,*) 'WARNING:: bound states: the reduction of',
     &     ' some loop integrals failed (TIRust refuses some at',
     &     ' this point). Their contribution is missing; the result',
     &     ' is reported unstable.'
          FAILED_WARNED=.TRUE.
        ENDIF
        RET_CODE_H=4
        RET_CODE_U=SET_RET_CODE_U(ML_GET_RET_CODE_LIBRARY(),.FALSE.,
     &   .FALSE.)
        DO I=0,NSQUAREDSO
          ACCURACY(I)=1D0
        ENDDO
      ENDIF
## if(OniaNRQCD){
C     P-wave bound states: with OniaNRQCDCounterterm (MadLoopParams.dat)
C     the MS-bar NRQCD counterterm ONIA_NRQCD_CT at the NRQCD scale
C     OniaNRQCDScale added (ONIA_ADD_NRQCD_CT): of the poles that the real
C     emission does not cancel (the i pi part of the P -> S
C     terms, and the dipole-dipole exchange of two P-wave states), of the
C     whole pole of a loop-induced process; with the J_z and helicities
C     selected, before a selected configuration is scaled; not within
C     SLOOPMATRIX_NRQCD, which adds it at its own scale
      IF (OniaNRQCDCounterterm.AND.
     &  .NOT.%(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(.FALSE.,.FALSE.)) THEN
        CALL %(proc_prefix)sONIA_ADD_NRQCD_CT(P_PHYS,
     &   %(proc_prefix)sONIA_NRQCD_SCALE(),ANS)
      ENDIF
## }
      IF (HEL_PHYS.NE.-1) THEN
C       As MadLoop's SLOOPMATRIXHEL and the tree-level SMATRIXHEL: one
C       configuration is not averaged over the initial helicities (the
C       configurations add up to ONIA_HELAVG times the unselected result)
        CALL %(proc_prefix)sGET_ANSWER_DIMENSION(NDIM_HEL)
        DO I=0,NDIM_HEL
          DO IL=0,3
            ANS(IL,I)=ANS(IL,I)*ONIA_HELAVG
          ENDDO
        ENDDO
        CALL %(proc_prefix)sONIA_JZ_MASK(.TRUE.,JZMASK_USER)
        CALL %(proc_prefix)sONIA_OTHERS_SEL(.TRUE.,0)
C       as MadLoop's SLOOPMATRIXHEL, which leaves USERHEL set
        USERHEL=HEL_PHYS
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sONIA_MASSES(CMASS)
C     The masses of the constituent legs
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_dp_format)s ZERO
      PARAMETER (ZERO=0D0)
      %(real_dp_format)s CMASS(NEXTERNAL)
      INCLUDE 'coupl.inc'
%(onia_dp_masses)s
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_MASSES(CMASS)
C     The masses of the constituent legs, in quadruple precision
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_mp_format)s ZERO
      PARAMETER (ZERO=0.0E0_16)
      %(real_mp_format)s CMASS(NEXTERNAL)
      INCLUDE 'mp_coupl_same_name.inc'
%(onia_mp_masses)s
      END

      SUBROUTINE %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
C     The momenta of the constituent legs: r_i K for the constituents of
C     a bound state of momentum K (r_i = m_i/(m1+m2), exactly 1/2 for
C     equal masses, so both constituents carry the same momentum bit for
C     bit), the other momenta copied.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), P(0:3,NEXTERNAL)
      %(real_dp_format)s CMASS(NEXTERNAL), FRAC, QLAB(0:3)
      INTEGER I, PARTNER, K
      INCLUDE 'onia_loop_data.inc'
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
      DO I=1,NEXTERNAL
        PARTNER=ONIA_PARTNER(I)
        IF (PARTNER.EQ.0) THEN
          FRAC=1D0
        ELSE
          FRAC=CMASS(I)/(CMASS(I)+CMASS(PARTNER))
        ENDIF
        P(0:3,I)=FRAC*P_PHYS(0:3,ONIA_MAPPING(I))
      ENDDO
C     A relative momentum of the constituents (diagnostic, see
C     ONIA_SET_RELATIVE_MOMENTUM): +-q, q the rest-frame vector QREST
C     boosted to the frame of the bound state
      IF (ANY(QREST.NE.0D0)) THEN
        DO K=1,ONIA_NONIA
          CALL %(proc_prefix)sONIA_BOOST_REST_VECTOR(
     &     P_PHYS(0,ONIA_MAPPING(ONIA_Q1(K))),QREST,QLAB)
          P(0:3,ONIA_Q1(K))=P(0:3,ONIA_Q1(K))+QLAB(0:3)
          P(0:3,ONIA_Q2(K))=P(0:3,ONIA_Q2(K))-QLAB(0:3)
        ENDDO
      ENDIF
      END

## if(OniaPwave){
      SUBROUTINE %(proc_prefix)sONIA_PW_NEAR_REST(P_IN,P_OUT)
C     P_OUT: the physical momenta P_IN, with every P-wave bound state almost
C     at rest (0 < |p| < 1E-6 E: e.g. the rounding of a boost to its rest
C     frame) put exactly at rest. All momenta are boosted to its rest frame,
C     then its 3-momentum is set to 0 (its mass kept). Near rest the
C     helicity basis of its constituent spinors turns with the relative
C     momentum like 1/|p|: the derivative of a P wave then loses
C     eps_mach E/|p| in the cancellation between projector and amplitudes
C     (chi_c0 > g g: 15%% at |p| = 1E-15 E, 1E-4 at 1E-12 E). Exactly at rest
C     the spinors have a fixed axis. The results summed over the
C     polarisations are Lorentz invariant, and the J_z axis of such a state
C     (its direction of flight) would be the rounding of its momentum.
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_IN(0:3,NEXTERNAL_PHYS), P_OUT(0:3,NEXTERNAL_PHYS)
      INCLUDE 'onia_loop_data.inc'
      %(real_dp_format)s B(3), B2, G, BP, F, PV2, Q(0:3)
      INTEGER K, I, J
      P_OUT(0:3,1:NEXTERNAL_PHYS)=P_IN(0:3,1:NEXTERNAL_PHYS)
      DO K=1,ONIA_NONIA
        IF (ONIA_L(K).NE.1) CYCLE
        I=ONIA_MAPPING(ONIA_Q1(K))
        PV2=P_OUT(1,I)**2+P_OUT(2,I)**2+P_OUT(3,I)**2
        IF (PV2.EQ.0D0.OR.PV2.GE.(1D-6*P_OUT(0,I))**2) CYCLE
        B(1:3)=-P_OUT(1:3,I)/P_OUT(0,I)
        B2=B(1)**2+B(2)**2+B(3)**2
        G=1D0/SQRT(1D0-B2)
        DO J=1,NEXTERNAL_PHYS
          IF (J.EQ.I) CYCLE
C         (G-1)/B2 = G^2/(G+1), exact for a tiny velocity
          BP=B(1)*P_OUT(1,J)+B(2)*P_OUT(2,J)+B(3)*P_OUT(3,J)
          F=G**2/(G+1D0)*BP+G*P_OUT(0,J)
          Q(0)=G*(P_OUT(0,J)+BP)
          Q(1:3)=P_OUT(1:3,J)+F*B(1:3)
          P_OUT(0:3,J)=Q(0:3)
        ENDDO
        P_OUT(0,I)=SQRT(P_OUT(0,I)**2-PV2)
        P_OUT(1:3,I)=0D0
      ENDDO
      END

## }
      SUBROUTINE %(proc_prefix)sONIA_SET_RELATIVE_MOMENTUM(Q)
C     Diagnostic: give the constituents of every bound state the relative
C     momentum +-Q (a 3-vector in the rest frame of the bound state, which
C     must then have the mass 2 sqrt(m^2+Q^2), equal constituent masses).
C     The default, Q = 0, is the zero relative momentum of the projection.
C     Used to check the threshold integrals by extrapolating v -> 0 with
C     the Coulomb singularity separated (tools/onia_loop_check.py).
      IMPLICIT NONE
      %(real_dp_format)s Q(3)
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      QREST(1:3)=Q(1:3)
      END

      BLOCK DATA %(proc_prefix)sONIA_RELMOM_DEFAULT
      IMPLICIT NONE
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      DATA QREST/3*0D0/
      END

      SUBROUTINE %(proc_prefix)sONIA_BOOST_REST_VECTOR(K,Q,QLAB)
C     The 4-vector (0,Q) of the rest frame of K boosted to the frame of K
      IMPLICIT NONE
      %(real_dp_format)s K(0:3), Q(3), QLAB(0:3), M, BQ, G
      M=SQRT(K(0)**2-K(1)**2-K(2)**2-K(3)**2)
      BQ=(K(1)*Q(1)+K(2)*Q(2)+K(3)*Q(3))/M
      G=BQ/(K(0)+M)
      QLAB(0)=BQ
      QLAB(1:3)=Q(1:3)+G*K(1:3)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_BOOST_REST_VECTOR(K,Q,QLAB)
C     The 4-vector (0,Q) of the rest frame of K boosted to the frame of K
      IMPLICIT NONE
      %(real_mp_format)s K(0:3), Q(3), QLAB(0:3), M, BQ, G
      M=SQRT(K(0)**2-K(1)**2-K(2)**2-K(3)**2)
      BQ=(K(1)*Q(1)+K(2)*Q(2)+K(3)*Q(3))/M
      G=BQ/(K(0)+M)
      QLAB(0)=BQ
      QLAB(1:3)=Q(1:3)+G*K(1:3)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
C     The momenta of the constituent legs, in quadruple precision
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_mp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), P(0:3,NEXTERNAL)
      %(real_mp_format)s CMASS(NEXTERNAL), FRAC, QLAB(0:3), QMP(3)
      INTEGER I, PARTNER, K
      INCLUDE 'onia_loop_data.inc'
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      DO I=1,NEXTERNAL
        PARTNER=ONIA_PARTNER(I)
        IF (PARTNER.EQ.0) THEN
          FRAC=1.0E0_16
        ELSE
          FRAC=CMASS(I)/(CMASS(I)+CMASS(PARTNER))
        ENDIF
        P(0:3,I)=FRAC*P_PHYS(0:3,ONIA_MAPPING(I))
      ENDDO
      IF (ANY(QREST.NE.0D0)) THEN
        QMP(1:3)=QREST(1:3)
        DO K=1,ONIA_NONIA
          CALL %(proc_prefix)sMP_ONIA_BOOST_REST_VECTOR(
     &     P_PHYS(0,ONIA_MAPPING(ONIA_Q1(K))),QMP,QLAB)
          P(0:3,ONIA_Q1(K))=P(0:3,ONIA_Q1(K))+QLAB(0:3)
          P(0:3,ONIA_Q2(K))=P(0:3,ONIA_Q2(K))-QLAB(0:3)
        ENDDO
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PHYSICAL_MOMENTA(P,P_PHYS)
C     The physical momenta (a bound state carries the sum of the momenta
C     of its constituents), in quadruple precision
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_mp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), P(0:3,NEXTERNAL)
      INTEGER I
      INCLUDE 'onia_loop_data.inc'
      P_PHYS(0:3,1:NEXTERNAL_PHYS)=0.0E0_16
      DO I=1,NEXTERNAL
        P_PHYS(0:3,ONIA_MAPPING(I))=P_PHYS(0:3,ONIA_MAPPING(I))+P(0:3,I)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_IMPROVE_PS_POINT_PRECISION(KEEP_OFFSHELL_MASS, P)
C     The precision improvement of a phase-space point with bound states,
C     in place of MadLoop's generic one (which can fail for a bound state at
C     rest). TIRust recognises the degenerate Coulomb-exchange integrals at
C     the precision of its inputs, so the momenta must be exactly on shell
C     with the masses the loops use (the double-precision squared masses,
C     MP_ONIA_MASSES) and conserve momentum: the physical final-state
C     particles are put on their mass shell (keeping their 3-momenta; a
C     bound state of mass m1+m2), one initial momentum is rebuilt along
C     its original direction (the one moving toward -z) and the other one
C     is the rest of the final momenta, and the bound states are split
C     again into their constituents at zero relative momentum.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS, NINCOMING
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      PARAMETER (NINCOMING=%(nincoming)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      LOGICAL KEEP_OFFSHELL_MASS(NEXTERNAL)
      %(real_mp_format)s P_PHYS(0:3,NEXTERNAL_PHYS)
      LOGICAL KEEP_PHYS(NEXTERNAL_PHYS)
      %(real_mp_format)s CMASS(NEXTERNAL), PMASS(NEXTERNAL_PHYS)
      %(real_mp_format)s PF(0:3), NDIR(3), A, C, E0, DEN, DISC, KMOM
      %(real_mp_format)s K1, K2
      INTEGER I, IR, IT
      INCLUDE 'onia_loop_data.inc'
      %(real_dp_format)s QREST(3)
      COMMON/%(proc_prefix)sONIA_RELMOM/QREST
      DO I=1,NEXTERNAL
        KEEP_PHYS(ONIA_MAPPING(I))=KEEP_OFFSHELL_MASS(I)
      ENDDO
      CALL %(proc_prefix)sMP_ONIA_PHYSICAL_MOMENTA(P,P_PHYS)
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      PMASS(1:NEXTERNAL_PHYS)=0.0E0_16
      DO I=1,NEXTERNAL
        IF (ONIA_PARTNER(I).NE.0.AND.ANY(QREST.NE.0D0)) THEN
C         the diagnostic relative momentum: 2 sqrt(m^2+q^2)
          PMASS(ONIA_MAPPING(I))=PMASS(ONIA_MAPPING(I))+SQRT(CMASS(I)**2
     &     +REAL(QREST(1),16)**2+REAL(QREST(2),16)**2+REAL(QREST(3),16)**2)
        ELSE
          PMASS(ONIA_MAPPING(I))=PMASS(ONIA_MAPPING(I))+CMASS(I)
        ENDIF
      ENDDO
      PF(0:3)=0.0E0_16
      DO I=NINCOMING+1,NEXTERNAL_PHYS
        IF (.NOT.KEEP_PHYS(I)) THEN
          P_PHYS(0,I)=SQRT(PMASS(I)**2+P_PHYS(1,I)**2+P_PHYS(2,I)**2
     &     +P_PHYS(3,I)**2)
        ENDIF
        PF(0:3)=PF(0:3)+P_PHYS(0:3,I)
      ENDDO
      IF (NINCOMING.EQ.1) THEN
## if(OniaInitial){
C       a decaying bound state: on its mass shell m1+m2 at the QP rounding,
C       so that its constituents are exactly at threshold for TIRust
        CALL %(proc_prefix)sMP_ONIA_DECAY_ON_SHELL(P_PHYS,PMASS,PF)
## } else {
        P_PHYS(0:3,1)=PF(0:3)
## }
      ELSE
C       One beam (R) keeps its direction exactly and the other one (T)
C       takes the residue of the final momenta (a transverse momentum at
C       their double-precision rounding). R is the beam moving toward -z,
C       so that a massless one along -z stays exactly on the axis: the
C       dual-number HELAS of P-wave outputs took p0+p3 of a massless
C       spinor as a cancelling sum (now from p+ p- = pT^2), and that
C       residue on the beam scaled the virtual by pt^2/((p0+p3)(p0-p3)),
C       of order 1 in quadruple precision. MadLoop's generic improvement
C       also puts the residue on the beam with pz > 0.
        IR=1
        K1=SQRT(P_PHYS(1,1)**2+P_PHYS(2,1)**2+P_PHYS(3,1)**2)
        K2=SQRT(P_PHYS(1,2)**2+P_PHYS(2,2)**2+P_PHYS(3,2)**2)
        IF (K1.GT.0.0E0_16.AND.K2.GT.0.0E0_16) THEN
          IF (P_PHYS(3,2)/K2.LT.P_PHYS(3,1)/K1) IR=2
        ENDIF
        IT=3-IR
        KMOM=SQRT(P_PHYS(1,IR)**2+P_PHYS(2,IR)**2+P_PHYS(3,IR)**2)
        IF (KMOM.GT.0.0E0_16) THEN
          NDIR(1:3)=P_PHYS(1:3,IR)/KMOM
C         pR = (sqrt(k^2+mR^2), k n) with (PF-pR)^2 = mT^2: the root
C         nearer the input |pR| (both are positive only when both massive
C         beams move along n)
          E0=PF(0)
          C=PF(1)*NDIR(1)+PF(2)*NDIR(2)+PF(3)*NDIR(3)
          A=(E0**2-PF(1)**2-PF(2)**2-PF(3)**2
     &     +PMASS(IR)**2-PMASS(IT)**2)/2.0E0_16
          DEN=E0**2-C**2
          DISC=A**2-DEN*PMASS(IR)**2
          IF (DEN.GT.0.0E0_16.AND.DISC.GE.0.0E0_16) THEN
            K1=(A*C+E0*SQRT(DISC))/DEN
            K2=(A*C-E0*SQRT(DISC))/DEN
            IF (K2.GT.0.0E0_16.AND.ABS(K2-KMOM).LT.ABS(K1-KMOM)) K1=K2
            KMOM=K1
            P_PHYS(0,IR)=SQRT(KMOM**2+PMASS(IR)**2)
            P_PHYS(1:3,IR)=KMOM*NDIR(1:3)
            P_PHYS(0:3,IT)=PF(0:3)-P_PHYS(0:3,IR)
          ENDIF
        ENDIF
      ENDIF
      CALL %(proc_prefix)sMP_ONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
      END
## if(OniaInitial){

      SUBROUTINE %(proc_prefix)sMP_ONIA_DECAY_ON_SHELL(P_PHYS,PMASS,PF)
C     The momenta of a decay of a bound state, in quadruple precision: the
C     decaying state keeps its 3-momentum and gets the energy of its mass
C     PMASS(1) = m1+m2, so that P^2 = (m1+m2)^2 and its constituents P/2 are
C     at threshold at the QP rounding (a sum of the final momenta misses it
C     by the rounding of their double-precision inputs, which TIRust's QP
C     pass takes as a distance from threshold). The final momenta (on shell,
C     summing to PF) are rescaled in their rest frame to the energy m1+m2,
C     then boosted to the frame of the decaying state, so that they conserve
C     momentum. A decaying state at rest stays exactly at rest.
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_mp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), PMASS(NEXTERNAL_PHYS), PF(0:3)
      %(real_mp_format)s BF(3), BI(3), K(0:3,NEXTERNAL_PHYS), K2(NEXTERNAL_PHYS)
      %(real_mp_format)s XI, TOT, DTOT, E, STEP, PIN(0:3), ONE
      PARAMETER (ONE=1.0E0_16)
      INTEGER I, IT
      PIN(1:3)=P_PHYS(1:3,1)
      PIN(0)=SQRT(PMASS(1)**2+PIN(1)**2+PIN(2)**2+PIN(3)**2)
      BF(1:3)=PF(1:3)/PF(0)
      BI(1:3)=PIN(1:3)/PIN(0)
C     the final momenta in their rest frame
      DO I=2,NEXTERNAL_PHYS
        CALL %(proc_prefix)sMP_ONIA_BOOST(P_PHYS(0,I),-BF,K(0,I))
        K2(I)=K(1,I)**2+K(2,I)**2+K(3,I)**2
      ENDDO
C     their 3-momenta scaled by XI: sum_i sqrt(m_i^2+XI^2 k_i^2) = m1+m2
      XI=ONE
      DO IT=1,100
        TOT=0.0E0_16
        DTOT=0.0E0_16
        DO I=2,NEXTERNAL_PHYS
          E=SQRT(PMASS(I)**2+XI**2*K2(I))
          TOT=TOT+E
          IF (E.GT.0.0E0_16) DTOT=DTOT+XI*K2(I)/E
        ENDDO
        IF (DTOT.LE.0.0E0_16) EXIT
        STEP=(TOT-PMASS(1))/DTOT
        XI=XI-STEP
        IF (ABS(STEP).LE.4.0E0_16*EPSILON(ONE)*ABS(XI)) EXIT
      ENDDO
      DO I=2,NEXTERNAL_PHYS
        K(1:3,I)=XI*K(1:3,I)
        K(0,I)=SQRT(PMASS(I)**2+XI**2*K2(I))
        CALL %(proc_prefix)sMP_ONIA_BOOST(K(0,I),BI,P_PHYS(0,I))
      ENDDO
      P_PHYS(0:3,1)=PIN(0:3)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_BOOST(P,B,Q)
C     Q: the 4-vector P boosted with the velocity B (a 3-vector; B = 0
C     gives P itself)
      IMPLICIT NONE
      %(real_mp_format)s P(0:3), B(3), Q(0:3), B2, G, BP, F
      B2=B(1)**2+B(2)**2+B(3)**2
      IF (B2.EQ.0.0E0_16) THEN
        Q(0:3)=P(0:3)
        RETURN
      ENDIF
      G=1.0E0_16/SQRT(1.0E0_16-B2)
      BP=B(1)*P(1)+B(2)*P(2)+B(3)*P(3)
C     (G-1)/B2 = G^2/(G+1), exact for a tiny velocity
      F=G**2/(G+1.0E0_16)*BP+G*P(0)
      Q(0)=G*(P(0)+BP)
      Q(1:3)=P(1:3)+F*B(1:3)
      END
## }

## if(not OniaPwave){
      SUBROUTINE %(proc_prefix)sONIA_LOOP_PROJ(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a bound state (as ONIA_PROJ of the tree-level
C     output): the weight of the constituent helicities NHEL1 (particle,
C     momentum P1) and NHEL2 (antiparticle, P2) in the state of spin SPIN
C     and polarisation NHEL3 (momentum P3, mass M3).
      USE ALOHA_OBJECT
      IMPLICIT NONE
      %(real_dp_format)s P1(0:3), P2(0:3), P3(0:3), M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      %(complex_dp_format)s PROJ
      TYPE(ALOHA) FI, FO, VC
      %(complex_dp_format)s CI, TMP
      PARAMETER (CI=(0D0,1D0))
      CALL IXXXXX(P1,M1,NHEL1,+1,1,FI)
      CALL OXXXXX(P2,M2,NHEL2,-1,1,FO)
      IF (SPIN.EQ.0) THEN
        TMP = -FI%%W(1)*FO%%W(1)-FI%%W(2)*FO%%W(2)+FI%%W(3)*FO%%W(3)
     &        +FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL VXXXXX(P3,M3,NHEL3,+1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5D0/SQRT(2D0*M1*M2)*TMP
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LOOP_PROJ(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a bound state, in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      %(real_mp_format)s P1(0:3), P2(0:3), P3(0:3), M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      %(complex_mp_format)s PROJ
      TYPE(MP_ALOHA) FI, FO, VC
      %(complex_mp_format)s CI, TMP
      PARAMETER (CI=(0.0E0_16,1.0E0_16))
      CALL MP_IXXXXX(P1,M1,NHEL1,+1,1,FI)
      CALL MP_OXXXXX(P2,M2,NHEL2,-1,1,FO)
      IF (SPIN.EQ.0) THEN
        TMP = -FI%%W(1)*FO%%W(1)-FI%%W(2)*FO%%W(2)+FI%%W(3)*FO%%W(3)
     &        +FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL MP_VXXXXX(P3,M3,NHEL3,+1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5E0_16/SQRT(2.0E0_16*M1*M2)*TMP
      END

## if(OniaInitial){

      SUBROUTINE %(proc_prefix)sONIA_LOOP_PROJ_IN(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a decaying (initial-state) bound state,
C     as ONIA_PROJ_IN of the tree-level output. The amplitude
C     carries u(p1) and vbar(p2) of the incoming constituents; the
C     projector is ubar(p1) Gamma' v(p2)/(2 sqrt(2 m1 m2)), with
C     Gamma' = gamma0 Gamma^+ gamma0: -gamma5 for spin 0, an
C     incoming polarisation for spin 1.
      USE ALOHA_OBJECT
      IMPLICIT NONE
      %(real_dp_format)s P1(0:3), P2(0:3), P3(0:3), M1, M2, M3
      %(complex_dp_format)s TMP
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      %(complex_dp_format)s PROJ
      TYPE(ALOHA) FI, FO, VC
      %(complex_dp_format)s CI
      PARAMETER (CI=(0D0,1D0))
      CALL OXXXXX(P1,M1,NHEL1,+1,1,FO)
      CALL IXXXXX(P2,M2,NHEL2,-1,1,FI)
      IF (SPIN.EQ.0) THEN
        TMP = FI%%W(1)*FO%%W(1)+FI%%W(2)*FO%%W(2)-FI%%W(3)*FO%%W(3)
     &        -FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL VXXXXX(P3,M3,NHEL3,-1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5D0/SQRT(2D0*M1*M2)*TMP
      END
## }

## if(OniaInitial){

      SUBROUTINE %(proc_prefix)sMP_ONIA_LOOP_PROJ_IN(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a decaying (initial-state) bound state
C     in quadruple precision, as ONIA_PROJ_IN of the tree-level output. The amplitude
C     carries u(p1) and vbar(p2) of the incoming constituents; the
C     projector is ubar(p1) Gamma' v(p2)/(2 sqrt(2 m1 m2)), with
C     Gamma' = gamma0 Gamma^+ gamma0: -gamma5 for spin 0, an
C     incoming polarisation for spin 1.
      USE ALOHA_OBJECT
      IMPLICIT NONE
      %(real_mp_format)s P1(0:3), P2(0:3), P3(0:3), M1, M2, M3
      %(complex_mp_format)s TMP
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      %(complex_mp_format)s PROJ
      TYPE(MP_ALOHA) FI, FO, VC
      %(complex_mp_format)s CI
      PARAMETER (CI=(0.0E0_16,1.0E0_16))
      CALL MP_OXXXXX(P1,M1,NHEL1,+1,1,FO)
      CALL MP_IXXXXX(P2,M2,NHEL2,-1,1,FI)
      IF (SPIN.EQ.0) THEN
        TMP = FI%%W(1)*FO%%W(1)+FI%%W(2)*FO%%W(2)-FI%%W(3)*FO%%W(3)
     &        -FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL MP_VXXXXX(P3,M3,NHEL3,-1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5E0_16/SQRT(2.0E0_16*M1*M2)*TMP
      END
## }

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_BORN_AMPS(P,NHEL,H,IC)
C     The Born amplitudes (AMP) of the constituent helicity configuration
C     NHEL, without the counterterms
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NBORNAMPS, NWAVEFUNCS
      PARAMETER (NEXTERNAL=%(nexternal)d, NBORNAMPS=%(nbornamps)d)
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d)
      %(real_dp_format)s ZERO
      PARAMETER (ZERO=0D0)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL), H
      INTEGER FLAVOR(NEXTERNAL)
      DATA FLAVOR /NEXTERNAL*1/
      INCLUDE 'coupl.inc'
      %(complex_dp_format)s AMP(NBORNAMPS)
      COMMON/%(proc_prefix)sAMPS/AMP
      TYPE(ALOHA) W(NWAVEFUNCS)
      COMMON/%(proc_prefix)sW/W
%(onia_born_calls)s
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_BORN_AMPS(P,NHEL,H,IC)
C     The Born amplitudes, in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NBORNAMPS, NWAVEFUNCS
      PARAMETER (NEXTERNAL=%(nexternal)d, NBORNAMPS=%(nbornamps)d)
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d)
      %(real_mp_format)s ZERO
      PARAMETER (ZERO=0.0E0_16)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL), H
      INTEGER FLAVOR(NEXTERNAL)
      DATA FLAVOR /NEXTERNAL*1/
      INCLUDE 'mp_coupl_same_name.inc'
      %(complex_mp_format)s AMP(NBORNAMPS)
      COMMON/%(proc_prefix)sMP_AMPS/AMP
      TYPE(MP_ALOHA) W(NWAVEFUNCS)
      COMMON/%(proc_prefix)sMP_W/W
%(onia_mp_born_calls)s
      END

      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     The spin projectors, the projected Born amplitudes, the effective
C     Born W(h) and the projected Born matrix element for the constituent
C     momenta P.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_dp_format)s AMP(NBORNAMPS)
      COMMON/%(proc_prefix)sAMPS/AMP
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s PROJW(ONIA_NJZT,NCOMB), PR, PRK
      %(complex_dp_format)s AMPH(NBORNAMPS,NCOMB)
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s TMP
      %(complex_dp_format)s JFLOW(ONIA_NFLOW), %(proc_prefix)sONIA_SANDWICH
      %(real_dp_format)s CMASS(NEXTERNAL), KQ(0:3), FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      INTEGER H, T, K, I, J, O, Q1, Q2
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The spin projectors of the constituent helicity configurations
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO T=1,ONIA_NJZT
          PR=(1D0,0D0)
          DO K=1,ONIA_NONIA
            Q1=ONIA_Q1(K)
            Q2=ONIA_Q2(K)
            KQ(0:3)=P(0:3,Q1)+P(0:3,Q2)
## if(OniaInitial){
            IF (ONIA_IN(K).EQ.1) THEN
            CALL %(proc_prefix)sONIA_LOOP_PROJ_IN(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0D0)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
            ELSE
## }
            CALL %(proc_prefix)sONIA_LOOP_PROJ(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0D0)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
## if(OniaInitial){
            ENDIF
## }
            PR=PR*PRK
          ENDDO
          PROJW(T,H)=PR
          IF (PR.NE.(0D0,0D0)) ACTIVE(H)=.TRUE.
        ENDDO
      ENDDO
C     The Born amplitudes of the constituent helicity configurations
      DO H=1,NCOMB
        IF (ACTIVE(H)) THEN
          DO I=1,NEXTERNAL
            NHEL(I)=ONIA_HELC(I,H)
          ENDDO
          CALL %(proc_prefix)sONIA_BORN_AMPS(P,NHEL,H,IC)
          AMPH(1:NBORNAMPS,H)=AMP(1:NBORNAMPS)
        ELSE
          AMPH(1:NBORNAMPS,H)=(0D0,0D0)
        ENDIF
      ENDDO
C     The projected Born amplitudes
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &     +PROJW(T,H)*AMPH(1:NBORNAMPS,H)
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=(0D0,0D0)
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=(0D0,0D0)
        ENDDO
      ENDIF
C     The effective Born of each constituent helicity configuration
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=(0D0,0D0)
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &     +DCONJG(PROJW(T,H))*BPROJ(1:NBORNAMPS,O,T)
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
      ENDDO
      DO H=1,NCOMB
        LIVE(H)=ANY(WEFF(1:NBORNAMPS,H).NE.(0D0,0D0))
      ENDDO
C     The projected Born matrix element, from the colour flows of the
C     projected Born amplitudes
      BORN2=0D0
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW)
          BORN2=BORN2+DBLE(%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW,
     &     ONIA_NFLOW,JFLOW,ONIA_NFLOW,ONIA_FCM_RE,ONIA_FCM_IM))
        ENDDO
      ENDDO
      BORN2=BORN2*FACT/DBLE(ONIA_IDEN)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     The effective Born W(h) for the constituent momenta P, in quadruple
C     precision
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_mp_format)s AMP(NBORNAMPS)
      COMMON/%(proc_prefix)sMP_AMPS/AMP
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s PROJW(ONIA_NJZT,NCOMB), PR, PRK, CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      %(complex_mp_format)s AMPH(NBORNAMPS,NCOMB)
      %(complex_mp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_mp_format)s CMASS(NEXTERNAL), KQ(0:3), FACT
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      INTEGER H, T, K, I, O, Q1, Q2
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO T=1,ONIA_NJZT
          PR=(1.0E0_16,0.0E0_16)
          DO K=1,ONIA_NONIA
            Q1=ONIA_Q1(K)
            Q2=ONIA_Q2(K)
            KQ(0:3)=P(0:3,Q1)+P(0:3,Q2)
## if(OniaInitial){
            IF (ONIA_IN(K).EQ.1) THEN
            CALL %(proc_prefix)sMP_ONIA_LOOP_PROJ_IN(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0.0E0_16)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
            ELSE
## }
            CALL %(proc_prefix)sMP_ONIA_LOOP_PROJ(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0.0E0_16)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
## if(OniaInitial){
            ENDIF
## }
            PR=PR*PRK
          ENDDO
          PROJW(T,H)=PR
          IF (PR.NE.CZERO) ACTIVE(H)=.TRUE.
        ENDDO
      ENDDO
      DO H=1,NCOMB
        IF (ACTIVE(H)) THEN
          DO I=1,NEXTERNAL
            NHEL(I)=ONIA_HELC(I,H)
          ENDDO
          CALL %(proc_prefix)sMP_ONIA_BORN_AMPS(P,NHEL,H,IC)
          AMPH(1:NBORNAMPS,H)=AMP(1:NBORNAMPS)
        ELSE
          AMPH(1:NBORNAMPS,H)=CZERO
        ENDIF
      ENDDO
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=CZERO
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &     +PROJW(T,H)*AMPH(1:NBORNAMPS,H)
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=CZERO
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=CZERO
        ENDDO
      ENDIF
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=CZERO
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &     +CONJG(PROJW(T,H))*BPROJ(1:NBORNAMPS,O,T)
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
      ENDDO
      DO H=1,NCOMB
        LIVE(H)=ANY(WEFF(1:NBORNAMPS,H).NE.CZERO)
      ENDDO
      END

## } else {
      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     A loop-induced process with bound states: the spin projectors
C     PROJW(T,H) of the constituent helicity configurations H on the J_z
C     combinations T of the bound states (zero for a T not selected with
C     ONIA_SELECT_JZ, or for other helicities of the other legs than those
C     SLOOPMATRIXHEL selects), the normalisation FACT of the colour
C     projectors and the LDMEs, for the constituent momenta P, and the
C     configurations that contribute (LIVE). MadLoop squares the loop
C     amplitudes of each helicity configuration alone; with bound states the
C     loop amplitudes of all constituent configurations are first projected
C     on each T (ONIA_LI_ADD), then squared (loop_matrix.f, ONIA_LI_COPY).
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_PROJ/PROJW,FACT
      %(complex_dp_format)s PR, PRK
      %(real_dp_format)s CMASS(NEXTERNAL), KQ(0:3)
      INTEGER H, T, K, Q1, Q2
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The J_z and the other helicities selected (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
C     The spin projectors of the constituent helicity configurations
      DO H=1,NCOMB
        LIVE(H)=.FALSE.
        DO T=1,ONIA_NJZT
          PROJW(T,H)=(0D0,0D0)
          IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
          IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
          PR=(1D0,0D0)
          DO K=1,ONIA_NONIA
            Q1=ONIA_Q1(K)
            Q2=ONIA_Q2(K)
            KQ(0:3)=P(0:3,Q1)+P(0:3,Q2)
## if(OniaInitial){
            IF (ONIA_IN(K).EQ.1) THEN
            CALL %(proc_prefix)sONIA_LOOP_PROJ_IN(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0D0)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
            ELSE
## }
            CALL %(proc_prefix)sONIA_LOOP_PROJ(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0D0)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
## if(OniaInitial){
            ENDIF
## }
            PR=PR*PRK
          ENDDO
          PROJW(T,H)=PR
          IF (PR.NE.(0D0,0D0)) LIVE(H)=.TRUE.
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     As ONIA_PREPARE of a loop-induced process, in quadruple precision
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_PROJ/PROJW,FACT
      %(complex_mp_format)s PR, PRK
      %(real_mp_format)s CMASS(NEXTERNAL), KQ(0:3)
      INTEGER H, T, K, Q1, Q2
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The J_z and the other helicities selected (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
C     The spin projectors of the constituent helicity configurations
      DO H=1,NCOMB
        LIVE(H)=.FALSE.
        DO T=1,ONIA_NJZT
          PROJW(T,H)=(0.0E0_16,0.0E0_16)
          IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
          IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
          PR=(1.0E0_16,0.0E0_16)
          DO K=1,ONIA_NONIA
            Q1=ONIA_Q1(K)
            Q2=ONIA_Q2(K)
            KQ(0:3)=P(0:3,Q1)+P(0:3,Q2)
## if(OniaInitial){
            IF (ONIA_IN(K).EQ.1) THEN
            CALL %(proc_prefix)sMP_ONIA_LOOP_PROJ_IN(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0.0E0_16)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
            ELSE
## }
            CALL %(proc_prefix)sMP_ONIA_LOOP_PROJ(P(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &       P(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KQ,
     &       SQRT(MAX(KQ(0)**2-KQ(1)**2-KQ(2)**2-KQ(3)**2,0.0E0_16)),
     &       ONIA_JZ(K,T),ONIA_S(K),PRK)
## if(OniaInitial){
            ENDIF
## }
            PR=PR*PRK
          ENDDO
          PROJW(T,H)=PR
          IF (PR.NE.(0.0E0_16,0.0E0_16)) LIVE(H)=.TRUE.
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_ADD(H,AMPL)
C     Adds the loop amplitudes AMPL(K,I) of the constituent helicity
C     configuration H (MadLoop's AMPL: the counterterm amplitudes, then the
C     loop groups), projected on each J_z combination T of the bound states,
C     to the projected amplitudes BL(K,I,O,T) of the signature O of the
C     helicities of the other legs (ONIA_OTHERS)
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_PROJ/PROJW,FACT
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      INTEGER T, O
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PROJW(T,H).EQ.(0D0,0D0)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +PROJW(T,H)*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LI_ADD(H,AMPL)
C     As ONIA_LI_ADD, in quadruple precision
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_PROJ/PROJW,FACT
      %(complex_mp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/BL
      INTEGER T, O
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PROJW(T,H).EQ.(0.0E0_16,0.0E0_16)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +PROJW(T,H)*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_COPY(IP,AMPL)
C     AMPL = sqrt(FACT) times the projected loop amplitudes of the IP-th
C     pair (O,T) of a signature of the other helicities and a J_z
C     combination (1 to ONIA_LI_NPROJ()): their square with MadLoop's colour
C     matrix of the loop amplitudes, summed over IP, is the loop-induced
C     matrix element of the bound states (before the average IDEN)
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER IP
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_PROJ/PROJW,FACT
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      INTEGER T, O
      O=MOD(IP-1,ONIA_NOTHERS)+1
      T=(IP-1)/ONIA_NOTHERS+1
      AMPL(1:3,1:NLOOPAMPS)=SQRT(FACT)*BL(1:3,1:NLOOPAMPS,O,T)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LI_COPY(IP,AMPL)
C     As ONIA_LI_COPY, in quadruple precision
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER IP
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PROJW(ONIA_NJZT,NCOMB)
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_PROJ/PROJW,FACT
      %(complex_mp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/BL
      INTEGER T, O
      O=MOD(IP-1,ONIA_NOTHERS)+1
      T=(IP-1)/ONIA_NOTHERS+1
      AMPL(1:3,1:NLOOPAMPS)=SQRT(FACT)*BL(1:3,1:NLOOPAMPS,O,T)
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_RESET()
C     A loop-induced process with bound states: clears the projected loop
C     amplitudes (in both precisions) before the sum over the constituent
C     helicity configurations
      IMPLICIT NONE
      INTEGER NLOOPAMPS
      PARAMETER (NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      %(complex_mp_format)s MPBL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/MPBL
      BL=(0D0,0D0)
      MPBL=(0.0E0_16,0.0E0_16)
      END

      INTEGER FUNCTION %(proc_prefix)sONIA_LI_NPROJ()
C     The number of pairs (O,T) of ONIA_LI_COPY
      IMPLICIT NONE
      INCLUDE 'onia_loop_data.inc'
      %(proc_prefix)sONIA_LI_NPROJ=ONIA_NOTHERS*ONIA_NJZT
      END

## }
## }
      LOGICAL FUNCTION %(proc_prefix)sONIA_HEL_LIVE(H)
C     .TRUE. if the constituent helicity configuration H has a non-zero
C     effective Born at the last (MP_)ONIA_PREPARE point. Which constituent
C     helicities contribute depends on the frame (the constituents of a
C     bound state at rest have no helicity axis of their own), so MadLoop's
C     helicity filter, learnt on its first points, is not used for bound
C     states (HelicityFilterLevel=0) and the loops skip the others point by
C     point.
      IMPLICIT NONE
      INTEGER NCOMB
      PARAMETER (NCOMB=%(ncomb)d)
      INTEGER H
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(proc_prefix)sONIA_HEL_LIVE=LIVE(H)
      END

## if(not OniaPwave and not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_EFFECTIVE_BORN(H,AMP)
C     AMP = the effective Born W(H) of the last ONIA_PREPARE
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      INTEGER H
      %(complex_dp_format)s AMP(NBORNAMPS)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_EFFECTIVE_BORN(H,AMP)
C     AMP = the effective Born W(H) of the last MP_ONIA_PREPARE
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      INTEGER H
      %(complex_mp_format)s AMP(NBORNAMPS)
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
      END

## }
## if(OniaPwave){
C ======================================================================
C  A P-wave bound state (one, ONIA_IPW)
C ======================================================================
C
C  Its amplitude is the derivative of the constituent amplitude in the
C  relative momentum q (p_Q = K/2+q, p_Qbar = K/2-q) along the polarisation
C  vectors eps(L_z) of the orbital angular momentum, combined with the spin
C  projectors as at tree level (matrix_standalone_v4_onia_pwave.inc):
C     A(J_z) = sum_{L_z} CG(1 L_z; S S_z|J J_z)
C              sum_h [PROJ0(h;S_z) M1(h;L_z) + PROJ1(h;S_z,L_z) M0(h)],
C  M0 the constituent amplitude at q=0, M1 its derivative along eps(L_z)
C  (direction ILZ = L_z+2), PROJ0 and PROJ1 the spin projector and its
C  derivative. All of them are computed in dual numbers (value, derivative
C  along the current direction). The projected interference is
C     sum_h conj(W1(h)) M0(h) + sum_{h,L_z} conj(W2(h,L_z)) M1(h;L_z),
C     W1(h) = F sum_{J_z} B(J_z) sum_{L_z} CG conj(PROJ1),
C     W2(h,L_z) = F sum_{J_z} B(J_z) CG conj(PROJ0),
C  with B the projected Born. The derivative of a loop amplitude is that of
C  its numerator (the dual coefficients, DWL) plus that of its propagators,
C  -2 (S_i-l).dS_i/D_i^2 with dS_i = c_i eps(L_z) the derivative of the shift
C  S_i of line i: these are accumulated as the polynomials
C     PCOEFS(mu) = sum_h conj(V(h,mu)) N0(h),
C     conj(V(h,mu)) = sum_{L_z} conj(W2(h,L_z)) eps(mu;L_z),
C  and reduced with line i doubled (ONIA_PW_DOUBLED).

      SUBROUTINE %(proc_prefix)sONIA_PW_EPSILONS(P)
C     The directions eps(L_z) of the relative momentum of the P-wave bound
C     state of momentum K: the vectors of VXXXXX(K,M,L_z,+1), as at tree
C     level, for ILZ = L_z+2
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sPW_EPS/EPSLZ
      %(real_dp_format)s CMASS(NEXTERNAL)
      TYPE(DUAL) KD(0:3)
      TYPE(ALOHA) EPSW
      INTEGER I, ILZ, Q1, Q2
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
      Q1=ONIA_Q1(ONIA_IPW)
      Q2=ONIA_Q2(ONIA_IPW)
      DO I=0,3
        KD(I)=P(I,Q1)+P(I,Q2)
      ENDDO
      DO ILZ=1,3
## if(OniaInitial){
        CALL VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,1-2*ONIA_IN(ONIA_IPW),
     &   EPSW)
## } else {
        CALL VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,+1,EPSW)
## }
        DO I=0,3
          EPSLZ(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_PW_SET_DUAL(P,ILZ,PD)
C     The dual constituent momenta for the direction ILZ of the last
C     ONIA_PW_EPSILONS: p_Q = K/2 + d eps, p_Qbar = K/2 - d eps
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER ILZ
      TYPE(DUAL) PD(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sPW_EPS/EPSLZ
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER I, J
      DO J=1,NEXTERNAL
        DO I=0,3
          PD(I,J)=P(I,J)
        ENDDO
      ENDDO
      DO I=0,3
        PD(I,ONIA_Q1(ONIA_IPW))%%COMP(1)=EPSLZ(I,ILZ)
        PD(I,ONIA_Q2(ONIA_IPW))%%COMP(1)=-EPSLZ(I,ILZ)
        PW_EPS(I)=EPSLZ(I,ILZ)
      ENDDO
      PW_ILZ=ILZ
      END

      SUBROUTINE %(proc_prefix)sONIA_PW_PROJ(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a bound state, for dual constituent momenta (the
C     formula of ONIA_PROJ_DUAL of the tree-level output)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(DUAL) P1(0:3), P2(0:3), P3(0:3), PROJ, TMP
      %(real_dp_format)s M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      TYPE(ALOHA) FI, FO, VC
      %(complex_dp_format)s CI
      PARAMETER (CI=(0D0,1D0))
      CALL IXXXXX(P1,M1,NHEL1,+1,1,FI)
      CALL OXXXXX(P2,M2,NHEL2,-1,1,FO)
      IF (SPIN.EQ.0) THEN
        TMP = -FI%%W(1)*FO%%W(1)-FI%%W(2)*FO%%W(2)+FI%%W(3)*FO%%W(3)
     &        +FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL VXXXXX(P3,M3,NHEL3,+1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5D0/SQRT(2D0*M1*M2)*TMP
      END

## if(OniaInitial){

      SUBROUTINE %(proc_prefix)sONIA_PW_PROJ_IN(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a decaying (initial-state) bound state,
C     as ONIA_PROJ_IN (ONIA_PROJ_DUAL_IN) of the tree-level output. The amplitude
C     carries u(p1) and vbar(p2) of the incoming constituents; the
C     projector is ubar(p1) Gamma' v(p2)/(2 sqrt(2 m1 m2)), with
C     Gamma' = gamma0 Gamma^+ gamma0: -gamma5 for spin 0, an
C     incoming polarisation for spin 1.
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(DUAL) P1(0:3), P2(0:3), P3(0:3), PROJ, TMP
      %(real_dp_format)s M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      TYPE(ALOHA) FI, FO, VC
      %(complex_dp_format)s CI
      PARAMETER (CI=(0D0,1D0))
      CALL OXXXXX(P1,M1,NHEL1,+1,1,FO)
      CALL IXXXXX(P2,M2,NHEL2,-1,1,FI)
      IF (SPIN.EQ.0) THEN
        TMP = FI%%W(1)*FO%%W(1)+FI%%W(2)*FO%%W(2)-FI%%W(3)*FO%%W(3)
     &        -FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL VXXXXX(P3,M3,NHEL3,-1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5D0/SQRT(2D0*M1*M2)*TMP
      END
## }

      SUBROUTINE %(proc_prefix)sONIA_BORN_AMPS(P,NHEL,H,IC)
C     The (dual) Born amplitudes of the constituent helicity configuration
C     NHEL for the dual momenta P, without the counterterms
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: PWW, PWAMP
      IMPLICIT NONE
      INTEGER NEXTERNAL, NBORNAMPS, NWAVEFUNCS
      PARAMETER (NEXTERNAL=%(nexternal)d, NBORNAMPS=%(nbornamps)d)
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d)
      %(real_dp_format)s ZERO
      PARAMETER (ZERO=0D0)
      TYPE(DUAL) P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL), H
      INTEGER FLAVOR(NEXTERNAL)
      DATA FLAVOR /NEXTERNAL*1/
      INCLUDE 'coupl.inc'
%(onia_born_calls)s
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_PWS_FLOWS(B,V,J)
C     The colour flows J(1:PWS_SF_NF(B)) of the Born amplitudes V
C     in colour basis B of the soft currents (onia_loop_pwsoft.inc)
      IMPLICIT NONE
      INTEGER B
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_pwsoft.inc'
      %(complex_dp_format)s V(*), J(*)
      CALL %(proc_prefix)sONIA_COLOUR_FLOWS(PWS_SF_MPTR(B),PWS_SF_MPTR(B+1)-1,
     & PWS_SF_MA,PWS_SF_MF,PWS_SF_MC_RE,PWS_SF_MC_IM,PWS_SF_NF(B),V,J)
      END
## }

## if(not OniaPwave2){
## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     The spin projectors and their derivatives, the projected Born
C     amplitudes, the weights W1 (WEFF), W2 and V of each constituent
C     helicity configuration and the projected Born matrix element, for the
C     constituent momenta P (at zero relative momentum).
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMP, %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sPW_EPS/EPSLZ
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s VS(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sPW_SOFT/VS
      %(complex_dp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      %(complex_dp_format)s A0(NBORNAMPS,NCOMB), A1(NBORNAMPS,NCOMB,3)
      %(complex_dp_format)s TMP
      %(complex_dp_format)s JFLOW(ONIA_NFLOW), %(proc_prefix)sONIA_SANDWICH
      TYPE(DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_dp_format)s CMASS(NEXTERNAL), CG
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      INTEGER H, T, K, I, J, O, Q1, Q2, ILZ, LZ, SZ, MU
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momentum
      CALL %(proc_prefix)sONIA_PW_EPSILONS(P)
C     The spin projectors (with the Clebsch-Gordan coefficients) and their
C     derivatives along each direction
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO ILZ=1,3
          LZ=ILZ-2
          CALL %(proc_prefix)sONIA_PW_SET_DUAL(P,ILZ,PD)
          DO T=1,ONIA_NJZT
            PR=(1D0,0D0)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW) THEN
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0D0,0D0)
                  EXIT
                ENDIF
                CALL CLEBSCH_GORDAN(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1D0
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PR0(T,H,ILZ)=PR%%COMP(0)
            PR1(T,H,ILZ)=PR%%COMP(1)
            IF (PR0(T,H,ILZ).NE.(0D0,0D0).OR.PR1(T,H,ILZ).NE.(0D0,0D0))
     &        ACTIVE(H)=.TRUE.
          ENDDO
        ENDDO
      ENDDO
C     The Born amplitudes and their derivatives
      DO H=1,NCOMB
        A0(1:NBORNAMPS,H)=(0D0,0D0)
        A1(1:NBORNAMPS,H,1:3)=(0D0,0D0)
        IF (.NOT.ACTIVE(H)) CYCLE
        DO I=1,NEXTERNAL
          NHEL(I)=ONIA_HELC(I,H)
        ENDDO
        DO ILZ=1,3
          CALL %(proc_prefix)sONIA_PW_SET_DUAL(P,ILZ,PD)
          CALL %(proc_prefix)sONIA_BORN_AMPS(PD,NHEL,H,IC)
          DO I=1,NBORNAMPS
            A0(I,H)=PWAMP(I)%%COMP(0)
            A1(I,H,ILZ)=PWAMP(I)%%COMP(1)
          ENDDO
        ENDDO
      ENDDO
C     The projected Born amplitudes
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO ILZ=1,3
            BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &       +PR0(T,H,ILZ)*A1(1:NBORNAMPS,H,ILZ)+PR1(T,H,ILZ)*A0(1:NBORNAMPS,H)
          ENDDO
        ENDDO
      ENDDO
C     The S-wave amplitudes of the soft current (ONIA_PW_SOFT_POLE): the
C     values of the Born amplitudes with the spin projectors of
C     S_z = J_z-L_z, VS = sum_{L_z} CG eps(L_z) A(S_z)
      VS(1:NBORNAMPS,0:3,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO ILZ=1,3
            IF (PR0(T,H,ILZ).EQ.(0D0,0D0)) CYCLE
            DO MU=0,3
              VS(1:NBORNAMPS,MU,O,T)=VS(1:NBORNAMPS,MU,O,T)
     &         +PR0(T,H,ILZ)*EPSLZ(MU,ILZ)*A0(1:NBORNAMPS,H)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=(0D0,0D0)
          VS(1:NBORNAMPS,0:3,1:ONIA_NOTHERS,T)=(0D0,0D0)
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=(0D0,0D0)
          VS(1:NBORNAMPS,0:3,IOTH,1:ONIA_NJZT)=(0D0,0D0)
        ENDDO
      ENDIF
C     The weights of each constituent helicity configuration
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=(0D0,0D0)
        W2(1:NBORNAMPS,H,1:3)=(0D0,0D0)
        VW(1:NBORNAMPS,0:3,H)=(0D0,0D0)
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO ILZ=1,3
            WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &       +DCONJG(PR1(T,H,ILZ))*BPROJ(1:NBORNAMPS,O,T)
            W2(1:NBORNAMPS,H,ILZ)=W2(1:NBORNAMPS,H,ILZ)
     &       +DCONJG(PR0(T,H,ILZ))*BPROJ(1:NBORNAMPS,O,T)
          ENDDO
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
        W2(1:NBORNAMPS,H,1:3)=FACT*W2(1:NBORNAMPS,H,1:3)
        DO ILZ=1,3
          DO MU=0,3
            VW(1:NBORNAMPS,MU,H)=VW(1:NBORNAMPS,MU,H)
     &       +W2(1:NBORNAMPS,H,ILZ)*DCONJG(EPSLZ(MU,ILZ))
          ENDDO
        ENDDO
      ENDDO
C     The directions to compute for each configuration: those with a weight
C     W2, the first of which also takes the weights W1 and V
      DO H=1,NCOMB
        FIRSTLZ(H)=0
        DO ILZ=1,3
          LZLIVE(H,ILZ)=ANY(W2(1:NBORNAMPS,H,ILZ).NE.(0D0,0D0))
          IF (LZLIVE(H,ILZ).AND.FIRSTLZ(H).EQ.0) FIRSTLZ(H)=ILZ
        ENDDO
        IF (FIRSTLZ(H).EQ.0.AND.ANY(WEFF(1:NBORNAMPS,H).NE.(0D0,0D0))) THEN
          FIRSTLZ(H)=1
          LZLIVE(H,1)=.TRUE.
        ENDIF
        LIVE(H)=FIRSTLZ(H).NE.0
      ENDDO
C     The projected Born matrix element, from the colour flows of the
C     projected Born amplitudes
      BORN2=0D0
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW)
          BORN2=BORN2+DBLE(%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW,
     &     ONIA_NFLOW,JFLOW,ONIA_NFLOW,ONIA_FCM_RE,ONIA_FCM_IM))
        ENDDO
      ENDDO
      BORN2=BORN2*FACT/DBLE(ONIA_IDEN)
      END

      SUBROUTINE %(proc_prefix)sONIA_PW_SOFT_POLE(P_PHYS,PMASS,CMASS,CONTR,CIPI,
     & CDD)
C     The single pole of the virtual of the P-wave bound state beyond its
C     colour-linked Borns, in units of alpha_s/(2 pi) (arXiv:2402.19221,
C     appendix B; getpoles_onia of the onia FKS layer), at the point of the
C     last ONIA_PREPARE:
C       sum_k k.VEC(k)/(P.k)                                  (k massless)
C     + sum_k k.VEC(k)/(P.k) m_k^2 P^2/(2 v_k^3 (P.k)^2)
C             [2 v_k/(1-v_k^2) - log((1+v_k)/(1-v_k))]       (k massive)
C     with v_k = sqrt(1 - m_k^2 P^2/(P.k)^2), k the coloured legs but the
C     P-wave state P. A soft gluon turns P into the S-wave states S' of
C     colour C' (P[1] -> S[8]; P[8] -> S[1], S[8]) through Q_eff(CC'):
C       VEC^mu(k) = -2 Re sum <P| T_k.Q_eff |S'^mu>,
C     with |S'^mu> the amplitudes VS of ONIA_PREPARE in the colour of S'
C     (onia_loop_pwsoft.inc, loop_onia.pwave_soft_current), normalised as
C     the projected Born, with sqrt(n_C'/n_C) for the colour projector.
C     These are minus the poles of the cross terms of the integrated soft
C     current of the FKS subtraction. The virtual has no self-like pole of
C     P for any constituent masses (the intra-pair terms of the IR operator
C     are O(q^2); eq. (B.2) of the two-P-wave manuscript): the self term of
C     the soft current is cancelled by the LDME counterterm. (The self and
C     LDME terms of arXiv:2402.19221 app. B, with 8/(m_Q m_Qbar), cancel
C     only for equal masses; e+ e- > B_c b c~ in docs/benchmarkfolder,
C     sect. 5.2.1.)
C     CIPI is the i pi part of CONTR: the Coulomb phase of the massive
C     kernel (k outgoing with P) times Im Z. Im Z has a naive-T-odd part,
C     an epsilon tensor of four independent momenta (vector-axial
C     couplings such as the Z; a single J_z or helicity), and a P-even
C     part from the absorptive phases of the Born (widths); it vanishes
C     with real couplings, without widths, once the J_z and helicities
C     are summed. The real emission does not cancel it; the MS-bar NRQCD
C     counterterm removes it (ONIA_PW_NRQCD_POLE, ONIA_NRQCD_CT). CDD,
C     the dipole-dipole part of two P-wave states, is zero.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), PMASS(NEXTERNAL_PHYS)
      %(real_dp_format)s CMASS(NEXTERNAL), CONTR, CIPI, CDD
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_pwsoft.inc'
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s VS(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sPW_SOFT/VS
      %(real_dp_format)s NC
      PARAMETER (NC=3D0)
      %(real_dp_format)s K(0:3), PK(0:3), KTOT2, PKK, MK2, V, FAC, F
      %(real_dp_format)s MQ, MQB, R, MSUM, VK
      %(complex_dp_format)s Z, KV(NBORNAMPS)
      %(complex_dp_format)s JFLOW(ONIA_NFLOW,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s JS(PWS_NFMAX), %(proc_prefix)sONIA_SANDWICH
      INTEGER L, A, I, J, O, T, KL, IPHYS
      INTEGER NINCOMING
      PARAMETER (NINCOMING=%(nincoming)d)
      %(real_dp_format)s PI, TERM
      LOGICAL PW_OUT
      CONTR=0D0
      CIPI=0D0
      CDD=0D0
      PI=4D0*DATAN(1D0)
C     a produced P-wave state (the i pi part of the massive kernel)
      PW_OUT=.TRUE.
## if(OniaInitial){
      IF (ONIA_IN(ONIA_IPW).EQ.1) PW_OUT=.FALSE.
## }
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW(1,O,T))
        ENDDO
      ENDDO
      IPHYS=ONIA_MAPPING(ONIA_Q1(ONIA_IPW))
      K(0:3)=P_PHYS(0:3,IPHYS)
## if(OniaInitial){
C     all momenta outgoing: a decaying P-wave state has momentum -P (the
C     terms k.VEC(k)/(P.k) change sign with P, not with k, so the incoming
C     partons k need no sign)
      IF (ONIA_IN(ONIA_IPW).EQ.1) K(0:3)=-K(0:3)
## }
      KTOT2=K(0)**2-K(1)**2-K(2)**2-K(3)**2
      MQ=CMASS(ONIA_Q1(ONIA_IPW))
      MQB=CMASS(ONIA_Q2(ONIA_IPW))
      R=MQ/MQB
## if(OniaInitial){
C     a decaying pair, crossed to all-outgoing momenta, is the produced pair
C     of momentum -P with m_Q and m_Qbar exchanged: R -> 1/R (only the total
C     charge part (1/R-R)/2 of Q_eff(88) changes, for unequal masses)
      IF (ONIA_IN(ONIA_IPW).EQ.1) R=MQB/MQ
## }
      MSUM=2D0+R+1D0/R
      FAC=FACT/DBLE(ONIA_IDEN)
C     the cross vectors k.VEC(k)
      DO L=1,PWS_NLINKS
        A=PWS_AUX(L)
        IF (PWS_KIND(L).EQ.1) THEN
          IF (PWS_LABEL(A).EQ.'88') THEN
            F=MSUM/2D0
          ELSE
            F=MSUM/SQRT(2D0*NC)
          ENDIF
        ELSE
          F=(1D0/R-R)/2D0
        ENDIF
        IF (F.EQ.0D0) CYCLE
        KL=PWS_LEG(L)
        PK(0:3)=P_PHYS(0:3,KL)
        PKK=K(0)*PK(0)-K(1)*PK(1)-K(2)*PK(2)-K(3)*PK(3)
        Z=(0D0,0D0)
        DO O=1,ONIA_NOTHERS
          DO T=1,ONIA_NJZT
            DO J=1,NBORNAMPS
              KV(J)=PK(0)*VS(J,0,O,T)-PK(1)*VS(J,1,O,T)
     &         -PK(2)*VS(J,2,O,T)-PK(3)*VS(J,3,O,T)
            ENDDO
            CALL %(proc_prefix)sONIA_PWS_FLOWS(A,KV,JS)
            Z=Z+%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW(1,O,T),
     &       PWS_SF_NF(A),JS,ONIA_NFLOW,PWS_FX_RE(1,1,L),PWS_FX_IM(1,1,L))
          ENDDO
        ENDDO
        VK=-2D0*FAC*F*SQRT(PWS_CNORM(A))*DBLE(Z)
        MK2=PMASS(KL)**2
        IF (MK2.EQ.0D0) THEN
          CONTR=CONTR+VK/PKK
        ELSE
          V=SQRT(1D0-MK2*KTOT2/PKK**2)
          CONTR=CONTR+VK/PKK*MK2*KTOT2/(2D0*V**3*PKK**2)
     &     *(2D0*V/(1D0-V**2)-LOG((1D0+V)/(1D0-V)))
C         k outgoing with the P-wave state: the soft function is
C         W_c = W - i pi w/s (Feynman +i0), W = w ln(w+s)/s,
C         s = sqrt(w^2-1), w = P.k/(M m_k). Its kernel w dW_c/dw has
C         the extra part i pi w/s^3, i.e. pi m_k^2 P^2/(v_k^3 (P.k)^2)
C         times Im Z: naive-T-odd (vector-axial couplings, as the Z
C         in e+ e- > chic0(1|3P01) c c~; four independent momenta) or
C         from a width (P-even); see CIPI above.
          IF (PW_OUT.AND.KL.GT.NINCOMING) THEN
            TERM=2D0*FAC*F*SQRT(PWS_CNORM(A))*DIMAG(Z)/PKK
     &       *PI*MK2*KTOT2/(V**3*PKK**2)
            CONTR=CONTR+TERM
            CIPI=CIPI+TERM
          ENDIF
        ENDIF
      ENDDO
      END

## }
      LOGICAL FUNCTION %(proc_prefix)sONIA_PW_DIRECTION(P,H,ILZ,PD)
C     .TRUE. if the direction ILZ is computed for the constituent helicity
C     configuration H at the last ONIA_PREPARE point; PD are then its dual
C     momenta
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER H, ILZ
      TYPE(DUAL) PD(0:3,NEXTERNAL)
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(proc_prefix)sONIA_PW_DIRECTION=LZLIVE(H,ILZ)
      IF (.NOT.LZLIVE(H,ILZ)) RETURN
      CALL %(proc_prefix)sONIA_PW_SET_DUAL(P,ILZ,PD)
      PW_FIRST=ILZ.EQ.FIRSTLZ(H)
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_PW_CT_INPUT(H,PASS,AMP,AMPL)
C     The counterterm amplitudes AMPL of the current direction and their
C     effective Born AMP: the derivative with W2 (PASS=1), and on the first
C     direction of H the value with W1 (PASS=2). .FALSE. if this pass has
C     no weight.
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMPL
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS, NCTAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d, NCTAMPS=%(nctamps)d)
      INTEGER H, PASS
      %(complex_dp_format)s AMP(NBORNAMPS), AMPL(3,NCTAMPS)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER I, K, COMP
      IF (PASS.EQ.1) THEN
        AMP(1:NBORNAMPS)=W2(1:NBORNAMPS,H,PW_ILZ)
        COMP=1
      ELSE
        IF (.NOT.PW_FIRST) THEN
          %(proc_prefix)sONIA_PW_CT_INPUT=.FALSE.
          RETURN
        ENDIF
        AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
        COMP=0
      ENDIF
      %(proc_prefix)sONIA_PW_CT_INPUT=ANY(AMP(1:NBORNAMPS).NE.(0D0,0D0))
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=PWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      END

## }
      SUBROUTINE %(proc_prefix)sONIA_EFFECTIVE_BORN(H,AMP)
C     (S-wave interface, unused with a P-wave bound state)
      IMPLICIT NONE
      INTEGER NBORNAMPS
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      INTEGER H
      %(complex_dp_format)s AMP(NBORNAMPS)
      AMP(1:NBORNAMPS)=(0D0,0D0)
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_EFFECTIVE_BORN(H,AMP)
C     (S-wave interface, unused with a P-wave bound state)
      IMPLICIT NONE
      INTEGER NBORNAMPS
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      INTEGER H
      %(complex_mp_format)s AMP(NBORNAMPS)
      AMP(1:NBORNAMPS)=(0.0E0_16,0.0E0_16)
      END

      SUBROUTINE %(proc_prefix)sPW_SPLIT_COEFS(COEFS,C0,C1)
C     The value and the derivative of the dual coefficients of a loop vertex
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(DUAL) COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C0(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C1(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      INTEGER I, J, K
      DO K=1,MAXLWFSIZE
        DO J=0,VERTEXMAXCOEFS-1
          DO I=1,MAXLWFSIZE
            C0(I,J,K)=COEFS(I,J,K)%%COMP(0)
            C1(I,J,K)=COEFS(I,J,K)%%COMP(1)
          ENDDO
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sPW_ADD_WL(A,RANK,LCUT_SIZE,OUT_SIZE,OUT)
C     OUT = OUT + A for the loop wavefunctions of rank RANK
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      %(complex_dp_format)s A(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s OUT(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, OUT_SIZE, I, J, K
      DO I=1,LCUT_SIZE
        DO K=0,NCOEF_R(RANK)-1
          DO J=1,OUT_SIZE
            OUT(J,K,I)=OUT(J,K,I)+A(J,K,I)
          ENDDO
        ENDDO
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sPW_MERGE_LOOP(LOOP_WF,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,
     & SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG,WEIGHT,TARGET)
C     CREATE_LOOP_COEFS with the effective Born WEIGHT and the polynomials
C     TARGET in place of AMP and LOOPCOEFS
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      INTEGER NBORNAMPS
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s ZERO,ONE
      PARAMETER (ZERO=0.0D0,ONE=1.0D0)
      %(complex_dp_format)s IMAG1
      PARAMETER (IMAG1=(ZERO,ONE))
      %(complex_dp_format)s CMPLX_ZERO
      PARAMETER (CMPLX_ZERO=(ZERO,ZERO))
      INTEGER    NCOLORROWS
      PARAMETER (NCOLORROWS=%(nloopamps)d)
      INTEGER    NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      INTEGER    NCOMB
      PARAMETER (NCOMB=%(ncomb)d)
      INTEGER    NSO, NSQUAREDSO, NAMPSO
      PARAMETER (NSO=%(nSO)d, NSQUAREDSO=%(nSquaredSO)d, NAMPSO=%(nAmpSO)d)
      %(complex_dp_format)s LOOP_WF(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, COLOR_ID, SYMFACT, MULTIPLIER, LCUT_SIZE, HELCONFIG, LOOP_GROUP_NUMBER
      %(complex_dp_format)s WEIGHT(NBORNAMPS)
      %(complex_dp_format)s TARGET(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      %(complex_dp_format)s CFTOT
      %(complex_dp_format)s CONST(NAMPSO)
      INTEGER I
      INTEGER %(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP, %(proc_prefix)sML5SQSOINDEX
      INTEGER CF_D(NCOLORROWS,%(color_matrix_size)s)
      INTEGER CF_N(NCOLORROWS,%(color_matrix_size)s)
      COMMON/%(proc_prefix)sCF/CF_D,CF_N
      LOGICAL CHECKPHASE
      LOGICAL HELDOUBLECHECKED
      COMMON/%(proc_prefix)sINIT/CHECKPHASE, HELDOUBLECHECKED
      INTEGER HELOFFSET
      INTEGER GOODHEL(NCOMB)
      LOGICAL GOODAMP(NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sFILTERS/GOODAMP,GOODHEL,HELOFFSET
      INTEGER HELPICKED
      COMMON/%(proc_prefix)sHELCHOICE/HELPICKED
      INTEGER BORNAMP_SO(NBORNAMPS)
      INTEGER LOOPAMP_SQSO(NAMPSO,NCOLORROWS)
      COMMON/%(proc_prefix)sSOTABLES/BORNAMP_SO,LOOPAMP_SQSO
      DO I=1,NAMPSO
        CONST(I)=CMPLX_ZERO
      ENDDO
      DO I=1,NBORNAMPS
        IF (WEIGHT(I).EQ.CMPLX_ZERO) CYCLE
        CFTOT=CMPLX(CF_N(COLOR_ID,I)/(ONE*ABS(CF_D(COLOR_ID,I))),ZERO,KIND=8)
        IF(CF_D(COLOR_ID,I).LT.0) CFTOT=CFTOT*IMAG1
        CONST(BORNAMP_SO(I))=CONST(BORNAMP_SO(I))+CFTOT*CONJG(WEIGHT(I))
      ENDDO
      DO I=1,NAMPSO
        IF (CONST(I).NE.CMPLX_ZERO) THEN
          CONST(I)=(CONST(I)*MULTIPLIER)/SYMFACT
          IF (.NOT.CHECKPHASE.AND.HELDOUBLECHECKED.AND.HELPICKED.EQ.-1) THEN
            CONST(I)=CONST(I)*GOODHEL(HELCONFIG)
          ENDIF
          IF (LOOPAMP_SQSO(I,COLOR_ID).EQ.0) LOOPAMP_SQSO(I,COLOR_ID)=
     &     %(proc_prefix)sML5SQSOINDEX(I,%(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP(COLOR_ID))
          CALL %(proc_prefix)sMERGE_WL(LOOP_WF,RANK,LCUT_SIZE,CONST(I),
     &     TARGET(0,LOOPAMP_SQSO(I,COLOR_ID),LOOP_GROUP_NUMBER))
        ENDIF
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sPW_CREATE_LOOP_COEFS(WL,DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,
     & SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG)
C     The closed loop of the current direction: its derivative DWL with W2
C     into the loop coefficients, and on the first direction its value WL
C     with W1 and with V (the propagator derivatives, PCOEFS)
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => PWPCOEFS
      IMPLICIT NONE
      INTEGER NBORNAMPS, NCOMB, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NBORNAMPS=%(nbornamps)d, NCOMB=%(ncomb)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      %(complex_dp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER, COLOR_ID, HELCONFIG
      %(complex_dp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sLCOEFS/LOOPCOEFS
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER MU
      CALL %(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,W2(1,HELCONFIG,PW_ILZ),LOOPCOEFS)
      IF (.NOT.PW_FIRST) RETURN
      CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,WEFF(1,HELCONFIG),LOOPCOEFS)
      DO MU=0,3
        CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW(1,MU,HELCONFIG),PCOEFS(0,1,1,MU))
      ENDDO
      END

## }
## if(not OniaPwave2){
      SUBROUTINE %(proc_prefix)sONIA_PW_DOUBLED(I_SQSO,I_LOOPGROUP,CTMODE,NLOOPLINE,RANK,PL,M2L,RES,STABLE)
C     RES = RES + the derivatives of the propagators of the loop group: for
C     each line J whose shift S_J depends on the relative momentum,
C     dS_J = C_J eps, the integral of rank RANK+1 with line J doubled of
C        -2 C_J sum_mu g_mu (S_J - l)^mu PCOEFS(l;mu),
C     PL and M2L the lines and masses of the loop (TIR_interface.f), the
C     derivatives of PL those of the last LOOP_n (PW_DPL), along the last
C     direction PW_EPS. The shifts are those of TIRust: S_1 the sum of PL,
C     S_J the sum of the first J-1.
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => PWPCOEFS
      IMPLICIT NONE
      INTEGER NEXTERNAL, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NEXTERNAL=%(nexternal)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      INTEGER I_SQSO, I_LOOPGROUP, CTMODE, NLOOPLINE, RANK
      %(real_dp_format)s PL(0:3,NLOOPLINE)
      %(mass_dp_format)s M2L(NLOOPLINE)
      %(complex_dp_format)s RES(3)
      LOGICAL STABLE
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_dp_format)s PW_DPL(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sPW_DPL/PW_DPL
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(real_dp_format)s SHIFT(0:3,NLOOPLINE), PLC(0:3,NLOOPLINE), PREFIX, G(0:3), C
      %(complex_dp_format)s DSHIFT(0:3,NLOOPLINE), DPREFIX, EE, EN, PC
      %(mass_dp_format)s M2LC(NLOOPLINE)
      %(complex_dp_format)s QC(0:LOOPMAXCOEFS-1), TIRCOEFS(0:LOOPMAXCOEFS-1,3)
      INTEGER POWERS(NLOOPLINE), I, J, K, MU, NC, NC1, KK
      LOGICAL OK
      LOGICAL PW_REFUSED
      COMMON/%(proc_prefix)sPW_REFUSED/PW_REFUSED
      DATA G/1D0,-1D0,-1D0,-1D0/
      IF (RANK+1.GT.%(maxrank)d) THEN
        WRITE(*,*) 'ERROR:: P-wave: rank',RANK+1,'above the maximal rank'
        STOP 1
      ENDIF
      NC=NCOEF_R(RANK)
      NC1=NCOEF_R(RANK+1)
      IF (ALL(PCOEFS(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.(0D0,0D0))) RETURN
      DO I=0,3
        SHIFT(I,1)=0D0
        DSHIFT(I,1)=(0D0,0D0)
        DO J=1,NLOOPLINE
          SHIFT(I,1)=SHIFT(I,1)+PL(I,J)
          DSHIFT(I,1)=DSHIFT(I,1)+PW_DPL(I,J)
        ENDDO
        PREFIX=0D0
        DPREFIX=(0D0,0D0)
        DO J=2,NLOOPLINE
          PREFIX=PREFIX+PL(I,J-1)
          DPREFIX=DPREFIX+PW_DPL(I,J-1)
          SHIFT(I,J)=PREFIX
          DSHIFT(I,J)=DPREFIX
        ENDDO
      ENDDO
      EN=(0D0,0D0)
      DO MU=0,3
        EN=EN+G(MU)*PW_EPS(MU)*DCONJG(PW_EPS(MU))
      ENDDO
      DO J=1,NLOOPLINE
C       C_J = dS_J.eps*/(eps.eps*)
        EE=(0D0,0D0)
        DO MU=0,3
          EE=EE+G(MU)*DSHIFT(MU,J)*DCONJG(PW_EPS(MU))
        ENDDO
        EE=EE/EN
        C=DBLE(EE)
        IF (ABS(C).LT.0.5D0.AND.ABS(EE).LT.1D-8) CYCLE
        IF (ABS(C-NINT(C)).GT.1D-8.OR.ABS(DIMAG(EE)).GT.1D-8.OR.J.EQ.1) THEN
          WRITE(*,*) 'ERROR:: P-wave: unexpected derivative of a loop line',J,EE
          STABLE=.FALSE.
          RETURN
        ENDIF
        C=DBLE(NINT(C))
        DO K=0,NC1-1
          QC(K)=(0D0,0D0)
        ENDDO
        DO MU=0,3
          DO K=0,NC-1
            PC=PCOEFS(K,I_SQSO,I_LOOPGROUP,MU)
            IF (PC.EQ.(0D0,0D0)) CYCLE
            QC(K)=QC(K)-2D0*C*G(MU)*SHIFT(MU,J)*PC
            KK=COMB_COEF_POS(K,MU+1)
            QC(KK)=QC(KK)+2D0*C*G(MU)*PC
          ENDDO
        ENDDO
        DO I=1,NLOOPLINE
          POWERS(I)=1
        ENDDO
        POWERS(J)=2
        PLC=PL
        M2LC=M2L
        CALL %(proc_prefix)sTIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+1,POWERS,PLC,M2LC,
     &   TIRCOEFS,OK)
        IF (.NOT.OK) THEN
          STABLE=.FALSE.
          PW_REFUSED=.TRUE.
          RETURN
        ENDIF
        DO I=1,3
          DO K=0,NC1-1
            RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
          ENDDO
        ENDDO
      ENDDO
      END
## }

## if(OniaPwave2){
C ======================================================================
C  Two P-wave bound states (ONIA_IPW and ONIA_IPW2)
C ======================================================================
C
C  The amplitude is the mixed derivative of the constituent amplitude in
C  the relative momenta q1, q2 of the two states, along the directions
C  eps1(L_z1) and eps2(L_z2) of the pair IDIR = ILZ1 + 3 (ILZ2-1), ILZ =
C  L_z+2 (9 pairs). The dual numbers have the components 0 (value), 1
C  (d/d eps1), 2 (d/d eps2) and 3 (d2/d eps1 d eps2), as at tree level
C  (matrix_standalone_v4_onia_pwave.inc). With PR_c the components of the
C  product of the spin projectors (with the Clebsch-Gordan coefficients of
C  both states) and L_c those of a loop amplitude, the projected loop is
C  sum_{h,IDIR} sum_c PR_(3-c) L_c, so that its interference is
C     sum_{h,IDIR} sum_c conj(W_c) L_c,   W_c = F sum_T conj(PR_(3-c)) B(T),
C  W0 (WEFF) independent of the direction, W1 of ILZ1, W2 of ILZ2, W3 of
C  the pair. A propagator of line i with shift S_i(q1,q2) contributes
C  through 1/D_i = 1/D - (D_1 e1 + D_2 e2 + D_12 e1 e2)/D^2
C  + 2 D_1 D_2 e1 e2/D^3, with D_a = 2 (S_i-l).dS_ia, dS_ia = c_ia eps_a
C  and D_12 = 2 dS_i1.dS_i2: the polynomials merged with the direction
C  sums of the weights (PW2P1..PW2PT of module PW_DUAL)
C     P1(mu) = N0 x VW1 + N2 x V3B,   P2(mu) = N0 x VW2 + N1 x V3A,
C     PX = N0 x XW,                   PT(mu,nu) = N0 x TW
C  (N_c the loop numerators) are reduced with raised propagator powers
C  (ONIA_PW_DOUBLED): line i doubled at rank R+1, line i tripled and two
C  lines doubled at rank R+2.

      SUBROUTINE %(proc_prefix)sONIA_PW2_EPSILONS(P)
C     The directions eps1(L_z1) and eps2(L_z2) of the relative momenta of
C     the two P-wave bound states (the vectors of VXXXXX, as at tree level)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sPW2_EPS/EPS1,EPS2
      %(real_dp_format)s CMASS(NEXTERNAL)
      TYPE(DUAL) KD(0:3)
      TYPE(ALOHA) EPSW
      INTEGER I, ILZ, Q1, Q2, S, K
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
      DO S=1,2
        IF (S.EQ.1) THEN
          K=ONIA_IPW
        ELSE
          K=ONIA_IPW2
        ENDIF
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        DO I=0,3
          KD(I)=P(I,Q1)+P(I,Q2)
        ENDDO
        DO ILZ=1,3
## if(OniaInitial){
C         (a decaying state: the vectors of an incoming one, as at tree level)
          CALL VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,1-2*ONIA_IN(K),EPSW)
## } else {
          CALL VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,+1,EPSW)
## }
          DO I=0,3
            IF (S.EQ.1) THEN
              EPS1(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
            ELSE
              EPS2(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
            ENDIF
          ENDDO
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
C     The dual constituent momenta of the direction pair IDIR: component 1
C     +-eps1(ILZ1) on the constituents of the first P-wave state, component
C     2 +-eps2(ILZ2) on those of the second
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER IDIR
      TYPE(DUAL) PD(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sPW2_EPS/EPS1,EPS2
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_dp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sPW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER I, J
      PW_IDIR=IDIR
      PW_ILZ1=MOD(IDIR-1,3)+1
      PW_ILZ2=(IDIR-1)/3+1
      DO J=1,NEXTERNAL
        DO I=0,3
          PD(I,J)=P(I,J)
        ENDDO
      ENDDO
      DO I=0,3
        PD(I,ONIA_Q1(ONIA_IPW))%%COMP(1)=EPS1(I,PW_ILZ1)
        PD(I,ONIA_Q2(ONIA_IPW))%%COMP(1)=-EPS1(I,PW_ILZ1)
        PD(I,ONIA_Q1(ONIA_IPW2))%%COMP(2)=EPS2(I,PW_ILZ2)
        PD(I,ONIA_Q2(ONIA_IPW2))%%COMP(2)=-EPS2(I,PW_ILZ2)
        PW_EPS1(I)=EPS1(I,PW_ILZ1)
        PW_EPS2(I)=EPS2(I,PW_ILZ2)
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     Two P-wave bound states: the dual components of the product of the
C     spin projectors for each direction pair, the projected Born
C     amplitudes, the weights W0 (WEFF), W1, W2, W3 and their direction sums
C     of each constituent helicity configuration, and the projected Born
C     matrix element, for the constituent momenta P (at zero relative
C     momenta)
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMP, %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_dp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_dp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_dp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_dp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sPW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sPW2_EPS/EPS1,EPS2
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s PRC(ONIA_NJZT,NCOMB,9,0:3)
      %(complex_dp_format)s A(NBORNAMPS,NCOMB,9,0:3)
      SAVE PRC, A
      %(complex_dp_format)s VS1(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VS2(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s GVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s PWK1(0:3), PWK2(0:3), PWM1, PWM2
      COMMON/%(proc_prefix)sPW2_SOFT/VS1,VS2,GVSS,VVSS,PWK1,PWK2,PWM1,PWM2
      %(complex_dp_format)s TMP, E12, E1V2, E2V1
      %(complex_dp_format)s JFLOW(ONIA_NFLOW), %(proc_prefix)sONIA_SANDWICH
      TYPE(DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_dp_format)s CMASS(NEXTERNAL), CG, GMET(0:3)
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      DATA GMET/1D0,-1D0,-1D0,-1D0/
      INTEGER H, T, K, I, J, O, Q1, Q2, IDIR, ILZ1, ILZ2, LZ, SZ, MU, NU, C
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momenta
      CALL %(proc_prefix)sONIA_PW2_EPSILONS(P)
C     The products of the spin projectors (with the Clebsch-Gordan
C     coefficients of both P-wave states) and their dual components
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
          DO T=1,ONIA_NJZT
            PR=(1D0,0D0)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW.OR.K.EQ.ONIA_IPW2) THEN
                IF (K.EQ.ONIA_IPW) THEN
                  LZ=ILZ1-2
                ELSE
                  LZ=ILZ2-2
                ENDIF
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0D0,0D0)
                  EXIT
                ENDIF
                CALL CLEBSCH_GORDAN(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1D0
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            DO C=0,3
              PRC(T,H,IDIR,C)=PR%%COMP(C)
              IF (PRC(T,H,IDIR,C).NE.(0D0,0D0)) ACTIVE(H)=.TRUE.
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The Born amplitudes and their derivatives
      DO H=1,NCOMB
        A(1:NBORNAMPS,H,1:9,0:3)=(0D0,0D0)
        IF (.NOT.ACTIVE(H)) CYCLE
        DO I=1,NEXTERNAL
          NHEL(I)=ONIA_HELC(I,H)
        ENDDO
        DO IDIR=1,9
          CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
          CALL %(proc_prefix)sONIA_BORN_AMPS(PD,NHEL,H,IC)
          DO C=0,3
            DO I=1,NBORNAMPS
              A(I,H,IDIR,C)=PWAMP(I)%%COMP(C)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The projected Born amplitudes: the mixed component of PR x A
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO IDIR=1,9
            DO C=0,3
              BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &         +PRC(T,H,IDIR,3-C)*A(1:NBORNAMPS,H,IDIR,C)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=(0D0,0D0)
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=(0D0,0D0)
        ENDDO
      ENDIF
C     The amplitudes of the soft current (ONIA_PW_SOFT_POLE): pair 1 in
C     its S-wave states (value in q1, the directions eps1 and the spin
C     projectors of S_z1 = J_z1-L_z1) with pair 2 differentiated (VS1), the
C     same with 1 <-> 2 (VS2), and both pairs in their S-wave states
C     contracted with eps1.eps2 (GVSS) and (v2.eps1)(v1.eps2) (VVSS), v_i
C     = K_i/M_i (research/two_pwave/README.md sect. 4.1)
      DO K=1,2
        IF (K.EQ.1) THEN
          Q1=ONIA_Q1(ONIA_IPW)
          Q2=ONIA_Q2(ONIA_IPW)
          PWK1(0:3)=P(0:3,Q1)+P(0:3,Q2)
          PWM1=CMASS(Q1)+CMASS(Q2)
        ELSE
          Q1=ONIA_Q1(ONIA_IPW2)
          Q2=ONIA_Q2(ONIA_IPW2)
          PWK2(0:3)=P(0:3,Q1)+P(0:3,Q2)
          PWM2=CMASS(Q1)+CMASS(Q2)
        ENDIF
      ENDDO
      VS1(1:NBORNAMPS,0:3,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      VS2(1:NBORNAMPS,0:3,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      GVSS(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      VVSS(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=(0D0,0D0)
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
          DO IDIR=1,9
            ILZ1=MOD(IDIR-1,3)+1
            ILZ2=(IDIR-1)/3+1
            DO MU=0,3
              VS1(1:NBORNAMPS,MU,O,T)=VS1(1:NBORNAMPS,MU,O,T)+EPS1(MU,ILZ1)
     &         *(PRC(T,H,IDIR,0)*A(1:NBORNAMPS,H,IDIR,2)
     &         +PRC(T,H,IDIR,2)*A(1:NBORNAMPS,H,IDIR,0))
              VS2(1:NBORNAMPS,MU,O,T)=VS2(1:NBORNAMPS,MU,O,T)+EPS2(MU,ILZ2)
     &         *(PRC(T,H,IDIR,0)*A(1:NBORNAMPS,H,IDIR,1)
     &         +PRC(T,H,IDIR,1)*A(1:NBORNAMPS,H,IDIR,0))
            ENDDO
            IF (PRC(T,H,IDIR,0).EQ.(0D0,0D0)) CYCLE
            E12=(0D0,0D0)
            E1V2=(0D0,0D0)
            E2V1=(0D0,0D0)
            DO MU=0,3
              E12=E12+GMET(MU)*EPS1(MU,ILZ1)*EPS2(MU,ILZ2)
              E1V2=E1V2+GMET(MU)*EPS1(MU,ILZ1)*PWK2(MU)/PWM2
              E2V1=E2V1+GMET(MU)*EPS2(MU,ILZ2)*PWK1(MU)/PWM1
            ENDDO
            GVSS(1:NBORNAMPS,O,T)=GVSS(1:NBORNAMPS,O,T)
     &       +E12*PRC(T,H,IDIR,0)*A(1:NBORNAMPS,H,IDIR,0)
            VVSS(1:NBORNAMPS,O,T)=VVSS(1:NBORNAMPS,O,T)
     &       +E1V2*E2V1*PRC(T,H,IDIR,0)*A(1:NBORNAMPS,H,IDIR,0)
          ENDDO
        ENDDO
      ENDDO
C     The weights of each constituent helicity configuration and their
C     direction sums
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=(0D0,0D0)
        W1(1:NBORNAMPS,H,1:3)=(0D0,0D0)
        W2(1:NBORNAMPS,H,1:3)=(0D0,0D0)
        W3(1:NBORNAMPS,H,1:9)=(0D0,0D0)
        VW1(1:NBORNAMPS,0:3,H)=(0D0,0D0)
        VW2(1:NBORNAMPS,0:3,H)=(0D0,0D0)
        V3A(1:NBORNAMPS,0:3,H,1:3)=(0D0,0D0)
        V3B(1:NBORNAMPS,0:3,H,1:3)=(0D0,0D0)
        XW(1:NBORNAMPS,H)=(0D0,0D0)
        TW(1:NBORNAMPS,0:3,0:3,H)=(0D0,0D0)
        LIVE(H)=.FALSE.
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO IDIR=1,9
            ILZ1=MOD(IDIR-1,3)+1
            ILZ2=(IDIR-1)/3+1
            WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &       +DCONJG(PRC(T,H,IDIR,3))*BPROJ(1:NBORNAMPS,O,T)
            W1(1:NBORNAMPS,H,ILZ1)=W1(1:NBORNAMPS,H,ILZ1)
     &       +DCONJG(PRC(T,H,IDIR,2))*BPROJ(1:NBORNAMPS,O,T)
            W2(1:NBORNAMPS,H,ILZ2)=W2(1:NBORNAMPS,H,ILZ2)
     &       +DCONJG(PRC(T,H,IDIR,1))*BPROJ(1:NBORNAMPS,O,T)
            W3(1:NBORNAMPS,H,IDIR)=W3(1:NBORNAMPS,H,IDIR)
     &       +DCONJG(PRC(T,H,IDIR,0))*BPROJ(1:NBORNAMPS,O,T)
          ENDDO
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
        W1(1:NBORNAMPS,H,1:3)=FACT*W1(1:NBORNAMPS,H,1:3)
        W2(1:NBORNAMPS,H,1:3)=FACT*W2(1:NBORNAMPS,H,1:3)
        W3(1:NBORNAMPS,H,1:9)=FACT*W3(1:NBORNAMPS,H,1:9)
C       (the weights of the polynomials of the propagator derivatives carry
C       the complex conjugate of the directions: PW_MERGE_LOOP conjugates
C       them back)
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          E12=(0D0,0D0)
          DO MU=0,3
            E12=E12+GMET(MU)*EPS1(MU,ILZ1)*EPS2(MU,ILZ2)
          ENDDO
          XW(1:NBORNAMPS,H)=XW(1:NBORNAMPS,H)+W3(1:NBORNAMPS,H,IDIR)*DCONJG(E12)
          DO MU=0,3
            V3A(1:NBORNAMPS,MU,H,ILZ1)=V3A(1:NBORNAMPS,MU,H,ILZ1)
     &       +W3(1:NBORNAMPS,H,IDIR)*DCONJG(EPS2(MU,ILZ2))
            V3B(1:NBORNAMPS,MU,H,ILZ2)=V3B(1:NBORNAMPS,MU,H,ILZ2)
     &       +W3(1:NBORNAMPS,H,IDIR)*DCONJG(EPS1(MU,ILZ1))
            DO NU=0,3
              TW(1:NBORNAMPS,MU,NU,H)=TW(1:NBORNAMPS,MU,NU,H)
     &         +W3(1:NBORNAMPS,H,IDIR)*DCONJG(EPS1(MU,ILZ1)*EPS2(NU,ILZ2))
            ENDDO
          ENDDO
        ENDDO
        DO ILZ1=1,3
          DO MU=0,3
            VW1(1:NBORNAMPS,MU,H)=VW1(1:NBORNAMPS,MU,H)
     &       +W1(1:NBORNAMPS,H,ILZ1)*DCONJG(EPS1(MU,ILZ1))
            VW2(1:NBORNAMPS,MU,H)=VW2(1:NBORNAMPS,MU,H)
     &       +W2(1:NBORNAMPS,H,ILZ1)*DCONJG(EPS2(MU,ILZ1))
          ENDDO
        ENDDO
        LIVE(H)=ANY(WEFF(1:NBORNAMPS,H).NE.(0D0,0D0))
     &   .OR.ANY(W1(1:NBORNAMPS,H,1:3).NE.(0D0,0D0))
     &   .OR.ANY(W2(1:NBORNAMPS,H,1:3).NE.(0D0,0D0))
     &   .OR.ANY(W3(1:NBORNAMPS,H,1:9).NE.(0D0,0D0))
      ENDDO
C     The projected Born matrix element, from the colour flows of the
C     projected Born amplitudes
      BORN2=0D0
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW)
          BORN2=BORN2+DBLE(%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW,
     &     ONIA_NFLOW,JFLOW,ONIA_NFLOW,ONIA_FCM_RE,ONIA_FCM_IM))
        ENDDO
      ENDDO
      BORN2=BORN2*FACT/DBLE(ONIA_IDEN)
      END

      SUBROUTINE %(proc_prefix)sONIA_PW_SOFT_POLE(P_PHYS,PMASS,CMASS,CONTR,CIPI,
     & CDD)
C     Two P-wave bound states: the single pole of the virtual beyond the
C     colour-linked Borns, in units of alpha_s/(2 pi), at the point of the
C     last ONIA_PREPARE (research/two_pwave/README.md): the P -> S
C     transitions of each state with the other one differentiated (term 2,
C     ONIA_PW2_SOFT_TERM) and the dipole-dipole exchange between the two
C     states (term 3, ONIA_PW2_DIPOLE_DIPOLE; He, Kniehl, Wang,
C     arXiv:1809.07993). CIPI (the i pi parts of the P -> S
C     terms) and CDD (= PDD) are the parts of CONTR that the real emission
C     does not cancel and the MS-bar NRQCD counterterm removes
C     (ONIA_PW_NRQCD_POLE, ONIA_NRQCD_CT).
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), PMASS(NEXTERNAL_PHYS)
      %(real_dp_format)s CMASS(NEXTERNAL), CONTR, CIPI, CDD
      %(real_dp_format)s C1, C2, D1, D2, PDD
      CALL %(proc_prefix)sONIA_PW2_SOFT_TERM(1,P_PHYS,PMASS,CMASS,C1,D1)
      CALL %(proc_prefix)sONIA_PW2_SOFT_TERM(2,P_PHYS,PMASS,CMASS,C2,D2)
      CALL %(proc_prefix)sONIA_PW2_DIPOLE_DIPOLE(CMASS,PDD)
      CONTR=C1+C2+PDD
      CIPI=D1+D2
      CDD=PDD
      END

      SUBROUTINE %(proc_prefix)sONIA_PW2_SOFT_TERM(S,P_PHYS,PMASS,CMASS,CONTR,
     & CIPI)
C     The P -> S term of P-wave state S (1: ONIA_IPW, 2: ONIA_IPW2) with
C     the other state differentiated: ONIA_PW_SOFT_POLE of one P-wave state
C     with its amplitudes VS -> VS_S and its colour data
C     (onia_loop_pwsoft.inc, loop_onia.pwave_soft_current of state S; the
C     other state is a coloured leg if it is an octet). CIPI: its i pi
C     part, as in ONIA_PW_SOFT_POLE of one P-wave state.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      INTEGER S
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), PMASS(NEXTERNAL_PHYS)
      %(real_dp_format)s CMASS(NEXTERNAL), CONTR, CIPI
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_pwsoft.inc'
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s VS1(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VS2(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s GVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s PWK1(0:3), PWK2(0:3), PWM1, PWM2
      COMMON/%(proc_prefix)sPW2_SOFT/VS1,VS2,GVSS,VVSS,PWK1,PWK2,PWM1,PWM2
      %(complex_dp_format)s VS(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s NC
      PARAMETER (NC=3D0)
      %(real_dp_format)s K(0:3), PK(0:3), KTOT2, PKK, MK2, V, FAC, F
      %(real_dp_format)s MQ, MQB, R, MSUM, VK
      %(complex_dp_format)s Z, KV(NBORNAMPS)
      %(complex_dp_format)s JFLOW(ONIA_NFLOW,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s JS(PWS_NFMAX), %(proc_prefix)sONIA_SANDWICH
      INTEGER L, A, I, J, O, T, KL, IPHYS, KS, B
      INTEGER NINCOMING
      PARAMETER (NINCOMING=%(nincoming)d)
      %(real_dp_format)s PI, TERM
      LOGICAL PW_OUT
      CONTR=0D0
      CIPI=0D0
      PI=4D0*DATAN(1D0)
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW(1,O,T))
        ENDDO
      ENDDO
      IF (S.EQ.1) THEN
        KS=ONIA_IPW
        VS=VS1
      ELSE
        KS=ONIA_IPW2
        VS=VS2
      ENDIF
C     a produced state S (the i pi part of the massive kernel below)
      PW_OUT=.TRUE.
## if(OniaInitial){
      IF (ONIA_IN(KS).EQ.1) PW_OUT=.FALSE.
## }
      IPHYS=ONIA_MAPPING(ONIA_Q1(KS))
      K(0:3)=P_PHYS(0:3,IPHYS)
## if(OniaInitial){
C     a decaying state S: momentum -P and m_Q, m_Qbar exchanged, as for one
C     P-wave state (ONIA_PW_SOFT_POLE)
      IF (ONIA_IN(KS).EQ.1) K(0:3)=-K(0:3)
## }
      KTOT2=K(0)**2-K(1)**2-K(2)**2-K(3)**2
      MQ=CMASS(ONIA_Q1(KS))
      MQB=CMASS(ONIA_Q2(KS))
      R=MQ/MQB
## if(OniaInitial){
      IF (ONIA_IN(KS).EQ.1) R=MQB/MQ
## }
      MSUM=2D0+R+1D0/R
      FAC=FACT/DBLE(ONIA_IDEN)
C     the cross vectors k.VEC(k)
      DO L=1,PWS_NLINKS(S)
        A=PWS_AUX(L,S)
        IF (PWS_KIND(L,S).EQ.1) THEN
          IF (PWS_LABEL(A,S).EQ.'88') THEN
            F=MSUM/2D0
          ELSE
            F=MSUM/SQRT(2D0*NC)
          ENDIF
        ELSE
          F=(1D0/R-R)/2D0
        ENDIF
        IF (F.EQ.0D0) CYCLE
        KL=PWS_LEG(L,S)
        PK(0:3)=P_PHYS(0:3,KL)
        PKK=K(0)*PK(0)-K(1)*PK(1)-K(2)*PK(2)-K(3)*PK(3)
C       the colour basis of S-wave state A of state S
        B=A+(S-1)*PWS_NAUXMAX
        Z=(0D0,0D0)
        DO O=1,ONIA_NOTHERS
          DO T=1,ONIA_NJZT
            DO J=1,NBORNAMPS
              KV(J)=PK(0)*VS(J,0,O,T)-PK(1)*VS(J,1,O,T)
     &         -PK(2)*VS(J,2,O,T)-PK(3)*VS(J,3,O,T)
            ENDDO
            CALL %(proc_prefix)sONIA_PWS_FLOWS(B,KV,JS)
            Z=Z+%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW(1,O,T),
     &       PWS_SF_NF(B),JS,ONIA_NFLOW,PWS_FX_RE(1,1,L,S),
     &       PWS_FX_IM(1,1,L,S))
          ENDDO
        ENDDO
        VK=-2D0*FAC*F*SQRT(PWS_CNORM(A,S))*DBLE(Z)
        MK2=PMASS(KL)**2
        IF (MK2.EQ.0D0) THEN
          CONTR=CONTR+VK/PKK
        ELSE
          V=SQRT(1D0-MK2*KTOT2/PKK**2)
          CONTR=CONTR+VK/PKK*MK2*KTOT2/(2D0*V**3*PKK**2)
     &     *(2D0*V/(1D0-V**2)-LOG((1D0+V)/(1D0-V)))
C         k outgoing with state S: the i pi part of the kernel, as
C         in ONIA_PW_SOFT_POLE (k is the other state, an octet, in
C         e+ e- > chic0(1|3P01) Jpsi(1|3P18) g, Im Z from the Z)
          IF (PW_OUT.AND.KL.GT.NINCOMING) THEN
            TERM=2D0*FAC*F*SQRT(PWS_CNORM(A,S))*DIMAG(Z)/PKK
     &       *PI*MK2*KTOT2/(V**3*PKK**2)
            CONTR=CONTR+TERM
            CIPI=CIPI+TERM
          ENDIF
        ENDIF
      ENDDO
      END

## }
      SUBROUTINE %(proc_prefix)sONIA_PW2_KERNEL(W,F1,F2)
C     The dipole-dipole kernel of He, Kniehl, Wang (arXiv:1809.07993, eq.
C     (8)), w = v1.v2 >= 1: f1 = -W'(w)/2 and f2 = -W''(w)/2 of the
C     massive soft function W(w) = w ln(w+s)/s, s = sqrt(w^2-1); below
C     t = w^2-1 = 0.1 their series in t (f1(1) = -1/3, f2(1) = 1/5)
      IMPLICIT NONE
      %(real_dp_format)s W, F1, F2
      %(real_dp_format)s T, S, AK
      INTEGER K
      T=W**2-1D0
      IF (T.LT.0.1D0) THEN
        AK=1D0
        F1=-1D0/3D0
        F2=0D0
        DO K=1,18
          AK=AK*DBLE(2*K-1)/DBLE(2*K)
          F1=F1-(-T)**K*AK/DBLE(2*K+3)
          F2=F2+2D0*W*DBLE(K)*(-1D0)**(K+1)*AK*T**(K-1)/DBLE(2*K+3)
        ENDDO
      ELSE
        S=SQRT(T)
        F1=(LOG(W+S)-W*S)/(2D0*S**3)
        F2=((W**2+2D0)*S-3D0*W*LOG(W+S))/(2D0*S**5)
      ENDIF
      END
## if(not LoopInduced){

      SUBROUTINE %(proc_prefix)sONIA_PW2_DIPOLE_DIPOLE(CMASS,PDD)
C     The dipole-dipole exchange between the two P-wave bound states (term
C     3 of research/two_pwave/README.md, sect. 4.3), at the point of the
C     last ONIA_PREPARE, in units of alpha_s/(2 pi):
C       PDD = 4 [f1 Re Z_G + f2 Re Z_V] + 2 pi [Im Z_G/s^3 - 3 w Im Z_V/s^5]
C       Z_G = FAC sum conj(BPROJ) XDD GVSS,  Z_V = the same with VVSS,
C       XDD = sum_(S1'k1,S2'k2) sqrt(CN1 CN2) F1(k1) F2(k2)/(M1 M2) PDD_X
C     (PDD_X: the flow matrix PDD_FX between the Born colour flows and
C     those of the term, colour basis 2*PWS_NAUXMAX+N)
C     with w = K1.K2/(M1 M2), s = sqrt(w^2-1) and F the factors of Q_eff of
C     ONIA_PW_SOFT_POLE (Delta: MSUM/sqrt(2 N_c), D: MSUM/2, T: (1/r-r)/2)
      IMPLICIT NONE
      INTEGER NEXTERNAL, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s CMASS(NEXTERNAL), PDD
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_pwsoft.inc'
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s VS1(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VS2(NBORNAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s GVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VVSS(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s PWK1(0:3), PWK2(0:3), PWM1, PWM2
      COMMON/%(proc_prefix)sPW2_SOFT/VS1,VS2,GVSS,VVSS,PWK1,PWK2,PWM1,PWM2
      %(real_dp_format)s NC, PI
      PARAMETER (NC=3D0)
      %(complex_dp_format)s ZG, ZV
      %(complex_dp_format)s JFLOW(ONIA_NFLOW,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s JG(PWS_NFMAX), JV(PWS_NFMAX)
      %(complex_dp_format)s %(proc_prefix)sONIA_SANDWICH
      %(real_dp_format)s W, F1, F2, S, FK(2), R, MSUM, FAC, CN
      INTEGER N, I, J, O, T, ST, KS, B
      CHARACTER*2 LAB
      INTEGER KK
      PDD=0D0
      IF (PDD_N.EQ.0) RETURN
      PI=4D0*DATAN(1D0)
      FAC=FACT/DBLE(ONIA_IDEN)
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW(1,O,T))
        ENDDO
      ENDDO
      ZG=(0D0,0D0)
      ZV=(0D0,0D0)
      DO N=1,PDD_N
        DO ST=1,2
          IF (ST.EQ.1) THEN
            KS=ONIA_IPW
            LAB=PDD_LABEL1(N)
            KK=PDD_KIND1(N)
          ELSE
            KS=ONIA_IPW2
            LAB=PDD_LABEL2(N)
            KK=PDD_KIND2(N)
          ENDIF
          R=CMASS(ONIA_Q1(KS))/CMASS(ONIA_Q2(KS))
## if(OniaInitial){
          IF (ONIA_IN(KS).EQ.1) R=CMASS(ONIA_Q2(KS))/CMASS(ONIA_Q1(KS))
## }
          MSUM=2D0+R+1D0/R
          IF (KK.EQ.2) THEN
            FK(ST)=(1D0/R-R)/2D0
          ELSEIF (LAB.EQ.'88') THEN
            FK(ST)=MSUM/2D0
          ELSE
            FK(ST)=MSUM/SQRT(2D0*NC)
          ENDIF
## if(OniaInitial){
C         a decaying state: its dipole charge is that of the produced pair
C         of momentum -P with m_Q, m_Qbar exchanged, with the opposite sign
C         (as K -> -P in its P -> S term, ONIA_PW2_SOFT_TERM); the kernel
C         takes the physical w = v1.v2 >= 1
          IF (ONIA_IN(KS).EQ.1) FK(ST)=-FK(ST)
## }
        ENDDO
        IF (FK(1)*FK(2).EQ.0D0) CYCLE
        CN=SQRT(PDD_CNORM1(N)*PDD_CNORM2(N))*FK(1)*FK(2)/(PWM1*PWM2)
        B=2*PWS_NAUXMAX+N
        DO O=1,ONIA_NOTHERS
          DO T=1,ONIA_NJZT
            CALL %(proc_prefix)sONIA_PWS_FLOWS(B,GVSS(1,O,T),JG)
            CALL %(proc_prefix)sONIA_PWS_FLOWS(B,VVSS(1,O,T),JV)
            ZG=ZG+CN*%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW(1,O,T),
     &       PWS_SF_NF(B),JG,ONIA_NFLOW,PDD_FX_RE(1,1,N),PDD_FX_IM(1,1,N))
            ZV=ZV+CN*%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,JFLOW(1,O,T),
     &       PWS_SF_NF(B),JV,ONIA_NFLOW,PDD_FX_RE(1,1,N),PDD_FX_IM(1,1,N))
          ENDDO
        ENDDO
      ENDDO
      ZG=FAC*ZG
      ZV=FAC*ZV
      W=(PWK1(0)*PWK2(0)-PWK1(1)*PWK2(1)-PWK1(2)*PWK2(2)-PWK1(3)*PWK2(3))
     & /(PWM1*PWM2)
      CALL %(proc_prefix)sONIA_PW2_KERNEL(W,F1,F2)
      PDD=4D0*(F1*DBLE(ZG)+F2*DBLE(ZV))
## if(OniaInitial){
C     a decaying state and a produced one: no i pi part (sigma = 0)
      IF (ONIA_IN(ONIA_IPW).NE.ONIA_IN(ONIA_IPW2)) RETURN
## }
C     the i pi part of the soft function of two outgoing pairs (zero for
C     2 -> 2 processes, where Z_G and Z_V are real)
      S=SQRT(MAX(W**2-1D0,0D0))
      IF (S.GT.0D0) PDD=PDD+2D0*PI*(DIMAG(ZG)/S**3-3D0*W*DIMAG(ZV)/S**5)
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_PW_DIRECTION(P,H,IDIR,PD)
C     Two P-wave bound states: .TRUE. if the direction pair IDIR is computed
C     for the constituent helicity configuration H (all pairs of a live
C     configuration); PD are then its dual momenta
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER H, IDIR
      TYPE(DUAL) PD(0:3,NEXTERNAL)
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(proc_prefix)sONIA_PW_DIRECTION=LIVE(H)
      IF (.NOT.LIVE(H)) RETURN
      CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_PW_CT_INPUT(H,PASS,AMP,AMPL)
C     Two P-wave bound states: the counterterm amplitudes AMPL of the current
C     direction pair and their effective Born AMP: the mixed component with
C     W3 (PASS=1, every pair), the d/d eps1 component with W1 (PASS=2, once
C     per ILZ1), the d/d eps2 component with W2 (PASS=3, once per ILZ2) and
C     the value with W0 (PASS=4, on the first pair). .FALSE. if this pass
C     has no weight.
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMPL
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS, NCTAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d, NCTAMPS=%(nctamps)d)
      INTEGER H, PASS
      %(complex_dp_format)s AMP(NBORNAMPS), AMPL(3,NCTAMPS)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_dp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_dp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_dp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_dp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sPW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_dp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sPW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER I, K, COMP
      %(proc_prefix)sONIA_PW_CT_INPUT=.FALSE.
      IF (PASS.EQ.1) THEN
        AMP(1:NBORNAMPS)=W3(1:NBORNAMPS,H,PW_IDIR)
        COMP=3
      ELSEIF (PASS.EQ.2) THEN
        IF (PW_ILZ2.NE.1) RETURN
        AMP(1:NBORNAMPS)=W1(1:NBORNAMPS,H,PW_ILZ1)
        COMP=1
      ELSEIF (PASS.EQ.3) THEN
        IF (PW_ILZ1.NE.1) RETURN
        AMP(1:NBORNAMPS)=W2(1:NBORNAMPS,H,PW_ILZ2)
        COMP=2
      ELSE
        IF (PW_IDIR.NE.1) RETURN
        AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
        COMP=0
      ENDIF
      %(proc_prefix)sONIA_PW_CT_INPUT=ANY(AMP(1:NBORNAMPS).NE.(0D0,0D0))
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=PWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      END
## }

      SUBROUTINE %(proc_prefix)sPW_SPLIT_COEFS2(COEFS,C0,C1,C2,C3)
C     The four components of the dual coefficients of a loop vertex (two
C     P-wave bound states)
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(DUAL) COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C0(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C1(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C2(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s C3(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      INTEGER I, J, K
      DO K=1,MAXLWFSIZE
        DO J=0,VERTEXMAXCOEFS-1
          DO I=1,MAXLWFSIZE
            C0(I,J,K)=COEFS(I,J,K)%%COMP(0)
            C1(I,J,K)=COEFS(I,J,K)%%COMP(1)
            C2(I,J,K)=COEFS(I,J,K)%%COMP(2)
            C3(I,J,K)=COEFS(I,J,K)%%COMP(3)
          ENDDO
        ENDDO
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sPW_CREATE_LOOP_COEFS2(WL,DWL,DWL2,D2WL,RANK,LCUT_SIZE,
     & LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG)
C     Two P-wave bound states: the closed loop of the current direction pair
C     merged with its weights: its mixed component D2WL with W3 (every
C     pair); its d/d eps1 component DWL with W1 into the loop coefficients
C     and with V3A into P2 (once per ILZ1); its d/d eps2 component DWL2 with
C     W2 and with V3B into P1 (once per ILZ2); its value WL with W0, with
C     VW1 into P1, VW2 into P2, XW into PX and TW into PT (first pair)
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: P1 => PW2P1, P2 => PW2P2, PX => PW2PX, PT => PW2PT
      IMPLICIT NONE
      INTEGER NBORNAMPS, NCOMB, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NBORNAMPS=%(nbornamps)d, NCOMB=%(ncomb)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      %(complex_dp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL2(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s D2WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER, COLOR_ID, HELCONFIG
      %(complex_dp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sLCOEFS/LOOPCOEFS
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(complex_dp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_dp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_dp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_dp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_dp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sPW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_dp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sPW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER MU, NU
      CALL %(proc_prefix)sPW_MERGE_LOOP(D2WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,W3(1,HELCONFIG,PW_IDIR),LOOPCOEFS)
      IF (PW_ILZ2.EQ.1) THEN
        CALL %(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,W1(1,HELCONFIG,PW_ILZ1),LOOPCOEFS)
        DO MU=0,3
          CALL %(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,V3A(1,MU,HELCONFIG,PW_ILZ1),P2(0,1,1,MU))
        ENDDO
      ENDIF
      IF (PW_ILZ1.EQ.1) THEN
        CALL %(proc_prefix)sPW_MERGE_LOOP(DWL2,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,W2(1,HELCONFIG,PW_ILZ2),LOOPCOEFS)
        DO MU=0,3
          CALL %(proc_prefix)sPW_MERGE_LOOP(DWL2,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,V3B(1,MU,HELCONFIG,PW_ILZ2),P1(0,1,1,MU))
        ENDDO
      ENDIF
      IF (PW_IDIR.NE.1) RETURN
      CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,WEFF(1,HELCONFIG),LOOPCOEFS)
      CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,XW(1,HELCONFIG),PX)
      DO MU=0,3
        CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW1(1,MU,HELCONFIG),P1(0,1,1,MU))
        CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW2(1,MU,HELCONFIG),P2(0,1,1,MU))
        DO NU=0,3
          CALL %(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,TW(1,MU,NU,HELCONFIG),PT(0,1,1,MU,NU))
        ENDDO
      ENDDO
      END
## }

      SUBROUTINE %(proc_prefix)sONIA_PW_DOUBLED(I_SQSO,I_LOOPGROUP,CTMODE,NLOOPLINE,RANK,PL,M2L,RES,STABLE)
C     Two P-wave bound states: RES = RES + the propagator-derivative terms
C     of the loop group, for the lines J with the derivatives dS_J1 =
C     C1_J eps1 and dS_J2 = C2_J eps2 of their shifts (TIRust's shifts: S_1
C     the sum of PL, S_J that of the first J-1):
C     - line J doubled (rank RANK+1): the numerator
C         -2 sum_mu g_mu (S_J-l)^mu [C1_J P1(l;mu) + C2_J P2(l;mu)]
C         -2 C1_J C2_J PX(l)
C     - line J tripled (rank RANK+2): 8 C1_J C2_J T_JJ,
C     - lines J and JJ doubled, J /= JJ (rank RANK+2): 4 C1_J C2_JJ T_JJJ,
C     T_JK = sum_mu,nu g_mu g_nu (S_J-l)^mu (S_K-l)^nu PT(l;mu,nu)
C     (onia_loop.f header). PL and M2L are the lines and masses of the loop
C     (TIR_interface.f), the derivatives of PL those of the last LOOP_n
C     (PW_DPL along PW_EPS1, PW_DPL2 along PW_EPS2).
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: P1 => PW2P1, P2 => PW2P2, PX => PW2PX, PT => PW2PT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NEXTERNAL=%(nexternal)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      INTEGER I_SQSO, I_LOOPGROUP, CTMODE, NLOOPLINE, RANK
      %(real_dp_format)s PL(0:3,NLOOPLINE)
      %(complex_dp_format)s M2L(NLOOPLINE)
      %(complex_dp_format)s RES(3)
      LOGICAL STABLE
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_dp_format)s PW_DPL(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sPW_DPL/PW_DPL
      %(complex_dp_format)s PW_DPL2(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sPW_DPL2/PW_DPL2
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_dp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sPW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      %(real_dp_format)s SHIFT(0:3,NLOOPLINE), PLC(0:3,NLOOPLINE), PREFIX, G(0:3)
      %(real_dp_format)s C1(NLOOPLINE), C2(NLOOPLINE), F
      %(complex_dp_format)s DS1(0:3,NLOOPLINE), DS2(0:3,NLOOPLINE), DP1, DP2
      %(complex_dp_format)s EE, EN1, EN2, PC
      %(complex_dp_format)s M2LC(NLOOPLINE)
      %(complex_dp_format)s QC(0:LOOPMAXCOEFS-1), TIRCOEFS(0:LOOPMAXCOEFS-1,3)
      INTEGER POWERS(NLOOPLINE), I, J, JJ, K, MU, NU, NC, NC1, NC2, KK, S
      LOGICAL OK
      LOGICAL PW_REFUSED
      COMMON/%(proc_prefix)sPW_REFUSED/PW_REFUSED
      DATA G/1D0,-1D0,-1D0,-1D0/
      IF (RANK+2.GT.%(maxrank)d) THEN
        WRITE(*,*) 'ERROR:: two P-wave states: rank',RANK+2,'above the maximal rank'
        STOP 1
      ENDIF
      NC=NCOEF_R(RANK)
      NC1=NCOEF_R(RANK+1)
      NC2=NCOEF_R(RANK+2)
      IF (ALL(P1(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.(0D0,0D0)).AND.
     & ALL(P2(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.(0D0,0D0)).AND.
     & ALL(PX(0:NC-1,I_SQSO,I_LOOPGROUP).EQ.(0D0,0D0)).AND.
     & ALL(PT(0:NC-1,I_SQSO,I_LOOPGROUP,0:3,0:3).EQ.(0D0,0D0))) RETURN
      DO I=0,3
        SHIFT(I,1)=0D0
        DS1(I,1)=(0D0,0D0)
        DS2(I,1)=(0D0,0D0)
        DO J=1,NLOOPLINE
          SHIFT(I,1)=SHIFT(I,1)+PL(I,J)
          DS1(I,1)=DS1(I,1)+PW_DPL(I,J)
          DS2(I,1)=DS2(I,1)+PW_DPL2(I,J)
        ENDDO
        PREFIX=0D0
        DP1=(0D0,0D0)
        DP2=(0D0,0D0)
        DO J=2,NLOOPLINE
          PREFIX=PREFIX+PL(I,J-1)
          DP1=DP1+PW_DPL(I,J-1)
          DP2=DP2+PW_DPL2(I,J-1)
          SHIFT(I,J)=PREFIX
          DS1(I,J)=DP1
          DS2(I,J)=DP2
        ENDDO
      ENDDO
      EN1=(0D0,0D0)
      EN2=(0D0,0D0)
      DO MU=0,3
        EN1=EN1+G(MU)*PW_EPS1(MU)*DCONJG(PW_EPS1(MU))
        EN2=EN2+G(MU)*PW_EPS2(MU)*DCONJG(PW_EPS2(MU))
      ENDDO
C     C1_J = dS_J1.eps1*/(eps1.eps1*), C2_J the same for the second state:
C     integers, zero for J=1
      DO J=1,NLOOPLINE
        DO S=1,2
          EE=(0D0,0D0)
          DO MU=0,3
            IF (S.EQ.1) THEN
              EE=EE+G(MU)*DS1(MU,J)*DCONJG(PW_EPS1(MU))
            ELSE
              EE=EE+G(MU)*DS2(MU,J)*DCONJG(PW_EPS2(MU))
            ENDIF
          ENDDO
          IF (S.EQ.1) THEN
            EE=EE/EN1
          ELSE
            EE=EE/EN2
          ENDIF
          F=DBLE(EE)
          IF (ABS(F).LT.0.5D0.AND.ABS(EE).LT.1D-8) THEN
            F=0D0
          ELSEIF (ABS(F-NINT(F)).GT.1D-8.OR.ABS(DIMAG(EE)).GT.1D-8.OR.J.EQ.1) THEN
            WRITE(*,*) 'ERROR:: P-wave: unexpected derivative of a loop line',J,S,EE
            STABLE=.FALSE.
            RETURN
          ELSE
            F=DBLE(NINT(F))
          ENDIF
          IF (S.EQ.1) THEN
            C1(J)=F
          ELSE
            C2(J)=F
          ENDIF
        ENDDO
      ENDDO
C     Line J doubled
      DO J=1,NLOOPLINE
        IF (C1(J).EQ.0D0.AND.C2(J).EQ.0D0) CYCLE
        DO K=0,NC1-1
          QC(K)=(0D0,0D0)
        ENDDO
        DO MU=0,3
          DO K=0,NC-1
            PC=C1(J)*P1(K,I_SQSO,I_LOOPGROUP,MU)+C2(J)*P2(K,I_SQSO,I_LOOPGROUP,MU)
            IF (PC.EQ.(0D0,0D0)) CYCLE
            QC(K)=QC(K)-2D0*G(MU)*SHIFT(MU,J)*PC
            KK=COMB_COEF_POS(K,MU+1)
            QC(KK)=QC(KK)+2D0*G(MU)*PC
          ENDDO
        ENDDO
        IF (C1(J).NE.0D0.AND.C2(J).NE.0D0) THEN
          DO K=0,NC-1
            QC(K)=QC(K)-2D0*C1(J)*C2(J)*PX(K,I_SQSO,I_LOOPGROUP)
          ENDDO
        ENDIF
        IF (ALL(QC(0:NC1-1).EQ.(0D0,0D0))) CYCLE
        DO I=1,NLOOPLINE
          POWERS(I)=1
        ENDDO
        POWERS(J)=2
        PLC=PL
        M2LC=M2L
        CALL %(proc_prefix)sTIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+1,POWERS,PLC,M2LC,
     &   TIRCOEFS,OK)
        IF (.NOT.OK) THEN
          STABLE=.FALSE.
          PW_REFUSED=.TRUE.
          RETURN
        ENDIF
        DO I=1,3
          DO K=0,NC1-1
            RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
          ENDDO
        ENDDO
      ENDDO
C     Line J tripled (JJ=J) and lines J and JJ doubled (JJ /= J)
      DO J=1,NLOOPLINE
        IF (C1(J).EQ.0D0) CYCLE
        DO JJ=1,NLOOPLINE
          IF (C2(JJ).EQ.0D0) CYCLE
          IF (J.EQ.JJ) THEN
            F=8D0*C1(J)*C2(JJ)
          ELSE
            F=4D0*C1(J)*C2(JJ)
          ENDIF
          DO K=0,NC2-1
            QC(K)=(0D0,0D0)
          ENDDO
          DO MU=0,3
            DO NU=0,3
              DO K=0,NC-1
                PC=PT(K,I_SQSO,I_LOOPGROUP,MU,NU)
                IF (PC.EQ.(0D0,0D0)) CYCLE
                PC=F*G(MU)*G(NU)*PC
C               (S_J-l)^mu (S_JJ-l)^nu
                QC(K)=QC(K)+SHIFT(MU,J)*SHIFT(NU,JJ)*PC
                KK=COMB_COEF_POS(K,MU+1)
                QC(KK)=QC(KK)-SHIFT(NU,JJ)*PC
                QC(COMB_COEF_POS(KK,NU+1))=QC(COMB_COEF_POS(KK,NU+1))+PC
                KK=COMB_COEF_POS(K,NU+1)
                QC(KK)=QC(KK)-SHIFT(MU,J)*PC
              ENDDO
            ENDDO
          ENDDO
          IF (ALL(QC(0:NC2-1).EQ.(0D0,0D0))) CYCLE
          DO I=1,NLOOPLINE
            POWERS(I)=1
          ENDDO
          IF (J.EQ.JJ) THEN
            POWERS(J)=3
          ELSE
            POWERS(J)=2
            POWERS(JJ)=2
          ENDIF
          PLC=PL
          M2LC=M2L
          CALL %(proc_prefix)sTIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+2,POWERS,PLC,M2LC,
     &     TIRCOEFS,OK)
          IF (.NOT.OK) THEN
            STABLE=.FALSE.
            PW_REFUSED=.TRUE.
            RETURN
          ENDIF
          DO I=1,3
            DO K=0,NC2-1
              RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      END
## }

C ----------------------------------------------------------------------
C  The P-wave bound state in quadruple precision (the routines above in
C  real*16, complex*32 and MP_Dual)
C ----------------------------------------------------------------------

      SUBROUTINE %(proc_prefix)sMP_ONIA_CG(L,LZ,S,SZ,J,JZ,CG)
C     The Clebsch-Gordan coefficient <L LZ; S SZ|J JZ> in quadruple
C     precision: the square of the double-precision one (CLEBSCH_GORDAN) is
C     a rational of small denominator for these spins
      IMPLICIT NONE
      INTEGER L, LZ, S, SZ, J, JZ, Q, N
      %(real_mp_format)s CG
      REAL*8 CGD, C2
      CALL CLEBSCH_GORDAN(L,LZ,S,SZ,J,JZ,CGD)
      C2=CGD**2
      DO Q=1,120
        N=NINT(C2*Q)
        IF (ABS(C2-DBLE(N)/DBLE(Q)).LT.1D-12) THEN
          CG=SIGN(SQRT(REAL(N,KIND=16)/REAL(Q,KIND=16)),REAL(CGD,KIND=16))
          RETURN
        ENDIF
      ENDDO
      WRITE(*,*) 'ERROR:: no rational Clebsch-Gordan coefficient',CGD
      STOP 1
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_EPSILONS(P)
C     The directions eps(L_z) of the relative momentum, ILZ = L_z+2
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_mp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sMP_PW_EPS/EPSLZ
      %(real_mp_format)s CMASS(NEXTERNAL)
      TYPE(MP_DUAL) KD(0:3)
      TYPE(MP_ALOHA) EPSW
      INTEGER I, ILZ, Q1, Q2
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      Q1=ONIA_Q1(ONIA_IPW)
      Q2=ONIA_Q2(ONIA_IPW)
      DO I=0,3
        KD(I)=P(I,Q1)+P(I,Q2)
      ENDDO
      DO ILZ=1,3
## if(OniaInitial){
        CALL MP_VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,1-2*ONIA_IN(ONIA_IPW),
     &   EPSW)
## } else {
        CALL MP_VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,+1,EPSW)
## }
        DO I=0,3
          EPSLZ(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_SET_DUAL(P,ILZ,PD)
C     The dual constituent momenta for the direction ILZ
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER ILZ
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_mp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sMP_PW_EPS/EPSLZ
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER I, J
      DO J=1,NEXTERNAL
        DO I=0,3
          PD(I,J)=P(I,J)
        ENDDO
      ENDDO
      DO I=0,3
        PD(I,ONIA_Q1(ONIA_IPW))%%COMP(1)=EPSLZ(I,ILZ)
        PD(I,ONIA_Q2(ONIA_IPW))%%COMP(1)=-EPSLZ(I,ILZ)
        PW_EPS(I)=EPSLZ(I,ILZ)
      ENDDO
      PW_ILZ=ILZ
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_PROJ(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a bound state for dual constituent momenta
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(MP_DUAL) P1(0:3), P2(0:3), P3(0:3), PROJ, TMP
      %(real_mp_format)s M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      TYPE(MP_ALOHA) FI, FO, VC
      %(complex_mp_format)s CI
      PARAMETER (CI=(0.0E0_16,1.0E0_16))
      CALL MP_IXXXXX(P1,M1,NHEL1,+1,1,FI)
      CALL MP_OXXXXX(P2,M2,NHEL2,-1,1,FO)
      IF (SPIN.EQ.0) THEN
        TMP = -FI%%W(1)*FO%%W(1)-FI%%W(2)*FO%%W(2)+FI%%W(3)*FO%%W(3)
     &        +FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL MP_VXXXXX(P3,M3,NHEL3,+1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5E0_16/SQRT(2.0E0_16*M1*M2)*TMP
      END

## if(OniaInitial){

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_PROJ_IN(P1,M1,NHEL1,P2,M2,NHEL2,P3,M3,NHEL3,SPIN,PROJ)
C     The spin projector of a decaying (initial-state) bound state
C     in quadruple precision, as ONIA_PROJ_IN (ONIA_PROJ_DUAL_IN) of the tree-level output. The amplitude
C     carries u(p1) and vbar(p2) of the incoming constituents; the
C     projector is ubar(p1) Gamma' v(p2)/(2 sqrt(2 m1 m2)), with
C     Gamma' = gamma0 Gamma^+ gamma0: -gamma5 for spin 0, an
C     incoming polarisation for spin 1.
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(MP_DUAL) P1(0:3), P2(0:3), P3(0:3), PROJ, TMP
      %(real_mp_format)s M1, M2, M3
      INTEGER NHEL1, NHEL2, NHEL3, SPIN
      TYPE(MP_ALOHA) FI, FO, VC
      %(complex_mp_format)s CI
      PARAMETER (CI=(0.0E0_16,1.0E0_16))
      CALL MP_OXXXXX(P1,M1,NHEL1,+1,1,FO)
      CALL MP_IXXXXX(P2,M2,NHEL2,-1,1,FI)
      IF (SPIN.EQ.0) THEN
        TMP = FI%%W(1)*FO%%W(1)+FI%%W(2)*FO%%W(2)-FI%%W(3)*FO%%W(3)
     &        -FI%%W(4)*FO%%W(4)
      ELSEIF (SPIN.EQ.1) THEN
        CALL MP_VXXXXX(P3,M3,NHEL3,-1,VC)
        TMP = (FI%%W(1)*FO%%W(4)-FI%%W(3)*FO%%W(2))*(VC%%W(2)+CI*VC%%W(3))
     &      + (FI%%W(2)*FO%%W(3)-FI%%W(4)*FO%%W(1))*(VC%%W(2)-CI*VC%%W(3))
     &      + (FI%%W(1)*FO%%W(3)+FI%%W(4)*FO%%W(2))*(VC%%W(1)+VC%%W(4))
     &      + (FI%%W(2)*FO%%W(4)+FI%%W(3)*FO%%W(1))*(VC%%W(1)-VC%%W(4))
      ELSE
        WRITE(*,*) 'ERROR:: spin projector not implemented for spin',SPIN
        STOP 1
      ENDIF
      PROJ = 0.5E0_16/SQRT(2.0E0_16*M1*M2)*TMP
      END
## }

      SUBROUTINE %(proc_prefix)sMP_ONIA_BORN_AMPS(P,NHEL,H,IC)
C     The (dual) Born amplitudes for the dual momenta P, quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWW, MPPWAMP
      IMPLICIT NONE
      INTEGER NEXTERNAL, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s ZERO
      PARAMETER (ZERO=0.0E0_16)
      TYPE(MP_DUAL) P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL), H
      INTEGER FLAVOR(NEXTERNAL)
      DATA FLAVOR /NEXTERNAL*1/
      INCLUDE 'mp_coupl_same_name.inc'
%(onia_mp_born_calls)s
      END

## if(not OniaPwave2){
## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     The weights of the P-wave bound state in quadruple precision (as
C     ONIA_PREPARE, without the Born matrix element)
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMP, %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s EPSLZ(0:3,3)
      COMMON/%(proc_prefix)sMP_PW_EPS/EPSLZ
      %(complex_mp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_mp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      %(complex_mp_format)s A0(NBORNAMPS,NCOMB), A1(NBORNAMPS,NCOMB,3), CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_mp_format)s CMASS(NEXTERNAL), CG, FACT
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      INTEGER H, T, K, I, O, Q1, Q2, ILZ, LZ, SZ, MU
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
      CALL %(proc_prefix)sMP_ONIA_PW_EPSILONS(P)
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO ILZ=1,3
          LZ=ILZ-2
          CALL %(proc_prefix)sMP_ONIA_PW_SET_DUAL(P,ILZ,PD)
          DO T=1,ONIA_NJZT
            PR=(1.0E0_16,0.0E0_16)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW) THEN
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=CZERO
                  EXIT
                ENDIF
                CALL %(proc_prefix)sMP_ONIA_CG(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1.0E0_16
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PR0(T,H,ILZ)=PR%%COMP(0)
            PR1(T,H,ILZ)=PR%%COMP(1)
            IF (PR0(T,H,ILZ).NE.CZERO.OR.PR1(T,H,ILZ).NE.CZERO) ACTIVE(H)=.TRUE.
          ENDDO
        ENDDO
      ENDDO
      DO H=1,NCOMB
        A0(1:NBORNAMPS,H)=CZERO
        A1(1:NBORNAMPS,H,1:3)=CZERO
        IF (.NOT.ACTIVE(H)) CYCLE
        DO I=1,NEXTERNAL
          NHEL(I)=ONIA_HELC(I,H)
        ENDDO
        DO ILZ=1,3
          CALL %(proc_prefix)sMP_ONIA_PW_SET_DUAL(P,ILZ,PD)
          CALL %(proc_prefix)sMP_ONIA_BORN_AMPS(PD,NHEL,H,IC)
          DO I=1,NBORNAMPS
            A0(I,H)=MPPWAMP(I)%%COMP(0)
            A1(I,H,ILZ)=MPPWAMP(I)%%COMP(1)
          ENDDO
        ENDDO
      ENDDO
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=CZERO
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO ILZ=1,3
            BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &       +PR0(T,H,ILZ)*A1(1:NBORNAMPS,H,ILZ)+PR1(T,H,ILZ)*A0(1:NBORNAMPS,H)
          ENDDO
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=CZERO
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=CZERO
        ENDDO
      ENDIF
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=CZERO
        W2(1:NBORNAMPS,H,1:3)=CZERO
        VW(1:NBORNAMPS,0:3,H)=CZERO
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO ILZ=1,3
            WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &       +CONJG(PR1(T,H,ILZ))*BPROJ(1:NBORNAMPS,O,T)
            W2(1:NBORNAMPS,H,ILZ)=W2(1:NBORNAMPS,H,ILZ)
     &       +CONJG(PR0(T,H,ILZ))*BPROJ(1:NBORNAMPS,O,T)
          ENDDO
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
        W2(1:NBORNAMPS,H,1:3)=FACT*W2(1:NBORNAMPS,H,1:3)
        DO ILZ=1,3
          DO MU=0,3
            VW(1:NBORNAMPS,MU,H)=VW(1:NBORNAMPS,MU,H)
     &       +W2(1:NBORNAMPS,H,ILZ)*CONJG(EPSLZ(MU,ILZ))
          ENDDO
        ENDDO
      ENDDO
      DO H=1,NCOMB
        FIRSTLZ(H)=0
        DO ILZ=1,3
          LZLIVE(H,ILZ)=ANY(W2(1:NBORNAMPS,H,ILZ).NE.CZERO)
          IF (LZLIVE(H,ILZ).AND.FIRSTLZ(H).EQ.0) FIRSTLZ(H)=ILZ
        ENDDO
        IF (FIRSTLZ(H).EQ.0.AND.ANY(WEFF(1:NBORNAMPS,H).NE.CZERO)) THEN
          FIRSTLZ(H)=1
          LZLIVE(H,1)=.TRUE.
        ENDIF
        LIVE(H)=FIRSTLZ(H).NE.0
      ENDDO
      END

## }
      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_PW_DIRECTION(P,H,ILZ,PD)
C     As ONIA_PW_DIRECTION, in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER H, ILZ
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL)
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(proc_prefix)sMP_ONIA_PW_DIRECTION=LZLIVE(H,ILZ)
      IF (.NOT.LZLIVE(H,ILZ)) RETURN
      CALL %(proc_prefix)sMP_ONIA_PW_SET_DUAL(P,ILZ,PD)
      PW_FIRST=ILZ.EQ.FIRSTLZ(H)
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_PW_CT_INPUT(H,PASS,AMP,AMPL)
C     As ONIA_PW_CT_INPUT, in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMPL
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS, NCTAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d, NCTAMPS=%(nctamps)d)
      INTEGER H, PASS
      %(complex_mp_format)s AMP(NBORNAMPS), AMPL(3,NCTAMPS), CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER I, K, COMP
      IF (PASS.EQ.1) THEN
        AMP(1:NBORNAMPS)=W2(1:NBORNAMPS,H,PW_ILZ)
        COMP=1
      ELSE
        IF (.NOT.PW_FIRST) THEN
          %(proc_prefix)sMP_ONIA_PW_CT_INPUT=.FALSE.
          RETURN
        ENDIF
        AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
        COMP=0
      ENDIF
      %(proc_prefix)sMP_ONIA_PW_CT_INPUT=ANY(AMP(1:NBORNAMPS).NE.CZERO)
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=MPPWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      END
## }

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_CT(H,HEL_MULT,ANS)
C     ANS = ANS + the interference of the counterterm amplitudes of the
C     current direction with their effective Born (MP_ONIA_PW_CT_INPUT: the
C     derivative with W2, on the first direction the value with W1), in
C     quadruple precision
      IMPLICIT NONE
      INTEGER NBORNAMPS, NCTAMPS, NCOLORROWS
      PARAMETER (NBORNAMPS=%(nbornamps)d, NCTAMPS=%(nctamps)d, NCOLORROWS=%(nloopamps)d)
      INTEGER    NSO, NSQUAREDSO, NAMPSO
      PARAMETER (NSO=%(nSO)d, NSQUAREDSO=%(nSquaredSO)d, NAMPSO=%(nAmpSO)d)
      %(complex_mp_format)s IMAG1
      PARAMETER (IMAG1=(0.0E0_16,1.0E0_16))
      INTEGER H, HEL_MULT
      %(real_mp_format)s ANS(3,0:NSQUAREDSO), TEMP2
      %(complex_mp_format)s AMP(NBORNAMPS), AMPL(3,NCTAMPS), CTEMP, CFTOT
      INTEGER PASS, I, J, K, ITEMP
      LOGICAL %(proc_prefix)sMP_ONIA_PW_CT_INPUT
      INTEGER %(proc_prefix)sML5SOINDEX_FOR_BORN_AMP, %(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP
      INTEGER %(proc_prefix)sML5SQSOINDEX
      INTEGER CF_D(NCOLORROWS,%(color_matrix_size)s)
      INTEGER CF_N(NCOLORROWS,%(color_matrix_size)s)
      COMMON/%(proc_prefix)sCF/CF_D,CF_N
      INTEGER SQSO_TARGET
      COMMON/%(proc_prefix)sSOCHOICE/SQSO_TARGET
      LOGICAL UVCT_REQ_SO_DONE,MP_UVCT_REQ_SO_DONE,CT_REQ_SO_DONE,MP_CT_REQ_SO_DONE
      LOGICAL LOOP_REQ_SO_DONE,MP_LOOP_REQ_SO_DONE,CTCALL_REQ_SO_DONE,FILTER_SO
      COMMON/%(proc_prefix)sSO_REQS/UVCT_REQ_SO_DONE,MP_UVCT_REQ_SO_DONE,CT_REQ_SO_DONE,
     & MP_CT_REQ_SO_DONE,LOOP_REQ_SO_DONE,MP_LOOP_REQ_SO_DONE,CTCALL_REQ_SO_DONE,FILTER_SO
## if(OniaPwave2){
C     (two P-wave bound states: the four components of each direction pair)
      DO PASS=1,4
## } else {
      DO PASS=1,2
## }
        IF (.NOT.%(proc_prefix)sMP_ONIA_PW_CT_INPUT(H,PASS,AMP,AMPL)) CYCLE
        DO J=1,NBORNAMPS
          CTEMP=HEL_MULT*2.0E0_16*CONJG(AMP(J))
          DO I=1,NCTAMPS
            CFTOT=CMPLX(CF_N(I,J)/REAL(ABS(CF_D(I,J)),KIND=16),0.0E0_16,KIND=16)
            IF (CF_D(I,J).LT.0) CFTOT=CFTOT*IMAG1
            ITEMP=%(proc_prefix)sML5SQSOINDEX(%(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP(I),
     &       %(proc_prefix)sML5SOINDEX_FOR_BORN_AMP(J))
            IF (.NOT.FILTER_SO.OR.SQSO_TARGET.EQ.ITEMP) THEN
              DO K=1,3
                TEMP2=REAL(CFTOT*AMPL(K,I)*CTEMP,KIND=16)
                ANS(K,ITEMP)=ANS(K,ITEMP)+TEMP2
                ANS(K,0)=ANS(K,0)+TEMP2
              ENDDO
            ENDIF
          ENDDO
        ENDDO
      ENDDO
      END

## }
      SUBROUTINE MP_%(proc_prefix)sPW_SPLIT_COEFS(COEFS,C0,C1)
C     The value and the derivative of the dual coefficients of a loop vertex
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(MP_DUAL) COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C0(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C1(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      INTEGER I, J, K
      DO K=1,MAXLWFSIZE
        DO J=0,VERTEXMAXCOEFS-1
          DO I=1,MAXLWFSIZE
            C0(I,J,K)=COEFS(I,J,K)%%COMP(0)
            C1(I,J,K)=COEFS(I,J,K)%%COMP(1)
          ENDDO
        ENDDO
      ENDDO
      END

      SUBROUTINE MP_%(proc_prefix)sPW_ADD_WL(A,RANK,LCUT_SIZE,OUT_SIZE,OUT)
C     OUT = OUT + A for the loop wavefunctions of rank RANK
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      %(complex_mp_format)s A(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s OUT(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, OUT_SIZE, I, J, K
      DO I=1,LCUT_SIZE
        DO K=0,NCOEF_R(RANK)-1
          DO J=1,OUT_SIZE
            OUT(J,K,I)=OUT(J,K,I)+A(J,K,I)
          ENDDO
        ENDDO
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE MP_%(proc_prefix)sPW_MERGE_LOOP(LOOP_WF,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,
     & SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG,WEIGHT,TARGET)
C     MP_CREATE_LOOP_COEFS with the effective Born WEIGHT and the polynomials
C     TARGET in place of AMP and LOOPCOEFS
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      INTEGER NBORNAMPS
      PARAMETER (NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s ZERO,ONE
      PARAMETER (ZERO=0.0E0_16,ONE=1.0E0_16)
      %(complex_mp_format)s IMAG1
      PARAMETER (IMAG1=(ZERO,ONE))
      %(complex_mp_format)s CMPLX_ZERO
      PARAMETER (CMPLX_ZERO=(ZERO,ZERO))
      INTEGER    NCOLORROWS
      PARAMETER (NCOLORROWS=%(nloopamps)d)
      INTEGER    NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      INTEGER    NCOMB
      PARAMETER (NCOMB=%(ncomb)d)
      INTEGER    NSO, NSQUAREDSO, NAMPSO
      PARAMETER (NSO=%(nSO)d, NSQUAREDSO=%(nSquaredSO)d, NAMPSO=%(nAmpSO)d)
      %(complex_mp_format)s LOOP_WF(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, COLOR_ID, SYMFACT, MULTIPLIER, LCUT_SIZE, HELCONFIG, LOOP_GROUP_NUMBER
      %(complex_mp_format)s WEIGHT(NBORNAMPS)
      %(complex_mp_format)s TARGET(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      %(complex_mp_format)s CFTOT
      %(complex_mp_format)s CONST(NAMPSO)
      INTEGER I
      INTEGER %(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP, %(proc_prefix)sML5SQSOINDEX
      INTEGER CF_D(NCOLORROWS,%(color_matrix_size)s)
      INTEGER CF_N(NCOLORROWS,%(color_matrix_size)s)
      COMMON/%(proc_prefix)sCF/CF_D,CF_N
      LOGICAL CHECKPHASE
      LOGICAL HELDOUBLECHECKED
      COMMON/%(proc_prefix)sINIT/CHECKPHASE, HELDOUBLECHECKED
      INTEGER HELOFFSET
      INTEGER GOODHEL(NCOMB)
      LOGICAL GOODAMP(NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sFILTERS/GOODAMP,GOODHEL,HELOFFSET
      INTEGER HELPICKED
      COMMON/%(proc_prefix)sHELCHOICE/HELPICKED
      INTEGER BORNAMP_SO(NBORNAMPS)
      INTEGER LOOPAMP_SQSO(NAMPSO,NCOLORROWS)
      COMMON/%(proc_prefix)sSOTABLES/BORNAMP_SO,LOOPAMP_SQSO
      DO I=1,NAMPSO
        CONST(I)=CMPLX_ZERO
      ENDDO
      DO I=1,NBORNAMPS
        IF (WEIGHT(I).EQ.CMPLX_ZERO) CYCLE
        CFTOT=CMPLX(CF_N(COLOR_ID,I)/(ONE*ABS(CF_D(COLOR_ID,I))),ZERO,KIND=16)
        IF(CF_D(COLOR_ID,I).LT.0) CFTOT=CFTOT*IMAG1
        CONST(BORNAMP_SO(I))=CONST(BORNAMP_SO(I))+CFTOT*CONJG(WEIGHT(I))
      ENDDO
      DO I=1,NAMPSO
        IF (CONST(I).NE.CMPLX_ZERO) THEN
          CONST(I)=(CONST(I)*MULTIPLIER)/SYMFACT
          IF (.NOT.CHECKPHASE.AND.HELDOUBLECHECKED.AND.HELPICKED.EQ.-1) THEN
            CONST(I)=CONST(I)*GOODHEL(HELCONFIG)
          ENDIF
          IF (LOOPAMP_SQSO(I,COLOR_ID).EQ.0) LOOPAMP_SQSO(I,COLOR_ID)=
     &     %(proc_prefix)sML5SQSOINDEX(I,%(proc_prefix)sML5SOINDEX_FOR_LOOP_AMP(COLOR_ID))
          CALL MP_%(proc_prefix)sMERGE_WL(LOOP_WF,RANK,LCUT_SIZE,CONST(I),
     &     TARGET(0,LOOPAMP_SQSO(I,COLOR_ID),LOOP_GROUP_NUMBER))
        ENDIF
      ENDDO
      END

      SUBROUTINE MP_%(proc_prefix)sPW_CREATE_LOOP_COEFS(WL,DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,
     & SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG)
C     As PW_CREATE_LOOP_COEFS, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => MPPWPCOEFS
      IMPLICIT NONE
      INTEGER NBORNAMPS, NCOMB, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NBORNAMPS=%(nbornamps)d, NCOMB=%(ncomb)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      %(complex_mp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER, COLOR_ID, HELCONFIG
      %(complex_mp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_LCOEFS/LOOPCOEFS
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      INTEGER MU
      CALL MP_%(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,W2(1,HELCONFIG,PW_ILZ),LOOPCOEFS)
      IF (.NOT.PW_FIRST) RETURN
      CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,WEFF(1,HELCONFIG),LOOPCOEFS)
      DO MU=0,3
        CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW(1,MU,HELCONFIG),PCOEFS(0,1,1,MU))
      ENDDO
      END

## }
## if(not OniaPwave2){
      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_DOUBLED(I_SQSO,I_LOOPGROUP,CTMODE,NLOOPLINE,RANK,PL,M2L,RES,STABLE)
C     As ONIA_PW_DOUBLED, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => MPPWPCOEFS
      IMPLICIT NONE
      INTEGER NEXTERNAL, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NEXTERNAL=%(nexternal)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      INTEGER I_SQSO, I_LOOPGROUP, CTMODE, NLOOPLINE, RANK
      %(real_mp_format)s PL(0:3,NLOOPLINE)
      %(mass_dp_format)s M2L(NLOOPLINE)
      %(complex_mp_format)s RES(3)
      LOGICAL STABLE
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_mp_format)s MP_PW_DPL(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sMP_PW_DPL/MP_PW_DPL
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(real_mp_format)s SHIFT(0:3,NLOOPLINE), PLC(0:3,NLOOPLINE), PREFIX, G(0:3), C
      %(complex_mp_format)s DSHIFT(0:3,NLOOPLINE), DPREFIX, EE, EN, PC, CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      %(mass_dp_format)s M2LC(NLOOPLINE)
      %(complex_mp_format)s QC(0:LOOPMAXCOEFS-1), TIRCOEFS(0:LOOPMAXCOEFS-1,3)
      INTEGER POWERS(NLOOPLINE), I, J, K, MU, NC, NC1, KK
      LOGICAL OK
      LOGICAL PW_REFUSED
      COMMON/%(proc_prefix)sPW_REFUSED/PW_REFUSED
      DATA G/1.0E0_16,-1.0E0_16,-1.0E0_16,-1.0E0_16/
      IF (RANK+1.GT.%(maxrank)d) THEN
        WRITE(*,*) 'ERROR:: P-wave: rank',RANK+1,'above the maximal rank'
        STOP 1
      ENDIF
      NC=NCOEF_R(RANK)
      NC1=NCOEF_R(RANK+1)
      IF (ALL(PCOEFS(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.CZERO)) RETURN
      DO I=0,3
        SHIFT(I,1)=0.0E0_16
        DSHIFT(I,1)=CZERO
        DO J=1,NLOOPLINE
          SHIFT(I,1)=SHIFT(I,1)+PL(I,J)
          DSHIFT(I,1)=DSHIFT(I,1)+MP_PW_DPL(I,J)
        ENDDO
        PREFIX=0.0E0_16
        DPREFIX=CZERO
        DO J=2,NLOOPLINE
          PREFIX=PREFIX+PL(I,J-1)
          DPREFIX=DPREFIX+MP_PW_DPL(I,J-1)
          SHIFT(I,J)=PREFIX
          DSHIFT(I,J)=DPREFIX
        ENDDO
      ENDDO
      EN=CZERO
      DO MU=0,3
        EN=EN+G(MU)*PW_EPS(MU)*CONJG(PW_EPS(MU))
      ENDDO
      DO J=1,NLOOPLINE
        EE=CZERO
        DO MU=0,3
          EE=EE+G(MU)*DSHIFT(MU,J)*CONJG(PW_EPS(MU))
        ENDDO
        EE=EE/EN
        C=REAL(EE,KIND=16)
        IF (ABS(C).LT.0.5E0_16.AND.ABS(EE).LT.1.0E-8_16) CYCLE
        IF (ABS(C-NINT(C)).GT.1.0E-8_16.OR.ABS(AIMAG(EE)).GT.1.0E-8_16.OR.J.EQ.1) THEN
          WRITE(*,*) 'ERROR:: P-wave: unexpected derivative of a loop line',J
          STABLE=.FALSE.
          RETURN
        ENDIF
        C=REAL(NINT(C),KIND=16)
        DO K=0,NC1-1
          QC(K)=CZERO
        ENDDO
        DO MU=0,3
          DO K=0,NC-1
            PC=PCOEFS(K,I_SQSO,I_LOOPGROUP,MU)
            IF (PC.EQ.CZERO) CYCLE
            QC(K)=QC(K)-2.0E0_16*C*G(MU)*SHIFT(MU,J)*PC
            KK=COMB_COEF_POS(K,MU+1)
            QC(KK)=QC(KK)+2.0E0_16*C*G(MU)*PC
          ENDDO
        ENDDO
        DO I=1,NLOOPLINE
          POWERS(I)=1
        ENDDO
        POWERS(J)=2
        PLC=PL
        M2LC=M2L
        CALL %(proc_prefix)sMP_TIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+1,POWERS,PLC,M2LC,
     &   TIRCOEFS,OK)
        IF (.NOT.OK) THEN
          STABLE=.FALSE.
          PW_REFUSED=.TRUE.
          RETURN
        ENDIF
        DO I=1,3
          DO K=0,NC1-1
            RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
          ENDDO
        ENDDO
      ENDDO
      END
## } else {
C ----------------------------------------------------------------------
C  Two P-wave bound states in quadruple precision: the routines of the
C  two-state block above in real*16, complex*32 and MP_Dual (the dual
C  numbers of mp_dual2_variables.f). The weights are those of
C  ONIA_PREPARE without the soft-current amplitudes and the Born matrix
C  element, which only the pole prediction (double precision) uses.
C ----------------------------------------------------------------------

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW2_EPSILONS(P)
C     As ONIA_PW2_EPSILONS, in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_mp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sMP_PW2_EPS/EPS1,EPS2
      %(real_mp_format)s CMASS(NEXTERNAL)
      TYPE(MP_DUAL) KD(0:3)
      TYPE(MP_ALOHA) EPSW
      INTEGER I, ILZ, Q1, Q2, S, K
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
      DO S=1,2
        IF (S.EQ.1) THEN
          K=ONIA_IPW
        ELSE
          K=ONIA_IPW2
        ENDIF
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        DO I=0,3
          KD(I)=P(I,Q1)+P(I,Q2)
        ENDDO
        DO ILZ=1,3
## if(OniaInitial){
          CALL MP_VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,1-2*ONIA_IN(K),EPSW)
## } else {
          CALL MP_VXXXXX(KD,CMASS(Q1)+CMASS(Q2),ILZ-2,+1,EPSW)
## }
          DO I=0,3
            IF (S.EQ.1) THEN
              EPS1(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
            ELSE
              EPS2(I,ILZ)=EPSW%%W(I+1)%%COMP(0)
            ENDIF
          ENDDO
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
C     As ONIA_PW2_SET_DUAL, in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER IDIR
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      %(complex_mp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sMP_PW2_EPS/EPS1,EPS2
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_mp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sMP_PW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER I, J
      PW_IDIR=IDIR
      PW_ILZ1=MOD(IDIR-1,3)+1
      PW_ILZ2=(IDIR-1)/3+1
      DO J=1,NEXTERNAL
        DO I=0,3
          PD(I,J)=P(I,J)
        ENDDO
      ENDDO
      DO I=0,3
        PD(I,ONIA_Q1(ONIA_IPW))%%COMP(1)=EPS1(I,PW_ILZ1)
        PD(I,ONIA_Q2(ONIA_IPW))%%COMP(1)=-EPS1(I,PW_ILZ1)
        PD(I,ONIA_Q1(ONIA_IPW2))%%COMP(2)=EPS2(I,PW_ILZ2)
        PD(I,ONIA_Q2(ONIA_IPW2))%%COMP(2)=-EPS2(I,PW_ILZ2)
        PW_EPS1(I)=EPS1(I,PW_ILZ1)
        PW_EPS2(I)=EPS2(I,PW_ILZ2)
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     Two P-wave bound states: the weights W0 (WEFF), W1, W2, W3 and their
C     direction sums in quadruple precision (as ONIA_PREPARE)
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMP, %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL, IOTH
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_mp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_mp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_mp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_mp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sMP_PW2_EPS/EPS1,EPS2
      %(complex_mp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_mp_format)s PRC(ONIA_NJZT,NCOMB,9,0:3)
      %(complex_mp_format)s A(NBORNAMPS,NCOMB,9,0:3)
      SAVE PRC, A
      %(complex_mp_format)s E12, CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_mp_format)s CMASS(NEXTERNAL), CG, FACT, GMET(0:3)
      LOGICAL ACTIVE(NCOMB)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      DATA GMET/1.0E0_16,-1.0E0_16,-1.0E0_16,-1.0E0_16/
      INTEGER H, T, K, I, O, Q1, Q2, IDIR, ILZ1, ILZ2, LZ, SZ, MU, NU, C
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momenta
      CALL %(proc_prefix)sMP_ONIA_PW2_EPSILONS(P)
C     The products of the spin projectors (with the Clebsch-Gordan
C     coefficients of both P-wave states) and their dual components
      DO H=1,NCOMB
        ACTIVE(H)=.FALSE.
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          CALL %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
          DO T=1,ONIA_NJZT
            PR=(1.0E0_16,0.0E0_16)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW.OR.K.EQ.ONIA_IPW2) THEN
                IF (K.EQ.ONIA_IPW) THEN
                  LZ=ILZ1-2
                ELSE
                  LZ=ILZ2-2
                ENDIF
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=CZERO
                  EXIT
                ENDIF
                CALL %(proc_prefix)sMP_ONIA_CG(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1.0E0_16
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            DO C=0,3
              PRC(T,H,IDIR,C)=PR%%COMP(C)
              IF (PRC(T,H,IDIR,C).NE.CZERO) ACTIVE(H)=.TRUE.
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The Born amplitudes and their derivatives
      DO H=1,NCOMB
        A(1:NBORNAMPS,H,1:9,0:3)=CZERO
        IF (.NOT.ACTIVE(H)) CYCLE
        DO I=1,NEXTERNAL
          NHEL(I)=ONIA_HELC(I,H)
        ENDDO
        DO IDIR=1,9
          CALL %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
          CALL %(proc_prefix)sMP_ONIA_BORN_AMPS(PD,NHEL,H,IC)
          DO C=0,3
            DO I=1,NBORNAMPS
              A(I,H,IDIR,C)=MPPWAMP(I)%%COMP(C)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The projected Born amplitudes: the mixed component of PR x A
      BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,1:ONIA_NJZT)=CZERO
      DO H=1,NCOMB
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO IDIR=1,9
            DO C=0,3
              BPROJ(1:NBORNAMPS,O,T)=BPROJ(1:NBORNAMPS,O,T)
     &         +PRC(T,H,IDIR,3-C)*A(1:NBORNAMPS,H,IDIR,C)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The J_z selected with ONIA_SELECT_JZ (all by default)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      IF (.NOT.ALLJZ) THEN
        DO T=1,ONIA_NJZT
          IF (TSEL(T)) CYCLE
          BPROJ(1:NBORNAMPS,1:ONIA_NOTHERS,T)=CZERO
        ENDDO
      ENDIF
C     The helicities of the other legs selected by SLOOPMATRIXHEL, as
C     their signature ONIA_OTHERS (all by default)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      IF (IOSEL.NE.0) THEN
        DO IOTH=1,ONIA_NOTHERS
          IF (IOTH.EQ.IOSEL) CYCLE
          BPROJ(1:NBORNAMPS,IOTH,1:ONIA_NJZT)=CZERO
        ENDDO
      ENDIF
C     The weights of each constituent helicity configuration and their
C     direction sums
      DO H=1,NCOMB
        WEFF(1:NBORNAMPS,H)=CZERO
        W1(1:NBORNAMPS,H,1:3)=CZERO
        W2(1:NBORNAMPS,H,1:3)=CZERO
        W3(1:NBORNAMPS,H,1:9)=CZERO
        VW1(1:NBORNAMPS,0:3,H)=CZERO
        VW2(1:NBORNAMPS,0:3,H)=CZERO
        V3A(1:NBORNAMPS,0:3,H,1:3)=CZERO
        V3B(1:NBORNAMPS,0:3,H,1:3)=CZERO
        XW(1:NBORNAMPS,H)=CZERO
        TW(1:NBORNAMPS,0:3,0:3,H)=CZERO
        LIVE(H)=.FALSE.
        IF (.NOT.ACTIVE(H)) CYCLE
        O=ONIA_OTHERS(H)
        DO T=1,ONIA_NJZT
          DO IDIR=1,9
            ILZ1=MOD(IDIR-1,3)+1
            ILZ2=(IDIR-1)/3+1
            WEFF(1:NBORNAMPS,H)=WEFF(1:NBORNAMPS,H)
     &       +CONJG(PRC(T,H,IDIR,3))*BPROJ(1:NBORNAMPS,O,T)
            W1(1:NBORNAMPS,H,ILZ1)=W1(1:NBORNAMPS,H,ILZ1)
     &       +CONJG(PRC(T,H,IDIR,2))*BPROJ(1:NBORNAMPS,O,T)
            W2(1:NBORNAMPS,H,ILZ2)=W2(1:NBORNAMPS,H,ILZ2)
     &       +CONJG(PRC(T,H,IDIR,1))*BPROJ(1:NBORNAMPS,O,T)
            W3(1:NBORNAMPS,H,IDIR)=W3(1:NBORNAMPS,H,IDIR)
     &       +CONJG(PRC(T,H,IDIR,0))*BPROJ(1:NBORNAMPS,O,T)
          ENDDO
        ENDDO
        WEFF(1:NBORNAMPS,H)=FACT*WEFF(1:NBORNAMPS,H)
        W1(1:NBORNAMPS,H,1:3)=FACT*W1(1:NBORNAMPS,H,1:3)
        W2(1:NBORNAMPS,H,1:3)=FACT*W2(1:NBORNAMPS,H,1:3)
        W3(1:NBORNAMPS,H,1:9)=FACT*W3(1:NBORNAMPS,H,1:9)
C       (the weights of the polynomials of the propagator derivatives carry
C       the complex conjugate of the directions: MP_PW_MERGE_LOOP conjugates
C       them back)
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          E12=CZERO
          DO MU=0,3
            E12=E12+GMET(MU)*EPS1(MU,ILZ1)*EPS2(MU,ILZ2)
          ENDDO
          XW(1:NBORNAMPS,H)=XW(1:NBORNAMPS,H)+W3(1:NBORNAMPS,H,IDIR)*CONJG(E12)
          DO MU=0,3
            V3A(1:NBORNAMPS,MU,H,ILZ1)=V3A(1:NBORNAMPS,MU,H,ILZ1)
     &       +W3(1:NBORNAMPS,H,IDIR)*CONJG(EPS2(MU,ILZ2))
            V3B(1:NBORNAMPS,MU,H,ILZ2)=V3B(1:NBORNAMPS,MU,H,ILZ2)
     &       +W3(1:NBORNAMPS,H,IDIR)*CONJG(EPS1(MU,ILZ1))
            DO NU=0,3
              TW(1:NBORNAMPS,MU,NU,H)=TW(1:NBORNAMPS,MU,NU,H)
     &         +W3(1:NBORNAMPS,H,IDIR)*CONJG(EPS1(MU,ILZ1)*EPS2(NU,ILZ2))
            ENDDO
          ENDDO
        ENDDO
        DO ILZ1=1,3
          DO MU=0,3
            VW1(1:NBORNAMPS,MU,H)=VW1(1:NBORNAMPS,MU,H)
     &       +W1(1:NBORNAMPS,H,ILZ1)*CONJG(EPS1(MU,ILZ1))
            VW2(1:NBORNAMPS,MU,H)=VW2(1:NBORNAMPS,MU,H)
     &       +W2(1:NBORNAMPS,H,ILZ1)*CONJG(EPS2(MU,ILZ1))
          ENDDO
        ENDDO
        LIVE(H)=ANY(WEFF(1:NBORNAMPS,H).NE.CZERO)
     &   .OR.ANY(W1(1:NBORNAMPS,H,1:3).NE.CZERO)
     &   .OR.ANY(W2(1:NBORNAMPS,H,1:3).NE.CZERO)
     &   .OR.ANY(W3(1:NBORNAMPS,H,1:9).NE.CZERO)
      ENDDO
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_PW_DIRECTION(P,H,IDIR,PD)
C     As ONIA_PW_DIRECTION (two P-wave states), in quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER H, IDIR
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL)
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(proc_prefix)sMP_ONIA_PW_DIRECTION=LIVE(H)
      IF (.NOT.LIVE(H)) RETURN
      CALL %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_PW_CT_INPUT(H,PASS,AMP,AMPL)
C     As ONIA_PW_CT_INPUT (two P-wave states), in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMPL
      IMPLICIT NONE
      INTEGER NCOMB, NBORNAMPS, NCTAMPS
      PARAMETER (NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d, NCTAMPS=%(nctamps)d)
      INTEGER H, PASS
      %(complex_mp_format)s AMP(NBORNAMPS), AMPL(3,NCTAMPS), CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_mp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_mp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_mp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_mp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_mp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sMP_PW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER I, K, COMP
      %(proc_prefix)sMP_ONIA_PW_CT_INPUT=.FALSE.
      IF (PASS.EQ.1) THEN
        AMP(1:NBORNAMPS)=W3(1:NBORNAMPS,H,PW_IDIR)
        COMP=3
      ELSEIF (PASS.EQ.2) THEN
        IF (PW_ILZ2.NE.1) RETURN
        AMP(1:NBORNAMPS)=W1(1:NBORNAMPS,H,PW_ILZ1)
        COMP=1
      ELSEIF (PASS.EQ.3) THEN
        IF (PW_ILZ1.NE.1) RETURN
        AMP(1:NBORNAMPS)=W2(1:NBORNAMPS,H,PW_ILZ2)
        COMP=2
      ELSE
        IF (PW_IDIR.NE.1) RETURN
        AMP(1:NBORNAMPS)=WEFF(1:NBORNAMPS,H)
        COMP=0
      ENDIF
      %(proc_prefix)sMP_ONIA_PW_CT_INPUT=ANY(AMP(1:NBORNAMPS).NE.CZERO)
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=MPPWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      END
## }

      SUBROUTINE MP_%(proc_prefix)sPW_SPLIT_COEFS2(COEFS,C0,C1,C2,C3)
C     As PW_SPLIT_COEFS2, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE ALOHA_OBJECT
      IMPLICIT NONE
      TYPE(MP_DUAL) COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C0(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C1(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C2(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s C3(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
      INTEGER I, J, K
      DO K=1,MAXLWFSIZE
        DO J=0,VERTEXMAXCOEFS-1
          DO I=1,MAXLWFSIZE
            C0(I,J,K)=COEFS(I,J,K)%%COMP(0)
            C1(I,J,K)=COEFS(I,J,K)%%COMP(1)
            C2(I,J,K)=COEFS(I,J,K)%%COMP(2)
            C3(I,J,K)=COEFS(I,J,K)%%COMP(3)
          ENDDO
        ENDDO
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE MP_%(proc_prefix)sPW_CREATE_LOOP_COEFS2(WL,DWL,DWL2,D2WL,RANK,LCUT_SIZE,
     & LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER,COLOR_ID,HELCONFIG)
C     As PW_CREATE_LOOP_COEFS2, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: P1 => MPPW2P1, P2 => MPPW2P2, PX => MPPW2PX, PT => MPPW2PT
      IMPLICIT NONE
      INTEGER NBORNAMPS, NCOMB, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NBORNAMPS=%(nbornamps)d, NCOMB=%(ncomb)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      %(complex_mp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL2(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s D2WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER, COLOR_ID, HELCONFIG
      %(complex_mp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NSQUAREDSO,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_LCOEFS/LOOPCOEFS
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_mp_format)s WEFF(NBORNAMPS,NCOMB)
      COMMON/%(proc_prefix)sMP_ONIA_EFFECTIVE/WEFF
      %(complex_mp_format)s W1(NBORNAMPS,NCOMB,3), W2(NBORNAMPS,NCOMB,3)
      %(complex_mp_format)s W3(NBORNAMPS,NCOMB,9)
      %(complex_mp_format)s VW1(NBORNAMPS,0:3,NCOMB), VW2(NBORNAMPS,0:3,NCOMB)
      %(complex_mp_format)s V3A(NBORNAMPS,0:3,NCOMB,3), V3B(NBORNAMPS,0:3,NCOMB,3)
      %(complex_mp_format)s XW(NBORNAMPS,NCOMB), TW(NBORNAMPS,0:3,0:3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_WEIGHTS/W1,W2,W3,VW1,VW2,V3A,V3B,XW,TW
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_mp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sMP_PW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      INTEGER MU, NU
      CALL MP_%(proc_prefix)sPW_MERGE_LOOP(D2WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,W3(1,HELCONFIG,PW_IDIR),LOOPCOEFS)
      IF (PW_ILZ2.EQ.1) THEN
        CALL MP_%(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,W1(1,HELCONFIG,PW_ILZ1),LOOPCOEFS)
        DO MU=0,3
          CALL MP_%(proc_prefix)sPW_MERGE_LOOP(DWL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,V3A(1,MU,HELCONFIG,PW_ILZ1),P2(0,1,1,MU))
        ENDDO
      ENDIF
      IF (PW_ILZ1.EQ.1) THEN
        CALL MP_%(proc_prefix)sPW_MERGE_LOOP(DWL2,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,W2(1,HELCONFIG,PW_ILZ2),LOOPCOEFS)
        DO MU=0,3
          CALL MP_%(proc_prefix)sPW_MERGE_LOOP(DWL2,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,V3B(1,MU,HELCONFIG,PW_ILZ2),P1(0,1,1,MU))
        ENDDO
      ENDIF
      IF (PW_IDIR.NE.1) RETURN
      CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,WEFF(1,HELCONFIG),LOOPCOEFS)
      CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     & MULTIPLIER,COLOR_ID,HELCONFIG,XW(1,HELCONFIG),PX)
      DO MU=0,3
        CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW1(1,MU,HELCONFIG),P1(0,1,1,MU))
        CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &   MULTIPLIER,COLOR_ID,HELCONFIG,VW2(1,MU,HELCONFIG),P2(0,1,1,MU))
        DO NU=0,3
          CALL MP_%(proc_prefix)sPW_MERGE_LOOP(WL,RANK,LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,
     &     MULTIPLIER,COLOR_ID,HELCONFIG,TW(1,MU,NU,HELCONFIG),PT(0,1,1,MU,NU))
        ENDDO
      ENDDO
      END
## }

      SUBROUTINE %(proc_prefix)sMP_ONIA_PW_DOUBLED(I_SQSO,I_LOOPGROUP,CTMODE,NLOOPLINE,RANK,PL,M2L,RES,STABLE)
C     As ONIA_PW_DOUBLED (two P-wave states), in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: P1 => MPPW2P1, P2 => MPPW2P2, PX => MPPW2PX, PT => MPPW2PT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NLOOPGROUPS, NSQUAREDSO
      PARAMETER (NEXTERNAL=%(nexternal)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NSQUAREDSO=%(nSquaredSO)d)
      INTEGER I_SQSO, I_LOOPGROUP, CTMODE, NLOOPLINE, RANK
      %(real_mp_format)s PL(0:3,NLOOPLINE)
      %(mass_dp_format)s M2L(NLOOPLINE)
      %(complex_mp_format)s RES(3)
      LOGICAL STABLE
C     (allocated in module %(proc_prefix)sPW_DUAL, polynomial.f)
      %(complex_mp_format)s MP_PW_DPL(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sMP_PW_DPL/MP_PW_DPL
      %(complex_mp_format)s MP_PW_DPL2(0:3,NEXTERNAL)
      COMMON/%(proc_prefix)sMP_PW_DPL2/MP_PW_DPL2
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_mp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sMP_PW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      %(real_mp_format)s SHIFT(0:3,NLOOPLINE), PLC(0:3,NLOOPLINE), PREFIX, G(0:3)
      %(real_mp_format)s C1(NLOOPLINE), C2(NLOOPLINE), F
      %(complex_mp_format)s DS1(0:3,NLOOPLINE), DS2(0:3,NLOOPLINE), DP1, DP2
      %(complex_mp_format)s EE, EN1, EN2, PC, CZERO
      PARAMETER (CZERO=(0.0E0_16,0.0E0_16))
      %(mass_dp_format)s M2LC(NLOOPLINE)
      %(complex_mp_format)s QC(0:LOOPMAXCOEFS-1), TIRCOEFS(0:LOOPMAXCOEFS-1,3)
      INTEGER POWERS(NLOOPLINE), I, J, JJ, K, MU, NU, NC, NC1, NC2, KK, S
      LOGICAL OK
      LOGICAL PW_REFUSED
      COMMON/%(proc_prefix)sPW_REFUSED/PW_REFUSED
      DATA G/1.0E0_16,-1.0E0_16,-1.0E0_16,-1.0E0_16/
      IF (RANK+2.GT.%(maxrank)d) THEN
        WRITE(*,*) 'ERROR:: two P-wave states: rank',RANK+2,'above the maximal rank'
        STOP 1
      ENDIF
      NC=NCOEF_R(RANK)
      NC1=NCOEF_R(RANK+1)
      NC2=NCOEF_R(RANK+2)
      IF (ALL(P1(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.CZERO).AND.
     & ALL(P2(0:NC-1,I_SQSO,I_LOOPGROUP,0:3).EQ.CZERO).AND.
     & ALL(PX(0:NC-1,I_SQSO,I_LOOPGROUP).EQ.CZERO).AND.
     & ALL(PT(0:NC-1,I_SQSO,I_LOOPGROUP,0:3,0:3).EQ.CZERO)) RETURN
      DO I=0,3
        SHIFT(I,1)=0.0E0_16
        DS1(I,1)=CZERO
        DS2(I,1)=CZERO
        DO J=1,NLOOPLINE
          SHIFT(I,1)=SHIFT(I,1)+PL(I,J)
          DS1(I,1)=DS1(I,1)+MP_PW_DPL(I,J)
          DS2(I,1)=DS2(I,1)+MP_PW_DPL2(I,J)
        ENDDO
        PREFIX=0.0E0_16
        DP1=CZERO
        DP2=CZERO
        DO J=2,NLOOPLINE
          PREFIX=PREFIX+PL(I,J-1)
          DP1=DP1+MP_PW_DPL(I,J-1)
          DP2=DP2+MP_PW_DPL2(I,J-1)
          SHIFT(I,J)=PREFIX
          DS1(I,J)=DP1
          DS2(I,J)=DP2
        ENDDO
      ENDDO
      EN1=CZERO
      EN2=CZERO
      DO MU=0,3
        EN1=EN1+G(MU)*PW_EPS1(MU)*CONJG(PW_EPS1(MU))
        EN2=EN2+G(MU)*PW_EPS2(MU)*CONJG(PW_EPS2(MU))
      ENDDO
C     C1_J = dS_J1.eps1*/(eps1.eps1*), C2_J the same for the second state:
C     integers, zero for J=1
      DO J=1,NLOOPLINE
        DO S=1,2
          EE=CZERO
          DO MU=0,3
            IF (S.EQ.1) THEN
              EE=EE+G(MU)*DS1(MU,J)*CONJG(PW_EPS1(MU))
            ELSE
              EE=EE+G(MU)*DS2(MU,J)*CONJG(PW_EPS2(MU))
            ENDIF
          ENDDO
          IF (S.EQ.1) THEN
            EE=EE/EN1
          ELSE
            EE=EE/EN2
          ENDIF
          F=REAL(EE,KIND=16)
          IF (ABS(F).LT.0.5E0_16.AND.ABS(EE).LT.1.0E-8_16) THEN
            F=0.0E0_16
          ELSEIF (ABS(F-NINT(F)).GT.1.0E-8_16.OR.ABS(AIMAG(EE)).GT.1.0E-8_16.OR.J.EQ.1) THEN
            WRITE(*,*) 'ERROR:: P-wave: unexpected derivative of a loop line',J,S
            STABLE=.FALSE.
            RETURN
          ELSE
            F=REAL(NINT(F),KIND=16)
          ENDIF
          IF (S.EQ.1) THEN
            C1(J)=F
          ELSE
            C2(J)=F
          ENDIF
        ENDDO
      ENDDO
C     Line J doubled
      DO J=1,NLOOPLINE
        IF (C1(J).EQ.0.0E0_16.AND.C2(J).EQ.0.0E0_16) CYCLE
        DO K=0,NC1-1
          QC(K)=CZERO
        ENDDO
        DO MU=0,3
          DO K=0,NC-1
            PC=C1(J)*P1(K,I_SQSO,I_LOOPGROUP,MU)+C2(J)*P2(K,I_SQSO,I_LOOPGROUP,MU)
            IF (PC.EQ.CZERO) CYCLE
            QC(K)=QC(K)-2.0E0_16*G(MU)*SHIFT(MU,J)*PC
            KK=COMB_COEF_POS(K,MU+1)
            QC(KK)=QC(KK)+2.0E0_16*G(MU)*PC
          ENDDO
        ENDDO
        IF (C1(J).NE.0.0E0_16.AND.C2(J).NE.0.0E0_16) THEN
          DO K=0,NC-1
            QC(K)=QC(K)-2.0E0_16*C1(J)*C2(J)*PX(K,I_SQSO,I_LOOPGROUP)
          ENDDO
        ENDIF
        IF (ALL(QC(0:NC1-1).EQ.CZERO)) CYCLE
        DO I=1,NLOOPLINE
          POWERS(I)=1
        ENDDO
        POWERS(J)=2
        PLC=PL
        M2LC=M2L
        CALL %(proc_prefix)sMP_TIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+1,POWERS,PLC,M2LC,
     &   TIRCOEFS,OK)
        IF (.NOT.OK) THEN
          STABLE=.FALSE.
          PW_REFUSED=.TRUE.
          RETURN
        ENDIF
        DO I=1,3
          DO K=0,NC1-1
            RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
          ENDDO
        ENDDO
      ENDDO
C     Line J tripled (JJ=J) and lines J and JJ doubled (JJ /= J)
      DO J=1,NLOOPLINE
        IF (C1(J).EQ.0.0E0_16) CYCLE
        DO JJ=1,NLOOPLINE
          IF (C2(JJ).EQ.0.0E0_16) CYCLE
          IF (J.EQ.JJ) THEN
            F=8.0E0_16*C1(J)*C2(JJ)
          ELSE
            F=4.0E0_16*C1(J)*C2(JJ)
          ENDIF
          DO K=0,NC2-1
            QC(K)=CZERO
          ENDDO
          DO MU=0,3
            DO NU=0,3
              DO K=0,NC-1
                PC=PT(K,I_SQSO,I_LOOPGROUP,MU,NU)
                IF (PC.EQ.CZERO) CYCLE
                PC=F*G(MU)*G(NU)*PC
C               (S_J-l)^mu (S_JJ-l)^nu
                QC(K)=QC(K)+SHIFT(MU,J)*SHIFT(NU,JJ)*PC
                KK=COMB_COEF_POS(K,MU+1)
                QC(KK)=QC(KK)-SHIFT(NU,JJ)*PC
                QC(COMB_COEF_POS(KK,NU+1))=QC(COMB_COEF_POS(KK,NU+1))+PC
                KK=COMB_COEF_POS(K,NU+1)
                QC(KK)=QC(KK)-SHIFT(MU,J)*PC
              ENDDO
            ENDDO
          ENDDO
          IF (ALL(QC(0:NC2-1).EQ.CZERO)) CYCLE
          DO I=1,NLOOPLINE
            POWERS(I)=1
          ENDDO
          IF (J.EQ.JJ) THEN
            POWERS(J)=3
          ELSE
            POWERS(J)=2
            POWERS(JJ)=2
          ENDIF
          PLC=PL
          M2LC=M2L
          CALL %(proc_prefix)sMP_TIRUST_TENSOR_POWERS(CTMODE,NLOOPLINE,RANK+2,POWERS,PLC,M2LC,
     &     TIRCOEFS,OK)
          IF (.NOT.OK) THEN
            STABLE=.FALSE.
            PW_REFUSED=.TRUE.
            RETURN
          ENDIF
          DO I=1,3
            DO K=0,NC2-1
              RES(I)=RES(I)+QC(K)*TIRCOEFS(K,I)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      END
## }
## if(LoopInduced){
C ======================================================================
C  A loop-induced process with P-wave bound states
C ======================================================================
C
C  MadLoop reduces each loop amplitude (amplitude reduction). With one
C  P-wave state, for each constituent helicity configuration H and
C  direction eps(L_z) of the relative momentum (ILZ = L_z+2), the
C  reduction gives the derivative L1(H,ILZ) of the loop amplitudes (the
C  loop numerators DWL, and the derivatives of the propagators,
C  ONIA_PW_DOUBLED with PCOEFS = WL eps) and, on the first direction,
C  their value L0(H) (WL), in two passes (ONIA_LI_PW_PASS). The projected
C  amplitudes are the mixed component of the dual product of the spin
C  projector and the amplitudes,
C     sum_(H,ILZ) [PR0(T,H,ILZ) L1(H,ILZ) + PR1(T,H,ILZ) L0(H)]
C  (ONIA_LI_ADD_PW), squared after the sum over H (loop_matrix.f).
C  With two P-wave states, for each pair of directions IDIR = ILZ1 +
C  3 (ILZ2-1), four passes: the mixed derivative L3(H,IDIR) (D2WL, with
C  the lines doubled, tripled and two lines doubled of ONIA_PW_DOUBLED),
C  the derivatives L1(H,ILZ1) and L2(H,ILZ2) (DWL, DWL2, one line
C  doubled) and the value L0(H), projected as
C     sum_H [sum_IDIR PR_0 L3 + sum_ILZ1 (sum_ILZ2 PR_2) L1
C            + sum_ILZ2 (sum_ILZ1 PR_1) L2 + (sum_IDIR PR_3) L0]
C  with PR_c the components of the product of the two dual projectors.
## if(not OniaPwave2){

      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     A loop-induced process with a P-wave bound state: the dual spin
C     projectors PR0 + d PR1 (with the Clebsch-Gordan coefficients) of each
C     J_z combination T, constituent helicity configuration H and direction
C     ILZ (zero for a T not selected with ONIA_SELECT_JZ, or for other
C     helicities of the other legs than those SLOOPMATRIXHEL selects), the
C     normalisation FACT, and the directions to reduce (LZLIVE): those of a
C     non-zero PR0, for the derivative of the loop amplitudes; the first one
C     (FIRSTLZ) also gives their value, when some PR1 of H is non-zero
C     (PWVAL)
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sPW_LI_PROJ/PR0,PR1,PWVAL
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_FACT/FACT
      TYPE(DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_dp_format)s CMASS(NEXTERNAL), CG
      INTEGER H, T, K, I, Q1, Q2, ILZ, LZ, SZ
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momentum, and the J_z and the other
C     helicities selected (all by default)
      CALL %(proc_prefix)sONIA_PW_EPSILONS(P)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      DO H=1,NCOMB
        DO ILZ=1,3
          LZ=ILZ-2
          CALL %(proc_prefix)sONIA_PW_SET_DUAL(P,ILZ,PD)
          DO T=1,ONIA_NJZT
            PR0(T,H,ILZ)=(0D0,0D0)
            PR1(T,H,ILZ)=(0D0,0D0)
            IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
            IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
            PR=(1D0,0D0)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW) THEN
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0D0,0D0)
                  EXIT
                ENDIF
                CALL CLEBSCH_GORDAN(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1D0
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PR0(T,H,ILZ)=PR%%COMP(0)
            PR1(T,H,ILZ)=PR%%COMP(1)
          ENDDO
        ENDDO
        PWVAL(H)=ANY(PR1(1:ONIA_NJZT,H,1:3).NE.(0D0,0D0))
        FIRSTLZ(H)=0
        DO ILZ=1,3
          LZLIVE(H,ILZ)=ANY(PR0(1:ONIA_NJZT,H,ILZ).NE.(0D0,0D0))
          IF (LZLIVE(H,ILZ).AND.FIRSTLZ(H).EQ.0) FIRSTLZ(H)=ILZ
        ENDDO
        IF (FIRSTLZ(H).EQ.0.AND.PWVAL(H)) THEN
          FIRSTLZ(H)=1
          LZLIVE(H,1)=.TRUE.
        ENDIF
        LIVE(H)=FIRSTLZ(H).NE.0
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     As ONIA_PREPARE of a loop-induced process with a P-wave bound state,
C     in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sMP_PW_LI_PROJ/PR0,PR1,PWVAL
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_FACT/FACT
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_mp_format)s CMASS(NEXTERNAL), CG
      INTEGER H, T, K, I, Q1, Q2, ILZ, LZ, SZ
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momentum, and the J_z and the other
C     helicities selected (all by default)
      CALL %(proc_prefix)sMP_ONIA_PW_EPSILONS(P)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      DO H=1,NCOMB
        DO ILZ=1,3
          LZ=ILZ-2
          CALL %(proc_prefix)sMP_ONIA_PW_SET_DUAL(P,ILZ,PD)
          DO T=1,ONIA_NJZT
            PR0(T,H,ILZ)=(0.0E0_16,0.0E0_16)
            PR1(T,H,ILZ)=(0.0E0_16,0.0E0_16)
            IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
            IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
            PR=(1.0E0_16,0.0E0_16)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW) THEN
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0.0E0_16,0.0E0_16)
                  EXIT
                ENDIF
                CALL %(proc_prefix)sMP_ONIA_CG(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1.0E0_16
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PR0(T,H,ILZ)=PR%%COMP(0)
            PR1(T,H,ILZ)=PR%%COMP(1)
          ENDDO
        ENDDO
        PWVAL(H)=ANY(PR1(1:ONIA_NJZT,H,1:3).NE.(0.0E0_16,0.0E0_16))
        FIRSTLZ(H)=0
        DO ILZ=1,3
          LZLIVE(H,ILZ)=ANY(PR0(1:ONIA_NJZT,H,ILZ).NE.(0.0E0_16,0.0E0_16))
          IF (LZLIVE(H,ILZ).AND.FIRSTLZ(H).EQ.0) FIRSTLZ(H)=ILZ
        ENDDO
        IF (FIRSTLZ(H).EQ.0.AND.PWVAL(H)) THEN
          FIRSTLZ(H)=1
          LZLIVE(H,1)=.TRUE.
        ENDIF
        LIVE(H)=FIRSTLZ(H).NE.0
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sPW_LI_CREATE_LOOP_COEFS(WL,DWL,RANK,LCUT_SIZE,
     & LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER)
C     A loop-induced process with a P-wave bound state: the closed loop of
C     the current direction eps (PW_EPS): its derivative DWL into the loop
C     coefficients, its value WL times eps into the polynomials of the
C     propagator derivatives (PCOEFS, ONIA_PW_DOUBLED), and on the first
C     direction its value WL apart (VCOEFS, the value pass of
C     ONIA_LI_PW_PASS); the weight of CREATE_LOOP_COEFS, MULTIPLIER/SYMFACT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => PWPCOEFS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_dp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER
      %(complex_dp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sLCOEFS/LOOPCOEFS
      %(complex_dp_format)s VCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sPW_LI_VCOEFS/VCOEFS
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_dp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sPW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(complex_dp_format)s CONST
      INTEGER MU
      CONST=DCMPLX(DBLE(MULTIPLIER)/DBLE(SYMFACT),0D0)
      CALL %(proc_prefix)sMERGE_WL(DWL,RANK,LCUT_SIZE,CONST,
     & LOOPCOEFS(0,LOOP_GROUP_NUMBER))
      DO MU=0,3
        IF (PW_EPS(MU).EQ.(0D0,0D0)) CYCLE
        CALL %(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST*PW_EPS(MU),
     &   PCOEFS(0,1,LOOP_GROUP_NUMBER,MU))
      ENDDO
      IF (PW_FIRST) CALL %(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST,
     & VCOEFS(0,LOOP_GROUP_NUMBER))
      END

      SUBROUTINE MP_%(proc_prefix)sPW_LI_CREATE_LOOP_COEFS(WL,DWL,RANK,LCUT_SIZE,
     & LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER)
C     As PW_LI_CREATE_LOOP_COEFS, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PCOEFS => MPPWPCOEFS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_mp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER
      %(complex_mp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_LCOEFS/LOOPCOEFS
      %(complex_mp_format)s VCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_PW_LI_VCOEFS/VCOEFS
      INTEGER PW_ILZ
      LOGICAL PW_FIRST
      %(complex_mp_format)s PW_EPS(0:3)
      COMMON/%(proc_prefix)sMP_PW_DIR/PW_EPS,PW_ILZ,PW_FIRST
      %(complex_mp_format)s CONST
      INTEGER MU
      CONST=CMPLX(REAL(MULTIPLIER,KIND=16)/REAL(SYMFACT,KIND=16),0.0E0_16,KIND=16)
      CALL MP_%(proc_prefix)sMERGE_WL(DWL,RANK,LCUT_SIZE,CONST,
     & LOOPCOEFS(0,LOOP_GROUP_NUMBER))
      DO MU=0,3
        IF (PW_EPS(MU).EQ.(0.0E0_16,0.0E0_16)) CYCLE
        CALL MP_%(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST*PW_EPS(MU),
     &   PCOEFS(0,1,LOOP_GROUP_NUMBER,MU))
      ENDDO
      IF (PW_FIRST) CALL MP_%(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST,
     & VCOEFS(0,LOOP_GROUP_NUMBER))
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_LI_PW_PASS(H,ILZ,PASS,AMPL)
C     A loop-induced process with a P-wave bound state: prepares the
C     reduction pass PASS of the constituent helicity configuration H and
C     direction ILZ, for the loop calls that follow: the derivative of the
C     loop amplitudes (PASS=1: that of the counterterm amplitudes in AMPL,
C     the loop coefficients and PCOEFS as built), and on the first direction
C     their value (PASS=2: the value of the counterterm amplitudes, the loop
C     coefficients VCOEFS, no propagator derivative). .FALSE. if the pass
C     has no projector weight.
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMPL, PCOEFS => PWPCOEFS
      IMPLICIT NONE
      INTEGER NCOMB, NCTAMPS, NLOOPAMPS, NLOOPGROUPS, NBORNAMPS
      PARAMETER (NCOMB=%(ncomb)d, NCTAMPS=%(nctamps)d, NLOOPAMPS=%(nloopamps)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NBORNAMPS=%(nbornamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, ILZ, PASS
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sPW_LI_PROJ/PR0,PR1,PWVAL
      %(complex_dp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sPW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      %(complex_dp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sLCOEFS/LOOPCOEFS
      %(complex_dp_format)s VCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sPW_LI_VCOEFS/VCOEFS
      INTEGER I, K, COMP
      IF (PASS.EQ.1) THEN
        %(proc_prefix)sONIA_LI_PW_PASS=ANY(PR0(1:ONIA_NJZT,H,ILZ).NE.(0D0,0D0))
        COMP=1
      ELSE
        %(proc_prefix)sONIA_LI_PW_PASS=ILZ.EQ.FIRSTLZ(H).AND.PWVAL(H)
        COMP=0
      ENDIF
      IF (.NOT.%(proc_prefix)sONIA_LI_PW_PASS) RETURN
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=PWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      IF (PASS.EQ.2) THEN
        LOOPCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)=VCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)
        PCOEFS=(0D0,0D0)
      ENDIF
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_LI_PW_PASS(H,ILZ,PASS,AMPL)
C     As ONIA_LI_PW_PASS, in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMPL, PCOEFS => MPPWPCOEFS
      IMPLICIT NONE
      INTEGER NCOMB, NCTAMPS, NLOOPAMPS, NLOOPGROUPS, NBORNAMPS
      PARAMETER (NCOMB=%(ncomb)d, NCTAMPS=%(nctamps)d, NLOOPAMPS=%(nloopamps)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d, NBORNAMPS=%(nbornamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, ILZ, PASS
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sMP_PW_LI_PROJ/PR0,PR1,PWVAL
      %(complex_mp_format)s W2(NBORNAMPS,NCOMB,3), VW(NBORNAMPS,0:3,NCOMB)
      INTEGER FIRSTLZ(NCOMB)
      LOGICAL LZLIVE(NCOMB,3)
      COMMON/%(proc_prefix)sMP_PW_WEIGHTS/W2,VW,FIRSTLZ,LZLIVE
      %(complex_mp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_LCOEFS/LOOPCOEFS
      %(complex_mp_format)s VCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_PW_LI_VCOEFS/VCOEFS
      INTEGER I, K, COMP
      IF (PASS.EQ.1) THEN
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=ANY(PR0(1:ONIA_NJZT,H,ILZ).NE.(0.0E0_16,0.0E0_16))
        COMP=1
      ELSE
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=ILZ.EQ.FIRSTLZ(H).AND.PWVAL(H)
        COMP=0
      ENDIF
      IF (.NOT.%(proc_prefix)sMP_ONIA_LI_PW_PASS) RETURN
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=MPPWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      IF (PASS.EQ.2) THEN
        LOOPCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)=VCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)
        PCOEFS=(0.0E0_16,0.0E0_16)
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_ADD_PW(H,ILZ,PASS,AMPL)
C     Adds the reduced pass PASS (ONIA_LI_PW_PASS) of the constituent
C     helicity configuration H and direction ILZ to the projected loop
C     amplitudes BL(K,I,O,T) of the signature O of the other helicities: the
C     mixed component of the dual product of projector and amplitudes, the
C     derivative with PR0(T,H,ILZ), the value with sum_ILZ PR1(T,H,ILZ)
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, ILZ, PASS
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sPW_LI_PROJ/PR0,PR1,PWVAL
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      %(complex_dp_format)s WT
      INTEGER T, O
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PASS.EQ.1) THEN
          WT=PR0(T,H,ILZ)
        ELSE
          WT=PR1(T,H,1)+PR1(T,H,2)+PR1(T,H,3)
        ENDIF
        IF (WT.EQ.(0D0,0D0)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +WT*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LI_ADD_PW(H,ILZ,PASS,AMPL)
C     As ONIA_LI_ADD_PW, in quadruple precision
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, ILZ, PASS
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PR0(ONIA_NJZT,NCOMB,3), PR1(ONIA_NJZT,NCOMB,3)
      LOGICAL PWVAL(NCOMB)
      COMMON/%(proc_prefix)sMP_PW_LI_PROJ/PR0,PR1,PWVAL
      %(complex_mp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/BL
      %(complex_mp_format)s WT
      INTEGER T, O
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PASS.EQ.1) THEN
          WT=PR0(T,H,ILZ)
        ELSE
          WT=PR1(T,H,1)+PR1(T,H,2)+PR1(T,H,3)
        ENDIF
        IF (WT.EQ.(0.0E0_16,0.0E0_16)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +WT*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

## } else {
      SUBROUTINE %(proc_prefix)sONIA_PREPARE(P)
C     A loop-induced process with two P-wave bound states: the dual
C     components PR_c of the product of the spin projectors (with the
C     Clebsch-Gordan coefficients of both states) of each J_z combination
C     T, constituent helicity configuration H and direction pair IDIR =
C     ILZ1 + 3 (ILZ2-1) (zero for a T not selected with ONIA_SELECT_JZ, or
C     for other helicities of the other legs than those SLOOPMATRIXHEL
C     selects), as the weights of the four reduction passes of the loop
C     amplitudes (ONIA_LI_PW_PASS):
C       PJ3(T,H,IDIR) = PR_0, of their mixed derivative L3 (every pair),
C       PJ1(T,H,ILZ1) = sum_ILZ2 PR_2, of their d/d eps1 L1,
C       PJ2(T,H,ILZ2) = sum_ILZ1 PR_1, of their d/d eps2 L2,
C       PJ0(T,H) = sum_IDIR PR_3, of their value L0;
C     the pairs to compute (VISIT: those of a non-zero PJ3, and one pair
C     for each other pass with a non-zero weight, preferably among them)
C     and the pair of each single-derivative and value pass (F1(ILZ1),
C     F2(ILZ2), F0; 0 without weight), and the normalisation FACT
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_dp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_dp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
C     (the derivative components of the product of the projectors of each
C     pair, for the predicted poles, ONIA_IR_POLES)
      %(complex_dp_format)s PRC1(ONIA_NJZT,NCOMB,9), PRC2(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PRC/PRC1,PRC2
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sPW2_LI_PASSES/VISIT,F0,F1,F2
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_FACT/FACT
      TYPE(DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_dp_format)s CMASS(NEXTERNAL), CG
      INTEGER H, T, K, I, Q1, Q2, IDIR, ILZ, ILZ1, ILZ2, LZ, SZ
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_dp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2D0*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6D0/(2D0*ONIA_J(K)+1D0)
        ELSE
          FACT=FACT/8D0/(2D0*ONIA_J(K)+1D0)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2D0*ONIA_J(K)+1D0)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momenta, and the J_z and the other
C     helicities selected (all by default)
      CALL %(proc_prefix)sONIA_PW2_EPSILONS(P)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      DO H=1,NCOMB
        PJ0(1:ONIA_NJZT,H)=(0D0,0D0)
        PJ1(1:ONIA_NJZT,H,1:3)=(0D0,0D0)
        PJ2(1:ONIA_NJZT,H,1:3)=(0D0,0D0)
        PJ3(1:ONIA_NJZT,H,1:9)=(0D0,0D0)
        PRC1(1:ONIA_NJZT,H,1:9)=(0D0,0D0)
        PRC2(1:ONIA_NJZT,H,1:9)=(0D0,0D0)
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
          DO T=1,ONIA_NJZT
            IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
            IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
            PR=(1D0,0D0)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW.OR.K.EQ.ONIA_IPW2) THEN
                IF (K.EQ.ONIA_IPW) THEN
                  LZ=ILZ1-2
                ELSE
                  LZ=ILZ2-2
                ENDIF
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0D0,0D0)
                  EXIT
                ENDIF
                CALL CLEBSCH_GORDAN(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1D0
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PJ3(T,H,IDIR)=PR%%COMP(0)
            PJ1(T,H,ILZ1)=PJ1(T,H,ILZ1)+PR%%COMP(2)
            PJ2(T,H,ILZ2)=PJ2(T,H,ILZ2)+PR%%COMP(1)
            PJ0(T,H)=PJ0(T,H)+PR%%COMP(3)
            PRC1(T,H,IDIR)=PR%%COMP(1)
            PRC2(T,H,IDIR)=PR%%COMP(2)
          ENDDO
        ENDDO
C       The pairs to compute and the pair of each pass
        DO IDIR=1,9
          VISIT(IDIR,H)=ANY(PJ3(1:ONIA_NJZT,H,IDIR).NE.(0D0,0D0))
        ENDDO
        DO ILZ=1,3
          F1(ILZ,H)=0
          IF (ANY(PJ1(1:ONIA_NJZT,H,ILZ).NE.(0D0,0D0))) THEN
            F1(ILZ,H)=ILZ
            DO ILZ2=1,3
              IF (VISIT(ILZ+3*(ILZ2-1),H)) THEN
                F1(ILZ,H)=ILZ+3*(ILZ2-1)
                EXIT
              ENDIF
            ENDDO
            VISIT(F1(ILZ,H),H)=.TRUE.
          ENDIF
        ENDDO
        DO ILZ=1,3
          F2(ILZ,H)=0
          IF (ANY(PJ2(1:ONIA_NJZT,H,ILZ).NE.(0D0,0D0))) THEN
            F2(ILZ,H)=1+3*(ILZ-1)
            DO ILZ1=1,3
              IF (VISIT(ILZ1+3*(ILZ-1),H)) THEN
                F2(ILZ,H)=ILZ1+3*(ILZ-1)
                EXIT
              ENDIF
            ENDDO
            VISIT(F2(ILZ,H),H)=.TRUE.
          ENDIF
        ENDDO
        F0(H)=0
        IF (ANY(PJ0(1:ONIA_NJZT,H).NE.(0D0,0D0))) THEN
          F0(H)=1
          DO IDIR=1,9
            IF (VISIT(IDIR,H)) THEN
              F0(H)=IDIR
              EXIT
            ENDIF
          ENDDO
          VISIT(F0(H),H)=.TRUE.
        ENDIF
        LIVE(H)=ANY(VISIT(1:9,H))
      ENDDO
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_PW_DIRECTION(P,H,IDIR,PD)
C     A loop-induced process with two P-wave bound states: .TRUE. if the
C     direction pair IDIR has a reduction pass for the constituent helicity
C     configuration H (VISIT of ONIA_PREPARE); PD are then its dual momenta
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_dp_format)s P(0:3,NEXTERNAL)
      INTEGER H, IDIR
      TYPE(DUAL) PD(0:3,NEXTERNAL)
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sPW2_LI_PASSES/VISIT,F0,F1,F2
      %(proc_prefix)sONIA_PW_DIRECTION=VISIT(IDIR,H)
      IF (.NOT.VISIT(IDIR,H)) RETURN
      CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
      END

      SUBROUTINE %(proc_prefix)sPW2_LI_CREATE_LOOP_COEFS(WL,DWL,DWL2,D2WL,RANK,
     & LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER)
C     A loop-induced process with two P-wave bound states: the closed loop
C     of the current direction pair, its value WL, derivatives DWL (d/d
C     eps1) and DWL2 (d/d eps2) and mixed derivative D2WL merged apart into
C     the loop-group polynomials LC(.,.,0:3), from which ONIA_LI_PW_PASS
C     builds the loop coefficients and the polynomials of the propagator
C     derivatives of each pass; the weight of CREATE_LOOP_COEFS,
C     MULTIPLIER/SYMFACT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_dp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s DWL2(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_dp_format)s D2WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER
      %(complex_dp_format)s LC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sPW2_LI_COEFS/LC
      %(complex_dp_format)s CONST
      CONST=DCMPLX(DBLE(MULTIPLIER)/DBLE(SYMFACT),0D0)
      CALL %(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,0))
      CALL %(proc_prefix)sMERGE_WL(DWL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,1))
      CALL %(proc_prefix)sMERGE_WL(DWL2,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,2))
      CALL %(proc_prefix)sMERGE_WL(D2WL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,3))
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_LI_PW_PASS(H,IDIR,PASS,AMPL)
C     A loop-induced process with two P-wave bound states: prepares the
C     reduction pass PASS of the constituent helicity configuration H and
C     direction pair IDIR, for the loop calls that follow: the component
C     COMP of the counterterm amplitudes in AMPL and of the loop
C     coefficients, and the polynomials of the propagator derivatives of
C     ONIA_PW_DOUBLED (P1, P2, PX, PT of the onia_loop.f header, from the
C     components N_c of the loop polynomials LC):
C       PASS=1, the mixed derivative (COMP=3, every pair with a weight):
C         P1 = N2 eps1, P2 = N1 eps2, PX = N0 eps1.eps2, PT = N0 eps1 eps2,
C       PASS=2, d/d eps1 (COMP=1, on the pair F1(ILZ1)): P1 = N0 eps1,
C       PASS=3, d/d eps2 (COMP=2, on the pair F2(ILZ2)): P2 = N0 eps2,
C       PASS=4, the value (COMP=0, on the pair F0): none.
C     .FALSE. if the pass has no projector weight.
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PWAMPL, P1 => PW2P1, P2 => PW2P2,
     & PX => PW2PX, PT => PW2PT
      IMPLICIT NONE
      INTEGER NCOMB, NCTAMPS, NLOOPAMPS, NLOOPGROUPS
      PARAMETER (NCOMB=%(ncomb)d, NCTAMPS=%(nctamps)d, NLOOPAMPS=%(nloopamps)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, IDIR, PASS
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_dp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sPW2_LI_PASSES/VISIT,F0,F1,F2
      %(complex_dp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sLCOEFS/LOOPCOEFS
      %(complex_dp_format)s LC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sPW2_LI_COEFS/LC
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_dp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sPW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      %(real_dp_format)s G(0:3)
      DATA G/1D0,-1D0,-1D0,-1D0/
      %(complex_dp_format)s E12
      INTEGER I, K, COMP, MU, NU, ILZ1, ILZ2
      ILZ1=MOD(IDIR-1,3)+1
      ILZ2=(IDIR-1)/3+1
      IF (PASS.EQ.1) THEN
        %(proc_prefix)sONIA_LI_PW_PASS=ANY(PJ3(1:ONIA_NJZT,H,IDIR).NE.(0D0,0D0))
        COMP=3
      ELSEIF (PASS.EQ.2) THEN
        %(proc_prefix)sONIA_LI_PW_PASS=F1(ILZ1,H).EQ.IDIR
        COMP=1
      ELSEIF (PASS.EQ.3) THEN
        %(proc_prefix)sONIA_LI_PW_PASS=F2(ILZ2,H).EQ.IDIR
        COMP=2
      ELSE
        %(proc_prefix)sONIA_LI_PW_PASS=F0(H).EQ.IDIR
        COMP=0
      ENDIF
      IF (.NOT.%(proc_prefix)sONIA_LI_PW_PASS) RETURN
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=PWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      LOOPCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)=LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,COMP)
      P1=(0D0,0D0)
      P2=(0D0,0D0)
      PX=(0D0,0D0)
      PT=(0D0,0D0)
      IF (PASS.EQ.1) THEN
        E12=(0D0,0D0)
        DO MU=0,3
          E12=E12+G(MU)*PW_EPS1(MU)*PW_EPS2(MU)
          IF (PW_EPS1(MU).NE.(0D0,0D0)) P1(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS1(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,2)
          IF (PW_EPS2(MU).NE.(0D0,0D0)) P2(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS2(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,1)
          DO NU=0,3
            IF (PW_EPS1(MU)*PW_EPS2(NU).EQ.(0D0,0D0)) CYCLE
            PT(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU,NU)=
     &       PW_EPS1(MU)*PW_EPS2(NU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
          ENDDO
        ENDDO
        PX(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS)=E12*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
      ELSEIF (PASS.EQ.2) THEN
        DO MU=0,3
          IF (PW_EPS1(MU).NE.(0D0,0D0)) P1(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS1(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
        ENDDO
      ELSEIF (PASS.EQ.3) THEN
        DO MU=0,3
          IF (PW_EPS2(MU).NE.(0D0,0D0)) P2(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS2(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
        ENDDO
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_ADD_PW(H,IDIR,PASS,AMPL)
C     Adds the reduced pass PASS (ONIA_LI_PW_PASS) of the constituent
C     helicity configuration H and direction pair IDIR to the projected
C     loop amplitudes BL(K,I,O,T) of the signature O of the other
C     helicities, with the projector weight of the pass (ONIA_PREPARE):
C     PJ3(T,H,IDIR), PJ1(T,H,ILZ1), PJ2(T,H,ILZ2) or PJ0(T,H)
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, IDIR, PASS
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(complex_dp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_dp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      %(complex_dp_format)s WT
      INTEGER T, O, ILZ1, ILZ2
      ILZ1=MOD(IDIR-1,3)+1
      ILZ2=(IDIR-1)/3+1
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PASS.EQ.1) THEN
          WT=PJ3(T,H,IDIR)
        ELSEIF (PASS.EQ.2) THEN
          WT=PJ1(T,H,ILZ1)
        ELSEIF (PASS.EQ.3) THEN
          WT=PJ2(T,H,ILZ2)
        ELSE
          WT=PJ0(T,H)
        ENDIF
        IF (WT.EQ.(0D0,0D0)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +WT*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_PREPARE(P)
C     As ONIA_PREPARE of a loop-induced process with two P-wave bound
C     states, in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPW_DUAL, ONLY: %(proc_prefix)sPW_DUAL_INIT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLJZ
      INTEGER IOSEL
      LOGICAL LIVE(NCOMB)
      COMMON/%(proc_prefix)sONIA_LIVE/LIVE
      %(complex_mp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_mp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sMP_PW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_LI_PASSES/VISIT,F0,F1,F2
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_FACT/FACT
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL), KD(0:3), PR, PRK
      %(real_mp_format)s CMASS(NEXTERNAL), CG
      INTEGER H, T, K, I, Q1, Q2, IDIR, ILZ, ILZ1, ILZ2, LZ, SZ
      INCLUDE 'coupl.inc'
      INCLUDE 'ldme.inc'
      CALL %(proc_prefix)sPW_DUAL_INIT()
      CALL %(proc_prefix)sMP_ONIA_MASSES(CMASS)
C     The normalisation of the colour projectors and the LDMEs
      FACT=%(onia_mp_norm)s
      DO K=1,ONIA_NONIA
        Q1=ONIA_Q1(K)
        Q2=ONIA_Q2(K)
        FACT=FACT*(CMASS(Q1)+CMASS(Q2))/(2.0E0_16*CMASS(Q1)*CMASS(Q2))
        IF (ONIA_C(K).EQ.1) THEN
          FACT=FACT/6.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ELSE
          FACT=FACT/8.0E0_16/(2.0E0_16*ONIA_J(K)+1.0E0_16)
        ENDIF
## if(OniaInitial){
C       a decaying bound state: its decay LDME <O_H> (Block ldme_decay),
C       the average over its 2J+1 states in ONIA_IDEN (as at tree level)
        IF (ONIA_IN(K).EQ.1) FACT=FACT*(2.0E0_16*ONIA_J(K)+1.0E0_16)
## }
      ENDDO
%(onia_ldme_perturbative)s
      FACT=FACT*%(onia_ldme_product)s
C     The directions of the relative momenta, and the J_z and the other
C     helicities selected (all by default)
      CALL %(proc_prefix)sMP_ONIA_PW2_EPSILONS(P)
      CALL %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLJZ)
      CALL %(proc_prefix)sONIA_OTHERS_SEL(.FALSE.,IOSEL)
      DO H=1,NCOMB
        PJ0(1:ONIA_NJZT,H)=(0.0E0_16,0.0E0_16)
        PJ1(1:ONIA_NJZT,H,1:3)=(0.0E0_16,0.0E0_16)
        PJ2(1:ONIA_NJZT,H,1:3)=(0.0E0_16,0.0E0_16)
        PJ3(1:ONIA_NJZT,H,1:9)=(0.0E0_16,0.0E0_16)
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          CALL %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
          DO T=1,ONIA_NJZT
            IF (.NOT.(ALLJZ.OR.TSEL(T))) CYCLE
            IF (IOSEL.NE.0.AND.ONIA_OTHERS(H).NE.IOSEL) CYCLE
            PR=(1.0E0_16,0.0E0_16)
            DO K=1,ONIA_NONIA
              Q1=ONIA_Q1(K)
              Q2=ONIA_Q2(K)
              DO I=0,3
                KD(I)=PD(I,Q1)+PD(I,Q2)
              ENDDO
              IF (K.EQ.ONIA_IPW.OR.K.EQ.ONIA_IPW2) THEN
                IF (K.EQ.ONIA_IPW) THEN
                  LZ=ILZ1-2
                ELSE
                  LZ=ILZ2-2
                ENDIF
                SZ=ONIA_JZ(K,T)-LZ
                IF (ABS(SZ).GT.ONIA_S(K)) THEN
                  PR=(0.0E0_16,0.0E0_16)
                  EXIT
                ENDIF
                CALL %(proc_prefix)sMP_ONIA_CG(1,LZ,ONIA_S(K),SZ,ONIA_J(K),ONIA_JZ(K,T),CG)
              ELSE
                SZ=ONIA_JZ(K,T)
                CG=1.0E0_16
              ENDIF
## if(OniaInitial){
              IF (ONIA_IN(K).EQ.1) THEN
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ_IN(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
              ELSE
## }
              CALL %(proc_prefix)sMP_ONIA_PW_PROJ(PD(0,Q1),CMASS(Q1),ONIA_HELC(Q1,H),
     &         PD(0,Q2),CMASS(Q2),ONIA_HELC(Q2,H),KD,CMASS(Q1)+CMASS(Q2),
     &         SZ,ONIA_S(K),PRK)
## if(OniaInitial){
              ENDIF
## }
              PR=PR*PRK*CG
            ENDDO
            PJ3(T,H,IDIR)=PR%%COMP(0)
            PJ1(T,H,ILZ1)=PJ1(T,H,ILZ1)+PR%%COMP(2)
            PJ2(T,H,ILZ2)=PJ2(T,H,ILZ2)+PR%%COMP(1)
            PJ0(T,H)=PJ0(T,H)+PR%%COMP(3)
          ENDDO
        ENDDO
C       The pairs to compute and the pair of each pass
        DO IDIR=1,9
          VISIT(IDIR,H)=ANY(PJ3(1:ONIA_NJZT,H,IDIR).NE.(0.0E0_16,0.0E0_16))
        ENDDO
        DO ILZ=1,3
          F1(ILZ,H)=0
          IF (ANY(PJ1(1:ONIA_NJZT,H,ILZ).NE.(0.0E0_16,0.0E0_16))) THEN
            F1(ILZ,H)=ILZ
            DO ILZ2=1,3
              IF (VISIT(ILZ+3*(ILZ2-1),H)) THEN
                F1(ILZ,H)=ILZ+3*(ILZ2-1)
                EXIT
              ENDIF
            ENDDO
            VISIT(F1(ILZ,H),H)=.TRUE.
          ENDIF
        ENDDO
        DO ILZ=1,3
          F2(ILZ,H)=0
          IF (ANY(PJ2(1:ONIA_NJZT,H,ILZ).NE.(0.0E0_16,0.0E0_16))) THEN
            F2(ILZ,H)=1+3*(ILZ-1)
            DO ILZ1=1,3
              IF (VISIT(ILZ1+3*(ILZ-1),H)) THEN
                F2(ILZ,H)=ILZ1+3*(ILZ-1)
                EXIT
              ENDIF
            ENDDO
            VISIT(F2(ILZ,H),H)=.TRUE.
          ENDIF
        ENDDO
        F0(H)=0
        IF (ANY(PJ0(1:ONIA_NJZT,H).NE.(0.0E0_16,0.0E0_16))) THEN
          F0(H)=1
          DO IDIR=1,9
            IF (VISIT(IDIR,H)) THEN
              F0(H)=IDIR
              EXIT
            ENDIF
          ENDDO
          VISIT(F0(H),H)=.TRUE.
        ENDIF
        LIVE(H)=ANY(VISIT(1:9,H))
      ENDDO
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_PW_DIRECTION(P,H,IDIR,PD)
C     As ONIA_PW_DIRECTION (loop-induced, two P-wave states), in
C     quadruple precision
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d)
      %(real_mp_format)s P(0:3,NEXTERNAL)
      INTEGER H, IDIR
      TYPE(MP_DUAL) PD(0:3,NEXTERNAL)
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_LI_PASSES/VISIT,F0,F1,F2
      %(proc_prefix)sMP_ONIA_PW_DIRECTION=VISIT(IDIR,H)
      IF (.NOT.VISIT(IDIR,H)) RETURN
      CALL %(proc_prefix)sMP_ONIA_PW2_SET_DUAL(P,IDIR,PD)
      END

      SUBROUTINE MP_%(proc_prefix)sPW2_LI_CREATE_LOOP_COEFS(WL,DWL,DWL2,D2WL,RANK,
     & LCUT_SIZE,LOOP_GROUP_NUMBER,SYMFACT,MULTIPLIER)
C     As PW2_LI_CREATE_LOOP_COEFS, in quadruple precision
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_mp_format)s WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s DWL2(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      %(complex_mp_format)s D2WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)
      INTEGER RANK, LCUT_SIZE, LOOP_GROUP_NUMBER, SYMFACT, MULTIPLIER
      %(complex_mp_format)s LC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sMP_PW2_LI_COEFS/LC
      %(complex_mp_format)s CONST
      CONST=CMPLX(REAL(MULTIPLIER,KIND=16)/REAL(SYMFACT,KIND=16),0.0E0_16,KIND=16)
      CALL MP_%(proc_prefix)sMERGE_WL(WL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,0))
      CALL MP_%(proc_prefix)sMERGE_WL(DWL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,1))
      CALL MP_%(proc_prefix)sMERGE_WL(DWL2,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,2))
      CALL MP_%(proc_prefix)sMERGE_WL(D2WL,RANK,LCUT_SIZE,CONST,
     & LC(0,LOOP_GROUP_NUMBER,3))
      END

      LOGICAL FUNCTION %(proc_prefix)sMP_ONIA_LI_PW_PASS(H,IDIR,PASS,AMPL)
C     As ONIA_LI_PW_PASS (two P-wave states), in quadruple precision
      USE ALOHA_OBJECT
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: MPPWAMPL, P1 => MPPW2P1, P2 => MPPW2P2,
     & PX => MPPW2PX, PT => MPPW2PT
      IMPLICIT NONE
      INTEGER NCOMB, NCTAMPS, NLOOPAMPS, NLOOPGROUPS
      PARAMETER (NCOMB=%(ncomb)d, NCTAMPS=%(nctamps)d, NLOOPAMPS=%(nloopamps)d)
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, IDIR, PASS
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_mp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sMP_PW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      LOGICAL VISIT(9,NCOMB)
      INTEGER F0(NCOMB), F1(3,NCOMB), F2(3,NCOMB)
      COMMON/%(proc_prefix)sMP_PW2_LI_PASSES/VISIT,F0,F1,F2
      %(complex_mp_format)s LOOPCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_LCOEFS/LOOPCOEFS
      %(complex_mp_format)s LC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sMP_PW2_LI_COEFS/LC
      INTEGER PW_IDIR, PW_ILZ1, PW_ILZ2
      %(complex_mp_format)s PW_EPS1(0:3), PW_EPS2(0:3)
      COMMON/%(proc_prefix)sMP_PW2_DIR/PW_EPS1,PW_EPS2,PW_IDIR,PW_ILZ1,PW_ILZ2
      %(real_mp_format)s G(0:3)
      DATA G/1.0E0_16,-1.0E0_16,-1.0E0_16,-1.0E0_16/
      %(complex_mp_format)s E12
      INTEGER I, K, COMP, MU, NU, ILZ1, ILZ2
      ILZ1=MOD(IDIR-1,3)+1
      ILZ2=(IDIR-1)/3+1
      IF (PASS.EQ.1) THEN
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=ANY(PJ3(1:ONIA_NJZT,H,IDIR).NE.(0.0E0_16,0.0E0_16))
        COMP=3
      ELSEIF (PASS.EQ.2) THEN
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=F1(ILZ1,H).EQ.IDIR
        COMP=1
      ELSEIF (PASS.EQ.3) THEN
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=F2(ILZ2,H).EQ.IDIR
        COMP=2
      ELSE
        %(proc_prefix)sMP_ONIA_LI_PW_PASS=F0(H).EQ.IDIR
        COMP=0
      ENDIF
      IF (.NOT.%(proc_prefix)sMP_ONIA_LI_PW_PASS) RETURN
      DO I=1,NCTAMPS
        DO K=1,3
          AMPL(K,I)=MPPWAMPL(K,I)%%COMP(COMP)
        ENDDO
      ENDDO
      LOOPCOEFS(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS)=LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,COMP)
      P1=(0.0E0_16,0.0E0_16)
      P2=(0.0E0_16,0.0E0_16)
      PX=(0.0E0_16,0.0E0_16)
      PT=(0.0E0_16,0.0E0_16)
      IF (PASS.EQ.1) THEN
        E12=(0.0E0_16,0.0E0_16)
        DO MU=0,3
          E12=E12+G(MU)*PW_EPS1(MU)*PW_EPS2(MU)
          IF (PW_EPS1(MU).NE.(0.0E0_16,0.0E0_16)) P1(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS1(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,2)
          IF (PW_EPS2(MU).NE.(0.0E0_16,0.0E0_16)) P2(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS2(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,1)
          DO NU=0,3
            IF (PW_EPS1(MU)*PW_EPS2(NU).EQ.(0.0E0_16,0.0E0_16)) CYCLE
            PT(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU,NU)=
     &       PW_EPS1(MU)*PW_EPS2(NU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
          ENDDO
        ENDDO
        PX(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS)=E12*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
      ELSEIF (PASS.EQ.2) THEN
        DO MU=0,3
          IF (PW_EPS1(MU).NE.(0.0E0_16,0.0E0_16)) P1(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS1(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
        ENDDO
      ELSEIF (PASS.EQ.3) THEN
        DO MU=0,3
          IF (PW_EPS2(MU).NE.(0.0E0_16,0.0E0_16)) P2(0:LOOPMAXCOEFS-1,1,1:NLOOPGROUPS,MU)=
     &     PW_EPS2(MU)*LC(0:LOOPMAXCOEFS-1,1:NLOOPGROUPS,0)
        ENDDO
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LI_ADD_PW(H,IDIR,PASS,AMPL)
C     As ONIA_LI_ADD_PW (two P-wave states), in quadruple precision
      IMPLICIT NONE
      INTEGER NCOMB, NLOOPAMPS
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER H, IDIR, PASS
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(complex_mp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_mp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sMP_PW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      %(complex_mp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/BL
      %(complex_mp_format)s WT
      INTEGER T, O, ILZ1, ILZ2
      ILZ1=MOD(IDIR-1,3)+1
      ILZ2=(IDIR-1)/3+1
      O=ONIA_OTHERS(H)
      DO T=1,ONIA_NJZT
        IF (PASS.EQ.1) THEN
          WT=PJ3(T,H,IDIR)
        ELSEIF (PASS.EQ.2) THEN
          WT=PJ1(T,H,ILZ1)
        ELSEIF (PASS.EQ.3) THEN
          WT=PJ2(T,H,ILZ2)
        ELSE
          WT=PJ0(T,H)
        ENDIF
        IF (WT.EQ.(0.0E0_16,0.0E0_16)) CYCLE
        BL(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
     &   +WT*AMPL(1:3,1:NLOOPAMPS)
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_TREE_AMPS(P,NHEL,IC,TAMP)
C     A loop-induced process with two P-wave bound states: the tree-level
C     amplitudes TAMP of its constituent process (loop_onia.
C     li_tree_matrix_element: the diagrams that the colour projection of the
C     bound states removes) for the constituent helicity configuration
C     NHEL and the (dual) momenta P, the tree level of the infrared pole of
C     the dipole-dipole exchange (ONIA_IR_POLES)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NTREEWF, NTREEAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NTREEWF=%(onia_li_ntreewf)d)
      PARAMETER (NTREEAMPS=%(onia_li_ntreeamps)d)
      %(real_dp_format)s ZERO
      PARAMETER (ZERO=0D0)
      TYPE(DUAL) P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      INTEGER FLAVOR(NEXTERNAL)
      DATA FLAVOR /NEXTERNAL*1/
      TYPE(DUAL) TAMP(NTREEAMPS)
      TYPE(ALOHA) TW(NTREEWF)
      INCLUDE 'coupl.inc'
%(onia_li_tree_calls)s
      END

## }
      SUBROUTINE %(proc_prefix)sONIA_LI_COPY(IP,AMPL)
C     AMPL = sqrt(FACT) times the projected loop amplitudes of the IP-th pair
C     (O,T) (ONIA_LI_COPY of S waves)
      IMPLICIT NONE
      INTEGER NLOOPAMPS
      PARAMETER (NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER IP
      %(complex_dp_format)s AMPL(3,NLOOPAMPS)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_FACT/FACT
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      INTEGER T, O
## if(OniaPwave2){
C     (the precision of the projected amplitudes squared last, for the
C     predicted poles: 1 double, 2 quadruple precision; and those of the
C     last unrotated pass, which ONIA_IR_POLES uses: the passes of the
C     rotation test, ONIA_LI_ROTATED, are not at the point of the call)
      INTEGER LIPREC
      COMMON/%(proc_prefix)sONIA_LI_PREC/LIPREC
      %(complex_dp_format)s BL0(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS0/BL0
      INTEGER LIPREC0
      LOGICAL ROTATED
      COMMON/%(proc_prefix)sONIA_LI_ROT/LIPREC0,ROTATED
      LIPREC=1
## }
      O=MOD(IP-1,ONIA_NOTHERS)+1
      T=(IP-1)/ONIA_NOTHERS+1
      AMPL(1:3,1:NLOOPAMPS)=SQRT(FACT)*BL(1:3,1:NLOOPAMPS,O,T)
## if(OniaPwave2){
      IF (.NOT.ROTATED) THEN
        BL0(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
        LIPREC0=1
      ENDIF
## }
      END

      SUBROUTINE %(proc_prefix)sMP_ONIA_LI_COPY(IP,AMPL)
C     AMPL = sqrt(FACT) times the projected loop amplitudes of the IP-th pair
C     (O,T) (ONIA_LI_COPY of S waves) in quadruple precision
      IMPLICIT NONE
      INTEGER NLOOPAMPS
      PARAMETER (NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      INTEGER IP
      %(complex_mp_format)s AMPL(3,NLOOPAMPS)
      %(real_mp_format)s FACT
      COMMON/%(proc_prefix)sMP_ONIA_LI_FACT/FACT
      %(complex_mp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/BL
      INTEGER T, O
## if(OniaPwave2){
C     (the precision of the projected amplitudes squared last, for the
C     predicted poles: 1 double, 2 quadruple precision; and those of the
C     last unrotated pass, ONIA_LI_COPY)
      INTEGER LIPREC
      COMMON/%(proc_prefix)sONIA_LI_PREC/LIPREC
      %(complex_mp_format)s MPBL0(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS0/MPBL0
      INTEGER LIPREC0
      LOGICAL ROTATED
      COMMON/%(proc_prefix)sONIA_LI_ROT/LIPREC0,ROTATED
      LIPREC=2
## }
      O=MOD(IP-1,ONIA_NOTHERS)+1
      T=(IP-1)/ONIA_NOTHERS+1
      AMPL(1:3,1:NLOOPAMPS)=SQRT(FACT)*BL(1:3,1:NLOOPAMPS,O,T)
## if(OniaPwave2){
      IF (.NOT.ROTATED) THEN
        MPBL0(1:3,1:NLOOPAMPS,O,T)=BL(1:3,1:NLOOPAMPS,O,T)
        LIPREC0=2
      ENDIF
## }
      END

      SUBROUTINE %(proc_prefix)sONIA_LI_RESET()
C     Clears the projected loop amplitudes (in both precisions) before the
C     sum over the constituent helicity configurations
      IMPLICIT NONE
      INTEGER NLOOPAMPS
      PARAMETER (NLOOPAMPS=%(nloopamps)d)
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s BL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS/BL
      %(complex_mp_format)s MPBL(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS/MPBL
      BL=(0D0,0D0)
      MPBL=(0.0E0_16,0.0E0_16)
      END

## if(OniaPwave2){
      SUBROUTINE %(proc_prefix)sONIA_LI_ROTATED(FLAG)
C     loop_matrix.f: .TRUE. while it evaluates the point rotated (the
C     rotation test of the stability check), .FALSE. otherwise.
C     ONIA_LI_COPY then keeps the projected amplitudes of the unrotated
C     passes only, for ONIA_IR_POLES and ONIA_NRQCD_CT.
      IMPLICIT NONE
      LOGICAL FLAG
      INTEGER LIPREC0
      LOGICAL ROTATED
      COMMON/%(proc_prefix)sONIA_LI_ROT/LIPREC0,ROTATED
      ROTATED=FLAG
      END
## }

      INTEGER FUNCTION %(proc_prefix)sONIA_LI_NPROJ()
C     The number of pairs (O,T) of ONIA_LI_COPY
      IMPLICIT NONE
      INCLUDE 'onia_loop_data.inc'
      %(proc_prefix)sONIA_LI_NPROJ=ONIA_NOTHERS*ONIA_NJZT
      END

## if(not OniaPwave2){
      SUBROUTINE %(proc_prefix)sONIA_LI_PW_CLEAR()
C     Clears the value coefficients and the polynomials of the propagator
C     derivatives (in both precisions) before the coefficient construction
C     of a direction
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      USE %(proc_prefix)sPW_DUAL, ONLY: PWPCOEFS, MPPWPCOEFS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_dp_format)s VCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sPW_LI_VCOEFS/VCOEFS
      %(complex_mp_format)s MPVCOEFS(0:LOOPMAXCOEFS-1,NLOOPGROUPS)
      COMMON/%(proc_prefix)sMP_PW_LI_VCOEFS/MPVCOEFS
      VCOEFS=(0D0,0D0)
      MPVCOEFS=(0.0E0_16,0.0E0_16)
      PWPCOEFS=(0D0,0D0)
      MPPWPCOEFS=(0.0E0_16,0.0E0_16)
      END
## } else {
      SUBROUTINE %(proc_prefix)sONIA_LI_PW_CLEAR()
C     Two P-wave states: clears the loop-group polynomials of the four
C     components (in both precisions) before the coefficient construction
C     of a direction pair (ONIA_LI_PW_PASS sets the polynomials of the
C     propagator derivatives of each pass)
      USE %(proc_prefix)sPOLYNOMIAL_CONSTANTS
      IMPLICIT NONE
      INTEGER NLOOPGROUPS
      PARAMETER (NLOOPGROUPS=%(nloop_groups)d)
      %(complex_dp_format)s LC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sPW2_LI_COEFS/LC
      %(complex_mp_format)s MPLC(0:LOOPMAXCOEFS-1,NLOOPGROUPS,0:3)
      COMMON/%(proc_prefix)sMP_PW2_LI_COEFS/MPLC
      LC=(0D0,0D0)
      MPLC=(0.0E0_16,0.0E0_16)
      END
## }

## }
## }

      SUBROUTINE %(proc_prefix)sONIA_SELECT_JZ(K,NJZ,JZS)
C     Restricts the polarisation of bound state K (1 to the number of bound
C     states, in the order of the process) to the NJZ values JZS(1:NJZ) of
C     J_z; NJZ = 0 selects every J_z again (the default). J_z is the helicity
C     of the bound state in the frame of the momenta given to SLOOPMATRIX (the
C     polarisation vectors of VXXXXX for its momentum there): with momenta in
C     the partonic centre-of-mass frame, J_z = +-1 and 0 of a J = 1 state are
C     its transverse and longitudinal polarisations in the helicity frame.
C     The Born, the virtual and the predicted poles are those of the selected
C     J_z, summed over them.
      IMPLICIT NONE
      INTEGER K, NJZ, JZS(*)
      INCLUDE 'onia_loop_data.inc'
      INTEGER MASK(ONIA_NONIA), I
      IF (K.LT.1.OR.K.GT.ONIA_NONIA) THEN
        WRITE(*,*) 'ERROR:: ONIA_SELECT_JZ: no bound state',K
        STOP 1
      ENDIF
      CALL %(proc_prefix)sONIA_JZ_MASK(.FALSE.,MASK)
      MASK(K)=0
      DO I=1,NJZ
        IF (ABS(JZS(I)).GT.ONIA_J(K)) THEN
          WRITE(*,*) 'ERROR:: ONIA_SELECT_JZ: J_z',JZS(I),
     &     'out of range for J =',ONIA_J(K)
          STOP 1
        ENDIF
        MASK(K)=IBSET(MASK(K),JZS(I)+ONIA_J(K))
      ENDDO
      CALL %(proc_prefix)sONIA_JZ_MASK(.TRUE.,MASK)
      END

      SUBROUTINE %(proc_prefix)sONIA_JZ_MASK(SET,MASK)
C     The J_z selected for each bound state, bit J_z+J of MASK(K) (0: all):
C     stored (SET) or returned
      IMPLICIT NONE
      LOGICAL SET
      INCLUDE 'onia_loop_data.inc'
      INTEGER MASK(ONIA_NONIA), SAVED(ONIA_NONIA)
      DATA SAVED/ONIA_NONIA*0/
      SAVE SAVED
      IF (SET) THEN
        SAVED(1:ONIA_NONIA)=MASK(1:ONIA_NONIA)
      ELSE
        MASK(1:ONIA_NONIA)=SAVED(1:ONIA_NONIA)
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sONIA_OTHERS_SEL(SET,OSEL)
C     The signature (ONIA_OTHERS) of the helicities of the legs other
C     than the constituents that SLOOPMATRIXHEL selects (0: all), stored
C     (SET) or returned
      IMPLICIT NONE
      LOGICAL SET
      INTEGER OSEL, SAVED
      DATA SAVED/0/
      SAVE SAVED
      IF (SET) THEN
        SAVED=OSEL
      ELSE
        OSEL=SAVED
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sONIA_JZ_TSEL(TSEL,ALLSEL)
C     TSEL(T): whether the J_z combination T of the bound states is
C     selected (ONIA_SELECT_JZ); ALLSEL: every one is
      IMPLICIT NONE
      INCLUDE 'onia_loop_data.inc'
      LOGICAL TSEL(ONIA_NJZT), ALLSEL
      INTEGER MASK(ONIA_NONIA), T, K
      CALL %(proc_prefix)sONIA_JZ_MASK(.FALSE.,MASK)
      ALLSEL=.TRUE.
      DO K=1,ONIA_NONIA
        IF (MASK(K).NE.0) ALLSEL=.FALSE.
      ENDDO
      DO T=1,ONIA_NJZT
        TSEL(T)=.TRUE.
        DO K=1,ONIA_NONIA
          IF (MASK(K).EQ.0) CYCLE
          IF (.NOT.BTEST(MASK(K),ONIA_JZ(K,T)+ONIA_J(K))) TSEL(T)=.FALSE.
        ENDDO
      ENDDO
      END

      SUBROUTINE %(proc_prefix)sONIA_COLOUR_FLOWS(N0,N1,MA,MF,MRE,MIM,NF,V,J)
C     The colour flows J(1:NF) of the Born amplitudes V in a colour
C     basis whose amplitude-to-flow map is entries N0 to N1 of MA
C     (amplitude), MF (flow) and MRE + i MIM (coefficient). The colour
C     matrices of the onia layer are matrices between flows
C     (loop_onia.py, "Colour in the basis of colour flows"):
C     sum_ab conj(U_a) C_ab V_b = ONIA_SANDWICH of the flows of U
C     (Born basis) and V.
      IMPLICIT NONE
      INTEGER N0, N1, NF, MA(*), MF(*)
      %(real_dp_format)s MRE(*), MIM(*)
      %(complex_dp_format)s V(*), J(*)
      INTEGER N
      J(1:NF)=(0D0,0D0)
      DO N=N0,N1
        J(MF(N))=J(MF(N))+DCMPLX(MRE(N),MIM(N))*V(MA(N))
      ENDDO
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_BORN_FLOWS(V,J)
C     The colour flows J(1:ONIA_NFLOW) of the Born amplitudes V in the
C     Born colour basis
      IMPLICIT NONE
      INCLUDE 'onia_loop_data.inc'
      %(complex_dp_format)s V(*), J(*)
      CALL %(proc_prefix)sONIA_COLOUR_FLOWS(ONIA_BF_MPTR(1),ONIA_BF_MPTR(2)-1,
     & ONIA_BF_MA,ONIA_BF_MF,ONIA_BF_MC_RE,ONIA_BF_MC_IM,ONIA_NFLOW,V,J)
      END
## }

      %(complex_dp_format)s FUNCTION %(proc_prefix)sONIA_SANDWICH(NL,JL,NR,JR,LD,XRE,XIM)
C     sum_cd conj(JL(c)) X(c,d) JR(d) over c <= NL, d <= NR, for the
C     flow matrix X = XRE + i XIM of leading dimension LD
      IMPLICIT NONE
      INTEGER NL, NR, LD
      %(complex_dp_format)s JL(*), JR(*)
      %(real_dp_format)s XRE(LD,*), XIM(LD,*)
      %(complex_dp_format)s TMP, RES
      INTEGER C, D
      RES=(0D0,0D0)
      DO C=1,NL
        IF (JL(C).EQ.(0D0,0D0)) CYCLE
        TMP=(0D0,0D0)
        DO D=1,NR
          TMP=TMP+DCMPLX(XRE(C,D),XIM(C,D))*JR(D)
        ENDDO
        RES=RES+DCONJG(JL(C))*TMP
      ENDDO
      %(proc_prefix)sONIA_SANDWICH=RES
      END

## if(not LoopInduced){
      SUBROUTINE %(proc_prefix)sONIA_BORN(P,ANSB)
C     The projected Born matrix element (ANSB(0), and ANSB(1) for its
C     single squared split order) for the constituent momenta P. It also
C     prepares the effective Born.
      IMPLICIT NONE
      INTEGER NEXTERNAL, NCOMB, NBORNAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NCOMB=%(ncomb)d, NBORNAMPS=%(nbornamps)d)
      %(real_dp_format)s P(0:3,NEXTERNAL), ANSB(0:*)
      %(complex_dp_format)s WEFF(NBORNAMPS,NCOMB)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      CALL %(proc_prefix)sONIA_PREPARE(P)
      ANSB(0)=BORN2
      ANSB(1)=BORN2
      END
## }

## if(LoopInduced){
## if(OniaPwave2){
      SUBROUTINE %(proc_prefix)sONIA_IR_POLES(P_PHYS,POLES)
C     A loop-induced process with two P-wave bound states: the infrared
C     pole of its amplitude, the soft-current terms of the two-P-wave
C     virtual (ONIA_PW_SOFT_POLE) at the amplitude level, with the
C     tree-level amplitudes of the constituent process (ONIA_LI_TREE_AMPS)
C     in the place of the Born (its tree level with both pairs P waves
C     vanishes). Per projected amplitude A = a1/eps + a0, a1 = alpha_s/(2 pi)
C     sum_N Y_N over the contributions N of onia_loop_pwli.inc:
C     - the P -> S term of state S (PLI_TYPE 1, 2: pair S in the S-wave
C       state of N, the other pair still a P wave), linked to the coloured
C       leg k = PLI_LEG (ONIA_PW2_SOFT_TERM):
C         Y_N = -F sqrt(n_C'/n_C) kappa(v.p_k) k.VS_S,
C       VS_S the tree amplitudes of these states contracted with eps_S;
C     - the dipole-dipole exchange (PLI_TYPE 3, ONIA_PW2_DIPOLE_DIPOLE):
C         Y_N = CN_N [2 f1 G_N + 2 f2 V_N - i pi sigma (G_N/s^3 - 3 w V_N/s^5)],
C       G_N (V_N) the tree amplitudes with both pairs in their S-wave
C       states of N, contracted with eps1.eps2 ((v2.eps1)(v1.eps2)), w =
C       v1.v2, s = sqrt(w^2-1), sigma = 1 when both pairs are produced (or
C       both decay);
C     each with the colour of the exchange. POLES(1) = FAC 2 Re sum <a0|a1>
C     and POLES(2) = FAC sum |a1|^2, the coefficients of 1/eps and 1/eps^2
C     in the normalisation of ANS(2:3) of SLOOPMATRIX, with a0 the finite
C     part of the projected loop amplitudes of the last evaluation of
C     SLOOPMATRIX (at the same point P_PHYS; in the precision it was
C     accepted in).
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS, NCOMB, NLOOPAMPS, NTREEAMPS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      PARAMETER (NCOMB=%(ncomb)d, NLOOPAMPS=%(nloopamps)d)
      PARAMETER (NTREEAMPS=%(onia_li_ntreeamps)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), POLES(2)
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_pwli.inc'
      INCLUDE 'coupl.inc'
      %(complex_dp_format)s PJ0(ONIA_NJZT,NCOMB), PJ1(ONIA_NJZT,NCOMB,3)
      %(complex_dp_format)s PJ2(ONIA_NJZT,NCOMB,3), PJ3(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PROJ/PJ0,PJ1,PJ2,PJ3
      %(complex_dp_format)s PRC1(ONIA_NJZT,NCOMB,9), PRC2(ONIA_NJZT,NCOMB,9)
      COMMON/%(proc_prefix)sPW2_LI_PRC/PRC1,PRC2
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_LI_FACT/FACT
      %(complex_dp_format)s EPS1(0:3,3), EPS2(0:3,3)
      COMMON/%(proc_prefix)sPW2_EPS/EPS1,EPS2
C     the projected loop amplitudes of the last unrotated pass (ONIA_LI_COPY)
      %(complex_dp_format)s BL0(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sONIA_LI_AMPS0/BL0
      %(complex_mp_format)s MPBL0(3,NLOOPAMPS,ONIA_NOTHERS,ONIA_NJZT)
      COMMON/%(proc_prefix)sMP_ONIA_LI_AMPS0/MPBL0
      INTEGER LIPREC0
      LOGICAL ROTATED
      COMMON/%(proc_prefix)sONIA_LI_ROT/LIPREC0,ROTATED
      %(real_dp_format)s P_REST(0:3,NEXTERNAL_PHYS), P(0:3,NEXTERNAL)
      %(real_dp_format)s CMASS(NEXTERNAL), PMASS(NEXTERNAL_PHYS), GMET(0:3), NC
      PARAMETER (NC=3D0)
      DATA GMET/1D0,-1D0,-1D0,-1D0/
      TYPE(DUAL) PD(0:3,NEXTERNAL), TAMP(NTREEAMPS)
      %(complex_dp_format)s A0(NTREEAMPS), A1(NTREEAMPS), A2(NTREEAMPS)
      %(complex_dp_format)s GV(NTREEAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VV(NTREEAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VS1(NTREEAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s VS2(NTREEAMPS,0:3,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s KV(NTREEAMPS)
      %(complex_dp_format)s AL(NLOOPAMPS), JL(PLI_NLF)
      %(complex_dp_format)s JG(PLI_NFMAX), JV(PLI_NFMAX), Y(PLI_NFMAX,PLI_NMAX)
      %(complex_dp_format)s Z1, Z2, E12, E1V2, E2V1
      %(complex_dp_format)s %(proc_prefix)sONIA_SANDWICH
      %(real_dp_format)s K1(0:3), K2(0:3), M1, M2, W, S, F1, F2, PI, AO2PI
      %(real_dp_format)s FAC, SIGMA, FK(2), R, MSUM, CN
      %(real_dp_format)s KS4(0:3), PK(0:3), KTOT2, PKK, MK2, V, KAP, F
      %(complex_dp_format)s KAPC
      INTEGER NINCOMING
      PARAMETER (NINCOMING=%(nincoming)d)
      INTEGER NHEL(NEXTERNAL), IC(NEXTERNAL)
      DATA IC /NEXTERNAL*1/
      INTEGER H, I, O, T, IDIR, ILZ1, ILZ2, MU, N, M, ST, KS, KL, IPHYS
      LOGICAL ACT
      POLES(1)=0D0
      POLES(2)=0D0
      IF (PLI_N.EQ.0) RETURN
      PI=4D0*DATAN(1D0)
      AO2PI=G**2/(8D0*PI**2)
      CALL %(proc_prefix)sONIA_PW_NEAR_REST(P_PHYS,P_REST)
      CALL %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_REST,P)
      CALL %(proc_prefix)sONIA_PREPARE(P)
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
C     the physical masses: a bound state of mass m1+m2
      PMASS(1:NEXTERNAL_PHYS)=0D0
      DO I=1,NEXTERNAL
        PMASS(ONIA_MAPPING(I))=PMASS(ONIA_MAPPING(I))+CMASS(I)
      ENDDO
      DO MU=0,3
        K1(MU)=P(MU,ONIA_Q1(ONIA_IPW))+P(MU,ONIA_Q2(ONIA_IPW))
        K2(MU)=P(MU,ONIA_Q1(ONIA_IPW2))+P(MU,ONIA_Q2(ONIA_IPW2))
      ENDDO
      M1=CMASS(ONIA_Q1(ONIA_IPW))+CMASS(ONIA_Q2(ONIA_IPW))
      M2=CMASS(ONIA_Q1(ONIA_IPW2))+CMASS(ONIA_Q2(ONIA_IPW2))
C     The tree-level amplitudes (at zero relative momenta, and their
C     derivatives along eps1 and eps2) projected on the S-wave spin states
C     of the pairs (the components of the product of the dual projectors),
C     as GVSS, VVSS, VS1 and VS2 of the virtual
      GV=(0D0,0D0)
      VV=(0D0,0D0)
      VS1=(0D0,0D0)
      VS2=(0D0,0D0)
      DO H=1,NCOMB
        ACT=ANY(PJ3(1:ONIA_NJZT,H,1:9).NE.(0D0,0D0))
     &   .OR.ANY(PRC1(1:ONIA_NJZT,H,1:9).NE.(0D0,0D0))
     &   .OR.ANY(PRC2(1:ONIA_NJZT,H,1:9).NE.(0D0,0D0))
        IF (.NOT.ACT) CYCLE
        DO I=1,NEXTERNAL
          NHEL(I)=ONIA_HELC(I,H)
        ENDDO
        O=ONIA_OTHERS(H)
        DO IDIR=1,9
          ILZ1=MOD(IDIR-1,3)+1
          ILZ2=(IDIR-1)/3+1
          CALL %(proc_prefix)sONIA_PW2_SET_DUAL(P,IDIR,PD)
          CALL %(proc_prefix)sONIA_LI_TREE_AMPS(PD,NHEL,IC,TAMP)
          DO I=1,NTREEAMPS
            A0(I)=TAMP(I)%%COMP(0)
            A1(I)=TAMP(I)%%COMP(1)
            A2(I)=TAMP(I)%%COMP(2)
          ENDDO
          E12=(0D0,0D0)
          E1V2=(0D0,0D0)
          E2V1=(0D0,0D0)
          DO MU=0,3
            E12=E12+GMET(MU)*EPS1(MU,ILZ1)*EPS2(MU,ILZ2)
            E1V2=E1V2+GMET(MU)*EPS1(MU,ILZ1)*K2(MU)/M2
            E2V1=E2V1+GMET(MU)*EPS2(MU,ILZ2)*K1(MU)/M1
          ENDDO
          DO T=1,ONIA_NJZT
            IF (PJ3(T,H,IDIR).NE.(0D0,0D0)) THEN
              GV(1:NTREEAMPS,O,T)=GV(1:NTREEAMPS,O,T)
     &         +E12*PJ3(T,H,IDIR)*A0(1:NTREEAMPS)
              VV(1:NTREEAMPS,O,T)=VV(1:NTREEAMPS,O,T)
     &         +E1V2*E2V1*PJ3(T,H,IDIR)*A0(1:NTREEAMPS)
            ENDIF
            DO MU=0,3
              VS1(1:NTREEAMPS,MU,O,T)=VS1(1:NTREEAMPS,MU,O,T)+EPS1(MU,ILZ1)
     &         *(PJ3(T,H,IDIR)*A2(1:NTREEAMPS)+PRC2(T,H,IDIR)*A0(1:NTREEAMPS))
              VS2(1:NTREEAMPS,MU,O,T)=VS2(1:NTREEAMPS,MU,O,T)+EPS2(MU,ILZ2)
     &         *(PJ3(T,H,IDIR)*A1(1:NTREEAMPS)+PRC1(T,H,IDIR)*A0(1:NTREEAMPS))
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     The kernel of w = v1.v2, and the i pi part of two outgoing (or two
C     decaying) pairs
      W=(K1(0)*K2(0)-K1(1)*K2(1)-K1(2)*K2(2)-K1(3)*K2(3))/(M1*M2)
      CALL %(proc_prefix)sONIA_PW2_KERNEL(W,F1,F2)
      S=SQRT(MAX(W**2-1D0,0D0))
      SIGMA=0D0
## if(OniaInitial){
      IF (ONIA_IN(ONIA_IPW).EQ.ONIA_IN(ONIA_IPW2).AND.S.GT.0D0) SIGMA=1D0
## } else {
      IF (S.GT.0D0) SIGMA=1D0
## }
      FAC=FACT/DBLE(ONIA_IDEN)
      Z1=(0D0,0D0)
      Z2=(0D0,0D0)
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
C         the finite part of the projected loop amplitudes, in loop flows
          IF (LIPREC0.EQ.2) THEN
            DO I=1,NLOOPAMPS
              AL(I)=CMPLX(MPBL0(1,I,O,T),KIND=8)
            ENDDO
          ELSE
            AL(1:NLOOPAMPS)=BL0(1,1:NLOOPAMPS,O,T)
          ENDIF
          CALL %(proc_prefix)sONIA_COLOUR_FLOWS(PLI_LF_MPTR(1),PLI_LF_MPTR(2)-1,
     &     PLI_LF_MA,PLI_LF_MF,PLI_LF_MC_RE,PLI_LF_MC_IM,PLI_LF_NF(1),AL,JL)
C         the pole of each contribution, in its tree flows
          DO N=1,PLI_N
            Y(1:PLI_NFMAX,N)=(0D0,0D0)
            IF (PLI_TYPE(N).EQ.3) THEN
C             the dipole-dipole exchange
              DO ST=1,2
                IF (ST.EQ.1) THEN
                  KS=ONIA_IPW
                ELSE
                  KS=ONIA_IPW2
                ENDIF
                R=CMASS(ONIA_Q1(KS))/CMASS(ONIA_Q2(KS))
## if(OniaInitial){
                IF (ONIA_IN(KS).EQ.1) R=CMASS(ONIA_Q2(KS))/CMASS(ONIA_Q1(KS))
## }
                MSUM=2D0+R+1D0/R
                IF ((ST.EQ.1.AND.PLI_KIND1(N).EQ.2).OR.(ST.EQ.2.AND.PLI_KIND2(N).EQ.2)) THEN
                  FK(ST)=(1D0/R-R)/2D0
                ELSEIF ((ST.EQ.1.AND.PLI_LABEL1(N).EQ.88).OR.
     &           (ST.EQ.2.AND.PLI_LABEL2(N).EQ.88)) THEN
                  FK(ST)=MSUM/2D0
                ELSE
                  FK(ST)=MSUM/SQRT(2D0*NC)
                ENDIF
## if(OniaInitial){
C               a decaying state: the dipole charge of the produced pair of
C               momentum -P with m_Q, m_Qbar exchanged, of the opposite sign
                IF (ONIA_IN(KS).EQ.1) FK(ST)=-FK(ST)
## }
              ENDDO
              IF (FK(1)*FK(2).EQ.0D0) CYCLE
              CN=SQRT(PLI_CNORM1(N)*PLI_CNORM2(N))*FK(1)*FK(2)/(M1*M2)
              CALL %(proc_prefix)sONIA_COLOUR_FLOWS(PLI_SF_MPTR(N),PLI_SF_MPTR(N+1)-1,
     &         PLI_SF_MA,PLI_SF_MF,PLI_SF_MC_RE,PLI_SF_MC_IM,PLI_SF_NF(N),GV(1,O,T),JG)
              CALL %(proc_prefix)sONIA_COLOUR_FLOWS(PLI_SF_MPTR(N),PLI_SF_MPTR(N+1)-1,
     &         PLI_SF_MA,PLI_SF_MF,PLI_SF_MC_RE,PLI_SF_MC_IM,PLI_SF_NF(N),VV(1,O,T),JV)
              DO I=1,PLI_SF_NF(N)
                Y(I,N)=CN*(2D0*F1*JG(I)+2D0*F2*JV(I))
                IF (SIGMA.NE.0D0) Y(I,N)=Y(I,N)-(0D0,1D0)*PI*CN
     &           *(JG(I)/S**3-3D0*W*JV(I)/S**5)
              ENDDO
            ELSE
C             the P -> S term of state PLI_TYPE(N), linked to leg PLI_LEG(N)
              IF (PLI_TYPE(N).EQ.1) THEN
                KS=ONIA_IPW
              ELSE
                KS=ONIA_IPW2
              ENDIF
              IPHYS=ONIA_MAPPING(ONIA_Q1(KS))
              KS4(0:3)=P_REST(0:3,IPHYS)
              R=CMASS(ONIA_Q1(KS))/CMASS(ONIA_Q2(KS))
## if(OniaInitial){
C             a decaying state: momentum -P and m_Q, m_Qbar exchanged
              IF (ONIA_IN(KS).EQ.1) THEN
                KS4(0:3)=-KS4(0:3)
                R=CMASS(ONIA_Q2(KS))/CMASS(ONIA_Q1(KS))
              ENDIF
## }
              KTOT2=KS4(0)**2-KS4(1)**2-KS4(2)**2-KS4(3)**2
              MSUM=2D0+R+1D0/R
              IF (PLI_KIND1(N).EQ.2) THEN
                F=(1D0/R-R)/2D0
              ELSEIF (PLI_LABEL1(N).EQ.88) THEN
                F=MSUM/2D0
              ELSE
                F=MSUM/SQRT(2D0*NC)
              ENDIF
              IF (F.EQ.0D0) CYCLE
              KL=PLI_LEG(N)
              PK(0:3)=P_REST(0:3,KL)
              PKK=KS4(0)*PK(0)-KS4(1)*PK(1)-KS4(2)*PK(2)-KS4(3)*PK(3)
              MK2=PMASS(KL)**2
              IF (MK2.EQ.0D0) THEN
                KAP=1D0/PKK
                KAPC=KAP
              ELSE
                V=SQRT(1D0-MK2*KTOT2/PKK**2)
                KAP=MK2*KTOT2/(2D0*V**3*PKK**3)
     &           *(2D0*V/(1D0-V**2)-LOG((1D0+V)/(1D0-V)))
C               k outgoing with the state: the i pi part of the
C               kernel (ONIA_PW_SOFT_POLE); a0 is complex, so it
C               counts without parity violation too
                KAPC=KAP
                IF (KL.GT.NINCOMING) KAPC=KAP
     &           +(0D0,1D0)*PI*MK2*KTOT2/(V**3*PKK**3)
## if(OniaInitial){
                IF (ONIA_IN(KS).EQ.1) KAPC=KAP
## }
              ENDIF
              DO I=1,NTREEAMPS
                IF (PLI_TYPE(N).EQ.1) THEN
                  KV(I)=PK(0)*VS1(I,0,O,T)-PK(1)*VS1(I,1,O,T)
     &             -PK(2)*VS1(I,2,O,T)-PK(3)*VS1(I,3,O,T)
                ELSE
                  KV(I)=PK(0)*VS2(I,0,O,T)-PK(1)*VS2(I,1,O,T)
     &             -PK(2)*VS2(I,2,O,T)-PK(3)*VS2(I,3,O,T)
                ENDIF
              ENDDO
              CALL %(proc_prefix)sONIA_COLOUR_FLOWS(PLI_SF_MPTR(N),PLI_SF_MPTR(N+1)-1,
     &         PLI_SF_MA,PLI_SF_MF,PLI_SF_MC_RE,PLI_SF_MC_IM,PLI_SF_NF(N),KV,JG)
              DO I=1,PLI_SF_NF(N)
                Y(I,N)=-F*SQRT(PLI_CNORM1(N))*KAPC*JG(I)
              ENDDO
            ENDIF
            Z1=Z1+%(proc_prefix)sONIA_SANDWICH(PLI_NLF,JL,PLI_SF_NF(N),Y(1,N),
     &       PLI_NLF,PLI_XL_RE(1,1,N),PLI_XL_IM(1,1,N))
          ENDDO
          DO N=1,PLI_N
            DO M=1,PLI_N
              Z2=Z2+%(proc_prefix)sONIA_SANDWICH(PLI_SF_NF(N),Y(1,N),PLI_SF_NF(M),
     &         Y(1,M),PLI_NFMAX,PLI_XT_RE(1,1,N,M),PLI_XT_IM(1,1,N,M))
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      POLES(1)=2D0*AO2PI*FAC*DBLE(Z1)
      POLES(2)=AO2PI**2*FAC*DBLE(Z2)
      END

      SUBROUTINE %(proc_prefix)sONIA_NRQCD_CT(P_PHYS,MU_L,CT)
C     A loop-induced process with two P-wave bound states: the MS-bar
C     NRQCD counterterm of its infrared pole, that ONIA_IR_POLES predicts,
C     for the physical momenta P_PHYS and the NRQCD scale MU_L: of the
C     dipole-dipole exchange (the eight-quark operators of He, Kniehl,
C     Wang, arXiv:1809.07993) and of the P -> S terms (the dipole of a pair
C     with a coloured leg, or with the other state if it is an octet: with
C     a colour-octet P-wave state, for example). Unlike the virtual's, it
C     is the counterterm of the whole pole. The counterterm amplitude of
C     each projected amplitude A = a1/eps + a0 is
C       A_CT = -a1 [1/eps + ln(mu_R^2/mu_L^2)],
C     a1 the pole predicted by ONIA_IR_POLES, so that A + A_CT = a0 - a1 L,
C     L = ln(mu_R^2/mu_L^2), has no pole. CT is the change of |M|^2 in the
C     units of ANS(1:3) of SLOOPMATRIX (alpha_s/(2 pi) (4 pi)^eps/
C     Gamma(1-eps) at the scale MU_R): CT(1) the finite part, CT(2) and
C     CT(3) the coefficients of 1/eps and 1/eps^2,
C       CT(1) = -L POLES(1) + L^2 POLES(2), CT(2) = -POLES(1),
C       CT(3) = -POLES(2),
C     and ANS + CT = |a0 - a1 L|^2, summed and averaged, without poles. As
C     ONIA_IR_POLES it uses a0 of the last evaluation of SLOOPMATRIX, at
C     the same point. Unlike that of the virtual (CT(1:2)) CT has three
C     entries. It is not added to ANS.
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), MU_L, CT(3)
      INCLUDE 'coupl.inc'
      %(real_dp_format)s POLES(2), L
      CALL %(proc_prefix)sONIA_IR_POLES(P_PHYS,POLES)
      L=LOG(MU_R**2/MU_L**2)
      CT(1)=-L*POLES(1)+L**2*POLES(2)
      CT(2)=-POLES(1)
      CT(3)=-POLES(2)
      END
## } else {
      SUBROUTINE %(proc_prefix)sONIA_IR_POLES(P_PHYS,POLES)
C     A loop-induced process: the one-loop amplitude is its lowest order,
C     UV and IR finite, so no poles are predicted (MadLoop's computed ones
C     vanish within the accuracy)
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), POLES(2)
      POLES(1)=0D0
      POLES(2)=0D0
      END
## }
## } else {
## if(OniaPwave){
      SUBROUTINE %(proc_prefix)sONIA_IR_POLES(P_USER,POLES)
## } else {
      SUBROUTINE %(proc_prefix)sONIA_IR_POLES(P_PHYS,POLES)
## }
C     The IR poles of the renormalised virtual predicted by the universal
C     structure of the one-loop amplitudes (Catani, Dittmaier, Trocsanyi,
C     hep-ph/0011222; arXiv:2402.19221 eqs. (216)-(217) for S waves): a
C     colour-singlet bound state is a colourless particle, a colour octet a
C     massive adjoint particle of mass m1+m2, with the colour charge T_Q +
C     T_Qbar of its constituents. POLES(1) and POLES(2) are the
C     coefficients of 1/eps and 1/eps^2 in the normalisation of ANS(2:3) of
C     SLOOPMATRIX (alpha_s/(2 pi) (4 pi)^eps/Gamma(1-eps) at the scale MU_R).
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS, NBORNAMPS, NINCOMING
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      PARAMETER (NBORNAMPS=%(nbornamps)d, NINCOMING=%(nincoming)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), POLES(2)
## if(OniaPwave){
      %(real_dp_format)s P_USER(0:3,NEXTERNAL_PHYS)
## }
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'onia_loop_links.inc'
      INCLUDE 'coupl.inc'
      %(complex_dp_format)s BPROJ(NBORNAMPS,ONIA_NOTHERS,ONIA_NJZT)
      %(real_dp_format)s FACT
      COMMON/%(proc_prefix)sONIA_PROJECTED/BPROJ,FACT
      %(complex_dp_format)s WEFF(NBORNAMPS,%(ncomb)d)
      %(real_dp_format)s BORN2
      COMMON/%(proc_prefix)sONIA_EFFECTIVE/WEFF,BORN2
      %(real_dp_format)s P(0:3,NEXTERNAL), CMASS(NEXTERNAL)
      %(real_dp_format)s PMASS(NEXTERNAL_PHYS), PJ(0:3), PK(0:3)
      %(real_dp_format)s LINKED, PJK, SJK, V, MU2, AO2PI, PI
      %(complex_dp_format)s JFLOW(ONIA_NFLOW,ONIA_NOTHERS,ONIA_NJZT)
      %(complex_dp_format)s %(proc_prefix)sONIA_SANDWICH
      INTEGER L, I, J, O, T, JL, KL
## if(OniaPwave){
      %(real_dp_format)s PSPOLE, PSIPI, PSDD
## }
      PI=4D0*DATAN(1D0)
      MU2=MU_R**2
      AO2PI=G**2/(8D0*PI**2)
## if(OniaPwave){
C     a P-wave bound state almost at rest put exactly at rest, as in
C     SLOOPMATRIX
      CALL %(proc_prefix)sONIA_PW_NEAR_REST(P_USER,P_PHYS)
## }
      CALL %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
      CALL %(proc_prefix)sONIA_PREPARE(P)
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
      PMASS(1:NEXTERNAL_PHYS)=0D0
      DO I=1,NEXTERNAL
        PMASS(ONIA_MAPPING(I))=PMASS(ONIA_MAPPING(I))+CMASS(I)
      ENDDO
      POLES(1)=0D0
      POLES(2)=0D0
C     the colour flows of the projected Born amplitudes
      DO O=1,ONIA_NOTHERS
        DO T=1,ONIA_NJZT
          CALL %(proc_prefix)sONIA_BORN_FLOWS(BPROJ(1,O,T),JFLOW(1,O,T))
        ENDDO
      ENDDO
C     the colour-linked Borns <T_j.T_k>, j != k
      DO L=1,ONIA_NLINKS
        LINKED=0D0
        DO O=1,ONIA_NOTHERS
          DO T=1,ONIA_NJZT
            LINKED=LINKED+DBLE(%(proc_prefix)sONIA_SANDWICH(ONIA_NFLOW,
     &       JFLOW(1,O,T),ONIA_NFLOW,JFLOW(1,O,T),ONIA_NFLOW,
     &       ONIA_FCL_RE(1,1,L),ONIA_FCL_IM(1,1,L)))
          ENDDO
        ENDDO
        LINKED=LINKED*FACT/DBLE(ONIA_IDEN)
        JL=ONIA_LINK_J(L)
        KL=ONIA_LINK_K(L)
C       all momenta outgoing
        PJ(0:3)=P_PHYS(0:3,JL)
        PK(0:3)=P_PHYS(0:3,KL)
        IF (JL.LE.NINCOMING) PJ(0:3)=-PJ(0:3)
        IF (KL.LE.NINCOMING) PK(0:3)=-PK(0:3)
        PJK=PJ(0)*PK(0)-PJ(1)*PK(1)-PJ(2)*PK(2)-PJ(3)*PK(3)
        SJK=ABS(2D0*PJK)
        IF (PMASS(JL).EQ.0D0.AND.PMASS(KL).EQ.0D0) THEN
          POLES(2)=POLES(2)+LINKED
          POLES(1)=POLES(1)+LINKED*LOG(MU2/SJK)
        ELSEIF (PMASS(JL).EQ.0D0.OR.PMASS(KL).EQ.0D0) THEN
          POLES(2)=POLES(2)+LINKED/2D0
          POLES(1)=POLES(1)+LINKED/2D0*(LOG(MU2/SJK)
     &     +LOG(MAX(PMASS(JL),PMASS(KL))**2/SJK))
        ELSE
          V=SQRT(1D0-(PMASS(JL)*PMASS(KL)/PJK)**2)
          POLES(1)=POLES(1)+LINKED/(2D0*V)*LOG((1D0-V)/(1D0+V))
        ENDIF
      ENDDO
C     the Gamma_j: gamma_g, gamma_q (massless), C_F (massive quark), C_A
C     (colour-octet bound state)
      DO J=1,NEXTERNAL_PHYS
        POLES(1)=POLES(1)-ONIA_LEG_GAMMA(J)*BORN2
      ENDDO
## if(OniaPwave){
C     the P -> S transitions of the soft current of the P-wave state
      CALL %(proc_prefix)sONIA_PW_SOFT_POLE(P_PHYS,PMASS,CMASS,PSPOLE,PSIPI,
     & PSDD)
      POLES(1)=POLES(1)+PSPOLE
## }
      POLES(1)=AO2PI*POLES(1)
      POLES(2)=AO2PI*POLES(2)
      END
## if(OniaPwave){

      SUBROUTINE %(proc_prefix)sONIA_PW_NRQCD_POLE(P_USER,PIPI,PDD)
C     The parts of the single pole of the virtual (POLES(1) of
C     ONIA_IR_POLES, in its units: alpha_s/(2 pi) included) that the real
C     emission does not cancel and the MS-bar NRQCD counterterm removes
C     (ONIA_NRQCD_CT), at the physical momenta P_USER: PIPI the i pi part
C     of the P -> S terms (CIPI of ONIA_PW_SOFT_POLE; zero for massless
C     legs k, an incoming k, a decaying P-wave state, and for real
C     couplings without widths after the J_z and helicity sums; its
C     naive-T-odd part also for 2 -> 2 processes) and
C     PDD the dipole-dipole exchange of two P-wave states, its i pi part
C     included (He, Kniehl, Wang, arXiv:1809.07993; zero for one)
      IMPLICIT NONE
      INTEGER NEXTERNAL, NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL=%(nexternal)d, NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_USER(0:3,NEXTERNAL_PHYS), PIPI, PDD
      INCLUDE 'onia_loop_data.inc'
      INCLUDE 'coupl.inc'
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), P(0:3,NEXTERNAL)
      %(real_dp_format)s CMASS(NEXTERNAL), PMASS(NEXTERNAL_PHYS)
      %(real_dp_format)s CONTR, CIPI, CDD, AO2PI, PI
      INTEGER I
      PI=4D0*DATAN(1D0)
      AO2PI=G**2/(8D0*PI**2)
C     as in ONIA_IR_POLES: a P-wave state almost at rest put exactly at rest
      CALL %(proc_prefix)sONIA_PW_NEAR_REST(P_USER,P_PHYS)
      CALL %(proc_prefix)sONIA_CONSTITUENT_MOMENTA(P_PHYS,P)
      CALL %(proc_prefix)sONIA_PREPARE(P)
      CALL %(proc_prefix)sONIA_MASSES(CMASS)
      PMASS(1:NEXTERNAL_PHYS)=0D0
      DO I=1,NEXTERNAL
        PMASS(ONIA_MAPPING(I))=PMASS(ONIA_MAPPING(I))+CMASS(I)
      ENDDO
      CALL %(proc_prefix)sONIA_PW_SOFT_POLE(P_PHYS,PMASS,CMASS,CONTR,CIPI,CDD)
      PIPI=AO2PI*CIPI
      PDD=AO2PI*CDD
      END

      SUBROUTINE %(proc_prefix)sONIA_PW_IPI_POLE(P_PHYS,POLE)
C     The i pi part POLE of the P -> S terms in the single pole of the
C     virtual, in the units of POLES(1) of ONIA_IR_POLES (which includes
C     it), at the physical momenta P_PHYS: a P-wave state produced with a
C     massive coloured leg k (the Coulomb phase of their massive soft
C     function), proportional to Im Z: naive-T-odd (vector-axial
C     couplings such as the Z, four independent momenta at least; a
C     single J_z or helicity) or P-even from a width.
C     The real emission (real integrated soft counterterms) does not
C     cancel it; its MS-bar NRQCD counterterm is
C       -POLE [1/eps + ln(mu_R^2/mu_L^2)]
C     (part of ONIA_NRQCD_CT). For comparison with the T_C of the FKS
C     layer (onia_coulomb_pole, branch onia_fks), which computes the
C     term itself from the Born and does not call this routine.
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), POLE, PDD
      CALL %(proc_prefix)sONIA_PW_NRQCD_POLE(P_PHYS,POLE,PDD)
      END

      SUBROUTINE %(proc_prefix)sONIA_NRQCD_CT(P_PHYS,MU_L,CT)
C     P-wave bound states, a virtual: the MS-bar NRQCD counterterm of the
C     poles of the virtual that the real emission does not cancel, for the
C     physical momenta P_PHYS and the NRQCD scale MU_L, in the units of
C     ANS(1:2) of SLOOPMATRIX at the scale MU_R (alpha_s/(2 pi)
C     (4 pi)^eps/Gamma(1-eps)): CT(1) the finite part, CT(2) the
C     coefficient of 1/eps,
C       CT = -(PIPI + PDD) [1/eps + ln(mu_R^2/mu_L^2)],
C     PIPI the i pi part of the P -> S terms
C     (ONIA_PW_IPI_POLE) and PDD the dipole-dipole exchange of two
C     P-wave states (the eight-quark operators of He, Kniehl, Wang,
C     arXiv:1809.07993; research/two_pwave/README.md sect. 5), both from
C     ONIA_PW_NRQCD_POLE. The virtual V of SLOOPMATRIX is the plain QCD one:
C     V + CT has neither pole. It is not added to ANS.
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), MU_L, CT(2)
      INCLUDE 'coupl.inc'
      %(real_dp_format)s PIPI, PDD
      CALL %(proc_prefix)sONIA_PW_NRQCD_POLE(P_PHYS,PIPI,PDD)
      CT(2)=-(PIPI+PDD)
      CT(1)=CT(2)*LOG(MU_R**2/MU_L**2)
      END
## }
## }
## if(OniaNRQCD){

C ----------------------------------------------------------------------
## if(LoopInduced){
C  Two P-wave bound states: the loop matrix element with the MS-bar NRQCD
C  counterterm of its infrared pole (ONIA_NRQCD_CT) added
## } else {
C  P-wave bound states: the virtual with the MS-bar NRQCD counterterm
C  (ONIA_NRQCD_CT) of its poles that the real emission does not cancel
C  added (the i pi part of the P -> S terms; the dipole-dipole exchange)
## }
C ----------------------------------------------------------------------

      SUBROUTINE %(proc_prefix)sSLOOPMATRIX_NRQCD(P_PHYS,MU_L,ANS)
C     SLOOPMATRIX(P_PHYS,ANS) with the NRQCD counterterm at the NRQCD scale
## if(LoopInduced){
C     MU_L added (ONIA_ADD_NRQCD_CT): the loop-induced |M|^2 without its
C     infrared pole (the dipole-dipole exchange and the P -> S terms), in
C     the MS-bar scheme of NRQCD at MU_L, whatever OniaNRQCDCounterterm
## } else {
C     MU_L added (ONIA_ADD_NRQCD_CT): the virtual without the poles that
C     the real emission does not cancel (the i pi part of the P -> S
C     terms; with two P-wave states the dipole-dipole exchange), in
C     the MS-bar scheme of NRQCD at MU_L, whatever OniaNRQCDCounterterm
## }
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), MU_L, ANS(0:3,0:*)
      LOGICAL %(proc_prefix)sONIA_NRQCD_CT_SUSPENDED, SUSPENDED
      SUSPENDED=%(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(.TRUE.,.TRUE.)
      CALL %(proc_prefix)sSLOOPMATRIX(P_PHYS,ANS)
      SUSPENDED=%(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(.TRUE.,.FALSE.)
      CALL %(proc_prefix)sONIA_ADD_NRQCD_CT(P_PHYS,MU_L,ANS)
      END

      SUBROUTINE %(proc_prefix)sSLOOPMATRIX_THRES_NRQCD(P_PHYS,MU_L,ANS,PREC_ASKED,
     & PREC_FOUND,RET_CODE)
C     SLOOPMATRIX_THRES with the NRQCD counterterm at the NRQCD scale MU_L
C     added (ONIA_ADD_NRQCD_CT), whatever OniaNRQCDCounterterm; PREC_FOUND
C     and RET_CODE are those of the loop matrix element
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), MU_L, ANS(0:3,0:*)
      %(real_dp_format)s PREC_ASKED, PREC_FOUND(0:*)
      INTEGER RET_CODE
      LOGICAL %(proc_prefix)sONIA_NRQCD_CT_SUSPENDED, SUSPENDED
      SUSPENDED=%(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(.TRUE.,.TRUE.)
      CALL %(proc_prefix)sSLOOPMATRIX_THRES(P_PHYS,ANS,PREC_ASKED,PREC_FOUND,RET_CODE)
      SUSPENDED=%(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(.TRUE.,.FALSE.)
      CALL %(proc_prefix)sONIA_ADD_NRQCD_CT(P_PHYS,MU_L,ANS)
      END

      SUBROUTINE %(proc_prefix)sONIA_ADD_NRQCD_CT(P_PHYS,MU_L,ANS)
C     Adds the NRQCD counterterm CT of ONIA_NRQCD_CT at the NRQCD scale
C     MU_L to the result ANS of SLOOPMATRIX at the same point P_PHYS (the
C     last evaluation): ANS(1:3,0), the finite part and the coefficients
C     of 1/eps and 1/eps^2 summed over the squared split orders, and with
C     a single squared split order ANS(1:3,1) too.
## if(LoopInduced){
C     A loop-induced process: CT(1:3), and ANS + CT = |a0 - a1 L|^2.
## } else {
C     The virtual: CT(1:2) (no 1/eps^2), and ANS + CT has neither the
C     i pi P -> S pole nor the dipole-dipole one.
## }
      IMPLICIT NONE
      INTEGER NEXTERNAL_PHYS
      PARAMETER (NEXTERNAL_PHYS=%(onia_nexternal_phys)d)
      %(real_dp_format)s P_PHYS(0:3,NEXTERNAL_PHYS), MU_L, ANS(0:3,0:*)
      INCLUDE 'nsquaredSO.inc'
## if(LoopInduced){
      %(real_dp_format)s CT(3)
      CALL %(proc_prefix)sONIA_NRQCD_CT(P_PHYS,MU_L,CT)
## } else {
      %(real_dp_format)s CT(3)
      CT(3)=0D0
      CALL %(proc_prefix)sONIA_NRQCD_CT(P_PHYS,MU_L,CT(1:2))
## }
      ANS(1:3,0)=ANS(1:3,0)+CT(1:3)
      IF (NSQUAREDSO.EQ.1) ANS(1:3,1)=ANS(1:3,1)+CT(1:3)
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_NRQCD_CT_SUSPENDED(SET,VALUE)
C     Whether SLOOPMATRIX leaves out the counterterm of
C     OniaNRQCDCounterterm (during SLOOPMATRIX_NRQCD and
C     SLOOPMATRIX_THRES_NRQCD); with SET, set to VALUE first
      IMPLICIT NONE
      LOGICAL SET, VALUE, SUSPENDED
      DATA SUSPENDED/.FALSE./
      SAVE SUSPENDED
      IF (SET) SUSPENDED=VALUE
      %(proc_prefix)sONIA_NRQCD_CT_SUSPENDED=SUSPENDED
      END

      LOGICAL FUNCTION %(proc_prefix)sONIA_NRQCD_CT_INCLUDED()
## if(LoopInduced){
C     Whether SLOOPMATRIX adds the NRQCD counterterm of the infrared pole
C     (OniaNRQCDCounterterm of MadLoopParams.dat)
## } else {
C     Whether SLOOPMATRIX adds the NRQCD counterterm of ONIA_NRQCD_CT
C     (OniaNRQCDCounterterm of MadLoopParams.dat)
## }
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      %(proc_prefix)sONIA_NRQCD_CT_INCLUDED=OniaNRQCDCounterterm
      END

      %(real_dp_format)s FUNCTION %(proc_prefix)sONIA_NRQCD_SCALE()
C     The NRQCD scale mu_L of OniaNRQCDScale (MadLoopParams.dat): in GeV if
C     positive, -OniaNRQCDScale times MU_R if negative
      IMPLICIT NONE
      INCLUDE 'MadLoopParams.inc'
      INCLUDE 'coupl.inc'
      IF (OniaNRQCDScale.GT.0D0) THEN
        %(proc_prefix)sONIA_NRQCD_SCALE=OniaNRQCDScale
      ELSE
        %(proc_prefix)sONIA_NRQCD_SCALE=-OniaNRQCDScale*MU_R
      ENDIF
      END
## }
