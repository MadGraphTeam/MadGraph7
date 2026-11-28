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
      USERHEL=HEL
      CALL %(proc_prefix)sSMATRIX(P,FLAV_IDX,ANS)
      USERHEL=-1

      END

      SUBROUTINE %(proc_prefix)sSMATRIX(P, FLAV_IDX, ANS)
C
%(info_lines)s
C
C MadGraph7 StandAlone Version, bound-state (onium) matrix element
C
C Returns amplitude squared summed/avg over colors
c and helicities
c for the point in phase space P(0:3,NEXTERNAL).
C A bound state is one external particle of P: its constituents are
C only built, and projected, inside MATRIX.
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
      INTEGER IHEL,IDEN, I, J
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
      INTEGER NTRY(NFLAV)
      LOGICAL GOODHEL(NCOMB,NFLAV)
      DATA NTRY/NNTRY_FLAV*0/
      DATA GOODHEL/NGOODHEL_FLAV*.FALSE./

C
C GLOBAL VARIABLES
C
      INTEGER USERHEL
      COMMON/%(proc_prefix)sHELUSERCHOICE/USERHEL
      DATA USERHEL/-1/
      LOGICAL HELRESET
      common/%(proc_prefix)shelreset/HELRESET
      data HELRESET/.true./

%(helicity_lines)s
%(den_factor_line)s

      INTEGER POLARIZATIONS(0:NEXTERNAL,0:5)
      COMMON/%(proc_prefix)sBORN_BEAM_POL/POLARIZATIONS
      DATA ((POLARIZATIONS(I,J),I=0,NEXTERNAL),J=0,5)/NPOLENTRIES*-1/
C
C BOUND STATES: projectors and JAMPs are cached over the helicity loop
C of one phase-space point
C
      INCLUDE 'onia.inc'
      LOGICAL IS_PROJ_COMPUTED(NONIA,-1:1,-1:1)
      COMMON/%(proc_prefix)sIS_PROJ_COMPUTED/IS_PROJ_COMPUTED
      LOGICAL IS_JAMP_COMPUTED(4**NONIA,3**(NEXTERNAL-NONIA),-(3**(NPWAVE)-1)/2:(3**(NPWAVE)-1)/2)
      COMMON/%(proc_prefix)sIS_JAMP_COMPUTED/IS_JAMP_COMPUTED
C
C     FUNCTIONS
C
      LOGICAL %(proc_prefix)sIS_BORN_HEL_SELECTED
      INTEGER %(proc_prefix)sBROKEN_SYM
c----------
c   Check if helreset mode is on
c---------
      IF (HELRESET) THEN
        DO I=1,NFLAV
          NTRY(I) = 0
        ENDDO
        DO I=1,NCOMB
          DO J=1,NFLAV
            GOODHEL(I,J) = .FALSE.
          ENDDO
        ENDDO
        HELRESET = .FALSE.
      ENDIF

C ----------
C BEGIN CODE
C ----------
      IF (FLAV_IDX.LT.1 .OR. FLAV_IDX.GT.NFLAV) THEN
        ANS = 0D0
        RETURN
      ENDIF
      IS_PROJ_COMPUTED = .FALSE.
      IS_JAMP_COMPUTED = .FALSE.
      CALL %(proc_prefix)sGET_FLAVOR(FLAV_IDX, FLAVOR)
      IF(USERHEL.EQ.-1) NTRY(FLAV_IDX)=NTRY(FLAV_IDX)+1
      DO IHEL=1,NEXTERNAL
         JC(IHEL) = +1
      ENDDO
C     When spin-2 particles are involved, the Helicity filtering is dangerous for the 2->1 topology.
C     For this reason, we simply remove the filtering when there is only three external particles.
      IF (NEXTERNAL.LE.3) THEN
        DO IHEL=1,NCOMB
          DO J=1,NFLAV
            GOODHEL(IHEL,J)=.TRUE.
          ENDDO
        ENDDO
      ENDIF
      ANS = 0D0
      DO IHEL=1,NCOMB
        IF (USERHEL.EQ.-1.OR.USERHEL.EQ.IHEL) THEN
          IF (GOODHEL(IHEL,FLAV_IDX) .OR. NTRY(FLAV_IDX) .LT. 20.OR.USERHEL.NE.-1) THEN
            IF(NTRY(FLAV_IDX).GE.2.AND.POLARIZATIONS(0,0).ne.-1.and.(.not.%(proc_prefix)sIS_BORN_HEL_SELECTED(IHEL))) THEN
              CYCLE
            ENDIF
            T=%(proc_prefix)sMATRIX(P ,NHEL(1,IHEL),JC(1),FLAV_IDX)
            IF(POLARIZATIONS(0,0).eq.-1.or.%(proc_prefix)sIS_BORN_HEL_SELECTED(IHEL)) THEN
              ANS=ANS+T
            ENDIF
            IF (T .NE. 0D0 .AND. .NOT. GOODHEL(IHEL,FLAV_IDX)) THEN
              GOODHEL(IHEL,FLAV_IDX)=.TRUE.
            ENDIF
          ENDIF
        ENDIF
      ENDDO
      ANS=ANS/DBLE(IDEN)*%(proc_prefix)sBROKEN_SYM(FLAVOR)
      IF(USERHEL.NE.-1) THEN
        ANS=ANS*HELAVGFACTOR
      ELSE
        DO J=1,NINITIAL
          IF (POLARIZATIONS(J,0).ne.-1) THEN
            ANS=ANS*BEAMS_HELAVGFACTOR(J)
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
      INTEGER I, J, K, H, HRUN
      INTEGER QQ, Q1, Q2
      REAL*8 FRAC
      COMPLEX*16 ZTEMP, JAMP_CMPLX(NCOLOR)
      INTEGER CF_INDEX
      double precision bwcutoff
      INTEGER FLAVOR(NEXTERNAL)
%(flavor_mask_decl)s
      TYPE(DUAL) AMP(NGRAPHS), JAMP(NCOLOR)
      type(aloha) W(NWAVEFUNCS)
      REAL*8 COLSUM
      COMPLEX*16 DUM0,DUM1
      DATA DUM0, DUM1/(0d0, 0d0), (1d0, 0d0)/
C
C MADSONS (DUAL)VARIABLES
C
      INCLUDE 'onia.inc'
      LOGICAL RESH_FAILED
      COMMON/TO_RESH_FAILED/RESH_FAILED
      INCLUDE 'ldme.inc'
      REAL*8 NORM, LDME, NPOL
      TYPE(DUAL) P_ONIA(0:3,NEXTERNAL+NONIA)
      REAL*8 P_RESH(0:3,NEXTERNAL),PMASS_RESH(NEXTERNAL)
      COMMON/%(proc_prefix)sONIA_RESH/P_RESH
      type(aloha) EPS_L, FQ, FQB
      TYPE(DUAL) PQQ(0:3)
      TYPE(DUAL) PROJ(4**NONIA,-(3**(NPWAVE)-1)/2:(3**(NPWAVE)-1)/2)
      REAL*8 CG_COEFF
      INTEGER NHEL_ONIA(NEXTERNAL+NONIA), IC_ONIA(NEXTERNAL+NONIA)
      INTEGER FLAVOR_ONIA(NEXTERNAL+NONIA)
      INTEGER HELQ1(2), HELQ2(2)
      INTEGER LZ, SZ
      INTEGER LZ_LIST(NPWAVE)
      DATA HELQ1/-1, 1/
      DATA HELQ2/-1, 1/


      LOGICAL IS_PROJ_COMPUTED(NONIA,-1:1,-1:1)
      TYPE(DUAL),SAVE::PROJ_SAVED(NONIA,-1:1,-1:1,-1:1,-1:1) 
      REAL*8 CG_SAVED(NONIA,-1:1,-1:1,-4:4)
      COMMON/%(proc_prefix)sIS_PROJ_COMPUTED/IS_PROJ_COMPUTED

      LOGICAL IS_JAMP_COMPUTED(4**NONIA,3**(NEXTERNAL-NONIA),-(3**(NPWAVE)-1)/2:(3**(NPWAVE)-1)/2)
      TYPE(DUAL),SAVE::JAMP_SAVED(NCOLOR,4**NONIA,3**(NEXTERNAL-NONIA),-(3**(NPWAVE)-1)/2:(3**(NPWAVE)-1)/2)

      COMMON/%(proc_prefix)sIS_JAMP_COMPUTED/IS_JAMP_COMPUTED

C
C GLOBAL VARIABLES
C
      REAL*8 PMASS(NEXTERNAL)
      REAL*8 PMASS_ONIA(NEXTERNAL+NONIA)
      INCLUDE 'coupl.inc'
%(global_variable)s
      INTEGER %(proc_prefix)sCF(%(ncolortriang)d)
      INTEGER %(proc_prefix)sDENOM
      common /%(proc_prefix)scolor_matrix/ %(proc_prefix)sCF,%(proc_prefix)sDENOM
C     the colour vector and LDME factor of the last call (GET_ALL_INTER)
      COMPLEX*16 LAST_JAMP(NCOLOR)
      REAL*8 LAST_LDME
      COMMON/%(proc_prefix)sONIA_LAST_JAMP/LAST_JAMP, LAST_LDME
C
C COLOR DATA
C
%(color_data_lines)s

C ----------
C BEGIN CODE
C ----------
      INCLUDE 'pmass.inc'
      INCLUDE 'pmassonia.inc'
      bwcutoff=15 ! use if $ syntax is defined in the process
%(flavor_mask_setup)s
C     Assigning momenta to the elementary particles
      PMASS_RESH = 0.D0
      DO I = 1, NEXTERNAL+NONIA
        PMASS_RESH(MAPPING(I)) = PMASS_RESH(MAPPING(I))+PMASS_ONIA(I)
      ENDDO
      CALL %(proc_prefix)sRESHUFFLE_MOMENTA(P,PMASS_RESH,P_RESH)
      IF (RESH_FAILED) THEN
        %(proc_prefix)sMATRIX = 0D0
        LAST_JAMP = (0D0,0D0)
        LAST_LDME = 0D0
        RETURN
      ENDIF
C     A bound state (almost) at rest is put exactly at rest: with a tiny
C     but non-zero momentum (e.g. the 1d-14 that genps.f gives a decaying
C     particle) the helicity spinors of its constituents depend on a
C     direction defined by rounding, and the derivative of a P wave
C     loses all precision (terms in 1/|p| cancel).
      DO I = 1, NONIA
        QQ = ONIA(I)
        IF (P_RESH(1,QQ)**2+P_RESH(2,QQ)**2+P_RESH(3,QQ)**2.LT.
     &      (1D-8*P_RESH(0,QQ))**2) THEN
          P_RESH(1:3,QQ) = 0D0
        ENDIF
      ENDDO

      DO I = 1, NEXTERNAL+NONIA
        IF (PAIRS(I).NE.0) THEN
          FRAC = PMASS_ONIA(I)/PMASS_RESH(MAPPING(I))
        ELSE
          FRAC = 1.D0
        ENDIF
        P_ONIA(:,I)%%COMP(0) = FRAC*P_RESH(:,MAPPING(I))
        NHEL_ONIA(I) = NHEL(MAPPING(I))
        IC_ONIA(I) = IC(MAPPING(I))
        FLAVOR_ONIA(I) = FLAVOR(MAPPING(I))
      ENDDO

      NORM = 1D0
      LDME = 1D0
      DO I = 1, NONIA
        QQ = ONIA(I)
        Q1 = FINDLOC(PAIRS, I, DIM=1)
        Q2 = FINDLOC(PAIRS,-I, DIM=1)
        PQQ%%COMP(0) = P_RESH(:,QQ)
        
C       Computing the projectors
        DO LZ = -L_ONIA(I), L_ONIA(I)
C         SZ = JZ - LZ with the physical condition |SZ| < S 
          SZ = NHEL(QQ)-LZ
          IF (UNCOUPLED_ONIA(I).EQ.1) THEN
C           L_z x S_z basis: the helicity codes 3*(LZ+1)+(SZ+1)-4
            IF (LZ.NE.(NHEL(QQ)+4)/3-1) CYCLE
            SZ = MODULO(NHEL(QQ)+4,3)-1
          ENDIF
          IF (ABS(SZ).GT.S_ONIA(I)) THEN
            CYCLE
          ENDIF

C         Computing the spin projector
          IF (.NOT.IS_PROJ_COMPUTED(I,LZ,SZ)) THEN
C           Inserting the dual component of momenta (only for L>0)
            IF (L_ONIA(I).EQ.1) THEN
              CALL VXXXXX(PQQ,PMASS_RESH(QQ),LZ,1-2*ONIA_IN(I),EPS_L)
              P_ONIA(:,Q1)%%COMP(2**(SUM(L_ONIA(1:I))-1)) = +EPS_L%%W(1:4)%%COMP(0)
              P_ONIA(:,Q2)%%COMP(2**(SUM(L_ONIA(1:I))-1)) = -EPS_L%%W(1:4)%%COMP(0)
            ENDIF
            DO J = 1, SIZE(HELQ1)
              DO K = 1, SIZE(HELQ2)
                NHEL_ONIA(Q1) = HELQ1(J)
                NHEL_ONIA(Q2) = HELQ2(K)
                IF (ONIA_IN(I).EQ.1) THEN
C                 incoming pair: ubar(p1) and v(p2) complete u(p1), vbar(p2)
                  CALL OXXXXX(P_ONIA(:,Q1),PMASS_ONIA(Q1),NHEL_ONIA(Q1),+1,FLAVOR_ONIA(Q1),FQ)
                  CALL IXXXXX(P_ONIA(:,Q2),PMASS_ONIA(Q2),NHEL_ONIA(Q2),-1,FLAVOR_ONIA(Q2),FQB)
                  CALL ONIA_PROJ_DUAL_IN(FQ,FQB,(/PMASS_ONIA(Q1),PMASS_ONIA(Q2)/),PQQ,PMASS_RESH(QQ),SZ,S_ONIA(I),PROJ(1,0))
                ELSE
                  CALL IXXXXX(P_ONIA(:,Q1),PMASS_ONIA(Q1),NHEL_ONIA(Q1),+1,FLAVOR_ONIA(Q1),FQ)
                  CALL OXXXXX(P_ONIA(:,Q2),PMASS_ONIA(Q2),NHEL_ONIA(Q2),-1,FLAVOR_ONIA(Q2),FQB)
                  CALL ONIA_PROJ_DUAL(FQ,FQB,(/PMASS_ONIA(Q1),PMASS_ONIA(Q2)/),PQQ,PMASS_RESH(QQ),SZ,S_ONIA(I),PROJ(1,0))
                ENDIF
c               LM::I think that the normalisation of the proj can also be moved here, this would avoid passing the masses to the projector routine.
                PROJ_SAVED(I,LZ,SZ,NHEL_ONIA(Q1),NHEL_ONIA(Q2)) = PROJ(1,0)
              ENDDO
            ENDDO        
            IS_PROJ_COMPUTED(I,LZ,SZ) = .TRUE.
          ENDIF

C         Computing the Jz projector (Clebsch-Gordan coefficient table)
          IF (UNCOUPLED_ONIA(I).EQ.1) THEN
            CG_COEFF = 1D0
          ELSE
            CALL CLEBSCH_GORDAN(L_ONIA(I),LZ,S_ONIA(I),SZ,J_ONIA(I),NHEL(QQ),CG_COEFF)
          ENDIF
          CG_SAVED(I,LZ,SZ,NHEL(QQ)) = CG_COEFF
        ENDDO

C       Computing normalisation factor from color projector
        IF (C_ONIA(I).EQ.1) THEN
          NORM = NORM/3D0
        ELSE IF (C_ONIA(I).EQ.8) THEN
          NORM = NORM*2D0
        ENDIF

C       Computing normalisation factor for LDME convention
        LDME = LDME*PMASS_RESH(QQ)/(2D0*PMASS_ONIA(Q1)*PMASS_ONIA(Q2))
        IF (ONIA_IN(I).EQ.1) THEN
C         A decaying onium: the product of LDMEs below holds its decay
C         LDME <O_H> (Block ldme_decay for a quarkonium, the Coulomb
C         <O^H>/(2J_H+1) for a leptonium); the average over the 2J+1
C         states of the Fock state is in IDEN
          NPOL = 1D0
        ELSE
          NPOL = 2D0*J_ONIA(I)+1D0
        ENDIF
        IF (C_ONIA(I).EQ.1) THEN
          LDME = LDME/6D0/NPOL
        ELSE IF (C_ONIA(I).EQ.8) THEN
          LDME = LDME/8D0/NPOL
        ENDIF
      ENDDO

C     Computing perturbative LDMEs
      %(ldme_perturbative)s
C     Computing product of LDMEs
      LDME = LDME*%(ldme_product)s

C     Computing the amplitudes
      K = 1
      J = 0
      DO I = 1, NEXTERNAL+NONIA
        IF (PAIRS(I).EQ.0) THEN
          K = K + 3**J*(NHEL_ONIA(I)+1)
          J = J+1
        ENDIF
      ENDDO
      
      JAMP_CMPLX = (0D0,0D0)
      LZ_LOOP: DO H = -(3**(NPWAVE)-1)/2, (3**(NPWAVE)-1)/2
        HRUN = H

        DO I = 1, NONIA
          IF (L_ONIA(I).EQ.1) THEN
            QQ = ONIA(I)
C           For each L>0 state, retrieving LZ encoded in H
            IF (MODULO(HRUN,3).EQ.0) THEN
              LZ_LIST(SUM(L_ONIA(1:I))) = 0
              LZ = 0
              HRUN = HRUN/3
            ELSEIF (MODULO(HRUN,3).EQ.1) THEN
              LZ_LIST(SUM(L_ONIA(1:I))) = 1
              LZ = 1
              HRUN = (HRUN - 1)/3
            ELSEIF (MODULO(HRUN,3).EQ.2) THEN
              LZ_LIST(SUM(L_ONIA(1:I))) = -1
              LZ = -1
              HRUN = (HRUN + 1)/3
            ENDIF
C           Verifying if the current H value is accepted
            SZ = NHEL(QQ) - LZ
            IF (UNCOUPLED_ONIA(I).EQ.1) THEN
              IF (LZ.NE.(NHEL(QQ)+4)/3-1) CYCLE LZ_LOOP
              SZ = MODULO(NHEL(QQ)+4,3)-1
            ENDIF
            IF (ABS(SZ).GT.S_ONIA(I)) CYCLE LZ_LOOP
          ENDIF
        ENDDO
        
        DO J = 1, 4**NONIA
          PROJ(J,H)%%COMP(0) = SQRT(NORM)
          DO I = 1, NONIA
            QQ = ONIA(I)
            Q1 = FINDLOC(PAIRS,+I, DIM=1)
            Q2 = FINDLOC(PAIRS,-I, DIM=1)
            NHEL_ONIA(Q1) = HELQ1(IBITS(J-1,2*I-2,1)+1)
            NHEL_ONIA(Q2) = HELQ2(IBITS(J-1,2*I-1,1)+1)
            IF (L_ONIA(I).EQ.1) THEN
              LZ = LZ_LIST(SUM(L_ONIA(1:I)))
C             Cross-check SZ physical condition 
              SZ = NHEL(QQ) - LZ
              IF (UNCOUPLED_ONIA(I).EQ.1) SZ = MODULO(NHEL(QQ)+4,3)-1
              IF (ABS(SZ).GT.S_ONIA(I)) CYCLE LZ_LOOP
C             Cross-check passed!
C             Inserting dual components
              PQQ%%COMP(0) = P_RESH(:,QQ)
              CALL VXXXXX(PQQ,PMASS_RESH(QQ),LZ,1-2*ONIA_IN(I),EPS_L)
              P_ONIA(:,Q1)%%COMP(2**(SUM(L_ONIA(1:I))-1)) = +EPS_L%%W(1:4)%%COMP(0)
              P_ONIA(:,Q2)%%COMP(2**(SUM(L_ONIA(1:I))-1)) = -EPS_L%%W(1:4)%%COMP(0)
            ELSE
              LZ = 0
              SZ = NHEL(QQ)
            ENDIF
            PROJ(J,H) = PROJ(J,H) * PROJ_SAVED(I,LZ,SZ,NHEL_ONIA(Q1),NHEL_ONIA(Q2)) * CG_SAVED(I,LZ,SZ,NHEL(QQ))
          ENDDO
          IF (ANY(PROJ(J,H)%%COMP(:).NE.(0D0,0D0))) THEN
            IF (.NOT.IS_JAMP_COMPUTED(J,K,H)) THEN
          
              %(helas_calls)s
  
              CALL %(proc_prefix)sGET_JAMP(AMP,JAMP)
C             Store amplitudes for reuse
              JAMP_SAVED(:,J,K,H) = JAMP
              IS_JAMP_COMPUTED(J,K,H) = .TRUE.
            ENDIF
          ENDIF
C         Adding the current helicity configuration to the total JAMP
          DO I = 1, NCOLOR
            JAMP(I) = JAMP_SAVED(I,J,K,H)*PROJ(J,H)
            JAMP_CMPLX(I) = JAMP_CMPLX(I) + JAMP(I)%%COMP(2**NPWAVE-1)
          ENDDO
        ENDDO
      ENDDO LZ_LOOP

      CALL %(proc_prefix)sGET_MATRIX(JAMP_CMPLX,COLSUM)
      %(proc_prefix)sMATRIX = COLSUM*LDME
      LAST_JAMP = JAMP_CMPLX
      LAST_LDME = LDME
%(amp2_lines)s
      END

      SUBROUTINE %(proc_prefix)sGET_JAMP(AMP,JAMP)
C
%(process_lines)s
C
C     The amplitudes of a P-wave bound state are dual numbers: the colour
C     flows are built on every component, the physical one is picked after
C     the contraction with the projectors.
      use aloha_object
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
      TYPE(DUAL) AMP(NGRAPHS), JAMP(NCOLOR)
      TYPE(DUAL) TMP_JAMP(%(nb_temp_jamp)i)

%(jamp_lines)s
      END

      SUBROUTINE %(proc_prefix)sGET_MATRIX(JAMP,MATRIX)
C
%(process_lines)s
C
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8     ZERO,MATRIX
      PARAMETER (ZERO=0D0)
C
C LOCAL VARIABLES
C
      INTEGER I,J
      COMPLEX*16 ZTEMP
      INTEGER CF_INDEX
      INTEGER %(proc_prefix)sCF(NCOLOR*(NCOLOR+1)/2)
      INTEGER %(proc_prefix)sDENOM
      common /%(proc_prefix)scolor_matrix/ %(proc_prefix)sCF,%(proc_prefix)sDENOM
      COMPLEX*16 JAMP(NCOLOR)
C
C COLOR DATA
C
      CALL %(proc_prefix)sINIT_CF()

      MATRIX = 0.D0
      CF_INDEX = 0
      DO I = 1, NCOLOR
        ZTEMP = (0.D0,0.D0)
        DO J = I, NCOLOR
          CF_INDEX = CF_INDEX + 1
          ZTEMP = ZTEMP + %(proc_prefix)sCF(CF_INDEX)*JAMP(J)
        ENDDO
        MATRIX = MATRIX+REAL(ZTEMP*DCONJG(JAMP(I)))/%(proc_prefix)sDENOM
      ENDDO
      END


      SUBROUTINE %(proc_prefix)sGET_NHEL(IDEN_STAR,NHEL_STAR)
C     The helicity table of SMATRIX (PROCESS_NHEL, set by DATA) and its
C     averaging factor IDEN, for the GET_NHEL_ENTRY of the f2py
C     dispatcher all_matrix.f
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
      IDEN_STAR = IDEN
      NHEL_STAR = NHEL
      END

      SUBROUTINE %(proc_prefix)sGET_VALUE(P, ALPHAS, NHEL, FLAVOR ,ANS)
C     f2py interface with the full FLAVOR(NEXTERNAL) array: resolved to
C     FLAV_IDX, then GET_VALUE_INTERNAL
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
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
      FLAV_IDX = %(proc_prefix)sGET_FLAVOR_INDEX(FLAVOR)
      CALL %(proc_prefix)sGET_VALUE_INTERNAL(P, ALPHAS, NHEL, FLAV_IDX, ANS)
      END

      SUBROUTINE %(proc_prefix)sGET_VALUE_IDX(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
C     f2py interface with the flavor index
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS
      INTEGER FLAV_IDX
CF2PY INTENT(OUT) :: ANS
CF2PY INTENT(IN) :: NHEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: FLAV_IDX
      CALL %(proc_prefix)sGET_VALUE_INTERNAL(P, ALPHAS, NHEL, FLAV_IDX, ANS)
      END

      SUBROUTINE %(proc_prefix)sGET_VALUE_INTERNAL(P, ALPHAS, NHEL, FLAV_IDX ,ANS)
C     |M|^2 at alpha_s ALPHAS, of the helicity configuration NHEL (0: summed)
      use model_object
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL),ANS
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS
      INTEGER FLAV_IDX
      include 'coupl.inc'
      G = 2*DSQRT(ALPHAS*3.141592653589793D0)
      CALL UPDATE_AS_PARAM()
      IF (NHEL.NE.0) THEN
        CALL %(proc_prefix)sSMATRIXHEL(P, NHEL, FLAV_IDX, ANS)
      ELSE
        CALL %(proc_prefix)sSMATRIX(P, FLAV_IDX, ANS)
      ENDIF
      END

      SUBROUTINE %(proc_prefix)sGET_DENSITY(P, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, ALPHAS, SCALE2, INTER)
C     Spin-density matrix of the legs POS, summed over the helicities of
C     the other legs, as in matrix_standalone_v4.inc. A bound state is one
C     leg, whose helicity is its J_z (outgoing: eps*, incoming: eps), so
C     the density of an onium is in its J_z. INTER(I<=J) in the order of
C     GET_ALL_INTER; Sum_I INTER(I,I) is the |M|^2 of SMATRIX, LDMEs and
C     averages included.
      use model_object
      implicit none
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAVOR(%(nexternal)d)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: SCALE2
CF2PY INTENT(OUT) :: INTER(N_COMB*(N_COMB+1)/2)
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER THISNHEL(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAVOR(NEXTERNAL)
      DOUBLE PRECISION ALPHAS, SCALE2
      DOUBLE COMPLEX INTER(*)
      INTEGER NINTER
      INTEGER NB_NHEL
      DOUBLE COMPLEX, ALLOCATABLE :: TMP_INTER(:)
      PARAMETER (NB_NHEL=%(ncomb)d)
      INTEGER    NINITIAL
      PARAMETER (NINITIAL=%(nincoming)d)
      INTEGER I,IHEL,IPART,JJ
      DOUBLE PRECISION PI
      DOUBLE PRECISION POLFACT
      INTEGER NHEL(NEXTERNAL,NB_NHEL)
      COMMON/%(proc_prefix)sPROCESS_NHEL/NHEL
      DOUBLE PRECISION BEAMPOL(2)
      COMMON/TO_BEAMPOL/BEAMPOL
      include 'coupl.inc'

      ninter = N_COMB*(N_COMB+1)/2
      allocate(TMP_INTER(NINTER))
      DO I=1, NINTER
        INTER(I) = 0
      enddo
      IF (ALPHAS.ne.0d0) then
          pi = 3.141592653589793d0
          G = 2* DSQRT(ALPHAS*pi)
          call UPDATE_AS_PARAM()
      ENDIF
C     a new phase-space point: the projectors and the amplitudes that
C     MATRIX caches over the helicities of one point are recomputed
      CALL %(proc_prefix)sONIA_NEW_POINT()
      DO IHEL =1, NB_NHEL
        THISNHEL(:) = NHEL(:, IHEL)
        DO IPART=1,N_CHANGING
            if(THISNHEL(POS(IPART)).NE.ALLOW_HEL(IPART)) GOTO 10
        ENDDO
        TMP_INTER(:) = 0
        call %(proc_prefix)sGET_ALL_INTER(P, THISNHEL, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, TMP_INTER)
        POLFACT = 1D0
        IF (NINITIAL.EQ.2) THEN
          DO JJ=1,NINITIAL
            IF (ABS(BEAMPOL(JJ)).LE.1D0) CYCLE
            IF (THISNHEL(JJ).EQ.INT(SIGN(1D0,BEAMPOL(JJ)))) THEN
              POLFACT = POLFACT*ABS(BEAMPOL(JJ))
            ELSE
              POLFACT = POLFACT*(2D0-ABS(BEAMPOL(JJ)))
            ENDIF
          ENDDO
        ENDIF
        do I = 1, NINTER
           INTER(I) = INTER(I) + POLFACT*TMP_INTER(I)
        enddo
 10   enddo
      deallocate(TMP_INTER)
      return
      end

      SUBROUTINE %(proc_prefix)sGET_ALL_INTER(P, NHEL, POS, N_CHANGING, ALLOW_HEL, N_COMB, FLAVOR, INTER)
C     The interference terms of the N_COMB helicity combinations of the
C     legs POS, at the helicities NHEL of the other legs: the colour
C     vectors come from MATRIX (projectors, reshuffling and LDMEs
C     included, the LDME factor as SQRT on each side).
      implicit none
CF2PY INTENT(IN) :: P(0:3,%(nexternal)d)
CF2PY INTENT(IN) :: NHEL(%(nexternal)d)
CF2PY INTENT(IN) :: POS(N_CHANGING)
CF2PY INTENT(IN) :: N_CHANGING
CF2PY INTENT(IN) :: ALLOW_HEL(N_CHANGING*N_COMB)
CF2PY INTENT(IN) :: N_COMB
CF2PY INTENT(IN) :: FLAVOR(%(nexternal)d)
CF2PY INTENT(OUT) :: INTER(N_COMB*(N_COMB+1)/2)
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL)
      INTEGER N_CHANGING, N_COMB
      INTEGER POS(*)
      INTEGER ALLOW_HEL(*)
      INTEGER FLAVOR(NEXTERNAL)
      DOUBLE COMPLEX INTER(*)
      INTEGER IC(NEXTERNAL)
      DOUBLE COMPLEX, ALLOCATABLE, SAVE :: JAMP(:,:)
      INTEGER, SAVE :: S_NCOMB = 0
      INTEGER I,J,SOL,N
      INTEGER FLAV_IDX
      INTEGER %(proc_prefix)sGET_FLAVOR_INDEX
      REAL*8 T, %(proc_prefix)sMATRIX
      COMPLEX*16 LAST_JAMP(NCOLOR)
      REAL*8 LAST_LDME
      COMMON/%(proc_prefix)sONIA_LAST_JAMP/LAST_JAMP, LAST_LDME

      if (allocated(jamp) .and. S_NCOMB.ne.N_COMB) then
           deallocate(jamp)
      endif
      if (.not.allocated(jamp)) then
        S_NCOMB=N_COMB
        allocate(jamp(ncolor, N_COMB))
      endif
      IC(:)=1
      FLAV_IDX = %(proc_prefix)sGET_FLAVOR_INDEX(FLAVOR)
      IF (FLAV_IDX.EQ.0) THEN
         DO I = 1, N_COMB*(N_COMB+1)/2
            INTER(I) = (0d0, 0d0)
         ENDDO
         RETURN
      ENDIF
      do I = 1, N_COMB
         do N = 1, N_CHANGING
            NHEL(POS(N)) = ALLOW_HEL((I-1)*N_CHANGING+N)
         enddo
         T = %(proc_prefix)sMATRIX(P,NHEL,IC,FLAV_IDX)
         JAMP(:,I) = LAST_JAMP(:)*SQRT(LAST_LDME)
      enddo
      SOL = 0
      DO I = 1, N_COMB
         DO J= I, N_COMB
           SOL = SOL +1
           call %(proc_prefix)sGET_INTER(JAMP(1,I), JAMP(1,J), INTER(SOL))
         ENDDO
      ENDDO
      RETURN
      END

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
      CALL %(proc_prefix)sINIT_CF()
      INTER = (0.D0,0.D0)
      CF_INDEX = 0
      DO I = 1, NCOLOR
         DO J=I, NCOLOR
          CF_INDEX = CF_INDEX +1
          INTER = INTER + %(proc_prefix)sCF(CF_INDEX) * (JAMP_1(J) * DCONJG(JAMP_2(I)) +JAMP_1(I) * DCONJG(JAMP_2(J)))
        ENDDO
      ENDDO
      INTER = INTER/ (2d0*%(proc_prefix)sDENOM*IDEN)
      END


      SUBROUTINE %(proc_prefix)sONIA_NEW_POINT()
C     Forget the projectors and amplitudes cached for the previous point
      IMPLICIT NONE
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER I
      INCLUDE 'onia.inc'
      LOGICAL IS_PROJ_COMPUTED(NONIA,-1:1,-1:1)
      COMMON/%(proc_prefix)sIS_PROJ_COMPUTED/IS_PROJ_COMPUTED
      LOGICAL IS_JAMP_COMPUTED(4**NONIA,3**(NEXTERNAL-NONIA),-(3**(NPWAVE)-1)/2:(3**(NPWAVE)-1)/2)
      COMMON/%(proc_prefix)sIS_JAMP_COMPUTED/IS_JAMP_COMPUTED
      IS_PROJ_COMPUTED = .FALSE.
      IS_JAMP_COMPUTED = .FALSE.
      END

%(color_init_routine)s

%(jamp_init_routine)s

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


%(broken_sym_function)s


%(flavor_index_function)s


%(flavor_array_function)s


      SUBROUTINE %(proc_prefix)sRESHUFFLE_MOMENTA(P,PMASS,P_RESH)
%(onia_reshuffle_body)s

      SUBROUTINE %(proc_prefix)sGET_NHEL(IDEN_STAR,NHEL_STAR)
C     The helicity table of the physical legs (one per bound state) and
C     the denominator, for F77_<prefix>GET_NHEL_ENTRY of all_matrix.f.
C     DATA-backed: SMATRIX initialises PROCESS_NHEL (helicity_lines).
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
      IDEN_STAR = IDEN
      NHEL_STAR = NHEL
      END

C     The f2py entries of matrix_standalone_v4.inc (GET_value, GET_value_idx),
C     which the f2py wrapper of every subprocess calls (all_matrix py library)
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

