C ----------------------------------------------------------------------
C Spin-density matrix of the Born, for the legs POS_B
C (density_info.inc), summed over the helicities of every other leg
C (docs/nlo_density_matrix_plan.md). Appended to born.f with --density.
C Element (C1,C2) of a combination pair is
C     sum_rest sum_ij S_ij J_i(C1,rest) conj(J_j(C2,rest)) / IDEN
C with S the Born colour matrix or that of a colour link (b_sf_NNN.f,
C B_SF_NNN_PAIR), J the Born JAMPs of the helicity configuration. The
C elements C1 <= C2 are packed row by row: (1,1),(1,2),...,(1,N),
C (2,2),..., as GET_DENSITY at LO.
C With the projector W on (DENS_W_ON), SBORN_SPLITORDERS (SBORN_W) and
C the colour-linked Borns (SB_SF_NNN_W) return Tr(W rho) instead of the
C helicity sum, and the spin-correlated Born the projected one.
C ----------------------------------------------------------------------

      SUBROUTINE BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
C The Born helicity configurations (rows of the NHEL table) grouped by
C the helicities of the legs that do not carry the density matrix (the
C "rest"): HELIDX(C,R) is the configuration with the rest R and the
C density legs in their combination C; REPHEL(R) = HELIDX(1,R). Built
C on the first call.
      IMPLICIT NONE
      include "nexternal.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB)
      INTEGER I,IHEL,JHEL,C,K
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
      INTEGER NH(NEXTERNAL-1)
      LOGICAL ISFIRST, SAME
      INTEGER HELIDX_S(N_COMB_B,NCOMB), NREST_S, REPHEL_S(NCOMB)
      LOGICAL DONE
      SAVE HELIDX_S, NREST_S, REPHEL_S, DONE
      DATA DONE /.FALSE./
      IF (DONE) THEN
        NREST=NREST_S
        HELIDX(:,1:NREST)=HELIDX_S(:,1:NREST)
        REPHEL(1:NREST)=REPHEL_S(1:NREST)
        RETURN
      ENDIF
      NREST=0
      DO IHEL=1,NCOMB
        ISFIRST=.TRUE.
        DO K=1,N_CHANGING_B
          IF (NHEL(POS_B(K),IHEL).NE.ALLOW_HEL_B(K)) ISFIRST=.FALSE.
        ENDDO
        IF (.NOT.ISFIRST) CYCLE
        NREST=NREST+1
        REPHEL(NREST)=IHEL
        DO C=1,N_COMB_B
          NH(:)=NHEL(:,IHEL)
          DO K=1,N_CHANGING_B
            NH(POS_B(K))=ALLOW_HEL_B((C-1)*N_CHANGING_B+K)
          ENDDO
          HELIDX(C,NREST)=0
          DO JHEL=1,NCOMB
            SAME=.TRUE.
            DO I=1,NEXTERNAL-1
              IF (NHEL(I,JHEL).NE.NH(I)) SAME=.FALSE.
            ENDDO
            IF (SAME) HELIDX(C,NREST)=JHEL
          ENDDO
          IF (HELIDX(C,NREST).EQ.0) THEN
            WRITE(*,*) 'ERROR: Born helicity not found:', NH
            STOP 1
          ENDIF
        ENDDO
      ENDDO
      NREST_S=NREST
      HELIDX_S(:,1:NREST)=HELIDX(:,1:NREST)
      REPHEL_S(1:NREST)=REPHEL(1:NREST)
      DONE=.TRUE.
      END


      SUBROUTINE BORN_DENS_FLIP(GLU_IJ, NREST, REPHEL, RFLIP, H0)
C The rest R' of the rest R with the helicity of leg GLU_IJ (the FKS
C mother, a gluon) flipped: RFLIP(R) = R', or 0 if the helicity of
C GLU_IJ in R is not H0 = NHEL(GLU_IJ,1), the one BORN starts from (the
C spin-correlated Born pairs the H0 and -H0 JAMPs). Built on the first
C call for each GLU_IJ (REPHEL is that of BORN_DENS_TABLES).
      IMPLICIT NONE
      include "nexternal.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER GLU_IJ, NREST, REPHEL(NCOMB), RFLIP(NCOMB), H0
      INTEGER I,R,R2
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
      LOGICAL SAME
      INTEGER RFLIP_S(NCOMB,NEXTERNAL-1)
      LOGICAL DONE(NEXTERNAL-1), FIRSTTIME
      SAVE RFLIP_S, DONE, FIRSTTIME
      DATA FIRSTTIME /.TRUE./
      IF (FIRSTTIME) THEN
        DONE(:)=.FALSE.
        FIRSTTIME=.FALSE.
      ENDIF
      H0=NHEL(GLU_IJ,1)
      IF (DONE(GLU_IJ)) THEN
        RFLIP(1:NREST)=RFLIP_S(1:NREST,GLU_IJ)
        RETURN
      ENDIF
      DO R=1,NREST
        RFLIP(R)=0
        IF (NHEL(GLU_IJ,REPHEL(R)).NE.H0) CYCLE
        DO R2=1,NREST
          SAME=NHEL(GLU_IJ,REPHEL(R2)).EQ.-H0
          DO I=1,NEXTERNAL-1
            IF (I.NE.GLU_IJ.AND.NHEL(I,REPHEL(R2)).NE.NHEL(I,REPHEL(R))) SAME=.FALSE.
          ENDDO
          IF (SAME) RFLIP(R)=R2
        ENDDO
        IF (RFLIP(R).EQ.0) THEN
          WRITE(*,*) 'ERROR: flipped FKS-gluon helicity not found'
          STOP 1
        ENDIF
      ENDDO
      RFLIP_S(1:NREST,GLU_IJ)=RFLIP(1:NREST)
      DONE(GLU_IJ)=.TRUE.
      END


      SUBROUTINE BORN_DENS_AMP(P,NHEL,FLAV_IDX,AMP)
C The Born amplitudes of one helicity configuration NHEL, for the
C physical flavour row FLAV_IDX (the HELAS calls of BORN).
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NWAVEFUNCS
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d)
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      include "nexternal.inc"
      include "coupl.inc"
      REAL*8 P(0:3,NEXTERNAL-1)
      INTEGER NHEL(NEXTERNAL-1), FLAV_IDX
      COMPLEX*16 AMP(NGRAPHS)
      INTEGER IC(NEXTERNAL-1),nmo
      parameter (nmo=nexternal-1)
      data ic /nmo*1/
      INTEGER FLAVOR(NEXTERNAL-1)
      type(aloha) W(NWAVEFUNCS)
%(flavor_mask_decl)s
      FLAVOR(:) = 1
      AMP(:) = (0d0,0d0)
%(flavor_mask_setup)s
%(helas_calls)s
      END


      SUBROUTINE BORN_DENS_JAMP(AMP,JAMP)
C The Born JAMPs of the amplitudes AMP (the colour flows of BORN)
      IMPLICIT NONE
      INTEGER NAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      COMPLEX*16 AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
      JAMP(:,:) = (0d0,0d0)
%(jamp_lines)s
      END


      SUBROUTINE BORN_DENS_PAIR(JAMPA,JAMPB,RES)
C For each squared split order
C   RES = sum_ij S_ij (JAMPA(j,M) conj(JAMPB(i,N))
C                      + JAMPA(i,M) conj(JAMPB(j,N)))/2
C with S the Born colour matrix of BORN (upper triangle, off-diagonal
C entries doubled, over DENOM): sum_ij S_ij JAMPA(i) conj(JAMPB(j)),
C the colour sum of BORN for JAMPA = JAMPB, and its spin-correlated
C interference for JAMPA, JAMPB those of the two FKS-gluon helicities.
      IMPLICIT NONE
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      COMPLEX*16 JAMPA(NCOLOR,NAMPSO), JAMPB(NCOLOR,NAMPSO)
      COMPLEX*16 RES(NSQAMPSO)
      INTEGER I,J,M,N
      INTEGER CF(NCOLOR*(NCOLOR+1)/2)
      INTEGER CF_INDEX, DENOM
      COMPLEX*16 ZTEMP
      INTEGER SQSOINDEXB
%(color_data_lines)s
      RES(:) = (0d0,0d0)
      DO M = 1, NAMPSO
        DO N = 1, NAMPSO
          ZTEMP = (0d0,0d0)
          CF_INDEX = 0
          DO I = 1, NCOLOR
            DO J = I, NCOLOR
              CF_INDEX = CF_INDEX + 1
              ZTEMP = ZTEMP + CF(CF_INDEX)*(JAMPA(J,M)*DCONJG(JAMPB(I,N))+JAMPA(I,M)*DCONJG(JAMPB(J,N)))
            ENDDO
          ENDDO
          RES(SQSOINDEXB(M,N)) = RES(SQSOINDEXB(M,N)) + ZTEMP
        ENDDO
      ENDDO
      RES(:) = RES(:)/(2d0*DENOM)
      END


      SUBROUTINE BORN_DENS_ALLAMPS(P,FLAV_IDX,AMPS)
C The Born amplitudes of every helicity configuration
      IMPLICIT NONE
      include "nexternal.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      REAL*8 P(0:3,NEXTERNAL-1)
      INTEGER FLAV_IDX
      COMPLEX*16 AMPS(NGRAPHS,NCOMB)
      INTEGER I,IHEL
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
      INTEGER NH(NEXTERNAL-1)
      DO IHEL=1,NCOMB
        NH(:)=NHEL(:,IHEL)
        CALL BORN_DENS_AMP(P,NH,FLAV_IDX,AMPS(1,IHEL))
      ENDDO
      END


      SUBROUTINE SBORN_W(P1,FLAV_IDX,AMP2,JAMP2,ANS)
C SBORN_SPLITORDERS with the projector W on (DENS_W_ON):
C   ANS(1,K) = sum_rest sum_(C1,C2) W(C2,C1) rho(C1,C2) / IDEN,
C rho the Born density of the squared split order K (W = 1 gives back
C the helicity sum), and ANS(2,K) the projected spin-correlated Born,
C sum W(C2,C1) T(C1,C2) / IDEN (T of GET_DENSITY_BORNTILDE).
C The amplitudes of every helicity are kept in SAVEAMP, so that the
C colour-linked Borns (SB_SF_NNN_W) are projected as well. AMP2 and
C JAMP2 stay those of the helicity sum: JAMP2 gives the colour-flow
C fractions of the MC counterterms (get_mbar), so that the projected
C MC counterterm is linear in W.
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8 P1(0:3,NEXTERNAL-1)
      INTEGER FLAV_IDX
      Double Precision amp2(ngraphs), jamp2(0:ncolor,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
      COMPLEX*16 JALL(NCOLOR,NAMPSO,NCOMB), RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB), RFLIP(NCOMB)
      INTEGER R,C1,C2,I,J,M,IHEL,IDEN,GLU_IJ,H0
      double complex saveamp(ngraphs,max_bhel)
      common/to_saveamp/saveamp
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
C     SAVEAMP holds every helicity of the momenta P_ALL and the flavour
C     row FLAV_ALL (reset by SBORN_SPLITORDERS with SAVEAMP)
      LOGICAL SAVEAMP_ALL
      COMMON /C_BORN_DENS_ALL/ SAVEAMP_ALL
      DOUBLE PRECISION P_ALL(0:3,NEXTERNAL-1)
      INTEGER FLAV_ALL
      SAVE P_ALL, FLAV_ALL
      LOGICAL REDO
%(den_factor_lines)s
%(ij_lines)s
      IDEN=IDEN_VALUES(NFKSPROCESS)
      REDO=.NOT.(CALCULATEDBORN.AND.SAVEAMP_ALL)
      IF (.NOT.REDO) REDO=FLAV_ALL.NE.FLAV_IDX.OR.ANY(P1.NE.P_ALL)
      IF (REDO) CALL BORN_DENS_ALLAMPS(P1,FLAV_IDX,SAVEAMP)
      SAVEAMP_ALL=.TRUE.
      P_ALL(:,:)=P1(:,:)
      FLAV_ALL=FLAV_IDX
      AMP2(:)=0d0
      JAMP2(1:NCOLOR,0:NAMPSO)=0d0
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(SAVEAMP(1,IHEL),JALL(1,1,IHEL))
        DO J=1,NGRAPHS
          AMP2(J)=AMP2(J)+DBLE(SAVEAMP(J,IHEL)*DCONJG(SAVEAMP(J,IHEL)))
        ENDDO
        DO M=1,NAMPSO
          DO J=1,NCOLOR
            JAMP2(J,M)=JAMP2(J,M)+DBLE(JALL(J,M,IHEL)*DCONJG(JALL(J,M,IHEL)))
          ENDDO
        ENDDO
      ENDDO
      ANS(:,:)=(0d0,0d0)
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      DO R=1,NREST
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            IF (DENS_W(C2,C1).EQ.(0d0,0d0)) CYCLE
            CALL BORN_DENS_PAIR(JALL(1,1,HELIDX(C1,R)),JALL(1,1,HELIDX(C2,R)),RES)
            ANS(1,1:NSQAMPSO)=ANS(1,1:NSQAMPSO)+DENS_W(C2,C1)*RES(:)
          ENDDO
        ENDDO
      ENDDO
C     only the real part: the projector is hermitian
      ANS(1,1:NSQAMPSO)=DCMPLX(DBLE(ANS(1,1:NSQAMPSO)),0d0)
C     the spin-correlated Born
      GLU_IJ=IJ_VALUES(NFKSPROCESS)
      IF (GLU_IJ.NE.0) THEN
        CALL BORN_DENS_FLIP(GLU_IJ, NREST, REPHEL, RFLIP, H0)
        DO R=1,NREST
          IF (RFLIP(R).EQ.0) CYCLE
          DO C1=1,N_COMB_B
            DO C2=1,N_COMB_B
              IF (DENS_W(C2,C1).EQ.(0d0,0d0)) CYCLE
              CALL BORN_DENS_PAIR(JALL(1,1,HELIDX(C1,RFLIP(R))),JALL(1,1,HELIDX(C2,R)),RES)
              ANS(2,1:NSQAMPSO)=ANS(2,1:NSQAMPSO)+DENS_W(C2,C1)*RES(:)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      DO I=1,NSQAMPSO
        ANS(1,I)=ANS(1,I)/DBLE(IDEN)
        ANS(2,I)=ANS(2,I)/DBLE(IDEN)
        ANS(1,0)=ANS(1,0)+ANS(1,I)
        ANS(2,0)=ANS(2,0)+ANS(2,I)
      ENDDO
      END


      SUBROUTINE GET_DENSITY_BORN(P, RHOD)
C The density matrix of the Born (RHOD(:,0)) and of the colour-linked
C Borns (RHOD(:,ILINK), ILINK numbered as in born_links.dat and
C b_sf_NNN.f), summed over the split orders, divided by IDEN.
C Tr RHOD(:,0) is SBORN, Tr RHOD(:,ILINK) is SB_SF_LINK(ILINK) (all
C split orders).
      IMPLICIT NONE
      include "nexternal.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR, NLINKS
      PARAMETER (NCOLOR=%(ncolor)d, NLINKS=%(nlinks)d)
      INTEGER NPACK
      PARAMETER (NPACK=N_COMB_B*(N_COMB_B+1)/2)
      REAL*8 P(0:3,NEXTERNAL-1)
      COMPLEX*16 RHOD(NPACK,0:NLINKS)
      COMPLEX*16 AMPS(NGRAPHS,NCOMB)
      COMPLEX*16 JALL(NCOLOR,NAMPSO,NCOMB), RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB)
      INTEGER R,C1,C2,L,SOL,IDEN,IHEL,FLAV_IDX
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      INCLUDE 'fks_info.inc'
%(den_factor_lines)s
      IDEN=IDEN_VALUES(NFKSPROCESS)
      FLAV_IDX=BORN_FLAVOR_INDEX_D(NFKSPROCESS)
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      CALL BORN_DENS_ALLAMPS(P,FLAV_IDX,AMPS)
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(AMPS(1,IHEL),JALL(1,1,IHEL))
      ENDDO
      RHOD(:,:)=(0d0,0d0)
      DO R=1,NREST
        SOL=0
        DO C1=1,N_COMB_B
          DO C2=C1,N_COMB_B
            SOL=SOL+1
            CALL BORN_DENS_PAIR(JALL(1,1,HELIDX(C1,R)),JALL(1,1,HELIDX(C2,R)),RES)
            RHOD(SOL,0)=RHOD(SOL,0)+SUM(RES)
            DO L=1,NLINKS
              CALL B_SF_LINK_PAIR(L,AMPS(1,HELIDX(C1,R)),AMPS(1,HELIDX(C2,R)),RES)
              RHOD(SOL,L)=RHOD(SOL,L)+SUM(RES)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      RHOD(:,:)=RHOD(:,:)/DBLE(IDEN)
      END


      SUBROUTINE GET_DENSITY_BORNTILDE(P, T, TP)
C The two transition densities of the spin-correlated Born, for the FKS
C mother GLU_IJ of the current FKS configuration (a gluon of helicity H0
C in the Born, -H0 flipped):
C   T(C1,C2)  = sum_rest sum_ij S_ij J_i(C1,-H0) conj(J_j(C2,H0)) / IDEN
C   TP(C1,C2) = sum_rest sum_ij S_ij J_i(C1,H0) conj(J_j(C2,-H0)) / IDEN
C summed over the split orders. The trace of T is BORNTILDE, and for a
C hermitian W, Tr(W TP) = conj(Tr(W T)). Zero if GLU_IJ = 0.
      IMPLICIT NONE
      include "nexternal.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8 P(0:3,NEXTERNAL-1)
      COMPLEX*16 T(N_COMB_B,N_COMB_B), TP(N_COMB_B,N_COMB_B)
      COMPLEX*16 AMPS(NGRAPHS,NCOMB)
      COMPLEX*16 JALL(NCOLOR,NAMPSO,NCOMB), RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB), RFLIP(NCOMB)
      INTEGER R,C1,C2,IDEN,GLU_IJ,H0,IHEL,FLAV_IDX
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      INCLUDE 'fks_info.inc'
%(den_factor_lines)s
%(ij_lines)s
      T(:,:)=(0d0,0d0)
      TP(:,:)=(0d0,0d0)
      GLU_IJ=IJ_VALUES(NFKSPROCESS)
      IF (GLU_IJ.EQ.0) RETURN
      IDEN=IDEN_VALUES(NFKSPROCESS)
      FLAV_IDX=BORN_FLAVOR_INDEX_D(NFKSPROCESS)
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      CALL BORN_DENS_FLIP(GLU_IJ, NREST, REPHEL, RFLIP, H0)
      CALL BORN_DENS_ALLAMPS(P,FLAV_IDX,AMPS)
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(AMPS(1,IHEL),JALL(1,1,IHEL))
      ENDDO
      DO R=1,NREST
        IF (RFLIP(R).EQ.0) CYCLE
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            CALL BORN_DENS_PAIR(JALL(1,1,HELIDX(C1,RFLIP(R))),JALL(1,1,HELIDX(C2,R)),RES)
            T(C1,C2)=T(C1,C2)+SUM(RES)
            CALL BORN_DENS_PAIR(JALL(1,1,HELIDX(C1,R)),JALL(1,1,HELIDX(C2,RFLIP(R))),RES)
            TP(C1,C2)=TP(C1,C2)+SUM(RES)
          ENDDO
        ENDDO
      ENDDO
      T(:,:)=T(:,:)/DBLE(IDEN)
      TP(:,:)=TP(:,:)/DBLE(IDEN)
      END


      SUBROUTINE B_SF_LINK_PAIR(ILINK,AMPA,AMPB,RES)
C The colour-linked contraction of two sets of Born amplitudes for the
C ILINK-th colour link (b_sf_NNN.f): RES = <J(AMPB)| S_link |J(AMPA)>
      IMPLICIT NONE
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER ILINK
      COMPLEX*16 AMPA(NGRAPHS), AMPB(NGRAPHS), RES(NSQAMPSO)
      RES(:)=(0d0,0d0)
%(dens_link_pair_calls)s
      END


      SUBROUTINE SB_SF_LINK(P,ILINK,ANS_SUMMED)
C The ILINK-th colour-linked Born (b_sf_NNN.f) at the momenta P, not
C multiplied by g**2: Tr(W rho_link) with the projector W on. The Born
C of this executable (SBORN_AMP, cached) is evaluated first: SBORN
C itself may come from the native Born provider.
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      include "orders.inc"
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      REAL*8 P(0:3,NEXTERNAL-1), ANS_SUMMED
      INTEGER ILINK
      DOUBLE COMPLEX RETCNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      DOUBLE COMPLEX SAVEAMP(NGRAPHS,MAX_BHEL)
      DOUBLE PRECISION AMP2(NGRAPHS), JAMP2(0:NCOLOR), BORN
      DOUBLE PRECISION RETSPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX ANSCNT(2,NSPLITORDERS)
      CALL SBORN_AMP(P,AMP2,JAMP2,RETSPLIT,RETCNT,BORN,ANSCNT,SAVEAMP)
      ANS_SUMMED=0d0
%(dens_sb_sf_link_calls)s
      END


      SUBROUTINE DENSITY_W_INIT()
C Reads, once, the projector W from the file density_w.dat if it exists
C (as written by 'launch' for the limit test of each element of the
C density matrix): one line 'C1 C2 Re Im' per non-zero element W(C1,C2).
C Without the file the projector stays off.
      IMPLICIT NONE
      include "density_info.inc"
      LOGICAL DONE
      DATA DONE /.FALSE./
      SAVE DONE
      INTEGER C1, C2
      DOUBLE PRECISION WR, WI
      IF (DONE) RETURN
      DONE=.TRUE.
      OPEN(UNIT=81,FILE='density_w.dat',STATUS='OLD',ERR=20)
      DENS_W(:,:)=(0d0,0d0)
 10   READ(81,*,END=15,ERR=15) C1, C2, WR, WI
      DENS_W(C1,C2)=DCMPLX(WR,WI)
      GOTO 10
 15   CLOSE(81)
      DENS_W_ON=.TRUE.
      DENS_W_BASE(:,:)=DENS_W(:,:)
      WRITE(*,*) 'Density matrix: projector W read from density_w.dat'
 20   RETURN
      END


      SUBROUTINE GET_DENSITY_BORN_NLINKS(N)
C The number of colour links: the last index of RHOD (GET_DENSITY_BORN)
      IMPLICIT NONE
      INTEGER N
      N=%(nlinks)d
      END


      BLOCK DATA DENSITY_PROJ_DATA
C The projector W is off by default: every routine returns the sum over
C the helicities of the density legs, as without --density.
      IMPLICIT NONE
      include "density_info.inc"
      LOGICAL SAVEAMP_ALL
      COMMON /C_BORN_DENS_ALL/ SAVEAMP_ALL
      DATA DENS_W_ON /.FALSE./
      DATA SAVEAMP_ALL /.FALSE./
      END
