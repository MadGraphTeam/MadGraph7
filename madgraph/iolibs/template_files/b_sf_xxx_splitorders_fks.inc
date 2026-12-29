      SUBROUTINE SB_SF_%(ilink)3.3d(P,ANS_SUMMED,RET_AMP_SPLIT_CNT,LOC_SAVEAMP)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (BORN_ORDERS)
C     Also the values needed for the counterterms are stored in the C_BORN_CNT common block
C
C  
%(process_lines)s
C
C  
C CONSTANTS
C 
implicit none
      include 'nexternal.inc'
      include 'born_nhel.inc'
      include 'orders.inc'
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1), ANS_SUMMED
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex loc_saveamp(%(ngraphs)d,max_bhel)
C
C VARIABLES
C
      INTEGER I,j
      REAL*8 ANS(0:NSQAMPSO)
      LOGICAL KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO)
      common /c_keep_order_cnt/ keep_order_cnt 
      integer amp_orders(nsplitorders)
      double precision tiny
      parameter (tiny = 1d-12)
      double precision max_val
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C
	  CALL SB_SF_%(ilink)3.3d_SPLITORDERS(P,ANS,LOC_SAVEAMP)
C color-linked borns are called for QCD-type emissions
      ans_summed = 0d0
      max_val = 0d0

C reset the amp_split_cnt array
ret_amp_split_cnt(1:amp_split_size,1:2,1:nsplitorders) = dcmplx(0d0,0d0)


do i = 1, nsqampso
 max_val = max(max_val, abs(ans(I)))
enddo

      do i = 1, nsqampso
        if (keep_order_cnt(qcd_pos, i)) then
         ANS_SUMMED = ans_summed + ANS(I)
         do j = 1, nsplitorders
          amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
C take into account the fact that this is for QCD
          if (j.eq.qcd_pos) amp_orders(j) = amp_orders(j) + 2
         enddo
         !amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,qcd_pos) = ans(I)
         if(abs(ans(i)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,qcd_pos) = ans(i)
        endif
      enddo

C this is to avoid fake non-zero contributions 
if (abs(ans_summed).lt.max_val*tiny) ans_summed=0d0


return
END


      SUBROUTINE SB_SF_NOCHECK_%(ilink)3.3d(P,ANS_SUMMED,RET_AMP_SPLIT_CNT,LOC_SAVEAMP)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (BORN_ORDERS)
C     Also the values needed for the counterterms are stored in the C_BORN_CNT common block
C
C  
%(process_lines)s
C
C  
C CONSTANTS
C 
implicit none
      include 'nexternal.inc'
      include 'born_nhel.inc'
      include 'orders.inc'
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1), ANS_SUMMED
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex loc_saveamp(%(ngraphs)d,max_bhel)
C
C VARIABLES
C
      INTEGER I,j
      REAL*8 ANS(0:NSQAMPSO)
      LOGICAL KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO)
      common /c_keep_order_cnt/ keep_order_cnt 
      integer amp_orders(nsplitorders)
      double precision tiny
      parameter (tiny = 1d-12)
      double precision max_val
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C
	  CALL SB_SF_NOCHECK_%(ilink)3.3d_SPLITORDERS(P,ANS,LOC_SAVEAMP)
C color-linked borns are called for QCD-type emissions
      ans_summed = 0d0
      max_val = 0d0

C reset the amp_split_cnt array
ret_amp_split_cnt(1:amp_split_size,1:2,1:nsplitorders) = dcmplx(0d0,0d0)


do i = 1, nsqampso
 max_val = max(max_val, abs(ans(I)))
enddo

      do i = 1, nsqampso
        if (keep_order_cnt(qcd_pos, i)) then
         ANS_SUMMED = ans_summed + ANS(I)
         do j = 1, nsplitorders
          amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
C take into account the fact that this is for QCD
          if (j.eq.qcd_pos) amp_orders(j) = amp_orders(j) + 2
         enddo
         !amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,qcd_pos) = ans(I)
         if(abs(ans(i)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,qcd_pos) = ans(i)
        endif
      enddo

C this is to avoid fake non-zero contributions 
if (abs(ans_summed).lt.max_val*tiny) ans_summed=0d0


return
END


    SUBROUTINE SB_SF_%(ilink)3.3d_SPLITORDERS(P1,ANS,LOC_SAVEAMP)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      IMPLICIT NONE
C  
C CONSTANTS
C  
      Include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1),ANS(0:NSQAMPSO)
      double complex loc_saveamp(ngraphs,max_bhel)
C  
C LOCAL VARIABLES 
C  
      INTEGER IHEL,IDEN,i,j
      double precision T(NSQAMPSO)
%(den_factor_lines)s
## if(density) {
      include "density_info.inc"
## }
C  
C GLOBAL VARIABLES
C  
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/ goodhel
      double precision savemom(nexternal-1,2)
      common/to_savemom/savemom
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(nfksprocess)
      if (calculatedBorn) then
         do j=1,nexternal-1
            if (savemom(j,1).ne.p1(0,j) .or. savemom(j,2).ne.p1(3,j)) then
               calculatedBorn=.false.
               write(*,*) 'Error in sb_sf: momenta not the same in the born'
               stop
            endif
         enddo
      else
         write(*,*) 'Error in sb_sf: color_linked borns should be called only with calculatedborn = true'
         stop
      endif
      DO I=0,NSQAMPSO
          ANS(I) = 0D0
      ENDDO
## if(density) {
C     projected on the density legs (DENS_W_ON): Tr(W rho) of this link,
C     from the saved amplitudes of every helicity
      IF (DENS_W_ON) THEN
        CALL SB_SF_%(ilink)3.3d_PROJ(ANS,LOC_SAVEAMP)
        DO I=1,NSQAMPSO
          ANS(I)=ANS(I)/DBLE(IDEN)
          ANS(0)=ANS(0)+ANS(I)
        ENDDO
        RETURN
      ENDIF
## }
      DO IHEL=1,NCOMB
         IF (GOODHEL(IHEL,nFKSprocess)) THEN
           CALL B_SF_%(ilink)3.3d(IHEL,T,LOC_SAVEAMP)
           DO I=1,NSQAMPSO
             ANS(I)=ANS(I)+T(I)
           ENDDO
         ENDIF
      ENDDO
      DO I=1,NSQAMPSO
        ANS(I)=ANS(I)/DBLE(IDEN)
        ANS(0)=ANS(0)+ANS(I)
      ENDDO
      END
      

    SUBROUTINE SB_SF_NOCHECK_%(ilink)3.3d_SPLITORDERS(P1,ANS,LOC_SAVEAMP)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      IMPLICIT NONE
C  
C CONSTANTS
C  
      Include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1),ANS(0:NSQAMPSO)
      double complex loc_saveamp(ngraphs,max_bhel)
C  
C LOCAL VARIABLES 
C  
      INTEGER IHEL,IDEN,i,j
      double precision T(NSQAMPSO)
%(den_factor_lines)s
## if(density) {
      include "density_info.inc"
## }
C  
C GLOBAL VARIABLES
C  
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/ goodhel
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(nfksprocess)
      DO I=0,NSQAMPSO
          ANS(I) = 0D0
      ENDDO
## if(density) {
C     projected on the density legs (DENS_W_ON): Tr(W rho) of this link,
C     from the saved amplitudes of every helicity
      IF (DENS_W_ON) THEN
        CALL SB_SF_%(ilink)3.3d_PROJ(ANS,LOC_SAVEAMP)
        DO I=1,NSQAMPSO
          ANS(I)=ANS(I)/DBLE(IDEN)
          ANS(0)=ANS(0)+ANS(I)
        ENDDO
        RETURN
      ENDIF
## }
      DO IHEL=1,NCOMB
         IF (GOODHEL(IHEL,nFKSprocess)) THEN
           CALL B_SF_NOCHECK_%(ilink)3.3d(IHEL,T,LOC_SAVEAMP)
           DO I=1,NSQAMPSO
             ANS(I)=ANS(I)+T(I)
           ENDDO
         ENDIF
      ENDDO
      DO I=1,NSQAMPSO
        ANS(I)=ANS(I)/DBLE(IDEN)
        ANS(0)=ANS(0)+ANS(I)
      ENDDO
      END
       
       
      SUBROUTINE B_SF_%(ilink)3.3d(HELL,ANS,LOC_SAVEAMP)
C  
%(info_lines)s
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C FOR THE POINT WITH EXTERNAL LINES W(0:6,NEXTERNAL-1)

%(process_lines)s
C  
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER     NGRAPHS
      PARAMETER ( NGRAPHS = %(ngraphs)d ) 
      INTEGER NCOLOR1, NCOLOR2
      PARAMETER (NCOLOR1=%(ncolor1)d, NCOLOR2=%(ncolor2)d) 
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      include "nexternal.inc"
      include "born_nhel.inc"
C  
C ARGUMENTS 
C  
      INTEGER HELL
      REAL*8 ANS(NSQAMPSO)
      double complex loc_saveamp(ngraphs,max_bhel)
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N
      INTEGER CF(NCOLOR2,NCOLOR1),DENOM
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP1(NCOLOR1,NAMPSO), JAMP2(NCOLOR2,NAMPSO)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
C  
C GLOBAL VARIABLES
C  
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
C
C FUNCTION
C
      INTEGER SQSOINDEXB
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      if (.not. calculatedBorn) then
        write(*,*) 'Error in b_sf: color_linked borns should be called only with calculatedborn = true'
        stop
      elseif (calculatedBorn) then
      do i=1,ngraphs
         amp(i)=loc_saveamp(i,hell)
C         amp(i)=saveamp(i,hell)
      enddo
      endif
%(jamp1_lines)s
%(jamp2_lines)s
    DO I = 1, NSQAMPSO
    ANS(I) = 0d0
    ENDDO
    DO M = 1, NAMPSO
      DO I = 1, NCOLOR1
          ZTEMP = (0.D0,0.D0)
          DO J = 1, NCOLOR2
              ZTEMP = ZTEMP + CF(j,i)*JAMP2(J,M)
          ENDDO
	  DO N = 1, NAMPSO
              ANS(SQSOINDEXB(M,N))=ANS(SQSOINDEXB(M,N))+ZTEMP*DCONJG(JAMP1(I,N))
          ENDDO
      ENDDO
    ENDDO
    ANS(:) = ANS(:)/DENOM
    END
       
       

       
      SUBROUTINE B_SF_NOCHECK_%(ilink)3.3d(HELL,ANS,LOC_SAVEAMP)
C  
%(info_lines)s
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C FOR THE POINT WITH EXTERNAL LINES W(0:6,NEXTERNAL-1)

%(process_lines)s
C  
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER     NGRAPHS
      PARAMETER ( NGRAPHS = %(ngraphs)d ) 
      INTEGER NCOLOR1, NCOLOR2
      PARAMETER (NCOLOR1=%(ncolor1)d, NCOLOR2=%(ncolor2)d) 
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      include "nexternal.inc"
      include "born_nhel.inc"
C  
C ARGUMENTS 
C  
      INTEGER HELL
      REAL*8 ANS(NSQAMPSO)
      double complex loc_saveamp(ngraphs,max_bhel)
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N
      INTEGER CF(NCOLOR2,NCOLOR1),DENOM
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP1(NCOLOR1,NAMPSO), JAMP2(NCOLOR2,NAMPSO)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
C
C FUNCTION
C
      INTEGER SQSOINDEXB
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      do i=1,ngraphs
         amp(i)=loc_saveamp(i,hell)
      enddo
%(jamp1_lines)s
%(jamp2_lines)s
    DO I = 1, NSQAMPSO
    ANS(I) = 0d0
    ENDDO
    DO M = 1, NAMPSO
      DO I = 1, NCOLOR1
          ZTEMP = (0.D0,0.D0)
          DO J = 1, NCOLOR2
              ZTEMP = ZTEMP + CF(j,i)*JAMP2(J,M)
          ENDDO
	  DO N = 1, NAMPSO
              ANS(SQSOINDEXB(M,N))=ANS(SQSOINDEXB(M,N))+ZTEMP*DCONJG(JAMP1(I,N))
          ENDDO
      ENDDO
    ENDDO
    ANS(:) = ANS(:)/DENOM
    END
       


## if(density) {
      SUBROUTINE SB_SF_%(ilink)3.3d_PROJ(ANS,LOC_SAVEAMP)
C The colour-linked Born of this link projected on the density legs,
C sum_rest sum_(C1,C2) W(C2,C1) rho_link(C1,C2) for each squared order
C (ANS(1:NSQAMPSO), before the division by IDEN), from the amplitudes of
C every helicity in LOC_SAVEAMP (dev/plans/nlo_density_matrix_plan.md)
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
      REAL*8 ANS(0:NSQAMPSO)
      double complex loc_saveamp(ngraphs,max_bhel)
      COMPLEX*16 RES(NSQAMPSO), TOT(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB)
      INTEGER R,C1,C2,I
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      TOT(:)=(0D0,0D0)
      DO R=1,NREST
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            IF (DENS_W(C2,C1).EQ.(0D0,0D0)) CYCLE
            CALL B_SF_%(ilink)3.3d_DENS(LOC_SAVEAMP(1,HELIDX(C1,R)),
     $       LOC_SAVEAMP(1,HELIDX(C2,R)),RES)
            DO I=1,NSQAMPSO
              TOT(I)=TOT(I)+DENS_W(C2,C1)*RES(I)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      ANS(0)=0D0
      DO I=1,NSQAMPSO
        ANS(I)=DBLE(TOT(I))
      ENDDO
      END


      SUBROUTINE B_SF_%(ilink)3.3d_DENS(AMPA,AMPB,RES)
C The colour-linked bilinear of the amplitudes of two helicity
C configurations A and B, for each squared order:
C   RES(K) = sum_ij CF(j,i) JAMP2_j(A) conj(JAMP1_i(B)) / DENOM
C (B_SF_%(ilink)3.3d is its real part for A = B), the element (A,B) of
C the spin-density matrix of this colour link
      IMPLICIT NONE
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER     NGRAPHS
      PARAMETER ( NGRAPHS = %(ngraphs)d ) 
      INTEGER NCOLOR1, NCOLOR2
      PARAMETER (NCOLOR1=%(ncolor1)d, NCOLOR2=%(ncolor2)d) 
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      COMPLEX*16 AMPA(NGRAPHS), AMPB(NGRAPHS), RES(NSQAMPSO)
      INTEGER I,J,M,N
      INTEGER CF(NCOLOR2,NCOLOR1),DENOM
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP1(NCOLOR1,NAMPSO), JAMP2(NCOLOR2,NAMPSO)
      COMPLEX*16 JAMP2A(NCOLOR2,NAMPSO)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
      INTEGER SQSOINDEXB
%(color_data_lines)s
      JAMP1(:,:)=(0D0,0D0)
      JAMP2(:,:)=(0D0,0D0)
      DO I=1,NGRAPHS
        AMP(I)=AMPA(I)
      ENDDO
%(jamp1_lines)s
%(jamp2_lines)s
      JAMP2A(:,:)=JAMP2(:,:)
      JAMP1(:,:)=(0D0,0D0)
      DO I=1,NGRAPHS
        AMP(I)=AMPB(I)
      ENDDO
%(jamp1_lines)s
      RES(:)=(0D0,0D0)
      DO M = 1, NAMPSO
        DO I = 1, NCOLOR1
          ZTEMP = (0.D0,0.D0)
          DO J = 1, NCOLOR2
            ZTEMP = ZTEMP + CF(J,I)*JAMP2A(J,M)
          ENDDO
          DO N = 1, NAMPSO
            RES(SQSOINDEXB(M,N))=RES(SQSOINDEXB(M,N))+ZTEMP*DCONJG(JAMP1(I,N))
          ENDDO
        ENDDO
      ENDDO
      RES(:)=RES(:)/DENOM
      END
## }
