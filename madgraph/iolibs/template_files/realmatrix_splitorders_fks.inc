      SUBROUTINE SMATRIX%(proc_prefix)s(P,ANS_SUMMED)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (NLO_ORDERS)
C  
C  
%(process_lines)s
C
C
C CONSTANTS
C 
      implicit none
      include 'orders.inc'
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL), ANS_SUMMED
C
C VARIABLES
C
      INTEGER I,J
      REAL*8 ANS(0:NSQAMPSO)
      LOGICAL KEEP_ORDER(NSQAMPSO), FIRSTTIME
      data keep_order / NSQAMPSO*.TRUE. /
      data firsttime / .TRUE. /
      integer amp_orders(nsplitorders)
      double precision ans_max, tiny
      parameter (tiny = 1d-12)
      DOUBLE PRECISION DUMMY_AMP_SPLIT(AMP_SPLIT_SIZE)
      double precision wgt_ME_born,wgt_ME_real
      common/c_wgt_ME_tree/wgt_ME_born,wgt_ME_real
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX%(proc_prefix)s
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C

CALL SMATRIX%(proc_prefix)s_AMP(P,DUMMY_AMP_SPLIT,ANS_SUMMED)
AMP_SPLIT(:)=DUMMY_AMP_SPLIT(:)
WGT_ME_REAL=ANS_SUMMED

END


      SUBROUTINE SMATRIX%(proc_prefix)s_AMP(P,RET_AMP_SPLIT,ANS_SUMMED)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (NLO_ORDERS)
C  
C  
%(process_lines)s
C
C
C CONSTANTS
C 
      implicit none
      include 'orders.inc'
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL), ANS_SUMMED
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
C
C VARIABLES
C
      INTEGER I,J
      REAL*8 ANS(0:NSQAMPSO)
      LOGICAL KEEP_ORDER%(proc_prefix)s(NSQAMPSO), FIRSTTIME
      COMMON /TO_KEEP_ORDER%(proc_prefix)s/keep_order%(proc_prefix)s
      data firsttime / .TRUE. /
      integer amp_orders(nsplitorders)
      double precision ans_max, tiny
      parameter (tiny = 1d-12)
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX%(proc_prefix)s
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C

C look for orders which match the nlo order constraint 

if (firsttime) then
  keep_order%(proc_prefix)s(:) = .true.
  call firsttime%(proc_prefix)s_setup(firsttime,keep_order%(proc_prefix)s)
endif

CALL SMATRIX%(proc_prefix)s_SPLITORDERS(P,ANS)
ans_summed = 0d0
ans_max = 0d0

C reset the amp_split array
ret_amp_split(1:amp_split_size) = 0d0

do i = 1, nsqampso
 ans_max = max(dabs(ans(i)),ans_max)
enddo

do i = 1, nsqampso
 if (keep_order%(proc_prefix)s(i)) then
    ANS_SUMMED = ANS_SUMMED + ANS(I)
C   keep track of the separate pieces correspoinding to different coupling combinations
    do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX%(proc_prefix)s(j, i)
    enddo
    if (abs(ans(i)).gt.ans_max*tiny) ret_amp_split(orders_to_amp_split_pos(amp_orders)) = ans(i)
 endif
enddo

C avoid fake non-zeros
if (dabs(ans_summed).lt.tiny*ans_max) ans_summed=0d0

C AMP_SPLIT(1:AMP_SPLIT_SIZE) = RET_AMP_SPLIT(1:AMP_SPLIT_SIZE)

return
END




      RECURSIVE SUBROUTINE SMATRIX%(proc_prefix)s_AMP_VEC(P,
     $     RET_AMP_SPLIT,ANS_SUMMED,IVEC,FLAV_IDX,NFKSPROCESS)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (NLO_ORDERS)
C  
C  
%(process_lines)s
C
C
C CONSTANTS
C 
      implicit none
      include 'orders.inc'
      INTEGER    NEXTERNAL
      PARAMETER (NEXTERNAL=%(nexternal)d)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL), ANS_SUMMED
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      INTEGER IVEC,FLAV_IDX,NFKSPROCESS
C
C VARIABLES
C
      INTEGER I,J
      REAL*8 ANS(0:NSQAMPSO)
      LOGICAL KEEP_ORDER%(proc_prefix)s(NSQAMPSO)
      COMMON /TO_KEEP_ORDER%(proc_prefix)s/keep_order%(proc_prefix)s 
      integer amp_orders(nsplitorders)
      double precision ans_max, tiny
      parameter (tiny = 1d-12)
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX%(proc_prefix)s
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C

C look for orders which match the nlo order constraint 

C if (firsttime) then
C   call firsttime%(proc_prefix)s_setup(firsttime,keep_order)
C endif

CALL SMATRIX%(proc_prefix)s_SPLITORDERS_VEC(P,ANS,IVEC,FLAV_IDX,
     $     NFKSPROCESS)
ans_summed = 0d0
ans_max = 0d0

C reset the amp_split array
ret_amp_split(1:amp_split_size) = 0d0

do i = 1, nsqampso
 ans_max = max(dabs(ans(i)),ans_max)
enddo

do i = 1, nsqampso
 if (keep_order%(proc_prefix)s(i)) then
    ANS_SUMMED = ANS_SUMMED + ANS(I)
C   keep track of the separate pieces correspoinding to different coupling combinations
    do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX%(proc_prefix)s(j, i)
    enddo
    if (abs(ans(i)).gt.ans_max*tiny) ret_amp_split(orders_to_amp_split_pos(amp_orders)) = ans(i)
 endif
enddo

C avoid fake non-zeros
if (dabs(ans_summed).lt.tiny*ans_max) ans_summed=0d0

return
END




      SUBROUTINE FIRSTTIME%(proc_prefix)s_SETUP(FIRSTTIME,KEEP_ORDER)
C
C     Sets up the orders that match the NLO order constraint
C
implicit none
include 'orders.inc'
integer i,J
INTEGER NSQAMPSO
PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
LOGICAL KEEP_ORDER(NSQAMPSO), FIRSTTIME
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX%(proc_prefix)s

 do i = 1, nsqampso
  do j = 1, nsplitorders
   if(GETORDPOWFROMINDEX%(proc_prefix)s(j, i) .gt. nlo_orders(j)) then
    keep_order(i) = .false.
    EXIT 
   endif
  enddo
  if (keep_order(i)) then
   write(*,*) 'REAL %(proc_prefix)s: keeping split order ', i
  else
   write(*,*) 'REAL %(proc_prefix)s: not keeping split order ', i
  endif
 enddo
 firsttime = .false.

 end


      SUBROUTINE SMATRIX%(proc_prefix)s_SPLITORDERS(P,ANS)
C  
%(info_lines)s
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
      include 'nexternal.inc'
      INCLUDE 'nFKSconfigs.inc'
      INTEGER     NCOMB         
       PARAMETER ( NCOMB=%(ncomb)d)
      INTEGER HEL_CONFIGS
      PARAMETER (HEL_CONFIGS=%(hel_configs)s)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL),ANS(0:NSQAMPSO)
C  
C LOCAL VARIABLES 
C  
      INCLUDE 'fks_info.inc'
      INTEGER IHEL,IDEN,I,J,FLAV_IDX,HEL_INDEX
      REAL*8 T(0:NSQAMPSO)
      REAL*8 T_SAVE(NCOMB,0:NSQAMPSO,HEL_CONFIGS)
      SAVE T_SAVE
      INTEGER NHEL(NEXTERNAL,NCOMB)
%(helicity_lines)s
      INTEGER NTRY(HEL_CONFIGS)
      DATA NTRY/HEL_CONFIGS*0/
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
C  
C GLOBAL VARIABLES
C  
C The helicity filter set here is also the one of
C SMATRIX%(proc_prefix)s_SPLITORDERS_VEC, see BLOCK DATA HELFILTER%(proc_prefix)s
      LOGICAL GOODHEL(NCOMB,HEL_CONFIGS),HELREADY(HEL_CONFIGS)
      INTEGER T_IDENT(NCOMB,HEL_CONFIGS)
      COMMON /TO_HELFILTER%(proc_prefix)s/GOODHEL,T_IDENT,HELREADY
      include 'real_matrix_weights.inc'
%(den_factor_line)s
## if(density) {
      include 'density_info.inc'
## }
C ----------
C BEGIN CODE
C ----------
      FLAV_IDX=REAL_FLAVOR_INDEX_D(NFKSPROCESS)
      %(hel_index_setup)s
%(flavor_den_factor_setup)s
## if(density) {
C     Projected on the density legs: Tr(W rho) instead of the helicity
C     sum. Before NTRY is incremented, so that the helicity filter is
C     still set up by the first unprojected call. (The mirror pairing
C     T_IDENT holds for the helicity sum in every frame, not for the
C     individual helicities of the density legs: SMATRIX_W sums every
C     good helicity.)
      CALL DENSITY_W_INIT()
      IF (DENS_W_ON) THEN
        CALL SMATRIX%(proc_prefix)s_W(P,ANS,GOODHEL(1,HEL_INDEX),
     $       NTRY(HEL_INDEX).GE.2,FLAV_IDX,IDEN)
        RETURN
      ENDIF
## }
      NTRY(HEL_INDEX)=NTRY(HEL_INDEX)+1
      if (get_real_diagram_weights) real_amp2(:)=0d0
      DO I=0,NSQAMPSO
      	ANS(I) = 0D0	  
      ENDDO
      DO IHEL=1,NCOMB
        IF (GOODHEL(IHEL,HEL_INDEX) .OR.
     $      NTRY(HEL_INDEX) .LT. 2) THEN
          IF (NTRY(HEL_INDEX).GE.2 .AND.
     $        T_IDENT(IHEL,HEL_INDEX).GT.0) THEN
C the mirror of an earlier helicity (every helicity negated): the
C same |M|^2 at every point and in every frame, see
C REALMIRROR%(proc_prefix)s
            DO I=0,NSQAMPSO
              T(I)=T_SAVE(T_IDENT(IHEL,HEL_INDEX),I,HEL_INDEX)
            ENDDO
          ELSE
            CALL MATRIX_%(proc_prefix)s(P,NHEL(1,IHEL),FLAV_IDX,T)
          ENDIF
          DO I=0,NSQAMPSO
            T_SAVE(IHEL,I,HEL_INDEX)=T(I)
          ENDDO
C add to the sum of helicities
	  DO I=1,NSQAMPSO !keep loop from 1!!
             ANS(I)=ANS(I)+T(I)
	  ENDDO
          IF (T(0) .NE. 0D0 .AND.
     $        .NOT. GOODHEL(IHEL,HEL_INDEX)) THEN
            GOODHEL(IHEL,HEL_INDEX)=.TRUE.
          ENDIF
        ENDIF
      ENDDO
C for the first ps-point, every helicity was computed: pair the good
C helicities with their mirrors, if all the pairs agree
      IF (NTRY(HEL_INDEX).LT.2) CALL REALMIRROR%(proc_prefix)s(NHEL,
     $     GOODHEL(1,HEL_INDEX),T_SAVE(1,0,HEL_INDEX),
     $     T_IDENT(1,HEL_INDEX))
C the diagram weights sum over the helicities computed after the
C first point (good ones, not the mirror of an earlier one), also
C at the first point, so that they depend on P only
      IF (NTRY(HEL_INDEX).LT.2 .AND. get_real_diagram_weights) THEN
        real_amp2(:)=0d0
        DO IHEL=1,NCOMB
          IF (GOODHEL(IHEL,HEL_INDEX) .AND. T_IDENT(IHEL,HEL_INDEX).LE.0) THEN
            CALL MATRIX_%(proc_prefix)s(P,NHEL(1,IHEL),FLAV_IDX,T)
          ENDIF
        ENDDO
      ENDIF
C GOODHEL and T_IDENT do not change after the first point
      HELREADY(HEL_INDEX)=.TRUE.
      DO I=1,NSQAMPSO			
        ANS(I)=ANS(I)/DBLE(IDEN)
        ANS(0)=ANS(0)+ANS(I)
      ENDDO
      END
       

      RECURSIVE SUBROUTINE SMATRIX%(proc_prefix)s_SPLITORDERS_VEC(P,
     $     ANS,IVEC,FLAV_IDX,NFKSPROCESS)
C  
%(info_lines)s
C
C Returns amplitude squared summed/avg over colors
c and helicities
c for the point in phase space P(0:3,NEXTERNAL)
C
C The helicity filter, i.e. the helicities which vanish or equal
C an earlier one, is the one that SMATRIX%(proc_prefix)s_SPLITORDERS
C set for this FKS configuration (e.g. in set_goodhel). It is only
C read here, so that lanes can be evaluated concurrently. All the
C helicities are summed until it is set.
C  
%(process_lines)s
C  
      IMPLICIT NONE
C  
C CONSTANTS
C  
      include 'nexternal.inc'
      INCLUDE 'nFKSconfigs.inc'
      INTEGER     NCOMB         
      PARAMETER ( NCOMB=%(ncomb)d)
      INTEGER HEL_CONFIGS
      PARAMETER (HEL_CONFIGS=%(hel_configs)s)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL),ANS(0:NSQAMPSO)
      INTEGER IVEC,FLAV_IDX,NFKSPROCESS
C  
C LOCAL VARIABLES 
C  
      INTEGER IHEL,IDEN,I,HEL_INDEX
      REAL*8 T(0:NSQAMPSO),T_SAVE(NCOMB,0:NSQAMPSO)
      INTEGER NHEL(NEXTERNAL,NCOMB)
%(helicity_lines)s
C  
C GLOBAL VARIABLES
C  
      LOGICAL GOODHEL(NCOMB,HEL_CONFIGS),HELREADY(HEL_CONFIGS)
      INTEGER T_IDENT(NCOMB,HEL_CONFIGS)
      COMMON /TO_HELFILTER%(proc_prefix)s/GOODHEL,T_IDENT,HELREADY
%(den_factor_line)s
C ----------
C BEGIN CODE
C ----------
      %(hel_index_setup)s
%(flavor_den_factor_setup)s
      DO I=0,NSQAMPSO
        ANS(I) = 0D0
      ENDDO
      DO IHEL=1,NCOMB
        IF (.NOT.HELREADY(HEL_INDEX)) THEN
          CALL MATRIX_%(proc_prefix)s_VEC(P,NHEL(1,IHEL),FLAV_IDX,T,
     $         IVEC)
        ELSEIF (.NOT.GOODHEL(IHEL,HEL_INDEX)) THEN
          CYCLE
        ELSEIF (T_IDENT(IHEL,HEL_INDEX).GT.0) THEN
C if two helicity states are identical, dont recompute
          DO I=0,NSQAMPSO
            T(I)=T_SAVE(T_IDENT(IHEL,HEL_INDEX),I)
          ENDDO
        ELSE
          CALL MATRIX_%(proc_prefix)s_VEC(P,NHEL(1,IHEL),FLAV_IDX,T,
     $         IVEC)
        ENDIF
        DO I=0,NSQAMPSO
          T_SAVE(IHEL,I)=T(I)
        ENDDO
C add to the sum of helicities
        DO I=1,NSQAMPSO !keep loop from 1!!
          ANS(I)=ANS(I)+T(I)
        ENDDO
      ENDDO
      DO I=1,NSQAMPSO
        ANS(I)=ANS(I)/DBLE(IDEN)
        ANS(0)=ANS(0)+ANS(I)
      ENDDO
      END


      BLOCK DATA HELFILTER%(proc_prefix)s
C
C Helicity filter of SMATRIX%(proc_prefix)s_SPLITORDERS(_VEC) before
C the first point: not set, no helicity known to be good, and none
C known to be identical to an earlier one
C
      IMPLICIT NONE
      INCLUDE 'nFKSconfigs.inc'
      INTEGER     NCOMB
      PARAMETER ( NCOMB=%(ncomb)d)
      INTEGER HEL_CONFIGS
      PARAMETER (HEL_CONFIGS=%(hel_configs)s)
      INTEGER THEL
      PARAMETER (THEL=NCOMB*HEL_CONFIGS)
      LOGICAL GOODHEL(NCOMB,HEL_CONFIGS),HELREADY(HEL_CONFIGS)
      INTEGER T_IDENT(NCOMB,HEL_CONFIGS)
      COMMON /TO_HELFILTER%(proc_prefix)s/GOODHEL,T_IDENT,HELREADY
      DATA GOODHEL/THEL*.FALSE./
      DATA T_IDENT/THEL*-1/
      DATA HELREADY/HEL_CONFIGS*.FALSE./
      END


      SUBROUTINE REALMIRROR%(proc_prefix)s(NHEL,GOODHEL,T_SAVE,T_IDENT)
C Helicity reuse of SMATRIX%(proc_prefix)s_SPLITORDERS(_VEC),
C set from the |M|^2 of every helicity at one point (T_SAVE).
C Only exact mirrors are paired: helicity IHEL gets
C T_IDENT(IHEL) = J < IHEL when every helicity of J is the
C opposite of the one of IHEL. For an amplitude that conserves
C parity, the two have the same |M|^2 (summed over colours) at
C every point and in every frame, massive legs included, whereas
C two other helicities can agree at one point by accident (for a
C massive vector, this need not hold after a boost).
C The pairing is all or nothing: it is used only if every good
C helicity has a good mirror with the same |M|^2 in every squared
C split order, so that a process that violates parity (e.g.
C through the Z couplings) keeps the full helicity sum.
      IMPLICIT NONE
      include 'nexternal.inc'
      INTEGER     NCOMB
      PARAMETER ( NCOMB=%(ncomb)d)
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
C relative tolerance of a pair, and tolerance with respect to
C the largest |M|^2 below which two rows count as equal
C (rounding of the rows that vanish analytically)
      REAL*8 TOLREL,TOLABS
      PARAMETER (TOLREL=1D-10,TOLABS=1D-13)
      INTEGER NHEL(NEXTERNAL,NCOMB),T_IDENT(NCOMB)
      LOGICAL GOODHEL(NCOMB)
      REAL*8 T_SAVE(NCOMB,0:NSQAMPSO)
      INTEGER IHEL,J,K,I,MIRROR(NCOMB)
      LOGICAL PAIRED
      REAL*8 TMAX,D
      TMAX=0D0
      DO IHEL=1,NCOMB
        T_IDENT(IHEL)=-1
        IF (GOODHEL(IHEL)) THEN
          DO I=1,NSQAMPSO
            TMAX=MAX(TMAX,ABS(T_SAVE(IHEL,I)))
          ENDDO
        ENDIF
      ENDDO
      PAIRED=.TRUE.
      DO IHEL=1,NCOMB
        MIRROR(IHEL)=0
        IF (.NOT.GOODHEL(IHEL)) CYCLE
        DO J=1,NCOMB
          DO K=1,NEXTERNAL
            IF (NHEL(K,J).NE.-NHEL(K,IHEL)) GOTO 10
          ENDDO
          MIRROR(IHEL)=J
          EXIT
 10       CONTINUE
        ENDDO
        J=MIRROR(IHEL)
        IF (J.EQ.0 .OR. J.EQ.IHEL) THEN
          PAIRED=.FALSE.
        ELSEIF (.NOT.GOODHEL(J)) THEN
C a mirror that vanished exactly: fine if this row vanishes
C up to rounding as well (it is then computed, not paired)
          MIRROR(IHEL)=IHEL
          DO I=1,NSQAMPSO
            IF (ABS(T_SAVE(IHEL,I)).GT.TOLABS*TMAX) PAIRED=.FALSE.
          ENDDO
        ELSE
          DO I=1,NSQAMPSO
            D=ABS(T_SAVE(IHEL,I)-T_SAVE(J,I))
            IF (D.GT.TOLREL*(ABS(T_SAVE(IHEL,I))+ABS(T_SAVE(J,I)))
     $          .AND. D.GT.TOLABS*TMAX) PAIRED=.FALSE.
          ENDDO
        ENDIF
      ENDDO
      IF (.NOT.PAIRED) RETURN
      DO IHEL=1,NCOMB
        IF (GOODHEL(IHEL) .AND. MIRROR(IHEL).LT.IHEL)
     $       T_IDENT(IHEL)=MIRROR(IHEL)
      ENDDO
      END


      SUBROUTINE MATRIX_%(proc_prefix)s(P,NHEL,FLAV_IDX,RES)
C  
%(info_lines)s
C
C Returns amplitude squared summed/avg over colors
c for the point with external lines W(0:6,NEXTERNAL)
C  
%(process_lines)s
C  
      USE ALOHA_OBJECT
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d) 
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d) 
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
      include 'nexternal.inc'
      include 'coupl.inc'
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL),FLAV_IDX
      REAL*8 RES(0:NSQAMPSO)
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N
      INTEGER IC(NEXTERNAL)
      data ic /nexternal*1/
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER CF(NCOLOR*(NCOLOR+1))
      INTEGER CF_INDEX, DENOM
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO)
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
%(flavor_mask_decl)s
      include 'real_matrix_weights.inc'
C
C FUNCTION
C
      INTEGER SQSOINDEX%(proc_prefix)s
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      jamp(:,:) = (0d0,0d0)
      FLAVOR(:) = 1
%(flavor_mask_setup)s
%(helas_calls)s
      if (get_real_diagram_weights) then
%(real_amp2_lines)s
      endif
%(jamp_lines)s

      RES(:) = 0d0
      DO M = 1, NAMPSO
      CF_INDEX = 0
      DO I = 1, NCOLOR
          ZTEMP = (0.D0,0.D0)
          DO J = I, NCOLOR
              CF_INDEX = CF_INDEX+1
              ZTEMP = ZTEMP + CF(CF_INDEX)*JAMP(J,M)
          ENDDO
	  DO N = 1, NAMPSO
            RES(SQSOINDEX%(proc_prefix)s(M,N)) = RES(SQSOINDEX%(proc_prefix)s(M,N)) + DBLE(ZTEMP*DCONJG(JAMP(I,N)))
          ENDDO
      ENDDO

      ENDDO
      RES(:) = RES(:)/DENOM
      DO I=1,NSQAMPSO
         RES(0)=RES(0)+RES(I)
      ENDDO

      END


## if(density) {
C The amplitudes (GET_AMP) and the JAMPs (GET_JAMP) of one helicity,
C for SMATRIX_W (spin-density matrix of the real emission).

      SUBROUTINE GET_AMP_%(proc_prefix)s(P,NHEL,FLAV_IDX,AMP)
C
%(info_lines)s
C Returns the amplitudes AMP(NGRAPHS) for the helicity configuration NHEL
C (the HELAS calls)
%(process_lines)s
C
      USE ALOHA_OBJECT
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d) 
      INTEGER    NWAVEFUNCS
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d) 
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
      include 'nexternal.inc'
      include 'coupl.inc'
C
C ARGUMENTS
C
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL),FLAV_IDX
      COMPLEX*16 AMP(NGRAPHS)
C
C LOCAL VARIABLES
C
      INTEGER IC(NEXTERNAL)
      data ic /nexternal*1/
      INTEGER FLAVOR(NEXTERNAL)
      type(aloha) W(NWAVEFUNCS)
%(flavor_mask_decl)s
C ----------
C BEGIN CODE
C ----------
      FLAVOR(:) = 1
%(flavor_mask_setup)s
C (an amplitude whose call the flavour mask skips stays zero)
      AMP(:) = (0d0,0d0)
%(helas_calls)s
      END


      SUBROUTINE GET_JAMP_%(proc_prefix)s(AMP,JAMP)
C
%(info_lines)s
C Returns the JAMPs (colour-ordered amplitudes) for each amplitude split
C order
%(process_lines)s
C
      IMPLICIT NONE
C
C CONSTANTS
C
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d) 
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d) 
      INTEGER NAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
C
C ARGUMENTS
C
      COMPLEX*16 AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO)
C
C LOCAL VARIABLES
C
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
C ----------
C BEGIN CODE
C ----------
      jamp(:,:) = (0d0,0d0)
%(jamp_lines)s
      END
## }


      SUBROUTINE MATRIX_%(proc_prefix)s_VEC(P,NHEL,FLAV_IDX,
     $     RES,IVEC)
C  
%(info_lines)s
C
C Returns amplitude squared summed/avg over colors
c for the point with external lines W(0:6,NEXTERNAL)
C
C Not RECURSIVE, so that its local arrays stay static under
C -fno-automatic (10 percent faster with gcc 13 at -O): the OpenMP
C build compiles it with -frecursive for the concurrent lanes.
C  
%(process_lines)s
C  
      USE COUPLINGS
      USE ALOHA_OBJECT
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d) 
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d) 
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      COMPLEX*16 IMAG1
      PARAMETER (IMAG1=(0D0,1D0))
      include 'nexternal.inc'
      include 'coupl.inc'
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER NHEL(NEXTERNAL),FLAV_IDX
      REAL*8 RES(0:NSQAMPSO)
      INTEGER IVEC
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N
      INTEGER IC(NEXTERNAL)
      data ic /nexternal*1/
      INTEGER FLAVOR(NEXTERNAL)
      INTEGER CF(NCOLOR*(NCOLOR+1))
      INTEGER CF_INDEX, DENOM
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO)
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
%(flavor_mask_decl)s
C
C FUNCTION
C
      INTEGER SQSOINDEX%(proc_prefix)s
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      jamp(:,:) = (0d0,0d0)
      FLAVOR(:) = 1
%(flavor_mask_setup)s
%(helas_calls_vec)s
%(jamp_lines)s

      RES(:) = 0d0
      DO M = 1, NAMPSO
      CF_INDEX = 0
      DO I = 1, NCOLOR
          ZTEMP = (0.D0,0.D0)
          DO J = I, NCOLOR
              CF_INDEX = CF_INDEX+1
              ZTEMP = ZTEMP + CF(CF_INDEX)*JAMP(J,M)
          ENDDO
	  DO N = 1, NAMPSO
            RES(SQSOINDEX%(proc_prefix)s(M,N)) = RES(SQSOINDEX%(proc_prefix)s(M,N)) + ZTEMP*DCONJG(JAMP(I,N))
          ENDDO
      ENDDO

      ENDDO
      RES(:) = RES(:)/DENOM
      DO I=1,NSQAMPSO
         RES(0)=RES(0)+RES(I)
      ENDDO

      END


## if(density) {

      SUBROUTINE GET_INTER_%(proc_prefix)s(JAMPA,JAMPB,RES)
C
C The colour contraction sum_ij S_ij JAMPA(i) conj(JAMPB(j)) of the JAMPs
C of two helicity configurations, for each squared split order; with
C JAMPA = JAMPB its real part is GET_MATRIX
C
      IMPLICIT NONE
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d) 
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      COMPLEX*16 JAMPA(NCOLOR,NAMPSO), JAMPB(NCOLOR,NAMPSO)
      COMPLEX*16 RES(NSQAMPSO)
      INTEGER I,J,M,N
      INTEGER CF(NCOLOR*(NCOLOR+1))
      INTEGER CF_INDEX, DENOM
      COMPLEX*16 ZTEMP
      INTEGER SQSOINDEX%(proc_prefix)s
%(color_data_lines)s
      RES(:) = (0d0,0d0)
      DO M = 1, NAMPSO
        DO N = 1, NAMPSO
          ZTEMP = (0d0,0d0)
          CF_INDEX = 0
          DO I = 1, NCOLOR
            DO J = I, NCOLOR
              CF_INDEX = CF_INDEX+1
              ZTEMP = ZTEMP + CF(CF_INDEX)*(JAMPA(J,M)*DCONJG(JAMPB(I,N))+JAMPA(I,M)*DCONJG(JAMPB(J,N)))
            ENDDO
          ENDDO
          RES(SQSOINDEX%(proc_prefix)s(M,N)) = RES(SQSOINDEX%(proc_prefix)s(M,N)) + ZTEMP
        ENDDO
      ENDDO
      RES(:) = RES(:)/(2d0*DENOM)
      END


      SUBROUTINE SMATRIX%(proc_prefix)s_W(P,ANS,GOODHEL,FILTER,FLAV_IDX,
     $     IDEN)
C
C The real emission projected on the density legs of the Born
C (density_info.inc): Tr(W rho) for the projector W, per squared split
C order (ANS(0) is their sum), averaged as SMATRIX. The density legs are
C at the Born positions POS_B; in this real emission they are shifted by
C the FKS parton i_fks of the current FKS configuration (the mapping of
C get_frame_mask_real in me_frame_boost.f).
C With FILTER, the helicities that vanish in the helicity sum (not
C GOODHEL) are skipped. The JAMPs of every helicity are kept for the next
C call at the same momenta and strong coupling: the other projectors of
C the density-matrix weights then cost the colour contractions only.
C The configurations grouped by the helicities of the other legs
C (HIDX(C,R,nFKS): rest R, density legs in combination C) are built on
C the first call for each FKS configuration.
C
      IMPLICIT NONE
      include 'nexternal.inc'
      include 'density_info.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'coupl.inc'
      INTEGER     NCOMB         
      PARAMETER ( NCOMB=%(ncomb)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d) 
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d) 
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      REAL*8 P(0:3,NEXTERNAL),ANS(0:NSQAMPSO)
      LOGICAL GOODHEL(NCOMB), FILTER
      INTEGER FLAV_IDX,IDEN
      INTEGER IHEL,JHEL,I,K,C,C1,C2,RPOS(N_CHANGING_B)
      INTEGER HELIDX(N_COMB_B)
      LOGICAL ISFIRST, SAME
      COMPLEX*16 AMP(NGRAPHS), JALL(NCOLOR,NAMPSO,NCOMB)
      COMPLEX*16 RES(NSQAMPSO), ZANS(NSQAMPSO)
      LOGICAL JALL_OK
      REAL*8 P_SAVE(0:3,NEXTERNAL), G_SAVE
      INTEGER FLAV_SAVE
      SAVE JALL, JALL_OK, P_SAVE, G_SAVE, FLAV_SAVE
      DATA JALL_OK /.FALSE./
      INTEGER R, HIDX(N_COMB_B,NCOMB,FKS_CONFIGS), NRST(FKS_CONFIGS)
      LOGICAL HIDX_DONE(FKS_CONFIGS), FIRSTTIME
      SAVE HIDX, NRST, HIDX_DONE, FIRSTTIME
      DATA FIRSTTIME /.TRUE./
      INTEGER NHEL(NEXTERNAL,NCOMB)
%(helicity_lines)s
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      IF (FIRSTTIME) THEN
        HIDX_DONE(:)=.FALSE.
        FIRSTTIME=.FALSE.
      ENDIF
      IF (.NOT.HIDX_DONE(NFKSPROCESS)) THEN
        DO K=1,N_CHANGING_B
          RPOS(K)=POS_B(K)
          IF (POS_B(K).GE.FKS_I_D(NFKSPROCESS)) RPOS(K)=POS_B(K)+1
        ENDDO
        NRST(NFKSPROCESS)=0
        DO IHEL=1,NCOMB
C         one rest per helicity of the other legs: the configurations
C         whose density legs are in the first combination
          ISFIRST=.TRUE.
          DO K=1,N_CHANGING_B
            IF (NHEL(RPOS(K),IHEL).NE.ALLOW_HEL_B(K)) ISFIRST=.FALSE.
          ENDDO
          IF (.NOT.ISFIRST) CYCLE
          NRST(NFKSPROCESS)=NRST(NFKSPROCESS)+1
          R=NRST(NFKSPROCESS)
          DO C=1,N_COMB_B
            HIDX(C,R,NFKSPROCESS)=0
            DO JHEL=1,NCOMB
              SAME=.TRUE.
              DO I=1,NEXTERNAL
                IF (ANY(RPOS(:).EQ.I)) CYCLE
                IF (NHEL(I,JHEL).NE.NHEL(I,IHEL)) SAME=.FALSE.
              ENDDO
              DO K=1,N_CHANGING_B
                IF (NHEL(RPOS(K),JHEL).NE.ALLOW_HEL_B((C-1)*N_CHANGING_B+K)) SAME=.FALSE.
              ENDDO
              IF (SAME) HIDX(C,R,NFKSPROCESS)=JHEL
            ENDDO
            IF (HIDX(C,R,NFKSPROCESS).EQ.0) THEN
              WRITE(*,*) 'ERROR: real helicity not found for combination', C
              STOP 1
            ENDIF
          ENDDO
        ENDDO
        HIDX_DONE(NFKSPROCESS)=.TRUE.
      ENDIF
      IF (.NOT.JALL_OK .OR. G.NE.G_SAVE .OR. ANY(P.NE.P_SAVE)
     $     .OR. FLAV_IDX.NE.FLAV_SAVE) THEN
        DO IHEL=1,NCOMB
          IF (FILTER.AND..NOT.GOODHEL(IHEL)) THEN
            JALL(:,:,IHEL)=(0d0,0d0)
            CYCLE
          ENDIF
          CALL GET_AMP_%(proc_prefix)s(P,NHEL(1,IHEL),FLAV_IDX,AMP)
          CALL GET_JAMP_%(proc_prefix)s(AMP,JALL(1,1,IHEL))
        ENDDO
        P_SAVE(:,:)=P(:,:)
        G_SAVE=G
        FLAV_SAVE=FLAV_IDX
        JALL_OK=.TRUE.
      ENDIF
      ZANS(:)=(0d0,0d0)
      DO R=1,NRST(NFKSPROCESS)
        DO C1=1,N_COMB_B
          HELIDX(C1)=HIDX(C1,R,NFKSPROCESS)
        ENDDO
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            IF (DENS_W(C2,C1).EQ.(0d0,0d0)) CYCLE
            CALL GET_INTER_%(proc_prefix)s(JALL(1,1,HELIDX(C1)),JALL(1,1,HELIDX(C2)),RES)
            ZANS(:)=ZANS(:)+DENS_W(C2,C1)*RES(:)
          ENDDO
        ENDDO
      ENDDO
      ANS(0)=0d0
      DO I=1,NSQAMPSO
        ANS(I)=DBLE(ZANS(I))/DBLE(IDEN)
        ANS(0)=ANS(0)+ANS(I)
      ENDDO
      END
## }

C
C Helper functions to deal with the split orders.
C


C
C Helper functions to deal with the split orders.
C

      RECURSIVE INTEGER FUNCTION SQSOINDEX%(proc_prefix)s(AMPORDERA,AMPORDERB)
C
C This functions plays the role of the interference matrix. It can be hardcoded or 
C made more elegant using hashtables if its execution speed ever becomes a relevant
C factor. From two split order indices of the jamps, it return the corresponding
C index in the squared order canonical ordering.
C
C CONSTANTS
C      
      implicit none
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
	  INTEGER NSPLITORDERS
	  PARAMETER (NSPLITORDERS=%(nSplitOrders)d)
C
C ARGUMENTS
C
	  INTEGER AMPORDERA, AMPORDERB
C
C LOCAL VARIABLES
C
      INTEGER I, SQORDERS(NSPLITORDERS)
      INTEGER AMPSPLITORDERS(NAMPSO,NSPLITORDERS)
	  %(ampsplitorders)s
C
C FUNCTION
C
      INTEGER SQSOINDEX_FROM_ORDERS%(proc_prefix)s
C
C BEGIN CODE
C
      DO I=1,NSPLITORDERS
	    SQORDERS(I)=AMPSPLITORDERS(AMPORDERA,I)+AMPSPLITORDERS(AMPORDERB,I)
	  ENDDO
	  SQSOINDEX%(proc_prefix)s=SQSOINDEX_FROM_ORDERS%(proc_prefix)s(SQORDERS)
     END



      RECURSIVE INTEGER FUNCTION SQSOINDEX_FROM_ORDERS%(proc_prefix)s(ORDERS)
C
C From a list of values for the split orders, this function returns the
c corresponding index in the squared orders canonical ordering.
C
      implicit none
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
	  INTEGER NSPLITORDERS
	  PARAMETER (NSPLITORDERS=%(nSplitOrders)d)
C
C ARGUMENTS
C
	  INTEGER ORDERS(NSPLITORDERS)
C
C LOCAL VARIABLES
C
      INTEGER I,J
      INTEGER SQSPLITORDERS(NSQAMPSO,NSPLITORDERS)
%(sqsplitorders)s
C
C BEGIN CODE
C
      DO I=1,NSQAMPSO
	    DO J=1,NSPLITORDERS
		  IF (ORDERS(J).NE.SQSPLITORDERS(I,J)) GOTO 1009
		ENDDO
		SQSOINDEX_FROM_ORDERS%(proc_prefix)s = I
		RETURN
1009    CONTINUE
	  ENDDO

	  WRITE(*,*) 'ERROR:: Stopping function sqsoindex_from_orders'
	  WRITE(*,*) 'Could not find squared orders ',(ORDERS(I),I=1,NSPLITORDERS)
	  STOP

	  END



      RECURSIVE INTEGER FUNCTION GETORDPOWFROMINDEX%(proc_prefix)s(IORDER, INDX)
C
C Return the power of the IORDER-th order appearing at position INDX
C in the split-orders output
C
      implicit none
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
	  INTEGER NSPLITORDERS
	  PARAMETER (NSPLITORDERS=%(nSplitOrders)d)
C
C ARGUMENTS
C
	  INTEGER IORDER, INDX
C
C LOCAL VARIABLES
C
      integer i
      INTEGER SQSPLITORDERS(NSQAMPSO,NSPLITORDERS)
%(sqsplitorders)s
C
C BEGIN CODE
C
      IF (IORDER.GT.NSPLITORDERS.OR.IORDER.LT.1) THEN
      WRITE(*,*) "INVALID IORDER %(proc_prefix)s", IORDER
      WRITE(*,*) "SHOULD BE BETWEEN 1 AND ", NSPLITORDERS
      STOP
      ENDIF

      IF (INDX.GT.NSQAMPSO.OR.INDX.LT.1) THEN
      WRITE(*,*) "INVALID INDX %(proc_prefix)s", INDX
      WRITE(*,*) "SHOULD BE BETWEEN 1 AND ", NSQAMPSO
      STOP
      ENDIF

      GETORDPOWFROMINDEX%(proc_prefix)s=SQSPLITORDERS(INDX, IORDER)
      END



      RECURSIVE SUBROUTINE GET_NSQSO_REAL%(proc_prefix)s(NSQSO)
C
C     Simple subroutine returning the number of squared split order
C     contributions returned in ANS when calling SMATRIX_SPLITORDERS
C
      implicit none
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
	  INTEGER NSQSO

	  NSQSO=NSQAMPSO

      END
