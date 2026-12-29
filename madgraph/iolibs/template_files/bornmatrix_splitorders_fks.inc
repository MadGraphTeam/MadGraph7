      recursive subroutine SBORN(P,ANS_SUMMED)
C  
%(info_lines)s
C
C
C     Wrapper for SBORN_AMP that does not return amp2 or jamp2, instead storing them as local dummies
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
      include 'orders.inc'
      include 'born_nhel.inc'
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1)
      double precision ans_summed
C
C VARIABLES
C
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d)
      COMPLEX*16 ANS_CNT(2, NSPLITORDERS)
      DOUBLE PRECISION DUMMY_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX DUMMY_AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      double complex dummy_saveamp(ngraphs,max_bhel)
      double complex global_ans_cnt(2,nsplitorders)
      double complex global_saveamp(ngraphs,max_bhel)
      double precision wgt_ME_born,wgt_ME_real
      common/to_amps/amp2,jamp2
      common/c_born_cnt/global_ans_cnt
      common/to_saveamp/global_saveamp
      common/c_wgt_ME_tree/wgt_ME_born,wgt_ME_real

C
C BEGIN CODE
C
      amp2(:) = 0d0
      jamp2(:) = 0D0
      ans_cnt(:,:) = 0d0

      call SBORN_AMP(P,AMP2,JAMP2,DUMMY_AMP_SPLIT,DUMMY_AMP_SPLIT_CNT,ANS_SUMMED,ANS_CNT,DUMMY_SAVEAMP)
      AMP_SPLIT(:)=DUMMY_AMP_SPLIT(:)
      AMP_SPLIT_CNT(:,:,:)=DUMMY_AMP_SPLIT_CNT(:,:,:)
      GLOBAL_ANS_CNT(:,:)=ANS_CNT(:,:)
      GLOBAL_SAVEAMP(:,:)=DUMMY_SAVEAMP(:,:)
      WGT_ME_BORN=ANS_SUMMED

      return
      end



      recursive subroutine SBORN_AMP(P,AMP2,JAMP2,RET_AMP_SPLIT,RET_AMP_SPLIT_CNT,ANS_SUMMED,ANS_CNT,RET_SAVEAMP)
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
      include 'has_ewsudakov.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1)
      double precision ans_summed
      double precision amp2b(%(ngraphs)d), jamp2b(0:%(ncolor)d,0:nampso)
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d)
      COMPLEX*16 ANS_CNT(2, NSPLITORDERS)
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX RET_AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      double complex ret_saveamp(ngraphs,max_bhel)

C
C VARIABLES
C
      INTEGER I,J,K
      integer nord_integrated_born
      COMPLEX*16 ANS(2,0:NSQAMPSO)
      LOGICAL KEEP_ORDER(NSQAMPSO), KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO), FIRSTTIME
      data keep_order / NSQAMPSO * .TRUE. /
      logical keep_order_born(NSQAMPSO)
      common /c_keep_order_B/ keep_order_born
      common /c_keep_order_cnt/ keep_order_cnt 
      integer ord_subtract
      data firsttime / .TRUE. /
      integer amp_orders(nsplitorders)
      double precision tiny
      parameter (tiny = 1d-12)
      double precision max_val

      logical split_type_used(nsplitorders)
      common/to_split_type_used/split_type_used
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C
C look for orders which match the born order constraint 

amp2b(:) = 0.0
jamp2b(:,:) = 0.0
jamp2b(0,0) = %(ncolor)d

if (firsttime) then
  call FIRSTTIME_SETUP(firsttime)
endif

CALL SBORN_SPLITORDERS(P,AMP2B,JAMP2B,ANS,ret_saveamp)

C the born to be integrated
ans_summed = 0d0
max_val = 0d0

C reset the amp_split array
ret_amp_split(1:amp_split_size) = 0d0
ret_amp_split_cnt(1:amp_split_size,1:2,1:nsplitorders) = dcmplx(0d0,0d0)

do i = 1, nsqampso
 max_val = max(max_val, abs(ans(1,I)))
enddo
do i = 1, nsqampso
 if (keep_order(i)) then
    ANS_SUMMED = ANS_SUMMED + ANS(1,I)
C   keep track of the separate pieces corresponding to different coupling combinations
    do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
    enddo
    if(abs(ans(1,i)).gt.max_val*tiny) ret_amp_split(orders_to_amp_split_pos(amp_orders)) = ans(1,i)
 endif
enddo
C this is to avoid fake non-zero contributions 
if (abs(ans_summed).lt.max_val*tiny) ans_summed=0d0

C fill the amp2 and jamp2 arrays
amp2(1:ngraphs)=amp2b(1:ngraphs)! amp2 just needs to be copied

do i = 0, int(jamp2b(0,0))
jamp2(i)=0d0
do j = 1, nampso
c here sum all, this may be refined later
jamp2(i)=jamp2(i)+jamp2b(i,j)
enddo
enddo

%(skip_amp_cnt)s
C quantities for the counterterms
do j = 1, nsplitorders
 ans_cnt(1:2,j) = (0d0, 0d0)
 if (.not.split_type_used(j)) cycle
 do i = 1, nsqampso
  if (keep_order_cnt(j,i)) then 
   ANS_CNT(1,j) = ANS_CNT(1,J) + ANS(1,I)
   ANS_CNT(2,j) = ANS_CNT(2,J) + ANS(2,I)
C   keep track of the separate pieces also for counterterms
   do k = 1, nsplitorders
      amp_orders(k) = GETORDPOWFROMINDEX_B(k, i)
C take into account the fact that the counterterm for a given split order
C will be multiplied by the corresponding squared coupling
      if (k.eq.j) amp_orders(k) = amp_orders(k) + 2
   enddo
C this is to avoid fake non-zero contributions 
   if (abs(ans(1,I)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,j) = ans(1,I)
   if (abs(ans(2,I)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),2,j) = ans(2,I)
  endif
 enddo
C this is to avoid fake non-zero contributions 
 if (abs(ans_cnt(1,j)).lt.max_val*tiny) ans_cnt(1,j)=(0d0,0d0)
 if (abs(ans_cnt(2,j)).lt.max_val*tiny) ans_cnt(2,j)=(0d0,0d0)
enddo

C AMP_SPLIT(:) = RET_AMP_SPLIT(:)
C AMP_SPLIT_CNT(:,:,:) = RET_AMP_SPLIT_CNT(:,:,:)

 999   return
END


      recursive subroutine SBORN_AMP_VEC(P,AMP2,JAMP2,RET_AMP_SPLIT,RET_AMP_SPLIT_CNT,ANS_SUMMED,ANS_CNT,RET_SAVEAMP,ivec,IIND,ifks,FLAV_IDX)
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
      include 'has_ewsudakov.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1)
      double precision ans_summed
      double precision amp2b(%(ngraphs)d), jamp2b(0:%(ncolor)d,0:nampso)
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d)
      COMPLEX*16 ANS_CNT(2, NSPLITORDERS)
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX RET_AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      double complex ret_saveamp(ngraphs,max_bhel)
      integer ivec, ifks, IIND, FLAV_IDX

C
C VARIABLES
C
      INTEGER I,J,K
      integer nord_integrated_born
      COMPLEX*16 ANS(2,0:NSQAMPSO)
      LOGICAL KEEP_ORDER(NSQAMPSO), KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO), FIRSTTIME
      data keep_order / NSQAMPSO * .TRUE. /
      logical keep_order_born(NSQAMPSO)
      common /c_keep_order_B/ keep_order_born
      common /c_keep_order_cnt/ keep_order_cnt 
      integer ord_subtract
      data firsttime / .TRUE. /
      integer amp_orders(nsplitorders)
      double precision tiny
      parameter (tiny = 1d-12)
      double precision max_val

      logical split_type_used(nsplitorders)
      common/to_split_type_used/split_type_used
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
      integer orders_to_amp_split_pos
C
C BEGIN CODE
C
C look for orders which match the born order constraint 

amp2b(:) = 0.0
jamp2b(:,:) = 0.0
jamp2b(0,0) = %(ncolor)d

C if (firsttime) then
C   call FIRSTTIME_SETUP(firsttime)
C endif

CALL SBORN_SPLITORDERS_VEC(P,AMP2B,JAMP2B,ANS,ret_saveamp,ivec,IIND,ifks,FLAV_IDX)

C the born to be integrated
ans_summed = 0d0
max_val = 0d0

C reset the amp_split array
ret_amp_split(1:amp_split_size) = 0d0
ret_amp_split_cnt(1:amp_split_size,1:2,1:nsplitorders) = dcmplx(0d0,0d0)

do i = 1, nsqampso
 max_val = max(max_val, abs(ans(1,I)))
enddo
do i = 1, nsqampso
 if (keep_order(i)) then
    ANS_SUMMED = ANS_SUMMED + ANS(1,I)
C   keep track of the separate pieces correspoinding to different coupling combinations
    do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
    enddo
    if(abs(ans(1,i)).gt.max_val*tiny) ret_amp_split(orders_to_amp_split_pos(amp_orders)) = ans(1,i)
 endif
enddo
C this is to avoid fake non-zero contributions 
if (abs(ans_summed).lt.max_val*tiny) ans_summed=0d0

C fill the amp2 and jamp2 arrays
amp2(1:ngraphs)=amp2b(1:ngraphs)! amp2 just needs to be copyed

do i = 0, int(jamp2b(0,0))
jamp2(i)=0d0
do j = 1, nampso
c here sum all, this may be refined later
jamp2(i)=jamp2(i)+jamp2b(i,j)
enddo
enddo

%(skip_amp_cnt)s
C quantities for the counterterms
do j = 1, nsplitorders
 ans_cnt(1:2,j) = (0d0, 0d0)
 if (.not.split_type_used(j)) cycle
 do i = 1, nsqampso
  if (keep_order_cnt(j,i)) then 
   ANS_CNT(1,j) = ANS_CNT(1,J) + ANS(1,I)
   ANS_CNT(2,j) = ANS_CNT(2,J) + ANS(2,I)
C   keep track of the separate pieces also for counterterms
   do k = 1, nsplitorders
      amp_orders(k) = GETORDPOWFROMINDEX_B(k, i)
C take into account the fact that the counterterm for a given split order
C will be multiplied by the corresponding squared coupling
      if (k.eq.j) amp_orders(k) = amp_orders(k) + 2
   enddo
C this is to avoid fake non-zero contributions 
   if (abs(ans(1,I)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),1,j) = ans(1,I)
   if (abs(ans(2,I)).gt.max_val*tiny) ret_amp_split_cnt(orders_to_amp_split_pos(amp_orders),2,j) = ans(2,I)
  endif
 enddo
C this is to avoid fake non-zero contributions 
 if (abs(ans_cnt(1,j)).lt.max_val*tiny) ans_cnt(1,j)=(0d0,0d0)
 if (abs(ans_cnt(2,j)).lt.max_val*tiny) ans_cnt(2,j)=(0d0,0d0)
enddo

C AMP_SPLIT(:) = RET_AMP_SPLIT(:)
C AMP_SPLIT_CNT(:,:,:) = RET_AMP_SPLIT_CNT(:,:,:)

 999   return
END



      recursive subroutine FIRSTTIME_SETUP(firsttime)
C  
C CONSTANTS
C 
      implicit none
      include 'nexternal.inc'
      include 'has_ewsudakov.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
C  
C ARGUMENTS 
C 

C
C VARIABLES
C
      INTEGER I,J,K
      integer nord_integrated_born
      LOGICAL KEEP_ORDER(NSQAMPSO), KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO), FIRSTTIME
      data keep_order / NSQAMPSO * .TRUE. /
      logical keep_order_born(NSQAMPSO)
      common /c_keep_order_B/ keep_order_born
      common /c_keep_order_cnt/ keep_order_cnt 
      integer ord_subtract

C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
C
C BEGIN CODE
C


 do i = 1, nsqampso
C this is for the orders of the born to integrate
  do j = 1, nsplitorders
   if(GETORDPOWFROMINDEX_B(j, i) .gt. born_orders(j)) then
    keep_order(i) = .false.
    EXIT 
   endif
  enddo
C  keep_order_born = keep_order

C this is for the orders of the counterterms
  do j = 1, nsplitorders
  keep_order_cnt(j,i) = .true.
   do k = 1, nsplitorders
    if (j.eq.k) then
     ord_subtract=2
    else
     ord_subtract=0
    endif
    if(GETORDPOWFROMINDEX_B(k, i) .gt. nlo_orders(k)-ord_subtract) then
     keep_order_cnt(j,i) = .false.
     EXIT 
    endif
   enddo
  enddo

  nord_integrated_born = 0
  if (keep_order(i)) then
   nord_integrated_born = nord_integrated_born + 1
   !write(*,*) 'BORN: keeping split order ', i
  !else
   !write(*,*) 'BORN: not keeping split order ', i
  endif
 enddo
 keep_order_born = keep_order

C check that, if one include the sudakov corrections, there is at most one contribution to be integrated at LO
if (has_ewsudakov.and.nord_integrated_born.gt.1) then
 write(*,*) 'ERROR in born.f, cannot compute Sudakov EW corrections with more than one Born coupling combination to be integrated.Found', nord_integrated_born
 stop 1
endif

 do j = 1, nsplitorders
  write(*,*) 'counterterm S.O', j, ordernames(j)
  do i = 1, nsqampso
   if (keep_order_cnt(j,i)) then
    write(*,*) 'BORN: keeping split order', i
   else
    write(*,*) 'BORN: not keeping split order', i
   endif
  enddo
 enddo

 firsttime = .false.

 end



      recursive subroutine SBORN_ONEHEL(P,NHEL,HELL,ANS_SUMMED,RET_SAVEAMP)
C  
%(info_lines)s
C
C
C     Return the sum of the split orders which are required in orders.inc (BORN_ORDERS)
C     It works for a single set of helicities, passed by NHEL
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
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C 
      REAL*8 P(0:3,NEXTERNAL-1)
      INTEGER NHEL(NEXTERNAL-1)
      integer HELL
      double precision ans_summed
C
C VARIABLES
C
      INTEGER I,J,K,FLAV_IDX
      INCLUDE 'fks_info.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      COMPLEX*16 ANS(2,NSQAMPSO)
      REAL*8 borns(2,0:NSQAMPSO)
      LOGICAL KEEP_ORDER(NSQAMPSO)
      common /c_keep_order_B/ keep_order

C
C DUMMY AMPS FOR LOCALITY
C
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d,0:nampso)
      double complex ret_saveamp(%(ngraphs)d,max_bhel)

      LOGICAL KEEP_ORDER_CNT(NSPLITORDERS, NSQAMPSO)
      common /c_keep_order_cnt/ keep_order_cnt 

      integer amp_orders(nsplitorders)
      double precision tiny
      parameter (tiny = 1d-12)
      double precision max_val
      include 'ewsudakov_haslo.inc'
      double complex amp_split_ewsud(amp_split_size)
      common /to_amp_split_ewsud/ amp_split_ewsud
      double complex amp_split_ewsud_LO2(amp_split_size)
      common /to_amp_split_ewsud_LO2/ amp_split_ewsud_LO2
      integer iden
      %(den_factor_lines)s
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
C
C     FUNCTIONS
C
      integer GETORDPOWFROMINDEX_B
      integer orders_to_amp_split_pos
C
C     stuff for the LO2
      integer lo2_orders(nsplitorders)
      logical orders_equal
      external orders_equal
C
C BEGIN CODE
C
C look for orders which match the born order constraint 

amp2(:) = 0.0
jamp2(:,:) = 0.0
jamp2(0,0) = %(ncolor)d

      iden=iden_values(nfksprocess)
      FLAV_IDX=BORN_FLAVOR_INDEX_D(NFKSPROCESS)
      CALL BORN(P,NHEL,HELL,FLAV_IDX,.true.,amp2,jamp2,ANS,borns,
     $     ret_saveamp)

ans_summed = 0d0
max_val = 0d0

C reset the amp_split array
amp_split_ewsud(1:amp_split_size) = dcmplx(0d0,0d0)
amp_split_ewsud_lo2(1:amp_split_size) = dcmplx(0d0,0d0)

do i = 1, nsqampso
 max_val = max(max_val, abs(ans(1,I)))
enddo

call get_lo2_orders(lo2_orders)

do i = 1, nsqampso
    if (keep_order(i)) then
     ANS_SUMMED = ans_summed + ANS(1,I) / iden
     do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
     enddo
     !amp_split_ewsud(orders_to_amp_split_pos(amp_orders)) = ans(1,I)
     if(abs(ans(1,i)).gt.max_val*tiny) amp_split_ewsud(orders_to_amp_split_pos(amp_orders)) = ans(1,i) / iden
    endif
C the following is for the LO2
    if (has_lo2) then
     do j = 1, nsplitorders
      amp_orders(j) = GETORDPOWFROMINDEX_B(j, i)
     enddo
     if (orders_equal(amp_orders, lo2_orders)) then
      if(abs(ans(1,i)).gt.max_val*tiny) amp_split_ewsud_lo2(orders_to_amp_split_pos(amp_orders)) = ans(1,i) / iden
     endif
    endif
enddo

C this is to avoid fake non-zero contributions 
if (abs(ans_summed).lt.max_val*tiny) ans_summed=0d0

  return
END



recursive subroutine SBORN_SPLITORDERS(P1,AMP2,JAMP2,ANS,RET_SAVEAMP)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P1(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      IMPLICIT NONE
C  
C CONSTANTS
C  
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1)
      Double Precision amp2(ngraphs), jamp2(0:%(ncolor)d,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
C  
C LOCAL VARIABLES 
C  
       INTEGER IHEL,IDEN,i,j,jj,glu_ij,FLAV_IDX
       INCLUDE 'fks_info.inc'
      REAL*8 borns(2,0:NSQAMPSO)
      COMPLEX*16 BORNTILDE
      LOGICAL DO_TRY(%(nconfs)d)
      DATA DO_TRY /%(nconfs)d*.true./
      COMPLEX*16 T(2,NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
%(den_factor_lines)s
%(ij_lines)s
C  
C GLOBAL VARIABLES
C   
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/goodhel
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision savemom(nexternal-1,2)
      common/to_savemom/savemom
      integer skip(%(nconfs)d)
      common/cBorn/skip
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      INTEGER CALCULATED_BORN_FLAVOR
      COMMON/CCALCULATEDBORNFLAVOR/CALCULATED_BORN_FLAVOR
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      logical cond_ij
      LOGICAL BORN_CACHE_OK
      INTEGER BORN_CACHE_NFKS
      COMMON /C_BORN_CACHE/ BORN_CACHE_OK, BORN_CACHE_NFKS
      COMPLEX*16 BORN_CACHE_ANS(2,0:NSQAMPSO)
      SAVE BORN_CACHE_ANS
      LOGICAL CHECK_BORN_AMPS, BORN_CHECKS_AMPS
      COMMON /C_BORN_AMPS_CHECK/ CHECK_BORN_AMPS, BORN_CHECKS_AMPS
      DOUBLE PRECISION SAVEMOM4(0:3,NEXTERNAL-1)
      DOUBLE COMPLEX SAVED_COUP(%(ncoup_check)d)
      SAVE SAVEMOM4, SAVED_COUP
C     gscale: the strong coupling SAVED_G of the cached amplitudes,
C     and the powers RPOW(K) = (G/SAVED_G)**K used by BORN_GSCALE
      INTEGER MAXQCDPOW
      PARAMETER (MAXQCDPOW=%(maxqcdpow)d)
      LOGICAL DO_GSCALE
      PARAMETER (DO_GSCALE=%(born_gscale)s)
      DOUBLE PRECISION GSCALE_TOL
      PARAMETER (GSCALE_TOL=1D-12)
      DOUBLE PRECISION SAVED_G, RG, RPOW(0:MAXQCDPOW)
      LOGICAL COUP_CHANGED, GSCALED
      SAVE SAVED_G
      DATA SAVED_G /0D0/
      DOUBLE COMPLEX SAVEAMP(NGRAPHS,MAX_BHEL)
      COMMON /TO_SAVEAMP/ SAVEAMP
      DOUBLE PRECISION CACHE_AMP2(NGRAPHS), CACHE_JAMP2(0:%(ncolor)d,0:NAMPSO)
      COMMON /TO_AMPS_BORN/ CACHE_AMP2, CACHE_JAMP2
      INCLUDE 'coupl.inc'
## if(density) {
C     the projector W of the density legs (density_info.inc), and the
C     one the cached result was computed with
      include "density_info.inc"
      LOGICAL BORN_CACHE_WON
      COMPLEX*16 BORN_CACHE_W(N_COMB_B,N_COMB_B)
      SAVE BORN_CACHE_WON, BORN_CACHE_W
      DATA BORN_CACHE_WON /.FALSE./
## }
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(nfksprocess)
      FLAV_IDX=BORN_FLAVOR_INDEX_D(NFKSPROCESS)
      IF (CALCULATEDBORN .AND.
     $    CALCULATED_BORN_FLAVOR.NE.FLAV_IDX) CALCULATEDBORN=.FALSE.
      glu_ij = ij_values(nfksprocess)
C     set_ren_scale (or sreal_deg) kept the cached amplitudes instead of
C     discarding them: discard them here unless the momenta are exactly
C     the ones they were computed with, and the couplings of the Born
C     too, or differ from them only through alpha_S (gscale below)
      if (calculatedBorn .and. check_born_amps) then
         coup_changed=.false.
%(coup_check_lines)s
         do j=1,nexternal-1
            do i=0,3
               if (p1(i,j).ne.savemom4(i,j)) calculatedBorn=.false.
            enddo
         enddo
         if (calculatedBorn .and. coup_changed) then
C     gscale: same momenta, other couplings. If only alpha_S
C     changed (set_alphaS, e.g. the Born of the MC counterterm
C     at the coupling of the real emission), every coupling
C     changed by RPOW(n), n its QCD order: then rescale each
C     cached amplitude by RPOW(n), n its own QCD order (each
C     split order gets its power), instead of recomputing
            gscaled=do_gscale .and. saved_g.ne.0d0
            if (gscaled) then
               rg=g/saved_g
               rpow(0)=1d0
               do i=1,maxqcdpow
                  rpow(i)=rpow(i-1)*rg
               enddo
%(coup_gscale_lines)s
            endif
            if (gscaled) then
               call born_gscale(rpow,born_cache_ans)
%(coup_record_lines)s
               saved_g=g
            else
               calculatedBorn=.false.
            endif
         endif
      endif
      check_born_amps=.false.
      IF (CALCULATEDBORN) THEN
         IF (ANY(P1.NE.SAVEMOM4)) CALCULATEDBORN=.FALSE.
      ENDIF
      IF (.NOT.CALCULATEDBORN) THEN
         BORN_CACHE_OK=.FALSE.
         SAVEMOM4(:,:)=P1(:,:)
         DO J=1,NEXTERNAL-1
            SAVEMOM(J,1)=P1(0,J)
            SAVEMOM(J,2)=P1(3,J)
         ENDDO
%(coup_record_lines)s
         SAVED_G=G
         SAVEAMP(:,:)=(0D0,0D0)
      ENDIF
## if(density) {
C     the cached result is that of the projector it was computed with
      CALL DENSITY_W_INIT()
      IF (DENS_W_ON.NEQV.BORN_CACHE_WON) BORN_CACHE_OK=.FALSE.
      IF (DENS_W_ON.AND.BORN_CACHE_WON) THEN
        IF (ANY(DENS_W.NE.BORN_CACHE_W)) BORN_CACHE_OK=.FALSE.
      ENDIF
## }
      IF (CALCULATEDBORN.AND.BORN_CACHE_OK.AND.
     $    NFKSPROCESS.EQ.BORN_CACHE_NFKS) THEN
         ANS(:,:)=BORN_CACHE_ANS(:,:)
         AMP2(:)=CACHE_AMP2(:)
         JAMP2(:,:)=CACHE_JAMP2(:,:)
         RET_SAVEAMP(:,:)=SAVEAMP(:,:)
         RETURN
      ENDIF
## if(density) {
C     Projected on the density legs (DENS_W_ON): Tr(W rho) instead of the
C     sum over their helicities (W = 1), from the amplitudes of every
C     helicity (BORN_PROJECTED). The Born providers keep this branch: their
C     copy of this routine starts again here (born_support.py).
      IF (DENS_W_ON) THEN
        CALL BORN_PROJECTED(P1,FLAV_IDX,AMP2,JAMP2,ANS)
        DO I=1,NSQAMPSO
          ANS(1,I)=ANS(1,I)/DBLE(IDEN)
          ANS(2,I)=ANS(2,I)/DBLE(IDEN)
          ANS(1,0)=ANS(1,0)+ANS(1,I)
          ANS(2,0)=ANS(2,0)+ANS(2,I)
        ENDDO
      ELSE
## }
      if(DO_TRY(nFKSprocess)) then
        call SBORN_SPLITORDERS_NTRY(P1,AMP2,JAMP2,ANS,RET_SAVEAMP,DO_TRY(nFKSprocess))
      else
      DO JJ=1,NGRAPHS
          amp2(jj)=0d0
      ENDDO
      DO I=0,NAMPSO
      DO JJ=1,int(jamp2(0,0))
          jamp2(jj,I)=0d0
      ENDDO
      ENDDO
      if (calculatedBorn) then
         do j=1,nexternal-1
            if (savemom(j,1).ne.p1(0,j) .or. savemom(j,2).ne.p1(3,j)) then
               calculatedBorn=.false.
               write (*,*) "momenta not the same in Born"
	       stop
            endif
         enddo
      endif
      if (.not.calculatedBorn) then
         do j=1,nexternal-1
            savemom(j,1)=p1(0,j)
            savemom(j,2)=p1(3,j)
         enddo
         ret_saveamp(:,:) = (0d0,0d0)
      endif
      DO I=0,NSQAMPSO
          ANS(1,I) = 0D0
          ANS(2,I) = 0D0
      ENDDO
      DO IHEL=1,NCOMB
        ! the following lines are to avoid segfaults when glu_ij=0
        cond_ij=skip(nfksprocess).eq.0
        if (.not.cond_ij) cond_ij=cond_ij.or.nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1)
        !if (nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1).or.skip(nfksprocess).eq.0) then
        if (cond_ij) then
          IF ((GOODHEL(IHEL,nFKSprocess) .OR. GOODHEL(IHEL+SKIP(nFKSprocess),nFKSprocess)) ) THEN
            CALL BORN(P1,NHEL(1,IHEL),IHEL,FLAV_IDX,.false.,AMP2,
     $           JAMP2,T,borns,ret_saveamp)
            DO I=1,NSQAMPSO
                ANS(1,I)=ANS(1,I)+T(1,I)
                ANS(2,I)=ANS(2,I)+T(2,I)
            ENDDO
	  ENDIF
        ENDIF
      ENDDO
      DO I=1,NSQAMPSO
      ANS(1,I)=ANS(1,I)/DBLE(IDEN)
      ANS(2,I)=ANS(2,I)/DBLE(IDEN)
      ANS(1,0)=ANS(1,0)+ANS(1,I)
      ANS(2,0)=ANS(2,0)+ANS(2,I)
      ENDDO
      calculatedBorn=.true.
      CALCULATED_BORN_FLAVOR=FLAV_IDX
      endif
## if(density) {
      ENDIF
## }
      CALCULATEDBORN=.TRUE.
      CALCULATED_BORN_FLAVOR=FLAV_IDX
      BORN_CACHE_ANS(:,:)=ANS(:,:)
      CACHE_AMP2(:)=AMP2(:)
      CACHE_JAMP2(:,:)=JAMP2(:,:)
      BORN_CACHE_NFKS=NFKSPROCESS
      BORN_CACHE_OK=.TRUE.
      RET_SAVEAMP(:,:)=SAVEAMP(:,:)
## if(density) {
      BORN_CACHE_WON=DENS_W_ON
      IF (DENS_W_ON) BORN_CACHE_W(:,:)=DENS_W(:,:)
## }
      END



      SUBROUTINE BORN_GSCALE(RPOW,CACHE_ANS)
C
%(info_lines)s
C
C Rescales what the Born keeps from its last evaluation, at the
C strong coupling G0, to the strong coupling G (gscale), with
C RPOW(K) = (G/G0)**K. Each saved amplitude (all helicities)
C is rescaled by RPOW(AMPQCD), AMPQCD its QCD order. If the
C cached scalar SBORN result CACHE_ANS and
C AMP2/JAMP2 are those of these amplitudes (BORN_CACHE_OK),
C they are rescaled too, each split order with its own power:
C the squared split order K by RPOW(SQSOQCD(K)), the JAMP2 of
C the amplitude split order M by RPOW(2*AMPSOQCD(M)).
C Otherwise, or if a split order has no single QCD power
C (GSCALE_FAST false), BORN_CACHE_OK is set to false and SBORN
C redoes the colour sums from the rescaled amplitudes.
%(process_lines)s
C
      IMPLICIT NONE
C
C CONSTANTS
C
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
      INTEGER    NCOLOR, NCF
      PARAMETER (NCOLOR=%(ncolor)d, NCF=NCOLOR*(NCOLOR+1)/2)
      INTEGER MAXQCDPOW
      PARAMETER (MAXQCDPOW=%(maxqcdpow)d)
C
C ARGUMENTS
C
      DOUBLE PRECISION RPOW(0:MAXQCDPOW)
      COMPLEX*16 CACHE_ANS(2,0:NSQAMPSO)
C
C LOCAL VARIABLES
C
      INTEGER I,J,K
      INTEGER AMPQCD(NGRAPHS), AMPSOQCD(NAMPSO), SQSOQCD(NSQAMPSO)
      LOGICAL GSCALE_FAST
C
C GLOBAL VARIABLES
C
      double complex saveamp(ngraphs,max_bhel)
      common/to_saveamp/saveamp
      Double Precision amp2(ngraphs), jamp2(0:ncolor,0:nampso)
      common/to_amps_born/  amp2,       jamp2
      LOGICAL BORN_CACHE_OK
      INTEGER BORN_CACHE_NFKS
      COMMON /C_BORN_CACHE/ BORN_CACHE_OK, BORN_CACHE_NFKS
%(gscale_data_lines)s
C ----------
C BEGIN CODE
C ----------
      DO I=1,NGRAPHS
        IF (AMPQCD(I).NE.0) SAVEAMP(I,:)=SAVEAMP(I,:)*RPOW(AMPQCD(I))
      ENDDO
      IF (.NOT.(BORN_CACHE_OK.AND.GSCALE_FAST)) THEN
        BORN_CACHE_OK=.FALSE.
        RETURN
      ENDIF
      DO I=1,NGRAPHS
        AMP2(I)=AMP2(I)*RPOW(2*AMPQCD(I))
      ENDDO
      DO J=1,NAMPSO
        DO I=1,NCOLOR
          JAMP2(I,J)=JAMP2(I,J)*RPOW(2*AMPSOQCD(J))
        ENDDO
      ENDDO
      CACHE_ANS(:,0)=(0D0,0D0)
      DO K=1,NSQAMPSO
        CACHE_ANS(:,K)=CACHE_ANS(:,K)*RPOW(SQSOQCD(K))
        CACHE_ANS(:,0)=CACHE_ANS(:,0)+CACHE_ANS(:,K)
      ENDDO
      END


recursive subroutine SBORN_SPLITORDERS_VEC(P1,AMP2,JAMP2,ANS,RET_SAVEAMP,IVEC,IIND,IFKS,FLAV_IDX)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P1(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      use driver_vec
      IMPLICIT NONE
C  
C CONSTANTS
C  
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1)
      Double Precision amp2(ngraphs), jamp2(0:%(ncolor)d,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
       integer ivec,ifks,IIND,FLAV_IDX
C  
C LOCAL VARIABLES 
C  
       INTEGER IHEL,IDEN,i,j,jj,glu_ij
      INCLUDE 'fks_info.inc'
      REAL*8 borns(2,0:NSQAMPSO)
      COMPLEX*16 BORNTILDE
      LOGICAL DO_TRY(%(nconfs)d)
      DATA DO_TRY /%(nconfs)d*.true./
      COMPLEX*16 T(2,NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
%(den_factor_lines)s
%(ij_lines)s
C  
C GLOBAL VARIABLES
C   
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/goodhel
      double complex ret_saveamp(ngraphs,max_bhel)
      integer skip(%(nconfs)d)
      common/cBorn/skip
      logical cond_ij
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(ifks)
      glu_ij = ij_values(ifks)
C      if(DO_TRY(ifks)) then
C        call SBORN_SPLITORDERS_NTRY_VEC(P1,AMP2,JAMP2,ANS,RET_SAVEAMP,DO_TRY(ifks),IVEC,IFKS,FLAV_IDX)
C      else
      DO JJ=1,NGRAPHS
          amp2(jj)=0d0
      ENDDO
      DO I=0,NAMPSO
      DO JJ=1,int(jamp2(0,0))
          jamp2(jj,I)=0d0
      ENDDO
      ENDDO
      nhel_vec(1:nexternal-1,1:ncomb,iind) = nhel(:,:)
C      if (calculatedBorn) then
C         do j=1,nexternal-1
C            if (savemom(j,1).ne.p1(0,j) .or. savemom(j,2).ne.p1(3,j)) then
C               calculatedBorn=.false.
C               write (*,*) "momenta not the same in Born"
C	       stop
C            endif
C         enddo
C      endif
C      if (.not.calculatedBorn) then
C         do j=1,nexternal-1
C            savemom(j,1)=p1(0,j)
C            savemom(j,2)=p1(3,j)
C         enddo
         ret_saveamp(:,:) = (0d0,0d0)
C      endif
      DO I=0,NSQAMPSO
          ANS(1,I) = 0D0
          ANS(2,I) = 0D0
      ENDDO
      DO IHEL=1,NCOMB
        ! the following lines are to avoid segfaults when glu_ij=0
        cond_ij=skip(ifks).eq.0
        if (.not.cond_ij) cond_ij=cond_ij.or.nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1)
        !if (nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1).or.skip(ifks).eq.0) then
        if (cond_ij) then
          IF ((GOODHEL(IHEL,ifks) .OR. GOODHEL(IHEL+SKIP(ifks),ifks)) ) THEN
            CALL BORN_VEC(P1,NHEL_VEC(1,IHEL,iind),IHEL,FLAV_IDX,
     $           .false.,AMP2,JAMP2,T,borns,ret_saveamp,ivec,ifks)
            DO I=1,NSQAMPSO
                ANS(1,I)=ANS(1,I)+T(1,I)
                ANS(2,I)=ANS(2,I)+T(2,I)
            ENDDO
	  ENDIF
        ENDIF
      ENDDO
      DO I=1,NSQAMPSO
      ANS(1,I)=ANS(1,I)/DBLE(IDEN)
      ANS(2,I)=ANS(2,I)/DBLE(IDEN)
      ANS(1,0)=ANS(1,0)+ANS(1,I)
      ANS(2,0)=ANS(2,0)+ANS(2,I)
      ENDDO
C      calculatedBorn=.true.
C      endif
      END


      recursive subroutine SBORN_SPLITORDERS_NTRY(P1,AMP2,JAMP2,ANS,RET_SAVEAMP,DO_TRY)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P1(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      use driver_vec
      IMPLICIT NONE
C  
C CONSTANTS
C  
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1)
      Double Precision amp2(ngraphs), jamp2(0:%(ncolor)d,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
C  
C LOCAL VARIABLES 
C  
      INTEGER IHEL,IDEN,i,j,jj,glu_ij,FLAV_IDX
      INCLUDE 'fks_info.inc'
      LOGICAL DO_TRY
      REAL*8 borns(2,0:NSQAMPSO)
      COMPLEX*16 BORNTILDE
      integer max_try
      data max_try /20/
      INTEGER NTRY(%(nconfs)d)
      DATA NTRY /%(nconfs)d*0/
      COMPLEX*16 T(2,NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
%(den_factor_lines)s
%(ij_lines)s
C  
C GLOBAL VARIABLES
C   
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/goodhel
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision savemom(nexternal-1,2)
      common/to_savemom/savemom
      integer skip(%(nconfs)d)
      common/cBorn/skip
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      logical cond_ij
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(nfksprocess)
      FLAV_IDX=BORN_FLAVOR_INDEX_D(NFKSPROCESS)
      glu_ij = ij_values(nfksprocess)
      do i=1, driver_vector_size
            nhel_vec(:,1:NCOMB,i)=nhel(:,:)
      enddo
      NTRY(nFKSprocess)=NTRY(nFKSprocess)+1
      if (glu_ij.eq.0) then
            skip(nfksprocess)=0
      else
            skip(nFKSprocess)=1			 
            do while(nhel(glu_ij ,skip(nFKSprocess)).ne.-NHEL(GLU_IJ ,1))
                  skip(nFKSprocess)=skip(nFKSprocess)+1
            enddo
            skip(nFKSprocess)=skip(nFKSprocess)-1
      endif
      DO JJ=1,NGRAPHS
          amp2(jj)=0d0
      ENDDO
      DO I=0,NAMPSO
      DO JJ=1,int(jamp2(0,0))
          jamp2(jj,I)=0d0
      ENDDO
      ENDDO
      if (calculatedBorn) then
         do j=1,nexternal-1
            if (savemom(j,1).ne.p1(0,j) .or. savemom(j,2).ne.p1(3,j)) then
               calculatedBorn=.false.
               write (*,*) "momenta not the same in Born"
	       stop
            endif
         enddo
      endif
      if (.not.calculatedBorn) then
         do j=1,nexternal-1
            savemom(j,1)=p1(0,j)
            savemom(j,2)=p1(3,j)
         enddo
         ret_saveamp(:,:) = (0d0,0d0)
      endif
      DO I=0,NSQAMPSO
          ANS(1,I) = 0D0
          ANS(2,I) = 0D0
      ENDDO
      DO IHEL=1,NCOMB
        ! the following lines are to avoid segfaults when glu_ij=0
        cond_ij=skip(nfksprocess).eq.0
        if (.not.cond_ij) cond_ij=cond_ij.or.nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1)
        !if (nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1).or.skip(nfksprocess).eq.0) then
        if (cond_ij) then
          IF ((GOODHEL(IHEL,nFKSprocess) .OR. GOODHEL(IHEL+SKIP(nFKSprocess),nFKSprocess) .OR. NTRY(nFKSprocess) .LT. 2) ) THEN
            CALL BORN(P1,NHEL(1,IHEL),IHEL,FLAV_IDX,.false.,AMP2,
     $           JAMP2,T,borns,ret_saveamp)
            DO I=1,NSQAMPSO
                ANS(1,I)=ANS(1,I)+T(1,I)
                ANS(2,I)=ANS(2,I)+T(2,I)
            ENDDO
            if ( borns(1,0).ne.0d0 .AND. .NOT. GOODHEL(IHEL,nFKSprocess) ) then
              GOODHEL(IHEL,nFKSprocess)=.TRUE.
            endif
            if ( borns(2,0).ne.0d0 .AND. .NOT. GOODHEL(IHEL+SKIP(nFKSprocess),nFKSprocess) ) then
              GOODHEL(IHEL+SKIP(nFKSprocess),nFKSprocess)=.TRUE.
            endif
	  ENDIF
        ENDIF
      ENDDO
      DO I=1,NSQAMPSO
      ANS(1,I)=ANS(1,I)/DBLE(IDEN)
      ANS(2,I)=ANS(2,I)/DBLE(IDEN)
      ANS(1,0)=ANS(1,0)+ANS(1,I)
      ANS(2,0)=ANS(2,0)+ANS(2,I)
      ENDDO
      calculatedBorn=.true.
      if(ntry(nFKSprocess).ge.max_try) then
            DO_TRY=.FALSE.
      endif
      END


      recursive subroutine SBORN_SPLITORDERS_NTRY_VEC(P1,AMP2,JAMP2,ANS,RET_SAVEAMP,DO_TRY,IVEC,IFKS,FLAV_IDX)
C  
%(info_lines)s
C
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C AND HELICITIES
C FOR THE POINT IN PHASE SPACE P1(0:3,NEXTERNAL-1)
C  
%(process_lines)s
C
      IMPLICIT NONE
C  
C CONSTANTS
C  
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      INTEGER NGRAPHS
      PARAMETER (NGRAPHS=   %(ngraphs)d)
C  
C ARGUMENTS 
C  
      REAL*8 P1(0:3,NEXTERNAL-1)
      Double Precision amp2(ngraphs), jamp2(0:%(ncolor)d,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
      INTEGER IVEC,IFKS,FLAV_IDX
C  
C LOCAL VARIABLES 
C  
       INTEGER IHEL,IDEN,i,j,jj,glu_ij
      INCLUDE 'fks_info.inc'
      LOGICAL DO_TRY
      REAL*8 borns(2,0:NSQAMPSO)
      COMPLEX*16 BORNTILDE
      integer max_try
      data max_try /20/
      INTEGER NTRY(%(nconfs)d)
      DATA NTRY /%(nconfs)d*0/
      COMPLEX*16 T(2,NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
%(den_factor_lines)s
%(ij_lines)s
C  
C GLOBAL VARIABLES
C   
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/goodhel
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision savemom(nexternal-1,2)
      common/to_savemom/savemom
      integer skip(%(nconfs)d)
      common/cBorn/skip
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      logical cond_ij
C ----------
C BEGIN CODE
C ----------
      iden=iden_values(IFKS)
      glu_ij = ij_values(IFKS)
      NTRY(IFKS)=NTRY(ifks)+1
      if (glu_ij.eq.0) then
            skip(ifks)=0
      else
            skip(ifks)=1			 
            do while(nhel(glu_ij ,skip(ifks)).ne.-NHEL(GLU_IJ ,1))
                  skip(ifks)=skip(ifks)+1
            enddo
            skip(ifks)=skip(ifks)-1
      endif
      DO JJ=1,NGRAPHS
          amp2(jj)=0d0
      ENDDO
      DO I=0,NAMPSO
      DO JJ=1,int(jamp2(0,0))
          jamp2(jj,I)=0d0
      ENDDO
      ENDDO
C      if (calculatedBorn) then
C         do j=1,nexternal-1
C            if (savemom(j,1).ne.p1(0,j) .or. savemom(j,2).ne.p1(3,j)) then
C               calculatedBorn=.false.
C               write (*,*) "momenta not the same in Born"
C	       stop
C            endif
C         enddo
C      endif
C      if (.not.calculatedBorn) then
C         do j=1,nexternal-1
C            savemom(j,1)=p1(0,j)
C            savemom(j,2)=p1(3,j)
C         enddo
         ret_saveamp(:,:) = (0d0,0d0)
C      endif
      DO I=0,NSQAMPSO
          ANS(1,I) = 0D0
          ANS(2,I) = 0D0
      ENDDO
      DO IHEL=1,NCOMB
        ! the following lines are to avoid segfaults when glu_ij=0
        cond_ij=skip(ifks).eq.0
        if (.not.cond_ij) cond_ij=cond_ij.or.nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1)
        !if (nhel(glu_ij,ihel).EQ.NHEL(GLU_IJ,1).or.skip(ifks).eq.0) then
        if (cond_ij) then
          IF ((GOODHEL(IHEL,ifks) .OR. GOODHEL(IHEL+SKIP(ifks),ifks) .OR. NTRY(ifks) .LT. 2) ) THEN
            CALL BORN_VEC(P1,NHEL(1,IHEL),IHEL,FLAV_IDX,.false.,
     $           AMP2,JAMP2,T,borns,ret_saveamp,ivec,ifks)
            DO I=1,NSQAMPSO
                ANS(1,I)=ANS(1,I)+T(1,I)
                ANS(2,I)=ANS(2,I)+T(2,I)
            ENDDO
            if ( borns(1,0).ne.0d0 .AND. .NOT. GOODHEL(IHEL,ifks) ) then
              GOODHEL(IHEL,ifks)=.TRUE.
            endif
            if ( borns(2,0).ne.0d0 .AND. .NOT. GOODHEL(IHEL+SKIP(ifks),ifks) ) then
              GOODHEL(IHEL+SKIP(ifks),ifks)=.TRUE.
            endif
	  ENDIF
        ENDIF
      ENDDO
      DO I=1,NSQAMPSO
      ANS(1,I)=ANS(1,I)/DBLE(IDEN)
      ANS(2,I)=ANS(2,I)/DBLE(IDEN)
      ANS(1,0)=ANS(1,0)+ANS(1,I)
      ANS(2,0)=ANS(2,0)+ANS(2,I)
      ENDDO
C      calculatedBorn=.true.
      if(ntry(ifks).ge.max_try) then
            DO_TRY=.FALSE.
      endif
      END
       
       
      recursive subroutine BORN(P,NHEL,HELL,FLAV_IDX,
     $     force_ijglu_zero,amp2,jamp2,ANS,borns,ret_saveamp)
C  
%(info_lines)s
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C FOR THE POINT WITH EXTERNAL LINES W(0:6,NEXTERNAL-1)

%(process_lines)s
C  
      USE ALOHA_OBJECT
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS,    NEIGEN 
      PARAMETER (NGRAPHS=   %(ngraphs)d,NEIGEN=  1) 
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d) 
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      include "nexternal.inc"
      include "born_nhel.inc"
      include "coupl.inc"
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL-1),borns(2,0:NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1), HELL, FLAV_IDX
      logical force_ijglu_zero
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d,0:nampso)
      COMPLEX*16 ANS(2,NSQAMPSO)
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N,ihel,back_hel,glu_ij
      INTEGER IC(NEXTERNAL-1),nmo
      parameter (nmo=nexternal-1)
      data ic /nmo*1/
      INTEGER FLAVOR(NEXTERNAL-1)
      INTEGER CF(NCOLOR*(NCOLOR+1)/2)
      INTEGER CF_INDEX, DENOM   
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO), jamph(2, ncolor,nampso)
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
%(flavor_mask_decl)s
C  
C GLOBAL VARIABLES
C  
C      common/to_amps_born/  amp2,       jamp2
      double complex saveamp(ngraphs,max_bhel)
      common/to_saveamp/saveamp
      double complex ret_saveamp(ngraphs,max_bhel)
      integer skip(%(nconfs)d)
      common/cBorn/skip
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      INTEGER CALCULATED_BORN_FLAVOR
      COMMON/CCALCULATEDBORNFLAVOR/CALCULATED_BORN_FLAVOR
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer step_hel
      logical cond_ij
      LOGICAL BORN_CACHE_OK
      INTEGER BORN_CACHE_NFKS
      COMMON /C_BORN_CACHE/ BORN_CACHE_OK, BORN_CACHE_NFKS

C
C FUNCTION
C
      INTEGER SQSOINDEXB
C     squared split-order index of each amplitude-order pair (M,N),
C     filled on the first call: it depends only on the process
      INTEGER SQSO_MN(NAMPSO,NAMPSO)
      LOGICAL SQSO_MN_SET
      SAVE SQSO_MN, SQSO_MN_SET
      DATA SQSO_MN_SET /.FALSE./

%(ij_lines)s
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      IF (FORCE_IJGLU_ZERO) BORN_CACHE_OK=.FALSE.
      IF (.NOT.SQSO_MN_SET) THEN
        DO I = 1, NAMPSO
          DO J = 1, NAMPSO
            SQSO_MN(I,J) = SQSOINDEXB(I,J)
          ENDDO
        ENDDO
        SQSO_MN_SET = .TRUE.
      ENDIF
      jamp(:,:) = (0d0,0d0)
! For a massive father (glu_ij=0), only one JAMPH row is filled.
! Its unused spin interference must not retain another sector's values.
      jamph(:,:,:) = (0d0,0d0)
      borns(:,:) =0d0
      ans(:,:) = (0d0, 0d0)
      FLAVOR(:) = 1

C     A saved Born amplitude is valid only for the selected physical row.
      IF (CALCULATEDBORN .AND.
     $    CALCULATED_BORN_FLAVOR.NE.FLAV_IDX) CALCULATEDBORN=.FALSE.

      glu_ij = ij_values(nfksprocess)
      if (force_ijglu_zero) glu_ij = 0
      if (glu_ij.ne.0) then
        back_hel = nhel(glu_ij)
        if (back_hel.ne.0) then
          step_hel=-2*back_hel
        else
          step_hel=1
        endif
      else
        back_hel=0
        step_hel=1
      endif
      DO IHEL=back_hel,-back_hel,step_hel
        if (glu_ij.ne.0) then
          cond_ij=IHEL.EQ.back_hel.OR.NHEL(GLU_IJ).NE.0
        else
          cond_ij=IHEL.EQ.back_hel 
        endif
        IF (cond_ij) THEN
        if (glu_ij.ne.0) then
          if (nhel(glu_ij).ne.0) nhel(glu_ij) = ihel
        endif
        if (.not. calculatedBorn) then
%(flavor_mask_setup)s
        if(ihel.eq.back_hel)then
          saveamp(:,hell) = 0d0
        elseif(ihel.eq.-back_hel)then
          saveamp(:,hell+skip(nFKSprocess)) = 0d0
        else
          write(*,*) "ERROR #1 in born.f"
          stop
        endif
%(helas_calls)s
        do i=1,ngraphs
          if(ihel.eq.back_hel)then
            saveamp(i,hell)=amp(i)
            ret_saveamp(i,hell) = amp(i)
          elseif(ihel.eq.-back_hel)then
            saveamp(i,hell+skip(nFKSprocess))=amp(i)
            ret_saveamp(i,hell+skip(nFKSprocess)) = amp(i)
          else
            write(*,*) "ERROR #1 in born.f"
            stop
          endif
        enddo
        elseif (calculatedBorn) then
        do i=1,ngraphs
          if(ihel.eq.back_hel)then
            amp(i)=saveamp(i,hell)
            ret_saveamp(i,hell) = saveamp(i,hell)
          elseif(ihel.eq.-back_hel)then
            amp(i)=saveamp(i,hell+skip(nFKSprocess))
            ret_saveamp(i,hell+skip(nFKSprocess)) = saveamp(i,hell+skip(nFKSprocess))
          else
            write(*,*) "ERROR #1 in born.f"
            stop
          endif
        enddo
C        ret_saveamp(:,:) = saveamp(:,:)
        endif
%(jamp_lines)s
	DO M = 1, NAMPSO
        CF_INDEX = 0
        DO I = 1, NCOLOR
          ZTEMP = (0.D0,0.D0)
          DO J = I, NCOLOR
            CF_INDEX = CF_INDEX + 1
            ZTEMP = ZTEMP + CF(CF_INDEX)*JAMP(J,M)
          ENDDO
	      DO N = 1, NAMPSO
              BORNS(2-(1+back_hel*ihel)/2,SQSO_MN(M,N))=BORNS(2-(1+back_hel*ihel)/2,SQSO_MN(M,N))+ZTEMP*DCONJG(JAMP(I,N))   
          ENDDO
        ENDDO
    ENDDO
        Do I = 1, NGRAPHS
          amp2(i)=amp2(i)+amp(i)*dconjg(amp(i))
        Enddo
        do J = 1,NAMPSO
        Do I = 1, NCOLOR
          Jamp2(i,J)=Jamp2(i,J)+Jamp(i,J)*dconjg(Jamp(i,J))
          Jamph(2-(1+back_hel*ihel)/2,i,J)=Jamp(i,J)
        Enddo
        ENDDO
      endif
      Enddo
      borns(:,:) = borns(:,:)/DENOM
      do i = 1, nsqampso
      borns(1,0)=borns(1,0)+borns(1,i)
      borns(2,0)=borns(2,0)+borns(2,i)
      ans(1,i) = borns(1,i) + borns(2,i)
      enddo
C     Spin-correlated Born: accumulate each (M,N) pair in a register,
C     starting from ANS(2,K), so each squared order K receives the same
C     additions in the same order as an element-wise accumulation.
      DO M = 1, NAMPSO
      DO N = 1, NAMPSO
      ZTEMP = ANS(2,SQSO_MN(M,N))
      CF_INDEX = 0
      DO I = 1, NCOLOR
        DO J = I, NCOLOR
          CF_INDEX = CF_INDEX +1
          ZTEMP = ZTEMP + CF(CF_INDEX)*(JAMPH(2,J,M)*DCONJG(JAMPH(1,I,N))+JAMPH(2,I,M)*DCONJG(JAMPH(1,J,N)))
        ENDDO
      ENDDO
      ANS(2,SQSO_MN(M,N)) = ZTEMP
      ENDDO
      ENDDO
      ANS(2,:) = ANS(2,:)/(2d0*DENOM)
      if (glu_ij.ne.0) nhel(glu_ij) = back_hel
      CALCULATED_BORN_FLAVOR=FLAV_IDX
      END



      recursive subroutine BORN_VEC(P,NHEL,HELL,FLAV_IDX,
     $     force_ijglu_zero,amp2,jamp2,ANS,borns,ret_saveamp,ivec,ifks)
C  
%(info_lines)s
C RETURNS AMPLITUDE SQUARED SUMMED/AVG OVER COLORS
C FOR THE POINT WITH EXTERNAL LINES W(0:6,NEXTERNAL-1)

%(process_lines)s
C  
      USE COUPLINGS
      USE ALOHA_OBJECT
      IMPLICIT NONE
C  
C CONSTANTS
C  
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS,    NEIGEN 
      PARAMETER (NGRAPHS=   %(ngraphs)d,NEIGEN=  1) 
      INTEGER    NWAVEFUNCS, NCOLOR
      PARAMETER (NWAVEFUNCS=%(nwavefuncs)d, NCOLOR=%(ncolor)d) 
      REAL*8     ZERO
      PARAMETER (ZERO=0D0)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      include "nexternal.inc"
      include "born_nhel.inc"
      include "coupl.inc"
C  
C ARGUMENTS 
C  
      REAL*8 P(0:3,NEXTERNAL-1),borns(2,0:NSQAMPSO)
      INTEGER NHEL(NEXTERNAL-1), HELL, FLAV_IDX
      logical force_ijglu_zero
      Double Precision amp2(%(ngraphs)d), jamp2(0:%(ncolor)d,0:nampso)
      COMPLEX*16 ANS(2,NSQAMPSO)
      integer ivec,ifks
C  
C LOCAL VARIABLES 
C  
      INTEGER I,J,M,N,ihel,back_hel,glu_ij
      INTEGER IC(NEXTERNAL-1),nmo
      parameter (nmo=nexternal-1)
      data ic /nmo*1/
      INTEGER FLAVOR(NEXTERNAL-1)
      INTEGER CF(NCOLOR*(NCOLOR+1)/2)
      INTEGER CF_INDEX, DENOM   
      COMPLEX*16 ZTEMP, AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO),
     $     jamph(2,ncolor,nampso)
      type(aloha) W(NWAVEFUNCS)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
%(flavor_mask_decl)s
C  
C GLOBAL VARIABLES
C  
      double complex ret_saveamp(ngraphs,max_bhel)
      integer skip(%(nconfs)d)
      common/cBorn/skip
      integer step_hel
      logical cond_ij

C
C FUNCTION
C
      INTEGER SQSOINDEXB
C     squared split-order index of each amplitude-order pair (M,N),
C     filled on the first call: it depends only on the process
      INTEGER SQSO_MN(NAMPSO,NAMPSO)
      LOGICAL SQSO_MN_SET
      SAVE SQSO_MN, SQSO_MN_SET
      DATA SQSO_MN_SET /.FALSE./

%(ij_lines)s
C  
C COLOR DATA
C  
%(color_data_lines)s
C ----------
C BEGIN CODE
C ----------
      IF (.NOT.SQSO_MN_SET) THEN
        DO I = 1, NAMPSO
          DO J = 1, NAMPSO
            SQSO_MN(I,J) = SQSOINDEXB(I,J)
          ENDDO
        ENDDO
        SQSO_MN_SET = .TRUE.
      ENDIF
      jamp(:,:) = (0d0,0d0)
      jamph(:,:,:) = (0d0,0d0)
      borns(:,:) =0d0
      ans(:,:) = (0d0, 0d0)
      FLAVOR(:) = 1

      glu_ij = ij_values(ifks)
      if (force_ijglu_zero) glu_ij = 0
      if (glu_ij.ne.0) then
        back_hel = NHEL(glu_ij)
        if (back_hel.ne.0) then
          step_hel=-2*back_hel
        else
          step_hel=1
        endif
      else
        back_hel=0
        step_hel=1
      endif
      DO IHEL=back_hel,-back_hel,step_hel
        if (glu_ij.ne.0) then
          cond_ij=IHEL.EQ.back_hel.OR.NHEL(GLU_IJ).NE.0
        else
          cond_ij=IHEL.EQ.back_hel 
        endif
        IF (cond_ij) THEN
        if (glu_ij.ne.0) then
          if (NHEL(glu_ij).ne.0) NHEL(glu_ij) = ihel
        endif
C        if (.not. calculatedBorn) then
C        if(ihel.eq.back_hel)then
C          saveamp(:,hell) = 0d0
C        elseif(ihel.eq.-back_hel)then
C          saveamp(:,hell+skip(ifks)) = 0d0
C        else
C          write(*,*) "ERROR #1 in born.f"
C          stop
C        endif
%(flavor_mask_setup)s
%(helas_calls_vec)s
        do i=1,ngraphs
          if(ihel.eq.back_hel)then
            ret_saveamp(i,hell) = amp(i)
          elseif(ihel.eq.-back_hel)then
            ret_saveamp(i,hell+skip(ifks)) = amp(i)
          else
            write(*,*) "ERROR #1 in born.f"
            stop
          endif
        enddo
C        elseif (calculatedBorn) then
C        do i=1,ngraphs
C          if(ihel.eq.back_hel)then
C            amp(i)=saveamp(i,hell)
C            ret_saveamp(i,hell) = saveamp(i,hell)
C          elseif(ihel.eq.-back_hel)then
C            amp(i)=saveamp(i,hell+skip(ifks))
C            ret_saveamp(i,hell+skip(ifks)) = saveamp(i,hell+skip(ifks))
C          else
C            write(*,*) "ERROR #1 in born.f"
C            stop
C          endif
C        enddo
C        ret_saveamp(:,:) = saveamp(:,:)
C        endif
%(jamp_lines)s
	DO M = 1, NAMPSO
        CF_INDEX = 0
        DO I = 1, NCOLOR
          ZTEMP = (0.D0,0.D0)
          DO J = I, NCOLOR
            CF_INDEX = CF_INDEX + 1
            ZTEMP = ZTEMP + CF(CF_INDEX)*JAMP(J,M)
          ENDDO
	      DO N = 1, NAMPSO
              BORNS(2-(1+back_hel*ihel)/2,SQSO_MN(M,N))=BORNS(2-(1+back_hel*ihel)/2,SQSO_MN(M,N))+ZTEMP*DCONJG(JAMP(I,N))
          ENDDO
        ENDDO
    ENDDO
        Do I = 1, NGRAPHS
          amp2(i)=amp2(i)+amp(i)*dconjg(amp(i))
        Enddo
        do J = 1,NAMPSO
        Do I = 1, NCOLOR
          Jamp2(i,J)=Jamp2(i,J)+Jamp(i,J)*dconjg(Jamp(i,J))
          Jamph(2-(1+back_hel*ihel)/2,i,J)=Jamp(i,J)
        Enddo
        ENDDO
      endif
      Enddo
      borns(:,:) = borns(:,:)/DENOM
      do i = 1, nsqampso
      borns(1,0)=borns(1,0)+borns(1,i)
      borns(2,0)=borns(2,0)+borns(2,i)
      ans(1,i) = borns(1,i) + borns(2,i) 
      enddo
C     Spin-correlated Born: accumulate each (M,N) pair in a register,
C     starting from ANS(2,K), so each squared order K receives the same
C     additions in the same order as an element-wise accumulation.
      DO M = 1, NAMPSO
      DO N = 1, NAMPSO
      ZTEMP = ANS(2,SQSO_MN(M,N))
      CF_INDEX = 0
      DO I = 1, NCOLOR
        DO J = I, NCOLOR
          CF_INDEX = CF_INDEX +1
          ZTEMP = ZTEMP + CF(CF_INDEX)*(JAMPH(2,J,M)*DCONJG(JAMPH(1,I,N))+JAMPH(2,I,M)*DCONJG(JAMPH(1,J,N)))
        ENDDO
      ENDDO
      ANS(2,SQSO_MN(M,N)) = ZTEMP
      ENDDO
      ENDDO
      ANS(2,:) = ANS(2,:)/(2d0*DENOM)
      if (glu_ij.ne.0) NHEL(glu_ij) = back_hel
      END

## if(density) {
C ----------------------------------------------------------------------
C Spin-density matrix of the Born for the legs POS_B (density_info.inc),
C summed over the helicities of every other leg
C (dev/plans/nlo_density_matrix_plan.md). Element (C1,C2) is
C     sum_rest sum_ij S_ij J_i(C1,rest) conj(J_j(C2,rest)) / IDEN
C with S the Born colour matrix (BORN_DENS_CONTRACT) or that of a colour
C link (BORN_LINK_DENS, B_SF_xxx_DENS of b_sf_xxx.f), J the Born JAMPs.
C The projector W (DENS_W, DENS_W_ON) makes SBORN return Tr(W rho) and
C its spin-correlated part Tr(W T) (BORN_PROJECTED), and the colour-
C linked Borns Tr(W rho_link) (SB_SF_xxx_PROJ).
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
C GLU_IJ in R is not H0 = NHEL(GLU_IJ,1), the one SBORN_SPLITORDERS
C starts from (the spin-correlated Born pairs the H0 and -H0 JAMPs).
C Built on the first call for each GLU_IJ (REPHEL is that of
C BORN_DENS_TABLES).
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
            IF (I.NE.GLU_IJ.AND.NHEL(I,REPHEL(R2)).NE.NHEL(I,REPHEL(R)))
     $        SAME=.FALSE.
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
C The Born amplitudes AMP of the helicity configuration NHEL, for the
C physical flavour row FLAV_IDX (the HELAS calls of BORN)
      USE ALOHA_OBJECT
      IMPLICIT NONE
      INTEGER    NGRAPHS, NWAVEFUNCS
      PARAMETER (NGRAPHS=%(ngraphs)d, NWAVEFUNCS=%(nwavefuncs)d)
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
      AMP(:)=(0D0,0D0)
      FLAVOR(:)=1
%(flavor_mask_setup)s
%(helas_calls)s
      END


      SUBROUTINE BORN_DENS_JAMP(AMP,JAMP)
C The Born JAMPs of the amplitudes AMP (the colour flows of BORN)
      IMPLICIT NONE
      INTEGER NAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d)
      INTEGER    NGRAPHS, NCOLOR
      PARAMETER (NGRAPHS=%(ngraphs)d, NCOLOR=%(ncolor)d)
      complex*16 imag1
      parameter (imag1 = (0d0,1d0))
      COMPLEX*16 AMP(NGRAPHS), JAMP(NCOLOR,NAMPSO)
      COMPLEX*16 TMP_JAMP(%(nb_temp_jamp)i)
      JAMP(:,:)=(0D0,0D0)
%(jamp_lines)s
      END


      SUBROUTINE BORN_DENS_AMPS(P,FLAV_IDX,AMPS)
C The Born amplitudes of every helicity configuration (row of NHEL)
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      REAL*8 P(0:3,NEXTERNAL-1)
      INTEGER FLAV_IDX
      COMPLEX*16 AMPS(NGRAPHS,MAX_BHEL)
      INTEGER I,IHEL
      INTEGER NHEL(NEXTERNAL-1,NCOMB)
%(helicity_lines)s
      INTEGER NH(NEXTERNAL-1)
      DO IHEL=1,NCOMB
        NH(:)=NHEL(:,IHEL)
        CALL BORN_DENS_AMP(P,NH,FLAV_IDX,AMPS(1,IHEL))
      ENDDO
      END


      SUBROUTINE BORN_DENS_CONTRACT(JA,JB,RES)
C RES(K) = sum_ij S_ij JA_i(M) conj(JB_j(N)), summed over the amplitude
C orders (M,N) of the squared order K, with S the Born colour matrix
C (the packed CF/DENOM of BORN, whose off-diagonal entries are 2 S_ij)
      IMPLICIT NONE
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NCOLOR
      PARAMETER (NCOLOR=%(ncolor)d)
      COMPLEX*16 JA(NCOLOR,NAMPSO), JB(NCOLOR,NAMPSO), RES(NSQAMPSO)
      INTEGER I,J,M,N,CF_INDEX
      INTEGER CF(NCOLOR*(NCOLOR+1)/2), DENOM
      COMPLEX*16 ZTEMP
      INTEGER SQSOINDEXB
%(color_data_lines)s
      RES(:)=(0D0,0D0)
      DO M=1,NAMPSO
        DO N=1,NAMPSO
          ZTEMP=(0D0,0D0)
          CF_INDEX=0
          DO I=1,NCOLOR
            DO J=I,NCOLOR
              CF_INDEX=CF_INDEX+1
              IF (I.EQ.J) THEN
                ZTEMP=ZTEMP+CF(CF_INDEX)*JA(I,M)*DCONJG(JB(I,N))
              ELSE
                ZTEMP=ZTEMP+CF(CF_INDEX)*0.5D0*(JA(I,M)*DCONJG(JB(J,N))
     $           +JA(J,M)*DCONJG(JB(I,N)))
              ENDIF
            ENDDO
          ENDDO
          RES(SQSOINDEXB(M,N))=RES(SQSOINDEXB(M,N))+ZTEMP/DBLE(DENOM)
        ENDDO
      ENDDO
      END


      SUBROUTINE BORN_LINK_DENS(L,AMPA,AMPB,RES)
C The bilinear of colour link L (numbered as the b_sf_xxx.f files and
C born_links.dat) of the amplitudes AMPA and AMPB (B_SF_xxx_DENS)
      IMPLICIT NONE
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS
      PARAMETER (NGRAPHS=%(ngraphs)d)
      INTEGER L
      COMPLEX*16 AMPA(NGRAPHS), AMPB(NGRAPHS), RES(NSQAMPSO)
      RES(:)=(0D0,0D0)
%(link_dens_calls)s
      END


      SUBROUTINE BORN_PROJECTED(P,FLAV_IDX,AMP2,JAMP2,ANS)
C SBORN_SPLITORDERS with the projector W on (DENS_W_ON), before the
C division by IDEN: ANS(1,K) = sum_rest sum_(C1,C2) W(C2,C1) rho(C1,C2)
C for each squared order K, and ANS(2,K) the projected spin-correlated
C Born, sum_rest sum_(C1,C2) W(C2,C1) T(C1,C2) (GET_DENSITY_BORNTILDE).
C The amplitudes of every helicity are shared with BORN through SAVEAMP:
C taken from it if CALCULATEDBORN, stored in it otherwise. AMP2 and
C JAMP2 are summed over all the helicities, as in BORN: they give the
C colour-flow fractions of the MC counterterms, which stay those of the
C helicity sum so that the projected MC counterterm is linear in W.
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS, NCOLOR
      PARAMETER (NGRAPHS=%(ngraphs)d, NCOLOR=%(ncolor)d)
      REAL*8 P(0:3,NEXTERNAL-1)
      INTEGER FLAV_IDX
      DOUBLE PRECISION AMP2(NGRAPHS), JAMP2(0:NCOLOR,0:NAMPSO)
      COMPLEX*16 ANS(2,0:NSQAMPSO)
      COMPLEX*16 JALL(NCOLOR,NAMPSO,NCOMB), RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB), RFLIP(NCOMB)
      INTEGER R,C1,C2,I,J,M,IHEL,GLU_IJ,H0
      DOUBLE COMPLEX SAVEAMP(NGRAPHS,MAX_BHEL)
      COMMON /TO_SAVEAMP/ SAVEAMP
      LOGICAL CALCULATEDBORN
      COMMON/CCALCULATEDBORN/CALCULATEDBORN
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
%(ij_lines)s
      IF (.NOT.CALCULATEDBORN) CALL BORN_DENS_AMPS(P,FLAV_IDX,SAVEAMP)
      AMP2(:)=0D0
      JAMP2(1:NCOLOR,0:NAMPSO)=0D0
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(SAVEAMP(1,IHEL),JALL(1,1,IHEL))
        DO J=1,NGRAPHS
          AMP2(J)=AMP2(J)+DBLE(SAVEAMP(J,IHEL)*DCONJG(SAVEAMP(J,IHEL)))
        ENDDO
        DO M=1,NAMPSO
          DO J=1,NCOLOR
            JAMP2(J,M)=JAMP2(J,M)
     $       +DBLE(JALL(J,M,IHEL)*DCONJG(JALL(J,M,IHEL)))
          ENDDO
        ENDDO
      ENDDO
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      ANS(:,:)=(0D0,0D0)
      DO R=1,NREST
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            IF (DENS_W(C2,C1).EQ.(0D0,0D0)) CYCLE
            CALL BORN_DENS_CONTRACT(JALL(1,1,HELIDX(C1,R)),
     $       JALL(1,1,HELIDX(C2,R)),RES)
            DO I=1,NSQAMPSO
              ANS(1,I)=ANS(1,I)+DENS_W(C2,C1)*RES(I)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
C     Tr(W rho) is real for a hermitian W
      DO I=1,NSQAMPSO
        ANS(1,I)=DCMPLX(DBLE(ANS(1,I)),0D0)
      ENDDO
C     the spin-correlated Born
      GLU_IJ=IJ_VALUES(NFKSPROCESS)
      IF (GLU_IJ.EQ.0) RETURN
      CALL BORN_DENS_FLIP(GLU_IJ, NREST, REPHEL, RFLIP, H0)
      DO R=1,NREST
        IF (RFLIP(R).EQ.0) CYCLE
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            IF (DENS_W(C2,C1).EQ.(0D0,0D0)) CYCLE
            CALL BORN_DENS_CONTRACT(JALL(1,1,HELIDX(C1,RFLIP(R))),
     $       JALL(1,1,HELIDX(C2,R)),RES)
            DO I=1,NSQAMPSO
              ANS(2,I)=ANS(2,I)+DENS_W(C2,C1)*RES(I)
            ENDDO
          ENDDO
        ENDDO
      ENDDO
      END


      SUBROUTINE GET_DENSITY_BORN(P, RHOD)
C The density matrix of the Born (RHOD(:,0)) and of the colour-linked
C Borns (RHOD(:,L), L numbered as in born_links.dat and the b_sf_xxx.f
C files), summed over the split orders, divided by IDEN, for the
C current FKS configuration (NFKSPROCESS). The elements C1 <= C2 are
C packed row by row: (1,1),(1,2),...,(1,N),(2,2),..., as GET_DENSITY at
C LO. Tr RHOD(:,0) is SBORN, Tr RHOD(:,L) the colour-linked Born of
C link L (all split orders).
      IMPLICIT NONE
      include "nexternal.inc"
      include "born_nhel.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS, NCOLOR, NLINKS
      PARAMETER (NGRAPHS=%(ngraphs)d, NCOLOR=%(ncolor)d, NLINKS=%(nlinks)d)
      INTEGER NPACK
      PARAMETER (NPACK=N_COMB_B*(N_COMB_B+1)/2)
      REAL*8 P(0:3,NEXTERNAL-1)
      COMPLEX*16 RHOD(NPACK,0:NLINKS)
      COMPLEX*16 AMPS(NGRAPHS,MAX_BHEL), JALL(NCOLOR,NAMPSO,NCOMB)
      COMPLEX*16 RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB)
      INTEGER R,C1,C2,L,SOL,IDEN,IHEL
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      INCLUDE 'fks_info.inc'
%(den_factor_lines)s
      IDEN=IDEN_VALUES(NFKSPROCESS)
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      CALL BORN_DENS_AMPS(P,BORN_FLAVOR_INDEX_D(NFKSPROCESS),AMPS)
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(AMPS(1,IHEL),JALL(1,1,IHEL))
      ENDDO
      RHOD(:,:)=(0d0,0d0)
      DO R=1,NREST
        SOL=0
        DO C1=1,N_COMB_B
          DO C2=C1,N_COMB_B
            SOL=SOL+1
            CALL BORN_DENS_CONTRACT(JALL(1,1,HELIDX(C1,R)),
     $       JALL(1,1,HELIDX(C2,R)),RES)
            RHOD(SOL,0)=RHOD(SOL,0)+SUM(RES)
            DO L=1,NLINKS
              CALL BORN_LINK_DENS(L,AMPS(1,HELIDX(C1,R)),
     $         AMPS(1,HELIDX(C2,R)),RES)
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
      include "born_nhel.inc"
      include "density_info.inc"
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER NAMPSO, NSQAMPSO
      PARAMETER (NAMPSO=%(nAmpSplitOrders)d, NSQAMPSO=%(nSqAmpSplitOrders)d)
      INTEGER    NGRAPHS, NCOLOR
      PARAMETER (NGRAPHS=%(ngraphs)d, NCOLOR=%(ncolor)d)
      REAL*8 P(0:3,NEXTERNAL-1)
      COMPLEX*16 T(N_COMB_B,N_COMB_B), TP(N_COMB_B,N_COMB_B)
      COMPLEX*16 AMPS(NGRAPHS,MAX_BHEL), JALL(NCOLOR,NAMPSO,NCOMB)
      COMPLEX*16 RES(NSQAMPSO)
      INTEGER HELIDX(N_COMB_B,NCOMB), NREST, REPHEL(NCOMB), RFLIP(NCOMB)
      INTEGER R,C1,C2,IDEN,GLU_IJ,H0,IHEL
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
      CALL BORN_DENS_TABLES(HELIDX, NREST, REPHEL)
      CALL BORN_DENS_FLIP(GLU_IJ, NREST, REPHEL, RFLIP, H0)
      CALL BORN_DENS_AMPS(P,BORN_FLAVOR_INDEX_D(NFKSPROCESS),AMPS)
      DO IHEL=1,NCOMB
        CALL BORN_DENS_JAMP(AMPS(1,IHEL),JALL(1,1,IHEL))
      ENDDO
      DO R=1,NREST
        IF (RFLIP(R).EQ.0) CYCLE
        DO C1=1,N_COMB_B
          DO C2=1,N_COMB_B
            CALL BORN_DENS_CONTRACT(JALL(1,1,HELIDX(C1,RFLIP(R))),
     $       JALL(1,1,HELIDX(C2,R)),RES)
            T(C1,C2)=T(C1,C2)+SUM(RES)
            CALL BORN_DENS_CONTRACT(JALL(1,1,HELIDX(C1,R)),
     $       JALL(1,1,HELIDX(C2,RFLIP(R))),RES)
            TP(C1,C2)=TP(C1,C2)+SUM(RES)
          ENDDO
        ENDDO
      ENDDO
      T(:,:)=T(:,:)/DBLE(IDEN)
      TP(:,:)=TP(:,:)/DBLE(IDEN)
      END


      SUBROUTINE DENSITY_W_INIT()
C Reads, once, the projector W from the file density_w.dat if it exists
C (as written by 'launch' for the limit test of each element of the
C density matrix): one line 'C1 C2 Re Im' per non-zero element W(C1,C2).
C Without the file the projector stays off. (The Born providers get W
C with each request instead: born_support.py.)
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
      DATA DENS_W_ON /.FALSE./
      END

## }

      BLOCK DATA GOODHELS
      INTEGER     NCOMB
      PARAMETER ( NCOMB=  %(ncomb)d )
      INTEGER    THEL
      PARAMETER (THEL=NCOMB*%(nconfs)d)
      LOGICAL GOODHEL(NCOMB,%(nconfs)d)
      common /c_goodhel/goodhel
      INTEGER CALCULATED_BORN_FLAVOR
      COMMON/CCALCULATEDBORNFLAVOR/CALCULATED_BORN_FLAVOR
      DATA GOODHEL/THEL*.FALSE./
      LOGICAL CHECK_BORN_AMPS, BORN_CHECKS_AMPS
      COMMON /C_BORN_AMPS_CHECK/ CHECK_BORN_AMPS, BORN_CHECKS_AMPS
      DATA CHECK_BORN_AMPS /.FALSE./
      DATA BORN_CHECKS_AMPS /%(born_checks_amps)s/
      LOGICAL BORN_CACHE_OK
      INTEGER BORN_CACHE_NFKS
      COMMON /C_BORN_CACHE/ BORN_CACHE_OK, BORN_CACHE_NFKS
      DATA BORN_CACHE_OK /.FALSE./, BORN_CACHE_NFKS /0/
      DATA CALCULATED_BORN_FLAVOR /0/
      end




      RECURSIVE INTEGER FUNCTION SQSOINDEXB(AMPORDERA,AMPORDERB)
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
      INTEGER SQSOINDEXB_FROM_ORDERS
C
C BEGIN CODE
C
      DO I=1,NSPLITORDERS
	    SQORDERS(I)=AMPSPLITORDERS(AMPORDERA,I)+AMPSPLITORDERS(AMPORDERB,I)
	  ENDDO
	  SQSOINDEXB=SQSOINDEXB_FROM_ORDERS(SQORDERS)
	  END



      RECURSIVE INTEGER FUNCTION SQSOINDEXB_FROM_ORDERS(ORDERS)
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
		SQSOINDEXB_FROM_ORDERS = I
		RETURN
1009    CONTINUE
	  ENDDO

	  WRITE(*,*) 'ERROR:: Stopping function sqsoindex_from_orders'
	  WRITE(*,*) 'Could not find squared orders ',(ORDERS(I),I=1,NSPLITORDERS)
	  STOP

	  END



      RECURSIVE INTEGER FUNCTION GETORDPOWFROMINDEX_B(IORDER, INDX)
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
      WRITE(*,*) "INVALID IORDER B", IORDER
      WRITE(*,*) "SHOULD BE BETWEEN 1 AND ", NSPLITORDERS
      STOP
      ENDIF

      IF (INDX.GT.NSQAMPSO.OR.INDX.LT.1) THEN
      WRITE(*,*) "INVALID INDX B", INDX
      WRITE(*,*) "SHOULD BE BETWEEN 1 AND ", NSQAMPSO
      STOP
      ENDIF

      GETORDPOWFROMINDEX_B=SQSPLITORDERS(INDX, IORDER)
      END


      recursive subroutine GET_NSQSO_B(NSQSO)
C
C     Simple recursive subroutine returning the number of squared split order
C     contributions returned in ANS when calling SMATRIX_SPLITORDERS
C
      implicit none
      INTEGER NSQAMPSO
      PARAMETER (NSQAMPSO=%(nSqAmpSplitOrders)d)
	  INTEGER NSQSO

	  NSQSO=NSQAMPSO

      END
