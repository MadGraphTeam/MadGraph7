! Brute force over all 2^n labelings with the native template
! routines of deltar_first (survival_above, ordered_debit%restore,
! combine_first), replaying the D2 branch of local_combine line by line.
program test_label
  use iso_fortran_env, only: dp => real64
  use deltar_first, only: combine_first, survival_above, ordered_debit
  use deltar_label, only: label_average
  implicit none
  integer :: icase, ncase, n, na, nc, fails
  real(dp) :: worst, worst_sum, gain_abs, gain_neg, base_abs, base_neg
  real(dp), allocatable :: q(:,:), k(:,:), y(:,:), sigma(:), cut(:), fraw(:), craw(:)
  real(dp), allocatable :: w(:,:), fin(:), wb(:,:), finb(:)
  real(dp) :: born, base0, w0, w0b, err, scl, mabs, mneg
  real(dp) :: mean_empty,mean_cost,empty_ref,cost_ref
  real(dp), allocatable :: mean_h(:,:),href(:,:)
  integer, allocatable :: seed(:)
  integer :: ns
  logical :: share
  call random_seed(size=ns)
  allocate(seed(ns))
  seed = 20261218
  call random_seed(put=seed)
  ncase = 4000
  fails = 0
  worst = 0
  worst_sum = 0
  base_abs = 0; base_neg = 0; gain_abs = 0; gain_neg = 0
  do icase = 1,ncase
     call make_case(icase)
     allocate(w(na,n), fin(nc), wb(na,n), finb(nc))
     allocate(mean_h(na,n),href(na,n))
     call label_average(born, base0, q, k, y, sigma, cut, fraw, craw, w, w0, fin, mean_empty,mean_h,mean_cost)
     empty_ref=0
     cost_ref=0
     href=0
     call brute(wb, w0b, finb, mabs, mneg)
     scl = max(1._dp, abs(w0b), sum(abs(wb)), sum(abs(finb)), abs(base0))
     err = max(abs(w0-w0b), maxval(abs(w-wb),mask=.true.), maxval(abs(fin-finb),mask=.true.))/scl
     if (n == 0) err = max(abs(w0-w0b), maxval(abs(fin-finb),mask=.true.))/scl
     err=max(err,abs(empty_ref-mean_empty),abs(mean_cost-cost_ref)/scl,sum(abs(mean_h-href))/scl)
     if (abs(w0)+sum(abs(w))+sum(abs(fin)) > mabs+1.e-11_dp*scl) error stop 'absolute mass'
     if (max(0._dp,-w0)+sum(max(0._dp,-w))+sum(max(0._dp,-fin)) > mneg+1.e-11_dp*scl) error stop 'negative mass'
     worst = max(worst, err)
     worst_sum = max(worst_sum, abs(w0+sum(w)+sum(fin)-base0-0.5_dp*sum(sigma))/scl)
     if (err > 1.e-12_dp) then
        fails = fails+1
        if (fails <= 5) print '(a,i6,a,i3,a,i3,a,es10.2,3es10.2,l2)', 'FAIL case',icase,' n=',n,' na=',na,' err=',err, &
             abs(w0-w0b), maxval(abs(w-wb)), maxval(abs(fin-finb),mask=.true.), share
     end if
     base_abs = base_abs+mabs; base_neg = base_neg+mneg
     gain_abs = gain_abs+abs(w0)+sum(abs(w))+sum(abs(fin))
     gain_neg = gain_neg+max(0._dp,-w0)+sum(max(0._dp,-w))+sum(max(0._dp,-fin))
     deallocate(mean_h,href)
     deallocate(q,k,y,sigma,cut,fraw,craw,w,fin,wb,finb)
  end do
  print '(a,i6,a,i6)', 'cases ', ncase, '  failures ', fails
  print '(a,es10.2,a,es10.2)', 'max rel deviation from brute force ', worst, '   max sum-rule residual ', worst_sum
  print '(a,f8.4,a,f8.4)', 'toy sum|w| ratio RB/orig ', gain_abs/base_abs, '  sum w- ratio RB/orig ', gain_neg/base_neg
  if (fails > 0) error stop 1
contains
  real(dp) function u()
    call random_number(u)
  end function

  subroutine make_case(icase)
    integer, intent(in) :: icase
    integer :: s, a, nleg, leg, lo, hi, c
    real(dp) :: tot, grid(5)
    logical :: discrete, capped
    grid = [1.5_dp, 2._dp, 3._dp, 4._dp, 6._dp]
    ! A few deterministic edge cases first: empty union, one site, ...
    n = mod(icase-1, 11)
    if (icase <= 3) n = 0
    na = 1+int(5*u())
    nc = int(4*u())
    if (icase == 2) nc = 0
    discrete = u() < 0.5_dp
    share = u() < 0.6_dp
    nleg = 1+int(2*u())
    allocate(q(na,n), k(na,n), y(na,n), sigma(n), cut(nc), fraw(nc), craw(nc))
    q = 0; k = 0; y = 0; sigma = 0
    born = merge(0.5_dp+u(), 0._dp, icase /= 3)
    base0 = 4*u()-2
    do s = 1,n
       ! Each site belongs to one leg; only that leg's rows are filled.
       leg = 1+int(nleg*u())
       lo = merge(1, na/2+1, leg == 1 .or. nleg == 1)
       hi = merge(na, na/2, nleg == 1 .or. leg == 2)
       if (leg == 2 .and. nleg == 2) then
          lo = 1; hi = max(1,na/2)
       else if (nleg == 2) then
          lo = min(na, na/2+1); hi = na
       end if
       capped = u() < 0.35_dp
       do a = lo,hi
          if (discrete) then
             q(a,s) = grid(1+int(5*u()))
          else
             q(a,s) = 1+5*u()
          end if
          if (u() < 0.15_dp) then
             k(a,s) = 0
          else
             k(a,s) = u()
          end if
          if (u() < 0.1_dp) then
             y(a,s) = 0
          else
             y(a,s) = k(a,s)*(0.3_dp+1.5_dp*u()) + merge(0.2_dp*u(),0._dp,u()<0.2_dp)
          end if
       end do
       tot = sum(k(:,s))
       if (tot > 0) then
          if (capped) then
             k(:,s) = k(:,s)/tot
          else
             k(:,s) = k(:,s)/tot*u()
          end if
       end if
       if (born == 0) then
          k(:,s) = 0; y(:,s) = 0
       end if
       if (share .and. born > 0) sigma(s) = 2*u()-1
    end do
    do c = 1,nc
       if (discrete) then
          cut(c) = grid(1+int(5*u()))
       else
          cut(c) = 1+5*u()
       end if
       fraw(c) = merge(0._dp, 2*u()-0.5_dp, u() < 0.2_dp)
       craw(c) = merge(0._dp, u(), u() < 0.4_dp)
    end do
  end subroutine

  ! Average of the template D2 weights over all labelings.
  subroutine brute(wb, w0b, finb, mabs, mneg)
    real(dp), intent(out) :: wb(:,:), w0b, finb(:), mabs, mneg
    integer :: mask, s, n1, ends(0:2), c, idx(max(n,1)), pos
    real(dp) :: t(na,n), hz(na,n), st(na,n), rad(na,n), hh(na,n), empty(2), debit(2)
    real(dp) :: base, half_diff, v1, v2, fx1, fx2, credit, fn(nc), w0l, sh(2), negs, prob
    type(ordered_debit) :: ordered
    wb = 0; w0b = 0; finb = 0; mabs = 0; mneg = 0
    prob = 0.5_dp**n
    do mask = 0, 2**n-1
       ! List 1 = label 0 sites, list 2 = label 1 sites, global order kept.
       pos = 0
       do s = 1,n
          if (.not.btest(mask,s-1)) then
             pos = pos+1; idx(pos) = s
          end if
       end do
       n1 = pos
       do s = 1,n
          if (btest(mask,s-1)) then
             pos = pos+1; idx(pos) = s
          end if
       end do
       ends = [0, n1, n]
       do s = 1,n
          t(:,s) = q(:,idx(s)); hz(:,s) = k(:,idx(s)); st(:,s) = y(:,idx(s))
       end do
       base = base0
       half_diff = 0
       call ordered%reset(na,n)
       do c = 1,nc
          fn(c) = fraw(c)
          if (fn(c) == 0 .and. craw(c) == 0) cycle
          v1 = survival_above(cut(c), t(:,:ends(1)), hz(:,:ends(1)), 1)
          v2 = survival_above(cut(c), t(:,ends(1)+1:), hz(:,ends(1)+1:), 1)
          fx1 = fn(c)*v1
          fx2 = fn(c)*v2
          half_diff = half_diff+0.5_dp*(fx1-fx2)
          fn(c) = 0.5_dp*(fx1+fx2)
          if (craw(c) /= 0) then
             call ordered%restore(t, ends(1), cut(c), craw(c), v1, v2, credit, half_diff)
             fn(c) = fn(c)+credit
          end if
       end do
       base = base-sum(fn)
       if (share .and. born > 0) then
          sh(1) = sum(sigma(idx(1:n1)))
          sh(2) = sum(sigma(idx(n1+1:n)))
          base = base+0.5_dp*(sh(1)+sh(2))
          half_diff = half_diff+0.5_dp*(sh(2)-sh(1))
       end if
       call combine_first(born, base, ends, t, hz, st, rad, w0l, hh, empty, debit, half_diff, 1, negs, ordered)
       do s = 1,n
          href(:,idx(s)) = href(:,idx(s)) + prob*hh(:,s)
          wb(:,idx(s)) = wb(:,idx(s)) + prob*rad(:,s)
       end do
       empty_ref = empty_ref+prob*0.5_dp*sum(empty)
       cost_ref = cost_ref+prob*0.5_dp*sum(empty)*ordered%no_emission
       w0b = w0b+prob*w0l
       finb = finb+prob*fn
       mabs = mabs+prob*(abs(w0l)+sum(abs(rad))+sum(abs(fn)))
       mneg = mneg+prob*(max(0._dp,-w0l)+sum(max(0._dp,-rad))+sum(max(0._dp,-fn)))
    end do
  end subroutine
end program
