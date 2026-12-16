! Integrand identities independent of MadGraph exports and Pythia.
program test_deltar_pairing
  use deltar_pairing
  use iso_fortran_env, only: dp => real64
  implicit none
  integer :: i,k
  real(dp) :: s, h(4), q(4), pt(3), original(4), p(0:3,4)
  real(dp) :: before,after,rate,moved,overlap,ceiling,strength,choice,expected
  real(dp) :: u(11), profile(4)
  integer :: count1, count2

  ! The shower can have a non-radiative, mandatory evolution step.
  ! Preserve both the competition above the bound and the trial count.
  pt=[4,7,9]
  choice=1
  call guard_trial(pt,0._dp,choice)
  call check(all(pt==[4,7,9]).and.choice==1)
  call guard_trial(pt,7._dp,choice)
  call check(all(pt==[0,0,9]).and.choice==0)
  s=5
  h=[-3,1,0,2]
  q=3
  call redistribute(s,h,q,pt,1._dp,choice,0._dp,ceiling,overlap,moved)
  call check(s==4.and.h(1)==-2.and.moved==1.and.ceiling==0)

  do i=0,1000
     before=damping_factor(real(i,dp),500._dp,0)
     after=damping_factor(real(i,dp),500._dp,1)
     call check(before==min(1._dp,real(i,dp)/500))
     call check(after>=before.and.after<=min(1._dp,2*before))
  enddo

  ! Same-sign, empty, complete cancellation, and no earlier emission.
  q=[3,5,7,9]
  pt=[10,10,0]
  s=5
  h=[-3,1,0,2]
  call redistribute(s,h,q,pt,1._dp,0._dp,0._dp,ceiling,overlap,moved)
  call check(s==3.and.all(h==[-1,1,0,2]).and.moved==2.and.overlap==3)
  call check(ceiling==0)
  s=-3
  h=[3,-1,-2,0]
  pt=10
  call redistribute(s,h,q,pt,1._dp,1._dp,0._dp,ceiling,overlap,moved)
  call check(s==0.and.all(h==[0,-1,-2,0]).and.ceiling==0)
  s=2
  h=[-3,0,0,0]
  pt=0
  call redistribute(s,h,q,pt,1._dp,1._dp,0.5_dp,ceiling,overlap,moved)
  call check(ceiling==3.and.s==2.and.h(1)==-3)
  ! A trial exactly at the bound is not above it. The ceiling alone
  ! must preserve both weights and apply to the full unmarked share.
  pt=3
  call redistribute(s,h,q,pt,0._dp,1._dp,0.5_dp,ceiling,overlap,moved)
  call check(moved==0.and.ceiling==3.and.s==2.and.h(1)==-3)
  call redistribute(s,h,q,pt,0._dp,0._dp,0.5_dp,ceiling,overlap,moved)
  call check(moved==0.and.ceiling==0.and.s==2.and.h(1)==-3)
  call redistribute(s,h,q,pt,1._dp,0._dp,0.5_dp,ceiling,overlap,moved)
  call check(moved==0.and.ceiling==0.and.s==2.and.h(1)==-3)

  ! q = 3,5 and p = 2/3,1/3: equal shares 3 each, capped pieces
  ! 1 and 2 among the 5 surviving S units. Check the conditional draw.
  pt=[0,4,6]
  count1=0
  count2=0
  do i=1,100
     h=[-3,-3,2,4]
     s=8
     choice=(i-0.5_dp)/100
     call redistribute(s,h,q,pt,1._dp,1._dp,choice,ceiling,overlap,moved)
     call check(s==5.and.all(h==[-1,-2,2,4]))
     if (ceiling==3) count1=count1+1
     if (ceiling==5) count2=count2+1
  end do
  call check(count1==20.and.count2==40)

  ! For the same allocation the unmarked pieces stay 1 and 2 when
  ! the transfer is off. Their conditional denominator is now 8.
  count1=0
  count2=0
  do i=1,80
     h=[-3,-3,2,4]
     s=8
     call redistribute(s,h,q,pt,0._dp,1._dp,(i-0.5_dp)/80,ceiling,overlap,moved)
     call check(moved==0.and.s==8.and.all(h==[-3,-3,2,4]))
     if (ceiling==3) count1=count1+1
     if (ceiling==5) count2=count2+1
  end do
  call check(count1==10.and.count2==20)

  ! The raw kT can go to zero at *fixed* q below the threshold.
  ! The entire allocation must still vanish, even with a saturated mark.
  pt=10
  do i=0,8
     profile=real(i,dp)/8
     h=[-4,0,0,0]
     s=4
     call redistribute(s,h,q,pt,1._dp,1._dp,0._dp,ceiling,overlap,moved,profile)
     call check(moved==4*profile(1).and.s==4-moved.and.h(1)==-s.and.ceiling==0)
  end do
  ! Suppressing one H must never enlarge its partner's share. Check the
  ! complementary ceiling draw using the same power suppression.
  profile=[.25_dp,1._dp,0._dp,0._dp]
  h=[-4,-4,0,0]
  s=4
  call redistribute(s,h,q,pt,1._dp,0._dp,0._dp,ceiling,overlap,moved,profile)
  call check(moved==2.5_dp.and.s==1.5_dp.and.h(1)==-3.5_dp.and.h(2)==-2)
  pt=0
  count1=0
  count2=0
  do i=1,80
     h=[-4,-4,0,0]
     s=4
     call redistribute(s,h,q,pt,0._dp,1._dp,(i-0.5_dp)/80,ceiling,overlap,moved,profile)
     call check(s==4.and.moved==0)
     if (ceiling==3) count1=count1+1
     if (ceiling==5) count2=count2+1
  end do
  call check(count1==10.and.count2==40)

  ! Check signed and absolute sums for either sign of S, multiple
  ! flavours of H and stochastic trials. No owner may change sign.
  call random_seed(size=k)
  call random_seed(put=[(3457+i,i=1,k)])
  do i=1,10000
     call random_number(u)
     original=4*u(1:4)-2
     h=original
     pt=12*u(5:7)
     s=8*u(8)-4
     before=abs(s)+sum(abs(h))
     rate=s+sum(h)
     strength=u(9)
     expected=sign(1._dp,s)
     call random_number(profile)
     call redistribute(s,h,q,pt,strength,u(10),u(11),ceiling,overlap,moved,profile)
     after=abs(s)+sum(abs(h))
     call check(abs(rate-s-sum(h))<1e-13_dp)
     call check(abs(before-after-2*moved)<1e-13_dp)
     call check(all(h*original>=0).and.s*expected>=0)
     call check(moved>=0.and.moved<=strength*overlap+1e-14_dp)
     call check(ceiling==0.or.any(q==ceiling))
  end do
  p=0
  p(:,3)=[5,3,4,0]
  p(:,4)=[10,6,8,0]
  call check(resolution(p,3,1)==5.and.resolution(p,3,4)==0)
  print *, 'DeltaR pairing checks passed'
contains
  subroutine check(ok)
    logical,intent(in) :: ok
    if (.not.ok) error stop 'DeltaR pairing check failed'
  end subroutine
end program
