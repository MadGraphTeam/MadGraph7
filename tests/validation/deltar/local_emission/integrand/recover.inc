! Restore damped ISR at its original real kinematics when BOTH
! independent first-emission outcomes are at or below its scale.
! The X complement is credited C E1 E2. In list 1 an outcome at
! q <= cut pays C E2, in list 2 it pays C E1. Each payment is
! independent of the draws in the list producing the outcome.
      subroutine recover_double(state,q,edge,cut,raw,e1,e2,credit,half_diff)
      type(ordered_debit),intent(inout) :: state
      double precision,intent(in) :: q(:,:),cut,raw,e1,e2
      integer,intent(in) :: edge
      double precision,intent(out) :: credit
      double precision,intent(inout) :: half_diff
      double precision diff
      credit=raw*e1*e2
      diff=0.5d0*raw*(e1-e2)
      call state%add(q,cut,0.5d0*raw*(e1+e2),credit)
      half_diff=half_diff+diff
! half_diff shifts the two whole lists by opposite amounts.
! Undo that shift on outcomes harder than the restored mark.
      where(q(:,:edge).gt.cut) state%emission(:,:edge)=state%emission(:,:edge)-diff
      where(q(:,edge+1:).gt.cut) state%emission(:,edge+1:)=state%emission(:,edge+1:)+diff
      end subroutine
