! Optional observer inserted into sign_trace. Every attempted MINT point
! contributes a vector, including zero points. Before row selection sum the
! actual negative magnitudes of all rows, not just the eventual LHE row.
      subroutine proposal(vn,hit,bound,absolute,signed_total,cuts)
      use weight_lines,only: icontr,group_size,group_member,niproc,
     $     H_event,unwgt,itype,nFKS,parton_iproc,deltar_keep
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      integer,intent(in) :: vn
      logical,intent(in) :: hit,cuts
      double precision,intent(in) :: bound,absolute,signed_total
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer leader,row,k,i,j,t,category,m,src,srow
      integer,save :: out=0
      double precision w,keep,loss,part,mass(5,2),norm(2),total(2)
      logical pure_cut,touched
      if (out==0) open(newunit=out,file='sign_proposals.dat',status='replace',action='write')
      if (bound<=0d0.or.absolute<0d0) error stop 'invalid bound or point norm'
      mass=0d0
      norm=0d0
      total=0d0
      if (absolute>0d0) then
         do leader=1,icontr
            if (group_size(leader)==0) cycle
            do row=1,niproc(leader)
               w=unwgt(row,leader)
               if (w==0d0) cycle
               keep=1d0
               if (deltar_mode==1.and.allocated(deltar_keep)) keep=deltar_keep(row,leader)
               total=total+[w,w*keep]
               norm=norm+abs([w,w*keep])
               if (w>=0d0) cycle
! Classes: H solely from Born-pass/jet-fail histories, remaining H,
! ordinary S whose sign depends on jet-fail terms, remaining S, residual.
               if (vn==1) then
                  if (H_event(leader)) error stop 'H in virtual stream'
                  category=5
               elseif (.not.cuts) then
                  category=merge(2,4,H_event(leader))
               elseif (H_event(leader)) then
                  pure_cut=.true.
                  do m=0,nmoves
                     if (.not.source_group(m,leader,row,src,srow)) cycle
                     do k=1,group_size(src)
                        i=group_member(k,src)
                        if (parton_iproc(srow,i)==0d0) cycle
                        if (lines(i)%cuts/=1.or..not.lines(i)%failed_jet) pure_cut=.false.
                     enddo
                  enddo
                  category=merge(1,2,pure_cut)
               else
                  loss=0d0
                  touched=.false.
                  do k=1,group_size(leader)
                     i=group_member(k,leader)
                     t=itype(i)
                     if (.not.((t>=4.and.t<=6).or.t==11.or.t==12)) cycle
                     if (.not.lines(i)%failed_jet) cycle
                     do j=1,iproc_save(nFKS(i))
                        if (eto(j,nFKS(i))/=row) cycle
                        part=parton_iproc(j,i)
                        if (part==0d0) cycle
                        loss=loss+part
                        touched=.true.
                     enddo
                  enddo
                  category=merge(3,4,touched.and.prior(row,leader)-loss>=0d0)
               endif
               mass(category,:)=mass(category,:)-[w,w*keep]
            enddo
         enddo
      endif
      if (abs(norm(1)-absolute)>1d-10*absolute.or.
     $    any(abs(total-signed_total)>1d-9*absolute).or.
     $    any(abs(2d0*sum(mass,dim=1)+total-norm)>1d-10*absolute))
     $    error stop 'proposal signs do not close'
      write(out,'(2(i0,1x),*(es26.17e3,1x))') vn,merge(1,0,hit),
     $     absolute/bound,signed_total/bound,norm(2)/bound,mass/bound
      end subroutine
