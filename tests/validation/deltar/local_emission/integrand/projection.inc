! DECLARATIONS
      integer dr_bin
      double precision drw(8,16),dr_pt
      double precision,parameter :: dr_edges(7)=[2d0,5d0,10d0,20d0,30d0,50d0,100d0]
      common/drw_obs/drw
      drw=0d0
! LEG
! Strip one radiation power and evaluate the two first-order densities.
! Keep the projection switch and the massive angular rejection together
! in version 1. Version 2 keeps all real terms above the Born floor.
! The physical rate below still uses the original split_real call.
               block
               integer b,z,c,ip,mk
               double precision gx,los(3),u,ry,rx,xx
               double precision unit(lo:hi),pt(lo:hi),wk(lo:hi),ff(lo:hi),kg(lo:hi)
               logical alt
               gx=law(leg)%density(sites(:,f))
               unit=1d0
               do z=1,2
                  alt=z.eq.2
                  c=merge(8,5,alt)
                  pt=res(lo:hi)
                  if (alt) pt=q(sec(lo:hi),f)
                  call split_real(flat,r(lo:hi),m(lo:hi),pt,q0,hard,deltar_ratio,unit,gx,
     $                 kg,wk,ff,2,.false.,0,pt0,.not.alt)
                  do b=lo,hi
                     mk=sec(b)
                     ip=leader(mk,f)
                     if (ip.eq.0) cycle
                     dr_pt=norm2(momenta(1:2,fks_i_d(mk),ip))
                     dr_bin=1+count(dr_pt.ge.dr_edges)
                     if (f.gt.naux) then
                        drw(dr_bin,c+2)=drw(dr_bin,c+2)+0.5d0*born(ib)*wk(b)
                        cycle
                     endif
! The X estimate of W1 uses the native phase-space volume in flat.
! No random Poisson factor is left in this estimate.
                     rx=r(b)
                     ry=wk(b)*flat*gx
                     drw(dr_bin,c)=drw(dr_bin,c)+ff(b)
                     drw(dr_bin,c+1)=drw(dr_bin,c+1)+ry
                     los=0d0
                     if (flat.gt.0d0) then
                        if (q(mk,f).le.q0) then
                           los(1)=rx
                        else if (res(b).le.q0) then
                           if (leg.le.nincoming) error stop 'unexpected ISR rejection'
                           los(2)=rx
                        else if (leg.le.nincoming.and.gx.gt.0d0.and.rx.gt.0d0) then
                           u=pt0**2/(q(mk,f)**2+pt0**2)
                           los(3)=u*min(rx,deltar_ratio*max(m(b),0d0))
                        endif
                     endif
                     xx=rx-los(1)
                     if (.not.alt) then
                        drw(dr_bin,1)=drw(dr_bin,1)+rx
                        drw(dr_bin,2:4)=drw(dr_bin,2:4)+los
                        if (q0.gt.deltar_qcut) drw(dr_bin,16)=drw(dr_bin,16)+los(1)
                        xx=xx-los(2)-los(3)
                     endif
                     drw(dr_bin,10+z)=drw(dr_bin,10+z)+abs(ff(b)+ry-xx)
                     if (abs(ff(b)+ry-xx).gt.1d-10*max(abs(rx),1d-20))
     $                    error stop 'wrong first-order density on the X fold'
                  enddo
               enddo
               end block
! EMPTY
         drw(1,13)=drw(1,13)+w0
! RADIATIVE
               dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
               dr_bin=1+count(dr_pt.ge.dr_edges)
               drw(dr_bin,14)=drw(dr_bin,14)+radiative(a,p)
! FINITE
                  dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                  dr_bin=1+count(dr_pt.ge.dr_edges)
                  drw(dr_bin,15)=drw(dr_bin,15)+fin(a)
