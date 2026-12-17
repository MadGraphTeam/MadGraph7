! DECLARATIONS
      integer dr_z,dr_kernel,dr_screen,dr_bin,dr_col,dr_list,dr_other,dr_site,dr_lo,dr_hi
      logical dr_analytic,dr_prod,dr_initial
      double precision drw(8,20),dr_lambda,dr_sign,dr_pt,dr_tau,dr_a1,dr_k,dr_b,dr_t1
      double precision,parameter :: dr_edges(7)=[2d0,5d0,10d0,20d0,30d0,50d0,100d0]
      double precision,allocatable :: dr_fac(:,:),dr_q(:,:),dr_first(:,:),dr_binned(:,:)
      double precision dr_norm(size(first_norms))
      common/drw_obs/drw
      drw=0d0
! BEGIN
         if (share.or.deltar_ordered.or..not.deltar_sudakov_remnant.or.deltar_run_hard.or.
     $       deltar_kernel.ne.2.or.deltar_screen.ne.1) error stop 'unexpected paired emission settings'
         allocate(dr_fac(na,nfold),dr_q(na,nfold),dr_first(na,nfold),dr_binned(8,2))
         dr_norm=first_norms
! z=-1 evaluates the derivative at the origin. z=0,...,8 run the
! actual capped estimator. End at the unmodified production point.
         do dr_z=-1,8
           dr_analytic=dr_z.eq.-1
           dr_screen=merge(0,deltar_screen,dr_analytic)
           dr_lambda=merge(1d0,2d0**(dr_z-8),dr_analytic)
           dr_col=dr_z+8
           dr_binned=0d0
           do dr_kernel=1,2
             dr_initial=dr_analytic.and.dr_kernel.eq.1
             dr_prod=dr_z.eq.8.and.dr_kernel.eq.2
             dr_sign=merge(1d0,-1d0,dr_kernel.eq.2)
             first_norms=dr_norm
             base=nlo(ib)
             if (dr_lambda.ne.1d0) base=born(ib)+dr_lambda*(nlo(ib)-born(ib))
! CACHE
               r(a)=dr_lambda*rw(j,s,f)
               m(a)=dr_lambda*mc(j,s,f)
               if (.not.dr_initial) then
                  res(a)=dr_q(a,f)
                  fac(a)=dr_fac(a,f)
                  if (dr_analytic) fac(a)=1d0
                  if (dr_lambda.ne.1d0) fac(a)=1d0+dr_lambda*(fac(a)-1d0)
                  cycle
               endif
! FACTOR
            if (dr_initial) then
               dr_fac(:,f)=fac
               dr_q(:,f)=res
               fac=1d0
            endif
! X
               if (dr_analytic) then
                  do a=1,na
                     i=leader(sec(a),f)
                     if (i.eq.0) cycle
                     dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                     dr_bin=1+count(dr_pt.ge.dr_edges)
                     if (dr_initial) then
                        drw(dr_bin,1)=drw(dr_bin,1)+r(a)
                        drw(dr_bin,2)=drw(dr_bin,2)+fin(a)
                        dr_first(a,f)=fin(a)
                     else
                        drw(dr_bin,20)=drw(dr_bin,20)+abs(fin(a)-dr_first(a,f))
                     endif
! F is an X term and neither Y list contains the site itself.
                     if (fin(a).eq.0d0) cycle
                     dr_tau=0.5d0*sum(hazard,mask=t.gt.res(a))
                     drw(dr_bin,4)=drw(dr_bin,4)-dr_sign*dr_tau*fin(a)
                  enddo
               endif
! FINITE
                  if (.not.dr_analytic) then
                     dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                     dr_bin=1+count(dr_pt.ge.dr_edges)
                     dr_binned(dr_bin,dr_kernel)=dr_binned(dr_bin,dr_kernel)+fin(a)
                  endif
                  if (dr_prod) unwgt(row(a),i)=fin(a)
! DERIVATIVE
         if (dr_analytic) then
            dr_b=born(ib)
            do dr_list=1,2
! a1 is an independent, opposite-list debit. At first order the
! crossed complement does not yet contribute a half-difference.
               dr_other=3-dr_list
               dr_lo=ends(dr_other-1)+1
               dr_hi=ends(dr_other)
               dr_a1=base-dr_b-dr_b*sum(strength(:,dr_lo:dr_hi)-hazard(:,dr_lo:dr_hi))
               do p=ends(dr_list-1)+1,ends(dr_list)
                  do a=1,na
                     dr_k=hazard(a,p)
                     dr_t1=dr_b*strength(a,p)
                     if (dr_initial) dr_first(a,p+naux)=dr_t1
                     if (dr_k.eq.0d0) cycle
                     i=leader(sec(a),p+naux)
                     if (i.eq.0) error stop 'missing derivative carrier'
                     dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                     dr_bin=1+count(dr_pt.ge.dr_edges)
                     if (dr_initial) then
                        drw(dr_bin,3)=drw(dr_bin,3)+0.5d0*dr_t1
                     else
                        drw(dr_bin,20)=drw(dr_bin,20)+0.5d0*abs(dr_t1-dr_first(a,p+naux))
                     endif
! The emission at site p competes with every *other* site on this
! list. At a tie compete() gives priority to the earlier site.
                     dr_tau=0d0
                     do dr_site=ends(dr_list-1)+1,ends(dr_list)
                        if (dr_site.eq.p) cycle
                        dr_tau=dr_tau+sum(hazard(:,dr_site),mask=t(:,dr_site).gt.t(a,p).or.
     $                      (t(:,dr_site).eq.t(a,p).and.dr_site.lt.p))
                     enddo
                     drw(dr_bin,5)=drw(dr_bin,5)-0.5d0*dr_sign*dr_tau*dr_t1
                     drw(dr_bin,6)=drw(dr_bin,6)+0.5d0*dr_sign*dr_k*dr_a1
                     drw(dr_bin,7)=drw(dr_bin,7)+0.5d0*dr_sign*dr_b*dr_k*(dr_fac(a,p+naux)-1d0)
                  enddo
               enddo
            enddo
            cycle
         endif
! RADIATIVE
               dr_pt=norm2(momenta(1:2,fks_i_d(sec(a)),i))
               dr_bin=1+count(dr_pt.ge.dr_edges)
               dr_binned(dr_bin,dr_kernel)=dr_binned(dr_bin,dr_kernel)+radiative(a,p)
               if (dr_prod) unwgt(row(a),i)=radiative(a,p)
! END
           enddo
           if (.not.dr_analytic) drw(:,dr_col)=drw(:,dr_col)+(dr_binned(:,2)-dr_binned(:,1))/dr_lambda**2
         enddo
         drw(:,17:18)=drw(:,17:18)+dr_binned
         drw(1,19)=drw(1,19)+w0
         deallocate(dr_fac,dr_q,dr_first,dr_binned)
