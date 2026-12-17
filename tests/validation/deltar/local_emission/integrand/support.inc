! If the underlying Born factorisation scale has not reached the
! upper edge of the forced heavy-flavour region, there is no ordinary
! shower history to normalise to that Born. Transfer the resolved target
! to F. The projection, when requested, remains identical for both laws.
               if (is.gt.0.and.flat.gt.0d0) then
                  if (sqrt(scales2(3,is)).le.shower_floor(parton_pdg_uborn(1:2,jb,is))) then
                     k(lo:hi)=0d0
                     y(lo:hi)=0d0
                     shortfall=0d0
                     do a=lo,hi
                        if (res(a).le.q0) cycle
                        fin(a)=r(a)
                        if (.not.deltar_project.or.r(a).le.0d0.or.pt0.le.0d0) cycle
                        if (law(leg)%density(sites(:,f)).le.0d0) cycle
                        fin(a)=r(a)-(pt0/hypot(res(a),pt0))**2*min(r(a),deltar_ratio*max(0d0,m(a)))
                     enddo
                  endif
               endif
