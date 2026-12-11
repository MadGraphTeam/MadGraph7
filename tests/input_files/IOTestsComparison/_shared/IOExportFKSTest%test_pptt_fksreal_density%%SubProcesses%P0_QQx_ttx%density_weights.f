      subroutine density_n_elements(n)
c     number of spin-density-matrix elements carried by each weight:
c     n_comb_b**2, the elements of the hermitian basis
      implicit none
      include 'density_info.inc'
      integer n
      n=n_comb_b**2
      end

      subroutine density_element(k, i, j, kind)
c     element k of the hermitian basis: kind 0 is rho_ii (W = E_ii),
c     1 Re_rho_ij (W = E_ij + E_ji), 2 Im_rho_ij (W = i(E_ij - E_ji)), i < j
      implicit none
      include 'density_info.inc'
      integer k, i, j, kind, n
      n=0
      do i=1,n_comb_b
        n=n+1
        if (n.eq.k) then
          j=i
          kind=0
          return
        endif
        do j=i+1,n_comb_b
          n=n+1
          if (n.eq.k) then
            kind=1
            return
          endif
          n=n+1
          if (n.eq.k) then
            kind=2
            return
          endif
        enddo
      enddo
      write (*,*) 'ERROR: no density-matrix element', k
      stop 1
      end

      subroutine density_set_element(k)
c     the projector W of element k: the matrix elements then return
c     Tr(W rho) instead of the sum over the helicities of the density legs
      implicit none
      include 'density_info.inc'
      integer k, i, j, kind
      call density_element(k, i, j, kind)
      dens_w(:,:)=(0d0,0d0)
      if (kind.eq.0) then
        dens_w(i,i)=(1d0,0d0)
      elseif (kind.eq.1) then
        dens_w(i,j)=(1d0,0d0)
        dens_w(j,i)=(1d0,0d0)
      else
        dens_w(i,j)=(0d0,1d0)
        dens_w(j,i)=(0d0,-1d0)
      endif
      dens_w_on=.true.
      dens_w_base(:,:)=dens_w(:,:)
      call density_virt_set_w(dens_w,n_comb_b,.true.)
      end

      subroutine density_frame_rephase(p, npart)
c     With density_nrk (run_card), before each matrix-element call in the
c     me_frame (p: the momenta it gets, npart = nexternal-1 for the Born,
c     nexternal for the real emission): the density matrix is taken in the
c     helicity frame {n,r,k} of the first density leg, the frame of the
c     matrix elements rotated so that this leg moves along +z with the z
c     axis in the (y,z) plane, exactly as the density mode of the reweight
c     module does (refchoicep and rotationp, components below 1d-10 of the
c     energy set to zero). A rotation multiplies the amplitude of each
c     helicity of a density leg by a phase, M_rot(c) = D(c) M(c), so
c     rho_rot = D rho D^dagger, and Tr(W rho_rot) = Tr(W' rho) with
c     W'(c2,c1) = W(c2,c1) D(c1) conjg(D(c2)): the matrix elements get W'.
c     The phases come from the HELAS wave functions of each density leg at
c     the momentum and at the rotated momentum (checked to be phases).
      use aloha_object
      implicit none
      include 'nexternal.inc'
      include 'density_info.inc'
      include 'run.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer npart
      double precision p(0:3,npart)
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer k, c, c1, c2, h, lpos(n_changing_b), i, j
      double precision pref(0:3), phi, theta, rot(3,3), q(0:3), qr(0:3)
      double precision qw, qx, qy, qz, s4, tr, mass
      double complex u(2,2), d(n_comb_b), e
      double precision cphi, sphi, cth, sth, eps
      parameter (eps=1d-10)
      if (.not.density_nrk) return
      call density_w_init()
      if (.not.dens_w_on) return
      do k=1,n_changing_b
        lpos(k)=pos_b(k)
        if (npart.eq.nexternal) then
          if (pos_b(k).ge.fks_i_d(nfksprocess)) lpos(k)=pos_b(k)+1
        endif
      enddo
c     refchoicep: the angles of the first density leg
      pref(0:3)=p(0:3,lpos(1))
      if (abs(pref(1)/pref(0)).lt.eps .and.
     &    abs(pref(2)/pref(0)).lt.eps) then
        phi=0d0
        theta=0d0
        if (abs(pref(3)/pref(0)).ge.eps .and. pref(3).lt.0d0)
     &    theta=4d0*atan(1d0)
      else
        phi=sign(1d0,pref(2))*acos(pref(1)/sqrt(pref(1)**2
     &    +pref(2)**2))
        theta=acos(pref(3)/sqrt(pref(1)**2+pref(2)**2+pref(3)**2))
      endif
c     rotationp: new (x,y,z) = (n,r,k)
      cphi=cos(phi)
      sphi=sin(phi)
      cth=cos(theta)
      sth=sin(theta)
      rot(1,1)=-sphi
      rot(1,2)=cphi
      rot(1,3)=0d0
      rot(2,1)=-cphi*cth
      rot(2,2)=-sphi*cth
      rot(2,3)=sth
      rot(3,1)=cphi*sth
      rot(3,2)=sphi*sth
      rot(3,3)=cth
c     its SU(2) element, U = qw - i (qx,qy,qz).sigma, from the quaternion
      tr=rot(1,1)+rot(2,2)+rot(3,3)
      if (tr.gt.0d0) then
        s4=2d0*sqrt(tr+1d0)
        qw=s4/4d0
        qx=(rot(3,2)-rot(2,3))/s4
        qy=(rot(1,3)-rot(3,1))/s4
        qz=(rot(2,1)-rot(1,2))/s4
      elseif (rot(1,1).gt.rot(2,2) .and. rot(1,1).gt.rot(3,3)) then
        s4=2d0*sqrt(1d0+rot(1,1)-rot(2,2)-rot(3,3))
        qw=(rot(3,2)-rot(2,3))/s4
        qx=s4/4d0
        qy=(rot(1,2)+rot(2,1))/s4
        qz=(rot(1,3)+rot(3,1))/s4
      elseif (rot(2,2).gt.rot(3,3)) then
        s4=2d0*sqrt(1d0+rot(2,2)-rot(1,1)-rot(3,3))
        qw=(rot(1,3)-rot(3,1))/s4
        qx=(rot(1,2)+rot(2,1))/s4
        qy=s4/4d0
        qz=(rot(2,3)+rot(3,2))/s4
      else
        s4=2d0*sqrt(1d0+rot(3,3)-rot(1,1)-rot(2,2))
        qw=(rot(2,1)-rot(1,2))/s4
        qx=(rot(1,3)+rot(3,1))/s4
        qy=(rot(2,3)+rot(3,2))/s4
        qz=s4/4d0
      endif
      u(1,1)=dcmplx(qw,-qz)
      u(1,2)=dcmplx(-qy,-qx)
      u(2,1)=dcmplx(qy,-qx)
      u(2,2)=dcmplx(qw,qz)
      d(:)=(1d0,0d0)
      do k=1,n_changing_b
        q(0:3)=p(0:3,lpos(k))
        qr(0)=q(0)
        do i=1,3
          qr(i)=0d0
          do j=1,3
            qr(i)=qr(i)+rot(i,j)*q(j)
          enddo
          if (abs(qr(i)/qr(0)).lt.eps) qr(i)=0d0
        enddo
        mass=sqrt(max(q(0)**2-q(1)**2-q(2)**2-q(3)**2,0d0))
        do c=1,n_comb_b
          h=allow_hel_b((c-1)*n_changing_b+k)
          call density_leg_phase(dens_wf_b(k),q,qr,mass,h,u,rot,e)
          d(c)=d(c)*e
        enddo
      enddo
      do c1=1,n_comb_b
        do c2=1,n_comb_b
          dens_w(c2,c1)=dens_w_base(c2,c1)*d(c1)*dconjg(d(c2))
        enddo
      enddo
      call density_virt_set_w(dens_w,n_comb_b,.true.)
      end

      subroutine density_leg_phase(wf, q, qr, mass, h, u, rot, e)
c     The phase e of the HELAS wave function of helicity h at the rotated
c     momentum qr relative to the rotated wave function at q:
c       OXXXXX (wf=1):  fo(qr) = e fo(q) S^-1
c       IXXXXX (wf=-1): fi(qr) = e S fi(q)
c       VXXXXX (wf=3):  v(qr)  = e R v(q)
c     with S = diag(u,u) the spinor rotation (chiral representation), so
c     that the amplitude is multiplied by e. Stops if the two are not
c     proportional (|e| /= 1).
      use aloha_object
      implicit none
      integer wf, h
      double precision q(0:3), qr(0:3), mass, rot(3,3)
      double complex u(2,2), e
      type(aloha) w0, w1
      double complex g(4), num
      double precision den
      integer a, b
      if (wf.eq.0) then
        e=(1d0,0d0)
        return
      endif
      if (wf.eq.1) then
        call oxxxxx(q,mass,h,+1,1,w0)
        call oxxxxx(qr,mass,h,+1,1,w1)
c       g = fo(q) S^-1, S^-1 = diag(u^dagger,u^dagger)
        do b=1,2
          g(b)=(0d0,0d0)
          g(b+2)=(0d0,0d0)
          do a=1,2
            g(b)=g(b)+w0%w(a)*dconjg(u(b,a))
            g(b+2)=g(b+2)+w0%w(a+2)*dconjg(u(b,a))
          enddo
        enddo
      elseif (wf.eq.-1) then
        call ixxxxx(q,mass,h,-1,1,w0)
        call ixxxxx(qr,mass,h,-1,1,w1)
c       g = S fi(q)
        do a=1,2
          g(a)=(0d0,0d0)
          g(a+2)=(0d0,0d0)
          do b=1,2
            g(a)=g(a)+u(a,b)*w0%w(b)
            g(a+2)=g(a+2)+u(a,b)*w0%w(b+2)
          enddo
        enddo
      else
        call vxxxxx(q,mass,h,+1,w0)
        call vxxxxx(qr,mass,h,+1,w1)
        g(1)=w0%w(1)
        do a=1,3
          g(a+1)=(0d0,0d0)
          do b=1,3
            g(a+1)=g(a+1)+rot(a,b)*w0%w(b+1)
          enddo
        enddo
      endif
      num=(0d0,0d0)
      den=0d0
      do a=1,4
        num=num+w1%w(a)*dconjg(g(a))
        den=den+abs(g(a))**2
      enddo
      e=num/den
      if (abs(abs(e)-1d0).gt.1d-6) then
        write (*,*) 'ERROR in density_leg_phase: the rotated wave'
        write (*,*) 'function is not a phase times the one at the rotated'
        write (*,*) 'momentum', wf, h, abs(e)
        stop 1
      endif
      e=e/abs(e)
      end

      subroutine density_unset()
      implicit none
      include 'density_info.inc'
      dens_w_on=.false.
      call density_virt_set_w(dens_w,n_comb_b,.false.)
      end

      subroutine density_element_label(k, label)
c     the label of element k, e.g. 'dens rho_11' or 'dens Im_rho_12'
      implicit none
      integer k, i, j, kind
      character*(*) label
      character*3 prefix(0:2)
      data prefix /'   ','Re_','Im_'/
      call density_element(k, i, j, kind)
      write (label,'(a,a,a,i0,a,i0)') 'dens ', trim(prefix(kind)),
     &     'rho_', i, '_', j
      end
