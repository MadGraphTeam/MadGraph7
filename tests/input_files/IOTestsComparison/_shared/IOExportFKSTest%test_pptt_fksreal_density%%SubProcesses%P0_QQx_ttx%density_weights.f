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

      subroutine density_frame_rephase(p_in, p, npart)
c     Before each matrix-element call in the me_frame (p_in: the momenta
c     of the wrapper, p: those the matrix element gets, npart =
c     nexternal-1 for the Born, nexternal for the real emission): with the
c     density options of Cards/reweight_card.dat (density_frame.dat), the
c     density matrix is taken in the frame of the density mode of the
c     reweight module (density_rwf_project, density_rw_frame_fks.inc).
c     Otherwise, with density_nrk (run_card), before each call in the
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
      double precision p_in(0:3,npart), p(0:3,npart)
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer k, c, c1, c2, h, lpos(n_changing_b), i, j
      double precision pref(0:3), phi, theta, rot(3,3), q(0:3), qr(0:3)
      double precision qw, qx, qy, qz, s4, tr, mass
      double complex u(2,2), d(n_comb_b), e
      double precision cphi, sphi, cth, sth, eps
      parameter (eps=1d-10)
      call density_w_init()
      if (.not.dens_w_on) return
      call density_rwf_init()
      if (rwf_on) then
        if (density_nrk) then
          write (*,*) 'ERROR: density_nrk (run_card) and the density ',
     &      'options of the reweight_card both set the frame: use ',
     &      'helicity_direction instead of density_nrk'
          stop 1
        endif
        call density_rwf_project(p_in, p, npart)
        return
      endif
      if (.not.density_nrk) return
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


c**************************************************************************
c     The density matrix in the frame of the density mode of the reweight
c     module (LO), as set by the density options of Cards/reweight_card.dat
c     (particle_in_density_matrix, boost_choice, helicity_direction,
c     axis_referential, symmetrise_initial_state, order_helicities). The
c     launch checks them and writes density_frame.dat in each P directory
c     (madgraph/various/density_frame.py); without that file, or with
c     ACTIVE F in it, nothing here is used.
c
c     The reweight module evaluates the tree-level matrix element with the
c     momenta of the event in the frame F' it builds from their lab-frame
c     values (DensityInterface.calculate_matrix_element):
c       1. the lab frame: here, the FKS momenta boosted by ybst_til_tolab,
c          the boost the analyses and the event files use;
c       2. boost_choice: the single boost (HELAS boostx) to the rest frame
c          of the chosen legs, none for [0];
c       3. helicity_direction: ROTATIONP(phi, theta) with the angles
c          REFCHOICEP gives for the chosen legs, phi = theta = 0 for [0]
c          (which still maps (x,y,z) to (y,-x,z)); theta + pi if the beam
c          of axis_referential moves along -z; and the components below
c          1d-6 of each momentum set to zero, as in all_matrix.f.
c     The matrix elements here keep the momenta of the me_frame (frame F):
c     only the projector W changes. F' = L F with L a Lorentz
c     transformation, and the HELAS wave function of a density leg of
c     helicity h' at its momentum in F' is a combination of the transformed
c     ones at its momentum in F,
c       WF(L q, h') = sum_h C(h',h) T(L) WF(q, h),
c     T(L) = S(L) acting on an IXXXXX spinor, S(L)^-1 on an OXXXXX one
c     (from the right), L on a VXXXXX vector. C is unitary (a rotation of
c     the little group of q) and diagonal for a rotation (density_nrk).
c     The amplitudes follow, M'(h') = sum_h C(h',h) M(h), so that
c     rho' = C rho C^dagger, and Tr(W rho') = Tr(W' rho) with
c     W' = C^dagger W C: the matrix elements in F get W' and return the
c     element W of the density matrix in F'. C is obtained from the HELAS
c     wave functions themselves (least squares, checked to be exact up to
c     the 1d-6 of ROTATIONP and unitary), so that the phase conventions of
c     F' are exactly those of the reweight module.
c     With symmetrise_initial_state, W' is the average of those of theta
c     and theta + pi: the normalised density matrix is then that of the
c     reweight module (its sum of the two, normalised by its trace).
c     The density legs are ordered as particle_in_density_matrix and their
c     helicity combinations as order_helicities (default {+1,-1} for a
c     spin 1/2, {+1,0,-1} for a spin 1, the first leg the slowest): the
c     element (I,J) of each weight is that of the reweight module.
c**************************************************************************

      subroutine density_rwf_init()
c     Reads density_frame.dat, once (in the directory of the job, or in
c     the P directory above it). Lines:
c       ACTIVE T|F
c       SYMMETRISE T|F
c       SELECT isel n pdg(1..n) obs nrank rank(1..nrank)
c         isel 1 particle_in_density_matrix, 2 boost_choice,
c         3 helicity_direction; n=0: not used; obs the code of the
c         observable ranking identical particles (0 none, see
c         density_rwf_observable), ranks 0-based as in the reweight_card
c       AXIS pdg (0: none)
c       COMBOS n_comb n_changing h(1..n_comb*n_changing)
      implicit none
      include 'density_info.inc'
      character*512 buff
      character*16 key
      integer lun, ios, i, k, isel, n, nobs, nr, nc, nchg
      integer pdgs(rwf_maxsel), rks(rwf_maxsel)
      logical lval, done
      data done /.false./
      save done
      if (done) return
      done=.true.
      rwf_on=.false.
      rwf_sym=.false.
      rwf_axis=0
      do isel=1,3
        rwf_n(isel)=0
        rwf_obs(isel)=0
        rwf_nrank(isel)=0
      enddo
      rwf_have_combos=.false.
      open(newunit=lun,file='density_frame.dat',status='old',
     &     iostat=ios)
      if (ios.ne.0) open(newunit=lun,file='../density_frame.dat',
     &     status='old',iostat=ios)
      if (ios.ne.0) return
      do
        read(lun,'(a)',iostat=ios) buff
        if (ios.ne.0) exit
        buff=adjustl(buff)
        if (len_trim(buff).eq.0 .or. buff(1:1).eq.'#') cycle
        k=index(buff,' ')
        key=buff(1:k-1)
        if (key.eq.'ACTIVE') then
          read(buff(k:),*) lval
          rwf_on=lval
        elseif (key.eq.'SYMMETRISE') then
          read(buff(k:),*) lval
          rwf_sym=lval
        elseif (key.eq.'AXIS') then
          read(buff(k:),*) rwf_axis
        elseif (key.eq.'SELECT') then
          read(buff(k:),*) isel, n
          if (isel.lt.1 .or. isel.gt.3 .or. n.lt.0 .or.
     &        n.gt.rwf_maxsel) then
            write (*,*) 'ERROR in density_frame.dat: ', trim(buff)
            stop 1
          endif
          read(buff(k:),*) isel, n, (pdgs(i),i=1,n), nobs, nr
          if (nr.lt.0 .or. nr.gt.rwf_maxsel) then
            write (*,*) 'ERROR in density_frame.dat: ', trim(buff)
            stop 1
          endif
          read(buff(k:),*) isel, n, (pdgs(i),i=1,n), nobs, nr,
     &         (rks(i),i=1,nr)
          rwf_n(isel)=n
          rwf_obs(isel)=nobs
          rwf_nrank(isel)=nr
          do i=1,n
            rwf_pdg(i,isel)=pdgs(i)
          enddo
          do i=1,nr
            rwf_rank(i,isel)=rks(i)
          enddo
        elseif (key.eq.'COMBOS') then
          read(buff(k:),*) nc, nchg
          if (nc.ne.n_comb_b .or. nchg.ne.n_changing_b) then
            write (*,*) 'ERROR in density_frame.dat: ', nc,
     &        ' combinations of ', nchg, ' legs, the output has ',
     &        n_comb_b, ' of ', n_changing_b
            stop 1
          endif
          read(buff(k:),*) nc, nchg, (rwf_hel(i),i=1,nc*nchg)
          rwf_have_combos=.true.
        else
          write (*,*) 'ERROR in density_frame.dat: unknown line ',
     &      trim(buff)
          stop 1
        endif
      enddo
      close(lun)
      if (rwf_on) then
        if (rwf_n(1).ne.n_changing_b .or. .not.rwf_have_combos) then
          write (*,*) 'ERROR in density_frame.dat: it needs the ',
     &      n_changing_b, ' legs of the density matrix and COMBOS'
          stop 1
        endif
        do k=1,n_changing_b
          if (dens_wf_b(k).eq.0) then
            write (*,*) 'ERROR: the frame of the reweight_card needs ',
     &        'the HELAS wave function of each density leg (a Dirac ',
     &        'fermion or a vector), not that of leg ', pos_b(k)
            stop 1
          endif
        enddo
        write (*,*) 'Density matrix: frame of the density options of ',
     &    'Cards/reweight_card.dat (density_frame.dat)'
      endif
      end


      double precision function density_rwf_observable(iobs, q)
c     The observables of lhe_parser.FourMomentum that rank identical
c     particles in the reweight_card (codes of density_frame.py)
      implicit none
      integer iobs
      double precision q(0:3), n2, pt2
      pt2=q(1)**2+q(2)**2
      n2=pt2+q(3)**2
      if (iobs.eq.1) then
        density_rwf_observable=sqrt(max(q(0)**2-n2,0d0))
      elseif (iobs.eq.2) then
        density_rwf_observable=q(0)**2-n2
      elseif (iobs.eq.3) then
        density_rwf_observable=sqrt(pt2)
      elseif (iobs.eq.4) then
        density_rwf_observable=0.5d0*log((sqrt(n2)+q(3))/
     &                                   (sqrt(n2)-q(3)))
      elseif (iobs.eq.5) then
        density_rwf_observable=0.5d0*log((q(0)+q(3))/(q(0)-q(3)))
      elseif (iobs.eq.6) then
        density_rwf_observable=pt2
      elseif (iobs.eq.7) then
        density_rwf_observable=sqrt(n2)
      elseif (iobs.eq.8) then
        density_rwf_observable=n2
      elseif (iobs.eq.9) then
        density_rwf_observable=atan(sqrt(pt2/q(3)**2))
      else
        write (*,*) 'ERROR: unknown observable code', iobs
        stop 1
      endif
      end


      subroutine density_rwf_select(isel, npart, pdgc, usr, plab, pos)
c     The legs of selection isel, as chose_particle_user_input of the
c     reweight module finds them: for each pdg code of the selection, the
c     legs with that code, in the order of the process as the user wrote
c     it (usr, the user number of each leg, 0 for the FKS parton which is
c     never selected); with an observable, ranked by decreasing value on
c     the lab-frame momenta, unless two legs of a code have the same value;
c     the j-th code takes the candidate of rank rank(j), or the k-th for
c     its k-th occurrence.
      implicit none
      include 'density_info.inc'
      integer isel, npart, pdgc(npart), usr(npart), pos(rwf_maxsel)
      double precision plab(0:3,npart)
      double precision density_rwf_observable
      external density_rwf_observable
      integer maxc
      parameter (maxc=64)
      integer j, r, k, m, pid, nc, rank, cand(maxc), tmp
      double precision val(maxc), vtmp
      logical tie, ranked
      integer ncand(rwf_maxsel), candl(maxc,rwf_maxsel)
      double precision vall(maxc,rwf_maxsel)
c     the candidates of each code of the selection
      tie=.false.
      do j=1,rwf_n(isel)
        pid=rwf_pdg(j,isel)
        nc=0
c       in increasing user number: the original order
        do m=1,npart
          do r=1,npart
            if (usr(r).eq.m .and. pdgc(r).eq.pid) then
              nc=nc+1
              cand(nc)=r
              if (rwf_obs(isel).ne.0) val(nc)=
     &          density_rwf_observable(rwf_obs(isel),plab(0,r))
            endif
          enddo
        enddo
        if (nc.eq.0) then
          write (*,*) 'ERROR: the pdg code ', pid, ' of selection ',
     &      isel, ' of the reweight_card is not in the process'
          stop 1
        endif
        ncand(j)=nc
        do k=1,nc
          candl(k,j)=cand(k)
          vall(k,j)=0d0
          if (rwf_obs(isel).ne.0) vall(k,j)=val(k)
        enddo
        if (rwf_obs(isel).ne.0) then
          do k=1,nc
            do m=k+1,nc
              if (val(k).eq.val(m)) tie=.true.
            enddo
          enddo
        endif
      enddo
      ranked=rwf_obs(isel).ne.0 .and. .not.tie
      do j=1,rwf_n(isel)
        nc=ncand(j)
        if (ranked) then
c         decreasing value (insertion sort: stable)
          do k=2,nc
            tmp=candl(k,j)
            vtmp=vall(k,j)
            m=k-1
            do while (m.ge.1)
              if (vall(m,j).ge.vtmp) exit
              candl(m+1,j)=candl(m,j)
              vall(m+1,j)=vall(m,j)
              m=m-1
            enddo
            candl(m+1,j)=tmp
            vall(m+1,j)=vtmp
          enddo
        endif
        if (rwf_obs(isel).ne.0 .and. rwf_nrank(isel).gt.0) then
          rank=rwf_rank(j,isel)
        else
          rank=0
          do k=1,j-1
            if (rwf_pdg(k,isel).eq.rwf_pdg(j,isel)) rank=rank+1
          enddo
        endif
        if (rank.lt.0 .or. rank.ge.nc) then
          write (*,*) 'ERROR: not enough legs with pdg code ',
     &      rwf_pdg(j,isel), ' for selection ', isel,
     &      ' of the reweight_card'
          stop 1
        endif
        pos(j)=candl(rank+1,j)
        do k=1,j-1
          if (pos(k).eq.pos(j)) then
            write (*,*) 'ERROR: the same leg is selected twice in ',
     &        'selection ', isel, ' of the reweight_card'
            stop 1
          endif
        enddo
      enddo
      end


      subroutine density_rwf_boost(q, lam, al, ar)
c     The boost of HELAS boostx(p, q, pout): velocity q(1:3)/q(0), as a
c     Lorentz matrix lam (pout = lam p) and its SL(2,C) elements on the
c     left-handed (al, HELAS spinor components 1-2) and right-handed (ar,
c     3-4) Weyl spinors: exp(-+ eta n.sigma/2) for the rapidity eta along
c     the unit vector n. q timelike; q(1:3)=0 is the identity.
      implicit none
      double precision q(0:3), lam(0:3,0:3)
      double complex al(2,2), ar(2,2)
      double precision m, g, gb(3), b2, ch, sh, n(3), qq
      integer i, j
      lam(:,:)=0d0
      do i=0,3
        lam(i,i)=1d0
      enddo
      al(:,:)=(0d0,0d0)
      ar(:,:)=(0d0,0d0)
      al(1,1)=(1d0,0d0)
      al(2,2)=(1d0,0d0)
      ar(1,1)=(1d0,0d0)
      ar(2,2)=(1d0,0d0)
      qq=sqrt(q(1)**2+q(2)**2+q(3)**2)
      if (qq.eq.0d0) return
      m=sqrt((q(0)-qq)*(q(0)+qq))
      g=q(0)/m
      do i=1,3
        gb(i)=q(i)/m
        n(i)=q(i)/qq
      enddo
      b2=gb(1)**2+gb(2)**2+gb(3)**2
      lam(0,0)=g
      do i=1,3
        lam(0,i)=gb(i)
        lam(i,0)=gb(i)
        do j=1,3
          lam(i,j)=lam(i,j)+gb(i)*gb(j)/(g+1d0)
        enddo
      enddo
c     cosh(eta/2), sinh(eta/2) with cosh(eta) = g
      ch=sqrt((g+1d0)/2d0)
      sh=qq/m/sqrt(2d0*(g+1d0))
c     n.sigma = ((n3, n1 - i n2), (n1 + i n2, -n3))
      ar(1,1)=dcmplx(ch+sh*n(3),0d0)
      ar(1,2)=dcmplx(sh*n(1),-sh*n(2))
      ar(2,1)=dcmplx(sh*n(1),sh*n(2))
      ar(2,2)=dcmplx(ch-sh*n(3),0d0)
      al(1,1)=dcmplx(ch-sh*n(3),0d0)
      al(1,2)=dcmplx(-sh*n(1),sh*n(2))
      al(2,1)=dcmplx(-sh*n(1),-sh*n(2))
      al(2,2)=dcmplx(ch+sh*n(3),0d0)
      end


      subroutine density_rwf_rotation(phi, theta, lam, u)
c     ROTATIONP(phi, theta) of all_matrix.f (without its zeroing of small
c     components): the new (x,y,z) are (n,r,k), as a Lorentz matrix lam
c     and its SU(2) element u (the same on both Weyl spinors), from the
c     quaternion of the rotation, as density_frame_rephase builds it.
      implicit none
      double precision phi, theta, lam(0:3,0:3)
      double complex u(2,2)
      double precision rot(3,3), cphi, sphi, cth, sth, tr, s4
      double precision qw, qx, qy, qz
      integer i, j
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
      lam(:,:)=0d0
      lam(0,0)=1d0
      do i=1,3
        do j=1,3
          lam(i,j)=rot(i,j)
        enddo
      enddo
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
      end


      subroutine density_rwf_refchoicep(pref, phi, theta)
c     f77_refchoicep of all_matrix.f: the angles that put pref along +z
      implicit none
      double precision pref(0:3), phi, theta
      double precision eps
      parameter (eps=1d-6)
      logical warned
      data warned /.false./
      save warned
      if (abs(pref(1)/pref(0)).lt.eps .and.
     &    abs(pref(2)/pref(0)).lt.eps) then
        phi=0d0
        theta=0d0
        if (abs(pref(3)/pref(0)).lt.eps) then
          if (.not.warned) write (*,*) 'The chosen particle is ',
     &      'immobile. Cannot use it as reference for the helicity ',
     &      'basis, using phi = theta = 0 (printed once)'
          warned=.true.
        elseif (pref(3).lt.0d0) then
          theta=4d0*atan(1d0)
        endif
      else
        phi=sign(1d0,pref(2))*acos(pref(1)/sqrt(pref(1)**2
     &    +pref(2)**2))
        theta=acos(pref(3)/sqrt(pref(1)**2+pref(2)**2+pref(3)**2))
      endif
      end


      subroutine density_rwf_rotationp(p, phi, theta, prot)
c     f77_rotationp of all_matrix.f for one momentum, with its zeroing of
c     the components below 1d-6 of |p|
      implicit none
      double precision p(0:3), phi, theta, prot(0:3)
      double precision eps, pnorm
      parameter (eps=1d-6)
      prot(0)=p(0)
      pnorm=sqrt(p(1)**2+p(2)**2+p(3)**2)
      if (pnorm.eq.0d0) pnorm=1d0
      prot(1)=-sin(phi)*p(1)+cos(phi)*p(2)
      if (abs(prot(1))/pnorm.lt.eps) prot(1)=0d0
      prot(2)=-cos(phi)*cos(theta)*p(1)-sin(phi)*cos(theta)*p(2)
     &        +sin(theta)*p(3)
      if (abs(prot(2))/pnorm.lt.eps) prot(2)=0d0
      prot(3)=cos(phi)*sin(theta)*p(1)+sin(phi)*sin(theta)*p(2)
     &        +cos(theta)*p(3)
      if (abs(prot(3))/pnorm.lt.eps) prot(3)=0d0
      end


      subroutine density_rwf_csolve(n, a, b, x)
c     x = a^-1 b for a complex n x n matrix a (n <= 3), Gaussian
c     elimination with partial pivoting; a and b are overwritten
      implicit none
      integer n
      double complex a(3,3), b(3), x(3), f, t
      integer i, j, k, piv
      do k=1,n
        piv=k
        do i=k+1,n
          if (abs(a(i,k)).gt.abs(a(piv,k))) piv=i
        enddo
        if (abs(a(piv,k)).eq.0d0) then
          write (*,*) 'ERROR in density_rwf_csolve: singular matrix'
          stop 1
        endif
        if (piv.ne.k) then
          do j=1,n
            t=a(k,j)
            a(k,j)=a(piv,j)
            a(piv,j)=t
          enddo
          t=b(k)
          b(k)=b(piv)
          b(piv)=t
        endif
        do i=k+1,n
          f=a(i,k)/a(k,k)
          do j=k,n
            a(i,j)=a(i,j)-f*a(k,j)
          enddo
          b(i)=b(i)-f*b(k)
        enddo
      enddo
      do i=n,1,-1
        t=b(i)
        do j=i+1,n
          t=t-a(i,j)*x(j)
        enddo
        x(i)=t/a(i,i)
      enddo
      end


      subroutine density_rwf_wf(wf, q, mass, h, w)
c     The HELAS wave function of a final-state density leg, as the matrix
c     elements build it (density_info.inc: 1 OXXXXX, -1 IXXXXX, 3 VXXXXX)
      use aloha_object
      implicit none
      integer wf, h
      double precision q(0:3), mass
      double complex w(4)
      type(aloha) wa
      integer a
      if (wf.eq.1) then
        call oxxxxx(q,mass,h,+1,1,wa)
      elseif (wf.eq.-1) then
        call ixxxxx(q,mass,h,-1,1,wa)
      else
        call vxxxxx(q,mass,h,+1,wa)
      endif
      do a=1,4
        w(a)=wa%w(a)
      enddo
      end


      subroutine density_rwf_leg_matrix(wf, q, qp, mass, nhl, hl, lam,
     &     al, ar, c)
c     C(h',h) of a density leg (see the header): q its momentum in F, qp
c     in F', lam, al, ar the Lorentz transformation F -> F' and its
c     SL(2,C) elements, hl(1..nhl) its helicities. Stops if the wave
c     functions at qp are not combinations of the transformed ones, or if
c     C is not unitary, beyond 1d-4.
      implicit none
      integer wf, nhl, hl(3)
      double precision q(0:3), qp(0:3), mass, lam(0:3,0:3)
      double complex al(2,2), ar(2,2), c(3,3)
      double complex w(4), x(4,3), y(4), g(3,3), b(3), sol(3), ali(2,2)
      double complex ari(2,2), t, det
      double precision res, nrm, unit
      integer i, j, a, k
c     the inverses, for an OXXXXX spinor (from the right)
      det=al(1,1)*al(2,2)-al(1,2)*al(2,1)
      ali(1,1)=al(2,2)/det
      ali(2,2)=al(1,1)/det
      ali(1,2)=-al(1,2)/det
      ali(2,1)=-al(2,1)/det
      det=ar(1,1)*ar(2,2)-ar(1,2)*ar(2,1)
      ari(1,1)=ar(2,2)/det
      ari(2,2)=ar(1,1)/det
      ari(1,2)=-ar(1,2)/det
      ari(2,1)=-ar(2,1)/det
      do j=1,nhl
        call density_rwf_wf(wf, q, mass, hl(j), w)
        if (wf.eq.-1) then
          do a=1,2
            x(a,j)=al(a,1)*w(1)+al(a,2)*w(2)
            x(a+2,j)=ar(a,1)*w(3)+ar(a,2)*w(4)
          enddo
        elseif (wf.eq.1) then
          do a=1,2
            x(a,j)=w(1)*ali(1,a)+w(2)*ali(2,a)
            x(a+2,j)=w(3)*ari(1,a)+w(4)*ari(2,a)
          enddo
        else
          do a=1,4
            x(a,j)=(0d0,0d0)
            do k=1,4
              x(a,j)=x(a,j)+lam(a-1,k-1)*w(k)
            enddo
          enddo
        endif
      enddo
      do i=1,nhl
        call density_rwf_wf(wf, qp, mass, hl(i), y)
c       least squares: (X^H X) sol = X^H y
        do j=1,nhl
          b(j)=(0d0,0d0)
          do a=1,4
            b(j)=b(j)+dconjg(x(a,j))*y(a)
          enddo
          do k=1,nhl
            g(j,k)=(0d0,0d0)
            do a=1,4
              g(j,k)=g(j,k)+dconjg(x(a,j))*x(a,k)
            enddo
          enddo
        enddo
        call density_rwf_csolve(nhl, g, b, sol)
        res=0d0
        nrm=0d0
        do a=1,4
          t=y(a)
          do j=1,nhl
            t=t-sol(j)*x(a,j)
          enddo
          res=res+abs(t)**2
          nrm=nrm+abs(y(a))**2
        enddo
        if (sqrt(res).gt.1d-4*sqrt(nrm)) then
          write (*,*) 'ERROR in density_rwf_leg_matrix: the wave ',
     &      'function in the frame of the reweight_card is not a ',
     &      'combination of the transformed ones', wf, hl(i),
     &      sqrt(res/nrm)
          stop 1
        endif
        do j=1,nhl
          c(i,j)=sol(j)
        enddo
      enddo
c     unitarity
      do i=1,nhl
        do j=1,nhl
          t=(0d0,0d0)
          do k=1,nhl
            t=t+c(i,k)*dconjg(c(j,k))
          enddo
          unit=0d0
          if (i.eq.j) unit=1d0
          if (abs(t-unit).gt.1d-4) then
            write (*,*) 'ERROR in density_rwf_leg_matrix: C is not ',
     &        'unitary', wf, i, j, abs(t-unit)
            stop 1
          endif
        enddo
      enddo
      end


      subroutine density_rwf_project(p_in, p, npart)
c     W' = C^dagger W C (see the header) for the configuration of p_in,
c     the momenta of the wrapper (FKS frame), whose me_frame momenta p the
c     matrix elements get: npart = nexternal-1 for a Born configuration,
c     nexternal for the real emission of FKS configuration nFKSprocess.
      use fks_phase_space_data, only: ybst_til_tolab
      implicit none
      include 'nexternal.inc'
      include 'density_info.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'frame_info.inc'
      integer npart
      double precision p_in(0:3,npart), p(0:3,npart)
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer pdgc(nexternal), usr(nexternal), ids(nexternal)
      integer posd(rwf_maxsel), posb(rwf_maxsel), posh(rwf_maxsel)
      integer lpos(n_changing_b), lofk(n_changing_b)
      integer ifks, r, b, i, j, k, isym, nsym, c1, c2, ca, cb, mu, nu
      integer nhl(n_changing_b), hl(3,n_changing_b), ih, idx
      double precision plab(0:3,nexternal), pb(0:3,nexternal)
      double precision chy, shy, pbst(0:3), qneg(0:3), ptmp(0:3)
      double precision pref(0:3), phi, theta, th, pi, mass, qp(0:3)
      double precision pboost2(0:3,2), qlab(0:3), dev, scale
      logical trivial, found
      double precision lz(0:3,0:3), lb(0:3,0:3), lr(0:3,0:3)
      double precision lm(0:3,0:3), l1(0:3,0:3), l2(0:3,0:3)
      double precision lfp(0:3,0:3), lmi(0:3,0:3), lam(0:3,0:3)
      double precision tmp4(0:3,0:3), gdiag(0:3)
      double complex azl(2,2), azr(2,2), abl(2,2), abr(2,2), u(2,2)
      double complex a1l(2,2), a1r(2,2), a2l(2,2), a2r(2,2)
      double complex aml(2,2), amr(2,2), afl(2,2), afr(2,2)
      double complex amil(2,2), amir(2,2), al(2,2), ar(2,2)
      double complex tl(2,2), tr(2,2), det
      double complex cleg(3,3,n_changing_b)
      double complex cc(n_comb_b,n_comb_b), wnew(n_comb_b,n_comb_b)
      double complex z
      data gdiag /1d0,-1d0,-1d0,-1d0/
      pi=4d0*atan(1d0)
c     p(0,1)=-99 marks a point without kinematics (p_born_coll when the
c     FKS splitting has no collinear Born): the drivers call the wrapper on
c     it all the same and discard the result. There is no frame then: keep
c     the W of the element, unrotated
      if (p_in(0,1).lt.0d0) then
        dens_w(:,:)=dens_w_base(:,:)
        call density_virt_set_w(dens_w,n_comb_b,.true.)
        return
      endif
c     the legs of the configuration: pdg code and user number (0 for the
c     FKS parton, which no selection can take)
      ifks=0
      if (npart.eq.nexternal) ifks=fks_i_d(nfksprocess)
      do r=1,npart
        b=r
        if (ifks.gt.0) then
          if (r.eq.ifks) then
            pdgc(r)=0
            usr(r)=0
            cycle
          endif
          if (r.gt.ifks) b=r-1
        endif
        pdgc(r)=dens_born_pdg(b)
        usr(r)=frame_map_born(b)
      enddo
c     the density legs of the output in this configuration
      do k=1,n_changing_b
        lpos(k)=pos_b(k)
        if (ifks.gt.0) then
          if (pos_b(k).ge.ifks) lpos(k)=pos_b(k)+1
        endif
      enddo
c     1. the lab frame
      if (nincoming.eq.2) then
        if (abs(ybst_til_tolab).gt.1d3) then
          write (*,*) 'ERROR in density_rwf_project: no boost to the ',
     &      'lab frame (ybst_til_tolab)', ybst_til_tolab
          stop 1
        endif
        chy=cosh(ybst_til_tolab)
        shy=sinh(ybst_til_tolab)
      else
        chy=1d0
        shy=0d0
      endif
      do r=1,npart
        plab(0,r)=p_in(0,r)*chy-p_in(3,r)*shy
        plab(1,r)=p_in(1,r)
        plab(2,r)=p_in(2,r)
        plab(3,r)=p_in(3,r)*chy-p_in(0,r)*shy
      enddo
      qneg(0)=chy
      qneg(1)=0d0
      qneg(2)=0d0
      qneg(3)=-shy
      call density_rwf_boost(qneg, lz, azl, azr)
c     the selections, on the lab-frame momenta
      call density_rwf_select(1, npart, pdgc, usr, plab, posd)
      if (rwf_n(2).gt.0)
     &  call density_rwf_select(2, npart, pdgc, usr, plab, posb)
      if (rwf_n(3).gt.0)
     &  call density_rwf_select(3, npart, pdgc, usr, plab, posh)
c     the density legs of the reweight_card are those of the output
      do j=1,n_changing_b
        lofk(j)=0
        do k=1,n_changing_b
          if (lpos(k).eq.posd(j)) lofk(j)=k
        enddo
        if (lofk(j).eq.0) then
          write (*,*) 'ERROR: particle_in_density_matrix of the ',
     &      'reweight_card selects leg ', usr(posd(j)), ', which ',
     &      'is not a density leg of the output (--density)'
          stop 1
        endif
      enddo
c     2. boost_choice (_boost_to_chosen_legs of the reweight module)
      call density_rwf_boost((/1d0,0d0,0d0,0d0/), lb, abl, abr)
      do r=1,npart
        pb(0:3,r)=plab(0:3,r)
      enddo
      if (rwf_n(2).gt.0) then
        pbst(0:3)=0d0
        do j=1,rwf_n(2)
          pbst(0:3)=pbst(0:3)+plab(0:3,posb(j))
        enddo
        if (.not.(abs(pbst(1)/pbst(0)).lt.1d-10 .and.
     &            abs(pbst(2)/pbst(0)).lt.1d-10 .and.
     &            abs(pbst(3)/pbst(0)).lt.1d-10)) then
          do i=1,3
            if (abs(pbst(i)/pbst(0)).lt.1d-10) pbst(i)=0d0
          enddo
          if (pbst(0)**2-pbst(1)**2-pbst(2)**2-pbst(3)**2
     &        .le.1d-10*pbst(0)**2) then
            write (*,*) 'ERROR: the boost_choice of the reweight_card',
     &        ' is the rest frame of a massless system'
            stop 1
          endif
          qneg(0)=pbst(0)
          qneg(1)=-pbst(1)
          qneg(2)=-pbst(2)
          qneg(3)=-pbst(3)
          call density_rwf_boost(qneg, lb, abl, abr)
          do r=1,npart
            call boostx(plab(0,r), qneg, pb(0,r))
          enddo
c         a single leg is at rest: exactly, so that HELAS quantises its
c         spin along the z axis of the frame and not along the ~1d-14 left
c         by the boost (rest_leg of boost_momenta_to_rest_frame)
          if (rwf_n(2).eq.1) then
            pb(1,posb(1))=0d0
            pb(2,posb(1))=0d0
            pb(3,posb(1))=0d0
          endif
        endif
      endif
c     3. helicity_direction and axis_referential
      phi=0d0
      theta=0d0
      if (rwf_n(3).gt.0) then
        pref(0:3)=0d0
        do j=1,rwf_n(3)
          pref(0:3)=pref(0:3)+pb(0:3,posh(j))
        enddo
        call density_rwf_refchoicep(pref, phi, theta)
      endif
      if (rwf_axis.ne.0) then
        found=.false.
        do r=1,nincoming
          if (.not.found .and. pdgc(r).eq.rwf_axis) then
            found=.true.
            if (pb(3,r).lt.0d0) theta=theta+pi
          endif
        enddo
      endif
c     the me_frame transformation M of the momenta p of the matrix elements
      if (npart.eq.nexternal) then
        call get_frame_mask_real(nfksprocess, ids)
      else
        call get_frame_mask_born(ids)
      endif
      call get_me_frame_boost(p_in, npart, ids, pboost2, trivial)
      if (trivial) then
        call density_rwf_boost((/1d0,0d0,0d0,0d0/), lm, aml, amr)
      else
        call density_rwf_boost(pboost2(0,1), l1, a1l, a1r)
        call density_rwf_boost(pboost2(0,2), l2, a2l, a2r)
        lm=matmul(l2,l1)
        aml=matmul(a2l,a1l)
        amr=matmul(a2r,a1r)
      endif
c     check that p = M p_in (the wrapper boosted p_in with the same M)
      do r=1,npart
        scale=max(abs(p_in(0,r)),1d0)
        do mu=0,3
          dev=p(mu,r)
          do nu=0,3
            dev=dev-lm(mu,nu)*p_in(nu,r)
          enddo
          if (abs(dev).gt.1d-7*scale) then
            write (*,*) 'ERROR in density_rwf_project: the momenta of',
     &        ' the matrix elements are not those of the me_frame', r,
     &        mu, dev
            stop 1
          endif
        enddo
      enddo
c     M^-1 = g M^T g, and the SL(2,C) inverses
      do mu=0,3
        do nu=0,3
          lmi(mu,nu)=gdiag(mu)*lm(nu,mu)*gdiag(nu)
        enddo
      enddo
      det=aml(1,1)*aml(2,2)-aml(1,2)*aml(2,1)
      amil(1,1)=aml(2,2)/det
      amil(2,2)=aml(1,1)/det
      amil(1,2)=-aml(1,2)/det
      amil(2,1)=-aml(2,1)/det
      det=amr(1,1)*amr(2,2)-amr(1,2)*amr(2,1)
      amir(1,1)=amr(2,2)/det
      amir(2,2)=amr(1,1)/det
      amir(1,2)=-amr(1,2)/det
      amir(2,1)=-amr(2,1)/det
c     the helicities of each density leg of the output
      do k=1,n_changing_b
        nhl(k)=0
        do c1=1,n_comb_b
          ih=allow_hel_b((c1-1)*n_changing_b+k)
          found=.false.
          do i=1,nhl(k)
            if (hl(i,k).eq.ih) found=.true.
          enddo
          if (.not.found) then
            nhl(k)=nhl(k)+1
            hl(nhl(k),k)=ih
          endif
        enddo
      enddo
      nsym=1
      if (rwf_sym) nsym=2
      wnew(:,:)=(0d0,0d0)
      do isym=1,nsym
        th=theta+(isym-1)*pi
        call density_rwf_rotation(phi, th, lr, u)
c       F -> F' = R B Z M^-1
        tmp4=matmul(lb,lz)
        lfp=matmul(lr,tmp4)
        lam=matmul(lfp,lmi)
        tl=matmul(abl,azl)
        tr=matmul(abr,azr)
        afl=matmul(u,tl)
        afr=matmul(u,tr)
        al=matmul(afl,amil)
        ar=matmul(afr,amir)
c       C of each density leg, from its momentum in F' as the reweight
c       module computes it (ROTATIONP of the boosted lab momentum)
        do k=1,n_changing_b
          call density_rwf_rotationp(pb(0,lpos(k)), phi, th, qp)
          mass=sqrt(max(p(0,lpos(k))**2-p(1,lpos(k))**2
     &         -p(2,lpos(k))**2-p(3,lpos(k))**2,0d0))
          call density_rwf_leg_matrix(dens_wf_b(k), p(0,lpos(k)), qp,
     &      mass, nhl(k), hl(1,k), lam, al, ar, cleg(1,1,k))
        enddo
c       C of the combinations: (combination cb of the output) -> (ca of
c       the reweight_card), the product over the legs
        do ca=1,n_comb_b
          do cb=1,n_comb_b
            z=(1d0,0d0)
            do j=1,n_changing_b
              k=lofk(j)
              i=0
              idx=0
              do ih=1,nhl(k)
                if (hl(ih,k).eq.rwf_hel((ca-1)*n_changing_b+j)) i=ih
                if (hl(ih,k).eq.allow_hel_b((cb-1)*n_changing_b+k))
     &            idx=ih
              enddo
              if (i.eq.0 .or. idx.eq.0) then
                write (*,*) 'ERROR: helicity ',
     &            rwf_hel((ca-1)*n_changing_b+j), ' of order_',
     &            'helicities is not one of density leg ', pos_b(k)
                stop 1
              endif
              z=z*cleg(i,idx,k)
            enddo
            cc(ca,cb)=z
          enddo
        enddo
c       W' += C^dagger W C / nsym
        do c1=1,n_comb_b
          do c2=1,n_comb_b
            z=(0d0,0d0)
            do ca=1,n_comb_b
              do cb=1,n_comb_b
                if (dens_w_base(ca,cb).eq.(0d0,0d0)) cycle
                z=z+dconjg(cc(ca,c2))*dens_w_base(ca,cb)*cc(cb,c1)
              enddo
            enddo
            wnew(c2,c1)=wnew(c2,c1)+z/dble(nsym)
          enddo
        enddo
      enddo
      do c1=1,n_comb_b
        do c2=1,n_comb_b
          dens_w(c2,c1)=wnew(c2,c1)
        enddo
      enddo
      call density_virt_set_w(dens_w,n_comb_b,.true.)
      end
