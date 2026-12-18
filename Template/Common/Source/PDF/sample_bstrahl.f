      subroutine sample_beamstrahlung(x1,omx1,q2f1,id1,
     &                                x2,omx2,q2f2,id2,
     &                                xbs1,xbs2)
c**************************************************************************
c     Split the two beam momentum fractions of the current event into
c     their beamstrahlung and ISR parts, x = xbs * xisr.
c
c     eepdf.f gives a dressed-lepton density as a sum over n_ee
c     components; component i weights the event with comp1(i)*comp2(i),
c     which is exactly what ee_comp_prod() sums over.  For each beam,
c     eepdf_tilde_type() distinguishes the components that carry a
c     beamstrahlung convolution on that beam from those that are a
c     plain delta(1-xbs) -- eepdf_bstrahl_pars() in bstrahl.f exposes
c     the same split.  So sampling the component and then the split of
c     each radiating beam reproduces the density exactly, by
c     construction: the marginal in x is untouched.
c
c     This is called once per written event rather than per
c     phase-space point, so recomputing the components here is cheap
c     and keeps the sampling out of the cross-section path entirely.
c
c     omx1/omx2 are 1-x, passed in rather than recomputed because the
c     (1-x)**(-k) factor inside compute_eepdf loses precision as x->1.
c
c     The deviates come from bstrahl_ran, a stream of its own: see
c     there for why not ran1/xran1 (unseeded, single precision, shared
c     with the channel choice) nor ntuple (the integration stream).
c**************************************************************************
      implicit none
      include 'eepdf.inc'
c
c     Arguments
c
      double precision x1, omx1, q2f1, x2, omx2, q2f2
      double precision xbs1, xbs2
      integer id1, id2
c
c     Local
c
      double precision comp1(n_ee), comp2(n_ee)
      double precision wgt(n_ee), wtot, wsum, target
      double precision u1, u2, xisr
      integer i, isel
c
c     External
c
      double precision compute_eepdf, bstrahl_ran
      logical eepdf_has_bstrahl
      external bstrahl_ran
c-----
c  Begin Code
c-----
      xbs1 = 1d0
      xbs2 = 1d0
      if (.not.eepdf_has_bstrahl()) return

      wtot = 0d0
      do i = 1, n_ee
        comp1(i) = compute_eepdf(x1, omx1, dsqrt(q2f1), i, id1, id1)
        comp2(i) = compute_eepdf(x2, omx2, dsqrt(q2f2), i, id2, id2)
c       components may individually be negative, so sample on the
c       absolute contribution -- the same convention PD(0) uses when
c       it accumulates DABS(PD(IPROC)) in auto_dsig.f
        wgt(i) = dabs(comp1(i)*comp2(i))
        wtot = wtot + wgt(i)
      enddo
      if (wtot.le.0d0) return

      target = bstrahl_ran()*wtot
      isel = n_ee
      wsum = 0d0
      do i = 1, n_ee
        wsum = wsum + wgt(i)
        if (wsum.ge.target) then
          isel = i
          exit
        endif
      enddo

      u1 = bstrahl_ran()
      u2 = bstrahl_ran()
      call eepdf_sample_bstrahl(x1,q2f1,isel,id1,id1,u1,u2,xbs1,xisr)

      u1 = bstrahl_ran()
      u2 = bstrahl_ran()
      call eepdf_sample_bstrahl(x2,q2f2,isel,id2,id2,u1,u2,xbs2,xisr)

      return
      end


      double precision function bstrahl_ran()
c**************************************************************************
c     Uniform deviate in (0,1) for the beamstrahlung split, from a
c     dedicated MRG32k3a generator (P. L'Ecuyer, Oper. Res. 47 (1999)
c     159) in its double-precision floating-point form: every
c     intermediate is an integer below 2**53, so the stream is exact and
c     identical on every compiler and platform.  Resolution 2**-32,
c     period ~2**191.
c
c     Why a stream of its own:
c      - MadEvent's ran1 (dsample.f) and xran1 (ran1.f) are never
c        seeded by the run seed (idum = 0), so every job of every run
c        replays the same sequence -- interleaved, for ran1, with the
c        channel choice of dsample.f -- and they are single precision.
c        Used for the split, they biased the x_BS distribution and gave
c        narrow, seed-independent spikes in the sampler variable.
c      - ntuple (ranmar) is the integration stream: drawing from it
c        here would change every phase-space point after the first
c        written event, i.e. the events themselves.
c     The generator is seeded from the RANMAR seeds (ij,kl) that ntuple
c     derived for this job from the run seed and the job offsets (common
c     /ranmar_job_seed/, ranmar.f).  So it is reproducible from the run
c     seed, differs between refine jobs whenever their integration
c     streams do, and drawing from it leaves the events untouched.
c**************************************************************************
      implicit none
c
c     MRG32k3a constants
c
      double precision m1, m2, a12, a13n, a21, a23n, norm
      parameter (m1=4294967087d0, m2=4294944443d0)
      parameter (a12=1403580d0, a13n=810728d0)
      parameter (a21=527612d0, a23n=1370589d0)
      parameter (norm=2.328306549295727688d-10)
c
c     Global
c
      integer ij_job, kl_job, ijkl_job_set
      common /ranmar_job_seed/ ij_job, kl_job, ijkl_job_set
c
c     Local
c
      double precision s10, s11, s12, s20, s21, s22, p1, p2
      double precision st(6)
      integer*8 iseed8
      integer i, ij, kl
      logical init
      data init /.true./
      save init, s10, s11, s12, s20, s21, s22
c-----
c  Begin Code
c-----
      if (init) then
        init = .false.
c       ntuple has always been called by the time an event is written.
c       Should it not have been (a program calling this without
c       generating phase-space points), fall back to the default RANMAR
c       seeds of Marsaglia and Zaman.
        if (ijkl_job_set.eq.1) then
          ij = ij_job
          kl = kl_job
        else
          ij = 1802
          kl = 9373
        endif
c       Spread the (ij,kl) pair, one integer in [1, 31329*30082] below
c       2**31-1, over the six state words with the Park-Miller minimal
c       standard generator (multiplier 48271).  Its values lie in
c       [1, 2**31-2], so each word is a valid, nonzero MRG32k3a state.
        iseed8 = int(ij,8)*30082_8 + int(kl,8) + 1_8
        do i = 1, 4
          iseed8 = mod(48271_8*iseed8, 2147483647_8)
        enddo
        do i = 1, 6
          iseed8 = mod(48271_8*iseed8, 2147483647_8)
          st(i) = dble(iseed8)
        enddo
        s10 = st(1)
        s11 = st(2)
        s12 = st(3)
        s20 = st(4)
        s21 = st(5)
        s22 = st(6)
c       let the recurrences mix the seeded words before the first use
        do i = 1, 16
          p1 = a12*s11 - a13n*s10
          p1 = p1 - aint(p1/m1)*m1
          if (p1.lt.0d0) p1 = p1 + m1
          s10 = s11
          s11 = s12
          s12 = p1
          p2 = a21*s22 - a23n*s20
          p2 = p2 - aint(p2/m2)*m2
          if (p2.lt.0d0) p2 = p2 + m2
          s20 = s21
          s21 = s22
          s22 = p2
        enddo
      endif

      p1 = a12*s11 - a13n*s10
      p1 = p1 - aint(p1/m1)*m1
      if (p1.lt.0d0) p1 = p1 + m1
      s10 = s11
      s11 = s12
      s12 = p1

      p2 = a21*s22 - a23n*s20
      p2 = p2 - aint(p2/m2)*m2
      if (p2.lt.0d0) p2 = p2 + m2
      s20 = s21
      s21 = s22
      s22 = p2

      if (p1.le.p2) then
        bstrahl_ran = (p1-p2+m1)*norm
      else
        bstrahl_ran = (p1-p2)*norm
      endif

      return
      end


      integer function bstrahl_beam_id(lppin)
c**************************************************************************
c     PDG id of the beam lepton behind lpp = +-3 (electron) or +-4
c     (muon), matching the ih_local convention of pdg2pdf.f.  Returns 0
c     for any other beam type.
c**************************************************************************
      implicit none
      integer lppin

      if (iabs(lppin).eq.3) then
        bstrahl_beam_id = isign(11,lppin)
      else if (iabs(lppin).eq.4) then
        bstrahl_beam_id = isign(13,lppin)
      else
        bstrahl_beam_id = 0
      endif

      return
      end
