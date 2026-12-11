c**************************************************************************
c     Kinematics of the rest frame in which the matrix elements are
c     evaluated (me_frame in the run_card, frame_id in run.inc): which legs
c     define it (get_frame_mask_born/real) and the boost itself
c     (get_me_frame_boost, boost_to_me_frame).
c
c     Kept apart from boost_to_frame.f, which wraps the Born, real, virtual
c     and counterterm calls, because these routines call no matrix element:
c     the standalone Born driver (check_sa_fks.f) links them on their own.
c**************************************************************************

      SUBROUTINE GET_FRAME_MASK_BORN(IDS)
      USE MC_NATIVE_CONTEXT,ONLY:NATIVE_EPOCH,NATIVE_METADATA
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'frame_info.inc'
      INCLUDE 'run.inc'
      INTEGER IDS(NEXTERNAL-1)
      INTEGER I
      INTEGER CACHED_IDS(NEXTERNAL-1)
      INTEGER CACHED_EPOCH
      SAVE CACHED_EPOCH
      DATA CACHED_EPOCH/-1/
      INTEGER FRAME_MAP_ACTIVE(NEXTERNAL-1)
      INTEGER CACHED_ID
      SAVE CACHED_IDS, CACHED_ID
      DATA CACHED_ID /-1/
      IF (FRAME_ID.NE.CACHED_ID.OR.NATIVE_EPOCH.NE.CACHED_EPOCH) THEN
        FRAME_MAP_ACTIVE=FRAME_MAP_BORN
        IF(ASSOCIATED(NATIVE_METADATA))THEN
          IF(ALLOCATED(NATIVE_METADATA%FRAME_MAP))
     $     FRAME_MAP_ACTIVE=NATIVE_METADATA%FRAME_MAP
        ENDIF
        DO I=1,NEXTERNAL-1
          CACHED_IDS(I)=0
          IF (BTEST(FRAME_ID, FRAME_MAP_ACTIVE(I))) THEN
            CACHED_IDS(I)=1
          ENDIF
        ENDDO
        CACHED_ID=FRAME_ID
        CACHED_EPOCH=NATIVE_EPOCH
      ENDIF
      DO I=1,NEXTERNAL-1
        IDS(I)=CACHED_IDS(I)
      ENDDO
      RETURN
      END
      SUBROUTINE GET_FRAME_MASK_REAL(IFKS, IDS)
      USE MC_NATIVE_CONTEXT,ONLY:NATIVE_EPOCH
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'fks_info.inc'
      INCLUDE 'nFKSconfigs.inc'
      INCLUDE 'run.inc'
      INTEGER IFKS
      INTEGER IDS(NEXTERNAL)
      INTEGER IDS_BORN(NEXTERNAL-1)
      INTEGER R, B
      INTEGER CACHED_REAL(NEXTERNAL, FKS_CONFIGS)
      LOGICAL CACHED_OK(FKS_CONFIGS)
      INTEGER CACHED_EPOCH
      SAVE CACHED_EPOCH
      DATA CACHED_EPOCH/-1/
      INTEGER CACHED_ID_R
      SAVE CACHED_REAL, CACHED_OK, CACHED_ID_R
      DATA CACHED_OK /FKS_CONFIGS*.FALSE./
      DATA CACHED_ID_R /-1/
      IF (FRAME_ID.NE.CACHED_ID_R.OR.NATIVE_EPOCH.NE.CACHED_EPOCH) THEN
        DO R=1,FKS_CONFIGS
          CACHED_OK(R)=.FALSE.
        ENDDO
        CACHED_ID_R=FRAME_ID
        CACHED_EPOCH=NATIVE_EPOCH
      ENDIF
      IF (IFKS.GE.1 .AND. IFKS.LE.FKS_CONFIGS) THEN
        IF (CACHED_OK(IFKS)) THEN
          DO R=1,NEXTERNAL
            IDS(R)=CACHED_REAL(R,IFKS)
          ENDDO
          RETURN
        ENDIF
      ENDIF
      CALL GET_FRAME_MASK_BORN(IDS_BORN)
      DO R=1,NEXTERNAL
        IDS(R)=0
        IF (R.EQ.FKS_I_D(IFKS)) THEN
          CYCLE
        ELSEIF (R.LT.FKS_I_D(IFKS)) THEN
          B=R
        ELSE
          B=R-1
        ENDIF
        IF (B.GE.1 .AND. B.LE.NEXTERNAL-1) THEN
          IDS(R)=IDS_BORN(B)
        ENDIF
      ENDDO
      IF (IFKS.GE.1 .AND. IFKS.LE.FKS_CONFIGS) THEN
        DO R=1,NEXTERNAL
          CACHED_REAL(R,IFKS)=IDS(R)
        ENDDO
        CACHED_OK(IFKS)=.TRUE.
      ENDIF
      RETURN
      END
      subroutine get_me_frame_boost(p, npart, ids, pboost, trivial)
c**************************************************************************
c     Build the boosts that take the selected system to rest.
c
c     pboost(:,1) and pboost(:,2) are the longitudinal and the transverse
c     step of get_me_frame_boosts (Template/Common/Source), to be applied
c     in that order -- me_frame_apply does both. Not the single boost along
c     the momentum of the system: that one depends on the frame the
c     momenta come in, and FKS hands the real emission its momenta in the
c     c.m. frame of the Born of whichever FKS sector generated it. See
c     get_me_frame_boosts for what that did to a single leg at rest.
c
c     trivial is returned .true. when the boost should be skipped rather
c     than applied. Applying an identity boost is not free: it is a
c     multiply-and-add through boostx that perturbs the momenta in the last
c     bits, which is enough to move an adaptive integration. The LO code
c     avoids exactly this, in two places -- the call site skips frame_id=6
c     (auto_dsig_v4.inc) and boost_to_frame() skips the all-final-state
c     selection (genps.f) -- and this routine folds both in.
c
c     Four cases:
c       - nothing selected;
c       - the selection is exactly the initial state;
c       - the selection is exactly the whole final state;
c       - the selected system already has exactly zero 3-momentum.
c
c     The middle two are both "the partonic c.m.", and skipping them means
c     "the frame the momenta come in". For the Born, the virtual and every
c     counter-event that is the Born c.m., so the whole-final-state skip is
c     exact there. For the real emission it is the FKS 'tilde' frame: the
c     real's own c.m. in a final-state sector, but the c.m. of the
c     underlying Born in an initial-state one, a boost along z away. So
c     with initial-state QCD radiation, skipping the initial-state
c     selection made the real depend on the FKS sector, and the polarised
c     result on the subtraction partition (+9.5% on p p > w+{0} j [QCD]
c     when only fks_b changes). Honouring it literally is no better: the
c     real's own c.m. jumps by a finite boost across the initial-state
c     collinear limit, so it is not infrared safe. The run_card therefore
c     never sends the initial state here for such a process: its default
c     is the massive final state, and RunCardNLO.get_me_frame_legs
c     replaces an explicit [1,2] by the Born final state (refusing it when
c     that contains a jet). What still reaches this skip
c     is a process without initial-state QCD splittings (e+ e-), where the
c     tilde frame is the partonic c.m. in every sector.
c
c     input:  p(0:3,npart)  momenta of this configuration
c             ids(npart)    0/1 mask, bit n of frame_id = leg n+1
c     output: pboost(0:3,2) the two boosts, as boostx arguments
c             trivial       .true. if the boost may be skipped
c**************************************************************************
      implicit none
      integer npart
      double precision p(0:3,npart), pboost(0:3,2)
      integer ids(npart)
      logical trivial
      double precision psum(0:3)
      integer i, j
      integer nsel, nini, nfin
      double precision m2, pvec2
      double precision m2i, betamin, mtiny
      parameter (betamin=1d-4, mtiny=1d-12)
      logical massive_ini
      include 'nexternal.inc'

      psum(0:3)=0d0
      nsel=0
      nini=0
      nfin=0
      do i=1,npart
         if (ids(i).eq.1) then
            nsel=nsel+1
            if (i.le.nincoming) then
               nini=nini+1
            else
               nfin=nfin+1
            endif
            do j=0,3
               psum(j)=psum(j)+p(j,i)
            enddo
         endif
      enddo

c     Nothing selected: nothing to do. Do not treat this as an error, it is
c     how frame_id=0 (or a mask that misses this configuration) shows up.
      if (nsel.eq.0) then
         trivial=.true.
         return
      endif

c     Exactly the initial state, or exactly the whole final state: both name
c     the partonic c.m.. Skip rather than boost -- see the header.
c
c     Note the second of these is multiplicity-dependent and therefore does
c     not mean the same thing for the Born and for the real: me_frame=[3,4]
c     on p p > z z is the whole Born final state, but in the real the same
c     two legs are only two of three. It was checked that this asymmetry is
c     *not* what makes that configuration fail -- removing the skip leaves
c     the failure fractions bit-identical, because p_born is handed to us in
c     the Born partonic c.m. and so the zero-3-momentum test below catches
c     the same case anyway. The skip is kept for parity with LO.
      if (nfin.eq.0 .and. nini.eq.nincoming) then
         trivial=.true.
         return
      endif
      if (nini.eq.0 .and. nfin.eq.npart-nincoming) then
         trivial=.true.
         return
      endif

      pvec2=psum(1)**2+psum(2)**2+psum(3)**2

c     Already at rest: skip, so the default costs nothing and changes nothing.
      if (pvec2.eq.0d0) then
         trivial=.true.
         return
      endif

c     A near-identity boost tilts the on-axis incoming partons just
c     enough that p(0)+p(3) of the backward one becomes E*beta**2/2,
c     computed as a difference of two numbers of size E: relative error
c     2*eps/beta**2, worst at small beta. A betamin=1d-4 skip used to
c     hide that (blocker B9), and was removed because PR #111 takes the
c     component from p+ p- = pT**2 instead, leaving no cancellation.
c
c     That holds for a MASSLESS incoming parton. PR #111 rewrote only
c     the fmass.eq.rZero branch of ixxxxx/oxxxxx; the massive branch
c     still forms pp3 = max(pp+p(3),rZero) and feeds it to
c     sqrt(pp3/(2*pp)), which is the same cancelling difference. So the
c     skip is kept exactly where it is still needed -- a massive
c     initial-state parton, e.g. b in a 4-flavour scheme -- and nowhere
c     else. The deeper fix is to give the massive branch the same
c     treatment as the massless one, across the ALOHA templates, the
c     legacy HELAS sources and the C++ backends; until that lands this
c     guard is what stops a massive beam leg losing its precision here.
      massive_ini=.false.
      do i=1,min(nincoming,npart)
         m2i=p(0,i)**2-p(1,i)**2-p(2,i)**2-p(3,i)**2
         if (m2i.gt.mtiny*p(0,i)**2) massive_ini=.true.
      enddo
      if (massive_ini .and. pvec2.lt.(betamin*psum(0))**2) then
         trivial=.true.
         return
      endif

c     The selected system must be timelike for its rest frame to exist. A
c     lightlike or spacelike sum means the run_card selection is nonsense
c     (e.g. a single massless leg); the LO boost_to_frame has no such guard.
      m2=psum(0)**2-pvec2
      if (m2.le.0d0) then
         write (*,*) 'ERROR in get_me_frame_boost: the system'
         write (*,*) 'selected by me_frame is not timelike, so its'
         write (*,*) 'rest frame does not exist. m^2 = ', m2
         write (*,*) 'Selected legs:', (ids(i),i=1,npart)
         stop 1
      endif

      call get_me_frame_boosts(ids, npart, nincoming, p, pboost(0,1),
     &                         pboost(0,2))
      trivial=.false.

      return
      end


      subroutine me_frame_apply(v, pboost, vout)
c**************************************************************************
c     Express v in the me_frame, given the boosts of get_me_frame_boost.
c     v and vout must not be the same array.
c**************************************************************************
      implicit none
      double precision v(0:3), pboost(0:3,2), vout(0:3)
      double precision vz(0:3)

      call boostx(v, pboost(0,1), vz)
      call boostx(vz, pboost(0,2), vout)

      return
      end


      subroutine boost_to_me_frame(p, npart, ids, p_out)
c**************************************************************************
c     Express all npart momenta in the rest frame of the selected system,
c     reached by a boost along z and then a transverse one, so that the
c     frame does not depend on which boost along z the momenta come in
c     (get_me_frame_boosts). For two or more selected legs the orientation
c     would not matter: for fixed external helicities |M|^2 is rotation
c     invariant (HELAS builds the polarisation vectors in each particle's
c     own momentum-direction basis, so a rotation only produces
c     per-particle phases which cancel in the modulus). It matters for a
c     single leg, held at rest with its spin along the frame z axis, and
c     for the collinear counterterm azimuthal phases, which the callers
c     build with the same boosts.
c
c     p and p_out may be the same array.
c**************************************************************************
      implicit none
      integer npart
      double precision p(0:3,npart), p_out(0:3,npart)
      integer ids(npart)
      double precision pboost(0:3,2)
      logical trivial
      integer i

      call get_me_frame_boost(p, npart, ids, pboost, trivial)

      if (trivial) then
         do i=1,npart
            p_out(0:3,i)=p(0:3,i)
         enddo
         return
      endif

      do i=1,npart
         call me_frame_apply(p(0,i), pboost, p_out(0,i))
      enddo

c     A selection made of a single leg puts that leg at rest, and there
c     the boost has to be *exactly* right, not right to rounding --
c     see Template/Common/Source/impose_frame_rest.f for why HELAS
c     cares.
c
c     What is specific to NLO is that whether the residual rounds to
c     zero is decided independently for the real and for the reduced
c     Born, so the two are then evaluated with different quantisation
c     axes and the subtraction stops cancelling. Measured on
c     p p > z{0} z{0} [real=QCD] with me_frame=[3]: the soft/collinear
c     ratio is 1 to 1d-7 whenever the residual is exactly zero and
c     2.2d-3 whenever it is 3d-14, with no intermediate values.
      call impose_frame_rest(ids, npart, p_out)

      return
      end
