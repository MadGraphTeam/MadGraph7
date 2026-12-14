c**************************************************************************
c     Rest frame in which the matrix-elements are evaluated.
c
c     Polarisation of a massive particle is not boost invariant, so for a
c     polarised process the matrix-elements must be evaluated in a definite
c     frame, chosen by the user through me_frame in the run_card. This file
c     provides the kinematics; the selection of which legs define the frame
c     is resolved by the caller and passed in as the mask ids().
c
c     IMPORTANT (see docs/nlo_polarisation_boost_plan.md, D3): the frame must
c     be recomputed from the momenta of *each* kinematic configuration (Born,
c     real, and every counter-event separately). Computing it once from the
c     real and reusing it for the reduced Born breaks the cancellation of the
c     collinear pole.
c
c     The frame kinematics proper (get_frame_mask_born/real,
c     get_me_frame_boost, boost_to_me_frame) are in me_frame_boost.f.
c
c     Each wrapper calls density_frame_rephase (density_weights.f) with its
c     own momenta and those the matrix element gets: with the density
c     options of Cards/reweight_card.dat, the projector of the
c     density-matrix weights is turned into that of the frame of the
c     density mode of the reweight module, built from the lab-frame momenta;
c     with density_nrk, into that of the {n,r,k} frame of the momenta of the
c     matrix element (a no-op otherwise, and without --density).
c**************************************************************************


      subroutine snap_mother_at_rest(ids, npart, imother, pm)
c**************************************************************************
c     When me_frame selects exactly one leg and that leg is the FKS mother,
c     the mother is analytically at rest in this frame. boostx only reaches
c     that to a few 1d-14, and everything downstream tests for rest with an
c     exact .eq.0d0 -- azifact_from_kperp divides by |pmother| and guards it
c     with rn.eq.0d0. Left as noise the guard never fires and the azimuth is
c     reconstructed from a direction that is pure rounding error; imposed,
c     the caller gets that routine's clear 'mother at rest' error instead of
c     a silently wrong phase. boost_to_me_frame imposes the same property on
c     the full momentum set, and for the same reason.
c**************************************************************************
      implicit none
      integer npart, imother
      integer ids(npart)
      double precision pm(0:3)
      integer i, nsel, isel

      nsel=0
      isel=0
      do i=1,npart
         if (ids(i).eq.1) then
            nsel=nsel+1
            isel=i
         endif
      enddo
      if (nsel.eq.1 .and. isel.eq.imother) then
         pm(1)=0d0
         pm(2)=0d0
         pm(3)=0d0
      endif

      return
      end


      subroutine azifact_me_frame(p_born_in, imother, p_i, p_j,
     &                            y_ij_fks, azifact, boosted)
c**************************************************************************
c     Collinear azimuthal factor -exp(2 i psi), evaluated in the me_frame.
c
c     The frame is rebuilt from the very momenta the matching Born call is
c     given, so the spin-correlated Born and the phase multiplying it are
c     guaranteed to live in the same frame. That is the whole point: the
c     Born is boosted inside sborn_frame, and if the phase were left in the
c     partonic c.m. the Q term would be wrong.
c
c     The mother and the stored emission direction are boosted together.
c     xij_kperp is orthogonal to the mother (k.p = 0 in the frame it was
c     built in), and orthogonality is preserved by the boost, so projecting
c     the boosted vector onto the helicity basis of the boosted mother
c     recovers the azimuth correctly.
c
c     boosted=.false. means no frame was requested (or the selection is one
c     of the partonic-c.m. spellings). azifact is then left untouched and
c     the caller must keep its legacy value, so that runs without a frame
c     stay bit-identical.
c
c     input:  p_born_in(0:3,nexternal-1)  Born momenta of this configuration
c             imother                     position of the mother in them
c     output: azifact, boosted
c**************************************************************************
      use fks_phase_space_data, only: xij_kperp
      implicit none
      include 'nexternal.inc'
      double precision p_born_in(0:3,nexternal-1)
      integer imother
      double precision p_i(0:3), p_j(0:3), y_ij_fks
      double complex azifact
      logical boosted
      double precision pboost(0:3,2), pm(0:3), kp(0:3)
      double precision pib(0:3), pjb(0:3)
      double precision cphi_m, sphi_m, vtiny
      parameter (vtiny=1d-8)
      integer ids(nexternal-1)
      logical trivial

      call get_frame_mask_born(ids)
      call get_me_frame_boost(p_born_in, nexternal-1, ids, pboost,
     &                        trivial)
      if (trivial) then
         boosted=.false.
         return
      endif

      call me_frame_apply(p_born_in(0,imother), pboost, pm)
      call snap_mother_at_rest(ids, nexternal-1, imother, pm)

      if (1d0-y_ij_fks.lt.vtiny) then
c        Collinear: <ij>/[ij] is 0/0, so rebuild -exp(2 i psi) from the
c        stored emission direction. Same threshold as the legacy branch
c        in sborncol_fsr/isr, so boosted and unboosted switch together.
         call me_frame_apply(xij_kperp, pboost, kp)
         call azifact_from_kperp(pm, kp, azifact)
      else
c        Away from the collinear point the spinors are exact, while the
c        kperp reconstruction carries an O((kt/E)/betaT) error -- 136%
c        at betaT=1e-5 when this was measured for azifact_mc_frame,
c        which is why that routine branches the same way. sreal enters
c        here whenever 1-y_ij_fks < tiny (1e-6 in production), not only
c        at y=1, so this branch is reached with genuinely off-collinear
c        kinematics. Convert <ij>/[ij] to the -exp(2 i psi) this routine
c        contracts to return, using <ij>/[ij] = -exp(2 i psi) e^(2 i phi_m).
         call me_frame_apply(p_i, pboost, pib)
         call me_frame_apply(p_j, pboost, pjb)
         call azifact_from_spinors(pib, pjb, azifact)
         call getaziangles(pm, cphi_m, sphi_m)
         azifact=azifact*dcmplx(cphi_m,-sphi_m)**2
      endif
      boosted=.true.

      return
      end


      subroutine me_frame_born_boost(p_born_in, pboost, boosted)
c**************************************************************************
c     The boosts sborn_frame() would apply to these Born momenta, exposed
c     so the MC counterterms can put their azimuthal ingredients in the
c     same frame (apply them with me_frame_apply). boosted=.false. means no
c     frame was requested.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      double precision p_born_in(0:3,nexternal-1), pboost(0:3,2)
      logical boosted
      integer ids(nexternal-1)
      logical trivial

      call get_frame_mask_born(ids)
      call get_me_frame_boost(p_born_in, nexternal-1, ids, pboost,
     &                        trivial)
      boosted=.not.trivial

      return
      end


      subroutine azifact_from_spinors(pi, pj, azifact)
c**************************************************************************
c     <ij>/[ij] from two massless momenta -- the expression the legacy
c     branches build inline. Those keep their own copies on purpose:
c     rewriting them would break the byte-identity of the no-frame path.
c**************************************************************************
      USE ALOHA_OBJECT
      implicit none
      double precision pi(0:3), pj(0:3)
      double complex azifact
      double precision zero
      parameter (zero=0d0)
      TYPE(ALOHA) W1,W2,W3,W4
      double complex Wij_angle,Wij_recta
      integer i

      CALL IXXXXX(pi ,ZERO ,+1,+1,1,W1)
      CALL OXXXXX(pj ,ZERO ,-1,+1,1,W2)
      CALL IXXXXX(pi ,ZERO ,-1,+1,1,W3)
      CALL OXXXXX(pj ,ZERO ,+1,+1,1,W4)
      Wij_angle=(0d0,0d0)
      Wij_recta=(0d0,0d0)
      do i=1,4
         Wij_angle = Wij_angle + W1%W(i)*W2%W(i)
         Wij_recta = Wij_recta + W3%W(i)*W4%W(i)
      enddo
      azifact=Wij_angle/Wij_recta

      return
      end


      subroutine azifact_mc_frame(p_born_in, imother, p_i, p_j,
     &                            y_ij_fks, pboost, azifact,
     &                            cphi_mother, sphi_mother)
c**************************************************************************
c     Azimuthal ingredients of the MC counterterms, in the me_frame, scaled
c     so that the caller's existing multiply comes out right:
c         ISR   -(cphi_mother + i sphi_mother)**2 * conjg(azifact)
c         FSR   -(cphi_mother - i sphi_mother)**2 *       azifact
c     both = +-exp(-+2 i psi), psi the emission azimuth about the mother.
c     The boosts (pboost, from me_frame_born_boost) are the Born's own, since
c     the phase multiplies borntilde. azifact is <ij>/[ij] only in the
c     generic branch; the collinear one pre-cancels the caller's mother
c     factor instead, so do not assume it if you change the caller.
c**************************************************************************
      use fks_phase_space_data, only: xij_kperp
      implicit none
      include 'nexternal.inc'
      double precision p_born_in(0:3,nexternal-1)
      integer imother
      double precision p_i(0:3), p_j(0:3), y_ij_fks, pboost(0:3,2)
      double complex azifact
      double precision cphi_mother, sphi_mother
      double precision pm(0:3), kp(0:3), pib(0:3), pjb(0:3)
      integer ids(nexternal-1)

      call me_frame_apply(p_born_in(0,imother), pboost, pm)
      call get_frame_mask_born(ids)
      call snap_mother_at_rest(ids, nexternal-1, imother, pm)
      call getaziangles(pm, cphi_mother, sphi_mother)

      if (1d0-y_ij_fks.le.0d0) then
c        Exactly collinear: <ij>/[ij] is 0/0 in every frame, so rebuild it
c        from the stored emission direction, using
c            lim_{kt->0} <ij>/[ij] = -exp(2 i psi) * exp(2 i phi_m),
c        the identity that makes this branch agree with the generic one;
c        azifact_from_kperp returns only the first factor.
c
c        Taken at kt exactly zero and nowhere else, on purpose: the spinors
c        are exact at any kt>0, while this reconstruction carries an
c        O((kt/E)/betaT) error, betaT the transverse velocity of the boost.
         call me_frame_apply(xij_kperp, pboost, kp)
         call azifact_from_kperp(pm, kp, azifact)
         azifact=azifact*dcmplx(cphi_mother,sphi_mother)**2
      else
         call me_frame_apply(p_i, pboost, pib)
         call me_frame_apply(p_j, pboost, pjb)
         call azifact_from_spinors(pib, pjb, azifact)
      endif

      return
      end


      subroutine azifact_from_kperp(pmother, kperp, azifact)
c**************************************************************************
c     Rebuild the collinear limit of <ij>/[ij] from the emission direction.
c
c     The counterterms need -exp(2 i psi), with psi the azimuth of the
c     emission about the mother, measured in the HELAS transverse basis of
c     the mother direction. The generator stores that limit as xij_aor, but
c     xij_aor is a 0/0 limit of <ij>/[ij]: a boost maps exactly-parallel
c     null vectors onto exactly-parallel null vectors, so the degeneracy
c     survives in every frame and xij_aor can never be recomputed after a
c     boost. The azimuthal information has to be carried covariantly
c     instead, which is what xij_kperp is for.
c
c     Basis, for a mother direction n = (sin(th)cos(ph), sin(th)sin(ph),
c     cos(th)):
c         e1 = ( cos(th)cos(ph), cos(th)sin(ph), -sin(th) )
c         e2 = (        -sin(ph),      cos(ph),        0  )
c     which is the standard helicity basis; for n = +z it is (x,y) and for
c     n = -z it is (-x,y).
c
c     This reproduces both incoming legs with no idir bookkeeping:
c       j_fks=1, n=+z : psi = phi_i        -> -exp( 2 i phi_i)
c       j_fks=2, n=-z : psi = pi - phi_i   -> -exp(-2 i phi_i)
c     the doubled angle turning the basis flip into a harmless 2 pi. The
c     R_y(pi) rotation the old ISR code applied for j_fks=2 is therefore
c     not needed here -- and it must not be reinstated, since after a boost
c     it no longer maps the mother onto +z.
c
c     input:  pmother(0:3)  mother 4-momentum (only its direction is used)
c             kperp(0:3)    emission direction transverse to the mother
c     output: azifact       -exp(2 i psi)
c**************************************************************************
      implicit none
      double precision pmother(0:3), kperp(0:3)
      double complex azifact
      double precision n(3), e1(3), e2(3)
      double precision rn, cth, sth, cph, sph, a, b, norm2
      double complex ximag
      parameter (ximag=(0d0,1d0))
      integer i

      rn=sqrt(pmother(1)**2+pmother(2)**2+pmother(3)**2)
      if (rn.eq.0d0) then
         write (*,*) 'ERROR in azifact_from_kperp: mother at rest'
         stop 1
      endif
      do i=1,3
         n(i)=pmother(i)/rn
      enddo

      cth=n(3)
      sth=sqrt(max(1d0-cth**2,0d0))
      if (sth.ne.0d0) then
         cph=n(1)/sth
         sph=n(2)/sth
      else
c        mother on the beam axis: its azimuth is undefined, take phi=0.
c        Same convention as getaziangles().
         cph=1d0
         sph=0d0
      endif

      e1(1)= cth*cph
      e1(2)= cth*sph
      e1(3)=-sth
      e2(1)=-sph
      e2(2)= cph
      e2(3)= 0d0

      a=0d0
      b=0d0
      do i=1,3
         a=a+kperp(i)*e1(i)
         b=b+kperp(i)*e2(i)
      enddo

c     -exp(2 i psi) with psi=atan2(b,a), written without trigonometry so
c     that only the component of kperp transverse to the mother enters.
      norm2=a**2+b**2
      if (norm2.eq.0d0) then
         write (*,*) 'ERROR in azifact_from_kperp: the emission'
         write (*,*) 'direction is parallel to the mother, so its'
         write (*,*) 'azimuth is undefined.'
         stop 1
      endif
      azifact=-(dcmplx(a,b)**2)/norm2

      return
      end


      SUBROUTINE SBORN_FRAME(P_IN, ANS_SUMMED)
      USE MC_BORN_TYPES,ONLY:BORN_ACTIVE_HELICITY_FRAME
      USE MC_NATIVE_CONTEXT,ONLY:ENSURE_NATIVE_CONTEXT,ACTIVE_CONTEXT
      IMPLICIT NONE
      INTEGER SAVED_HELICITY_FRAME(2),FRAME_LEG
      INCLUDE 'nexternal.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1)
      DOUBLE PRECISION ANS_SUMMED
      DOUBLE PRECISION P_F(0:3,NEXTERNAL-1)
      INTEGER IDS(NEXTERNAL-1)
      CALL ENSURE_NATIVE_CONTEXT()
      CALL GET_FRAME_MASK_BORN(IDS)
      CALL BOOST_TO_ME_FRAME(P_IN, NEXTERNAL-1, IDS, P_F)
      CALL DENSITY_FRAME_REPHASE(P_IN, P_F, NEXTERNAL-1)
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL SBORN_NATIVE(P_F, ANS_SUMMED)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      RETURN
      END
      SUBROUTINE SBORN_AMP_FRAME(P_IN,AMP2,JAMP2,RET_AMP_SPLIT
     $ ,RET_AMP_SPLIT_CNT,ANS_SUMMED,ANS_CNT,RET_SAVEAMP)
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INCLUDE 'genps.inc'
      INCLUDE 'orders.inc'
      INCLUDE 'born_nhel.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1),ANS_SUMMED
      DOUBLE PRECISION AMP2(NGRAPHS),JAMP2(0:NCOLOR)
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE COMPLEX RET_AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      DOUBLE COMPLEX ANS_CNT(2,NSPLITORDERS)
      DOUBLE COMPLEX RET_SAVEAMP(NGRAPHS,MAX_BHEL)
      DOUBLE PRECISION PROVIDER_AMP2(NGRAPHS),PROVIDER_JAMP2(0:NCOLOR)
      COMMON/TO_AMPS/PROVIDER_AMP2,PROVIDER_JAMP2
      DOUBLE COMPLEX PROVIDER_ANS_CNT(2,NSPLITORDERS)
      COMMON/C_BORN_CNT/PROVIDER_ANS_CNT
      CALL SBORN_FRAME(P_IN,ANS_SUMMED)
      AMP2=PROVIDER_AMP2
      JAMP2=PROVIDER_JAMP2
      RET_AMP_SPLIT=AMP_SPLIT
      RET_AMP_SPLIT_CNT=AMP_SPLIT_CNT
      ANS_CNT=PROVIDER_ANS_CNT
      RET_SAVEAMP=(0D0,0D0)
      END
      subroutine sborn_amp_saved_frame(p_in,amp2,jamp2,ret_amp_split,
     $     ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp)
c**************************************************************************
c     sborn_amp_frame with the per-helicity Born amplitudes always filled.
c     In outputs with the native Born provider, sborn_amp_frame takes the
c     Born from the provider and returns no amplitudes; callers that need
c     them (the EW Sudakov) use this routine.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      double precision p_in(0:3,nexternal-1),ans_summed
      double precision amp2(ngraphs),jamp2(0:ncolor)
      double precision ret_amp_split(amp_split_size)
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex ans_cnt(2,nsplitorders)
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision p_f(0:3,nexternal-1)
      integer ids(nexternal-1)

      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in,nexternal-1,ids,p_f)
      call density_frame_rephase(p_in, p_f, nexternal-1)
      call sborn_amp(p_f,amp2,jamp2,ret_amp_split,
     $     ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp)

      return
      end


      subroutine sborn_amp_vec_frame(p_in,amp2,jamp2,ret_amp_split,
     $     ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp,
     $     icoup,ilane,iFKS,flavour)
C Each Born configuration builds its own frame; keep explicit lane/FKS indices.
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      double precision p_in(0:3,nexternal-1),p_f(0:3,nexternal-1)
      double precision amp2(ngraphs),jamp2(0:ncolor),ans_summed
      double precision ret_amp_split(amp_split_size)
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex ans_cnt(2,nsplitorders),ret_saveamp(ngraphs,max_bhel)
      integer icoup,ilane,iFKS,flavour,ids(nexternal-1)
      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in,nexternal-1,ids,p_f)
      call density_frame_rephase(p_in, p_f, nexternal-1)
      call sborn_amp_vec(p_f,amp2,jamp2,ret_amp_split,
     $     ret_amp_split_cnt,ans_summed,ans_cnt,ret_saveamp,
     $     icoup,ilane,iFKS,flavour)
      end


      SUBROUTINE SBORN_ONEHEL_FRAME(P_IN, HEL1, CHOSEN_HEL, ANS)
      USE MC_BORN_TYPES,ONLY:BORN_ACTIVE_HELICITY_FRAME
      USE MC_NATIVE_CONTEXT,ONLY:ENSURE_NATIVE_CONTEXT,ACTIVE_CONTEXT
      IMPLICIT NONE
      INTEGER SAVED_HELICITY_FRAME(2),FRAME_LEG
      INCLUDE 'nexternal.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1)
      INTEGER HEL1, CHOSEN_HEL
      DOUBLE PRECISION ANS
      DOUBLE PRECISION P_F(0:3,NEXTERNAL-1)
      INTEGER IDS(NEXTERNAL-1)
      CALL ENSURE_NATIVE_CONTEXT()
      CALL GET_FRAME_MASK_BORN(IDS)
      CALL BOOST_TO_ME_FRAME(P_IN, NEXTERNAL-1, IDS, P_F)
      CALL DENSITY_FRAME_REPHASE(P_IN, P_F, NEXTERNAL-1)
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL SBORN_ONEHEL(P_F, HEL1, CHOSEN_HEL, ANS)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      RETURN
      END
      SUBROUTINE BINOTHLHA_FRAME(P_IN, BORN_WGT, VIRT_WGT)
      USE MC_BORN_TYPES,ONLY:BORN_ACTIVE_HELICITY_FRAME
      USE MC_NATIVE_CONTEXT,ONLY:ENSURE_NATIVE_CONTEXT,ACTIVE_CONTEXT
      IMPLICIT NONE
      INTEGER SAVED_HELICITY_FRAME(2),FRAME_LEG
      INCLUDE 'nexternal.inc'
      INCLUDE 'genps.inc'
      INCLUDE 'orders.inc'
      INCLUDE 'born_nhel.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1)
      DOUBLE PRECISION BORN_WGT, VIRT_WGT
      DOUBLE PRECISION LOCAL_BORN,AMP2(NGRAPHS),JAMP2(0:NCOLOR)
      DOUBLE PRECISION RET_AMP_SPLIT(AMP_SPLIT_SIZE)
      DOUBLE PRECISION AMP_SPLIT_FINITE_ML(AMP_SPLIT_SIZE)
      COMMON /TO_AMP_SPLIT_FINITE/AMP_SPLIT_FINITE_ML
      DOUBLE COMPLEX RET_AMP_SPLIT_CNT(AMP_SPLIT_SIZE,2,NSPLITORDERS)
      DOUBLE COMPLEX ANS_CNT(2,NSPLITORDERS)
      DOUBLE COMPLEX RET_SAVEAMP(NGRAPHS,MAX_BHEL)
      DOUBLE PRECISION P_F(0:3,NEXTERNAL-1)
      INTEGER IDS(NEXTERNAL-1)
      CALL ENSURE_NATIVE_CONTEXT()
      CALL GET_FRAME_MASK_BORN(IDS)
      CALL BOOST_TO_ME_FRAME(P_IN, NEXTERNAL-1, IDS, P_F)
      CALL DENSITY_FRAME_REPHASE(P_IN, P_F, NEXTERNAL-1)
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL SBORN_AMP(P_F,AMP2,JAMP2,RET_AMP_SPLIT,     
     $  RET_AMP_SPLIT_CNT,LOCAL_BORN,ANS_CNT,RET_SAVEAMP)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL BINOTHLHA(P_F,BORN_WGT,VIRT_WGT,RET_AMP_SPLIT,     
     $  RET_SAVEAMP,AMP_SPLIT_FINITE_ML,RET_AMP_SPLIT_CNT)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      RETURN
      END
      subroutine binothlha_amp_frame(p_in,born_wgt,virt_wgt,
     $     ret_amp_split,ret_saveamp,amp_split_finite_ML,
     $     ret_amp_split_cnt)
c**************************************************************************
c     Returned-amplitude virtual interface in the selected ME frame.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      double precision p_in(0:3,nexternal-1),born_wgt,virt_wgt
      double precision ret_amp_split(amp_split_size)
      double precision amp_split_finite_ML(amp_split_size)
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision p_f(0:3,nexternal-1)
      integer ids(nexternal-1)

      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in,nexternal-1,ids,p_f)
      call density_frame_rephase(p_in, p_f, nexternal-1)
      call BinothLHA(p_f,born_wgt,virt_wgt,ret_amp_split,
     $     ret_saveamp,amp_split_finite_ML,ret_amp_split_cnt)

      return
      end


      SUBROUTINE SBORN_SF_FRAME(P_IN, M, N, WGT)
      USE MC_BORN_TYPES,ONLY:BORN_ACTIVE_HELICITY_FRAME
      USE MC_NATIVE_CONTEXT,ONLY:ENSURE_NATIVE_CONTEXT,ACTIVE_CONTEXT
      IMPLICIT NONE
      INTEGER SAVED_HELICITY_FRAME(2),FRAME_LEG
      INCLUDE 'nexternal.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1)
      INTEGER M, N
      DOUBLE PRECISION WGT
      DOUBLE PRECISION P_F(0:3,NEXTERNAL-1)
      INTEGER IDS(NEXTERNAL-1)
      CALL ENSURE_NATIVE_CONTEXT()
      CALL GET_FRAME_MASK_BORN(IDS)
      CALL BOOST_TO_ME_FRAME(P_IN, NEXTERNAL-1, IDS, P_F)
      CALL DENSITY_FRAME_REPHASE(P_IN, P_F, NEXTERNAL-1)
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL SBORN_SF_NATIVE(P_F, M, N, WGT)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      RETURN
      END
      subroutine sborn_sf_amp_frame(p_in,m,n,wgt,ans_cnt,
     $     ret_amp_split_cnt,ret_saveamp,amp_split_soft)
C The supplied amplitudes are already framed, including the checked Born cache.
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      double precision p_in(0:3,nexternal-1),p_f(0:3,nexternal-1),wgt
      double precision amp_split_soft(amp_split_size)
      double complex ans_cnt(2,nsplitorders)
      double complex ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex ret_saveamp(ngraphs,max_bhel)
      integer m,n,ids(nexternal-1)
      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in,nexternal-1,ids,p_f)
      call density_frame_rephase(p_in, p_f, nexternal-1)
      call sborn_sf_amp(p_f,m,n,wgt,ans_cnt,ret_amp_split_cnt,
     $     ret_saveamp,amp_split_soft)
      end


      SUBROUTINE EXTRA_CNT_FRAME(P_IN, ICNT, CNTS)
      USE MC_BORN_TYPES,ONLY:BORN_ACTIVE_HELICITY_FRAME
      USE MC_NATIVE_CONTEXT,ONLY:ENSURE_NATIVE_CONTEXT,ACTIVE_CONTEXT
      IMPLICIT NONE
      INTEGER SAVED_HELICITY_FRAME(2),FRAME_LEG
      INCLUDE 'nexternal.inc'
      INCLUDE 'orders.inc'
      DOUBLE PRECISION P_IN(0:3,NEXTERNAL-1)
      INTEGER ICNT
      DOUBLE COMPLEX CNTS(2,NSPLITORDERS)
      DOUBLE PRECISION P_F(0:3,NEXTERNAL-1)
      INTEGER IDS(NEXTERNAL-1)
      CALL ENSURE_NATIVE_CONTEXT()
      CALL GET_FRAME_MASK_BORN(IDS)
      CALL BOOST_TO_ME_FRAME(P_IN, NEXTERNAL-1, IDS, P_F)
      CALL DENSITY_FRAME_REPHASE(P_IN, P_F, NEXTERNAL-1)
      SAVED_HELICITY_FRAME=BORN_ACTIVE_HELICITY_FRAME
      IF(ANY(IDS.NE.0).AND..NOT.(ALL(IDS(1:NINCOMING).EQ.1)
     $ .AND.ALL(IDS(NINCOMING+1:NEXTERNAL-1).EQ.0))
     $ .AND..NOT.(ALL(IDS(1:NINCOMING).EQ.0).AND.ALL(IDS(NINCOMING
     $ +1:NEXTERNAL-1).EQ.1)))THEN
        BORN_ACTIVE_HELICITY_FRAME=[ACTIVE_CONTEXT,0]
        DO FRAME_LEG=1,NEXTERNAL-1
          IF(IDS(FRAME_LEG).NE.0)BORN_ACTIVE_HELICITY_FRAME(2)
     $     =IBSET(BORN_ACTIVE_HELICITY_FRAME(2),FRAME_LEG)
        ENDDO
      ENDIF
      CALL EXTRA_CNT_NATIVE(P_F, ICNT, CNTS)
      BORN_ACTIVE_HELICITY_FRAME=SAVED_HELICITY_FRAME
      RETURN
      END
      subroutine smatrix_real_frame(p_in, wgt)
c**************************************************************************
c     Real-emission matrix element in the me_frame rest frame.
c
c     nexternal legs, so the mask is the real one; it is derived from the
c     Born mask and i_fks of the current FKS configuration.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      double precision p_in(0:3,nexternal)
      double precision wgt
      double precision ret_amp_split(amp_split_size)
      call smatrix_real_amp_frame(p_in,ret_amp_split,wgt)
      amp_split(:)=ret_amp_split(:)
      end


      subroutine smatrix_real_amp_frame(p_in,ret_amp_split,wgt)
C Returned split orders in the selected frame, for FO and scalar limit callers.
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      double precision p_in(0:3,nexternal),wgt
      double precision ret_amp_split(amp_split_size)
      double precision p_f(0:3,nexternal)
      integer ids(nexternal)
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess

      call get_frame_mask_real(nFKSprocess, ids)
      call boost_to_me_frame(p_in, nexternal, ids, p_f)
      call density_frame_rephase(p_in, p_f, nexternal)
      call smatrix_real(p_f,ret_amp_split,wgt)

      return
      end


      subroutine smatrix_real_vec_batch_frame(p_in,g_values,
     $     ret_amp_split,wgt,active,coup_index,vector_size,iFKS,flavour)
C One explicit FKS row, independent local frames for its active event lanes.
C Frame before backend selection so offload and Fortran fallback agree.
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      integer vector_size,iFKS,flavour,coup_index(vector_size),lane
      integer ids(nexternal)
      logical active(vector_size)
      double precision p_in(0:3,nexternal,vector_size)
      double precision p_f(0:3,nexternal,vector_size)
      double precision g_values(vector_size),wgt(vector_size)
      double precision ret_amp_split(amp_split_size,vector_size)
      call get_frame_mask_real(iFKS,ids)
      p_f(:,:,:)=0d0
      do lane=1,vector_size
         if (.not.active(lane)) cycle
         call boost_to_me_frame(p_in(:,:,lane),nexternal,ids,p_f(:,:,lane))
      enddo
      call smatrix_real_vec_batch(p_f,g_values,ret_amp_split,wgt,active,
     $     coup_index,vector_size,iFKS,flavour)
      end


      subroutine sudakov_wrapper_frame(p_in,ret_saveamp)
c**************************************************************************
c     EW-Sudakov wrapper in the selected ME frame.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      double precision p_in(0:3,nexternal-1)
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision p_f(0:3,nexternal-1)
      integer ids(nexternal-1)

      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in,nexternal-1,ids,p_f)
      call sudakov_wrapper_amp(p_f,ret_saveamp)

      return
      end


      subroutine sborn_onehel_amp_frame(p_in,hel1,chosen_hel,ans,
     $     ret_saveamp)
c**************************************************************************
c     One-helicity Born in the frame selected by me_frame.
c
c     Needed wherever a caller already goes through sborn_frame: SBORN
c     caches its amplitudes against (E, p_z) and SBORN_ONEHEL shares that
c     cache, so passing boosted momenta to one and unboosted to the other
c     silently returns amplitudes from the wrong frame -- see the note on
c     sborn_frame. check_sudakov does exactly that mix.
c**************************************************************************
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      double precision p_in(0:3,nexternal-1)
      integer hel1, chosen_hel
      double precision ans
      include 'born_nhel.inc'
      double complex ret_saveamp(ngraphs,max_bhel)
      double precision p_f(0:3,nexternal-1)
      integer ids(nexternal-1)

      call get_frame_mask_born(ids)
      call boost_to_me_frame(p_in, nexternal-1, ids, p_f)
      call density_frame_rephase(p_in, p_f, nexternal-1)
      call sborn_onehel_amp(p_f,hel1,chosen_hel,ans,ret_saveamp)

      return
      end
