c Hooks of fks_mcatnlo_dump.f in the module mc_counterterms of
c montecarlocounter.f, put before its end by make_mcatnlo_reference.py
c (contained, so that they see the private state of the active history).
c They write only while the dump of driver_mintMC.f is active.
c - mc_dump_gfun, in compute_MCsubtraction_kl before the damping of the G
c   replacement: MCGRAW (gfactsf, gfactcl, gfactazi of
c   prepare_mc_kinematics).
c - mc_dump_connection, at the end of xmcsubt_connection: MCCONN (the
c   partner, lzone (the splitting is outside the dead zone), E0^2 =
c   p_father.p_partner of the Born, the shower variables z, xi and their
c   Jacobian, the PYTHIA6PT weight, the
c   damping at the shower scale, xkern(1:2) and xkernazi(1:2) with the G
c   functions) and MCCXSEC (the MC term of the connection per split-order
c   position, before 1/(xi^2 (1 - y)), probne and the prefactors).
c - mc_dump_history, at the end of compute_MCsubtraction_kl: MCHIST
c   (k_fks, l_fks, ileg, the FKS mother, the kernel index (1 QCD, 2 QED),
c   the number of connections, the partners, the Born colour flow),
c   MCVARS (xi, y of the FKS map, qMC, the mass of the emitter and the
c   invariants of prepare_mc_kinematics: xm12, xm22, xtk, xuk, xq1q,
c   xq2q, w1, w2, yij, x, xij, betad, betas, kn, knbar, kn0, shat_n1,
c   then gfactsf after the damping, gfactcl, gfactazi), MCMOM (xp1, xp2,
c   xk1, xk2, xk3, pp_rec), MCP and MCPB (the real momenta in the c.m.
c   frame and the Born momenta it took), MCBORN (the Born amplitudes of
c   get_mbar per split-order position, then their spin part), MCZ (the
c   lzone, z and damping of both connections), MCXSEC (the MC term
c   per position and connection as compute_MCsubtraction_kl returns it),
c   MCCOUP (the colour types of i_fks, j_fks and the mother, the PDG code
c   of j_fks, their charges, iden_comp, g and the QED coupling gal(1)),
c   MCPARAM (alpha and beta of G_soft and G_azi, deltaI, deltaO) and
c   MCSCALES (the dipole shower scales of the Born from the FKS mother:
c   shower_scale_nbody, its minimum and maximum).
c - mc_dump_delta, in compute_delta of MC@NLO-Delta after the product of
c   the leg probabilities: DELTA (the FKS configuration, the Born colour
c   flow, whether the flow is special for the mother, the probability
c   and the Born momentum fractions), DP (the real momenta it takes),
c   DSTART, DSTOP, DMASS and DZONE (the starting and stopping scales, the
c   dipole masses and the dead zones of the Born dipoles after the veto,
c   Born order), DH (the starting scales of the H event, real order) and
c   per Born leg with connections DLEG (the leg, the number of
c   connections, their partners and Sudakov types, then their starting
c   and stopping scales and masses, the probability of the leg and per
c   connection the sums of the PDFs of the Born flavours at the stopping
c   and the starting scale, one for an outgoing leg).
      subroutine mc_dump_gfun
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,3(1x,es24.16e3))') 'MCGRAW',gfactsf,gfactcl
     $     ,gfactazi
      end subroutine mc_dump_gfun

      subroutine mc_dump_connection(i_connect,E0sq,z,xi,xjac,lzone
     $     ,PY6PTweight,damping,xkern,xkernazi,amp_split_xmcxsec)
      implicit none
      include 'orders.inc'
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      integer i_connect
      logical lzone
      double precision E0sq,z,xi,xjac,PY6PTweight,damping,xkern(2)
     $     ,xkernazi(2),amp_split_xmcxsec(amp_split_size)
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,2(1x,i4),99(1x,es24.16e3))') 'MCCONN'
     $     ,i_connect,merge(1,0,lzone),E0sq,z,xi,xjac,PY6PTweight
     $     ,damping,xkern,xkernazi
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCCXSEC'
     $     ,amp_split_xmcxsec
      end subroutine mc_dump_connection

      subroutine mc_dump_history(k_fks,l_fks,xi,y,p_cm,p_born,qMC
     $     ,kernel_index,n_connect,i_connect,lzone,z,damping
     $     ,born_weights,born_spin_weights,amp_split_xmcxsec)
      use scale_module, only: born_flow_picked,shower_scale_nbody
     $     ,shower_scale_nbody_min,shower_scale_nbody_max
      implicit none
      include 'orders.inc'
      include 'coupl.inc'
      include 'fks_powers.inc'
      double precision ch_i,ch_j,ch_m
      integer i_type,j_type,m_type,j_pdg
      common/cparticle_types/ch_i,ch_j,ch_m,
     &     i_type,j_type,m_type,j_pdg
      include 'nFKSconfigs.inc'
      double precision iden_comp,iden_comp_FKS(fks_configs)
      common /c_iden_comp/iden_comp,iden_comp_FKS
      double precision alsf,besf
      common/cgfunsfp/alsf,besf
      double precision alazi,beazi
      common/cgfunazi/alazi,beazi
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      integer k_fks,l_fks,kernel_index,n_connect,i_connect(2),j,k
      logical lzone(2)
      double precision xi,y,p_cm(0:3,nexternal),p_born(0:3
     $     ,nexternal-1),qMC,z(2),damping(2)
     $     ,born_weights(amp_split_size)
     $     ,born_spin_weights(amp_split_size)
     $     ,amp_split_xmcxsec(amp_split_size,2)
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,99(1x,i6))') 'MCHIST',k_fks,l_fks,ileg
     $     ,fksfather,kernel_index,n_connect,i_connect(1),i_connect(2)
     $     ,born_flow_picked
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCVARS',xi,y,qMC,jmass
     $     ,xm12,xm22,xtk,xuk,xq1q,xq2q,w1,w2,yij,x,xij,betad,betas,kn
     $     ,knbar,kn0,shat_n1,gfactsf,gfactcl,gfactazi
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCMOM',xp1,xp2,xk1,xk2
     $     ,xk3,pp_rec
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCP',((p_cm(j,k),j=0,3)
     $     ,k=1,nexternal)
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCPB',((p_born(j,k),j=0
     $     ,3),k=1,nexternal-1)
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCBORN',born_weights
     $     ,born_spin_weights
      write(mcd_unit,'(a,2(1x,i2),99(1x,es24.16e3))') 'MCZ'
     $     ,merge(1,0,lzone(1)),merge(1,0,lzone(2)),z,damping
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCXSEC'
     $     ,amp_split_xmcxsec
      write(mcd_unit,'(a,4(1x,i8),99(1x,es24.16e3))') 'MCCOUP'
     $     ,i_type,j_type,m_type,j_pdg,ch_i,ch_j,ch_m,iden_comp,g
     $     ,dble(gal(1))
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCPARAM',alsf,besf
     $     ,alazi,beazi,deltaI,deltaO
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCSCALES'
     $     ,(shower_scale_nbody(fksfather,k),k=1,nexternal-1)
     $     ,(shower_scale_nbody_min(fksfather,k),k=1,nexternal-1)
     $     ,(shower_scale_nbody_max(fksfather,k),k=1,nexternal-1)
      end subroutine mc_dump_history

      subroutine mc_dump_delta(p,starting,stopping,masses,dzones
     $     ,hscales,connections,idup_s,flavours,nflav,beams,xbj,mcmass
     $     ,probne)
      use scale_module, only: born_flow_picked
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      integer nFKSprocess
      common/c_NFKSPROCESS/nFKSprocess
      integer nflav,idup_s(nexternal-1),flavours(nexternal-1,nflav)
     $     ,beams(2)
      double precision p(0:3,nexternal),starting(nexternal-1
     $     ,nexternal-1),stopping(nexternal-1,nexternal-1)
     $     ,masses(nexternal-1,nexternal-1),hscales(nexternal
     $     ,nexternal),xbj(2),mcmass(21),probne
      logical*1 dzones(nexternal-1,nexternal-1)
      type(delta_connections) connections(nexternal-1)
      integer i,j,k,ip,id,lp
      double precision prob,num(2),den(2)
      double precision pdg2pdf
      external pdg2pdf
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,3(1x,i6),99(1x,es24.16e3))') 'DELTA'
     $     ,nFKSprocess,born_flow_picked
     $     ,merge(1,0,isspecial(born_flow_picked)),probne,xbj
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'DP',((p(j,k),j=0,3),k=1
     $     ,nexternal)
      write(mcd_unit,'(a,999(1x,es24.16e3))') 'DSTART',((starting(i,j)
     $     ,j=1,nexternal-1),i=1,nexternal-1)
      write(mcd_unit,'(a,999(1x,es24.16e3))') 'DSTOP',((stopping(i,j)
     $     ,j=1,nexternal-1),i=1,nexternal-1)
      write(mcd_unit,'(a,999(1x,es24.16e3))') 'DMASS',((masses(i,j),j
     $     =1,nexternal-1),i=1,nexternal-1)
      write(mcd_unit,'(a,999(1x,i2))') 'DZONE',((merge(1,0,dzones(i,j))
     $     ,j=1,nexternal-1),i=1,nexternal-1)
      write(mcd_unit,'(a,999(1x,es24.16e3))') 'DH',((hscales(i,j),j=1
     $     ,nexternal),i=1,nexternal)
      do i=1,nexternal-1
         if (connections(i)%count.eq.0) cycle
         if (i.le.2) then
            prob=delta_leg_probability(i,idup_s(i),flavours(i,:)
     $           ,beams(i),xbj(i),connections(i),mcmass)
         else
            prob=delta_leg_probability(i,idup_s(i),flavours(i,:),0
     $           ,0d0,connections(i),mcmass)
         endif
         num=1d0
         den=1d0
         do k=1,connections(i)%count
            if (i.gt.2) cycle
            lp=sign(1,beams(i))
            num(k)=0d0
            den(k)=0d0
            do ip=1,nflav
               id=get_parton_id(flavours(i,ip),lp)
               num(k)=num(k)+pdg2pdf(abs(beams(i)),id,i,xbj(i)
     $              ,connections(i)%stop(k))
               den(k)=den(k)+pdg2pdf(abs(beams(i)),id,i,xbj(i)
     $              ,connections(i)%start(k))
            enddo
         enddo
         write(mcd_unit,'(a,6(1x,i4),99(1x,es24.16e3))') 'DLEG',i
     $        ,connections(i)%count,connections(i)%partner
     $        ,connections(i)%sudakov_type,connections(i)%start
     $        ,connections(i)%stop,connections(i)%mass,prob,num,den
      enddo
      end subroutine mc_dump_delta
