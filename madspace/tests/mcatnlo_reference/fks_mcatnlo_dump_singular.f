c Hooks of fks_mcatnlo_dump.f in compute_MC_subt_term of fks_singular.f,
c appended to fks_singular.f by make_mcatnlo_reference.py (so that every
c executable with fks_singular.o has them; they write only while the dump
c of driver_mintMC.f is active).
c - fks_mcatnlo_dump_probne, right after the no-emission probability:
c   MCPROB (the FKS configuration, i_fks, j_fks, xi, y, probne, qMC,
c   fks_Sij and fks_Hij at the event) and MCPREF (the MC prefactors
c   f_s_MC_S, f_s_MC_H, f_c_MC_S, f_c_MC_H, f_sc_MC_S, f_sc_MC_H, f_MC_S,
c   f_MC_H and the FKS prefactors f_r, f_s, f_c, f_dc, f_sc, f_dsc(1:4)).
c - fks_mcatnlo_dump_mcsub, after each add_wgt of the MC subtraction:
c   MCSUB (the connection, the split-order position, the power of g, z of
c   the connection, the MC luminosity factor, the MC term with
c   xi^2 (1 - y) probne, g^QCDpower and the weights of the types 12 (S)
c   and 13 (H) that add_wgt took).
c - fks_mcatnlo_dump_flows, at the end of get_born_flow_weights where it
c   accepts the Born: FLOWW (the number of flows, the sum over the
c   leading flows and the weight of every flow, zero for those not
c   leading) and FLOWP (the Born momenta p_born it took them at).
      subroutine fks_mcatnlo_dump_probne(xi,y,probne,sevmc_Hev
     $     ,sevmc_Sev,qMC)
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      double precision xi,y,probne,sevmc_Hev,sevmc_Sev,qMC
      integer              nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      integer            i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      double precision           f_s_MC_S,f_s_MC_H,f_c_MC_S,f_c_MC_H
     $     ,f_sc_MC_S,f_sc_MC_H,f_MC_S,f_MC_H
      common/factor_n1body_NLOPS/f_s_MC_S,f_s_MC_H,f_c_MC_S,f_c_MC_H
     $     ,f_sc_MC_S,f_sc_MC_H,f_MC_S,f_MC_H
      double precision f_r,f_s,f_c,f_dc,f_sc,f_dsc(4)
      common/factor_n1body/f_r,f_s,f_c,f_dc,f_sc,f_dsc
      integer k
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,3(1x,i4),99(1x,es24.16e3))') 'MCPROB'
     $     ,nFKSprocess,i_fks,j_fks,xi,y,probne,qMC,sevmc_Hev,sevmc_Sev
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'MCPREF',f_s_MC_S
     $     ,f_s_MC_H,f_c_MC_S,f_c_MC_H,f_sc_MC_S,f_sc_MC_H,f_MC_S,f_MC_H
     $     ,f_r,f_s,f_c,f_dc,f_sc,(f_dsc(k),k=1,4)
      end


      subroutine fks_mcatnlo_dump_mcsub(iconnect,iamp,qcdpower,z
     $     ,xlum_mc_fact,xmcxsec,g22,wgt_S,wgt_H)
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      integer iconnect,iamp,qcdpower
      double precision z,xlum_mc_fact,xmcxsec,g22,wgt_S,wgt_H
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,3(1x,i4),99(1x,es24.16e3))') 'MCSUB',iconnect
     $     ,iamp,qcdpower,z,xlum_mc_fact,xmcxsec,g22,wgt_S,wgt_H
      end


      subroutine fks_mcatnlo_dump_flows(flow_weights,nflows,sumborn)
      use fks_phase_space_data, only: p_born
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      integer nflows,i,j
      double precision flow_weights(nflows),sumborn
      if (mcd_unit.le.0) return
      if (.not.mcd_active) return
      write(mcd_unit,'(a,1x,i4,99(1x,es24.16e3))') 'FLOWW',nflows
     $     ,sumborn,(flow_weights(i),i=1,nflows)
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'FLOWP',((p_born(j,i),j=0
     $     ,3),i=1,size(p_born,2))
      end
