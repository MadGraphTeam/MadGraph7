#!/usr/bin/env python3
"""Add two passive loggers to a PRIVATE copy of an active angular export.

xc_log (angular_apply, after F is computed, before it multiplies the lines)
    writes one record per F call to xcross.dat.
xg_log (compute_MC_subt_term, before angular_apply, also on early exits)
    writes one record per native MC map to xgate.dat: context, sampled Born
    flow, colour partners, dead-zone decision with its reason, the cap
    qMC is compared with, the drawn start scales, P(no emission) and the
    raw type-12/13 sums before F.

Nothing changes a weight, a random draw or the control flow.
    python3 -I instrument.py EXPORT/SubProcesses
"""
import sys
from pathlib import Path


def change(text, old, new, count=1):
    if text.count(old) != count:
        raise SystemExit(f'unexpected source: {old[:60]!r} found {text.count(old)} times')
    return text.replace(old, new)


def section(text, start, end):
    i = text.index(start)
    return i, text.index(end, i) + len(end)


XC_LOG = '''
      subroutine xc_log(first,p,born,iem,jsis,pdg,f,ratio,sq,kt,elcf,
     $     den)
      use mint_module, only: imode
      use weight_lines, only: icontr,wgt,itype,mc_H_only,mc_S_only
      use fks_phase_space_data, only: xbjrk_cnt
      use mc_native_context, only: native_mapping,active_history,
     $     shared_real_epoch,active_context
      use scale_module, only: born_flow_picked
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      include 'run.inc'
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      logical is_leading_cflow(max_bcol)
      integer num_leading_cflows
      common/c_leading_cflows/is_leading_cflow,num_leading_cflows
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      integer fold,ifold_counter
      common/cfl/fold,ifold_counter
      integer,intent(in) :: first,iem,jsis,pdg
      double precision,intent(in) :: p(0:3,nexternal),
     $     born(0:3,nexternal-1),f,ratio,sq,kt,elcf,den
      double precision,external :: mc_born_flow_weight
      integer,save :: xu=0
      integer :: l,n12,n13,ic,lead(max_bcol)
      double precision :: s12,s13,fl(max_bcol)
      if (xu.eq.0) open(newunit=xu,file='xcross.dat',
     $     status='replace',action='write')
      n12=0
      n13=0
      s12=0d0
      s13=0d0
      do l=first+1,icontr
         if (itype(l).eq.12) then
            n12=n12+1
            s12=s12+wgt(1,l)
         elseif (itype(l).eq.13) then
            n13=n13+1
            s13=s13+wgt(1,l)
         endif
      enddo
      do ic=1,max_bcol
         fl(ic)=mc_born_flow_weight(ic)
         lead(ic)=merge(1,0,is_leading_cflow(ic))
      enddo
      write(xu,'(a,*(i0,1x))',advance='no') 'I ',
     $     merge(1,0,native_mapping),merge(1,0,mc_S_only),
     $     merge(1,0,mc_H_only),shared_real_epoch,active_history,
     $     nFKSprocess,iem,jsis,pdg,imode,n12,n13,born_flow_picked,
     $     ifold_counter,active_context,max_bcol,idup(1:nexternal-1,1),
     $     lead,icolup(:,:,1:max_bcol)
      write(xu,'(a,*(es24.16e3,1x))') 'R ',f,ratio,sq,kt,elcf,den,
     $     s12,s13,xbk,xbjrk_cnt(1:2,0),p,born,fl
      end subroutine
'''

XG_LOG = '''
      subroutine xg_begin(p0)
      use weight_lines, only: icontr
      implicit none
      double precision,intent(in) :: p0
      double precision xg_c(11,2),xg_e(2)
      integer xg_i(6,2),xg_s(3)
      common/xg_kl/xg_c,xg_e,xg_i,xg_s
      xg_c=-1d0
      xg_i=-1
      xg_s(1)=0
      xg_s(2)=icontr
      xg_s(3)=0
      xg_e(1)=p0
      xg_e(2)=0d0
      end subroutine

      subroutine xg_store(k,ic,lz,z,damp,father)
      use scale_module, only: shower_scale_nbody,shower_scale_nbody_min,
     $     shower_scale_nbody_max,shower_scale_hard,born_flow_picked
      implicit none
      integer,intent(in) :: k,ic,father
      logical,intent(in) :: lz
      double precision,intent(in) :: z,damp
      double precision xg_c(11,2),xg_e(2)
      integer xg_i(6,2),xg_s(3)
      common/xg_kl/xg_c,xg_e,xg_i,xg_s
      double precision xg_v(6)
      integer xg_why
      common/xg_dz/xg_v,xg_why
      xg_i(1,k)=ic
      xg_i(2,k)=merge(1,0,lz)
      xg_i(3,k)=xg_why
      xg_i(4,k)=father
      xg_i(5,k)=born_flow_picked
      xg_c(1,k)=z
      xg_c(2,k)=damp
      xg_c(3:8,k)=xg_v
      xg_c(9,k)=shower_scale_nbody(father,ic)
      xg_c(10,k)=shower_scale_nbody_min(father,ic)
      xg_c(11,k)=shower_scale_nbody_max(father,ic)
      xg_e(2)=shower_scale_hard
      end subroutine

      subroutine xg_log(code,sevs,sevh,probne,nconn,xi,y)
      use mint_module, only: imode
      use weight_lines, only: icontr,wgt,itype,mc_H_only,mc_S_only
      use mc_native_context, only: native_mapping,active_history,
     $     shared_real_epoch
      use scale_module, only: born_flow_picked,shower_scale_hard
      implicit none
      integer,intent(in) :: code,nconn
      double precision,intent(in) :: sevs,sevh,probne,xi,y
      double precision xg_c(11,2),xg_e(2)
      integer xg_i(6,2),xg_s(3)
      common/xg_kl/xg_c,xg_e,xg_i,xg_s
      double precision f_s_MC_S,f_s_MC_H,f_c_MC_S,f_c_MC_H
     $     ,f_sc_MC_S,f_sc_MC_H,f_MC_S,f_MC_H
      common/factor_n1body_NLOPS/f_s_MC_S,f_s_MC_H,f_c_MC_S,f_c_MC_H
     $     ,f_sc_MC_S,f_sc_MC_H,f_MC_S,f_MC_H
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      integer fold,ifold_counter
      common/cfl/fold,ifold_counter
      integer i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      integer,save :: xu=0
      integer :: l,n12,n13,ex
      double precision :: s12,s13
      if (xg_s(1).ne.0) return
      xg_s(1)=1
      if (xu.eq.0) open(newunit=xu,file='xgate.dat',
     $     status='replace',action='write')
      ex=code
      if (code.ne.0.and.xg_e(1).gt.0d0) ex=2
      n12=0
      n13=0
      s12=0d0
      s13=0d0
      do l=xg_s(2)+1,icontr
         if (itype(l).eq.12) then
            n12=n12+1
            s12=s12+wgt(1,l)
         elseif (itype(l).eq.13) then
            n13=n13+1
            s13=s13+wgt(1,l)
         endif
      enddo
      write(xu,'(a,*(i0,1x))',advance='no') 'G ',
     $     merge(1,0,native_mapping),merge(1,0,mc_S_only),
     $     merge(1,0,mc_H_only),shared_real_epoch,active_history,
     $     nFKSprocess,i_fks,j_fks,ifold_counter,imode,ex,
     $     merge(nconn,0,code.eq.0),n12,n13,born_flow_picked,xg_i
      write(xu,'(a,*(es24.16e3,1x))') 'R ',sevs,sevh,f_MC_S,f_MC_H,
     $     probne,xi,y,s12,s13,shower_scale_hard,xg_c
      end subroutine
'''


def patch_fks(t):
    if 'xc_log' in t or 'xg_log' in t:
        raise SystemExit('already instrumented')
    if 'module angular_test' not in t:
        raise SystemExit('expected an export with the active angular insertion')
    t = change(t, ' 100  continue\n      if (.not.(f.gt.0d0.and.f.le.1d0))',
               ' 100  continue\n      call xc_log(first,p,born,iem,jsis,pdg,f,ratio,'
               'sq,kt,elcf,den)\n      if (.not.(f.gt.0d0.and.f.le.1d0))')
    a, b = section(t, '      subroutine compute_MC_subt_term(p,p_cms,probne)', '\n      end\n')
    s = t[a:b]
    s = change(s, '      probne=1d0\n      if (p(0,1).le.0d0) goto 9909',
               '      probne=1d0\n      call xg_begin(p(0,1))\n      if (p(0,1).le.0d0) goto 9909')
    s = change(s, '      call angular_apply(angular_first,p,p_born,i_fks,j_fks)',
               '      call xg_log(0,sevmc_Sev,sevmc_Hev,probne,n_connect,xi,y)\n'
               '      call angular_apply(angular_first,p,p_born,i_fks,j_fks)')
    s = change(s, ' 9909 continue\n',
               ' 9909 continue\n      call xg_log(1,0d0,0d0,probne,0,0d0,0d0)\n')
    t = t[:a] + s + t[b:]
    # xc_log is a procedure of module angular_test; the gate loggers are
    # external, called from mc_counterterms and compute_MC_subt_term.
    t = change(t, '      function boost(a,dy) result(b)',
               XC_LOG + '\n      function boost(a,dy) result(b)')
    return t.rstrip('\n') + '\n' + XG_LOG


def patch_mc(t):
    if 'xg_dz' in t:
        raise SystemExit('already instrumented')
    a, b = section(t, '      subroutine get_dead_zone(', 'end subroutine get_dead_zone')
    s = t[a:b]
    s = change(s, '      logical lzone\n',
               '      logical lzone\n      double precision xg_v(6)\n      integer xg_why\n'
               '      common/xg_dz/xg_v,xg_why\n')
    s = change(s, '      PY6PTweight=1d0\n',
               '      PY6PTweight=1d0\n      xg_why=-1\n      xg_v=-1d0\n      xg_v(5)=qMC\n')
    s = change(s, '      if(z.lt.0d0.or.xi.lt.0d0) then\n         lzone=.false.\n',
               '      if(z.lt.0d0.or.xi.lt.0d0) then\n         xg_why=1\n         lzone=.false.\n')
    s = change(s, '      max_scale=shower_scale_nbody_max(fksfather,ipartner)\n',
               '      max_scale=shower_scale_nbody_max(fksfather,ipartner)\n      xg_v(1)=max_scale\n')
    s = change(s, 'qed_conversion,Pythia8MMaxGamma)) then\n               lzone=.false.\n',
               'qed_conversion,Pythia8MMaxGamma)) then\n               xg_why=2\n'
               '               lzone=.false.\n')
    s = change(s, '            max_scale=min(max_scale,mdip/2,mdip_g/2)\n',
               '            max_scale=min(max_scale,mdip/2,mdip_g/2)\n'
               '            xg_v(2)=mdip/2\n            xg_v(3)=mdip_g/2\n')
    s = change(s, '      if (qMC.gt.max_scale) lzone=.false.\n',
               '      xg_v(4)=max_scale\n      xg_v(6)=e0sq\n      if (.not.lzone) xg_why=4\n'
               '      if (qMC.gt.max_scale) lzone=.false.\n      if (lzone) xg_why=0\n'
               '      if (.not.lzone.and.xg_why.ne.4) xg_why=3\n')
    t = t[:a] + s + t[b:]
    a, b = section(t, '      subroutine compute_MCsubtraction_kl(', 'end subroutine compute_MCsubtraction_kl')
    s = t[a:b]
    s = change(s, '               amp_split_xmcxsec(:,2)=amp_split_xmcxsec(:,1)\n               cycle\n',
               '               amp_split_xmcxsec(:,2)=amp_split_xmcxsec(:,1)\n'
               '               call xg_store(2,i_connect(2),lzone(2),z(2),\n'
               '     $              connection_damping(2),fksfather)\n               cycle\n')
    s = change(s, '     $        lzone(iconnect),z(iconnect),amp_split_xmcxsec(:,iconnect))\n',
               '     $        lzone(iconnect),z(iconnect),amp_split_xmcxsec(:,iconnect))\n'
               '         call xg_store(iconnect,i_connect(iconnect),lzone(iconnect),\n'
               '     $        z(iconnect),connection_damping(iconnect),fksfather)\n')
    return t[:a] + s + t[b:]


def main():
    sub = Path(sys.argv[1]).resolve()
    for name, fn in [('fks_singular.f', patch_fks), ('montecarlocounter.f', patch_mc)]:
        src = sub/name
        if src.is_symlink():
            raise SystemExit(f'{src} is a link: instrument only a private copy')
        new = fn(src.read_text())
        long = [l for l in new.splitlines() if 'xg_' in l and len(l) > 72]
        if long:
            raise SystemExit(f'fixed-form line too long: {long[0]}')
        src.write_text(new)
        print('instrumented', src)


if __name__ == '__main__':
    main()
