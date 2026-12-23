#!/usr/bin/env python3
"""Private paired-Sudakov instrumentation of a COPY of an MG7 mode-3 export.

Usage:  python3 patch_probe.py <export_dir>

Use a fresh private export. Save the four originals as *.orig_probe.
Refuse a linked source file or an unexpected change to an existing probe.

What the instrumented code does, at every phase-space point of mode 3:
  * the production two-list mode-3 machinery runs unchanged (all its checks,
    compete/combine_first sum rules included);
  * on the SAME Born, SAME Poisson sites and SAME real/MC evaluations, the
    hazards k = K/g of three variants are rebuilt with an independent copy of
    the production code path:  v1 = (ordering 0, ISR pt0 0),
    v2 = (ordering 1, pt0 0), v3 = (ordering 1, ISR pt0 2 GeV).
    The variant equal to the run-card setting must reproduce the production
    arrays bit for bit (error stop otherwise);
  * all event weights are then replaced by the Born alone on the S carrier
    (unwgt(ib,is) = B_ib = Z_X b_ib > 0, everything else 0), so accepted
    events sample the positive Born weight (subject to the MINT bound);
  * the S-scale clamps of mode 3 (fks_singular.f after
    update_shower_scale_Sevents, and the SCALUP / scalup_a override in
    write_event.f) are bypassed: the LHE carries the ordinary S scales of
    the surviving Born carrier. The full NLO sector mixture can differ;
  * when an (S) event is written, the full two-list mark content of the
    picked Born row (all variants), Fortran survival_above on a fixed t grid,
    the Campbell exponent and the Born momenta are appended to a side file
    drprobe_<pid>.dat in the job directory, keyed by a 'DRP <id>' tag on the
    #aMCatNLO line.
"""
import sys
from pathlib import Path

TGRID = [0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12,
         15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 4000, 6500]


def fgrid():
    vals = ['%.2fd0' % t for t in TGRID]
    lines, cur = [], '     $     ['
    for i, v in enumerate(vals):
        piece = v + (',' if i < len(vals) - 1 else ']')
        if len(cur) + len(piece) > 100:
            lines.append(cur)
            cur = '     $     '
        cur += piece
    lines.append(cur)
    return '\n'.join(lines)


MODULE_DECL = """      type(proposal),allocatable :: law(:)
! ---- PAIRED-SUDAKOV PROBE (private instrumentation, not production) ----
      integer,parameter :: probe_nv=3, probe_nt=%d
      integer,parameter :: probe_ord(probe_nv)=[0,1,1]
      double precision,parameter :: probe_pt0(probe_nv)=[0d0,0d0,2d0]
      double precision,parameter :: probe_t(probe_nt)=
%s
      double precision,allocatable :: probe_k(:,:,:,:),probe_q(:,:,:,:)
      double precision,allocatable :: probe_q0(:),probe_b(:),probe_empty(:,:)
      double precision,allocatable :: probe_g(:,:)
      integer,allocatable :: probe_na(:),probe_sec(:,:),probe_row(:,:),probe_leg(:)
      integer :: probe_ny=0,probe_ends(0:2)=0,probe_count=0,probe_unit=-1,probe_naux=0
      integer :: probe_is=0,probe_match=0
      logical :: probe_opened=.false.
      integer(8) :: probe_hash=0
      double precision :: probe_hard=0d0,probe_p(0:3,32)=0d0
      integer :: probe_np=0
      public probe_write""" % (len(TGRID), fgrid())

PROBE_WRITE = """
! ---- PAIRED-SUDAKOV PROBE writer ------------------------------------
! Called for the written S event. tag returns ' DRP <hash>-<pid>-<n>'.
      subroutine probe_write(ib,tag)
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      integer,intent(in) :: ib
      character*(*),intent(inout) :: tag
      character*1024 cwd
      integer v,l,p,a,lo,hi,it,ipid,ios,i
      double precision sv(probe_nt),ex(probe_nt)
      if (.not.allocated(probe_k)) error stop 'PROBE: no stored lists'
      if (ib.lt.1.or.ib.gt.size(probe_na)) error stop 'PROBE: invalid picked row'
      ipid=getpid()
      if (.not.probe_opened) then
         probe_opened=.true.
         call getcwd(cwd)
         probe_hash=1469598103_8
         do i=1,len_trim(cwd)
            probe_hash=ieor(probe_hash,int(ichar(cwd(i:i)),8))
            probe_hash=mod(probe_hash*16777619_8,4294967291_8)
         enddo
         open(newunit=probe_unit,file='drprobe_'//itoa(ipid)//'.dat',
     $        status='replace',action='write',iostat=ios)
         if (ios.ne.0) error stop 'PROBE: cannot open side file'
         write(probe_unit,'(a,1x,i0,1x,i0,1x,a)') 'DIR',probe_hash,ipid,trim(cwd)
         write(probe_unit,'(a,1x,i0,1x,i0,1x,es12.5,1x,i0,1x,i0,1x,l1,1x,l1,1x,i0)')
     $        'CFG',deltar_ordering,deltar_kernel,deltar_pt0,deltar_screen,
     $        nincoming,deltar_running,deltar_pdf,probe_nt
         write(probe_unit,'(a,999(1x,es12.5))') 'TGRID',probe_t
      endif
      probe_count=probe_count+1
      write(tag,'(a,i0,a,i0,a,i0)') ' DRP ',probe_hash,'-',ipid,'-',probe_count
      write(probe_unit,'(a,1x,i0,a,i0,a,i0,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,4(1x,es23.15e3))')
     $     'EV',probe_hash,'-',ipid,'-',probe_count,ib,size(probe_na),probe_na(ib),
     $     probe_ny,probe_ends(1),probe_naux,probe_q0(ib),probe_b(ib),probe_hard,probe_empty(1,ib)
      write(probe_unit,'(a,1x,es23.15e3)') 'EM2',probe_empty(2,ib)
      write(probe_unit,'(a,999(1x,es23.15e3))') 'PB',probe_p(0:3,1:probe_np)
      do a=1,probe_na(ib)
         write(probe_unit,'(a,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0)') 'MAP',a,probe_sec(a,ib),
     $        probe_row(a,ib),fks_i_d(probe_sec(a,ib)),fks_j_d(probe_sec(a,ib))
      enddo
      do v=1,probe_nv
         do l=1,2
            lo=probe_ends(l-1)+1
            hi=probe_ends(l)
            do it=1,probe_nt
               sv(it)=survival_above(probe_t(it),probe_q(v,1:probe_na(ib),lo:hi,ib),
     $              probe_k(v,1:probe_na(ib),lo:hi,ib),deltar_screen)
               ex(it)=sum(probe_k(v,1:probe_na(ib),lo:hi,ib),
     $              mask=probe_q(v,1:probe_na(ib),lo:hi,ib).gt.probe_t(it))
            enddo
            write(probe_unit,'(a,1x,i0,1x,i0,999(1x,es23.15e3))') 'SV',v,l,sv
            write(probe_unit,'(a,1x,i0,1x,i0,999(1x,es23.15e3))') 'EX',v,l,ex
            do p=lo,hi
               do a=1,probe_na(ib)
                  if (probe_k(v,a,p,ib).eq.0d0) cycle
                  write(probe_unit,'(a,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,3(1x,es23.15e3))')
     $                 'MK',v,l,p,probe_leg(p),a,probe_q(v,a,p,ib),probe_k(v,a,p,ib),
     $                 probe_g(v,p)
               enddo
            enddo
         enddo
      enddo
      write(probe_unit,'(a)') 'END'
      flush(probe_unit)
      contains
         function itoa(n) result(s)
         integer,intent(in) :: n
         character(len=:),allocatable :: s
         character(len=24) :: b
         write(b,'(i0)') n
         s=trim(b)
         end function
      end subroutine
"""

EXTERNAL = """
! PAIRED-SUDAKOV PROBE: plain external entry for write_event.f
      subroutine deltar_probe_emit(ib,tag)
      use deltar_local, only: probe_write
      implicit none
      integer ib
      character*(*) tag
      call probe_write(ib,tag)
      end
"""

DECL_LOCAL = """      double precision,external :: alphas
! PROBE locals
      integer v
      double precision gv,gd
      type(proposal) :: plaw
      double precision,allocatable :: qv(:,:,:),ratv(:,:,:)"""

ALLOC = """      allocate(leader(fks_configs,nfold),q(fks_configs,nfold),ratio(fks_configs,nfold))
! PROBE: per-variant resolution and coupling ratio of each (sector, fold)
      allocate(qv(probe_nv,fks_configs,nfold),ratv(probe_nv,fks_configs,nfold))
      qv=0d0
      ratv=1d0
      if (allocated(probe_k)) deallocate(probe_k,probe_q,probe_q0,probe_b,probe_empty,
     $     probe_na,probe_sec,probe_row,probe_leg,probe_g)
      allocate(probe_k(probe_nv,max(1,sum(iproc_save(1:fks_integrated))),max(1,ny),maxproc_found),
     $     probe_q(probe_nv,max(1,sum(iproc_save(1:fks_integrated))),max(1,ny),maxproc_found),
     $     probe_q0(maxproc_found),probe_b(maxproc_found),probe_empty(2,maxproc_found),
     $     probe_na(maxproc_found),probe_sec(max(1,sum(iproc_save(1:fks_integrated))),maxproc_found),
     $     probe_row(max(1,sum(iproc_save(1:fks_integrated))),maxproc_found),probe_leg(max(1,ny)),
     $     probe_g(probe_nv,max(1,ny)))
      probe_k=0d0
      probe_q=0d0
      probe_q0=0d0
      probe_b=0d0
      probe_empty=-1d0
      probe_na=0
      probe_sec=0
      probe_row=0
      probe_leg=0
      probe_g=0d0
      probe_ny=ny
      probe_naux=naux
      probe_hard=hard
      probe_is=0
      probe_np=0
      probe_hook=>probe_write"""

LEADER_OLD = """                  ratio(s,f)=alphas(max(2d0,hypot(local_q,pt0)))/alpha
               endif"""
LEADER_NEW = """                  ratio(s,f)=alphas(max(2d0,hypot(local_q,pt0)))/alpha
               endif
! PROBE: same computation for each variant (ordering, ISR pt0)
               do v=1,probe_nv
                  qv(v,s,f)=resolution(momenta(:,:,i),fks_i_d(s),fks_j_d(s),probe_ord(v))
                  if (deltar_running.and.qv(v,s,f).gt.deltar_qcut) then
                     alpha=g_strong(i)**2/(4d0*pi)
                     if (alpha.le.0d0) error stop 'DeltaR: invalid coupling'
                     pt0=merge(probe_pt0(v),0d0,fks_j_d(s).le.nincoming)
                     ratv(v,s,f)=alphas(max(2d0,hypot(qv(v,s,f),pt0)))/alpha
                  endif
               enddo"""

VARIANTS = """! PROBE: rebuild the hazards of every variant on the SAME Y sites.
         probe_ends=ends
         probe_na(ib)=na
         probe_sec(1:na,ib)=sec
         probe_row(1:na,ib)=row
         probe_q0(ib)=q0
         probe_b(ib)=born(ib)
         probe_empty(:,ib)=empty
         if (is.ne.0.and.probe_is.eq.0) then
            probe_is=is
            probe_np=min(32,nexternal)
            probe_p(0:3,1:probe_np)=momenta(0:3,1:probe_np,is)
         endif
         do v=1,probe_nv
            do p=1,ny
               f=p+naux
               probe_leg(p)=local_emitter(f)
               do a=1,na
                  s=sec(a)
                  j=row(a)
                  r(a)=rw(j,s,f)
                  m(a)=mc(j,s,f)
                  res(a)=qv(v,s,f)
                  fac(a)=ratv(v,s,f)
                  if (r(a).le.0d0.or.res(a).le.q0.or.born(ib).le.0d0) cycle
                  i=leader(s,f)
                  if (deltar_running.and.deltar_pdf.and.fks_j_d(s).le.nincoming) then
                     fac(a)=fac(a)*evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)
                  endif
               enddo
               flat=0d0
               if (deposit.gt.0d0) flat=born(ib)*volume(f)/deposit
               k=0d0
               do leg=1,nexternal-1
                  if (local_emitter(f).ne.leg) cycle
                  lo=edge(leg-1)+1
                  hi=edge(leg)
                  if (hi.lt.lo) cycle
                  pt0=merge(probe_pt0(v),0d0,leg.le.nincoming)
                  plaw=law(leg)
                  plaw%evolution_order=probe_ord(v).eq.1
                  gv=plaw%density(sites(:,f))
                  gd=law(leg)%density(sites(:,f))
                  if (gv.gt.0d0.and.gv.ne.gd)
     $                 error stop 'PROBE: variant proposal differs from the drawn one on its support'
                  probe_g(v,p)=gv
                  call split_real(flat,r(lo:hi),m(lo:hi),res(lo:hi),q0,
     $                 hard,deltar_ratio,fac(lo:hi),gv,
     $                 k(lo:hi),y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard,
     $                 deltar_screen,pt0,deltar_project,shortfall)
               enddo
               probe_k(v,1:na,p,ib)=k
               probe_q(v,1:na,p,ib)=res
            enddo
            if (probe_ord(v).eq.deltar_ordering.and.probe_pt0(v).eq.deltar_pt0) then
               if (ny.gt.0) then
                  if (any(probe_k(v,1:na,1:ny,ib).ne.hazard).or.any(probe_q(v,1:na,1:ny,ib).ne.t))
     $                 error stop 'PROBE: production hazard not reproduced'
               endif
               probe_match=probe_match+1
            endif
         enddo
         deallocate(sec,row,r,m,res,fac,k,y,fin,radiative,hazard,strength,t,h)"""

OVERRIDE = """! PROBE: keep the Born alone on the S carrier (accepted Born proposals).
      do i=1,icontr
         unwgt(1:niproc(i),i)=0d0
      enddo
      if (is.ne.0) then
         do ib=1,nr
            if (born(ib).gt.0d0) unwgt(ib,is)=born(ib)
         enddo
      endif
      do i=1,icontr
         wgts(1,i)=sum(unwgt(1:niproc(i),i))
      enddo"""


def once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit('anchor %r found %d times in %s' % (old[:60], n, what))
    return text.replace(old, new)


def patch_local(text):
    if "probe_hook=>probe_write" in text:
        raise SystemExit("already instrumented local source")
    w = 'deltar_local.f'
    text = once(text, '      type(proposal),allocatable :: law(:)', MODULE_DECL, w)
    after = '\n! Shared folding (deltar_shared > 0)'
    text = once(text, '      double precision,external :: alphas' + after, DECL_LOCAL + after, w)
    text = once(text, '      allocate(leader(fks_configs,nfold),q(fks_configs,nfold),ratio(fks_configs,nfold))',
                ALLOC, w)
    if "mg7_deltar_alpha_v1" in text:
        # The variants reproduce the historical hard-input control.
        # Insert them after the complete switch, including its outer guard.
        leader = "                  endif\n               endif\n            endif\n            rw(1:niproc(i),s,f)="
        replacement = leader.replace("               endif\n            endif",
                                     "               endif" + LEADER_NEW[len(LEADER_OLD):] + "\n            endif")
        text = once(text, leader, replacement, w)
    else:
        text = once(text, LEADER_OLD, LEADER_NEW, w)
    text = once(text, '         deallocate(sec,row,r,m,res,fac,k,y,fin,radiative,hazard,strength,t,h)',
                VARIANTS, w)
    # Check the signed NLO weight first. Only the subsequent projection
    # replaces it for the dedicated Born-only unweighting pass.
    stop = "error stop 'DeltaR: lost signed weight'"
    text = once(text, stop, stop + '\n' + OVERRIDE.rstrip(), w)
    # writer inside the module, external entry after it
    text = once(text, '      end module', PROBE_WRITE + '      end module', w)
    return text


def patch_fks(text):
    old = """         call update_shower_scale_Sevents(ifold_picked)
         if (allocated(deltar_ceiling).and..not.allocated(deltar_keep)) then"""
    new = """         call update_shower_scale_Sevents(ifold_picked)
! PAIRED-SUDAKOV PROBE: keep the native reference S scales (no mode-3 clamp)
         if (.false.) then"""
    return once(text, old, new, 'fks_singular.f')


def patch_write(text):
    w = 'write_event.f'
    old = """      if (allocated(first_scale)) then
         SCALUP=first_scale(icontr_picked)"""
    new = """! PAIRED-SUDAKOV PROBE: no mode-3 continuation override of the S scales
      if (.false.) then
         SCALUP=first_scale(icontr_picked)"""
    text = once(text, old, new, w)
    text = once(text, """     $     first_scale,first_type=>first_kind""",
                """     $     probe_hook,first_scale,first_type=>first_kind""", w)
    old = """      if (allocated(first_scale)) then
         first_kind=0"""
    new = """! PAIRED-SUDAKOV PROBE: tag the event and dump the paired lists
      if (allocated(first_scale)) then
         if (iSorH_lhe.ne.1) error stop 'PROBE: non-S event written'
         if (.not.associated(probe_hook)) error stop 'PROBE: hook not set'
         call probe_hook(iproc_picked,buff(len_trim(buff)+1:))
      endif
      if (.false.) then
         first_kind=0"""
    return once(text, old, new, w)


def patch_lines(text):
    if "subroutine probe_iface" in text:
        raise SystemExit("already instrumented weight_lines")
    old = """         integer :: first_aux=0"""
    new = """         integer :: first_aux=0
! PAIRED-SUDAKOV PROBE hook, set by deltar_local (null in test programs)
         abstract interface
            subroutine probe_iface(ib,tag)
            integer,intent(in) :: ib
            character*(*),intent(inout) :: tag
            end subroutine
         end interface
         procedure(probe_iface),pointer :: probe_hook=>null()"""
    return once(text, old, new, 'weight_lines.f')


def main():
    d = Path(sys.argv[1]) / 'SubProcesses'
    if not (d.parent / 'bin' / 'aMCatNLO').is_file() or d.is_symlink():
        raise SystemExit('expected a private NLO export')
    edits = []
    for name, fn in [('weight_lines.f', patch_lines), ('deltar_local.f', patch_local),
                     ('fks_singular.f', patch_fks), ('write_event.f', patch_write)]:
        f = d / name
        orig = d / (name + '.orig_probe')
        if f.is_symlink() or orig.is_symlink() or f.stat().st_nlink != 1:
            raise SystemExit('refusing linked source or backup in %s' % d)
        before = orig.read_text() if orig.exists() else f.read_text()
        after = fn(before)
        if f.read_text() not in (before, after):
            raise SystemExit('unrecognized local edits in %s' % f)
        edits.append((f, orig, before, after))
    for f, orig, before, after in edits:
        if not orig.exists():
            orig.write_text(before)
        f.write_text(after)
        print('patched', f)


if __name__ == '__main__':
    main()
