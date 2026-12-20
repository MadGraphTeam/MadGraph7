#!/usr/bin/env python3
"""Build an importance sample for a signed, paired shape comparison.

The LHE in this private export is a proposal, not a sample for physics.
Always use the associated angular.weights coefficients.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from insertion import instrument
from joint_scan.generate import change


def edit(sub, name, f):
    src = sub/name
    if src.is_symlink() or not src.resolve().is_relative_to(sub.resolve()):
        raise ValueError('expected a private generator source')
    updated = f(src.read_text())
    tmp = src.with_suffix('.joindata')
    with tmp.open('x') as stream:
        stream.write(updated)
    tmp.replace(src)


def contribution(code):
    # No coefficient is applied until the PDF and scale terms are known.
    # angular_owner_weight therefore always sees the native coefficients.
    code = change(code, '      ratio=1d0\n      sq=0d0',
                   '      ratio=1d0\n      x=0d0\n      rad=0d0\n      sq=0d0')
    start = code.index('      if (shadow) then')
    stop = code.index('\n      end subroutine', start)
    code = change(code, code[start:stop], '''      if (shadow.or.freeze) error stop 'bad paired build'
      call paired_map(first,x,(1d0-exp(-rad))
     $    *(1d0-max(0d0,min(1d0,ratio))),f)''')
    mark = '      evtsgn=sign(1d0,unwgt(iproc_picked,icontr_picked))'
    code = change(code, mark, mark + '\n      call paired_output(iproc_picked,icontr_picked)')
    # This object is also linked by the soft/collinear test executable.
    return (HERE/'paired.f').read_text() + '\n' + code


def driver(code):
    mark = '      use deltar_mint, only: deltar_apply'
    code = change(code, mark, mark+'''
      use angular_joint, only: nmodel,begin_scan,set_view,save_view,
     $     finish_scan,clear_tags''')
    mark = '      if (ifl.eq.0) then\n         point%sequence=0'
    code = change(code, mark, mark+'\n         call clear_tags()')
    code = change(code, '      integer     fold,ifold_counter',
                  '      integer     fold,ifold_counter,iview')
    # A view includes the complete grouping decision. Opening it in the
    # ordinary branch alone would leave the loop spanning the end of an IF.
    mark = '         if (local_enabled) then\n            call local_combine(history_flavours)'
    if mark not in code:
        # Archived exports preceding the local emission method.
        mark = '         call sum_identical_contributions\n         if (MCGroupHistoryRows'
    code = change(code, mark, '''         if (imode.ge.1) call begin_scan()
         do iview=1,merge(nmodel,1,imode.ge.1)
         if (imode.ge.1) call set_view(iview)
''' + mark)
    mark = '         call fill_mint_function_NLOPS(f,n1body_wgt)\n         if(nonfinite_contribution)goto 900'
    code = change(code, mark, '''         if (iview.eq.1) then
''' + mark + '''
         endif
         if (imode.ge.1) call save_view(iview)
         enddo
         if (imode.ge.1) call finish_scan(f(1))''')
    return code


def transfer(code):
    mark = '      use mint_module, only: imode,ndim,ifold,envelope_padding'
    code = change(code, mark, mark+'''
      use angular_joint, only: fixed_owner,cached_rc,cached_pt,cached_max
      use FKSParams, only: MCSFoldCopies,MCVirtualInS''')
    mark = '      deltar_scale_owner=0'
    code = change(code, mark, '''      if (.not.MCVirtualInS.or.MCSFoldCopies.ne.1.or.
     $    deltar_mode.ne.1.or.deltar_trials.ne.1.or.
     $    deltar_cap.ne.0d0.or.born_spreading)
     $     error stop 'unsupported angular proposal setting'
''' + mark)
    mark = '      call pick_S_scale_owner(product(ifold(:ndim)),src,fold,.true.)'
    code = change(code, mark, '''      if (fixed_owner(1).gt.0) then
         src=fixed_owner(1)
         fold=fixed_owner(2)
      else
''' + mark + '''
      endif''')
    start = code.index('         do k=1,deltar_trials\n            seeds(k)=')
    stop = code.index('\n         if (rc.eq.2)', start)
    block = code[start:stop]
    code = change(code, block, '''         if (cached_rc(js).lt.0) then
''' + block + '''
            cached_rc(js)=rc
            if (rc.eq.0) then
               cached_pt(js)=pt(1)
               cached_max(js)=forced_pt_max
            endif
         else
            rc=cached_rc(js)
            if (rc.eq.0) then
               pt(1)=cached_pt(js)
               forced_pt_max=cached_max(js)
            endif
         endif''')
    return code


def fixed_angle(source, level):
    """Change the fifth view to a positive control only in the coupling study."""
    if level not in range(9):
        raise ValueError('unexpected level')
    alpha = .118*2.**(-level)
    source = change(source, '''      alpha=.118d0/(1d0+.118d0*23d0/(6d0*acos(-1d0))
     $    *log(sq/91.1876d0))''', f'      alpha={alpha:.16f}d0')
    # Pass the angular deficit before multiplication by the radiator.
    for who in ('subroutine tag_mc', 'call tag_mc', 'subroutine paired_map'):
        source = change(source, who+'(first,x,r,check)', who+'(first,x,r,check,loss)')
    for decl in ('double precision,intent(in) :: x,r,check', 'double precision x,r,check'):
        source = change(source, decl, decl+',loss')
    source = change(source, '     $    *(1d0-max(0d0,min(1d0,ratio))),f)',
                    '''     $    *(1d0-max(0d0,min(1d0,ratio))),f,
     $    1d0-max(0d0,min(1d0,ratio)))''')
    mark = '      w(2:)=1d0-r*x**2/(x**2+cuts**2)'
    return change(source, mark, mark+'''
! Deliberately first order. Same x and c as view 3, omit only the radiator.
      if (x.gt.0d0.and.x.lt.1d0)
     $    w(nmodel)=1d0-loss*x**2/(x**2+cuts(3)**2)''')


def paired_export(sub, *, level=None):
    # Only on a fresh copy from pilot.py.
    instrument(sub, cutoff=.05, freeze=False)
    edit(sub, 'fks_singular.f', contribution)
    if level is not None:
        edit(sub, 'fks_singular.f', lambda text: fixed_angle(text, level))
    edit(sub, 'driver_mintMC.f', driver)
    edit(sub, 'deltar_mint.f', transfer)
    edit(sub, 'makefile_fks_dir', lambda text: text + '\ndeltar_mint.o: fks_singular.o\n')
