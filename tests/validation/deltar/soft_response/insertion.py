#!/usr/bin/env python3
"""Private, scalar equal-mass test. Apply only in steps 1 and 2."""
from pathlib import Path
import sys
import argparse
import re
import os

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from joint_scan.generate import change
import replay_observer


def instrument(sub, cutoff=.05, shadow=False, freeze=True):
    if cutoff not in (0., .025, .05, .1, .2):
        raise ValueError('unexpected test profile')
    src = sub/'fks_singular.f'
    if src.is_symlink() or not src.resolve().is_relative_to(sub.resolve()):
        raise ValueError('expected a private generator source')
    m = (HERE/'angular.f').read_text()
    for key, value in [('ANGULAR_SHADOW', shadow), ('ANGULAR_FREEZE', freeze)]:
        m = change(m, key, '.true.' if value else '.false.')
    m = change(m, 'ANGULAR_CUT', str(cutoff)+'d0')
    code = src.read_text()
    hook = '      subroutine compute_MC_subt_term(p,p_cms,probne)'
    code = change(code, hook, hook + '''
      use angular_test, only: angular_apply
      use weight_lines, only: angular_count => icontr''')
    code = change(code, '      integer iconnect,n_connect\n      double precision p(0:3,nexternal),probne,',
                  '      integer iconnect,n_connect,angular_first\n      double precision p(0:3,nexternal),probne,')
    begin = '      do iconnect=1,n_connect\n         if (all(amp_split_xmcxsec(:,iconnect).eq.0d0)) cycle'
    guard = ''
    # Only passive replay supports the two exports that predate S copies.
    if not shadow or 'MCSFoldCopies' in (sub/'FKSParams.f90').read_text():
        code = change(code, hook, hook+'\n      use FKSParams, only: MCSFoldCopies')
        guard = ("      if (MCSFoldCopies.ne.1)\n"
                 "     $    error stop 'angular pilot requires MCSFoldCopies=1'\n")
    code = change(code, begin, guard+'      angular_first=angular_count\n'+begin)
    end = '            call add_wgt(13,orders,-wgt1,0d0,0d0)\n         enddo\n      enddo'
    code = change(code, end, end + '\n      call angular_apply(angular_first,p,p_born,i_fks,j_fks)')
    for proc, n in [('pick_S_scale_owner', 3), ('pick_unweight_contr', 1)]:
        first = code.index('      subroutine '+proc+'(')
        last = code.index('\n      end\n', first)
        part = code[first:last]
        if part.count('wgts(1,ict)') != n:
            raise ValueError('unexpected scale or resonance owner code')
        head, body = part.split('\n', 1)
        code = change(code, part, head + '\n      use angular_test, only: angular_owner_weight\n'
                      + body.replace('wgts(1,ict)', 'angular_owner_weight(ict)'))
    tmp = src.with_suffix('.angular')
    with tmp.open('x') as out:
        out.write(m + '\n' + code)
    tmp.replace(src)


if __name__ == '__main__':
    replay_observer.instrument = lambda sub: instrument(sub, shadow=True)
    replay_observer.main()
