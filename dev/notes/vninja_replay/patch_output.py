#!/usr/bin/env python3
"""Make a copy of an NLO output of --me_exporter=mg7 record its loop integrals (vt_record.h).

patch_output.py <output>/backend/common: changes LoopVirtual.cc and LoopUmami.h there and copies vt_record.h next to
them. Then rebuild the libraries *_V_* (make in SubProcesses/PMM_*_V) and put Ninja first in MLReductionLib.
"""
import os
import shutil
import sys

common = sys.argv[1]


def patch(name, changes):
    path = os.path.join(common, name)
    text = open(path).read()
    if 'vt_record.h' in text:
        sys.exit('%s is already patched' % path)
    for old, new in changes:
        if text.count(old) != 1:
            sys.exit('%s: %d times %r' % (path, text.count(old), old))
        text = text.replace(old, new)
    open(path, 'w').write(text)


patch('LoopVirtual.cc', [
    ('#include "LoopVirtual.h"\n', '#include "LoopVirtual.h"\n#include "vt_record.h"\n'),
    ('          if( status == 2 ) fpe = true; // NINJA_UNSTABLE_KINEMATICS\n',
     '          if( status == 2 ) fpe = true; // NINJA_UNSTABLE_KINEMATICS\n'
     '          vt::call( n, rank, s, ctmode, status, mur2, m_coefs.data(), ncoef( rank ), smat, &pn[0][0], m2l, tot, totr );\n'),
    ('        for( int lib = 0;; )\n        {\n',
     '        for( int lib = 0;; )\n        {\n          if( lib == 0 && !m_rescue ) vt::begin();\n'),
    ('          if( fpe ) std::fill( acc.begin(), acc.end(), 1.0 );\n          bool unstable = false;',
     '          if( fpe ) std::fill( acc.begin(), acc.end(), 1.0 );\n'
     '          if( lib == 0 && !m_rescue &&\n'
     '              vt::end( out, ev.row, ev.hel, nc, double( P.broken_sym[ev.row] ) / double( P.iden ) * ( ev.hel != -1 ? double( P.helavgfactor ) : 1. ),\n'
     '                       *std::max_element( acc.begin(), acc.end() ), ev.counterterms, m_res ) && m_quad )\n'
     '          {\n'
     '            if( m_collier ) collierEnd();\n'
     '            out.evaluations.assign( m_res[0].begin(), m_res[0].end() );\n'
     '            out.evaluations.insert( out.evaluations.end(), m_res[1].begin(), m_res[1].end() );\n'
     '            out.goodamp = goodamp;\n'
     '            return false;\n'
     '          }\n'
     '          bool unstable = false;'),
])
patch('LoopUmami.h', [
    ('#include "LoopKernelPage.h"\n', '#include "LoopKernelPage.h"\n#include "vt_record.h"\n'),
    ('            virt.call( events[l], kernel, rescue, m_answers[l] );\n          }\n',
     '            virt.call( events[l], kernel, rescue, m_answers[l] );\n          }\n'
     '        vt::flush( m_answers.data() );\n'),
])
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vt_record.h'), common)
print('patched', common)
