"""FP64 FKS pair currents of the NLO real-emission libraries (FPTYPE=v).

A current of two massless external partons with a massless output carries the collinear singularity of the real
matrix element. The HELAS call writer wraps it in MADMATRIX_PAIR_FP64 (src/NLORealPairFP64.h), whose FP64 branch
calls the FP64 copies of the HELAS routines written here, retyped from the generated src/HelAmps_<model>.h so
that phase conventions match the FP32 routines of the rest of the amplitude.
"""

import os
import re

SUPPORT_HEADER = 'NLORealPairFP64.h'
ROUTINES_HEADER = 'NLORealPairRoutines.h'
EXTERNALS = ('ixxxxx', 'oxxxxx', 'vxxxxx')
CURRENT = re.compile(r'^[A-Z]+\d+(P0)?_[123]$')

_EXTERNAL_CALL = re.compile(
    r'^(?P<routine>\w+)(<[^>]*>)?\( momenta, (?P<mass>[^,]+), hel_sv\[(?P<hel>\d+)\], (?P<nsf>[+-]?\d+), '
    r'(?P<flavour>cFlavors\[iflavor\]\[\d+\]), aloha_obj\[(?P<wf>\d+)\], (?P<leg>\d+) \);'
    r'( MADMATRIX_FLV_LANES\([^;]*\);)?$')
_CURRENT_CALL = re.compile(
    r'^(?P<routine>\w+)<W_ACCESS, (?P<access>C[DI]_ACCESS)>\( aloha_obj\[(?P<a>\d+)\], aloha_obj\[(?P<b>\d+)\], '
    r'(?P<coup>[^,]+), (?P<rest>[^;]*), aloha_obj\[(?P<out>\d+)\] \);$')

_TYPE_MAP = [
    (r'\bcx(type_amp_sv|type_sv|type_amp_v|type_v)\b', 'cxv'),
    (r'\bcxtype(_amp)?\b', 'cxd'),
    (r'\bfptype_(amp_sv|sv|denom_sv|momenta_sv|amp_v|v)\b', 'dv'),
    (r'\bfptype(_amp|_denom|_momenta)?\b', 'double'),
    (r'\bbool_(sv|v)\b', 'bv'),
    (r'\bALOHAOBJ\b', 'A64'),
    (r'\bfpamp_of_mom\b', 'id64'),
    (r'cxzero_sv<[a-z]+>\(\)', 'cxv()'),
    (r'\bcxzero_sv\(\)', 'cxv()'),
    (r'W_ACCESS::kernelAccess(Const)?\( *([^)]*) *\)', r'\2'),
    (r'C_ACCESS::kernelAccessConst\( *allCOUP *\)', 'allCOUP'),
    (r'const double allCOUP\[\]', 'const cxv allCOUP'),
    (r'\bmgDebug\([^;]*;', ''),
]
_DENOM = re.compile(r'madmatrix::denom_(?:timelike|sum2)\( Ccoeff, COUP, dP\d, (?:[^,]*, [^,]*, )?(dM\d), (dW\d)[^;]*\);')
_INPUTS = re.compile(r'\(\s*const ALOHAOBJ\s*& (\w+),\s*const ALOHAOBJ\s*& (\w+),')


def gated_call(fp32_call, mothers, legs, fd_project):
    """MADMATRIX_PAIR_FP64( a, b, <FP64 current> ) <fp32_call>, or None if the calls have an unexpected form.
    mothers: the FP32 calls of the two external mother wavefunctions; legs: their external leg numbers."""
    current = _CURRENT_CALL.match(fp32_call.strip())
    externals = [_EXTERNAL_CALL.match(call.strip()) for call in mothers]
    if not current or not all(externals) or any(e.group('routine') not in EXTERNALS for e in externals):
        return None
    by_wf = {e.group('wf'): e for e in externals}
    if set(by_wf) != {current.group('a'), current.group('b')}:
        return None
    statements = ['jij64::A64 jOut;']
    inputs = []
    for wf in (current.group('a'), current.group('b')):
        e = by_wf[wf]
        leg = e.group('leg')
        statements.append('if( !pair_externals.ready[%s] ) { jij64::%s64<M_ACCESS>( momenta, %s, jij64::widen( hel_sv[%s] ), '
                          '%s, %s, pair_externals.fill( %s ), %s ); MADMATRIX_FLV_LANES( pair_externals.wf[%s], %s ); }' % (
                              leg, e.group('routine'), e.group('mass'), e.group('hel'), e.group('nsf'),
                              e.group('flavour'), leg, leg, leg, leg))
        inputs.append('pair_externals.wf[%s]' % leg)
    statements.append('jij64::%s64( %s, %s, jij64::widen( %s::kernelAccessConst( %s ) ), %s, jOut );' % (
        current.group('routine'), inputs[0], inputs[1], current.group('access'), current.group('coup'),
        current.group('rest')))
    if fd_project:
        statements.append('jij64::fd_project( jOut );')
    out = current.group('out')
    statements.append('jij64::to_fp32( jOut, aloha_obj[%s], W_ACCESS::kernelAccess( aloha_obj[%s].w ) );' % (out, out))
    return 'MADMATRIX_PAIR_FP64( %d, %d, %s ) %s' % (legs[0], legs[1], ' '.join(statements), fp32_call.strip())


def _definition(text, name):
    """The definition of HELAS routine `name` (the declaration followed by a body)."""
    for match in re.finditer(r'\n  %s\(' % name, text):
        start = match.start() + 1
        brace = text.find('{', start)
        if text.find(';', start) < brace:
            continue
        depth = 0
        for k in range(brace, len(text)):
            depth += {'{': 1, '}': -1}.get(text[k], 0)
            if depth == 0:
                return text[start:k + 1]
    raise ValueError('no definition of %s in the HELAS library' % name)


def _retype(body, name):
    inputs = _INPUTS.search(body)
    for pattern, replacement in _TYPE_MAP:
        body = re.sub(pattern, replacement, body)
    body = re.sub(r'^  %s\(' % name, '  %s64(' % name, body)
    if name in EXTERNALS:
        return '  template<class M_ACCESS>\n  __attribute__( ( noinline ) ) inline void\n' + body
    if not inputs:
        raise ValueError('%s is not a current of two wavefunctions' % name)
    body, count = _DENOM.subn(
        r'jij64::pair_denom( Ccoeff, COUP, \1, \2, %s.pvec, %s.pvec );' % inputs.groups(), body)
    if count != 1 or 'madmatrix::denom' in body:
        raise ValueError('unexpected propagator denominator in %s' % name)
    return '  __attribute__( ( noinline ) ) inline void\n' + body


def write_routines(src_dir, currents):
    """Write src/NLORealPairRoutines.h with the FP64 copies of `currents` and of the external wavefunctions, and
    include it at the end of src/HelAmps_<model>.h."""
    (helamps,) = [name for name in os.listdir(src_dir) if re.match(r'HelAmps_\w+\.h$', name)
                  and not name.endswith('_fd.h')]
    path = os.path.join(src_dir, helamps)
    with open(path) as stream:
        text = stream.read()
    names = list(EXTERNALS) + sorted(currents)
    parts = ['// FP64 copies of the HELAS routines of the gated FKS pair currents (see %s).' % SUPPORT_HEADER,
             '#ifndef NLOREALPAIRROUTINES_H', '#define NLOREALPAIRROUTINES_H 1',
             '#include "%s"' % SUPPORT_HEADER, '#ifdef MADMATRIX_NLO_PAIR_FP64', 'namespace jij64', '{']
    parts += [_retype(_definition(text, name), name) + '\n' for name in names]
    parts += ['}', '#endif', '#endif']
    with open(os.path.join(src_dir, ROUTINES_HEADER), 'w') as stream:
        stream.write('\n'.join(parts) + '\n')
    guard = list(re.finditer(r'#endif\s*//\s*HelAmps_\w+_H\s*$', text))
    if not guard:
        raise ValueError('no include guard at the end of %s' % helamps)
    start = guard[-1].start()
    with open(path, 'w') as stream:
        stream.write(text[:start] + '#include "%s"\n\n' % ROUTINES_HEADER + text[start:])
