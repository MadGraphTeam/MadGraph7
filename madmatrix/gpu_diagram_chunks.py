# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
# Integrated with the MadGraph7 project in Feb 2026.

"""The GPU diagrams of a large subprocess, as device functions in translation
units of their own, linked into calculate_jamps with relocatable device code.

calculate_jamps (backend/gpu/SigmaKin.cc) inlines every diagram call of
EvaluateDiagrams.inc, and the time and memory cicc and ptxas take grow much
faster than its size: g g > g g g g g (7245 amplitudes) and g g > t t~ g g g g
(28215) do not build. Above --gpu_chunk=<n> amplitudes (default GPU_CHUNK) the
diagrams are cut, between statements, into __noinline__ device functions of
about --gpu_chunk_size=<m> of code each (default GPU_CHUNK_SIZE, see HELAS_SIZE),
one translation unit each (DiagramChunk_<k>.cc), which build in parallel and
are linked into the one kernel with -rdc. The kernel passes its locals to them
by pointer (DiagramState, DiagramChunks.h), so nothing is computed twice.

Through those pointers every color-flow update would be a load and a store, and
every wavefunction read a load of its pointer first, none of which the compiler
keeps in registers across the calls: 3x slower than inlined on g g > t t~ g g g.
A chunk instead adds into locals of its own the jamps it updates, once into the
kernel's at its end, and takes the wavefunction slots it touches from the
kernel's arrays (chunkWf, DiagramChunk.h), handing back the flavour index of
those it writes. Only what the chunk touches: all of the jamps and slots in
each chunk spill.

What cicc takes for a function grows with its longest run of code with no
branch in between more than with its size, hence the two limits (STRAIGHT).
Measured with CUDA 12.8 on an H100 (sm_90, FPTYPE=v, make -j8): g g > g g g g g
(15 functions) builds in 3 min and runs at 1.7e4 ME/s, g g > t t~ g g g g (92)
in 10 min, at most 3 GB a unit, and runs at 8.0e2 ME/s. Twice the size per function made 42 functions, a
30 GB unit, 28 min, and a stack the kernel could not launch with. Below some
2000 amplitudes the one inlined kernel is 20 to 35 % faster, hence the
threshold.

The color flows of a cut subprocess are written one amplitude at a time (as
--jamp_optim=False): the shared sub-expressions of the color-flow optimisation
span all the diagrams. CUDA only: a hip build, and the CPU backends, compile
EvaluateDiagrams.inc as it is.
"""

import glob
import os
import re

pjoin = os.path.join

# amplitudes above which the diagrams are cut (0: never), and the size of
# code per function
GPU_CHUNK = 2500
GPU_CHUNK_SIZE = 16000
# The size of code: a color-flow update counts 1, a HELAS call (inlined)
# HELAS_SIZE. cicc time grows with the longest run of code with no branch in
# between more than with the size of a function: a function also ends before
# such a run grows past GPU_CHUNK_SIZE / STRAIGHT.
HELAS_SIZE = 10
STRAIGHT = 4

HEADER = 'DiagramChunks.h'
CALLS = 'EvaluateDiagramChunks.inc'
UNIT = 'DiagramChunk_%d.cc'

DIAGRAM = re.compile(r'^\s*// \*\*\* DIAGRAM \d+ OF')
JAMP = re.compile(r'\bjamp_sv\[')
HELAS = re.compile(r'\b[A-Za-z]\w*_\d+\s*<')
BRANCH = re.compile(r'\bif\s*\(')
# --hel_recycling GPU zero guards: true unless HelZeroAmps.inc, written only
# under HR_GPU_MAX_CALLS calls, far below any cut subprocess: never a branch here
HR_GUARD = re.compile(r'\bif\s*\(\s*MG_HR_(?:WF|AMP)\s*\(\s*\d+\s*\)\s*\)\s*')
SLOT = re.compile(r'\baloha_obj\[(\d+)\]')
COLOR = re.compile(r'\bjamp_sv\[(\d+)\]')

# Every local of calculate_jamps that diagram calls may read: the member of
# DiagramState that carries it ('{}' the name), and whether the kernel passes
# its address (an object the chunk binds by reference) or its value (a pointer,
# an array, or a scalar). Keep in step with calculate_jamps.
STATE = {
    'aloha_obj': ('ALOHAOBJ* {}', False),
    'aloha_obj_tmp': ('ALOHAOBJ* {}', False),
    'pvec_sv': ('fptype_momenta_sv ( *{} )[np4]', False),
    'w_sv': ('cxtype_amp_sv ( *{} )[nw6]', False),
    'amp_sv': ('cxtype_amp_sv* {}', False),
    'amp_fp': ('fptype_amp* {}', False),
    'amp_tmp_sv': ('cxtype_amp_sv* {}', False),
    'amp_tmp_fp': ('fptype_amp* {}', False),
    'jamp_sv': ('cxtype_amp_sv* {}', False),
    'COUPs': ('const fptype* const* {}', False),
    'allCOUPs': ('const fptype* const* {}', False),
    'cIPD': ('const fptype_denom* {}', False),
    'cIPC': ('const fptype* {}', False),
    'cIPF_partner1': ('const int* {}', False),
    'cIPF_partner2': ('const int* {}', False),
    'cIPF_value': ('const fptype* {}', False),
    'cBWCUTOFF': ('fptype {}', False),
    'cHel': ('const short ( *{} )[npar]', False),
    'cFlavors': ('const short ( *{} )[npar]', False),
    'momenta': ('const fptype_momenta* {}', False),
    'hel_sv': ('const fptype_amp_sv* {}', False),
    'flvCOUPs': ('FLV_COUPLING_ARRAY<nIPF, nMF>* {}', True),
    'flvCOUPs_dep': ('FLV_COUPLING_ARRAY<nDPF, nMF, DeviceAccessCouplingsFixed::flv_stride>* {}', True),
    'dpf_value': ('fptype* {}', False),
    'numerators_sv': ('const DeviceNumerators<fptype_amp>* {}', True),
    'storeChannelWeights': ('bool {}', False),
    'iflavor': ('unsigned int {}', False),
    'iflavor_ext': ('unsigned int {}', False),
    'page_flv_bits': ('const unsigned long long* {}', False),
    'ievt': ('int {}', False),
    'ihel': ('int {}', False),
    'nevt': ('int {}', False),
    'nhel': ('int {}', False),
    'allNumerators': ('fptype_amp* {}', False),
    'allDenominators': ('fptype_amp* {}', False),
    # the crossing preamble (CppDialect, use_crossing_ic)
    'xperm': ('const int* {}', False),
    'xic': ('const int* {}', False),
}
IDENTIFIER = re.compile(r'\b(%s)\b' % '|'.join(sorted(STATE, key=len, reverse=True)))


def options(cmd_options):
    """(threshold, size) from the output options --gpu_chunk and --gpu_chunk_size."""
    values = []
    for name, default in (('gpu_chunk', GPU_CHUNK), ('gpu_chunk_size', GPU_CHUNK_SIZE)):
        value = cmd_options.get(name, default)
        try:
            value = int(value)
        except (TypeError, ValueError):
            raise ValueError('--%s must be an integer, not %r' % (name, value))
        if value < 0:
            raise ValueError('--%s must not be negative, not %d' % (name, value))
        values.append(value)
    if values[0] and not values[1]:
        raise ValueError('--gpu_chunk_size must be positive with --gpu_chunk')
    return tuple(values)


def wanted(namp, threshold):
    """Whether a subprocess of namp amplitudes has its GPU diagrams cut."""
    return threshold > 0 and namp > threshold


def split(text, size):
    """(preamble, chunks) of EvaluateDiagrams.inc: the lines before the first
    diagram, and the diagram lines in runs of at most `size` of code (code_size;
    more for one amplitude that has more), and of at most size / STRAIGHT with
    no branch in between. A run ends where nothing is open, before a diagram or
    a HELAS call."""
    lines = text.rstrip('\n').split('\n')
    first = next((i for i, line in enumerate(lines) if DIAGRAM.match(line)), None)
    if first is None:
        raise ValueError('no diagram in EvaluateDiagrams.inc')
    preamble = lines[:first]
    chunks, current, used, straight = [], [], 0, 0
    for statement in statements(lines[first:]):
        code = HR_GUARD.sub('', '\n'.join(line.split('//')[0] for line in statement))
        cost = code_size(code)
        branch = bool(BRANCH.search(code))
        full = used + cost > size or not branch and straight + cost > size // STRAIGHT
        if current and full and opens_run(statement):
            chunks.append(current)
            current, used, straight = [], 0, 0
        current += statement
        used += cost
        straight = 0 if branch else straight + cost
    if current:
        chunks.append(current)
    return preamble, chunks


def code_size(code):
    return len(JAMP.findall(code)) + HELAS_SIZE * len(HELAS.findall(code))


def statements(lines):
    """The lines in complete statements (with the comments before them): cut
    where no brace or #if is open and the code line has ended a statement, not
    after `if( storeChannelWeights )`, whose body opens on the next line."""
    pending, braces, branches = [], 0, 0
    for line in lines:
        pending.append(line)
        stripped = line.strip()
        if stripped.startswith('#if'):
            branches += 1
        elif stripped.startswith('#endif'):
            branches -= 1
        code = line.split('//')[0].rstrip()
        braces += code.count('{') - code.count('}')
        complete = code.endswith(';') or code.endswith('}') or stripped.startswith('#endif')
        if not braces and not branches and complete:
            yield pending
            pending = []
    if braces or branches:
        raise ValueError('unbalanced braces or #if in EvaluateDiagrams.inc')
    if pending:
        yield pending


def opens_run(statement):
    """Whether a run may start at this statement: a diagram, or a HELAS call."""
    code = [line for line in statement if line.split('//')[0].strip()]
    return any(DIAGRAM.match(line) for line in statement) or \
        bool(code and HELAS.match(HR_GUARD.sub('', code[0].strip())))


def state_names(chunks):
    """The locals of calculate_jamps the chunks read, in STATE order."""
    used = set()
    for chunk in chunks:
        for line in chunk:
            used.update(IDENTIFIER.findall(line.split('//')[0]))
    if 'aloha_obj' in used:
        used.update(('pvec_sv', 'w_sv'))  # chunkWf
    return [name for name in STATE if name in used]


def chunk_locals(chunk):
    """(slots, written, colors) of a chunk: the wavefunction slots it reads or
    writes, those a call writes (the last slot of a call that makes no
    amplitude), and the jamps it updates."""
    code = [line.split('//')[0] for line in chunk]
    for pattern, name in ((SLOT, 'aloha_obj'), (COLOR, 'jamp_sv')):
        every = sum(len(re.findall(r'\b%s\b' % name, line)) for line in code)
        if every != sum(len(pattern.findall(line)) for line in code):
            raise ValueError('%s not indexed by a constant in EvaluateDiagrams.inc' % name)
    slots = sorted({int(slot) for line in code for slot in SLOT.findall(line)})
    written = sorted({int(SLOT.findall(line)[-1]) for line in code if SLOT.search(line) and 'amp_fp' not in line})
    colors = sorted({int(color) for line in code for color in COLOR.findall(line)})
    return slots, written, colors


def header_text(names, nchunk):
    members = '\n'.join('    %s;' % STATE[name][0].format(name) for name in names)
    decls = '\n'.join('  __device__ __noinline__ void evaluate_diagrams_%d( const DiagramState& state );' % k
                      for k in range(nchunk))
    return ('// The diagrams of calculate_jamps as %d device functions, one translation unit\n'
            '// each, written by madmatrix/gpu_diagram_chunks.py (--gpu_chunk)\n\n'
            '#ifndef DIAGRAMCHUNKS_H\n#define DIAGRAMCHUNKS_H 1\n\n'
            'namespace madmatrix\n{\n'
            '  using namespace ProcessData;\n'
            '  using namespace ProcessTables;\n\n'
            '  // The locals of calculate_jamps the diagrams read\n'
            '  struct DiagramState\n  {\n%s\n  };\n\n%s\n}\n\n#endif // DIAGRAMCHUNKS_H\n'
            % (nchunk, members, decls))


def calls_text(preamble, names, nchunk):
    values = ', '.join(('&' if STATE[name][1] else '') + name for name in names)
    calls = '\n'.join('        evaluate_diagrams_%d( state );' % k for k in range(nchunk))
    return ('%s\n      {\n        const DiagramState state{ %s };\n%s\n      }\n'
            % ('\n'.join(preamble), values, calls))


def unit_text(k, names, chunk):
    slots, written, colors = chunk_locals(chunk)
    slot_of = {slot: i for i, slot in enumerate(slots)}
    color_of = {color: i for i, color in enumerate(colors)}
    body = [COLOR.sub(lambda m: 'jamp_sv[%d]' % color_of[int(m.group(1))],
                      SLOT.sub(lambda m: 'aloha_obj[%d]' % slot_of[int(m.group(1))], line))
            for line in chunk]
    binds = ['    [[maybe_unused]] %s = %sstate.%s;'
             % ('auto& ' + name if STATE[name][1] else 'const auto ' + name, '*' if STATE[name][1] else '', name)
             for name in names if name not in ('aloha_obj', 'jamp_sv')]
    if slots:
        binds.append('    ALOHAOBJ aloha_obj[%d];' % len(slots))
        binds += ['    aloha_obj[%d] = chunkWf( state, %d );' % (i, slot) for i, slot in enumerate(slots)]
    if colors:
        binds.append('    cxtype_amp_sv jamp_sv[%d] = {};' % len(colors))
    ends = ['    state.jamp_sv[%d] += jamp_sv[%d];' % (color, i) for i, color in enumerate(colors)]
    ends += ['    state.aloha_obj[%d].flv_index = aloha_obj[%d].flv_index;' % (slot, slot_of[slot]) for slot in written]
    return ('// Diagram chunk %d of calculate_jamps (see DiagramChunks.h)\n\n'
            '#include "DiagramChunk.h"\n\n'
            'namespace madmatrix\n{\n'
            '  __device__ __noinline__ void\n'
            '  evaluate_diagrams_%d( const DiagramState& state )\n  {\n'
            '    MADMATRIX_DIAGRAM_ACCESS_TYPES\n%s\n%s\n%s\n  }\n}\n'
            % (k, k, '\n'.join(binds), '\n'.join(body), '\n'.join(ends)))


def remove(path):
    """Remove the files of a previous cut of this directory."""
    for name in [pjoin(path, HEADER), pjoin(path, CALLS)] + glob.glob(pjoin(path, UNIT.replace('%d', '*'))):
        if os.path.exists(name):
            os.remove(name)


def write(path, text, size):
    """Write the chunks of EvaluateDiagrams.inc (text) into path; how many."""
    preamble, chunks = split(text, size)
    names = state_names(chunks)
    with open(pjoin(path, HEADER), 'w') as fsock:
        fsock.write(header_text(names, len(chunks)))
    with open(pjoin(path, CALLS), 'w') as fsock:
        fsock.write(calls_text(preamble, names, len(chunks)))
    for k, chunk in enumerate(chunks):
        with open(pjoin(path, UNIT % k), 'w') as fsock:
            fsock.write(unit_text(k, names, chunk))
    return len(chunks)
