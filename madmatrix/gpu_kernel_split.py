# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
# Integrated with the MadGraph7 project in Feb 2026.

"""The GPU matrix element of a large subprocess, split over several kernels.

On the GPU the whole matrix element of a subprocess is one kernel,
calculate_jamps (backend/gpu/SigmaKin.cc), with the diagram calls of
EvaluateDiagrams.inc inlined into it. The time and memory that the device
compilers (cicc, then ptxas) take grow much faster than the size of that
kernel. Measured with CUDA 12.8 for an H200 (FPTYPE=v): 1890 amplitudes
(g g > g g g q q~) take 6 min and 14 GB, and the 7245 amplitudes of
g g > g g g g g were still in cicc after two hours. So p p > 5j did not build.

--gpu_split=<n> (default GPU_SPLIT) cuts a subprocess of more than n amplitudes
into kernels of about --gpu_split_size=<m> amplitudes (default GPU_SPLIT_SIZE),
one translation unit each (SigmaKinChunk_<k>.cc), which build in parallel:
g g > g g g g g then builds in minutes. Each kernel evaluates its amplitudes
in the order of EvaluateDiagrams.inc, and the wavefunctions they need, some of
which another kernel makes too (2.5 times the wavefunction calls for 16
kernels of g g > g g g g g). The color flows go from one kernel to the next
through the jamp buffer, so they are written one amplitude at a time (the
shared sub-expressions of the color-flow optimisation, which span all the
diagrams, are not used for a split subprocess). The kernels then run 3 to 18 %
slower than the one kernel where that one builds, hence the threshold.

The CPU backends do not change: they compile EvaluateDiagrams.inc as it is.
"""

import glob
import math
import os
import re

pjoin = os.path.join

# amplitudes above which a subprocess is split (0: never), and per kernel
GPU_SPLIT = 2500
GPU_SPLIT_SIZE = 500

CHUNK_DIAGRAMS = 'EvaluateDiagramsChunk_%d.inc'
CHUNK_UNIT = 'SigmaKinChunk_%d.cc'
CHUNK_HEADER = 'SigmaKinChunks.h'

# a HELAS call: name, template arguments, arguments
CALL = re.compile(r'^\s*[A-Za-z_]\w*\s*(?:<[^;()]*>)?\s*\((.*)\)\s*;\s*$')
SLOT = re.compile(r'\baloha_obj\[(\d+)\]')
# what an amplitude call writes
AMPLITUDE = 'amp_fp[0]'
# the opening of the flavour-mask guard of the next call (CppDialect.flavour_guard)
GUARD = re.compile(r'^\s*if\s*\(.*\)\s*\{\s*$')
DIAGRAM = '*** DIAGRAM 1 OF'


class SplitError(Exception):
    """EvaluateDiagrams.inc is not what the splitter can read."""


def options(cmd_options):
    """(threshold, size) from the output options --gpu_split and --gpu_split_size."""
    cmd_options = cmd_options or {}

    def integer(name, default, minimum):
        value = cmd_options.get(name)
        if value is None:
            return default
        try:
            value = int(value)
        except (TypeError, ValueError):
            raise ValueError('--%s must be an integer, not %r' % (name, value))
        if value < minimum:
            raise ValueError('--%s must be at least %d, not %d' % (name, minimum, value))
        return value

    return (integer('gpu_split', GPU_SPLIT, 0),
            integer('gpu_split_size', GPU_SPLIT_SIZE, 1))


def number_of_kernels(namplitudes, threshold, size):
    """The kernels a subprocess of namplitudes amplitudes is split into (1: not)."""
    if threshold <= 0 or namplitudes <= threshold:
        return 1
    return max(1, int(math.ceil(namplitudes / float(size))))


def gpu_lines(text):
    """The lines of text that a GPU build compiles: the MADMATRIX_GPUIMPL branch of
    each #ifdef/#ifndef MADMATRIX_GPUIMPL (the kernels of a split subprocess are
    only compiled for the GPU). Any other preprocessor line is kept."""
    out, stack = [], []          # stack: [is a GPUIMPL test, keep the current branch]
    for line in text.split('\n'):
        word = line.strip()
        if word.startswith('#ifdef MADMATRIX_GPUIMPL'):
            stack.append([True, True])
        elif word.startswith('#ifndef MADMATRIX_GPUIMPL'):
            stack.append([True, False])
        elif word.startswith('#if'):
            stack.append([False, True])
            if all(keep for _gpu, keep in stack[:-1]):
                out.append(line)
        elif word.startswith(('#else', '#elif')) and stack:
            if stack[-1][0]:
                stack[-1][1] = not stack[-1][1]
            elif all(keep for _gpu, keep in stack[:-1]):
                out.append(line)
        elif word.startswith('#endif') and stack:
            gpu, _keep = stack.pop()
            if not gpu and all(keep for _gpu, keep in stack):
                out.append(line)
        elif all(keep for _gpu, keep in stack):
            out.append(line)
    if stack:
        raise SplitError('unbalanced preprocessor conditionals')
    return out


class Statement(object):
    """A call of EvaluateDiagrams.inc with the lines that go with it: the guard
    and comments before it, and after it, for an amplitude, what reads amp_sv
    (color flows, channel numerators) and the closing of its guard."""

    def __init__(self, lines, amplitude, reads, out=None):
        self.lines = lines
        self.amplitude = amplitude
        self.reads = reads       # the wavefunction definitions it reads
        self.out = out           # the definition it makes (a wavefunction)


def parse(text):
    """(preamble, statements) of the GPU code of an EvaluateDiagrams.inc: the lines
    before the first diagram, which every kernel runs, and the calls in order.
    The wavefunction slots are reused (reuse_outdated_wavefunctions), so the reads
    are tracked as definitions: the slot as the last call before had written it."""
    if 'jampTmp_sv' in text:
        # the shared sub-expressions of the color-flow optimisation span all the
        # diagrams, so a kernel cannot go on from the color flows of the one before
        raise SplitError('the color flows are written through shared sub-expressions')
    lines = gpu_lines(text)
    first = next((i for i, line in enumerate(lines) if DIAGRAM in line), None)
    if first is None:
        raise SplitError('no diagram')
    # the diagram comment opens with a blank line: keep it with the diagram
    while first > 0 and not lines[first - 1].strip():
        first -= 1
    preamble, body = lines[:first], lines[first:]
    statements, defined, pending = [], {}, []
    for line in body:
        if line.strip().startswith('#'):
            raise SplitError('a preprocessor line among the diagrams: %s' % line.strip())
        call = CALL.match(line)
        slots = [int(s) for s in SLOT.findall(call.group(1))] if call else []
        if call and (slots or AMPLITUDE in line):
            if AMPLITUDE in line:
                reads = set()
                for slot in slots:
                    if slot not in defined:
                        raise SplitError('aloha_obj[%d] is read before it is made: %s'
                                         % (slot, line.strip()))
                    reads.add(defined[slot])
                statements.append(Statement(pending + [line], True, reads))
            else:
                reads = set()
                for slot in slots[:-1]:
                    if slot not in defined:
                        raise SplitError('aloha_obj[%d] is read before it is made: %s'
                                         % (slot, line.strip()))
                    reads.add(defined[slot])
                defined[slots[-1]] = len(statements)
                statements.append(Statement(pending + [line], False, reads, len(statements)))
            pending = []
        elif GUARD.match(line) or not statements or not line.strip() \
                or line.strip().startswith('//'):
            # what opens the next call: its flavour guard, the diagram comments
            pending.append(line)
        else:
            # what goes on from the call before: the color flows and numerators of
            # an amplitude, the closing brace of a guard
            statements[-1].lines.append(line)
    if pending and any(line.strip() and not line.strip().startswith('//')
                       for line in pending):
        raise SplitError('code after the last call: %s' % ' '.join(pending).strip())
    for statement in statements:
        text = '\n'.join(statement.lines)
        if text.count('{') != text.count('}'):
            raise SplitError('unbalanced braces around %s' % text.strip())
    if not any(statement.amplitude for statement in statements):
        raise SplitError('no amplitude')
    return preamble, statements


def plan(statements, nkernel):
    """The statements of each of the nkernel kernels: consecutive runs of the
    amplitudes, each with the wavefunctions it reads, in the original order."""
    amplitudes = [i for i, statement in enumerate(statements) if statement.amplitude]
    nkernel = max(1, min(nkernel, len(amplitudes)))
    kernels = []
    for k in range(nkernel):
        # as many amplitudes in each kernel as can be, to one
        mine = amplitudes[k * len(amplitudes) // nkernel:(k + 1) * len(amplitudes) // nkernel]
        need, stack = set(), [d for i in mine for d in statements[i].reads]
        while stack:
            definition = stack.pop()
            if definition not in need:
                need.add(definition)
                stack.extend(statements[definition].reads)
        kernels.append(sorted(set(mine) | need))
    return kernels


def remove(path):
    """Remove the kernel files of an earlier split from the directory path."""
    for pattern in (CHUNK_DIAGRAMS, CHUNK_UNIT):
        for stale in glob.glob(pjoin(path, pattern.replace('%d', '*'))):
            os.remove(stale)
    if os.path.exists(pjoin(path, CHUNK_HEADER)):
        os.remove(pjoin(path, CHUNK_HEADER))


def write(path, text, nkernel):
    """Split the diagram calls text (EvaluateDiagrams.inc) of the subprocess
    directory path over nkernel kernels: EvaluateDiagramsChunk_<k>.inc,
    SigmaKinChunk_<k>.cc and SigmaKinChunks.h. Returns (kernels, amplitudes,
    wavefunction calls of all the kernels, wavefunction calls of the one)."""
    remove(path)
    preamble, statements = parse(text)
    kernels = plan(statements, nkernel)
    nkernel = len(kernels)
    namplitude = sum(1 for statement in statements if statement.amplitude)
    nwf = sum(1 for statement in statements if not statement.amplitude)
    nwf_kernels = 0
    for k, indices in enumerate(kernels):
        mine = [statements[i] for i in indices]
        namp_k = sum(1 for statement in mine if statement.amplitude)
        nwf_kernels += len(mine) - namp_k
        with open(pjoin(path, CHUNK_DIAGRAMS % k), 'w') as fsock:
            fsock.write('// Kernel %d of %d of this subprocess on GPUs: %d of its %d amplitudes,\n'
                        '// in the order of EvaluateDiagrams.inc, and the %d wavefunctions they\n'
                        '// read (generated, see madmatrix/gpu_kernel_split.py).\n'
                        % (k, nkernel, namp_k, namplitude, len(mine) - namp_k))
            fsock.write('\n'.join(preamble) + '\n')
            for statement in mine:
                fsock.write('\n'.join(statement.lines) + '\n')
        with open(pjoin(path, CHUNK_UNIT % k), 'w') as fsock:
            fsock.write('// Kernel %d of %d of this subprocess on GPUs (generated, see\n'
                        '// madmatrix/gpu_kernel_split.py): calculate_jamps of\n'
                        '// backend/gpu/SigmaKin.cc on the diagrams of %s.\n'
                        '#define MADMATRIX_KERNEL_CHUNK %d\n'
                        '#define MADMATRIX_KERNEL_CHUNK_NAME calculate_jamps_%d\n'
                        '#define MADMATRIX_KERNEL_CHUNK_DIAGRAMS "%s"\n'
                        '#include "SigmaKin.cc"\n'
                        % (k, nkernel, CHUNK_DIAGRAMS % k, k, k, CHUNK_DIAGRAMS % k))
    with open(pjoin(path, CHUNK_HEADER), 'w') as fsock:
        fsock.write('// The diagrams of this subprocess are evaluated on GPUs by %d kernels, run\n'
                    '// in this order (generated, see madmatrix/gpu_kernel_split.py and\n'
                    '// backend/gpu/SigmaKin.cc).\n'
                    '#ifndef MADMATRIX_SIGMAKINCHUNKS_H\n'
                    '#define MADMATRIX_SIGMAKINCHUNKS_H 1\n'
                    '#define MADMATRIX_NCHUNK %d\n'
                    '// X( kernel, ... ) for each kernel, separated by semicolons\n'
                    '#define MADMATRIX_FOR_EACH_CHUNK( X, ... ) \\\n  %s\n'
                    '#endif // MADMATRIX_SIGMAKINCHUNKS_H\n'
                    % (nkernel, nkernel, '; \\\n  '.join(
                        'X( calculate_jamps_%d, __VA_ARGS__ )' % k for k in range(nkernel))))
    return nkernel, namplitude, nwf_kernels, nwf
